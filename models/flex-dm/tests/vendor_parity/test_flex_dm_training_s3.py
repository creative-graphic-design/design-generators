"""CPU checks for Flex-DM training evidence gates."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch


@dataclass
class _NumpyValue:
    values: np.ndarray

    def numpy(self) -> np.ndarray:
        return self.values


def test_s3_relative_loss_difference_uses_reference_scale_and_float32_epsilon() -> None:
    pytest.importorskip("traingen_parity")
    from .run_flex_dm_s3_probe import _loss_difference

    epsilon = float(torch.finfo(torch.float32).eps)

    assert _loss_difference(2.0, 2.5) == 0.25
    assert _loss_difference(0.0, epsilon) == 1.0


def test_s3_determinism_setup_enables_both_frameworks_and_checks_environment(
    monkeypatch,
) -> None:
    pytest.importorskip("traingen_parity")
    from . import run_flex_dm_s3_probe as s3_probe

    enabled = []
    generator = object()
    tf = SimpleNamespace(
        config=SimpleNamespace(
            experimental=SimpleNamespace(
                enable_op_determinism=lambda: enabled.append("tensorflow")
            )
        ),
        random=SimpleNamespace(
            Generator=SimpleNamespace(
                from_seed=lambda seed: enabled.append(("generator", seed)) or generator
            ),
            set_global_generator=lambda value: enabled.append(("set_generator", value)),
        ),
    )
    previous_torch_setting = torch.are_deterministic_algorithms_enabled()
    previous_tf_setting = s3_probe._TF_OP_DETERMINISM_ENABLED

    try:
        monkeypatch.setenv("TF_DETERMINISTIC_OPS", "1")
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        s3_probe._enable_probe_determinism(tf, seed=17)

        assert enabled[0] == ("generator", 17)
        assert enabled[1] == ("set_generator", generator)
        assert enabled[2] == "tensorflow"
        assert torch.are_deterministic_algorithms_enabled()
        s3_probe._assert_probe_determinism()

        monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")
        with pytest.raises(RuntimeError, match="CUBLAS_WORKSPACE_CONFIG"):
            s3_probe._assert_probe_determinism()
    finally:
        torch.use_deterministic_algorithms(previous_torch_setting)
        s3_probe._TF_OP_DETERMINISM_ENABLED = previous_tf_setting


def test_s3_object_array_digest_hashes_values_not_object_pointers() -> None:
    pytest.importorskip("traingen_parity")
    from .run_flex_dm_s3_probe import _array_sha256

    first = np.array(["".join(("record", "-a")), "record-b"], dtype=object)
    second = np.array(["".join(("record", "-a")), "record-b"], dtype=object)
    changed = np.array(["record-a", "record-c"], dtype=object)

    assert _array_sha256(first) == _array_sha256(second)
    assert _array_sha256(first) != _array_sha256(changed)


def test_s3_source_commit_comes_from_probe_source_tree(monkeypatch, tmp_path) -> None:
    pytest.importorskip("traingen_parity")
    from . import run_flex_dm_s3_probe as s3_probe

    source_root = tmp_path / "source"
    probe_file = (
        source_root / "models" / "flex-dm" / "tests" / "vendor_parity" / "probe.py"
    )
    probe_file.parent.mkdir(parents=True)
    probe_file.write_text("", encoding="utf-8")
    for command in (
        ["git", "init", "-q", str(source_root)],
        ["git", "-C", str(source_root), "config", "user.name", "test"],
        ["git", "-C", str(source_root), "config", "user.email", "test@example.com"],
        ["git", "-C", str(source_root), "add", "."],
        ["git", "-C", str(source_root), "commit", "-qm", "source tree"],
    ):
        subprocess.run(command, check=True)
    expected = subprocess.check_output(
        ["git", "-C", str(source_root), "rev-parse", "HEAD"], text=True
    ).strip()
    monkeypatch.setattr(s3_probe, "__file__", str(probe_file))
    monkeypatch.chdir(tmp_path)

    assert s3_probe._source_commit() == expected


@pytest.mark.vendor_parity
def test_s3_full_k_tiny_lockstep_saves_reproducible_member_scores(
    monkeypatch, tmp_path
) -> None:
    pytest.importorskip("traingen_parity")
    from . import run_flex_dm_s3_probe as s3_probe

    created, draws_by_update = [], {}

    def tiny_package(*_args):
        model = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(0.5)
        module = SimpleNamespace(model=model)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        created.append((module, optimizer))
        return module, optimizer

    def update(module, optimizer, *_args, update, **_kwargs):
        draws_by_update.setdefault(update, []).append(torch.rand(()).item())
        optimizer.zero_grad(set_to_none=True)
        loss = module.model.weight.square().sum()
        loss.backward()
        optimizer.step()
        after = {
            name: parameter.detach().clone()
            for name, parameter in module.model.named_parameters()
        }
        return (
            float(loss.item()),
            {"gradient_norm": 0.0, "learning_rate": 0.001},
            {"after": after},
            s3_probe.capture_rng_state(),
        )

    comparison = dict.fromkeys(
        (
            "s2_direct_failures largest_difference_parameter max_parameter_difference "
            "s1_pass s1_max_rel_to_max s1_worst_tensor s1_comparisons s1_missing "
            "s1_comparison_keys s2_direct_pass s2_pass s2_direct_rel_l2_max "
            "s2_float64_arbitration_max_rel s2_float64_arbitration_pass "
            "s2_float64_arbitration_applied s2_float64_arbitration_required"
        ).split(),
        0,
    )
    comparison.update(
        largest_difference_parameter="weight",
        s1_pass=True,
        s2_pass=True,
    )
    original = SimpleNamespace(model=torch.nn.Linear(1, 1, bias=False))
    cross_model, cross_optimizer = tiny_package()

    def reference_step(*_args):
        return float(cross_model.model.weight.square().item()), {
            "gradient_norm": 0.0,
            "learning_rate": 0.001,
            "random_trace": {
                "tasks_sha256": "tasks",
                "prepared_sha256": "prepared",
                "draw_trace": [],
            },
        }

    def synchronized_update(_dataset, update, *_args):
        return (
            0.5,
            {},
            comparison,
            0.0,
            {
                "update": update,
                "s1_pass": True,
                "s2_pass": True,
            },
        )

    patches = {
        "_make_package": tiny_package,
        "_make_pair": lambda *_args: (None, original, cross_model, cross_optimizer, {}),
        "_seed": lambda *_args: None,
        "_capture_original": lambda _o, _tf, current, _names: (
            current.update(prepared={}, tasks=[], before={}) or (lambda: None)
        ),
        "_capture_dropout_masks": lambda *_args: [np.array([True])],
        "_source_batches": lambda _spec, steps, _seed, _tf: (
            {"x": torch.ones(1)} for _ in range(steps)
        ),
        "_tensor_dict": lambda batch, _device: batch,
        "_reference_step": reference_step,
        "_reference_boundary": lambda *_args: {},
        "_step_comparison": lambda *_args: comparison,
        "_s2_arbitration": lambda *_args, **_kwargs: {},
        "_synchronized_update": synchronized_update,
        "_batch_hash": lambda _batch: "batch",
        "_package_update": update,
    }
    for name, replacement in patches.items():
        monkeypatch.setattr(s3_probe, name, replacement)

    rng_before = s3_probe.capture_rng_state()
    s3_probe._make_noise_members("rico", torch.device("cpu"))
    assert s3_probe._rng_equal(rng_before, s3_probe.capture_rng_state())
    monkeypatch.setattr(s3_probe, "LOSS_LIMIT", -1.0)
    output = tmp_path / "full-k"
    output.mkdir()
    result = s3_probe._run_lockstep(
        "rico", 300, output, 0, object(), torch.device("cpu")
    )
    saved = s3_probe._evaluate_saved_lockstep(output)

    assert result["status"] == saved.status == "PASS"
    assert set(result["path_seconds"]) == {
        "reference",
        "cross_system",
        "synchronized",
        "baseline",
        *(f"noise_member_{member_id}" for member_id in range(1, 20)),
    }
    assert all(value >= 0 for value in result["path_seconds"].values())
    assert result["peak_gpu_memory_bytes"] is None
    assert len(result["update_seconds"]) == 300
    assert all(value >= 0 for value in result["update_seconds"])
    assert len({tuple(draws) for draws in draws_by_update.values()}) == 300
    assert result["noise_scores"] == list(saved.noise_scores)
    assert len({id(optimizer) for _, optimizer in created[-19:]}) == 19
    assert len({module.model.weight.data_ptr() for module, _ in created[-19:]}) == 19
    no_exceedance_output = tmp_path / "no-exceedance"
    no_exceedance_output.mkdir()
    monkeypatch.setattr(s3_probe, "LOSS_LIMIT", math.inf)
    no_exceedance = s3_probe._run_lockstep(
        "rico", 300, no_exceedance_output, 0, object(), torch.device("cpu")
    )
    no_exceedance_saved = s3_probe._evaluate_saved_lockstep(no_exceedance_output)
    no_exceedance_rows = [
        json.loads(line)
        for line in (no_exceedance_output / "noise-floor.jsonl")
        .read_text()
        .splitlines()
    ]
    assert no_exceedance["status"] == no_exceedance_saved.status
    assert no_exceedance_saved.status in {"PASS", "FAIL"}
    assert all(not row["first_exceedance_over_1e-3"] for row in no_exceedance_rows)
    partial_output = tmp_path / "resource-stop"
    partial_output.mkdir()
    partial = s3_probe._run_lockstep(
        "rico", 3, partial_output, 0, object(), torch.device("cpu"), 1e-12
    )
    assert partial["status"] == "INCONCLUSIVE"
    assert partial["updates_per_phase"] == 0
    assert partial["update_seconds"] == []
    assert all((partial_output / name).is_file() for name in partial["records"])
    rows_path = output / "noise-floor.jsonl"
    rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
    assert not hasattr(s3_probe, "_gate_passed")
    first_rows = [row for row in rows if row["update"] == 1]
    assert len(first_rows) == 19 and all(
        row["first_exceedance_over_1e-3"]
        and row["max_parameter_difference"] >= 0
        and row["largest_difference_parameter"] == "weight"
        for row in first_rows
    )

    for field, value in (
        ("rng_equal", "false"),
        ("stream_sha256", None),
        ("update", 1.0),
        ("member_id", 1.0),
        ("member_id", 20),
        ("loss_baseline", "0.5"),
        ("loss_member", True),
    ):
        malformed = [dict(row) for row in rows]
        malformed[1][field] = value
        rows_path.write_text("\n".join(map(json.dumps, malformed)) + "\n")
        assert s3_probe._evaluate_saved_lockstep(output).status == "INVALID"


@pytest.mark.parametrize("free_gib", (20, 8))
def test_s3_memory_preflight_checks_full_ensemble_and_preserves_rng(
    free_gib, monkeypatch
) -> None:
    pytest.importorskip("traingen_parity")
    from . import run_flex_dm_s3_probe as s3_probe

    model = torch.nn.Linear(1, 1, bias=False)
    module = SimpleNamespace(model=model)
    monkeypatch.setattr(s3_probe, "FlexDmTrainingModule", lambda *_args: module)
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda _device: (free_gib * 1024**3, 80 * 1024**3),
    )
    before = s3_probe.capture_rng_state()

    if free_gib == 8:
        with pytest.raises(MemoryError, match="19-member lockstep needs"):
            s3_probe._lockstep_memory_preflight("rico", torch.device("cuda"))
    else:
        result = s3_probe._lockstep_memory_preflight("rico", torch.device("cuda"))
        assert result["required_bytes"] == 68 * 4 + 12 * 1024**3
        assert result["available_bytes"] == 20 * 1024**3

    assert s3_probe._rng_equal(before, s3_probe.capture_rng_state())


def test_s3_peak_memory_includes_both_framework_allocators(monkeypatch) -> None:
    pytest.importorskip("traingen_parity")
    from . import run_flex_dm_s3_probe as s3_probe

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (80, 100))
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _device: 50)
    tf = SimpleNamespace(
        config=SimpleNamespace(
            experimental=SimpleNamespace(get_memory_info=lambda _device: {"peak": 40})
        )
    )

    assert s3_probe._peak_gpu_memory_bytes(torch.device("cuda"), tf) == 90


def test_s3_synchronized_diagnostic_can_resolve_natural_divergence() -> None:
    pytest.importorskip("traingen_parity")
    from .run_flex_dm_s3_probe import _s3_passed

    assert not _s3_passed(
        [False, True], synchronized_passed=False, lockstep_attributable=True
    )
    assert _s3_passed(
        [False, True], synchronized_passed=True, lockstep_attributable=True
    )
    assert _s3_passed(
        [True, True], synchronized_passed=False, lockstep_attributable=True
    )
    assert not _s3_passed(
        [True, True], synchronized_passed=True, lockstep_attributable=False
    )


def test_s3_non_finite_metrics_fail_closed() -> None:
    pytest.importorskip("traingen_parity")
    from .run_flex_dm_s3_probe import _finite

    _finite(1.0, 2.0, update=1, phase="CPU check")

    with pytest.raises(RuntimeError, match="non-finite CPU check metric"):
        _finite(math.nan, update=1, phase="CPU check")


def test_s3_rng_snapshot_comparison_covers_captured_state() -> None:
    pytest.importorskip("traingen_parity")
    from traingen_parity.determinism import capture_rng_state
    from .run_flex_dm_s3_probe import _rng_equal

    state = capture_rng_state()

    assert _rng_equal(state, state)
    assert not _rng_equal(
        state,
        state.__class__(
            python=state.python,
            numpy=state.numpy,
            torch_cpu=torch.bitwise_xor(
                state.torch_cpu, torch.ones_like(state.torch_cpu)
            ),
            torch_cuda=state.torch_cuda,
        ),
    )


def test_s3_tensor_conversion_drops_source_string_metadata() -> None:
    pytest.importorskip("traingen_parity")
    from .run_flex_dm_s3_probe import _tensor_dict

    batch = {
        "clickable": np.array([[0, 1]], dtype=np.int32),
        "tokens": _NumpyValue(np.array([1, 2], dtype=np.int64)),
        "uuid": _NumpyValue(np.array(["record-id"], dtype=object)),
    }

    converted = _tensor_dict(batch, torch.device("cpu"))

    assert set(converted) == {"clickable", "tokens"}
    torch.testing.assert_close(
        converted["clickable"], torch.tensor([[0, 1]], dtype=torch.int32)
    )
    torch.testing.assert_close(converted["tokens"], torch.tensor([1, 2]))


def test_rico_sort_diagnostic_preserves_fractional_keys(monkeypatch) -> None:
    tf = pytest.importorskip("tensorflow")
    pytest.importorskip("traingen_parity")
    from flex_dm import modeling_flex_dm

    from . import run_flex_dm_s3_probe as s3_probe

    def sort_inputs(values, columns, *, from_logits):
        del columns, from_logits
        return values

    def sort_indices(values, columns, lengths, *, from_logits):
        del values, columns, lengths, from_logits
        return torch.tensor([[0, 1]])

    tensor_utils = ModuleType("mfp.models.tensor_utils")
    tensor_utils.sort_inputs = sort_inputs
    monkeypatch.setitem(sys.modules, "mfp", ModuleType("mfp"))
    monkeypatch.setitem(sys.modules, "mfp.models", ModuleType("mfp.models"))
    monkeypatch.setitem(sys.modules, "mfp.models.tensor_utils", tensor_utils)
    monkeypatch.setattr(modeling_flex_dm, "_sort_indices", sort_indices)

    labels = {
        "type": np.ones((1, 2, 1), dtype=np.int64),
        "left": np.array([[[0.0078125], [0.0]]], dtype=np.float32),
        "top": np.array([[[0.0], [0.78125]]], dtype=np.float32),
        "width": np.zeros((1, 2, 1), dtype=np.float32),
        "height": np.zeros((1, 2, 1), dtype=np.float32),
        "length": np.array([[1]], dtype=np.int64),
    }
    columns = {
        "type": {"type": "categorical"},
        **{name: {"type": "numerical"} for name in ("left", "top", "width", "height")},
    }
    original = type("Original", (), {"task_names": ["pos"], "input_columns": columns})()
    package_model = type(
        "PackageModel", (), {"config": type("Config", (), {"input_columns": columns})()}
    )()
    current = {
        "tasks": np.array([0]),
        "prepared": {"labels": labels},
        "outputs": {name: value for name, value in labels.items() if name != "length"},
    }
    package = {
        "outputs": {
            name: torch.as_tensor(value) for name, value in current["outputs"].items()
        }
    }

    result = s3_probe._rico_sort_diagnostic(
        original, current, package_model, package, tf
    )

    assert result["position_key_tie_groups_reference"] == 0
    assert result["position_key_tie_groups_package"] == 0
    assert result["prediction_key_tie_groups_reference"] == 0
    assert result["prediction_key_tie_groups_package"] == 0


@pytest.mark.parametrize(
    ("lockstep_status", "short_run"),
    (("FAIL", False), ("INVALID", False), ("INVALID", True)),
)
def test_s3_blocking_status_exits_nonzero_after_writing_summary(
    lockstep_status, short_run, monkeypatch, tmp_path, capsys
) -> None:
    pytest.importorskip("traingen_parity")
    from . import run_flex_dm_s3_probe as s3_probe

    output = tmp_path / "failed-run"
    monkeypatch.setenv("PARITY_REQUIRE", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_flex_dm_s3_probe.py",
            "--mode",
            "run",
            "--dataset",
            "rico",
            *(["--steps", "1", "--allow-short-run"] if short_run else []),
            "--output-dir",
            str(output),
        ],
    )
    monkeypatch.setattr(s3_probe, "_validate_inputs", lambda dataset: None)
    monkeypatch.setattr(s3_probe, "_tensorflow", lambda: None)
    monkeypatch.setattr(s3_probe, "_enable_probe_determinism", lambda tf, seed: None)
    monkeypatch.setattr(
        s3_probe, "_assert_gpu_environment", lambda tf: torch.device("cpu")
    )
    monkeypatch.setattr(
        s3_probe, "_lockstep_memory_preflight", lambda *_: {"method": "CPU test"}
    )
    monkeypatch.setattr(s3_probe, "_seed", lambda seed, tf: None)
    monkeypatch.setattr(
        s3_probe,
        "_run_natural",
        lambda *args: {"s3_pass_each_repeat": [False]},
    )
    monkeypatch.setattr(
        s3_probe,
        "_run_lockstep",
        lambda *args: {
            "status": lockstep_status,
            "synchronized_within_s0_s2": False,
        },
    )
    monkeypatch.setattr(
        s3_probe.subprocess,
        "check_output",
        lambda *args, **kwargs: "0123456789abcdef\n",
    )

    with pytest.raises(SystemExit) as exit_info:
        s3_probe.main()

    assert exit_info.value.code != 0
    summary_text = (output / "summary.json").read_text(encoding="utf-8")
    summary = json.loads(summary_text)
    assert summary["gate_eligible"] is not short_run
    assert summary["status"] == lockstep_status and summary["passed"] is False
    assert capsys.readouterr().out == json.dumps(summary, sort_keys=True) + "\n"


@pytest.mark.parametrize("failure", ("memory-preflight", "oom", "resource-stop"))
def test_s3_lockstep_only_writes_oom_and_resource_summaries(
    failure, monkeypatch, tmp_path, capsys
) -> None:
    pytest.importorskip("traingen_parity")
    from . import run_flex_dm_s3_probe as s3_probe

    output = tmp_path / failure
    monkeypatch.setenv("PARITY_REQUIRE", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_flex_dm_s3_probe.py",
            "--mode",
            "run",
            "--dataset",
            "rico",
            "--phase",
            "lockstep",
            "--steps",
            "3",
            "--allow-short-run",
            "--output-dir",
            str(output),
        ],
    )
    monkeypatch.setattr(s3_probe, "_validate_inputs", lambda _dataset: None)
    monkeypatch.setattr(s3_probe, "_tensorflow", lambda: None)
    monkeypatch.setattr(s3_probe, "_enable_probe_determinism", lambda *_: None)
    monkeypatch.setattr(
        s3_probe, "_assert_gpu_environment", lambda _tf: torch.device("cpu")
    )
    monkeypatch.setattr(s3_probe, "_seed", lambda *_: None)
    monkeypatch.setattr(
        s3_probe,
        "_run_natural",
        lambda *_: (_ for _ in ()).throw(AssertionError("natural path ran")),
    )
    if failure == "memory-preflight":
        monkeypatch.setattr(
            s3_probe,
            "_lockstep_memory_preflight",
            lambda *_: (_ for _ in ()).throw(
                MemoryError("19-member lockstep needs an estimated 90 GiB")
            ),
        )
        monkeypatch.setattr(
            s3_probe,
            "_run_lockstep",
            lambda *_: (_ for _ in ()).throw(AssertionError("lockstep ran")),
        )
        expected_status = "INVALID"
    elif failure == "oom":
        monkeypatch.setattr(
            s3_probe, "_lockstep_memory_preflight", lambda *_: {"method": "CPU test"}
        )
        monkeypatch.setattr(
            s3_probe,
            "_run_lockstep",
            lambda *_: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("test OOM")),
        )
        expected_status = "INVALID"
    else:
        monkeypatch.setattr(
            s3_probe, "_lockstep_memory_preflight", lambda *_: {"method": "CPU test"}
        )
        monkeypatch.setattr(
            s3_probe,
            "_run_lockstep",
            lambda *_: {"status": "INCONCLUSIVE", "updates_per_phase": 1},
        )
        expected_status = "INCONCLUSIVE"
    monkeypatch.setattr(
        s3_probe.subprocess,
        "check_output",
        lambda *_args, **_kwargs: "0123456789abcdef\n",
    )

    with pytest.raises(SystemExit) as exit_info:
        s3_probe.main()

    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert exit_info.value.code != 0
    assert summary["status"] == expected_status
    assert summary["phase_selector"] == "lockstep" and not summary["gate_eligible"]
    if failure == "memory-preflight":
        assert "estimated 90 GiB" in summary["error"]
    else:
        assert summary["memory_preflight"] == {"method": "CPU test"}
    assert capsys.readouterr().out == json.dumps(summary, sort_keys=True) + "\n"


@pytest.mark.parametrize("phase", ("all", "synchronized", "lockstep"))
def test_s3_short_run_is_recorded_as_not_gate_eligible(
    phase, monkeypatch, tmp_path
) -> None:
    pytest.importorskip("traingen_parity")
    from . import run_flex_dm_s3_probe as s3_probe

    output = tmp_path / "short-run"
    monkeypatch.setenv("PARITY_REQUIRE", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_flex_dm_s3_probe.py",
            "--mode",
            "run",
            "--dataset",
            "rico",
            "--phase",
            phase,
            "--steps",
            str(1 if phase != "synchronized" else 300),
            *(["--allow-short-run"] if phase != "synchronized" else []),
            "--output-dir",
            str(output),
        ],
    )
    monkeypatch.setattr(s3_probe, "_validate_inputs", lambda dataset: None)
    monkeypatch.setattr(s3_probe, "_tensorflow", lambda: None)
    monkeypatch.setattr(s3_probe, "_enable_probe_determinism", lambda tf, seed: None)
    monkeypatch.setattr(
        s3_probe, "_assert_gpu_environment", lambda tf: torch.device("cpu")
    )
    monkeypatch.setattr(
        s3_probe, "_lockstep_memory_preflight", lambda *_: {"method": "CPU test"}
    )
    monkeypatch.setattr(s3_probe, "_seed", lambda seed, tf: None)
    monkeypatch.setattr(
        s3_probe, "_run_natural", lambda *_: {"s3_pass_each_repeat": []}
    )
    monkeypatch.setattr(s3_probe, "_run_synchronized_only", lambda *_: {})
    monkeypatch.setattr(s3_probe, "_run_lockstep", lambda *_: {"status": "PASS"})
    monkeypatch.setattr(
        s3_probe.subprocess,
        "check_output",
        lambda *args, **kwargs: "0123456789abcdef\n",
    )

    s3_probe.main()

    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["short_run"] is (phase != "synchronized")
    assert not summary["gate_eligible"]
    assert summary["status"] == "DIAGNOSTIC"
    if phase != "synchronized":
        assert summary["passed"] is False


@pytest.mark.vendor_parity
@pytest.mark.parametrize("dataset", ("crello", "rico"))
def test_s3_cpu_runner_smoke_completes_both_phases(
    dataset: str, tmp_path, monkeypatch, request
) -> None:
    tf = pytest.importorskip("tensorflow")
    pytest.importorskip("traingen_parity")
    from . import run_flex_dm_s3_probe as s3_probe
    from .run_flex_dm_s3_probe import (
        _configure_tf32,
        _run_lockstep,
        _run_natural,
        _run_synchronized_only,
    )

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        pytest.skip("CPU smoke requires hidden GPUs")
    assert not torch.cuda.is_available()
    assert not tf.config.list_physical_devices("GPU")
    previous_torch_setting = torch.are_deterministic_algorithms_enabled()
    previous_tf_setting = s3_probe._TF_OP_DETERMINISM_ENABLED
    previous_tf_generator = tf.random.get_global_generator()
    request.addfinalizer(
        lambda: torch.use_deterministic_algorithms(previous_torch_setting)
    )
    request.addfinalizer(
        lambda: setattr(s3_probe, "_TF_OP_DETERMINISM_ENABLED", previous_tf_setting)
    )
    request.addfinalizer(lambda: tf.random.set_global_generator(previous_tf_generator))
    monkeypatch.setenv("TF_DETERMINISTIC_OPS", "1")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "0")
    monkeypatch.setattr(tf.config.experimental, "enable_op_determinism", lambda: None)
    s3_probe._enable_probe_determinism(tf, seed=0)
    checked_entrypoints = []
    assert_determinism = s3_probe._assert_probe_determinism

    def trace_determinism_check():
        checked_entrypoints.append(sys._getframe(1).f_code.co_name)
        assert_determinism()

    monkeypatch.setattr(s3_probe, "_assert_probe_determinism", trace_determinism_check)
    _configure_tf32(tf)

    phase = "natural"
    created: dict[str, list[torch.nn.Module]] = {"natural": [], "lockstep": []}
    mode_states: dict[str, list[tuple[bool, bool, bool]]] = {
        "natural": [],
        "lockstep": [],
    }
    applied_masks: dict[torch.nn.Module, list[np.ndarray]] = {}
    make_package = s3_probe._make_package
    package_update = s3_probe._package_update

    def capture_package(dataset_name, device):
        module, optimizer = make_package(dataset_name, device)
        created[phase].append(module)
        mode_states[phase].append(
            (
                module.training,
                module.model.training,
                all(
                    layer.training
                    for layer in module.model.modules()
                    if isinstance(layer, torch.nn.Dropout)
                ),
            )
        )
        applied_masks[module] = []
        return module, optimizer

    def capture_package_update(module, optimizer, batch, **kwargs):
        result = package_update(module, optimizer, batch, **kwargs)
        masks = kwargs.get("captured_dropout_masks")
        if masks is None:
            masks = kwargs.get("dropout_masks")
        applied_masks[module].extend(mask.copy() for mask in masks or ())
        return result

    monkeypatch.setattr(s3_probe, "_make_package", capture_package)
    monkeypatch.setattr(s3_probe, "_package_update", capture_package_update)

    def assert_package_phase(name: str) -> None:
        assert created[name]
        assert all(all(state) for state in mode_states[name])
        assert all(
            any(not np.all(mask) for mask in applied_masks[module])
            for module in created[name]
        )

    output = tmp_path / dataset
    output.mkdir()
    natural = _run_natural(dataset, 2, output, 0, tf, torch.device("cpu"))
    assert_package_phase("natural")
    phase = "lockstep"
    lockstep = _run_lockstep(dataset, 2, output, 0, tf, torch.device("cpu"))
    assert_package_phase("lockstep")

    assert natural["updates_per_repeat"] == 2
    assert lockstep["updates_per_phase"] == 2
    assert {"_reference_step", "_package_update"} <= set(checked_entrypoints)
    assert all((output / record).is_file() for record in natural["records"])
    assert all((output / record).is_file() for record in lockstep["records"])
    synchronized_rows = [
        json.loads(line)
        for line in (output / "synchronized.jsonl").read_text().splitlines()
    ]
    assert all(row["task_ids"] for row in synchronized_rows)
    assert all(
        sum(row["task_counts"].values()) == len(row["task_ids"])
        for row in synchronized_rows
    )
    assert all(
        set(row["s2_float64_arbitration_by_group"]) == {"raw", "clipped", "m", "v"}
        for row in synchronized_rows
    )
    assert all("pos_sort_diagnostic" in row for row in synchronized_rows)
    if dataset == "crello":
        rows = [
            json.loads(line)
            for line in (output / "cross-system.jsonl").read_text().splitlines()
        ]
        assert rows[0]["s1_pass"]
        assert all(
            row["s1_max_rel_to_max"] is not None
            and row["s1_comparisons"]
            and row["s1_missing"] == []
            for row in rows
        )
        assert all(
            not any(
                key.startswith("output/")
                and key.removeprefix("output/")
                in {
                    "canvas_height",
                    "canvas_width",
                    "category",
                    "format",
                    "group",
                    "length",
                }
                for key in row["s1_comparison_keys"]
            )
            for row in rows
        )
        assert all(
            row["s1_max_rel_to_max"] is not None
            and row["s1_comparisons"]
            and row["s1_missing"] == []
            for row in synchronized_rows
        )
    if dataset == "rico":
        diagnostic_fields = {
            "position_key_tie_groups_reference",
            "position_key_tie_groups_package",
            "target_sort_orders_agree",
            "prediction_order_mismatches",
            "prediction_tie_order_mismatches",
            "prediction_sort_orders_agree",
            "tie_order_explains_loss_gap",
        }
        assert all(
            diagnostic_fields <= row["pos_sort_diagnostic"].keys()
            for row in synchronized_rows
        )

    sync_output = tmp_path / f"{dataset}-synchronized-only"
    sync_output.mkdir()
    synchronized = _run_synchronized_only(
        dataset, 2, sync_output, 0, tf, torch.device("cpu")
    )
    assert synchronized["phase"] == "synchronized"
    assert synchronized["records"] == ["synchronized.jsonl"]
    assert (sync_output / "synchronized.jsonl").is_file()
    assert not (sync_output / "cross-system.jsonl").exists()
    assert not (sync_output / "noise-floor.jsonl").exists()


def test_s3_s2_arbitration_keeps_zero_gradient_gate_without_fallback() -> None:
    pytest.importorskip("traingen_parity")
    from .run_flex_dm_s3_probe import _s2_arbitration

    state = {
        "raw": {"attention.k_proj.bias": torch.zeros(1)},
        "clipped": {},
        "m": {},
        "v": {},
        "after": {},
    }

    result = _s2_arbitration(
        1,
        None,
        state,
        state,
        {},
        {},
        {},
        {},
        [],
        [],
        torch.device("cpu"),
    )

    assert result == {
        "s2_pass": True,
        "s2_float64_arbitration_max_rel": None,
        "s2_float64_arbitration_pass": None,
        "s2_float64_arbitration_applied": False,
        "s2_float64_arbitration_required": False,
        "s2_float64_arbitration_by_group": {
            group: {"required": False, "max_rel_l2": None, "tensors": {}}
            for group in ("raw", "clipped", "m", "v")
        },
    }


def test_s3_update_two_arbitration_replays_state_batch_and_adam_step(
    monkeypatch,
) -> None:
    pytest.importorskip("traingen_parity")
    from .run_flex_dm_s3_probe import _s2_arbitration
    from . import test_flex_dm_training_s2 as s2

    state = {
        "_before_model_state": {"weight": torch.tensor([3.0])},
        "before_m": {"weight": torch.tensor([0.2])},
        "before_v": {"weight": torch.tensor([0.3])},
        "raw": {"weight": torch.tensor([0.5])},
        "clipped": {"weight": torch.tensor([0.5])},
        "m": {"weight": torch.tensor([0.23])},
        "v": {"weight": torch.tensor([0.29995])},
        "after": {"weight": torch.tensor([2.99])},
    }
    prepared = {
        "inputs": {"tokens": torch.tensor([[1, 2]])},
        "labels": {"tokens": torch.tensor([[1, 2]])},
        "masks": {"tokens": torch.tensor([[True, False]])},
        "tasks": torch.tensor([0, 1]),
    }
    dropout_masks = [np.array([1, 0], dtype=np.int32)]
    calls = []
    trace_updates = {}

    def trace(
        module,
        initial_state,
        inputs,
        labels,
        masks,
        task_ids,
        replay_masks,
        incoming_m,
        incoming_v,
        optimizer_step,
        optimizer,
    ):
        del module, optimizer
        calls.append(
            (
                initial_state,
                inputs,
                labels,
                masks,
                task_ids,
                replay_masks,
                incoming_m,
                incoming_v,
                optimizer_step,
            )
        )
        gradient = torch.tensor([0.5], dtype=torch.float64)
        first, second, update = s2._reference_step(
            gradient,
            incoming_m["weight"],
            incoming_v["weight"],
            step=optimizer_step,
        )
        trace_updates[optimizer_step] = update
        return {
            "raw": {"weight": gradient},
            "clipped": {"weight": gradient},
            "m": {"weight": first},
            "v": {"weight": second},
            "adam_update": {"weight": update},
        }

    monkeypatch.setattr(s2, "_float64_model_trace", trace)

    result = _s2_arbitration(
        2,
        None,
        state,
        state,
        {group: {"weight": 1.0} for group in ("raw", "clipped", "m", "v")},
        {},
        prepared,
        prepared,
        dropout_masks,
        [dropout_masks[0].copy()],
        torch.device("cpu"),
        arbitrate_every_update=True,
    )

    assert result["s2_float64_arbitration_required"] is True
    assert result["s2_float64_arbitration_applied"] is True
    assert len(calls) == 2
    assert calls[0][-1] == calls[1][-1] == 2
    for first, second in zip(calls[0][:5], calls[1][:5], strict=True):
        if isinstance(first, torch.Tensor):
            torch.testing.assert_close(first, second)
        elif isinstance(first, dict):
            assert first.keys() == second.keys()
            for key in first:
                if isinstance(first[key], torch.Tensor):
                    torch.testing.assert_close(first[key], second[key])
                else:
                    assert first[key] == second[key]
    for first, second in zip(calls[0][5], calls[1][5], strict=True):
        np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(calls[0][5][0], dropout_masks[0])
    torch.testing.assert_close(calls[0][6]["weight"], calls[1][6]["weight"])
    torch.testing.assert_close(calls[0][7]["weight"], calls[1][7]["weight"])
    torch.testing.assert_close(calls[0][6]["weight"], torch.tensor([0.2]))
    torch.testing.assert_close(calls[0][7]["weight"], torch.tensor([0.3]))
    _, _, update_at_two = s2._reference_step(
        torch.tensor([0.5]),
        state["before_m"]["weight"],
        state["before_v"]["weight"],
        step=2,
    )
    _, _, update_at_one = s2._reference_step(
        torch.tensor([0.5]),
        state["before_m"]["weight"],
        state["before_v"]["weight"],
        step=1,
    )
    expected_m = torch.tensor([0.23], dtype=torch.float64)
    expected_v = torch.tensor([0.29995], dtype=torch.float64)
    expected_alpha = s2._LEARNING_RATE * (1 - 0.999**2) ** 0.5 / (1 - 0.9**2)
    expected_update = -(expected_m * expected_alpha) / (expected_v.sqrt() + 1e-7)
    torch.testing.assert_close(trace_updates[2], expected_update)
    assert not torch.equal(update_at_two, update_at_one)
    for group in ("raw", "clipped", "m", "v"):
        assert result["s2_float64_arbitration_by_group"][group]["required"] is True
        assert result["s2_float64_arbitration_by_group"][group]["tensors"]["weight"]


def test_s3_lockstep_later_direct_exceedance_is_report_only() -> None:
    pytest.importorskip("traingen_parity")
    from .run_flex_dm_s3_probe import _s2_arbitration

    state = {
        "raw": {"attention.k_proj.bias": torch.zeros(1)},
        "clipped": {},
        "m": {},
        "v": {},
        "after": {},
    }

    result = _s2_arbitration(
        2,
        None,
        state,
        state,
        {"output": {"left": 1.0}},
        {},
        {},
        {},
        [],
        [],
        torch.device("cpu"),
        later_updates_report_only=True,
    )

    assert result["s2_pass"] is None
    assert result["s2_float64_arbitration_required"] is False
    assert result["s2_float64_arbitration_by_group"]["raw"]["required"] is False


def test_s3_synchronized_phase_selector_is_available_for_dry_run(
    tmp_path, monkeypatch, capsys
) -> None:
    pytest.importorskip("traingen_parity")
    from . import run_flex_dm_s3_probe as s3_probe

    output = tmp_path / "synchronized"
    monkeypatch.setenv("PARITY_REQUIRE", "1")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_flex_dm_s3_probe.py",
            "--mode",
            "run",
            "--dataset",
            "rico",
            "--phase",
            "synchronized",
            "--steps",
            "300",
            "--output-dir",
            str(output),
            "--dry-run",
        ],
    )

    s3_probe.main()

    assert json.loads(capsys.readouterr().out)["phase_selector"] == "synchronized"
    assert not output.exists()


def test_s3_lockstep_phase_selector_is_available_for_dry_run(
    tmp_path, monkeypatch, capsys
) -> None:
    pytest.importorskip("traingen_parity")
    from . import run_flex_dm_s3_probe as s3_probe

    output = tmp_path / "lockstep"
    monkeypatch.setenv("PARITY_REQUIRE", "1")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_flex_dm_s3_probe.py",
            "--mode",
            "run",
            "--dataset",
            "rico",
            "--phase",
            "lockstep",
            "--steps",
            "3",
            "--allow-short-run",
            "--output-dir",
            str(output),
            "--dry-run",
        ],
    )

    s3_probe.main()

    summary = json.loads(capsys.readouterr().out)
    assert summary["phase_selector"] == "lockstep"
    assert summary["steps_per_phase"] == 3
    assert summary["max_seconds"] is None
    assert not output.exists()
