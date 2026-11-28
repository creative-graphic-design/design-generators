"""Focused checks for production loss-envelope tooling."""

import hashlib
import json
from pathlib import Path
from runpy import run_path
import subprocess
from types import ModuleType, SimpleNamespace

import pytest


def _helpers():
    return run_path(str(Path(__file__).with_name("loss_envelope.py")))


def _runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    namespace = run_path(str(Path(__file__).with_name("run_flex_dm_loss_stream.py")))
    return namespace["_run_provenance"].__globals__


def test_epoch_means_match_running_mean_over_each_epoch() -> None:
    epoch_means = _helpers()["epoch_means"]

    assert epoch_means([1.0, 3.0, 4.0, 8.0], 2) == [2.0, 6.0]


def test_epoch_means_reject_partial_epochs() -> None:
    epoch_means = _helpers()["epoch_means"]

    with pytest.raises(ValueError, match="complete epochs"):
        epoch_means([1.0, 3.0, 4.0], 2)


def test_batch_id_check_fails_closed_on_reordering() -> None:
    assert_batch_ids = _helpers()["assert_batch_ids"]

    with pytest.raises(AssertionError, match="optimizer update 2"):
        assert_batch_ids([4, 5, 6], [4, 6, 5], 2)


def test_short_envelope_input_is_rejected() -> None:
    compare = _helpers()["compare_loss_envelope"]
    original = {seed: [float(seed), float(seed + 1)] for seed in range(3)}
    package = {seed: [float(seed)] * 146 for seed in range(3)}

    with pytest.raises(ValueError, match="must have 21 epoch losses"):
        compare(original, package, "crello")


def test_full_crello_counts_produce_passing_envelope() -> None:
    compare = _helpers()["compare_loss_envelope"]
    original = {seed: [float(seed)] * 21 for seed in range(3)}
    package = {seed: [float(seed)] * 1533 for seed in range(3)}

    result = compare(original, package, "crello")

    assert result["required_epochs"] == 21
    assert result["required_updates"] == 1533
    assert result["aligned_points_per_run"] == 21
    assert result["original_run_medians"] == {0: 0.0, 1: 1.0, 2: 2.0}
    assert result["package_run_medians"] == {0: 0.0, 1: 1.0, 2: 2.0}
    assert (result["a"], result["b"], result["w"]) == (0.0, 2.0, 2.0)
    assert (result["lower_bound"], result["upper_bound"]) == (-2.0, 4.0)
    assert result["package_summary"] == 1.0
    assert result["passed"] is True


def test_run_cli_marks_pilots_and_rejects_wrong_decision_count() -> None:
    eligible = _helpers()["decision_eligible"]
    counts = _helpers()["required_counts"]

    assert eligible("crello", 50) is False
    assert eligible("rico", 1584) is True
    assert counts("rico") == {
        "epochs": 9,
        "updates": 1584,
        "updates_per_epoch": 176,
    }
    with pytest.raises(ValueError, match="exactly 1533 updates"):
        eligible("crello", 1500)


def test_dirty_run_provenance_is_rejected(monkeypatch, tmp_path) -> None:
    runner = _runner(monkeypatch)
    commands = iter(
        [
            ["git", "rev-parse", "--show-toplevel"],
            ["git", "rev-parse", "HEAD"],
            ["git", "status", "--porcelain", "--untracked-files=all"],
        ]
    )
    outputs = iter((str(tmp_path) + "\n", "a" * 40 + "\n", "?? dirty.py\n"))

    def git_run(command, **kwargs):
        assert command == next(commands)
        assert kwargs["cwd"] == tmp_path
        return SimpleNamespace(stdout=next(outputs))

    monkeypatch.setattr(subprocess, "run", git_run)

    with pytest.raises(RuntimeError, match="requires a clean git worktree"):
        runner["_run_provenance"](tmp_path)


def test_import_paths_are_checked_before_training_entrypoint(
    monkeypatch, tmp_path
) -> None:
    runner = _runner(monkeypatch)
    calls = []
    final_paths = {
        "flex_dm": str(tmp_path / "models" / "flex_dm.py"),
        "traingen.lightning": str(tmp_path / "lib" / "traingen" / "lightning.py"),
    }
    path_sets = iter(({"flex_dm": final_paths["flex_dm"]}, final_paths))
    monkeypatch.setitem(
        runner,
        "_loaded_package_module_paths",
        lambda root: calls.append("paths") or next(path_sets),
    )

    paths = runner["_checked_entrypoint"](tmp_path, lambda: calls.append("training"))

    assert calls == ["paths", "training", "paths"]
    assert paths == final_paths


def test_production_wiring_records_effective_checkpoint_and_validation() -> None:
    runner = run_path(str(Path(__file__).with_name("run_flex_dm_loss_stream.py")))
    original = runner["_production_wiring"]("original")
    package = runner["_production_wiring"](
        "package",
        {
            "checkpoint": {
                "type": "lightning.pytorch.callbacks.ModelCheckpoint",
                "monitor": None,
                "mode": "min",
                "source": "Lightning Trainer default callback",
            },
            "validation_cadence": {"check_val_every_n_epoch": 1},
        },
    )

    assert original["checkpoint"]["monitor"] == "val_total_score"
    assert original["checkpoint"]["mode"] == "max"
    assert original["validation_cadence"] == {"check_val_every_n_epoch": 10}
    assert package["checkpoint"]["monitor"] is None
    assert package["checkpoint"]["mode"] == "min"
    assert package["validation_cadence"] == {"check_val_every_n_epoch": 1}


def test_invalid_import_path_stops_before_training_entrypoint(
    monkeypatch, tmp_path
) -> None:
    runner = _runner(monkeypatch)
    calls = []

    def reject_paths(root):
        raise RuntimeError("package module resolves outside git worktree")

    monkeypatch.setitem(runner, "_loaded_package_module_paths", reject_paths)
    with pytest.raises(RuntimeError, match="outside git worktree"):
        runner["_checked_entrypoint"](tmp_path, lambda: calls.append("training"))

    assert calls == []


def test_lazy_import_outside_worktree_is_rejected_after_entrypoint(
    monkeypatch, tmp_path
) -> None:
    runner = _runner(monkeypatch)
    capture = run_path(str(Path(__file__).with_name("capture_flex_dm_training_s4.py")))
    loaded = {"flex_dm": ModuleType("flex_dm")}
    loaded["flex_dm"].__file__ = str(tmp_path / "models" / "flex_dm.py")
    scans = []

    def scan_modules(root):
        scans.append(None)
        return capture["_package_module_paths"](root, loaded)

    def import_lazy_package_module():
        lazy = ModuleType("traingen.lazy")
        lazy.__file__ = str(tmp_path.parent / "outside" / "traingen" / "lazy.py")
        loaded["traingen.lazy"] = lazy

    monkeypatch.setitem(runner, "_loaded_package_module_paths", scan_modules)
    with pytest.raises(RuntimeError, match="traingen.lazy.*outside git worktree"):
        runner["_checked_entrypoint"](tmp_path, import_lazy_package_module)

    assert len(scans) == 2


def test_lazy_import_outside_worktree_is_rejected_before_first_step(
    monkeypatch, tmp_path
) -> None:
    runner = _runner(monkeypatch)
    capture = run_path(str(Path(__file__).with_name("capture_flex_dm_training_s4.py")))
    loaded = {"flex_dm": ModuleType("flex_dm")}
    loaded["flex_dm"].__file__ = str(tmp_path / "models" / "flex_dm.py")
    lazy = ModuleType("traingen.lazy")
    lazy.__file__ = str(tmp_path.parent / "outside" / "traingen" / "lazy.py")
    loaded["traingen.lazy"] = lazy
    monkeypatch.setitem(
        runner,
        "_loaded_package_module_paths",
        lambda root: capture["_package_module_paths"](root, loaded),
    )

    with pytest.raises(RuntimeError, match="traingen.lazy.*outside git worktree"):
        runner["_check_before_first_step"](tmp_path, 0)


def test_package_launcher_uses_locked_workspace_training_extra(
    monkeypatch, tmp_path
) -> None:
    runner = _runner(monkeypatch)
    calls = []
    args = SimpleNamespace(
        dataset="rico",
        seed=2,
        updates=50,
        asset_dir="/assets",
        stream_dir=tmp_path / "stream",
        output_dir=tmp_path / "run",
    )
    monkeypatch.setitem(runner, "_ROOT", tmp_path)
    monkeypatch.setitem(
        runner,
        "subprocess",
        SimpleNamespace(run=lambda command, **kwargs: calls.append((command, kwargs))),
    )

    runner["_launch_package_workspace"](args)

    command, options = calls[0]
    assert command[:7] == [
        "uv",
        "run",
        "--locked",
        "--no-sync",
        "--package",
        "flex-dm",
        "--extra",
    ]
    assert command[7] == "training"
    assert command[-1] == "--workspace-package-worker"
    assert options == {"cwd": tmp_path, "check": True}


def test_analysis_builds_full_artifact_from_synthetic_runs(
    monkeypatch, tmp_path
) -> None:
    test_dir = Path(__file__).parent
    monkeypatch.syspath_prepend(str(test_dir))
    analyzer = run_path(str(test_dir / "analyze_flex_dm_loss_envelope.py"))
    counts = _helpers()["required_counts"]("crello")
    root = tmp_path / "runs"
    ids_payload = "{}\n" * counts["updates"]
    ids_digest = hashlib.sha256(ids_payload.encode()).hexdigest()
    wiring = {
        "original": {
            "logger": {"type": "test logger"},
            "checkpoint": {"monitor": "val_total_score", "mode": "max"},
            "validation_cadence": {"check_val_every_n_epoch": 10},
            "scheduler": "none",
        },
        "package": {
            "logger": {"type": "test logger"},
            "checkpoint": {"monitor": None, "mode": "min"},
            "validation_cadence": {"check_val_every_n_epoch": 1},
            "scheduler": "none",
        },
    }
    analyzer_globals = analyzer["_analyze_dataset"].__globals__
    monkeypatch.setitem(
        analyzer_globals,
        "_read_original_epoch_losses",
        lambda log_dir, expected: ([0.0] * expected, list(range(expected))),
    )

    for system in ("original", "package"):
        for seed in (0, 1, 2):
            run_dir = root / "crello" / system / f"seed-{seed}"
            run_dir.mkdir(parents=True)
            (run_dir / "update-sample-ids.jsonl").write_text(
                ids_payload, encoding="utf-8"
            )
            manifest = {
                "status": "passed",
                "system": system,
                "dataset": "crello",
                "seed": seed,
                "git_worktree_clean": True,
                "decision_eligible": True,
                "updates": counts["updates"],
                "recorded_update_count": counts["updates"],
                "required_counts": counts,
                "git_top_level": str(tmp_path),
                "git_head_sha": "a" * 40,
                "package_module_paths": {"flex_dm": str(tmp_path / "flex_dm.py")},
                "update_sample_ids_sha256": ids_digest,
                "s4_stream_sha256": f"{seed:064x}",
                "production_wiring": wiring[system],
                "tf32_settings": {"test": True},
            }
            if system == "package":
                manifest["recorded_objective_count"] = counts["updates"]
                objective_payload = "".join(
                    json.dumps({"update": update, "objective": 0.0}) + "\n"
                    for update in range(1, counts["updates"] + 1)
                )
                (run_dir / "update-objectives.jsonl").write_text(
                    objective_payload, encoding="utf-8"
                )
                manifest["update_objectives_sha256"] = hashlib.sha256(
                    objective_payload.encode()
                ).hexdigest()
            (run_dir / "manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )

    result = analyzer_globals["_analyze_dataset"](root, "crello")

    assert result["envelope"]["passed"] is True
    assert result["envelope"]["aligned_points_per_run"] == 21
    assert set(result["production_wiring"]) == {"original", "package"}
    assert result["production_wiring"]["original"]["checkpoint"] == {
        "monitor": "val_total_score",
        "mode": "max",
    }
    assert result["production_wiring"]["original"]["validation_cadence"] == {
        "check_val_every_n_epoch": 10
    }
    assert result["production_wiring"]["package"]["checkpoint"] == {
        "monitor": None,
        "mode": "min",
    }
    assert result["production_wiring"]["package"]["validation_cadence"] == {
        "check_val_every_n_epoch": 1
    }
    assert result["source_revision"] == "a" * 40

    pilot_manifest_path = root / "crello" / "package" / "seed-0" / "manifest.json"
    pilot_manifest = json.loads(pilot_manifest_path.read_text(encoding="utf-8"))
    pilot_manifest["decision_eligible"] = False
    pilot_manifest_path.write_text(json.dumps(pilot_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="not a clean, full-count decision run"):
        analyzer_globals["_load_run"](root, "crello", "package", 0)


def test_analysis_rejects_tampered_package_objectives(monkeypatch, tmp_path) -> None:
    test_dir = Path(__file__).parent
    monkeypatch.syspath_prepend(str(test_dir))
    analyzer = run_path(str(test_dir / "analyze_flex_dm_loss_envelope.py"))
    counts = _helpers()["required_counts"]("crello")
    run_dir = tmp_path / "runs" / "crello" / "package" / "seed-0"
    run_dir.mkdir(parents=True)
    ids_payload = b"{}\n" * counts["updates"]
    objective_payload = "".join(
        json.dumps({"update": update, "objective": 0.0}) + "\n"
        for update in range(1, counts["updates"] + 1)
    ).encode()
    (run_dir / "update-sample-ids.jsonl").write_bytes(ids_payload)
    objective_path = run_dir / "update-objectives.jsonl"
    objective_path.write_bytes(objective_payload)
    manifest = {
        "status": "passed",
        "system": "package",
        "dataset": "crello",
        "seed": 0,
        "git_worktree_clean": True,
        "decision_eligible": True,
        "updates": counts["updates"],
        "recorded_update_count": counts["updates"],
        "recorded_objective_count": counts["updates"],
        "required_counts": counts,
        "git_top_level": str(tmp_path),
        "package_module_paths": {"flex_dm": str(tmp_path / "flex_dm.py")},
        "update_sample_ids_sha256": hashlib.sha256(ids_payload).hexdigest(),
        "update_objectives_sha256": hashlib.sha256(objective_payload).hexdigest(),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    objective_path.write_bytes(
        objective_payload.replace(b'"objective": 0.0', b'"objective": 1.0', 1)
    )

    with pytest.raises(ValueError, match="objective record differs from its manifest"):
        analyzer["_load_run"](tmp_path / "runs", "crello", "package", 0)
