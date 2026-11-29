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


def _checkpoint_inputs(tmp_path, *, strict=True, mismatched=False):
    checkpoint = tmp_path / "ours-exp-ft" / "checkpoints" / "best.ckpt"
    checkpoint.parent.mkdir(parents=True)
    (checkpoint.parent / "best.ckpt.index").write_bytes(b"index")
    (checkpoint.parent / "best.ckpt.data-00000-of-00001").write_bytes(b"weights")
    converted = tmp_path / "converted"
    converted.mkdir()
    (converted / "model.safetensors").write_bytes(b"converted weights")
    digest = hashlib.sha256()
    for path in sorted(checkpoint.parent.glob("best.ckpt*")):
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
    source_hash = digest.hexdigest()
    if mismatched:
        source_hash = "0" * 64 if source_hash != "0" * 64 else "1" * 64
    (converted / "conversion_report.json").write_text(
        json.dumps({"strict": strict, "source_checkpoint_sha256": source_hash}),
        encoding="utf-8",
    )
    return checkpoint, converted


def test_checkpoint_provenance_rejects_mismatched_source_hash(
    monkeypatch, tmp_path
) -> None:
    runner = _runner(monkeypatch)
    checkpoint, converted = _checkpoint_inputs(tmp_path, mismatched=True)

    with pytest.raises(RuntimeError, match="source checkpoint hash differs"):
        runner["_checkpoint_provenance"](checkpoint, converted)


def test_checkpoint_provenance_rejects_non_strict_conversion(
    monkeypatch, tmp_path
) -> None:
    runner = _runner(monkeypatch)
    checkpoint, converted = _checkpoint_inputs(tmp_path, strict=False)

    with pytest.raises(RuntimeError, match="conversion report is not strict"):
        runner["_checkpoint_provenance"](checkpoint, converted)


def test_checkpoint_provenance_records_matching_checkpoint_hashes(
    monkeypatch, tmp_path
) -> None:
    runner = _runner(monkeypatch)
    checkpoint, converted = _checkpoint_inputs(tmp_path)

    result = runner["_checkpoint_provenance"](checkpoint, converted)

    assert (
        result["original_best_checkpoint_sha256"]
        == result["conversion_report_source_checkpoint_sha256"]
    )
    assert (
        result["package_model_safetensors_sha256"]
        == hashlib.sha256(b"converted weights").hexdigest()
    )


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


def test_production_wiring_records_effective_checkpoint_and_validation(
    monkeypatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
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
    assert original["validation_cadence"] == {
        "configured_validation_freq": 10,
        "effective_validation_freq_by_dataset": {"crello": 10, "rico": 9},
    }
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
                "checkpoint_provenance": {
                    "original_best_checkpoint_path": "/assets/ours-exp-ft/checkpoints/best.ckpt",
                    "original_best_checkpoint_sha256": "a" * 64,
                    "package_model_safetensors_sha256": "c" * 64,
                    "conversion_report_source_checkpoint_sha256": "a" * 64,
                    "conversion_report_strict": True,
                },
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

    pilot_manifest["decision_eligible"] = True
    pilot_manifest["checkpoint_provenance"]["original_best_checkpoint_sha256"] = (
        "b" * 64
    )
    pilot_manifest["checkpoint_provenance"][
        "conversion_report_source_checkpoint_sha256"
    ] = "b" * 64
    pilot_manifest_path.write_text(json.dumps(pilot_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="source checkpoint differs"):
        analyzer_globals["_analyze_dataset"](root, "crello")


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
        "checkpoint_provenance": {
            "original_best_checkpoint_path": "/assets/ours-exp-ft/checkpoints/best.ckpt",
            "original_best_checkpoint_sha256": "a" * 64,
            "package_model_safetensors_sha256": "c" * 64,
            "conversion_report_source_checkpoint_sha256": "a" * 64,
            "conversion_report_strict": True,
        },
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    objective_path.write_bytes(
        objective_payload.replace(b'"objective": 0.0', b'"objective": 1.0', 1)
    )

    with pytest.raises(ValueError, match="objective record differs from its manifest"):
        analyzer["_load_run"](tmp_path / "runs", "crello", "package", 0)


def test_original_epoch_reader_loads_tensor_events_from_train_directory(
    monkeypatch, tmp_path
) -> None:
    pytest.importorskip("tensorboard")
    from tensorboard.compat.proto import event_pb2, summary_pb2, tensor_pb2, types_pb2
    from tensorboard.summary.writer.event_file_writer import EventFileWriter

    test_dir = Path(__file__).parent
    monkeypatch.syspath_prepend(str(test_dir))
    analyzer = run_path(str(test_dir / "analyze_flex_dm_loss_envelope.py"))
    log_dir = tmp_path / "logs"
    train_dir = log_dir / "train"
    train_dir.mkdir(parents=True)
    writer = EventFileWriter(str(train_dir))
    for step, loss in enumerate((2.5, 1.25)):
        value = tensor_pb2.TensorProto(
            dtype=types_pb2.DT_FLOAT,
            float_val=[loss],
        )
        writer.add_event(
            event_pb2.Event(
                wall_time=float(step + 1),
                step=step,
                summary=summary_pb2.Summary(
                    value=[summary_pb2.Summary.Value(tag="epoch_loss", tensor=value)]
                ),
            )
        )
    writer.flush()
    writer.close()

    losses, steps = analyzer["_read_original_epoch_losses"](log_dir, 2)

    assert losses == [2.5, 1.25]
    assert steps == [0, 1]
