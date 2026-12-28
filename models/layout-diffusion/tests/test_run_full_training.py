"""Check that a full training starts only from the commit and files of its manifest."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest
import torch

pytest.importorskip("lightning")

pytestmark = pytest.mark.training

SCRIPTS = Path("models") / "layout-diffusion" / "scripts"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def script() -> ModuleType:
    return _load("run_full_training")


@pytest.fixture
def worktree(
    script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Create a repository that holds every input of the manifest."""
    for path in script.INPUTS:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(path.name)

    script.git(tmp_path, "init", "--quiet")
    _commit(script, tmp_path)
    monkeypatch.setattr(script, "ROOT", tmp_path)
    return tmp_path


def _commit(script: ModuleType, root: Path) -> None:
    script.git(root, "add", "--all")
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    script.git(root, *identity, "commit", "--quiet", "--allow-empty", "--message=x")


def _changed_config(script: ModuleType, root: Path) -> None:
    (root / script.CONFIG).write_text("max_steps: 1")


def _committed_config(script: ModuleType, root: Path) -> None:
    _changed_config(script, root)
    _commit(script, root)


def _changed_original_code(script: ModuleType, root: Path) -> None:
    (root / script.PREPARED_CODE / "scripts" / "train.py").write_text("other")


def _missing_data(script: ModuleType, root: Path) -> None:
    (root / script.TOKENS / "train.txt").unlink()


def test_launch_accepts_the_reviewed_commit_only_once(
    script: ModuleType, worktree: Path
) -> None:
    path = worktree.parent / "manifest.json"
    head = script.git(worktree, "rev-parse", "HEAD")
    manifest = script.new_manifest([], trial=False)
    # Without a launch, no training can start.
    assert script.source_problems(manifest, manifest.source_commit, worktree)
    with pytest.raises(SystemExit, match="not at " + "0" * 40):
        script.launch(path, manifest, "0" * 40)

    assert not path.exists()
    script.launch(path, manifest, head)
    assert script.source_problems(manifest, manifest.source_commit, worktree) == []
    with pytest.raises(SystemExit, match="launched before"):
        script.launch(path, manifest, head)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_commit, "the worktree is at commit"),
        (_changed_config, "layout_diffusion_rico25_full.yaml is missing or changed"),
        (_committed_config, "layout_diffusion_rico25_full.yaml is missing or changed"),
        (_changed_original_code, "scripts/train.py is missing or changed"),
        (_missing_data, "train.txt is missing or changed"),
    ],
)
def test_other_sources_are_reported(
    script: ModuleType,
    worktree: Path,
    change: Callable[[ModuleType, Path], None],
    message: str,
) -> None:
    manifest = script.new_manifest([], trial=False)
    head = script.git(worktree, "rev-parse", "HEAD")
    change(script, worktree)
    problems = script.source_problems(manifest, head, worktree)
    assert any(message in problem for problem in problems)


def test_a_failed_command_stops_the_script(script: ModuleType, worktree: Path) -> None:
    del worktree
    manifest = script.new_manifest([], trial=True)
    with pytest.raises(SystemExit, match="exit code 3"):
        script.run_command("python -c 'raise SystemExit(3)'", manifest, script.ROOT)


def test_only_the_model_of_the_last_update_is_the_last_step_model(
    script: ModuleType, tmp_path: Path
) -> None:
    folder = tmp_path / "lightning_logs" / "version_0" / "checkpoints"
    folder.mkdir(parents=True)
    names = ["last.ckpt", "epoch=352-step=174735.ckpt", "model175000.pt"]
    names += ["lowest-val-loss-epoch=9-step=4950.ckpt", "ema_0.9999_150000.pt"]
    for name in names:
        (folder / name).touch()

    for system, name in (
        ("package", "epoch=353-step=175000.ckpt"),
        ("original", "ema_0.9999_175000.pt"),
    ):
        arguments = (tmp_path, system, "last-step", script.UPDATES)
        with pytest.raises(SystemExit, match="found 0"):
            script.find_checkpoint(*arguments)

        (folder / name).touch()
        assert script.find_checkpoint(*arguments) == folder / name

    with pytest.raises(SystemExit, match="original has no lowest-val-loss model"):
        script.find_checkpoint(tmp_path, "original", "lowest-val-loss", 5)


def test_the_original_is_trained_with_the_command_of_the_loss_comparison(
    script: ModuleType, worktree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    del worktree
    monkeypatch.syspath_prepend(Path(__file__).parent / "vendor_parity")
    entry_points = importlib.import_module("training_entry_points")
    command = script.new_manifest([], trial=False).train_commands["original"].split()
    assert command[-len(entry_points.ORIGINAL_ARGUMENTS) :] == list(
        entry_points.ORIGINAL_ARGUMENTS
    )


def test_conversion_keeps_the_averaged_weights_of_the_original(tmp_path: Path) -> None:
    original, converted = tmp_path / "ema_0.9999_000005.pt", tmp_path / "converted.ckpt"
    torch.save(
        {"word_embedding.weight": torch.ones(2), "position_ids": torch.zeros(1)},
        original,
    )
    _load("original_training").convert(original, converted)
    weights = torch.load(converted)["layout_diffusion_ema_state_dict"]
    assert weights.keys() == {"word_embedding.weight"}
    assert torch.equal(weights["word_embedding.weight"], torch.ones(2))
