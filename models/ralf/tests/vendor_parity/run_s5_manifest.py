from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[4]


def _git_head(root: Path) -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode:
        raise RuntimeError(f"could not read checkout HEAD: {completed.stderr.strip()}")
    return completed.stdout.strip()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _label(path: Path, root: Path = ROOT) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        cache_value = os.environ.get("RALF_CACHE_DIR")
        if cache_value is None:
            raise ValueError(f"artifact is outside the repository: {path}") from None
        return (
            "$RALF_CACHE_DIR/"
            + resolved.relative_to(Path(cache_value).resolve()).as_posix()
        )


def _build(
    config: Path,
    artifacts: list[Path],
    evaluator: str,
    checkpoint: str,
    *,
    root: Path = ROOT,
    head: Callable[[Path], str] = _git_head,
    hash_file: Callable[[Path], str] = _sha256,
) -> dict[str, object]:
    config = config.resolve()
    config_label = config.relative_to(root).as_posix()
    files = {config_label: hash_file(config)}
    for artifact in artifacts:
        artifact = artifact.resolve()
        if not artifact.is_file():
            raise ValueError(f"pre-launch artifact is not a file: {artifact}")
        files[_label(artifact, root)] = hash_file(artifact)
    return {
        "source_commit": head(root),
        "config": config_label,
        "evaluator_command": evaluator,
        "checkpoint_rule": checkpoint,
        "launched_at": datetime.now(timezone.utc).isoformat(),
        "artifacts": files,
    }


def _cpu_smoke() -> None:
    with TemporaryDirectory() as temporary:
        output = Path(temporary) / "manifest.json"
        config = ROOT / "models" / "ralf" / "configs" / "training" / "cgl-label-s5.yaml"
        artifact = ROOT / "docs" / "training-reproduction.md"
        payload = _build(config, [artifact], "eval --smoke", "final top-k")
        output.write_text(json.dumps(payload), encoding="utf-8")
        saved = json.loads(output.read_text(encoding="utf-8"))
        assert saved["source_commit"] == _git_head(ROOT)
        assert saved["artifacts"][saved["config"]] == _sha256(config)
        assert saved["artifacts"][_label(artifact)] == _sha256(artifact)
        assert datetime.fromisoformat(saved["launched_at"]).utcoffset() is not None
    print("CPU_SMOKE PASS manifest fields, artifact hashes, and timezone")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write a RALF full-run launch manifest."
    )
    parser.add_argument("--cpu-smoke", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--artifact", action="append", type=Path, default=[])
    parser.add_argument("--evaluator-command")
    parser.add_argument("--checkpoint-rule")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.cpu_smoke:
        _cpu_smoke()
        return
    if not all(
        (
            args.config,
            args.artifact,
            args.evaluator_command,
            args.checkpoint_rule,
            args.output,
        )
    ):
        parser.error(
            "config, one or more artifacts, evaluator command, checkpoint rule, and output are required"
        )
    from rebuild_training_manifests import sha256
    from run_training_stages import ROOT as stage_root, _git_head as stage_git_head

    payload = _build(
        args.config,
        args.artifact,
        args.evaluator_command,
        args.checkpoint_rule,
        root=stage_root,
        head=stage_git_head,
        hash_file=sha256,
    )
    output = args.output if args.output.is_absolute() else stage_root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(output.relative_to(stage_root).as_posix())


if __name__ == "__main__":
    main()
