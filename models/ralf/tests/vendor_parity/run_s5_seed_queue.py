from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast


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


def _run_queue(
    manifest: Mapping[str, object],
    runs: Sequence[Mapping[str, object]],
    output_root: Path,
    root: Path = ROOT,
    *,
    head: Callable[[Path], str] = _git_head,
    launch: Callable[..., object] = subprocess.run,
) -> None:
    expected = manifest.get("source_commit")
    actual = head(root)
    # Reject the pinned-source mismatch before creating output or launching work.
    # See the manifest requirement in docs/training-reproduction.md:34.
    if not isinstance(expected, str) or actual != expected:
        raise RuntimeError(
            f"source commit mismatch: manifest={expected!r} checkout={actual}"
        )
    output_base = output_root if output_root.is_absolute() else root / output_root
    output_base = output_base.resolve()
    config = manifest.get("config")
    prepared: list[tuple[Path, Path, list[str], str, int]] = []
    destinations: set[Path] = set()
    for run in runs:
        output = run.get("output_dir")
        command = run.get("command")
        system = run.get("system")
        seed = run.get("seed")
        if (
            run.get("config") != config
            or not isinstance(output, str)
            or not isinstance(command, list)
            or not command
            or not all(isinstance(arg, str) for arg in command)
            or not isinstance(system, str)
            or not system
            or type(seed) is not int
        ):
            raise ValueError(
                "each run needs system, seed, matching config, command, and output_dir"
            )
        directory = Path(output)
        if directory.is_absolute() or ".." in directory.parts:
            raise ValueError("output_dir must be repository-relative")
        destination = (output_base / directory).resolve()
        if (
            not destination.is_relative_to(output_base)
            or destination in destinations
            or destination.exists()
        ):
            raise ValueError(
                f"output_dir escapes output root, repeats, or already exists: {output}"
            )
        destinations.add(destination)
        output_relative = destination.relative_to(output_base)
        prepared.append(
            (destination, output_relative, cast(list[str], command), system, seed)
        )
    if not prepared:
        raise ValueError("the run queue is empty")
    for destination, output_relative, command, system, seed in prepared:
        destination.mkdir(parents=True)
        launch(command, cwd=root, check=True)
        print(f"completed {system} seed {seed}: {output_relative.as_posix()}")


def _cpu_smoke() -> None:
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        (root / "config.yaml").write_text("smoke\n", encoding="utf-8")
        manifest = {"source_commit": "live", "config": "config.yaml"}
        marker = (
            "import sys; from pathlib import Path; Path(sys.argv[1]).write_text('ok')"
        )
        run = {
            "system": "package",
            "seed": 1,
            "config": "config.yaml",
            "output_dir": "package/seed-1",
            "command": [
                sys.executable,
                "-c",
                marker,
                str(root / "outputs" / "package" / "seed-1" / "done"),
            ],
        }
        output_root = root / "outputs"
        launched: list[object] = []
        stale = dict(manifest, source_commit="stale")
        try:
            _run_queue(
                stale,
                [run],
                output_root,
                root,
                head=lambda _: "live",
                launch=lambda *args, **kwargs: launched.append(args),
            )
        except RuntimeError as error:
            assert "source commit mismatch" in str(error)
        else:
            raise AssertionError("stale source was accepted")
        assert not output_root.exists() and not launched
        _run_queue(manifest, [run], output_root, root, head=lambda _: "live")
        assert (output_root / "package" / "seed-1" / "done").read_text(
            encoding="utf-8"
        ) == "ok"
    print("CPU_SMOKE PASS mismatch has no effects; matched queue completes")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run source-pinned RALF seed commands sequentially."
    )
    parser.add_argument("--cpu-smoke", action="store_true")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    if args.cpu_smoke:
        _cpu_smoke()
        return
    if args.manifest is None or args.runs is None or args.output_root is None:
        parser.error("manifest, runs, and output-root are required")
    from run_training_stages import ROOT as stage_root, _git_head as stage_git_head

    manifest = cast(
        dict[str, object], json.loads(args.manifest.read_text(encoding="utf-8"))
    )
    queue = cast(dict[str, object], json.loads(args.runs.read_text(encoding="utf-8")))
    entries = cast(list[Mapping[str, object]], queue["runs"])
    _run_queue(
        manifest,
        entries,
        args.output_root,
        root=stage_root,
        head=stage_git_head,
    )


if __name__ == "__main__":
    main()
