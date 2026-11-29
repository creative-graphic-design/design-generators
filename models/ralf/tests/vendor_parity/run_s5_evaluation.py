#!/usr/bin/env python3
"""Run one CGL label seed through the original score evaluator.

CPU smoke runs the same command shape against a local evaluator stub. It does
not create predictions, load model weights, or claim evaluation evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import cast

ROOT = Path(__file__).resolve().parents[4]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _label(path: Path, *, smoke_root: Path | None = None) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        pass

    if smoke_root is not None and resolved.is_relative_to(smoke_root.resolve()):
        return f"<cpu-smoke>/{resolved.relative_to(smoke_root.resolve()).as_posix()}"

    for name in ("RALF_CACHE_DIR", "RALF_DATA_ROOT"):
        value = os.environ.get(name)
        if value is not None:
            try:
                return (
                    f"${name}/{resolved.relative_to(Path(value).resolve()).as_posix()}"
                )
            except ValueError:
                continue

    raise ValueError(
        f"path is outside the repository and configured data roots: {path}"
    )


def _absolute(path: Path, name: str) -> Path:
    if not path.is_absolute():
        raise ValueError(f"{name} must be an absolute path")
    return path


def _score_average(path: Path, *, smoke: bool) -> dict[str, float]:
    if smoke:
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload.get("average", {}).get("test", {})
    else:
        sys.path.insert(0, str(ROOT / "models" / "ralf" / "tests" / "vendor_parity"))
        from run_condition_parity import score_average

        values = score_average(path)
    if not isinstance(values, Mapping) or not values:
        raise ValueError(f"score file has no average.test values: {path}")
    scores = {str(name): float(value) for name, value in values.items()}
    if not all(math.isfinite(value) for value in scores.values()):
        raise ValueError(f"score file has a non-finite value: {path}")
    return scores


def _smoke_script() -> str:
    return "\n".join(
        (
            "import argparse, json",
            "from pathlib import Path",
            "p = argparse.ArgumentParser()",
            "p.add_argument('--input-dir')",
            "p.add_argument('--fid-weight-dir')",
            "p.add_argument('--save-score-dir')",
            "p.add_argument('--dataset-path')",
            "p.add_argument('--run-on-local', action='store_true')",
            "p.add_argument('--batch-size', type=int, required=True)",
            "a = p.parse_args()",
            "if not a.run_on_local or a.batch_size != 32: raise SystemExit(2)",
            "Path(a.save_score_dir).mkdir(parents=True, exist_ok=True)",
            "data = {'average': {'test': {'validity': 1.0}}}",
            "Path(a.input_dir, 'scores_all.yaml').write_text(json.dumps(data))",
        )
    )


def _run(args: argparse.Namespace) -> dict[str, object]:
    smoke_root: Path | None = None
    if args.cpu_smoke:
        if os.environ.get("CUDA_VISIBLE_DEVICES") not in {"", None}:
            raise RuntimeError("--cpu-smoke requires CUDA to be hidden")
        root = args.output_dir / "cpu-smoke"
        smoke_root = root
        input_dir = root / "predictions"
        fid_dir = root / "fidnet"
        dataset_dir = root / "dataset"
        script_path = root / "eval.py"
        checkpoint = root / "checkpoint.pt"
        for path in (input_dir, fid_dir, dataset_dir):
            path.mkdir(parents=True, exist_ok=True)
        (input_dir / "test_0.pkl").write_bytes(b"smoke")
        checkpoint.write_bytes(b"smoke checkpoint")
        script_path.write_text(_smoke_script(), encoding="utf-8")
        python = sys.executable
    else:
        input_dir = _absolute(args.input_dir, "--input-dir")
        fid_dir = _absolute(args.fid_weight_dir, "--fid-weight-dir")
        dataset_dir = _absolute(args.dataset_path, "--dataset-path")
        script_path = _absolute(args.eval_script, "--eval-script")
        checkpoint = _absolute(args.checkpoint, "--checkpoint")
        python = str(_absolute(cast(Path, args.runtime_python), "--runtime-python"))
        for path, name in (
            (input_dir, "prediction directory"),
            (fid_dir, "FID weight directory"),
            (dataset_dir, "dataset directory"),
            (script_path, "vendor eval.py"),
            (checkpoint, "checkpoint"),
        ):
            if not path.exists():
                raise FileNotFoundError(f"{name} does not exist: {path}")
        if not (input_dir / "scores_all.yaml").exists() and not any(
            input_dir.glob("test_*.pkl")
        ):
            raise ValueError("prediction directory has no original test outputs")

    score_dir = args.output_dir / "scores"
    score_dir.mkdir(parents=True, exist_ok=True)
    score_path = input_dir / "scores_all.yaml"
    command = [
        python,
        "-u",
        str(script_path),
        "--input-dir",
        str(input_dir),
        "--fid-weight-dir",
        str(fid_dir),
        "--save-score-dir",
        str(score_dir),
        "--dataset-path",
        str(dataset_dir),
        "--run-on-local",
        "--batch-size",
        "32",
    ]
    environment = os.environ.copy()
    environment["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    if args.cpu_smoke:
        environment["CUDA_VISIBLE_DEVICES"] = ""
    score_path.unlink(missing_ok=True)
    subprocess.run(command, cwd=args.output_dir, env=environment, check=True)
    if not score_path.is_file():
        raise RuntimeError("the original evaluator did not write scores_all.yaml")
    scores = _score_average(score_path, smoke=args.cpu_smoke)
    return {
        "status": "CPU_SMOKE" if args.cpu_smoke else "SCORED",
        "gate_eligible": not args.cpu_smoke,
        "system": args.system,
        "seed": args.seed,
        "checkpoint": _label(checkpoint, smoke_root=smoke_root),
        "checkpoint_sha256": _sha256(checkpoint),
        "input_dir": _label(input_dir, smoke_root=smoke_root),
        "fid_weight_dir": _label(fid_dir, smoke_root=smoke_root),
        "dataset_path": _label(dataset_dir, smoke_root=smoke_root),
        "eval_script": _label(script_path, smoke_root=smoke_root),
        "evaluator_command": shlex.join(command),
        "scores_file": _label(score_path, smoke_root=smoke_root),
        "scores_sha256": _sha256(score_path),
        "score_metrics": scores,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=("package", "vendor"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--fid-weight-dir", type=Path)
    parser.add_argument("--dataset-path", type=Path)
    parser.add_argument("--eval-script", type=Path)
    parser.add_argument(
        "--runtime-python",
        type=Path,
        help="Audited evaluator interpreter; required for a real evaluation.",
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--cpu-smoke", action="store_true")
    args = parser.parse_args()
    if not args.output_dir.is_absolute():
        parser.error("--output-dir must be an absolute path")

    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if not args.cpu_smoke and any(
        value is None
        for value in (
            args.input_dir,
            args.fid_weight_dir,
            args.dataset_path,
            args.eval_script,
            args.runtime_python,
            args.checkpoint,
        )
    ):
        parser.error("real evaluation requires input, evaluator, and checkpoint paths")
    if args.cpu_smoke and any(
        value is not None
        for value in (
            args.input_dir,
            args.fid_weight_dir,
            args.dataset_path,
            args.eval_script,
        )
    ):
        parser.error("--cpu-smoke creates its own local evaluator fixture")
    return args


def main() -> int:
    args = _parse_args()
    result = _run(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.output_dir / "evaluation.json"
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"result": str(result_path), "status": result["status"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
