"""Measure one production RALF CGL label run against GPU-bound criteria."""

from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUTPUT_ROOT = (
    ROOT / ".cache" / "ralf" / "training-reproduction" / "cgl" / "label" / "gpu-bound"
)
CRITERIA = "Review timestamped samples for sustained GPU utilization, board power near the device limit, and current-process CPU well below one saturated core. These are qualitative criteria; the protocol sets no numeric cutoffs."


def _gpu_sample(gpu_index: int) -> dict[str, object]:
    completed = subprocess.run(
        [
            "nvidia-smi",
            f"--id={gpu_index}",
            "--query-gpu=timestamp,utilization.gpu,power.draw,power.limit",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    row = next(csv.reader([completed.stdout.strip()], skipinitialspace=True))
    if len(row) != 4 or any(value.strip() == "-" for value in row):
        raise RuntimeError("nvidia-smi did not return all requested GPU metrics")

    return {
        "gpu_timestamp": row[0].strip(),
        "gpu_utilization_percent": float(row[1]),
        "board_power_watts": float(row[2]),
        "board_power_limit_watts": float(row[3]),
    }


def _process_cpu_sample(
    pid: int, previous: tuple[int, float] | None
) -> tuple[dict[str, object], tuple[int, float]]:
    fields = (
        (Path(os.sep) / "proc" / str(pid) / "stat")
        .read_text()
        .rsplit(")", 1)[1]
        .split()
    )
    ticks = int(fields[11]) + int(fields[12])
    now = time.monotonic()
    cpu_cores = (
        None
        if previous is None
        else (ticks - previous[0]) / os.sysconf("SC_CLK_TCK") / (now - previous[1])
    )
    return {
        "process_cpu_timestamp": datetime.now(UTC).isoformat(),
        "process_cpu_cores": cpu_cores,
    }, (ticks, now)


def _run(
    command: list[str],
    *,
    output: Path,
    duration: float,
    gpu_index: int | None,
    cpu_smoke: bool,
) -> dict[str, object]:
    environment = os.environ.copy()
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        env=environment,
        stdout=(output / "stdout.log").open("w"),
        stderr=subprocess.STDOUT,
    )
    rows: list[dict[str, object]] = []
    previous_cpu = None
    started = time.monotonic()
    try:
        while process.poll() is None and time.monotonic() - started < duration:
            cpu, previous_cpu = _process_cpu_sample(process.pid, previous_cpu)
            gpu = (
                {
                    "gpu_timestamp": datetime.now(UTC).isoformat(),
                    "gpu_utilization_percent": None,
                    "board_power_watts": None,
                    "board_power_limit_watts": None,
                }
                if cpu_smoke
                else _gpu_sample(gpu_index if gpu_index is not None else 0)
            )
            rows.append({**gpu, **cpu})
            time.sleep(min(1.0, max(0.0, duration - (time.monotonic() - started))))
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait()
        process.wait()

    with (output / "telemetry.csv").open("w", encoding="utf-8", newline="") as stream:
        columns = [
            "gpu_timestamp",
            "gpu_utilization_percent",
            "board_power_watts",
            "board_power_limit_watts",
            "process_cpu_timestamp",
            "process_cpu_cores",
        ]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    return {
        "run_kind": "cpu_smoke" if cpu_smoke else "production_probe",
        "gate_eligible": not cpu_smoke,
        "duration_seconds": duration,
        "gpu_index": gpu_index,
        "sample_count": len(rows),
        "criteria": CRITERIA,
        "command": command,
        "exit_code": process.returncode,
        "child_pid": process.pid,
        "child_reaped": process.returncode is not None,
        "telemetry_artifact": "telemetry.csv",
        "stdout_artifact": "stdout.log",
    }


def _production_command(args: argparse.Namespace, output: Path) -> list[str]:
    cache = args.cache_dir.resolve()
    weights = cache / "PRECOMPUTED_WEIGHT_DIR"
    retrieval = weights / "retrieval_indexes"
    return [
        "uv",
        "run",
        "--active",
        "--no-sync",
        "--package",
        "ralf",
        "--extra",
        "training",
        "traingen",
        "fit",
        "--config",
        str(ROOT / "models" / "ralf" / "configs" / "training" / "cgl-label-s5.yaml"),
        f"--seed_everything={args.seed}",
        "--trainer.devices=1",
        f"--trainer.default_root_dir={output / 'production-run'}",
        "--trainer.enable_progress_bar=false",
        f"--model.init_args.config.init_args.resnet_weights_path={weights / 'resnet50_a1_0-14fe96d1.pth'}",
        f"--model.init_args.config.init_args.fidnet_weights_path={weights / 'fidnet' / 'cgl' / 'model_best.pth.tar'}",
        f"--data.init_args.config.init_args.resnet_weights_path={weights / 'resnet50_a1_0-14fe96d1.pth'}",
        f"--data.init_args.config.init_args.fidnet_weights_path={weights / 'fidnet' / 'cgl' / 'model_best.pth.tar'}",
        f"--data.init_args.data_root={cache / 'dataset'}",
        f"--data.init_args.retrieval_index_path={retrieval / 'cgl_train_dreamsim_wo_head_table_between_dataset_indexes_top_k32.pt'}",
        f"--data.init_args.validation_retrieval_index_path={retrieval / 'cgl_val_dreamsim_wo_head_table_between_dataset_indexes_top_k32.pt'}",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--duration-seconds",
        type=float,
        required=True,
        help="Required observation window; the protocol defines no default duration or numeric cutoffs. "
        + CRITERIA,
    )
    parser.add_argument("--gpu-index", type=int)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--cpu-smoke",
        action="store_true",
        help="Exercise sampling and report writing with a short local process and no GPU.",
    )
    args = parser.parse_args()
    if args.duration_seconds <= 0:
        parser.error("--duration-seconds must be positive")
    if not args.cpu_smoke and (args.gpu_index is None or args.cache_dir is None):
        parser.error("--gpu-index and --cache-dir are required for a production probe")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output = (args.output_dir or DEFAULT_OUTPUT_ROOT / stamp).resolve()
    if output.exists():
        raise SystemExit(f"refusing to overwrite {output}")
    output.mkdir(parents=True)
    command = (
        [
            sys.executable,
            "-c",
            f"import time; time.sleep({args.duration_seconds + 0.5!r})",
        ]
        if args.cpu_smoke
        else _production_command(args, output)
    )
    result = _run(
        command,
        output=output,
        duration=args.duration_seconds,
        gpu_index=args.gpu_index,
        cpu_smoke=args.cpu_smoke,
    )
    (output / "result.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
