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
# Qualitative sampling criteria; the protocol sets no duration or numeric cutoff.
# See docs/training-reproduction.md:167.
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


def _process_tree_cpu_samples(
    root_pid: int, previous: dict[int, tuple[int, float]]
) -> tuple[list[dict[str, object]], dict[int, tuple[int, float]]]:
    samples: list[dict[str, object]] = []
    current: dict[int, tuple[int, float]] = {}
    pending = [root_pid]
    now = time.monotonic()
    ticks_per_second = os.sysconf("SC_CLK_TCK")
    timestamp = datetime.now(UTC).isoformat()
    while pending:
        pid = pending.pop()
        proc = Path(os.sep) / "proc" / str(pid)
        try:
            stat = (proc / "stat").read_text(encoding="utf-8")
            children = (proc / "task" / str(pid) / "children").read_text(
                encoding="utf-8"
            )
        except FileNotFoundError:
            continue
        process_name, fields_text = stat[stat.find("(") + 1 :].rsplit(")", 1)
        fields = fields_text.split()
        parent_pid = int(fields[1])
        ticks = int(fields[11]) + int(fields[12])
        prior = previous.get(pid)
        elapsed = now - prior[1] if prior is not None else 0.0
        cpu_cores = (
            (ticks - prior[0]) / ticks_per_second / elapsed
            if prior is not None and elapsed > 0 and ticks >= prior[0]
            else None
        )
        samples.append(
            {
                "process_cpu_timestamp": timestamp,
                "process_pid": pid,
                "process_parent_pid": parent_pid,
                "process_name": process_name,
                "process_cpu_cores": cpu_cores,
            }
        )
        current[pid] = (ticks, now)
        pending.extend(int(value) for value in children.split())
    return samples, current


def _signal_process_group(process_group: int, signal_number: int) -> None:
    try:
        os.killpg(process_group, signal_number)
    except ProcessLookupError:
        pass


def _process_group_exists(process_group: int) -> bool:
    try:
        os.killpg(process_group, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _child_environment(gpu_index: int | None, *, cpu_smoke: bool) -> dict[str, str]:
    environment = os.environ.copy()
    if cpu_smoke:
        environment["CUDA_VISIBLE_DEVICES"] = ""
    elif gpu_index is None:
        raise ValueError("a production probe requires a GPU index")
    else:
        environment["CUDA_VISIBLE_DEVICES"] = str(gpu_index)

    return environment


def _run(
    command: list[str],
    *,
    output: Path,
    duration: float,
    gpu_index: int | None,
    data_root: Path | None,
    cpu_smoke: bool,
) -> dict[str, object]:
    environment = _child_environment(gpu_index, cpu_smoke=cpu_smoke)
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        env=environment,
        stdout=(output / "stdout.log").open("w"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    rows: list[tuple[dict[str, object], list[dict[str, object]]]] = []
    previous_cpu: dict[int, tuple[int, float]] = {}
    started = time.monotonic()
    try:
        while process.poll() is None and time.monotonic() - started < duration:
            cpu_samples, previous_cpu = _process_tree_cpu_samples(
                process.pid, previous_cpu
            )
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
            rows.append((gpu, cpu_samples))
            time.sleep(min(1.0, max(0.0, duration - (time.monotonic() - started))))
    finally:
        if process.poll() is None:
            _signal_process_group(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                _signal_process_group(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    _signal_process_group(process.pid, signal.SIGKILL)
                    process.wait()
        process.wait()
        if _process_group_exists(process.pid):
            _signal_process_group(process.pid, signal.SIGTERM)
            deadline = time.monotonic() + 5
            while _process_group_exists(process.pid) and time.monotonic() < deadline:
                time.sleep(0.1)
            if _process_group_exists(process.pid):
                _signal_process_group(process.pid, signal.SIGKILL)

    with (output / "telemetry.csv").open("w", encoding="utf-8", newline="") as stream:
        columns = [
            "gpu_timestamp",
            "gpu_utilization_percent",
            "board_power_watts",
            "board_power_limit_watts",
            "process_cpu_timestamp",
            "process_pid",
            "process_parent_pid",
            "process_name",
            "process_cpu_cores",
        ]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for gpu, cpu_samples in rows:
            writer.writerows({**gpu, **sample} for sample in cpu_samples)

    return {
        "run_kind": "cpu_smoke" if cpu_smoke else "production_probe",
        "gate_eligible": not cpu_smoke,
        "duration_seconds": duration,
        "gpu_index": gpu_index,
        "child_cuda_visible_devices": environment.get("CUDA_VISIBLE_DEVICES"),
        "data_root": None if data_root is None else str(data_root),
        "sample_count": len(rows),
        "process_sample_count": sum(len(samples) for _, samples in rows),
        "criteria": CRITERIA,
        "command": command,
        "exit_code": process.returncode,
        "child_pid": process.pid,
        "child_reaped": process.returncode is not None,
        "process_group_reaped": not _process_group_exists(process.pid),
        "telemetry_artifact": "telemetry.csv",
        "stdout_artifact": "stdout.log",
    }


def _data_root(args: argparse.Namespace) -> Path:
    environment_value = os.environ.get("RALF_DATA_ROOT")
    if args.data_root is not None:
        data_root = args.data_root
    elif environment_value is not None:
        data_root = Path(environment_value)
    else:
        data_root = args.cache_dir / "dataset"
    if not data_root.is_absolute():
        raise ValueError("RALF_DATA_ROOT or --data-root must be absolute")

    return data_root


def _production_command(
    args: argparse.Namespace, output: Path, data_root: Path
) -> list[str]:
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
        f"--data.init_args.data_root={data_root}",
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
    parser.add_argument("--data-root", type=Path)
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
    if args.cache_dir is not None and not args.cache_dir.is_absolute():
        parser.error("--cache-dir must be absolute")
    if args.data_root is not None and not args.data_root.is_absolute():
        parser.error("--data-root must be absolute")
    if args.output_dir is not None and not args.output_dir.is_absolute():
        parser.error("--output-dir must be absolute")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output = (args.output_dir or DEFAULT_OUTPUT_ROOT / stamp).resolve()
    if output.exists():
        raise SystemExit(f"refusing to overwrite {output}")
    output.mkdir(parents=True)
    if args.cpu_smoke:
        data_root = None
        command = [
            sys.executable,
            "-c",
            f"import time; time.sleep({args.duration_seconds + 0.5!r})",
        ]
    else:
        data_root = _data_root(args)
        command = _production_command(args, output, data_root)
    result = _run(
        command,
        output=output,
        duration=args.duration_seconds,
        gpu_index=args.gpu_index,
        data_root=data_root,
        cpu_smoke=args.cpu_smoke,
    )
    (output / "result.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
