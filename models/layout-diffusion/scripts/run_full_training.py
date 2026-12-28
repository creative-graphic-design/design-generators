"""Run and score full RICO25 trainings of this package and of the original code.

Everything runs exactly as one launch manifest says.

``prepare`` writes the manifest without a commit and a launch time. ``launch`` fills in
both, only once. ``train`` and ``evaluate`` run the commands of the manifest. They stop
when the commit, a file, the PyTorch version or the GPU is not what the manifest says.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import layout_diffusion
import torch

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = Path("models") / "layout-diffusion"
CONFIG = PACKAGE / "configs" / "training" / "layout_diffusion_rico25_full.yaml"
EXPORT = PACKAGE / "scripts" / "export_training_checkpoint_samples.py"
CACHE = Path(".cache") / "layout-diffusion"
DATA = CACHE / "original-data"
TOKENS = DATA / "RICO_ltrb_lex"
TOKENIZER = CACHE / "converted" / "layout-diffusion-rico25" / "tokenizer"
LAYOUT_CONFIG = TOKENIZER / "layout_config.json"
ORIGINAL = Path("vendor") / "ms-layout-generation" / "LayoutDiffusion"
REAL_LAYOUTS = ORIGINAL / "data" / "raw_datasets" / "rico" / "pre_processed_20_25"
PREPARED = CACHE / "vendor_run"
PREPARED_CODE = PREPARED / "improved-diffusion"
ORIGINAL_TOKENS = PREPARED / "data" / "processed_datasets" / "RICO_ltrb_lex"
INPUTS = (
    CONFIG,
    LAYOUT_CONFIG,
    *(TOKENS / name for name in ("train.txt", "val.txt", "test.txt", "vocab.json")),
    ORIGINAL / "json2metrics.py",
    ORIGINAL / "eval_src" / "net" / "fid_rico.pth.tar",
    REAL_LAYOUTS / "test.pt",
    REAL_LAYOUTS / "val.pt",
    ORIGINAL_TOKENS / "src1_train.txt",
    ORIGINAL_TOKENS / "src1_valid.txt",
    PREPARED_CODE / "scripts" / "train.py",
)
UPDATES = 175_000
SAMPLES = 3_728
SYSTEMS = ("package", "original")
TRAINING_SEEDS = [102, 103, 104, 105, 106]
SAMPLING_SEEDS = list(range(101, 111))
# Two updates per pass, and a last pass that is not complete, as in the full training.
TRIAL_ARGUMENTS = (
    " --trainer.max_steps=5 --trainer.limit_train_batches=2"
    " --trainer.limit_val_batches=2 --model.init_args.lr_anneal_steps=5"
)
# The command of the original README for RICO25, except for the number of processes.
ORIGINAL_OPTIONS = (
    "--model_arch transformer --modality e2e-tgt --experiment random"
    " --save_interval 50000 --lr 4e-5 --lr_anneal_steps {updates} --batch_size 64"
    " --dropout 0.1 --weight_decay 0.0 --diffusion_steps 200"
    " --noise_schedule gaussian_refine_pow2.5 --use_kl False --learn_sigma False"
    " --aux_loss True --alignment_loss False --rescale_timesteps False"
    " --predict_xstart True --training_mode discrete1 --seq_length 121"
    " --num_channels 128 --padding_mode pad --vocab_size 159 --submit False"
)
ORIGINAL_CHANGES = [
    "One process instead of the two of the README. Each process has its own batch of"
    " 64, so the total batch size is 64, as in this package.",
    "mpi4py is replaced by an object that reports one process.",
    "discrete_diffusion.py, lines 396, 420, 475 and 497: the transition matrices are"
    " on the CPU, so the index is moved there. PyTorch 2 requires this. The values"
    " do not change.",
    "AMLT_DATA_DIR names the data folder, because the script reads '--submit False' as"
    " true and then ignores the folder in --e2e_train.",
    "The working directory is the output folder, so that every run keeps its own log.",
    "PyTorch and the other libraries are those of this package, not PyTorch 1.12.1 and"
    " the versions of the README.",
    "The copy of transformers 4.17.0.dev0 in the original repository is not installed."
    " The model takes only BertEncoder from it. The installed 5.13.0 gives the same"
    " initial weights and outputs, also with dropout (compared on the CPU).",
    "Layouts are generated with the export script of this package from the converted"
    " weights, in batches of 64, because the original script always uses seed 101 and"
    " its README uses batches of 2,000.",
]
MODELS = {
    ("package", "last-step"): "epoch=*-step={updates}.ckpt",
    ("package", "lowest-val-loss"): "lowest-val-loss-epoch=*-step=*.ckpt",
    ("original", "last-step"): "ema_0.9999_{updates:06d}.pt",
}
SCORES = re.compile(
    r"miou: (?P<miou>\S+), overlap: (?P<overlap>\S+), "
    r"align: (?P<alignment>\S+), fid: (?P<fid>\S+)"
)


@dataclasses.dataclass
class Manifest:
    """What will be run, and how it will be scored."""

    source_commit: str | None
    launched_at: str | None
    config: str
    training_seeds: list[int]
    sampling_seeds: list[int]
    train_commands: dict[str, str]
    original_commit: str
    original_changes: list[str]
    original_convert_command: str
    sampling_command: str
    evaluator_command: str
    checkpoint_rule: str
    updates: int
    torch_version: str
    environment: dict[str, str]
    artifacts: dict[str, str]


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(root: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments], cwd=root, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def new_manifest(artifacts: list[Path], *, trial: bool) -> Manifest:
    """Describe the full training, or a trial of a few updates and layouts."""
    updates, samples = (5, 128) if trial else (UPDATES, SAMPLES)
    options = ORIGINAL_OPTIONS.format(updates=updates)
    original_script = (PACKAGE / "scripts" / "original_training.py").as_posix()
    code = sorted(
        path.relative_to(ROOT) for path in (ROOT / PREPARED_CODE).rglob("*.py")
    )
    return Manifest(
        source_commit=None,
        launched_at=None,
        config=CONFIG.as_posix(),
        training_seeds=TRAINING_SEEDS[:1] if trial else TRAINING_SEEDS,
        sampling_seeds=SAMPLING_SEEDS[:1] if trial else SAMPLING_SEEDS,
        train_commands={
            "package": (
                f"traingen fit --config {CONFIG.as_posix()} --seed_everything={{seed}}"
                f" --trainer.default_root_dir={{run}}{TRIAL_ARGUMENTS if trial else ''}"
            ),
            "original": (
                f"python {original_script} train --output {{run}}/checkpoints"
                f" --e2e_train {ORIGINAL_TOKENS.as_posix()} --seed {{seed}} {options}"
            ),
        },
        original_commit=git(ROOT / ORIGINAL, "rev-parse", "HEAD"),
        original_changes=ORIGINAL_CHANGES,
        original_convert_command=(
            f"python {original_script} convert --checkpoint {{checkpoint}}"
            " --output {converted}"
        ),
        sampling_command=(
            f"python {EXPORT.as_posix()} --checkpoint {{checkpoint}} --dataset rico25"
            f" --config {LAYOUT_CONFIG.as_posix()} --data-dir {DATA.as_posix()}"
            f" --output {{samples}} --weights ema --num-samples {samples}"
            " --batch-size 64 --seed {sampling_seed} --device cuda"
        ),
        evaluator_command="python json2metrics.py {samples}",
        checkpoint_rule=(
            f"The averaged weights (EMA) after the last update, {updates}. Package:"
            f" epoch=<epoch>-step={updates}.ckpt. Original: ema_0.9999_{updates:06d}.pt."
            " Not last.ckpt, and not the package model with the lowest validation loss,"
            " which is scored only for comparison."
        ),
        updates=updates,
        torch_version=torch.__version__,
        environment={
            "HF_HUB_OFFLINE": "1",
            "MKL_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "PYTHONHASHSEED": "0",
            "TRANSFORMERS_NO_TORCHVISION": "1",
        },
        artifacts={
            path.as_posix(): sha256(ROOT / path)
            for path in (*INPUTS, *code, *artifacts)
        },
    )


def source_problems(manifest: Manifest, commit: str | None, root: Path) -> list[str]:
    """Return how the worktree differs from the commit and the files to be used."""
    problems = []
    head = git(root, "rev-parse", "HEAD")
    if head != commit:
        problems.append(f"the worktree is at commit {head}, not at {commit}")

    if changes := git(root, "status", "--porcelain"):
        problems.append(f"the worktree has uncommitted changes: {changes}")

    original = git(root / ORIGINAL, "rev-parse", "HEAD")
    if original != manifest.original_commit:
        problems.append(f"the original code is at commit {original}")

    for name, expected in manifest.artifacts.items():
        path = root / name
        if not path.is_file() or sha256(path) != expected:
            problems.append(f"{name} is missing or changed")

    return problems


def runtime_problems(manifest: Manifest) -> list[str]:
    """Return why this Python environment is not the one of the manifest."""
    problems = []
    if torch.__version__ != manifest.torch_version:
        problems.append(f"PyTorch is {torch.__version__}, not {manifest.torch_version}")

    # The export script would silently use the CPU, whose random numbers differ.
    if not torch.cuda.is_available():
        problems.append("PyTorch finds no GPU")

    package = Path(layout_diffusion.__file__).resolve()
    if not package.is_relative_to(ROOT):
        problems.append("layout_diffusion is not installed from this worktree")

    return problems


def stop_on(problems: list[str]) -> None:
    if problems:
        raise SystemExit("NOT STARTED: " + "; ".join(problems))


def write_manifest(path: Path, manifest: Manifest) -> None:
    text = json.dumps(dataclasses.asdict(manifest), indent=2) + "\n"
    path.write_text(text, encoding="utf-8")


def launch(path: Path, manifest: Manifest, commit: str) -> None:
    """Fix the reviewed commit and the launch time, once and before any training."""
    if manifest.source_commit or manifest.launched_at:
        raise SystemExit("NOT STARTED: this manifest was launched before")

    stop_on(source_problems(manifest, commit, ROOT))
    manifest.source_commit = commit
    manifest.launched_at = datetime.now().astimezone().isoformat(timespec="seconds")
    write_manifest(path, manifest)


def run_command(command: str, manifest: Manifest, directory: Path = ROOT) -> str:
    """Run one command of the manifest, show its output and stop if it fails."""
    environment = os.environ | manifest.environment
    environment["PATH"] = (
        f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"
    )
    if directory != ROOT:
        environment["PYTHONPATH"] = os.pathsep.join([".", "eval_src"])

    print("+", command, flush=True)
    lines = []
    with subprocess.Popen(
        shlex.split(command),
        cwd=directory,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as process:
        for line in process.stdout or ():
            print(line, end="", flush=True)
            lines.append(line)

    if process.returncode:
        raise SystemExit(f"FAILED with exit code {process.returncode}: {command}")

    return "".join(lines)


def find_checkpoint(run: Path, system: str, model: str, updates: int) -> Path:
    """Return the one checkpoint that the training wrote for a kind of model."""
    if (system, model) not in MODELS:
        raise SystemExit(f"the {system} has no {model} model")

    pattern = MODELS[system, model].format(updates=updates)
    found = sorted(run.glob(f"**/checkpoints/{pattern}"))
    if len(found) != 1:
        raise SystemExit(f"expected one {model} checkpoint, found {len(found)}")

    return found[0]


def train(manifest: Manifest, run: Path, system: str, seed: int) -> None:
    if run.exists():
        raise SystemExit(f"NOT STARTED: the output folder {run.name} exists")

    run.mkdir(parents=True)
    run_command(manifest.train_commands[system].format(seed=seed, run=run), manifest)
    saved = find_checkpoint(run, system, "last-step", manifest.updates)
    print("saved", saved.name)


def evaluate(
    manifest: Manifest, run: Path, system: str, model: str, sampling_seed: int
) -> dict[str, str | int | float | None]:
    """Generate layouts from one checkpoint and score them with the original script."""
    trained = checkpoint = find_checkpoint(run, system, model, manifest.updates)
    output = run / "evaluation" / f"{model}-sampling-seed-{sampling_seed}"
    output.mkdir(parents=True)
    if system == "original":
        checkpoint = run / "converted.ckpt"
        command = manifest.original_convert_command.format(
            checkpoint=trained, converted=checkpoint
        )
        if not checkpoint.exists():
            run_command(command, manifest)

    samples = output / "samples.json"
    command = manifest.sampling_command.format(
        checkpoint=checkpoint, samples=samples, sampling_seed=sampling_seed
    )
    run_command(command, manifest)
    printed = run_command(
        manifest.evaluator_command.format(samples=samples), manifest, ROOT / ORIGINAL
    )
    match = SCORES.search(printed)
    if match is None:
        raise SystemExit("the evaluator printed no scores")

    result = {
        "source_commit": manifest.source_commit,
        "system": system,
        "run": run.name,
        "model": model,
        "sampling_seed": sampling_seed,
        "checkpoint": trained.name,
        "checkpoint_sha256": sha256(trained),
        "samples_sha256": sha256(samples),
        **{name: float(value) for name, value in match.groupdict().items()},
    }
    (output / "score.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    steps = parser.add_subparsers(dest="step", required=True)
    prepare = steps.add_parser("prepare")
    prepare.add_argument("--artifact", type=Path, action="append", default=[])
    prepare.add_argument("--trial", action="store_true")
    steps.add_parser("launch").add_argument("--commit", required=True)
    training = steps.add_parser("train")
    scoring = steps.add_parser("evaluate")
    for step in (training, scoring):
        step.add_argument("--system", choices=SYSTEMS, required=True)
        step.add_argument("--seed", type=int, required=True)

    scoring.add_argument("--model", default="last-step")
    scoring.add_argument("--sampling-seed", type=int, required=True)
    args = parser.parse_args()
    path = args.manifest.resolve()
    if args.step == "prepare":
        if path.exists():
            raise SystemExit("the manifest exists already")

        path.parent.mkdir(parents=True, exist_ok=True)
        write_manifest(path, new_manifest(args.artifact, trial=args.trial))
        return

    manifest = Manifest(**json.loads(path.read_text(encoding="utf-8")))
    if args.step == "launch":
        launch(path, manifest, args.commit)
        return

    stop_on(
        source_problems(manifest, manifest.source_commit, ROOT)
        + runtime_problems(manifest)
    )
    if args.seed not in manifest.training_seeds:
        raise SystemExit(f"NOT STARTED: training seed {args.seed} is not planned")

    run = path.parent / f"{args.system}-seed-{args.seed}"
    if args.step == "train":
        train(manifest, run, args.system, args.seed)
        return

    if args.sampling_seed not in manifest.sampling_seeds:
        raise SystemExit(f"NOT STARTED: seed {args.sampling_seed} is not planned")

    scores = evaluate(manifest, run, args.system, args.model, args.sampling_seed)
    print(json.dumps(scores))


if __name__ == "__main__":
    main()
