from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
from typing import Final

import pytest


REPOSITORY_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
REPRODUCE_DIR: Final[Path] = REPOSITORY_ROOT / "models" / "ltnet" / "reproduce"
GUIDE_PATH: Final[Path] = REPOSITORY_ROOT / "models" / "ltnet" / "REPRODUCING.md"
SCRIPT_NAMES: Final[list[str]] = [
    "get-assets.sh",
    "generate-references.sh",
    "convert-checkpoints.sh",
    "smoke-test-loading.sh",
    "run-parity-checks.sh",
]
GPU_DEVICE_SCRIPT_NAMES: Final = {"generate-references.sh", "run-parity-checks.sh"}


def test_guide_uses_reproduction_wrappers_in_order() -> None:
    text = GUIDE_PATH.read_text(encoding="utf-8")
    commands = [
        block.partition("\n```")[0].strip() for block in text.split("```bash\n")[1:]
    ]

    assert commands == [
        "bash models/ltnet/reproduce/get-assets.sh",
        'bash models/ltnet/reproduce/generate-references.sh "$GPU_ID"',
        "bash models/ltnet/reproduce/convert-checkpoints.sh",
        "bash models/ltnet/reproduce/smoke-test-loading.sh",
        'bash models/ltnet/reproduce/run-parity-checks.sh "$GPU_ID"',
    ]


@pytest.fixture
def reproduction_checkout(tmp_path: Path) -> tuple[Path, Path, Path]:
    root = tmp_path / "checkout"
    reproduce_dir = root / "models" / "ltnet" / "reproduce"
    reproduce_dir.mkdir(parents=True)
    for script_name in SCRIPT_NAMES:
        shutil.copy2(REPRODUCE_DIR / script_name, reproduce_dir / script_name)

    binary_dir = tmp_path / "bin"
    binary_dir.mkdir()
    log_path = tmp_path / "commands.jsonl"
    for command in ["git", "uv", "curl", "unzip", "mv", "rmdir", "mkdir"]:
        executable = binary_dir / command
        executable.write_text(
            f"""#!/usr/bin/env python3
import json, os, subprocess, sys
command = {command!r}
real_command = {shutil.which(command)!r}
record = {{"command": command, "args": sys.argv[1:], "cwd": os.getcwd(),
          "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}}
with open(os.environ["REPRO_COMMAND_LOG"], "a", encoding="utf-8") as handle:
    handle.write(json.dumps(record) + "\\n")
if command == "mkdir":
    subprocess.run([real_command, *sys.argv[1:]], check=True)
""",
            encoding="utf-8",
        )
        executable.chmod(0o755)

    return root, binary_dir, log_path


def _command(name: str, cwd: Path, arguments: str) -> tuple[str, list[str], str]:
    return name, shlex.split(arguments), str(cwd)


def _reference_arguments(
    dataset: str, config: str, checkpoint: str, data_dir: str
) -> str:
    return (
        "run --package ltnet --extra vendor "
        "--with coloredlogs --with bounding-box --with opencv-python-headless "
        "--with matplotlib --with scikit-image --with scikit-learn --with pycocotools "
        "--with joblib --with tqdm --with tensorboard "
        "models/ltnet/scripts/export_reference.py "
        "--vendor-root vendor/layout-transformer "
        f"--cfg-path {config} --checkpoint-path {checkpoint} "
        f"--data-dir {data_dir} --dataset-name {dataset} "
        f"--sample-indices 0 --output-dir .cache/ltnet/reference/{dataset} --seed 0"
    )


def _conversion_arguments(
    dataset: str, config: str, checkpoint: str, vocab_path: str
) -> str:
    return (
        "run --package ltnet models/ltnet/scripts/convert_original_checkpoint.py "
        f"--checkpoint-path {checkpoint} --cfg-path {config} "
        f"--vocab-path {vocab_path} --dataset-name {dataset} "
        f"--output-dir .cache/ltnet/converted/{dataset}"
    )


def test_scripts_declare_shdoc_headers_and_strict_mode() -> None:
    for script_name in SCRIPT_NAMES:
        lines = (REPRODUCE_DIR / script_name).read_text(encoding="utf-8").splitlines()
        assert lines[0] == "#!/usr/bin/env bash"
        assert lines[1] == f"# @file models/ltnet/reproduce/{script_name}"
        assert lines[2].startswith("# @brief ")
        assert lines[3] == "# @description"
        first_command = next(
            line for line in lines if line.strip() and not line.startswith("#")
        )
        assert first_command == "set -Eeuo pipefail"


def test_wrappers_forward_the_original_commands_and_arguments(
    tmp_path: Path, reproduction_checkout: tuple[Path, Path, Path]
) -> None:
    root, binary_dir, log_path = reproduction_checkout
    reproduce_dir = root / "models" / "ltnet" / "reproduce"
    environment = os.environ | {
        "PATH": f"{binary_dir}{os.pathsep}{os.environ['PATH']}",
        "REPRO_COMMAND_LOG": str(log_path),
        "CUDA_VISIBLE_DEVICES": "4",
    }
    for script_name in SCRIPT_NAMES:
        args = ["4"] if script_name in GPU_DEVICE_SCRIPT_NAMES else []
        env = dict(environment, CUDA_VISIBLE_DEVICES="99") if args else environment
        subprocess.run(
            ["bash", str(reproduce_dir / script_name), *args],
            cwd=tmp_path,
            env=env,
            check=True,
        )

    root_cwd = root
    coco_cwd = root / ".cache" / "ltnet" / "data" / "coco"
    expected = [
        _command("git", root_cwd, "submodule update --init vendor/layout-transformer"),
        _command(
            "uv",
            root_cwd,
            "run --package ltnet --extra download "
            "models/ltnet/scripts/download_weights.py "
            "--output-dir .cache/ltnet/vendor",
        ),
        _command("mkdir", root_cwd, "-p .cache/ltnet/data/coco"),
        _command(
            "curl",
            root_cwd,
            "-L -o .cache/ltnet/data/coco/annotations_trainval2017.zip "
            "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
        ),
        _command(
            "curl",
            root_cwd,
            "-L -o .cache/ltnet/data/coco/stuff_trainval2017.zip "
            "http://calvin.inf.ed.ac.uk/wp-content/uploads/data/cocostuffdataset/stuff_trainval2017.zip",
        ),
        _command(
            "unzip",
            coco_cwd,
            "-o annotations_trainval2017.zip annotations/instances_train2017.json "
            "annotations/instances_val2017.json",
        ),
        _command(
            "unzip",
            coco_cwd,
            "-o stuff_trainval2017.zip stuff_train2017.json stuff_val2017.json",
        ),
        _command(
            "mv",
            coco_cwd,
            "annotations/instances_train2017.json annotations/instances_val2017.json .",
        ),
        _command("rmdir", coco_cwd, "annotations"),
        _command("mkdir", root_cwd, "-p .cache/ltnet/data/vg_msdn/visual_genome"),
        _command(
            "uv",
            root_cwd,
            "run --with gdown gdown "
            "https://drive.google.com/uc?id=1WjetLwwH3CptxACrXnc1NCcccWUVDO76 "
            "-O .cache/ltnet/data/vg_msdn/vg_msdn.zip",
        ),
        _command(
            "unzip",
            root_cwd,
            "-o .cache/ltnet/data/vg_msdn/vg_msdn.zip "
            "-d .cache/ltnet/data/vg_msdn/visual_genome",
        ),
    ]
    for dataset, config, checkpoint, data_dir in [
        (
            "coco",
            "vendor/layout-transformer/configs/coco/coco_seq2seq_v9_ablation_4.yaml",
            ".cache/ltnet/vendor/coco_F_seq2seq_v9_ablation_4/checkpoint_50_0.44139538748348955.pth",
            ".cache/ltnet/data/coco",
        ),
        (
            "vg_msdn",
            "vendor/layout-transformer/configs/vg_msdn/vg_msdn_seq2seq_v24.yaml",
            ".cache/ltnet/vendor/vg_msdn_F_seq2seq_v24/checkpoint_50_0.16316922369277578.pth",
            ".cache/ltnet/data/vg_msdn/visual_genome",
        ),
    ]:
        expected.append(
            _command(
                "uv",
                root_cwd,
                _reference_arguments(dataset, config, checkpoint, data_dir),
            )
        )
    for dataset, config, checkpoint, vocab_path in [
        (
            "coco",
            "vendor/layout-transformer/configs/coco/coco_seq2seq_v9_ablation_4.yaml",
            ".cache/ltnet/vendor/coco_F_seq2seq_v9_ablation_4/checkpoint_50_0.44139538748348955.pth",
            ".cache/ltnet/data/coco/object_pred_id2name.json",
        ),
        (
            "vg_msdn",
            "vendor/layout-transformer/configs/vg_msdn/vg_msdn_seq2seq_v24.yaml",
            ".cache/ltnet/vendor/vg_msdn_F_seq2seq_v24/checkpoint_50_0.16316922369277578.pth",
            ".cache/ltnet/data/vg_msdn/visual_genome/object_pred_id2name.json",
        ),
    ]:
        expected.append(
            _command(
                "uv",
                root_cwd,
                _conversion_arguments(dataset, config, checkpoint, vocab_path),
            )
        )
    expected.extend(
        [
            _command(
                "uv",
                root_cwd,
                "run --package ltnet models/ltnet/scripts/smoke_from_pretrained.py "
                "--path .cache/ltnet/converted/coco "
                "--path .cache/ltnet/converted/vg_msdn",
            ),
            _command(
                "uv",
                root_cwd,
                "run --package ltnet --with pytest pytest models/ltnet/tests/vendor_parity "
                "-m vendor_parity -rs",
            ),
        ]
    )

    records = [
        json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()
    ]
    actual = [(record["command"], record["args"], record["cwd"]) for record in records]
    assert actual == expected
    assert all(record["cuda_visible_devices"] == "4" for record in records)


def test_gpu_device_wrappers_help_and_reject_invalid_arguments(
    reproduction_checkout: tuple[Path, Path, Path],
) -> None:
    root, binary_dir, _ = reproduction_checkout
    environment = {"PATH": f"{binary_dir}{os.pathsep}{os.environ['PATH']}"}
    for script_name in GPU_DEVICE_SCRIPT_NAMES:
        script = root / "models" / "ltnet" / "reproduce" / script_name
        usage = f'Usage: bash models/ltnet/reproduce/{script_name} "$GPU_ID"\n'
        for arguments in (["--help"], [], [""], ["0,1"], ["0", "1"]):
            result = subprocess.run(
                ["bash", str(script), *arguments],
                env=environment,
                capture_output=True,
                text=True,
            )
            assert result.returncode == (0 if arguments == ["--help"] else 2)
            assert result.stdout == (usage if arguments == ["--help"] else "")
