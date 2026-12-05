import json
import os
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[3]
SCRIPT_DIR = ROOT / "models" / "layout-vae" / "reproduce"
REPRODUCTION_SCRIPTS = [
    "get-assets.sh",
    "generate-references.sh",
    "convert-checkpoints.sh",
    "smoke-test-loading.sh",
    "run-parity-checks.sh",
]


def _fake_command(binary_dir: Path, command: str) -> None:
    executable = binary_dir / command
    executable.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "record = {\n"
        f"    'command': {command!r},\n"
        "    'cwd': os.getcwd(),\n"
        "    'args': sys.argv[1:],\n"
        "    'environment': {\n"
        "        name: os.environ.get(name)\n"
        "        for name in ('CUDA_VISIBLE_DEVICES', 'LAYOUT_VAE_REFERENCE_DIR', "
        "'LAYOUT_VAE_CONVERTED_DIR', 'LAYOUT_VAE_SOURCE_ROOT', 'PARITY_REQUIRE')\n"
        "    },\n"
        "}\n"
        "with open(os.environ['REPRO_COMMAND_LOG'], 'a', encoding='utf-8') as handle:\n"
        "    handle.write(json.dumps(record) + '\\n')\n",
        encoding="utf-8",
    )
    executable.chmod(0o755)


def _run_script(
    script_name: str,
    args: list[str],
    *,
    tmp_path: Path,
    binary_dir: Path,
    log_path: Path,
    extra_environment: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PATH"] = f"{binary_dir}{os.pathsep}{env['PATH']}"
    env["REPRO_COMMAND_LOG"] = str(log_path)
    if extra_environment is not None:
        env.update(extra_environment)

    return subprocess.run(
        ["bash", str(SCRIPT_DIR / script_name), *args],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        check=False,
        text=True,
    )


@pytest.fixture
def fake_commands(tmp_path: Path) -> tuple[Path, Path]:
    binary_dir = tmp_path / "bin"
    binary_dir.mkdir()
    log_path = tmp_path / "commands.jsonl"
    _fake_command(binary_dir, "git")
    _fake_command(binary_dir, "uv")
    return binary_dir, log_path


@pytest.mark.parametrize("script_name", REPRODUCTION_SCRIPTS)
def test_help_exits_before_running_commands(
    script_name: str, tmp_path: Path, fake_commands: tuple[Path, Path]
) -> None:
    binary_dir, log_path = fake_commands
    result = _run_script(
        script_name,
        ["--help"],
        tmp_path=tmp_path,
        binary_dir=binary_dir,
        log_path=log_path,
    )

    assert result.returncode == 0
    assert result.stdout.startswith(
        f"usage: bash models/layout-vae/reproduce/{script_name}"
    )
    assert not log_path.exists()


@pytest.mark.parametrize("script_name", REPRODUCTION_SCRIPTS)
def test_scripts_declare_headers_and_strict_mode(script_name: str) -> None:
    lines = (SCRIPT_DIR / script_name).read_text(encoding="utf-8").splitlines()

    assert lines[0] == "#!/usr/bin/env bash"
    assert lines[1] == f"# @file models/layout-vae/reproduce/{script_name}"
    assert lines[2].startswith("# @brief ")
    assert lines[3] == "# @description"
    first_command = next(
        line for line in lines if line.strip() and not line.startswith("#")
    )
    assert first_command == "set -Eeuo pipefail"


def test_wrappers_preserve_commands_and_paths(
    tmp_path: Path, fake_commands: tuple[Path, Path]
) -> None:
    binary_dir, log_path = fake_commands
    source_root = tmp_path / "source checkout"
    source_root.mkdir()
    source_environment = {"LAYOUT_VAE_SOURCE_ROOT": str(source_root)}
    python_smoke = (
        "from layout_vae import LayoutVAEPipeline; "
        "pipe = LayoutVAEPipeline.from_pretrained("
        '".cache/layout-vae/converted/layout-vae-publaynet"); '
        'out = pipe(labels=[["text", "figure"]], seed=0); '
        "print(out.bbox.shape, out.labels.shape, out.mask.shape)"
    )
    cases = [
        (
            "get-assets.sh",
            [],
            "git",
            ["submodule", "update", "--init", "vendor/layout-generation-baselines"],
            {},
        ),
        (
            "generate-references.sh",
            [],
            "uv",
            [
                "run",
                "--package",
                "layout-vae",
                "models/layout-vae/scripts/save_reference_outputs.py",
                "--source-root",
                str(source_root),
                "--output-dir",
                ".cache/layout-vae/reference",
            ],
            source_environment,
        ),
        (
            "convert-checkpoints.sh",
            [],
            "uv",
            [
                "run",
                "--package",
                "layout-vae",
                "models/layout-vae/scripts/convert_original_checkpoint.py",
                "--source-root",
                str(source_root),
                "--output-dir",
                ".cache/layout-vae/converted/layout-vae-publaynet",
            ],
            source_environment,
        ),
        (
            "smoke-test-loading.sh",
            [],
            "uv",
            [
                "run",
                "--package",
                "layout-vae",
                "python",
                "-c",
                python_smoke,
            ],
            {},
        ),
        (
            "run-parity-checks.sh",
            [],
            "uv",
            [
                "run",
                "--package",
                "layout-vae",
                "pytest",
                "models/layout-vae/tests/vendor_parity",
                "-m",
                "vendor_parity",
            ],
            {
                "LAYOUT_VAE_REFERENCE_DIR": ".cache/layout-vae/reference",
                "LAYOUT_VAE_CONVERTED_DIR": ".cache/layout-vae/converted/layout-vae-publaynet",
                "LAYOUT_VAE_SOURCE_ROOT": str(source_root),
                "PARITY_REQUIRE": "1",
            },
        ),
    ]

    for script_name, args, command, expected_args, expected_env in cases:
        result = _run_script(
            script_name,
            args,
            tmp_path=tmp_path,
            binary_dir=binary_dir,
            log_path=log_path,
            extra_environment=source_environment,
        )
        assert result.returncode == 0, result.stderr

    records = [
        json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == len(cases)
    for record, (script_name, _, command, expected_args, expected_env) in zip(
        records, cases, strict=True
    ):
        assert record["command"] == command, script_name
        assert record["cwd"] == str(ROOT), script_name
        assert record["args"] == expected_args, script_name
        assert record["environment"]["CUDA_VISIBLE_DEVICES"] == "", script_name
        for name, value in expected_env.items():
            assert record["environment"][name] == value, script_name
