from __future__ import annotations

import os
import shutil
import subprocess
import uuid
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
REPRODUCTION_DIRECTORY = REPOSITORY_ROOT / "models" / "tkg-dm" / "reproduce"
SCRATCH_ROOT = REPOSITORY_ROOT / ".cache" / "tkg-dm" / "reproduction-tests"


def _new_scratch_directory() -> Path:
    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    directory = SCRATCH_ROOT / uuid.uuid4().hex
    directory.mkdir()
    return directory


def _write_fake_command(fake_bin: Path, command: str) -> None:
    fake_bin.mkdir(parents=True, exist_ok=True)
    command_path = fake_bin / command
    command_path.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'printf \'%s\\0\' "$@" >> "$COMMAND_LOG"\n'
        "printf '\\0' >> \"$COMMAND_LOG\"\n"
        "printf '%s\\t%s\\t%s\\t%s\\t%s\\t%s\\t%s\\n' "
        '"${CUDA_VISIBLE_DEVICES-}" "${PARITY_REQUIRE-}" '
        '"${TKG_DM_AUTHOR_REPO-}" "${TKG_DM_PARITY_OUTPUT_DIR-}" '
        '"${UV_NO_CONFIG-}" "${UV_EXCLUDE_NEWER-}" "$PWD" '
        '>> "$ENV_LOG"\n',
        encoding="utf-8",
    )
    command_path.chmod(0o755)


def _run_script(
    scratch: Path,
    script_name: str,
    *arguments: str,
    commands: tuple[str, ...],
    cuda_visible_devices: str = "ambient-device",
) -> tuple[subprocess.CompletedProcess[str], list[list[str]], list[list[str]]]:
    fake_bin = scratch / "bin"
    command_log = scratch / "commands.log"
    environment_log = scratch / "environment.log"
    for command in commands:
        _write_fake_command(fake_bin, command)

    environment = os.environ.copy()
    environment.update(
        {
            "COMMAND_LOG": str(command_log),
            "ENV_LOG": str(environment_log),
            "PATH": f"{fake_bin}{os.pathsep}{environment['PATH']}",
            "CUDA_VISIBLE_DEVICES": cuda_visible_devices,
        }
    )
    bash = shutil.which("bash")
    assert bash is not None
    result = subprocess.run(
        [bash, str(REPRODUCTION_DIRECTORY / script_name), *arguments],
        check=False,
        capture_output=True,
        cwd=scratch,
        env=environment,
        text=True,
    )
    command_calls = _read_calls(command_log)
    environment_calls = _read_environment(environment_log)
    return result, command_calls, environment_calls


def _read_calls(path: Path) -> list[list[str]]:
    if not path.exists():
        return []

    return [
        [argument for argument in call.decode().split("\0") if argument]
        for call in path.read_bytes().split(b"\0\0")
        if call
    ]


def _read_environment(path: Path) -> list[list[str]]:
    if not path.exists():
        return []

    return [line.split("\t") for line in path.read_text().splitlines()]


def test_get_assets_checks_out_the_pinned_source_and_creates_cache_paths(
    monkeypatch,
) -> None:
    scratch = _new_scratch_directory()
    author_repo = scratch / "author-reference"
    parity_output_dir = scratch / "parity-output"
    monkeypatch.setenv("TKG_DM_AUTHOR_REPO", str(author_repo))
    monkeypatch.setenv("TKG_DM_PARITY_OUTPUT_DIR", str(parity_output_dir))

    result, command_calls, environment_calls = _run_script(
        scratch,
        "get-assets.sh",
        commands=("git",),
        cuda_visible_devices="caller-value",
    )

    assert result.returncode == 0, result.stderr
    assert command_calls == [
        ["clone", "https://github.com/ryugo417/TKG-DM.git", str(author_repo)],
        [
            "-C",
            str(author_repo),
            "checkout",
            "6dae8837021e4dd2eeea8e53b9ca7c5c8447bd10",
        ],
    ]
    assert environment_calls == [
        [
            "caller-value",
            "",
            str(author_repo),
            str(parity_output_dir),
            "",
            "",
            str(REPOSITORY_ROOT),
        ],
        [
            "caller-value",
            "",
            str(author_repo),
            str(parity_output_dir),
            "",
            "",
            str(REPOSITORY_ROOT),
        ],
    ]
    assert parity_output_dir.is_dir()


def test_reproduction_scripts_default_paths_to_repository_cache(monkeypatch) -> None:
    monkeypatch.delenv("TKG_DM_AUTHOR_REPO", raising=False)
    monkeypatch.delenv("TKG_DM_PARITY_OUTPUT_DIR", raising=False)
    author_repo = ".cache/tkg-dm/author"
    parity_output_dir = ".cache/tkg-dm/parity-output"

    assets_scratch = _new_scratch_directory()
    result, command_calls, _ = _run_script(
        assets_scratch,
        "get-assets.sh",
        commands=("git",),
    )

    assert result.returncode == 0, result.stderr
    assert command_calls[0] == [
        "clone",
        "https://github.com/ryugo417/TKG-DM.git",
        str(author_repo),
    ]
    assert (REPOSITORY_ROOT / parity_output_dir).is_dir()

    parity_scratch = _new_scratch_directory()
    result, _, environment_calls = _run_script(
        parity_scratch,
        "run-parity-checks.sh",
        "0",
        commands=("uv",),
    )

    assert result.returncode == 0, result.stderr
    assert environment_calls[0][2:4] == [str(author_repo), str(parity_output_dir)]


def test_get_assets_help_and_extra_arguments_do_not_call_git() -> None:
    scratch = _new_scratch_directory()
    help_result, help_calls, _ = _run_script(
        scratch,
        "get-assets.sh",
        "--help",
        commands=("git",),
    )
    assert help_result.returncode == 0
    assert "usage:" in help_result.stdout
    assert ".cache/tkg-dm/author" in help_result.stdout
    assert ".cache/tkg-dm/parity-output" in help_result.stdout
    assert help_calls == []

    invalid_result, invalid_calls, _ = _run_script(
        scratch,
        "get-assets.sh",
        "unexpected",
        commands=("git",),
    )
    assert invalid_result.returncode == 2
    assert invalid_calls == []


def test_parity_wrapper_sets_device_and_preserves_both_test_commands(
    monkeypatch,
) -> None:
    scratch = _new_scratch_directory()
    author_repo = str(scratch / "author-reference")
    parity_output_dir = str(scratch / "parity-output")
    monkeypatch.setenv("TKG_DM_AUTHOR_REPO", author_repo)
    monkeypatch.setenv("TKG_DM_PARITY_OUTPUT_DIR", parity_output_dir)

    result, command_calls, environment_calls = _run_script(
        scratch,
        "run-parity-checks.sh",
        "3",
        commands=("uv",),
        cuda_visible_devices="different-ambient-value",
    )

    assert result.returncode == 0, result.stderr
    assert command_calls == [
        [
            "run",
            "--package",
            "tkg-dm",
            "--with",
            "pytest",
            "--locked",
            "pytest",
            "models/tkg-dm/tests/vendor_parity/test_tkg_dm_parity.py",
            "-s",
        ],
        [
            "run",
            "--package",
            "tkg-dm",
            "--with",
            "pytest",
            "--with",
            "pytest-cov",
            "--locked",
            "pytest",
            "models/tkg-dm/tests",
            "-m",
            "not vendor_parity and not integration",
            "--cov=tkg_dm",
            "--cov-report=term-missing",
            "--cov-fail-under=90",
        ],
    ]
    assert environment_calls == [
        [
            "3",
            "1",
            author_repo,
            parity_output_dir,
            "1",
            "7 days",
            str(REPOSITORY_ROOT),
        ],
        [
            "3",
            "1",
            author_repo,
            parity_output_dir,
            "1",
            "7 days",
            str(REPOSITORY_ROOT),
        ],
    ]


def test_parity_wrapper_rejects_invalid_gpu_arguments_before_uv() -> None:
    invalid_arguments = ((), ("",), ("0,1",), ("0", "1"))
    for arguments in invalid_arguments:
        scratch = _new_scratch_directory()
        result, command_calls, _ = _run_script(
            scratch,
            "run-parity-checks.sh",
            *arguments,
            commands=("uv",),
        )
        assert result.returncode == 2
        assert command_calls == []


def test_parity_wrapper_help_does_not_call_uv() -> None:
    scratch = _new_scratch_directory()
    result, command_calls, _ = _run_script(
        scratch,
        "run-parity-checks.sh",
        "--help",
        commands=("uv",),
    )

    assert result.returncode == 0
    assert "GPU_ID" in result.stdout
    assert command_calls == []
