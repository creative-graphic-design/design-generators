from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parents[3]
REPRODUCE_SCRIPTS = REPO_ROOT / "models" / "pixel-vae" / "reproduce"
PREREQUISITE_SCRIPT = (
    REPO_ROOT / "models" / "pixel-vae" / "scripts" / "prepare-reproduction.sh"
)
CRELLO_SHA256 = "f6cab2d0c4d888f5082e3b19cfa841c6f483cecdfcbc02a30bc87bd3393cf91e"
CRELLO_BYTES = "2989732284"


@pytest.fixture
def fake_repo(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    repo = tmp_path / "repo"
    fake_bin = tmp_path / "bin"
    repo.mkdir(parents=True)
    fake_bin.mkdir(parents=True)
    reproduce = repo / "models" / "pixel-vae" / "reproduce"
    reproduce.parent.mkdir(parents=True)
    shutil.copytree(REPRODUCE_SCRIPTS, reproduce)
    scripts = repo / "models" / "pixel-vae" / "scripts"
    scripts.mkdir()
    shutil.copy2(PREREQUISITE_SCRIPT, scripts / PREREQUISITE_SCRIPT.name)
    log_path = tmp_path / "calls.jsonl"
    log_path.touch()

    fake_command = fake_bin / "fake-command"
    fake_command.write_text(
        "#!/usr/bin/env python3\n"
        "import json\n"
        "import os\n"
        "import sys\n"
        "from pathlib import Path\n"
        "name = Path(sys.argv[0]).name\n"
        f"log_path = {str(log_path)!r}\n"
        "with open(log_path, 'a', encoding='utf-8') as log:\n"
        "    log.write(json.dumps({'name': name, 'args': sys.argv[1:], 'cwd': os.getcwd(), 'cuda': os.environ.get('CUDA_VISIBLE_DEVICES'), 'tf_onednn': os.environ.get('TF_ENABLE_ONEDNN_OPTS'), 'parity_dir': os.environ.get('PIXELVAE_PARITY_DIR')}) + '\\n')\n"
        "if name == 'curl':\n"
        "    output = Path(sys.argv[sys.argv.index('--output') + 1])\n"
        "    output.write_bytes(b'fixture')\n"
        "elif name == 'stat':\n"
        f"    print({CRELLO_BYTES!r})\n"
        "elif name == 'sha256sum':\n"
        f"    print({CRELLO_SHA256!r} + '  ' + sys.argv[-1])\n"
        "elif name == 'git':\n"
        "    print('0123456789abcdef0123456789abcdef01234567')\n",
        encoding="utf-8",
    )
    fake_command.chmod(0o755)
    for command in ("curl", "stat", "sha256sum", "uv", "bash", "git"):
        (fake_bin / command).symlink_to(fake_command)

    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}{os.pathsep}{env['PATH']}"
    env["PIXELVAE_PARITY_DIR"] = ".cache/pixel-vae/parity/run-test-sha"
    env["CUDA_VISIBLE_DEVICES"] = "caller-device-selection"
    return repo, log_path, env


def read_calls(log_path: Path) -> list[dict[str, object]]:
    return [
        json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()
    ]


def run_wrapper(
    repo: Path, env: dict[str, str], name: str, *args: str
) -> subprocess.CompletedProcess[str]:
    if name == "prepare-reproduction.sh":
        script = repo / "models" / "pixel-vae" / "scripts" / name
    else:
        script = repo / "models" / "pixel-vae" / "reproduce" / name
    return subprocess.run(
        ["/bin/bash", str(script), *args],
        cwd=repo,
        env=env,
        capture_output=True,
        check=False,
        text=True,
    )


@pytest.mark.parametrize(
    ("name", "expected_commands"),
    [
        ("prepare-reproduction.sh", ["git", "uv"]),
        ("get-assets.sh", ["curl", "stat", "sha256sum"]),
        ("check-data.sh", ["uv"]),
        ("convert-checkpoints.sh", ["uv"]),
        ("smoke-test-loading.sh", ["uv", "uv"]),
        ("run-parity-checks.sh", ["git", "bash"]),
    ],
)
def test_wrappers_preserve_caller_cuda_visibility(
    fake_repo: tuple[Path, Path, dict[str, str]],
    name: str,
    expected_commands: list[str],
) -> None:
    repo, log_path, env = fake_repo
    if name == "run-parity-checks.sh":
        env.pop("PIXELVAE_PARITY_DIR")

    result = run_wrapper(repo, env, name)

    assert result.returncode == 0, result.stderr
    calls = read_calls(log_path)
    assert [call["name"] for call in calls] == expected_commands
    assert all(call["cuda"] == "caller-device-selection" for call in calls)
    assert all(call["cwd"] == str(repo) for call in calls)
    if name == "prepare-reproduction.sh":
        assert calls[0]["args"] == [
            "submodule",
            "update",
            "--init",
            "vendor/canvas-vae",
        ]
        assert calls[1]["args"] == [
            "sync",
            "--package",
            "pixel-vae",
            "--extra",
            "vendor",
            "--extra",
            "parity",
        ]
    if name == "run-parity-checks.sh":
        assert calls[0]["args"] == ["rev-parse", "HEAD"]
        assert (
            calls[1]["parity_dir"]
            == ".cache/pixel-vae/parity/run-0123456789abcdef0123456789abcdef01234567"
        )


@pytest.mark.parametrize(
    "name",
    [
        "prepare-reproduction.sh",
        "get-assets.sh",
        "check-data.sh",
        "convert-checkpoints.sh",
        "smoke-test-loading.sh",
        "run-parity-checks.sh",
    ],
)
def test_help_exits_before_external_commands(
    fake_repo: tuple[Path, Path, dict[str, str]], name: str
) -> None:
    repo, log_path, env = fake_repo

    result = run_wrapper(repo, env, name, "--help")

    assert result.returncode == 0
    assert read_calls(log_path) == []


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("prepare-reproduction.sh", ("extra",)),
        ("get-assets.sh", ("extra",)),
        ("check-data.sh", ("extra",)),
        ("convert-checkpoints.sh", ("",)),
        ("convert-checkpoints.sh", ("one", "two")),
        ("smoke-test-loading.sh", ("extra",)),
        ("run-parity-checks.sh", ("extra",)),
    ],
)
def test_wrappers_reject_unsupported_arguments_before_commands(
    fake_repo: tuple[Path, Path, dict[str, str]], name: str, args: tuple[str, ...]
) -> None:
    repo, log_path, env = fake_repo

    result = run_wrapper(repo, env, name, *args)

    assert result.returncode == 2
    assert read_calls(log_path) == []


def test_wrapper_preserves_checkpoint_and_parity_directory_arguments(
    fake_repo: tuple[Path, Path, dict[str, str]],
) -> None:
    repo, log_path, env = fake_repo

    result = run_wrapper(repo, env, "convert-checkpoints.sh", ".cache/local-checkpoint")

    assert result.returncode == 0, result.stderr
    conversion = read_calls(log_path)[0]
    assert (
        conversion["args"]
        == "run --package pixel-vae --extra vendor models/pixel-vae/scripts/convert_original_checkpoint.py --output-dir .cache/pixel-vae/converted --checkpoint .cache/local-checkpoint".split()
    )
    assert conversion["tf_onednn"] == "0"
