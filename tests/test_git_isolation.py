"""Check that tests and personal settings cannot affect this Git repository."""

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CHECK = REPO_ROOT / "scripts" / "check_git_repository_unchanged.py"


@pytest.mark.parametrize(
    ("command", "returncode"),
    [
        ("git rev-parse HEAD", 0),
        ("exit 5", 5),
        ("git config user.name planted", 1),
        ('cd "$(mktemp -d)" && git init --quiet', 1),
    ],
)
def test_changed_repository_and_failed_command_are_reported(
    command: str, returncode: int
) -> None:
    result = subprocess.run([sys.executable, CHECK, "sh", "-c", command], check=False)

    assert result.returncode == returncode


def test_personal_ignore_file_cannot_hide_lib(tmp_path: Path) -> None:
    ignore = tmp_path / "ignore"
    ignore.write_text("lib/\n", encoding="utf-8")
    command = ["git", "-c", f"core.excludesFile={ignore}", "check-ignore", "--no-index"]

    result = subprocess.run([*command, "lib/new.py"], cwd=REPO_ROOT, check=False)

    assert result.returncode == 1
