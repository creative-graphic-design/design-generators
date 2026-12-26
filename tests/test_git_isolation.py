from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "git_test",
    [
        "tests/test_semantic_blank_lines_check.py"
        "::test_checker_rejects_adding_fresh_violation_to_committed_baseline",
        "tests/test_committed_paths_check.py"
        "::test_check_committed_paths_rejects_tracked_host_paths",
    ],
)
def test_git_tests_leave_the_inherited_repository_unchanged(
    tmp_path: Path, git_test: str
) -> None:
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True)
    git_directory = tmp_path / ".git"
    config = (git_directory / "config").read_text(encoding="utf-8")
    files = sorted(git_directory.rglob("*"))

    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", git_test],
        cwd=REPO_ROOT,
        env={**os.environ, "GIT_DIR": str(git_directory)},
        check=False,
        capture_output=True,
        text=True,
    )

    assert (git_directory / "config").read_text(encoding="utf-8") == config
    assert sorted(git_directory.rglob("*")) == files
    assert result.returncode == 0, result.stdout


def test_personal_ignore_file_cannot_hide_lib(tmp_path: Path) -> None:
    ignore = tmp_path / "ignore"
    ignore.write_text("lib/\n", encoding="utf-8")
    command = ["git", "-c", f"core.excludesFile={ignore}", "check-ignore", "--no-index"]

    result = subprocess.run([*command, "lib/new.py"], cwd=REPO_ROOT, check=False)

    assert result.returncode == 1
