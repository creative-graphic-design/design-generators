"""Run the tests that create Git repositories as a Git hook would run them.

By default, this covers the test files in `tests/`. The files of a workspace member
need that member's packages, so `scripts/run_member_tests.sh` sets
`GIT_ISOLATION_MEMBER` and starts this file in the member's environment.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MEMBER = os.environ.get("GIT_ISOLATION_MEMBER", ".")


def _test_files_that_create_repositories(member: str) -> list[str]:
    return [
        path.relative_to(REPO_ROOT).as_posix()
        for path in sorted((REPO_ROOT / member / "tests").rglob("test_*.py"))
        if path != Path(__file__).resolve()
        and {'"git"', '"init"'}
        <= set(re.findall(r'"\w+"', path.read_text(encoding="utf-8")))
    ]


def _contents(directory: Path) -> dict[str, bytes]:
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize("test_file", _test_files_that_create_repositories(MEMBER))
def test_git_tests_leave_the_inherited_repository_unchanged(
    tmp_path: Path, test_file: str
) -> None:
    # Some tests read the last commit before they write, so an empty repository
    # would stop them too early.
    subprocess.run(
        ["git", "clone", "--quiet", "--depth=1", REPO_ROOT.as_uri(), str(tmp_path)],
        check=True,
    )
    git_directory = tmp_path / ".git"
    before = _contents(git_directory)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-rs",
            "-p",
            "no:cacheprovider",
            test_file,
        ],
        cwd=REPO_ROOT,
        env={**os.environ, "GIT_DIR": str(git_directory)},
        check=False,
        capture_output=True,
        text=True,
    )

    after = _contents(git_directory)
    changed = [
        name
        for name in sorted(before.keys() | after.keys())
        if before.get(name) != after.get(name)
    ]
    assert not changed, f"{test_file} changed the repository in GIT_DIR"

    # A test that fails or is skipped may have stopped before it started Git.
    assert result.returncode == 0, result.stdout + result.stderr
    assert re.search(r"\d+ passed", result.stdout), f"not checked: {result.stdout}"


def test_personal_ignore_file_cannot_hide_lib(tmp_path: Path) -> None:
    ignore = tmp_path / "ignore"
    ignore.write_text("lib/\n", encoding="utf-8")
    command = ["git", "-c", f"core.excludesFile={ignore}", "check-ignore", "--no-index"]

    result = subprocess.run([*command, "lib/new.py"], cwd=REPO_ROOT, check=False)

    assert result.returncode == 1
