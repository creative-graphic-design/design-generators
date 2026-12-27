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
from runpy import run_path
from xml.etree import ElementTree

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MEMBER = os.environ.get("GIT_ISOLATION_MEMBER", ".")


# A skipped test may be the one that would change the other repository. Each entry
# says why the test starts no Git command.
MAY_BE_SKIPPED = {
    "test_original_epoch_reader_loads_tensor_events_from_train_directory": (
        "reads TensorBoard files"
    ),
    "test_rico_sort_diagnostic_preserves_fractional_keys": "compares arrays in memory",
    "test_s3_cpu_runner_smoke_completes_both_phases": "trains a small model in memory",
    "test_objective_hook_survives_disabled_wandb_init_calls": (
        "writes one text file through a disabled logger"
    ),
}


def _creates_repository(source: str) -> bool:
    words = set(re.findall(r"""["'](git|init|clone)["']""", source))
    return ("git" in words and len(words) > 1) or bool(
        re.search(r"\bgit (init|clone)\b", source)
    )


def _test_files_that_create_repositories(member: str) -> list[str]:
    tests = REPO_ROOT / member / "tests"
    if not tests.is_dir():
        raise NotADirectoryError(tests)

    return [
        path.relative_to(REPO_ROOT).as_posix()
        for path in sorted(tests.rglob("test_*.py"))
        if path != Path(__file__).resolve()
        and _creates_repository(path.read_text(encoding="utf-8"))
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
    report = tmp_path / "report.xml"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            f"--junitxml={report}",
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
    skipped = {
        case.attrib["name"].partition("[")[0]
        for case in ElementTree.parse(report).iter("testcase")
        if case.find("skipped") is not None
    }
    assert skipped <= MAY_BE_SKIPPED.keys(), (
        f"{test_file}: not checked because skipped: "
        f"{sorted(skipped - MAY_BE_SKIPPED.keys())}"
    )


@pytest.mark.parametrize(
    "source", ('["git", "init"]', "['git', 'clone', url]", '"git init --quiet"')
)
def test_repository_creation_is_recognized(source: str) -> None:
    assert _creates_repository(source)


def test_every_file_that_creates_a_repository_is_checked() -> None:
    selector = run_path(str(REPO_ROOT / "scripts" / "select_test_members.py"))
    members = [
        member.directory
        for member in selector["discover_members"](REPO_ROOT)
        if member.has_tests
    ]
    checked = {
        name
        for member in (".", *members)
        for name in _test_files_that_create_repositories(member)
    }

    tracked = subprocess.check_output(
        ["git", "ls-files", "test_*.py", "**/test_*.py"], cwd=REPO_ROOT, text=True
    )
    expected = {
        name
        for name in tracked.splitlines()
        if REPO_ROOT / name != Path(__file__).resolve()
        and _creates_repository((REPO_ROOT / name).read_text(encoding="utf-8"))
    }
    assert expected
    assert expected <= checked


def test_personal_ignore_file_cannot_hide_lib(tmp_path: Path) -> None:
    ignore = tmp_path / "ignore"
    ignore.write_text("lib/\n", encoding="utf-8")
    command = ["git", "-c", f"core.excludesFile={ignore}", "check-ignore", "--no-index"]

    result = subprocess.run([*command, "lib/new.py"], cwd=REPO_ROOT, check=False)

    assert result.returncode == 1
