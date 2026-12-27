"""Shared pytest setup for `tests/` and members without their own pytest settings."""

import subprocess
from collections.abc import Iterator

import pytest


@pytest.fixture(scope="session", autouse=True)
def without_inherited_git_repository() -> Iterator[None]:
    """Remove the variables that point Git to a repository.

    Git hooks export variables such as `GIT_DIR`. They take precedence over the
    working directory, so a test would change the repository that runs the hook.
    """
    names = subprocess.check_output(["git", "rev-parse", "--local-env-vars"], text=True)
    with pytest.MonkeyPatch.context() as patch:
        for name in names.split():
            patch.delenv(name, raising=False)

        yield
