import subprocess
from collections.abc import Iterator

import pytest


@pytest.fixture(scope="session", autouse=True)
def without_inherited_git_repository() -> Iterator[None]:
    """Remove the variables, such as `GIT_DIR`, that point Git to a repository."""
    names = subprocess.check_output(["git", "rev-parse", "--local-env-vars"], text=True)
    with pytest.MonkeyPatch.context() as patch:
        for name in names.split():
            patch.delenv(name, raising=False)

        yield
