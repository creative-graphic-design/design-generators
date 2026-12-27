#!/usr/bin/env python3
"""Run a test command with `GIT_DIR` set, and fail if it changes that repository.

Git hooks set `GIT_DIR`, and it takes precedence over the working directory. A test
that creates a temporary repository then changes the repository of the hook instead.
The command gets a temporary clone, so your own repository is never at risk.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _contents(directory: Path) -> dict[str, bytes]:
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }


def main(command: list[str]) -> int:
    names = subprocess.check_output(["git", "rev-parse", "--local-env-vars"], text=True)
    environment = {
        name: value for name, value in os.environ.items() if name not in names.split()
    }

    with tempfile.TemporaryDirectory() as directory:
        subprocess.run(
            ["git", "clone", "--quiet", "--depth=1", ROOT.as_uri(), directory],
            check=True,
            env=environment,
        )
        repository = Path(directory) / ".git"
        before = _contents(repository)
        returncode = subprocess.run(
            command, env={**environment, "GIT_DIR": str(repository)}
        ).returncode
        after = _contents(repository)

    changed = sorted(
        name
        for name in before.keys() | after.keys()
        if before.get(name) != after.get(name)
    )
    if changed:
        print(f"The tests changed the repository in GIT_DIR: {changed[:10]}")

    return returncode or bool(changed)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
