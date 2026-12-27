"""Run the preparation steps of the publishing job for every declared Hub package.

The steps and their commands come from the workflow, and each package gets the environment
that the job installs. Only the parts in `hub_publisher_stand_ins` are replaced, so the
test needs no weights, token, or GPU. uv may download packages that are not in its cache.
"""

import os
import re
import subprocess
import tomllib
from pathlib import Path

import pytest
import yaml
from devharness.hub_publishers import HubPublisher, discover_publishers

from scripts.publish_to_hub import _prepared_weight_root, load_prepared_weight_files

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[1]
STAND_INS = Path(__file__).with_name("hub_publisher_stand_ins")
WORKFLOW = ROOT / ".github" / "workflows" / "hub-publish.yml"
STEPS = ("Install package environment", "Prepare converted model weights")


@pytest.fixture(scope="module")
def environment_directory(tmp_path_factory: pytest.TempPathFactory) -> Path:
    # `uv sync` removes what the next package does not declare, so one folder is enough.
    return tmp_path_factory.mktemp("publisher") / "environment"


@pytest.mark.parametrize(
    "publisher", discover_publishers(ROOT), ids=lambda publisher: publisher.package
)
def test_every_declared_publisher_prepares_its_upload(
    publisher: HubPublisher, tmp_path: Path, environment_directory: Path
) -> None:
    config = tomllib.loads(
        (ROOT / publisher.directory / "pyproject.toml").read_text(encoding="utf-8")
    )["tool"]["design-generators"]["hub-publisher"]
    weights = config.get("weights", {"sources": []})
    values = {
        "matrix.package": publisher.package,
        "matrix.directory": publisher.directory.as_posix(),
        "matrix.prepare_group": publisher.prepare_group or "",
        "runner.temp": str(tmp_path),
    }
    revision = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    job = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["publish"]
    steps = {step["name"]: step for step in job["steps"]}

    output = ""
    for name in STEPS:
        variables = {
            variable: re.sub(
                r"\$\{\{ (\S+) \}\}", lambda match: values[match[1]], value
            )
            for variable, value in steps[name]["env"].items()
        }
        result = subprocess.run(
            ["bash", "-e", "-c", steps[name]["run"]],
            cwd=ROOT,
            env={
                **os.environ,
                **variables,
                "PACKAGE_DIRECTORY": values["matrix.directory"],
                "GITHUB_SHA": revision,
                "PYTHONPATH": str(STAND_INS),
                "UV_PROJECT_ENVIRONMENT": str(environment_directory),
            },
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        output += result.stdout
        assert result.returncode == 0, output

    accepted = re.findall(r"^options accepted: (\S+)$", output, re.MULTILINE)
    assert accepted == [
        Path(weights[script]).name
        for _source in weights["sources"]
        for script in ("converter", "smoke-test")
    ]

    # The upload step reads the prepared files with these two functions.
    prepared_directory = tmp_path / f"hub-publish-{publisher.package}"
    prepared_files = load_prepared_weight_files(
        prepared_directory,
        [
            (Path(source["output-directory"]) / filename).as_posix()
            for source in weights["sources"]
            for filename in source["output-files"]
        ],
    )
    if prepared_files:
        assert _prepared_weight_root(prepared_files) == prepared_directory
