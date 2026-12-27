"""Prepare every declared Hub package with its real scripts.

The test needs the packages of the whole workspace, but no network, weights, token, or GPU.
"""

import argparse
import hashlib
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest
from devharness.hub_publishers import HubPublisher, discover_publishers

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = b"checkpoint"


class OptionsAccepted(Exception):
    """Stop a package script as soon as it has accepted its options."""


class Download(BytesIO):
    def geturl(self) -> str:
        return "https://example.com/checkpoint"


@pytest.mark.parametrize(
    "package", discover_publishers(ROOT), ids=lambda package: package.package
)
def test_every_declared_publisher_prepares_its_upload(
    package: HubPublisher, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    publisher = SimpleNamespace(**run_path(str(ROOT / "scripts" / "publish_to_hub.py")))
    config = publisher.load_config(ROOT / package.directory)
    sources = config["weights"]["sources"] if package.publishes_weights else []
    output_files = {source["name"]: source["output-files"] for source in sources}
    for source in sources:
        source["source-sha256"] = hashlib.sha256(CHECKPOINT).hexdigest()

    parse_options = argparse.ArgumentParser.parse_args

    def accept_options(parser: argparse.ArgumentParser) -> None:
        parse_options(parser)
        raise OptionsAccepted

    def start_script(
        script: Path, arguments: list[str], _environment: dict[str, str]
    ) -> None:
        with monkeypatch.context() as patch:
            patch.syspath_prepend(str(script.parent))
            patch.setattr(sys, "argv", [str(script), *arguments])
            patch.setattr(
                argparse.ArgumentParser,
                "parse_args",
                lambda parser, *_args, **_kwargs: accept_options(parser),
            )
            with pytest.raises(OptionsAccepted):
                run_path(str(script), run_name="__main__")

        options = dict(zip(arguments[::2], arguments[1::2], strict=True))
        if "--output-dir" not in options:
            return

        for filename in output_files[options["--checkpoint"]]:
            path = Path(options["--output-dir"]) / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(filename)

    main_globals = publisher.main.__globals__
    monkeypatch.setitem(main_globals, "load_config", lambda _directory: config)
    monkeypatch.setitem(
        main_globals, "urlopen", lambda _url, timeout: Download(CHECKPOINT)
    )
    monkeypatch.setitem(main_globals, "_run_package_script", start_script)
    revision = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    prepared_directory = tmp_path / "prepared"

    result = publisher.main(
        [
            "--package-directory",
            str(package.directory),
            "--revision",
            revision,
            "--prepare-weights",
            "--prepared-weight-directory",
            str(prepared_directory),
        ]
    )

    assert result == 0
    expected_files = [
        (Path(source["output-directory"]) / filename).as_posix()
        for source in sources
        for filename in source["output-files"]
    ]
    weight_paths = publisher.load_prepared_weight_files(
        prepared_directory, expected_files
    )
    if weight_paths:
        assert publisher._prepared_weight_root(weight_paths) == prepared_directory
