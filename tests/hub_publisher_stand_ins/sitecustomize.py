"""Stand-ins for the parts of Hub publishing that need the original weights.

`tests/test_hub_publishers.py` puts this folder on `PYTHONPATH`, so every Python process
of the publishing step imports this file before its own script. The file replaces the
download and its digest in `publish_to_hub.py`. It ends the package scripts as soon as
they have accepted their options, and then writes the files a converter would write.
"""

import argparse
import hashlib
import os
import sys
import tomllib
import urllib.request
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path
from typing import TypedDict

WeightSource = TypedDict(
    "WeightSource",
    {"name": str, "source-url": str, "source-sha256": str, "output-files": list[str]},
)


def _sources() -> list[WeightSource]:
    pyproject = Path(os.environ["STAND_IN_PACKAGE_DIRECTORY"]) / "pyproject.toml"
    tool = tomllib.loads(pyproject.read_text(encoding="utf-8"))["tool"]
    return tool["design-generators"]["hub-publisher"]["weights"]["sources"]


def _replace_download() -> None:
    urls: list[str] = []

    class Download(BytesIO):
        def geturl(self) -> str:
            return urls[-1]

    class DeclaredDigest:
        def update(self, _data: bytes) -> None:
            """Ignore the stand-in bytes."""

        def hexdigest(self) -> str:
            return next(
                source["source-sha256"]
                for source in _sources()
                if source["source-url"] == urls[-1]
            )

    def urlopen(url: str, timeout: float) -> Download:
        print(f"stand-in download: {url}, timeout {timeout}", flush=True)
        urls.append(url)
        return Download(b"checkpoint")

    setattr(urllib.request, "urlopen", urlopen)
    setattr(hashlib, "sha256", DeclaredDigest)


def _stop_after_options(script: Path) -> None:
    parse_args = argparse.ArgumentParser.parse_args

    def accept_options(
        parser: argparse.ArgumentParser, arguments: Sequence[str] | None = None
    ) -> None:
        options = vars(parse_args(parser, arguments))
        print(f"options accepted: {script.name}", flush=True)
        for source in _sources():
            if source["name"] != options.get("checkpoint"):
                continue

            for filename in source["output-files"]:
                path = Path(options["output_dir"]) / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(filename, encoding="utf-8")

        raise SystemExit(0)

    setattr(argparse.ArgumentParser, "parse_args", accept_options)


if len(sys.orig_argv) > 1:
    started_script = Path(sys.orig_argv[1])
    if started_script.name == "publish_to_hub.py":
        _replace_download()
    elif started_script.is_relative_to(
        Path(os.environ["STAND_IN_PACKAGE_DIRECTORY"]).resolve() / "scripts"
    ):
        _stop_after_options(started_script)
