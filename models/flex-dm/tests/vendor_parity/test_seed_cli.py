"""Tests for non-negative seed arguments on production tools."""

from pathlib import Path
from runpy import run_path

import pytest


def test_production_tools_accept_seed_five_and_reject_negative(monkeypatch, tmp_path):
    tools = {
        "run_flex_dm_loss_stream.py": "--system package --dataset crello --asset-dir assets --stream-dir stream",
        "capture_flex_dm_training_s4.py": "--dataset crello --dry-run",
    }
    for tool, arguments in tools.items():
        namespace = run_path(str(Path(__file__).with_name(tool)))["main"].__globals__
        namespace["_launch_package_workspace"] = lambda args: None
        namespace["_worktree_provenance"] = lambda **kwargs: {}
        for seed in ("5", "-1"):
            monkeypatch.setattr(
                namespace["sys"],
                "argv",
                [
                    tool,
                    *arguments.split(),
                    "--seed",
                    seed,
                    "--output-dir",
                    str(tmp_path),
                ],
            )
            if seed == "-1":
                with pytest.raises(SystemExit):
                    namespace["main"]()
            else:
                namespace["main"]()
