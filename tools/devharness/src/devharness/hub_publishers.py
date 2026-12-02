"""Shared discovery and badge rules for model Hub publishers."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

PUBLISHER_CONFIG = "[tool.design-generators.hub-publisher]"
HUB_BADGE_STATUS_PAIRS = (
    ("planned-code-only", "published-code-only"),
    ("planned-weights", "published-weights"),
)
HUB_BADGE_COLORS = {
    "planned-code-only": "orange",
    "published-code-only": "brightgreen",
    "planned-weights": "orange",
    "published-weights": "brightgreen",
}


@dataclass(frozen=True)
class HubPublisher:
    """A model package with declarative Hugging Face publisher metadata."""

    package: str
    directory: Path
    publishes_weights: bool = False
    prepare_group: str | None = None


def discover_publishers(repository_root: Path) -> list[HubPublisher]:
    """Return model packages that declare a Hub publisher table."""
    models_directory = repository_root / "models"
    publishers: list[HubPublisher] = []

    for package_directory in sorted(models_directory.iterdir()):
        if not package_directory.is_dir():
            continue

        if not (package_directory / "pyproject.toml").is_file():
            continue

        pyproject_path = package_directory / "pyproject.toml"
        pyproject = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        tool = pyproject.get("tool")
        design_generators = (
            tool.get("design-generators") if isinstance(tool, dict) else None
        )
        if (
            not isinstance(design_generators, dict)
            or "hub-publisher" not in design_generators
        ):
            continue

        publisher_config = design_generators["hub-publisher"]
        if not isinstance(publisher_config, dict):
            raise TypeError(f"{pyproject_path} hub-publisher must be a table")

        package_name = pyproject.get("project", {}).get("name")
        if not isinstance(package_name, str):
            raise TypeError(f"{pyproject_path} must define project.name")

        prepare_group = publisher_config.get("prepare-group")
        if prepare_group is not None:
            root_project = tomllib.loads(
                (repository_root / "pyproject.toml").read_text(encoding="utf-8")
            )
            dependency_groups = root_project.get("dependency-groups", {})
            if (
                not isinstance(prepare_group, str)
                or prepare_group not in dependency_groups
            ):
                raise ValueError(
                    f"{pyproject_path} prepare-group must name a declared root dependency group"
                )

        publishers.append(
            HubPublisher(
                package=package_name,
                directory=Path("models") / package_directory.name,
                publishes_weights="weights" in publisher_config,
                prepare_group=prepare_group,
            )
        )

    return publishers


def assert_hub_badge_matches_publisher(
    package_name: str,
    messages: Sequence[str],
    publisher_modes: Mapping[str, bool],
) -> None:
    """Require the README Hub badge status to agree with publisher availability."""
    if len(messages) != 1:
        raise AssertionError(
            f"models/{package_name}/README.md: expected exactly one hub badge, found {len(messages)}"
        )

    message = messages[0]
    expected_pair = next(
        (
            pair
            for pair in HUB_BADGE_STATUS_PAIRS
            if (pair[0].endswith("weights") is publisher_modes.get(package_name))
        ),
        None,
    )
    if expected_pair is not None:
        if message != expected_pair[1]:
            raise AssertionError(
                f"models/{package_name}/README.md: hub badge {message!r} must be {expected_pair[1]!r} for its publisher metadata"
            )

        return

    if message.startswith("published-"):
        raise AssertionError(
            f"models/{package_name}/README.md: hub badge {message!r} requires {PUBLISHER_CONFIG} in pyproject.toml"
        )
