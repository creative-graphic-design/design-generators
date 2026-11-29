"""Render package training-evidence YAML into marked TRAINING.md regions."""

from __future__ import annotations

from pathlib import Path

from check_training_stage_evidence import (
    EVIDENCE_GLOB,
    ROOT,
    evidence_tables,
    load_training_evidence,
    replace_generated_regions,
)


def generate_training_stage_evidence(root: Path = ROOT) -> int:
    """Update generated Stage Evidence regions for every available YAML file."""
    updated = 0
    for evidence_path in sorted(root.glob(EVIDENCE_GLOB)):
        evidence = load_training_evidence(evidence_path, root)
        if evidence.package != evidence_path.parent.name:
            raise ValueError(f"{evidence_path}: package must match its model directory")

        training_path = evidence_path.parent / "TRAINING.md"
        if not training_path.is_file():
            raise ValueError(f"{evidence_path}: matching TRAINING.md is missing")

        original = training_path.read_text(encoding="utf-8")
        rendered = replace_generated_regions(original, evidence_tables(evidence))
        if rendered == original:
            continue

        training_path.write_text(rendered, encoding="utf-8")
        updated += 1
        print(f"Updated {training_path.relative_to(root).as_posix()}")

    if not updated:
        print("No package training-evidence YAML files found.")

    return 0


if __name__ == "__main__":
    raise SystemExit(generate_training_stage_evidence())
