from pathlib import Path

import pytest

from devharness.checks.model_readmes import reproducing

STEPS = "Get Assets|Check Data|Generate References|Convert Checkpoints|Smoke-Test Loading|Run Parity Checks".split(
    "|"
)
SCRIPT = """#!/usr/bin/env bash
# @file models/SLUG/reproduce/get-assets.sh
# @brief Check the local assets.
# @description Verify assets before reproduction.
set -Eeuo pipefail
printf 'ready\\n'
"""


def _document(slug: str = "example") -> str:
    rows = "\n".join(
        f"| {s} | {'Runnable' if s == STEPS[0] else 'Not applicable: none.'} | uv | CPU | output |"
        for s in STEPS
    )
    sections = "\n\n".join(
        f"## {s}\n\n"
        + (
            f"```bash\nbash models/{slug}/reproduce/get-assets.sh\n```"
            if i == 0
            else "Not applicable: none."
        )
        for i, s in enumerate(STEPS)
    )
    return (
        "## Prerequisites\n\n| Step | Availability and required inputs | Runtime and extras | Resources and evidence | Outputs |\n"
        "| --- | --- | --- | --- | --- |\n"
        f"{rows}\n\n{sections}\n\n## Results and Limitations\n\nNo run is claimed.\n"
    )


def _script(root: Path, slug: str) -> Path:
    path = root / "models" / slug / "reproduce" / "get-assets.sh"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(SCRIPT.replace("SLUG", slug), encoding="utf-8")
    return path


def test_reproducing_contract_accepts_a_linked_script_with_section_headings(
    tmp_path: Path,
) -> None:
    _script(tmp_path, "example")
    text = _document()
    reproducing.assert_reproducing_contract(
        tmp_path / "models" / "example" / "REPRODUCING.md", text, tmp_path
    )


def test_reproducing_contract_accepts_runnable_input_details(
    tmp_path: Path,
) -> None:
    _script(tmp_path, "example")
    text = _document().replace(
        "| Get Assets | Runnable |",
        "| Get Assets | Runnable; network access is required. |",
    )

    reproducing.assert_reproducing_contract(
        tmp_path / "models" / "example" / "REPRODUCING.md", text, tmp_path
    )


def test_reproducing_contract_accepts_longer_closing_fence(tmp_path: Path) -> None:
    _script(tmp_path, "example")
    text = _document().replace("\n```\n", "\n````\n", 1)
    reproducing.assert_reproducing_contract(
        tmp_path / "models" / "example" / "REPRODUCING.md", text, tmp_path
    )


def test_reproducing_contract_accepts_quoted_variable_argument(
    tmp_path: Path,
) -> None:
    _script(tmp_path, "example")
    text = _document().replace("get-assets.sh\n```", 'get-assets.sh "$GPU_ID"\n```', 1)
    reproducing.assert_reproducing_contract(
        tmp_path / "models" / "example" / "REPRODUCING.md", text, tmp_path
    )


def test_reproducing_contract_rejects_empty_description_before_annotation(
    tmp_path: Path,
) -> None:
    script = _script(tmp_path, "example")
    script.write_text(
        script.read_text().replace(
            "# @description Verify assets before reproduction.\n",
            "# @description\n# @arg assets_root Asset directory.\n"
            "# This later comment is not part of the description.\n",
        ),
        encoding="utf-8",
    )

    with pytest.raises(
        AssertionError, match="@description needs nonempty comment text"
    ):
        reproducing.assert_reproducing_contract(
            tmp_path / "models" / "example" / "REPRODUCING.md",
            _document(),
            tmp_path,
        )


def test_reproducing_contract_accepts_multiline_description(tmp_path: Path) -> None:
    script = _script(tmp_path, "example")
    script.write_text(
        script.read_text().replace(
            "# @brief Check the local assets.\n"
            "# @description Verify assets before reproduction.\n",
            "# @brief Check the local assets.\n\n"
            "# @description\n"
            "# Verify assets before reproduction.\n"
            "# Check each required asset before any reproduction step.\n"
            "# Report missing inputs before starting the workflow.\n"
            "# @arg assets_root Asset directory.\n",
        ),
        encoding="utf-8",
    )

    reproducing.assert_reproducing_contract(
        tmp_path / "models" / "example" / "REPRODUCING.md",
        _document(),
        tmp_path,
    )


@pytest.mark.parametrize("tag", ["", "console", "text"])
def test_reproducing_contract_requires_text_for_secondary_fences(
    tag: str, tmp_path: Path
) -> None:
    _script(tmp_path, "example")
    text = _document().replace(
        "\n## Check Data",
        f"\n```{tag}\n## reference output\n```\n\n## Check Data",
        1,
    )
    path = tmp_path / "models" / "example" / "REPRODUCING.md"
    if tag == "text":
        reproducing.assert_reproducing_contract(path, text, tmp_path)
    else:
        with pytest.raises(AssertionError, match="tagged bash command fence"):
            reproducing.assert_reproducing_contract(path, text, tmp_path)


@pytest.mark.parametrize(
    "reason",
    [
        "Not applicable: This uses e.g. a sample.",
        "Blocked: see Dr. Smith first.",
        "Not applicable: Two sentences. This is another.",
        "Not applicable: Missing sentence punctuation",
        "Not applicable: Punctuation is not final. trailing",
    ],
)
def test_reproducing_contract_rejects_invalid_unavailable_reason_paragraphs(
    reason: str, tmp_path: Path
) -> None:
    _script(tmp_path, "example")
    text = _document().replace("Not applicable: none.", reason)
    with pytest.raises(AssertionError, match="invalid blocked or unavailable step"):
        reproducing.assert_reproducing_contract(
            tmp_path / "models" / "example" / "REPRODUCING.md", text, tmp_path
        )


def test_reproducing_contract_accepts_question_mark_reason_paragraph(
    tmp_path: Path,
) -> None:
    _script(tmp_path, "example")
    text = _document().replace("Not applicable: none.", "Not applicable: No inputs?")
    reproducing.assert_reproducing_contract(
        tmp_path / "models" / "example" / "REPRODUCING.md", text, tmp_path
    )


def test_structure_diffusion_is_code_only_without_checkpoint_conversion() -> None:
    assert "structure-diffusion" in reproducing.CODE_ONLY_SLUGS
    assert "Convert Checkpoints" not in reproducing._steps("structure-diffusion")


def test_lace_reproduction_steps_follow_reference_parity_conversion_order() -> None:
    assert reproducing._steps("lace") == [
        "Get Assets",
        "Check Data",
        "Generate References",
        "Run Parity Checks",
        "Convert Checkpoints",
        "Smoke-Test Loading",
    ]


@pytest.mark.parametrize("heading", ["## Prerequisites###", "##Prerequisites", " ##"])
def test_reproducing_contract_rejects_malformed_h2(
    heading: str, tmp_path: Path
) -> None:
    _script(tmp_path, "example")
    text = _document().replace("## Prerequisites", heading, 1)
    with pytest.raises(
        AssertionError, match="unrecognized|malformed H2-like|column one"
    ):
        reproducing.assert_reproducing_contract(
            tmp_path / "models" / "example" / "REPRODUCING.md", text, tmp_path
        )


@pytest.mark.parametrize("heading", ["##Get Assets", "### Details"])
def test_reproducing_contract_rejects_non_h2_token_line_in_results_and_limitations(
    heading: str, tmp_path: Path
) -> None:
    _script(tmp_path, "example")
    text = _document().replace(
        "## Results and Limitations",
        f"## Results and Limitations\n\n{heading}",
        1,
    )
    with pytest.raises(AssertionError, match="malformed H2-like line"):
        reproducing.assert_reproducing_contract(
            tmp_path / "models" / "example" / "REPRODUCING.md", text, tmp_path
        )


def test_reproducing_contract_rejects_fence_between_step_rows(
    tmp_path: Path,
) -> None:
    _script(tmp_path, "example")
    lines = _document().splitlines()
    first_row_index = next(
        index for index, line in enumerate(lines) if line.startswith("| Get Assets |")
    )
    lines[first_row_index + 1 : first_row_index + 1] = [
        "```text",
        "table output",
        "```",
    ]
    text = "\n".join(lines) + "\n"
    with pytest.raises(AssertionError, match="step table rows must be adjacent"):
        reproducing.assert_reproducing_contract(
            tmp_path / "models" / "example" / "REPRODUCING.md", text, tmp_path
        )


@pytest.mark.parametrize(
    "change",
    "reorder|duplicate|missing|fenced|wrong-package|wrong-name|multiple|extra-arguments|bare-variable-argument|single-quoted-variable-argument|literal-value-argument|missing-script|blocked-script|wrong-kind|malformed-shell|missing-file-tag|wrong-file-path|missing-brief|missing-description|late-file-tag|strict-not-first|bad-separator|gap-after-header|gap-between-data-rows|stale-baseline".split(
        "|"
    ),
)
def test_reproducing_contract_rejects_bad_scripts(tmp_path: Path, change: str) -> None:
    slug = "layout-gpt" if change == "wrong-kind" else "example"
    text = _document(slug)
    if change == "stale-baseline":
        baseline = tmp_path / "baseline.txt"
        baseline.write_text("models/basnet/REPRODUCING.md\n")
        with pytest.raises(AssertionError, match="stale legacy entries"):
            reproducing.assert_reproducing_documents([], baseline, tmp_path)
        return
    script = _script(tmp_path, slug)
    edits = {
        "duplicate": [("## Get Assets", "## Get Assets\n\n## Get Assets")],
        "missing": [("## Check Data\n\n", "")],
        "fenced": [("\n## Get Assets\n", "\n```text\n## Get Assets\n```\n")],
        "wrong-package": [(f"models/{slug}/", "models/other/")],
        "wrong-name": [("get-assets.sh", "check-data.sh")],
        "multiple": [("get-assets.sh\n```", "get-assets.sh && true\n```")],
        "extra-arguments": [("get-assets.sh\n```", "get-assets.sh --unexpected\n```")],
        "bare-variable-argument": [
            ("get-assets.sh\n```", "get-assets.sh $GPU_ID\n```")
        ],
        "single-quoted-variable-argument": [
            ("get-assets.sh\n```", "get-assets.sh '$GPU_ID'\n```")
        ],
        "literal-value-argument": [("get-assets.sh\n```", "get-assets.sh 42\n```")],
        "reorder": [
            ("## Get Assets", "## TEMP"),
            ("## Check Data", "## Get Assets"),
            ("## TEMP", "## Check Data"),
        ],
        "blocked-script": [
            ("| Get Assets | Runnable |", "| Get Assets | Blocked: unavailable. |"),
            (
                "```bash\nbash models/example/reproduce/get-assets.sh\n```",
                "Blocked: unavailable.",
            ),
        ],
        "bad-separator": [
            ("| --- | --- | --- | --- | --- |", "| --- | no | --- | --- | --- |")
        ],
    }
    for old, new in edits.get(change, []):
        text = text.replace(old, new, 1)
    if change == "gap-after-header":
        table_lines = text.splitlines()
        header_index = next(
            index
            for index, line in enumerate(table_lines)
            if line.startswith("| Step |")
        )
        table_lines.insert(header_index + 1, "Prose between table rows.")
        text = "\n".join(table_lines) + "\n"
    elif change == "gap-between-data-rows":
        table_lines = text.splitlines()
        first_row_index = next(
            index
            for index, line in enumerate(table_lines)
            if line.startswith("| Get Assets |")
        )
        table_lines.insert(first_row_index + 1, "Prose between table rows.")
        text = "\n".join(table_lines) + "\n"
    if change == "missing-script":
        script.unlink()
    elif change == "malformed-shell":
        script.write_text(script.read_text() + "if [[\n")
    elif change == "missing-file-tag":
        script.write_text(
            script.read_text().replace(
                "# @file models/example/reproduce/get-assets.sh\n", ""
            )
        )
    elif change == "wrong-file-path":
        script.write_text(
            script.read_text().replace(
                "models/example/reproduce", "models/other/reproduce"
            )
        )
    elif change == "missing-brief":
        script.write_text(
            script.read_text().replace("# @brief Check the local assets.\n", "")
        )
    elif change == "missing-description":
        script.write_text(
            script.read_text().replace(
                "# @description Verify assets before reproduction.\n", ""
            )
        )
    elif change == "late-file-tag":
        script.write_text(
            script.read_text()
            .replace("# @file models/example/reproduce/get-assets.sh\n", "")
            .replace(
                "set -Eeuo pipefail\n",
                "set -Eeuo pipefail\n# @file models/example/reproduce/get-assets.sh\n",
            )
        )
    elif change == "strict-not-first":
        script.write_text(
            script.read_text().replace(
                "set -Eeuo pipefail\n", "printf 'before\\n'\nset -Eeuo pipefail\n"
            )
        )
    with pytest.raises(AssertionError):
        reproducing.assert_reproducing_contract(
            tmp_path / "models" / slug / "REPRODUCING.md", text, tmp_path
        )


def test_reproducing_baseline_rejects_added_path(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline.txt"
    baseline.write_text("models/new-package/REPRODUCING.md\n")

    with pytest.raises(AssertionError, match="unknown legacy baseline entries"):
        reproducing.assert_reproducing_documents([], baseline, tmp_path)


def test_reproducing_baseline_accepts_removed_original_path() -> None:
    baseline = set(reproducing.ORIGINAL_REPRODUCING_PATHS)
    baseline.remove("models/basnet/REPRODUCING.md")

    reproducing._assert_original_baseline_subset(baseline)
