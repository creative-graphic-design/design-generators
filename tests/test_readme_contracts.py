"""README badge contract tests."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from urllib.parse import parse_qs, urlparse

import pytest

from devharness.checks.model_readmes import root_readme


REPO_ROOT = Path(__file__).resolve().parents[1]
CHECK_README_BADGES = REPO_ROOT / "scripts" / "check_readme_badges.py"


def _load_check_readme_badges() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "check_readme_badges", CHECK_README_BADGES
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _run_script(script: str) -> None:
    result = subprocess.run(
        [sys.executable, script],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr + result.stdout


def _classification_badges(
    text: str, check_readme_badges: ModuleType
) -> list[tuple[str, str, str | None]]:
    badges: list[tuple[str, str, str | None]] = []
    for match in check_readme_badges.BADGE_RE.finditer(text):
        query_label = parse_qs(urlparse(match.group("url")).query).get("label", [None])[
            0
        ]
        if query_label is None:
            continue

        label = check_readme_badges._semantic_label(match.group("alt"), query_label)
        if label in {"task", "content"}:
            badges.append((label, match.group("url"), match.group("link")))

    return badges


def _assert_root_model_classification_badges_match_table(
    readme: Path, check_readme_badges: ModuleType
) -> None:
    text = readme.read_text(encoding="utf-8")
    table_lines = root_readme._root_packages_table_lines(text)
    table_badges: list[tuple[str, str, str | None]] = []
    for line in table_lines[2:]:
        cells = root_readme._split_markdown_table_row(line)
        table_badges.extend(_classification_badges(cells[1], check_readme_badges))
        table_badges.extend(_classification_badges(cells[2], check_readme_badges))

    assert _classification_badges(text, check_readme_badges) == table_badges, (
        f"{readme}: task/content badges must match the model table cells"
    )


def test_readme_badge_contracts() -> None:
    _run_script("scripts/check_readme_badges.py")


def test_static_v1_badges_reject_double_hyphen_query_values(tmp_path: Path) -> None:
    check_readme_badges = _load_check_readme_badges()
    readme = tmp_path / "README.md"
    readme.write_text(
        "![vendor-parity](https://img.shields.io/static/v1?"
        "label=vendor--parity&message=bit--exact&color=success&style=flat-square)\n",
        encoding="utf-8",
    )

    with pytest.raises(AssertionError, match="must not contain '--'"):
        check_readme_badges._iter_badges(readme)


def test_readme_badge_policy_derives_model_label_from_alt_prefix(
    tmp_path: Path,
) -> None:
    check_readme_badges = _load_check_readme_badges()
    readme = tmp_path / "README.md"
    readme.write_text(
        "[![model: LayoutGAN++](https://img.shields.io/static/v1?"
        "label=%F0%9F%A7%A0&message=LayoutGAN%2B%2B&color=blue)]"
        "(models/layoutganpp/README.md)\n",
        encoding="utf-8",
    )

    badges = check_readme_badges._iter_badges(readme)
    assert [
        (badge.label, badge.message, badge.color, badge.logo) for badge in badges
    ] == [("model", "LayoutGAN++", "blue", None)]


def test_root_readme_model_classification_badges_follow_policy() -> None:
    check_readme_badges = _load_check_readme_badges()
    readme = REPO_ROOT / "README.md"
    badges = [
        badge
        for badge in check_readme_badges._iter_badges(readme)
        if badge.label in {"task", "content"}
    ]

    assert {badge.label for badge in badges} == {"task", "content"}
    _assert_root_model_classification_badges_match_table(readme, check_readme_badges)


@pytest.mark.parametrize(
    ("label", "message"),
    [("task", "task-agnostic"), ("content", "content-agnostic")],
)
def test_root_readme_model_classification_badges_reject_outside_table(
    tmp_path: Path, label: str, message: str
) -> None:
    check_readme_badges = _load_check_readme_badges()
    task_badge = (
        "![task: task-agnostic](https://img.shields.io/static/v1?label=task&"
        "message=task-agnostic&color=purple)"
    )
    content_badge = (
        "![content: content-agnostic](https://img.shields.io/static/v1?"
        "label=content&message=content-agnostic&color=purple)"
    )
    outside_badge = (
        f"![{label}: {message}](https://img.shields.io/static/v1?label={label}&"
        f"message={message}&color=purple)"
    )
    readme = tmp_path / "README.md"
    readme.write_text(
        f"""## Models

| Model | Task | Content | Venue | Ckpt | Train |
| --- | --- | --- | --- | --- | --- |
| `Example` | {task_badge} | {content_badge} |  |  |  |

## Libraries

{outside_badge}
""",
        encoding="utf-8",
    )

    with pytest.raises(
        AssertionError, match="task/content badges must match the model table cells"
    ):
        _assert_root_model_classification_badges_match_table(
            readme, check_readme_badges
        )


def test_catalog_venue_badge_keeps_neutral_color() -> None:
    check_readme_badges = _load_check_readme_badges()
    readme = REPO_ROOT / "docs" / "index.md"

    badges = check_readme_badges._iter_badges(readme)

    cikm_badge = next(badge for badge in badges if badge.message == "CIKM 2023")
    assert cikm_badge.color == "6b7280"


def test_model_venue_badge_uses_purple_color() -> None:
    check_readme_badges = _load_check_readme_badges()
    readme = REPO_ROOT / "models" / "radm" / "README.md"

    badges = check_readme_badges._iter_badges(readme)

    cikm_badge = next(badge for badge in badges if badge.message == "CIKM 2023")
    assert cikm_badge.color == "purple"


@pytest.mark.parametrize("color", ["0066cc", "6b7280", "rebeccapurple", "notacolor"])
def test_model_venue_badge_rejects_non_purple_color(tmp_path: Path, color: str) -> None:
    check_readme_badges = _load_check_readme_badges()
    readme = tmp_path / "README.md"
    readme.write_text(
        "![venue](https://img.shields.io/static/v1?"
        f"label=venue&message=ICCV+2025&color={color}&style=flat-square)\n",
        encoding="utf-8",
    )

    with pytest.raises(AssertionError, match="badge 'venue' color .* != 'purple'"):
        check_readme_badges._iter_badges(readme)


def test_docs_index_classification_badges_follow_root_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    check_readme_badges = _load_check_readme_badges()
    monkeypatch.setattr(check_readme_badges, "REPO_ROOT", tmp_path)
    docs_index = tmp_path / "docs" / "index.md"
    docs_index.parent.mkdir()
    docs_index.write_text(
        "![task: task-agnostic](https://img.shields.io/static/v1?label=%F0%9F%8E%AF&"
        "message=task-agnostic&color=purple)\n",
        encoding="utf-8",
    )

    with pytest.raises(AssertionError, match="task.*color"):
        check_readme_badges._iter_badges(docs_index)


def test_docs_index_image_generation_badges_use_distinct_icons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    check_readme_badges = _load_check_readme_badges()
    monkeypatch.setattr(check_readme_badges, "REPO_ROOT", tmp_path)
    docs_index = tmp_path / "docs" / "index.md"
    docs_index.parent.mkdir()
    docs_index.write_text(
        "![task: text-to-image](https://img.shields.io/static/v1?"
        "label=%F0%9F%8E%A8&message=text-to-image&color=6b7280)\n"
        "![content: text](https://img.shields.io/static/v1?"
        "label=%F0%9F%93%9D&message=text&color=2f80ed)\n"
        "![task: image-to-image](https://img.shields.io/static/v1?"
        "label=%F0%9F%8E%A8&message=image-to-image&color=6b7280)\n"
        "![content: layers + text](https://img.shields.io/static/v1?"
        "label=%F0%9F%A7%A9&message=layers%20%2B%20text&color=eb5757)\n",
        encoding="utf-8",
    )

    badges = check_readme_badges._iter_badges(docs_index)
    assert [(badge.label, badge.message) for badge in badges] == [
        ("task", "text-to-image"),
        ("content", "text"),
        ("task", "image-to-image"),
        ("content", "layers + text"),
    ]

    docs_index.write_text(
        "![task: text-to-image](https://img.shields.io/static/v1?"
        "label=%F0%9F%8E%AF&message=text-to-image&color=6b7280)\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="task.*icon"):
        check_readme_badges._iter_badges(docs_index)


def test_root_readme_badge_policy_enforces_library_badges() -> None:
    check_readme_badges = _load_check_readme_badges()
    library_badges = [
        badge
        for badge in check_readme_badges._iter_badges(REPO_ROOT / "README.md")
        if badge.label == "library"
    ]

    assert {
        (badge.message, badge.color, badge.logo, badge.link) for badge in library_badges
    } == {
        (
            "laygen",
            "2f80ed",
            None,
            "lib/laygen/README.md",
        ),
        (
            "posgen",
            "00a88f",
            None,
            "lib/posgen/README.md",
        ),
        (
            "traingen",
            "27ae60",
            None,
            "lib/traingen/README.md",
        ),
        (
            "traingen-parity",
            "9b51e0",
            None,
            "lib/traingen-parity/README.md",
        ),
    }


def test_root_readme_badges_do_not_use_label_arrow() -> None:
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")

    assert "label=>" not in text
    assert "label=%3E" not in text


def test_traingen_library_badge_orders_are_enforced() -> None:
    check_readme_badges = _load_check_readme_badges()
    assert (
        check_readme_badges._badge_labels(REPO_ROOT / "lib" / "traingen" / "README.md")
        == check_readme_badges.TRAINGEN_ORDER
    )
    assert (
        check_readme_badges._badge_labels(
            REPO_ROOT / "lib" / "traingen-parity" / "README.md"
        )
        == check_readme_badges.TRAINGEN_PARITY_ORDER
    )


def test_model_badge_format_rejects_framework_colon_alt_percent20_and_query_order(
    tmp_path: Path,
) -> None:
    check_readme_badges = _load_check_readme_badges()
    readme = tmp_path / "README.md"

    readme.write_text(
        "![framework](https://img.shields.io/static/v1?"
        "label=framework&message=diffusers&color=red&style=flat-square&logo=huggingface&logoColor=white)\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="instead of 'framework'"):
        check_readme_badges._assert_model_badge_format(
            readme, check_readme_badges._iter_badges(readme)
        )

    readme.write_text(
        "![hub: published-weights](https://img.shields.io/static/v1?"
        "label=hub&message=published-weights&color=brightgreen&style=flat-square&logo=huggingface&logoColor=white)\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="label-only"):
        check_readme_badges._assert_model_badge_format(
            readme, check_readme_badges._iter_badges(readme)
        )

    readme.write_text(
        "![paper](https://img.shields.io/static/v1?"
        "label=venue&message=CVPR+2025&color=blue&style=flat-square)\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="match label 'venue'"):
        check_readme_badges._assert_model_badge_format(
            readme, check_readme_badges._iter_badges(readme)
        )

    readme.write_text(
        "![venue](https://img.shields.io/static/v1?"
        "label=venue&message=CVPR%202023&color=purple&style=flat-square)\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="instead of '%20'"):
        check_readme_badges._assert_model_badge_format(
            readme, check_readme_badges._iter_badges(readme)
        )

    readme.write_text(
        "![license](https://img.shields.io/static/v1?"
        "label=license&message=Apache-2.0&color=green&logo=apache&logoColor=white&style=flat-square)\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="query order"):
        check_readme_badges._assert_model_badge_format(
            readme, check_readme_badges._iter_badges(readme)
        )


def test_package_badge_format_rejects_unnecessary_percent_encoding(
    tmp_path: Path,
) -> None:
    check_readme_badges = _load_check_readme_badges()
    readme = tmp_path / "README.md"
    readme.write_text(
        "![package](https://img.shields.io/static/v1?"
        "label=package&message=traingen%2Dparity&color=blue&style=flat-square)\n",
        encoding="utf-8",
    )

    with pytest.raises(AssertionError, match="unreserved character '-'"):
        check_readme_badges._assert_package_badge_format(
            readme, check_readme_badges._iter_badges(readme), is_model=False
        )

    readme.write_text(
        "![python](https://img.shields.io/static/v1?"
        "label=python&message=%3E%3D3.11&color=blue&style=flat-square&logo=python&logoColor=white)\n",
        encoding="utf-8",
    )
    check_readme_badges._assert_package_badge_format(
        readme, check_readme_badges._iter_badges(readme), is_model=False
    )


@pytest.mark.parametrize(
    ("label", "message", "color", "expected_error"),
    [
        ("venue", "arXiv", "purple", "must include a 4-digit year"),
        ("paper", "AAAI", "blue", "must include a 4-digit year"),
        ("venue", "ACMMM+2021", "purple", "must use 'ACM MM'"),
        ("venue", "TMM+2021", "purple", "must use 'IEEE TMM'"),
        ("paper", "TMM+2021", "blue", "must use 'IEEE TMM'"),
    ],
)
def test_venue_and_paper_badge_naming_rejects_noncanonical_forms(
    tmp_path: Path,
    label: str,
    message: str,
    color: str,
    expected_error: str,
) -> None:
    check_readme_badges = _load_check_readme_badges()
    readme = tmp_path / "README.md"
    readme.write_text(
        f"![{label}](https://img.shields.io/static/v1?"
        f"label={label}&message={message}&color={color}&style=flat-square)\n",
        encoding="utf-8",
    )

    with pytest.raises(AssertionError, match=expected_error):
        check_readme_badges._assert_venue_and_paper_naming(
            readme, check_readme_badges._iter_badges(readme)
        )


def test_license_badge_must_match_frontmatter(tmp_path: Path) -> None:
    check_readme_badges = _load_check_readme_badges()
    readme = tmp_path / "README.md"
    mismatched = (
        "---\n"
        'license: "other"\n'
        'license_name: "dinov3-license"\n'
        "---\n"
        "![license](https://img.shields.io/static/v1?"
        "label=license&message=review-needed&color=yellow&style=flat-square)\n"
    )
    readme.write_text(mismatched, encoding="utf-8")
    with pytest.raises(AssertionError, match="expected 'dinov3-license'"):
        check_readme_badges._assert_license_badge_matches_frontmatter(
            readme, mismatched, check_readme_badges._iter_badges(readme)
        )

    matching_custom = mismatched.replace(
        "message=review-needed&color=yellow", "message=dinov3-license&color=orange"
    )
    readme.write_text(matching_custom, encoding="utf-8")
    check_readme_badges._assert_license_badge_matches_frontmatter(
        readme, matching_custom, check_readme_badges._iter_badges(readme)
    )
