"""Repository README contract tests."""

from __future__ import annotations

import os
import io
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from devharness import cli
from devharness.checks.model_readmes import (
    card,
    check,
    citation,
    fix_badge,
    install,
    parity,
    reproducing,
    root_readme,
)
from devharness.checks.jaxtyping_annotations import check as jaxtyping_annotations
from devharness.checks.model_readmes.constants import (
    DOCS_LIBRARY_TABLE_HEADER,
    DOCS_MODEL_TABLE_HEADER,
    ROOT_MODEL_TABLE_HEADER,
)
from devharness.repo import find_repo_root

REPO_ROOT = Path(__file__).resolve().parents[3]


def _run_model_readmes_cli(cwd: Path) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["PATH"] = (
        f"{Path(sys.executable).parent}{os.pathsep}{environment['PATH']}"
    )
    return subprocess.run(
        ["devharness", "check", "model-readmes"],
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )


def test_model_readme_contracts() -> None:
    result = _run_model_readmes_cli(REPO_ROOT)
    assert result.returncode == 0, result.stderr + result.stdout
    assert result.stdout == "Model README checks passed.\n"
    assert result.stderr == ""


def test_model_readme_cli_resolves_root_from_subdirectory() -> None:
    result = _run_model_readmes_cli(REPO_ROOT / "models" / "layout-dm")
    assert result.returncode == 0, result.stderr + result.stdout
    assert result.stdout == "Model README checks passed.\n"
    assert result.stderr == ""


def test_model_readme_cli_reports_missing_workspace_root() -> None:
    result = _run_model_readmes_cli(Path(os.sep) / "proc")
    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr == (
        "Unable to find repository root with [tool.uv.workspace] in pyproject.toml\n"
    )


def test_find_repo_root_requires_workspace_declaration() -> None:
    with pytest.raises(ValueError, match=r"\[tool\.uv\.workspace\]"):
        find_repo_root(Path(os.sep) / "proc")


def test_model_readme_policy_runs_in_process() -> None:
    check.check()


def test_code_only_pipeline_model_card_does_not_claim_its_own_checkpoint() -> None:
    path = REPO_ROOT / "models" / "collage-diffusion" / "README.md"
    card.assert_model_index_policy(path, "---\nlicense: apache-2.0\n---\n")


def test_model_readme_dispatch_rejects_unsupported_command(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["devharness", "check", "other"])

    assert cli.main() == 2
    assert capsys.readouterr().err == (
        "usage: devharness check "
        "{model-readmes,jaxtyping-annotations,scheduler-loading} "
        "[check-specific options]\n"
    )


def test_dispatch_reports_supported_commands_when_command_is_missing(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["devharness"])

    assert cli.main() == 2
    assert capsys.readouterr().err == (
        "usage: devharness check "
        "{model-readmes,jaxtyping-annotations,scheduler-loading} "
        "[check-specific options]\n"
    )


def test_model_readme_main_reports_success(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert check.main() == 0
    assert capsys.readouterr().out == "Model README checks passed.\n"


def test_model_readme_main_reports_policy_failure(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail() -> None:
        raise AssertionError("bad README")

    monkeypatch.setattr(check, "check", fail)

    assert check.main() == 1
    assert capsys.readouterr().err == "bad README\n"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (
            "```python\nprint('output')\n```\n",
            "must be followed by a text fence",
        ),
        (
            "```python\nprint('output')\n```\nThe example prints:\n\n```text\noutput\n```\n",
            "must be followed by a text fence",
        ),
        (
            "```python\nprint('output')\n```\n```bash\noutput\n```\n",
            "must be followed by a text fence",
        ),
        ("No usage example.", "must contain a python fence"),
        (
            "```python\nprint('output')\n```\n```text\noutput\n```\n",
            None,
        ),
    ],
)
def test_model_readme_usage_output_contract(text: str, message: str | None) -> None:
    path = Path("models") / "layout-gpt" / "README.md"
    violation = card.usage_output_violation(path, text)
    if message is None:
        assert violation is None
        return

    assert violation is not None
    assert message in violation


@pytest.mark.parametrize(
    "snippet",
    [
        'pipe.to("cpu")',
        'pipe.to(device="cpu")',
        'pipe.to(torch.device("cpu"))',
        'pipe.to(device=torch.device("cpu"))',
        'pipe.to(torch.device(type="cpu"))',
        'pipe.to("cpu:0")',
        'pipe.to(*["cpu"])',
        "pipe.cpu()",
        'Pipeline.from_pretrained("checkpoint", device="cpu")',
        'Pipeline.from_pretrained("checkpoint", device=torch.device("cpu"))',
        'Pipeline.from_pretrained("checkpoint", device_map="cpu")',
        'Pipeline.from_pretrained("checkpoint", device_map={"": "cpu"})',
        'Pipeline.from_pretrained("checkpoint", map_location="cpu")',
        'Pipeline.from_pretrained("checkpoint", **{"device": "cpu"})',
        'torch.load("checkpoint", map_location="CPU")',
        'torch.load("checkpoint", map_location={"": "cpu"})',
        'torch.load("checkpoint", **{"map_location": "cpu"})',
        'torch.Generator(device=torch.device("cpu"))',
        'torch.Generator(device="cpu:0")',
        'device = "cpu"; pipe.to(device)',
        'device = torch.device("cpu"); pipe.to(device)',
        'device = "cpu"; Pipeline.from_pretrained("checkpoint", device=device)',
        'device = "cpu"; pipe.to(**{"device": device})',
        'device = "cpu"; torch.Generator(device=device)',
    ],
)
def test_model_readme_python_fences_reject_cpu_placement(snippet: str) -> None:
    path = Path("models") / "synthetic" / "README.md"
    text = f"```python\n{snippet}\n```\n"

    with pytest.raises(
        AssertionError, match=r"CPU (?:placement|string literal).*line 2"
    ):
        card.assert_no_cpu_placement(path, text)


def test_model_readme_python_fences_allow_cpu_generator_and_map_location() -> None:
    path = Path("models") / "synthetic" / "README.md"
    text = """
Prose may mention `.to("cpu")` without showing it as runnable code.

```bash
pipe.to("cpu")
```

```python
pipe.to("cuda")
generator = torch.Generator(device="cpu").manual_seed(0)
inputs = torch.load("checkpoint", map_location="cpu")
```
"""

    card.assert_no_cpu_placement(path, text)


def test_model_readme_template_python_fence_rejects_cpu_placement() -> None:
    path = (
        Path(".agents")
        / "skills"
        / "design-generators-model-conversion"
        / "references"
        / "model-readme-template.md"
    )
    text = '```python\nfrom <package_name> import Pipeline\npipe.to("cpu")\n```\n'

    with pytest.raises(
        AssertionError, match=r"CPU (?:placement|string literal).*line 3"
    ):
        card.assert_no_cpu_placement(path, text)


def test_model_readme_python_fence_rejects_unterminated_cpu_example() -> None:
    path = Path("models") / "synthetic" / "README.md"
    text = '```python\npipe.to("cpu")\n'

    with pytest.raises(
        AssertionError, match=r"CPU (?:placement|string literal).*line 2"
    ):
        card.assert_no_cpu_placement(path, text)


def test_model_readme_python_fence_fails_closed_on_invalid_python() -> None:
    path = Path("models") / "synthetic" / "README.md"
    text = '```python\npipe.to("cpu"\n```\n'

    with pytest.raises(AssertionError, match=r"cannot inspect invalid Python"):
        card.assert_no_cpu_placement(path, text)


def test_model_readme_baseline_reports_new_and_stale_entries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    new_readme = tmp_path / "models" / "new" / "README.md"
    fixed_readme = tmp_path / "models" / "fixed" / "README.md"
    new_readme.parent.mkdir(parents=True)
    fixed_readme.parent.mkdir(parents=True)
    new_readme.write_text("```python\nprint('output')\n```\n", encoding="utf-8")
    fixed_readme.write_text(
        "```python\nprint('output')\n```\n```text\noutput\n```\n",
        encoding="utf-8",
    )

    baseline = tmp_path / "model_readme_baseline.txt"
    baseline.write_text("models/fixed/README.md\n", encoding="utf-8")
    monkeypatch.setattr(check, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(check, "MODEL_READMES", [new_readme, fixed_readme])
    monkeypatch.setattr(check, "MODEL_README_BASELINE_PATH", baseline)
    monkeypatch.setattr(check, "check", check.assert_model_readme_usage_baseline)

    assert check.main([]) == 1
    assert capsys.readouterr().err == (
        "New model README usage-output violations:\n"
        "  + models/new/README.md: first python fence must be followed by a text fence\n"
        "Stale model README usage-output baseline entries:\n"
        "  - models/fixed/README.md\n"
    )


def test_model_readme_baseline_flag_preserves_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    violating_readme = tmp_path / "models" / "violating" / "README.md"
    passing_readme = tmp_path / "models" / "passing" / "README.md"
    violating_readme.parent.mkdir(parents=True)
    passing_readme.parent.mkdir(parents=True)
    violating_readme.write_text("```python\nprint('output')\n```\n", encoding="utf-8")
    passing_readme.write_text(
        "```python\nprint('output')\n```\n```text\noutput\n```\n",
        encoding="utf-8",
    )

    baseline = tmp_path / "model_readme_baseline.txt"
    header = b"# Policy\r\n# Keep this header\n"
    baseline.write_bytes(header + b"models/stale/README.md\n")
    monkeypatch.setattr(check, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(check, "MODEL_READMES", [violating_readme, passing_readme])
    monkeypatch.setattr(check, "MODEL_README_BASELINE_PATH", baseline)

    assert check.main(["--write-baseline"]) == 0

    entries = {
        line
        for line in baseline.read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    }
    assert baseline.read_bytes().startswith(header)
    assert entries == {"models/violating/README.md"}


def test_model_readme_cli_forwards_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []

    def fake_main(argv: list[str]) -> int:
        seen.extend(argv)
        return 17

    monkeypatch.setattr(
        sys,
        "argv",
        ["devharness", "check", "model-readmes", "--write-baseline"],
    )
    monkeypatch.setattr(check, "main", fake_main)

    assert cli.main() == 17
    assert seen == ["--write-baseline"]


def test_scheduler_loading_cli_dispatches_to_checker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from devharness.checks.scheduler_loading import check as scheduler_loading

    seen: list[str] = []

    def fake_main(argv: list[str]) -> int:
        seen.extend(argv)
        return 17

    monkeypatch.setattr(sys, "argv", ["devharness", "check", "scheduler-loading"])
    monkeypatch.setattr(scheduler_loading, "main", fake_main)

    assert cli.main() == 17
    assert seen == []


def test_jaxtyping_cli_forwards_options(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def fake_main(argv: list[str]) -> int:
        seen.extend(argv)
        return 17

    monkeypatch.setattr(
        sys,
        "argv",
        ["devharness", "check", "jaxtyping-annotations", "--write-baseline"],
    )
    monkeypatch.setattr(jaxtyping_annotations, "main", fake_main)

    assert cli.main() == 17
    assert seen == ["--write-baseline"]


def test_model_readme_cli_reports_failing_fixture(tmp_path: Path) -> None:
    fixture = tmp_path / "repository"
    archive = subprocess.run(
        ["git", "archive", "HEAD"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
    )
    fixture.mkdir()
    with tarfile.open(fileobj=io.BytesIO(archive.stdout), mode="r:") as tar:
        tar.extractall(fixture)
    readme = fixture / "README.md"
    lines = readme.read_text(encoding="utf-8").splitlines(keepends=True)
    header_index = next(
        index for index, line in enumerate(lines) if line.startswith("| Model ")
    )
    lines[header_index] = (
        "| Model | Content | Conditioning | Venue | Runtime | Datasets | Ckpt | Train |\n"
    )
    readme.write_text(
        "".join(lines),
        encoding="utf-8",
    )

    result = _run_model_readmes_cli(fixture)

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr == (
        f"{fixture / 'README.md'}: Models table must use "
        "Model, Task, Content, Venue, Ckpt, Train\n"
    )


def test_citation_contract_accepts_matching_arxiv_metadata() -> None:
    text = """# Model Card for Example

[Paper](https://arxiv.org/abs/2406.02884)

## Citation

```bibtex
@misc{yang2024posterllava,
  title = {PosterLLaVa: Constructing a Unified Multi-modal Layout Generator},
  author = {Tao Yang and Yingmin Luo},
  year = {2024},
  eprint = {2406.02884},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = "https://arxiv.org/abs/2406.02884"
}
```
"""

    citation.assert_citation_bibtex(Path("models") / "example" / "README.md", text)


def test_citation_contract_rejects_arxiv_id_mismatch() -> None:
    text = """# Model Card for Example

[Paper](https://arxiv.org/abs/2406.02884)

## Citation

```bibtex
@misc{example2024,
  title = {Example},
  author = {Example Author},
  year = {2024},
  eprint = {2303.08137},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = "https://arxiv.org/abs/2303.08137"
}
```
"""

    with pytest.raises(AssertionError, match="Citation arXiv ids"):
        citation.assert_citation_bibtex(Path("models") / "example" / "README.md", text)


def test_citation_contract_rejects_missing_arxiv_bibtex_fields() -> None:
    text = """# Model Card for Example

[Paper](https://arxiv.org/abs/2406.02884)

## Citation

```bibtex
@misc{example2024,
  title = {Example},
  author = {Example Author},
  year = {2024},
  eprint = {2406.02884},
  archivePrefix = {arXiv},
  url = "https://arxiv.org/abs/2406.02884"
}
```
"""

    with pytest.raises(AssertionError, match="missing required fields"):
        citation.assert_citation_bibtex(Path("models") / "example" / "README.md", text)


def test_citation_contract_rejects_eprint_url_mismatch() -> None:
    text = """# Model Card for Example

[Paper](https://arxiv.org/abs/2406.02884)

## Citation

```bibtex
@misc{example2024,
  title = {Example},
  author = {Example Author},
  year = {2024},
  eprint = {2406.02884},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = "https://arxiv.org/abs/2303.08137"
}
```
"""

    with pytest.raises(AssertionError, match="does not match url"):
        citation.assert_citation_bibtex(Path("models") / "example" / "README.md", text)


def test_citation_contract_allows_conference_bibtex_without_eprint() -> None:
    text = """# Model Card for Example

[Paper](https://arxiv.org/abs/2303.08137)

## Citation

```bibtex
@inproceedings{example2023,
  title = {Example},
  author = {Example Author},
  booktitle = {Proceedings of Example Conference},
  year = {2023}
}
```
"""

    citation.assert_citation_bibtex(Path("models") / "example" / "README.md", text)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        (
            {"url": "https://arxiv.org/abs/2406.02884"},
            "missing required field eprint",
        ),
        (
            {
                "eprint": "2406.02884",
                "archiveprefix": "bibtex",
                "primaryclass": "cs.CV",
                "url": "https://arxiv.org/abs/2406.02884",
            },
            "archivePrefix must be arXiv",
        ),
        (
            {
                "eprint": "not-an-arxiv-id",
                "archiveprefix": "arXiv",
                "primaryclass": "cs.CV",
                "url": "https://arxiv.org/abs/2406.02884",
            },
            "eprint must contain an arXiv id",
        ),
        (
            {
                "eprint": "2406.02884",
                "archiveprefix": "arXiv",
                "primaryclass": "cs.CV",
                "url": "https://example.com/paper",
            },
            "url must be an arXiv abs URL",
        ),
    ],
)
def test_arxiv_bibtex_fields_reject_invalid_metadata(
    fields: dict[str, str], message: str
) -> None:
    with pytest.raises(AssertionError, match=message):
        citation._assert_arxiv_bibtex_fields(
            Path("models") / "example" / "README.md", fields
        )


def test_citation_contract_requires_bibtex_fence() -> None:
    with pytest.raises(AssertionError, match="must contain a bibtex code fence"):
        citation.assert_citation_bibtex(
            Path("models") / "example" / "README.md", "## Citation\nplain text\n"
        )


def test_citation_contract_accepts_arxiv_bibtex_without_body_id() -> None:
    text = """## Citation

```bibtex
@misc{example2024,
  eprint = {2406.02884},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = "https://arxiv.org/abs/2406.02884"
}
```
"""

    citation.assert_citation_bibtex(Path("models") / "example" / "README.md", text)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("### Parity Results\nNo badge", "missing vendor-parity badge"),
        (
            "### Parity Results\n![vendor-parity](https://img.shields.io/static/v1?message=wrong)",
            "does not match Parity Results",
        ),
    ],
)
def test_vendor_parity_badge_contract_rejects_invalid_badges(
    tmp_path: Path, text: str, message: str
) -> None:
    with pytest.raises(AssertionError, match=message):
        parity.assert_vendor_parity_badge(tmp_path / "README.md", text)


def test_vendor_parity_badge_contract_accepts_not_verified() -> None:
    text = (
        "### Parity Results\n"
        "vendor parity is not verified.\n"
        "![vendor-parity](https://img.shields.io/static/v1?message=not-verified)\n"
    )

    parity.assert_vendor_parity_badge(Path("models") / "example" / "README.md", text)


def test_reproducibility_contract_rejects_missing_link_and_walkthrough(
    tmp_path: Path,
) -> None:
    path = tmp_path / "models" / "example" / "README.md"
    with pytest.raises(AssertionError, match="must link REPRODUCING.md"):
        reproducing.assert_readme_reproducibility_link(path, "## Reproducibility\n")

    text = (
        "## Reproducibility\nSee "
        "https://github.com/creative-graphic-design/design-generators/blob/main/"
        "models/example/REPRODUCING.md\n```bash\nrun\n```"
    )
    with pytest.raises(AssertionError, match="must be a short link"):
        reproducing.assert_readme_reproducibility_link(path, text)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("Workflow order: download reference pytest", "uv package commands"),
        (
            "uv run --package example\nWorkflow order: download reference pytest convert from_pretrained\n/tmp/old",
            "stale reproducibility command shape",
        ),
        (
            "uv run --package example\nWorkflow order: download reference pytest convert checkpoints smoke",
            "prompt-only REPRODUCING.md must not mention converting checkpoints",
        ),
        (
            "uv run --package example\nWorkflow order: download reference pytest convert",
            "missing reproducibility step",
        ),
    ],
)
def test_reproducing_command_contract_rejects_invalid_documents(
    tmp_path: Path, text: str, message: str
) -> None:
    slug = "layout-gpt" if "prompt-only" in message else "example"
    path = tmp_path / "models" / slug / "REPRODUCING.md"
    with pytest.raises(AssertionError, match=message):
        reproducing.assert_reproducing_commands(path, text)


def test_banned_content_contract_rejects_credentials() -> None:
    token = "sk-" + "a" * 16
    with pytest.raises(AssertionError, match="sk-"):
        card.assert_banned_patterns(Path("models") / "example" / "README.md", token)


def test_card_parsing_helpers_cover_empty_and_inline_cases() -> None:
    assert card._frontmatter("plain") == ""
    assert card._frontmatter("---\nlicense: mit\n") == ""
    assert card._frontmatter_scalar("license: mit", "missing") is None
    assert card._frontmatter_list("license: mit", "datasets") == []
    assert card._dataset_display_name("custom") == "custom"
    assert (
        card._dataset_display_name("creative-graphic-design/Rico", "layoutganpp")
        == "RICO13"
    )
    assert card._dataset_display_name("rico13", "layoutganpp") == "RICO13"
    assert (
        card._dataset_display_name("creative-graphic-design/Rico", "layout-dm")
        == "RICO25"
    )
    assert card._dataset_display_name("rico25", "layout-dm") == "RICO25"
    assert card.semantic_badge_label("plain", "library") == "library"
    assert card.without_badges("A ![badge](url) B") == "A   B"
    assert card.markdown_link_spans("[link](url)")
    assert not card.in_any_span(0, [])
    assert card.inline_code_span_at("plain", 0) is None
    assert (
        card.without_frontmatter_and_code(
            "---\nlicense: mit\n---\ntext\n```\nhidden\n```\nvisible"
        )
        == "text\nvisible"
    )


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("plain", "missing YAML frontmatter"),
        ("---\nlicense: mit\n", "unterminated YAML frontmatter"),
        ("---\nlicense: mit\n---\n", "frontmatter missing language:"),
    ],
)
def test_frontmatter_contract_rejects_invalid_documents(
    tmp_path: Path, text: str, message: str
) -> None:
    with pytest.raises(AssertionError, match=message):
        card.assert_frontmatter(tmp_path / "README.md", text)


def test_frontmatter_policy_rejects_duplicates_and_invalid_pipeline() -> None:
    path = Path("models") / "example" / "README.md"
    with pytest.raises(AssertionError, match="has duplicates"):
        card.assert_frontmatter_list_unique(path, "tags:\n  - one\n  - one\n")

    with pytest.raises(AssertionError, match="pipeline_tag"):
        card.assert_pipeline_tag(
            path,
            "pipeline_tag: text",
            ("content-agnostic", "single-task", ("label",)),
        )

    with pytest.raises(AssertionError, match="must not be an image generation task"):
        card.assert_pipeline_tag(
            path,
            "pipeline_tag: other\nmodel-index:\n  - name: example\n"
            '    results:\n      - task:\n          type: "text-to-image"',
            ("content-agnostic", "single-task", ("label",)),
        )

    with pytest.raises(AssertionError, match="task.type must be 'other'"):
        card.assert_pipeline_tag(
            path,
            "pipeline_tag: other\nmodel-index:\n  - name: example\n"
            "    results:\n      - task:\n          type: text-classification",
            ("content-agnostic", "single-task", ("label",)),
        )


def test_pixel_vae_pipeline_metadata_supports_image_embeddings() -> None:
    path = Path("models") / "pixel-vae" / "README.md"
    card.assert_pipeline_tag(
        path,
        "pipeline_tag: image-feature-extraction\nmodel-index:\n"
        "  - name: example\n    results:\n      - task:\n"
        "          type: image-feature-extraction",
        ("content-agnostic", "single-task", ("label",)),
    )


@pytest.mark.parametrize("slug", ["layout-gpt", "collage-diffusion"])
def test_model_index_policy_rejects_wrong_weight_mode(slug: str) -> None:
    no_weight_path = Path("models") / slug / "README.md"
    weight_path = Path("models") / "layout-dm" / "README.md"
    with pytest.raises(AssertionError, match="prompt-only or code-only README"):
        card.assert_model_index_policy(no_weight_path, "model-index:\n")

    with pytest.raises(AssertionError, match="must include model-index"):
        card.assert_model_index_policy(weight_path, "pipeline_tag: other\n")


def test_card_and_parity_contracts_reject_missing_heading_and_bad_parity() -> None:
    path = Path("models") / "example" / "README.md"
    with pytest.raises(AssertionError, match="missing required heading"):
        card.assert_heading_order(path, "# Model Card for Example\n")

    with pytest.raises(AssertionError, match="Parity Results must contain"):
        parity.assert_parity_table(path, "### Parity Results\nplain\n")

    with pytest.raises(AssertionError, match="has no data rows"):
        parity.assert_parity_table(
            path, "### Parity Results\n| Name | Result |\n| --- | --- |\n"
        )

    with pytest.raises(AssertionError, match="numeric evidence"):
        parity.assert_parity_table(
            path,
            "### Parity Results\n| Name | Result |\n| --- | --- |\n| case | match |\n",
        )


def test_card_contracts_reject_bad_summary_and_code_fences() -> None:
    path = Path("models") / "layout-dm" / "README.md"
    with pytest.raises(AssertionError, match="missing model-card H1"):
        card.assert_model_summary_subject(path, "plain")

    with pytest.raises(AssertionError, match="first prose line"):
        card.assert_model_summary_subject(path, "# Model Card for LayoutDM\nWrong")

    with pytest.raises(AssertionError, match="untagged code fence"):
        card.assert_code_fences_tagged(path, "```\ncode\n```\n")

    with pytest.raises(AssertionError, match="unterminated code fence"):
        card.assert_code_fences_tagged(path, "```bash\ncode\n")

    with pytest.raises(AssertionError, match="heredoc examples"):
        card.assert_code_fences_tagged(path, "<<'PY'\ncode\nPY\n")


@pytest.mark.parametrize(
    ("line", "message"),
    [
        (
            "- **Model type:** architecture-and-task\n",
            "Model type line must match",
        ),
        (
            "- **Model type:** content-agnostic; task: single-task; conditioning: label\n",
            "Model type line must match",
        ),
        (
            "- **Model type:** image-aware; task: single-task; conditioning: none.\n",
            "category value",
        ),
        (
            "- **Model type:** Content-agnostic; task: single-task; conditioning: none.\n",
            "category value",
        ),
        (
            "- **Model type:** content-agnostic; task: single-task; conditioning: label-size.\n",
            "conditioning value",
        ),
        (
            "- **Model type:** content-agnostic; task: single-task; conditioning: content-image.\n",
            "conditioning value",
        ),
        (
            "- **Model type:** content-agnostic; task: task-agnostic; conditioning: label_size, label.\n",
            "canonical order",
        ),
        (
            "- **Model type:** content-agnostic; task: single-task; conditioning: label, label.\n",
            "must be unique",
        ),
        (
            "- **Model type:** content-agnostic; task: task-agnostic; conditioning: evaluation, label.\n",
            "must appear alone",
        ),
        (
            "- **Model type:** content-agnostic; task: unknown; conditioning: label.\n",
            "task value",
        ),
        (
            "- **Model type:** content-agnostic; task: task-agnostic; conditioning: label.\n",
            "single-task is required",
        ),
        (
            "- **Model type:** content-agnostic; task: single-task; conditioning: label, label_size.\n",
            "task-agnostic or task-aware",
        ),
        (
            "- **Model type:** content-agnostic; task: evaluation; conditioning: none.\n",
            "evaluation task requires",
        ),
        (
            "- **Model type:** content-agnostic; task: single-task; conditioning: evaluation.\n",
            "evaluation and saliency conditioning require matching task",
        ),
    ],
)
def test_model_type_contract_rejects_invalid_values(line: str, message: str) -> None:
    with pytest.raises(AssertionError, match=message):
        card.parse_model_type(Path("models") / "example" / "README.md", line)


def test_model_type_contract_accepts_content_image_conditioning() -> None:
    line = (
        "- **Model type:** content-aware; task: single-task; "
        "conditioning: content_image.\n"
    )

    assert card.parse_model_type(Path("models") / "example" / "README.md", line) == (
        "content-aware",
        "single-task",
        ("content_image",),
    )


def test_model_type_contract_rejects_missing_and_duplicate_lines() -> None:
    path = Path("models") / "example" / "README.md"
    with pytest.raises(AssertionError, match="exactly once"):
        card.parse_model_type(path, "plain")

    duplicate = (
        "- **Model type:** content-agnostic; task: single-task; conditioning: label.\n"
        * 2
    )
    with pytest.raises(AssertionError, match="exactly once"):
        card.parse_model_type(path, duplicate)


def test_model_type_contract_accepts_structured_line() -> None:
    assert card.parse_model_type(
        Path("models") / "example" / "README.md",
        "- **Model type:** content-aware; task: task-aware; conditioning: label, label_size.\n",
    ) == ("content-aware", "task-aware", ("label", "label_size"))


def test_model_type_contract_rejects_empty_conditioning_value() -> None:
    with pytest.raises(AssertionError, match="conditioning values cannot be empty"):
        card.parse_model_type(
            Path("models") / "example" / "README.md",
            "- **Model type:** content-agnostic; task: task-agnostic; conditioning: label_size, .\n",
        )


def _catalog_badge(kind: str, message: str) -> str:
    emojis = {
        ("task", "text-to-image"): "%F0%9F%8E%A8",
        ("task", "image-to-image"): "%F0%9F%8E%A8",
        ("content", "text"): "%F0%9F%93%9D",
        ("content", "layers + text"): "%F0%9F%A7%A9",
    }
    emoji = emojis.get(
        (kind, message),
        "%F0%9F%8E%AF" if kind == "task" else "%F0%9F%96%BC%EF%B8%8F",
    )
    colors = {
        "task-agnostic": "2f80ed",
        "task-aware": "9b51e0",
        "single-task": "6b7280",
        "text-to-image": "6b7280",
        "image-to-image": "6b7280",
        "content-agnostic": "2f80ed",
        "content-aware": "eb5757",
        "text": "2f80ed",
        "layers + text": "eb5757",
    }
    encoded_message = message.replace(" ", "%20").replace("+", "%2B")

    return (
        f"![{kind}: {message}](https://img.shields.io/static/v1?label={emoji}"
        f"&message={encoded_message}&color={colors[message]})"
    )


def _root_model_row(
    model: str,
    slug: str,
    task: str,
    content: str,
    training: str = "n/a",
) -> str:
    train = (
        "[![training: train](https://img.shields.io/static/v1?label=training&"
        "message=train&color=success)](models/"
        f"{slug}/TRAINING.md)"
        if training == "train"
        else "![training: n/a](https://img.shields.io/static/v1?label=training&"
        "message=n%2Fa&color=lightgrey)"
    )
    return (
        f"| [`{model}`](models/{slug}/README.md) | {_catalog_badge('task', task)} | "
        f"{_catalog_badge('content', content)} | "
        "![venue: CVPR 2023](https://img.shields.io/static/v1?label=venue&"
        "message=CVPR%202023&color=0076a8) | "
        "[![checkpoint: ckpt](https://img.shields.io/static/v1?label=checkpoint&"
        f"message=ckpt&color=success)](models/{slug}/REPRODUCING.md) | {train} |"
    )


def _docs_model_row(task: str, content: str = "content-agnostic") -> str:
    return (
        f"| [`LayoutDM`](api/models/layout-dm/) | {_catalog_badge('task', task)} | "
        f"{_catalog_badge('content', content)} | "
        "![venue: CVPR 2023](https://img.shields.io/static/v1?"
        "label=%F0%9F%8E%93&message=CVPR%202023&color=0076a8) | "
        "[![checkpoint: ckpt](https://img.shields.io/static/v1?label=%F0%9F%92%BE&"
        "message=ckpt&color=success)](models/layout-dm/REPRODUCING.md) | "
        "[![training: train](https://img.shields.io/static/v1?label=%F0%9F%8F%8B%EF%B8%8F&"
        "message=train&color=success)](models/layout-dm/TRAINING.md) | "
        "[Paper](https://arxiv.org/abs/2303.03755) | "
        "[README](models/layout-dm/README.md) |"
    )


def test_root_model_badge_fixer_rewrites_stale_value_and_then_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(
        "![models](https://img.shields.io/static/v1?label=models&message=31&color=purple)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(fix_badge, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(fix_badge, "model_member_count", lambda: 32)

    assert fix_badge.main() == 1
    assert readme.read_text(encoding="utf-8") == (
        "![models](https://img.shields.io/static/v1?label=models&message=32&color=purple)\n"
    )
    assert capsys.readouterr().out == f"{readme}: models badge updated to 32\n"

    assert fix_badge.main() == 0
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    ("rows", "missing", "extra"),
    [
        (["laygen"], ["posgen"], []),
        (["laygen", "posgen", "unused"], [], ["unused"]),
    ],
)
def test_docs_index_libraries_table_matches_workspace_members(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rows: list[str],
    missing: list[str],
    extra: list[str],
) -> None:
    index = tmp_path / "index.md"
    library_rows = "\n".join(
        f"| [![library: {slug}](https://img.shields.io/static/v1?label=library&"
        f"message={slug}&color=2f80ed)](api/libraries/{slug}/) | Description | "
        f"[README](lib/{slug}/README.md) |"
        for slug in rows
    )
    index.write_text(
        "## Libraries\n\n"
        f"| {' | '.join(DOCS_LIBRARY_TABLE_HEADER)} |\n"
        f"| {' | '.join('---' for _ in DOCS_LIBRARY_TABLE_HEADER)} |\n"
        f"{library_rows}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        root_readme, "library_member_slugs", lambda: {"laygen", "posgen"}
    )

    docs_slugs = root_readme.docs_library_slugs(index)

    with pytest.raises(AssertionError) as exc_info:
        root_readme.assert_docs_libraries_table_matches_members(docs_slugs, index)

    assert str(exc_info.value) == (
        f"{index}: Libraries table mismatch: missing={missing}, extra={extra}"
    )


def test_root_models_table_accepts_linked_model_names_and_reproduction_badges(
    tmp_path: Path,
) -> None:
    _write_model_type_fixture(
        tmp_path,
        "layoutformerpp",
        "- **Model type:** content-agnostic; task: task-aware; conditioning: unconditional, label, "
        "label_size, completion, refinement, relation.\n",
    )
    readme = tmp_path / "README.md"
    readme.write_text(
        f"""# Example

## Models

| Model | Task | Content | Venue | Ckpt | Train |
| :--- | :--- | :--- | :---: | --- | --- |
{_root_model_row("LayoutFormer++", "layoutformerpp", "task-aware", "content-agnostic", "train")}

## Libraries
""",
        encoding="utf-8",
    )

    assert root_readme.root_model_slugs(
        readme,
        ROOT_MODEL_TABLE_HEADER,
        "models/<slug>/README.md",
        tmp_path,
    ) == ["layoutformerpp"]


def test_root_models_table_rejects_duplicate_model_slugs_with_diagnostic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_model_type_fixture(
        tmp_path,
        "layout-dm",
        "- **Model type:** content-agnostic; task: task-agnostic; conditioning: unconditional, label, "
        "label_size, completion, refinement.\n",
    )
    row = _root_model_row(
        "LayoutDM",
        "layout-dm",
        "task-agnostic",
        "content-agnostic",
        training="train",
    )
    readme = tmp_path / "README.md"
    readme.write_text(
        f"""# Example

## Models

| Model | Task | Content | Venue | Ckpt | Train |
| --- | --- | --- | --- | --- | --- |
{row}
{row}

## Libraries
""",
        encoding="utf-8",
    )

    slugs = root_readme.root_model_slugs(
        readme,
        ROOT_MODEL_TABLE_HEADER,
        "models/<slug>/README.md",
        tmp_path,
    )
    monkeypatch.setattr(root_readme, "model_member_slugs", lambda: {"layout-dm"})

    with pytest.raises(AssertionError, match="duplicate model slug.*layout-dm"):
        root_readme.assert_root_models_table_matches_members(slugs, readme)


def test_root_models_table_escapes_link_pattern_punctuation(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(
        "## Models\n\n"
        "| Model | Task | Content | Venue | Ckpt | Train |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
        f"| [`LayoutDM`](models/layout-dm/READMExmd) | {_catalog_badge('task', 'task-agnostic')} | "
        f"{_catalog_badge('content', 'content-agnostic')} | ![venue: CVPR 2023](https://img.shields.io/static/v1?"
        "label=venue&message=CVPR%202023&color=0076a8) | "
        "[![checkpoint: ckpt](https://img.shields.io/static/v1?label=checkpoint&"
        "message=ckpt&color=success)](models/layout-dm/REPRODUCING.md) | "
        "![training: n/a](https://img.shields.io/static/v1?label=training&"
        "message=n%2Fa&color=lightgrey) |\n\n"
        "## Libraries\n",
        encoding="utf-8",
    )

    with pytest.raises(AssertionError, match="must link models/<slug>/README.md"):
        root_readme.root_model_slugs(
            readme,
            ROOT_MODEL_TABLE_HEADER,
            "models/<slug>/README.md",
            tmp_path,
        )


def test_root_models_table_rejects_unknown_model_link_with_diagnostic(
    tmp_path: Path,
) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(
        "## Models\n\n"
        "| Model | Task | Content | Venue | Ckpt | Train |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
        f"{_root_model_row('DLTX', 'dltx', 'task-agnostic', 'content-agnostic')}\n\n"
        "## Libraries\n",
        encoding="utf-8",
    )

    with pytest.raises(AssertionError) as exc_info:
        root_readme.root_model_slugs(
            readme,
            ROOT_MODEL_TABLE_HEADER,
            "models/<slug>/README.md",
            tmp_path,
        )

    assert str(exc_info.value) == (
        f"{readme}: Models table package dltx has no models/dltx/README.md"
    )


def _write_model_type_fixture(root: Path, slug: str, line: str) -> None:
    model_readme = root / "models" / slug / "README.md"
    model_readme.parent.mkdir(parents=True)
    model_readme.write_text(line, encoding="utf-8")


def test_root_model_table_rejects_content_mismatch(tmp_path: Path) -> None:
    _write_model_type_fixture(
        tmp_path,
        "layout-dm",
        "- **Model type:** content-agnostic; task: task-agnostic; conditioning: unconditional, label, "
        "label_size, completion, refinement.\n",
    )
    readme = tmp_path / "README.md"
    readme.write_text(
        "## Models\n\n"
        "| Model | Task | Content | Venue | Ckpt | Train |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
        f"| [`LayoutDM`](models/layout-dm/README.md) | {_catalog_badge('task', 'task-agnostic')} | "
        f"{_catalog_badge('content', 'content-aware')} | "
        "![venue: CVPR 2023](https://img.shields.io/static/v1?label=venue&"
        "message=CVPR%202023&color=0076a8) | "
        "[![checkpoint: ckpt](https://img.shields.io/static/v1?label=checkpoint&"
        "message=ckpt&color=success)](models/layout-dm/REPRODUCING.md) | "
        "[![training: train](https://img.shields.io/static/v1?label=training&"
        "message=train&color=success)](models/layout-dm/TRAINING.md) |\n\n"
        "## Libraries\n",
        encoding="utf-8",
    )

    with pytest.raises(AssertionError, match="package layout-dm Content cell"):
        root_readme.root_model_slugs(
            readme,
            ROOT_MODEL_TABLE_HEADER,
            "models/<slug>/README.md",
            tmp_path,
        )


def test_root_model_table_rejects_task_mismatch(tmp_path: Path) -> None:
    _write_model_type_fixture(
        tmp_path,
        "layout-dm",
        "- **Model type:** content-agnostic; task: task-aware; conditioning: unconditional, label, "
        "label_size, completion, refinement.\n",
    )
    readme = tmp_path / "README.md"
    readme.write_text(
        "## Models\n\n"
        "| Model | Task | Content | Venue | Ckpt | Train |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
        f"| [`LayoutDM`](models/layout-dm/README.md) | {_catalog_badge('task', 'task-agnostic')} | "
        f"{_catalog_badge('content', 'content-agnostic')} | "
        "![venue: CVPR 2023](https://img.shields.io/static/v1?label=venue&"
        "message=CVPR%202023&color=0076a8) | "
        "[![checkpoint: ckpt](https://img.shields.io/static/v1?label=checkpoint&"
        "message=ckpt&color=success)](models/layout-dm/REPRODUCING.md) | "
        "[![training: train](https://img.shields.io/static/v1?label=training&"
        "message=train&color=success)](models/layout-dm/TRAINING.md) |\n\n"
        "## Libraries\n",
        encoding="utf-8",
    )

    with pytest.raises(AssertionError, match="package layout-dm Task cell"):
        root_readme.root_model_slugs(
            readme,
            ROOT_MODEL_TABLE_HEADER,
            "models/<slug>/README.md",
            tmp_path,
        )


def test_docs_index_model_table_accepts_matching_model_type(tmp_path: Path) -> None:
    _write_model_type_fixture(
        tmp_path,
        "layout-dm",
        "- **Model type:** content-agnostic; task: task-agnostic; conditioning: unconditional, label, "
        "label_size, completion, refinement.\n",
    )
    docs = tmp_path / "docs"
    docs.mkdir()
    index = docs / "index.md"
    index.write_text(
        "## Models\n\n"
        "| Model | Task | Content | Venue | Weights | Training | Paper | Docs |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        f"{_docs_model_row('task-agnostic')}\n",
        encoding="utf-8",
    )

    assert root_readme.root_model_slugs(
        index,
        DOCS_MODEL_TABLE_HEADER,
        "api/models/<slug>/",
        tmp_path,
    ) == ["layout-dm"]


def test_docs_index_model_table_rejects_task_mismatch(tmp_path: Path) -> None:
    _write_model_type_fixture(
        tmp_path,
        "layout-dm",
        "- **Model type:** content-agnostic; task: task-aware; conditioning: unconditional, label, "
        "label_size, completion, refinement.\n",
    )
    docs = tmp_path / "docs"
    docs.mkdir()
    index = docs / "index.md"
    index.write_text(
        "## Models\n\n"
        "| Model | Task | Content | Venue | Weights | Training | Paper | Docs |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        f"{_docs_model_row('task-agnostic')}\n",
        encoding="utf-8",
    )

    with pytest.raises(
        AssertionError,
        match="docs/index.md: Models table package layout-dm Task cell",
    ):
        root_readme.root_model_slugs(
            index,
            DOCS_MODEL_TABLE_HEADER,
            "api/models/<slug>/",
            tmp_path,
        )


def test_docs_index_model_table_reports_missing_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_model_type_fixture(
        tmp_path,
        "layout-dm",
        "- **Model type:** content-agnostic; task: task-agnostic; conditioning: unconditional, label, "
        "label_size, completion, refinement.\n",
    )
    docs = tmp_path / "docs"
    docs.mkdir()
    index = docs / "index.md"
    index.write_text(
        "## Models\n\n"
        "| Model | Task | Content | Venue | Weights | Training | Paper | Docs |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        f"{_docs_model_row('task-agnostic')}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        root_readme, "model_member_slugs", lambda: {"layout-dm", "layout-flow"}
    )

    slugs = root_readme.root_model_slugs(
        index,
        DOCS_MODEL_TABLE_HEADER,
        "api/models/<slug>/",
        tmp_path,
    )
    with pytest.raises(AssertionError, match="docs/index.md: Models table mismatch"):
        root_readme.assert_root_models_table_matches_members(slugs, index)


def test_root_models_table_rejects_metadata_columns(
    tmp_path: Path,
) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(
        """# Example

## Models

| Model | Venue | Runtime | Datasets | Ckpt | Train |
| --- | --- | --- | --- | --- | --- |
| [`LayoutDM`](models/layout-dm/README.md) | ![venue: CVPR 2023](https://img.shields.io/static/v1?label=%F0%9F%8E%93&message=CVPR%202023&color=0076a8) | `🧨diffusers` | ![dataset: PubLayNet](https://img.shields.io/static/v1?label=%F0%9F%97%82%EF%B8%8F&message=PubLayNet&color=2f80ed) | [![checkpoint: ckpt](https://img.shields.io/static/v1?label=%F0%9F%92%BE&message=ckpt&color=success)](models/layout-dm/REPRODUCING.md) | ![training: n/a](https://img.shields.io/static/v1?label=%F0%9F%8F%8B%EF%B8%8F&message=n%2Fa&color=lightgrey) |

## Libraries
""",
        encoding="utf-8",
    )

    with pytest.raises(
        AssertionError, match="Model, Task, Content, Venue, Ckpt, Train"
    ):
        root_readme.root_model_slugs(
            readme,
            ROOT_MODEL_TABLE_HEADER,
            "models/<slug>/README.md",
            tmp_path,
        )


def test_model_readme_reproducibility_rejects_repo_root_link(tmp_path: Path) -> None:
    readme = tmp_path / "models" / "layout-dm" / "README.md"
    readme.parent.mkdir(parents=True)
    readme.write_text(
        """# Model Card for LayoutDM

## Reproducibility

See [REPRODUCING.md](models/layout-dm/REPRODUCING.md) for commands.

## Environmental Impact
""",
        encoding="utf-8",
    )

    with pytest.raises(
        AssertionError, match="blob/main/models/layout-dm/REPRODUCING.md"
    ):
        reproducing.assert_readme_reproducibility_link(
            readme, readme.read_text(encoding="utf-8")
        )


def test_root_models_table_requires_training_link_when_file_exists(
    tmp_path: Path,
) -> None:
    _write_model_type_fixture(
        tmp_path,
        "layout-flow",
        "- **Model type:** content-agnostic; task: task-agnostic; conditioning: unconditional, label, "
        "label_size, completion, refinement.\n",
    )
    readme = tmp_path / "README.md"
    readme.write_text(
        f"""# Example

## Models

| Model | Task | Content | Venue | Ckpt | Train |
| --- | --- | --- | --- | --- | --- |
{_root_model_row("LayoutFlow", "layout-flow", "task-agnostic", "content-agnostic", "train")}

## Libraries
""",
        encoding="utf-8",
    )

    assert root_readme.root_model_slugs(
        readme,
        ROOT_MODEL_TABLE_HEADER,
        "models/<slug>/README.md",
        tmp_path,
    ) == ["layout-flow"]


def test_root_readme_table_helpers_reject_malformed_cells() -> None:
    with pytest.raises(AssertionError, match="missing Models table"):
        root_readme._root_packages_table_lines("## Models\n\nplain")

    with pytest.raises(AssertionError, match="malformed markdown table row"):
        root_readme._split_markdown_table_row("plain")

    assert not root_readme._is_markdown_table_separator("| --- |", 2)
    assert root_readme._badge_message("plain", "https://example.com", "library") is None
    assert root_readme._linked_static_badge("plain", "library") is None
    assert root_readme._static_badge_messages("plain", "library") == []

    with pytest.raises(AssertionError, match="badge missing color"):
        root_readme._static_badge_colors(
            "![library: laygen](https://img.shields.io/static/v1?label=library&message=laygen)",
            "library",
        )


def test_root_reproduction_cells_require_valid_badges(tmp_path: Path) -> None:
    path = tmp_path / "README.md"
    with pytest.raises(AssertionError, match="one linked checkpoint"):
        root_readme._assert_root_reproduction_cells(
            path,
            "layout-dm",
            "![checkpoint: ckpt](https://img.shields.io/static/v1?label=checkpoint&message=ckpt&color=success)",
            "![training: n/a](https://img.shields.io/static/v1?label=training&message=n%2Fa&color=lightgrey)",
        )

    with pytest.raises(AssertionError, match="must not link training badge"):
        root_readme._assert_root_reproduction_cells(
            path,
            "basnet",
            "[![checkpoint: ckpt](https://img.shields.io/static/v1?label=checkpoint&message=ckpt&color=success)](models/basnet/REPRODUCING.md)",
            "[![training: train](https://img.shields.io/static/v1?label=training&message=train&color=success)](models/basnet/TRAINING.md)",
        )


@pytest.mark.parametrize(
    "text",
    [
        "Transformers",
        "🤗pydantic-ai",
        "pydantic-ai",
    ],
)
def test_library_name_style_rejects_unannotated_names(
    tmp_path: Path, text: str
) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(text, encoding="utf-8")

    with pytest.raises(AssertionError):
        root_readme.assert_library_name_style(readme)


def test_linked_first_reference_policy_requires_dataset_links(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("creative-graphic-design/Rico", encoding="utf-8")

    with pytest.raises(AssertionError, match="dataset id must be linked"):
        root_readme.assert_linked_first_reference_policy(readme)


def test_install_helpers_cover_metadata_and_install_contract_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert card.section("# Title", "## Missing") == ""
    assert root_readme.normalize_root_repo_link("models/example/README.md") == (
        "models/example/README.md"
    )
    assert install._dependency_name("laygen[agents]>=1") == "laygen"
    assert install._dependency_direct_name("laygen[agents]>=1") == "laygen[agents]"
    assert install._pip_install_snippet([("example", "models/example")]).startswith(
        'pip install "example @ '
    )

    monkeypatch.setattr(install, "project_metadata", lambda _: {"project": "bad"})
    with pytest.raises(AssertionError, match=r"missing \[project\]"):
        install._project_name(tmp_path)

    monkeypatch.setattr(install, "project_metadata", lambda _: {"project": {}})
    with pytest.raises(AssertionError, match="project.name missing"):
        install._project_name(tmp_path)

    monkeypatch.setattr(
        install,
        "project_metadata",
        lambda _: {"project": {"dependencies": "bad"}},
    )
    with pytest.raises(AssertionError, match="dependencies must be a list"):
        install._project_dependencies(tmp_path)

    monkeypatch.setattr(install, "project_metadata", lambda _: {"tool": "bad"})
    assert install._workspace_source_names(tmp_path) == set()

    with pytest.raises(AssertionError, match="must include a pip install snippet"):
        install.assert_pip_install_snippet(
            tmp_path / "README.md",
            "## Install\n",
            [("example", "lib/example")],
            "Install",
        )


def test_expected_frontmatter_contract_reports_policy_errors() -> None:
    with pytest.raises(AssertionError, match="no expected frontmatter"):
        card.assert_expected_frontmatter(
            Path("models") / "example" / "README.md", "---\n---\n"
        )

    frontmatter = """---
license: mit
pipeline_tag: other
datasets:
  - creative-graphic-design/Rico
model-index:
  - name: Example
    results:
      - task:
          type: other
---
"""
    path = Path("models") / "layout-dm" / "README.md"
    model_readme = (
        f"{frontmatter}\n"
        "- **Model type:** content-agnostic; task: task-agnostic; "
        "conditioning: unconditional, label, label_size, completion, refinement.\n"
    )
    with pytest.raises(AssertionError, match="frontmatter license"):
        card.assert_expected_frontmatter(path, model_readme)

    with pytest.raises(AssertionError, match="datasets missing"):
        card.assert_expected_frontmatter(
            path, model_readme.replace("license: mit", "license: apache-2.0")
        )

    with pytest.raises(AssertionError, match="dataset badges"):
        card.assert_expected_frontmatter(
            path,
            model_readme.replace("license: mit", "license: apache-2.0").replace(
                "creative-graphic-design/Rico",
                "creative-graphic-design/Rico\n  - creative-graphic-design/PubLayNet",
            ),
        )


@pytest.mark.parametrize(
    ("project_metadata", "message"),
    [
        ({}, r"missing \[tool\]"),
        ({"tool": {}}, r"missing \[tool.design-generators\]"),
        ({"tool": {"design-generators": {}}}, "framework must be a string"),
        (
            {"tool": {"design-generators": {"framework": "other"}}},
            "expected exactly one base badge",
        ),
    ],
)
def test_card_runtime_contract_rejects_incomplete_metadata(
    monkeypatch: pytest.MonkeyPatch,
    project_metadata: dict[str, object],
    message: str,
) -> None:
    monkeypatch.setattr(card, "project_metadata", lambda _: project_metadata)

    with pytest.raises(AssertionError, match=message):
        card.assert_runtime_contract(
            Path("models") / "layout-dm" / "README.md",
            "---\nlibrary_name: other\n---\n",
        )


def test_runtime_contract_rejects_surface_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        card,
        "project_metadata",
        lambda _: {"tool": {"design-generators": {"framework": "other"}}},
    )
    text = """---
library_name: transformers
---
![base: other](https://img.shields.io/static/v1?label=base&message=other)
"""

    with pytest.raises(AssertionError, match="runtime mismatch"):
        card.assert_runtime_contract(Path("models") / "layout-dm" / "README.md", text)


def test_card_contracts_cover_prompt_and_unpublished_notes() -> None:
    path = Path("models") / "layout-gpt" / "README.md"
    with pytest.raises(
        AssertionError, match="prompt-only README contains stale model-package phrase"
    ):
        card.assert_prompt_only_readme(path, "converted checkpoint")

    with pytest.raises(
        AssertionError, match="prompt-only README must not mention converting"
    ):
        card.assert_prompt_only_readme(path, "convert checkpoints")

    with pytest.raises(AssertionError, match="missing runnable setup parts"):
        card.assert_unpublished_hub_get_started_note(
            path, "## Supported Checkpoints\n## How to Get Started with the Model\n"
        )

    code_only_path = Path("models") / "collage-diffusion" / "README.md"
    with pytest.raises(AssertionError, match="prompt-only or code-only Get Started"):
        card.assert_unpublished_hub_get_started_note(
            code_only_path,
            "## Supported Checkpoints\n## How to Get Started with the Model\n",
        )

    with pytest.raises(AssertionError, match="heredoc examples"):
        card.assert_unpublished_hub_get_started_note(
            Path("models") / "layout-dm" / "README.md",
            "## Supported Checkpoints\ncreative-graphic-design/x not-published\n"
            "## How to Get Started with the Model\n<<'PY'\n",
        )


def test_install_contract_requires_both_install_forms() -> None:
    path = Path("lib") / "laygen" / "README.md"
    with pytest.raises(AssertionError, match="direct-reference"):
        install.assert_lib_readme_install_contract(path, "## Install\n")

    direct = (
        'pip install "laygen @ git+https://github.com/creative-graphic-design/'
        'design-generators.git#subdirectory=lib/laygen"'
    )
    with pytest.raises(AssertionError, match="workspace uv sync"):
        install.assert_lib_readme_install_contract(path, f"## Install\n{direct}\n")


def test_card_contracts_require_expected_source_and_summary_subject() -> None:
    with pytest.raises(AssertionError, match="must link expected repository"):
        card.assert_expected_repository_links(
            Path("models") / "layout-gpt" / "README.md", "### Model Sources\n"
        )

    with pytest.raises(AssertionError, match="first prose line"):
        card.assert_model_summary_subject(
            Path("models") / "layout-dm" / "README.md",
            "# Model Card for LayoutDM\nThis package implements LayoutDM.\n",
        )

    card.assert_model_summary_subject(
        Path("models") / "layout-dm" / "README.md",
        "# Model Card for LayoutDM\n"
        "LayoutDM (CVPR 2023) is a discrete diffusion model for layout generation.\n",
    )
    card.assert_model_summary_subject(
        Path("models") / "lama" / "README.md",
        "# Model Card for LaMa\n"
        "<!-- intro comment -->\n"
        "![badge](https://img.shields.io/badge/test-ok)\n"
        "LaMa fills masked regions of RGB images using fast Fourier convolutions.\n",
    )


@pytest.mark.parametrize(
    "opening",
    [
        "This package ports LaMa into a transformers pipeline.",
        "This package loads the converted big-lama checkpoint.",
        "This package exposes LaMa as a pipeline.",
        "This package contains a LaMa processor.",
        "This package wraps LaMa in a pipeline.",
        "This package implements LaMa for inpainting.",
    ],
)
def test_model_summary_subject_rejects_wrapper_openings(opening: str) -> None:
    path = Path("models") / "lama" / "README.md"
    text = (
        "# Model Card for LaMa\n"
        "<!-- intro comment -->\n"
        "![badge](https://img.shields.io/badge/test-ok)\n"
        f"{opening}\n"
    )

    with pytest.raises(AssertionError, match="first prose line"):
        card.assert_model_summary_subject(path, text)


def test_library_name_style_accepts_linked_first_and_plain_later_mentions(
    tmp_path: Path,
) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(
        "---\nlibrary_name: diffusers\n---\n"
        "![🧨diffusers](https://img.shields.io/static/v1?label=framework&message=diffusers)\n"
        "```text\n`🧨diffusers` and `🤗transformers`\n```\n"
        "First [`🤗transformers`](https://huggingface.co/docs/transformers/index), "
        "[`🧨diffusers`](https://huggingface.co/docs/diffusers/index), and "
        "[`🤖pydantic-ai`](https://ai.pydantic.dev/); later use `transformers`, "
        "`diffusers`, and `pydantic-ai`.",
        encoding="utf-8",
    )

    root_readme.assert_library_name_style(readme)


def test_library_name_style_ignores_tilde_fenced_code(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(
        "~~~~text\n`🧨diffusers`\n~~~\n`diffusers`\n```\n~~~~~\n"
        "~~~text\n`🧨diffusers` and `diffusers`\n~~~\n"
        "First [`🧨diffusers`](https://huggingface.co/docs/diffusers/index), "
        "then `diffusers`.",
        encoding="utf-8",
    )

    root_readme.assert_library_name_style(readme)


def test_library_name_style_requires_link_on_first_mention(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("This package uses `diffusers` for inference.", encoding="utf-8")

    with pytest.raises(AssertionError, match="first diffusers mention must link"):
        root_readme.assert_library_name_style(readme)


def test_library_name_style_rejects_emoji_after_first_mention(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(
        "First [`🧨diffusers`](https://huggingface.co/docs/diffusers/index), "
        "then `🧨diffusers` again.",
        encoding="utf-8",
    )

    with pytest.raises(
        AssertionError, match="later diffusers mention must use `diffusers`"
    ):
        root_readme.assert_library_name_style(readme)


@pytest.mark.parametrize(
    ("emoji", "library", "expected_message"),
    [
        ("🤗", "transformers", "🤗 must annotate"),
        ("🧨", "diffusers", "🧨 must annotate"),
        ("🤖", "pydantic-ai", "🤖 must annotate"),
    ],
)
def test_runtime_emoji_contract_rejects_space_after_emoji(
    tmp_path: Path,
    emoji: str,
    library: str,
    expected_message: str,
) -> None:
    readme = tmp_path / "README.md"
    runtime_label = f"`{emoji} {library}`"
    readme.write_text(f"This package uses {runtime_label}.", encoding="utf-8")

    with pytest.raises(AssertionError, match=expected_message):
        root_readme.assert_library_name_style(readme)


def test_hugging_face_emoji_contract_rejects_unattached_emoji(
    tmp_path: Path,
) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(
        "First [`🧨diffusers`](https://huggingface.co/docs/diffusers/index) "
        "and stray 🤗.",
        encoding="utf-8",
    )

    with pytest.raises(AssertionError, match="must annotate"):
        root_readme.assert_library_name_style(readme)


def test_hugging_face_emoji_contract_rejects_emoji_outside_code_span(
    tmp_path: Path,
) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(
        "First 🤗 [`transformers`](https://huggingface.co/docs/transformers/index).",
        encoding="utf-8",
    )

    with pytest.raises(AssertionError, match="must annotate"):
        root_readme.assert_library_name_style(readme)


def test_diffusers_emoji_contract_rejects_unattached_emoji(
    tmp_path: Path,
) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(
        "First [`🤗transformers`](https://huggingface.co/docs/transformers/index) "
        "and stray 🧨.",
        encoding="utf-8",
    )

    with pytest.raises(AssertionError, match="must annotate"):
        root_readme.assert_library_name_style(readme)


def test_diffusers_emoji_contract_rejects_emoji_outside_code_span(
    tmp_path: Path,
) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(
        "First 🧨 [`diffusers`](https://huggingface.co/docs/diffusers/index).",
        encoding="utf-8",
    )

    with pytest.raises(AssertionError, match="must annotate"):
        root_readme.assert_library_name_style(readme)


def test_pip_install_contract_reports_expected_direct_url_example() -> None:
    section = """Clone this repository first.

```bash
uv sync --package layout-dm
```
"""

    with pytest.raises(AssertionError, match="Expected example") as exc_info:
        install.assert_pip_install_snippet(
            Path("models") / "layout-dm" / "README.md",
            section,
            [
                ("laygen", "lib/laygen"),
                ("layout-dm", "models/layout-dm"),
            ],
            "How to Get Started",
        )

    message = str(exc_info.value)
    assert "laygen @ git+https://github.com/creative-graphic-design" in message
    assert "subdirectory=models/layout-dm" in message


def test_library_pip_install_contract_accepts_direct_url() -> None:
    section = """Install directly from this repository.

```bash
pip install "laygen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen"
```
"""

    install.assert_pip_install_snippet(
        Path("lib") / "laygen" / "README.md",
        section,
        [("laygen", "lib/laygen")],
        "Install",
    )


def test_library_pip_install_contract_accepts_source_archive() -> None:
    fence = chr(96) * 3
    archive_url = (
        "https://github.com/creative-graphic-design/design-generators/archive/main.zip"
    )
    section = (
        "Install directly from this repository.\n\n" + fence + "bash\npip install "
        f'"laygen @ {archive_url}#subdirectory=lib/laygen"\n' + fence
    )

    install.assert_pip_install_snippet(
        Path("lib") / "laygen" / "README.md",
        section,
        [("laygen", "lib/laygen")],
        "Install",
    )


def test_model_install_contract_accepts_source_archives() -> None:
    fence = chr(96) * 3
    archive_url = (
        "https://github.com/creative-graphic-design/design-generators/archive/main.zip"
    )
    text = (
        "# Model Card for Collage Diffusion\n\n"
        "## How to Get Started with the Model\n\n" + fence + "bash\npip install \\\n"
        f'  "laygen @ {archive_url}#subdirectory=lib/laygen" \\\n'
        f'  "collage-diffusion @ {archive_url}#subdirectory=models/collage-diffusion"\n'
        + fence
        + "\n\n## Training Details\n"
    )

    install.assert_model_pip_install_snippet(
        REPO_ROOT / "models" / "collage-diffusion" / "README.md",
        text,
    )


def test_model_install_contract_requires_workspace_model_dependencies() -> None:
    text = """# Model Card for SmartText

## How to Get Started with the Model

```bash
pip install \\
  "laygen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen" \\
  "smarttext @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/smarttext"
```

## Training Details
"""

    with pytest.raises(AssertionError, match="models/basnet"):
        install.assert_model_pip_install_snippet(
            REPO_ROOT / "models" / "smarttext" / "README.md",
            text,
        )


@pytest.mark.parametrize(
    ("line", "task", "other_task", "conditioning", "expected"),
    [
        (
            "- **Model type:** image generation; task: text-to-image; conditioning: text.\n",
            "text-to-image",
            "image-to-image",
            "text",
            ("image generation", "text-to-image", ("text",)),
        ),
        (
            "- **Model type:** image generation; task: image-to-image; conditioning: layers, text.\n",
            "image-to-image",
            "text-to-image",
            "layers + text",
            ("image generation", "image-to-image", ("layers", "text")),
        ),
    ],
)
def test_image_generation_frontmatter_contract_follows_task(
    monkeypatch: pytest.MonkeyPatch,
    line: str,
    task: str,
    other_task: str,
    conditioning: str,
    expected: tuple[str, str, tuple[str, ...]],
) -> None:
    path = Path("models") / "example" / "README.md"
    monkeypatch.setitem(
        card.EXPECTED_FRONTMATTER,
        "example",
        {"license": "mit", "datasets": []},
    )
    model_type = card.parse_model_type(path, line)

    assert model_type == expected

    def model_readme(pipeline_tag: str, model_index_tasks: tuple[str, ...]) -> str:
        results = "".join(
            f"      - task:\n          type: {model_index_task}\n"
            "        dataset:\n          type: example-dataset\n"
            "          name: Example\n          args:\n"
            "            metadata:\n              task:\n"
            f"                type: {other_task}\n"
            "            results:\n              - task:\n"
            f"                  type: {other_task}\n"
            "        metrics:\n          - type: example-metric\n"
            "            value: 0.5\n"
            for model_index_task in model_index_tasks
        )
        return (
            f"---\nlicense: mit\npipeline_tag: {pipeline_tag}\ndatasets:\n"
            f"model-index:\n  - name: Example\n    results:\n{results}---\n{line}"
        )

    card.assert_expected_frontmatter(path, model_readme(task, (task,)))
    with pytest.raises(AssertionError, match="pipeline_tag"):
        card.assert_expected_frontmatter(path, model_readme("other", (task,)))
    with pytest.raises(AssertionError, match="model-index task.type values"):
        card.assert_expected_frontmatter(path, model_readme(task, (task, other_task)))

    assert root_readme._model_catalog_badge_values(model_type) == (
        task,
        conditioning,
    )


@pytest.mark.parametrize(
    "model_index",
    [
        "model-index: [{name: Example, results: [{task: {type: text-to-image}}]}]",
        "model-index:\n    - name: Example\n      results:\n"
        "        - task:\n            type: text-to-image",
        "model-index:\n  - name: Example\n    results:\n"
        "      - task:\n          type: text-to-image\n"
        "        dataset:\n            type: example-dataset",
        "model-index:\n  - name: Example\n    results:\n"
        "      - dataset:\n          type: example-dataset\n"
        "        name: Example\n        task:\n"
        "          type: text-to-image",
        "model-index:\n  - results:\n      - task:\n          type: text-to-image",
        "model-index:\n  - name: &example Example\n    results:\n"
        "      - task:\n          type: text-to-image",
        "model-index:\n  - name: !example Example\n    results:\n"
        "      - task:\n          type: text-to-image",
        "model-index:\n  - name: *example\n    results:\n"
        "      - task:\n          type: text-to-image",
        "model-index:\n  - name: 16\n    results:\n"
        "      - task:\n          type: text-to-image",
        'model-index:\n  - name: "Example\u00e9"\n    results:\n'
        "      - task:\n          type: text-to-image",
        'model-index:\n  - name: "Example\\u007f"\n    results:\n'
        "      - task:\n          type: text-to-image",
    ],
)
def test_image_generation_frontmatter_rejects_unsupported_model_index_format(
    model_index: str,
) -> None:
    path = Path("models") / "example" / "README.md"
    text = f"pipeline_tag: text-to-image\n{model_index}"

    with pytest.raises(AssertionError, match="cannot read this model-index format"):
        card.assert_pipeline_tag(
            path,
            text,
            ("image generation", "text-to-image", ("text",)),
        )


def test_layout_frontmatter_rejects_image_generation_model_index_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = Path("models") / "example" / "README.md"
    monkeypatch.setitem(
        card.EXPECTED_FRONTMATTER,
        "example",
        {"license": "mit", "datasets": []},
    )
    text = (
        "---\nlicense: mit\npipeline_tag: other\ndatasets:\nmodel-index:\n"
        "  - name: Example\n    results:\n      - task:\n"
        "          type: other\n      - task:\n"
        "          type: image-to-image\n---\n"
        "- **Model type:** content-agnostic; task: single-task; "
        "conditioning: label.\n"
    )

    with pytest.raises(AssertionError, match="must not be an image generation task"):
        card.assert_expected_frontmatter(path, text)


@pytest.mark.parametrize(
    ("line", "message"),
    [
        (
            "- **Model type:** image generation; task: single-task; conditioning: text.\n",
            "image generation task value",
        ),
        (
            "- **Model type:** image generation; task: text-to-image; conditioning: label.\n",
            "conditioning value",
        ),
        (
            "- **Model type:** image generation; task: image-to-image; conditioning: text, layers.\n",
            "canonical order",
        ),
    ],
)
def test_image_generation_model_type_rejects_out_of_policy_values(
    line: str, message: str
) -> None:
    with pytest.raises(AssertionError, match=message):
        card.parse_model_type(Path("models") / "example" / "README.md", line)


@pytest.mark.parametrize(
    ("task", "conditioning", "line"),
    [
        (
            "text-to-image",
            "text",
            "- **Model type:** image generation; task: text-to-image; conditioning: text.\n",
        ),
        (
            "image-to-image",
            "layers + text",
            "- **Model type:** image generation; task: image-to-image; conditioning: layers, text.\n",
        ),
    ],
)
def test_docs_index_model_table_accepts_image_generation_models(
    tmp_path: Path, task: str, conditioning: str, line: str
) -> None:
    _write_model_type_fixture(tmp_path, "layout-dm", line)
    docs = tmp_path / "docs"
    docs.mkdir()
    index = docs / "index.md"
    index.write_text(
        "## Models\n\n"
        "| Model | Task | Content | Venue | Weights | Training | Paper | Docs |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        f"{_docs_model_row(task, conditioning)}\n",
        encoding="utf-8",
    )

    assert root_readme.root_model_slugs(
        index,
        DOCS_MODEL_TABLE_HEADER,
        "api/models/<slug>/",
        tmp_path,
    ) == ["layout-dm"]


def test_lib_readme_structure_accepts_scope_or_design_rules(tmp_path: Path) -> None:
    readme = tmp_path / "traingen" / "README.md"
    readme.parent.mkdir()
    text = """# traingen

## Install

## API

## Scope

## Pointers
"""
    card.assert_lib_readme_structure(readme, text)

    laygen_readme = tmp_path / "laygen" / "README.md"
    laygen_readme.parent.mkdir()
    card.assert_lib_readme_structure(
        laygen_readme,
        text.replace("# traingen", "# laygen").replace("## Scope", "## Design Rules"),
    )

    fenced = (
        "# traingen\n\n## Install\n\n```bash\n# comment\n## not a heading\n```"
        "\n\n## API\n\n## Scope\n\n## Pointers\n"
    )
    card.assert_lib_readme_structure(readme, fenced)


def test_lib_readme_structure_rejects_wrong_h1_or_heading(tmp_path: Path) -> None:
    readme = tmp_path / "posgen" / "README.md"
    readme.parent.mkdir()
    with pytest.raises(AssertionError, match="library README H1 must be '# posgen'"):
        card.assert_lib_readme_structure(
            readme,
            "# wrong\n\n## Install\n\n## API\n\n## Scope\n\n## Pointers\n",
        )

    with pytest.raises(
        AssertionError, match="missing required library heading '## API'"
    ):
        card.assert_lib_readme_structure(
            readme,
            "# posgen\n\n## Install\n\n## Current API\n\n## Scope\n\n## Pointers\n",
        )


def test_frontmatter_formatting_enforces_order_quoting_and_license_name(
    tmp_path: Path,
) -> None:
    readme = tmp_path / "mvanet" / "README.md"
    readme.parent.mkdir()
    with pytest.raises(AssertionError, match="missing YAML frontmatter"):
        card.assert_frontmatter_formatting(readme, "# Model Card for MVANet\n")

    valid = (
        "---\n"
        "language:\n  - en\n"
        'license: "other"\n'
        'license_name: "upstream-license-review-needed"\n'
        'license_link: "https://github.com/creative-graphic-design/design-generators"\n'
        'library_name: "transformers"\n'
        'pipeline_tag: "other"\n'
        'tags:\n  - "mvanet"\n  - "image-segmentation"\n'
        "---\n"
    )
    card.assert_frontmatter_formatting(readme, valid)

    misordered = (
        "---\n"
        'license: "mit"\n'
        "language:\n  - en\n"
        'library_name: "transformers"\n'
        'pipeline_tag: "other"\n'
        "---\n"
    )
    with pytest.raises(AssertionError, match="canonical order"):
        card.assert_frontmatter_formatting(readme, misordered)

    unquoted = (
        "---\n"
        "language:\n  - en\n"
        "license: mit\n"
        'library_name: "transformers"\n'
        'pipeline_tag: "other"\n'
        "---\n"
    )
    with pytest.raises(AssertionError, match="double-quoted"):
        card.assert_frontmatter_formatting(readme, unquoted)

    empty_quoted = (
        "---\n"
        "language:\n  - en\n"
        'license: ""\n'
        'library_name: "transformers"\n'
        'pipeline_tag: "other"\n'
        "---\n"
    )
    with pytest.raises(AssertionError, match="non-empty and double-quoted"):
        card.assert_frontmatter_formatting(readme, empty_quoted)

    missing_name = (
        "---\n"
        "language:\n  - en\n"
        'license: "other"\n'
        'library_name: "transformers"\n'
        'pipeline_tag: "other"\n'
        "---\n"
    )
    with pytest.raises(AssertionError, match="requires a non-empty license_name"):
        card.assert_frontmatter_formatting(readme, missing_name)

    legacy_review_needed = valid.replace(
        'license_name: "upstream-license-review-needed"',
        'license_name: "review-needed"',
    )
    with pytest.raises(AssertionError, match="upstream-license-review-needed"):
        card.assert_frontmatter_formatting(readme, legacy_review_needed)

    non_kebab_license_name = valid.replace(
        'license_name: "upstream-license-review-needed"',
        'license_name: "Custom_License"',
    )
    with pytest.raises(AssertionError, match="lowercase kebab-case"):
        card.assert_frontmatter_formatting(readme, non_kebab_license_name)

    missing_link = (
        "---\n"
        "language:\n  - en\n"
        'license: "other"\n'
        'license_name: "upstream-license-review-needed"\n'
        'library_name: "transformers"\n'
        'pipeline_tag: "other"\n'
        "---\n"
    )
    with pytest.raises(AssertionError, match="requires a license_link URL"):
        card.assert_frontmatter_formatting(readme, missing_link)

    non_url_link = (
        "---\n"
        "language:\n  - en\n"
        'license: "other"\n'
        'license_name: "upstream-license-review-needed"\n'
        'license_link: "unknown"\n'
        'library_name: "transformers"\n'
        'pipeline_tag: "other"\n'
        "---\n"
    )
    with pytest.raises(AssertionError, match="requires a license_link URL"):
        card.assert_frontmatter_formatting(readme, non_url_link)

    unquoted_tag = valid.replace('  - "mvanet"\n', "  - mvanet\n")
    with pytest.raises(
        AssertionError, match="frontmatter tag must be non-empty and double-quoted"
    ):
        card.assert_frontmatter_formatting(readme, unquoted_tag)

    uppercase_tag = valid.replace('  - "image-segmentation"\n', '  - "DIS5K"\n')
    with pytest.raises(AssertionError, match="frontmatter tag must be lowercase"):
        card.assert_frontmatter_formatting(readme, uppercase_tag)

    wrong_first_tag = valid.replace(
        '  - "mvanet"\n  - "image-segmentation"\n',
        '  - "image-segmentation"\n  - "mvanet"\n',
    )
    with pytest.raises(AssertionError, match="must start with the package slug"):
        card.assert_frontmatter_formatting(readme, wrong_first_tag)

    commented_valid = valid.replace(
        'tags:\n  - "mvanet"\n',
        'tags:\n  # Package slug first\n  - "mvanet"\n',
    )
    card.assert_frontmatter_formatting(readme, commented_valid)

    commented_bad_tag = valid.replace(
        'tags:\n  - "mvanet"\n  - "image-segmentation"\n',
        'tags:\n  # Package slug first\n  - "mvanet"\n  - "DIS5K"\n',
    )
    with pytest.raises(AssertionError, match="frontmatter tag must be lowercase"):
        card.assert_frontmatter_formatting(readme, commented_bad_tag)

    flow_tags = valid.replace(
        'tags:\n  - "mvanet"\n  - "image-segmentation"\n',
        'tags: ["mvanet", "image-segmentation"]\n',
    )
    with pytest.raises(AssertionError, match="non-empty block-style YAML list"):
        card.assert_frontmatter_formatting(readme, flow_tags)

    empty_tags = valid.replace(
        'tags:\n  - "mvanet"\n  - "image-segmentation"\n',
        "tags:\n",
    )
    with pytest.raises(AssertionError, match="non-empty block-style YAML list"):
        card.assert_frontmatter_formatting(readme, empty_tags)

    bad_indent_tags = valid.replace(
        '  - "mvanet"\n',
        '    - "mvanet"\n',
    )
    with pytest.raises(AssertionError, match="two-space '- ' indentation"):
        card.assert_frontmatter_formatting(readme, bad_indent_tags)


def test_model_card_h1_rejects_hub_repo_id(tmp_path: Path) -> None:
    readme = tmp_path / "mvanet" / "README.md"
    readme.parent.mkdir()
    card.assert_model_card_h1(readme, "# Model Card for MVANet\n")
    with pytest.raises(AssertionError, match="must be '# Model Card for MVANet'"):
        card.assert_model_card_h1(
            readme, "# Model Card for creative-graphic-design/mvanet-dis5k\n"
        )


def test_model_details_bullets_enforce_labels_and_spdx_casing(tmp_path: Path) -> None:
    readme = tmp_path / "sawna" / "README.md"
    readme.parent.mkdir()
    valid = (
        "## Model Details\n\n"
        "- **Language(s) (NLP):** English\n"
        "- **License:** Apache-2.0.\n"
    )
    card.assert_model_details_bullets(readme, valid)

    with pytest.raises(AssertionError, match=r"Language\(s\) \(NLP\)"):
        card.assert_model_details_bullets(
            readme, "## Model Details\n\n- **Language(s):** English\n"
        )

    with pytest.raises(AssertionError, match=r"instead of '- \*\*Code license:\*\*'"):
        card.assert_model_details_bullets(
            readme, "## Model Details\n\n- **Code license:** Apache-2.0.\n"
        )

    with pytest.raises(
        AssertionError, match=r"must include '- \*\*Language\(s\) \(NLP\):\*\*'"
    ):
        card.assert_model_details_bullets(
            readme, "## Model Details\n\n- **License:** MIT.\n"
        )

    with pytest.raises(AssertionError, match=r"must include '- \*\*License:\*\*'"):
        card.assert_model_details_bullets(
            readme, "## Model Details\n\n- **Language(s) (NLP):** English\n"
        )

    for bad_license in ("mit.", "Mit.", "Gpl-3.0"):
        with pytest.raises(AssertionError, match="canonical SPDX casing"):
            card.assert_model_details_bullets(
                readme,
                f"## Model Details\n\n- **Language(s) (NLP):** English\n- **License:** {bad_license}\n",
            )
