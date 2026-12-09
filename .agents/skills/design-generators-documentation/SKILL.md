---
name: design-generators-documentation
description: Use when writing or reviewing design-generators documentation, model cards, README files, API docstrings, reproduction instructions, or docs-site pages for a first-time reader.
---

# Documentation

Write for a first-time package user or contributor. State the intended reader before editing. Paths below are repository-root-relative unless stated otherwise.

## Read by document

| Document being changed          | Read when needed                                                                                                               |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| Model README or Hub card        | `.agents/skills/design-generators-model-conversion/references/model-readme-template.md`, package metadata and measured results |
| Shared library README           | `.agents/skills/design-generators-documentation/references/lib-readme-template.md` and the library's public API                |
| Inference reproduction commands | Package `REPRODUCING.md`, scripts and CLI help for the commands being documented                                               |
| Training procedure or result    | `design-generators-training-reproduction` skill, `docs/training-reproduction.md`, and `docs/templates/TRAINING.template.md`    |
| Shared API or ownership         | `docs/conventions.md`, `docs/architecture.md`, and the implementation being described                                          |
| Docs navigation or API pages    | `mkdocs.yml` and `tests/test_docs_generation.py`                                                                               |

Read the model issue and amendments when changing its scope, interface, or evidence claims. A typo or link correction does not require reading unrelated plans, external model pages, or training artifacts.

## Reader-first guidance

- Before finishing a package `README.md`, `TRAINING.md`, PR body, or issue evidence comment, ask a reader who has not seen the artifact to read only its opening, without additional context. Confirm that they can identify the question it addresses, the method used, the result, and what the result means or changes. If any part is missing, rewrite the opening before publishing.
- Follow the reader-first and no-hard-wrap rules in the repository's core `AGENTS.md`.
- Before publishing or approving a document, run a reduction pass: for every table column, table row, and sentence, state what a first-time reader would lose if it were deleted, and delete anything that loses nothing. A column that restates another column, a row whose owner cell already says what the row would add, and a sentence that repeats the section's opening principle are the usual casualties.
- Write facts and rules as reader-facing prose; do not expose work-history or evidence-receipt language without context.
- Keep SHA-256 values out of prose; link a committed record or put needed values in a file-and-checksum table with a verification command.
- For every sentence with an issue, PR, comment, or amendment link or reference, inspect each clause; count it as issue-first if a linked or referenced clause presents the issue, PR, comment, or amendment as setting, defining, authorizing, pinning, or limiting information the reader needs, even when the value is stated first. For example, `PR #N pins the value X` is in the class; `Value X. PR #N tracks follow-up status.` is not.
- Put a section where its subject belongs; do not grow a section merely where related work happened.
- Give every issue or pull-request reference a descriptive Markdown link, including references in headings.
- The reader-facing checker validates linked references, selected intro/conclusion wording, and duplicate headings in `docs/*.md` and model `TRAINING.md` files, and rejects `TODO`/`TBD`/`FIXME` markers and monorepo-internal `vendor/` paths in published `models/*/README.md` model cards.
- Treat excessive emotional intensity, redundant enumeration, and hedging as model-review targets for the slop review (the review of reader-facing text for machine-writing patterns); do not add them to this checker.
- An exact result is agreement from explicitly matched inputs, evaluator, checkpoint-selection rule, and a comparison criterion of bitwise or token-identical equality, with the criterion met; a tolerance criterion supports a within-tolerance claim, not an exact one.
- A confirmatory p-value is the result of a test and threshold named in the model issue plan or an amendment before the run.
- An exploratory p-value is any other p-value; label it exploratory, name the test and sample or seed scope, state that the result covers only the named samples or seeds and that a non-significant p-value does not show equivalence, and do not present it as confirmatory evidence.
- State rounding once per table or paragraph. Rounded values are not exact, and equal rounded values do not establish exact agreement. For example: `Values are rounded to two decimal places. Package and vendor alignment are 0.81 and 0.81. Exploratory two-sided Welch test, 10 training seeds per system: p = 0.42; this covers only these seeds and does not show equivalence.`

## Model README and model card

Use the README template for required metadata and headings. Keep its overview, paper link, and usage clear; use `devharness check model-readmes` as the executable check. Do not run a new model campaign to fill a missing result: report unavailable evidence explicitly.

Write model READMEs for package users, not reviewers. Omit compliance narration and internal-tooling walkthroughs; explain what exists and how to use it.

- For framework and library names, follow the naming rule in the [Model README template](.agents/skills/design-generators-model-conversion/references/model-readme-template.md).

- Diffusers usage examples follow the scheduler-loading policy in `docs/conventions.md`.
- Place pipelines and models on CUDA with `.to("cuda")` in inference examples; CPU placement signals an unsupported path ([issue #534](https://github.com/creative-graphic-design/design-generators/issues/534)). The README checker allows CPU only in direct `torch.Generator(device="cpu")` and `torch.load(..., map_location="cpu")` arguments.

- `devharness check model-readmes` checks that the first `python` usage fence is followed by a `text` fence. Human review confirms that the text is captured by running the snippet as written.

- Each model package README has exactly one structured classification line in the form `- **Model type:** <category>; task: <task>; conditioning: <comma-separated values>.` Category-specific values, task and conditioning relationships, Hugging Face `pipeline_tag`, and model-index task rules come from [the model catalog classification conventions](docs/conventions.md#model-catalog-classification). Do not add package-specific exceptions to those shared rules.
- Use pip direct-reference installation for package users, including unpublished workspace dependencies in the same command. Preserve clone/uv setup in How to Get Started when local checkpoints or prompt configurations are required before Hub publication. For Git URLs that fetch vendor submodules recursively, use a source archive URL with a subdirectory fragment. Pin the archive to the same commit as custom pipeline code in published Hub instructions.
- `### Parity Results` under `## Evaluation` contains measured cases, criteria, and results. `## Reproducibility` opens with how to rerun agreement checks and links to `models/<slug>/REPRODUCING.md`.
- Put copy-pasteable commands in the ordered `REPRODUCING.md` walkthrough. Include prerequisites, cache locations, downloads, reference generation, package comparison, and `pytest -m vendor_parity`. Also include conversion or prompt-configuration serialization, local loading, expected outputs, and required extras. Prose mentions do not replace these commands. A metadata export alone is not a generated model reference.
- For acceptance reruns, follow the [model-conversion parity procedure](.agents/skills/design-generators-model-conversion/SKILL.md#establish-inference-parity). Report passes and skips, and preserve package-specific dataset and condition sweeps.
- Generate each weight-backed Hub card separately from the package README. Use `laygen.common.model_card` and `huggingface_hub.ModelCard.from_template` with the official Hugging Face template. Keep planned Hub ids distinct from published checkpoints. Follow [repository tracking rules](AGENTS.md#tracking) for merge approval and publication status. [Hub publication ownership](docs/architecture.md#hub-publication-ownership) documents publisher metadata, the root workflow, and badge values.
- Environment-specific documentation must distinguish observed verification conditions from general requirements. Write "the currently verified setup is ..." or equivalent when only one machine/GPU/driver combination has been tested; do not present that setup as the package's inherent training environment.

## API and docs site

Public API docstrings feed the API reference. Use Google-style `Args`, `Returns`, `Raises`, and `Examples` as applicable. Examples should be runnable doctests when they need no heavyweight downloads or credentials.

Every `docs/**/*.md` page outside `docs/plans/` needs `icon: lucide/...` and non-empty `tags` frontmatter. The API reference uses committed `docs/api/<group>/<package>.md` stubs. Each stub has YAML frontmatter, includes the package README through `pymdownx.snippets`, has an `## API Reference` heading, and ends with only `::: <import_name>`. Use the package directory name for the stub filename and the import name from its `src/` tree. Configure `show_submodules: true` once in the global Python handler options in `mkdocs.yml`; keep navigation there and do not commit locally generated alternative API trees.

- Model READMEs wrap everything after the YAML front matter in `<!-- --8<-- [start:card] -->` and `<!-- --8<-- [end:card] -->` so the front matter stays off the docs page.
- Markdown code fences must be tagged. Use `bash` for executable shell commands and `text` for non-executable output, logs, or examples.

Package documents (`lib/*/README.md`, `models/*/README.md`, `models/*/TRAINING.md`, and `models/*/REPRODUCING.md`) link repository files with absolute GitHub URLs under the repository's `blob/main/` or `tree/main/` prefix because the same text is read on GitHub, included on the docs site, and reused on the Hub. The root README and skills use repo-root-relative links.

Model README `venue` badges use `color=purple` with `<VENUE>+<YEAR>` naming (for example `ACM+MM+2021`, `IEEE+TMM+2024`, `arXiv+2026`), and `license` badges must match YAML frontmatter (`license`/`license_name`). The root README and docs catalog use the fixed venue colors maintained by `scripts/check_readme_badges.py`.

## Verification

Run the documentation checks and strict site build in `docs/implementation-checklist.md#verification-commands`, plus required pre-commit gates. Use existing checker diagnostics to resolve structure, badge, link, training-evidence, and navigation failures. Syntax checks establish document consistency, not scientific reproduction.

- When a change touches `mkdocs.yml`, `docs/api/**`, or `docs/stylesheets/**`, inspect the rendered site with `zensical serve` or the built site and list each opened page URL in the PR `Verification` section with the navigation targets, rendered headings, API members, code blocks, and links checked on that page.

When editing templates or copyable examples, check required headings, status values, and prefixes against the consuming checker, and validate a filled example. Checking existing package documents alone does not validate their template.

Before review, check that the commands match the actual scripts and the claims match recorded evidence. Report unrun heavyweight commands and unavailable assets in the PR rather than presenting them as passes.

- Run the documentation and root gates through uv, and run the full pre-commit suite before opening a PR. Follow the PR requirements in [repository tracking rules](AGENTS.md#tracking).
