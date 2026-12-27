> [!NOTE]
> After reading this AGENTS.md, say: 🤖 I read the AGENTS.md for creative-graphic-design/design-generators.

# Agent Instructions

## Project

`design-generators` ports layout, poster, and graphic-design generation research repositories into Transformers/Diffusers-style packages that can load converted weights with `from_pretrained` and run inference immediately. Keep repository rules here stable and concise; procedural implementation guidance lives in repo-local skills.

## Sources Of Truth

- Stable targets and execution order live in [docs/roadmap.md](docs/roadmap.md), and cross-package dataset policy and sources live in [docs/data-sources.md](docs/data-sources.md); public interface policy lives in [docs/conventions.md](docs/conventions.md), shared-library structure lives in [docs/architecture.md](docs/architecture.md), and repository workflow lives here. Historical discussion lives in [issue #2](https://github.com/creative-graphic-design/design-generators/issues/2) and [issue #64 (shared library structure)](https://github.com/creative-graphic-design/design-generators/issues/64).
- The implementation checklist is [docs/implementation-checklist.md](docs/implementation-checklist.md). Check it before starting a model package and quote verification results in the PR body; historical checklist discussion lives in [issue #60](https://github.com/creative-graphic-design/design-generators/issues/60).
- A model issue's plan comment plus all later amendment comments define that model's design. Amendments override earlier plan text.

## Workspace

- Run member-specific commands with the member package selected: `uv run --package <name> ...`. Examples: `uv run --package laygen pytest`, `uv run --package layout-dm pytest`.
- Do not run plain root `uv run` against a member path when the command depends on that member's extras, dependency source mapping, or package metadata.
- Do not commit host-specific absolute filesystem paths. Pass runtime absolute paths through environment variables or CLI arguments; repository defaults must be repo-root-relative.

## Repo-Local Skills

- Skill source of truth is `.agents/skills/<name>/SKILL.md`.
- `.claude/skills` is a relative symlink to `.agents/skills` for Claude compatibility.
- Repo-local skills are named with the `design-generators-` prefix.
- Codex should read the relevant `.agents/skills/<name>/SKILL.md` directly when a repo-local skill applies.

### Model Conversion

- For model conversion, parity, data sources, public interfaces, and layout output schemas, including `laygen`/`posgen` shared-library work, use the `design-generators-model-conversion` skill (read `.agents/skills/design-generators-model-conversion/SKILL.md`).
- Scope: this skill owns model conversion, vendor parity, approved data sources, public interfaces, and layout output schemas.

### Documentation

- For documentation, use the `design-generators-documentation` skill (read `.agents/skills/design-generators-documentation/SKILL.md`).
- Scope: this skill owns documentation, README and model-card, API-docstring, reproduction-instruction, and docs-site guidance.

### Training Reproduction

- For training reproduction, use the `design-generators-training-reproduction` skill (read `.agents/skills/design-generators-training-reproduction/SKILL.md`).
- Scope: this skill owns package-local S0-S5 training reproduction and training-document guidance.

## Naming And Core Implementation

### Naming

- Model package names and Hub repo ids use the method name known in the literature, not necessarily the vendor repository slug.
- Example: vendor `const-layout` becomes package `layoutganpp` and Hub ids such as `creative-graphic-design/layoutganpp-rico`.
- Join a target word to a common method type with a hyphen, such as `layout-dm`, `layout-diffusion`, and `layout-vae`.
- Keep established model names together, such as `layoutformerpp`, `posterllama`, `layoutganpp`, and `housegan`.
- Use hyphens in model directory and distribution names and underscores in Python import names, such as `models/layout-dm` → `layout-dm` → `layout_dm`.
- Serialize the current package name in `model_type`; do not retain aliases for prior package names after a rename.

### Class Design And Code Style

- Keep `__init__` bodies to variable initialization only.
- Make data-holding classes `dataclass`es and put unavoidable initialization logic in `__post_init__` or a classmethod factory.
- Consider pydantic models at serialization boundaries where runtime validation pays for itself; do not duplicate validation LightningCLI/jsonargparse already performs. Classes bound by framework constructor contracts (`PretrainedConfig`, `PreTrainedModel`, `LightningModule`, ...) follow the framework idiom.
- Prefer guard clauses: return or raise early for simple or invalid cases so the main path reads at minimal nesting; do not build tail-return pyramids.
- Do not weaken annotations to satisfy checkers. Replacing precise annotations with `object`, bare containers, or similarly less informative types is prohibited; annotations must move toward more precise types.
- Separate semantic units in function bodies with single blank lines. Leave a blank line after a `raise` block or after an `if`, `for`, `while`, `try`, or `with` suite when ordinary code follows at the enclosing indentation. These rules apply at function, class, and module scope.
- For Diffusers- or Transformers-derived packages, number pipeline `__call__` stages; give one-line reasons for parity-critical choices in `src` comments using repository terms such as `reference` (see [Source Language](.agents/skills/design-generators-model-conversion/SKILL.md#source-language)); put detailed original-code correspondence in `REPRODUCING.md`, `tests/vendor_parity/`, or the issue; explain meaningful package-specific behavior differences and their reasons; let jaxtyping annotations own shapes and comment only on facts they cannot express.
- Source-code comments and docstrings use plain language for training stages and do not use S0-S5 codes; state what the stage checks. Put the codes in `TRAINING.md` and scripts that check it. The checker scans Python comments and docstrings under `lib/` and `models/`, including tests and scripts outside `vendor/`.

## Tracking

### Issues

- If the user asks to create or file an issue first, treat issue creation as a hard gate: create the issue and record its URL before implementation, commits, or PR work. Do not substitute a PR for the requested issue.

### Pull Requests

- Every implementation PR must reference its implementation issue in the PR summary with `Closes #N` or `Refs #N`. The implementation checklist document does not count as the implementation issue.
- Every PR must carry the same lane/topic labels as its implementation issue, such as `ready-heavy`, `documentation`, or `meta`; status labels stay on issues only and must not be added to PRs.
- PR bodies must be built by filling in `.github/PULL_REQUEST_TEMPLATE.md`; do not replace the template when creating PRs with `gh pr create --body`.
- PR titles state what the PR delivers and carry no progress or status wording (such as in progress, pending, WIP, blocked, retrain running); status belongs in the body's Completion Gate.
- Complete draft PRs must be marked ready for review or carry a `## Draft Reason` section.

### Status Labels And Milestones

- Priority labels select the work lane; status labels move in this order: `plan-agreed` -> `in-progress` -> `parity-verified` -> published/closed.
- When creating any issue, set both the milestone and the native Priority issue field; do not leave either unset. Set the native Priority field through GraphQL `setIssueFieldValue` when the CLI surface is insufficient.
- Add `in-progress` when work on a model issue begins.
- Add `parity-verified` only after the coordinator independently reruns the parity suite and confirms the results.
- Serialize converted model artifacts with the standard `save_pretrained`/`from_pretrained` pair.
- Treat merging a model package to `main` as approval to publish its configured Hub repository. See [Hub publication ownership](docs/architecture.md#hub-publication-ownership) for publisher selection and workflow details. Pull requests and merge queue entries never receive the publishing secret.
- The shared repository secret `HF_TOKEN` is required for an eligible publication run, and the workflow must fail clearly when it is missing. Use a Hugging Face fine-grained token that grants content-write permission only to the Hub repositories whose packages define publishers; do not grant organization-wide access. When adding a package publisher, add its destination repository to the token's resource scope. Each publisher checks write access before upload and must clearly name its destination when access is missing.
- Track publication separately from local serialization, parity verification, and model-issue closure.
- Close a model issue only after its implementation is merged to `main`, every planned checkpoint, dataset, or task repository has a passing local `save_pretrained` to `from_pretrained` smoke test, and vendor parity is independently verified.
- Packages with `[tool.design-generators.hub-publisher]` use the matching `published-*` Hub badge. Packages without that table retain their planned or other pre-publication badge value. [Hub publication ownership](docs/architecture.md#hub-publication-ownership) documents the mapping, and the checks enforce it through shared publisher discovery.
- Milestones are execution phases: `v0.1` foundation and pilot wave, `v0.2` ready-light completion, `v0.3` ready-heavy, `v0.4` LLM recipes and Pydantic AI, and `v0.5` train-ourselves.

## Self-Improvement

- Treat `AGENTS.md`, repo-local skills, PR templates, and checklist issues as living documents. When work exposes incorrect, stale, or missing guidance, fix it in the same PR if the change is small and in scope; otherwise open or propose a focused `meta` issue. When a procedure document adds or changes a rule, state the rule's purpose in the same sentence or the next one; a link alone is insufficient.
- Do not silently work around guidance known to be wrong. If the same kind of mistake is raised repeatedly, add or revise a rule, template item, or check so future work can catch it mechanically. When a PR changes a machine-enforced rule, it also changes the enforcing check in the same PR. When a PR changes that check, it also updates the rule text. Reviewers reject changes that update only one side.
- When the same class of check failure recurs a second time, stop case-specific patching and redesign the check around its claim. Before adding a rule, exception, threshold, or check, first try to remove or replace a gate; gate only independent quantities and keep derived quantities report-only. State what an addition replaces or why nothing can be removed, and justify failure-triggered changes by the check's purpose, not observed results. Before adding a rule, search all procedure documents for its topic. If an owning document already states it, merge the rule there instead of adding a copy.
- When asking the user to decide, list the simplest option, including removal or redesign, first. Keep reusable rules in their owning repository document so the rule set stays visible; issue amendments record package-specific decisions, while the document states the current rule.
- Keep PR diffs minimal for the stated task. Do not move dependencies between core `dependencies` and `[project.optional-dependencies]`, or add/modify `[build-system]`, unless the task requires it and the PR explains why.

## Reader-First Documentation

- Reader-facing documents (package `TRAINING.md` and `README.md` files, `docs/*.md`, PR and issue bodies) are written for a first-time reader with no knowledge of this repository's history. Lead with the claim or outcome; define or link internal terms, roles, and stage codes at first use; do not open with corrections to earlier states the reader has never seen. Before writing or editing such a document, declare the intended reader and judge every sentence by its value to that reader.
- In reader-facing prose, state each needed fact, value, scope, decision, and rule directly, with it as the sentence's subject and before any discussion link. Do not phrase an issue, PR, comment, or amendment as what sets, defines, or authorizes information the reader needs. A discussion link may follow only as the record of the stated fact or rule; documents whose purpose is tracking may link live plans and status.
- Do not hard-wrap markdown prose mid-sentence at a column width; write each bullet, paragraph, and table cell as one logical line, breaking only at structural boundaries.

## Machine-Checked Conventions

### Source Checks

- `scripts/check_committed_paths.py` rejects host-specific absolute paths in tracked files, with its documented exclusions.
- `scripts/check_path_components.py` enforces component-wise Python path construction and rejects repeated `Path(__file__).parent` chains, excluding vendor directories. This keeps paths portable across POSIX and Windows.
- `scripts/check_src_vendor_language.py` rejects `vendor` in package source, except conversion plumbing and `laygen.common.vendor`; see the model-conversion skill for broader source-language guidance.
- `scripts/check_stage_codes_in_prose.py` rejects stage codes in Python comments and docstrings under `lib/` and `models/`, including tests and scripts outside `vendor/`.
- `devharness.checks.jaxtyping_annotations` enforces shaped-annotation and baseline rules through `devharness check jaxtyping-annotations`.
- `scripts/check_generator_sampling.py` rejects direct generator-consuming Torch draws and non-CPU or dynamic generator construction outside the shared randomness helper.
- `scripts/check_config_defaults.py` rejects boolean-`or` fallbacks when constructing configs; other fallback forms are not checked.
- `scripts/check_semantic_blank_lines.py` enforces blank lines after raises and compound suites at function, class, and module scope. It flags more than 15 consecutive function statements in `lib/*/src`, `models/*/src`, `tools/*/src`, and `scripts/` as a heuristic prompt to separate semantic units.
- `scripts/check_module_naming.py` enforces core module-name prefixes, suffixes, and allowlists.

### Documentation Checks

- `devharness.checks.model_readmes` enforces README and model-card contracts, including custom `license_name` and tag formatting and Hub badge status derived from `[tool.design-generators.hub-publisher]`, through `devharness check model-readmes`.
- The model-readme check rejects CPU string literals and `.cpu()` calls in Python fences in READMEs, REPRODUCING files, and the model README template. Direct `torch.Generator(device="cpu")` and `torch.load(..., map_location="cpu")` arguments are allowed.
- `devharness check scheduler-loading` rejects direct scheduler assignments whose right side calls `.from_config()` or `.from_pretrained()`.
- `scripts/check_readme_badges.py` enforces README badge contracts, including Hub badge status derived from `[tool.design-generators.hub-publisher]`.
- `scripts/check_readme_links.py` checks README, guide, and skill files: root and skill links are relative, while package-document links use absolute GitHub URLs.
- `scripts/check_reader_facing_references.py` scans `docs/*.md` and `models/*/TRAINING.md` for unlinked references, selected reader-facing wording, and duplicate headings, and rejects `TODO`/`TBD`/`FIXME` markers and monorepo-internal `vendor/` paths in `models/*/README.md`.
- `scripts/check_training_doc_template.py` enforces training-document structure.
- `scripts/check_training_stage_evidence.py` checks S5 evidence in `models/*/TRAINING.md` when its S5 detector identifies a claim.
- `tests/test_docs_generation.py` checks `docs/**/*.md` pages outside `docs/plans/` for icon and tags frontmatter.
- `lib/laygen/tests/test_common.py` checks the shared layout-output schema.

### PR And CI Gates

- `scripts/check_pr_issue_reference.py` checks PR issue references, checklist items, ready-for-review completion gates, and shared-library rationale.
- The checker excludes the standing roadmap/data-source issue and historical checklist issue.
- `scripts/check_changed_urls.py` enforces changed-URL status in `.github/workflows/ci.yml`, and `.github/workflows/link-check.yml` checks full Markdown links.
- `scripts/check_draft_prs.py` enforces draft completion, and `.github/workflows/draft-pr-audit.yml` runs it daily.
- The Lint job runs `uv lock --check`; its pre-commit step skips the uv-lock, pytest-models, vulture and ty hooks. Duplicate-code runs only in the CI Duplicate Code job.
- The `Duplicate Code` and `Dead Code` scan scopes and event triggers are described in [dependency environments](docs/architecture.md#dependency-environments).
- Typecheck and root/member tests require non-Markdown changes; the documentation build requires matching documentation-content changes.
- Pull requests and merge queue entries run generated API documentation and strict Zensical when their CI path filters select the documentation job.
- Member test selection follows the [dependency environment rules](docs/architecture.md#dependency-environments).
- Root-tooling checks use an environment whose only workspace member is `devharness`; root-tooling and full-workspace commands live in [docs/architecture.md](docs/architecture.md#dependency-environments).
- `scripts/run_member_tests.sh` excludes `vendor_parity` and `integration` tests from regular member-test runs.
- `tests/test_git_isolation.py` runs every `test_*.py` file that contains `git init` or `git clone`, written as one string or as separate words, with `GIT_DIR` set to another repository. It fails if the file changes that repository, or if a test is skipped without a reason in `MAY_BE_SKIPPED`. It does not find repositories that only a helper module, `conftest.py`, shell script, or package code creates. `scripts/run_member_tests.sh` starts the check for the member's files, including those marked `vendor_parity`. A member with its own pytest settings needs the fixture from the root `conftest.py` in its own `conftest.py`.
- CI runs root pytest with coverage limited to scripts because the root has no import package, and each workspace member is measured separately without combined coverage.
- Coverage has a 90% floor for every workspace member. Do not lower `fail_under` below 90; member-specific overrides may only raise the floor. Each package has a separate floor so one package's coverage cannot mask another's. The uniform policy is not a ratchet from current measurements; [PR #77 records its approval and initial results](https://github.com/creative-graphic-design/design-generators/pull/77). Do not add broad `# pragma: no cover` exclusions to meet this floor, because they hide untested code from the coverage measurement.
