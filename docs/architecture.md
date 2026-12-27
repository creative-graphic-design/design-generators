---
icon: lucide/boxes
tags:
  - Architecture
  - Contributors
  - Shared Libraries
---

# Shared library architecture

This page says which package owns which code, which package may import which, and which environment to use for a task. Reusable layout and poster-generation code lives in shared libraries, model-specific behavior lives in model packages, and repository checks live in tooling packages.

## Workspace layout

The repository is one `uv` workspace. Each package in it is called a workspace member, so contributors can develop a shared library alongside the model packages that use it.

```text
lib/
  laygen/
  posgen/
  traingen/
  traingen-parity/
models/
  <model-package>/
tools/
  devharness/
```

The root workspace declaration is:

```toml
[tool.uv.workspace]
members = ["lib/*", "models/*", "tools/*"]
```

| Directory | Owns |
| --- | --- |
| `lib/` | Shared output types, interfaces, and helpers. |
| `models/` | Model-specific processing, inference, conversion, training, and configuration. |
| `tools/` | Helpers for developing this repository. |

## Hub publication ownership

A model package is published to the Hugging Face Hub when its `pyproject.toml` has a `[tool.design-generators.hub-publisher]` table. On every push to `main`, the [publishing workflow](https://github.com/creative-graphic-design/design-generators/blob/main/.github/workflows/hub-publish.yml) selects the changed packages that have this table and runs [`scripts/publish_to_hub.py`](https://github.com/creative-graphic-design/design-generators/blob/main/scripts/publish_to_hub.py) for each one.

### What a package declares

- **Files.** The table maps each Hub destination to a package-relative file or to inline content. Only declared files are uploaded.
- **Weights.** Packages with weights add `[tool.design-generators.hub-publisher.weights]`. It names package-relative `converter` and `smoke-test` Python files and one or more `sources`.
- **Weight sources.** Each source has a checkpoint `name`, a `source-url`, a matching `source-sha256`, a Hub `output-directory`, and the exact `output-files` list. The URL must be public HTTPS without credentials, and the SHA-256 must be lowercase.
- **Script arguments.** The converter accepts `--checkpoint`, `--source-checkpoint`, and `--output-dir`. The smoke test accepts `--model-path` and loads the local result with `from_pretrained`.
- **Conversion dependencies.** `prepare-group` names a root dependency group to install while the weights are prepared. LaMa uses it.
- **Existing Hub files.** `preserve-existing-path-prefixes` lists Hub path prefixes whose files must stay unchanged. Collage Diffusion uses it for `source-assets/`.

### How a package is published

1. **Prepare the weights, without `HF_TOKEN`.** The script downloads each source to a temporary directory, checks its SHA-256, converts it, and smoke-tests the result, one source at a time. The converter and the smoke test also run in Hugging Face offline mode.
2. **Check access.** The publish step is the only one that receives `HF_TOKEN`. It adds `huggingface-hub` as a temporary dependency and checks write access before it uploads anything.
3. **Compare.** The upload is skipped when the Hub already has the same files. Archive links that differ only in the commit they point to count as the same.
4. **Upload and verify.** The script uploads the declared files and the prepared weights together, reads them back, and compares their contents.

`--dry-run` lists the declared weight files without downloading checkpoints or converting them.

Pull requests test the preparation of every publisher with `tests/test_hub_publishers.py`. The test runs the install and preparation steps of the publishing workflow for each package, in the environment of the publishing job. `tests/hub_publisher_stand_ins` replaces the download and the comparison of its digest, and ends the package scripts once they have accepted their options. Conversion, loading and upload are not tested. Pull requests that change only Markdown files do not run it.

The Hub README is the package README with at most two changes. Links to the `main` source archive are pinned to the published commit. Packages that set `remove-readme-license = true` lose the `license` line in the frontmatter.

### Hub badges and model-index metadata

The `hub` badge in a package README depends on the publisher table:

| Publisher table | Badge value |
| --- | --- |
| With a `weights` table | `published-weights` |
| Without a `weights` table (code only) | `published-code-only` |
| None | A pre-publication value, such as `not-published`, `planned-weights`, `planned-code-only`, `blocked`, or `n/a`. Never a `published-*` value. |

When you add a publisher, `planned-weights` becomes `published-weights`, and `planned-code-only` becomes `published-code-only`.

`model-index` metadata is required in model cards of packages with weights. It is prohibited in cards of prompt-only and code-only packages.

## Dependency environments

Choose the environment by task:

| Environment | Command | Use it to |
| --- | --- | --- |
| One member | `uv sync --package <name>` | Develop and test one package. The member test matrix in CI uses it. |
| Root tooling | `uv sync --package design-generators --group dev` | Run root checks, root tests, and pre-commit commands. |
| Full workspace | `uv sync --all-packages --locked` | Check that all members work together, locally and in CI. Add `--group docs` for documentation work, as `make setup` does. |

### What the root project owns

The root project installs no runtime dependencies by default; each member declares its own. The root owns only what serves the whole repository:

| Root setting | Contents |
| --- | --- |
| `[tool.uv].constraint-dependencies` | The minimum versions `transformers>=5.0.0` and `diffusers>=0.36.0`. Members declare what they install and must satisfy these ranges. |
| `evaluation` extra | What `scripts/verify_evaluate_layout_metrics.py` and its `evaluate.load` metrics need, including an explicit `opencv-python`. Add this extra to the root tooling environment to run the script. |
| `dev` group | Tools for root checks, tests, and pre-commit. |
| `docs` group | Tools that build the documentation site. |
| `lama-publisher` group | What the LaMa conversion needs during Hub publication. |

### Lockfile

`make setup`, pre-commit's `uv run` hooks, and CI use `--locked`, and the `uv-lock` hook runs `uv lock --check`. After you change dependency metadata on purpose, run `uv lock` from the repository root, then review and commit the lockfile diff.

The root `[tool.uv]` configuration sets `exclude-newer = "7 days"`, so repository commands use the same cutoff whatever your user-level uv settings are. `UV_EXCLUDE_NEWER` and `--exclude-newer` still override it. A conflicting value such as `UV_EXCLUDE_NEWER=false` can make `uv lock --check` fail.

### Which member tests CI runs

- **Pull requests and merge queue entries:** members that have tests and are affected by the changed paths, directly or through declared dependencies.
- **A non-Markdown change outside a member directory:** all members that have tests.
- **Markdown-only changes:** no member tests.
- **Non-Markdown pushes to `main`, manual dispatches, and the daily scheduled run:** the full member matrix.

Selection follows declared `dependencies`, `optional-dependencies`, and dependency groups. It always adds `devharness` for non-Markdown changes. It does not detect undeclared imports or shared test data.

### Duplicate and dead code jobs

The `Duplicate Code` job uses the root tooling environment to run Pylint and `devharness`, without installing every member. It compares changed Python files in `lib/`, `models/`, `scripts/`, and `tools/` with `origin/main`. It runs on merge queue entries and on manual dispatches from branches other than `main`. Pushes to `main`, scheduled runs, and dispatches to `main` have no changed targets, so the job skips them. The `Dead Code` job still scans the full repository on those events.

### Repository checkers

Checkers have two forms. Some are scripts, `scripts/check_*.py`, which own their policy, diagnostics, baseline paths, command line, and git or network access. Others live in `devharness.checks` and run as `devharness check <name>`, such as `model-readmes` and `jaxtyping-annotations`.

`tools/devharness` also holds the code that several checkers share. Code that only one checker uses stays in that checker. Its only runtime dependency is `markdown-it-py`, for parsing Markdown.

## Training ownership

Shared libraries own generic training code. Each model package keeps its own data handling, losses, schedules, configuration, and comparison with the original code.

| Concern                                                | Current owner              | Notes                                                                                                                                               |
| ------------------------------------------------------ | -------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| LightningCLI/bootstrap                                 | `traingen`                 | Model-agnostic repository training entrypoint used by package-scoped training environments.                                                         |
| Generic Lightning logging/reduction helpers            | `traingen.lightning.steps` | Model-agnostic logging, loss reduction, and training-trace helpers used by package-scoped training environments.                                    |
| Keras 2 Adam update semantics | `traingen.optim` | Shared by CanvasVAE, PixelVAE, and Flex-DM, whose original code uses TensorFlow. |
| Resumable, weights-only-safe checkpoints | `traingen.checkpointing` | Used by LayoutFormer++. |
| RNG capture/restore and deterministic runtime controls | `traingen-parity` | Used to compare training with the original code, and by some packages' training modules to set seeds and record random state. Model-specific seed wrappers stay in the model package. |
| Trace construction/comparison/report helpers | `traingen-parity` | Model packages provide the trace schemas and adapter functions. |
| Lockstep probe scoring and weight perturbation | `traingen-parity` | Implements the [real-scale lockstep probe](training-reproduction.md#real-scale-lockstep-probe). |
| TensorFlow 2.15 reference-script compatibility | `traingen-parity` | Flex-DM and CanvasVAE reference scripts use `traingen_parity.tensorflow_compat`. Importing the module imports neither TensorFlow nor PyTorch. |
| Model-specific trace point names                       | Model package              | Each package owns its trace tuple; trace names are not shared merely for reuse.                                                                     |
| Dataset/data transforms                                | Model package              | Dataset formats, preprocessing, ordering, and loader behavior remain package-specific.                                                              |
| Loss definitions                                       | Model package              | Loss formulas and reduction semantics remain package-specific.                                                                                      |
| Scheduler/sampler policy                               | Model package              | Optimizer cadence, timestep sampling, EMA, and scheduler behavior remain package-specific.                                                          |
| Training YAML/config values                            | Model package              | Dataset and model configuration values live with each package's training entrypoints.                                                               |
| Model-specific callbacks                               | Model package              | Follow the runtime-ownership criterion before extracting callbacks.                                                                                 |
| Checkpoint conversion                                  | Model package              | Conversion code follows each model's checkpoint and topology contract.                                                                              |

## Runtime ownership

Move runtime code into a shared library only when at least two packages use it with identical behavior and the library is the clearer owner. Model packages keep defaults, aliases, supported sets, error types and messages, device resolution, and token-space geometry when those are specific to the package. The table shows who owns what today.

| Concern                                                      | Current shared owner                                                                                                                                                                                  | Package-local responsibility                                                                                                              |
| ------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| Canonical condition vocabulary                               | `laygen.common.conditions.ConditionType`                                                                                                                                                              | None                                                                                                                                      |
| Canonical condition aliases                                  | `laygen.common.conditions.normalize_condition_type`                                                                                                                                                   | None                                                                                                                                      |
| Vendor and model condition aliases                           | `laygen.common.conditions.normalize_condition_type` provides the canonical layer                                                                                                                      | Model package pipeline or processor normalizers provide vendor aliases and alias reinterpretation.                                        |
| Default condition for `None`                                 | No single shared default                                                                                                                                                                              | Model package pipeline or processor normalizers select the model default.                                                                 |
| Supported-condition validation                               | No single shared supported set                                                                                                                                                                        | Model package pipeline or processor validates its supported conditions.                                                                   |
| Required condition inputs                                    | No single shared set of required inputs                                                                                                                                                               | Model package pipeline or processor validates inputs required by each condition.                                                          |
| Condition error normalization                                | `laygen.common.conditions.normalize_condition_type` for unknown canonical strings                                                                                                                     | Model package normalizers preserve capability errors, required-input errors, and model-specific error types and messages.                 |
| Generator-over-seed precedence                               | `laygen.pipelines.LayoutGenerationPipeline.prepare_generator` for Transformers-side pipelines; `laygen.common.randomness.resolve_torch_generator` for Diffusers pipelines and model-internal samplers | Transformers-side pipelines retain their pipeline contract; non-Transformers consumers use the shared resolver.                           |
| Side-effect-free generator construction                      | `laygen.common.randomness.resolve_torch_generator`                                                                                                                                                    | Consumers retain device resolution and no-device fallbacks; the resolver does not mutate global RNG state.                                |
| Generator-consuming random draws                             | See [Seeded Sampling](conventions.md#seeded-sampling)                                                                                                                                                 | Consumers pass the requested output device and dtype. The wrappers draw on the generator device and move results to the requested target. |
| Transformers global seed behavior                            | `laygen.pipelines.LayoutGenerationPipeline.prepare_generator`, which calls `transformers.set_seed()` only when a seed is given without an explicit generator                                          | Transformers-side pipelines inherit this; Diffusers pipelines and samplers never seed global state.                                       |
| Generator device resolution                                  | `laygen.pipelines.LayoutGenerationPipeline.prepare_generator` and `laygen.common.randomness.resolve_torch_generator` construct seeded generators on CPU; explicit generators retain their device      | Consumers resolve output devices at their existing boundaries and pass them to the shared draw wrappers.                                  |
| Both-absent generator behavior                               | `laygen.pipelines.LayoutGenerationPipeline.prepare_generator` for Transformers-side pipelines; `laygen.common.randomness.resolve_torch_generator` for Diffusers pipelines and model-internal samplers | Consumers leave the generator absent when no seed is supplied; Transformers-side pipelines retain their existing global seed behavior.    |
| Output mode vocabulary                                       | No single public output-mode enum                                                                                                                                                                     | Pipelines, processors, and agents expose local `dataclass` and `dict` modes, with local enum spelling and error behavior.                 |
| Dataclass or dictionary formatting                           | `laygen.modeling_outputs.LayoutGenerationOutput` and `laygen.pipelines.pipeline_output.LayoutGenerationOutput` define the common dataclasses                                                          | Model packages and agents format common outputs or cast dictionaries according to their public return types.                              |
| Public bounding-box normalization                            | `laygen.common.bbox`                                                                                                                                                                                  | Model packages apply model-specific quantization, discretization, coordinate conventions, and checkpoint transforms.                      |
| Dataset and label vocabulary                                 | `laygen.common.labels` and `posgen.common.labels`                                                                                                                                                     | Model packages preserve task-specific, poster-specific, open-vocabulary, and token-offset mappings.                                       |
| Serialization and token sequences                            | No single shared serializer                                                                                                                                                                           | Model package tokenizers and processors own vendor token order, special tokens, offsets, and sequence schemas.                            |
| Swin feature extraction and canonical checkpoint-key mapping | `laygen.nn.swin_transformer`                                                                                                                                                                          | Model packages own their timm dependency, checkpoint prefix, and output selection.                                                        |
| Public argument validation                                   | `laygen.common.bbox`                                                                                                                                                                                  | Model packages validate model capability, numerical, shape, batch, and payload constraints.                                               |

## Agent and model-card metadata ownership

Three packages generate layouts by calling an external language model: LayoutGPT, LayoutPrompter, and PosterO. They share the base class `laygen.agents.BaseLayoutAgent`. A package README and the model card generated for a checkpoint are separate files that change at different times.

| Concern                            | Shared owner                                                                                                                                                                                                              |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Provider model resolution          | `laygen.agents.BaseLayoutAgent.resolve_model` hook, called from `build_pydantic_agent`; each agent package passes its own `model_env_var`, while LayoutPrompter and PosterO override the hook with their fallback chains. |
| Pydantic AI Agent construction     | `laygen.agents.BaseLayoutAgent`; each agent package keeps its raw response schema and provider instructions.                                                                                                              |
| Raw synchronous provider execution | `laygen.agents.BaseLayoutAgent.run_raw_sync`; each agent package keeps prompt construction and model-settings values.                                                                                                     |
| Public agent request validation    | `laygen.agents.BaseLayoutAgent.validate_generation_request`, used by LayoutGPT; PosterO validates in its own `_validate_request`, while LayoutPrompter accepts batch and canvas arguments without validating them.        |
| Output dict serialization          | `laygen.agents.BaseLayoutAgent.output_to_dict`; agent packages keep their `OutputType` enums, package `TypedDict` types, and casts.                                                                                       |
| Repair/retry framework             | `laygen.agents.BaseLayoutAgent` repair/retry hooks and loop; no agent calls `run_with_repair_policy`, and PosterO runs its own parser-retry loop.                                                                         |
| Generic model-card rendering       | `laygen.common.model_card.build_layout_model_card`; model packages keep model facts, metadata values, wording, parity rows, citations, and upstream references.                                                           |

Each package owns its config saving and loading, exemplars, parsers, Hub dataset and model names, checkpoint README writing, and package README. No shared library does.

## Shared package names and imports

- `laygen` is the shared layout-generation library. Put helpers that layout-generation packages share in `laygen.common`.
- `posgen` is the shared library for poster and content-aware models. Put helpers that those packages share in `posgen.common`.

Each library uses the same name for installing and importing. Import helpers by their public module path, such as `from laygen.common.bbox import normalize_boxes` or `from posgen.common import PositionContent`.

## Ownership boundaries

| Concern                                                                                                             | Shared owner            | Model-package responsibility                                                                                                           |
| ------------------------------------------------------------------------------------------------------------------- | ----------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| Layout boxes, labels, discrete helpers, visualization, serialization, testing, and other proven layout-wide helpers | `laygen.common`         | Apply model-specific coordinate conventions, token order, checkpoint details, and parity behavior.                                     |
| Poster content, poster labels, poster testing, and poster visualization that are shared by concrete consumers       | `posgen.common`         | Keep model-specific image processing, saliency behavior, retrieval, prompt parsing, tokenization, scheduling, and configuration local. |
| Public output type implementations                                                                                  | `laygen` public modules | See [Conventions](conventions.md#public-outputs) for public fields and pipeline contracts.                                             |

Move a helper into a shared package when at least two packages need the same behavior. A shared public interface may move earlier, before a second package uses it ([discussion](https://github.com/creative-graphic-design/design-generators/issues/64#issuecomment-4998666599)). Apply the [runtime-ownership criterion](#runtime-ownership) first. Do not create an abstraction without concrete shared behavior.

Keep model-specific code in the model package even when it resembles a shared helper. Add a shared helper only when its behavior and ownership are clear to the packages that use it.

## Dependency direction

| Package | May import | Must not import |
| --- | --- | --- |
| Model packages | `laygen`; poster or content-aware packages also `posgen` | `devharness` |
| `laygen` | | `posgen`, model packages, `devharness` |
| `posgen` | `laygen`, when it needs shared layout code | Model packages, `devharness` |
| Other shared libraries | | Model packages, `devharness` |
| Root tooling and `scripts/check_*.py` | `devharness` | |
| `devharness` | | `laygen`, `posgen`, model packages |

Today `posgen` uses `laygen` only in its tests, through its `test` dependency group.

The core dependencies of `laygen` must not include `diffusers`. The Transformers-side output in `laygen.modeling_outputs` is therefore based on `transformers.utils.ModelOutput`, not `diffusers.utils.BaseOutput`. The Diffusers-side output in `laygen.pipelines.pipeline_output` may use the Diffusers base type, behind the optional `diffusion` extra.

```mermaid
graph LR
    laygen["laygen"] --> model_packages["model packages"]
    laygen -. "test dependency" .-> posgen["posgen"]
    posgen --> poster_models["poster or content-aware model packages"]
```

The arrows point from a library to the packages that import it.

Public output fields and pipeline arguments are in [Conventions](conventions.md). API details are in the generated API reference.
