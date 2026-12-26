---
icon: lucide/list-checks
tags:
  - Conventions
  - Contributors
---

# Conventions

Every model package here behaves like a regular Transformers or Diffusers component, and all layout models share the same inputs and outputs. This page lists the rules that keep it that way. Public code should be importable, documented, and runnable without reading the original implementation, which this repository calls the *vendor* code.

- [User Interface](#user-interface) covers what the packages accept and return.
- [Contributor Conventions](#contributor-conventions) covers how to build and document a package.

To install a package and run it, start with [Getting Started](getting-started/).

## User Interface

These rules apply to generated outputs and public pipeline arguments.

### Public Outputs

Every layout generation API returns the same four fields:

| Field | Meaning |
| --- | --- |
| `bbox` | Normalized center `xywh` coordinates in `[0, 1]`, even when the vendor code uses `ltwh`, `ltrb`, bins, analog bits, or text tokens internally. |
| `labels` | Integer label ids. |
| `mask` | `True` marks a valid element. Padding is shown by `mask`, not by a reserved public label id. |
| `id2label` | The name of each label id. Persist it in the model config and model card. |

Optional fields include `sequences`, `scores`, `trajectory`, and `intermediates`.

Transformers-style APIs return `laygen.modeling_outputs.LayoutGenerationOutput`; Diffusers pipelines return `laygen.pipelines.pipeline_output.LayoutGenerationOutput`. Both output classes are explicit dataclasses with matching field names, order, and defaults; neither has an `extras` field. Tests validate each output with `laygen.common.testing.assert_layout_output_schema`.

Transformers-side layout pipelines inherit from `laygen.pipelines.LayoutGenerationPipeline` rather than `transformers.Pipeline`. The shared base handles:

- loading the root [`PretrainedConfig`](https://huggingface.co/docs/transformers/main_classes/configuration) and declared subfolder components;
- [`save_pretrained`](https://huggingface.co/docs/transformers/main_classes/model) and `to(device, dtype)`;
- the rule that a generator takes precedence over a seed.

Each model package implements its own `__call__` and returns the Transformers-style layout output.

```python
import torch
from laygen.modeling_outputs import LayoutGenerationOutput

out = LayoutGenerationOutput(
    bbox=torch.tensor([[[0.50, 0.50, 0.25, 0.20]]]),
    labels=torch.tensor([[0]]),
    mask=torch.tensor([[True]]),
    id2label={0: "Text"},
)

print(out.bbox.shape)
print(out.id2label[int(out.labels[0, 0])])
```

```text
torch.Size([1, 1, 4])
Text
```

### Conditioning

`condition_type` says what the user supplies to guide generation. The canonical names are:

- `unconditional`: generate a layout without user-provided element constraints.
- `label`: condition on element categories.
- `label_size`: condition on element categories and sizes.
- `completion`: fill missing elements around a partially observed layout.
- `refinement`: improve or denoise an existing layout.
- `content_image`: condition on an image or saliency/content representation.
- `text`: condition on a natural-language prompt.
- `relation`: condition on pairwise or graph-style element relations.
- `hierarchical`: condition on a tree or grouped layout structure.
- `retrieval`: condition on retrieved exemplar layouts or records.

Unsupported conditions should raise explicit errors. `generator` is the reproducibility API and takes precedence over `seed`.

#### Model catalog classification

The model tables in the root README and the docs index classify each model by `Task` and `Content`. They come from the one classification line that each model README has: `- **Model type:** <category>; task: <task>; conditioning: <values>.`

For layout-generation models, `Content` depends on what inference uses:

- `content-aware`: package inference uses a canvas/background image or saliency input.
- `content-agnostic`: package inference uses neither. Element-level image or text feature fields, such as Flex-DM's feature infilling, do not affect this classification.

For layout-generation models, `Task` has these values:

- `task-agnostic`: one trained checkpoint or configuration serves every accepted generation condition by applying the condition at inference. This value requires two or more accepted conditions. The literature sometimes uses the term for the same property.
- `task-aware`: a separate checkpoint or training run exists for each accepted generation condition. This value requires two or more accepted conditions.
- `single-task`: the package accepts exactly one condition. This includes packages whose `conditioning:` value is `none`, because their only accepted condition is `content_image`.
- `evaluation`: the package evaluates layouts rather than generating them.
- `saliency`: the package predicts saliency rather than generating layouts.

Image-generation models follow these rules:

- The `Model type` category is `image generation`, and the task is `text-to-image` or `image-to-image`.
- The conditioning values are `layers` and `text`. List `layers` before `text` when both are accepted. The `Content` column of the model tables joins them with a plus sign.
- In model cards, `pipeline_tag` and the `task.type` of every `model-index` result match the task value.

The `conditioning:` value may use these catalog-only values, which are not `condition_type` arguments:

- `evaluation`: evaluate layouts rather than generate them.
- `layers`: describe layer-based image input to an image-generation model.
- `saliency`: predict saliency as the package's primary public operation.
- `none`: the package's only accepted condition is `content_image`.

Model cards may list `content_image` as a conditioning value; use `none` when it is the package's only accepted condition.

Write `model-index` frontmatter in model cards as block-style YAML, with nested fields indented by two spaces and in the canonical field order. Scalar values, including JSON-style double-quoted strings, contain only printable ASCII (`0x20`–`0x7E`). `devharness check model-readmes` compares the block with its canonical form and fails on any byte-level difference. It does not edit the file.

### Pipeline arguments

Every layout pipeline exposes the keyword-only arguments in this table, called v1. Expose them even when some combinations are unsupported, and reject those combinations explicitly. Use precise shaped annotations and explicit model-specific keywords, not a catch-all `**kwargs` signature.

| Arguments                                                  | Requirement                                                                                 |
| ---------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| `batch_size=1`, `num_elements=None`                        | Requested batch size and optional scalar or per-example element count.                      |
| `seed=None`, `generator=None`                              | An explicit generator takes precedence over a seed.                                         |
| `condition_type="unconditional"`                           | Normalize to the canonical condition enum and reject unsupported modes.                     |
| `labels=None`, `bbox=None`, `mask=None`                    | Optional condition inputs using dataset labels and valid-element masks.                     |
| `box_format="xywh"`, `normalized=True`, `canvas_size=None` | Describe input boxes; return normalized center `xywh` regardless of input representation.   |
| `num_inference_steps=None`                                 | Optional generation-step override where supported.                                          |
| `output_type="dataclass"`, `return_intermediates=False`    | Return the canonical output or its dictionary form; keep auxiliary data in `intermediates`. |

Multimodal models add v2 inputs, but only the relevant ones: `prompt`, `content`, `image`, `saliency`, `scene_graph`, `relations`, `hierarchy`, `retrieval`, `retrieval_examples`, or `label_texts`. Each package's pipeline API documentation must state the accepted shape and meaning of every v2 input it exposes.

Open-vocabulary labels use ids that are local to the request. A batched output uses one label map for the whole batch, with per-example maps in `intermediates["id2label_per_example"]`.

### Model and serialization rules

Models:

- Every `PreTrainedModel` implements `forward`. Expose only the standard `forward` and token-level `generate` entry points.
- Keep work that combines several models or decoded text in the pipeline. Layout-level methods such as `generate_layout` belong in the pipeline's `__call__`. Stateful constrained decoding may stay an internal model helper that the pipeline calls.
- Use framework suffixes such as `ForConditionalGeneration` only when the class has the matching forward/generate behavior.

Saving, loading, and configs:

- Keep the standard `save_pretrained` and `from_pretrained` code. Justify any unavoidable override in the model plan and PR.
- Require an explicit config, or derive it from a loaded artifact such as `model.config`. Do not make up a fallback config.

Tokenizers and processors:

- Discrete layout tokenizers inherit `transformers.PreTrainedTokenizer` unless the model plan documents a concrete conflict.
- Use synthetic token strings, standard padding/mask tokens, and `encode_layout()`/`decode_layout()` for layout conversion.
- Serialize auxiliary data such as cluster centers with the tokenizer files. Keep float64 decode paths where numerical agreement requires them.
- Processors use `transformers.ProcessorMixin` where applicable.

### Seeded Sampling

When the caller supplies a seed, sampling uses a CPU `torch.Generator`, so the same seed gives the same random stream for CPU and GPU targets.

The shared wrappers in `laygen.common.randomness` are `randn`, `rand`, `randint`, `randperm`, `multinomial`, `bernoulli`, `normal`, and `poisson`. They work as follows:

- With an explicit generator, they draw on the generator's device. Without one, they draw on the requested output device. They then move the result to the requested device and dtype.
- An explicit generator keeps its identity and device, so a CUDA generator remains a CUDA-local stream.
- A CPU generator is slow when the arguments are GPU tensors. `multinomial`, `bernoulli`, `normal`, and `poisson` copy the arguments to the CPU, which synchronizes the GPU stream, and copy the result back on every draw. Discrete-diffusion and autoregressive decode loops pay this cost at every step.

### Dataset References

[Data Sources](data-sources.md) lists the approved shared sources and how to choose one. Model processors own dataset-specific loading and normalization, so a source can change without changing model code.

## Contributor Conventions

These rules apply when you add or maintain a package in this repository. The framework-selection and module-name rules are mandatory here. Downstream projects that only use `laygen` or `traingen` do not have to follow them, but may opt in.

### Choosing a model framework

Choose the framework from how the model generates and what its checkpoint contains, not from the nearest example package.

- Diffusion and flow-matching models use Diffusers. A denoiser follows [`ModelMixin`](https://huggingface.co/docs/diffusers/api/models/overview) and [`ConfigMixin`](https://huggingface.co/docs/diffusers/api/configuration), a Diffusers noising process follows [`SchedulerMixin`](https://huggingface.co/docs/diffusers/api/schedulers/overview), and diffusion generation uses [`DiffusionPipeline`](https://huggingface.co/docs/diffusers/api/diffusion_pipeline). Add a repository scheduler when no built-in scheduler expresses the required process.
- Pass schedulers through `from_pretrained(..., scheduler=...)` and do not assign `pipeline.scheduler` after loading. When a method requires a particular scheduler, construct it from package-owned settings and make the pipeline reject incompatible scheduler types.
- Autoregressive, sequence-to-sequence, and GAN models use a Transformers [`PreTrainedModel`](https://huggingface.co/docs/transformers/main_classes/model). Use the same base for other non-diffusion models when they own a checkpoint and the standard `save_pretrained` / `from_pretrained` contract fits. Package-owned model configs use `PretrainedConfig` with a non-empty `model_type`; internal neural-network blocks remain `torch.nn.Module`.
- A package that only composes an existing Transformers model loads it through the appropriate Transformers `AutoModel` class in its package pipeline (for example, `AutoModelForCausalLM`) and keeps package-specific inference in that pipeline.
- LLM fine-tuning models reuse existing Hugging Face model classes and prioritize usage recipes plus processors over conversion.
- Methods that call an external language model for in-context inference use Pydantic AI agents with typed layout outputs and provider-independent model configuration.
- Use a public `torch.nn.Module` runtime adapter only when the checkpoint contract does not fit `PreTrainedModel`; record the reason in the model issue plan.

### Workspace Packages

Shared code lives in these modules:

| Shared code | Module |
| --- | --- |
| Transformers-style layout outputs | `laygen.modeling_outputs` |
| Base class for Transformers-side layout pipelines | `laygen.pipelines.LayoutGenerationPipeline` |
| Diffusers pipeline outputs | `laygen.pipelines.pipeline_output` |
| Utility functions | `laygen.common` |
| Neural-network modules | `laygen.nn` |
| Scheduler adapters | `laygen.schedulers` |
| Poster and content-aware helpers, when shared code is needed | `posgen.common` |

[Shared library architecture](architecture.md) says which package owns which behavior.

### Model package module names

Under `src/<python_package>/`, add only the modules the package uses:

- `configuration_<python_package>.py` for a package-owned config.
- `modeling_<python_package>.py` for a package-owned model.
- `pipeline_<python_package>.py` for package-specific inference.
- `processing_<python_package>.py`, `image_processing_<python_package>.py`, `scheduling_<python_package>.py`, and `tokenization_<python_package>.py` when the package owns those components.
- `generation_<python_package>.py` when the package owns generation methods.
- Use the Python import package name in the suffix (for example, `layout_flow`), not a hyphenated repository slug.
- Use `conversion.py` for package-specific checkpoint conversion.
- Name direct modules for their responsibility. Use only the names allowed by the [module-naming check](https://github.com/creative-graphic-design/design-generators/blob/main/scripts/check_module_naming.py).
- Name pytest files `test_<subject>.py`; a package-name suffix is optional.

When a public runtime or package layout needs an exception, record the reason in the model issue plan. Direct module names must still be ones the naming check accepts.

Related rules:

- [Workspace](https://github.com/creative-graphic-design/design-generators/blob/main/AGENTS.md#workspace) says how to select the environment for one package.
- The [model-conversion package rules](https://github.com/creative-graphic-design/design-generators/blob/main/.agents/skills/design-generators-model-conversion/SKILL.md#package-and-interface) cover vendor code.

### Code style

Apply the repository's [Class Design And Code Style](https://github.com/creative-graphic-design/design-generators/blob/main/AGENTS.md#class-design-and-code-style) rules and the [code and review safeguards](implementation-checklist.md#code-and-review-safeguards) checklist.

### Data And Parity

Fixtures follow the [model-conversion parity procedure](https://github.com/creative-graphic-design/design-generators/blob/main/.agents/skills/design-generators-model-conversion/SKILL.md#establish-inference-parity).

### Documentation

- Model READMEs, including how they describe reproducibility, follow the [documentation skill](https://github.com/creative-graphic-design/design-generators/blob/main/.agents/skills/design-generators-documentation/SKILL.md).
- Package `TRAINING.md` files follow the [training reproduction protocol](training-reproduction.md).
- Docs-site page frontmatter and public API docstrings follow the skill's [API and docs site](https://github.com/creative-graphic-design/design-generators/blob/main/.agents/skills/design-generators-documentation/SKILL.md#api-and-docs-site) section.

#### Model documentation boundaries

Each model directory separates reader-facing documentation from verification and training logs:

| Document | Audience | What belongs here |
| --- | --- | --- |
| `models/<name>/README.md` | Model users and researchers | Model-centric overview, task-oriented `Direct Use`, minimal inference code, checkpoint and license summary, model-specific limitations, and links to `REPRODUCING.md` or `TRAINING.md`. |
| `models/<name>/REPRODUCING.md` | Verifiers and contributors | Checkpoint conversion commands, parity metrics and runtime differences, upstream 404 or mirror provenance with SHA-256 tables, synthetic test-fixture notes, and `vendor/` path references. |
| `models/<name>/TRAINING.md` | Trainers and maintainers | `S0`–`S5` stage evidence, seed-variance diagnostics, and training-run post-mortems such as `best.ckpt` versus `last.ckpt` selection and validation-metric caveats. |

Model `README.md` files follow these writing rules:

- Open with the model or method name as the grammatical subject, state what it is or does and the task, and keep repository and conversion workflow details out of the summary.
- Write `### Direct Use` around the user's inference or research task; keep conversion checks, agreement checks, parity preparation, and CPU smoke tests in `REPRODUCING.md`.
- Keep internal training-reproduction stage codes (`S0`–`S5`, `s5-practical-reproduction`) out of `README.md` prose and YAML frontmatter; explain training status in plain language and link to `TRAINING.md`.
- Omit development-timeline or PR-review notes (`first package version`, `until maintainers`, `Ordinary tests use synthetic`, upstream HTTP 404 logs) from `README.md`.
- Lead `### Model Description` with what the model does before package or implementation details, and link to [Public Outputs](#public-outputs) rather than repeating boilerplate schema text.
- Write model-specific `### Out-of-Scope Use` and `## Bias, Risks, and Limitations` entries without copy-pasting unrelated claims such as OCR output or prompt fixtures on non-prompt models.
