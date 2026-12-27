# laygen

![package](https://img.shields.io/static/v1?label=package&message=laygen&color=blue&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=Apache-2.0&color=green&style=flat-square&logo=apache&logoColor=white)
![python](https://img.shields.io/static/v1?label=python&message=%3E%3D3.11&color=blue&style=flat-square&logo=python&logoColor=white)
![core](https://img.shields.io/static/v1?label=core&message=torch-free&color=success&style=flat-square)
![extras](https://img.shields.io/static/v1?label=extras&message=agents+%7C+diffusion+%7C+torch&color=informational&style=flat-square)
[![docs](https://img.shields.io/static/v1?label=docs&message=online&color=brightgreen&style=flat-square&logo=readthedocs&logoColor=white)](https://creative-graphic-design.github.io/design-generators/)

Every layout model in this repository uses `laygen`, so their boxes, labels, conditions, and outputs work the same way. If you only want to run a model, install that model's package; you need `laygen` directly when you write a new one or work with its outputs.

It contains the output classes, the base class for [`🤗transformers`](https://huggingface.co/docs/transformers/index)-style pipelines, and helpers for boxes, labels, diffusion schedules, and model cards. Tokenizers and generation logic stay in each model package.

The core install does not include PyTorch. Three extras add more:

| Extra | Adds |
| --- | --- |
| `torch` | Outputs and helpers that hold tensors. |
| `diffusion` | [`🧨diffusers`](https://huggingface.co/docs/diffusers/index) pipeline outputs and diffusion schedules. |
| `agents` | The base class for packages that prompt a language model. |

`laygen.nn.swin_transformer` extracts Swin features and renames checkpoint keys for BiRefNet and MVANet. It needs `timm`, which `laygen` does not install; the model package declares it.

## Install

Install directly from this repository.

```bash
pip install "laygen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen"
```

Add an extra when you need it:

```bash
pip install "laygen[torch] @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen"
pip install "laygen[diffusion] @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen"
pip install "laygen[agents] @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen"
```

In a clone of the repository, use `uv`:

```bash
uv sync --package laygen
uv sync --package laygen --extra torch
uv sync --package laygen --extra diffusion
uv sync --package laygen --extra agents
```

## API

Look up condition names and labels without importing [PyTorch](https://pytorch.org/docs/stable/index.html) or `diffusers`.

```bash
uv run --package laygen python
```

```python
from laygen.common import normalize_condition_type
from laygen.common.labels import id2label_for_dataset

print(normalize_condition_type("gen_t"))
print(id2label_for_dataset("publaynet"))
```

Return `laygen.modeling_outputs.LayoutGenerationOutput` from `transformers`-style models. This and the following tensor examples need the `torch` extra.

```bash
uv run --package laygen --extra torch python
```

```python
import torch
from laygen.modeling_outputs import LayoutGenerationOutput

out = LayoutGenerationOutput(
    bbox=torch.zeros(1, 2, 4),
    labels=torch.zeros(1, 2, dtype=torch.long),
    mask=torch.tensor([[True, False]]),
    id2label={0: "text"},
)
print(out["bbox"].shape)
```

Return `laygen.pipelines.pipeline_output.LayoutGenerationOutput` from `diffusers` pipelines. It needs the `diffusion` extra.

```bash
uv run --package laygen --extra diffusion python
```

```python
import torch
from laygen.pipelines.pipeline_output import LayoutGenerationOutput

out = LayoutGenerationOutput(
    bbox=torch.zeros(1, 1, 4),
    labels=torch.zeros(1, 1, dtype=torch.long),
    mask=torch.ones(1, 1, dtype=torch.bool),
    id2label={0: "text"},
)
print(out.to_tuple()[0].shape)
```

Subclass `laygen.pipelines.LayoutGenerationPipeline` for a `transformers`-style pipeline that loads one config plus a model or processor from subfolders.

```python
from __future__ import annotations

from pathlib import Path

from transformers import PretrainedConfig

from laygen.pipelines import LayoutGenerationPipeline, PipelineComponentSpec


class TinyModel:
    @classmethod
    def from_pretrained(cls, path: str | Path, **kwargs: object) -> "TinyModel":
        return cls()


class MyPipeline(LayoutGenerationPipeline):
    component_specs = {
        "model": PipelineComponentSpec(
            attribute_name="model",
            subfolder="model",
            loader=TinyModel.from_pretrained,
        )
    }

    @classmethod
    def _from_pretrained_components(
        cls,
        *,
        config: PretrainedConfig,
        components: dict[str, object],
        model_path: Path,
        **kwargs: object,
    ) -> "MyPipeline":
        return cls(config=config, model=components["model"])

    def __init__(self, *, config: PretrainedConfig, model: object) -> None:
        super().__init__(config=config)
        self.model = model

    def __call__(self, **kwargs: object) -> object:
        return {"model": self.model, "config": self.config}
```

Build a diffusion schedule. The function names and arguments follow the CompVis latent-diffusion code, and names used by original implementations, such as `quad`, still work. Common schedules use `diffusers` internally, so this needs the `diffusion` extra.

```python
from laygen.schedulers.continuous import get_beta_schedule, get_ddim_timesteps

betas = get_beta_schedule("quad", num_timesteps=8)
timesteps = get_ddim_timesteps("uniform", 4, 100)
print(betas.shape, timesteps.tolist())
```

Convert boxes to and from normalized center `xywh`, the format that all packages exchange.

```bash
uv run --package laygen --extra torch python
```

```python
import torch
from laygen.common.bbox import denormalize_boxes, normalize_boxes

pixels = torch.tensor([[[10.0, 20.0, 40.0, 60.0]]])
boxes = normalize_boxes(pixels, canvas_size=(100, 100), box_format="ltrb")
print(denormalize_boxes(boxes, canvas_size=(100, 100), box_format="ltrb"))
```

Look up the labels of a dataset.

```bash
uv run --package laygen python
```

```python
from laygen.common.labels import id2label_for_dataset, label2id_for_dataset

print(id2label_for_dataset("publaynet"))
print(label2id_for_dataset("rico25")["Text"])
```

Translate a condition name used by an original implementation into the shared name.

```bash
uv run --package laygen python
```

```python
from laygen.common import normalize_condition_type

print(normalize_condition_type("gen_t"))
print(normalize_condition_type("gen_r"))
```

Generate the model card for a converted LayoutDM checkpoint.

```bash
uv run --package laygen python
```

```python
from laygen.common.model_card import layoutdm_model_card

card = layoutdm_model_card(dataset="rico25")
print(card.data.to_dict()["datasets"])
```

Example output:

```text
['creative-graphic-design/Rico']
```

## Design Rules

These rules apply when you change `laygen` or return its outputs.

Outputs:

- Outputs have the fields `bbox`, `labels`, `mask`, and `id2label`. Boxes are normalized center `xywh` in `[0, 1]`, and `mask=True` marks a valid element.
- Put debug, trajectory, or model-specific data in the optional `intermediates` field. Do not add an `extras` dictionary.
- The two `LayoutGenerationOutput` classes must keep the same field names, order, and defaults. Change both together.
- Shared output tests should use the duck-typed helpers in `laygen.common.testing`, so that they work for both classes.

Pipelines:

- `transformers`-style pipelines subclass `laygen.pipelines.LayoutGenerationPipeline`. It loads and saves the config and subfolders, moves the model between devices and dtypes, and lets a generator take precedence over a seed.
- Each model package writes its own `__call__`.

Where code goes:

- Move code into `laygen` only after at least two model packages need it, or when a shared public interface must exist before the second package arrives.
- Output classes are in `laygen.modeling_outputs` and `laygen.pipelines.pipeline_output`.
- `laygen.common` holds helpers for boxes, conditions, labels, tests, serialization, visualization, model cards, and generators.
- Neural-network blocks are in `laygen.nn`, and scheduler adapters are in `laygen.schedulers`.
- Helpers that use `diffusers` stay behind the `diffusion` extra, unless they specifically target `diffusers` pipeline outputs.

Projects outside this repository can use `laygen` without following its [model framework](https://github.com/creative-graphic-design/design-generators/blob/main/docs/conventions.md#choosing-a-model-framework) or [module-name](https://github.com/creative-graphic-design/design-generators/blob/main/docs/conventions.md#model-package-module-names) conventions.

## Pointers

- [Documentation site](https://creative-graphic-design.github.io/design-generators/)
- [API reference](https://creative-graphic-design.github.io/design-generators/api/libraries/laygen/)
- [Getting started](https://creative-graphic-design.github.io/design-generators/getting-started/)
- [Shared library architecture](https://github.com/creative-graphic-design/design-generators/blob/main/docs/architecture.md): what belongs in each library
- [Conventions](https://github.com/creative-graphic-design/design-generators/blob/main/docs/conventions.md) for outputs and arguments
- [Data sources](https://github.com/creative-graphic-design/design-generators/blob/main/docs/data-sources.md) and [roadmap](https://github.com/creative-graphic-design/design-generators/blob/main/docs/roadmap.md)
