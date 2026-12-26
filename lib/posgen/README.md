# posgen

![package](https://img.shields.io/static/v1?label=package&message=posgen&color=blue&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=Apache-2.0&color=green&style=flat-square&logo=apache&logoColor=white)
![python](https://img.shields.io/static/v1?label=python&message=%3E%3D3.11&color=blue&style=flat-square&logo=python&logoColor=white)
![runtime](https://img.shields.io/static/v1?label=runtime&message=torch&color=informational&style=flat-square)
![status](https://img.shields.io/static/v1?label=status&message=skeleton&color=lightgrey&style=flat-square)
[![docs](https://img.shields.io/static/v1?label=docs&message=online&color=brightgreen&style=flat-square&logo=readthedocs&logoColor=white)](https://creative-graphic-design.github.io/design-generators/)

`posgen` holds what the poster models in this repository share: the names of their datasets, the labels in each dataset, and a small container for element positions. Poster models place elements on an existing image, so their labels differ from those of general layout models.

The library is small on purpose:

- `DatasetName` lists the supported poster datasets.
- The label helpers list and normalize the class names of a dataset, such as the Crello element types.
- `PositionContent` holds position tensors and their masks.

For output classes, box conversion, schedulers, and model cards, use [`laygen`](https://github.com/creative-graphic-design/design-generators/tree/main/lib/laygen).

## Install

Install directly from this repository.

```bash
pip install "posgen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/posgen"
```

In a clone of the repository, use `uv`:

```bash
uv sync --package posgen
```

## API

List the labels of a dataset, normalize a label name, and summarize positions:

```bash
uv run --package posgen python
```

```python
import torch
from posgen.common import (
    PositionContent,
    assert_position_content_schema,
    labels_for_dataset,
    normalize_label,
    render_position_summary,
)

content = PositionContent(
    positions=torch.zeros(1, 2, 2),
    mask=torch.tensor([[True, False]]),
)
assert_position_content_schema(content)
print(normalize_label("Anchor-Point"))
print(render_position_summary(content))
print(labels_for_dataset("crello"))
```

Example output:

```text
anchor_point
1 active positions
('coloredBackground', 'imageElement', 'maskElement', 'svgElement', 'textElement')
```

## Scope

- Keep generic position containers, label normalization, output checks for tests, and short summaries here.
- Use `posgen` only for poster and content-aware models.
- Keep saliency, retrieval, ranking, rendering, and dataset-specific placement logic in the model packages until its reuse is proven.

## Dependency Direction

`posgen` may depend on [`laygen`](https://github.com/creative-graphic-design/design-generators/tree/main/lib/laygen) when poster packages need shared layout code; today only its tests do. `laygen` must not depend on `posgen`.

```mermaid
graph LR
    laygen["laygen"] --> model_packages["model packages"]
    laygen -. "test dependency" .-> posgen["posgen"]
    posgen --> poster_models["poster or content-aware model packages"]
```

The arrows point from a library to the packages that import it.

## Growth Rule

Add to `posgen` only when a second package needs the same behavior, or when the first package needs a stable public interface before other poster or content-aware packages arrive.

## Pointers

- [Documentation site](https://creative-graphic-design.github.io/design-generators/)
- [API reference](https://creative-graphic-design.github.io/design-generators/api/libraries/posgen/)
- [Shared library architecture](https://github.com/creative-graphic-design/design-generators/blob/main/docs/architecture.md): what belongs in each library
- [Conventions](https://github.com/creative-graphic-design/design-generators/blob/main/docs/conventions.md) for outputs and arguments
- [Data sources](https://github.com/creative-graphic-design/design-generators/blob/main/docs/data-sources.md) and [roadmap](https://github.com/creative-graphic-design/design-generators/blob/main/docs/roadmap.md)
