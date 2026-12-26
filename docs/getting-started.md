---
icon: lucide/play
tags:
  - Getting Started
  - Documentation
---

# Getting Started

This guide installs the repository, converts one released checkpoint, and generates a layout with it. It uses LayoutDM, but the other packages with weights work the same way.

The repository is a [`uv` workspace](https://docs.astral.sh/uv/concepts/projects/workspaces/). Each model is a package under `models/*`, and shared libraries live under `lib/*`. The root project holds only repository tooling and minimum versions for `transformers` and `diffusers`, so always select the package you want.

## Install

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --all-packages --locked
```

This installs every package. For development, run `make setup` instead; it also installs the documentation tools and pre-commit hooks.

To work with one model, install only its package. The second command runs its tests.

```bash
uv sync --package layout-dm
uv run --package layout-dm pytest models/layout-dm/tests -m "not vendor_parity and not integration"
```

## Run A Converted Checkpoint

For most models you download the authors' checkpoint and convert it on your machine. Some packages have converted weights on the Hugging Face Hub; their README shows a `published-weights` badge.

Download and convert the LayoutDM checkpoint from the repository root:

```bash
uv run --package layout-dm models/layout-dm/scripts/download_original.py \
  --output-dir .cache/layout-dm/original

uv run --package layout-dm --extra convert models/layout-dm/scripts/convert_original_checkpoint.py \
  --dataset rico25 \
  --starter-dir .cache/layout-dm/original/download \
  --output-dir .cache/layout-dm/converted/layoutdm-rico25
```

Then start Python and load the converted directory with [`from_pretrained`](https://huggingface.co/docs/transformers/main_classes/model):

```bash
uv run --package layout-dm python
```

```python
from layout_dm import LayoutDMPipeline

path = ".cache/layout-dm/converted/layoutdm-rico25"
# After Hub publication: from_pretrained("creative-graphic-design/layoutdm-rico25")
pipe = LayoutDMPipeline.from_pretrained(path)
out = pipe(batch_size=1, seed=0, sampling="deterministic")

print(out.bbox.shape)
print(out.labels.shape)
print(out.mask.shape)
print(out.id2label[0])
```

It prints:

```text
torch.Size([1, 25, 4])
torch.Size([1, 25])
torch.Size([1, 25])
Text
```

The output holds one layout with up to 25 elements:

- `bbox`: boxes as normalized center `xywh` coordinates in `[0, 1]`.
- `labels`: integer label ids of the dataset. `id2label` gives their names.
- `mask`: `True` for real elements, `False` for padding.

All layout models return these fields; see [Public Outputs](conventions.md#public-outputs).

Each package's `REPRODUCING.md` has its own download and conversion commands. It also shows how to compare the package with the original code, and which steps need a GPU. For this model, see the [LayoutDM guide](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-dm/REPRODUCING.md).

## Prompt-Only Packages

LayoutGPT, LayoutPrompter, and PosterO have no checkpoint. They send prompts to an external language model through Pydantic AI. Install the package and set the credentials that your chosen model provider needs. `save_pretrained` and `from_pretrained` store and load the prompt configuration or exemplars; each model page has an example.
