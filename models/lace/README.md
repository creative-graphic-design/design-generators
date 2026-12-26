---
language:
  - en
license: "mit"
library_name: "diffusers"
pipeline_tag: "other"
tags:
  - "lace"
  - "layout-generation"
datasets:
  - "creative-graphic-design/Rico"
  - "RICO13"
  - "creative-graphic-design/PubLayNet"
model-index:
  - name: "LACE"
    results:
      - task:
          type: "other"
          name: "Layout generation"
        dataset:
          type: "creative-graphic-design/Rico"
          name: "RICO25"
          config: "ui-screenshots-and-hierarchies-with-semantic-annotations"
          split: "vendor parity fixture"
        metrics:
          - type: "vendor-parity"
            value: "see Parity Results"
            name: "Vendor parity"
---

<!-- --8<-- [start:card] -->

# Model Card for LACE

[![OpenReview](https://img.shields.io/static/v1?label=OpenReview&message=kJ0qp9Xdsh&color=blue&style=flat-square)](https://openreview.net/forum?id=kJ0qp9Xdsh)
![venue](https://img.shields.io/static/v1?label=venue&message=ICLR+2024&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=MIT&color=green&style=flat-square&logo=opensourceinitiative&logoColor=white)
![base](https://img.shields.io/static/v1?label=base&message=diffusers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=RICO25&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/Rico)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=RICO13&color=informational&style=flat-square)](https://huggingface.co/datasets/creative-graphic-design/Rico)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=PubLayNet&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/PubLayNet)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=bit-exact&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=not-published&color=orange&style=flat-square&logo=huggingface&logoColor=white)

LACE (LAyout Constraint diffusion modEl, ICLR 2024) is a diffusion model that generates, completes, and refines document and mobile UI layouts. Its training loss penalizes misaligned and overlapping elements. This package runs it as a [`🧨diffusers`](https://huggingface.co/docs/diffusers/index)-compatible pipeline.

## Model Details

### Model Description

A LACE layout is a set of up to 25 elements, each with a category and a box. The model starts from random noise and refines the categories and boxes together over 100 steps. You can let it generate everything, or give it the categories, the categories and sizes, part of a layout, or a rough layout to refine. Refinement starts from the layout you give it and runs only the last 21 steps.

The pipeline returns boxes as center `xywh` values in `[0, 1]` and integer labels, which `id2label` maps to category names. Outputs are padded to 25 elements, and `mask` marks the real ones.

- **Developed by:** Jian Chen et al.
- **Shared by:** creative-graphic-design.
- **Model type:** content-agnostic; task: task-agnostic; conditioning: unconditional, label, label_size, completion, refinement.
- **Language(s) (NLP):** not applicable.
- **License:** MIT.

### Model Sources

- **Repository:** [LACE repository](https://github.com/puar-playground/LACE)
- **Paper:** [OpenReview paper page](https://openreview.net/forum?id=kJ0qp9Xdsh)

## Supported Checkpoints

No converted checkpoint is on the Hub yet. To use the PubLayNet or RICO25 model, convert the authors' weights on your machine with the steps in [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/lace/REPRODUCING.md).

| Checkpoint | Hub ID                                                                                                    | Status                                                                        |
| ---------- | --------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| PubLayNet  | [`creative-graphic-design/lace-publaynet`](https://huggingface.co/creative-graphic-design/lace-publaynet) | not-published; label-conditioned generation matches the original code exactly |
| RICO13     | [`creative-graphic-design/lace-rico13`](https://huggingface.co/creative-graphic-design/lace-rico13)       | planned; the authors' public archive has no RICO13 checkpoint                 |
| RICO25     | [`creative-graphic-design/lace-rico25`](https://huggingface.co/creative-graphic-design/lace-rico25)       | not-published; label-conditioned generation matches the original code exactly |

## Uses

### Direct Use

Use LACE to generate, complete, or refine document page layouts (PubLayNet) and mobile UI layouts (RICO25). `condition_type` sets what you give the model:

| `condition_type` | Required inputs                   | Effect                                                                         |
| ---------------- | --------------------------------- | ------------------------------------------------------------------------------ |
| `unconditional`  | none                              | generates categories and boxes                                                 |
| `label`          | `labels`, `bbox`, optional `mask` | keeps the categories and generates the boxes; the values in `bbox` are ignored |
| `label_size`     | `labels`, `bbox`, optional `mask` | keeps the categories and sizes and generates the positions                     |
| `completion`     | `labels`, `bbox`, optional `mask` | keeps a random part of the given elements and generates the rest               |
| `refinement`     | `labels`, `bbox`, optional `mask` | adds a little noise to the given layout, then denoises it                      |

In every mode, `beautify=True` adjusts the finished boxes to improve their alignment. This can also change element sizes, even in `label_size` mode.

### Downstream Use

The boxes and labels can feed a document or UI renderer, a design tool, or a comparison of layout generation methods.

### Out-of-Scope Use

LACE takes no image as input, so it cannot place elements around the content of a photo or poster. It outputs only categories and boxes, not text or pixels.

## Bias, Risks, and Limitations

- A layout can have at most 25 elements.
- Each checkpoint knows only the categories of its dataset: 5 for PubLayNet and 25 for RICO25.
- In `completion` mode you cannot choose which elements stay. The pipeline keeps each one at random, by default with a probability of at most 20%.

### Recommendations

Check generated layouts for misaligned or overlapping elements before you use them. `beautify=True` penalizes misalignment and, by default only for PubLayNet, overlap. It runs 1,000 optimization steps on each batch.

## How to Get Started with the Model

The weights must be converted locally, so start from a checkout of this repository:

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --package lace
```

Next, run the download and conversion steps in [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/lace/REPRODUCING.md). They create `.cache/lace/converted/lace-publaynet` and `.cache/lace/converted/lace-rico25`. Then start Python from the repository root:

```bash
uv run --package lace python
```

This example generates one document layout without any condition:

```python
from lace import LacePipeline

path = ".cache/lace/converted/lace-publaynet"
# After Hub publication: from_pretrained("creative-graphic-design/lace-publaynet")
pipe = LacePipeline.from_pretrained(path)
out = pipe(batch_size=1, seed=0)

print(out.bbox.shape)
print(out.labels.shape)
print(out.id2label[int(out.labels[out.mask][0])])
print(out.mask.any().item())
```

```text
torch.Size([1, 25, 4])
torch.Size([1, 25])
text
True
```

This example fixes the categories and sizes of two elements and lets the model place them:

```python
out = pipe(
    condition_type="label_size",
    labels=[[0, 1]],
    bbox=[[[0.50, 0.50, 0.30, 0.20], [0.30, 0.25, 0.20, 0.10]]],
    mask=[[True, True]],
    seed=0,
)
print(out.bbox.shape)
```

To convert one downloaded checkpoint instead of both, run the conversion script directly:

```bash
uv run --package lace models/lace/scripts/convert_checkpoint.py \
  --dataset publaynet \
  --checkpoint .cache/lace/original/model/publaynet_best.pt \
  --output .cache/lace/converted/lace-publaynet
```

To use the package in another project, install it with its shared library. This does not download any weights.

```bash
pip install \
  "laygen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen" \
  "lace @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/lace"
```

## Training Details

### Training Data

The models are trained on layouts with at most 25 elements. The authors prepared their files from the original PubLayNet and Rico releases; the links below lead to the same datasets on the Hub. This package can train on PubLayNet and RICO25, but not on RICO13.

| Dataset   | Dataset ID                                                                                               | Notes                                                                                   |
| --------- | -------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| RICO25    | [`creative-graphic-design/Rico`](https://huggingface.co/datasets/creative-graphic-design/Rico)           | 25 categories; configuration `ui-screenshots-and-hierarchies-with-semantic-annotations` |
| RICO13    | [`creative-graphic-design/Rico`](https://huggingface.co/datasets/creative-graphic-design/Rico)           | the same dataset, mapped to 13 categories                                               |
| PubLayNet | [`creative-graphic-design/PubLayNet`](https://huggingface.co/datasets/creative-graphic-design/PubLayNet) | 5 categories; default configuration                                                     |

### Training Procedure

This package can train LACE on PubLayNet and RICO25. Trained for 50 epochs with the same settings, it produces the same weights as the original code. Models trained this way are much worse than the authors' released checkpoints, so use the converted checkpoints to generate layouts. For generation from given labels, FID (lower is better) is 137–145 after training here and 4.86 for the released checkpoint on PubLayNet; on RICO25 it is 165–176 and 3.38. [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/lace/TRAINING.md) has the commands and full results.

#### Preprocessing

Each layout is padded to 25 elements with an extra padding category. Categories are one-hot encoded, and box values are scaled from `[0, 1]` to `[-1, 1]`.

#### Training Hyperparameters

- **Training regime:** 50 epochs with batch size 256, Adam at learning rate 1e-5, gradient clipping at 1.0, and 32-bit precision.

#### Speeds, Sizes, Times

The PubLayNet model has 46.1 million parameters and the RICO25 model has 16.8 million.

## Evaluation

### Testing Data, Factors & Metrics

#### Testing Data

The authors' PubLayNet and RICO25 checkpoints were run on every layout in the two test splits: 11,142 for PubLayNet and 4,218 for RICO25.

#### Factors

Results are reported for each dataset. Label-conditioned generation is the only generation mode that was compared with the original code.

#### Metrics

The converted model must give exactly the same output as the original code. FID measures how far the generated layouts are from the test layouts; lower is better.

### Parity Results

With the same weights and random seeds, this package and the original code gave identical results in every case that was compared:

| Check                                   | Dataset   | Cases               | Result                                                |
| --------------------------------------- | --------- | ------------------- | ----------------------------------------------------- |
| One denoiser call                       | PubLayNet | 2 random inputs     | identical output                                      |
| One denoiser call                       | RICO25    | 2 random inputs     | identical output                                      |
| Label-conditioned generation, 100 steps | PubLayNet | 11,142 test layouts | identical boxes, labels, and masks; FID 4.86 for both |
| Label-conditioned generation, 100 steps | RICO25    | 4,218 test layouts  | identical boxes, labels, and masks; FID 3.38 for both |

The `unconditional`, `label_size`, `completion`, and `refinement` modes and `beautify=True` have not been compared with the original code. RICO13 has not been checked at all, because there is no public checkpoint for it.

## Reproducibility

See [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/lace/REPRODUCING.md) for the commands that download the authors' checkpoints, convert them, and check that the converted models load and generate layouts.

## Environmental Impact

Energy use and carbon emissions were not measured.

## Technical Specifications

### Model Architecture and Objective

LACE is a transformer that predicts the noise in a noisy layout. It has 4 layers and 16 attention heads, with a hidden size of 1024 for PubLayNet and 512 for RICO25. Its training loss adds alignment, overlap, and box reconstruction terms to the usual noise prediction loss.

### Compute Infrastructure

#### Hardware

The generation and training commands in the linked guides use one CUDA GPU. Downloading and converting the checkpoints needs no GPU.

#### Software

In a checkout of this repository, run commands from the root with `uv run --package lace ...` so that `uv` picks the right dependencies.

## License

The package code in this repository is Apache-2.0. The original LACE code is released under the MIT License. The authors' checkpoints and the datasets keep their own licenses and terms.

Original sources:

- Original implementation: https://github.com/puar-playground/LACE
- Checkpoints and datasets: https://huggingface.co/datasets/puar-playground/LACE
- Paper: https://openreview.net/forum?id=kJ0qp9Xdsh

## Citation

```bibtex
@inproceedings{
    chen2024towards,
    title={Towards Aligned Layout Generation via Diffusion Model with Aesthetic Constraints},
    author={Jian Chen and Ruiyi Zhang and Yufan Zhou and Changyou Chen},
    booktitle={The Twelfth International Conference on Learning Representations},
    year={2024},
    url={https://openreview.net/forum?id=kJ0qp9Xdsh}
}
```

<!-- --8<-- [end:card] -->
