---
language:
  - en
license: "agpl-3.0"
library_name: "transformers"
pipeline_tag: "other"
tags:
  - "layoutganpp"
  - "layout-generation"
datasets:
  - "creative-graphic-design/Rico"
  - "creative-graphic-design/PubLayNet"
  - "creative-graphic-design/magazine"
model-index:
  - name: "LayoutGAN++"
    results:
      - task:
          type: "other"
          name: "Layout generation"
        dataset:
          type: "creative-graphic-design/Rico"
          name: "RICO13"
          config: "ui-screenshots-and-hierarchies-with-semantic-annotations"
          split: "vendor parity fixture"
        metrics:
          - type: "vendor-parity"
            value: "see Parity Results"
            name: "Vendor parity"
---

<!-- --8<-- [start:card] -->

# Model Card for LayoutGAN++

[![DOI](https://img.shields.io/static/v1?label=DOI&message=10.1145%2F3474085.3475497&color=blue&style=flat-square&logo=doi&logoColor=white)](https://doi.org/10.1145/3474085.3475497)
![venue](https://img.shields.io/static/v1?label=venue&message=ACM+MM+2021&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=AGPL-3.0&color=orange&style=flat-square&logo=opensourceinitiative&logoColor=white)
![base](https://img.shields.io/static/v1?label=base&message=transformers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=RICO13&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/Rico)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=PubLayNet&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/PubLayNet)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=Magazine&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/magazine)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=tolerance-verified&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=not-published&color=orange&style=flat-square&logo=huggingface&logoColor=white)

[LayoutGAN++](https://doi.org/10.1145/3474085.3475497) is a Transformer-based GAN that generates 2D graphic and UI layouts from element-label constraints, exposed with a [`🤗transformers`](https://huggingface.co/docs/transformers/index)-compatible pipeline.

## Model Details

### Model Description

LayoutGAN++ (also known as Const-layout) generates bounding boxes for document, magazine, and mobile UI layouts conditioned on requested element labels for RICO13, PubLayNet, and Magazine. Its `LayoutGANPPPipeline` returns normalized center `xywh` boxes in `[0, 1]`, dataset-local integer labels, a valid-element `mask`, and `id2label`.

- **Developed by:** Kotaro Kikuchi et al.
- **Shared by:** creative-graphic-design.
- **Model type:** content-agnostic; task: single-task; conditioning: label.
- **Language(s) (NLP):** not applicable.
- **License:** AGPL-3.0.

### Model Sources

- **Repository:** [Const-layout repository](https://github.com/ktrk115/const_layout)
- **Paper:** [DOI 10.1145/3474085.3475497](https://doi.org/10.1145/3474085.3475497)

## Supported Checkpoints

| Checkpoint | Hub ID                                                                                                                  | Status        |
| ---------- | ----------------------------------------------------------------------------------------------------------------------- | ------------- |
| RICO13     | [`creative-graphic-design/layoutganpp-rico`](https://huggingface.co/creative-graphic-design/layoutganpp-rico)           | not-published |
| PubLayNet  | [`creative-graphic-design/layoutganpp-publaynet`](https://huggingface.co/creative-graphic-design/layoutganpp-publaynet) | not-published |
| Magazine   | [`creative-graphic-design/layoutganpp-magazine`](https://huggingface.co/creative-graphic-design/layoutganpp-magazine)   | not-published |

## Uses

### Direct Use

Use LayoutGAN++ to generate mobile UI, document, and magazine layouts conditioned on a list of element labels.

Conditional generation accepts label prompts for the converted generator:

```python
from layoutganpp import LayoutGANPPPipeline

pipe = LayoutGANPPPipeline.from_pretrained(
    "creative-graphic-design/layoutganpp-publaynet"
)
out = pipe(labels=[["text", "figure"]], seed=0)
print(out.bbox, out.labels, out.mask)
```

Model/processor usage is also available for lower-level checks:

```python
from layoutganpp import LayoutGANPPModel, LayoutGANPPProcessor

model = LayoutGANPPModel.from_pretrained(
    "creative-graphic-design/layoutganpp-publaynet"
).eval()
processor = LayoutGANPPProcessor.from_pretrained(
    "creative-graphic-design/layoutganpp-publaynet"
)
encoded = processor([["text", "figure"]])
out = model.generate(**encoded, seed=0)
print(processor.batch_decode(out.bbox, out.labels, out.mask))
```

### Downstream Use

Generated layouts may feed rendering, design tooling, layout evaluation, or downstream content placement systems after task-specific validation.

### Out-of-Scope Use

Do not use LayoutGAN++ for content-aware poster placement over images, pixel-level rendering, or production UI layouts without accessibility and visual review.

## Bias, Risks, and Limitations

Generated layouts inherit the label vocabularies, element distributions, and annotation limits of RICO13, PubLayNet, and Magazine.

### Recommendations

Re-run the agreement-check suite against the original implementation before publishing converted checkpoints or comparing new results.

## How to Get Started with the Model

Install the package directly from this repository. The command includes shared packages when they are not published on PyPI.

```bash
pip install \
  "laygen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen" \
  "layoutganpp @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/layoutganpp"
```

Clone this repository, install the workspace member, and run the download and conversion steps in [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layoutganpp/REPRODUCING.md). Those steps create `.cache/layoutganpp/converted/layoutganpp-rico`.

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --package layoutganpp
uv run --package layoutganpp python
```

```python
from layoutganpp import LayoutGANPPPipeline

path = ".cache/layoutganpp/converted/layoutganpp-rico"
# After Hub publication: from_pretrained("creative-graphic-design/layoutganpp-rico")
pipe = LayoutGANPPPipeline.from_pretrained(path)
out = pipe(labels=[["Toolbar", "Image"]], seed=0)

print(out.bbox)
print(out.labels)
print(out.mask)
```

## Training Details

### Training Data

| Dataset   | Dataset ID                                                                                               | Notes                                                    |
| --------- | -------------------------------------------------------------------------------------------------------- | -------------------------------------------------------- |
| RICO13    | [`creative-graphic-design/Rico`](https://huggingface.co/datasets/creative-graphic-design/Rico)           | ui-screenshots-and-hierarchies-with-semantic-annotations |
| PubLayNet | [`creative-graphic-design/PubLayNet`](https://huggingface.co/datasets/creative-graphic-design/PubLayNet) | default                                                  |
| Magazine  | [`creative-graphic-design/magazine`](https://huggingface.co/datasets/creative-graphic-design/magazine)   | polygon-based train-only source                          |

The LayoutGAN++ `rico` checkpoint uses the original 13-class RICO label space (`Toolbar`, `Image`, `Text`, ...). The dataset badge and metadata point to [`creative-graphic-design/Rico`](https://huggingface.co/datasets/creative-graphic-design/Rico) because that is the canonical hosted source; the processor keeps the checkpoint-local RICO13 label mapping in `id2label`.

### Training Procedure

This package includes package-local training infrastructure; staged training checks for Magazine are documented in [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layoutganpp/TRAINING.md). Full-run training reproduction is not claimed.

#### Preprocessing

Inputs and outputs are normalized to the public layout schema at package boundaries. Boxes, tokens, prompts, or analog bits that follow the original implementation stay inside package adapters and fixtures used for agreement checks.

#### Training Hyperparameters

- **Training regime:** original upstream recipe represented by package-local configs; staged training evidence is available for Magazine, while full-run training reproduction is not claimed.

#### Speeds, Sizes, Times

Training-time and carbon measurements are unknown.

## Evaluation

### Testing Data, Factors & Metrics

#### Testing Data

Agreement checks use local-only generated fixtures and converted checkpoint directories. Large generated tensors, images, weights, and downloaded artifacts are not committed.

#### Factors

Agreement results are reported separately by dataset, checkpoint, condition mode, seed, or prompt fixture where the package has recorded evidence.

#### Metrics

Metrics are exact tensor equality, exact token or byte equality, or an explicitly stated numeric tolerance against the original implementation.

### Parity Results

| Dataset   | Compared artifact                                                       | Cases | Match criterion                                                       | Result |
| --------- | ----------------------------------------------------------------------- | ----: | --------------------------------------------------------------------- | ------ |
| Rico      | Original-implementation `netG` fixture vs. converted `LayoutGANPPModel` |     1 | `(3, 9, 4)` bbox; `torch.testing.assert_close(atol=1e-6, rtol=1e-5)`  | passed |
| PubLayNet | Original-implementation `netG` fixture vs. converted `LayoutGANPPModel` |     1 | `(3, 9, 4)` bbox; `torch.testing.assert_close(atol=1e-6, rtol=1e-5)`  | passed |
| Magazine  | Original-implementation `netG` fixture vs. converted `LayoutGANPPModel` |     1 | `(3, 33, 4)` bbox; `torch.testing.assert_close(atol=1e-6, rtol=1e-5)` | passed |

## Reproducibility

See [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layoutganpp/REPRODUCING.md) for the commands that download original-implementation assets, generate reference outputs, run agreement checks, convert checkpoints, and smoke-test local loading.

## Environmental Impact

No full-run model training is claimed by this package. Conversion, staged training checks, and agreement-check costs depend on the selected dataset and local hardware.

## Technical Specifications

### Model Architecture and Objective

LayoutGAN++ loads the released Const-layout generator checkpoints and predicts element boxes from label prompts. The runtime surface covers generator inference and processor decoding only; the original latent optimization loop, training pipeline, rendered image generation, and dataset preprocessing code are outside this wrapper.

### Compute Infrastructure

Agreement-check commands are intended for one explicitly selected GPU when the original implementation requires CUDA.

#### Hardware

CPU is sufficient for import and most smoke tests. CUDA is required for heavyweight agreement checks when the original implementation requires it.

#### Software

Use `uv run --package layoutganpp ...` from the repository root so workspace dependency sources and extras resolve correctly.

## License

Repository wrapper code is Apache-2.0. The original implementation is released under GNU AGPLv3. Converted checkpoints and package metadata keep `agpl-3.0` model-card metadata.

## Citation

```bibtex
@inproceedings{Kikuchi2021,
    title = {Constrained Graphic Layout Generation via Latent Optimization},
    author = {Kotaro Kikuchi and Edgar Simo-Serra and Mayu Otani and Kota Yamaguchi},
    booktitle = {ACM International Conference on Multimedia},
    series = {MM '21},
    year = {2021},
    pages = {88--96},
    doi = {10.1145/3474085.3475497}
}
```

<!-- --8<-- [end:card] -->
