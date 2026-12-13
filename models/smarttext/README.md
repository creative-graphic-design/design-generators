---
language:
  - en
license: "other"
license_name: "upstream-license-review-needed"
license_link: "https://github.com/intchous/SmartText"
library_name: "transformers"
pipeline_tag: "other"
tags:
  - "smarttext"
  - "text-placement"
  - "poster-generation"
  - "content-image"
  - "layout-generation"
datasets:
  - "smarttext-demo"
model-index:
  - name: "SmartText"
    results:
      - task:
          type: "other"
          name: "Content-aware text placement"
        dataset:
          type: "smarttext-demo"
          name: "SmartText vendor demo assets"
          split: "vendor parity fixture"
        metrics:
          - type: "vendor-parity"
            value: "bit-exact"
            name: "Vendor parity"
---

<!-- --8<-- [start:card] -->

# Model Card for SmartText

[![paper](https://img.shields.io/static/v1?label=paper&message=IEEE+TMM+2021&color=blue&style=flat-square)](https://ieeexplore.ieee.org/document/9520053)
![venue](https://img.shields.io/static/v1?label=venue&message=IEEE+TMM+2021&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=review-needed&color=yellow&style=flat-square)
![base](https://img.shields.io/static/v1?label=base&message=transformers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
![dataset](https://img.shields.io/static/v1?label=dataset&message=SmartText+demo&color=informational&style=flat-square)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=bit-exact&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=not-published&color=orange&style=flat-square&logo=huggingface&logoColor=white)

This package ports SmartText, the TMM 2021 content-aware text placement method, into a [`🤗transformers`](https://huggingface.co/docs/transformers/index)-style package for content-aware text placement.

## Model Details

### Model Description

SmartText places text on natural images with a BASNet/GDI saliency model, deterministic candidate-region generation, and the multi-scale ShuffleNetV2 SMT scorer. Public outputs use normalized center `xywh` boxes in `[0, 1]`, integer text labels, a valid-element `mask`, `id2label={0: "text"}`, optional `scores`, and SmartText-specific saliency and candidate artifacts in `intermediates`.

- **Developed by:** Chenhui Li et al.
- **Shared by:** creative-graphic-design.
- **Model type:** content-aware; task: single-task; conditioning: none.
- **Language(s) (NLP):** not applicable.
- **License:** upstream license review needed before publishing converted weights.

### Model Sources

- **Repository:** [SmartText repository](https://github.com/intchous/SmartText)
- **Paper:** [Harmonious Textual Layout Generation over Natural Images via Deep Aesthetics Learning](https://ieeexplore.ieee.org/document/9520053)

## Supported Checkpoints

| Checkpoint                          | Hub ID                                  | Status        |
| ----------------------------------- | --------------------------------------- | ------------- |
| SMT released scorer plus GDI BASNet | `creative-graphic-design/smarttext-smt` | not-published |

## Uses

### Direct Use

Use this package for research inference, conversion checks, and agreement checks against the original implementation for SmartText text placement over natural images.

Conditional generation accepts an RGB content image and prompt text:

```python
from PIL import Image
from smarttext import SmartTextPipeline

pipe = SmartTextPipeline.from_pretrained(
    "creative-graphic-design/smarttext-smt",
)
output = pipe(
    Image.open("image.jpg").convert("RGB"),
    prompt="ICME 2020\n6-10 July, London",
    condition_type="content_image",
)
```

### Downstream Use

Downstream systems can use the returned `bbox`, `labels`, `mask`, and `scores` to place a rendered text block or to compare candidate text placements for design automation research.

### Out-of-Scope Use

The package is not intended for text-only layout generation, document page layout synthesis, or safety-critical automated publishing workflows. SmartText only supports `condition_type="content_image"` because the method needs image saliency or candidate boxes to place text.

## Bias, Risks, and Limitations

The original SmartText training data is not distributed in this repository, and converted-weight redistribution needs upstream license review. The ordinary tests use synthetic images and optional original demo assets.

The RoI/RoD alignment modules are PyTorch ports of the original forward kernels. Because the compiled extensions do not build against the current PyTorch extension API, the reference harness imports `smtModel.py` with the same PyTorch shim without modifying upstream source files.

The shim follows the original CUDA kernel formulas directly: RoIAlign samples the scaled box lattice with `+1` width/height and bilinear interpolation, RoDAlign samples the whole feature lattice with `(height - 1.001)/(aligned_height - 1)` and zeroes samples inside the scaled box, and both `Avg` modules apply the original 2x2 stride-1 average pooling. Equivalence to the unavailable compiled extension is source-level rather than binary-verified.

### Recommendations

Use the agreement-check commands before comparing research results, and inspect generated boxes visually when moving beyond the original demo images.

## How to Get Started with the Model

Install the package directly from this repository. The command includes shared packages when they are not published on PyPI.

```bash
pip install \
  "basnet @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/basnet" \
  "laygen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen" \
  "smarttext @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/smarttext"
```

The Hub checkpoint is not published yet. Follow [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/smarttext/REPRODUCING.md) to convert the released weights locally and load the converted directory:

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --package smarttext
# The conversion creates `.cache/smarttext/converted/smarttext-smt`.
```

```python
from smarttext import SmartTextPipeline

pipe = SmartTextPipeline.from_pretrained(
    ".cache/smarttext/converted/smarttext-smt",
)

# After Hub publication: from_pretrained("creative-graphic-design/smarttext-smt")
```

## Training Details

### Training Data

The original SmartText training data is not included here. This package documents and verifies conversion of the released SMT scorer and GDI BASNet checkpoints.

### Training Procedure

Training is not implemented in this workspace member. The package focuses on architecture porting, checkpoint conversion, and inference agreement with the original implementation.

## Evaluation

### Parity Results

| Check                |                                  Cases | Criterion                                                                                                    | Result |
| -------------------- | -------------------------------------: | ------------------------------------------------------------------------------------------------------------ | ------ |
| BASNet saliency maps |                 3 original demo images | Bit-exact PNG-space tensor match, `max_abs_diff=0.0`, same-device comparison                                 | Passed |
| Candidate JSON       | 3 original demo images / 43 candidates | Exact JSON match against original `gen_boxes_multi`, mismatches=0                                            | Passed |
| Scorer inputs        |                          43 candidates | Exact tensor match against original `setup_test_dataset` RoE preprocessing, `max_abs_diff=0.0`               | Passed |
| Raw SMT scores       |                          43 candidates | Bit-exact with `torch.use_deterministic_algorithms(True)`, TF32 disabled, cuDNN disabled, `max_abs_diff=0.0` | Passed |
| Selected boxes       |                   3 images, top 3 each | Exact selected candidate indices                                                                             | Passed |
| Text color           |                   3 selected top boxes | Exact hex color match against original `cal_best_color` with fixed KMeans seed and threadpool limit          | Passed |

## Reproducibility

See [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/smarttext/REPRODUCING.md) to reproduce the original-implementation agreement checks by downloading the released weights, generating original-implementation references on one GPU, converting checkpoints, and running the agreement tests with missing required assets treated as failures. cuDNN is disabled for agreement checks because the first divergent op with cuDNN enabled is the scorer's first ShuffleNetV2 convolution (`Feat_ext.feature3.0.0`), which differs by a few float32 ULPs across processes even with deterministic algorithms enabled.

## License

The wrapper code follows this repository's license. Upstream SmartText code and converted-weight redistribution need review because the visible MIT file in the upstream SmartText repository `LICENSE` file names SSD authors rather than the SmartText authors.

## Citation

```bibtex
@article{li2021smarttext,
  title={Harmonious Textual Layout Generation over Natural Images via Deep Aesthetics Learning},
  author={Li, Chenhui and others},
  journal={IEEE Transactions on Multimedia},
  year={2021}
}
```

<!-- --8<-- [end:card] -->
