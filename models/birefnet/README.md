---
language:
  - en
license: "other"
license_name: "upstream-license-review-needed"
license_link: "https://github.com/ZhengPeng7/BiRefNet"
library_name: "transformers"
pipeline_tag: "other"
tags:
  - "birefnet"
  - "image-segmentation"
  - "background-removal"
model-index:
  - name: "BiRefNet"
    results:
      - task:
          type: "other"
          name: "Foreground-mask segmentation"
        dataset:
          type: "fixed-inputs"
          name: "Three fixed 1024x1024 RGB images"
          split: "parity-not-verified"
        metrics:
          - type: "vendor-parity"
            value: "not-verified"
            name: "Vendor parity"
---

<!-- --8<-- [start:card] -->

# Model Card for BiRefNet

[![arXiv](https://img.shields.io/static/v1?label=arXiv&message=2401.03407&color=b31b1b&style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2401.03407)
![venue](https://img.shields.io/static/v1?label=venue&message=CAAI+AIR+2024&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=review-needed&color=yellow&style=flat-square)
![base](https://img.shields.io/static/v1?label=base&message=transformers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
![task](https://img.shields.io/static/v1?label=task&message=saliency&color=purple&style=flat-square)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=not-verified&color=lightgrey&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=published-weights&color=brightgreen&style=flat-square&logo=huggingface&logoColor=white)

This package implements BiRefNet foreground-mask prediction for image cutout, dichotomous image segmentation, salient object detection, and related tasks. It supports 16 official checkpoints through [`🤗transformers`](https://huggingface.co/docs/transformers/index) model and image-processor classes listed in [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/birefnet/REPRODUCING.md).

## Model Details

### Model Description

BiRefNet uses bilateral reference information to localize foreground objects and refine mask boundaries. Its official checkpoints use Swin-L or Swin-T backbones and were trained for different image-segmentation tasks.

- **Developed by:** Zheng Peng and contributors.
- **Shared by:** creative-graphic-design.
- **Model type:** content-aware; task: saliency; conditioning: saliency.
- **Language(s) (NLP):** not applicable.
- **License:** Checkpoint licenses follow each pinned source card. Fifteen cards declare MIT; the pinned `BiRefNet-DIS5K-TR_TEs` card does not specify a license. Training datasets have separate terms that may differ.

### Model Sources

- **Repository:** [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet)
- **Paper:** [Bilateral Reference for High-Resolution Dichotomous Image Segmentation](https://arxiv.org/abs/2401.03407)

## Supported Checkpoints

The package supports 16 official checkpoint repositories at fixed Hugging Face revisions. See [the pinned checkpoint matrix](https://github.com/creative-graphic-design/design-generators/blob/main/models/birefnet/REPRODUCING.md#checkpoints) for repository names and revisions.

All converted checkpoints use the Hub repository [`creative-graphic-design/birefnet-dis`](https://huggingface.co/creative-graphic-design/birefnet-dis), with each model stored under its own `checkpoints/<checkpoint-name>/` folder.

## Uses

### Direct Use

Use BiRefNet to extract foreground masks from RGB images for background removal, cutout workflows, and dichotomous or salient object segmentation. Load a converted checkpoint and run inference on an RGB image:

```python
from PIL import Image
from birefnet import BiRefNetImageProcessor, BiRefNetModel

processor = BiRefNetImageProcessor.from_pretrained(".cache/birefnet/converted/BiRefNet")
model = (
    BiRefNetModel.from_pretrained(".cache/birefnet/converted/BiRefNet")
    .to("cuda")
    .eval()
)
inputs = processor(images=Image.open("input.png"), return_tensors="pt")
inputs = {name: value.to("cuda") for name, value in inputs.items()}
logits = model(**inputs).logits
mask = processor.post_process_masks(logits, [(1024, 1024)])[0]
print(mask.shape)
```

```text
(1, 1024, 1024)
```

### Downstream Use

Use the predicted mask for image cutout and downstream design workflows after visual review.

### Out-of-Scope Use

Predictions are not ground-truth annotations, identity verification, medical segmentation, or a substitute for review of generated cutouts.

## Bias, Risks, and Limitations

Fifteen pinned checkpoint cards declare MIT. The pinned `BiRefNet-DIS5K-TR_TEs` card does not specify a license; see the checkpoint table in [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/birefnet/REPRODUCING.md#checkpoints). Training data mixtures vary by checkpoint and include datasets with their own terms. The upstream author recommends reviewing dataset terms, including the terms associated with PPM-100 used for BiRefNet-matting. Dataset or commercial-use rights have not been independently established here.

### Recommendations

Review masks at fine boundaries before using cutouts in published designs. Evaluate each task-specific checkpoint on the intended image domain.

## How to Get Started with the Model

Install the workspace package and its shared library from the repository, then follow the conversion walkthrough to produce a local checkpoint.

```bash
pip install "laygen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen" "birefnet @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/birefnet"
```

## Training Details

### Training Data

Official checkpoint training mixes differ by task and use released datasets with separate license terms. Dataset and commercial-use rights have not been independently established here.

### Training Procedure

This package converts released weights and runs inference. Training is outside its scope.

## Evaluation

### Parity Results

| Comparison                                            |                          Cases | Criterion                                                                                     | Result                                                                             |
| ----------------------------------------------------- | -----------------------------: | --------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| Model only on identical normalized tensors            | 48 (3 images × 16 checkpoints) | Sigmoid-mask maximum absolute error ≤ `1e-4`; thresholded pixel agreement ≥ `99.99%` at `0.5` | CPU: 48/48 passed; maximum error `5.29289246e-05`; minimum agreement `99.9999702%` |
| Reference and package preprocessing                   | 48 (3 images × 16 checkpoints) | Exact normalized input-tensor equality                                                        | CPU: 48/48 passed; maximum error `0`; exact agreement `100%`                       |
| End-to-end through source-resolution mask restoration | 48 (3 images × 16 checkpoints) | Sigmoid-mask maximum absolute error ≤ `1e-4`; thresholded pixel agreement ≥ `99.99%` at `0.5` | CPU: 48/48 passed; maximum error `4.54485416e-05`; minimum agreement `99.9999046%` |

vendor parity is not verified until these CPU results receive independent verification. The measurements do not cover the reference inference script's CUDA bf16 autocast path.

The thresholds and fixed-input dimensions follow the [BiRefNet parity amendment](https://github.com/creative-graphic-design/design-generators/issues/592#issuecomment-7332682205).

Stage-feature measurements and the numerical rationale are documented in [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/birefnet/REPRODUCING.md#swin-numerical-correspondence).

## Reproducibility

Follow the [conversion and parity walkthrough](https://github.com/creative-graphic-design/design-generators/blob/main/models/birefnet/REPRODUCING.md) to download pinned public weights, convert all checkpoints, and compare reference and package outputs.

## Citation

```bibtex
@article{zheng2024birefnet,
  title={Bilateral Reference for High-Resolution Dichotomous Image Segmentation},
  author={Zheng, Peng and others},
  journal={arXiv preprint arXiv:2401.03407},
  year={2024}
}
```

<!-- --8<-- [end:card] -->
