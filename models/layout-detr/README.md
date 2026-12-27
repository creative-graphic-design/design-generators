---
language:
  - en
license: "apache-2.0"
library_name: "transformers"
pipeline_tag: "other"
tags:
  - "layout-detr"
  - "layout-generation"
  - "content-image"
  - "ad-banner"
datasets:
  - "ad-banner"
model-index:
  - name: "LayoutDETR"
    results:
      - task:
          type: "other"
          name: "Content-image layout generation"
        dataset:
          type: "ad-banner"
          name: "Ad Banner"
          split: "vendor parity fixture"
        metrics:
          - type: "vendor-parity"
            value: "not-run"
            name: "Vendor parity"
---

<!-- --8<-- [start:card] -->

# Model Card for LayoutDETR

[![arXiv](https://img.shields.io/static/v1?label=arXiv&message=2212.09877&color=b31b1b&style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2212.09877)
![venue](https://img.shields.io/static/v1?label=venue&message=ECCV+2024&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=Apache-2.0&color=green&style=flat-square&logo=apache&logoColor=white)
![base](https://img.shields.io/static/v1?label=base&message=transformers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
![dataset](https://img.shields.io/static/v1?label=dataset&message=Ad+Banner&color=informational&style=flat-square)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=tolerance-verified&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=not-published&color=orange&style=flat-square&logo=huggingface&logoColor=white)

LayoutDETR (ECCV 2024) places the text of an ad banner on a background image. You give it the image, the text strings, and a label for each string, such as header or button. It returns one box per string.

This package does not read your text correctly yet. It uses the image, the labels, and the length of each string, but it does not encode the words as the original model expects. [Limitations](#bias-risks-and-limitations) has the details.

## Model Details

### Model Description

LayoutDETR joins an image encoder, a BERT text encoder, and a transformer that predicts the boxes in one pass. This package loads the generator with [`🤗transformers`](https://huggingface.co/docs/transformers/index).

The eight labels are header, pre-header, post-header, body text, disclaimer / footnote, button, callout, and logo. One banner can have up to nine elements.

The result has the repository's [common output fields](https://github.com/creative-graphic-design/design-generators/blob/main/docs/conventions.md#public-outputs): normalized center `xywh` boxes, labels, a mask, and `id2label`. There are always nine rows, and `mask` marks the ones that hold your elements.

- **Developed by:** Ning Yu, Chia-Chih Chen, Zeyuan Chen, Rui Meng, Gang Wu, Paul Josel, Juan Carlos Niebles, Caiming Xiong, and Ran Xu.
- **Shared by:** creative-graphic-design.
- **Model type:** content-aware; task: single-task; conditioning: none.
- **Language(s) (NLP):** English ad text.
- **License:** Apache-2.0 for the original code.

### Model Sources

- **Repository:** [LayoutDETR repository](https://github.com/salesforce/LayoutDETR)
- **Paper:** [LayoutDETR: Detection Transformer Is a Good Multimodal Layout Designer](https://arxiv.org/abs/2212.09877)

## Supported Checkpoints

The converted weights are not on the Hub yet, so you convert the authors' file yourself.

| Checkpoint | Hub ID                                          | Status        |
| ---------- | ----------------------------------------------- | ------------- |
| Ad Banner  | `creative-graphic-design/layout-detr-ad-banner` | not-published |

## Uses

### Direct Use

Use the pipeline to try the released model on your own backgrounds and labels. Every call needs an image, `texts`, and `labels`. The random `seed` changes the layout.

To get the layouts of the original model, use the original repository.

### Downstream Use

The boxes can feed a banner renderer or a layout evaluation script. To repeat a result, set `return_intermediates=True` and pass the returned `latents` back in.

### Out-of-Scope Use

LayoutDETR cannot work without a background image, and it cannot keep boxes that you have already placed. It returns boxes and does not draw the text.

## Bias, Risks, and Limitations

- The original model turns text into BERT tokens. This package replaces each word with an unrelated token number computed from its spelling. The released weights cannot read these numbers, so results differ from the original.
- The comparison under [Parity Results](#parity-results) does not show this problem, because it feeds real BERT tokens straight to the model.
- The model learned from retail ad banners. Other styles, languages, and long texts have not been checked.

### Recommendations

Look at each layout before you use it. Do not use this pipeline to judge the quality of LayoutDETR.

## How to Get Started with the Model

Install the package and its two shared libraries:

```bash
pip install \
  "laygen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen" \
  "posgen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/posgen" \
  "layout-detr @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/layout-detr"
```

To get the weights, work from a clone and follow [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-detr/REPRODUCING.md) up to the conversion step. It writes the model to `.cache/layout-detr/converted/layout-detr-ad-banner-strict`.

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --package layout-detr
uv run --package layout-detr python
```

Then load the model and place two texts on a background:

```python
from PIL import Image

from layout_detr import LayoutDetrPipeline

path = ".cache/layout-detr/converted/layout-detr-ad-banner-strict"
# After Hub publication: from_pretrained("creative-graphic-design/layout-detr-ad-banner")
pipe = LayoutDetrPipeline.from_pretrained(path, local_files_only=True)
output = pipe(
    Image.open("background.jpg").convert("RGB"),
    texts=["EVERYTHING 10% OFF", "SHOP NOW"],
    labels=["header", "button"],
    seed=0,
)
print(output.bbox[output.mask])
```

It prints two boxes, one per text.

## Training Details

### Training Data

The authors trained the model on their Ad Banner dataset of 7,672 banners. The [original README](https://github.com/salesforce/LayoutDETR#data-preprocessing) links to the download. This organization does not host a copy.

### Training Procedure

This package has no training code. To train the model, use the original repository.

## Evaluation

### Parity Results

Given the same prepared input, the converted generator returns the same boxes as the original, up to small rounding differences. This was checked on one example banner. The package's own text preparation was not part of the check.

| Check             |        Cases | Criterion                          | Result                                              |
| ----------------- | -----------: | ---------------------------------- | --------------------------------------------------- |
| Weight conversion | 1 checkpoint | every weight is loaded             | 852 loaded keys, none missing or left over          |
| Boxes             |     1 banner | `atol=1e-6`, `rtol=1e-6`, TF32 off | passed; largest difference `max_abs=1.49e-7` on GPU |
| Boxes on a CPU    |     1 banner | measured by hand, not in the test  | largest difference `max_abs=1.19e-7`                |

TF32 is a faster and less precise matrix multiplication mode on NVIDIA GPUs.

## Reproducibility

[REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-detr/REPRODUCING.md) has the commands to download and convert the released weights and to repeat this comparison on one GPU.

## License

The package code is Apache-2.0, like the original LayoutDETR code. The original README credits these projects, so keep their notices if you share converted weights:

- [StyleGAN3](https://github.com/NVlabs/stylegan3)
- [DETR](https://github.com/facebookresearch/detr) and [Up-DETR](https://github.com/dddzg/up-detr)
- [BLIP/BERT](https://github.com/salesforce/BLIP)
- [LayoutGAN++](https://github.com/ktrk115/const_layout)
- [Pitt Image Ads](https://people.cs.pitt.edu/~kovashka/ads/)
- [LaMa](https://github.com/advimman/lama)

## Citation

```bibtex
@inproceedings{yu2024layoutdetr,
  title={LayoutDETR: Detection Transformer Is a Good Multimodal Layout Designer},
  author={Yu, Ning and Chen, Chia-Chih and Chen, Zeyuan and Meng, Rui and Wu, Gang and Josel, Paul and Niebles, Juan Carlos and Xiong, Caiming and Xu, Ran},
  booktitle={European Conference on Computer Vision (ECCV)},
  year={2024}
}
```

<!-- --8<-- [end:card] -->
