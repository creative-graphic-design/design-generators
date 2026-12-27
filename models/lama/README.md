---
language:
  - en
license: "other"
license_name: "lama-checkpoint-terms-not-stated"
license_link: "https://github.com/advimman/lama/issues/368"
library_name: "transformers"
pipeline_tag: "image-to-image"
tags:
  - "lama"
  - "image-inpainting"
datasets: []
base_model: "smartywu/big-lama"
model-index:
  - name: "creative-graphic-design/lama"
    results:
      - task:
          type: "image-to-image"
          name: "Image-to-image"
        dataset:
          type: "other"
          name: "LaMa reference fixtures"
          split: "three fixed input and mask cases on CPU"
        metrics:
          - type: "vendor-parity"
            value: "see Parity Results"
            name: "Bitwise inference agreement"
---

<!-- --8<-- [start:card] -->

# Model Card for LaMa

[![arXiv](https://img.shields.io/static/v1?label=arXiv&message=2109.07161&color=b31b1b&style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2109.07161)
![venue](https://img.shields.io/static/v1?label=venue&message=WACV+2022&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=review-needed&color=yellow&style=flat-square)
![base](https://img.shields.io/static/v1?label=base&message=transformers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
![task](https://img.shields.io/static/v1?label=task&message=image-to-image&color=purple&style=flat-square)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=bit-exact&color=success&style=flat-square)
[![hub](https://img.shields.io/static/v1?label=hub&message=published-weights&color=brightgreen&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/creative-graphic-design/lama)

LaMa (Large Mask Inpainting, WACV 2022) removes parts of an image and fills the holes. You give it an image and a mask of what to remove, and it paints in a matching background. It is built for large holes and high-resolution images. This version loads with [`🤗transformers`](https://huggingface.co/docs/transformers/index).

## Model Details

### Model Description

LaMa uses Fourier convolutions, layers that look at the whole image at once. This helps it continue repeating patterns, such as bricks or fences, across a large hole. Only the masked pixels change; all other pixels stay as they were. The result has the same size as the input image.

- **Developed by:** Roman Suvorov and co-authors.
- **Shared by:** creative-graphic-design.
- **Model type:** image generation; task: image-to-image; conditioning: layers.
- **Language(s) (NLP):** not applicable.
- **License:** The authors' code is Apache-2.0. They do not state a license for the checkpoint; the question is [open in their repository](https://github.com/advimman/lama/issues/368).

### Model Sources

- **Repository:** [advimman/lama](https://github.com/advimman/lama)
- **Paper:** [LaMa: Resolution-robust Large Mask Inpainting with Fourier Convolutions](https://arxiv.org/abs/2109.07161)
- **Released weights:** [`smartywu/big-lama`](https://huggingface.co/smartywu/big-lama), a copy of the authors' `big-lama` weights

## Supported Checkpoints

| Checkpoint | Hub ID                                                                                | Status            |
| ---------- | ------------------------------------------------------------------------------------- | ----------------- |
| big-lama   | [`creative-graphic-design/lama`](https://huggingface.co/creative-graphic-design/lama) | published-weights |

## Uses

### Direct Use

Remove unwanted objects, text, or marks from an image. You provide the mask; LaMa does not find the object for you.

### Downstream Use

Use LaMa to clear text and graphics from a poster or photo and get a clean background for a new layout.

### Out-of-Scope Use

LaMa takes no text prompt, so you cannot tell it what to draw in the hole. It also does not extend an image beyond its borders.

## Bias, Risks, and Limitations

- LaMa fills the hole with background. It is not meant to draw a new, specific object there.
- The checkpoint was trained on photos of places (Places365-Challenge), so results on other kinds of images, such as illustrations, may be worse.
- The dataset's terms allow only non-commercial research and education, and the authors do not say whether you may redistribute the checkpoint or use it commercially.

### Recommendations

Make the mask cover the whole object, including its edges. Every mask pixel that is not pure black is filled, so save masks as PNG: JPEG compression can turn black areas slightly gray. Check the license questions above before commercial use.

## How to Get Started with the Model

Install the package:

```bash
pip install "lama @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/lama"
```

Load the checkpoint from the Hub and fill the white area of a mask. The mask must have the same size as the image.

```python
from PIL import Image

from lama import LamaPipeline

pipe = LamaPipeline.from_pretrained("creative-graphic-design/lama").to("cuda")
result = pipe(
    Image.open("input.png").convert("RGB"),
    Image.open("mask.png").convert("L"),
)
print(result.images.shape)
```

```text
torch.Size([3, 512, 512])
```

This is the output for a 512×512 image. `result.images` is an RGB tensor with the size of the input image.

To convert the released weights yourself, follow [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/lama/REPRODUCING.md).

## Training Details

### Training Data

`big-lama` was trained on Places365-Challenge.

### Training Procedure

This package has no training code. It runs the weights released by the authors.

## Evaluation

### Parity Results

The converted model gives exactly the same images as the authors' code, bit for bit. The test ran on a CPU with two of the authors' test images and one synthetic image with odd dimensions, which checks that padding is added and removed correctly.

| What was compared                | Cases | Result      |
| -------------------------------- | ----: | ----------- |
| Prepared image and mask          |     3 | Exact match |
| Final image with the hole filled |     3 | Exact match |

The test shows that the conversion is correct. It does not measure how good the filled areas look.

## Reproducibility

[REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/lama/REPRODUCING.md) has the commands to convert the checkpoint and repeat the comparison.

## Citation

```bibtex
@inproceedings{suvorov2022lama,
  title = {Resolution-robust Large Mask Inpainting with Fourier Convolutions},
  author = {Suvorov, Roman and Logacheva, Elizaveta and Mashikhin, Anton and Remizova, Anastasia and Ashukha, Arsenii and Silvestrov, Aleksei and Kong, Naejin and Goka, Harshith and Park, Kiwoong and Lempitsky, Victor},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision},
  year = {2022}
}
```

## Model Card Contact

Open an issue or pull request in the creative-graphic-design design-generators repository.

<!-- --8<-- [end:card] -->
