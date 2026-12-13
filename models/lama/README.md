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

This package implements LaMa (Large Mask Inpainting) to fill masked regions of RGB images using fast Fourier convolutions while preserving unmasked pixels across large or high-resolution holes.

## Model Details

### Model Description

LaMa uses fast Fourier convolutions with an image-wide receptive field to reconstruct missing structures and repeating textures across large masks. It exposes [`🤗transformers`](https://huggingface.co/docs/transformers/index) model and image-processor interfaces (`LamaPipeline`) that preserve unmasked pixels and automatically handle input padding and cropping.

- **Shared by:** creative-graphic-design.
- **Model type:** image generation; task: image-to-image; conditioning: layers.
- **Language(s) (NLP):** not applicable.
- **License:** The source repository code is Apache-2.0. The upstream repository does not state a separate checkpoint license; see the [open upstream license question](https://github.com/advimman/lama/issues/368).

### Model Sources

- **Repository:** [LaMa source repository at the pinned revision](https://github.com/advimman/lama/tree/786f5936b27fb3dacd2b1ad799e4de968ea697e7).
- **Paper:** [LaMa: Resolution-robust Large Mask Inpainting with Fourier Convolutions](https://arxiv.org/abs/2109.07161).
- **Released weights:** [`smartywu/big-lama`](https://huggingface.co/smartywu/big-lama), a mirror of the upstream `big-lama` weights.

## Supported Checkpoints

| Checkpoint | Hub ID                                                                                | Status                                                |
| ---------- | ------------------------------------------------------------------------------------- | ----------------------------------------------------- |
| big-lama   | [`creative-graphic-design/lama`](https://huggingface.co/creative-graphic-design/lama) | scheduled for publication after the package is merged |

## Uses

### Direct Use

Use LaMa to remove unwanted objects, text, or artifacts from RGB images by supplying a grayscale mask over the regions to fill.

### Downstream Use

Image-editing applications can call the pipeline with an RGB image and a mask.

### Out-of-Scope Use

Do not use LaMa for prompt-guided image editing, semantic outpainting beyond the masked canvas, or commercial redistribution without verifying the upstream checkpoint and input-image license terms.

## Bias, Risks, and Limitations

The checkpoint was trained on Places365-Challenge images. The dataset terms limit dataset use to non-commercial research and education. The upstream repository does not state separate redistribution or use terms for the checkpoint.

### Recommendations

Inspect results and confirm the checkpoint and input-image terms fit the intended use.

## How to Get Started with the Model

Install the package from the repository source. [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/lama/REPRODUCING.md) explains how to convert a local checkpoint.

```bash
pip install "lama @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/lama"
```

To convert a local checkpoint, clone the repository and install the reference dependencies:

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --package lama --extra vendor
```

Load the converted checkpoint from `.cache/lama/converted/big-lama`:

```python
from PIL import Image

from lama import LamaPipeline

pipe = LamaPipeline.from_pretrained(".cache/lama/converted/big-lama").to("cuda")
result = pipe(
    Image.open("input.png").convert("RGB"),
    Image.open("mask.png").convert("L"),
)
print(result.images.shape)
# After Hub publication: from_pretrained("creative-graphic-design/lama")
```

```text
torch.Size([3, height, width])
```

## Training Details

### Training Data

Places365-Challenge is identified as the `big-lama` training source. Its terms limit use to non-commercial research and education; this repository does not host the dataset.

### Training Procedure

This package converts released weights and does not reproduce training.

## Evaluation

### Testing Data, Factors & Metrics

#### Testing Data

The agreement suite uses two fixed upstream image/mask pairs and one deterministic odd-sized synthetic case.

#### Factors

Cases cover preprocessing, inference, compositing, padding, and crop-back behavior.

#### Metrics

The criterion is bitwise equality for preprocessed tensors and completed images on the same device, dtype, checkpoint, config, and inputs.

### Parity Results

| Check                       |              Cases | Criterion        | Result        |
| --------------------------- | -----------------: | ---------------- | ------------- |
| Preprocessing and inference | 3 reference inputs | bitwise equality | Bitwise match |

The package matches preprocessing tensors and completed images bit for bit for two upstream image/mask pairs and one deterministic odd-sized input on CPU.

## Reproducibility

Follow [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/lama/REPRODUCING.md) to generate references, compare outputs, and test local loading.

## Environmental Impact

Conversion and parity were run on CPU without an accelerator.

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
