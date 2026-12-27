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

BiRefNet (CAAI AIR 2024) takes an RGB image and predicts a mask that separates the foreground from the background. It is used for image cutout, high-resolution foreground segmentation, and salient object detection. The 16 checkpoints released by the authors are available here as [`🤗transformers`](https://huggingface.co/docs/transformers/index) models.

## Model Details

### Model Description

BiRefNet first locates the foreground object, then refines the mask boundary by referring back to details of the input image. The output is one foreground probability per pixel, which the image processor resizes to the size you ask for.

- **Developed by:** Zheng Peng and contributors.
- **Shared by:** creative-graphic-design.
- **Model type:** content-aware; task: saliency; conditioning: saliency.
- **Language(s) (NLP):** not applicable.
- **License:** The authors' Hugging Face pages list MIT for 15 of the 16 checkpoints. The page for `BiRefNet-DIS5K-TR_TEs` states no license. The training datasets have their own terms.

### Model Sources

- **Repository:** [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet)
- **Paper:** [Bilateral Reference for High-Resolution Dichotomous Image Segmentation](https://arxiv.org/abs/2401.03407)

## Supported Checkpoints

All 16 converted checkpoints are in the Hub repository [`creative-graphic-design/birefnet-dis`](https://huggingface.co/creative-graphic-design/birefnet-dis). Each one has its own folder, `checkpoints/<checkpoint-name>/`. The image processor resizes images to the input size shown below.

| Checkpoint name            | Backbone | Input size (height × width) |
| -------------------------- | -------- | --------------------------- |
| `BiRefNet`                 | Swin-L   | 1024×1024                   |
| `BiRefNet_HR`              | Swin-L   | 2048×2048                   |
| `BiRefNet-portrait`        | Swin-L   | 1024×1024                   |
| `BiRefNet-matting`         | Swin-L   | 1024×1024                   |
| `BiRefNet_HR-matting`      | Swin-L   | 2048×2048                   |
| `BiRefNet_dynamic`         | Swin-L   | 1024×1024                   |
| `BiRefNet_dynamic-matting` | Swin-L   | 1024×1024                   |
| `BiRefNet_lite`            | Swin-T   | 1024×1024                   |
| `BiRefNet_lite-2K`         | Swin-T   | 1440×2560                   |
| `BiRefNet_lite-matting`    | Swin-T   | 1024×1024                   |
| `BiRefNet-HRSOD`           | Swin-L   | 1024×1024                   |
| `BiRefNet-DIS5K`           | Swin-L   | 1024×1024                   |
| `BiRefNet-COD`             | Swin-L   | 1024×1024                   |
| `BiRefNet-legacy`          | Swin-L   | 1024×1024                   |
| `BiRefNet-DIS5K-TR_TEs`    | Swin-L   | 1024×1024                   |
| `BiRefNet_512x512`         | Swin-L   | 512×512                     |

Each checkpoint was converted from the authors' repository of the same name under [`ZhengPeng7`](https://huggingface.co/ZhengPeng7).

## Uses

### Direct Use

Give the model an RGB image to get a foreground mask for background removal or cutout.

### Downstream Use

Use the mask as an alpha channel when placing the foreground in a new design.

### Out-of-Scope Use

The model only separates foreground from background. It does not name objects or tell several foreground objects apart. It is not meant for medical images or identity checks.

## Bias, Risks, and Limitations

- Each checkpoint was trained on a different mix of datasets, so results depend on the checkpoint you choose.
- The training datasets have their own terms, which this project has not reviewed. The author of BiRefNet recommends checking them, including the terms of PPM-100, which was used to train `BiRefNet-matting`.

### Recommendations

Try more than one checkpoint on your own images, and look closely at hair, thin structures, and other fine edges before publishing a cutout.

## How to Get Started with the Model

Install the package and the shared library it uses:

```bash
pip install "laygen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen" "birefnet @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/birefnet"
```

Load a checkpoint from the Hub and predict a mask. Change `checkpoints/BiRefNet` to use another checkpoint.

```python
from PIL import Image
from birefnet import BiRefNetImageProcessor, BiRefNetModel

repo_id = "creative-graphic-design/birefnet-dis"
checkpoint = "checkpoints/BiRefNet"
processor = BiRefNetImageProcessor.from_pretrained(repo_id, subfolder=checkpoint)
model = (
    BiRefNetModel.from_pretrained(repo_id, subfolder=checkpoint).to("cuda").eval()
)
inputs = processor(images=Image.open("input.png"), return_tensors="pt")
inputs = {name: value.to("cuda") for name, value in inputs.items()}
logits = model(**inputs).logits
mask = processor.post_process_masks(logits, [(1024, 1024)])[0]
print(mask.shape)
```

```text
torch.Size([1, 1024, 1024])
```

The size passed to `post_process_masks` is the (height, width) of the returned mask. Pass the size of your image to get a mask that fits it.

To convert the checkpoints yourself, follow [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/birefnet/REPRODUCING.md).

## Training Details

### Training Data

The authors trained the checkpoints on released datasets. The mix of datasets depends on the task.

### Training Procedure

This package has no training code. It runs the weights released by the authors.

## Evaluation

### Parity Results

All 16 converted checkpoints gave nearly the same masks as the authors' code on three synthetic 1024×1024 images, run on a CPU. A mask counts as matching when no probability differs by more than `1e-4` and at least 99.99% of pixels fall on the same side of a 0.5 threshold.

| What was compared                                   | Matching cases | Largest difference | Lowest pixel agreement |
| --------------------------------------------------- | -------------: | -----------------: | ---------------------: |
| Preprocessed image                                  |       48 of 48 |          0 (exact) |                   100% |
| Mask, both models given the same preprocessed image |       48 of 48 |           `5.3e-5` |              99.99997% |
| Mask from the full process, at the original size    |       48 of 48 |           `4.5e-5` |               99.9999% |

Values are rounded. These results have not been checked by a second, independent run, so the badge above still says that vendor parity is not verified. The authors' script can also run in bf16 precision on a GPU, and that mode was not compared.

## Reproducibility

[REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/birefnet/REPRODUCING.md) has the commands to convert all checkpoints and repeat the comparison with the authors' code.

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
