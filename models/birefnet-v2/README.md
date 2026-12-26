---
language:
  - en
license: "other"
license_name: "dinov3-license"
license_link: "https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md"
library_name: "transformers"
pipeline_tag: "other"
tags:
  - "birefnet-v2"
  - "image-segmentation"
  - "dis5k"
datasets:
  - "DIS5K"
model-index:
  - name: "BiRefNet-V2 DIS5K DINOv3-L"
    results:
      - task:
          type: "other"
          name: "Foreground-mask segmentation"
        dataset:
          type: "fixed-inputs"
          name: "Three fixed 1024x1024 RGB images"
          split: "CPU High-RAM parity fixture"
        metrics:
          - type: "vendor-parity"
            value: "tolerance-verified"
            name: "Vendor parity"
---

<!-- --8<-- [start:card] -->

# Model Card for BiRefNet-V2

[![arXiv](https://img.shields.io/static/v1?label=arXiv&message=2611.11272&color=b31b1b&style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.11272)
![venue](https://img.shields.io/static/v1?label=venue&message=arXiv+2026&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=dinov3-license&color=orange&style=flat-square)
![base](https://img.shields.io/static/v1?label=base&message=transformers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
![dataset](https://img.shields.io/static/v1?label=dataset&message=DIS5K&color=informational&style=flat-square)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=tolerance-verified&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=published-weights&color=brightgreen&style=flat-square&logo=huggingface&logoColor=white)

BiRefNet-V2 (arXiv 2026) takes an RGB image and predicts a high-resolution mask that separates the foreground from the background, including thin and intricate shapes. Nine converted checkpoints are on the Hugging Face Hub and load with [`🤗transformers`](https://huggingface.co/docs/transformers/index).

## Model Details

### Model Description

BiRefNet-V2 uses a DINOv3 backbone to find the foreground and local image details to refine its edges. Checkpoints with five backbone sizes are available, from DINOv3-S+ to DINOv3-7B. The image processor resizes each image to 1024×1024. The output is one foreground probability per pixel, resized to the size you ask for.

- **Developed by:** Zheng Peng and contributors.
- **Shared by:** creative-graphic-design.
- **Model type:** content-aware; task: saliency; conditioning: saliency.
- **Language(s) (NLP):** not applicable.
- **License:** The [authors' code](https://github.com/ZhengPeng7/BiRefNet-V2/blob/48156c6d3e6966f61755604aa681a423e2e68d49/LICENSE) is under the MIT license. The weights are derived from DINOv3 and fall under the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). If you redistribute them, section 1(b)(i) requires you to use the same terms and include a copy of the license.

### Model Sources

- **Repository:** [ZhengPeng7/BiRefNet-V2](https://github.com/ZhengPeng7/BiRefNet-V2/tree/48156c6d3e6966f61755604aa681a423e2e68d49)
- **Paper:** [BiRefNet-V2](https://arxiv.org/abs/2611.11272)
- **Released weights:** [BiRefNet-V2-DIS5K](https://huggingface.co/ZhengPeng7/BiRefNet-V2-DIS5K)

## Supported Checkpoints

All nine checkpoints are in the Hub repository [`creative-graphic-design/birefnet-v2-dis`](https://huggingface.co/creative-graphic-design/birefnet-v2-dis). Use `dis5k_l` unless you have a reason to choose another one: it is the authors' default for cutting out objects with fine detail (DIS). The COD checkpoint is for camouflaged objects, and the HRSOD checkpoints are for the most noticeable object in a high-resolution photo. The [authors' model list](https://github.com/ZhengPeng7/BiRefNet-V2/blob/48156c6d3e6966f61755604aa681a423e2e68d49/README.md#L170-L206) reports the accuracy of each one.

| Checkpoint folder          | Trained on                  | Backbone  | Status            |
| -------------------------- | --------------------------- | --------- | ----------------- |
| `checkpoints/dis5k_l`      | DIS5K                       | DINOv3-L  | published-weights |
| `checkpoints/dis5k_s_plus` | DIS5K                       | DINOv3-S+ | published-weights |
| `checkpoints/dis5k_b`      | DIS5K                       | DINOv3-B  | published-weights |
| `checkpoints/dis5k_h_plus` | DIS5K                       | DINOv3-H+ | published-weights |
| `checkpoints/dis5k_7b`     | DIS5K                       | DINOv3-7B | published-weights |
| `checkpoints/cod_l`        | COD10K-TR, CAMO-TR          | DINOv3-L  | published-weights |
| `checkpoints/hrsod_duts_l` | DUTS-TR                     | DINOv3-L  | published-weights |
| `checkpoints/hrsod_hu_l`   | HRSOD-TR, UHRSD-TR          | DINOv3-L  | published-weights |
| `checkpoints/hrsod_dhu_l`  | DUTS-TR, HRSOD-TR, UHRSD-TR | DINOv3-L  | published-weights |

## Uses

### Direct Use

Give the model an RGB image to get a foreground mask for background removal or cutout.

### Downstream Use

Use the mask as an alpha channel when placing the foreground in a new design.

### Out-of-Scope Use

The model only separates foreground from background. It does not name objects or tell several foreground objects apart.

## Bias, Risks, and Limitations

- `dis5k_7b` is a 27 GB download in 32-bit precision. Choose a smaller checkpoint if your GPU cannot hold it.
- Each checkpoint was trained for one task, so results can drop on images unlike its training data.
- The training datasets have their own terms, which this project has not reviewed.

### Recommendations

Try the model on images like yours, and look closely at fine edges before publishing a cutout.

## How to Get Started with the Model

Install the package together with the two packages it depends on:

```bash
pip install \
  "laygen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen" \
  "birefnet @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/birefnet" \
  "birefnet-v2 @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/birefnet-v2"
```

Load a checkpoint from the Hub and predict a mask. Change `checkpoints/dis5k_l` to use another checkpoint.

```python
from PIL import Image
from birefnet_v2 import BiRefNetV2ImageProcessor, BiRefNetV2Model

repo_id = "creative-graphic-design/birefnet-v2-dis"
checkpoint = "checkpoints/dis5k_l"
processor = BiRefNetV2ImageProcessor.from_pretrained(
    repo_id, subfolder=checkpoint
)
model = (
    BiRefNetV2Model.from_pretrained(repo_id, subfolder=checkpoint)
    .to("cuda")
    .eval()
)
inputs = processor(Image.open("input.png"), return_tensors="pt")
inputs = {key: value.to("cuda") for key, value in inputs.items()}
mask = processor.post_process_masks(model(**inputs).logits, [(1024, 1024)])[0]
print(mask.shape)
```

```text
torch.Size([1, 1024, 1024])
```

The size passed to `post_process_masks` is the (height, width) of the returned mask. Pass the size of your image to get a mask that fits it.

## Training Details

### Training Data

The authors trained the checkpoints on the datasets listed under [Supported Checkpoints](#supported-checkpoints).

### Training Procedure

This package has no training code. It runs the weights released by the authors.

## Evaluation

### Parity Results

All nine converted checkpoints gave nearly the same masks as the authors' code on three synthetic 1024×1024 images, run on a CPU in 32-bit precision. A mask counts as matching when no probability differs by more than 0.0001 (`atol=1e-4`) and at least 99.99% of pixels fall on the same side of a 0.5 threshold.

| What was compared  | Matching cases | Largest difference | Lowest pixel agreement |
| ------------------ | -------------: | -----------------: | ---------------------: |
| Preprocessed image |       27 of 27 |          0 (exact) |                   100% |
| Predicted mask     |       27 of 27 |           `2.5e-5` |                   100% |

These runs used one CPU thread. With several threads, one `dis5k_l` run reached a difference of `1.009e-4` on one image, just over the limit, with 100% pixel agreement. The authors' code normally runs in bf16 precision on a GPU, and that mode was not compared.

## Reproducibility

[REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/birefnet-v2/REPRODUCING.md) has the commands to convert a checkpoint and repeat the comparison, with the results for each checkpoint.

## Citation

```bibtex
@misc{birefnetv2,
  title = {BiRefNet-V2: Rethinking Bilateral Reference for High-Resolution Dichotomous Image Segmentation},
  author = {Zheng, Peng and Fan, Deng-Ping and Wang, Binglu and Sebe, Nicu},
  year = {2026},
  eprint = {2611.11272},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = "https://arxiv.org/abs/2611.11272",
}
```

<!-- --8<-- [end:card] -->
