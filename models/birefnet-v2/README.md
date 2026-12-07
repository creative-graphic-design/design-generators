---
language:
  - en
license: other
license_name: MIT code license; weights additionally subject to the DINOv3 License
license_link: https://github.com/facebookresearch/dinov3/blob/main/LICENSE
library_name: transformers
pipeline_tag: image-segmentation
tags:
  - birefnet-v2
  - image-segmentation
  - DIS5K
model-index:
  - name: BiRefNet-V2 DIS5K DINOv3-L
    results:
      - task:
          type: image-segmentation
          name: Dichotomous image segmentation
        dataset:
          type: fixed-inputs
          name: Fixed 1024x1024 RGB images
          split: parity-not-verified
        metrics:
          - type: vendor-parity
            value: not-verified
            name: Vendor parity
---

<!-- --8<-- [start:card] -->

# Model Card for BiRefNet-V2 DIS5K

[![arXiv](https://img.shields.io/static/v1?label=arXiv&message=2611.11272&color=b31b1b&style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.11272)
![license](https://img.shields.io/static/v1?label=license&message=review-needed&color=yellow&style=flat-square)
![base](https://img.shields.io/static/v1?label=base&message=transformers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
![dataset](https://img.shields.io/static/v1?label=dataset&message=DIS5K&color=informational&style=flat-square)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=not-verified&color=lightgrey&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=not-published&color=orange&style=flat-square&logo=huggingface&logoColor=white)

BiRefNet-V2 is a dichotomous image-segmentation model that combines DINOv3 semantic features with local image details to predict foreground masks. This package provides a Transformers model and image processor for the DINOv3-L DIS5K checkpoint.

## Model Details

### Model Description

The model accepts RGB images, resizes them to 1024×1024 by default, and returns a full-resolution mask logit map. The processor applies ImageNet channel normalization and converts logits to probability masks.

- **Developed by:** Zheng Peng and contributors.
- **Shared by:** creative-graphic-design.
- **Model type:** content-aware; task: saliency; conditioning: saliency.
- **Language(s) (NLP):** not applicable.
- **License:** The [upstream code](https://github.com/ZhengPeng7/BiRefNet-V2/blob/48156c6d3e6966f61755604aa681a423e2e68d49/LICENSE) is MIT-licensed. The weights contain DINOv3-derived weights; DINOv3 License section 1(b)(i) permits redistribution only under that agreement with a copy of the license. See the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE).

### Model Sources

- **Repository:** [ZhengPeng7/BiRefNet-V2](https://github.com/ZhengPeng7/BiRefNet-V2/tree/48156c6d3e6966f61755604aa681a423e2e68d49)
- **Paper:** [BiRefNet-V2](https://arxiv.org/abs/2611.11272)
- **Released weights:** [BiRefNet-V2-DIS5K](https://huggingface.co/ZhengPeng7/BiRefNet-V2-DIS5K)

## Supported Checkpoints

| Checkpoint     | Hub ID                                    | Status        |
| -------------- | ----------------------------------------- | ------------- |
| DINOv3-L DIS5K | `creative-graphic-design/birefnet-v2-dis` | not-published |

## Uses

### Direct Use

Use the model to estimate a foreground mask for dichotomous image segmentation and image cutout workflows.

### Downstream Use

Review the predicted mask before compositing or editing an image.

### Out-of-Scope Use

The output is not a ground-truth annotation or a guarantee of performance on domains outside the DIS5K task.

## Bias, Risks, and Limitations

This package currently covers one DINOv3-L checkpoint. Vendor parity has not yet been run. Training datasets have separate terms; this package makes no claim about their licensing. The code and weights have distinct license obligations as stated above.

### Recommendations

Inspect masks on representative images before using them in a production workflow.

## How to Get Started with the Model

Convert the released checkpoint locally by following [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/birefnet-v2/REPRODUCING.md). Then load the converted directory:

```python
from PIL import Image
from birefnet_v2 import BiRefNetV2ImageProcessor, BiRefNetV2Model

path = ".cache/birefnet-v2/converted/DIS5K"
processor = BiRefNetV2ImageProcessor.from_pretrained(path)
model = BiRefNetV2Model.from_pretrained(path).to("cuda").eval()
inputs = processor(Image.open("input.png"), return_tensors="pt")
inputs = {key: value.to("cuda") for key, value in inputs.items()}
mask = processor.post_process_masks(model(**inputs).logits, [(1024, 1024)])[0]
print(mask.shape)
```

```text
(1, 1024, 1024)
```

## Evaluation

### Parity Results

Vendor parity has not been run. The documented comparison uses three fixed RGB inputs, maximum absolute probability-mask error at most `1e-4`, and thresholded pixel agreement of at least `99.99%`.

## Reproducibility

Reproduce checkpoint conversion and vendor comparison with the ordered commands in [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/birefnet-v2/REPRODUCING.md).

<!-- --8<-- [end:card] -->
