---
language:
  - en
license: "mit"
library_name: "transformers"
pipeline_tag: "other"
tags:
  - "mvanet"
  - "image-segmentation"
  - "dis5k"
datasets:
  - DIS5K
model-index:
  - name: "creative-graphic-design/mvanet-dis5k"
    results:
      - task:
          type: other
          name: Saliency detection
        dataset:
          type: DIS5K
          name: "MVANet fixed-image fixture"
          split: test
        metrics:
          - type: vendor-parity
            value: tolerance-verified
            name: "Mask parity (maximum error and binary agreement)"
---

<!-- --8<-- [start:card] -->

# Model Card for MVANet

[![arXiv](https://img.shields.io/static/v1?label=arXiv&message=2404.07445&color=b31b1b&style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2404.07445)
![venue](https://img.shields.io/static/v1?label=venue&message=CVPR+2024&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=MIT&color=green&style=flat-square&logo=opensourceinitiative&logoColor=white)
![base](https://img.shields.io/static/v1?label=base&message=transformers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
![dataset](https://img.shields.io/static/v1?label=dataset&message=DIS5K&color=informational&style=flat-square)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=tolerance-verified&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=published-weights&color=brightgreen&style=flat-square&logo=huggingface&logoColor=white)

MVANet (Multi-View Aggregation Network, CVPR 2024) takes an RGB image and predicts a high-resolution mask that separates the foreground from the background. It loads as a [`🤗transformers`](https://huggingface.co/docs/transformers/index) model and pipeline.

## Model Details

### Model Description

MVANet looks at the whole image and at close-up crops of it in one network, so it can find the object and still draw fine edges.

The pipeline resizes the image to 1024 × 1024 and runs the model six times: at three scales, each with and without a horizontal flip. It averages the six results and returns one foreground probability per pixel at the size of your image.

- **Developed by:** Qian Yu, Xiaoqi Zhao, Youwei Pang, Lihe Zhang, and Huchuan Lu.
- **Shared by:** creative-graphic-design.
- **Model type:** content-aware; task: saliency; conditioning: saliency.
- **Language(s) (NLP):** not applicable.
- **License:** The authors' code is under the MIT license. They do not state a license for the released weights, `Model_80.pth`.

### Model Sources

- **Repository:** [MVANet](https://github.com/qianyu-dlut/MVANet)
- **Paper:** [Multi-view Aggregation Network for Dichotomous Image Segmentation](https://arxiv.org/abs/2404.07445)
- **Released weights:** [`Model_80.pth`](https://drive.google.com/file/d/1_gabQXOF03MfXnf3EWDK1d_8wKiOemOv/view?usp=sharing)

## Supported Checkpoints

| Checkpoint           | Hub ID                                 | Status            |
| -------------------- | -------------------------------------- | ----------------- |
| DIS5K `Model_80.pth` | `creative-graphic-design/mvanet-dis5k` | published-weights |

## Uses

### Direct Use

Give the model an RGB image to get a foreground mask for background removal or cutout.

### Downstream Use

Use the mask as an alpha channel when placing the foreground in a new design.

### Out-of-Scope Use

The model only separates foreground from background. It does not name objects or tell several foreground objects apart.

## Bias, Risks, and Limitations

- The model was trained on one dataset, DIS5K. How well it works on other kinds of images has not been measured here.
- The pipeline runs the model six times per image, so it is slower than a single pass.

### Recommendations

Try the model on images like yours, and look closely at fine edges before publishing a cutout.

## How to Get Started with the Model

Install the package and the shared library it uses:

```bash
pip install "laygen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen" "mvanet @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/mvanet"
```

Load the checkpoint from the Hub and predict a mask:

```python
from PIL import Image
from mvanet import MVANetImageProcessor, MVANetModel, MVANetPipeline

model = (
    MVANetModel.from_pretrained(
        "creative-graphic-design/mvanet-dis5k", subfolder="checkpoints/DIS5K"
    )
    .to("cuda")
    .eval()
)
processor = MVANetImageProcessor()
segmenter = MVANetPipeline(model=model, image_processor=processor)
result = segmenter(Image.new("RGB", (517, 381), "white"))
print(result["mask"].shape)
```

```text
torch.Size([381, 517])
```

The mask has the same height and width as the input image. Replace `Image.new(...)` with `Image.open("input.png")` to use your own image.

To convert the authors' weights yourself, follow [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/mvanet/REPRODUCING.md).

## Training Details

### Training Data

The authors trained on DIS5K and tested on DIS-TE1, DIS-TE2, DIS-TE3, DIS-TE4, and DIS-VD. They do not say which part of DIS5K was used to train `Model_80.pth`.

### Training Procedure

This package has no training code. It runs the weights released by the authors.

## Evaluation

### Testing Data, Factors & Metrics

The comparison with the authors' code used three images: two made of random noise (1024 × 1024 and 517 × 381) and one [forest photograph](https://commons.wikimedia.org/wiki/File:Image_of_a_forest.jpg) (4160 × 3120, CC0 1.0). Accuracy on DIS5K was not measured.

### Parity Results

The converted model gave nearly the same masks as the authors' code on all three images, run on a CPU. An independent second run confirmed this. A mask counts as matching when no probability differs by more than 0.0001 (`atol=1e-4`) and at least 99.99% of pixels fall on the same side of a 0.5 threshold.

| What was compared                                   | Matching images | Largest difference | Pixel agreement |
| --------------------------------------------------- | --------------: | -----------------: | --------------: |
| Preprocessed image                                  |          3 of 3 |          0 (exact) |            100% |
| Mask, both models given the same preprocessed image |          3 of 3 |           `2.3e-6` |            100% |
| Mask from the full pipeline, at the original size   |          3 of 3 |           `9.8e-7` |            100% |

Differences are rounded. The pipeline rounds the final mask to 256 gray levels, as the authors' code does. After this rounding, 78 pixels in the three masks differ by one level.

## Reproducibility

[REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/mvanet/REPRODUCING.md) has the commands to convert the weights and repeat the comparison.

## Citation

```bibtex
@inproceedings{MVANet,
  title={Multi-view Aggregation Network for Dichotomous Image Segmentation},
  author={Yu, Qian and Zhao, Xiaoqi and Pang, Youwei and Zhang, Lihe and Lu, Huchuan},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={3921--3930},
  year={2024}
}
```

<!-- --8<-- [end:card] -->
