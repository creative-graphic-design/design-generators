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

This package implements MVANet (Multi-View Aggregation Network) to predict high-resolution dichotomous foreground masks from RGB images, exposed as a [`🤗transformers`](https://huggingface.co/docs/transformers/index) model, image processor, and segmentation pipeline.

## Model Details

### Model Description

MVANet combines distant and close-up image views in one encoder-decoder. It predicts a dichotomous foreground mask. Inference resizes images to 1024 × 1024 by default, applies horizontal-flip and three-scale test-time augmentation, averages logits, applies sigmoid, and returns a mask at the input dimensions. `MVANetConfig.input_size` can set a different square size that is at least 128 and divisible by 32.

- **Developed by:** Qian Yu, Xiaoqi Zhao, Youwei Pang, Lihe Zhang, and Huchuan Lu.
- **Shared by:** creative-graphic-design.
- **Model type:** content-aware; task: saliency; conditioning: saliency.
- **Language(s) (NLP):** not applicable.
- **License:** the upstream source code is MIT licensed. The authors released `Model_80.pth`, but its license is not stated.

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

Predict a foreground mask from an RGB image as an aid to image editing and graphic-design workflows.

### Downstream Use

Downstream applications can use the mask to isolate a foreground subject before composing a design.

### Out-of-Scope Use

The model does not identify object categories, understand image semantics, or guarantee accurate masks for every domain.

## Bias, Risks, and Limitations

The release describes DIS5K training and evaluation, including DIS-TE1 through DIS-TE4 and DIS-VD. It does not identify the training subset used for this checkpoint. Performance outside the reported image domain is unknown.

### Recommendations

Review masks on the intended image domain before using them in a production workflow.

## How to Get Started with the Model

Install the package from the repository and load a local converted checkpoint. Follow [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/mvanet/REPRODUCING.md) to convert the released weights.
The reproduction instructions save the converted checkpoint to `.cache/mvanet/converted`.

```bash
pip install "laygen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen" "mvanet @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/mvanet"
```

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --package mvanet
```

```text
mvanet MVANetModel
```

```python
from PIL import Image
from mvanet import MVANetImageProcessor, MVANetModel, MVANetPipeline

model = MVANetModel.from_pretrained(".cache/mvanet/converted").to("cuda").eval()
processor = MVANetImageProcessor()
segmenter = MVANetPipeline(model=model, image_processor=processor)
result = segmenter(Image.new("RGB", (517, 381), "white"))
print(result["mask"].shape)

# After Hub publication: from_pretrained("creative-graphic-design/mvanet-dis5k", subfolder="checkpoints/DIS5K")
```

```text
torch.Size([381, 517])
```

## Training Details

### Training Data

The source repository reports DIS5K training and tests on DIS-TE1, DIS-TE2, DIS-TE3, DIS-TE4, and DIS-VD. It does not identify the subset used for `Model_80.pth`.

### Training Procedure

This package converts released weights and does not train the model.

## Evaluation

### Testing Data, Factors & Metrics

#### Testing Data

The parity inputs are a deterministic synthetic 1024 × 1024 RGB image, a deterministic synthetic 517 × 381 RGB image, and a 4160 × 3120 natural forest photograph from [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Image_of_a_forest.jpg), published under CC0 1.0. Dataset-level metrics are not claimed.

#### Factors

The comparison covers the three parity inputs, all six flip and scale augmentations, and the final probability mask restored to each original image size.

#### Metrics

Parity compares source and package outputs on the same normalized tensor, their preprocessing tensors, and end-to-end float masks restored to the original image size. The sigmoid-mask maximum absolute error must be at most `1e-4`, with at least `99.99%` agreement after thresholding at `0.5`; preprocessing tensors must match exactly. These acceptance limits follow the [issue #591 parity amendment](https://github.com/creative-graphic-design/design-generators/issues/591#issuecomment-7373636067). Differences in the source's returned 8-bit image are recorded separately and do not define a pass criterion.

### Parity Results

An independent CPU rerun confirmed tolerance-based agreement for all three cases under the stated parity criteria.

| Check                    |    Cases | Criterion                                                                                                                                                                                     | Result                                                                                                               |
| ------------------------ | -------: | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| Same-tensor model output | 3 images | Sigmoid-mask maximum absolute error (`atol=1e-4`) and agreement ≥ `99.99%` ([parity limits](https://github.com/creative-graphic-design/design-generators/issues/591#issuecomment-7373636067)) | CPU: maximum error `2.26497650e-6`; `100%` threshold agreement                                                       |
| Preprocessing            | 3 images | Exact normalized tensor equality                                                                                                                                                              | CPU: exact equality in all cases; maximum error `0`                                                                  |
| End-to-end float mask    | 3 images | Sigmoid-mask maximum absolute error (`atol=1e-4`) and agreement ≥ `99.99%` ([parity limits](https://github.com/creative-graphic-design/design-generators/issues/591#issuecomment-7373636067)) | CPU: maximum error `9.83476639e-7`; `100%` threshold agreement                                                       |
| Returned 8-bit mask      | 3 images | Diagnostic comparison                                                                                                                                                                         | CPU: 78 pixels differ across cases; maximum float difference was `0.003921572118997574`; not an acceptance criterion |

The three-case CPU run used Python `3.11.18`, PyTorch `2.13.0+cu130`, NumPy `2.4.6`, Pillow `12.3.0`, torchvision `0.28.0+cu130`, and `ttach==0.0.3`; the parity runner sets one PyTorch thread. In a controlled 1024 × 1024 comparison on an AMD EPYC 7B12 CPU with these versions, changing only PyTorch CPU dispatch from AVX2 to `default` changed the same-tensor maximum error from `1.6689300537109375e-6` to `1.519918441772461e-6`, the end-to-end maximum error from `3.8743019104003906e-7` to `3.5762786865234375e-7`, and the diagnostic 8-bit difference count from 8 to 4 pixels. Both runs had exact preprocessing and `100%` binary agreement. These measurements show that reported low-`1e-6` errors and 8-bit counts can vary with CPU dispatch; parity is judged only by the stated float-mask and binary-agreement limits.

## Reproducibility

Run the asset, conversion, reference, parity, and loading commands in [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/mvanet/REPRODUCING.md).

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
