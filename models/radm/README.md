---
language:
  - en
license: "other"
license_name: "upstream-license-review-needed"
license_link: "https://github.com/JD-GenX/RADM"
library_name: "diffusers"
pipeline_tag: "other"
tags:
  - "radm"
  - "layout-generation"
  - "poster-layout"
datasets:
  - "creative-graphic-design/CGL-Dataset"
model-index:
  - name: "RADM"
    results:
      - task:
          type: "other"
          name: "Content-aware poster layout generation"
        dataset:
          type: "creative-graphic-design/CGL-Dataset"
          name: "CGL"
          split: "local reference fixture"
        metrics:
          - type: "vendor-parity"
            value: "not verified"
            name: "Vendor parity"
---

<!-- --8<-- [start:card] -->

# Model Card for RADM

[![arXiv](https://img.shields.io/static/v1?label=arXiv&message=2306.09086&color=b31b1b&style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2306.09086)
![venue](https://img.shields.io/static/v1?label=venue&message=CIKM+2023&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=review-needed&color=yellow&style=flat-square)
![base](https://img.shields.io/static/v1?label=base&message=diffusers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=CGL&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/CGL-Dataset)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=not-verified&color=lightgrey&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=not-published&color=orange&style=flat-square&logo=huggingface&logoColor=white)

RADM (Relation-Aware Diffusion Model, CIKM 2023) arranges logos, text, underlays, and embellishments on a poster background image. It takes the background, and optionally features of the text to place, and returns element boxes and labels as a [`🧨diffusers`](https://huggingface.co/docs/diffusers/index) pipeline.

No trained weights are available to download: the authors released none, and this project has not published any. You can train the model as described in [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/radm/TRAINING.md), but the conversion script does not accept the result. [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/radm/REPRODUCING.md#results-and-limitations) has a short script that does.

## Model Details

### Model Description

RADM starts from 100 random boxes and removes the noise step by step. At each step it relates every box to the image and text features (visual-textual relations) and to the other boxes (geometric relations). Low-scoring and duplicate boxes are then dropped.

The background image is required. Text features are 768-dimensional vectors, with up to 20 vectors per poster. You have to compute them yourself, because this package contains no text encoder.

The output holds one row per candidate box. `mask` marks the rows to keep, and can be empty if every score is low. `bbox` holds center `xywh` boxes scaled to `[0, 1]`, and `id2label` names the integer labels.

- **Developed by:** the RADM authors.
- **Shared by:** creative-graphic-design.
- **Model type:** content-aware; task: single-task; conditioning: none.
- **Language(s) (NLP):** not applicable.
- **License:** unconfirmed; the original repository has no license file.

### Model Sources

- **Repository:** [RADM repository](https://github.com/JD-GenX/RADM)
- **Paper:** [arXiv 2306.09086](https://arxiv.org/abs/2306.09086)
- **Released weights:** none; the authors' repository links only the dataset and test text features.

## Supported Checkpoints

| Checkpoint     | Hub ID                                | Status        |
| -------------- | ------------------------------------- | ------------- |
| CGL-Dataset V2 | `creative-graphic-design/radm-cgl`    | not-published |
| CGL-v2         | `creative-graphic-design/radm-cgl-v2` | not-published |

## Uses

### Direct Use

Generate a layout for a poster background. Pass the background as `images`, or as `content["image"]`. Pass `text_features` and `text_mask` as well if the layout should take the text into account.

For a poster without text, pass `text_features=torch.zeros(1, 1, 768)` and `text_mask=torch.zeros(1, 1, dtype=torch.bool)`. This marks the text as missing, as in training. If you leave both arguments out, the pipeline instead passes one all-zero vector that is marked as real text.

Pass `num_inference_steps=1`, `class_threshold=0.25`, and `nms_threshold=0.15` to use the settings behind the scores in [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/radm/TRAINING.md). The pipeline's defaults are different: 50 steps, 0.30, and 0.50. There are no scores for more than one step. With several steps, the pipeline also leaves out two parts of the original method: it does not replace low-scoring boxes between steps, and it does not merge the predictions of all steps.

### Downstream Use

The boxes can guide a poster renderer or a design tool, or serve as a baseline in poster-layout research.

### Out-of-Scope Use

RADM does not draw the poster, write its text, or lay out documents without a background image. It cannot complete or refine a layout you supply. The arguments `labels`, `bbox`, `mask`, `num_elements`, `box_format`, `normalized`, and `canvas_size` are accepted but ignored.

## Bias, Risks, and Limitations

- The training results here cover only CGL-Dataset V2 posters. Behavior on other kinds of image is unknown.
- About a third of the training images in the released dataset have no text features, so models learn those posters without any text information.
- Trained models let elements overlap almost twice as much as the paper reports (`R_ove` of about 0.085, against 0.046). This holds for the original code as well as this package.
- The licenses of the original code, the dataset, and any weights trained from them are unconfirmed.

### Recommendations

Check generated layouts for overlapping elements. Confirm the license terms before you redistribute weights or generated material.

## How to Get Started with the Model

Install the package from this repository.

```bash
pip install \
  "laygen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen" \
  "posgen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/posgen" \
  "radm @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/radm"
```

The example below loads a converted checkpoint from `.cache/radm/converted/cgl`. [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/radm/REPRODUCING.md) explains how to create that directory.

**The conversion script accepts only checkpoints with five classes.** The authors' CGL configuration and the full training configurations here use four. For a model trained with either code, use the [short script for four classes](https://github.com/creative-graphic-design/design-generators/blob/main/models/radm/REPRODUCING.md#results-and-limitations) instead.

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --package radm
uv run --package radm python
```

```python
from PIL import Image
from radm import RADMPipeline

path = ".cache/radm/converted/cgl"
# After Hub publication: from_pretrained("creative-graphic-design/radm-cgl")
pipe = RADMPipeline.from_pretrained(path)
out = pipe(Image.new("RGB", (512, 768)), seed=0)

print(out.bbox.shape)
print(out.labels.shape)
print(out.mask.shape)
```

```text
torch.Size([1, 100, 4])
torch.Size([1, 100])
torch.Size([1, 100])
```

## Training Details

### Training Data

Training uses the poster annotations, images, and text features of CGL-Dataset V2, as released by the RADM authors. The package does not download them. [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/radm/TRAINING.md#data) describes the expected directory layout.

### Training Procedure

The package can train RADM on CGL-Dataset V2 for the authors' 250,000 steps. The package and the original code were each trained with three seeds. Their score ranges overlap on all five layout metrics, but the trained weights are not identical. The separate CGL-v2 configuration has never been trained. See [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/radm/TRAINING.md) for scores and commands.

Training starts from a ResNet-50 backbone trained on ImageNet, which Detectron2 distributes under [CC BY-SA 3.0](https://github.com/facebookresearch/detectron2/blob/main/MODEL_ZOO.md#imagenet-pretrained-models).

## Evaluation

### Parity Results

There is no released RADM checkpoint to compare against, so vendor parity is not verified for this pipeline. Whether it returns the same layouts as the original code from the same weights is unknown for one sampling step. With several steps, the two sampling methods differ, as described under [Direct Use](#direct-use).

| Check                                                                    | Cases | Result                  |
| ------------------------------------------------------------------------ | ----: | ----------------------- |
| Pipeline output against the original code, same weights                  |     0 | not run                 |
| Saving and reloading a randomly initialized pipeline (output shape only) |     1 | passed; no quality test |

Models trained with this package and with the original code are compared in [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/radm/TRAINING.md#reproduction-results).

## Reproducibility

[REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/radm/REPRODUCING.md) has the commands to convert a checkpoint, load it, and run the available comparisons with the original code.

## Technical Specifications

### Model Architecture and Objective

The network is a ResNet-50 with a feature pyramid, followed by six repeated box-refinement heads. It is trained to recover the ground-truth boxes from noisy ones, with classification, box-distance, and box-overlap losses.

### Compute Infrastructure

Training uses one CUDA GPU, and the original code also needs Detectron2. The pipeline runs without a GPU too, but its default 50 steps are slow there.

## License

The code in this package is Apache-2.0. The original RADM repository has no license file, so do not redistribute converted weights until their terms are confirmed.

## Citation

```bibtex
@inproceedings{li2023radm,
  title={Relation-Aware Diffusion Model for Controllable Poster Layout Generation},
  author={Li, Fengheng and Liu, An and Feng, Wei and Zhu, Honghe and Li, Yaoyu and Zhang, Zheng and Lv, Jingjing and Zhu, Xin and Shen, Junjie and Lin, Zhangang and Shao, Jingping},
  booktitle={Proceedings of the 32nd ACM International Conference on Information and Knowledge Management},
  pages={1249--1258},
  year={2023}
}
```

<!-- --8<-- [end:card] -->
