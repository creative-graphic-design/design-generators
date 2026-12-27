---
language:
  - en
license: "apache-2.0"
library_name: "diffusers"
pipeline_tag: "other"
tags:
  - "layout-dm"
  - "layout-generation"
datasets:
  - "creative-graphic-design/Rico"
  - "creative-graphic-design/PubLayNet"
model-index:
  - name: "LayoutDM"
    results:
      - task:
          type: "other"
          name: "Layout generation"
        dataset:
          type: "creative-graphic-design/Rico"
          name: "RICO25"
          config: "ui-screenshots-and-hierarchies-with-semantic-annotations"
          split: "vendor parity fixture"
        metrics:
          - type: "vendor-parity"
            value: "see Parity Results"
            name: "Vendor parity"
---

<!-- --8<-- [start:card] -->

# Model Card for LayoutDM

[![arXiv](https://img.shields.io/static/v1?label=arXiv&message=2303.08137&color=b31b1b&style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2303.08137)
![venue](https://img.shields.io/static/v1?label=venue&message=CVPR+2023&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=Apache-2.0&color=green&style=flat-square&logo=apache&logoColor=white)
![base](https://img.shields.io/static/v1?label=base&message=diffusers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=RICO25&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/Rico)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=PubLayNet&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/PubLayNet)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=tolerance-verified&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=not-published&color=orange&style=flat-square&logo=huggingface&logoColor=white)

LayoutDM generates mobile screen and document layouts. You can generate one from scratch, fix the element types or sizes, or complete a partial layout. The paper appeared at CVPR 2023. This package offers it as a [`🧨diffusers`](https://huggingface.co/docs/diffusers/index)-style pipeline.

The authors released trained weights. The converted versions are not on the Hub yet, so you convert the weights yourself with one script.

## Model Details

### Model Description

LayoutDM is a discrete diffusion model. It writes a layout as a sequence of tokens: element type, position, width and height for each element. Generation starts with every token masked and fills the tokens in over 100 steps.

The output has up to 25 elements: boxes (`bbox`), integer labels (`labels`), a flag that marks the slots in use (`mask`), and the label names (`id2label`). Boxes are center `xywh` values between 0 and 1.

- **Developed by:** Naoto Inoue et al.
- **Shared by:** creative-graphic-design.
- **Model type:** content-agnostic; task: task-agnostic; conditioning: unconditional, label, label_size, completion, refinement.
- **Language(s) (NLP):** not applicable.
- **License:** Apache-2.0.

### Model Sources

- **Repository:** [LayoutDM repository](https://github.com/CyberAgentAILab/layout-dm)
- **Paper:** [LayoutDM: Discrete Diffusion Model for Controllable Layout Generation](https://openaccess.thecvf.com/content/CVPR2023/html/Inoue_LayoutDM_Discrete_Diffusion_Model_for_Controllable_Layout_Generation_CVPR_2023_paper.html)
- **Project page:** [LayoutDM project page](https://cyberagentailab.github.io/layout-dm/)
- **Released weights:** [layoutdm_starter.zip](https://github.com/CyberAgentAILab/layout-dm/releases/download/v1.0.0/layoutdm_starter.zip)

## Supported Checkpoints

| Checkpoint | Hub ID                                                                                                            | Status        |
| ---------- | ----------------------------------------------------------------------------------------------------------------- | ------------- |
| RICO25     | [`creative-graphic-design/layoutdm-rico25`](https://huggingface.co/creative-graphic-design/layoutdm-rico25)       | not-published |
| PubLayNet  | [`creative-graphic-design/layoutdm-publaynet`](https://huggingface.co/creative-graphic-design/layoutdm-publaynet) | not-published |

The authors released three training seeds per dataset. The conversion uses seed 0.

## Uses

### Direct Use

Use LayoutDM to generate or edit layouts of mobile app screens (RICO25) or document pages (PubLayNet). `condition_type` sets the task:

| `condition_type` | Inputs                            | Effect                                                                     |
| ---------------- | --------------------------------- | -------------------------------------------------------------------------- |
| `unconditional`  | none                              | generates types, positions and sizes                                       |
| `label`          | `labels`, `bbox`, optional `mask` | keeps the types and generates positions and sizes                          |
| `label_size`     | `labels`, `bbox`, optional `mask` | keeps the types and sizes and generates positions                          |
| `completion`     | `labels`, `bbox`, optional `mask` | keeps the given elements and adds more                                     |
| `refinement`     | `labels`, `bbox`, optional `mask` | currently the same as `completion`: keeps the given elements and adds more |

Other condition types, such as `text`, `content_image` and `relation`, are not supported and raise an error.

### Downstream Use

The boxes can be rendered as screen or page mockups. [Layout-Corrector](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-corrector/README.md) uses LayoutDM as its generator.

### Out-of-Scope Use

LayoutDM does not look at images or read text, so it cannot place elements around the content of a poster or photo. It cannot generate more than 25 elements.

## Bias, Risks, and Limitations

- Refinement does not work yet. The original code keeps only the types and moves positions and sizes near the given ones. This package keeps the given elements as they are.
- Positions and sizes are rounded to a fixed set of values learned from the training data, so boxes are not exact to the pixel.
- The model knows only the element types of RICO25 or PubLayNet.
- Generated elements can overlap or be misaligned.

### Recommendations

Generate several layouts with different `seed` values and choose among them.

## How to Get Started with the Model

Install the package with the shared `laygen` library:

```bash
pip install \
  "laygen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen" \
  "layout-dm @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/layout-dm"
```

Then clone the repository and follow [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-dm/REPRODUCING.md) to download and convert the released weights. The RICO25 pipeline is written to `.cache/layout-dm/converted/layoutdm-rico25`.

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --package layout-dm
uv run --package layout-dm python
```

Generate a layout from scratch:

```python
from layout_dm import LayoutDMPipeline

path = ".cache/layout-dm/converted/layoutdm-rico25"
# After Hub publication: from_pretrained("creative-graphic-design/layoutdm-rico25")
pipe = LayoutDMPipeline.from_pretrained(path)
out = pipe(batch_size=1, condition_type="unconditional", seed=0)

print(out.bbox.shape)
print(out.labels.shape)
print(out.id2label[int(out.labels[out.mask][0])])
```

Generate positions and sizes for three given element types. The values in `bbox` are placeholders here, because this mode ignores them:

```python
labels = [[1, 2, 3]]
bbox = [[[0.2, 0.2, 0.1, 0.1], [0.5, 0.5, 0.2, 0.2], [0.7, 0.7, 0.1, 0.2]]]
mask = [[True, True, True]]

out = pipe(condition_type="label", labels=labels, bbox=bbox, mask=mask, seed=0)
print(out.bbox.shape)
```

## Training Details

### Training Data

| Dataset   | Dataset ID                                                                                                                                                               | Notes                                |
| --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------ |
| RICO25    | [`creative-graphic-design/Rico`](https://huggingface.co/datasets/creative-graphic-design/Rico), configuration `ui-screenshots-and-hierarchies-with-semantic-annotations` | Mobile app screens, 25 element types |
| PubLayNet | [`creative-graphic-design/PubLayNet`](https://huggingface.co/datasets/creative-graphic-design/PubLayNet)                                                                 | Document pages, 5 element types      |

### Training Procedure

The released weights were trained by the authors. This package can also train LayoutDM on both datasets for 50 epochs. The main score is FID, the distance to real layouts; lower is better. On RICO25, models trained here score 7.23, models trained with the original code 7.11, and the released weights 6.78. On PubLayNet, the scores are 11.53, 12.06 and 13.32. [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-dm/TRAINING.md) has the commands and full results.

## Evaluation

### Parity Results

The converted weights give the same result as the original code on one test layout per dataset. The comparison covers one pass through the network and one complete generation that always takes the most likely token (`sampling="deterministic"`). The default random sampling was not compared token by token.

| Dataset   | Tokens of an encoded layout | Tokens of a generated layout | Network output                      |
| --------- | --------------------------- | ---------------------------- | ----------------------------------- |
| RICO25    | all 125 equal               | all 125 equal                | equal within `atol=1e-5, rtol=1e-5` |
| PubLayNet | all 125 equal               | all 125 equal                | equal within `atol=1e-5, rtol=1e-5` |

## Reproducibility

[REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-dm/REPRODUCING.md) downloads and converts the released weights, loads them, and reruns the comparison with the original code.

## License

Repository wrapper code is Apache-2.0. The original implementation is released under the Apache-2.0 license.

## Citation

```bibtex
@inproceedings{inoue2023layout,
  title = {{LayoutDM: Discrete Diffusion Model for Controllable Layout Generation}},
  author = {Naoto Inoue and Kotaro Kikuchi and Edgar Simo-Serra and Mayu Otani and Kota Yamaguchi},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year = {2023},
  pages = {10167-10176}
}
```

<!-- --8<-- [end:card] -->
