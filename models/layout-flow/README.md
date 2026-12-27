---
language:
  - en
license: "mit"
library_name: "diffusers"
pipeline_tag: "other"
tags:
  - "layout-flow"
  - "layout-generation"
datasets:
  - "creative-graphic-design/Rico"
  - "creative-graphic-design/PubLayNet"
model-index:
  - name: "LayoutFlow"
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

# Model Card for LayoutFlow

[![arXiv](https://img.shields.io/static/v1?label=arXiv&message=2403.18187&color=b31b1b&style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2403.18187)
![venue](https://img.shields.io/static/v1?label=venue&message=ECCV+2024&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=MIT&color=green&style=flat-square&logo=opensourceinitiative&logoColor=white)
![base](https://img.shields.io/static/v1?label=base&message=diffusers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=RICO25&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/Rico)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=PubLayNet&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/PubLayNet)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=tolerance-verified&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=not-published&color=orange&style=flat-square&logo=huggingface&logoColor=white)

LayoutFlow generates mobile screen and document layouts. It can generate one from scratch, place elements whose types or sizes you give, vary an existing layout, or adjust a rough one. The paper appeared at ECCV 2024. This package offers it as a [`🧨diffusers`](https://huggingface.co/docs/diffusers/index)-style pipeline.

The authors released trained weights. The converted versions are not on the Hub yet, so you convert the weights yourself with one script.

## Model Details

### Model Description

LayoutFlow is a flow-matching model. It starts from random values for every element and moves them step by step to a finished layout, with 99 small updates by default. Boxes and element types are both represented as continuous numbers, and the types are rounded back to labels at the end.

The output has 20 slots per layout: boxes (`bbox`), integer labels (`labels`), a flag that marks the slots in use (`mask`), and label names (`id2label`; the RICO25 names are [wrong](#bias-risks-and-limitations)). Boxes are center `xywh` values between 0 and 1. Label 0 stands for an empty slot. The element types start at 1.

- **Developed by:** Julian Jorge Andrade Guerreiro et al.
- **Shared by:** creative-graphic-design.
- **Model type:** content-agnostic; task: task-agnostic; conditioning: unconditional, label, label_size, completion, refinement.
- **Language(s) (NLP):** not applicable.
- **License:** MIT.

### Model Sources

- **Repository:** [LayoutFlow repository](https://github.com/julianguerreiro/LayoutFlow)
- **Paper:** [LayoutFlow: Flow Matching for Layout Generation](https://arxiv.org/abs/2403.18187)
- **Project page:** [LayoutFlow project page](https://julianguerreiro.github.io/layoutflow/)
- **Released weights:** [JulianGuerreiro/LayoutFlow](https://huggingface.co/JulianGuerreiro/LayoutFlow)

## Supported Checkpoints

| Checkpoint | Hub ID                                                                                                                  | Status        |
| ---------- | ----------------------------------------------------------------------------------------------------------------------- | ------------- |
| RICO25     | [`creative-graphic-design/layout-flow-rico25`](https://huggingface.co/creative-graphic-design/layout-flow-rico25)       | not-published |
| PubLayNet  | [`creative-graphic-design/layout-flow-publaynet`](https://huggingface.co/creative-graphic-design/layout-flow-publaynet) | not-published |

The authors state that the released weights are not the ones used in the paper. They trained the model again after changing their code.

## Uses

### Direct Use

Use LayoutFlow to generate or edit layouts of mobile app screens (RICO25) or document pages (PubLayNet). `condition_type` sets the task:

| `condition_type` | Inputs                   | Effect                                                          |
| ---------------- | ------------------------ | --------------------------------------------------------------- |
| `unconditional`  | `num_elements`           | generates types, positions and sizes                            |
| `label`          | `labels`, `mask`         | keeps the types and generates positions and sizes               |
| `label_size`     | `labels`, `bbox`, `mask` | keeps the types and sizes and generates positions               |
| `completion`     | `labels`, `bbox`, `mask` | keeps some of the given elements and generates the others again |
| `refinement`     | `labels`, `bbox`, `mask` | keeps the types and adjusts positions and sizes                 |

`mask` marks which of your elements are real. You can pass `num_elements` instead. Always pass one of the two: without them, the pipeline fills all 20 slots, even if you give only three labels.

`completion` chooses at random which elements it keeps, and you cannot choose them yourself. It keeps a fifth of them, rounded down, but at least one if there are two or more. A layout of two to nine elements therefore keeps only one.

### Downstream Use

The boxes can be rendered as screen or page mockups, or used to compare layout generation models.

### Out-of-Scope Use

LayoutFlow does not look at images or read text, so it cannot place elements around the content of a poster or photo. It cannot generate more than 20 elements.

## Bias, Risks, and Limitations

- The names in `id2label` are wrong for RICO25. This package and the original code list them in an order that does not match the authors' data files. Use the [RICO25 Label IDs](#rico25-label-ids) instead. The names for PubLayNet are correct.
- The model does not choose the number of elements.
- The pipeline does not report missing or surplus inputs. Without `labels`, the conditions that need them treat every type as 0. More than 20 elements are cut off.
- The model knows only the element types of RICO25 or PubLayNet.
- Generated elements can overlap or be misaligned.
- A complete generation was not compared with the original code step by step. Only single passes through the network were.

### RICO25 Label IDs

In the RICO25 data, and so in the RICO25 model, the ids have the order of LayoutFormer++, whose data split the authors use:

| Ids      | Element types, in this order                                      |
| -------- | ----------------------------------------------------------------- |
| 1 to 5   | Text, Image, Icon, List Item, Text Button                         |
| 6 to 10  | Toolbar, Web View, Input, Card, Advertisement                     |
| 11 to 15 | Background Image, Drawer, Radio Button, Checkbox, Multi-Tab       |
| 16 to 20 | Pager Indicator, Modal, On/Off Switch, Slider, Map View           |
| 21 to 25 | Button Bar, Video, Bottom Navigation, Number Stepper, Date Picker |

### Recommendations

Results are random unless you pass `seed` or `generator`. Generate several layouts with different `seed` values and choose among them.

## How to Get Started with the Model

Install the package with the shared `laygen` library:

```bash
pip install \
  "laygen @ https://github.com/creative-graphic-design/design-generators/archive/main.zip#subdirectory=lib/laygen" \
  "layout-flow @ https://github.com/creative-graphic-design/design-generators/archive/main.zip#subdirectory=models/layout-flow"
```

Then clone the repository and follow [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-flow/REPRODUCING.md) to download and convert the released weights. The RICO25 pipeline is written to `.cache/layout-flow/converted/rico25`.

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --package layout-flow
uv run --package layout-flow python
```

Generate a layout with eight elements:

```python
from layout_flow import LayoutFlowPipeline

path = ".cache/layout-flow/converted/rico25"
# After Hub publication: from_pretrained("creative-graphic-design/layout-flow-rico25")
pipe = LayoutFlowPipeline.from_pretrained(path)
out = pipe(batch_size=1, num_elements=8, seed=0)

print(out.bbox)
print(out.labels)
print(out.mask)
```

`out.bbox` has shape `(1, 20, 4)`. Skip the slots where `out.mask` is `False`.

To choose the element types yourself, pass their ids. This places a toolbar, two texts and a text button:

```python
import torch

labels = torch.tensor([[6, 1, 1, 5]])
out = pipe(batch_size=1, condition_type="label", labels=labels, num_elements=4, seed=0)

print(out.bbox[out.mask])
```

## Training Details

### Training Data

The authors trained on their own splits of these datasets, which they publish with the weights:

| Dataset   | Dataset ID                                                                                                                                                               | Notes                                |
| --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------ |
| RICO25    | [`creative-graphic-design/Rico`](https://huggingface.co/datasets/creative-graphic-design/Rico), configuration `ui-screenshots-and-hierarchies-with-semantic-annotations` | Mobile app screens, 25 element types |
| PubLayNet | [`creative-graphic-design/PubLayNet`](https://huggingface.co/datasets/creative-graphic-design/PubLayNet)                                                                 | Document pages, 5 element types      |

### Training Procedure

The released weights were trained by the authors. This package can also train LayoutFlow on both datasets. Three models per dataset were trained with this package and three with the original code, under the same settings. The table shows their mean FID, the distance between generated and real layouts (lower is better):

| Dataset   | This package | Original code | Released weights |
| --------- | -----------: | ------------: | ---------------: |
| RICO25    |         5.71 |          6.39 |             2.23 |
| PubLayNet |        13.65 |         13.94 |             8.68 |

For FID, the difference between the two versions is smaller than the standard deviation over three training runs of either version. Both have a much worse FID than the released weights, so use those to generate layouts. [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-flow/TRAINING.md) has the commands and full results.

## Evaluation

### Parity Results

With the released weights, the network gives the same output as the original code, within a small tolerance. It also computes the same training step, which was tested on a small network with the same starting weights in both versions.

| Dataset   | What was compared                              | Amount            | Result                              |
| --------- | ---------------------------------------------- | ----------------- | ----------------------------------- |
| RICO25    | Network output with the released weights       | 1 generated batch | equal within `atol=1e-6, rtol=1e-5` |
| PubLayNet | Network output with the released weights       | 1 generated batch | equal within `atol=1e-6, rtol=1e-5` |
| PubLayNet | Loss and one optimizer step of a small network | 1 generated batch | equal                               |

## Reproducibility

[REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-flow/REPRODUCING.md) downloads and converts the released weights, loads the converted pipelines, and reruns the comparisons in the table above. They use the network directly, not the converted pipelines.

## License

Repository wrapper code is Apache-2.0. The original implementation is MIT licensed.

## Citation

```bibtex
@inproceedings{guerreiro2024layoutflow,
  title={LayoutFlow: Flow Matching For Layout Generation},
  author={Guerreiro, Julian Jorge Andrade and Inoue, Naoto and Masui, Kento and Otani, Mayu and Nakayama, Hideki},
  booktitle={European Conference on Computer Vision},
  pages={56--72},
  year={2024},
  organization={Springer}
}
```

<!-- --8<-- [end:card] -->
