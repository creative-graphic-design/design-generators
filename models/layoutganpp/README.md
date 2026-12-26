---
language:
  - en
license: "agpl-3.0"
library_name: "transformers"
pipeline_tag: "other"
tags:
  - "layoutganpp"
  - "layout-generation"
datasets:
  - "creative-graphic-design/Rico"
  - "creative-graphic-design/PubLayNet"
  - "creative-graphic-design/magazine"
model-index:
  - name: "LayoutGAN++"
    results:
      - task:
          type: "other"
          name: "Layout generation"
        dataset:
          type: "creative-graphic-design/Rico"
          name: "RICO13"
          config: "ui-screenshots-and-hierarchies-with-semantic-annotations"
          split: "vendor parity fixture"
        metrics:
          - type: "vendor-parity"
            value: "see Parity Results"
            name: "Vendor parity"
---

<!-- --8<-- [start:card] -->

# Model Card for LayoutGAN++

[![DOI](https://img.shields.io/static/v1?label=DOI&message=10.1145%2F3474085.3475497&color=blue&style=flat-square&logo=doi&logoColor=white)](https://doi.org/10.1145/3474085.3475497)
![venue](https://img.shields.io/static/v1?label=venue&message=ACM+MM+2021&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=AGPL-3.0&color=orange&style=flat-square&logo=opensourceinitiative&logoColor=white)
![base](https://img.shields.io/static/v1?label=base&message=transformers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=RICO13&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/Rico)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=PubLayNet&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/PubLayNet)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=Magazine&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/magazine)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=tolerance-verified&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=not-published&color=orange&style=flat-square&logo=huggingface&logoColor=white)

LayoutGAN++ (ACM MM 2021) takes a list of element labels, such as "title" and "figure", and places one box for each. It covers mobile UI screens, document pages and magazine pages. This package offers it as a [`🤗transformers`](https://huggingface.co/docs/transformers/index)-style pipeline.

## Model Details

### Model Description

LayoutGAN++, also called Const-layout, is a generative adversarial network (GAN) built from Transformer layers. The generator takes the labels and random noise and predicts all boxes in one pass. Different seeds give different layouts for the same labels.

The output holds boxes (`bbox`), integer labels (`labels`), a flag that marks the valid entries (`mask`), and the label names (`id2label`). Boxes are center `xywh` values between 0 and 1.

- **Developed by:** Kotaro Kikuchi et al.
- **Shared by:** creative-graphic-design.
- **Model type:** content-agnostic; task: single-task; conditioning: label.
- **Language(s) (NLP):** not applicable.
- **License:** AGPL-3.0.

### Model Sources

- **Repository:** [Const-layout repository](https://github.com/ktrk115/const_layout)
- **Paper:** [DOI 10.1145/3474085.3475497](https://doi.org/10.1145/3474085.3475497)

## Supported Checkpoints

| Checkpoint | Hub ID                                                                                                                  | Status        |
| ---------- | ----------------------------------------------------------------------------------------------------------------------- | ------------- |
| RICO13     | [`creative-graphic-design/layoutganpp-rico`](https://huggingface.co/creative-graphic-design/layoutganpp-rico)           | not-published |
| PubLayNet  | [`creative-graphic-design/layoutganpp-publaynet`](https://huggingface.co/creative-graphic-design/layoutganpp-publaynet) | not-published |
| Magazine   | [`creative-graphic-design/layoutganpp-magazine`](https://huggingface.co/creative-graphic-design/layoutganpp-magazine)   | not-published |

## Uses

### Direct Use

Pick the checkpoint for your kind of layout and pass one list of labels per layout, for example `labels=[["title", "text", "figure"]]`. Labels are the only condition.

| Checkpoint | Layouts           | Labels                                                                                                                                                         |
| ---------- | ----------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| RICO13     | mobile UI screens | `Toolbar`, `Image`, `Text`, `Icon`, `Text Button`, `Input`, `List Item`, `Advertisement`, `Pager Indicator`, `Web View`, `Background Image`, `Drawer`, `Modal` |
| PubLayNet  | document pages    | `text`, `title`, `list`, `table`, `figure`                                                                                                                     |
| Magazine   | magazine pages    | `text`, `image`, `headline`, `text-over-image`, `headline-over-image`                                                                                          |

Set `seed` to repeat a result. The pipeline also accepts `bbox`, `num_elements`, `canvas_size`, `batch_size`, `box_format`, `normalized` and `num_inference_steps`, but they do not change the output. They exist only so that all pipelines in this repository take the same arguments.

### Downstream Use

The boxes and labels can be drawn as wireframes, used to place real content, or used as a baseline when evaluating other layout models.

### Out-of-Scope Use

LayoutGAN++ sees only labels. It cannot place elements around the content of a background image, read a text prompt, or produce rendered pixels.

The paper also describes a step that adjusts the noise until a layout meets extra constraints, such as relations between boxes. This package does not include that step.

## Bias, Risks, and Limitations

- You cannot fix the position or size of any box.
- Boxes can overlap or extend past the canvas. On the RICO13 test set, 3,684 of 3,834 layouts from the released checkpoint had at least one box outside the canvas.
- Training layouts had at most 9 elements for RICO13 and PubLayNet and 33 for Magazine.
- The element types and typical arrangements are those of the three datasets.

### Recommendations

Generate several layouts with different seeds and choose among them. Check for overlaps and boxes outside the canvas before you use a layout.

## How to Get Started with the Model

Install the package with the shared `laygen` library:

```bash
pip install \
  "laygen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen" \
  "layoutganpp @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/layoutganpp"
```

The converted weights are not on the Hub yet. To create them, clone the repository and follow [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layoutganpp/REPRODUCING.md) through its conversion step. The RICO13 checkpoint is then in `.cache/layoutganpp/converted/layoutganpp-rico`.

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --package layoutganpp
uv run --package layoutganpp python
```

Then generate a mobile UI layout with a toolbar and an image:

```python
from layoutganpp import LayoutGANPPPipeline

path = ".cache/layoutganpp/converted/layoutganpp-rico"
# After Hub publication: from_pretrained("creative-graphic-design/layoutganpp-rico")
pipe = LayoutGANPPPipeline.from_pretrained(path)
out = pipe(labels=[["Toolbar", "Image"]], seed=0)

print(out.bbox)
print(out.labels)
print(out.mask)
```

For the other checkpoints, change `rico` in the path to `publaynet` or `magazine` and use their labels.

## Training Details

### Training Data

| Dataset   | Dataset ID                                                                                               | Notes                                                    |
| --------- | -------------------------------------------------------------------------------------------------------- | -------------------------------------------------------- |
| RICO13    | [`creative-graphic-design/Rico`](https://huggingface.co/datasets/creative-graphic-design/Rico)           | ui-screenshots-and-hierarchies-with-semantic-annotations |
| PubLayNet | [`creative-graphic-design/PubLayNet`](https://huggingface.co/datasets/creative-graphic-design/PubLayNet) | default                                                  |
| Magazine  | [`creative-graphic-design/magazine`](https://huggingface.co/datasets/creative-graphic-design/magazine)   | one source split; polygons are converted to boxes        |

The `rico` checkpoint uses the 13 RICO labels of the original code, listed under Direct Use.

### Training Procedure

The authors trained the released checkpoints. This package can also train LayoutGAN++ on all three datasets.

We trained each dataset with the original code and with this package, using three seeds each. For every seed, the selected weights and the test-set predictions were bit-for-bit identical. Both ran in the same environment, with Torch 2.8.0. Other seeds and other Torch versions were not tested. [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layoutganpp/TRAINING.md) has the commands and scores.

## Evaluation

The converted checkpoints give the same boxes as the original ones, within a small numerical tolerance.

We also ran the released checkpoints on the full test sets with the original code and with this package. All predictions were identical. The scores are in [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layoutganpp/TRAINING.md#released-checkpoints-on-the-test-sets).

### Parity Results

Each test gives the original generator and the converted model the same labels and noise and compares the boxes. The tolerance is `atol=1e-6` and `rtol=1e-5`.

| Dataset   | Layouts | Box tensor shape | Result           |
| --------- | ------: | ---------------- | ---------------- |
| RICO13    |       3 | `(3, 9, 4)`      | within tolerance |
| PubLayNet |       3 | `(3, 9, 4)`      | within tolerance |
| Magazine  |       3 | `(3, 33, 4)`     | within tolerance |

## Reproducibility

[REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layoutganpp/REPRODUCING.md) has the commands to download and convert the checkpoints and compare them with the original code.

## License

This package's code is licensed under Apache-2.0. The original code is licensed under AGPL-3.0, and the converted checkpoints keep that license.

## Citation

```bibtex
@inproceedings{Kikuchi2021,
    title = {Constrained Graphic Layout Generation via Latent Optimization},
    author = {Kotaro Kikuchi and Edgar Simo-Serra and Mayu Otani and Kota Yamaguchi},
    booktitle = {ACM International Conference on Multimedia},
    series = {MM '21},
    year = {2021},
    pages = {88--96},
    doi = {10.1145/3474085.3475497}
}
```

<!-- --8<-- [end:card] -->
