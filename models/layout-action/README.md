---
language:
  - en
license: "other"
license_name: "upstream-license-review-needed"
license_link: "https://github.com/BERYLSHEEP/LayoutActionProject"
library_name: "transformers"
pipeline_tag: "other"
tags:
  - "layout-action"
  - "layout-generation"
datasets:
  - "RICO13"
  - "creative-graphic-design/PubLayNet"
  - "InfoPPT"
model-index:
  - name: "LayoutAction"
    results:
      - task:
          type: "other"
          name: "Layout generation"
        dataset:
          type: "RICO13"
          name: "RICO13"
          split: "vendor parity fixture"
        metrics:
          - type: "vendor-parity"
            value: "requires original assets"
            name: "Vendor parity"
---

<!-- --8<-- [start:card] -->

# Model Card for LayoutAction

[![paper](https://img.shields.io/static/v1?label=paper&message=AAAI+2023&color=blue&style=flat-square)](https://ojs.aaai.org/index.php/AAAI/article/view/26277)
![venue](https://img.shields.io/static/v1?label=venue&message=AAAI+2023&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=review-needed&color=yellow&style=flat-square)
![base](https://img.shields.io/static/v1?label=base&message=transformers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=RICO13&color=informational&style=flat-square)](https://huggingface.co/datasets/creative-graphic-design/Rico)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=PubLayNet&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/PubLayNet)
![dataset](https://img.shields.io/static/v1?label=dataset&message=InfoPPT&color=informational&style=flat-square)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=bit-exact&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=not-published&color=orange&style=flat-square&logo=huggingface&logoColor=white)

LayoutAction (AAAI 2023) generates mobile UI and document layouts one element at a time. Instead of predicting every coordinate directly, it can copy a value from an earlier element or place the new element a set distance away from it. This package offers it as a [`🤗transformers`](https://huggingface.co/docs/transformers/index)-style pipeline.

## Model Details

### Model Description

LayoutAction is a GPT-style Transformer that writes a layout as a sequence of tokens. Each element starts with its label, followed by one action for each of `x`, `y`, `w` and `h`. An action generates a new value, copies the value of an earlier element or, for `x` and `y`, adds a margin to an earlier element.

The output has up to nine elements per layout: boxes (`bbox`), integer labels (`labels`), a flag that marks the valid entries (`mask`), and the label names (`id2label`). Boxes are center `xywh` values between 0 and 1.

- **Developed by:** Huiting Yang, Danqing Huang, Chin-Yew Lin, and Shengfeng He.
- **Shared by:** creative-graphic-design.
- **Model type:** content-agnostic; task: task-agnostic; conditioning: unconditional, label, completion.
- **Language(s) (NLP):** not applicable.
- **License:** no license was found for the original code and weights.

### Model Sources

- **Repository:** [LayoutActionProject](https://github.com/BERYLSHEEP/LayoutActionProject)
- **Paper:** [Layout Generation as Intermediate Action Sequence Prediction](https://ojs.aaai.org/index.php/AAAI/article/view/26277)
- **Released weights:** a Google Drive folder linked from the original repository.

## Supported Checkpoints

| Checkpoint | Hub ID                                            | Status        |
| ---------- | ------------------------------------------------- | ------------- |
| RICO13     | `creative-graphic-design/layout-action-rico13`    | not-published |
| PubLayNet  | `creative-graphic-design/layout-action-publaynet` | not-published |
| InfoPPT    | `creative-graphic-design/layout-action-infoppt`   | not-published |

You can convert the RICO13 and PubLayNet weights yourself. The converted weights stay off the Hub while the license of the originals is unresolved. InfoPPT cannot be converted: the authors have not released its weights, and it still waits for license and data approval.

## Uses

### Direct Use

LayoutAction supports three ways to generate, selected with `condition_type`:

- `unconditional`: generate a layout from scratch.
- `label`: give a list of element labels; the model places them in that order.
- `completion`: give the labels and boxes of the first elements; the model adds the rest.

Use the RICO13 checkpoint for mobile UI screens and the PubLayNet checkpoint for document pages.

### Downstream Use

The layouts can be rendered as wireframes or used as a baseline when evaluating other layout models. `LayoutActionForCausalLM` can also be used on its own to score or generate action tokens.

### Out-of-Scope Use

LayoutAction cannot use a background image, relations between elements, or element sizes as input, and it cannot refine an existing layout. The pipeline raises `NotImplementedError` for any other `condition_type`.

## Bias, Risks, and Limitations

- Layouts have at most nine elements.
- Coordinates are rounded to 256 steps, so boxes given for completion can shift slightly.
- `num_elements` only sets how many of the given elements to keep for completion. It does not set the length of the result.
- The RICO13 checkpoint uses 13 label types in its own order. Read names from `out.id2label` instead of reusing ids from another RICO model.
- The element types and typical arrangements are those of the training data.

### Recommendations

Check that you may use the original weights before you build on them, since they come without a license. Generate several layouts and select from them.

## How to Get Started with the Model

Install the package with the shared `laygen` library:

```bash
pip install \
  "laygen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen" \
  "layout-action @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/layout-action"
```

To create the converted weights, clone the repository and follow [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-action/REPRODUCING.md) through its conversion step, which writes `.cache/layout-action/converted/layout-action-rico13` and `.cache/layout-action/converted/layout-action-publaynet`.

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --package layout-action
uv run --package layout-action python
```

Then generate two document layouts from scratch, and one from a list of labels:

```python
import torch

from layout_action import LayoutActionPipeline

path = ".cache/layout-action/converted/layout-action-publaynet"
# After Hub publication: from_pretrained("creative-graphic-design/layout-action-publaynet")
pipe = LayoutActionPipeline.from_pretrained(path)

out = pipe(batch_size=2, condition_type="unconditional", seed=42)
print(out.bbox.shape)

# One title, two text blocks and a figure.
labels = torch.tensor([[1, 0, 0, 4]])
out = pipe(condition_type="label", labels=labels, seed=42)
print([out.id2label[int(i)] for i in out.labels[out.mask]])
```

The first call returns boxes of shape `(2, 9, 4)`. Skip the entries where `out.mask` is `False`.

## Training Details

### Training Data

The authors trained separate checkpoints on RICO with 13 label types ([dataset](https://huggingface.co/datasets/creative-graphic-design/Rico)), PubLayNet ([dataset](https://huggingface.co/datasets/creative-graphic-design/PubLayNet)) and InfoPPT, a slide dataset. The [original README](https://github.com/BERYLSHEEP/LayoutActionProject/blob/5f92caf128d9aa6d5a4f10b3a31fa8af7e02e7c1/README.md) says that the InfoPPT resources will be released after the dataset's author makes them public.

### Training Procedure

The authors trained the model to predict the next action token. This package has no training code.

## Evaluation

The converted RICO13 and PubLayNet models give exactly the same results as the original code in every case compared. Layout quality was not measured here; see the paper for the authors' evaluation.

### Parity Results

Each model was run in its three generation modes, starting from made-up layouts because the authors did not release the preprocessed data. Sampling used the five most likely tokens at each step and seed 42, on one GPU.

| What was compared                                        | Cases | Result    |
| -------------------------------------------------------- | ----: | --------- |
| Weights converted with none missing or unused            |     2 | passed    |
| Raw scores for a fixed input                             |     6 | identical |
| Sampled tokens                                           |     6 | identical |
| Labels kept in `label` mode                              |     2 | identical |
| Boxes, labels and mask decoded from those sampled tokens |     6 | identical |

The comparison calls the model directly. When you pass `seed`, the pipeline draws its random numbers on the CPU, so the same seed does not give the layouts that the original code samples on a GPU.

## Reproducibility

[REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-action/REPRODUCING.md) has the commands to convert the checkpoints and compare them with the original code.

## License

This package's code is licensed under Apache-2.0. The original LayoutAction repository has no license for its own code or weights, so the terms for using the converted weights are unclear.

## Citation

```bibtex
@inproceedings{layoutaction2023,
  title = {Layout Generation as Intermediate Action Sequence Prediction},
  author = {Yang, Huiting and Huang, Danqing and Lin, Chin-Yew and He, Shengfeng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2023}
}
```

<!-- --8<-- [end:card] -->
