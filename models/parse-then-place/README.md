---
language:
  - en
license: "mit"
library_name: "transformers"
pipeline_tag: "other"
tags:
  - "parse-then-place"
  - "layout-generation"
datasets:
  - "creative-graphic-design/Rico"
  - "Web"
model-index:
  - name: "Parse-Then-Place"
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

# Model Card for Parse-Then-Place

[![arXiv](https://img.shields.io/static/v1?label=arXiv&message=2308.12700&color=b31b1b&style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2308.12700)
![venue](https://img.shields.io/static/v1?label=venue&message=ICCV+2023&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=MIT&color=green&style=flat-square&logo=opensourceinitiative&logoColor=white)
![base](https://img.shields.io/static/v1?label=base&message=transformers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=RICO25&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/Rico)
![dataset](https://img.shields.io/static/v1?label=dataset&message=Web&color=informational&style=flat-square)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=bit-exact&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=not-published&color=orange&style=flat-square&logo=huggingface&logoColor=white)

Parse-Then-Place (ICCV 2023) turns a text description of a mobile screen or web page into a layout. It works in two stages. A semantic parser turns the description into layout constraints, and a placement model turns the constraints into boxes. Both stages are T5 models, and this package loads them with [`🤗transformers`](https://huggingface.co/docs/transformers/index).

In this package, only the placement stage has been checked. Going straight from a description to a layout is incomplete, as [Limitations](#bias-risks-and-limitations) explains.

## Model Details

### Model Description

The placement model reads constraints as text and writes each element as `label left top width height`. By default it samples five layouts per input, and the pipeline returns the first.

The result has the repository's [common output fields](https://github.com/creative-graphic-design/design-generators/blob/main/docs/conventions.md#public-outputs): normalized center `xywh` boxes, labels, a mask, and `id2label`. The label ids follow the RICO or Web vocabulary of the checkpoint.

- **Developed by:** Jiawei Lin et al.
- **Shared by:** creative-graphic-design.
- **Model type:** content-agnostic; task: single-task; conditioning: text.
- **Language(s) (NLP):** English descriptions.
- **License:** MIT.

### Model Sources

- **Repository:** [Microsoft LayoutGeneration Parse-Then-Place](https://github.com/microsoft/LayoutGeneration/tree/main/Parse-Then-Place)
- **Paper:** [arXiv 2308.12700](https://arxiv.org/abs/2308.12700)
- **Released weights:** [KyleLin/Parse-Then-Place](https://huggingface.co/datasets/KyleLin/Parse-Then-Place)

## Supported Checkpoints

The converted weights are not on the Hub yet, so you convert the authors' files yourself. The guide covers the RICO finetune checkpoint. The other three have not been checked.

"Pretrain" checkpoints were trained on unlabeled layouts. "Finetune" checkpoints were then trained on layouts paired with descriptions.

| Checkpoint    | Hub ID                                                                                                                                    | Status        |
| ------------- | ----------------------------------------------------------------------------------------------------------------------------------------- | ------------- |
| RICO finetune | [`creative-graphic-design/parse-then-place-rico-finetune`](https://huggingface.co/creative-graphic-design/parse-then-place-rico-finetune) | not-published |
| RICO pretrain | [`creative-graphic-design/parse-then-place-rico-pretrain`](https://huggingface.co/creative-graphic-design/parse-then-place-rico-pretrain) | not-published |
| Web finetune  | [`creative-graphic-design/parse-then-place-web-finetune`](https://huggingface.co/creative-graphic-design/parse-then-place-web-finetune)   | not-published |
| Web pretrain  | [`creative-graphic-design/parse-then-place-web-pretrain`](https://huggingface.co/creative-graphic-design/parse-then-place-web-pretrain)   | not-published |

## Uses

### Direct Use

Use this package to run the placement model on layout constraints, such as the `execution` texts in the authors' test files. The [last example](#how-to-get-started-with-the-model) shows how.

Calling the pipeline directly accepts two other kinds of input:

- `prompt` takes a description and runs both stages. Read the limitations before you rely on the result.
- `layout_text` takes text that the placement model has already written and converts it to boxes. It uses no model.

Only `condition_type="text"` works. Every other condition raises `NotImplementedError`.

### Downstream Use

The boxes and labels can feed a wireframe renderer, a design tool, or a layout evaluation script.

### Out-of-Scope Use

The model knows mobile screens and web pages. It does not look at images, so it cannot place text around the content of a picture. It returns boxes, not finished screens.

## Bias, Risks, and Limitations

The path from a description to a layout does not yet match the original project, for two reasons:

- The authors' parser adds adapter layers to T5. The converter uses a plain T5 without these layers and skips every weight whose name it does not know, without a warning. It may skip the other parser weights too, as explained below.
- The original project translates the parser output into constraints before the placement stage. This package passes the parser output on unchanged.

The original code keeps T5 inside a wrapper, so it saves names that start with `model.`, such as `model.shared.weight`. The converter loads the file into a plain T5, which accepts only names without that prefix, such as `shared.weight`. It does not remove the prefix. Weights that are skipped keep the values of the base T5 model. The names in the authors' real file were not checked, so the number of weights that load is unknown.

Results from `prompt` have not been compared with the original code, so do not use them to judge the method.

When you use `prompt`, `seed` and `generator` stop the call with an error. Call `torch.manual_seed()` first instead.

The placement model reflects the screens and pages in RICO and WebUI and can only use their labels.

### Recommendations

To reproduce the paper's text-to-layout results, run the original project. Use this package when you already have the constraint text.

## How to Get Started with the Model

Install the package and its shared library:

```bash
pip install \
  "laygen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen" \
  "parse-then-place @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/parse-then-place"
```

This example needs no weights. It converts one line of layout text into a box. The numbers are left, top, width, and height on the 144x256 RICO canvas.

```python
from parse_then_place import ParseThenPlaceConfig, ParseThenPlacePipeline, ParseThenPlaceProcessor

pipe = ParseThenPlacePipeline(
    config=ParseThenPlaceConfig(dataset_name="rico"),
    processor=ParseThenPlaceProcessor.from_config(dataset_name="rico"),
)
out = pipe(layout_text="text 0 0 10 20")

print(out.bbox.shape)
print(out.labels.tolist())
print(out.mask.tolist())
print(out.id2label[0])
```

```text
torch.Size([1, 1, 4])
[[4]]
[[True]]
text button
```

To load the released models, work from a clone and follow [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/parse-then-place/REPRODUCING.md) up to the conversion step. It writes the models to `.cache/parse-then-place/converted/rico-finetune`.

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --package parse-then-place
uv run --package parse-then-place python
```

This example takes the constraints of the first test screen, samples five layouts, and prints the boxes of each one:

```python
import json
from pathlib import Path

import torch

from parse_then_place import ParseThenPlacePipeline

path = ".cache/parse-then-place/converted/rico-finetune"
# After Hub publication: from_pretrained("creative-graphic-design/parse-then-place-rico-finetune")
pipe = ParseThenPlacePipeline.from_pretrained(path, local_files_only=True)

assets = Path(".cache") / "parse-then-place" / "assets"
test_file = assets / "data" / "rico" / "stage2" / "finetune" / "test.json"
constraints = str(json.loads(test_file.read_text())[0]["execution"])

torch.manual_seed(42)
inputs = pipe.processor.encode_placement_inputs([constraints])
token_ids = pipe.place(inputs["input_ids"], attention_mask=inputs["attention_mask"])
layouts = pipe.processor.decode_layout_sequences(token_ids, batch_size=1, num_return_sequences=5)
for text in layouts[0]:
    print(pipe(layout_text=text).bbox)
```

## Training Details

### Training Data

The authors trained separate models on mobile screens and web pages. Their processed files are in [KyleLin/Parse-Then-Place](https://huggingface.co/datasets/KyleLin/Parse-Then-Place).

| Dataset | Dataset ID                                                                                     | Layout type    |
| ------- | ---------------------------------------------------------------------------------------------- | -------------- |
| RICO25  | [`creative-graphic-design/Rico`](https://huggingface.co/datasets/creative-graphic-design/Rico) | mobile screens |
| WebUI   | authors' copy                                                                                  | web pages      |

### Training Procedure

This package has no training code. To train the model, use the original repository.

## Evaluation

### Parity Results

For one RICO test example, the package's placement stage generates the same five layouts as a direct call to the authors' checkpoint through `transformers`. The settings were copied from the original trainer, but the original project's code was not executed. The parser stage was not compared, and layout quality was not measured.

| Check                                |     Cases | Criterion          | Result |
| ------------------------------------ | --------: | ------------------ | ------ |
| Placement token ids, RICO finetune   | 5 samples | exact id match     | 5/5    |
| Placement layout text, RICO finetune | 5 samples | exact string match | 5/5    |

Both sides load the authors' checkpoint files. The converted copy was loaded but not compared.

## Reproducibility

[REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/parse-then-place/REPRODUCING.md) has the commands to download and convert the released weights, load them, and repeat this comparison on one GPU.

## License

The package code is Apache-2.0. The original implementation is MIT.

## Citation

```bibtex
@InProceedings{lin2023parse,
  title={A Parse-Then-Place Approach for Generating Graphic Layouts from Textual Descriptions},
  author={Lin, Jiawei and Guo, Jiaqi and Sun, Shizhao and Xu, Weijiang and Liu, Ting and Lou, Jian-Guang and Zhang, Dongmei},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year={2023}
}
```

<!-- --8<-- [end:card] -->
