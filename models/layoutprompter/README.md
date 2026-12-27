---
language:
  - en
license: "mit"
library_name: "pydantic-ai"
pipeline_tag: "other"
tags:
  - "layoutprompter"
  - "layout-generation"
  - "neurips-2023"
datasets:
  - "creative-graphic-design/PubLayNet"
  - "creative-graphic-design/Rico"
  - "PosterLayout"
---

<!-- --8<-- [start:card] -->

# Model Card for LayoutPrompter

[![arXiv](https://img.shields.io/static/v1?label=arXiv&message=2311.06495&color=b31b1b&style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2311.06495)
![venue](https://img.shields.io/static/v1?label=venue&message=NeurIPS+2023&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=MIT&color=green&style=flat-square&logo=opensourceinitiative&logoColor=white)
![base](https://img.shields.io/static/v1?label=base&message=pydantic-ai&color=blue&style=flat-square&logo=pydantic&logoColor=white)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=PubLayNet&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/PubLayNet)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=RICO25&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/Rico)
![dataset](https://img.shields.io/static/v1?label=dataset&message=PosterLayout&color=informational&style=flat-square)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=bit-exact&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=n%2Fa&color=lightgrey&style=flat-square)

LayoutPrompter (NeurIPS 2023) generates graphic layouts by asking a large language model to complete a few-shot prompt. For each request it picks the most similar example layouts, writes them into the prompt with your constraints, and reads the answer back as boxes and labels. Nothing is trained, so there are no weights to download. You supply the language model through [`🤖pydantic-ai`](https://ai.pydantic.dev/).

## Model Details

### Model Description

You give LayoutPrompter a pool of example layouts and one test record that holds your constraints. It ranks the examples by similarity to the test record, builds a prompt from the best ones, and asks the language model for a list of labeled boxes.

The result has the repository's [common output fields](https://github.com/creative-graphic-design/design-generators/blob/main/docs/conventions.md#public-outputs): normalized center `xywh` boxes, labels, a mask, and `id2label`.

- **Developed by:** Jiawei Lin et al.
- **Shared by:** creative-graphic-design.
- **Model type:** content-agnostic; task: task-agnostic; conditioning: label, label_size, completion, refinement, text, relation.
- **Language(s) (NLP):** English prompts.
- **License:** MIT.

### Model Sources

- **Repository:** [Microsoft LayoutGeneration LayoutPrompter](https://github.com/microsoft/LayoutGeneration/tree/main/LayoutPrompter)
- **Paper:** [arXiv 2311.06495](https://arxiv.org/abs/2311.06495)

## Supported Checkpoints

There is no learned checkpoint and no Hub repository. `save_pretrained` writes the prompt settings to `layoutprompter_config.json`, and `from_pretrained` reads them back. The language model is not saved, so pass it again when you load.

## Uses

### Direct Use

Use LayoutPrompter to try layout generation on documents, mobile screens, posters, or web pages when you have example layouts but no trained model.

Set `condition_type` in `LayoutPrompterConfig`. It decides which fields the new request and the example records need.

| `condition_type` | What you ask for                              | New request needs                          | Each example needs                                            |
| ---------------- | --------------------------------------------- | ------------------------------------------ | ------------------------------------------------------------- |
| `label`          | A layout with the given element types         | `labels`                                   | `labels`, `discrete_gold_bboxes`                              |
| `label_size`     | A layout with the given types and sizes       | `labels`, `bboxes`, `discrete_gold_bboxes` | `labels`, `bboxes`, `discrete_gold_bboxes`                    |
| `relation`       | A layout that follows pairwise relations      | `labels`, `relations`                      | `labels`, `relations`, `discrete_gold_bboxes`                 |
| `completion`     | The rest of a layout, given its first element | `labels`, `bboxes`, `discrete_bboxes`      | `labels`, `bboxes`, `discrete_bboxes`, `discrete_gold_bboxes` |
| `refinement`     | A cleaner version of a noisy layout           | `labels`, `bboxes`, `discrete_bboxes`      | `labels`, `bboxes`, `discrete_bboxes`, `discrete_gold_bboxes` |
| `text`           | A layout that matches a description           | `text`, `embedding`                        | `labels`, `text`, `embedding`, `discrete_gold_bboxes`         |

The box fields have different roles:

- `bboxes` is used to pick similar examples.
- `discrete_gold_bboxes` holds the correct boxes of an example. In a `label_size` request, it holds the sizes you want.
- `discrete_bboxes` holds the partial or noisy boxes shown to the language model.

Each row of `relations` is `[label_b, index_b, label_a, index_a, relation]` and means "A relation B". The index is the position of the element in `labels`, and a negative label stands for the canvas. The relation is a number from 0 to 7: smaller, equal, larger, top, center, bottom, left, right. If you leave out `relations`, the prompt has no relations and you get no error.

For `text`, compute `embedding` from the description with a text encoder of your choice. LayoutPrompter compares embeddings to pick examples.

Choose the language model with `LayoutPrompterConfig(model=...)`, which takes any `pydantic-ai` model. Without it, the agent reads `LAYOUTPROMPTER_MODEL`, then `PYDANTIC_AI_MODEL`, and then uses `openai:gpt-4o-mini`. Set the API key that your provider needs, such as `OPENAI_API_KEY`.

### Downstream Use

The boxes and labels can feed a renderer, a design tool, or a layout evaluation script.

### Out-of-Scope Use

LayoutPrompter returns boxes, not images. It cannot run without a language model. The paper also covers poster layouts that avoid the salient parts of an image, but this agent has no `condition_type` for that task.

## Bias, Risks, and Limitations

- Layout quality depends on the language model and on the example layouts you provide. This package has no quality measurements for any model.
- The original code reads boxes from free text. This agent asks the model for structured elements instead, so its results can differ from the paper even with the same prompt.
- The original code can rank several generated layouts. This agent returns one layout per request and has no ranking step.
- Labels must come from the vocabulary of the selected dataset: `publaynet`, `rico`, `posterlayout`, or `webui`.

### Recommendations

Test a few prompts with your chosen model and check the layouts by eye before you process a large batch. Set `seed` in the config if you need the same examples to be picked and ordered each time.

## How to Get Started with the Model

Install the package and its shared library:

```bash
pip install \
  "laygen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen" \
  "layoutprompter @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/layoutprompter"
```

Or work from a clone. There are no learned checkpoints to download.

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --package layoutprompter
uv run --package layoutprompter python
```

This example runs offline. `TestModel` stands in for a language model and returns the element written in `custom_output_args`. Replace it with a real model to generate layouts.

```python
import numpy as np
from pydantic_ai.models.test import TestModel

from layoutprompter import LayoutPrompter, LayoutPrompterConfig

model = TestModel(custom_output_args={"elements": [{"label": "text", "bbox": {"left": 12, "top": 16, "width": 24, "height": 32}}]})
agent = LayoutPrompter(LayoutPrompterConfig(dataset="webui", model=model, shuffle=False, num_prompt=1))
agent.save_pretrained(".cache/layoutprompter/prompt-config")

train_data = [{"labels": np.asarray([0]), "bboxes": np.asarray([[8, 10, 20, 15]]), "discrete_gold_bboxes": np.asarray([[8, 10, 20, 15]])}]
test_data = {"labels": np.asarray([0]), "bboxes": np.asarray([[0, 0, 1, 1]]), "discrete_gold_bboxes": np.asarray([[0, 0, 1, 1]])}
output = agent.run_sync(train_data, test_data)
print(output.bbox.shape)
print(output.labels.tolist())
print(output.mask.tolist())
print(output.id2label[0])
```

```text
(1, 1, 4)
[[0]]
[[True]]
text
```

Input boxes are left, top, width, and height on a small canvas grid. The grid is 120x160 for PubLayNet, 90x160 for RICO25, 102x150 for PosterLayout, and 120x120 for WebUI. Labels are the integer ids of the selected dataset.

From a clone, this command sends one small synthetic request to a real model. If the model is an OpenAI model and `OPENAI_API_KEY` is not set, it prints a message and stops.

```bash
uv run --package layoutprompter models/layoutprompter/scripts/demo.py
```

## Training Details

### Training Data

There is no training data. The datasets below define the built-in label sets and canvas sizes, and you can take example layouts from them. The original authors provide their processed copies in [KyleLin/LayoutPrompter](https://huggingface.co/datasets/KyleLin/LayoutPrompter).

| Dataset      | Dataset ID                                                                                               | Layout type    |
| ------------ | -------------------------------------------------------------------------------------------------------- | -------------- |
| PubLayNet    | [`creative-graphic-design/PubLayNet`](https://huggingface.co/datasets/creative-graphic-design/PubLayNet) | documents      |
| RICO25       | [`creative-graphic-design/Rico`](https://huggingface.co/datasets/creative-graphic-design/Rico)           | mobile screens |
| PosterLayout | authors' copy                                                                                            | posters        |
| WebUI        | authors' copy                                                                                            | web pages      |

### Training Procedure

None. The method only builds prompts for an existing language model.

## Evaluation

### Parity Results

Prompt building, example selection, and answer parsing match the original code exactly on one small `label` request for WebUI. The comparison does not call a language model and does not measure layout quality. The other conditions, the other datasets, and the `html` prompt format were not compared.

| Check              |                 Cases | Criterion         | Result |
| ------------------ | --------------------: | ----------------- | ------ |
| Prompt text        |              1 prompt | exact byte match  | pass   |
| Selected examples  |                 2 ids | exact id match    | pass   |
| Parsed answer text | 1 answer with 2 boxes | exact value match | pass   |

## Reproducibility

[REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layoutprompter/REPRODUCING.md) has the commands that repeat this comparison. They run on a CPU and need no API key.

## License

The package code is Apache-2.0. The original Microsoft LayoutGeneration code is MIT. Datasets and language model outputs have their own terms.

## Citation

```bibtex
@inproceedings{lin2023layoutprompter,
  title = {LayoutPrompter: Awaken the Design Ability of Large Language Models},
  author = {Lin, Jiawei and Guo, Jiaqi and Sun, Shizhao and Yang, Zijiang and Lou, Jian-Guang and Zhang, Dongmei},
  booktitle = {Advances in Neural Information Processing Systems},
  year = {2023}
}
```

<!-- --8<-- [end:card] -->
