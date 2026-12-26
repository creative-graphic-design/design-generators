---
language:
  - en
license: "apache-2.0"
library_name: "pydantic-ai"
pipeline_tag: "other"
tags:
  - "postero"
  - "layout-generation"
  - "content-aware-layout-generation"
  - "cvpr-2025"
datasets:
  - "creative-graphic-design/PKU-PosterLayout"
  - "creative-graphic-design/CGL-Dataset"
---

<!-- --8<-- [start:card] -->

# Model Card for PosterO

[![paper](https://img.shields.io/static/v1?label=paper&message=CVPR+2025&color=blue&style=flat-square)](https://openaccess.thecvf.com/content/CVPR2025/html/Hsu_PosterO_Structuring_Layout_Trees_to_Enable_Language_Models_in_Generalized_CVPR_2025_paper.html)
![venue](https://img.shields.io/static/v1?label=venue&message=CVPR+2025&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=Apache-2.0&color=green&style=flat-square&logo=apache&logoColor=white)
![base](https://img.shields.io/static/v1?label=base&message=pydantic-ai&color=blue&style=flat-square&logo=pydantic&logoColor=white)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=PKU&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/PKU-PosterLayout)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=CGL&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/CGL-Dataset)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=bit-exact&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=n%2Fa&color=lightgrey&style=flat-square)

PosterO (CVPR 2025) places text, logos, and other elements on a poster background with a large language model (LLM). It shows the LLM a few similar posters, written as SVG code, and asks for a new layout in the same form.

This package is an agent built on [`🤖pydantic-ai`](https://ai.pydantic.dev/). It selects the examples, writes the prompt, calls the LLM you choose, and turns the SVG answer into boxes. It does not read images. You describe the empty areas of the background yourself.

## Model Details

### Model Description

Each poster is a `PosterORecord` with the empty areas of the background and, for examples, the boxes and labels of its layout. Examples can be ranked by image features, labels, or empty areas, or in random order. Ranking by image features is the default. You compute the features yourself. Without them, the package ranks by labels and gives no warning.

The result has the repository's [common output fields](https://github.com/creative-graphic-design/design-generators/blob/main/docs/conventions.md#public-outputs): normalized center `xywh` boxes, labels, a mask, and `id2label`.

- **Developed by:** HsiaoYuan Hsu and Yuxin Peng.
- **Shared by:** creative-graphic-design.
- **Model type:** content-aware; task: single-task; conditioning: retrieval.
- **Language(s) (NLP):** English prompts.
- **License:** Apache-2.0 for this package; the original repository states no license.

### Model Sources

- **Paper:** [PosterO: Structuring Layout Trees to Enable Language Models in Generalized Content-Aware Layout Generation](https://openaccess.thecvf.com/content/CVPR2025/html/Hsu_PosterO_Structuring_Layout_Trees_to_Enable_Language_Models_in_Generalized_CVPR_2025_paper.html)
- **Original implementation:** [PosterO-CVPR2025](https://github.com/theKinsley/PosterO-CVPR2025)

## Supported Checkpoints

There are no weights to download. The original project uses existing LLMs such as Llama 3.1 8B. `save_pretrained()` writes the prompt and parser settings to `postero_config.json`.

## Uses

### Direct Use

Use the agent when you have posters with known layouts and want a layout for a new background. You need:

- an LLM, passed as `model=` or set in the `POSTERO_MODEL` or `PYDANTIC_AI_MODEL` environment variable
- records of the example posters
- a record of the new poster with its empty areas
- the labels to place, given as `labels` or as elements of the new record

Set `n_valid_layouts=1` to get one layout from the first valid answer. The [limitations](#bias-risks-and-limitations) explain why.

### Downstream Use

The boxes and labels can feed a poster renderer or a layout evaluation script.

### Out-of-Scope Use

The agent does not draw posters or find empty areas in an image. The original repository has a separate model that finds them. This package reads only rectangles, so it does not cover the paper's layouts with other shapes.

## Bias, Risks, and Limitations

- With the default settings, one call can return a mix of several layouts. The agent asks the LLM again until it has at least 10 boxes in total or has made 10 calls. It skips answers it cannot use, such as text without an SVG. It returns all boxes together, so you can get more or fewer than 10.
- If no answer can be used, the agent raises `RuntimeError`. If an answer contains an SVG with broken XML, the call stops at once with `xml.etree.ElementTree.ParseError`, without asking again. Catch both.
- `bbox`, `mask`, and `num_elements` are accepted but ignored.
- Each call handles one poster. The canvas size must match the configuration, which is 513x750 by default.
- Layout quality depends on the LLM and on the examples.

### Recommendations

Try the prompt with `build_prompt()` before you pay for LLM calls. Look at each layout before you use it.

## How to Get Started with the Model

Install the package and its two shared libraries:

```bash
pip install \
  "laygen[agents] @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen" \
  "posgen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/posgen" \
  "postero @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/postero"
```

PosterO has no learned checkpoints, so this example runs right after installation, without a network connection. A stand-in model returns a fixed answer, so it shows the data flow and not a real layout. To generate layouts, replace `model` with the [name of a real one](https://ai.pydantic.dev/models/overview/).

```python
from pydantic_ai.models.test import TestModel

from postero import PosterOAgent, PosterOConfig
from postero.vendor_parity import fixture_records

model = TestModel(
    custom_output_args={
        "text": '<svg><rect data-label="text_1" x="10" y="20" width="30" height="40"/></svg>'
    }
)
agent = PosterOAgent(model=model, config=PosterOConfig(sample_size=1, n_valid_layouts=1))
query, candidates = fixture_records()
output = agent(query_record=query, candidate_records=candidates)

print(output.bbox)
print(output.labels)
print(output.id2label)
```

It prints:

```text
tensor([[[0.0487, 0.0533, 0.0585, 0.0533]]])
tensor([[1]])
{1: 'text', 2: 'logo', 3: 'underlay'}
```

`fixture_records()` returns one new poster and two example posters. Print them to see the record format.

To work from a clone:

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --package postero
uv run --package postero models/postero/scripts/demo_postero.py
```

## Training Details

### Training Data

Nothing is trained. The paper takes its example posters from [PKU-PosterLayout](https://huggingface.co/datasets/creative-graphic-design/PKU-PosterLayout) and [CGL](https://huggingface.co/datasets/creative-graphic-design/CGL-Dataset). This package has the label names of both datasets but does not load them.

### Training Procedure

There is no training step.

## Evaluation

### Parity Results

On one small made-up case, the package writes the same prompt, picks the same example, and reads the same box as the original code. Layouts from a real LLM were not compared.

| Check             |     Cases | Criterion                                   | Result |
| ----------------- | --------: | ------------------------------------------- | ------ |
| Prompt text       |  1 prompt | same text                                   | 1/1    |
| Example selection |  1 poster | same example chosen                         | 1/1    |
| SVG parser        |  1 answer | same label and pixel box                    | 1/1    |
| Retry             | 1 failure | same number of LLM calls after a bad answer | 1/1    |

The case ranks examples by label and uses the flat prompt form. The default settings, which rank by features and use the nested form, were not compared.

## Reproducibility

[REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/postero/REPRODUCING.md) has the commands to repeat this comparison without an LLM account.

## License

The package code is Apache-2.0. The original repository has no license file, so check with the authors before you reuse their code.

## Citation

```bibtex
@inproceedings{hsu2025postero,
  title = {PosterO: Structuring Layout Trees to Enable Language Models in Generalized Content-Aware Layout Generation},
  author = {Hsu, HsiaoYuan and Peng, Yuxin},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year = {2025}
}
```

<!-- --8<-- [end:card] -->
