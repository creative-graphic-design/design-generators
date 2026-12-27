---
language:
  - en
license: "other"
license_name: "upstream-license-review-needed"
license_link: "https://github.com/jaepoong/PosterLlama"
library_name: "transformers"
pipeline_tag: "other"
tags:
  - "posterllama"
  - "layout-generation"
  - "poster-generation"
datasets:
  - "creative-graphic-design/CGL-Dataset"
model-index:
  - name: "PosterLlama"
    results:
      - task:
          type: "other"
          name: "Content-aware poster layout generation"
        dataset:
          type: "creative-graphic-design/CGL-Dataset"
          name: "CGL"
        metrics:
          - type: "vendor-parity"
            value: "see Parity Results"
            name: "Vendor parity"
---

<!-- --8<-- [start:card] -->

# Model Card for PosterLlama

[![arXiv](https://img.shields.io/static/v1?label=arXiv&message=2404.00995&color=b31b1b&style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2404.00995)
![venue](https://img.shields.io/static/v1?label=venue&message=ECCV+2024&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=review-needed&color=yellow&style=flat-square)
![base](https://img.shields.io/static/v1?label=base&message=transformers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=CGL&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/CGL-Dataset)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=bit-exact&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=blocked&color=orange&style=flat-square&logo=huggingface&logoColor=white)

PosterLlama (ECCV 2024) places text, logos, and other elements on a poster background. It gives a language model the image and a text prompt, and the model answers with HTML code that contains one `<rect>` per element.

This package does not run the model yet. It builds the prompts and turns PosterLlama's HTML answers into boxes and labels. To generate layouts, use the [original repository](https://github.com/jaepoong/PosterLlama).

## Model Details

### Model Description

The original model joins an image encoder (DINOv2 by default) to a 7B language model, CodeLlama or Llama 2.

`PosterLlamaProcessor` writes the prompt text and parses the answer. The result has the repository's [common output fields](https://github.com/creative-graphic-design/design-generators/blob/main/docs/conventions.md#public-outputs): normalized center `xywh` boxes, labels, a mask, and `id2label`.

- **Developed by:** Jaejung Seol, SeoJun Kim, and Jaejun Yoo.
- **Shared by:** creative-graphic-design.
- **Model type:** content-aware; task: task-agnostic; conditioning: unconditional, label, label_size, completion, refinement.
- **Language(s) (NLP):** English prompts.
- **License:** not stated by the authors for the code or the weights.

### Model Sources

- **Paper:** [PosterLlama: Bridging Design Ability of Language Model to Content-Aware Layout Generation](https://arxiv.org/abs/2404.00995)
- **Original implementation:** [PosterLlama repository](https://github.com/jaepoong/PosterLlama)
- **Released weights:** [poong/PosterLlama](https://huggingface.co/poong/PosterLlama)

## Supported Checkpoints

No checkpoint runs with this package. The authors' weights work with their own code and also need a CodeLlama or Llama 2 model.

| Checkpoint               | Hub ID                                    | Status                                |
| ------------------------ | ----------------------------------------- | ------------------------------------- |
| Authors' weights         | `poong/PosterLlama`                       | public; for the original code only    |
| Version for this package | `creative-graphic-design/posterllama-cgl` | not published; redistribution blocked |

Publication is blocked because the authors' license is unknown.

## Uses

### Direct Use

Use `PosterLlamaProcessor` to write PosterLlama prompts and to read the HTML that the original model returns.

The prompt can ask the model to:

- choose everything from the image (`content_image`, the default, or `unconditional`)
- place elements with given labels (`label`) or given labels and sizes (`label_size`)
- find sizes for elements with given positions (`refinement`)

### Downstream Use

The parsed boxes and labels can feed a poster renderer or a layout evaluation script.

### Out-of-Scope Use

`PosterLlamaPipeline` cannot create a layout for your image. It ignores the image and returns a fixed text that was stored when the pipeline was saved. Without a stored text, it raises `RuntimeError`.

Conditions based on text descriptions, relations, hierarchies, or retrieved examples are not supported.

## Bias, Risks, and Limitations

- The conversion script does not convert weights. It only checks that the files exist and saves the settings and a sample answer.
- The default labels are those of the CGL dataset: logo, text, underlay, embellishment, and highlighted text.
- `completion` does not complete a partial layout. It uses the original prompt for recovering a layout, but keeps only the labels. The boxes and the `mask` you pass are not written into the prompt.
- The pipeline parses only the first answer of a batch.

### Recommendations

Check the terms of the authors' weights and of the CodeLlama or Llama 2 model before you use them.

## How to Get Started with the Model

Install the package and its two shared libraries:

```bash
pip install \
  "laygen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen" \
  "posgen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/posgen" \
  "posterllama @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/posterllama"
```

This example needs no weights. It asks for the position of one text box with a known size, then parses a sample answer.

```python
from posterllama import PosterLlamaConfig, PosterLlamaProcessor

config = PosterLlamaConfig(canvas_size=(360, 504))
processor = PosterLlamaProcessor.from_config(config)
prompt = processor.build_prompt(
    condition_type="label_size",
    labels=["text"],
    bbox=[[[0.5, 0.5, 0.3, 0.1]]],
)
layout = processor.parse_output(
    '<svg width="360" height="504"><rect data-category="text" x="10" y="20" width="100" height="40"/></svg>'
)
print(prompt)
print(layout.bbox)
```

It prints the prompt, with `<FILL_…>` marks for the values the model should choose, and the parsed box:

```text
I want to generate layout in poster design format. please generate the layout html according to the categories and size and image I provide (in html format):
###bbox html: <body> <svg width="360" height="504"> <rect data-category="text", x="<FILL_1>", y="<FILL_2>", width="108", height="50.4"/> </svg> </body> <MID>
tensor([[[0.1667, 0.0794, 0.2778, 0.0794]]])
```

## Training Details

### Training Data

| Dataset | Dataset ID                                                                                                   | Role                                |
| ------- | ------------------------------------------------------------------------------------------------------------ | ----------------------------------- |
| CGL     | [`creative-graphic-design/CGL-Dataset`](https://huggingface.co/datasets/creative-graphic-design/CGL-Dataset) | poster layouts for the second stage |

### Training Procedure

The authors trained in two stages, first on image captions and then on poster layouts. This package has no training code.

## Evaluation

### Parity Results

The prompts and the parsed boxes match the original code exactly in the cases below. Layout generation was not compared, because this package cannot generate layouts.

| Check       |       Cases | Criterion                               | Result |
| ----------- | ----------: | --------------------------------------- | ------ |
| Prompt text |   5 prompts | same bytes as the original templates    | 5/5    |
| HTML parser | 1 rectangle | same box and label as the original code | 1/1    |

The five prompts cover every condition except `content_image`, which uses the same template as `unconditional`.

## Reproducibility

[REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/posterllama/REPRODUCING.md) has the commands to repeat these comparisons on a CPU.

## License

The package code is Apache-2.0. The original repository has no license file, and the page of the released weights names no license.

## Citation

```bibtex
@inproceedings{seol2024posterllama,
  title = {PosterLlama: Bridging Design Ability of Language Model to Content-Aware Layout Generation},
  author = {Seol, Jaejung and Kim, SeoJun and Yoo, Jaejun},
  booktitle = {European Conference on Computer Vision},
  year = {2024}
}
```

<!-- --8<-- [end:card] -->
