---
language:
  - en
license: "other"
license_name: "upstream-license-review-needed"
license_link: "https://github.com/PosterLLaVA/PosterLLaVA"
library_name: "transformers"
pipeline_tag: "other"
tags:
  - "posterllava"
  - "layout-generation"
  - "poster-generation"
  - "llava"
datasets:
  - ad-banner
  - CGL
  - PosterLayout
  - QB-Poster
model-index:
  - name: PosterLLaVA
    results:
      - task:
          type: other
          name: Content-image layout generation
        dataset:
          type: QB-Poster
          name: QB-Poster
          split: vendor parity fixture
        metrics:
          - type: vendor-parity
            value: not-run
            name: Vendor parity
---

<!-- --8<-- [start:card] -->

# Model Card for PosterLLaVA

[![arXiv](https://img.shields.io/static/v1?label=arXiv&message=2406.02884&color=b31b1b&style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2406.02884)
![venue](https://img.shields.io/static/v1?label=venue&message=IEEE+TMM+2024&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=review-needed&color=yellow&style=flat-square)
![base](https://img.shields.io/static/v1?label=base&message=transformers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
![dataset](https://img.shields.io/static/v1?label=dataset&message=Ad+Banner&color=informational&style=flat-square)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=CGL&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/CGL-Dataset)
![dataset](https://img.shields.io/static/v1?label=dataset&message=PosterLayout&color=informational&style=flat-square)
![dataset](https://img.shields.io/static/v1?label=dataset&message=QB-Poster&color=informational&style=flat-square)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=cpu-contract&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=n/a&color=lightgrey&style=flat-square)

PosterLLaVA places elements such as headlines and logos on a poster background. It is a 13B vision-language model based on LLaVA 1.5. It looks at the background image and answers with a JSON list of labels and boxes.

This package writes PosterLLaVA prompts, prepares images, and reads the JSON answers. It cannot load the released weights, so use the [original repository](https://github.com/PosterLLaVA/PosterLLaVA) to generate layouts.

## Model Details

### Model Description

The prompt states how many elements to place and can include known labels, boxes, and texts. `PosterLlavaProcessor` builds this prompt and parses the answer. The result has the repository's [common output fields](https://github.com/creative-graphic-design/design-generators/blob/main/docs/conventions.md#public-outputs): normalized center `xywh` boxes, labels, a mask, and `id2label`.

- **Developed by:** Tao Yang, Yingmin Luo, Zhongang Qi, Yang Wu, Ying Shan, and Chang Wen Chen.
- **Shared by:** creative-graphic-design.
- **Model type:** content-aware; task: single-task; conditioning: none.
- **Language(s) (NLP):** English.
- **License:** unclear for the weights; the original code is CC-BY-NC-4.0.

### Model Sources

- **Paper:** [PosterLLaVa: Constructing a Unified Multi-modal Layout Generator with LLM](https://arxiv.org/abs/2406.02884)
- **Original implementation:** [PosterLLaVA repository](https://github.com/PosterLLaVA/PosterLLaVA)
- **Released weights:** [posterllava/posterllava_v0](https://huggingface.co/posterllava/posterllava_v0)

## Supported Checkpoints

No checkpoint loads with this package.

| Checkpoint                               | Status  | Notes                                                 |
| ---------------------------------------- | ------- | ----------------------------------------------------- |
| `posterllava/posterllava_v0`             | public  | Authors' weights, about 25 GiB, for the original code |
| `creative-graphic-design/posterllava-v0` | blocked | Not published because the license is unclear          |

## Uses

### Direct Use

Use `PosterLlavaProcessor` to write prompts for PosterLLaVA and to turn its JSON answers into boxes and labels.

### Downstream Use

The boxes and labels can feed a poster renderer or a layout evaluation script.

### Out-of-Scope Use

`PosterLlavaPipeline` needs a model object that you supply. It has been tested only with stand-in models, so do not expect it to run the released weights.

The method returns boxes, not finished posters. It does not write text, and it does not check whether text on the image is readable.

## Bias, Risks, and Limitations

- The authors saved the weights for their own version of LLaVA. The [`🤗transformers`](https://huggingface.co/docs/transformers/index) version used here does not accept that model type as a language model.
- Boxes can overlap or cover important parts of the image.
- The model may use any label word. The processor numbers the labels it finds in each answer.
- The Hugging Face page of the weights says Apache-2.0, but the original repository says CC-BY-NC-4.0, which forbids commercial use.

### Recommendations

Ask the authors which license applies before you use the weights commercially. Look at each layout before you use it.

## How to Get Started with the Model

Install the package and its two shared libraries:

```bash
pip install \
  "laygen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen" \
  "posgen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/posgen" \
  "posterllava @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/posterllava"
```

This example needs no weights. It writes a prompt for two elements, then parses a sample answer. The model gives boxes as left, top, right, and bottom.

```python
from posterllava import PosterLlavaConfig, PosterLlavaProcessor

config = PosterLlavaConfig(dataset_name="ad_banner")
processor = PosterLlavaProcessor.from_config(dataset_name=config.dataset_name)

prompt = processor.build_prompt(num_elements=2, canvas_size=(320, 180))
layout = processor.decode_layout("[{'label': 'headline', 'box': [0.2, 0.3, 0.8, 0.9]}]")

print("place 2 foreground elements" in prompt)
print(layout.bbox)
print(layout.id2label)
```

It prints:

```text
True
tensor([[[0.5000, 0.6000, 0.6000, 0.6000]]])
{0: 'headline'}
```

## Training Details

### Training Data

The authors fine-tuned LLaVA 1.5 on about 71,000 layouts. The counts come from the [original README](https://github.com/PosterLLaVA/PosterLLaVA).

| Data                 | Layouts | Type                                     |
| -------------------- | ------: | ---------------------------------------- |
| Ad Banner            |      7k | banners                                  |
| CGL and PosterLayout |     60k | commercial posters with text constraints |
| QB-Poster            |      4k | social media posters                     |

### Training Procedure

This package has no training code. The original repository has the training scripts.

## Evaluation

### Parity Results

Prompts, token positions, image preparation, and JSON parsing match the original code exactly on small test inputs. The package has not generated layouts with the released model, so generation was not compared.

| Check               | Cases | Criterion                                      | Result                                       |
| ------------------- | ----: | ---------------------------------------------- | -------------------------------------------- |
| Prompt text         |     2 | same text as the original conversation formats | 2/2 in the vendor-parity CPU comparison      |
| Prompt token ids    |     1 | same ids and image position, toy tokenizer     | 1/1                                          |
| Image preprocessing |     1 | same tensor, 4x2 test image                    | 1/1                                          |
| JSON parser         |     3 | same objects as the original parser            | 3/3                                          |
| Original answers    |   513 | the package can read each saved layout         | 492 read; 21 had no layout from the original |

For the last row, the original code generated one answer for each QB-Poster validation image. The package only parsed those answers.

## Reproducibility

[REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/posterllava/REPRODUCING.md) has the commands to run the original model on one GPU and to repeat these checks.

## License

The package code is Apache-2.0. The original repository is CC-BY-NC-4.0. The [limitations](#bias-risks-and-limitations) describe the conflict about the weights.

## Citation

```bibtex
@misc{yang2024posterllava,
  title = {PosterLLaVa: Constructing a Unified Multi-modal Layout Generator with LLM},
  author = {Tao Yang and Yingmin Luo and Zhongang Qi and Yang Wu and Ying Shan and Chang Wen Chen},
  year = {2024},
  eprint = {2406.02884},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = "https://arxiv.org/abs/2406.02884"
}
```

<!-- --8<-- [end:card] -->
