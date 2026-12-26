---
language:
  - en
license: "mit"
library_name: "pydantic-ai"
pipeline_tag: "other"
tags:
  - "layout-gpt"
  - "layout-generation"
  - "neurips-2023"
datasets:
  - "NSR-1K"
---

<!-- --8<-- [start:card] -->

# Model Card for LayoutGPT

[![arXiv](https://img.shields.io/static/v1?label=arXiv&message=2305.15393&color=b31b1b&style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2305.15393)
![venue](https://img.shields.io/static/v1?label=venue&message=NeurIPS+2023&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=MIT&color=green&style=flat-square&logo=opensourceinitiative&logoColor=white)
![base](https://img.shields.io/static/v1?label=base&message=pydantic-ai&color=blue&style=flat-square&logo=pydantic&logoColor=white)
![dataset](https://img.shields.io/static/v1?label=dataset&message=NSR-1K&color=informational&style=flat-square)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=bit-exact&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=n%2Fa&color=lightgrey&style=flat-square)

LayoutGPT (NeurIPS 2023) plans where objects go in a scene from a sentence such as "there is one clock in the image". It shows a large language model a few example scenes written as CSS and asks it to continue with a layout for your sentence. Nothing is trained, so there are no weights to download. You supply the language model through [`🤖pydantic-ai`](https://ai.pydantic.dev/).

## Model Details

### Model Description

LayoutGPT writes each example as a caption followed by lines like `clock {height: 32px; width: 32px; top: 16px; left: 16px; }`. The language model answers in the same form, and the package turns each line into a labeled box.

The result has the repository's [common output fields](https://github.com/creative-graphic-design/design-generators/blob/main/docs/conventions.md#public-outputs): normalized center `xywh` boxes, labels, a mask, and `id2label`. Labels are free text, so the ids in `id2label` are assigned separately for each request.

- **Developed by:** Weixi Feng et al.
- **Shared by:** creative-graphic-design.
- **Model type:** content-agnostic; task: task-agnostic; conditioning: unconditional, text.
- **Language(s) (NLP):** English prompts.
- **License:** MIT.

### Model Sources

- **Repository:** [LayoutGPT repository](https://github.com/UCSB-AI/LayoutGPT)
- **Paper:** [arXiv 2305.15393](https://arxiv.org/abs/2305.15393)

## Supported Checkpoints

There is no learned checkpoint and no Hub repository. `save_pretrained` writes the prompt settings to `layout_gpt_config.json`, and `from_pretrained` reads them back. The language model is not saved, so pass it again when you load.

## Uses

### Direct Use

Use LayoutGPT to turn a scene description into object boxes, for example as input for an image generator that accepts boxes.

You need example scenes. The authors' NSR-1K files work directly with `load_nsr_examples`. Set `setting` to `counting` for scenes that specify how many objects appear, or to `spatial` for scenes that place one object relative to another.

There are two ways to pick examples:

- `k-similar`, the default, picks the examples closest to your sentence. You must pass a function that embeds the sentence and the embeddings of all examples. The original code compares CLIP text features of the sentence with CLIP image features of the examples.
- `fixed-random` picks the same shuffled examples every time and needs no embeddings.

Choose the language model with `LayoutGPTAgent(model=...)` or the `LAYOUT_GPT_MODEL` environment variable. There is no default model. Set the API key that your provider needs, such as `OPENAI_API_KEY`.

### Downstream Use

The boxes can feed a box-conditioned image generator or a layout evaluation script.

### Out-of-Scope Use

LayoutGPT returns boxes, not images. It does not look at a background image, so it is not suited to placing text on a poster. The original project also plans 3D rooms. This package can parse a 3D answer line but does not build 3D prompts.

## Bias, Risks, and Limitations

- Layout quality depends on the language model and on the example scenes. This package has no quality measurements for any model.
- The NSR-1K examples come from MSCOCO photos, so the plans follow common photo compositions.
- The canvas is always square, and each call handles one sentence.
- By default, prompt length is counted in words, not model tokens. Pass `token_counter` if your model has a tight input limit.

### Recommendations

Check the number of objects and their positions in the result. A language model can miscount or place boxes on the wrong side.

## How to Get Started with the Model

Install the package and its shared library:

```bash
pip install \
  "laygen[agents] @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen" \
  "layout-gpt @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/layout-gpt"
```

Or work from a clone. There are no learned checkpoints to download.

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --package layout-gpt
uv run --package layout-gpt python
```

This example runs offline. It saves and reloads the prompt settings, then converts a hand-written answer into the common output format. It does not call a language model.

```python
from layout_gpt import LayoutGPTAgent
from layout_gpt.schema import LayoutGPTConfig, LayoutGPTOutput, LayoutItem2D

agent = LayoutGPTAgent(config=LayoutGPTConfig(setting="counting", icl_type="fixed-random", k=0))
agent.save_pretrained(".cache/layout-gpt/prompt-config")
loaded = LayoutGPTAgent.from_pretrained(".cache/layout-gpt/prompt-config")

output = LayoutGPTOutput(
    prompt="there is one clock in the image",
    canvas_size=64,
    items=[LayoutItem2D(label="clock", left=0.25, top=0.25, width=0.5, height=0.5)],
    raw_text="clock {height: 32px; width: 32px; top: 16px; left: 16px; }",
    id2label={0: "clock"},
)
layout_output = output.to_layout_generation_output()
print(loaded.config.setting)
print(layout_output.bbox)
print(layout_output.id2label)
```

It prints:

```text
counting
tensor([[[0.5000, 0.5000, 0.5000, 0.5000]]])
{0: 'clock'}
```

To generate a layout with a real model, run the demo script from the clone. It uses `fixed-random` examples. `<model>` is a `pydantic-ai` model name such as `openai:gpt-4o-mini`.

```bash
git submodule update --init vendor/layout-gpt
uv run --package layout-gpt models/layout-gpt/scripts/demo_layout_gpt.py \
  --train-json vendor/layout-gpt/dataset/NSR-1K/counting/counting.train.json \
  --prompt "there are two dogs in the image" \
  --model "<model>"
```

## Training Details

### Training Data

There is no training data. The example scenes come from NSR-1K, which the authors built from MSCOCO images and distribute in the [LayoutGPT repository](https://github.com/UCSB-AI/LayoutGPT/tree/master/dataset/NSR-1K).

### Training Procedure

None. The method only builds prompts for an existing language model.

## Evaluation

### Parity Results

Example selection, prompt building, and answer parsing match the original code exactly on one NSR-1K counting query with three examples. The comparison does not call a language model and does not measure layout quality. The `spatial` setting was not compared.

| Check                             |    Cases | Criterion         | Result |
| --------------------------------- | -------: | ----------------- | ------ |
| Selected examples, `fixed-random` |    3 ids | exact list match  | pass   |
| Chat prompt, `fixed-random`       | 1 prompt | exact byte match  | pass   |
| Completion prompt, `fixed-random` | 1 prompt | exact byte match  | pass   |
| Selected examples, `k-similar`    |    3 ids | exact list match  | pass   |
| Completion prompt, `k-similar`    | 1 prompt | exact byte match  | pass   |
| Parsed 2D answer lines            |  3 lines | exact value match | pass   |
| Parsed 3D answer lines            |   1 line | exact value match | pass   |

The `k-similar` rows use small made-up embeddings in both programs, so they do not test CLIP.

## Reproducibility

[REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-gpt/REPRODUCING.md) has the commands that repeat this comparison. They run on a CPU and need no API key.

## License

The package code is Apache-2.0. The original LayoutGPT code is MIT. Datasets and language model outputs have their own terms.

## Citation

```bibtex
@article{feng2023layoutgpt,
  title = {LayoutGPT: Compositional Visual Planning and Generation with Large Language Models},
  author = {Feng, Weixi and Zhu, Wanrong and Fu, Tsu-Jui and Jampani, Varun and Akula, Arjun and He, Xuehai and Basu, Sugato and Wang, Xin Eric and Wang, William Yang},
  journal = {arXiv preprint arXiv:2305.15393},
  year = {2023}
}
```

<!-- --8<-- [end:card] -->
