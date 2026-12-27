---
language:
  - en
license: "apache-2.0"
library_name: "diffusers"
pipeline_tag: "text-to-image"
tags:
  - "structure-diffusion"
  - "structured-diffusion-guidance"
  - "image-generation"
  - "text-to-image"
datasets: []
base_model: CompVis/stable-diffusion-v1-4
---

<!-- --8<-- [start:card] -->

# Model Card for StructureDiffusion

[![arXiv](https://img.shields.io/static/v1?label=arXiv&message=2212.05032&color=b31b1b&style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2212.05032)
![venue](https://img.shields.io/static/v1?label=venue&message=ICLR+2023&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=Apache-2.0&color=green&style=flat-square&logo=apache&logoColor=white)
![base](https://img.shields.io/static/v1?label=base&message=diffusers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
![task](https://img.shields.io/static/v1?label=task&message=text-to-image&color=purple&style=flat-square)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=bit-exact&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=published-code-only&color=brightgreen&style=flat-square&logo=huggingface&logoColor=white)

StructureDiffusion (ICLR 2023) changes how Stable Diffusion reads a prompt, so that each color or attribute goes to the right object. For "a red car and a white sheep", it should paint the car red and the sheep white. It needs no training. This version is a [`🧨diffusers`](https://huggingface.co/docs/diffusers/index) pipeline that runs on Stable Diffusion 1.4.

## Model Details

### Model Description

StructureDiffusion first finds the noun phrases in your prompt, such as "a red car" and "a white sheep". It encodes each phrase separately, as well as the full prompt. While the image is being made, the model uses these separate encodings, which helps to keep an attribute with its own noun.

- **Developed by:** Weixi Feng et al.
- **Shared by:** creative-graphic-design.
- **Model type:** image generation; task: text-to-image; conditioning: text.
- **Language(s) (NLP):** English prompts.
- **License:** Apache-2.0 for this package. The authors' code is MIT, and the Stable Diffusion 1.4 weights are CreativeML OpenRAIL-M.

### Model Sources

- **Repository:** [weixi-feng/Structured-Diffusion-Guidance](https://github.com/weixi-feng/Structured-Diffusion-Guidance)
- **Paper:** [Training-Free Structured Diffusion Guidance for Compositional Text-to-Image Synthesis](https://arxiv.org/abs/2212.05032)
- **Base weights:** [CompVis/stable-diffusion-v1-4](https://huggingface.co/CompVis/stable-diffusion-v1-4)

## Supported Checkpoints

| Artifact                  | Hub ID                                                                                                              | Status                            |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------- | --------------------------------- |
| `diffusers` pipeline code | [`creative-graphic-design/structure-diffusion`](https://huggingface.co/creative-graphic-design/structure-diffusion) | published-code-only               |
| Stable Diffusion 1.4      | [`CompVis/stable-diffusion-v1-4`](https://huggingface.co/CompVis/stable-diffusion-v1-4)                             | published by its original authors |

## Uses

### Direct Use

Use the pipeline for English prompts that name several objects, each with its own color or attribute. The [examples](#examples) show that it helps with some seeds and not with others, so make several images and choose.

### Downstream Use

Use the images as drafts for posters, illustrations, or other design work, after checking that they show what you asked for.

### Out-of-Scope Use

The pipeline does not control where objects appear, and it does not guarantee that every object in the prompt is drawn. Do not present its images as records of real people or events.

## Bias, Risks, and Limitations

- In our examples, structured guidance is not consistently better than plain Stable Diffusion 1.4.
- Only the first sentence of a prompt is searched for noun phrases with the default parser. Prompts are also converted to lower case.
- Results carry the biases and limits of Stable Diffusion 1.4.

### Recommendations

Put all objects in one sentence. To compare two results fairly, keep the parser, scheduler, image size, seed, and number of steps the same.

## How to Get Started with the Model

Install the package, then download the English models of [Stanza](https://stanfordnlp.github.io/stanza/), the parser that finds the noun phrases:

```bash
pip install "structure-diffusion @ https://github.com/creative-graphic-design/design-generators/archive/main.zip#subdirectory=models/structure-diffusion"
python -c "import stanza; stanza.download('en', processors='tokenize,pos,constituency')"
```

There are no learned checkpoints for StructureDiffusion itself. The code below downloads the Stable Diffusion 1.4 weights and the pipeline code from the Hub. `trust_remote_code=True` lets `diffusers` run that code, so read the [pipeline files](https://huggingface.co/creative-graphic-design/structure-diffusion/tree/main) first.

```python
import torch
from diffusers import DiffusionPipeline

pipe = DiffusionPipeline.from_pretrained(
    "CompVis/stable-diffusion-v1-4",
    revision="133a221b8aa7292a167afc5127cb63fb5005638b",
    custom_pipeline="creative-graphic-design/structure-diffusion",
    torch_dtype=torch.float32,
    trust_remote_code=True,
)
pipe.to("cuda")
result = pipe(
    "A red car and a white sheep",
    parser_type="constituency",
    height=512,
    width=512,
    num_inference_steps=10,
    generator=torch.Generator(device="cpu").manual_seed(42),
)
image = result.images[0]
print("image size: {}x{}".format(image.size[0], image.size[1]))
```

```text
image size: 512x512
```

The method has three settings of its own:

| Setting               | Values                                  | Effect                                                                                    |
| --------------------- | --------------------------------------- | ----------------------------------------------------------------------------------------- |
| `parser_type`         | `constituency` (default), `scene_graph` | How noun phrases are found. `scene_graph` needs the extra install below                   |
| `conjunction`         | `False` (default), `True`               | `True` uses the phrases in a second way described in the paper; the example images use it |
| `save_attention_maps` | `False` (default), `True`               | `True` keeps the attention maps in `pipe.attention_maps`                                  |

To use `scene_graph`, install its parser and an English [spaCy](https://spacy.io/) model:

```bash
pip install "SceneGraphParser>=0.1.0"
python -m spacy download en_core_web_sm
```

To work from a clone of the repository instead:

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --package structure-diffusion
```

## Examples

These images compare plain Stable Diffusion 1.4 with StructureDiffusion on three prompts from the [paper](https://openreview.net/pdf?id=PUIqjT4rzq7). Each prompt was run with seeds 42, 0, 1, and 2, and all results are shown. Structured guidance helps with some seeds and hurts with others.

### A red car and a white sheep

StructureDiffusion shows part of a sheep at seed 0, but loses the sheep that plain Stable Diffusion draws at seed 1. Neither draws a sheep at seed 42, and both do at seed 2.

| Seed | Stable Diffusion v1.4                                                                                                                                                                                                              | StructureDiffusion                                                                                                                                                                                                            |
| ---- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 42   | ![Stable Diffusion v1.4, seed 42, A red car and a white sheep](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/structure-diffusion/stable-diffusion-v1-4-red-car-white-sheep-seed42.png) | ![StructureDiffusion, seed 42, A red car and a white sheep](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/structure-diffusion/structure-diffusion-red-car-white-sheep-seed42.png) |
| 0    | ![Stable Diffusion v1.4, seed 0, A red car and a white sheep](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/structure-diffusion/stable-diffusion-v1-4-red-car-white-sheep-seed0.png)   | ![StructureDiffusion, seed 0, A red car and a white sheep](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/structure-diffusion/structure-diffusion-red-car-white-sheep-seed0.png)   |
| 1    | ![Stable Diffusion v1.4, seed 1, A red car and a white sheep](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/structure-diffusion/stable-diffusion-v1-4-red-car-white-sheep-seed1.png)   | ![StructureDiffusion, seed 1, A red car and a white sheep](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/structure-diffusion/structure-diffusion-red-car-white-sheep-seed1.png)   |
| 2    | ![Stable Diffusion v1.4, seed 2, A red car and a white sheep](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/structure-diffusion/stable-diffusion-v1-4-red-car-white-sheep-seed2.png)   | ![StructureDiffusion, seed 2, A red car and a white sheep](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/structure-diffusion/structure-diffusion-red-car-white-sheep-seed2.png)   |

### A blue backpack and a brown elephant

At seed 42, plain Stable Diffusion shows both objects, but StructureDiffusion leaves out the elephant. Both leave out the backpack at seed 0 and the elephant at seed 1. At seed 2 both show the two objects, and the elephant is easier to see with StructureDiffusion.

| Seed | Stable Diffusion v1.4                                                                                                                                                                                                                                | StructureDiffusion                                                                                                                                                                                                                              |
| ---- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 42   | ![Stable Diffusion v1.4, seed 42, A blue backpack and a brown elephant](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/structure-diffusion/stable-diffusion-v1-4-blue-backpack-brown-elephant-seed42.png) | ![StructureDiffusion, seed 42, A blue backpack and a brown elephant](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/structure-diffusion/structure-diffusion-blue-backpack-brown-elephant-seed42.png) |
| 0    | ![Stable Diffusion v1.4, seed 0, A blue backpack and a brown elephant](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/structure-diffusion/stable-diffusion-v1-4-blue-backpack-brown-elephant-seed0.png)   | ![StructureDiffusion, seed 0, A blue backpack and a brown elephant](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/structure-diffusion/structure-diffusion-blue-backpack-brown-elephant-seed0.png)   |
| 1    | ![Stable Diffusion v1.4, seed 1, A blue backpack and a brown elephant](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/structure-diffusion/stable-diffusion-v1-4-blue-backpack-brown-elephant-seed1.png)   | ![StructureDiffusion, seed 1, A blue backpack and a brown elephant](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/structure-diffusion/structure-diffusion-blue-backpack-brown-elephant-seed1.png)   |
| 2    | ![Stable Diffusion v1.4, seed 2, A blue backpack and a brown elephant](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/structure-diffusion/stable-diffusion-v1-4-blue-backpack-brown-elephant-seed2.png)   | ![StructureDiffusion, seed 2, A blue backpack and a brown elephant](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/structure-diffusion/structure-diffusion-blue-backpack-brown-elephant-seed2.png)   |

### A green apple and a red banana

Neither shows a clear banana at seeds 42, 0, or 1. At seed 2 both show several apples and shapes that look like bananas.

| Seed | Stable Diffusion v1.4                                                                                                                                                                                                                    | StructureDiffusion                                                                                                                                                                                                                  |
| ---- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 42   | ![Stable Diffusion v1.4, seed 42, A green apple and a red banana](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/structure-diffusion/stable-diffusion-v1-4-green-apple-red-banana-seed42.png) | ![StructureDiffusion, seed 42, A green apple and a red banana](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/structure-diffusion/structure-diffusion-green-apple-red-banana-seed42.png) |
| 0    | ![Stable Diffusion v1.4, seed 0, A green apple and a red banana](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/structure-diffusion/stable-diffusion-v1-4-green-apple-red-banana-seed0.png)   | ![StructureDiffusion, seed 0, A green apple and a red banana](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/structure-diffusion/structure-diffusion-green-apple-red-banana-seed0.png)   |
| 1    | ![Stable Diffusion v1.4, seed 1, A green apple and a red banana](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/structure-diffusion/stable-diffusion-v1-4-green-apple-red-banana-seed1.png)   | ![StructureDiffusion, seed 1, A green apple and a red banana](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/structure-diffusion/structure-diffusion-green-apple-red-banana-seed1.png)   |
| 2    | ![Stable Diffusion v1.4, seed 2, A green apple and a red banana](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/structure-diffusion/stable-diffusion-v1-4-green-apple-red-banana-seed2.png)   | ![StructureDiffusion, seed 2, A green apple and a red banana](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/structure-diffusion/structure-diffusion-green-apple-red-banana-seed2.png)   |

### Make the example images

The images above were made on a CPU with 30 steps, guidance scale 7.5, 512×512 pixels, and `conjunction=True`. This script makes the same pairs on a GPU, so small differences are possible. Install the package and the parser models first.

```python
import gc
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline
from structure_diffusion import StructureDiffusionPipeline

MODEL_ID = "CompVis/stable-diffusion-v1-4"
MODEL_REVISION = "133a221b8aa7292a167afc5127cb63fb5005638b"
OUTPUT_DIR = Path("structure-diffusion-examples")
OUTPUT_DIR.mkdir(exist_ok=True)
EXAMPLES = (
    ("red-car-white-sheep", "A red car and a white sheep"),
    ("blue-backpack-brown-elephant", "A blue backpack and a brown elephant"),
    ("green-apple-red-banana", "A green apple and a red banana"),
)
SEEDS = (42, 0, 1, 2)


def make_generator(seed):
    return torch.Generator(device="cpu").manual_seed(seed)


baseline = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    revision=MODEL_REVISION,
    torch_dtype=torch.float32,
)
baseline.to("cuda")
for slug, prompt in EXAMPLES:
    for seed in SEEDS:
        image = baseline(
            prompt,
            height=512,
            width=512,
            num_inference_steps=30,
            guidance_scale=7.5,
            generator=make_generator(seed),
        ).images[0]
        image.save(OUTPUT_DIR / f"stable-diffusion-v1-4-{slug}-seed{seed}.png")
del baseline

gc.collect()
structured = StructureDiffusionPipeline.from_pretrained(
    MODEL_ID,
    revision=MODEL_REVISION,
    torch_dtype=torch.float32,
)
structured.to("cuda")
for slug, prompt in EXAMPLES:
    for seed in SEEDS:
        image = structured(
            prompt,
            parser_type="constituency",
            conjunction=True,
            height=512,
            width=512,
            num_inference_steps=30,
            guidance_scale=7.5,
            generator=make_generator(seed),
        ).images[0]
        image.save(OUTPUT_DIR / f"structure-diffusion-{slug}-seed{seed}.png")
```

## Training Details

### Training Data

There is no training data. The method uses Stable Diffusion 1.4 without training it.

### Training Procedure

There is no training step.

## Evaluation

### Parity Results

The pipeline makes exactly the same images as the authors' method, bit for bit, in the two cases tested. Both used the prompt "A red car and a white sheep", seed 42, 10 steps, and a CPU.

| What was compared           | 64×64             | 512×512           |
| --------------------------- | ----------------- | ----------------- |
| Noun phrases found          | Same              | Same              |
| Position of phrases in text | Same              | Same              |
| Encoded text                | Difference 0      | Difference 0      |
| Final image                 | Same, bit for bit | Same, bit for bit |

For the authors' side, their phrase code and attention code ran inside the standard `diffusers` pipeline. The test therefore does not cover how their own program loads the model or runs the sampling steps. It also does not cover `conjunction=True` or the scene-graph parser. It compares two programs and does not measure image quality.

The inputs and measurements are in the [recorded result](https://github.com/creative-graphic-design/design-generators/issues/485#issuecomment-6608854871).

## Reproducibility

[REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/structure-diffusion/REPRODUCING.md) has the commands to repeat this comparison on a CPU. The two runs took about 2 and 16 minutes.

## Citation

```bibtex
@inproceedings{feng2023trainingfree,
  title={Training-Free Structured Diffusion Guidance for Compositional Text-to-Image Synthesis},
  author={Feng, Weixi and He, Xuehai and Fu, Tsu-Jui and Jampani, Varun and Akula, Arjun and Narayana, Pradyumna and Basu, Sugato and Wang, Xin Eric and Wang, William Yang},
  booktitle={International Conference on Learning Representations},
  year={2023},
  eprint={2212.05032},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url = "https://arxiv.org/abs/2212.05032"
}
```

## Model Card Contact

Open an issue or pull request in the [design-generators repository](https://github.com/creative-graphic-design/design-generators).

<!-- --8<-- [end:card] -->
