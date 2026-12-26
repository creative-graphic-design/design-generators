---
language:
  - en
license: "apache-2.0"
library_name: "diffusers"
pipeline_tag: "image-to-image"
tags:
  - "collage-diffusion"
  - "image-generation"
  - "wacv-2024"
datasets: []
base_model: "sd2-community/stable-diffusion-2-1-base"
---

<!-- --8<-- [start:card] -->

# Model Card for Collage Diffusion

[![arXiv](https://img.shields.io/static/v1?label=arXiv&message=2303.00262&color=b31b1b&style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2303.00262)
![venue](https://img.shields.io/static/v1?label=venue&message=WACV+2024&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=Apache-2.0&color=green&style=flat-square&logo=apache&logoColor=white)
![base](https://img.shields.io/static/v1?label=base&message=diffusers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
![task](https://img.shields.io/static/v1?label=task&message=image-to-image&color=purple&style=flat-square)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=tolerance-verified&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=published-code-only&color=brightgreen&style=flat-square&logo=huggingface&logoColor=white)

Collage Diffusion (WACV 2024) turns a rough collage into one natural-looking image. You place cut-out images on a canvas and describe each one, and the model redraws them with matching light and style while keeping your arrangement. This version is a [`🧨diffusers`](https://huggingface.co/docs/diffusers/index) pipeline that runs on Stable Diffusion 2.1 base.

## Model Details

### Model Description

You give the pipeline a prompt for the whole scene and a list of layers, ordered from back to front. Each layer is an RGBA image with its own text description. The pipeline uses them in two ways:

- **Placement:** where a layer is visible, the model pays more attention to that layer's text, so each object stays in its place.
- **Appearance:** each layer has a `noise_level` from 0 to 1. A low value keeps the layer close to the original; a high value lets the model change it more.

You can also give a layer a textual-inversion embedding, a small file that teaches Stable Diffusion the look of one specific object.

Collage Diffusion changes only how images are generated. There are no Collage Diffusion weights to download.

- **Developed by:** Vishnu Sarukkai, Linden Li, Arden Ma, Christopher Ré, and Kayvon Fatahalian.
- **Shared by:** creative-graphic-design.
- **Model type:** image generation; task: image-to-image; conditioning: layers, text.
- **Language(s) (NLP):** English scene and layer prompts.
- **License:** Apache-2.0 for this package. The base model and the example files have [their own terms](#license).
- **Finetuned from:** Nothing is fine-tuned; the pipeline runs `sd2-community/stable-diffusion-2-1-base` as it is.

### Model Sources

- **Repository:** [Collage Diffusion source repository](https://github.com/VSAnimator/collage-diffusion)
- **Paper:** [Collage Diffusion](https://arxiv.org/abs/2303.00262)
- **Related implementation:** [Collage Diffusion UI](https://github.com/linden-li/collage-diffusion-ui), the authors' web interface
- **Released weights:** None. The pipeline loads [Stable Diffusion 2.1 base](https://huggingface.co/sd2-community/stable-diffusion-2-1-base).

## Supported Checkpoints

| Artifact                  | Hub ID                                                                                                          | Status              |
| ------------------------- | --------------------------------------------------------------------------------------------------------------- | ------------------- |
| `diffusers` pipeline code | [`creative-graphic-design/collage-diffusion`](https://huggingface.co/creative-graphic-design/collage-diffusion) | published-code-only |

The Hub page holds a copy of the pipeline code. Do not load it with `custom_pipeline`: that copy rejects `CollageLayer` objects from the installed package. Use the package as shown in [How to Get Started with the Model](#how-to-get-started-with-the-model).

## Uses

### Direct Use

Use the pipeline when you know where each object should go and want the pieces to look like one picture. Each layer's description must also appear, word for word, in the scene prompt.

### Examples

In each image, the input collage is on the left and the result is on the right. All three use seed 0, 512 × 512 pixels, guidance scale 7.5, and 50 steps. The [script that makes them](#make-the-example-images) is in the getting-started section.

#### Toy Box

Prompt: `a teddy bear, a wood train, and an american football, in front of a tan background`

![Toy Box input collage on the left and Collage Diffusion output on the right.](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/collage-diffusion/toy-box-diffusers-comparison-99b4a70.png)

#### Bento Box

Prompt: `a bento box with rice, edamame, ginger, and sushi`

![Bento Box input collage on the left and Collage Diffusion output on the right.](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/collage-diffusion/bento-box-diffusers-comparison-99b4a70.png)

#### Cake Table

Prompt: `a wood table with two white chairs behind, two pink cakes on top, maroon bookshelves behind, and winter window`

![Cake Table input collage on the left and Collage Diffusion output on the right.](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/collage-diffusion/cake-table-diffusers-comparison-99b4a70.png)

### Downstream Use

Use the results as drafts for posters, product scenes, or other designs, and let a person check them before use.

### Out-of-Scope Use

This package does not include the paper's ControlNet extension or the training of textual-inversion embeddings. It is also not the right tool when a layer must stay pixel for pixel the same, such as a logo or text, because the model redraws the whole canvas.

## Bias, Risks, and Limitations

- Results carry the biases and limits of Stable Diffusion 2.1.
- Placement guidance does not guarantee that every object keeps its shape or its place.
- The owners and licenses of the authors' example images and embeddings are [unknown](#license).

### Recommendations

Compare each result with your collage. If an object changed too much, lower its `noise_level`. Before publishing, check that you have the rights to every input image and embedding.

## How to Get Started with the Model

Install the package and `laygen`, a library from the same repository that it needs:

```bash
pip install \
  "laygen @ https://github.com/creative-graphic-design/design-generators/archive/main.zip#subdirectory=lib/laygen" \
  "collage-diffusion @ https://github.com/creative-graphic-design/design-generators/archive/main.zip#subdirectory=models/collage-diffusion"
```

You can also work from a clone of the repository:

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --package collage-diffusion
uv run --package collage-diffusion python
```

There are no learned checkpoints for Collage Diffusion itself. The code below downloads Stable Diffusion 2.1 base and places one cut-out image, `toy.png`, on the canvas.

```python
from PIL import Image
from diffusers import EulerAncestralDiscreteScheduler
from collage_diffusion import CollageDiffusionPipeline, CollageLayer

base = "sd2-community/stable-diffusion-2-1-base"
revision = "4e63672c03103b6c636b8fb4119ba982469b2955"
# The base model's default scheduler has no sigma values, which layer guidance needs.
scheduler = EulerAncestralDiscreteScheduler.from_pretrained(
    base, subfolder="scheduler", revision=revision
)
pipe = CollageDiffusionPipeline.from_pretrained(
    base, revision=revision, scheduler=scheduler
).to("cuda")
layers = [
    CollageLayer(
        image=Image.open("toy.png").convert("RGBA"),
        prompt="a small wooden toy",
        position=(64, 96),
        noise_level=0.35,
        positive_attention_weight=0.5,
        negative_attention_weight=0.5,
    ),
]
result = pipe(
    prompt="a small wooden toy on a studio table",
    layers=layers,
    negative_prompt="collage",
    seed=0,
    num_inference_steps=20,
)
result.images[0].save("harmonized.png")
print("Saved harmonized.png")
```

```text
Saved harmonized.png
```

The settings you will change most often are:

| Setting                                                   | Effect                                                                              |
| --------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| `position`                                                | Pixel position of the layer's top-left corner                                       |
| `noise_level`                                             | How much the model may change this layer                                            |
| `strength`                                                | How much the image may change overall, and the level for areas that no layer covers |
| `positive_attention_weight` / `negative_attention_weight` | How strongly the object is tied to its area                                         |
| `noise_blur`                                              | How softly the noise levels of neighboring layers blend                             |

To use a textual-inversion embedding, set `textual_inversion_token` on the layer and pass `textual_inversion_embeddings={token: file}` to the pipeline.

### Make the example images

This script downloads the layers and embeddings for the three [examples](#examples) and saves the side-by-side images. To make only some of them, set `COLLAGE_SCENES` to a comma-separated list of scene names. The files come from the [authors' notebook](https://github.com/VSAnimator/collage-diffusion/blob/main/CollageDiffusionDemo.ipynb); a [copy is kept on the Hub](https://huggingface.co/creative-graphic-design/collage-diffusion/tree/main/source-assets). The script runs on the CPU, which is much slower than a GPU.

```python
import gc
import os
import time

import torch
from diffusers import EulerAncestralDiscreteScheduler
from diffusers.utils import load_image, make_image_grid
from huggingface_hub import hf_hub_download

from collage_diffusion import CollageDiffusionPipeline, CollageLayer, compose_collage_layers


torch.set_num_threads(os.cpu_count() or 1)
print(f"CPU threads: {torch.get_num_threads()}")

base = "sd2-community/stable-diffusion-2-1-base"
base_revision = "4e63672c03103b6c636b8fb4119ba982469b2955"
asset_repo_id = "creative-graphic-design/collage-diffusion"
asset_revision = "3d958ad645d9d4641126c8d8a3e74116f4a99421"
asset_root = "source-assets"
asset_url = "https://huggingface.co/creative-graphic-design/collage-diffusion/resolve/3d958ad645d9d4641126c8d8a3e74116f4a99421/source-assets"

scenes = [
    {
        "name": "Toy Box",
        "folder": "toyBox2",
        "output": "toy-box-diffusers-comparison-99b4a70.png",
        "prompt": "a teddy bear, a wood train, and an american football, in front of a tan background",
        "negative_prompt": "collage",
        "strength": 0.8,
        "noise_blur": 20,
        "layers": [
            ("_0004_background.png", "background", 0.8, 0.0, 0.5, None, None),
            ("_0003_football.png", "american football", 0.2, 0.5, 0.5, None, None),
            ("_0002_teddy_bear.png", "teddy bear", 0.8, 0.2, 0.5, "<fda>", "asset_library/toyBox2-teddy_bear/lora_weight_e999_s1000.ti.pt"),
            ("_0000_wood_train.png", "wood train", 0.5, 0.2, 0.5, "<xtc>", "asset_library/toyBox2-wood_train/lora_weight_e999_s1000.ti.pt"),
        ],
    },
    {
        "name": "Bento Box",
        "folder": "bentoBox",
        "output": "bento-box-diffusers-comparison-99b4a70.png",
        "prompt": "a bento box with rice, edamame, ginger, and sushi",
        "negative_prompt": "collage",
        "strength": 0.8,
        "noise_blur": 20,
        "layers": [
            ("_0004_bento_box.png", "bento box", 0.5, 0.0, 0.5, "<krk>", "asset_library/bentoBox-bento_box/lora_weight_e999_s1000.ti.pt"),
            ("_0003_rice.png", "rice", 0.5, 0.4, 0.5, "<lol>", "asset_library/bentoBox-rice/lora_weight_e499_s500.ti.pt"),
            ("_0002_edamame.png", "edamame", 0.6, 0.0, 0.5, "<fda>", "asset_library/bentoBox-edamame/lora_weight_e999_s1000.ti.pt"),
            ("_0001_ginger.png", "ginger", 0.8, 0.6, 0.5, "<xtc>", "asset_library/bentoBox-ginger/lora_weight_e999_s1000.ti.pt"),
            ("_0000_sushi.png", "sushi", 0.8, 0.2, 0.5, "<kyt>", "asset_library/bentoBox-sushi/lora_weight_e999_s1000.ti.pt"),
        ],
    },
    {
        "name": "Cake Table",
        "folder": "cakeTable2",
        "output": "cake-table-diffusers-comparison-99b4a70.png",
        "prompt": "a wood table with two white chairs behind, two pink cakes on top, maroon bookshelves behind, and winter window",
        "negative_prompt": "collage, warped, cupcake",
        "strength": 0.75,
        "noise_blur": 10,
        "layers": [
            ("_0006_winter_window.png", "winter window", 0.8, 0.45, 1.0, "<krk>", "asset_library/cakeTable2-winter_window/lora_weight_e499_s500.ti.pt"),
            ("_0005_maroon_bookshelves.png", "maroon bookshelves", 0.8, 0.35, 1.0, "<lol>", "asset_library/cakeTable2-maroon_bookshelves/lora_weight_e999_s1000.ti.pt"),
            ("_0004_white_chairs.png", "white chairs", 0.8, 0.5, 1.0, "<fda>", "asset_library/cakeTable2-white_chairs/lora_weight_e999_s1000.ti.pt"),
            ("_0003_wood_table.png", "wood table", 0.6, 0.1, 1.0, "<xtc>", "asset_library/cakeTable2-wood_table/lora_weight_e999_s1000.ti.pt"),
            ("_0002_decorated_cakes.png", "pink cakes", 0.6, 0.3, 2.0, "<kyt>", "asset_library/cakeTable2-decorated_cakes/lora_weight_e99_s100.ti.pt"),
        ],
    },
]

selected_names = os.environ.get("COLLAGE_SCENES")
if selected_names:
    selected_names = {name.strip() for name in selected_names.split(",")}
    scenes = [scene for scene in scenes if scene["name"] in selected_names]
    if not scenes:
        raise ValueError("COLLAGE_SCENES must name at least one configured scene")

for scene in scenes:
    scene_started = time.perf_counter()
    layers = []
    textual_inversion_embeddings = {}
    for filename, prompt, noise, positive, negative, token, embedding in scene["layers"]:
        layers.append(
            CollageLayer(
                image=load_image(
                    f"{asset_url}/image_layers/{scene['folder']}/layers/{filename}",
                    convert_method=lambda image: image.convert("RGBA"),
                ),
                prompt=prompt,
                noise_level=noise,
                positive_attention_weight=positive,
                negative_attention_weight=negative,
                textual_inversion_token=token,
            )
        )
        if token is not None and embedding is not None:
            textual_inversion_embeddings[token] = hf_hub_download(
                repo_id=asset_repo_id,
                repo_type="model",
                revision=asset_revision,
                filename=f"{asset_root}/{embedding}",
            )

    input_collage, _ = compose_collage_layers(layers, width=512, height=512)
    scheduler = EulerAncestralDiscreteScheduler.from_pretrained(
        base, subfolder="scheduler", revision=base_revision
    )
    pipe = CollageDiffusionPipeline.from_pretrained(
        base, revision=base_revision, scheduler=scheduler
    )
    result = pipe(
        prompt=scene["prompt"],
        layers=layers,
        textual_inversion_embeddings=textual_inversion_embeddings,
        negative_prompt=scene["negative_prompt"],
        strength=scene["strength"],
        num_inference_steps=50,
        guidance_scale=7.5,
        noise_blur=scene["noise_blur"],
        seed=0,
    ).images[0]
    make_image_grid([input_collage, result], rows=1, cols=2).save(scene["output"])
    elapsed_minutes = (time.perf_counter() - scene_started) / 60
    print(f"Saved {scene['output']} in {elapsed_minutes:.1f} minutes")
    del pipe, scheduler, result, input_collage, layers, textual_inversion_embeddings
    gc.collect()
```

## Training Details

### Training Data

There is no training data, because the method uses Stable Diffusion without training it.

### Training Procedure

There is no training step.

## Evaluation

### Parity Results

The pipeline gives almost the same images as the authors' notebook. The comparison used the three example scenes with two seeds each, on a CPU, with 10 steps instead of 50 to save time. All six images were within the limit.

Pixel values run from 0 to 1, and the errors are rounded. The limits are `atol=1.03955e-4` with `rtol=0` for the image and `atol=1.59046e-4` with `rtol=0` for the latents, the model's internal image at each step. The limits come from how much plain Stable Diffusion image-to-image differs between the two software versions used.

| Scene      | Seed | Image error (RMSE) | Largest latent error in any step (RMSE) |
| ---------- | ---: | -----------------: | --------------------------------------: |
| Bento Box  |    0 |            3.00e-5 |                                 6.88e-5 |
| Bento Box  |    1 |            5.49e-6 |                                 5.32e-6 |
| Cake Table |    0 |            1.27e-5 |                                 1.02e-5 |
| Cake Table |    1 |            5.11e-6 |                                 7.19e-6 |
| Toy Box    |    0 |            1.05e-5 |                                 7.99e-6 |
| Toy Box    |    1 |            1.17e-5 |                                 1.76e-5 |

An independent second run also stayed within the limits. [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/collage-diffusion/REPRODUCING.md#results-and-limitations) lists both runs and the software versions. The test compares two programs; it does not measure image quality.

## Reproducibility

[REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/collage-diffusion/REPRODUCING.md) has the commands to download the example files and run the package tests. The notebook comparison cannot be repeated from this repository, because its script is not included.

## License

- **This package:** Apache-2.0. It contains no code from the authors' repositories, which do not declare a license.
- **Stable Diffusion 2.1 base:** CreativeML Open RAIL++-M, as stated on its model card.
- **Example images and embeddings:** unknown. Their owners and licenses are not stated. The [file list](https://huggingface.co/creative-graphic-design/collage-diffusion/blob/main/source-assets/README.md) records only where each file was downloaded from.

## Citation

```bibtex
@article{sarukkai2023collagediffusion,
  title = {Collage Diffusion},
  author = {Sarukkai, Vishnu and Li, Linden and Ma, Arden and Ré, Christopher and Fatahalian, Kayvon},
  journal = {arXiv preprint arXiv:2303.00262},
  year = {2023},
  eprint = {2303.00262},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = "https://arxiv.org/abs/2303.00262",
}
```

<!-- --8<-- [end:card] -->
