---
language:
  - en
license: "apache-2.0"
library_name: "diffusers"
pipeline_tag: "text-to-image"
tags:
  - "tkg-dm"
  - "image-generation"
  - "text-to-image"
datasets: []
---

<!-- --8<-- [start:card] -->

# Model Card for TKG-DM

[![arXiv](https://img.shields.io/static/v1?label=arXiv&message=2411.15580&color=b31b1b&style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2411.15580)
![venue](https://img.shields.io/static/v1?label=venue&message=CVPR+2025&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=Apache-2.0&color=green&style=flat-square&logo=apache&logoColor=white)
![base](https://img.shields.io/static/v1?label=base&message=diffusers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
![task](https://img.shields.io/static/v1?label=task&message=text-to-image&color=purple&style=flat-square)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=tolerance-verified&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=published-code-only&color=brightgreen&style=flat-square&logo=huggingface&logoColor=white)

TKG-DM (CVPR 2025) draws an object on a plain green background, like a green-screen photo, so you can cut it out and place it in another design. It needs no training. This version has two [`🧨diffusers`](https://huggingface.co/docs/diffusers/index) pipelines, one for Stable Diffusion 1.5 and one for Stable Diffusion XL (SDXL).

## Model Details

### Model Description

Stable Diffusion starts from random noise and turns it into an image. TKG-DM changes that starting noise: it pushes the noise near the edges toward green and leaves the center as it was. The object then forms in the center, on a green background.

The strength of the change is fixed for each base model: 0.07 for Stable Diffusion 1.5 and 0.11 for SDXL. The paper gives 0.07 for both, but the authors' SDXL code uses 0.11, and this package follows the code.

- **Developed by:** Ryugo Morita, Stanislav Frolov, Brian Bernhard Moser, Takahiro Shirakawa, Ko Watanabe, Andreas Dengel, and Jinjia Zhou.
- **Shared by:** creative-graphic-design.
- **Model type:** image generation; task: text-to-image; conditioning: text.
- **Language(s) (NLP):** English prompts.
- **License:** Apache-2.0 for this package. The authors' repository does not declare a license, and none of its code is included here. The base models keep their own licenses.

### Model Sources

- **Repository:** [ryugo417/TKG-DM](https://github.com/ryugo417/TKG-DM)
- **Paper:** [TKG-DM: Training-free Chroma Key Content Generation Diffusion Model](https://arxiv.org/abs/2411.15580)
- **Released weights:** None. The method uses the base models without changing them.

## Supported Checkpoints

| Base model           | Hub ID                                                                                                              | Pipeline class                 | Image size |
| -------------------- | ------------------------------------------------------------------------------------------------------------------- | ------------------------------ | ---------- |
| Stable Diffusion 1.5 | [`stable-diffusion-v1-5/stable-diffusion-v1-5`](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) | `TKGStableDiffusionPipeline`   | 512×512    |
| SDXL                 | [`stabilityai/stable-diffusion-xl-base-1.0`](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)       | `TKGStableDiffusionXLPipeline` | 1024×1024  |

The pipeline code is also on the Hub as [`creative-graphic-design/tkg-dm`](https://huggingface.co/creative-graphic-design/tkg-dm). It contains no weights.

## Uses

### Direct Use

Use TKG-DM to make single objects, such as a product, a fruit, or a character, that you will cut out and place on another background.

### Downstream Use

Remove the green with any chroma-key tool, then use the object in a poster, banner, or collage.

### Out-of-Scope Use

The background is always green; the pipelines have no option for another color. The output is a normal RGB image, so removing the background is a separate step.

## Bias, Risks, and Limitations

- The background is not guaranteed to be one even green, so some images may need cleanup.
- Results carry the biases and limits of the base model.

### Recommendations

Look at the edges of the object before you cut it out. List what you do not want, including `background`, in the negative prompt, as the example does.

## How to Get Started with the Model

Install the package:

```bash
pip install "tkg-dm @ https://github.com/creative-graphic-design/design-generators/archive/main.zip#subdirectory=models/tkg-dm"
```

There are no learned checkpoints for TKG-DM itself. This example downloads SDXL. For Stable Diffusion 1.5, change the model ID, remove or change the revision, and use `TKGStableDiffusionPipeline`. Both pipelines work only with the DDIM scheduler.

```python
import torch
from diffusers import DDIMScheduler
from tkg_dm import TKGStableDiffusionXLPipeline

MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
MODEL_REVISION = "462165984030d82259a11f4367a4eed129e94a7b"
scheduler = DDIMScheduler.from_pretrained(
    MODEL_ID,
    subfolder="scheduler",
    revision=MODEL_REVISION,
)
pipe = TKGStableDiffusionXLPipeline.from_pretrained(
    MODEL_ID,
    revision=MODEL_REVISION,
    scheduler=scheduler,
    torch_dtype=torch.float16,
)
pipe.to("cuda")
result = pipe(
    prompt="yellow lemon and slice, realistic, photo-realistic, 4K, high resolution, high quality",
    negative_prompt="background, character, cartoon, anime, text, fail, low resolution",
    generator=torch.Generator(device="cpu").manual_seed(1234),
    num_inference_steps=50,
    guidance_scale=7.5,
)
image = result.images[0]
print(f"image size: {image.width}x{image.height}")
```

```text
image size: 1024x1024
```

You can also load the pipeline code from the Hub without installing the package. `trust_remote_code=True` lets `diffusers` run that code, so read the [pipeline files](https://huggingface.co/creative-graphic-design/tkg-dm/tree/main) first. The right pipeline is chosen from the base model.

```python
import torch
from diffusers import DDIMScheduler, DiffusionPipeline

MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
MODEL_REVISION = "462165984030d82259a11f4367a4eed129e94a7b"
pipe = DiffusionPipeline.from_pretrained(
    MODEL_ID,
    revision=MODEL_REVISION,
    scheduler=DDIMScheduler.from_pretrained(
        MODEL_ID,
        subfolder="scheduler",
        revision=MODEL_REVISION,
    ),
    custom_pipeline="creative-graphic-design/tkg-dm",
    trust_remote_code=True,
    torch_dtype=torch.float16,
)
pipe.to("cuda")
```

To work from a clone of the repository instead:

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --package tkg-dm
```

## Examples

Both images use the prompt and settings of the code above. The Stable Diffusion 1.5 image is 512×512, and the SDXL image is 1024×1024.

### Stable Diffusion 1.5

[![TKG-DM Stable Diffusion 1.5 generation of a yellow lemon and slice on a chroma-key background](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/tkg-dm/tkg-stable-diffusion-v1-5-yellow-lemon-seed1234.png)](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/tkg-dm/tkg-stable-diffusion-v1-5-yellow-lemon-seed1234.png)

### SDXL

[![TKG-DM SDXL generation of a yellow lemon and slice on a chroma-key background](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/tkg-dm/tkg-stable-diffusion-xl-yellow-lemon-seed1234.png)](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/tkg-dm/tkg-stable-diffusion-xl-yellow-lemon-seed1234.png)

## Training Details

### Training Data

There is no training data. The method uses the base models without training them.

### Training Procedure

There is no training step.

## Evaluation

### Parity Results

With SDXL, the pipeline makes exactly the same image as the authors' code, pixel for pixel. For Stable Diffusion 1.5 only the change to the starting noise could be compared, because the authors did not release a Stable Diffusion 1.5 pipeline.

| What was compared                           | Limit                                 | Result                                  |
| ------------------------------------------- | ------------------------------------- | --------------------------------------- |
| Starting noise, both base models            | `rtol=1e-5`, `atol=1e-6`              | Largest difference 0                    |
| SDXL final image, one prompt                | PSNR ≥ 48 dB, mean difference ≤ 1/255 | Identical (infinite PSNR, difference 0) |
| Stable Diffusion 1.5, same image made twice | Identical                             | Identical                               |

The last row compares the package only with itself. The test uses one prompt and one seed, and it does not measure how clean the green background is.

## Reproducibility

[REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/tkg-dm/REPRODUCING.md) has the commands to repeat these comparisons on one GPU.

## Citation

```bibtex
@InProceedings{Morita_2025_CVPR,
    author    = {Morita, Ryugo and Frolov, Stanislav and Moser, Brian Bernhard and Shirakawa, Takahiro and Watanabe, Ko and Dengel, Andreas and Zhou, Jinjia},
    title     = {TKG-DM: Training-free Chroma Key Content Generation Diffusion Model},
    booktitle = {Proceedings of the Computer Vision and Pattern Recognition Conference (CVPR)},
    month     = {June},
    year      = {2025},
    pages     = {13031-13040}
}
```

## Model Card Authors

creative-graphic-design maintainers.

## Model Card Contact

Open an issue or pull request in the [creative-graphic-design/design-generators repository](https://github.com/creative-graphic-design/design-generators).

<!-- --8<-- [end:card] -->
