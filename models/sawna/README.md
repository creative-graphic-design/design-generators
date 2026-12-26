---
language:
  - en
license: "apache-2.0"
library_name: "diffusers"
pipeline_tag: "text-to-image"
tags:
  - "sawna"
  - "image-generation"
  - "text-to-image"
datasets: []
---

<!-- --8<-- [start:card] -->

# Model Card for SAWNA

[![DOI](https://img.shields.io/static/v1?label=DOI&message=10.1145%2F3721250.3743023&color=blue&style=flat-square&logo=doi&logoColor=white)](https://doi.org/10.1145/3721250.3743023)
![venue](https://img.shields.io/static/v1?label=venue&message=SIGGRAPH+Posters+2025&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=Apache-2.0&color=green&style=flat-square&logo=apache&logoColor=white)
![base](https://img.shields.io/static/v1?label=base&message=diffusers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
![task](https://img.shields.io/static/v1?label=task&message=text-to-image&color=purple&style=flat-square)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=bit-exact&color=success&style=flat-square)
[![hub](https://img.shields.io/static/v1?label=hub&message=published-code-only&color=brightgreen&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/creative-graphic-design/sawna)

SAWNA (Space-Aware Noise Adjustment, SIGGRAPH Posters 2025) makes images with calm, empty-looking areas where you can later put a headline or a logo. You give it a prompt and one or more boxes to keep clear. It needs no training. This version has [`🧨diffusers`](https://huggingface.co/docs/diffusers/index) pipelines for Stable Diffusion 1.5, 2.1, and XL (SDXL).

## Model Details

### Model Description

Stable Diffusion starts from random noise and turns it into an image. SAWNA changes that starting noise inside your boxes, so that the model tends to leave those areas plain. The edges of each box are blurred, so the plain area blends into the rest of the image. After that, the image is generated in the usual way.

- **Developed by:** Ryugo Morita, Sho Kuno, Ryunosuke Tanaka, Rongzhi Li, Hoang Dai Dinh, and Issey Sukeda.
- **Shared by:** creative-graphic-design.
- **Model type:** image generation; task: text-to-image; conditioning: text.
- **Language(s) (NLP):** English prompts.
- **License:** Apache-2.0, the same as the authors' demo. The base models keep their own licenses.

### Model Sources

- **Repository:** [authors' demo on Hugging Face Spaces](https://huggingface.co/spaces/EQUES/Space-Aware_Text-to-Image_Generation)
- **Paper:** [SAWNA: Space-Aware Text to Image Generation](https://doi.org/10.1145/3721250.3743023)
- **Presentation record:** [SIGGRAPH 2025 schedule](https://s2025schedule.siggraph.org/index.html?post_type=page&p=14&id=pos_281&sess=sess439.html)
- **Package source:** [design-generators](https://github.com/creative-graphic-design/design-generators/tree/main/models/sawna)
- **Released weights:** None. The method uses the base models without changing them.

## Supported Checkpoints

| Base model           | Hub ID                                                                                                              | Pipeline class                   | Default size |
| -------------------- | ------------------------------------------------------------------------------------------------------------------- | -------------------------------- | -----------: |
| Stable Diffusion 1.5 | [`stable-diffusion-v1-5/stable-diffusion-v1-5`](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) | `SAWNAStableDiffusionPipeline`   |    512 × 512 |
| Stable Diffusion 2.1 | [`sd2-community/stable-diffusion-2-1`](https://huggingface.co/sd2-community/stable-diffusion-2-1)                   | `SAWNAStableDiffusionPipeline`   |    768 × 768 |
| SDXL                 | [`stabilityai/stable-diffusion-xl-base-1.0`](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)       | `SAWNAStableDiffusionXLPipeline` |  1024 × 1024 |

The first two are community copies of the original models. The authors' demo also offers a Dreamlike model, which has not been tested here. The pipeline is also listed on the Hub as [`creative-graphic-design/sawna`](https://huggingface.co/creative-graphic-design/sawna); that page contains no weights and still needs the package installed.

## Uses

### Direct Use

Use SAWNA when you already know where the text or logo will go, for example a title at the top of a poster.

### Downstream Use

Place your text, logo, or product label over the reserved area in a design tool to make a poster, banner, or ad.

### Out-of-Scope Use

SAWNA does not draw text, and it does not control where the main subject appears. It only discourages the model from filling the boxes.

## Bias, Risks, and Limitations

- A box is a hint, not a hard limit. Parts of the subject can still enter it, because only the starting noise is changed.
- Results carry the biases and limits of the base model.

### Recommendations

Check the reserved area before you add text. If it is too busy, try another seed or change the box.

## How to Get Started with the Model

Install the package and `tkg-dm`, a package from the same repository that it needs:

```bash
pip install \
  "sawna @ https://github.com/creative-graphic-design/design-generators/archive/main.zip#subdirectory=models/sawna" \
  "tkg-dm @ https://github.com/creative-graphic-design/design-generators/archive/main.zip#subdirectory=models/tkg-dm"
```

There are no learned checkpoints for SAWNA itself. This example downloads Stable Diffusion 1.5 and keeps the center of the image clear:

```python
import torch
from sawna import SAWNAStableDiffusionPipeline

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
MODEL_REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
pipe = SAWNAStableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    revision=MODEL_REVISION,
    torch_dtype=torch.float16,
)
pipe.to("cuda")
result = pipe(
    prompt="A majestic lion in a natural landscape",
    bounding_boxes=[(0.3, 0.3, 0.7, 0.7)],
    target_shift=0.07,
    blur_sigma=None,
    generator=torch.Generator(device="cpu").manual_seed(1234),
    num_inference_steps=25,
    guidance_scale=7.5,
)
image = result.images[0]
print(f"image size: {image.width}x{image.height}")
```

```text
image size: 512x512
```

The SAWNA settings are:

| Setting          | Default | Meaning                                                                               |
| ---------------- | ------- | ------------------------------------------------------------------------------------- |
| `bounding_boxes` | none    | Boxes as `(x1, y1, x2, y2)`, with values from 0 to 1; `(0, 0)` is the top-left corner |
| `target_shift`   | 0.07    | How strongly the starting noise is changed inside the boxes                           |
| `blur_sigma`     | `None`  | Softness of the box edges; `None` picks 2% of the shorter side                        |

Without boxes, the pipeline starts from the same noise as the standard `diffusers` one.

To work from a clone of the repository instead:

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --package sawna
```

## Examples

All three images use the prompt, box, seed, and settings of the code above, but their starting noise came from a CUDA generator. The code above uses a CPU generator, which gives different noise for the same seed, so expect a different image. The box covers the middle of the image, from 30% to 70% in both directions.

### Stable Diffusion 1.5

[![SAWNA SD 1.5 example: a lion in a natural landscape with space reserved for later design content](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/sawna/sawna-stable-diffusion-1-5-lion-seed1234.png)](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/sawna/sawna-stable-diffusion-1-5-lion-seed1234.png)

### Stable Diffusion 2.1

[![SAWNA SD 2.1 example: a lion in a natural landscape with space reserved for later design content](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/sawna/sawna-stable-diffusion-2-1-lion-seed1234.png)](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/sawna/sawna-stable-diffusion-2-1-lion-seed1234.png)

### Stable Diffusion XL

[![SAWNA SDXL example: a lion in a natural landscape with space reserved for later design content](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/sawna/sawna-stable-diffusion-xl-lion-seed1234.png)](https://huggingface.co/datasets/creative-graphic-design/documentation-images/resolve/main/sawna/sawna-stable-diffusion-xl-lion-seed1234.png)

## Training Details

### Training Data

There is no training data. The method uses the base models without training them.

### Training Procedure

There is no training step.

## Evaluation

### Parity Results

The package gives exactly the same results as the authors' demo, bit for bit, with all three base models. The test used one prompt, one box, and one seed.

| What was compared                               | Base models | Result      |
| ----------------------------------------------- | ----------: | ----------- |
| Starting noise after the change                 |           3 | Exact match |
| Final image, starting from that noise           |           3 | Exact match |
| Two images from this package with the same seed |           3 | Exact match |

The last row compares the package only with itself. For the images, the test passes the changed noise in directly; the `bounding_boxes` argument is covered by the package's own tests. The comparison does not measure how clear the reserved area is.

## Reproducibility

[REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/sawna/REPRODUCING.md) has the command to repeat this comparison on one GPU.

## Citation

```bibtex
@inproceedings{morita2025sawna,
  author = {Morita, Ryugo and Kuno, Sho and Tanaka, Ryunosuke and Li, Rongzhi and Dinh, Hoang Dai and Sukeda, Issey},
  title = {SAWNA: Space-Aware Text to Image Generation},
  booktitle = {Proceedings of the Special Interest Group on Computer Graphics and Interactive Techniques Conference Posters},
  pages = {1--2},
  year = {2025},
  doi = {10.1145/3721250.3743023}
}
```

<!-- --8<-- [end:card] -->
