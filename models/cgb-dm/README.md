---
language:
  - en
license: "apache-2.0"
library_name: "diffusers"
pipeline_tag: "other"
tags:
  - "cgb-dm"
  - "layoutdit"
  - "poster-layout"
  - "layout-generation"
  - "content-aware-layout"
datasets:
  - "creative-graphic-design/PKU-PosterLayout"
  - "creative-graphic-design/CGL-Dataset"
model-index:
  - name: "CGB-DM"
    results:
      - task:
          type: "other"
          name: "Content-aware poster layout generation"
        dataset:
          type: "creative-graphic-design/PKU-PosterLayout"
          name: "PKU PosterLayout"
          split: "test"
        metrics:
          - type: "vendor-parity"
            value: "see Parity Results"
            name: "Vendor parity"
---

<!-- --8<-- [start:card] -->

# Model Card for CGB-DM

[![arXiv](https://img.shields.io/static/v1?label=arXiv&message=2407.15233&color=b31b1b&style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2407.15233)
![venue](https://img.shields.io/static/v1?label=venue&message=arXiv+2024&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=Apache-2.0&color=green&style=flat-square&logo=apache&logoColor=white)
![base](https://img.shields.io/static/v1?label=base&message=diffusers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=PKU&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/PKU-PosterLayout)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=CGL&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/CGL-Dataset)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=tolerance-verified&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=not-published&color=orange&style=flat-square&logo=huggingface&logoColor=white)

CGB-DM (Content and Graphic Balance Diffusion Model) places text, logos and underlays on a poster background image. An underlay is the shape drawn behind a text to keep it readable. The authors now call the model LayoutDiT. This package offers it as a [`🧨diffusers`](https://huggingface.co/docs/diffusers/index)-style pipeline.

The authors have not released trained weights, and the weights trained here are not on the Hub yet. To use the model, you must train it first.

## Model Details

### Model Description

CGB-DM is a diffusion transformer. It starts from random boxes and class scores and refines them in 100 steps. At each step it looks at the background image, a saliency map that marks the important image regions, and a box around those regions. It also predicts a weight that balances the image against the layout.

The output has up to 16 elements per poster: boxes (`bbox`), integer labels (`labels`), a flag that marks the slots in use (`mask`), and the label names (`id2label`). Boxes are center `xywh` values between 0 and 1.

- **Developed by:** Yu Li, Yifan Chen, Gongye Liu, Fei Yin, Qingyan Bai, Jie Wu, Hongfa Wang, Ruihang Chu, and Yujiu Yang.
- **Shared by:** creative-graphic-design.
- **Model type:** content-aware; task: task-agnostic; conditioning: label, label_size, completion, refinement.
- **Language(s) (NLP):** not applicable.
- **License:** Apache-2.0 for the original implementation and this package.

### Model Sources

- **Repository:** [LayoutDiT repository](https://github.com/yuli0103/LayoutDiT)
- **Paper:** [CGB-DM: Content and Graphic Balance Layout Generation with Transformer-based Diffusion Model](https://arxiv.org/abs/2407.15233)
- **Earlier repository:** [CGB-DM](https://github.com/yuli0103/CGB-DM)

## Supported Checkpoints

| Checkpoint              | Hub ID                                            | Status        |
| ----------------------- | ------------------------------------------------- | ------------- |
| PKU PosterLayout CGB-DM | `creative-graphic-design/cgb-dm-pku-posterlayout` | not-published |
| CGL CGB-DM              | `creative-graphic-design/cgb-dm-cgl`              | not-published |

Training is complete for both datasets, but the weights are not on the Hub yet. PKU PosterLayout training is unstable, as explained under [Training Procedure](#training-procedure).

## Uses

### Direct Use

Use CGB-DM to propose where text, logos and underlays could go on a poster background. Every call needs an image. `condition_type` sets what else you fix:

| `condition_type`          | Inputs besides the image | What stays fixed                                                         |
| ------------------------- | ------------------------ | ------------------------------------------------------------------------ |
| `content_image` (default) | none                     | nothing                                                                  |
| `label`                   | `labels`, `bbox`         | element types                                                            |
| `label_size`              | `labels`, `bbox`         | element types and box sizes                                              |
| `completion`              | `labels`, `bbox`         | a random part of the given elements, 20% by default (`completion_ratio`) |
| `refinement`              | `labels`, `bbox`         | currently everything, so the input layout comes back unchanged           |

You get one layout per image. `num_elements` and `batch_size` are accepted but have no effect.

### Downstream Use

The boxes can be filled with real text and logos in a poster editor, or used to compare content-aware layout models.

### Out-of-Scope Use

CGB-DM returns boxes, not a finished poster: it does not write text or draw graphics. It cannot generate a layout without a background image.

## Bias, Risks, and Limitations

- On PKU PosterLayout, training often gives a model that never places an underlay. This happened in 3 of 4 runs of the original code and 4 of 5 runs of this package.
- Refinement does not work yet. The original code adds a little noise to the boxes and then runs six sampling steps with nothing held fixed, so the layout can change. This package holds every input value fixed.
- For a CGL model, the names in `id2label` do not match the labels. The labels run from 1 to 4, but the names start at 0. In the authors' drawing code, 1 is text, 2 is logo, 3 is underlay and 4 is embellishment. Their scoring code also treats 1 as text and 3 as underlay. Use these numbers in your input too: an element with label 0 is treated as an empty slot.
- The model was trained on images with the original text and graphics removed, and with precomputed saliency maps. A plain image without a saliency map differs from its training data.
- Images are resized to 384×256 pixels (height × width), so posters with another aspect ratio are distorted.

### Recommendations

After training on PKU PosterLayout, check that the model generates underlays before you use it. If it does not, train again with another seed.

## How to Get Started with the Model

Install the package with its shared libraries:

```bash
pip install \
  "laygen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen" \
  "posgen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/posgen" \
  "cgb-dm @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/cgb-dm"
```

To train a model and convert it for the pipeline, clone the repository and follow [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/cgb-dm/TRAINING.md). [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/cgb-dm/REPRODUCING.md) covers conversion if you already have a trained checkpoint. Both write the result under `.cache/cgb-dm/converted/`.

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --package cgb-dm
uv run --package cgb-dm python
```

Then generate a layout for one image and its saliency map:

```python
from cgb_dm import CGBDMPipeline

path = ".cache/cgb-dm/converted/pku"
# After Hub publication: from_pretrained("creative-graphic-design/cgb-dm-pku-posterlayout")
pipe = CGBDMPipeline.from_pretrained(path)
out = pipe(image="poster.png", saliency="saliency.png", seed=0)

print(out.bbox.shape)
print(out.labels)
print(out.mask)
```

`out.bbox` has shape `(1, 16, 4)`. Skip the slots where `out.mask` is `False`.

## Training Details

### Training Data

The authors provide one archive with both datasets, prepared for this model: images with text and graphics removed, saliency maps, saliency boxes and layout annotations. The download link is in the [LayoutDiT README](https://github.com/yuli0103/LayoutDiT#download-data).

| Dataset          | Dataset ID                                                                                                             | Element types                       |
| ---------------- | ---------------------------------------------------------------------------------------------------------------------- | ----------------------------------- |
| PKU PosterLayout | [`creative-graphic-design/PKU-PosterLayout`](https://huggingface.co/datasets/creative-graphic-design/PKU-PosterLayout) | text, logo, underlay                |
| CGL              | [`creative-graphic-design/CGL-Dataset`](https://huggingface.co/datasets/creative-graphic-design/CGL-Dataset)           | text, logo, underlay, embellishment |

### Training Procedure

This package can train CGB-DM on both datasets for 500 epochs, as the authors do. On CGL, one model trained here and one trained with the original code score about the same. On PKU PosterLayout, both versions often produce models that never place an underlay, so results depend on the training seed. [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/cgb-dm/TRAINING.md) has the commands and full results.

## Evaluation

### Parity Results

Given the same weights and inputs, one pass through the network gives exactly the same output as the original code. The complete 100-step sampling was not compared value by value.

The table shows how closely a training step agrees and how fully trained models compare. The three training-step rows test only this package's training code: both sides use a copy of the original network. Gradients through this package's own network were not compared.

| Dataset          | What was compared                          | Amount                         | Result                                              |
| ---------------- | ------------------------------------------ | ------------------------------ | --------------------------------------------------- |
| PKU PosterLayout | Values during the forward pass and loss    | 1 example                      | equal within `atol=1e-7, rtol=1e-5`                 |
| PKU PosterLayout | Gradients                                  | 1 example                      | equal within `atol=1e-9, rtol=1e-5`                 |
| PKU PosterLayout | Weights and optimizer state after one step | 1 example                      | equal within `atol=5e-7, rtol=2e-3`                 |
| PKU PosterLayout | Fully trained models                       | 4 original and 5 package runs  | not equivalent; most runs of both place no underlay |
| CGL              | Fully trained models                       | 1 run each, 3 evaluation seeds | ranges overlap for all 6 metrics                    |

## Reproducibility

[REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/cgb-dm/REPRODUCING.md) converts and loads a checkpoint you trained and reruns the comparison with the original code.

## License

The original implementation is Apache-2.0. This package is Apache-2.0.

## Citation

```bibtex
@article{li2024cgbdm,
  title = {CGB-DM: Content and Graphic Balance Layout Generation with Transformer-based Diffusion Model},
  author = {Li, Yu and Chen, Yifan and Liu, Gongye and Yin, Fei and Bai, Qingyan and Wu, Jie and Wang, Hongfa and Chu, Ruihang and Yang, Yujiu},
  year = {2024},
  eprint = {2407.15233},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = "https://arxiv.org/abs/2407.15233"
}
```

<!-- --8<-- [end:card] -->
