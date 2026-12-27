---
language:
  - en
license: "other"
license_name: "upstream-license-review-needed"
license_link: "https://github.com/microsoft/LayoutGeneration/tree/main/LayoutDiffusion"
library_name: "diffusers"
pipeline_tag: "other"
tags:
  - "layout-diffusion"
  - "layout-generation"
datasets:
  - "creative-graphic-design/Rico"
  - "creative-graphic-design/PubLayNet"
model-index:
  - name: "LayoutDiffusion"
    results:
      - task:
          type: "other"
          name: "Layout generation"
        dataset:
          type: "creative-graphic-design/Rico"
          name: "RICO25"
          config: "ui-screenshots-and-hierarchies-with-semantic-annotations"
          split: "vendor parity fixture"
        metrics:
          - type: "vendor-parity"
            value: "see Parity Results"
            name: "Vendor parity"
---

<!-- --8<-- [start:card] -->

# Model Card for LayoutDiffusion

[![arXiv](https://img.shields.io/static/v1?label=arXiv&message=2303.11589&color=b31b1b&style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2303.11589)
![venue](https://img.shields.io/static/v1?label=venue&message=ICCV+2023&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=review-needed&color=yellow&style=flat-square)
![base](https://img.shields.io/static/v1?label=base&message=diffusers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=RICO25&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/Rico)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=PubLayNet&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/PubLayNet)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=tolerance-verified&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=not-published&color=orange&style=flat-square&logo=huggingface&logoColor=white)

LayoutDiffusion generates mobile screen and document layouts. You can generate one from scratch, start from a list of element types, or refine an existing layout. The paper appeared at ICCV 2023. This package offers it as a [`🧨diffusers`](https://huggingface.co/docs/diffusers/index)-style pipeline.

The authors released trained weights. The converted versions are not on the Hub yet, so you convert the weights yourself with one script.

## Model Details

### Model Description

LayoutDiffusion is a discrete diffusion model. It writes a layout as a sequence of tokens: one for the type of each element and four for its box, on a grid of 128 positions. Generation from scratch starts with every type and box masked and runs 200 steps. The first 40 steps choose the types and rough positions. The other 160 steps mainly move the positions, usually to nearby values.

The output has up to 20 elements: boxes (`bbox`), integer labels (`labels`), a flag that marks the slots in use (`mask`), and the label names (`id2label`). Boxes are center `xywh` values between 0 and 1.

- **Developed by:** Junyi Zhang et al.
- **Shared by:** creative-graphic-design.
- **Model type:** content-agnostic; task: task-agnostic; conditioning: unconditional, label, refinement.
- **Language(s) (NLP):** not applicable.
- **License:** unknown.

### Model Sources

- **Repository:** [LayoutDiffusion in microsoft/LayoutGeneration](https://github.com/microsoft/LayoutGeneration/tree/main/LayoutDiffusion)
- **Paper:** [LayoutDiffusion: Improving Graphic Layout Generation by Discrete Diffusion Probabilistic Models](https://arxiv.org/abs/2303.11589)
- **Released weights:** [Junyi42/layoutdiffusion](https://huggingface.co/Junyi42/layoutdiffusion)

## Supported Checkpoints

| Checkpoint | Hub ID                                                                                                                            | Status        |
| ---------- | --------------------------------------------------------------------------------------------------------------------------------- | ------------- |
| RICO25     | [`creative-graphic-design/layout-diffusion-rico25`](https://huggingface.co/creative-graphic-design/layout-diffusion-rico25)       | not-published |
| PubLayNet  | [`creative-graphic-design/layout-diffusion-publaynet`](https://huggingface.co/creative-graphic-design/layout-diffusion-publaynet) | not-published |

## Uses

### Direct Use

Use LayoutDiffusion to generate or refine layouts of mobile app screens (RICO25) or document pages (PubLayNet). Every call needs `sampling`, and `condition_type` sets the task:

| `condition_type` | Inputs                                       | Effect                                                                            |
| ---------------- | -------------------------------------------- | --------------------------------------------------------------------------------- |
| `unconditional`  | optional `num_elements` (random if left out) | generates types, positions and sizes                                              |
| `label`          | `labels`, `num_elements`                     | starts from the types and random boxes, and runs only the last 160 steps          |
| `refinement`     | `labels`, `bbox`, optional `mask`            | starts from the layout and runs only the last 50 (RICO25) or 60 (PubLayNet) steps |

Other condition types, such as `completion` and `label_size`, raise `NotImplementedError`.

### Downstream Use

The boxes can be rendered as screen or page mockups, or used to compare layout generation models.

### Out-of-Scope Use

LayoutDiffusion does not look at images or read text, so it cannot place elements around the content of a poster or photo.

## Bias, Risks, and Limitations

- With `label` and `refinement`, the given types can change during generation, more often for unusual combinations of types. Compare `out.labels` with your input. For `label`, this package uses the types only as a starting point, while the original code also shows them to the network at every step.
- With `label`, always set `num_elements` to the number of labels, and do not pass `bbox`. Otherwise the number of elements can differ from the number of labels.
- To generate several layouts in one call, set `batch_size` to their number and pass `num_elements` as a list with one value per layout. With `label`, this is also needed when `labels` has several rows: without `batch_size`, only the first layout is generated. `refinement` does not need it.
- The model knows only the element types of RICO25 or PubLayNet.
- Boxes fall on a grid of 128 positions per axis.
- The model generates at most 20 elements. A larger `num_elements` is reduced to 20.
- Generated elements can overlap or be misaligned.

### Recommendations

Generate several layouts with different `seed` values and choose among them.

## How to Get Started with the Model

Install the package with the shared `laygen` library:

```bash
pip install \
  "laygen @ https://github.com/creative-graphic-design/design-generators/archive/main.zip#subdirectory=lib/laygen" \
  "layout-diffusion @ https://github.com/creative-graphic-design/design-generators/archive/main.zip#subdirectory=models/layout-diffusion"
```

Then clone the repository and follow [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-diffusion/REPRODUCING.md) to download and convert the released weights. The RICO25 pipeline is written to `.cache/layout-diffusion/converted/layout-diffusion-rico25`.

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --package layout-diffusion
uv run --package layout-diffusion python
```

Generate a layout from scratch:

```python
from layout_diffusion import LayoutDiffusionPipeline
from layout_diffusion.sampling import LayoutDiffusionSamplingConfig

path = ".cache/layout-diffusion/converted/layout-diffusion-rico25"
# After Hub publication: from_pretrained("creative-graphic-design/layout-diffusion-rico25")
pipe = LayoutDiffusionPipeline.from_pretrained(path)
sampling = LayoutDiffusionSamplingConfig()
out = pipe(condition_type="unconditional", seed=0, sampling=sampling)

print(out.bbox)
print(out.labels)
print(out.mask)
```

`out.bbox` has shape `(1, 20, 4)`. Skip the slots where `out.mask` is `False`.

While the pipeline loads, a message says that no `safetensors` file was found. This is expected: the conversion script saves the weights in PyTorch's own format.

Generate a layout from three element types, here a text, an image and an icon. `out.id2label` lists the ids of all types. Set `num_elements` to the number of labels:

```python
out = pipe(
    condition_type="label",
    labels=[[0, 1, 2]],
    num_elements=3,
    seed=0,
    sampling=sampling,
)
print([out.id2label[int(label)] for label in out.labels[out.mask]])
```

## Training Details

### Training Data

| Dataset   | Dataset ID                                                                                                                                                               | Notes                                |
| --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------ |
| RICO25    | [`creative-graphic-design/Rico`](https://huggingface.co/datasets/creative-graphic-design/Rico), configuration `ui-screenshots-and-hierarchies-with-semantic-annotations` | Mobile app screens, 25 element types |
| PubLayNet | [`creative-graphic-design/PubLayNet`](https://huggingface.co/datasets/creative-graphic-design/PubLayNet)                                                                 | Document pages, 5 element types      |

This package trains on the token files that the authors prepared, not on these Hub datasets. Its own loader for the Hub datasets does not work: it stops with an error at the first row.

### Training Procedure

The released weights were trained by the authors. This package can also train LayoutDiffusion on both datasets, but models trained here have a worse FID than models trained with the original code. The values are 2.13 against 1.85 on RICO25 and 8.16 against 7.67 on PubLayNet (lower is better). On PubLayNet, elements also line up less well: the alignment score is 1.7 times as high (lower is better). To generate layouts, use the converted released weights. [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-diffusion/TRAINING.md) has the commands and full results.

## Evaluation

### Parity Results

One layout per dataset was compared. With the released weights, the same random numbers and the same number of elements, this package generates the same layout as the original code. The raw network output is the same within a small tolerance.

The same `seed` value does not give the same layout in both versions: with `seed`, this package draws its random numbers from a separate generator.

| Dataset   | What was compared                 | Amount          | Result                                                                                                        |
| --------- | --------------------------------- | --------------- | ------------------------------------------------------------------------------------------------------------- |
| RICO25    | Token ids of a masked start input | 121 tokens      | equal                                                                                                         |
| RICO25    | Noise schedule                    | selected values | equal                                                                                                         |
| RICO25    | Network output                    | 1 pass          | equal within `rtol=2e-5, atol=2e-4`; largest absolute difference 1.0e-05, largest relative difference 5.9e-03 |
| RICO25    | One layout generated from scratch | 121 tokens      | equal                                                                                                         |
| PubLayNet | Token ids of a masked start input | 121 tokens      | equal                                                                                                         |
| PubLayNet | Noise schedule                    | selected values | equal                                                                                                         |
| PubLayNet | Network output                    | 1 pass          | equal within `rtol=2e-5, atol=2e-4`; largest absolute difference 5.7e-06, largest relative difference 5.6e-04 |
| PubLayNet | One layout generated from scratch | 121 tokens      | equal                                                                                                         |

The conversion of boxes and labels to tokens, and generation with `label` and `refinement`, were not compared. For `label`, the two versions differ; see [Bias, Risks, and Limitations](#bias-risks-and-limitations).

## Reproducibility

[REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-diffusion/REPRODUCING.md) downloads and converts the released weights, loads them, and reruns the comparison with the original code.

## License

Repository wrapper code is Apache-2.0. The LayoutDiffusion folder of the original repository has no license file of its own; it contains only the license of its bundled copy of [`🤗transformers`](https://huggingface.co/docs/transformers/index). The repository as a whole has an MIT license, and the authors' weights page is marked MIT. It is not confirmed which license covers LayoutDiffusion. Do not present the converted weights as open source until the authors confirm the license.

## Citation

```bibtex
@inproceedings{zhang2023layoutdiffusion,
  title = {LayoutDiffusion: Improving Graphic Layout Generation by Discrete Diffusion Probabilistic Models},
  author = {Junyi Zhang and Jiaqi Guo and Shizhao Sun and Jian-Guang Lou and Dongmei Zhang},
  booktitle = {ICCV},
  year = {2023}
}
```

<!-- --8<-- [end:card] -->
