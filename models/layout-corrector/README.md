---
language:
  - en
license: "mit"
library_name: "diffusers"
pipeline_tag: "other"
tags:
  - "layout-corrector"
  - "layout-generation"
datasets:
  - "creative-graphic-design/Rico"
  - "creative-graphic-design/PubLayNet"
  - "cyberagent/crello"
model-index:
  - name: "Layout-Corrector"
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

# Model Card for Layout-Corrector

[![arXiv](https://img.shields.io/static/v1?label=arXiv&message=2409.16689&color=b31b1b&style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2409.16689)
![venue](https://img.shields.io/static/v1?label=venue&message=arXiv+2024&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=MIT&color=green&style=flat-square&logo=opensourceinitiative&logoColor=white)
![base](https://img.shields.io/static/v1?label=base&message=diffusers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=RICO25&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/Rico)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=PubLayNet&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/PubLayNet)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=Crello&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/cyberagent/crello)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=tolerance-verified&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=not-published&color=orange&style=flat-square&logo=huggingface&logoColor=white)

Layout-Corrector improves the layouts that [LayoutDM](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-dm/README.md) generates. During generation, it finds the parts of a layout that look wrong and lets LayoutDM generate them again. It covers mobile screens and document pages. The paper is from 2024. This package offers it as a [`🧨diffusers`](https://huggingface.co/docs/diffusers/index)-style pipeline.

The authors released trained weights. The converted versions are not on the Hub yet, so you convert the weights yourself with one script.

## Model Details

### Model Description

Layout-Corrector refines candidate layouts by running a training-free correction stage on top of [LayoutDM](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-dm/README.md). LayoutDM generates a layout as a sequence of tokens over 100 steps. "Training-free" refers to LayoutDM: its weights do not change. The corrector itself is a trained network.

LayoutDM alone tends to keep early mistakes, because a token that is set rarely changes later. The paper calls this layout sticking. The 100 steps are numbered from 99 down to 0. At three chosen steps near the end (30, 20 and 10 by default), the corrector gives each token a score and hides the tokens with low scores. LayoutDM then fills them in again:

```text
LayoutDM predicts all tokens of the layout
        |
        v
the corrector scores each token
        |
        v
tokens with low scores are hidden
        |
        v
LayoutDM continues and fills in the hidden tokens
```

The output has up to 25 elements: boxes (`bbox`), integer labels (`labels`), a flag that marks the slots in use (`mask`), and the label names (`id2label`). Boxes are center `xywh` values between 0 and 1.

- **Developed by:** Shoma Iwai et al.
- **Shared by:** creative-graphic-design.
- **Model type:** content-agnostic; task: task-agnostic; conditioning: unconditional, label, label_size, completion, refinement.
- **Language(s) (NLP):** not applicable.
- **License:** MIT.

### Model Sources

- **Repository:** [Layout-Corrector repository](https://github.com/line/Layout-Corrector)
- **Paper:** [Layout-Corrector: Alleviating Layout Sticking Phenomenon in Discrete Diffusion Model](https://arxiv.org/abs/2409.16689)

## Supported Checkpoints

| Checkpoint | Hub ID                                                                                                                            | Status        |
| ---------- | --------------------------------------------------------------------------------------------------------------------------------- | ------------- |
| RICO25     | [`creative-graphic-design/layout-corrector-rico25`](https://huggingface.co/creative-graphic-design/layout-corrector-rico25)       | not-published |
| PubLayNet  | [`creative-graphic-design/layout-corrector-publaynet`](https://huggingface.co/creative-graphic-design/layout-corrector-publaynet) | not-published |
| Crello     | [`creative-graphic-design/layout-corrector-crello`](https://huggingface.co/creative-graphic-design/layout-corrector-crello)       | not-published |

The conversion script in the walkthrough builds the RICO25 pipeline. The commands for PubLayNet are [below](#how-to-get-started-with-the-model). For Crello, only the corrector network can be converted, because the LayoutDM package supports only RICO25 and PubLayNet.

## Uses

### Direct Use

Use Layout-Corrector instead of LayoutDM alone to generate or edit layouts of mobile app screens (RICO25) or document pages (PubLayNet). `condition_type` sets the task:

| `condition_type` | Inputs                            | Effect                                                                     |
| ---------------- | --------------------------------- | -------------------------------------------------------------------------- |
| `unconditional`  | none                              | generates types, positions and sizes                                       |
| `label`          | `labels`, `bbox`, optional `mask` | keeps the types and generates positions and sizes                          |
| `label_size`     | `labels`, `bbox`, optional `mask` | keeps the types and sizes and generates positions                          |
| `completion`     | `labels`, `bbox`, optional `mask` | keeps the given elements and adds more                                     |
| `refinement`     | `labels`, `bbox`, optional `mask` | currently the same as `completion`: keeps the given elements and adds more |

Other condition types, such as `text`, `content_image` and `relation`, are not supported and raise an error.

### Downstream Use

The boxes can be rendered as screen or page mockups, or used to compare layout generation models.

### Out-of-Scope Use

Layout-Corrector works only with a LayoutDM model of the same dataset. It does not look at images or read text, so it cannot place elements around the content of a poster or photo. It cannot generate more than 25 elements.

## Bias, Risks, and Limitations

- Refinement does not work yet. The original code keeps only the types and moves positions and sizes near the given ones. This package keeps the given elements as they are.
- The number of elements cannot be set. The pipeline accepts `num_elements` but ignores it.
- `batch_size` works only for `unconditional`. In the other modes you get one layout per list in `labels`.
- Positions and sizes are rounded to a fixed set of values learned from the training data, so boxes are not exact to the pixel.
- The model knows only the element types of its dataset.
- Corrected layouts can still contain overlapping or misaligned elements.

### Recommendations

Generate several layouts with different `seed` values and choose among them.

## How to Get Started with the Model

Install the package with the shared `laygen` library and LayoutDM:

```bash
pip install \
  "laygen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen" \
  "layout-dm @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/layout-dm" \
  "layout-corrector @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/layout-corrector"
```

Then clone the repository and follow [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-corrector/REPRODUCING.md) to download and convert the released weights. The RICO25 pipeline, which includes LayoutDM, is written to `.cache/layout-corrector/converted/layout-corrector-rico25-smoke`.

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --package layout-corrector
uv run --package layout-corrector python
```

Generate a layout from scratch:

```python
from layout_corrector import LayoutCorrectorPipeline

path = ".cache/layout-corrector/converted/layout-corrector-rico25-smoke"
# After Hub publication: from_pretrained("creative-graphic-design/layout-corrector-rico25")
pipe = LayoutCorrectorPipeline.from_pretrained(path)
out = pipe(batch_size=1, condition_type="unconditional", seed=0)

print(out.bbox)
print(out.labels)
print(out.mask)
```

`out.bbox` has shape `(1, 25, 4)`. Skip the slots where `out.mask` is `False`.

For PubLayNet, run these commands after the conversion step in REPRODUCING.md. The second one loads the result. Then use `.cache/layout-corrector/converted/layout-corrector-publaynet` as the path above.

```bash
uv run --package layout-corrector --extra convert \
  models/layout-corrector/scripts/convert_original_checkpoint.py \
  --dataset publaynet \
  --corrector-job-dir .cache/layout-corrector/original/layout_corrector_starter_kit/download/pretrained_weights/publaynet/layout_corrector/0 \
  --layout-dm-dir .cache/layout-corrector/converted/layoutdm/publaynet/0 \
  --output-dir .cache/layout-corrector/converted/layout-corrector-publaynet
uv run --package layout-corrector models/layout-corrector/scripts/smoke_from_pretrained.py \
  --path .cache/layout-corrector/converted/layout-corrector-publaynet
```

Generate positions and sizes for three given element types. The values in `bbox` are placeholders here, because this mode ignores them:

```python
labels = [[1, 2, 3]]
bbox = [[[0.2, 0.2, 0.1, 0.1], [0.5, 0.5, 0.2, 0.2], [0.7, 0.7, 0.1, 0.2]]]
mask = [[True, True, True]]

out = pipe(condition_type="label", labels=labels, bbox=bbox, mask=mask, seed=0)
print(out.bbox)
```

You can also combine the corrector with a LayoutDM pipeline that you load yourself, and choose the steps at which it runs:

```python
from layout_corrector import LayoutCorrectorModel, LayoutCorrectorPipeline
from layout_dm import LayoutDMPipeline

layout_dm = LayoutDMPipeline.from_pretrained(
    ".cache/layout-corrector/converted/layoutdm/rico25/0",
)
corrector = LayoutCorrectorModel.from_pretrained(
    ".cache/layout-corrector/converted/layout-corrector-rico25-smoke",
    subfolder="corrector",
)
pipe = LayoutCorrectorPipeline(layout_dm=layout_dm, corrector=corrector)
out = pipe(
    batch_size=1,
    seed=0,
    corrector_t_list=(10, 20, 30),
    return_intermediates=True,
)
print(out.scores.shape)
```

With `return_intermediates=True`, `out.scores` holds the Layout-Corrector confidence scores of all tokens at each chosen step.

## Training Details

### Training Data

The authors trained on their own prepared versions of these datasets:

| Dataset   | Dataset ID                                                                                                                                                               | Notes                                |
| --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------ |
| RICO25    | [`creative-graphic-design/Rico`](https://huggingface.co/datasets/creative-graphic-design/Rico), configuration `ui-screenshots-and-hierarchies-with-semantic-annotations` | Mobile app screens, 25 element types |
| PubLayNet | [`creative-graphic-design/PubLayNet`](https://huggingface.co/datasets/creative-graphic-design/PubLayNet)                                                                 | Document pages, 5 element types      |
| Crello    | [`cyberagent/crello`](https://huggingface.co/datasets/cyberagent/crello)                                                                                                 | Graphic design templates             |

### Training Procedure

The released weights were trained by the authors. This package can also train the corrector for RICO25 and PubLayNet. The first 300 training steps give exactly the same values as the original code. No corrector has been trained to the end with this package, so the quality of such a model is unknown. To generate layouts, use the converted released weights. [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-corrector/TRAINING.md) has the commands and full results.

## Evaluation

### Parity Results

For the same input, the converted corrector gives the same token scores as the original code, within a small tolerance. For each dataset, the three released models were compared.

| Dataset   | What was compared                      | Amount                           | Result                              |
| --------- | -------------------------------------- | -------------------------------- | ----------------------------------- |
| RICO25    | Token scores with the released weights | 3 models, 1 generated batch each | equal within `atol=1e-5, rtol=1e-5` |
| PubLayNet | Token scores with the released weights | 3 models, 1 generated batch each | equal within `atol=1e-5, rtol=1e-5` |
| Crello    | Token scores with the released weights | 3 models, 1 generated batch each | equal within `atol=1e-5, rtol=1e-5` |

Complete layouts were also compared for RICO25 and PubLayNet, with one released model each. This package and the original code generated identical layouts from scratch, from given types, and from given types and sizes. `completion` and `refinement` were not compared.

## Reproducibility

[REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-corrector/REPRODUCING.md) downloads and converts the released weights, loads them, and reruns the comparison of the token scores with the original code. The comparison of complete layouts is described in [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-corrector/TRAINING.md).

## License

Repository wrapper code is Apache-2.0. The original Layout-Corrector implementation is released under the MIT license. The nested LayoutDM implementation is Apache-2.0.

## Citation

```bibtex
@article{iwai2024layoutcorrector,
  title = {Layout-Corrector: Alleviating Layout Sticking Phenomenon in Discrete Diffusion Model},
  author = {Iwai, Shoma and Osanai, Atsuki and Kitada, Shunsuke and Omachi, Shinichiro},
  journal = {arXiv preprint arXiv:2409.16689},
  year = {2024}
}
```

<!-- --8<-- [end:card] -->
