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

[Layout-Corrector](https://arxiv.org/abs/2409.16689) scores and re-masks low-confidence layout tokens during [LayoutDM](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-dm/README.md) discrete diffusion sampling to improve layout fidelity, exposed as a [`🧨diffusers`](https://huggingface.co/docs/diffusers/index)-compatible pipeline.

## Model Details

### Model Description

Layout-Corrector refines candidate layouts by running a training-free correction stage on top of [LayoutDM](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-dm/README.md), a discrete diffusion generator that samples layout tokens through a denoising loop. It accepts starter layouts or nested LayoutDM samples and returns corrected element boxes, labels, masks, and optional correction traces. Public outputs use normalized center `xywh` boxes in `[0, 1]`, dataset-local integer labels, a valid-element `mask`, and `id2label`.

- **Developed by:** Shoma Iwai et al.
- **Shared by:** creative-graphic-design.
- **Model type:** content-agnostic; task: task-agnostic; conditioning: unconditional, label, label_size, completion, refinement.
- **Language(s) (NLP):** not applicable.
- **License:** MIT.

### Model Sources

- **Repository:** [Layout-Corrector repository](https://github.com/line/Layout-Corrector)
- **Paper:** [arXiv 2409.16689](https://arxiv.org/abs/2409.16689)

## Supported Checkpoints

| Checkpoint | Hub ID                                                                                                                            | Status        |
| ---------- | --------------------------------------------------------------------------------------------------------------------------------- | ------------- |
| RICO25     | [`creative-graphic-design/layout-corrector-rico25`](https://huggingface.co/creative-graphic-design/layout-corrector-rico25)       | not-published |
| PubLayNet  | [`creative-graphic-design/layout-corrector-publaynet`](https://huggingface.co/creative-graphic-design/layout-corrector-publaynet) | not-published |
| Crello     | [`creative-graphic-design/layout-corrector-crello`](https://huggingface.co/creative-graphic-design/layout-corrector-crello)       | not-published |

## Uses

### Direct Use

Use Layout-Corrector together with LayoutDM to refine unconditional or conditional UI and document layouts by re-masking low-confidence tokens during denoising.

The primary use case is to combine a LayoutDM generator with a matching Layout-Corrector confidence model:

```python
from layout_corrector import LayoutCorrectorModel, LayoutCorrectorPipeline
from layout_dm import LayoutDMPipeline

layout_dm = LayoutDMPipeline.from_pretrained(
    ".cache/layout-dm/converted/layoutdm-rico25",
)
corrector = LayoutCorrectorModel.from_pretrained(
    ".cache/layout-corrector/converted/layout-corrector-rico25-smoke",
    subfolder="corrector",
)
# After Hub publication: use "creative-graphic-design/layoutdm-rico25" and
# "creative-graphic-design/layout-corrector-rico25".

pipe = LayoutCorrectorPipeline(layout_dm=layout_dm, corrector=corrector)
out = pipe(
    batch_size=1,
    seed=0,
    sampling="deterministic",
    corrector_t_list=(10, 20, 30),
    return_intermediates=True,
)

print(out.bbox.shape)
print(out.labels.shape)
print(out.id2label[int(out.labels[out.mask][0])])
print(out.scores.shape)
```

For that `return_intermediates=True` call, `out.scores` stores the
Layout-Corrector confidence scores collected at the selected correction
timesteps.

Without the corrector, LayoutDM samples the next layout tokens directly from its denoiser predictions. With the corrector, low-confidence reconstructed tokens are re-masked at selected timesteps, which gives LayoutDM another chance to regenerate uncertain positions and can reduce layout sticking.

```text
LayoutDM denoiser logits
        |
        v
reconstruct x0 tokens
        |
        v
Layout-Corrector confidence score
        |
        v
re-mask low-confidence tokens
        |
        v
LayoutDM samples the next step
```

Conditional generation follows the nested LayoutDM processor path:

| `condition_type`                                                 | Required inputs                   | Effect                                                |
| ---------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------- |
| `unconditional`                                                  | none                              | samples with nested LayoutDM, then applies correction |
| `label`                                                          | `labels`, `bbox`, optional `mask` | keeps labels fixed and corrects sampled geometry      |
| `label_size`                                                     | `labels`, `bbox`, optional `mask` | keeps labels and element sizes fixed                  |
| `completion`                                                     | `labels`, `bbox`, optional `mask` | preserves provided elements and completes the layout  |
| `refinement`                                                     | `labels`, `bbox`, optional `mask` | refines the provided layout                           |
| `text`, `content_image`, `relation`, `hierarchical`, `retrieval` | not applicable                    | raises `NotImplementedError` through nested LayoutDM  |

```python
labels = [[1, 2, 3]]
bbox = [[[0.2, 0.2, 0.1, 0.1], [0.5, 0.5, 0.2, 0.2], [0.7, 0.7, 0.1, 0.2]]]
mask = [[True, True, True]]

out = pipe(
    condition_type="label",
    labels=labels,
    bbox=bbox,
    mask=mask,
    seed=0,
)
print(out.bbox.shape)
```

### Downstream Use

Generated layouts may feed rendering, design tooling, layout evaluation, or downstream content placement systems after task-specific validation.

### Out-of-Scope Use

Do not use Layout-Corrector without a compatible LayoutDM generator, for content-aware poster placement over images, or for production UI layouts without accessibility and visual review.

## Bias, Risks, and Limitations

Generated layouts inherit the label vocabularies, token discretization, and annotation limits of RICO25, PubLayNet, and Crello.

### Recommendations

Re-run the agreement-check suite against the original implementation before publishing converted checkpoints or comparing new results.

## How to Get Started with the Model

Install the package directly from this repository. The command includes the shared packages required by the pipeline.

```bash
pip install \
  "laygen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen" \
  "layout-dm @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/layout-dm" \
  "layout-corrector @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/layout-corrector"
```

Clone this repository, install the workspace member, and run the download and conversion steps in [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-corrector/REPRODUCING.md). Those steps create `.cache/layout-corrector/converted/layout-corrector-rico25-smoke`.

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --package layout-corrector
uv run --package layout-corrector python
```

```python
from layout_corrector import LayoutCorrectorPipeline

path = ".cache/layout-corrector/converted/layout-corrector-rico25-smoke"
# After Hub publication: from_pretrained("creative-graphic-design/layout-corrector-rico25")
pipe = LayoutCorrectorPipeline.from_pretrained(path)
out = pipe(batch_size=1, seed=0, num_inference_steps=1, sampling="deterministic")

print(out.bbox.shape)
print(out.labels.shape)
print(out.id2label[int(out.labels[out.mask][0])])
```

## Training Details

### Training Data

| Dataset   | Dataset ID                                                                                               | Notes                                                    |
| --------- | -------------------------------------------------------------------------------------------------------- | -------------------------------------------------------- |
| RICO25    | [`creative-graphic-design/Rico`](https://huggingface.co/datasets/creative-graphic-design/Rico)           | ui-screenshots-and-hierarchies-with-semantic-annotations |
| PubLayNet | [`creative-graphic-design/PubLayNet`](https://huggingface.co/datasets/creative-graphic-design/PubLayNet) | default                                                  |
| Crello    | [`cyberagent/crello`](https://huggingface.co/datasets/cyberagent/crello)                                 | canonical upstream dataset source                        |

The converted checkpoints follow the original Layout-Corrector release and use the authors' released preprocessing package for exact agreement fixtures. For Crello, [`cyberagent/crello`](https://huggingface.co/datasets/cyberagent/crello) is the canonical Hugging Face dataset source for processor/data-path documentation; the authors' processed splits remain the agreement baseline because they are the released preprocessing artifact.

### Training Procedure

This package ports released behavior and does not retrain the method in this repository.
Full-run trained-checkpoint reproduction is not claimed; package verification covers staged training-step agreement checks only.

#### Preprocessing

Inputs and outputs are normalized to the public layout schema at package boundaries. Boxes, tokens, prompts, or analog bits that follow the original implementation stay inside package adapters and fixtures used for agreement checks.

#### Training Hyperparameters

- **Training regime:** original upstream training; not rerun in this repository.

#### Speeds, Sizes, Times

Training-time and carbon measurements are unknown.

## Evaluation

### Testing Data, Factors & Metrics

#### Testing Data

Agreement checks use local-only generated fixtures and converted checkpoint directories. Large generated tensors, images, weights, and downloaded artifacts are not committed.

#### Factors

Agreement results are reported separately by dataset, checkpoint, condition mode, seed, or prompt fixture where the package has recorded evidence.

#### Metrics

Metrics are exact tensor equality, exact token or byte equality, or an explicitly stated numeric tolerance against the original implementation.

### Parity Results

| Dataset   | Seed | Compared path                                                           |             Cases | Assertion                              |
| --------- | ---: | ----------------------------------------------------------------------- | ----------------: | -------------------------------------- |
| RICO25    |    0 | original-implementation corrector logits vs. converted corrector logits | 1 synthetic batch | `torch.allclose(atol=1e-5, rtol=1e-5)` |
| RICO25    |    1 | original-implementation corrector logits vs. converted corrector logits | 1 synthetic batch | `torch.allclose(atol=1e-5, rtol=1e-5)` |
| RICO25    |    2 | original-implementation corrector logits vs. converted corrector logits | 1 synthetic batch | `torch.allclose(atol=1e-5, rtol=1e-5)` |
| PubLayNet |    0 | original-implementation corrector logits vs. converted corrector logits | 1 synthetic batch | `torch.allclose(atol=1e-5, rtol=1e-5)` |
| PubLayNet |    1 | original-implementation corrector logits vs. converted corrector logits | 1 synthetic batch | `torch.allclose(atol=1e-5, rtol=1e-5)` |
| PubLayNet |    2 | original-implementation corrector logits vs. converted corrector logits | 1 synthetic batch | `torch.allclose(atol=1e-5, rtol=1e-5)` |
| Crello    |    0 | original-implementation corrector logits vs. converted corrector logits | 1 synthetic batch | `torch.allclose(atol=1e-5, rtol=1e-5)` |
| Crello    |    1 | original-implementation corrector logits vs. converted corrector logits | 1 synthetic batch | `torch.allclose(atol=1e-5, rtol=1e-5)` |
| Crello    |    2 | original-implementation corrector logits vs. converted corrector logits | 1 synthetic batch | `torch.allclose(atol=1e-5, rtol=1e-5)` |

## Reproducibility

See [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-corrector/REPRODUCING.md) for the commands that download original-implementation assets, generate reference outputs, run agreement checks, convert checkpoints, and smoke-test local loading.

## Environmental Impact

No new model training is performed by these conversion packages. Conversion and parity costs depend on the selected checkpoint and local hardware.

## Technical Specifications

### Model Architecture and Objective

Layout-Corrector combines a base LayoutDM denoising pipeline with a confidence model that scores reconstructed layout tokens. Low-confidence positions can be masked and regenerated during selected timesteps, producing corrected boxes, labels, masks, score tensors, and optional correction traces.

### Compute Infrastructure

Agreement-check commands are intended for one explicitly selected GPU when the original implementation requires CUDA.

#### Hardware

CPU is sufficient for import and most smoke tests. CUDA is required for heavyweight agreement checks when the original implementation requires it.

#### Software

Use `uv run --package layout-corrector ...` from the repository root so workspace dependency sources and extras resolve correctly.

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
