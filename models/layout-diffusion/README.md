---
language:
  - en
license: "other"
license_name: "review-needed"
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

This package ports [LayoutDiffusion](https://arxiv.org/abs/2303.11589), the ICCV 2023 discrete layout diffusion model, into a [`🧨diffusers`](https://huggingface.co/docs/diffusers/index)-style package for RICO25 and PubLayNet.

## Model Details

### Model Description

LayoutDiffusion is a discrete `diffusers` pipeline for RICO25 and PubLayNet layouts. It samples tokenized label and box sequences with unconditional, label-conditioned, and refinement modes, then converts original-implementation token coordinates into the shared layout schema. Public outputs use normalized center `xywh` boxes in `[0, 1]`, dataset-local integer labels, a valid-element `mask`, and `id2label`.

- **Developed by:** Junyi Zhang et al.
- **Shared by:** creative-graphic-design.
- **Model type:** content-agnostic; task: task-agnostic; conditioning: unconditional, label, refinement.
- **Language(s) (NLP):** not applicable.
- **License:** unknown.

### Model Sources

- **Repository:** [Microsoft LayoutGeneration LayoutDiffusion](https://github.com/microsoft/LayoutGeneration/tree/main/LayoutDiffusion) is the vendored source under `vendor/ms-layout-generation/LayoutDiffusion`; original checkpoint assets are downloaded from [Junyi42/layoutdiffusion](https://huggingface.co/Junyi42/layoutdiffusion).
- **Paper:** [arXiv 2303.11589](https://arxiv.org/abs/2303.11589)

## Supported Checkpoints

| Checkpoint | Hub ID                                                                                                                            | Status        |
| ---------- | --------------------------------------------------------------------------------------------------------------------------------- | ------------- |
| RICO25     | [`creative-graphic-design/layout-diffusion-rico25`](https://huggingface.co/creative-graphic-design/layout-diffusion-rico25)       | not-published |
| PubLayNet  | [`creative-graphic-design/layout-diffusion-publaynet`](https://huggingface.co/creative-graphic-design/layout-diffusion-publaynet) | not-published |

## Uses

### Direct Use

Use this package for research inference, conversion checks, and agreement checks against the original implementation for generated layouts.

| `condition_type`                                                                             | Required inputs                   | Effect                                  |
| -------------------------------------------------------------------------------------------- | --------------------------------- | --------------------------------------- |
| `unconditional`                                                                              | none                              | samples labels and geometry             |
| `label`                                                                                      | `labels`, optional `num_elements` | keeps labels fixed and samples geometry |
| `refinement`                                                                                 | `bbox`, `labels`, `mask`          | refines an encoded layout               |
| `label_size`, `completion`, `text`, `content_image`, `relation`, `hierarchical`, `retrieval` | not applicable                    | raises `NotImplementedError`            |

### Downstream Use

Generated layouts may feed rendering, design tooling, layout evaluation, or downstream content placement systems after task-specific validation.

### Out-of-Scope Use

Do not treat generated layouts as production accessibility annotations, OCR output, semantic scene understanding, or license-cleared design assets without separate review.

## Bias, Risks, and Limitations

The converted behavior follows the upstream checkpoints, prompt fixtures, and datasets. Dataset coverage, label vocabularies, and layout quality inherit the limits of those sources.

### Recommendations

Re-run the agreement-check suite against the original implementation before publishing converted checkpoints or comparing new results.

## How to Get Started with the Model

Install the package directly from this repository. The command includes shared packages when they are not published on PyPI.

```bash
pip install \
  "laygen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen" \
  "layout-diffusion @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/layout-diffusion"
```

Clone this repository, install the workspace member, and run the download and conversion steps in [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-diffusion/REPRODUCING.md). Those steps create `.cache/layout-diffusion/converted/layout-diffusion-rico25`.

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --package layout-diffusion
uv run --package layout-diffusion python
```

```python
from layout_diffusion import LayoutDiffusionPipeline

path = ".cache/layout-diffusion/converted/layout-diffusion-rico25"
# After Hub publication: from_pretrained("creative-graphic-design/layout-diffusion-rico25")
pipe = LayoutDiffusionPipeline.from_pretrained(path)
out = pipe(batch_size=1, condition_type="unconditional", seed=0)

print(out.bbox.shape)
print(out.labels.shape)
print(out.id2label[int(out.labels[out.mask][0])])
```

```python
out = pipe(condition_type="label", labels=[[0, 1, 2]], seed=0)
print(out.bbox.shape)
```

## Training Details

### Training Data

| Dataset   | Dataset ID                                                                                               | Notes                                                    |
| --------- | -------------------------------------------------------------------------------------------------------- | -------------------------------------------------------- |
| RICO25    | [`creative-graphic-design/Rico`](https://huggingface.co/datasets/creative-graphic-design/Rico)           | ui-screenshots-and-hierarchies-with-semantic-annotations |
| PubLayNet | [`creative-graphic-design/PubLayNet`](https://huggingface.co/datasets/creative-graphic-design/PubLayNet) | default                                                  |

### Training Procedure

Package-local training is available through LightningCLI configs under [`configs/training`](https://github.com/creative-graphic-design/design-generators/tree/main/models/layout-diffusion/configs/training). Staged training reproduction against the original implementation is complete for RICO25 and PubLayNet at training-seed n=3: RICO25 is statistically equivalent, and PubLayNet matches on structural metrics with small FID/Alignment endpoint residuals documented in [`TRAINING.md`](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-diffusion/TRAINING.md). The full-run configs reproduce the original code's effective GPU behavior, which uses uniform timestep sampling because the original loss-history importance sampler never activates in the documented GPU run configuration.

#### Preprocessing

Inputs and outputs are normalized to the public layout schema at package boundaries. Training uses lexicographic `ltrb` layout token sequences so package-local runs can be compared against the original `RICO_ltrb_lex` and `PublayNet_ltrb_lex` streams.

#### Training Hyperparameters

- **Training regime:** categorical diffusion over LayoutDiffusion token ids with `gaussian_refine_pow2.5`, 200 diffusion steps, `training_mode=discrete1`, uniform timestep sampling (the original code's effective GPU behavior; its loss-history importance sampler never activates in the documented run configuration), auxiliary loss, AdamW, disabled gradient clipping, EMA `0.9999`, and training seeds `102`/`103`/`104`.
- **RICO25:** learning rate `4e-5`, batch size `64`, LR anneal steps `175000`, vocabulary size `159`.
- **PubLayNet:** learning rate `5e-5`, batch size `64`, LR anneal steps `400000`, vocabulary size `139`.

#### Speeds, Sizes, Times

Full-run training-time and carbon measurements are not available yet.

## Evaluation

### Testing Data, Factors & Metrics

#### Testing Data

Agreement checks use local-only generated fixtures and converted checkpoint directories. Large generated tensors, images, weights, and downloaded artifacts are not committed.

#### Factors

Agreement results are reported separately by dataset, checkpoint, condition mode, seed, or prompt fixture where the package has recorded evidence.

#### Metrics

Metrics are exact tensor equality, exact token or byte equality, or an explicitly stated numeric tolerance against the original implementation.

### Parity Results

| Dataset   | Comparison target         |              Cases | Agreement criterion      | Result                                     |
| --------- | ------------------------- | -----------------: | ------------------------ | ------------------------------------------ |
| RICO25    | Tokenizer ids             |         121 tokens | exact id match           | 121/121                                    |
| RICO25    | Scheduler buffers         | 1 schedule fixture | exact tensor match       | pass                                       |
| RICO25    | Denoiser logits           |     1 forward pass | `rtol=2e-5`, `atol=2e-4` | max abs `1.0252e-05`, max rel `5.9171e-03` |
| RICO25    | Full unconditional sample |         121 tokens | exact id match           | 121/121                                    |
| PubLayNet | Tokenizer ids             |         121 tokens | exact id match           | 121/121                                    |
| PubLayNet | Scheduler buffers         | 1 schedule fixture | exact tensor match       | pass                                       |
| PubLayNet | Denoiser logits           |     1 forward pass | `rtol=2e-5`, `atol=2e-4` | max abs `5.7220e-06`, max rel `5.6200e-04` |
| PubLayNet | Full unconditional sample |         121 tokens | exact id match           | 121/121                                    |

## Reproducibility

See [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-diffusion/REPRODUCING.md) for released-checkpoint conversion commands, and [`TRAINING.md`](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-diffusion/TRAINING.md) for package-local LightningCLI training, staged training checks, and current training-reproduction status.

## Environmental Impact

No new model training is performed by these conversion packages. Conversion and parity costs depend on the selected checkpoint and local hardware.

## Technical Specifications

### Model Architecture and Objective

LayoutDiffusion uses a discrete diffusion model over layout token sequences for RICO25 and PubLayNet. The processor handles unconditional, label-conditioned, and refinement modes before decoding generated label and coordinate tokens into normalized layout outputs.

### Compute Infrastructure

Agreement-check commands are intended for one explicitly selected GPU when the original implementation requires CUDA.

#### Hardware

CPU is sufficient for import and most smoke tests. CUDA is required for heavyweight agreement checks when the original implementation requires it.

#### Software

Use `uv run --package layout-diffusion ...` from the repository root so workspace dependency sources and extras resolve correctly.

## License

Repository wrapper code is Apache-2.0. The original LayoutDiffusion checkout does not include a LayoutDiffusion-specific top-level license; only the vendored [`🤗transformers`](https://huggingface.co/docs/transformers/index) license is present. Converted weights should not claim an OSS license until upstream license status is confirmed.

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
