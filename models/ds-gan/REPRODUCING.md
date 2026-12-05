# Reproducing DS-GAN Agreement

This guide reproduces the original-implementation agreement checks for the released PKU PosterLayout DS-GAN checkpoint and its test split.

| Workflow         | Dataset                 | Checkpoint                | Comparison scope                                                         |
| ---------------- | ----------------------- | ------------------------- | ------------------------------------------------------------------------ |
| PKU PosterLayout | Test split, 905 layouts | Released DS-GAN Epoch 300 | Class probabilities, boxes, processor pixels, and decoded public outputs |

Workflow order: Get Assets → Check Data → Generate References → Convert Checkpoints → Smoke-Test Loading → Run Parity Checks.

## Prerequisites

Run each script from the repository root with the `ds-gan` workspace package available through `uv`.
Initialize the PosterLayout submodule before reference generation with `git submodule update --init vendor/posterlayout-cvpr2023`.
Set `GPU_ID` to one selected device index or UUID, then prefix reference-generation and parity commands with `CUDA_VISIBLE_DEVICES="${GPU_ID}"`.
Reference generation and parity require one selected CUDA device. Asset downloads use CPU and network access; checkpoint conversion and smoke inference run on the host CPU. Minimum system RAM and GPU memory requirements have not been measured.
The scripts use `.cache/ds-gan/` and do not modify the vendor submodule.

| Step                | Availability and required inputs                  | Runtime and extras    | Resources and evidence               | Outputs  |
| ------------------- | ------------------------------------------------- | --------------------- | ------------------------------------ | -------- |
| Get Assets          | Runnable                                          | `uv; download`        | CPU/network; no GPU                  | cache    |
| Check Data          | Not applicable: no independent data check exists. | None                  | None                                 | none     |
| Generate References | Runnable                                          | `uv; vendor`          | One CUDA device; memory not measured | fixture  |
| Convert Checkpoints | Runnable                                          | `uv; core`            | Host CPU; memory not measured        | pipeline |
| Smoke-Test Loading  | Runnable                                          | `uv; core`            | Host CPU; memory not measured        | shapes   |
| Run Parity Checks   | Runnable                                          | `uv; training+vendor` | One CUDA device; memory not measured | report   |

## Get Assets

Download the released checkpoint and ResNet backbones with the public PKU test canvases and saliency maps used by the parity workflow.
The downloader stores these files under `.cache/ds-gan/original/` and test assets under `.cache/ds-gan/original/Dataset/test/`.

```bash
bash models/ds-gan/reproduce/get-assets.sh
```

## Check Data

Not applicable: the existing workflow has no independent data check.

## Generate References

Run the vendored PosterLayout implementation with seed `0` and batch size `4` using the downloaded assets, initialized submodule, and one selected CUDA device.
The command writes `.cache/ds-gan/fixtures/pku/reference_seed0.pt` for parity tests.

```bash
bash models/ds-gan/reproduce/generate-references.sh
```

## Convert Checkpoints

Convert the downloaded checkpoint into a [`🤗transformers`](https://huggingface.co/docs/transformers/index)-style pipeline directory with model weights, config, processor files, and a model card.
The pipeline is written to `.cache/ds-gan/converted/ds-gan-pku-posterlayout/`.

```bash
bash models/ds-gan/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

Load the converted pipeline from `.cache/ds-gan/converted/ds-gan-pku-posterlayout/` with `from_pretrained` and run local CPU inference.
The expected bbox shape is `(1, 32, 4)`, with matching label and mask shapes.

```bash
bash models/ds-gan/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

Run the vendor parity tests against the original checkpoint, generated fixture, and test assets with the initialized submodule and one selected CUDA device.

```bash
bash models/ds-gan/reproduce/run-parity-checks.sh
```

## Results and Limitations

Expected comparison for the 905-layout fixture:

```text
class_probs: shape=(905, 32, 4), values=115840, max_abs=0.0, mismatched=0
bbox: shape=(905, 32, 4), values=115840, max_abs=0.0, mismatched=0
processor pixel_values: max_abs=0.0, mismatched=0
public bbox/labels/mask: exact equality
```

This workflow does not cover training or evaluation on other datasets.
