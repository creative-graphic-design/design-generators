# Reproducing DS-GAN

This guide downloads the authors' DS-GAN checkpoint, converts it, and checks that the converted model gives the same output as the original code. The check uses the 905 test images of PKU-PosterLayout and expects exact equality.

## Prerequisites

Run every command from the repository root. Fetch the original code first:

```bash
git submodule update --init vendor/posterlayout-cvpr2023
```

Generate References and Run Parity Checks need one CUDA GPU. Set `GPU_ID` to its index or UUID and select it for the whole session:

```bash
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
```

If you only want to use the converted model, run Get Assets, Convert Checkpoints, and Smoke-Test Loading. Memory needs have not been measured.

| Step                | Availability and required inputs                            | Runtime and extras             | Resources and evidence                          | Outputs                                               |
| ------------------- | ----------------------------------------------------------- | ------------------------------ | ----------------------------------------------- | ----------------------------------------------------- |
| Get Assets          | Runnable                                                    | `ds-gan`, `download`           | CPU; network                                    | Files in `.cache/ds-gan/original/`                    |
| Check Data          | Not applicable: DS-GAN has no standalone data-check script. | None                           | None                                            | None                                                  |
| Generate References | Runnable                                                    | `ds-gan`, `vendor`             | One GPU; downloaded files; original code        | `.cache/ds-gan/fixtures/pku/reference_seed0.pt`       |
| Convert Checkpoints | Runnable                                                    | `ds-gan`                       | CPU; downloaded checkpoint                      | Pipeline in `.cache/ds-gan/converted/`                |
| Smoke-Test Loading  | Runnable                                                    | `ds-gan`                       | CPU; converted pipeline                         | One line with output shapes                           |
| Run Parity Checks   | Runnable                                                    | `ds-gan`, `training`, `vendor` | One GPU; downloaded files and reference outputs | Pytest summary with passed, failed, and skipped tests |

## Get Assets

This step downloads the authors' checkpoint and ResNet weights, the 905 test images, and their saliency maps from Google Drive. It does not download the training data or any layout annotations. The files take about 1 GB of disk space.

```bash
bash models/ds-gan/reproduce/get-assets.sh
```

## Check Data

Not applicable: DS-GAN has no standalone data-check script.

## Generate References

This step runs the original network on the test images with seed 0 and saves its inputs and outputs for the comparison. The images are prepared by code in this repository that reimplements the original preprocessing, not by the original data loader.

```bash
bash models/ds-gan/reproduce/generate-references.sh
```

## Convert Checkpoints

This step writes a pipeline directory that `from_pretrained` can load, `.cache/ds-gan/converted/ds-gan-pku-posterlayout/`. It stops with an error if any weight is missing or unknown.

```bash
bash models/ds-gan/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

This step loads the converted pipeline and runs it once on an all-zero image. The last line it prints shows the path and the output shapes:

```bash
bash models/ds-gan/reproduce/smoke-test-loading.sh
```

```text
.cache/ds-gan/converted/ds-gan-pku-posterlayout: bbox=(1, 32, 4) labels=(1, 32)
```

## Run Parity Checks

This step runs three tests:

```bash
bash models/ds-gan/reproduce/run-parity-checks.sh
```

- `test_ds_gan_vendor_forward_parity` runs the converted weights on the saved inputs and compares class probabilities and boxes with the original output.
- `test_ds_gan_processor_matches_vendor_fixture_pixels` compares this package's image preprocessing with that reimplementation. The [training comparison](https://github.com/creative-graphic-design/design-generators/blob/main/models/ds-gan/TRAINING.md#how-the-comparison-was-made) checks it against the original data loader.
- `test_s0_ds_gan_topology_guard` checks the training setup, not the converted checkpoint. It fails unless you have first done the [setup for the training comparison](https://github.com/creative-graphic-design/design-generators/blob/main/models/ds-gan/TRAINING.md#rerun-the-comparison) and run the `s4-bridge` command described there.

If you followed only this guide, expect two passes and one failure, from `test_s0_ds_gan_topology_guard`. The first two tests are skipped if their files are missing, so check that pytest reports them as passed.

## Results and Limitations

- The converted model matched the original exactly: no class probability or box differed on any of the 905 images. No preprocessed pixel differed from the reimplementation used in Generate References.
- The check covers one checkpoint and one dataset. It runs the network directly from the original checkpoint file, not through the saved pipeline.
- A separate comparison of the saved pipeline with the original inference and scoring code also matched exactly. It is described in [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/ds-gan/TRAINING.md#layout-scores-of-the-released-checkpoint).
- This guide does not cover training. Training with this package does not fully match the original code; see [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/ds-gan/TRAINING.md).
- The original repository has no license file. Keep the downloaded and converted weights local until their terms are confirmed.
