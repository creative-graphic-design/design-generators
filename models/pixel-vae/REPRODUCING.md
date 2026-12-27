# Reproducing the PixelVAE CPU Comparison

This walkthrough compares the embeddings, losses, and training steps of PixelVAE with the original [CanvasVAE TensorFlow code](https://github.com/CyberAgentAILab/canvas-vae). It also creates the converted encoder that the README example loads.

PixelVAE has no released weights. All steps use TensorFlow's initial weights for seed 0, so the converted encoder is untrained. To train the model, use [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/pixel-vae/TRAINING.md).

Workflow order: to get only the converted encoder, run Prerequisites, Convert Checkpoints, and Smoke-Test Loading. To run the comparison, run Prerequisites and Run Parity Checks. Get Assets and Check Data are optional and check the Crello archive on its own.

Run commands from the repository root. Everything runs on CPU and writes to `.cache/pixel-vae/`. The comparison needs disk space for the 3 GB archive and its extracted records.

## Prerequisites

Get the original source code, then install the package with TensorFlow CPU 2.15.1 (`vendor`), the comparison tools (`parity`), and the libraries that the package tests import (`training`). Run Parity Checks also needs a `python` command of version 3.11 or newer.

```bash
git submodule update --init vendor/canvas-vae
uv sync --package pixel-vae --extra vendor --extra parity --extra training
```

| Step                | Availability and required inputs                                | Runtime and extras                              | Resources and evidence            | Outputs                                                                                  |
| ------------------- | --------------------------------------------------------------- | ----------------------------------------------- | --------------------------------- | ---------------------------------------------------------------------------------------- |
| Get Assets          | Runnable                                                        | `curl`                                          | Network access; 3 GB              | `.cache/pixel-vae/crello-dataset-v1.zip`                                                 |
| Check Data          | Runnable                                                        | `vendor`; needs the archive from Get Assets     | CPU; disk for the extracted files | `.cache/pixel-vae/crello-v1-dimensions.json` and `.cache/pixel-vae/crello-v1-tfrecords/` |
| Generate References | Not applicable: Run Parity Checks runs the original code itself | None                                            | None                              | None                                                                                     |
| Convert Checkpoints | Runnable                                                        | `vendor`                                        | CPU                               | `.cache/pixel-vae/converted/`                                                            |
| Smoke-Test Loading  | Runnable                                                        | `training`; needs the converted encoder         | CPU                               | Test result and printed embedding size                                                   |
| Run Parity Checks   | Runnable                                                        | all three extras; needs no downloaded archive   | CPU; network access; 3 GB         | `.cache/pixel-vae/parity/run-<commit>/`                                                  |

## Get Assets

Download the Crello v1 archive. The script checks its size and prints its SHA-256.

```bash
bash models/pixel-vae/reproduce/get-assets.sh
```

Compare the printed value with this one. The next step also checks it.

| File                    | SHA-256                                                            |
| ----------------------- | ------------------------------------------------------------------ |
| `crello-dataset-v1.zip` | `f6cab2d0c4d888f5082e3b19cfa841c6f483cecdfcbc02a30bc87bd3393cf91e` |

Do not redistribute the archive or files made from it.

## Check Data

Check the archive's SHA-256 and document counts, extract it, and decode every PNG. The script reports images that are invalid or not 256 × 256.

```bash
bash models/pixel-vae/reproduce/check-data.sh
```

## Generate References

Not applicable: the comparison in Run Parity Checks runs the original TensorFlow code itself, so there are no reference files to create first.

## Convert Checkpoints

Create the original model with seed 0 and convert its untrained weights.

```bash
bash models/pixel-vae/reproduce/convert-checkpoints.sh
```

The full model is saved in `.cache/pixel-vae/converted/` and the encoder alone in `.cache/pixel-vae/converted/encoder/`. If you have a trained checkpoint from the original code, add `--checkpoint` and its path prefix.

## Smoke-Test Loading

Run the package tests, then load the converted encoder with `from_pretrained`.

```bash
bash models/pixel-vae/reproduce/smoke-test-loading.sh
```

The last line of the output is the size of the embedding, `256`.

## Run Parity Checks

Compare the package with the original code. If you ran Get Assets or Check Data, first remove `.cache/pixel-vae/crello-dataset-v1.zip` and `.cache/pixel-vae/crello-v1-tfrecords/`. The script downloads the archive itself and stops if these files or its output directory exist.

```bash
bash models/pixel-vae/reproduce/run-parity-checks.sh
```

The script does the following:

- It runs the package tests, then downloads and checks the archive.
- It chooses the images for every run and saves the list.
- It compares both systems on three sets of training images and computes the limits from the differences.
- It compares both systems on test images with these limits. The script fails if a difference is above its limit.

Results are saved in `.cache/pixel-vae/parity/run-<commit>/`, where `<commit>` is the current commit. The limits are in `calibration/limits.json`.

## Results and Limitations

The recorded comparison passes. All 17 differences on test images are within their limits, and the converted weights and decoded pixels match exactly. [PARITY_PROTOCOL.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/pixel-vae/PARITY_PROTOCOL.md) lists the differences and explains how the images and limits are chosen.

The comparison covers untrained weights and at most three training steps. It does not show how good trained embeddings are, or whether full training matches the original code. [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/pixel-vae/TRAINING.md) has the status of full training.
