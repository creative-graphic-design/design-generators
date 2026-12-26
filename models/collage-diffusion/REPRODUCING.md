# Reproducing Collage Diffusion

This guide downloads the authors' example files, checks that the pipeline loads, and runs the package tests. It cannot repeat the comparison with the authors' notebook, because the comparison script is not in this repository. [Results and Limitations](#results-and-limitations) gives the recorded results of that comparison.

Workflow order: get assets, smoke-test loading, then run parity checks.

## Prerequisites

You need Git and `uv`. Run every command from the repository root. The scripts install the package and its dependencies for you, and every step runs on a CPU.

| Step                | Availability and required inputs                                               | Runtime and extras | Resources and evidence                     | Outputs                                   |
| ------------------- | ------------------------------------------------------------------------------ | ------------------ | ------------------------------------------ | ----------------------------------------- |
| Get Assets          | Runnable                                                                       | `uv`               | Network                                    | `.cache/collage-diffusion/source-assets/` |
| Check Data          | Not applicable: there is no dataset to check.                                  | None               | None                                       | None                                      |
| Generate References | Blocked: the script that runs the authors' notebook is not in this repository. | None               | None                                       | None                                      |
| Smoke-Test Loading  | Runnable                                                                       | `uv`               | CPU; network for Stable Diffusion 2.1 base | The name of the pipeline class            |
| Run Parity Checks   | Runnable                                                                       | `uv`               | CPU                                        | Test results and coverage                 |

## Get Assets

This step downloads a copy of the authors' example layers and embeddings from the [model repository](https://huggingface.co/creative-graphic-design/collage-diffusion/tree/main/source-assets). The later steps do not need these files; they are for trying the examples yourself. Their license is unknown, so do not commit them to Git.

```bash
bash models/collage-diffusion/reproduce/get-assets.sh
```

## Check Data

Not applicable: the examples use separate image files rather than a dataset.

## Generate References

Blocked: the script that runs the authors' notebook is not in this repository.

## Smoke-Test Loading

This step downloads Stable Diffusion 2.1 base, loads it into the pipeline, and prints `CollageDiffusionPipeline`. It does not generate an image.

```bash
bash models/collage-diffusion/reproduce/smoke-test-loading.sh
```

The script replaces the base model's default scheduler with `EulerAncestralDiscreteScheduler`, because layer guidance needs a scheduler that provides sigma values.

## Run Parity Checks

This step runs the package tests on small made-up inputs. It does not download Stable Diffusion, and it does not compare the pipeline with the authors' notebook.

```bash
bash models/collage-diffusion/reproduce/run-parity-checks.sh
```

## Results and Limitations

The pipeline gave almost the same images as the authors' notebook in all six tests: three scenes with two seeds each. Both sides used the same layers, embeddings, prompts, seeds, scheduler, and Stable Diffusion files, and ran on a CPU with one thread.

The comparison was run once and then repeated independently (run 2). Errors are root-mean-square errors (RMSE) on pixel values from 0 to 1, or on the latents, the model's internal image. For the latents, the table gives the largest error in any step. All numbers in this section are rounded; the full values are in the records of [run 1](https://github.com/creative-graphic-design/design-generators/issues/484#issuecomment-6636816601) and [run 2](https://github.com/creative-graphic-design/design-generators/issues/484#issuecomment-6634596103).

| Scene      | Seed | Image RMSE, run 1 | Image RMSE, run 2 | Latent RMSE, run 1 | Latent RMSE, run 2 |
| ---------- | ---: | ----------------: | ----------------: | -----------------: | -----------------: |
| Limit      |      |           1.04e-4 |           1.04e-4 |            1.59e-4 |            1.59e-4 |
| Bento Box  |    0 |           3.00e-5 |           9.85e-6 |            6.88e-5 |            9.11e-6 |
| Bento Box  |    1 |           5.49e-6 |           1.78e-5 |            5.32e-6 |            5.76e-6 |
| Cake Table |    0 |           1.27e-5 |           1.43e-5 |            1.02e-5 |            7.44e-6 |
| Cake Table |    1 |           5.11e-6 |           1.21e-5 |            7.19e-6 |            7.76e-6 |
| Toy Box    |    0 |           1.05e-5 |           2.04e-5 |            7.99e-6 |            1.37e-5 |
| Toy Box    |    1 |           1.17e-5 |           1.27e-5 |            1.76e-5 |            1.91e-5 |

The first run also recorded these values:

| Scene      | Seed | PSNR (dB) | Largest pixel difference | Largest difference in first U-Net output | RMSE of first U-Net output |
| ---------- | ---: | --------: | -----------------------: | ---------------------------------------: | -------------------------: |
| Bento Box  |    0 |      90.5 |                  4.99e-4 |                                  2.07e-5 |                    6.67e-7 |
| Bento Box  |    1 |     105.2 |                  8.64e-5 |                                  1.99e-5 |                    6.70e-7 |
| Cake Table |    0 |      97.9 |                  3.06e-4 |                                  9.88e-5 |                    1.80e-6 |
| Cake Table |    1 |     105.8 |                  6.96e-5 |                                  9.45e-5 |                    1.76e-6 |
| Toy Box    |    0 |      99.6 |                  1.33e-4 |                                  3.39e-5 |                    9.17e-7 |
| Toy Box    |    1 |      98.6 |                  4.34e-4 |                                  3.26e-5 |                    9.25e-7 |

**How the limits were set.** The two sides use different software versions, which alone causes small differences. To measure them, plain Stable Diffusion image-to-image was run six times on both versions. Each limit is twice the largest difference minus the median difference.

| Measured on plain Stable Diffusion | Largest |  Median |   Limit |
| ---------------------------------- | ------: | ------: | ------: |
| Image RMSE                         | 6.01e-5 | 1.62e-5 | 1.04e-4 |
| Latent RMSE                        | 1.02e-4 | 4.42e-5 | 1.59e-4 |

| Software                                                           | Authors' notebook | This package |
| ------------------------------------------------------------------ | ----------------- | ------------ |
| [`🧨diffusers`](https://huggingface.co/docs/diffusers/index)       | 0.10.0            | 0.39.0       |
| PyTorch (CPU)                                                      | 2.0.0             | 2.13.0       |
| torchvision (CPU)                                                  | 0.15.1            | 0.28.0       |
| [`🤗transformers`](https://huggingface.co/docs/transformers/index) | 4.28.1            | 5.13.0       |

**Settings.** The comparison asked for 10 steps to save time; the notebook's own default is 50. With image-to-image, `strength` decides how many of these steps actually run.

| Scene              | `strength` | `noise_blur` | Steps run of 10 | Steps run of 50 |
| ------------------ | ---------: | -----------: | --------------: | --------------: |
| Bento Box, Toy Box |        0.8 |           20 |               8 |              40 |
| Cake Table         |       0.75 |           10 |               7 |              37 |

**What must match the notebook.** If you write your own comparison, these details change the result:

- **Embedding files:** each embedding was saved at several training steps, and the choice matters. Cake Table uses steps 500, 1000, 1000, 1000, and 100, from the back layer to the front. Using step 1000 for all five raised the image error for seed 0 to 0.120.
- **Resizing of layer masks:** use bilinear resizing without antialiasing. Antialiasing changed mask values by up to 0.55.
- **Transparent pixels:** partly transparent pixels are blended with their alpha applied twice, as in the notebook.
- **Base model:** both sides used the [`sd2-community` copy of Stable Diffusion 2.1 base at a fixed revision](https://huggingface.co/sd2-community/stable-diffusion-2-1-base/commit/4e63672c03103b6c636b8fb4119ba982469b2955).

**Why a copy of the base model.** The notebook names `stabilityai/stable-diffusion-2-1-base`, which is no longer available, so the copy could not be checked against the original. Its U-Net, VAE, and text encoder files have the same SHA-256 values as those in two other copies:

| Other copy                                   | Revision                                   |
| -------------------------------------------- | ------------------------------------------ |
| `Manojb/stable-diffusion-2-1-base`           | `0094d483a120f3f33dafbd187ea4aa60d10de75c` |
| `LanguageMachines/stable-diffusion-2-1-base` | `2579f99c90b5a3019fc115ee9566d5ec4f17fccf` |

The [record of this check](https://github.com/creative-graphic-design/design-generators/issues/484#issuecomment-6602343137) lists the values.

The results cover these three scenes only. The [comparison plan](https://github.com/creative-graphic-design/design-generators/issues/484) has more details.
