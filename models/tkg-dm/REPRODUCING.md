# TKG-DM reproduction

This guide compares the TKG-DM pipelines with the authors' code on one GPU. In the recorded run, the SDXL image was identical to the authors' image, pixel for pixel, and the starting noise matched exactly for both base models.

The authors did not release a Stable Diffusion 1.5 pipeline. For that model, the guide compares only the starting noise and checks that the package makes the same image twice.

Workflow order: prepare the environment, get the authors' code, then run the comparison. One test script makes the authors' results, loads both pipelines, and compares them.

## Prerequisites

You need Git, `uv`, one NVIDIA GPU, and disk space for the Stable Diffusion 1.5 and SDXL weights. Run every command from the repository root.

Install the package:

```bash
UV_NO_CONFIG=1 UV_EXCLUDE_NEWER='7 days' uv sync --package tkg-dm --locked
```

Then choose one GPU. The other two variables set where the authors' code and the results are stored; the values below are the defaults.

```bash
export GPU_ID="<gpu-index>"
export TKG_DM_AUTHOR_REPO=".cache/tkg-dm/author"
export TKG_DM_PARITY_OUTPUT_DIR=".cache/tkg-dm/parity-output"
```

| Step                | Availability and required inputs                                  | Runtime and extras | Resources and evidence               | Outputs                                                           |
| ------------------- | ----------------------------------------------------------------- | ------------------ | ------------------------------------ | ----------------------------------------------------------------- |
| Get Assets          | Runnable                                                          | Git                | Network                              | `$TKG_DM_AUTHOR_REPO`                                             |
| Check Data          | Not applicable: the method uses no dataset.                       | None               | None                                 | None                                                              |
| Generate References | Not applicable: the comparison makes the authors' results itself. | None               | None                                 | None                                                              |
| Smoke-Test Loading  | Not applicable: the comparison loads both pipelines itself.       | None               | None                                 | None                                                              |
| Run Parity Checks   | Runnable                                                          | `tkg-dm`           | One GPU; network for the base models | `results.json` and four PNG images in `$TKG_DM_PARITY_OUTPUT_DIR` |

## Get Assets

This step clones the authors' code at a [fixed commit](https://github.com/ryugo417/TKG-DM/tree/6dae8837021e4dd2eeea8e53b9ca7c5c8447bd10). Their repository declares no license, so do not commit or share the clone.

```bash
bash models/tkg-dm/reproduce/get-assets.sh
```

## Check Data

Not applicable: the method uses no dataset.

## Generate References

Not applicable: the comparison makes the authors' noise and SDXL image in the same run, with the same settings.

## Smoke-Test Loading

Not applicable: the comparison loads both pipelines with the standard loader and makes images with them.

## Run Parity Checks

This step downloads the two base models, runs the comparison, and then runs the package's other tests.

```bash
bash models/tkg-dm/reproduce/run-parity-checks.sh "$GPU_ID"
```

The run passes when all of these are true:

- the starting noise matches the authors' noise within a relative tolerance of 1e-5 and an absolute tolerance of 1e-6
- the SDXL image matches the authors' image with a PSNR of at least 48 dB and a mean difference of at most 1/255
- Stable Diffusion 1.5 makes exactly the same image twice

The images are made with these settings:

| Setting                      | Stable Diffusion 1.5                                                                    | SDXL                                       |
| ---------------------------- | --------------------------------------------------------------------------------------- | ------------------------------------------ |
| Base model                   | `stable-diffusion-v1-5/stable-diffusion-v1-5`                                           | `stabilityai/stable-diffusion-xl-base-1.0` |
| Base model revision          | `451f4fe16113bff5a5d2269ed5ad43b0592e9a14`                                              | `462165984030d82259a11f4367a4eed129e94a7b` |
| Prompt                       | `yellow lemon and slice, realistic, photo-realistic, 4K, high resolution, high quality` | Same                                       |
| Negative prompt              | `background, character, cartoon, anime, text, fail, low resolution`                     | Same                                       |
| Seed                         | 1234                                                                                    | 1234                                       |
| Precision                    | fp16                                                                                    | fp16                                       |
| Scheduler                    | DDIM                                                                                    | DDIM                                       |
| Steps                        | 50                                                                                      | 50                                         |
| Guidance scale               | 7.5                                                                                     | 7.5                                        |
| Output size                  | 512×512                                                                                 | 1024×1024                                  |
| Noise shift (`target_shift`) | 0.07                                                                                    | 0.11                                       |

The test makes one change to how the authors' code runs. That code passes an argument named `negative_prompts`, but [`🧨diffusers`](https://huggingface.co/docs/diffusers/index) 0.39.0 expects `negative_prompt`, so the test renames it.

## Results and Limitations

| What was compared                                 | Result                                      |
| ------------------------------------------------- | ------------------------------------------- |
| Starting noise, both base models                  | Largest difference 0                        |
| SDXL image and the authors' image                 | Identical: infinite PSNR, mean difference 0 |
| Two Stable Diffusion 1.5 images from this package | Identical                                   |

The recorded run used Python 3.13.16, PyTorch 2.13.0 with CUDA 13.0, `diffusers` 0.39.0, and [`🤗transformers`](https://huggingface.co/docs/transformers/index) 5.13.0. The authors' code has no list of package versions, so both sides used the versions from this repository's lock file.

The run also saves the two example images shown in the README. To check that yours are the same, compare their checksums:

```bash
sha256sum "$TKG_DM_PARITY_OUTPUT_DIR/sd15_readme_example.png" "$TKG_DM_PARITY_OUTPUT_DIR/sdxl_readme_example.png"
```

| Image                     | SHA-256                                                            |
| ------------------------- | ------------------------------------------------------------------ |
| `sd15_readme_example.png` | `54ce56eb88007f66f186e0d7962586e4ace6f4ea9163aee76adc8e0ccd0c7ea7` |
| `sdxl_readme_example.png` | `1ca97db64162d18cb78c10473c905d38f0f2b9821e8f2ca221973876ca39b4fe` |

A different checksum does not prove that the images differ: another version of the image library can write the same pixels to a different PNG file. A different GPU or PyTorch version can also change some pixels. The GPU of the recorded run is not known, so a mismatch alone does not mean that your setup is wrong. `results.json` records the Python, PyTorch, `diffusers`, and `transformers` versions, the GPU, and all measurements of your run.

The comparison covers one prompt and one seed. It does not cover Stable Diffusion 1.5 images against the authors' code, and it does not measure how clean the green background is.
