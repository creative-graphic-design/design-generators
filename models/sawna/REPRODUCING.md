# Reproducing SAWNA

This guide compares the SAWNA pipelines with the authors' demo on one GPU. In the recorded run, the starting noise and the final images matched exactly, bit for bit, for Stable Diffusion 1.5, 2.1, and XL (SDXL).

Workflow order: Prerequisites, then Run Parity Checks. One test script downloads everything, makes both sets of images, and compares them, so the steps in between have nothing to run.

## Prerequisites

You need `uv`, one NVIDIA GPU, and disk space for the three base models. Run every command from the repository root.

You can first run the package tests, which need no GPU and no downloads of models:

```bash
uv run --package sawna --locked \
  --with pytest==9.1.1 --with pytest-cov==7.1.0 \
  python -m pytest models/sawna/tests --cov=sawna --cov-report=term-missing \
  -m 'not vendor_parity and not integration'
```

Then choose the GPU for the comparison:

```bash
export GPU_ID="<gpu-index>"
```

| Step                | Availability and required inputs                                              | Runtime and extras | Resources and evidence                            | Outputs                                                                                                     |
| ------------------- | ----------------------------------------------------------------------------- | ------------------ | ------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| Get Assets          | Not applicable: the comparison downloads the demo and the base models itself. | None               | None                                              | None                                                                                                        |
| Check Data          | Not applicable: the method uses no dataset.                                   | None               | None                                              | None                                                                                                        |
| Generate References | Not applicable: the comparison makes the demo images itself.                  | None               | None                                              | None                                                                                                        |
| Smoke-Test Loading  | Not applicable: the comparison loads every base model itself.                 | None               | None                                              | None                                                                                                        |
| Run Parity Checks   | Runnable                                                                      | `sawna`            | One GPU; network for the demo and the base models | `parity-results.json`, and one PNG image and one tensor file for each base model, in `.cache/sawna/parity/` |

## Get Assets

Not applicable: the comparison downloads the demo and the base models itself.

## Check Data

Not applicable: the method uses no dataset.

## Generate References

Not applicable: the comparison makes the demo images in the same run, with the same settings.

## Smoke-Test Loading

Not applicable: the comparison loads every base model with `from_pretrained`.

## Run Parity Checks

This step downloads the [authors' demo at a fixed revision](https://huggingface.co/spaces/EQUES/Space-Aware_Text-to-Image_Generation/tree/e0a8f843a0b4e62c0650b03d5f335271ecb36d0b) and the three base models, then runs the comparison. These are the recorded files of the demo:

| File                                     | SHA-256                                                            |
| ---------------------------------------- | ------------------------------------------------------------------ |
| `app.py` at the pinned Space revision    | `0e162d6e90f288d19731ac67a0cb7c7a77154221c75d71f86495172e205b5ed5` |
| `tkg_dm.py` at the pinned Space revision | `475c4b7f82e133eb7ff589dd94f08535a88cbe32b3d40ea90e7daafce8a974b7` |

```bash
bash models/sawna/reproduce/run-parity-checks.sh "$GPU_ID"
```

For each base model, the test does three things:

1. It runs the demo and keeps the changed starting noise and the final image.
2. It makes the changed starting noise with this package and compares it with the demo's.
3. It makes the image twice from that noise. It compares the first with the demo's image, and the two with each other.

Every comparison must match bit for bit. The run fails, rather than skipping, if there is no GPU or a download fails.

The base models are:

| Base model           | Hub ID                                        | Revision                                   |
| -------------------- | --------------------------------------------- | ------------------------------------------ |
| Stable Diffusion 1.5 | `stable-diffusion-v1-5/stable-diffusion-v1-5` | `451f4fe16113bff5a5d2269ed5ad43b0592e9a14` |
| Stable Diffusion 2.1 | `sd2-community/stable-diffusion-2-1`          | `bb2154823665391b4fb29b0b9cf82a198964ee05` |
| SDXL                 | `stabilityai/stable-diffusion-xl-base-1.0`    | `462165984030d82259a11f4367a4eed129e94a7b` |

All of them use these settings:

| Setting                      | Value                                    |
| ---------------------------- | ---------------------------------------- |
| Prompt                       | `A majestic lion in a natural landscape` |
| Negative prompt              | None                                     |
| Box                          | `(0.3, 0.3, 0.7, 0.7)`                   |
| Noise shift (`target_shift`) | 0.07                                     |
| Blur (`blur_sigma`)          | `None` (automatic)                       |
| Seed                         | 1234                                     |
| Steps                        | 25                                       |
| Guidance scale               | 7.5                                      |
| Precision                    | fp16                                     |

To save the results in another folder, set `SAWNA_PARITY_OUTPUT_DIR`. To test only some base models, set `SAWNA_PARITY_MODELS` to a comma-separated list of `stable-diffusion-1-5`, `stable-diffusion-2-1`, and `stable-diffusion-xl`. The result file is then named after them, such as `parity-results-stable-diffusion-1-5.json`.

## Results and Limitations

| Base model           | Starting noise | Final image | Same image twice |
| -------------------- | -------------- | ----------- | ---------------- |
| Stable Diffusion 1.5 | Exact match    | Exact match | Exact match      |
| Stable Diffusion 2.1 | Exact match    | Exact match | Exact match      |
| SDXL                 | Exact match    | Exact match | Exact match      |

The recorded run used Python 3.11.17, PyTorch 2.13.0 with CUDA 13.0, [`🧨diffusers`](https://huggingface.co/docs/diffusers/index) 0.39.0, [`🤗transformers`](https://huggingface.co/docs/transformers/index) 5.13.0, and Hugging Face Hub 1.23.0. The test requires `diffusers` 0.39.0.

The run also saves the three example images shown in the README. To check that yours are the same, compare their checksums:

```bash
output_dir="${SAWNA_PARITY_OUTPUT_DIR:-.cache/sawna/parity}"
sha256sum \
  "$output_dir/sawna-stable-diffusion-1-5-lion-seed1234.png" \
  "$output_dir/sawna-stable-diffusion-2-1-lion-seed1234.png" \
  "$output_dir/sawna-stable-diffusion-xl-lion-seed1234.png"
```

| Image                                          | SHA-256                                                            |
| ---------------------------------------------- | ------------------------------------------------------------------ |
| `sawna-stable-diffusion-1-5-lion-seed1234.png` | `6815ed8367c172d979ca977d87eea740dee8573c918358f168adef0af414626b` |
| `sawna-stable-diffusion-2-1-lion-seed1234.png` | `5cd7a5ecb206921409f7da41b6cf33c8e3b3c53e9b3d0d59c961bea97435e571` |
| `sawna-stable-diffusion-xl-lion-seed1234.png`  | `2442d20ecc3f6820bf0ca7f6f54c8555035b5bb2af21304eb45490efd9caf065` |

A different checksum does not prove that the images differ: another version of the image library can write the same pixels to a different PNG file. A different GPU or PyTorch version can also change some pixels. `parity-results.json` records the Python, PyTorch, `diffusers`, and `transformers` versions, the GPU, and the settings of your run.

The comparison covers one prompt, one box, and one seed. For the images, it passes the changed noise in directly, so the `bounding_boxes` argument is checked only by the package tests in [Prerequisites](#prerequisites). It does not measure how clear the reserved area is.
