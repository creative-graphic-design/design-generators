---
icon: lucide:scan-search
tags:
  - Models
  - Reproducibility
---

# Reproduce LaMa conversion and parity

This guide converts the released `big-lama` checkpoint to [`🤗transformers`](https://huggingface.co/docs/transformers/index) and compares it with the authors' code. On a CPU, the two gave exactly the same results on all three test images.

Workflow order: Prerequisites, Get Assets, Check Data, Generate References, Convert Checkpoints, Smoke-Test Loading, Run Parity Checks, then Results and Limitations.

## Prerequisites

You need Git, `uv`, `curl`, `unzip`, and Python with `pip`. Run every command from the repository root.

First download the authors' code, install the package, and choose a device. An empty `CUDA_VISIBLE_DEVICES` selects the CPU; to use a GPU, set it to one GPU index.

```bash
git submodule update --init vendor/lama
uv sync --package lama --extra vendor
export CUDA_VISIBLE_DEVICES=
```

Keep the same setting for the whole walkthrough. The results can only match exactly when both sides run on the same device.

| Step                | Availability and required inputs              | Runtime and extras     | Resources and evidence             | Outputs                                                         |
| ------------------- | --------------------------------------------- | ---------------------- | ---------------------------------- | --------------------------------------------------------------- |
| Get Assets          | Runnable                                      | `curl`; `unzip`; `pip` | Network                            | `.cache/lama/source` and `.cache/lama/inputs`                   |
| Check Data          | Not applicable: there is no dataset to check. | None                   | None                               | None                                                            |
| Generate References | Runnable                                      | `lama` with `vendor`   | CPU or one GPU                     | `reference.pt` and `reference.json` in `.cache/lama/references` |
| Convert Checkpoints | Runnable                                      | `lama`                 | CPU                                | `.cache/lama/converted/big-lama`                                |
| Smoke-Test Loading  | Runnable                                      | `lama`                 | CPU                                | None                                                            |
| Run Parity Checks   | Runnable                                      | `lama`                 | Same device as Generate References | Test results                                                    |

## Get Assets

This step downloads the checkpoint from a [fixed version of the `smartywu/big-lama` copy](https://huggingface.co/smartywu/big-lama/commit/05cb2be7f8dbe6ca7c6e78f4fc827a4b2baaa4a9) and the authors' test images from Google Drive. It also installs `gdown` into your current Python environment with `pip`.

```bash
bash models/lama/reproduce/get-assets.sh
```

## Check Data

Not applicable: the next step reads the downloaded images and masks directly.

## Generate References

This step runs the authors' code on two of their test images and on one synthetic image with odd dimensions, and saves the results.

```bash
bash models/lama/reproduce/generate-references.sh
```

`reference.json` records the device, the PyTorch version, and the checksums of the checkpoint and its configuration file.

## Convert Checkpoints

This step converts the checkpoint into a model folder that `from_pretrained` can load. It stops if any weight is missing or unexpected.

```bash
bash models/lama/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

This step checks that the converted model loads from disk. If it ends without an error, the model loads.

```bash
bash models/lama/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

This step uses `pytest` to compare the converted model with the saved results, then runs the package's conversion and pipeline tests.

```bash
bash models/lama/reproduce/run-parity-checks.sh
```

The comparison passes only if the prepared images, the masks, and the final images are bit for bit the same. It fails if a file from an earlier step is missing.

## Results and Limitations

All three test images matched exactly on a CPU. No GPU result is recorded here. The comparison covers this checkpoint and these images only, and it does not measure how good the filled areas look.

The saved results come from the [authors' code at a fixed commit](https://github.com/advimman/lama/tree/786f5936b27fb3dacd2b1ad799e4de968ea697e7). The [reference script](https://github.com/creative-graphic-design/design-generators/blob/main/models/lama/scripts/generate_reference_outputs.py) builds their network and uses their padding function. It repeats their masking and compositing steps itself, so that it does not need their training code.

This package has its own Fourier convolution layers, because the `timm` library does not include them.
