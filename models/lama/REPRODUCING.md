---
icon: lucide:scan-search
tags:
  - Models
  - Reproducibility
---

# Reproduce LaMa inference agreement

This workflow converts the released `big-lama` checkpoint and compares [`🤗transformers`](https://huggingface.co/docs/transformers/index) with the pinned LaMa implementation on the same device. Set `CUDA_VISIBLE_DEVICES` to one visible GPU, or export it empty for CPU; keep checkpoints, images, and generated references outside git.

| Checkpoint | Task             | Inputs                                                        | Agreement scope                                              |
| ---------- | ---------------- | ------------------------------------------------------------- | ------------------------------------------------------------ |
| `big-lama` | Image inpainting | Upstream image/mask pairs plus a deterministic odd-sized case | Preprocessing and completed-image tensors on the same device |

Workflow order: Prerequisites, Get Assets, Check Data, Generate References, Convert Checkpoints, Smoke-Test Loading, Run Parity Checks, then Results and Limitations.

## Prerequisites

Clone the repository, then run commands from its root. Initialize the pinned `vendor/lama` source with `git submodule update --init vendor/lama`, then install the package and reference dependencies with `uv sync --package lama --extra vendor`.

Run reference generation and package comparison on one machine with either one GPU or a CPU. For CUDA, select one GPU with `CUDA_VISIBLE_DEVICES`; leave it empty for CPU, and keep the same setting for both steps.

| Step                | Availability and required inputs                            | Runtime and extras                                                                                  | Resources and evidence                                  | Outputs                                                                   |
| ------------------- | ----------------------------------------------------------- | --------------------------------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------------------------------------------------------- |
| Get Assets          | Runnable                                                    | Python with `gdown`; internet access.                                                               | Network access; no accelerator needed.                  | Checkpoint under `.cache/lama/source`; images under `.cache/lama/inputs`. |
| Check Data          | Not applicable: image and mask pairs are supplied directly. | None.                                                                                               | No separate data-check runtime.                         | None.                                                                     |
| Generate References | Runnable                                                    | `uv --package lama --extra vendor`; source, checkpoint, images, and `CUDA_VISIBLE_DEVICES`.         | One selected GPU or CPU; choose the device explicitly.  | `.cache/lama/references/reference.pt` and `reference.json`.               |
| Convert Checkpoints | Runnable                                                    | `uv --package lama`; extracted checkpoint from Get Assets.                                          | CPU; conversion loads checkpoint tensors on CPU.        | `.cache/lama/converted/big-lama` and conversion report.                   |
| Smoke-Test Loading  | Runnable                                                    | `uv --package lama`; converted checkpoint.                                                          | CPU; local files only.                                  | Eval-mode pipeline load result.                                           |
| Run Parity Checks   | Runnable                                                    | `uv --package lama --with pytest-cov`; reference, converted checkpoint, and `CUDA_VISIBLE_DEVICES`. | Same selected GPU or CPU used for reference generation. | Exact tensor comparisons and package test results.                        |

## Get Assets

Download and extract both archives before running the checks. The script writes them under `.cache/lama/`. Record the extracted `config.yaml` and `models/best.ckpt` digests with parity artifacts. The upstream test images are supplied separately.

```bash
bash models/lama/reproduce/get-assets.sh
```

## Check Data

Not applicable: the reference generator uses the supplied image and mask pairs directly.

## Generate References

The runner adds a deterministic odd-sized image and mask to the first two sorted upstream image and mask pairs.

```bash
bash models/lama/reproduce/generate-references.sh
```

The metadata records the source revision, checkpoint and config digests, device, PyTorch version, case count, and comparison rule. Keep the tensor fixture and JSON metadata with private parity results; neither belongs in git.

## Convert Checkpoints

Convert the extracted directory containing `config.yaml` and `models/best.ckpt`.

```bash
bash models/lama/reproduce/convert-checkpoints.sh
```

Conversion fails if generator tensors are missing or unexpected. The output contains the standard `transformers` model and processor files plus `conversion_report.json` with checkpoint and tensor-key metadata. The checkpoint mirror is pinned for conversion metadata to the [recorded revision](https://huggingface.co/smartywu/big-lama/commit/05cb2be7f8dbe6ca7c6e78f4fc827a4b2baaa4a9).

## Smoke-Test Loading

Load the converted artifact through the public pipeline without network access.

```bash
bash models/lama/reproduce/smoke-test-loading.sh
```

The smoke test confirms that the local pipeline loads in evaluation mode.

## Run Parity Checks

Keep `CUDA_VISIBLE_DEVICES` set as it was for reference generation. Missing reference assets fail the required vendor-parity run.

```bash
bash models/lama/reproduce/run-parity-checks.sh
```

The tests require bitwise equality for preprocessing and completed-image tensors with the same device, dtype, checkpoint, config, and inputs. They also run conversion and pipeline tests, including a local `save_pretrained`/`from_pretrained` round trip. Skipped tests and rounded values do not establish parity.

## Results and Limitations

This guide documents the reproduction procedure; it does not claim a new parity run. The result covers the named checkpoint and image/mask cases only.

**Source correspondence.**

The reference follows the [pinned LaMa source](https://github.com/advimman/lama/tree/786f5936b27fb3dacd2b1ad799e4de968ea697e7). Its runner instantiates the configured generator, loads checkpoint tensors, and follows the upstream padding, masked-input, and image-compositing path.

The runner avoids imports from the upstream training-data stack. The package implements the configured 18-block generator and converts its generator tensors. Fourier-convolution layers remain package-local because the `timm` model catalog does not include FFC, preserving the checkpoint mapping.
