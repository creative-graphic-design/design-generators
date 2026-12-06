---
icon: material/replay
tags:
  - posterllava
  - reproducibility
---

# Reproducing PosterLLaVA

This guide shows a contributor how to run PosterLLaVA's original-reference, loading-smoke, and vendor-agreement checks from a fresh checkout. The checks cover prompt, parser, image-preprocessing, and saved full-generation outputs; checkpoint conversion remains blocked pending license review.

Workflow order: prepare the original runtime, generate references, record checkpoint conversion as blocked pending license review, smoke-test upstream checkpoint loading, then run parity checks.

## Prerequisites

Run commands from the repository root with the `posterllava` workspace package available. Set `GPU_ID` to one CUDA device index or UUID, `VENDOR_PYTHON` to the vendor Python executable created below, and `IMAGE` to an input background image path. Pass each variable only to steps that require it. Relative executable and image paths use the repository root. Reference generation uses `pretrained_model/posterllava_v0`, the QB-Poster validation JSON, and images under `vendor/posterllava/data`. The loading smoke uses the upstream `posterllava/posterllava_v0` checkpoint.

| Step                | Availability and required inputs                                                   | Runtime and extras                                                                                                              | Resources and evidence                                                                                                 | Outputs                                                                                                 |
| ------------------- | ---------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| Get Assets          | Not applicable: there is no independent asset-download command                     | Upstream source, checkpoint, QB-Poster data, and image                                                                          | Reference and parity wrappers initialize the original source submodule                                                 | No separate asset output                                                                                |
| Check Data          | Not applicable: the original runner consumes the supplied QB-Poster files directly | None                                                                                                                            | No independent data-check command                                                                                      | None                                                                                                    |
| Generate References | Runnable                                                                           | Prepared vendor Python 3.11 environment; requires vendor source, checkpoint, QB-Poster JSON/data, `GPU_ID`, and `VENDOR_PYTHON` | One CUDA GPU; at least 35 GB free on `/root` before download; checkpoint is about 24.9 GiB; keep 10 GB free            | `metadata.json` and `_cli_multi_reference_runner.py`; full runs also write `posterllava_reference.json` |
| Convert Checkpoints | Blocked: license review has not approved conversion or redistribution              | None                                                                                                                            | No conversion evidence is available                                                                                    | None                                                                                                    |
| Smoke-Test Loading  | Runnable                                                                           | `uv` workspace environment; requires the upstream checkpoint and `IMAGE`                                                        | One CUDA GPU; one local background image                                                                               | Printed image-conditioned generation output                                                             |
| Run Parity Checks   | Runnable                                                                           | `uv` workspace environment; requires vendor source and generated full-reference JSON                                            | CPU checks compare prompt, tokenization, parsing, padding, and image preprocessing; full checks validate saved layouts | Pytest results; required missing inputs fail instead of being skipped                                   |

The original-code checks use a separate Python 3.11 environment to keep the original runner's dependencies isolated from the workspace package.

```bash
uv venv .cache/posterllava/vendor-venv --python 3.11
. .cache/posterllava/vendor-venv/bin/activate
uv pip install \
  "transformers==4.31.0" \
  "accelerate==0.21.0" \
  "peft==0.4.0" \
  "timm==0.6.13" \
  "pydantic<2" \
  shortuuid \
  sentencepiece \
  pillow \
  requests \
  torch \
  torchvision
```

The reference wrapper adds the directory containing `VENDOR_PYTHON` to `PATH` before calling the original runner, preserving its `python` interpreter selection.

**Optional unit checks**

These package tests exclude vendor-parity and integration cases and do not require generated reference assets.

```bash
uv run --package posterllava pytest models/posterllava/tests -m "not vendor_parity and not integration"
```

## Get Assets

Not applicable: the wrappers initialize the source submodule; the checkpoint, QB-Poster data, and images must come from the original distribution until the organization mirrors them.

## Check Data

Not applicable: the original runner reads the supplied QB-Poster JSON and images directly, with no independent data-check command.

## Generate References

This wrapper runs the original QB-Poster command with `vendor/posterllava`, `pretrained_model/posterllava_v0`, `vendor/posterllava/data/qbposter/qbposter_val_instruct.json`, and `vendor/posterllava/data`; it passes the selected device, seed `0`, and `--no-do-sample`. It initializes the source submodule, checks available disk space, and writes `metadata.json`, `_cli_multi_reference_runner.py`, and `posterllava_reference.json` under `.cache/posterllava/reference`.

```bash
bash models/posterllava/reproduce/generate-references.sh "$GPU_ID" "$VENDOR_PYTHON"
```

To prepare metadata without generating references, run `bash models/posterllava/reproduce/generate-references.sh "$GPU_ID" "$VENDOR_PYTHON" --prepare-only`.

This mode still requires `GPU_ID` and executable `VENDOR_PYTHON` and initializes the source submodule. It does not use a GPU or load or validate the checkpoint, QB-Poster JSON/data, or images; the GPU and disk requirements in the table apply to full generation. It writes `metadata.json` and `_cli_multi_reference_runner.py`; a full run also writes `posterllava_reference.json`.

## Convert Checkpoints

Blocked: license review has not approved checkpoint conversion or redistribution, so this guide has no conversion command.

## Smoke-Test Loading

The wrapper loads the upstream checkpoint `posterllava/posterllava_v0` with `from_pretrained`, passes `--device cuda:0`, `--num-elements 5`, and `--max-new-tokens 128`, then prints one image-conditioned generation output.

```bash
bash models/posterllava/reproduce/smoke-test-loading.sh "$GPU_ID" "$IMAGE"
```

## Run Parity Checks

The wrapper initializes the original source and runs both vendor tests. CPU contract checks compare prompt construction, image-tokenization, parsing, padding, and image preprocessing with the vendor implementation. The full-reference test validates saved layouts and fails when its required reference JSON is missing.

```bash
bash models/posterllava/reproduce/run-parity-checks.sh
```

## Results and Limitations

This guide records the available reproduction procedure, not a new agreement result. Full-generation checks need the upstream source, checkpoint, QB-Poster inputs, and generated reference JSON; checkpoint conversion and redistribution remain blocked pending license review.
