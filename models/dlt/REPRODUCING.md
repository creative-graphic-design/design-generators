# Reproducing DLT

This guide records the existing PubLayNet reference-metadata command, converts a supplied local checkpoint, smoke-tests loading, and runs the gated parity suite.

It does not download checkpoints or run the original inference reference model; its current helper writes metadata only.

DLT supports PubLayNet in this workflow. A locally trained PubLayNet model directory must already be available for conversion and loading.

Workflow order: prerequisites, get assets, check data, generate references, convert checkpoints, smoke-test loading, run parity checks, then results and limitations.

## Prerequisites

Set `CUDA_VISIBLE_DEVICES` to one device for the reference and parity wrappers. Their current helper and test use CPU only; the recorded original reference command requires one GPU.

| Step                | Availability and required inputs                                                                             | Runtime and extras                     | Resources and evidence                                                         | Outputs                                                     |
| ------------------- | ------------------------------------------------------------------------------------------------------------ | -------------------------------------- | ------------------------------------------------------------------------------ | ----------------------------------------------------------- |
| Get Assets          | Not applicable: provide a locally trained PubLayNet model directory at `.cache/dlt/original/checkpoint-799`. | No download command.                   | Stage the model directory before conversion.                                   | Supplied model directory.                                   |
| Check Data          | Not applicable: this guide has no separate data-preparation or validation command.                           | None.                                  | No data audit is claimed.                                                      | None.                                                       |
| Generate References | Runnable                                                                                                     | `dlt` package with the `vendor` extra. | CPU-only metadata write; the recorded original reference command uses one GPU. | `.cache/dlt/reference/publaynet-all.json`.                  |
| Convert Checkpoints | Runnable                                                                                                     | `dlt` package.                         | Ordinary host CPU; reads the supplied model directory.                         | `.cache/dlt/converted/publaynet`.                           |
| Smoke-Test Loading  | Runnable                                                                                                     | `dlt` package.                         | Ordinary host CPU; reads the converted directory.                              | Printed pipeline output shapes.                             |
| Run Parity Checks   | Runnable                                                                                                     | `dlt` package with the `vendor` extra. | CPU-only metadata-presence check; requires reference metadata.                 | Pytest result; the inference test checks metadata presence. |

## Get Assets

Not applicable: this guide requires a supplied local model directory and contains no asset download command.

## Check Data

Not applicable: this guide contains no independent data-preparation or validation command.

## Generate References

```bash
bash models/dlt/reproduce/generate-references.sh
```

The helper writes command metadata for the original PubLayNet invocation; it does not generate model tensors.

## Convert Checkpoints

```bash
bash models/dlt/reproduce/convert-checkpoints.sh
```

The converter reads `.cache/dlt/original/checkpoint-799` and writes `.cache/dlt/converted/publaynet`.

## Smoke-Test Loading

```bash
bash models/dlt/reproduce/smoke-test-loading.sh
```

The smoke test loads the converted pipeline and prints its bounding-box and label shapes.

## Run Parity Checks

```bash
bash models/dlt/reproduce/run-parity-checks.sh
```

`PARITY_REQUIRE=1` makes missing reference metadata fail the suite. The inference test checks that metadata exists; it does not compare generated inference tensors.

## Results and Limitations

DLT's accepted PubLayNet training result and its scope are recorded in the [training guide](https://github.com/creative-graphic-design/design-generators/blob/main/models/dlt/TRAINING.md).

This walkthrough records reference-command metadata and checks package tests; it does not claim that the original inference model ran or that generated outputs matched.
