# Reproducing LayoutDiffusion

This guide shows how a contributor can regenerate original-code references, convert the RICO25 and PubLayNet checkpoints, smoke-test local loading, and run vendor-parity checks from a fresh checkout.

Workflow order: download original checkpoints, generate references, convert both checkpoints, smoke-test local loading, then run parity checks.

## Prerequisites

Run the commands from the repository root. Initialize the original implementation before generating references with `git submodule update --init vendor/ms-layout-generation`. Replace `$GPU_ID` in the reference and parity commands with one CUDA device index visible on your machine. The reference command uses seed 101 and covers both datasets.

| Step                | Availability and required inputs                          | Runtime and extras                                                            | Resources and evidence                                | Outputs                                                                     |
| ------------------- | --------------------------------------------------------- | ----------------------------------------------------------------------------- | ----------------------------------------------------- | --------------------------------------------------------------------------- |
| Get Assets          | Runnable                                                  | `layout-diffusion` package with `download` extra                              | Network access to the checkpoint mirror               | `.cache/layout-diffusion/original/results/checkpoint/`                      |
| Check Data          | Not applicable: no standalone dataset validation command. | Not applicable                                                                | Not applicable                                        | Not applicable                                                              |
| Generate References | Runnable                                                  | `layout-diffusion` package with `vendor` extra; spaCy, PyYAML, and sacremoses | CUDA device index from `$GPU_ID`; seed 101            | `.cache/layout-diffusion/references/{rico25,publaynet}/vendor_reference.pt` |
| Convert Checkpoints | Runnable                                                  | `layout-diffusion` package                                                    | Downloaded RICO25 and PubLayNet EMA checkpoints       | `.cache/layout-diffusion/converted/layout-diffusion-{rico25,publaynet}/`    |
| Smoke-Test Loading  | Runnable                                                  | `layout-diffusion` package                                                    | Both converted checkpoints                            | Prints bbox, labels, and mask shapes after one denoising step with seed 101 |
| Run Parity Checks   | Runnable                                                  | `layout-diffusion` package                                                    | CUDA device index from `$GPU_ID`; vendor-parity tests | Pytest results for the package's vendor-parity tests                        |

## Get Assets

This downloads the original checkpoints used by reference generation and conversion.

The download script uses the `Junyi42/layoutdiffusion` Hub mirror for original checkpoint files because the Microsoft LayoutGeneration tree does not ship those weights.

```bash
bash models/layout-diffusion/reproduce/get-assets.sh
```

## Check Data

Not applicable: this workflow has no standalone dataset validation command.

## Generate References

This runs the original implementation for both supported datasets with seed 101. The wrapper installs the original code's spaCy, YAML, and sacremoses runtime dependencies. Replace `$GPU_ID` with one visible CUDA device index, such as `0`.

```bash
bash models/layout-diffusion/reproduce/generate-references.sh "$GPU_ID"
```

## Convert Checkpoints

This converts the documented RICO25 and PubLayNet EMA checkpoints into local pipelines.

```bash
bash models/layout-diffusion/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

This loads both converted pipelines and runs one denoising step with seed 101.

```bash
bash models/layout-diffusion/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

This runs the existing package vendor-parity tests for both datasets. Replace `$GPU_ID` with one visible CUDA device index, such as `0`.

```bash
bash models/layout-diffusion/reproduce/run-parity-checks.sh "$GPU_ID"
```

## Results and Limitations

The workflow generates original-code references, converts both checkpoints, checks local loading, and runs the package's vendor-parity tests. This guide documents the commands and does not claim a new parity result.
