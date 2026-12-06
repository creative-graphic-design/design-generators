# Reproducing LayoutVAE Agreement Checks

This guide helps contributors reproduce LayoutVAE's released-checkpoint conversion and parity checks from a fresh checkout. It generates fixed-input outputs from the original modules, converts the count and box checkpoints, loads the package pipeline, and compares the converted modules with the original. Passing the required suite covers the documented fixed-input comparisons, not the stochastic end-to-end path.

Workflow order: Get Assets, Generate References, Convert Checkpoints, Smoke-Test Loading, then Run Parity Checks.

## Prerequisites

Run commands from the repository root. Before running the other workflow steps, use Get Assets below to download and initialize the required `vendor/layout-generation-baselines` submodule, which provides the original LayoutVAE modules and released checkpoints. The section scripts use repository-default paths and take no workflow arguments. Prepare the package environment with `uv sync --package layout-vae --extra vendor`; the `vendor` extra provides the original-code dependencies.

```bash
uv sync --package layout-vae --extra vendor
```

| Step                | Availability and required inputs                                              | Runtime and extras                 | Resources and evidence                                      | Outputs                                                                                                  |
| ------------------- | ----------------------------------------------------------------------------- | ---------------------------------- | ----------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| Get Assets          | Runnable                                                                      | Git; no package extra              | Submodule access; no GPU required                           | `vendor/layout-generation-baselines/LayoutVAE` and its released checkpoints                              |
| Check Data          | Not applicable: no independent dataset preparation or validation step exists. | None                               | No data audit or GPU resource                               | None                                                                                                     |
| Generate References | Runnable                                                                      | `uv`; `layout-vae`; `vendor` extra | CPU; original-module outputs with fixed inputs              | `.cache/layout-vae/reference/fixture.pt`, `fixed_forward.pt`, and `metadata.json`                        |
| Convert Checkpoints | Runnable                                                                      | `uv`; `layout-vae`; `vendor` extra | CPU; converts both released checkpoints                     | `.cache/layout-vae/converted/layout-vae-publaynet` with config, weights, preprocessor config, and README |
| Smoke-Test Loading  | Runnable                                                                      | `uv`; `layout-vae`; `vendor` extra | CPU; one fixed labeled layout                               | Printed `bbox`, `labels`, and `mask` shapes                                                              |
| Run Parity Checks   | Runnable                                                                      | `uv`; `layout-vae`; `vendor` extra | CPU; reference, converted artifacts, and original submodule | 74-tensor conversion and fixed-input forward checks                                                      |

## Get Assets

Initialize the original source submodule before running the remaining steps. The script downloads the original modules and released `TrainedModel/countvae.h5` and `TrainedModel/bboxvae.h5` checkpoints into `vendor/layout-generation-baselines/LayoutVAE`.

```bash
bash models/layout-vae/reproduce/get-assets.sh
```

## Check Data

Not applicable: this workflow does not prepare or validate a separate dataset.

## Generate References

Generate original-module reference goldens under `.cache/layout-vae/reference`. The script loads `countvae.h5` and `bboxvae.h5` through the original source shim. It fixes the `text`/`figure` and `title`/`list` label sets, count latents and Poisson samples, box latents, and box output noise. It writes `fixture.pt`, `fixed_forward.pt`, and `metadata.json`.

```bash
bash models/layout-vae/reproduce/generate-references.sh
```

## Convert Checkpoints

Convert the released count and box checkpoints into standard `config.json`, `model.safetensors`, `preprocessor_config.json`, and `README.md` artifacts under `.cache/layout-vae/converted/layout-vae-publaynet`.

```bash
bash models/layout-vae/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

Load the converted pipeline from `.cache/layout-vae/converted/layout-vae-publaynet`, generate one layout for `text` and `figure` labels with seed `0`, and print the `bbox`, `labels`, and `mask` output shapes.

```bash
bash models/layout-vae/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

Run the gated vendor-parity suite after generating the original-module references and converting the released checkpoints. The script sets `PARITY_REQUIRE=1` and points pytest at `.cache/layout-vae/reference`, `.cache/layout-vae/converted/layout-vae-publaynet`, and the initialized source submodule.

```bash
bash models/layout-vae/reproduce/run-parity-checks.sh
```

The suite checks conversion for 74 tensors and fixed-latent forward agreement against the original modules. The recorded maximum differences are `0.0` for count outputs and `5.364418e-7` for box outputs, within the `1e-6` tolerance. The larger seeded raw-box drift on stochastic end-to-end generation is attributed to RNG consumption order across PyTorch distribution calls; the fixed-input path agrees with the original modules.

## Results and Limitations

These checks cover the saved fixed-input references and converted checkpoint; they do not establish agreement for stochastic end-to-end generation. This guide documents the reproduction procedure and recorded results, not a new run.
