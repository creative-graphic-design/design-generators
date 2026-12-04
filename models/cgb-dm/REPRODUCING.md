# Reproducing CGB-DM Checks

This guide reruns CGB-DM's PKU source-order and package/reference checks, then converts and loads an existing PKU training checkpoint. It does not run full training or generated-metric evaluation; those procedures and results are in [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/cgb-dm/TRAINING.md).

| Dataset          | Required data                                                    | Checkpoint                   | Covered actions                                                 |
| ---------------- | ---------------------------------------------------------------- | ---------------------------- | --------------------------------------------------------------- |
| PKU PosterLayout | Original CGB-DM asset tree at `.cache/cgb-dm/datasets/pku/split` | Existing training checkpoint | Source-order manifest, conversion, loading smoke, staged parity |

Workflow order: get assets, check data, generate references, convert checkpoints, smoke-test loading, then run parity checks.

## Prerequisites

Run the GPU steps in an already available Colab runtime with one GPU. Set `GPU_ID` to that device's index before reference generation and parity checks. Set `CGB_DM_CHECKPOINT` to the existing checkpoint path before conversion. The scripts do not create a runtime or select a device. Keep generated files and downloaded assets under `.cache/cgb-dm/`.

| Step                | Availability and required inputs                                     | Runtime and extras                      | Resources and evidence                                                           | Outputs                                                                 |
| ------------------- | -------------------------------------------------------------------- | --------------------------------------- | -------------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| Get Assets          | Runnable                                                             | `cgb-dm`                                | CPU; manually stage data; helper does not download                               | `.cache/cgb-dm/original-assets/datasets/`                               |
| Check Data          | Not applicable: this workflow has no independent data-check command. | none                                    | Data availability is checked by the reference and parity commands                | No separate report                                                      |
| Generate References | Runnable                                                             | `cgb-dm`                                | Colab GPU; requires `GPU_ID`                                                     | Metadata and PKU source-order manifest under `.cache/cgb-dm/reference/` |
| Convert Checkpoints | Runnable                                                             | `cgb-dm`                                | Package runtime; requires `CGB_DM_CHECKPOINT`; no GPU argument                   | `.cache/cgb-dm/converted/pku/`                                          |
| Smoke-Test Loading  | Runnable                                                             | `cgb-dm`                                | Colab runtime; requires the converted PKU pipeline; one synthetic inference call | Printed bounding-box shape                                              |
| Run Parity Checks   | Runnable                                                             | `cgb-dm` with `vendor` extra and `pytz` | Colab GPU; requires `GPU_ID`, data tree, manifest and vendor submodule           | Pytest pass, skip or failure report                                     |

The original asset helper prints `.cache/cgb-dm/original-assets/datasets/` as its placement directory. Place the PKU split at `.cache/cgb-dm/datasets/pku/split` for reference generation and parity checks. The helper does not fetch or extract assets.

No public generator checkpoint URL is available. Supply a locally obtained or trained checkpoint at conversion time. No dataset download, checkpoint download or asset extraction is started by these scripts.

Install the `cgb-dm` package environment before running the commands. Install the `vendor` extra and `pytz` only for parity checks. The original implementation must be present in `vendor/layout-dit`.

## Get Assets

```bash
bash models/cgb-dm/reproduce/get-assets.sh
```

## Check Data

Not applicable: this workflow has no independent data-check command.

## Generate References

This command writes reference metadata and a PKU training source-order manifest. It does not generate model inference outputs.

```bash
bash models/cgb-dm/reproduce/generate-references.sh
```

## Convert Checkpoints

Set `CGB_DM_CHECKPOINT` to the existing PKU training checkpoint path. Relative paths are resolved from the repository root.

```bash
bash models/cgb-dm/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

The smoke test loads the converted PKU pipeline and prints the shape from one synthetic call.

```bash
bash models/cgb-dm/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

The gated suite compares staged package behavior with the original implementation. It requires the data tree, generated manifest and vendor submodule listed above.

```bash
bash models/cgb-dm/reproduce/run-parity-checks.sh
```

## Results and Limitations

The manifest records source-order metadata; it is not a generated model reference. The parity suite executes the original implementation during comparison.

Recorded staged checks and full-run generated-metric results are in [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/cgb-dm/TRAINING.md). This walkthrough does not claim a new run or a new result.
