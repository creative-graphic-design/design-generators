# Reproducing Flex-DM Agreement Checks

This walkthrough compares the [`🤗transformers`](https://huggingface.co/docs/transformers/index) package with original Flex-DM references for the released `ours-exp-ft` checkpoints on Crello and RICO. It covers forward outputs, converted checkpoint loading, and layer probes; it does not reproduce training.

The fixed matrix uses Crello tasks `elem`, `pos`, `attr`, `img`, and `txt`, plus RICO tasks `elem`, `pos`, and `attr`. Forward references use seed `0`, iterations `1` and `4`, batch size `1`, and one maximum step. Layer probes cover the same task sets.

Workflow order: Get Assets, Check Data, Generate References, Convert Checkpoints, Smoke-Test Loading, then Run Parity Checks.

## Prerequisites

Run commands from the repository root on a host with one available CUDA device; no RAM minimum is documented. Choose one free CUDA device with `scripts/pick_free_gpus.sh 1`; set `GPU_ID` to a specific available index before running the commands to select that device explicitly. Export `CUDA_VISIBLE_DEVICES="$GPU_ID"` and `NVIDIA_TF32_OVERRIDE=0` before setup commands or scripts. Scripts use that device without selecting a fallback.

Use the `data` and `vendor-tf` extras with the `dev` dependency group. The `dev` group provides pytest. Run `uv sync --locked --package flex-dm --group dev --extra data --extra vendor-tf` to prepare the environment.

The verified CUDA 13 PyTorch and TensorFlow 2.15.1 setup has an NCCL library conflict. Set `flex_dm_python` with `flex_dm_python="$(uv run --locked --no-sync --package flex-dm python -c 'import sys; print(sys.executable)')"`. Remove `nvidia-nccl-cu12` with `uv pip uninstall --python "$flex_dm_python" nvidia-nccl-cu12`. Reinstall `nvidia-nccl-cu13==2.29.7` with `uv pip install --python "$flex_dm_python" --reinstall nvidia-nccl-cu13==2.29.7`. Keep TensorFlow's other CUDA 12 packages installed. Use `uv run --no-sync` for later commands so uv does not restore the conflicting package.

Each step uses the `flex-dm` package environment and reads or writes under `.cache/flex-dm`. Downloads, extracted data, references, converted checkpoints, and probes stay in that directory. The asset step initializes the original-code submodule and downloads released weights and Crello and RICO data. The original code and data remain local to the checkout.

| Step                | Availability and required inputs                                 | Runtime and extras                                                               | Resources and evidence                                                  | Outputs                                            |
| ------------------- | ---------------------------------------------------------------- | -------------------------------------------------------------------------------- | ----------------------------------------------------------------------- | -------------------------------------------------- |
| Get Assets          | Runnable                                                         | Repository access; `flex-dm`; `data`, `vendor-tf`, `dev`                         | Network access; one selected GPU; disk space checked before Crello data | Original weights, data, and checkpoint inventories |
| Check Data          | Not applicable: no independent data-check command is documented. | —                                                                                | Data is checked when references are generated.                          | —                                                  |
| Generate References | Runnable                                                         | Downloaded weights and data; `flex-dm`; `data`, `vendor-tf`                      | One selected GPU; original TensorFlow references                        | Forward cases and TensorFlow layer probes          |
| Convert Checkpoints | Runnable                                                         | Downloaded weights and data; `flex-dm`; `data`, `vendor-tf`                      | One selected GPU                                                        | Crello and RICO `transformers` checkpoints         |
| Smoke-Test Loading  | Runnable                                                         | Converted checkpoints; `flex-dm`                                                 | One selected GPU                                                        | Printed box and label shapes for each checkpoint   |
| Run Parity Checks   | Runnable                                                         | References, probes, converted checkpoints; `flex-dm`; `data`, `vendor-tf`, `dev` | One selected GPU; all required local evidence                           | Probe comparisons and 17 required checks           |

## Get Assets

The script checks available disk space before downloading and extracting the Crello archive. It also downloads the released weights and both datasets and writes TensorFlow checkpoint inventories.

```bash
bash models/flex-dm/reproduce/get-assets.sh
```

Assets and inventory reports are stored under `.cache/flex-dm/original` and `.cache/flex-dm/reports`.

## Check Data

Not applicable: Flex-DM has no independent data-check command; dataset validation occurs while original references are generated.

## Generate References

This step creates original TensorFlow forward references and exports layer probes. TensorFlow TF32 is disabled for both operations.

```bash
bash models/flex-dm/reproduce/generate-references.sh
```

Forward references are written under `.cache/flex-dm/goldens`. This includes `reference_results.json` and per-case arrays under `forward_cases/`. Layer probes are written under `.cache/flex-dm/probes`.

## Convert Checkpoints

The script converts the released Crello and RICO `ours-exp-ft` checkpoints with the existing conversion runner.

```bash
bash models/flex-dm/reproduce/convert-checkpoints.sh
```

Converted checkpoints are stored under `.cache/flex-dm/converted/flex-dm-crello` and `.cache/flex-dm/converted/flex-dm-rico`.

## Smoke-Test Loading

The script loads each converted checkpoint locally and runs one completion step. The runner prints the output box and label shapes.

```bash
bash models/flex-dm/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

The script compares every saved layer probe for all documented tasks, then runs the 17 released-checkpoint checks with required evidence enabled. Training validation commands are listed separately in [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/flex-dm/TRAINING.md). All 17 checks must pass without skips.

```bash
bash models/flex-dm/reproduce/run-parity-checks.sh
```

Probe comparison reports are stored beside their inputs under `.cache/flex-dm/probes`. Pytest reads forward cases under `.cache/flex-dm/goldens`.

## Results and Limitations

The workflow records original TensorFlow forward outputs and layer probes for the stated dataset and task matrix. Passing the required parity suite establishes agreement only for those saved cases and checkpoints.

This walkthrough documents the acceptance procedure and expected coverage. It does not claim a new run result. The required data, checkpoint files, and generated reference outputs must be present locally before parity checks can pass.
