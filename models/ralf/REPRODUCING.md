# Reproducing RALF

This guide converts the released CGL and PKU checkpoints, compares package inference with the original implementation, and smoke-tests local loading.

Workflow order: download assets, generate references, convert checkpoints, run parity checks, and smoke-test local loading. After conversion, parity and loading checks can run in either order.

## Prerequisites

Run commands from the repository root. Each wrapper selects the `ralf` workspace member with `uv run --package ralf`. Initialize the original implementation before reference generation, checkpoint conversion, or parity checks:

```bash
git submodule update --init vendor/ralf
```

The wrappers read `vendor/ralf` and do not modify its files.

The asset bundle supplies the prepared CGL and PKU data. Parity checks also need an existing S5 campaign for the selected dataset and condition, a frozen cu128 evaluator environment, and one available GPU. Use the [RALF training guide](https://github.com/creative-graphic-design/design-generators/blob/main/models/ralf/TRAINING.md) to locate campaign artifacts and the evaluated runtime.

The converter itself does not import Hydra or OmegaConf, but its wrapper selects the vendor extra; original-code references and parity also require that extra.

Set `GPU_ID` to one numeric device index. `DATA_ROOT` is `.cache/ralf/cache/dataset`, the parent of the `cgl/` and `pku10/` directories used by the runners. Set `EVALUATOR_PYTHON` and `RUNTIME_FREEZE_PATH` explicitly to the evaluated runtime files; for example:

```bash
export EVALUATOR_PYTHON=.cache/ralf/runtime/audit-cu128-cu12/bin/python
export RUNTIME_FREEZE_PATH=.cache/ralf/runtime/audit-cu128-cu12-records/runtime-freeze.txt
```

Choose a new `OUTPUT_ROOT` for each parity invocation.

| Step                | Availability and required inputs                                                                  | Runtime and extras                                                                         | Resources and evidence                                                                         | Outputs                                                                             |
| ------------------- | ------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| Get Assets          | Runnable                                                                                          | Python 3.11; `download` extra                                                              | Authors' cache bundle                                                                          | `.cache/ralf/cache`, `.cache/ralf/cache.zip`, and `.cache/ralf/cache_manifest.json` |
| Check Data          | Not applicable: the downloaded bundle supplies the prepared datasets used by the parity workflow. | No separate data-preparation runtime                                                       | The parity runner reads `DATA_ROOT/cgl/` or `DATA_ROOT/pku10/`.                                | Existing `cgl/` and `pku10/` data directories                                       |
| Generate References | Runnable                                                                                          | Python 3.11; `vendor` extra                                                                | Initialized vendor source, downloaded cache, and `GPU_ID`; CGL unconditional test split        | Reference files under `.cache/ralf/references`                                      |
| Convert Checkpoints | Runnable                                                                                          | Python 3.11; `vendor` extra                                                                | 12 task checkpoints, CGL vocabulary file, and CGL/PKU checkpoint configs                       | 12 strict-conversion folders under `.cache/ralf/converted/`                         |
| Smoke-Test Loading  | Runnable                                                                                          | Package runtime                                                                            | CGL unconditional converted checkpoint; one seeded generation with `top_k=5`                   | Vocabulary size and generated bbox, label, and mask shapes                          |
| Run Parity Checks   | Runnable                                                                                          | Python 3.11; `vendor` extra for fixture tests; frozen cu128 evaluator Python for full TEST | Dataset, S5 campaign, evaluator Python, runtime freeze, `GPU_ID`; CGL unconditional vendor job | Parity artifacts under `OUTPUT_ROOT`                                                |

## Get Assets

The download wrapper saves and unpacks the authors' cache bundle under `.cache/ralf/` and writes a cache manifest.

```bash
bash models/ralf/reproduce/get-assets.sh
```

## Check Data

Not applicable: the downloaded bundle supplies prepared CGL and PKU data under the `cgl` and `pku10` directory names used by the runners.

## Generate References

Generate the original CGL unconditional reference on one selected GPU. This step uses seed `0`, the test split, and batch size `1`.

```bash
bash models/ralf/reproduce/generate-references.sh "$GPU_ID"
```

## Convert Checkpoints

The converter strictly converts all six conditions for CGL and all six conditions for PKU into local folders. CGL conversion reads its vocabulary from the downloaded dataset files.

```bash
bash models/ralf/reproduce/convert-checkpoints.sh
```

Each output folder follows `.cache/ralf/converted/ralf-<dataset>-<condition>-strict`, where `label_size` is written as `label-size`.

## Smoke-Test Loading

The loading smoke test uses `RalfPipeline.from_pretrained` with the converted CGL unconditional checkpoint, generates one seeded layout, and prints the vocabulary and output shapes. It does not smoke-test all 12 converted folders.

```bash
bash models/ralf/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

Run the wrapper once for each dataset-condition pair in this matrix. Set `DATA_ROOT` to the parent directory containing both datasets and `CAMPAIGN_ROOT` to the matching S5 campaign root. The wrapper runs the gated vendor-parity tests before the full TEST comparison on each invocation.

| Dataset | Condition     | Extra argument                                                                       |
| ------- | ------------- | ------------------------------------------------------------------------------------ |
| CGL     | unconditional | Append `"$VENDOR_JOB"`; set it to `.cache/ralf/cache/training_logs/ralf_uncond_cgl`. |
| CGL     | label         | None                                                                                 |
| CGL     | label-size    | None                                                                                 |
| CGL     | completion    | None                                                                                 |
| CGL     | refinement    | None                                                                                 |
| CGL     | relation      | None                                                                                 |
| PKU     | unconditional | None                                                                                 |
| PKU     | label         | None                                                                                 |
| PKU     | label-size    | None                                                                                 |
| PKU     | completion    | None                                                                                 |
| PKU     | refinement    | None                                                                                 |
| PKU     | relation      | None                                                                                 |

For each row, set `DATASET`, `CONDITION`, and `CAMPAIGN_ROOT` to its values, then run:

```bash
bash models/ralf/reproduce/run-parity-checks.sh "$GPU_ID" "$DATA_ROOT" "$EVALUATOR_PYTHON" "$DATASET" "$CONDITION" "$CAMPAIGN_ROOT" "$OUTPUT_ROOT" "$RUNTIME_FREEZE_PATH"
```

For the CGL unconditional row, append the ninth `"$VENDOR_JOB"` argument shown in the table. The wrapper runs relation with seeds `0`, `1`, and `2` while cuDNN is enabled. Other conditions use inference seeds `0`, `1`, and `2` with cuDNN disabled. It runs the vendor-parity `pytest` suite with the package environment, then calls the full TEST evaluator through `EVALUATOR_PYTHON` without synchronizing that frozen environment.

## Results and Limitations

The parity runner writes each result under `OUTPUT_ROOT/<dataset>/<condition>`. Relation runs use separate `seed-0`, `seed-1`, and `seed-2` subdirectories. Results depend on matching dataset inputs, campaign artifacts, evaluator environment, runtime freeze, and selected GPU. The original unconditional fixture run recorded 6 passing tests; the current marker-selected suite may cover a different set.

This walkthrough converts released checkpoints and checks inference; it does not launch training. The loading smoke test covers only CGL unconditional, while parity runs each selected dataset-condition row against the full TEST split.
