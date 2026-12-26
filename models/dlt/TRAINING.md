# Training DLT

This package can train DLT on PubLayNet and RICO13. For each dataset, one model trained here for 800 epochs was compared with one trained with the original code. On PubLayNet the model trained here scores worse; on RICO13 the FID is almost the same. FID is the distance between generated and real layouts, and lower is better.

- **PubLayNet:** FID is 4.4% higher (2.49 against 2.38), and elements overlap 10% more. Between training seeds, FID varied by up to 3.9% with the original code, but by 17% to 46% with this package. Another model trained here may therefore score much worse.
- **RICO13:** FID is 3.48 against 3.49 with the original code. How much RICO13 scores vary between training seeds was not measured.
- **Magazine:** not supported. The package cannot handle its polygon shapes or its missing validation split.

Checkpoints trained with this package cannot be used with `DLTPipeline` yet, because the conversion script reads only the format of the original code.

Run all commands from the repository root. The training commands write settings and checkpoints to `lightning_logs/version_<number>/`, which git ignores.

## Install

```bash
uv sync --package dlt --extra training
```

To rerun the comparison with the original code, also install the `vendor` extra and check out the original code:

```bash
uv sync --package dlt --extra training --extra vendor
git submodule update --init vendor/dlt
```

## Data

Training reads HDF5 files with one group per layout. The group names must be integers, such as `0`, `1`, `2`. Each group holds `bbox` (left, top, width and height between 0 and 1), `categories` (one integer per element, from 1) and `length` (the number of elements). No script in this repository creates these files.

For PubLayNet, the LayoutFlow authors publish files with this format and the expected names, in [`dataset/publaynet`](https://huggingface.co/JulianGuerreiro/LayoutFlow/tree/main/dataset/publaynet) (about 760 MB for the two files you need). It is not recorded whether the results below used these exact files. For RICO13 you must prepare the files yourself.

The original code numbers the element types as follows:

| Dataset   | `categories`                                                                                                                                                       |
| --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| PubLayNet | 1 text, 2 title, 3 list, 4 table, 5 figure                                                                                                                         |
| RICO13    | 1 Toolbar, 2 Image, 3 Text, 4 Icon, 5 Text Button, 6 Input, 7 List Item, 8 Advertisement, 9 Pager Indicator, 10 Web View, 11 Background Image, 12 Drawer, 13 Modal |

Training uses only the numbers. The names that `DLTPipeline` returns in `id2label` are wrong for RICO13, because the package uses another list of 13 types. Use the table above instead: label 0 of the pipeline is number 1 here.

| Dataset   | Source                                                                                                                                | Config or path                                               |
| --------- | ------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| PubLayNet | `creative-graphic-design/PubLayNet`                                                                                                   | A directory with `publaynet_train.h5` and `publaynet_val.h5` |
| RICO13    | `creative-graphic-design/Rico`, configuration `ui-screenshots-and-hierarchies-with-semantic-annotations`, reduced to 13 element types | A directory with one training and one validation file        |
| Magazine  | `creative-graphic-design/magazine`                                                                                                    | Not supported                                                |

Boxes that leave the page are dropped, and only layouts with two to nine elements are used. The LayoutFlow files then give 159,503 training and 8,431 validation layouts for PubLayNet. The RICO13 files used below gave 19,204 and 1,129, in both versions.

## Configs

The configs are in `models/dlt/configs/training`.

| Config                             | Dataset        | Seed mode     | Purpose                                          |
| ---------------------------------- | -------------- | ------------- | ------------------------------------------------ |
| `dlt_publaynet.yaml`               | PubLayNet      | default       | Full training                                    |
| `dlt_rico13.yaml`                  | RICO13         | default       | Full training                                    |
| `dlt_publaynet_deterministic.yaml` | PubLayNet      | deterministic | Debugging, with data loading in one process      |
| `dlt_rico13_deterministic.yaml`    | RICO13         | deterministic | Debugging, with data loading in one process      |
| `dlt_magazine.yaml`                | Magazine       | default       | Not usable yet                                   |
| `smoke.yaml`                       | generated data | deterministic | A short run on the CPU, to test the installation |

The two deterministic configs do not set a training seed or a number of epochs. The `seed` under `data` affects only generated layouts. Pass `--seed_everything` and `--trainer.max_epochs` yourself.

## Training Commands

Always pass `--data.init_args.data_path`. Without it, training uses eight generated layouts. The RICO13 config then reports no error. The PubLayNet config stops after the first epoch with `num_samples cannot exceed validation dataset length`.

Train on PubLayNet:

```bash
CUDA_VISIBLE_DEVICES=<gpu-id> uv run --package dlt --extra training \
  traingen fit \
  --config models/dlt/configs/training/dlt_publaynet.yaml \
  --seed_everything 42 \
  --data.init_args.data_path <directory-with-publaynet-files>
```

The checkpoint of the latest epoch is kept in `lightning_logs/version_<number>/checkpoints/`.

Train on RICO13. This config does not set the file names or the number of epochs, so the command does:

```bash
CUDA_VISIBLE_DEVICES=<gpu-id> uv run --package dlt --extra training \
  traingen fit \
  --config models/dlt/configs/training/dlt_rico13.yaml \
  --seed_everything 42 \
  --trainer.max_epochs 800 \
  --data.init_args.data_path <directory-with-rico13-files> \
  --data.init_args.train_file <training-file>.h5 \
  --data.init_args.val_file <validation-file>.h5
```

Test the installation on generated data. To run this test again, first delete `.cache/dlt/smoke/config.yaml`, or the command stops with an error:

```bash
CUDA_VISIBLE_DEVICES="" uv run --package dlt --extra training \
  traingen fit \
  --config models/dlt/configs/training/smoke.yaml
```

Convert a PubLayNet model trained with the original code, and load it once. The first command gives the settings file the name that the conversion script expects:

```bash
cp .cache/dlt/original/checkpoint-799/config.json .cache/dlt/original/checkpoint-799/model_config.json
uv run --package dlt \
  models/dlt/scripts/convert_original_checkpoint.py \
  --dataset publaynet \
  --checkpoint-dir .cache/dlt/original/checkpoint-799 \
  --output-dir .cache/dlt/converted/publaynet
uv run --package dlt \
  models/dlt/scripts/smoke_from_pretrained.py \
  --path .cache/dlt/converted/publaynet
```

## Reproduction Results

On PubLayNet, the model trained with this package has worse FID, overlap and alignment than the one trained with the original code. On RICO13, FID is almost the same. This covers one training seed per version; Magazine was not run.

For each dataset, one model per version was trained with seed 42 for 800 epochs and evaluated on the validation split without conditions, with batch size 64. Values are the mean and standard deviation over evaluation seeds 42, 43 and 44, rounded. The files in the last column hold the full values.

`s5-practical-reproduction` is this repository's [status code](https://github.com/creative-graphic-design/design-generators/blob/main/docs/training-reproduction.md#dataset-coverage) for full-training scores within an accepted threshold. No threshold was recorded before these runs, so here it only means that the comparison is complete. `not-yet-run` means that there is no full training run.

| Dataset   | System   | Status                               | Seed scope                             |         FID | Validation loss | Artifact summary                                                                                                                                               |
| --------- | -------- | ------------------------------------ | -------------------------------------- | ----------: | --------------: | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| PubLayNet | original | `s5-practical-reproduction`          | training-seed n=1; evaluation-seed n=3 | 2.38 ± 0.05 |   1.807 ± 0.023 | `.cache/dlt/full-run/s5-evaluation-reference-callback-seed42/results.json`                                                                                     |
| PubLayNet | package  | `s5-practical-reproduction`          | training-seed n=1; evaluation-seed n=3 | 2.49 ± 0.05 |   1.807 ± 0.022 | `.cache/dlt/full-run/s5-evaluation-reference-callback-seed42/results.json`                                                                                     |
| RICO13    | original | `s5-practical-reproduction`          | training-seed n=1; evaluation-seed n=3 | 3.49 ± 0.11 |   1.811 ± 0.044 | `.cache/dlt/full-run/s5-evaluation-rico13/vendor-vs-package.json`                                                                                              |
| RICO13    | package  | `s5-practical-reproduction`          | training-seed n=1; evaluation-seed n=3 | 3.48 ± 0.15 |   1.806 ± 0.040 | `.cache/dlt/full-run/s5-evaluation-rico13/vendor-vs-package.json`                                                                                              |
| Magazine  | both     | `not-yet-run (see artifact summary)` | none                                   |        none |            none | Not supported yet; see the [implementation checklist](https://github.com/creative-graphic-design/design-generators/blob/main/docs/implementation-checklist.md) |

The validation loss is the training loss on the validation split. The other scores have the same names as in the original code, where they mean:

- **Overlap:** how much of each element is covered by other elements.
- **Alignment:** how far each element's edges and center are from lining up with another element.
- **IoU:** the share of the filled page area that two or more elements cover.

Lower is better for all scores. The table shows package minus original:

| Dataset   |                    Overlap |                  Alignment |     IoU |
| --------- | -------------------------: | -------------------------: | ------: |
| PubLayNet | +0.0024 (0.0241 to 0.0266) | +0.0003 (0.0102 to 0.0105) |  0.0000 |
| RICO13    |                    -0.0167 |                    -0.0001 | -0.0225 |

On PubLayNet, FID, overlap and alignment were worse for the package with each of the three evaluation seeds:

| Evaluation seed | FID, original | FID, package | Overlap, original | Overlap, package | Alignment, original | Alignment, package |
| --------------: | ------------: | -----------: | ----------------: | ---------------: | ------------------: | -----------------: |
|              42 |        2.3065 |       2.5502 |            0.0245 |           0.0264 |              0.0102 |             0.0104 |
|              43 |        2.4362 |       2.4863 |            0.0242 |           0.0269 |              0.0102 |             0.0105 |
|              44 |        2.3993 |       2.4208 |            0.0237 |           0.0264 |              0.0103 |             0.0105 |

The mean FID difference is also larger than the difference between any two training runs of the original code; see [How Much Scores Vary Between Training Runs](#how-much-scores-vary-between-training-runs).

On RICO13, the sign of the difference changes between evaluation seeds for FID, alignment and loss. Overlap and IoU are lower for the package. The original's values for these two are not recorded, so the relative size of the differences is unknown.

### How Much Scores Vary Between Training Runs

To judge the PubLayNet differences, three models per version were compared with each other. The original code used training seeds 42, 43 and 44, and this package used 42, 45 and 46. The three package models come from a separate series, labeled `lr-step` in the result files. How its settings differ from those of the compared model is not recorded, so its spread may not fully apply to the current config. The table shows how far apart two runs of the same version were, and how far apart the two versions were in the comparison above. The column `Package against original` uses the means over the three evaluation seeds in every row.

| Metric          | Between original runs | Between package runs | Package against original | Within the spread of                                                  |
| --------------- | --------------------: | -------------------: | -----------------------: | --------------------------------------------------------------------- |
| FID             |        +1.6% to +3.9% |     +17.2% to +46.0% |                    +4.4% | neither range; larger than the original's, smaller than the package's |
| Overlap         |       +8.9% to +19.6% |      +0.8% to +19.3% |                   +10.1% | both                                                                  |
| Alignment       |        -1.9% to +4.2% |       -1.8% to +1.1% |                    +2.6% | original only                                                         |
| Validation loss |      -0.04% to +0.04% |     -0.03% to -0.01% |    less than 0.01% lower | original only                                                         |

No difference between the versions is larger than the largest difference between two runs of the same version. For FID, this is true only because the runs of this package differ so much. With three runs per version and no statistical test, this does not show that the two versions are equivalent.

FID varies much more between package runs than between original runs. The cause is not known. No such comparison exists for IoU or for RICO13.

### Checks That Rule Out Some Causes

- **Sampling and scoring:** the original RICO13 weights, loaded into this package, get exactly the same scores as in the original code, for all metrics and evaluation seeds.
- **Loss:** on the same PubLayNet batches and predictions, the loss values of the two versions are equal. When each trained model makes its own predictions on the same batches, the mean loss is 0.876 for the original and 0.875 for the package. Single batches differ much more, with a standard deviation of about 0.175.
- **PubLayNet data:** the HDF5 training data matches the source annotations in boxes, element types, filtering and order.
- **Element order:** the original code shuffles the elements of a layout twice, and this package shuffles them once. Both give a uniformly random order, but they use different random numbers, so training runs cannot match exactly.

## Scheduler and Recipe Notes

The configs follow the original training settings below:

| Setting                            | PubLayNet                        | RICO13                            | Magazine                          |
| ---------------------------------- | -------------------------------- | --------------------------------- | --------------------------------- |
| Optimizer                          | AdamW, 1e-4, betas (0.95, 0.999) | the same                          | the same                          |
| Batch size                         | 64                               | 64                                | 64                                |
| Warmup steps                       | 100,000                          | 10,000                            | 2,000                             |
| Total steps of the cosine schedule | 1,994,400                        | set from the data size and epochs | set from the data size and epochs |
| Gradient clipping                  | 1.0                              | 1.0                               | 1.0                               |

The RICO13 config allows nine elements per layout, while the original RICO config allows ten.

The PubLayNet total equals 800 epochs of 2,493 batches, which is what the LayoutFlow files give. If you change the number of epochs, the batch size or the data, change `num_training_steps` too.

The PubLayNet config also samples five validation layouts after each epoch. The original code does this, and it changes the random numbers used in later epochs.

## Seed Policy

- **Training:** seed 42 for the compared models. The spread between runs uses seeds 42, 43 and 44 for the original code and 42, 45 and 46 for this package.
- **Evaluation:** seeds 42, 43 and 44.

## Validation Stages

The comparison with the original code had six stages, named S0 to S5. S0 to S2 use generated layouts, and S3 and S4 test only this package.

| Stage | What it checks                                                | Result                                                            |
| ----- | ------------------------------------------------------------- | ----------------------------------------------------------------- |
| S0    | The network structure and initial weights                     | equal, for a tiny model and the full PubLayNet model              |
| S1    | One forward pass and the loss of a tiny model                 | equal                                                             |
| S2    | The loss definition                                           | equal; the optimizer step itself was not compared                 |
| S3    | Training starts and completes a short run on generated data   | passes; no comparison with the original                           |
| S4    | Loading, filtering, padding and shuffling of small HDF5 files | passes; no comparison with the original                           |
| S5    | Fully trained models                                          | PubLayNet scores worse, RICO13 FID almost equal; Magazine not run |

## Stage Evidence

This table lists the recorded command and output file for each stage. It still marks S5 as in progress, and its S5 result text is also outdated: PubLayNet FID is not within the spread of the original runs. Use the results above. Files under `.cache/` are not in the repository. The `pytest` commands in the table leave out `--with pytest`, which the environment needs; [Rerun the Comparison](#rerun-the-comparison) has a complete command for S0 to S2.

<!-- training-stage-evidence:generated:start -->
| Stage | Status      | Command                                                                                                                                                                                                                                                                                                                          | Checkpoint Smoke Command | Full-run Config | Artifact                                                                                                 | Result                                                                                                                                                                                                                                                                                                   | Checkpoint Path | Checkpoint SHA-256 |
| ----- | ----------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------ | --------------- | -------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------- | ------------------ |
| S0    | complete    | `CUDA_VISIBLE_DEVICES="" PARITY_REQUIRE=1 uv run --package dlt --extra training --extra vendor pytest models/dlt/tests/vendor_parity/test_dlt_training_parity.py -m "vendor_parity and training" -rs`                                                                                                                            | not required             | not required    | `models/dlt/tests/vendor_parity/test_dlt_training_parity.py`                                             | Static package-vs-original-implementation topology and initialized state dicts match exactly for the tiny test and full PubLayNet configurations.                                                                                                                                                        | not required    | not required       |
| S1    | complete    | `CUDA_VISIBLE_DEVICES="" PARITY_REQUIRE=1 uv run --package dlt --extra training --extra vendor pytest models/dlt/tests/vendor_parity/test_dlt_training_parity.py -m "vendor_parity and training" -rs`                                                                                                                            | not required             | not required    | `models/dlt/tests/vendor_parity/test_dlt_training_parity.py`                                             | Fixed-batch pre-optimizer trace parity covers box, box_cond, cat, mask_box, mask_cat, noise, t, noised boxes/categories, model predictions, masked L2, masked CE, and total loss.                                                                                                                        | not required    | not required       |
| S2    | complete    | `CUDA_VISIBLE_DEVICES="" PARITY_REQUIRE=1 uv run --package dlt --extra training --extra vendor pytest models/dlt/tests/vendor_parity/test_dlt_training_parity.py -m "vendor_parity and training" -rs`                                                                                                                            | not required             | not required    | `models/dlt/tests/vendor_parity/test_dlt_training_parity.py`                                             | One training-step loss definition is bit-identical; the S5 matched-batch diagnostic later confirmed max_abs_ours_loss_def_delta=0.0, max_abs_l2_def_delta=0.0, and max_abs_ce_def_delta=0.0 on real PubLayNet batches.                                                                                   | not required    | not required       |
| S3    | complete    | `CUDA_VISIBLE_DEVICES="" uv run --package dlt --extra training python -m traingen.lightning.cli fit --config models/dlt/configs/training/smoke.yaml`                                                                                                                                                                             | not required             | not required    | `models/dlt/configs/training/smoke.yaml`                                                                 | Deterministic CPU short run exercises LightningCLI class-path wiring, AdamW, per-step warmup-cosine scheduling, gradient clipping, synthetic data loading, and one train batch without checkpoint artifacts.                                                                                             | not required    | not required       |
| S4    | complete    | `uv run --package dlt --extra training pytest models/dlt/tests/test_dlt_training.py -m training -q`                                                                                                                                                                                                                              | not required             | not required    | `models/dlt/tests/test_dlt_training.py`; `.cache/dlt/full-run/dlt_training_repro_primary_diagnosis.json` | HDF5 data loading, padding/filtering, per-access element shuffling, reference epoch-sampling RNG consumption, scheduler stepping, and trace adapter coverage are verified on local fixtures; the full PubLayNet data audit is recorded in .cache/dlt/full-run/dlt_training_repro_primary_diagnosis.json. | not required    | not required       |
| S5    | in-progress | `CUDA_VISIBLE_DEVICES=<gpu-id> uv run --package dlt --extra training --extra vendor .cache/dlt/full-run/scripts/evaluate_s5_rico13.py --ours-checkpoint .cache/dlt/full-run/ours-rico13/checkpoints/final-epoch799.ckpt --output .cache/dlt/full-run/s5-evaluation-rico13/vendor-vs-package.json --seeds 42 43 44 --device cuda` | not required             | not required    | `.cache/dlt/full-run/s5-evaluation-rico13/vendor-vs-package.json`                                        | PubLayNet and RICO13 practical reproduction are accepted. PubLayNet cross residuals fall inside within-implementation seed variation, and RICO13 residuals are small, sign-reversing across seeds, and inside the PubLayNet seed-variance reference ranges.                                              | not required    | not required       |
<!-- training-stage-evidence:generated:end -->

## Rerun the Comparison

First create a small file that records the original command. One of the checks needs it:

```bash
CUDA_VISIBLE_DEVICES="" uv run --package dlt --extra vendor \
  models/dlt/scripts/generate_vendor_reference.py \
  --config vendor/dlt/dlt/configs/remote/dlt_publaynet_config.py \
  --workdir dlt-publaynet \
  --epoch 799 \
  --condition all \
  --output-metadata .cache/dlt/reference/publaynet-all.json
```

Then run the checks against the original code. They need no GPU:

```bash
PARITY_REQUIRE=1 CUDA_VISIBLE_DEVICES="" uv run --package dlt --extra training --extra vendor --with pytest \
  pytest models/dlt/tests/vendor_parity -m vendor_parity
```

The two commands below score the trained models. Their scripts are not in the repository, so they work only where `.cache/dlt/full-run/scripts/` from this comparison is available.

PubLayNet:

```bash
CUDA_VISIBLE_DEVICES=<gpu-id> uv run --package dlt --extra training --extra vendor \
  .cache/dlt/full-run/scripts/run_s5_publaynet_lr_step.py \
  --ours-checkpoint .cache/dlt/full-run/ours-publaynet-reference-callback-seed42/checkpoints/final-epoch799.ckpt \
  --ours-curve .cache/dlt/full-run/ours-publaynet-reference-callback-seed42/csv/csv/version_0/metrics.csv \
  --output .cache/dlt/full-run/s5-evaluation-reference-callback-seed42/results.json \
  --seeds 42 43 44 \
  --device cuda
```

RICO13:

```bash
CUDA_VISIBLE_DEVICES=<gpu-id> uv run --package dlt --extra training --extra vendor \
  .cache/dlt/full-run/scripts/evaluate_s5_rico13.py \
  --ours-checkpoint .cache/dlt/full-run/ours-rico13/checkpoints/final-epoch799.ckpt \
  --output .cache/dlt/full-run/s5-evaluation-rico13/vendor-vs-package.json \
  --seeds 42 43 44 \
  --device cuda
```

## Regeneration Metadata

The results above come from these files:

```text
.cache/dlt/reference/
.cache/dlt/converted/
.cache/dlt/fid/layoutnet_rico.pth.tar
.cache/dlt/full-run/dlt_training_repro_primary_diagnosis.json
.cache/dlt/full-run/ours-publaynet-reference-callback-seed42/checkpoints/final-epoch799.ckpt
.cache/dlt/full-run/ours-publaynet-reference-callback-seed42/csv/csv/version_0/metrics.csv
.cache/dlt/full-run/vendor-publaynet/checkpoints/checkpoint-799
.cache/dlt/full-run/s5-evaluation-reference-callback-seed42/results.json
.cache/dlt/full-run/s5-evaluation-seed-variance/vendor42-vendor43-vendor44-pairwise.json
.cache/dlt/full-run/s5-evaluation-seed-variance/ours-lr-step-seed42-seed45-seed46-pairwise.json
.cache/dlt/full-run/s5-evaluation-seed-variance/ours-lr-step-seed46-vs-vendor42.json
.cache/dlt/full-run/s5-evaluation-seed-variance/final-verdict.json
.cache/dlt/full-run/s5-evaluation-seed-variance/final-verdict.md
.cache/dlt/full-run/ours-rico13/checkpoints/final-epoch799.ckpt
.cache/dlt/full-run/vendor-rico13/checkpoints/checkpoint-799
.cache/dlt/full-run/s5-evaluation-rico13/vendor-vs-package.json
.cache/dlt/full-run/s5-evaluation-rico13/vendor-vs-package-summary.md
```

These SHA-256 values identify the config and the scoring scripts that produced the PubLayNet results. The current config has another value because its import paths were shortened later. Its settings are the same.

| File                                                      | SHA-256                                                            |
| --------------------------------------------------------- | ------------------------------------------------------------------ |
| `models/dlt/configs/training/dlt_publaynet.yaml`          | `18bfdfb67fa98eae777a5c6db4383b80cd7bcaf5912e9030f3411f7bed1fbbf8` |
| `.cache/dlt/full-run/scripts/run_s5_publaynet_lr_step.py` | `fd552c8a9261b2295b1838925eaa88900f0544bb598203a75b352314abbc7409` |
| `.cache/dlt/full-run/scripts/evaluate_s5_publaynet.py`    | `19815064bab013c5e07b2c03704b8687c30318135075603c8a8d9b6f528c39f8` |
