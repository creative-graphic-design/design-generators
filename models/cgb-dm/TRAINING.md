# Training CGB-DM

This package can train CGB-DM on PKU PosterLayout and CGL. The authors have not released trained weights, so training is the only way to get a working model.

- **CGL:** a model trained here scores about the same as one trained with the original code. The score ranges overlap for all six metrics, with one training run per version.
- **PKU PosterLayout:** training is unstable in both versions. Most runs give a model that never places an underlay, the shape drawn behind a text. This happened in 3 of 4 original runs and 4 of 5 package runs.

After training on PKU PosterLayout, check that the model generates underlays. If it does not, train again with another seed.

Run all commands from the repository root. Data, checkpoints and results go under `.cache/cgb-dm/`, which git ignores.

## Install

```bash
uv sync --package cgb-dm --extra training
```

To rerun the comparison with the original code, also install the `vendor` extra and check out the original code:

```bash
uv sync --package cgb-dm --extra training --extra vendor
git submodule update --init vendor/layout-dit
```

## Data

Training needs the authors' data archive, about 13 GB. It holds the poster images with text and graphics removed, saliency maps, saliency boxes and layout annotations. No script downloads it: get it from the link in the [LayoutDiT README](https://github.com/yuli0103/LayoutDiT#download-data) and extract it so that the paths below exist.

| Dataset                 | Source                                                                | Config or path                     |
| ----------------------- | --------------------------------------------------------------------- | ---------------------------------- |
| PKU PosterLayout CGB-DM | Authors' archive, based on `creative-graphic-design/PKU-PosterLayout` | `.cache/cgb-dm/datasets/pku/split` |
| CGL CGB-DM              | Authors' archive, based on `creative-graphic-design/CGL-Dataset`      | `.cache/cgb-dm/datasets/cgl/split` |

Each `split` directory holds `train/`, `val/` and `csv/`. Validation images are in `val/inpaint`.

## Configs

The configs are in `models/cgb-dm/configs/training`.

| Config                                       | Dataset                 | Seed mode     | Purpose                                               |
| -------------------------------------------- | ----------------------- | ------------- | ----------------------------------------------------- |
| `cgb_dm_pku_posterlayout.yaml`               | PKU PosterLayout CGB-DM | default       | Full training                                         |
| `cgb_dm_cgl.yaml`                            | CGL CGB-DM              | default       | Full training                                         |
| `cgb_dm_pku_posterlayout_deterministic.yaml` | PKU PosterLayout CGB-DM | deterministic | Debugging with repeatable results                     |
| `cgb_dm_cgl_deterministic.yaml`              | CGL CGB-DM              | deterministic | Debugging with repeatable results                     |
| `smoke.yaml`                                 | generated data          | deterministic | One batch with a tiny model, to test the installation |

## Training Commands

For PKU PosterLayout, first write the list that fixes the order of the training images. The config reads it so that the image list has the same order as in the original code. Training then shuffles the images.

```bash
CUDA_VISIBLE_DEVICES=<gpu-index> uv run --package cgb-dm \
  models/cgb-dm/scripts/generate_reference_outputs.py \
  --dataset pku_posterlayout \
  --data-root .cache/cgb-dm/datasets/pku/split \
  --manifest-output .cache/cgb-dm/reference/pku_posterlayout_train_manifest.json
```

Train on PKU PosterLayout. The config sets no seed, so choose one:

```bash
CUDA_VISIBLE_DEVICES=<gpu-index> uv run --package cgb-dm --extra training \
  traingen fit \
  --config models/cgb-dm/configs/training/cgb_dm_pku_posterlayout.yaml \
  --seed_everything 42 \
  --trainer.default_root_dir .cache/cgb-dm/full-run/ours-pku
```

For CGL, use `cgb_dm_cgl.yaml` and another output directory. It needs no image list.

Convert the checkpoint into a pipeline directory and load it once. For CGL, add `--dataset cgl` to the conversion command, because the default is PKU PosterLayout.

```bash
uv run --package cgb-dm models/cgb-dm/scripts/convert_training_checkpoint.py \
  --checkpoint .cache/cgb-dm/checkpoints/example.ckpt \
  --output-dir .cache/cgb-dm/converted/pku
uv run --package cgb-dm models/cgb-dm/scripts/smoke_from_pretrained.py \
  --path .cache/cgb-dm/converted/pku
```

Replace `example.ckpt` with your checkpoint. Training saves it in `lightning_logs/version_0/checkpoints/` under the output directory; the number grows with each run. The second command runs one sampling step and prints the shape of the boxes.

## Reproduction Results

All scores are the mean and standard deviation over evaluation seeds 1, 2 and 3, rounded to six decimals. The files in the last column hold the full values.

`s5-practical-reproduction` is this repository's [status code](https://github.com/creative-graphic-design/design-generators/blob/main/docs/training-reproduction.md#dataset-coverage) for scores within an agreed limit. No limit was recorded before these runs, so the status here means only that the comparison of fully trained models is complete. `recipe-unstable (documented)` means that the original training itself gives unstable results between seeds.

| Dataset                 | System   | Status                         | Seed scope                                     | Primary metrics               | Artifact summary                                          |
| ----------------------- | -------- | ------------------------------ | ---------------------------------------------- | ----------------------------- | --------------------------------------------------------- |
| PKU PosterLayout CGB-DM | original | `recipe-unstable (documented)` | training-seed n=4; evaluation-seed n=3 per run | 3 of 4 runs place no underlay | `.cache/cgb-dm/full-run/s5-evaluation-pku-seed-variance/` |
| PKU PosterLayout CGB-DM | package  | `recipe-unstable (documented)` | training-seed n=5; evaluation-seed n=3 per run | 4 of 5 runs place no underlay | `.cache/cgb-dm/full-run/s5-evaluation-pku-seed-variance/` |
| CGL CGB-DM              | original | `s5-practical-reproduction`    | one training run; evaluation-seed n=3          | see the CGL table             | `.cache/cgb-dm/full-run/s5-eval-cgl-comparison.json`      |
| CGL CGB-DM              | package  | `s5-practical-reproduction`    | one training run; evaluation-seed n=3          | see the CGL table             | `.cache/cgb-dm/full-run/s5-eval-cgl-comparison.json`      |

### Scores

The metrics come from the original code and are computed on the raw output of the model:

- `val`: share of valid boxes. Higher is better.
- `ove`: overlap between elements. Lower is better.
- `undl` and `unds`: how well underlays cover the elements they support, loosely and strictly. Higher is better.
- `occ`: how much of the salient image area is covered. Lower is better.
- `rea`: how uneven the image is behind text. Lower is better.

The last column of each table is the score that the original training script wrote to its own log after epoch 500.

CGL, 6,055 validation images per evaluation seed:

| Metric |            Original |             Package | Original training log |
| ------ | ------------------: | ------------------: | --------------------: |
| `val`  | 0.999097 ± 0.000109 | 0.999213 ± 0.000044 |              0.998943 |
| `ove`  | 0.001795 ± 0.000044 | 0.001790 ± 0.000203 |              0.002324 |
| `undl` | 0.997452 ± 0.000849 | 0.996399 ± 0.001292 |              0.996198 |
| `unds` | 0.983453 ± 0.001646 | 0.987553 ± 0.002680 |              0.982091 |
| `occ`  | 0.115873 ± 0.000318 | 0.116357 ± 0.000279 |              0.115683 |
| `rea`  | 0.005768 ± 0.000118 | 0.005971 ± 0.000115 |              0.005327 |

The ranges of one standard deviation around the means overlap for every metric. The spread comes from sampling only. It does not show how much the scores change between training runs.

PKU PosterLayout, 1,000 validation images per evaluation seed, for training seed 42. This is the only seed that gave a model with underlays in both versions:

| Metric |            Original |             Package | Original training log |
| ------ | ------------------: | ------------------: | --------------------: |
| `val`  | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 |              1.000000 |
| `ove`  | 0.002286 ± 0.000156 | 0.003293 ± 0.000801 |              0.002727 |
| `undl` | 0.996406 ± 0.001368 | 0.999345 ± 0.000284 |              0.996477 |
| `unds` | 0.972385 ± 0.000736 | 0.991428 ± 0.001467 |              0.978788 |
| `occ`  | 0.127496 ± 0.000878 | 0.116661 ± 0.000648 |              0.127215 |
| `rea`  | 0.015695 ± 0.000349 | 0.014180 ± 0.000295 |              0.015321 |

Five of the six package scores are outside the original's range (mean ± one standard deviation). `ove` is worse; `undl`, `unds`, `occ` and `rea` are better. For `unds` and `occ`, the two models differ by more than ten times the spread over evaluation seeds.

The two versions are therefore not equivalent on this dataset. With one usable model per version, the scores do not show which one is better.

### Missing Underlays on PKU PosterLayout

Each row is one training run, sampled 3,000 times (1,000 images with three evaluation seeds). Runs without underlays also place fewer elements. `unds` has no value for them because there is no underlay to score.

| Version  | Training seed | Elements per poster | Underlays per poster | Posters with an underlay | `unds` |
| -------- | ------------: | ------------------: | -------------------: | -----------------------: | -----: |
| Original |            42 |                3.74 |                 0.68 |                    1,756 |  0.972 |
| Original |            43 |                0.86 |                    0 |                        0 |   none |
| Original |            44 |                0.90 |                    0 |                        0 |   none |
| Original |            45 |                0.87 |                    0 |                        0 |   none |
| Package  |            42 |                3.36 |                 0.62 |                    1,644 |  0.991 |
| Package  |            43 |                0.82 |                    0 |                        0 |   none |
| Package  |            44 |                0.85 |                    0 |                        0 |   none |
| Package  |            45 |                0.94 |                    0 |                        0 |   none |
| Package  |            46 |                0.88 |                    0 |                        0 |   none |

The problem is therefore not specific to this package. Nine runs are too few to say how often it happens, or whether 3 of 4 differs from 4 of 5.

The training loss does not reveal it: runs with and without underlays have similar loss curves. Four of the failed runs were also sampled at epochs 25 to 30. Underlays were already rare then: 1 to 42 in 1,000 posters. The original run with seed 42 generated 493, 674 and 647 underlays in 1,000 posters at epochs 400, 450 and 500. The epoch at which underlays disappear is unknown, because the failed runs kept no checkpoints from the later epochs.

## Scheduler and Recipe Notes

The configs follow the authors' settings:

| Setting           | PKU PosterLayout                          | CGL            |
| ----------------- | ----------------------------------------- | -------------- |
| Epochs            | 500                                       | 500            |
| Batch size        | 32                                        | 128            |
| Learning rate     | 1e-4                                      | 2e-4           |
| Optimizer         | Adam, betas (0.9, 0.999), no weight decay | the same       |
| Schedule          | `CosineAnnealingLR(T_max=500)`            | the same       |
| Gradient clipping | 1.0                                       | 1.0            |
| Parameters        | 47.9 million                              | about the same |

In the training data, class 0 means an empty slot and the element types start at 1. The pipeline marks empty slots in `mask`. For PKU PosterLayout, its labels start at 0 and match `id2label`. For CGL, they still start at 1 (1 text, 2 logo, 3 underlay, 4 embellishment) and do not match `id2label`; see the [README](https://github.com/creative-graphic-design/design-generators/blob/main/models/cgb-dm/README.md#bias-risks-and-limitations).

## Seed Policy

- **PKU PosterLayout:** training seeds 42 to 45 for the original code and 42 to 46 for this package.
- **CGL:** one training run per version.
- **Evaluation:** seeds 1, 2 and 3 for every trained model.

## Validation Stages

The comparison with the original code had six stages, named S0 to S5. S0 to S2 use PKU PosterLayout only, and S3 and S4 do not compare results with the original code. In S2, and for the loss in S1, both sides use a copy of the original network, so these stages test only this package's training code.

| Stage | What it checks                                                        | Result                                                                                        |
| ----- | --------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| S0    | The first three training examples                                     | equal                                                                                         |
| S1    | One forward pass and the loss of one training example                 | forward pass equal; loss values within `atol=1e-7, rtol=1e-5`                                 |
| S2    | One optimizer step                                                    | gradients within `atol=1e-9, rtol=1e-5`; weights and Adam state within `atol=5e-7, rtol=2e-3` |
| S3    | A full training run of this package starts with the expected settings | recorded; no comparison with the original                                                     |
| S4    | The list of PKU training images can be written again                  | recorded; the order of whole epochs was not compared                                          |
| S5    | Fully trained models                                                  | CGL ranges overlap; PKU PosterLayout is unstable in both versions                             |

## Stage Evidence

This table lists the recorded command and output file for each stage. It still marks S5 as in progress. The completed training runs are in the results above. The files are not in the repository.

<!-- training-stage-evidence:generated:start -->
| Stage | Status      | Command                                                                                                                                                                                                                                                                                                                                                                                                                                                             | Checkpoint Smoke Command | Full-run Config | Artifact                                                                          | Result                                                                                                                                                                                                                                             | Checkpoint Path | Checkpoint SHA-256 |
| ----- | ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------ | --------------- | --------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------- | ------------------ |
| S0    | complete    | `PARITY_REQUIRE=1 CUDA_VISIBLE_DEVICES=<gpu-index> uv run --package cgb-dm --extra vendor --with pytz pytest models/cgb-dm/tests/vendor_parity/test_cgb_dm_training_parity.py -m vendor_parity -k s0 -rs`                                                                                                                                                                                                                                                           | not required             | not required    | `.cache/cgb-dm/reference/pku_posterlayout_train_manifest.json`                    | PKU source-order manifest replay matches the original loader rows.                                                                                                                                                                                 | not required    | not required       |
| S1    | complete    | `PARITY_REQUIRE=1 CUDA_VISIBLE_DEVICES=<gpu-index> uv run --package cgb-dm --extra vendor --with pytz pytest models/cgb-dm/tests/vendor_parity/test_cgb_dm_training_parity.py -m vendor_parity -k s1 -rs`                                                                                                                                                                                                                                                           | not required             | not required    | `.cache/cgb-dm/reference/metadata.json`                                           | Fixed-batch forward and training trace checks pass locally.                                                                                                                                                                                        | not required    | not required       |
| S2    | complete    | `PARITY_REQUIRE=1 CUDA_VISIBLE_DEVICES=<gpu-index> uv run --package cgb-dm --extra vendor --with pytz pytest models/cgb-dm/tests/vendor_parity/test_cgb_dm_training_parity.py -m vendor_parity -k s2 -rs`                                                                                                                                                                                                                                                           | not required             | not required    | `.cache/cgb-dm/reference/metadata.json`                                           | One optimizer step matches gradients, Adam state, and post-step parameters within documented tolerances.                                                                                                                                           | not required    | not required       |
| S3    | complete    | `CUDA_VISIBLE_DEVICES=<gpu-index> uv run --package cgb-dm --extra training --with tensorboard --with jsonargparse[signatures]>=4.27.7 python -m traingen.lightning.cli fit --config models/cgb-dm/configs/training/cgb_dm_pku_posterlayout.yaml --seed_everything 1 --trainer.accelerator gpu --trainer.devices 1 --trainer.default_root_dir .cache/cgb-dm/full-run/ours-pku/pku_full_ours_20260724_013039`                                                         | not required             | not required    | `.cache/cgb-dm/full-run/ours-pku/pku_full_ours_20260724_013039/run_metadata.json` | Full LightningCLI launch metadata records the package training command, GPU, config, and startup verification; the recorded full run additionally carried explicit --model.init_args.optimizer.* overrides for the Adam settings summarized above. | not required    | not required       |
| S4    | complete    | `CUDA_VISIBLE_DEVICES=<gpu-index> uv run --package cgb-dm models/cgb-dm/scripts/generate_reference_outputs.py --dataset pku_posterlayout --data-root .cache/cgb-dm/datasets/pku/split --manifest-output .cache/cgb-dm/reference/pku_posterlayout_train_manifest.json`                                                                                                                                                                                               | not required             | not required    | `.cache/cgb-dm/reference/pku_posterlayout_train_manifest.json`                    | Regenerated PKU source-order metadata is available for deterministic loader/order replay.                                                                                                                                                          | not required    | not required       |
| S5    | in-progress | `CUDA_VISIBLE_DEVICES=<gpu-index> uv run --package cgb-dm --extra vendor --with pytz models/cgb-dm/scripts/evaluate_full_run.py --backend ours --repo-root "$PWD" --data-root .cache/cgb-dm/datasets/pku/split --checkpoint .cache/cgb-dm/full-run/ours-pku-fixed/pku_full_ours_archfixed_20260724_122952/lightning_logs/version_0/checkpoints/epoch=499-step=121000.ckpt --output-dir .cache/cgb-dm/full-run/s5-eval-ours-pku-val-archfixed --gpu 0 --seeds 1 2 3` | not required             | not required    | `.cache/cgb-dm/full-run/s5-eval-ours-pku-val-archfixed/summary.json`              | PKU S5 verdict is no-underlay collapse that is not package-exclusive; CGL S5 practical parity is recorded separately in `.cache/cgb-dm/full-run/s5-eval-cgl-comparison.json`.                                                                      | not required    | not required       |
<!-- training-stage-evidence:generated:end -->

## Rerun the Comparison

Run the checks against the original code. With `PARITY_REQUIRE=1`, missing data is an error instead of a skipped test.

```bash
PARITY_REQUIRE=1 \
CGB_DM_DATA_ROOT=.cache/cgb-dm/datasets/pku/split \
CGB_DM_VENDOR_ORDER_MANIFEST=.cache/cgb-dm/reference/pku_posterlayout_train_manifest.json \
CUDA_VISIBLE_DEVICES=<gpu-index> \
uv run --package cgb-dm --extra vendor --extra training --with pytz --with pytest \
  pytest models/cgb-dm/tests/vendor_parity -m vendor_parity
```

Score a trained checkpoint with the original metrics. This example scores a package model trained on PKU PosterLayout:

```bash
CUDA_VISIBLE_DEVICES=<gpu-index> uv run --package cgb-dm --extra vendor --with pytz \
  models/cgb-dm/scripts/evaluate_full_run.py \
  --dataset pku_posterlayout \
  --backend ours \
  --repo-root "$PWD" \
  --data-root .cache/cgb-dm/datasets/pku/split \
  --checkpoint .cache/cgb-dm/full-run/ours-pku-fixed/pku_full_ours_archfixed_20260724_122952/lightning_logs/version_0/checkpoints/epoch=499-step=121000.ckpt \
  --output-dir .cache/cgb-dm/full-run/s5-eval-ours-pku-val-archfixed \
  --gpu 0 \
  --seeds 1 2 3
```

For the other models, change these options:

| Model                      | `--dataset`        | `--backend` | `--checkpoint`, under `.cache/cgb-dm/full-run/`                                                                     | `--output-dir`, under `.cache/cgb-dm/full-run/` |
| -------------------------- | ------------------ | ----------- | ------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| Original, PKU PosterLayout | `pku_posterlayout` | `reference` | `vendor-pku/checkpoints/pku_full_vendor_20260723_224914/Epoch500_cgbdm_weights.pth`                                 | `s5-eval-vendor-pku-val-fast`                   |
| Package, CGL               | `cgl`              | `ours`      | `ours-cgl/cgl_full_ours_archfixed_20260725_012723/lightning_logs/version_0/checkpoints/epoch=499-step=189500.ckpt`  | `s5-eval-ours-cgl-val`                          |
| Original, CGL              | `cgl`              | `reference` | `vendor-cgl/cgl_full_vendor_20260725_012722/checkpoints/cgl_full_vendor_20260725_012722/Epoch500_cgbdm_weights.pth` | `s5-eval-vendor-cgl-val`                        |

For CGL, also set `--data-root .cache/cgb-dm/datasets/cgl/split`.

## Regeneration Metadata

The results above come from these files. The PKU seed table was computed from the saved samples of each run; `evaluate_full_run.py` does not write it.

```text
.cache/cgb-dm/reference/pku_posterlayout_train_manifest.json
.cache/cgb-dm/reference/metadata.json
.cache/cgb-dm/full-run/ours-pku/pku_full_ours_20260724_013039/run_metadata.json
.cache/cgb-dm/full-run/s5-eval-ours-pku-val-archfixed/summary.json
.cache/cgb-dm/full-run/s5-eval-vendor-pku-val-fast/summary.json
.cache/cgb-dm/full-run/s5-evaluation-pku-seed-variance/pku-seed-variance-matrix.json
.cache/cgb-dm/full-run/s5-evaluation-pku-seed-variance/pku-seed-variance-matrix.md
.cache/cgb-dm/full-run/s5-evaluation-pku-seed-variance/vendor-seed{43,44,45}/summary.json
.cache/cgb-dm/full-run/s5-evaluation-pku-seed-variance/seed{43,44,45,46}-package-replicate/summary.json
.cache/cgb-dm/full-run/s5-eval-ours-cgl-val/
.cache/cgb-dm/full-run/s5-eval-vendor-cgl-val/
.cache/cgb-dm/full-run/s5-eval-cgl-comparison.json
```
