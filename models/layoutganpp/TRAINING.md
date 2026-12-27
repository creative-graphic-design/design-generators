---
icon: lucide/dumbbell
tags:
  - Training
  - Reproducibility
  - LayoutGAN++
---

# LayoutGAN++ Training

Training LayoutGAN++ with this package gives exactly the same model as training it with the original code, when both run in the same environment. We checked this on Magazine, RICO13 and PubLayNet, with three seeds each, using Torch 2.8.0.

For all nine pairs of runs:

- the selected generator and discriminator weights and both Adam optimizer states are bit-for-bit identical;
- the predicted test layouts are bit-for-bit identical;
- the four test scores agree at the two decimals the evaluator prints.

What this does not show:

- **Other seeds** were not tested.
- **The package environment** has a newer Torch, and no full training run was made with it. Models trained there can differ from the recorded ones, and so can their scores.
- **Losses of the full runs** were not compared. The two programs write their losses at different steps, so the logs have no step in common. We compared losses in separate runs of 1,500 updates instead, and all 540 logged values are identical. [Issue 504](https://github.com/creative-graphic-design/design-generators/issues/504) tracks matching the logging steps.

To train a model, read [Install](#install), [Data](#data) and [Train with this package](#train-with-this-package). These sections use the first install command below. The other sections describe the comparison and the scoring, which need a second environment.

## Install

Run all commands from the repository root. To train with this package:

```bash
UV_FROZEN=1 uv sync --package layoutganpp --extra training
```

To compare with the original code or to compute the test scores, you also need the original code and a second environment. Get the code with:

```bash
git submodule update --init vendor/const-layout
```

The recorded runs used Python 3.11.16, Torch 2.8.0 and Torchvision 0.23.0 with CUDA 12.8. The repository's lock file does not pin that Torch build, so the commands below create the second environment for it.

```bash
LAYOUTGANPP_AUDIT_VENV=<your audit venv>
mkdir -p .cache/layoutganpp/runtime
UV_FROZEN=1 uv venv "$LAYOUTGANPP_AUDIT_VENV" --python 3.11
UV_FROZEN=1 uv export --frozen --package layoutganpp --extra training --extra vendor --format requirements-txt --output-file .cache/layoutganpp/runtime/locked-requirements.txt
UV_FROZEN=1 uv pip sync --python "$LAYOUTGANPP_AUDIT_VENV/bin/python" .cache/layoutganpp/runtime/locked-requirements.txt
UV_FROZEN=1 uv pip install --python "$LAYOUTGANPP_AUDIT_VENV/bin/python" --no-deps torch==2.8.0+cu128 torchvision==0.23.0+cu128 --index-url https://download.pytorch.org/whl/cu128
UV_FROZEN=1 uv pip install --python "$LAYOUTGANPP_AUDIT_VENV/bin/python" --no-deps -e lib/laygen -e lib/traingen -e lib/traingen-parity -e models/layoutganpp
UV_FROZEN=1 uv pip freeze --python "$LAYOUTGANPP_AUDIT_VENV/bin/python" > .cache/layoutganpp/runtime/pip-freeze.txt
```

## Data

| Dataset   | Source and revision                                                                                                                                           | Location                            |   Train | Validation |  Test |
| --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------- | ------: | ---------: | ----: |
| Magazine  | [`creative-graphic-design/magazine`](https://huggingface.co/datasets/creative-graphic-design/magazine), revision `9b4981b46a4493b299a5412083b959ae4119e928`   | `.cache/layoutganpp/data/magazine`  |   3,331 |        196 |   392 |
| RICO13    | [`creative-graphic-design/Rico`](https://huggingface.co/datasets/creative-graphic-design/Rico), revision `c91e7d3c3d750ea3caae17573bd1250507966d6b`           | `.cache/layoutganpp/data/rico13`    |  32,585 |      1,917 | 3,834 |
| PubLayNet | [`creative-graphic-design/PubLayNet`](https://huggingface.co/datasets/creative-graphic-design/PubLayNet), revision `4bfc1ae32abdad8953c0b81e5cdf236f1745de50` | `.cache/layoutganpp/data/publaynet` | 160,549 |      8,450 | 4,226 |

Both systems trained on the same files. The Magazine and PubLayNet counts match the [original data guide](https://github.com/ktrk115/const_layout/blob/5287480505939345543fff0b9f2e5d541e6f84e2/data/README.md#statistics). The RICO13 counts do not: the guide lists 17,515, 1,030 and 2,061 layouts.

### Magazine

These commands download the dataset and prepare the training files:

```bash
UV_FROZEN=1 uv run --package layoutganpp --extra training hf download creative-graphic-design/magazine --repo-type dataset --revision 9b4981b46a4493b299a5412083b959ae4119e928 --include '*.parquet' --local-dir .cache/layoutganpp/source/magazine-parquet
UV_FROZEN=1 uv run --package layoutganpp --extra training python -c 'from datasets import load_dataset; d=load_dataset("parquet", data_files=".cache/layoutganpp/source/magazine-parquet/data/*.parquet", split="train"); d.save_to_disk(".cache/layoutganpp/source/magazine-arrow", num_shards=4)'
UV_FROZEN=1 uv run --package layoutganpp --extra training models/layoutganpp/scripts/prepare_training_data.py --dataset magazine --source-arrow-dir .cache/layoutganpp/source/magazine-arrow --output-dir .cache/layoutganpp/data/magazine --source-id creative-graphic-design/magazine --source-revision 9b4981b46a4493b299a5412083b959ae4119e928 --acquisition-command "hf download creative-graphic-design/magazine, revision 9b4981b46a4493b299a5412083b959ae4119e928, *.parquet"
```

### RICO13 and PubLayNet

The repository has no command that prepares these two datasets. We converted the recorded files from the Hugging Face datasets in the table above, with scripts that are not in the repository. The trainer expects these files:

```text
.cache/layoutganpp/data/rico13/semantic_annotations/*.json
.cache/layoutganpp/data/publaynet/publaynet/train.json
.cache/layoutganpp/data/publaynet/publaynet/val.json
```

The [original data guide](https://github.com/ktrk115/const_layout/blob/5287480505939345543fff0b9f2e5d541e6f84e2/data/README.md) says where to download files in this layout. The PubLayNet test layouts come from `val.json`.

- **PubLayNet:** the split sizes in the guide match the recorded ones.
- **RICO13:** the download does not give the recorded split. The guide lists 2,061 test layouts for it, not 3,834. You can train on it, but do not expect the RICO13 scores in this document. The [scoring script](#score-the-package-runs) also stops, because it requires 3,834 test layouts.

## Configs

The configs are in [`models/layoutganpp/configs/training`](https://github.com/creative-graphic-design/design-generators/tree/main/models/layoutganpp/configs/training):

| Config                       | Purpose                                                    |
| ---------------------------- | ---------------------------------------------------------- |
| `layoutganpp_magazine.yaml`  | full training on Magazine                                  |
| `layoutganpp_rico13.yaml`    | full training on RICO13                                    |
| `layoutganpp_publaynet.yaml` | full training on PubLayNet                                 |
| `smoke.yaml`                 | a one-epoch installation test on the CPU with made-up data |

The three full configs use the original settings: batch size 64, noise size 4, and learning rate 1e-5. Each network has 8 Transformer layers, width 256 and 4 attention heads.

## Scheduler and Recipe Notes

- **Length:** a fixed number of epochs, worked out before training: 200,000 times the batch size of 64, divided by the number of training layouts, rounded up. This gives 3,843 epochs for Magazine, 393 for RICO13 and 80 for PubLayNet. The last batch of an epoch is smaller, so the runs make slightly more than 200,000 updates: 203,679, 200,430 and 200,720.
- **Validation:** the full validation split is scored after the first epoch, then at the first epoch end at least 10,000 updates after the previous one, and after the last epoch.
- **Losses:** this repository's rule for full training also asks for equal losses at every logged step of the full runs. That comparison was not possible, as explained at the top. The 540 equal losses from separate runs of 1,500 updates, and the equal weights and optimizer states of all nine full runs, [replace it](https://github.com/creative-graphic-design/design-generators/issues/424#issuecomment-6633854669).
- **Checkpoint:** only the checkpoint with the highest validation Maximum IoU is kept.
- **Update order:** the generator is updated before the discriminator in every step.
- **Not used:** learning-rate schedule, weight averaging (EMA), mixed precision and gradient clipping.

## Seed Policy

| Use                                        | Seed                                                                          |
| ------------------------------------------ | ----------------------------------------------------------------------------- |
| Full training runs                         | 42004, 42005 and 42006                                                        |
| Order of training batches in the full runs | 42003                                                                         |
| Test-set generation                        | 42005                                                                         |
| Default in the shipped configs             | 42975                                                                         |
| [Step-by-step checks](#stage-evidence)     | 42975 for weights, 42003 for batches, 42001, 42002, 42004 and 42005 for noise |

To repeat a recorded run, override the config's default seed as shown in [Training Commands](#training-commands).

## Stage Evidence

Before comparing full training runs, we compared the two training programs step by step. All of these checks pass:

- **S0:** the settings and starting weights.
- **S1:** one fixed batch, before any weight update.
- **S2:** one update of both networks.
- **S3:** 300 updates in a row. The losses, gradient norms, largest weight changes and optimizer-state norms are identical at every update.
- **S4:** the data-loader order, and the released checkpoints scored on the full test set.
- **S5:** the full training runs.

S0 to S3 use Magazine only, so those rows are the same in all three tables. S4 and S5 were run on each dataset. In S3, the original `train.py` ran with its own model, losses and optimizer steps. The check replaced the parts around them, such as the dataset loader, the evaluator, logging and checkpoint saving, to feed real Magazine batches and record values. The original data loader ran without worker processes. That does not change its batches: the first 20 were identical with four workers and with none.

**Magazine**

<!-- training-stage-evidence:generated:start -->
| Stage | Status   | Command                                                                                                                                                                          | Checkpoint Smoke Command                                                                                                                                                                                                                                                                   | Full-run Config                                                 | Artifact                                                                                                                                                                                                | Result                                                                                                                                                                                                                                                                                                                                                                                     | Checkpoint Path                                                                                      | Checkpoint SHA-256                                                 |
| ----- | -------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| S0    | complete | `CUDA_VISIBLE_DEVICES=<gpu-index> "$LAYOUTGANPP_AUDIT_VENV/bin/python" models/layoutganpp/scripts/training_stage_evidence.py s0-static`                                          | not required                                                                                                                                                                                                                                                                               | not required                                                    | `.cache/layoutganpp/stage-evidence/s0-static/summary.json`                                                                                                                                              | PASS; initial generator and discriminator tensors, key maps, parameter counts, optimizer defaults, and Magazine static values match.                                                                                                                                                                                                                                                       | not required                                                                                         | not required                                                       |
| S1    | complete | `CUDA_VISIBLE_DEVICES=<gpu-index> "$LAYOUTGANPP_AUDIT_VENV/bin/python" models/layoutganpp/scripts/training_stage_evidence.py s1-fixed-batch`                                     | not required                                                                                                                                                                                                                                                                               | not required                                                    | `.cache/layoutganpp/stage-evidence/s1-fixed-batch/summary.json`                                                                                                                                         | PASS; package and vendor draws, prepared inputs, outputs, loss components, and total loss match.                                                                                                                                                                                                                                                                                           | not required                                                                                         | not required                                                       |
| S2    | complete | `CUDA_VISIBLE_DEVICES=<gpu-index> "$LAYOUTGANPP_AUDIT_VENV/bin/python" models/layoutganpp/scripts/training_stage_evidence.py s2-one-step`                                        | not required                                                                                                                                                                                                                                                                               | not required                                                    | `.cache/layoutganpp/stage-evidence/s2-one-step/summary.json`                                                                                                                                            | PASS; gradients, Adam state, update order, and post-step parameters match.                                                                                                                                                                                                                                                                                                                 | not required                                                                                         | not required                                                       |
| S3    | complete | `CUDA_VISIBLE_DEVICES=<gpu-index> "$LAYOUTGANPP_AUDIT_VENV/bin/python" models/layoutganpp/scripts/training_stage_evidence.py s3-lockstep --steps 300`                            | `PATH="$LAYOUTGANPP_AUDIT_VENV/bin:$PATH" CUDA_VISIBLE_DEVICES='<gpu-index>' traingen fit --config models/layoutganpp/configs/training/layoutganpp_magazine.yaml --trainer.max_epochs=1 --trainer.limit_train_batches=2 --trainer.limit_val_batches=2 --trainer.check_val_every_n_epoch=1` | not required                                                    | `.cache/layoutganpp/stage-evidence/s3-lockstep/summary.json`                                                                                                                                            | PASS; natural S3 remains bitwise. The full-config two-batch smoke saved the top-k checkpoint listed here; see the [smoke rule](https://github.com/creative-graphic-design/design-generators/blob/main/docs/training-reproduction.md#checkpoint-smoke-before-full-runs).                                                                                                                    | `.cache/layoutganpp/training-runs/magazine/checkpoints/epoch=000000-step=00000002-iou=0.093779.ckpt` | `702fb4d04958c3626412598dcf749e1afbb4bb280dd5e42fb74ab5463b4719e3` |
| S4    | complete | `CUDA_VISIBLE_DEVICES=<gpu-index> "$LAYOUTGANPP_AUDIT_VENV/bin/python" models/layoutganpp/scripts/training_stage_evidence.py s4-loader-eval --dataset magazine`                  | not required                                                                                                                                                                                                                                                                               | not required                                                    | `.cache/layoutganpp/stage-evidence/s4-loader-eval/magazine/summary.json`; `.cache/layoutganpp/stage-evidence/s4-loader-eval/magazine/evaluation-path.json`                                              | PASS; seeded train, validation, and TEST streams plus predictions and metrics match. Summary SHA-256 7b7c028a52353c4716794a00179936e546e3bbf6da5c4a2d1494d9f99c8f7a47; evaluation-path SHA-256 89e721cc3203afd4b711d7996076267a3aff2f635924d1116a31d6b7573b16ba.                                                                                                                           | not required                                                                                         | not required                                                       |
| S5    | complete | `"$LAYOUTGANPP_AUDIT_VENV/bin/python" -m traingen.lightning.cli fit --config .cache/layoutganpp/package-rerun-295e2c6-20261026/magazine/package-seed-42004/training-config.yaml` | not required                                                                                                                                                                                                                                                                               | `models/layoutganpp/configs/training/layoutganpp_magazine.yaml` | `.cache/layoutganpp/package-rerun-295e2c6-20261026/magazine/package-seed-42004/manifest.json`; evaluation-path-parity: `.cache/layoutganpp/stage-evidence/s4-loader-eval/magazine/evaluation-path.json` | PASS for training seeds 42004, 42005, and 42006; selected generator, discriminator, and Adam states plus regenerated predictions match bitwise, and all four metrics match at reported precision. Full-run loss evidence uses the approved substitution in the [loss-evidence amendment](https://github.com/creative-graphic-design/design-generators/issues/424#issuecomment-6633854669). | not required                                                                                         | not required                                                       |
<!-- training-stage-evidence:generated:end -->

**RICO13**

<!-- training-stage-evidence:generated:start -->
| Stage | Status   | Command                                                                                                                                                                        | Checkpoint Smoke Command                                                                                                                                                                                                                                                                 | Full-run Config                                               | Artifact                                                                                                                                                                                            | Result                                                                                                                                                                                                                                                                                                                                                                                     | Checkpoint Path                                                                                    | Checkpoint SHA-256                                                 |
| ----- | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| S0    | complete | `CUDA_VISIBLE_DEVICES=<gpu-index> "$LAYOUTGANPP_AUDIT_VENV/bin/python" models/layoutganpp/scripts/training_stage_evidence.py s0-static`                                        | not required                                                                                                                                                                                                                                                                             | not required                                                  | `.cache/layoutganpp/stage-evidence/s0-static/summary.json`                                                                                                                                          | PASS; initial generator and discriminator tensors, key maps, parameter counts, optimizer defaults, and Magazine static values match.                                                                                                                                                                                                                                                       | not required                                                                                       | not required                                                       |
| S1    | complete | `CUDA_VISIBLE_DEVICES=<gpu-index> "$LAYOUTGANPP_AUDIT_VENV/bin/python" models/layoutganpp/scripts/training_stage_evidence.py s1-fixed-batch`                                   | not required                                                                                                                                                                                                                                                                             | not required                                                  | `.cache/layoutganpp/stage-evidence/s1-fixed-batch/summary.json`                                                                                                                                     | PASS; package and vendor draws, prepared inputs, outputs, loss components, and total loss match.                                                                                                                                                                                                                                                                                           | not required                                                                                       | not required                                                       |
| S2    | complete | `CUDA_VISIBLE_DEVICES=<gpu-index> "$LAYOUTGANPP_AUDIT_VENV/bin/python" models/layoutganpp/scripts/training_stage_evidence.py s2-one-step`                                      | not required                                                                                                                                                                                                                                                                             | not required                                                  | `.cache/layoutganpp/stage-evidence/s2-one-step/summary.json`                                                                                                                                        | PASS; gradients, Adam state, update order, and post-step parameters match.                                                                                                                                                                                                                                                                                                                 | not required                                                                                       | not required                                                       |
| S3    | complete | `CUDA_VISIBLE_DEVICES=<gpu-index> "$LAYOUTGANPP_AUDIT_VENV/bin/python" models/layoutganpp/scripts/training_stage_evidence.py s3-lockstep --steps 300`                          | `PATH="$LAYOUTGANPP_AUDIT_VENV/bin:$PATH" CUDA_VISIBLE_DEVICES='<gpu-index>' traingen fit --config models/layoutganpp/configs/training/layoutganpp_rico13.yaml --trainer.max_epochs=1 --trainer.limit_train_batches=2 --trainer.limit_val_batches=2 --trainer.check_val_every_n_epoch=1` | not required                                                  | `.cache/layoutganpp/stage-evidence/s3-lockstep/summary.json`                                                                                                                                        | PASS; natural S3 remains bitwise. The full-config two-batch smoke saved the top-k checkpoint listed here; see the [smoke rule](https://github.com/creative-graphic-design/design-generators/blob/main/docs/training-reproduction.md#checkpoint-smoke-before-full-runs).                                                                                                                    | `.cache/layoutganpp/training-runs/rico13/checkpoints/epoch=000000-step=00000002-iou=0.052503.ckpt` | `c45d61d29e43172e85db14d8a7e2ae6e924ebcd0051e088cd1c42932f8c00470` |
| S4    | complete | `CUDA_VISIBLE_DEVICES=<gpu-index> "$LAYOUTGANPP_AUDIT_VENV/bin/python" models/layoutganpp/scripts/training_stage_evidence.py s4-loader-eval --dataset rico13`                  | not required                                                                                                                                                                                                                                                                             | not required                                                  | `.cache/layoutganpp/stage-evidence/s4-loader-eval/rico13/summary.json`; `.cache/layoutganpp/stage-evidence/s4-loader-eval/rico13/evaluation-path.json`                                              | PASS; seeded train, validation, and TEST streams plus predictions and metrics match. Summary SHA-256 bd93c4c738289dfd10003a41c3c19b55e8dbacfe883b03f83301bab5eb0403cc; evaluation-path SHA-256 886ff2d3567238c4210681d21671bb8b046487ad0d63d07f8f54f6ba106f2011.                                                                                                                           | not required                                                                                       | not required                                                       |
| S5    | complete | `"$LAYOUTGANPP_AUDIT_VENV/bin/python" -m traingen.lightning.cli fit --config .cache/layoutganpp/package-rerun-295e2c6-20261026/rico13/package-seed-42004/training-config.yaml` | not required                                                                                                                                                                                                                                                                             | `models/layoutganpp/configs/training/layoutganpp_rico13.yaml` | `.cache/layoutganpp/package-rerun-295e2c6-20261026/rico13/package-seed-42004/manifest.json`; evaluation-path-parity: `.cache/layoutganpp/stage-evidence/s4-loader-eval/rico13/evaluation-path.json` | PASS for training seeds 42004, 42005, and 42006; selected generator, discriminator, and Adam states plus regenerated predictions match bitwise, and all four metrics match at reported precision. Full-run loss evidence uses the approved substitution in the [loss-evidence amendment](https://github.com/creative-graphic-design/design-generators/issues/424#issuecomment-6633854669). | not required                                                                                       | not required                                                       |
<!-- training-stage-evidence:generated:end -->

**PubLayNet**

<!-- training-stage-evidence:generated:start -->
| Stage | Status   | Command                                                                                                                                                                           | Checkpoint Smoke Command                                                                                                                                                                                                                                                                    | Full-run Config                                                  | Artifact                                                                                                                                                                                                  | Result                                                                                                                                                                                                                                                                                                                                                                                     | Checkpoint Path                                                                                       | Checkpoint SHA-256                                                 |
| ----- | -------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| S0    | complete | `CUDA_VISIBLE_DEVICES=<gpu-index> "$LAYOUTGANPP_AUDIT_VENV/bin/python" models/layoutganpp/scripts/training_stage_evidence.py s0-static`                                           | not required                                                                                                                                                                                                                                                                                | not required                                                     | `.cache/layoutganpp/stage-evidence/s0-static/summary.json`                                                                                                                                                | PASS; initial generator and discriminator tensors, key maps, parameter counts, optimizer defaults, and Magazine static values match.                                                                                                                                                                                                                                                       | not required                                                                                          | not required                                                       |
| S1    | complete | `CUDA_VISIBLE_DEVICES=<gpu-index> "$LAYOUTGANPP_AUDIT_VENV/bin/python" models/layoutganpp/scripts/training_stage_evidence.py s1-fixed-batch`                                      | not required                                                                                                                                                                                                                                                                                | not required                                                     | `.cache/layoutganpp/stage-evidence/s1-fixed-batch/summary.json`                                                                                                                                           | PASS; package and vendor draws, prepared inputs, outputs, loss components, and total loss match.                                                                                                                                                                                                                                                                                           | not required                                                                                          | not required                                                       |
| S2    | complete | `CUDA_VISIBLE_DEVICES=<gpu-index> "$LAYOUTGANPP_AUDIT_VENV/bin/python" models/layoutganpp/scripts/training_stage_evidence.py s2-one-step`                                         | not required                                                                                                                                                                                                                                                                                | not required                                                     | `.cache/layoutganpp/stage-evidence/s2-one-step/summary.json`                                                                                                                                              | PASS; gradients, Adam state, update order, and post-step parameters match.                                                                                                                                                                                                                                                                                                                 | not required                                                                                          | not required                                                       |
| S3    | complete | `CUDA_VISIBLE_DEVICES=<gpu-index> "$LAYOUTGANPP_AUDIT_VENV/bin/python" models/layoutganpp/scripts/training_stage_evidence.py s3-lockstep --steps 300`                             | `PATH="$LAYOUTGANPP_AUDIT_VENV/bin:$PATH" CUDA_VISIBLE_DEVICES='<gpu-index>' traingen fit --config models/layoutganpp/configs/training/layoutganpp_publaynet.yaml --trainer.max_epochs=1 --trainer.limit_train_batches=2 --trainer.limit_val_batches=2 --trainer.check_val_every_n_epoch=1` | not required                                                     | `.cache/layoutganpp/stage-evidence/s3-lockstep/summary.json`                                                                                                                                              | PASS; natural S3 remains bitwise. The full-config two-batch smoke saved the top-k checkpoint listed here; see the [smoke rule](https://github.com/creative-graphic-design/design-generators/blob/main/docs/training-reproduction.md#checkpoint-smoke-before-full-runs).                                                                                                                    | `.cache/layoutganpp/training-runs/publaynet/checkpoints/epoch=000000-step=00000002-iou=0.107793.ckpt` | `af4691a3b4d63739e6f60df8480372f35b79d40257d4e9c4c1cf77ec3cce41da` |
| S4    | complete | `CUDA_VISIBLE_DEVICES=<gpu-index> "$LAYOUTGANPP_AUDIT_VENV/bin/python" models/layoutganpp/scripts/training_stage_evidence.py s4-loader-eval --dataset publaynet`                  | not required                                                                                                                                                                                                                                                                                | not required                                                     | `.cache/layoutganpp/stage-evidence/s4-loader-eval/publaynet/summary.json`; `.cache/layoutganpp/stage-evidence/s4-loader-eval/publaynet/evaluation-path.json`                                              | PASS; seeded train, validation, and TEST streams plus predictions and metrics match. Summary SHA-256 f393f761708660562b26f91e1f00cc36cb7efb1d531bde3ea5a943c3801052cf; evaluation-path SHA-256 e8e89b3f87e93d0673f0ee75839e969e0595e7dc6322ce842d311cf3937c0650.                                                                                                                           | not required                                                                                          | not required                                                       |
| S5    | complete | `"$LAYOUTGANPP_AUDIT_VENV/bin/python" -m traingen.lightning.cli fit --config .cache/layoutganpp/package-rerun-295e2c6-20261026/publaynet/package-seed-42004/training-config.yaml` | not required                                                                                                                                                                                                                                                                                | `models/layoutganpp/configs/training/layoutganpp_publaynet.yaml` | `.cache/layoutganpp/package-rerun-295e2c6-20261026/publaynet/package-seed-42004/manifest.json`; evaluation-path-parity: `.cache/layoutganpp/stage-evidence/s4-loader-eval/publaynet/evaluation-path.json` | PASS for training seeds 42004, 42005, and 42006; selected generator, discriminator, and Adam states plus regenerated predictions match bitwise, and all four metrics match at reported precision. Full-run loss evidence uses the approved substitution in the [loss-evidence amendment](https://github.com/creative-graphic-design/design-generators/issues/424#issuecomment-6633854669). | not required                                                                                          | not required                                                       |
<!-- training-stage-evidence:generated:end -->

### Released checkpoints on the test sets

In S4, both systems generated layouts for the full test sets from the authors' released checkpoints. The predictions are bit-for-bit identical, so one row covers both systems. FID compares features of generated and real layouts; lower is better. Maximum IoU measures box overlap with real layouts; higher is better. Lower is better for Alignment and Overlap, which the evaluator multiplies by 100.

| Dataset   | Test layouts |   FID | Maximum IoU | Alignment | Overlap | Boxes outside the canvas | Layouts with such boxes |
| --------- | -----------: | ----: | ----------: | --------: | ------: | -----------------------: | ----------------------: |
| Magazine  |          392 | 13.05 |        0.26 |      0.95 |   33.56 |                      161 |                     146 |
| RICO13    |        3,834 | 10.10 |        0.60 |      0.10 |   72.49 |                   10,222 |                   3,684 |
| PubLayNet |        4,226 | 20.68 |        0.35 |      0.19 |   22.69 |                        1 |                       1 |

## Reproduction Results

The status `s5-bit-parity` means that the original and package runs match bit for bit in the selected weights, optimizer states and test predictions. The [status normally](https://github.com/creative-graphic-design/design-generators/blob/main/docs/training-reproduction.md#dataset-coverage) also requires equal losses. Here the losses of the full runs were not compared; [separate runs of 1,500 updates](#scheduler-and-recipe-notes) stand in for them.

The table shows the mean and sample standard deviation over the three training seeds (training-seed n=3). The values are the same for the original code and this package.

| Dataset   | Status          | Training seeds      | FID          | Maximum IoU | Alignment   | Overlap      |
| --------- | --------------- | ------------------- | ------------ | ----------- | ----------- | ------------ |
| Magazine  | `s5-bit-parity` | 42004, 42005, 42006 | 14.08 ± 0.83 | 0.26 ± 0.00 | 0.99 ± 0.15 | 40.90 ± 3.38 |
| RICO13    | `s5-bit-parity` | 42004, 42005, 42006 | 8.55 ± 0.46  | 0.67 ± 0.01 | 0.14 ± 0.08 | 29.01 ± 2.44 |
| PubLayNet | `s5-bit-parity` | 42004, 42005, 42006 | 22.19 ± 2.95 | 0.36 ± 0.02 | 0.21 ± 0.03 | 17.91 ± 3.45 |

Scores for each seed, again the same for both systems:

| Dataset   | Training seed | FID   | Maximum IoU | Alignment | Overlap |
| --------- | ------------: | ----- | ----------- | --------- | ------- |
| Magazine  |         42004 | 14.40 | 0.26        | 1.15      | 43.97   |
| Magazine  |         42005 | 13.14 | 0.26        | 0.98      | 37.28   |
| Magazine  |         42006 | 14.70 | 0.26        | 0.85      | 41.46   |
| RICO13    |         42004 | 8.45  | 0.68        | 0.05      | 27.63   |
| RICO13    |         42005 | 8.15  | 0.67        | 0.16      | 31.83   |
| RICO13    |         42006 | 9.05  | 0.67        | 0.21      | 27.57   |
| PubLayNet |         42004 | 20.63 | 0.37        | 0.20      | 18.60   |
| PubLayNet |         42005 | 20.35 | 0.37        | 0.19      | 14.16   |
| PubLayNet |         42006 | 25.59 | 0.34        | 0.24      | 20.96   |

### Comparison Scope

The original evaluator scored both systems on the full test split. The original code generated its layouts with its own `generate.py`; this package used `LayoutGANPPPipeline`. `predictions.pkl` is the file of generated layouts. The checkpoint rules are quoted from the run records; `val_maximum_iou` is the validation Maximum IoU.

| Dataset   | System   | Evaluator                                                               | Test split      | Checkpoint-selection rule                                                                                                                                                | Sample count |
| --------- | -------- | ----------------------------------------------------------------------- | --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------ |
| Magazine  | original | `vendor/const-layout/eval.py magazine predictions.pkl --batch_size 64`  | full test split | retain the single checkpoint with maximum validation val_maximum_iou; use the complete validation split at the shipped vendor cadence and include final-epoch validation | 392          |
| Magazine  | package  | `vendor/const-layout/eval.py magazine predictions.pkl --batch_size 64`  | full test split | single best checkpoint by val_maximum_iou (mode=max, save_top_k=1)                                                                                                       | 392          |
| RICO13    | original | `vendor/const-layout/eval.py rico predictions.pkl --batch_size 64`      | full test split | retain the single checkpoint with maximum validation val_maximum_iou; use the complete validation split at the shipped vendor cadence and include final-epoch validation | 3,834        |
| RICO13    | package  | `vendor/const-layout/eval.py rico predictions.pkl --batch_size 64`      | full test split | single best checkpoint by val_maximum_iou (mode=max, save_top_k=1)                                                                                                       | 3,834        |
| PubLayNet | original | `vendor/const-layout/eval.py publaynet predictions.pkl --batch_size 64` | full test split | retain the single checkpoint with maximum validation val_maximum_iou; use the complete validation split at the shipped vendor cadence and include final-epoch validation | 4,226        |
| PubLayNet | package  | `vendor/const-layout/eval.py publaynet predictions.pkl --batch_size 64` | full test split | single best checkpoint by val_maximum_iou (mode=max, save_top_k=1)                                                                                                       | 4,226        |

## Regeneration Metadata

| Item                                 | Revision                                                                                                                 |
| ------------------------------------ | ------------------------------------------------------------------------------------------------------------------------ |
| Original code                        | [const_layout 52874805](https://github.com/ktrk115/const_layout/commit/5287480505939345543fff0b9f2e5d541e6f84e2)         |
| Package code for S0–S4 and loss runs | [a92613c4](https://github.com/creative-graphic-design/design-generators/commit/a92613c4257bceea86ed43bd6a6f6b14ed050368) |
| Package code for the full runs       | [295e2c68](https://github.com/creative-graphic-design/design-generators/commit/295e2c68f52bd9246ed9a3df49cd7880fcff122c) |

Checkpoints, predictions and run records are too large for git. They stay in `.cache/layoutganpp/` on the machine that ran them and cannot be downloaded. The main records are:

| Record                          | Path under `.cache/layoutganpp/`                                             |
| ------------------------------- | ---------------------------------------------------------------------------- |
| Step-by-step checks             | `stage-evidence/`                                                            |
| Loss comparison (540 values)    | `s5/production-path-loss-gate-a92613c-restored-runtime-2/summary.json`       |
| Original full runs              | `full-run/<dataset>/original-seed-<seed>/manifest.json`                      |
| Package full runs               | `package-rerun-295e2c6-20261026/<dataset>/package-seed-<seed>/manifest.json` |
| Test scores of the package runs | `package-rerun-295e2c6-20261026/evaluation/evaluation-summary.json`          |
| Installed package versions      | `runtime/pip-freeze.txt`                                                     |

These SHA-256 values identify the recorded files:

| File                                                                                   | SHA-256                                                            |
| -------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| `.cache/layoutganpp/s5/full-run-loss-event-comparison.json`                            | `dce701237e40c16d9ef0de8f19ef4db790c819a6f64221345ea8383ffd9e14f8` |
| `models/layoutganpp/configs/training/layoutganpp_magazine.yaml`                        | `9da768f9577e88a144d28bc6724687e8f6a0f0532bef816fef808ae419625b1a` |
| `models/layoutganpp/configs/training/layoutganpp_rico13.yaml`                          | `5282a0e2326aecac9f10397efea2fa3991ffb760978039d5baf51980848db4e4` |
| `models/layoutganpp/configs/training/layoutganpp_publaynet.yaml`                       | `0e71c038f31ef8bed82e3abaac5f44661fc63ab45f6afa47e6abbdb90be3ff6c` |
| Hashes of the first 20 original Magazine training batches, seed 42003                  | `80f71dbd1c4155bd54a5765af2bf1d479e02c9ef0a2357a99017b8a252583653` |
| `.cache/layoutganpp/runtime/pip-freeze.txt`                                            | `e8b7060ce354db2a99b93478a0b9948cc5879680809d548c1d4ea33354dc3c30` |
| `.cache/layoutganpp/package-rerun-295e2c6-20261026/evaluation/evaluation-summary.json` | `9babb024d193138c4e5cf24ad5fae25f8f60cccd116a2edb9a921920fa738359` |
| `.cache/layoutganpp/package-rerun-295e2c6-20261026/post-launch-record.json`            | `851d5b691f850f5f32c62606a21009c4c87588f132598c176f32f93a0ec474f7` |
| `.cache/layoutganpp/package-rerun-295e2c6-20261026/launches.jsonl`                     | `cc89efa3071692ad94781cf4d41a524e752d06a265e61b8ab48772e017702e5f` |
| `.cache/layoutganpp/runtime/torch-2.8.0+cu128.whl`                                     | `039b9dcdd6bdbaa10a8a5cd6be22c4cb3e3589a341e5f904cbb571ca28f55bed` |
| `.cache/layoutganpp/runtime/torchvision-0.23.0+cu128.whl`                              | `93f1b5f56b20cd6869bca40943de4fd3ca9ccc56e1b57f47c671de1cdab39cdb` |
| `.cache/layoutganpp/s5/evaluation-assets.json`                                         | `d268ac9898fdea66048ee681fa5ec792081f037d6ff59a94fcb093c1635cefe2` |
| `.cache/layoutganpp/converted/layoutganpp-magazine/model.safetensors`                  | `d67c74bc343807da702b3f9d55a9d8c5827d7c1d9e05218c7c91d8c87b6449a0` |
| `.cache/layoutganpp/converted/layoutganpp-rico13/model.safetensors`                    | `8a1eff18b0312cce15edca0b5dd3edcf42101a25f269c74c5380fc0554076e2a` |
| `.cache/layoutganpp/converted/layoutganpp-publaynet/model.safetensors`                 | `bb96b5bd536fcfebe915768738e3bb2ddb46b852c4b5d272506a85afbe1092fc` |
| Copy of `run_vendor_full.py` that made the original runs                               | `4c1445161a463be10462daae11e38c9be3ef9aaad7bf8be6f8872089369ac5f3` |
| Copy of `generate_package_predictions.py` that made the predictions                    | `89b6b7565059e4ec81cd75f6e2543d54150c6047cd3b281999ff9ac3f7f40b35` |
| Copy of `run_package_eval.sh` that scored the package runs                             | `afa9d27451187196a5db082150b2f0071dfdba8e274911fe6d6cb1f1e4cfb186` |

The first checkpoint of each package run, with its validation Maximum IoU (higher is better):

| Dataset   | Update | Seed 42004 | Seed 42005 | Seed 42006 |
| --------- | -----: | ---------: | ---------: | ---------: |
| Magazine  |     53 |   0.018488 |   0.012531 |   0.038391 |
| RICO13    |    510 |   0.093320 |   0.042822 |   0.099648 |
| PubLayNet |  2,509 |   0.020764 |   0.044078 |   0.047212 |

Both systems gave these values in the 300-update check (S3). They have no limit. In a separate 20-step check, memory use grew by at most 0.393216 MB between steps 5 and 20.

| Value in the 300-update check            |             Generator |        Discriminator |
| ---------------------------------------- | --------------------: | -------------------: |
| Largest gradient norm                    |    38.545345306396484 |   41.789974212646484 |
| Largest change of a weight in one update | 3.699585795402527e-05 | 3.61613929271698e-05 |

## Training Commands

Replace `<gpu-index>` with the index of the GPU to use. The first two sections use the package environment. For the others, set `LAYOUTGANPP_AUDIT_VENV` to the second environment from [Install](#install).

### Test the installation

This trains for one epoch on made-up data on the CPU. The last command succeeds only if training finished normally.

```bash
set -o pipefail
mkdir -p .cache/layoutganpp
CUDA_VISIBLE_DEVICES="" UV_FROZEN=1 uv run --package layoutganpp --extra training traingen fit --config models/layoutganpp/configs/training/smoke.yaml 2>&1 | tee .cache/layoutganpp/training-smoke.log
grep -F '`Trainer.fit` stopped: `max_epochs=1` reached.' .cache/layoutganpp/training-smoke.log
```

### Train with this package

Before a long run, train for two batches to check that a checkpoint is saved:

```bash
CUDA_VISIBLE_DEVICES=<gpu-index> CUBLAS_WORKSPACE_CONFIG=:4096:8 UV_FROZEN=1 uv run --package layoutganpp --extra training traingen fit --config models/layoutganpp/configs/training/layoutganpp_magazine.yaml --trainer.max_epochs=1 --trainer.limit_train_batches=2 --trainer.limit_val_batches=2
```

This loop trains all three datasets with the three recorded seeds. To train one model, reduce the two lists; keep only datasets that you have prepared. Set `LAYOUTGANPP_RUN_ROOT` to a new directory for each set of runs.

```bash
RUN_ROOT="${LAYOUTGANPP_RUN_ROOT:-.cache/layoutganpp/reproduction}"
for dataset in magazine rico13 publaynet; do
  for seed in 42004 42005 42006; do
    RUN_DIR="$RUN_ROOT/$dataset/package-seed-$seed"
    CALLBACKS="$(printf '[{\"class_path\":\"layoutganpp.training.callbacks.LayoutGANPPVendorSchedule\",\"init_args\":{\"iterations\":200000}},{\"class_path\":\"lightning.pytorch.callbacks.ModelCheckpoint\",\"init_args\":{\"dirpath\":\"%s/checkpoints\",\"filename\":\"epoch={epoch:06d}-step={step:08d}-iou={val_maximum_iou:.6f}\",\"monitor\":\"val_maximum_iou\",\"mode\":\"max\",\"save_top_k\":1,\"auto_insert_metric_name\":false}}]' "$RUN_DIR")"
    CUDA_VISIBLE_DEVICES=<gpu-index> CUBLAS_WORKSPACE_CONFIG=:4096:8 UV_FROZEN=1 \
      uv run --package layoutganpp --extra training traingen fit \
      --config "models/layoutganpp/configs/training/layoutganpp_${dataset}.yaml" \
      --seed_everything "$seed" --data.init_args.seed 42003 \
      --trainer.default_root_dir "$RUN_DIR" --trainer.callbacks "$CALLBACKS"
  done
done
```

The best checkpoint is in `<run root>/<dataset>/package-seed-<seed>/checkpoints/`. `LayoutGANPPPipeline` cannot load it yet, because the conversion script reads only the format of the original code. The commands under [Score the package runs](#score-the-package-runs) generate layouts for the test set with it.

These commands use the package environment, where only a few updates were tested. To train as in the recorded runs, use the second environment from [Install](#install): replace `uv run --package layoutganpp --extra training traingen` with `"$LAYOUTGANPP_AUDIT_VENV/bin/python" -m traingen.lightning.cli`.

### Rerun the step-by-step checks

Download the released checkpoints and the evaluator's FID networks. The original download script uses `wget`.

```bash
mkdir -p .cache/layoutganpp/vendor-work .cache/layoutganpp/original
(cd .cache/layoutganpp/vendor-work && bash ../../../vendor/const-layout/download_model.sh)
cp .cache/layoutganpp/vendor-work/pretrained/layoutganpp_magazine.pth.tar .cache/layoutganpp/original/
```

Run S0 to S3 in order. They need the Magazine data and a Git checkout without uncommitted or untracked files. Stay on the same commit for all of them.

```bash
CUDA_VISIBLE_DEVICES=<gpu-index> "$LAYOUTGANPP_AUDIT_VENV/bin/python" models/layoutganpp/scripts/training_stage_evidence.py s0-static
CUDA_VISIBLE_DEVICES=<gpu-index> "$LAYOUTGANPP_AUDIT_VENV/bin/python" models/layoutganpp/scripts/training_stage_evidence.py s1-fixed-batch
CUDA_VISIBLE_DEVICES=<gpu-index> "$LAYOUTGANPP_AUDIT_VENV/bin/python" models/layoutganpp/scripts/training_stage_evidence.py s2-one-step
CUDA_VISIBLE_DEVICES=<gpu-index> "$LAYOUTGANPP_AUDIT_VENV/bin/python" models/layoutganpp/scripts/training_stage_evidence.py s3-lockstep --steps 300
```

S4 cannot be rerun from the repository alone. It reads two kinds of files that no command here creates:

| File                                           | Needed for                                                  | Content                                                                   |
| ---------------------------------------------- | ----------------------------------------------------------- | ------------------------------------------------------------------------- |
| `.cache/layoutganpp/s5/evaluation-assets.json` | every dataset                                               | URL, path, size and SHA-256 of each downloaded checkpoint and FID network |
| `source-manifest.json` in the data directory   | RICO13 and PubLayNet; the Magazine commands above create it | dataset name, source, revision and how the files were obtained            |

The first file is read only after the test set is scored, so without it the run fails at the end. The recorded S4 runs used these commands:

```bash
CUDA_VISIBLE_DEVICES=<gpu-index> "$LAYOUTGANPP_AUDIT_VENV/bin/python" models/layoutganpp/scripts/training_stage_evidence.py s4-loader-eval --dataset magazine
CUDA_VISIBLE_DEVICES=<gpu-index> "$LAYOUTGANPP_AUDIT_VENV/bin/python" models/layoutganpp/scripts/training_stage_evidence.py s4-loader-eval --dataset rico13
CUDA_VISIBLE_DEVICES=<gpu-index> "$LAYOUTGANPP_AUDIT_VENV/bin/python" models/layoutganpp/scripts/training_stage_evidence.py s4-loader-eval --dataset publaynet
```

### Train with the original code

Link the prepared data into the original code's working directory. Skip any dataset you do not have, here and in the loop below.

```bash
for pair in magazine:magazine rico13:rico publaynet:publaynet; do
  RAW_DIR=".cache/layoutganpp/vendor-work/data/dataset/${pair#*:}/raw"
  mkdir -p "$(dirname "$RAW_DIR")"
  [ -e "$RAW_DIR" ] || ln -s "$PWD/.cache/layoutganpp/data/${pair%:*}" "$RAW_DIR"
done
```

Then train. The original code scores validation with the FID networks downloaded under [Rerun the step-by-step checks](#rerun-the-step-by-step-checks). The script stops if the output of a run already exists. The recorded runs used an earlier copy of this script with the same seeding. Its hash is listed under [Regeneration Metadata](#regeneration-metadata).

```bash
AUDIT_PYTHON="$(cd "$LAYOUTGANPP_AUDIT_VENV" && pwd)/bin/python"
for dataset in magazine rico13 publaynet; do
  case "$dataset" in
    magazine) VENDOR_DATASET=magazine ;;
    rico13) VENDOR_DATASET=rico ;;
    publaynet) VENDOR_DATASET=publaynet ;;
  esac
  for seed in 42004 42005 42006; do
    CUDA_VISIBLE_DEVICES=<gpu-index> CUBLAS_WORKSPACE_CONFIG=:4096:8 \
      "$AUDIT_PYTHON" models/layoutganpp/scripts/run_vendor_full.py \
      --dataset "$VENDOR_DATASET" --seed "$seed" --data-seed 42003 \
      --iterations 200000 --run-name "s5-${dataset}-original-seed-${seed}" \
      --progress-json ".cache/layoutganpp/full-run/${dataset}/original-seed-${seed}/progress.json"
  done
done
```

### Score the original runs

```bash
AUDIT_PYTHON="$(cd "$LAYOUTGANPP_AUDIT_VENV" && pwd)/bin/python"
PREDICTION_ROOT=.cache/layoutganpp/reproduction-evaluation/original
for dataset in magazine rico13 publaynet; do
  case "$dataset" in
    magazine) VENDOR_DATASET=magazine ;;
    rico13) VENDOR_DATASET=rico ;;
    publaynet) VENDOR_DATASET=publaynet ;;
  esac
  for seed in 42004 42005 42006; do
    RUN_NAME="s5-${dataset}-original-seed-${seed}"
    PREDICTION_DIR="$PREDICTION_ROOT/$dataset/original-seed-$seed"
    mkdir -p "$PREDICTION_DIR"
    (
      cd .cache/layoutganpp/vendor-work
      TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 "$AUDIT_PYTHON" \
        "../../../vendor/const-layout/generate.py" \
        "output/$VENDOR_DATASET/LayoutGAN++/$RUN_NAME/model_best.pth.tar" \
        --batch_size 64 --seed 42005 \
        --out_path "../reproduction-evaluation/original/$dataset/original-seed-$seed/predictions.pkl"
      TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 "$AUDIT_PYTHON" \
        "../../../vendor/const-layout/eval.py" "$VENDOR_DATASET" \
        "../reproduction-evaluation/original/$dataset/original-seed-$seed/predictions.pkl" \
        --batch_size 64
    )
  done
done
```

### Score the package runs

`generate_package_predictions.py` reads the model sizes from a `manifest.json` file in the run directory. `traingen fit` does not write that file, so the loop below creates it with the sizes from the shipped configs if it does not exist. Use the same `LAYOUTGANPP_RUN_ROOT` as for training.

The scores come from the original code. If you have not trained with it, first run the download commands under [Rerun the step-by-step checks](#rerun-the-step-by-step-checks) and the link commands under [Train with the original code](#train-with-the-original-code).

```bash
AUDIT_PYTHON="$(cd "$LAYOUTGANPP_AUDIT_VENV" && pwd)/bin/python"
RUN_ROOT="${LAYOUTGANPP_RUN_ROOT:-.cache/layoutganpp/reproduction}"
PREDICTION_ROOT=.cache/layoutganpp/reproduction-evaluation/package
for dataset in magazine rico13 publaynet; do
  case "$dataset" in
    magazine) VENDOR_DATASET=magazine ;;
    rico13) VENDOR_DATASET=rico ;;
    publaynet) VENDOR_DATASET=publaynet ;;
  esac
  for seed in 42004 42005 42006; do
    RUN_DIR="$RUN_ROOT/$dataset/package-seed-$seed"
    PREDICTION_DIR="$PREDICTION_ROOT/$dataset/package-seed-$seed"
    mkdir -p "$PREDICTION_DIR"
    [ -e "$RUN_DIR/manifest.json" ] || printf '{"config":{"resolved_config":"%s/manifest.json"},"resolved":{"model":{"init_args":{"latent_size":4,"generator_d_model":256,"generator_nhead":4,"generator_num_layers":8}}}}' "$RUN_DIR" > "$RUN_DIR/manifest.json"
    CUDA_VISIBLE_DEVICES=<gpu-index> TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
      "$AUDIT_PYTHON" models/layoutganpp/scripts/generate_package_predictions.py \
      --dataset "$dataset" --run-dir "$RUN_DIR" \
      --output "$PREDICTION_DIR/predictions.pkl" --device cuda:0
    (
      cd .cache/layoutganpp/vendor-work
      TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 "$AUDIT_PYTHON" \
        "../../../vendor/const-layout/eval.py" "$VENDOR_DATASET" \
        "../reproduction-evaluation/package/$dataset/package-seed-$seed/predictions.pkl" \
        --batch_size 64
    )
  done
done
```
