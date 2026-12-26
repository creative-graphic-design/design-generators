---
icon: lucide/dumbbell
tags:
  - Training
  - Reproducibility
  - LACE
---

# LACE Training

Training LACE with this package matches the original training code on PubLayNet and RICO25, but does not reach the quality of the authors' released checkpoints. Both systems were trained for 50 epochs with three seeds and the same settings, mostly the defaults of the authors' script. Their score ranges overlap on all 19 metrics for each dataset. For generation from given labels (task `c`), FID (lower is better) is 136.7–145.0 against 4.86 for the released PubLayNet checkpoint, and 164.9–176.3 against 3.38 for RICO25. The cause of this gap has not been identified, and the authors' own training schedule is [not fully recorded](#how-the-comparison-works).

To train a model, follow [Install](#install), [Data](#data), and [Training Commands](#training-commands). The other sections explain the settings and the comparison with the original code. Run every command from the repository root.

## Install

```bash
UV_FROZEN=1 uv sync --package lace --extra training --extra vendor
```

The `vendor` extra is needed only to rerun the comparison with the original code. Leave it out if you only want to train.

## Data

Training reads the authors' preprocessed PubLayNet and RICO25 files. The authors prepared them from the original PubLayNet and Rico releases. Download the files and move them to the directory that the configs expect:

```bash
uv run --package lace models/lace/scripts/download_vendor_assets.py \
  --output-dir .cache/lace/original \
  --filename datasets.tar.gz
echo "ee095259ac83305dce782dd5f5f6b679f175fb5e01ff382da2f48672d819ac69  .cache/lace/original/datasets.tar.gz" | sha256sum --check &&
  tar -xzf .cache/lace/original/datasets.tar.gz -C .cache/lace/original
mkdir -p .cache/lace/data
mv .cache/lace/original/datasets/publaynet-max25 .cache/lace/original/datasets/rico25-max25 .cache/lace/data/
```

| Dataset   | Same dataset on the Hub (not used by these commands)                                                                                                                   | Directory                                     |   Train | Validation |   Test |
| --------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------- | ------: | ---------: | -----: |
| PubLayNet | [creative-graphic-design/PubLayNet](https://huggingface.co/datasets/creative-graphic-design/PubLayNet)                                                                 | `.cache/lace/data/publaynet-max25/processed/` | 315,757 |     16,619 | 11,142 |
| RICO25    | [creative-graphic-design/Rico](https://huggingface.co/datasets/creative-graphic-design/Rico), configuration `ui-screenshots-and-hierarchies-with-semantic-annotations` | `.cache/lace/data/rico25-max25/processed/`    | 358,510 |      2,109 |  4,218 |

The last three columns count layouts. The authors repeat every RICO25 training layout ten times, so its training split has 35,851 layouts before repetition.

## Configs

The configs are in `models/lace/configs/training`. Use the first two to train.

| Config                              | Dataset   | Purpose                                                    |
| ----------------------------------- | --------- | ---------------------------------------------------------- |
| `lace_publaynet.yaml`               | PubLayNet | full training, 50 epochs                                   |
| `lace_rico25.yaml`                  | RICO25    | full training, 50 epochs                                   |
| `lace_publaynet_deterministic.yaml` | PubLayNet | two batches on CPU with fixed seeds, for checking the code |
| `lace_rico25_deterministic.yaml`    | RICO25    | two batches on CPU with fixed seeds, for checking the code |

## Scheduler and Recipe Notes

Both full configs use Adam with learning rate 1e-5, batch size 256, gradient clipping at 1.0, and four data-loading workers. The transformer width is 1024 for PubLayNet and 512 for RICO25.

- **Learning-rate scheduler:** not applicable. The learning rate stays constant, as in the original code.
- **Mixed precision:** not applicable. Training uses 32-bit precision, as in the original code.
- **Exponential moving average (EMA):** a running average of the weights is updated after every step with decay 0.9999, as in the original code. It is not saved, and the scores on this page do not use it.
- **Validation:** none runs during training. The scores on this page use the weights after the last epoch.

## Seed Policy

The full configs do not fix the starting weights, so two runs give different models. To repeat a recorded run with training seed 0, add these options to its training command:

```text
--seed_everything=0 --model.init_args.seed=0 --data.init_args.loader_seed=42975
```

For training seeds 1 and 2, change the first two values to the seed and use loader seed 42976 or 42977. The loader seed sets the order of the training data. The original code was run with the same training seed, loader seed, and data order.

Scoring uses one fixed set of sampling seeds for every model: `20260000 + batch index`. The differences between the three scores of a metric therefore come from training, not from sampling.

## Validation Stages

The comparison with the original code has six stages, and each one covers more of the training process than the one before. PubLayNet and RICO25 passed all six.

| Stage | What is compared                                                                                                                             | Result                                                     |
| ----- | -------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------- |
| S0    | Model structure, starting weights, and optimizer and EMA settings                                                                            | identical                                                  |
| S1    | One batch of 256 layouts before any weight update: inputs, noise, outputs, and losses                                                        | identical                                                  |
| S2    | One weight update: gradients, optimizer state, EMA, and new weights                                                                          | identical                                                  |
| S3    | 300 updates on a GPU; then 1,500 updates for each of three seeds, run through each system's own training program                             | identical loss at every update                             |
| S4    | Every batch of the train, validation, and test data; then label-conditioned generation for the full test split with the authors' checkpoints | identical batches, layouts, and scores                     |
| S5    | Full 50-epoch training with three seeds, scored on five generation tasks                                                                     | identical weights; score ranges overlap for all 19 metrics |

## Stage Evidence

These tables give the command and the full record for each stage. They are generated from [`training-evidence.yaml`](https://github.com/creative-graphic-design/design-generators/blob/main/models/lace/training-evidence.yaml), so edit that file instead of the tables. The S3 command runs only the 300-update check; the commands for the 1,500-update comparison are in [Compare 1,500 Updates](#compare-1500-updates).

In the tables, "vendor" means the authors' code, "gate" means a pass-or-fail check, and "production" means a system's own training program. A "checkpoint smoke" is a two-batch training run that checks that a checkpoint is saved. The S4 command covers both datasets, so it is the same in both tables. `<verified-layoutdm-data-root>` is a directory with the processed data of the [LayoutDM](https://github.com/CyberAgentAILab/layout-dm) project, which S0 uses to cross-check the layouts. It is `download/datasets` in the `layoutdm_starter.zip` archive from [FID Files](#fid-files).

### PubLayNet

<!-- training-stage-evidence:generated:start -->
| Stage | Status   | Command                                                                                                                                                                                                                                                                                                                                          | Checkpoint Smoke Command                                                                                                                                                                          | Full-run Config                                    | Artifact                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | Result                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | Checkpoint Path                                                                                                | Checkpoint SHA-256                                                 |
| ----- | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| S0    | complete | `"$LACE_AUDIT_VENV/bin/python" models/lace/tests/vendor_parity/training_stage_evidence.py s0 --dataset publaynet --lace-data-root .cache/lace/data --layoutdm-data-root <verified-layoutdm-data-root> --output-root .cache/lace/stage-evidence/23752e1d-rerun-publaynet`                                                                         | not required                                                                                                                                                                                      | not required                                       | `.cache/lace/stage-evidence/23752e1d-rerun-publaynet/s0-static/summary.json`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | Gate passed on source commit 23752e1df1cabb576acc81b43fe69e2ac950d587. The resolved transformer dimension is 1024, the model has 46,105,610 parameters, initialized state maximum absolute difference is 0.0, and source-stream compatibility is true. Summary SHA-256 19031bdaf360c5b8347c6029e7ecbd12d69afa79432db7d3cfdd865dbe0b3e0b.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | not required                                                                                                   | not required                                                       |
| S1    | complete | `"$LACE_AUDIT_VENV/bin/python" models/lace/tests/vendor_parity/training_stage_evidence.py s1 --dataset publaynet --lace-data-root .cache/lace/data --output-root .cache/lace/stage-evidence/23752e1d-rerun-publaynet`                                                                                                                            | not required                                                                                                                                                                                      | not required                                       | `.cache/lace/stage-evidence/23752e1d-rerun-publaynet/s1-fixed-batch/summary.json`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | Exact on the real 256-layout CPU batch with loader seed 42975, shuffle disabled, and zero workers. Summary SHA-256 8f0e3bf493f140d25e03ccbeb5f6c57cec7f218a72d951b95c45edaca0cbd711.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | not required                                                                                                   | not required                                                       |
| S2    | complete | `"$LACE_AUDIT_VENV/bin/python" models/lace/tests/vendor_parity/training_stage_evidence.py s2 --dataset publaynet --lace-data-root .cache/lace/data --output-root .cache/lace/stage-evidence/23752e1d-rerun-publaynet`                                                                                                                            | not required                                                                                                                                                                                      | not required                                       | `.cache/lace/stage-evidence/23752e1d-rerun-publaynet/s2-optimizer-step/summary.json`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | Exact on one real 256-layout CPU batch and one optimizer step. Gradient norm, clipped-gradient probe, EMA, optimizer state, post-step parameter, and learning-rate differences are all 0.0 or equal. Summary SHA-256 8ee1646146c2e58b5d3bbfd96657042012c498986c8750803daf40d769e25ffe.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | not required                                                                                                   | not required                                                       |
| S3    | complete | `"$LACE_AUDIT_VENV/bin/python" models/lace/tests/vendor_parity/training_stage_evidence.py s3 --dataset publaynet --device cuda --steps 300 --lace-data-root .cache/lace/data --output-root .cache/lace/stage-evidence/23752e1d-publaynet-runtime-isolated`                                                                                       | `traingen fit --config models/lace/configs/training/lace_publaynet.yaml --trainer.max_epochs=1 --trainer.limit_train_batches=2 --trainer.limit_val_batches=2 --trainer.check_val_every_n_epoch=1` | not required                                       | `.cache/lace/stage-evidence/23752e1d-publaynet-runtime-isolated/s3-lockstep/summary.json`; `.cache/lace/stage-evidence/23752e1d-publaynet-runtime-isolated/s3-lockstep/natural.jsonl`; `.cache/lace/stage-evidence/23752e1d-publaynet-runtime-isolated/s3-lockstep/synchronized.jsonl`; `.cache/lace/stage-evidence/23752e1d-publaynet-runtime-isolated/s3-lockstep/production-wiring/publaynet/trace.json`; `.cache/lace/real-scale-probe/23752e1d/publaynet/result.json`; `.cache/lace/smoke/publaynet-commit-23752e1d/workdir/smoke-result.json`; `.cache/lace/production-loss-queue/results/publaynet-commit-23752e1d.json` | Natural CUDA training was bitwise exact for 300 updates at batch size 256 and seed 10000. Both final losses were 53.773284912109375, with zero gradient, clipped-gradient, and parameter-norm differences. Production wiring completed with return code 0. The checkpoint smoke completed two training batches, ran no validation batches because the LACE module has no validation_step, and saved the top-k step-2 checkpoint above. The cross-system real-scale lockstep probe passed with 19 noise members, cross score 0.0, b=19, and p=1.0. Stage summary SHA-256 b9642bfe8befbf3d6b1788fae0ade416684b039ce46448b74136eee2e0c338d6. Real-scale result SHA-256 c07aab089b853ecd991c2faeee836239629054461a6b657aab862e5e2c3500e4. Smoke record SHA-256 f5c7a97d26b62a3816c4c286dae9c253cf62e263eeab5f0929821267326fe5f0. The three-seed production-path loss comparison passed at 1,500 optimizer updates per run. Its exact unsmoothed objective was diffusion plus constraint plus reconstruction loss. Original and package values matched on all 1,500 updates for each seed. Per-seed medians were 19.884963035583496, 18.995970726013184, and 17.537272453308105. The original range was [17.537272453308105, 19.884963035583496]. Its width was 2.3476905822753906. The allowed expanded range was [15.189581871032715, 22.232653617858887]. Comparison record .cache/lace/production-loss-queue/results/publaynet-commit-23752e1d.json. Its SHA-256 is b05957368b11dfb7abad4e61b879ac844390fa57ec672c2d9d472476ea9bd1e1. | `.cache/lace/smoke/publaynet-commit-23752e1d/workdir/lightning_logs/version_0/checkpoints/epoch=0-step=2.ckpt` | `e30fce4e6e21cec9fbc7b768f5272bebe25b13e7f095bcdca7c0f172efcdc8ee` |
| S4    | complete | `"$LACE_AUDIT_VENV/bin/python" models/lace/tests/vendor_parity/training_stage_evidence.py s4 --device cuda --evaluation-batch-size 256 --lace-data-root .cache/lace/data --checkpoint-root .cache/lace/original/model --fid-root .cache/lace/fidroot-refresh-20261225 --output-root .cache/lace/stage-evidence/23752e1d-rico25-runtime-isolated` | not required                                                                                                                                                                                      | not required                                       | `.cache/lace/stage-evidence/23752e1d-rico25-runtime-isolated/s4-loader-evaluation/summary.json`; `.cache/lace/stage-evidence/23752e1d-rico25-runtime-isolated/s4-loader-evaluation/publaynet-evaluation/evaluation.json`; `.cache/lace/asset-manifest.json`                                                                                                                                                                                                                                                                                                                                                                     | The complete train, validation, and TEST streams matched exactly: 1,234, 65, and 44 batches over 315,757, 16,619, and 11,142 layouts. On all 11,142 TEST layouts, vendor and package predictions and metrics were exact: alignment 0.12166322767734528, FID 4.861519020556045, overlap 4.450292110443115, and maximum IoU 0.32819171112340273. Feature-cache SHA-256 211cab2e21ffc64e39a67972fa76a7aaa2ae6331b1d3e914abbe0cb39d542642; FIDNetV3 SHA-256 ff7208304e5c5f673ddd7cd5d73f85a0982df97a70713016f1b034a9c972d6fd. Shared S4 summary SHA-256 1f10791ce625247e789d595a064a032427e67be77716e799aefa3e303699d64b; PubLayNet evaluation SHA-256 0fc99c8a351746563cdb30743db0304dba6c6c04ac8f136368c1c13cb0f6c9c0.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | not required                                                                                                   | not required                                                       |
| S5    | complete | `uv run --package lace --extra training models/lace/tests/vendor_parity/score_full_runs.py --root .cache/lace/full-runs --criterion .cache/lace/criterion.md --logs-root .cache/lace/full-runs/logs --dataset publaynet`                                                                                                                         | not required                                                                                                                                                                                      | `models/lace/configs/training/lace_publaynet.yaml` | `.cache/lace/full-runs/publaynet/manifest.json`; evaluation-path-parity: `.cache/lace/stage-evidence/23752e1d-rico25-runtime-isolated/s4-loader-evaluation/publaynet-evaluation/evaluation.json`                                                                                                                                                                                                                                                                                                                                                                                                                                | The inclusive unrounded range-intersection rule passed all 19 PubLayNet metrics over seeds 0, 1, and 2. No seed-3 extension was needed. Each run completed 61,700 updates. Original completion used the final vendor epoch and batch. Package completion used Lightning checkpoint global_step. Paired raw-final weight hashes were identical. The largest paired relative metric difference was 4.162965087731446e-16 for refine.maximum_iou at seed 1. Scorer record .cache/lace/verdicts/publaynet.json. Its SHA-256 is 7abac0d46f09ae473c6fe6540cbc450e7083fdba14ac844617c9e1d3b8c126ab. Dataset manifest SHA-256 9560353a825247d554937fe21b75084da00a85c5c1b445911aaa304fdd353ff1. PubLayNet full-run FID ranges are compared with published LACE local values without post-processing. Unconditional FID was 155.2665350538958–189.2163194906907; published value 8.45. Task c FID was 136.66141851357793–144.99838349650042; published value 4.88. Task cwh FID was 140.02308029264003–140.82515859099516; published value 2.80. Complete FID was 147.3495688513969–183.3557831154283; published value 5.86. Refine FID was 93.73299298088986–101.01557978429048; published value 1.65. Released weights were measured here only for task c. The other baselines are published Table 1 and Table 2 values whose settings may differ.                                                                                                                                                                                          | not required                                                                                                   | not required                                                       |
<!-- training-stage-evidence:generated:end -->

### RICO25

<!-- training-stage-evidence:generated:start -->
| Stage | Status   | Command                                                                                                                                                                                                                                                                                                                                          | Checkpoint Smoke Command                                                                                                                                                                       | Full-run Config                                 | Artifact                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | Result                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | Checkpoint Path                                                                                             | Checkpoint SHA-256                                                 |
| ----- | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| S0    | complete | `"$LACE_AUDIT_VENV/bin/python" models/lace/tests/vendor_parity/training_stage_evidence.py s0 --dataset rico25 --lace-data-root .cache/lace/data --layoutdm-data-root <verified-layoutdm-data-root> --output-root .cache/lace/stage-evidence/23752e1d-rico25-dim512`                                                                              | not required                                                                                                                                                                                   | not required                                    | `.cache/lace/stage-evidence/23752e1d-rico25-dim512/s0-static/summary.json`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | Gate passed on source commit 23752e1df1cabb576acc81b43fe69e2ac950d587. The resolved transformer dimension is 512, the model has 16,785,950 parameters, initialized state maximum absolute difference is 0.0, and source-stream compatibility is true. Summary SHA-256 4066c837e641ae77aa5b65b396790a9bc4d37c8ba2271035c4b0affba8accb3d.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | not required                                                                                                | not required                                                       |
| S1    | complete | `"$LACE_AUDIT_VENV/bin/python" models/lace/tests/vendor_parity/training_stage_evidence.py s1 --dataset rico25 --lace-data-root .cache/lace/data --output-root .cache/lace/stage-evidence/23752e1d-rico25-dim512`                                                                                                                                 | not required                                                                                                                                                                                   | not required                                    | `.cache/lace/stage-evidence/23752e1d-rico25-dim512/s1-fixed-batch/summary.json`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | Exact on the real 256-layout CPU batch with loader seed 42975, shuffle disabled, and zero workers. Summary SHA-256 9022a3fa6de90c93ccc371969d3074808f77d547e2168e253b193c7cdf300f6a.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | not required                                                                                                | not required                                                       |
| S2    | complete | `"$LACE_AUDIT_VENV/bin/python" models/lace/tests/vendor_parity/training_stage_evidence.py s2 --dataset rico25 --lace-data-root .cache/lace/data --output-root .cache/lace/stage-evidence/23752e1d-rico25-dim512`                                                                                                                                 | not required                                                                                                                                                                                   | not required                                    | `.cache/lace/stage-evidence/23752e1d-rico25-dim512/s2-optimizer-step/summary.json`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | Exact on one real 256-layout CPU batch and one optimizer step. Gradient norm, clipped-gradient probe, EMA, optimizer state, post-step parameter, and learning-rate differences are all 0.0 or equal. Summary SHA-256 850cfab8088143b7d430f3d3cc4c6f8a2c93e9caba03f469515d9b07def5d13b.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | not required                                                                                                | not required                                                       |
| S3    | complete | `"$LACE_AUDIT_VENV/bin/python" models/lace/tests/vendor_parity/training_stage_evidence.py s3 --dataset rico25 --device cuda --steps 300 --lace-data-root .cache/lace/data --output-root .cache/lace/stage-evidence/23752e1d-rico25-runtime-isolated`                                                                                             | `traingen fit --config models/lace/configs/training/lace_rico25.yaml --trainer.max_epochs=1 --trainer.limit_train_batches=2 --trainer.limit_val_batches=2 --trainer.check_val_every_n_epoch=1` | not required                                    | `.cache/lace/stage-evidence/23752e1d-rico25-runtime-isolated/s3-lockstep/summary.json`; `.cache/lace/stage-evidence/23752e1d-rico25-runtime-isolated/s3-lockstep/natural.jsonl`; `.cache/lace/stage-evidence/23752e1d-rico25-runtime-isolated/s3-lockstep/synchronized.jsonl`; `.cache/lace/stage-evidence/23752e1d-rico25-runtime-isolated/s3-lockstep/production-wiring/rico25/trace.json`; `.cache/lace/real-scale-probe/23752e1d/rico25/result.json`; `.cache/lace/smoke/rico25-commit-23752e1d/workdir/smoke-result.json`; `.cache/lace/production-loss-queue/results/rico25-commit-21ea76b0.json` | Natural CUDA training was bitwise exact for 300 updates at batch size 256 and seed 10000. Both final losses were 168.4467315673828, with zero gradient, clipped-gradient, and parameter-norm differences. Production wiring completed with return code 0. The checkpoint smoke completed two training batches, ran no validation batches because the LACE module has no validation_step, and saved the top-k step-2 checkpoint above. The cross-system real-scale lockstep probe passed with 19 noise members, cross score 0.0, b=19, and p=1.0. Stage summary SHA-256 c0bff021bd3390b9b8cb55fda11c0bd44ffa3a03c5166ff33d416b2862733da9. Real-scale result SHA-256 2922df9d360ca22b9d42dd5e029e4d490f8be69347a6927703b6376c19797164. Smoke record SHA-256 892222b3a82234c261e4cca1a116e9a4b105f869d46f11d57a44488475a67bd8. The three-seed production-path loss comparison passed at 1,500 optimizer updates per run with dimension 512 in both systems. The original and package objectives matched on all 1,500 updates for each seed. Their per-seed medians were 37.158029556274414, 34.10836982727051, and 35.65500450134277 for both systems. The original range was [34.10836982727051, 37.158029556274414], with width 3.0496597290039062, expanded to [31.0587100982666, 40.20768928527832]. Comparison record .cache/lace/production-loss-queue/results/rico25-commit-21ea76b0.json SHA-256 6cfe36b0e7947127532090e284c99b3db568860ff91e61e8d90d51a9db78e9d3.                                                                                           | `.cache/lace/smoke/rico25-commit-23752e1d/workdir/lightning_logs/version_0/checkpoints/epoch=0-step=2.ckpt` | `faaff90d323f7495dad695d26c4761004b8949fb8c6e0ea30d8e17630dfeb7af` |
| S4    | complete | `"$LACE_AUDIT_VENV/bin/python" models/lace/tests/vendor_parity/training_stage_evidence.py s4 --device cuda --evaluation-batch-size 256 --lace-data-root .cache/lace/data --checkpoint-root .cache/lace/original/model --fid-root .cache/lace/fidroot-refresh-20261225 --output-root .cache/lace/stage-evidence/23752e1d-rico25-runtime-isolated` | not required                                                                                                                                                                                   | not required                                    | `.cache/lace/stage-evidence/23752e1d-rico25-runtime-isolated/s4-loader-evaluation/summary.json`; `.cache/lace/stage-evidence/23752e1d-rico25-runtime-isolated/s4-loader-evaluation/rico25-evaluation/evaluation.json`; `.cache/lace/asset-manifest.json`                                                                                                                                                                                                                                                                                                                                                | The complete train, validation, and TEST streams matched exactly: 1,401, 9, and 17 batches over 358,510, 2,109, and 4,218 layouts. On all 4,218 TEST layouts, vendor and package predictions and metrics were exact: alignment 0.11119277030229568, FID 3.384604672204148, overlap 83.5333480834961, and maximum IoU 0.33588000299444437. Feature-cache SHA-256 7484c83bc7a625f3e2c7fddf84ebec0c1ff8d83bce2a6e9374b972fb121de0bd; FIDNetV3 SHA-256 3e99f113bdea8f6e4623103bea88aff6217f322eef3deba5a787f3acd19e3296. Shared S4 summary SHA-256 1f10791ce625247e789d595a064a032427e67be77716e799aefa3e303699d64b; RICO25 evaluation SHA-256 8d52d08d5191553455cfa8574c627158c69a9b2d4c698dad3181e67a8f2faa65.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | not required                                                                                                | not required                                                       |
| S5    | complete | `uv run --package lace --extra training models/lace/tests/vendor_parity/score_full_runs.py --root .cache/lace/corrected-view --criterion .cache/lace/criterion.md --logs-root .cache/lace/full-runs/logs --dataset rico25`                                                                                                                       | not required                                                                                                                                                                                   | `models/lace/configs/training/lace_rico25.yaml` | `.cache/lace/full-runs/rico25/manifest.json`; evaluation-path-parity: `.cache/lace/stage-evidence/23752e1d-rico25-runtime-isolated/s4-loader-evaluation/rico25-evaluation/evaluation.json`                                                                                                                                                                                                                                                                                                                                                                                                              | The inclusive unrounded range-intersection rule passed all 19 RICO25 metrics over seeds 0, 1, and 2. No seed-3 extension was needed. Each run completed 70,050 updates. Original completion used the final vendor epoch and batch. Package completion used Lightning checkpoint global_step. Four seed-1 and seed-2 manifest copies were corrected for scoring only. Training records and reconstructed first-batch sample IDs confirm loader seeds 42976 and 42977. The launched manifests remain unchanged. Paired raw-final weight hashes were identical. The largest paired relative metric difference was 2.64218848294326e-16. Verdict SHA-256 8db47de6fcc1fead3b1e2e179a4525646ed2ed106a5151f10a94590c937b4a97. Dataset manifest SHA-256 7328d0146a948854384e659a4dce84a3641e5e2bb08eab1db723ad7f9ff71eb6. Loader-seed correction SHA-256 9fbea758971db834b5eaf901fb57375c438cf7971839dbd897d10a1e1ad18548. RICO25 full-run FID ranges are compared with published LACE local values without post-processing. Unconditional FID was 272.9872348385052–287.36201602002075; published value 4.71. Task c FID was 164.92792767835124–176.2969149607929; published value 3.31. Task cwh FID was 169.5459455746972–176.81420343632738; published value 2.66. Complete FID was 270.439487101553–280.95678760071337; published value 5.09. Refine FID was 98.73845186026898–110.6701917611814; published value 1.79. Released weights were measured here only for task c. The other baselines are published Table 1 and Table 2 values whose settings may differ. | not required                                                                                                | not required                                                       |
<!-- training-stage-evidence:generated:end -->

## Reproduction Results

This package trains the same model as the original code: for each of the three seeds, the final weights are identical. The trained models are far from the paper's FID on every task.

| Dataset   | Status                                                                                              | Result                                     | Full record                           |
| --------- | --------------------------------------------------------------------------------------------------- | ------------------------------------------ | ------------------------------------- |
| PubLayNet | `s5-practical-reproduction`                                                                         | 19 of 19 metrics pass                      | `.cache/lace/verdicts/publaynet.json` |
| RICO25    | `s5-practical-reproduction`                                                                         | 19 of 19 metrics pass                      | `.cache/lace/verdicts/rico25.json`    |
| RICO13    | not-yet-run ([issue #423](https://github.com/creative-graphic-design/design-generators/issues/423)) | this package has no RICO13 training config | none                                  |

The status `s5-practical-reproduction` means that the full training runs of this package and of the original code agree under the rule in [How the Comparison Works](#how-the-comparison-works). It does not mean that they reach the released checkpoints.

### How to Read the Scores

Each task gives the model a different input:

| Task       | `condition_type` in this package | What the model is given                |
| ---------- | -------------------------------- | -------------------------------------- |
| `uncond`   | `unconditional`                  | nothing                                |
| `c`        | `label`                          | the category of each element           |
| `cwh`      | `label_size`                     | the category and size of each element  |
| `complete` | `completion`                     | a random part of the elements          |
| `refine`   | `refinement`                     | a layout with noise added to its boxes |

FID compares generated layouts with the test layouts. Alignment and overlap measure misaligned and overlapping elements. Lower is better for FID and alignment. Lower overlap is better on PubLayNet. RICO25 screens normally contain overlapping elements, so a low overlap there does not mean a better layout. Maximum IoU measures how well the boxes match test layouts with the same categories, and higher is better. It is 0 when no generated layout has the same categories as a test layout.

One value per seed stands for both systems, because their weights are identical. Their unrounded scores are also equal, except for rounding in the last digit of some maximum IoU values. FID and overlap are rounded to one decimal place here, and alignment and maximum IoU to three. The files in the table above hold the unrounded values.

### FID by Task

| Dataset   | Task       | Trained here | Paper | Released checkpoint |
| --------- | ---------- | -----------: | ----: | ------------------: |
| PubLayNet | `uncond`   |  155.3–189.2 |  8.45 |        not measured |
| PubLayNet | `c`        |  136.7–145.0 |  4.88 |                4.86 |
| PubLayNet | `cwh`      |  140.0–140.8 |  2.80 |        not measured |
| PubLayNet | `complete` |  147.3–183.4 |  5.86 |        not measured |
| PubLayNet | `refine`   |   93.7–101.0 |  1.65 |        not measured |
| RICO25    | `uncond`   |  273.0–287.4 |  4.71 |        not measured |
| RICO25    | `c`        |  164.9–176.3 |  3.31 |                3.38 |
| RICO25    | `cwh`      |  169.5–176.8 |  2.66 |        not measured |
| RICO25    | `complete` |  270.4–281.0 |  5.09 |        not measured |
| RICO25    | `refine`   |   98.7–110.7 |  1.79 |        not measured |

"Trained here" is the range over the three seeds. "Paper" is the LACE (local) result without post-processing from Tables 1 and 2 of the [LACE paper](https://arxiv.org/abs/2402.04754), whose evaluation settings may differ from ours. "Released checkpoint" was scored with the same code, data, and settings as the trained models.

### All Metrics for PubLayNet

| Task       | Metric      | Seed 0 | Seed 1 | Seed 2 |
| ---------- | ----------- | -----: | -----: | -----: |
| `uncond`   | FID         |  155.8 |  189.2 |  155.3 |
| `uncond`   | alignment   |  0.909 |  0.504 |  0.818 |
| `uncond`   | overlap     |   41.0 |   47.8 |   40.4 |
| `c`        | FID         |  136.7 |  145.0 |  136.7 |
| `c`        | alignment   |  0.872 |  0.754 |  0.861 |
| `c`        | overlap     |   51.9 |   55.5 |   50.2 |
| `c`        | maximum IoU |  0.148 |  0.144 |  0.150 |
| `cwh`      | FID         |  140.8 |  140.8 |  140.0 |
| `cwh`      | alignment   |  1.066 |  0.955 |  1.053 |
| `cwh`      | overlap     |   60.8 |   64.0 |   60.9 |
| `cwh`      | maximum IoU |  0.172 |  0.172 |  0.178 |
| `complete` | FID         |  150.1 |  183.4 |  147.3 |
| `complete` | alignment   |  0.561 |  0.469 |  0.558 |
| `complete` | overlap     |   39.3 |   47.2 |   38.8 |
| `complete` | maximum IoU |  0.171 |  0.157 |  0.180 |
| `refine`   | FID         |   98.7 |  101.0 |   93.7 |
| `refine`   | alignment   |  0.770 |  0.733 |  0.753 |
| `refine`   | overlap     |   49.0 |   51.1 |   45.0 |
| `refine`   | maximum IoU |  0.270 |  0.267 |  0.270 |

For comparison, the released checkpoint scores alignment 0.122, overlap 4.5, and maximum IoU 0.328 on task `c`.

### All Metrics for RICO25

| Task       | Metric      | Seed 0 | Seed 1 | Seed 2 |
| ---------- | ----------- | -----: | -----: | -----: |
| `uncond`   | FID         |  273.0 |  287.4 |  275.1 |
| `uncond`   | alignment   |  0.088 |  0.076 |  0.096 |
| `uncond`   | overlap     |   17.9 |   16.0 |   15.3 |
| `c`        | FID         |  167.3 |  176.3 |  164.9 |
| `c`        | alignment   |  0.396 |  0.444 |  0.428 |
| `c`        | overlap     |   66.2 |   41.1 |   54.0 |
| `c`        | maximum IoU |  0.050 |  0.041 |  0.046 |
| `cwh`      | FID         |  169.5 |  176.8 |  170.0 |
| `cwh`      | alignment   |  0.565 |  0.762 |  0.653 |
| `cwh`      | overlap     |   62.1 |   74.3 |   67.8 |
| `cwh`      | maximum IoU |  0.107 |  0.105 |  0.108 |
| `complete` | FID         |  270.4 |  281.0 |  272.3 |
| `complete` | alignment   |  0.138 |  0.137 |  0.139 |
| `complete` | overlap     |   13.3 |   12.5 |   12.1 |
| `complete` | maximum IoU |  0.000 |  0.000 |  0.000 |
| `refine`   | FID         |   98.7 |  110.7 |  103.2 |
| `refine`   | alignment   |  0.495 |  0.572 |  0.524 |
| `refine`   | overlap     |   97.0 |   82.9 |   92.6 |
| `refine`   | maximum IoU |  0.208 |  0.197 |  0.206 |

For comparison, the released checkpoint scores alignment 0.111, overlap 83.5, and maximum IoU 0.336 on task `c`.

### How the Comparison Works

The original code and this package were each trained from scratch, with the same data and the same three seeds. A metric passes when the range of its three scores from the original code overlaps the range from this package, using unrounded values. If any metric had failed, the rule allowed one more pair of runs with seed 3. This was not needed.

The settings are the defaults of the authors' [`train.py`](https://github.com/puar-playground/LACE/blob/3df36879a1e80cce58affa4aadeeb768f676c7f1/train.py), with two exceptions. The script has no default number of epochs, so 50 was chosen for this comparison. The width of 512 for RICO25 comes from the authors' [README](https://github.com/puar-playground/LACE/blob/3df36879a1e80cce58affa4aadeeb768f676c7f1/README.md), because the script defaults to 1024. The same README trains RICO25 with learning rate 1e-6 in its example command, while this comparison used the script's default of 1e-5.

These settings are not the recipe in Appendix B.4 of the paper, which this comparison does not test:

| Setting                      | `train.py`, used here | Paper, Appendix B.4                           |
| ---------------------------- | --------------------- | --------------------------------------------- |
| Learning rate                | constant 1e-5         | starts at 0.001, with warmup and cosine decay |
| Alignment and overlap losses | from the first update | only after FID has converged                  |
| Overlap loss on RICO         | used                  | not used                                      |

The published information is not enough to repeat the authors' own training. They trained from random weights and [did not record the details](https://github.com/puar-playground/LACE/issues/8) of what they call the pre-training phase, which took several weeks and included interruptions and parameter changes. Later questions about the [number of epochs](https://github.com/puar-playground/LACE/issues/13) and [when to add the constraint losses](https://github.com/puar-playground/LACE/issues/14) had no answer from the authors as of December 2026.

### Comparison Scope

| Dataset   | System | Evaluator                                        | Test split      | Checkpoint-selection rule           | Sample count                                            |
| --------- | ------ | ------------------------------------------------ | --------------- | ----------------------------------- | ------------------------------------------------------- |
| PubLayNet | both   | `test_all` in the authors' `vendor/lace/test.py` | full test split | weights after epoch 50, without EMA | 11,264 layouts for `uncond`; 11,142 for each other task |
| RICO25    | both   | `test_all` in the authors' `vendor/lace/test.py` | full test split | weights after epoch 50, without EMA | 4,352 layouts for `uncond`; 4,218 for each other task   |
| RICO13    | both   | not applicable                                   | not applicable  | not applicable                      | 0 layouts                                               |

Every task uses batch size 256 and no post-processing. Sampling takes 100 steps, except for `refine`, which starts from the noisy layout and runs only the last 21. `uncond` always generates full batches, so it produces slightly more layouts than the test split holds.

The weights of both systems are loaded into the authors' model, and `test_all` samples with the authors' code. These scores therefore test the training code of this package, not its generation pipeline. Stage S4 tests the pipeline, for task `c` only.

### Rerun the Scoring

These commands check the recorded runs and apply the pass rule again. They do not train or generate anything. They need the run directories, the training logs, and the rule file `criterion.md`, which are kept under `.cache/lace/` and are not in the repository. The scripts that launched the original training and `test_all` are not in the repository either, so a new checkout cannot repeat S5 from the start.

```bash
uv run --package lace --extra training models/lace/tests/vendor_parity/score_full_runs.py \
  --root .cache/lace/full-runs \
  --criterion .cache/lace/criterion.md \
  --logs-root .cache/lace/full-runs/logs \
  --dataset publaynet
```

RICO25 needs a different `--root`. Four of its `launch-manifest.json` files list loader seed 42975, although training used 42976 and 42977, and the scoring script rejects a wrong seed. Score corrected copies instead, and leave the original files unchanged:

1. Copy `.cache/lace/full-runs/rico25/` to `.cache/lace/corrected-view/rico25/`.
2. In the copy, set `loader_seed` to 42976 in the manifests of `original/seed1` and `package/seed1`.
3. Set it to 42977 in the manifests of `original/seed2` and `package/seed2`.

`.cache/lace/full-runs/rico25/loader-seed-correction.json` holds the proof of the seeds that were used and the SHA-256 value of each corrected manifest.

```bash
uv run --package lace --extra training models/lace/tests/vendor_parity/score_full_runs.py \
  --root .cache/lace/corrected-view \
  --criterion .cache/lace/criterion.md \
  --logs-root .cache/lace/full-runs/logs \
  --dataset rico25
```

## Regeneration Metadata

This section is only for rerunning stages S0 to S4 with the commands in [Stage Evidence](#stage-evidence). You also need the files from [Data](#data). The scripts stop if the repository or `vendor/lace` has uncommitted or untracked files.

First run [`get-assets.sh`](https://github.com/creative-graphic-design/design-generators/blob/main/models/lace/REPRODUCING.md#get-assets), which fetches the authors' code and checkpoints. Then prepare the environment and the FID files.

### Environment

All recorded runs used Python 3.11.17, PyTorch 2.8.0+cu128, and torchvision 0.23.0+cu128. To rebuild that environment, you need the recorded package list (`pip-freeze.txt`, not in the repository) and a directory `<wheel-root>` with the PyTorch and torchvision wheels. [`rebuild_audit_runtime.sh`](https://github.com/creative-graphic-design/design-generators/blob/main/models/lace/scripts/rebuild_audit_runtime.sh) checks the hashes of both wheels and fails if the rebuilt package list differs from the recorded one in an unexpected way.

The script deletes and recreates `LACE_AUDIT_VENV`, so do not point it at an environment that a running job uses.

```bash
export LACE_AUDIT_VENV="<your audit venv>"
bash models/lace/scripts/rebuild_audit_runtime.sh \
  .cache/lace/stage-evidence/23752e1d-rico25-runtime-isolated/s4-loader-evaluation/runtime/pip-freeze.txt \
  "<wheel-root>" \
  "$LACE_AUDIT_VENV" \
  .cache/lace/runtime/rebuild-23752e1d
```

Before running a stage, set these variables. The first keeps Python from writing cache files into `vendor/lace`, because the scripts stop when they find untracked files there. Choose the GPU for the stages that need one:

```bash
export PYTHONDONTWRITEBYTECODE=1
export LACE_AUDIT_VENV="<your audit venv>"
export CUDA_VISIBLE_DEVICES="<gpu>"
```

### FID Files

S4 needs the FID network from the LayoutDM project and the features it computes for the test layouts. This downloads the network and computes the features on a GPU:

```bash
export LACE_AUDIT_VENV="<your audit venv>"
export LACE_DATA_ROOT=".cache/lace/data"
export LACE_FID_ROOT=".cache/lace/fidroot-refresh-20261225"
mkdir -p "$LACE_FID_ROOT/fid" "$LACE_FID_ROOT/FIDNetV3" "$LACE_FID_ROOT/feature" .cache/lace/original
curl --fail --location --output "$LACE_FID_ROOT/fid/model.py" "https://raw.githubusercontent.com/CyberAgentAILab/layout-dm/873b5eebe4c61862e5c08a10859accf65a168dfd/src/trainer/trainer/fid/model.py"
curl --fail --location --output .cache/lace/original/layoutdm_starter.zip https://github.com/CyberAgentAILab/layout-dm/releases/download/v1.0.0/layoutdm_starter.zip
unzip -o .cache/lace/original/layoutdm_starter.zip 'download/fid_weights/FIDNetV3/*/model_best.pth.tar' -d .cache/lace/original/layoutdm-unpacked
cp -a .cache/lace/original/layoutdm-unpacked/download/fid_weights/FIDNetV3/. "$LACE_FID_ROOT/FIDNetV3/"
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="vendor/lace:$LACE_FID_ROOT" "$LACE_AUDIT_VENV/bin/python" -B - <<'PY'
import os
import pickle
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader
from fid.model import load_fidnet_v3
from util.datasets.publaynet import PubLayNetDataset
from util.datasets.rico import Rico25Dataset
from util.seq_util import sparse_to_dense

data_root = Path(os.environ["LACE_DATA_ROOT"])
fid_root = Path(os.environ["LACE_FID_ROOT"])
device = torch.device("cuda")
for dataset_name, dataset_class in (("publaynet", PubLayNetDataset), ("rico25", Rico25Dataset)):
    dataset = dataset_class(dir=str(data_root), split="test", max_seq_length=25)
    loader = DataLoader(dataset, shuffle=False, batch_size=20, num_workers=4, pin_memory=True)
    model = load_fidnet_v3(dataset, str(fid_root / "FIDNetV3"), device=device)
    features = []
    with torch.no_grad():
        for batch in loader:
            bbox, labels, padding_mask, _ = sparse_to_dense(batch)
            features.append(model.extract_features(bbox.to(device), labels.to(device), padding_mask.to(device)).cpu())
    with (fid_root / "feature" / f"fid_feat_test_{dataset_name}.pk").open("wb") as stream:
        pickle.dump(features, stream)
PY
```

S4 also reads `provenance.json`, which says where the FID network comes from. The script adds the file hashes itself, so this short file is enough:

```bash
cat > "$LACE_FID_ROOT/provenance.json" <<'JSON'
{
  "source_url": "https://github.com/CyberAgentAILab/layout-dm",
  "source_commit": "873b5eebe4c61862e5c08a10859accf65a168dfd",
  "fidnet_v3": {},
  "feature_cache": {}
}
JSON
```

Check the downloaded files against the versions used here:

```bash
sha256sum \
  .cache/lace/fidroot-refresh-20261225/fid/model.py \
  .cache/lace/original/layoutdm_starter.zip \
  .cache/lace/fidroot-refresh-20261225/FIDNetV3/publaynet-max25/model_best.pth.tar \
  .cache/lace/fidroot-refresh-20261225/FIDNetV3/rico25-max25/model_best.pth.tar
```

| File                                 | SHA-256                                                            |
| ------------------------------------ | ------------------------------------------------------------------ |
| `fid/model.py`                       | `5df4cf82a869167d8cb6ab19470e58ecf42a576c0b8ae134c424cbd8505fdced` |
| `layoutdm_starter.zip`               | `357a0b8cd305793164ae4e9da1033ac1b687bfd46a53716673b32c83280c443b` |
| `publaynet-max25/model_best.pth.tar` | `ff7208304e5c5f673ddd7cd5d73f85a0982df97a70713016f1b034a9c972d6fd` |
| `rico25-max25/model_best.pth.tar`    | `3e99f113bdea8f6e4623103bea88aff6217f322eef3deba5a787f3acd19e3296` |

### Compare 1,500 Updates

This is the second part of stage S3. It trains each system for 1,500 updates with three seeds, then compares the losses. It needs a GPU, the environment above, and `fid/model.py` from [FID Files](#fid-files), which the authors' training script imports.

```bash
export LACE_AUDIT_VENV="<your audit venv>"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTHONPATH=".cache/lace/fidroot-refresh-20261225"
script=models/lace/tests/vendor_parity/production_loss_comparison.py
for dataset in publaynet rico25; do
  output="$PWD/.cache/lace/production-loss/$dataset"
  for seed in 0 1 2; do
    for system in original package; do
      "$LACE_AUDIT_VENV/bin/python" "$script" --arm "$system" --seed "$seed" \
        --dataset "$dataset" --output-root "$output/$system-seed$seed"
    done
  done
  "$LACE_AUDIT_VENV/bin/python" "$script" --score-summaries \
    "$output"/original-seed{0,1,2}/summary.json \
    "$output"/package-seed{0,1,2}/summary.json
done
```

The last command of each round prints `"gate": "pass"` when the comparison passes. `objective_updates_differ_by_seed` counts the updates with different losses; it was 0 for every seed in the recorded runs.

## Training Commands

Each command trains one model on one GPU. Replace `<gpu>` with the GPU index and `<your audit venv>` with a path for a separate Python environment, which `uv` creates if it does not exist. To use the environment from [Install](#install) instead, leave out `UV_PROJECT_ENVIRONMENT="$LACE_AUDIT_VENV"`.

PubLayNet, 61,700 updates:

```bash
export LACE_AUDIT_VENV="<your audit venv>"
CUDA_VISIBLE_DEVICES="<gpu>" UV_FROZEN=1 UV_PROJECT_ENVIRONMENT="$LACE_AUDIT_VENV" \
  uv run --package lace --extra training traingen fit \
  --config models/lace/configs/training/lace_publaynet.yaml \
  --trainer.devices=1
```

RICO25, 70,050 updates:

```bash
export LACE_AUDIT_VENV="<your audit venv>"
CUDA_VISIBLE_DEVICES="<gpu>" UV_FROZEN=1 UV_PROJECT_ENVIRONMENT="$LACE_AUDIT_VENV" \
  uv run --package lace --extra training traingen fit \
  --config models/lace/configs/training/lace_rico25.yaml \
  --trainer.devices=1
```

The checkpoint of the last epoch is saved under `lightning_logs/version_<n>/checkpoints/`. It is a Lightning checkpoint. `convert_checkpoint.py` accepts only the authors' weight format, so this package has no command yet that turns a trained checkpoint into a `LacePipeline`.

To run the tests of this package:

```bash
scripts/run_member_tests.sh models/lace
```

The test that compares one denoiser call with the original code runs only when the authors' checkpoints are in `.cache/lace/original/model/`. Otherwise it is skipped.
