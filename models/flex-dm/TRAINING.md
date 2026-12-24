# Flex-DM Training

Training Flex-DM with this package gives final scores that agree with the original code on all 15 RICO metrics and on 16 of 19 Crello metrics. Flex-DM fills in hidden parts of a design, such as an element's position, type, or image; RICO contains mobile app screens, and Crello contains graphic design templates.

Both implementations were trained on the original preprocessed data with the same three seed numbers. Training has two stages: pretraining (IMP) and final fine-tuning (EXP-FT). Only the fine-tuned models are judged. A metric agrees when `|mean package - mean original| <= 2 × pooled sample SD` over the three seeds; for Crello, the two seed ranges must also overlap. This rule was fixed before the runs and is recorded in [issue #564](https://github.com/creative-graphic-design/design-generators/issues/564). It checks for differences larger than seed-to-seed variation and does not prove that the implementations are equivalent.

- **RICO:** all 15 metrics agree, so the full-training comparison (S5) is reported as `s5-practical-reproduction`.
- **Crello:** 16 of 19 metrics agree, so it is not claimed as reproduced. The package is 0.00017 lower on `img.image_embedding` and 0.00031 higher on `txt.text_embedding`; `elem.opacity` differs by 0.00001 only because the original evaluator prints four decimals.

Run package commands from the repository root. Keep training, converted checkpoints, and evaluation outputs under `.cache/flex-dm/`; original trainer arguments below come from the per-run manifests.

## Install

Install the package training and pinned TensorFlow reference dependencies with `uv sync --package flex-dm --extra training --extra vendor-tf`.

## Data

Both implementations use the original preprocessed Flex-DM TFRecord archives and their extracted files, not the similarly named Hugging Face datasets. The configured data roots are `.cache/flex-dm/original/data/rico/rico` and `.cache/flex-dm/original/data/crello/crello`; source and extraction records are in [issue #564](https://github.com/creative-graphic-design/design-generators/issues/564).

| Dataset | Training source                       | Package data root                            | Test layouts per evaluation seed |
| ------- | ------------------------------------- | -------------------------------------------- | -------------------------------: |
| RICO    | Original Flex-DM preprocessed archive | `.cache/flex-dm/original/data/rico/rico`     |                            5,674 |
| Crello  | Original Flex-DM preprocessed archive | `.cache/flex-dm/original/data/crello/crello` |                            2,248 |

## Configs

The checked-in recipes live in `models/flex-dm/configs/training/` and each runs 500 epochs with validation every 10 epochs and batch size 256.

| Config                       | Dataset | Stage  | Recipe                                                                          |
| ---------------------------- | ------- | ------ | ------------------------------------------------------------------------------- |
| `flex_dm_rico_imp.yaml`      | RICO    | IMP    | Random masking; no initializer checkpoint.                                      |
| `flex_dm_rico_exp_ft.yaml`   | RICO    | EXP-FT | `elem_pos_attr` masking; initialized from the matching IMP `best.ckpt`.         |
| `flex_dm_crello_imp.yaml`    | Crello  | IMP    | Random masking; no initializer checkpoint.                                      |
| `flex_dm_crello_exp_ft.yaml` | Crello  | EXP-FT | `elem_pos_attr_img_txt` masking; initialized from the matching IMP `best.ckpt`. |

## Scheduler and Recipe Notes

Optimizer settings match the released run: Keras Adam with learning rate `1e-4`, beta values `0.9` and `0.999`, epsilon `1e-7`, per-parameter clip norm `1.0`, L2 coefficient `1e-2`, and dropout `0.1`. The run uses a fixed learning rate without a scheduler; runtime beta2 is `0.999`, while the paper describes `0.99`.

Training uses full-precision arithmetic and eight data-loader workers; the original TensorFlow input pipeline uses parallel reads, maps, and prefetch. Each EXP-FT run starts from the matching system's same-seed IMP `best.ckpt`, and each evaluator compares the selected validation-best checkpoint rather than substituting the final checkpoint.

The checkpoint-smoke rule permits only the checked-in config and its listed trainer bounds. The four smokes before S5 on 2026-12-06 added `--data.init_args.num_workers=8`, outside the allowed list but matching the S5 data-loader worker count; this is a deviation from the smoke rule and no amendment covers it. After S5, one GPU job ran the exact protocol form at source `9fdab9d` for four configs, all of which exited successfully on 2026-12-24; those commands are recorded as later checks, not as pre-S5 events.

## Seed Policy

The evaluation seed is `0`. Only EXP-FT metrics qualify for a reproduction claim; the threshold is a bounded comparison, not an equivalence test.

## Validation Stages

| Stage | Reader question                                                                                   | Flex-DM evidence                                                                                                                                                                    |
| ----- | ------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| S0    | Did the resolved configs, original runtime branches, initialized state, and model topology match? | Static configuration, original branches, initialization, and topology were checked for both datasets.                                                                               |
| S1    | Did both systems process a matched batch and produce comparable inputs, outputs, and losses?      | Fixed-batch inputs, outputs, loss components, and total loss were compared; remaining differences are described with the short-training results.                                    |
| S2    | Did the package trainer apply the expected optimizer update?                                      | Gradients, clipping, Keras Adam state, and parameter updates were compared; measured update differences remain documented.                                                          |
| S3    | Did short training and the production loss path stay within their recorded envelopes?             | In 300-step lockstep training, differences between the systems stayed within the range caused by rounding-size perturbations on both datasets. RICO passed its three-seed production loss envelope, while Crello's three-seed failure remains beside its preregistered six-seed pass. |
| S4    | Did both systems consume the same deterministic train, validation, and test stream?               | Deterministic stream checks passed for both datasets, and current-source stream hashes were rechecked.                                                                              |
| S5    | How closely did the selected full-run checkpoints match on held-out metrics?                      | RICO EXP-FT met the rule on 15/15 metrics; Crello EXP-FT met it on 16/19.                                                                                                           |

## Stage Evidence

The stage records and checkpoint smoke commands below are generated from `models/flex-dm/training-evidence.yaml`.

### RICO stage evidence

<!-- training-stage-evidence:generated:start -->

| Stage | Status   | Command                                                                                                                                                                                                                                                                                                                                                            | Checkpoint Smoke Command                                                                                                                                                                                  | Full-run Config                                            | Artifact                                                                                                                                                                                             | Result                                                                                                                                                                                                                                                                                                                 | Checkpoint Path                                                                 | Checkpoint SHA-256                                                 |
| ----- | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| S0    | complete | `PARITY_REQUIRE=1 uv run --package flex-dm --extra training --extra vendor-tf pytest models/flex-dm/tests/vendor_parity/test_flex_dm_training_s0.py -q`                                                                                                                                                                                                            | not required                                                                                                                                                                                              | not required                                               | `https://github.com/creative-graphic-design/design-generators/issues/564`                                                                                                                            | Static configuration, resolved original branches, initialization, and topology were recorded for both datasets.                                                                                                                                                                                                        | not required                                                                    | not required                                                       |
| S1    | complete | `PARITY_REQUIRE=1 uv run --package flex-dm --extra training --extra vendor-tf pytest models/flex-dm/tests/vendor_parity/test_flex_dm_training_s1.py -q`                                                                                                                                                                                                            | not required                                                                                                                                                                                              | not required                                               | `https://github.com/creative-graphic-design/design-generators/issues/564`                                                                                                                            | Fixed-batch inputs, outputs, loss components, and total loss were compared; remaining differences are described with the short-training results.                                                                                                                                                                       | not required                                                                    | not required                                                       |
| S2    | complete | `PARITY_REQUIRE=1 uv run --package flex-dm --extra training --extra vendor-tf pytest models/flex-dm/tests/vendor_parity/test_flex_dm_training_s2.py -q`                                                                                                                                                                                                            | not required                                                                                                                                                                                              | not required                                               | `https://github.com/creative-graphic-design/design-generators/issues/564`                                                                                                                            | Gradients, clipping, Keras Adam state, and parameter updates were compared; measured update differences are described with the short-training results.                                                                                                                                                                 | not required                                                                    | not required                                                       |
| S3    | complete | `PARITY_REQUIRE=1 NVIDIA_TF32_OVERRIDE=0 TF_DETERMINISTIC_OPS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 uv run --no-sync --package flex-dm --extra training --extra vendor-tf --group dev --locked python -m vendor_parity.run_flex_dm_s3_probe --mode run --phase lockstep --steps 300 --seed 0 --max-seconds 20700 --dataset rico --output-dir <fresh-output-directory>` | `traingen fit --config models/flex-dm/configs/training/flex_dm_rico_exp_ft.yaml --trainer.max_epochs=1 --trainer.limit_train_batches=2 --trainer.limit_val_batches=2 --trainer.check_val_every_n_epoch=1` | not required                                               | `https://github.com/creative-graphic-design/design-generators/issues/564#issuecomment-7442102955`; `https://github.com/creative-graphic-design/design-generators/issues/564#issuecomment-7521904839` | Real-scale lockstep attribution passed for RICO, and the run was confirmed on the requested GPU. Its three-seed production-path loss envelope passed. The 2026-12-06 pre-S5 checkpoint smoke included the extra --data.init_args.num_workers=8 override; the exact listed smoke ran after S5 on 2026-12-24 without it. | `.cache/flex-dm/s5/smoke-exact-20261224/runs/rico/exp_ft/checkpoints/best.ckpt` | `2c10a0b2b66c141ccb5d0181c7d91c148d67fc46515ed93153dcb86647516d62` |
| S4    | complete | `python models/flex-dm/tests/vendor_parity/capture_flex_dm_training_s4.py --dataset rico --seed <seed> --output-dir <fresh-output-directory>`                                                                                                                                                                                                                      | not required                                                                                                                                                                                              | not required                                               | `https://github.com/creative-graphic-design/design-generators/issues/564#issuecomment-7521904839`                                                                                                    | The original and package implementations produced the same deterministic train, validation, and test streams for RICO.                                                                                                                                                                                                 | not required                                                                    | not required                                                       |
| S5    | complete | `uv run --package flex-dm --extra training traingen fit --config models/flex-dm/configs/training/flex_dm_rico_exp_ft.yaml`                                                                                                                                                                                                                                         | not required                                                                                                                                                                                              | `models/flex-dm/configs/training/flex_dm_rico_exp_ft.yaml` | `.cache/flex-dm/s5/index-20261224/rico/manifest.json`; evaluation-path-parity: `.cache/flex-dm/s5-gates/s5gates-20261205T230532Z/gate4/final-5ebe99f/jobs/rico/elem/comparison.json`                 | RICO EXP-FT is within threshold for all 15 metrics. manifest launched_at=2026-12-09T14:30:47+00:00; source_commit=9fdab9d69f738826d7f4ddf85497ff3f64a3e552.                                                                                                                                                            | not required                                                                    | not required                                                       |

<!-- training-stage-evidence:generated:end -->

### Crello stage evidence

<!-- training-stage-evidence:generated:start -->

| Stage | Status   | Command                                                                                                                                                                                                                                                                                                                                                              | Checkpoint Smoke Command                                                                                                                                                                                    | Full-run Config                                              | Artifact                                                                                                                                                                                             | Result                                                                                                                                                                                                                                                                                                                                                                                                          | Checkpoint Path                                                                   | Checkpoint SHA-256                                                 |
| ----- | -------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| S0    | complete | `PARITY_REQUIRE=1 uv run --package flex-dm --extra training --extra vendor-tf pytest models/flex-dm/tests/vendor_parity/test_flex_dm_training_s0.py -q`                                                                                                                                                                                                              | not required                                                                                                                                                                                                | not required                                                 | `https://github.com/creative-graphic-design/design-generators/issues/564`                                                                                                                            | Static configuration, resolved original branches, initialization, and topology were recorded for both datasets.                                                                                                                                                                                                                                                                                                 | not required                                                                      | not required                                                       |
| S1    | complete | `PARITY_REQUIRE=1 uv run --package flex-dm --extra training --extra vendor-tf pytest models/flex-dm/tests/vendor_parity/test_flex_dm_training_s1.py -q`                                                                                                                                                                                                              | not required                                                                                                                                                                                                | not required                                                 | `https://github.com/creative-graphic-design/design-generators/issues/564`                                                                                                                            | Fixed-batch inputs, outputs, loss components, and total loss were compared; remaining differences are described with the short-training results.                                                                                                                                                                                                                                                                | not required                                                                      | not required                                                       |
| S2    | complete | `PARITY_REQUIRE=1 uv run --package flex-dm --extra training --extra vendor-tf pytest models/flex-dm/tests/vendor_parity/test_flex_dm_training_s2.py -q`                                                                                                                                                                                                              | not required                                                                                                                                                                                                | not required                                                 | `https://github.com/creative-graphic-design/design-generators/issues/564`                                                                                                                            | Gradients, clipping, Keras Adam state, and parameter updates were compared; measured update differences are described with the short-training results.                                                                                                                                                                                                                                                          | not required                                                                      | not required                                                       |
| S3    | complete | `PARITY_REQUIRE=1 NVIDIA_TF32_OVERRIDE=0 TF_DETERMINISTIC_OPS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 uv run --no-sync --package flex-dm --extra training --extra vendor-tf --group dev --locked python -m vendor_parity.run_flex_dm_s3_probe --mode run --phase lockstep --steps 300 --seed 0 --max-seconds 20700 --dataset crello --output-dir <fresh-output-directory>` | `traingen fit --config models/flex-dm/configs/training/flex_dm_crello_exp_ft.yaml --trainer.max_epochs=1 --trainer.limit_train_batches=2 --trainer.limit_val_batches=2 --trainer.check_val_every_n_epoch=1` | not required                                                 | `https://github.com/creative-graphic-design/design-generators/issues/564#issuecomment-7442102955`; `https://github.com/creative-graphic-design/design-generators/issues/564#issuecomment-7521904839` | Real-scale lockstep attribution passed for Crello, and the run was confirmed on the requested GPU. The production-path loss envelope failed for three seeds and passed for the preregistered six-seed extension; both results remain recorded. The 2026-12-06 pre-S5 checkpoint smoke included the extra --data.init_args.num_workers=8 override; the exact listed smoke ran after S5 on 2026-12-24 without it. | `.cache/flex-dm/s5/smoke-exact-20261224/runs/crello/exp_ft/checkpoints/best.ckpt` | `e7456294b538d39dde81917c9d6fd0ac75d182edb106e4a29deae8c4a7cf2666` |
| S4    | complete | `python models/flex-dm/tests/vendor_parity/capture_flex_dm_training_s4.py --dataset crello --seed <seed> --output-dir <fresh-output-directory>`                                                                                                                                                                                                                      | not required                                                                                                                                                                                                | not required                                                 | `https://github.com/creative-graphic-design/design-generators/issues/564#issuecomment-7521904839`                                                                                                    | The original and package implementations produced the same deterministic train, validation, and test streams for Crello.                                                                                                                                                                                                                                                                                        | not required                                                                      | not required                                                       |
| S5    | complete | `uv run --package flex-dm --extra training traingen fit --config models/flex-dm/configs/training/flex_dm_crello_exp_ft.yaml`                                                                                                                                                                                                                                         | not required                                                                                                                                                                                                | `models/flex-dm/configs/training/flex_dm_crello_exp_ft.yaml` | `.cache/flex-dm/s5/index-20261224/crello/manifest.json`; evaluation-path-parity: `.cache/flex-dm/s5-gates/s5gates-20261205T230532Z/gate4/final-9fdab9d/jobs/crello/elem/comparison.json`             | Crello EXP-FT is within threshold for 16 of 19 metrics. manifest launched_at=2026-12-09T02:40:19+00:00; source_commit=9fdab9d69f738826d7f4ddf85497ff3f64a3e552.                                                                                                                                                                                                                                                 | not required                                                                      | not required                                                       |

<!-- training-stage-evidence:generated:end -->

## Reproduction Results

RICO's EXP-FT package and original results meet the fixed rule on all 15 metrics and carry status `s5-practical-reproduction`. Crello meets it on 16 of 19 EXP-FT metrics and carries status `s5-partial (16/19 metrics within threshold)`; its three outlying metrics are `img.image_embedding`, `txt.text_embedding`, and `elem.opacity`. These statuses describe only final fine-tuning; pretraining is not claimed.

Evaluation-path parity passed for RICO `elem`, RICO `all_feat`, and Crello `all_feat` at source `5ebe99f`; Crello `elem` passed at source `9fdab9d`.

| Dataset            | System   | Status                                        | Seed scope             | Primary metrics                     | Loss evidence                                                        | Artifact summary                  |
| ------------------ | -------- | --------------------------------------------- | ---------------------- | ----------------------------------- | -------------------------------------------------------------------- | --------------------------------- |
| RICO ours-exp-ft   | original | `s5-practical-reproduction`                   | training seeds 0, 1, 2 | 15/15 EXP-FT metrics meet the rule. | Three-seed production loss envelope passed.                          | RICO index manifest run records   |
| RICO ours-exp-ft   | package  | `s5-practical-reproduction`                   | training seeds 0, 1, 2 | 15/15 EXP-FT metrics meet the rule. | Three-seed production loss envelope passed.                          | RICO index manifest run records   |
| Crello ours-exp-ft | original | `s5-partial (16/19 metrics within threshold)` | training seeds 0, 1, 2 | 16/19 EXP-FT metrics meet the rule. | Three-seed envelope failed; preregistered six-seed extension passed. | Crello index manifest run records |
| Crello ours-exp-ft | package  | `s5-partial (16/19 metrics within threshold)` | training seeds 0, 1, 2 | 16/19 EXP-FT metrics meet the rule. | Three-seed envelope failed; preregistered six-seed extension passed. | Crello index manifest run records |

The original evaluator prints four decimal places; the package evaluator retains full precision. The three opacity comparisons recorded outside the rule are `0.9884` for the original and `0.98839012532` for the package, with zero spread. These values explain the recorded result but do not make them passes.

### RICO EXP-FT per-metric scores

Original seed scores retain the evaluator's four printed decimals. Package seed values, means, sample standard deviations, differences, and limits are rounded to six decimals; rule outcomes use the full-precision CSV values.

| Metric             | Original seeds 0 / 1 / 2 | Original mean ± sample SD | Package seeds 0 / 1 / 2      | Package mean ± sample SD | Rule   |
| ------------------ | ------------------------ | ------------------------: | ---------------------------- | -----------------------: | ------ |
| `elem.clickable`   | 0.7604, 0.7610, 0.7605   |       0.760633 ± 0.000321 | 0.755646, 0.765527, 0.765345 |      0.762173 ± 0.005653 | within |
| `elem.height`      | 0.4491, 0.4456, 0.4429   |       0.445867 ± 0.003109 | 0.441412, 0.448338, 0.447613 |      0.445788 ± 0.003807 | within |
| `elem.icon`        | 0.8677, 0.8675, 0.8670   |       0.867400 ± 0.000361 | 0.866319, 0.867075, 0.867711 |      0.867035 ± 0.000697 | within |
| `elem.left`        | 0.3920, 0.3929, 0.3830   |       0.389300 ± 0.005474 | 0.385879, 0.396455, 0.394822 |      0.392385 ± 0.005694 | within |
| `elem.text_button` | 0.9561, 0.9568, 0.9566   |       0.956500 ± 0.000361 | 0.956999, 0.957080, 0.956918 |      0.956999 ± 0.000081 | within |
| `elem.top`         | 0.1928, 0.1928, 0.1901   |       0.191900 ± 0.001559 | 0.191603, 0.189587, 0.197431 |      0.192874 ± 0.004073 | within |
| `elem.type`        | 0.4873, 0.4794, 0.4761   |       0.480933 ± 0.005755 | 0.483394, 0.487619, 0.479866 |      0.483626 ± 0.003882 | within |
| `elem.width`       | 0.3326, 0.3266, 0.3153   |       0.324833 ± 0.008784 | 0.326040, 0.334116, 0.332322 |      0.330826 ± 0.004241 | within |
| `attr.clickable`   | 0.9435, 0.9416, 0.9422   |       0.942433 ± 0.000971 | 0.942652, 0.943277, 0.942622 |      0.942850 ± 0.000370 | within |
| `attr.icon`        | 0.9285, 0.9276, 0.9244   |       0.926833 ± 0.002155 | 0.925502, 0.927922, 0.926914 |      0.926779 ± 0.001215 | within |
| `attr.text_button` | 0.9660, 0.9667, 0.9664   |       0.966367 ± 0.000351 | 0.965670, 0.967505, 0.967565 |      0.966913 ± 0.001077 | within |
| `pos.height`       | 0.3160, 0.3438, 0.3778   |       0.345867 ± 0.030952 | 0.304253, 0.312440, 0.327996 |      0.314896 ± 0.012061 | within |
| `pos.left`         | 0.2750, 0.2954, 0.3033   |       0.291233 ± 0.014603 | 0.278291, 0.276073, 0.287435 |      0.280600 ± 0.006023 | within |
| `pos.top`          | 0.1215, 0.1383, 0.1504   |       0.136733 ± 0.014514 | 0.122358, 0.117348, 0.118497 |      0.119401 ± 0.002625 | within |
| `pos.width`        | 0.1983, 0.2122, 0.2037   |       0.204733 ± 0.007007 | 0.199054, 0.205981, 0.198459 |      0.201165 ± 0.004181 | within |

### Crello EXP-FT per-metric scores

| Metric                 | Original seeds 0 / 1 / 2 | Original mean ± sample SD | Package seeds 0 / 1 / 2      | Package mean ± sample SD | Rule    |
| ---------------------- | ------------------------ | ------------------------: | ---------------------------- | -----------------------: | ------- |
| `elem.color`           | 0.5337, 0.5492, 0.5173   |       0.533400 ± 0.015952 | 0.535927, 0.536662, 0.544415 |      0.539001 ± 0.004703 | within  |
| `elem.font_family`     | 0.3761, 0.3881, 0.3825   |       0.382233 ± 0.006004 | 0.385643, 0.382144, 0.388506 |      0.385431 ± 0.003186 | within  |
| `elem.height`          | 0.2156, 0.2118, 0.2123   |       0.213233 ± 0.002065 | 0.210570, 0.212373, 0.209648 |      0.210864 ± 0.001386 | within  |
| `elem.image_embedding` | 0.9440, 0.9442, 0.9437   |       0.943967 ± 0.000252 | 0.944790, 0.944088, 0.943134 |      0.944004 ± 0.000831 | within  |
| `elem.left`            | 0.1652, 0.1671, 0.1666   |       0.166300 ± 0.000985 | 0.165640, 0.167107, 0.165346 |      0.166031 ± 0.000943 | within  |
| `elem.opacity`         | 0.9884, 0.9884, 0.9884   |       0.988400 ± 0.000000 | 0.988390, 0.988390, 0.988390 |      0.988390 ± 0.000000 | outside |
| `elem.text_embedding`  | 0.9501, 0.9498, 0.9492   |       0.949700 ± 0.000458 | 0.950282, 0.949956, 0.950178 |      0.950139 ± 0.000167 | within  |
| `elem.top`             | 0.1606, 0.1615, 0.1614   |       0.161167 ± 0.000493 | 0.161616, 0.159604, 0.160107 |      0.160443 ± 0.001047 | within  |
| `elem.type`            | 0.6212, 0.6198, 0.6215   |       0.620833 ± 0.000907 | 0.623874, 0.623454, 0.612222 |      0.619850 ± 0.006609 | within  |
| `elem.width`           | 0.1244, 0.1270, 0.1279   |       0.126433 ± 0.001818 | 0.121338, 0.125990, 0.123308 |      0.123545 ± 0.002335 | within  |
| `attr.color`           | 0.5922, 0.5783, 0.5829   |       0.584467 ± 0.007081 | 0.577435, 0.579807, 0.580844 |      0.579362 ± 0.001748 | within  |
| `attr.font_family`     | 0.4650, 0.4872, 0.4803   |       0.477500 ± 0.011362 | 0.485739, 0.481391, 0.473863 |      0.480331 ± 0.006008 | within  |
| `attr.opacity`         | 0.9889, 0.9891, 0.9886   |       0.988867 ± 0.000252 | 0.988851, 0.988935, 0.989312 |      0.989033 ± 0.000246 | within  |
| `img.image_embedding`  | 0.9501, 0.9502, 0.9502   |       0.950167 ± 0.000058 | 0.950015, 0.950009, 0.949967 |      0.949997 ± 0.000026 | outside |
| `pos.height`           | 0.3188, 0.3201, 0.3199   |       0.319600 ± 0.000700 | 0.324196, 0.319879, 0.319628 |      0.321234 ± 0.002568 | within  |
| `pos.left`             | 0.2004, 0.2014, 0.2033   |       0.201700 ± 0.001473 | 0.201853, 0.202230, 0.202775 |      0.202286 ± 0.000464 | within  |
| `pos.top`              | 0.1910, 0.1943, 0.1899   |       0.191733 ± 0.002290 | 0.191332, 0.192045, 0.193093 |      0.192157 ± 0.000885 | within  |
| `pos.width`            | 0.1879, 0.1914, 0.1926   |       0.190633 ± 0.002442 | 0.193512, 0.194979, 0.192213 |      0.193568 ± 0.001384 | within  |
| `txt.text_embedding`   | 0.9538, 0.9534, 0.9535   |       0.953567 ± 0.000208 | 0.953821, 0.953920, 0.953887 |      0.953876 ± 0.000050 | outside |

### IMP intermediate results

IMP is unclaimed. RICO met the rule on 14/15 metrics; Crello met it on 16/19. Thus 30/34 IMP metrics met the rule. The four IMP exceptions remain recorded alongside three EXP-FT exceptions, leaving 61/68 metrics within threshold overall.

| Dataset | Metric         | Original mean | Package mean | Absolute difference |    Limit | Recorded result                                                       |
| ------- | -------------- | ------------: | -----------: | ------------------: | -------: | --------------------------------------------------------------------- |
| RICO    | `elem.type`    |      0.388800 |     0.398001 |            0.009201 | 0.006321 | outside; numeric threshold failed                                     |
| Crello  | `elem.opacity` |      0.988400 |     0.988390 |            0.000010 | 0.000000 | outside; numeric threshold failed                                     |
| Crello  | `attr.opacity` |      0.988400 |     0.988390 |            0.000010 | 0.000000 | outside; numeric threshold failed                                     |
| Crello  | `pos.width`    |      0.151867 |     0.144865 |            0.007002 | 0.007190 | outside; seed ranges do not overlap although numeric threshold passed |

### EXP-FT metrics outside the rule

| Dataset | Metric                | Absolute difference |    Limit | Recorded result                   |
| ------- | --------------------- | ------------------: | -------: | --------------------------------- |
| Crello  | `elem.opacity`        |            0.000010 | 0.000000 | outside; numeric threshold failed |
| Crello  | `img.image_embedding` |            0.000170 | 0.000090 | outside; numeric threshold failed |
| Crello  | `txt.text_embedding`  |            0.000309 | 0.000303 | outside; numeric threshold failed |

### RICO IMP `elem.type` diagnostic

Three new package runs with the S5 seeds and configuration scored `0.3922` at their selected checkpoints. Across epochs 250–500, package runs generating their own inputs and package runs replaying the original inputs both averaged `0.3867`. The 95% interval for their difference was `-0.0046` to `+0.0046`; the original seed-1 run scored `0.3885`.

No implementation difference was detected in this diagnostic. Intermediate original checkpoints are available only for seed 1, and an effect smaller than the interval may remain hidden; these runs diagnose the S5 result and do not replace it.

### Comparison Scope

Comparison Scope lists each evaluator and checkpoint rule as recorded in its dataset index manifest; `RUN_DIR` stands for the run directory.

| Dataset            | System   | Evaluator                                                                                                                                                                                                                             | Test split                              | Checkpoint-selection rule                                                                                                          | Sample count                      |
| ------------------ | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- |
| RICO ours-exp-ft   | package  | `flex-dm-evaluate --checkpoint RUN_DIR/package-cli-run/evaluation-model --asset-dir .cache/flex-dm/original --dataset-name rico --task-mode elem --batch-size 1 --device cuda; repeated with --task-mode all_feat --batch-size 256`   | Original preprocessed RICO test split   | `best.ckpt with the maximum val_total_score, validated every 10 epochs over 500 epochs; the final checkpoint is never substituted` | 5,674 layouts per evaluation seed |
| RICO ours-exp-ft   | original | `vendor/flex-dm/eval.py --job-dir RUN_DIR/original-cli-run --model mfp --num_iter 1 --task_mode elem --batch_size 1; repeated with --task_mode all_feat --batch_size 256`                                                             | Original preprocessed RICO test split   | `best.ckpt with the maximum val_total_score, validated every 10 epochs over 500 epochs; the final checkpoint is never substituted` | 5,674 layouts per evaluation seed |
| Crello ours-exp-ft | package  | `flex-dm-evaluate --checkpoint RUN_DIR/package-cli-run/evaluation-model --asset-dir .cache/flex-dm/original --dataset-name crello --task-mode elem --batch-size 1 --device cuda; repeated with --task-mode all_feat --batch-size 256` | Original preprocessed Crello test split | `best.ckpt with the maximum val_total_score, validated every 10 epochs over 500 epochs; the final checkpoint is never substituted` | 2,248 layouts per evaluation seed |
| Crello ours-exp-ft | original | `vendor/flex-dm/eval.py --job-dir RUN_DIR/original-cli-run --model mfp --num_iter 1 --task_mode elem --batch_size 1; repeated with --task_mode all_feat --batch_size 256`                                                             | Original preprocessed Crello test split | `best.ckpt with the maximum val_total_score, validated every 10 epochs over 500 epochs; the final checkpoint is never substituted` | 2,248 layouts per evaluation seed |

S5 ran `vendor/flex-dm/eval.py` through `.cache/flex-dm/s5/s5prep-20261206T1253JST/tools/s5_entrypoint_attempt3.py` for `elem` and `s5_entrypoint.py` for `all_feat`; both wrappers disabled and asserted disabled TF32. For `elem`, the launcher maps an unset original-evaluator group to the `elem` group before calling the original evaluator.

The launch manifests recorded before S5 evaluation that loading Lightning checkpoints directly in the evaluator was unverified. The export command added in [pull request #704](https://github.com/creative-graphic-design/design-generators/pull/704) closed that issue before evaluation; a later comparison found zero differing tensors across all 12 evaluated exports.

## Regeneration Metadata

The dataset index manifests were assembled after their runs; each manifest's `runs` list points to the original per-run launch records.

The completed RICO original EXP-FT runs are those listed under `runs` in the RICO index manifest; an earlier interrupted set of the same runs is not evidence.

## Training Commands

The original TensorFlow training source is the `vendor/flex-dm` submodule pinned at commit `f2bcc9f`; the following RICO commands are its manifest-recorded `inner_production_argv`, generalized to `<seed>`. S5 ran those arguments through the launcher recorded in each per-run manifest.

```bash
python -m mfp --dataset_name rico --data_dir .cache/flex-dm/original/data/rico/rico --job-dir .cache/flex-dm/s5/s5prep-20261206T1253JST/runs/rico/original/imp/seed-<seed>/original-cli-run --seed <seed> --batch_size 256 --masking_method random --num_epochs 500 --validation_freq 10 --latent_dim 256 --num_blocks 4 --arch_type oneshot --block_type deepsvg --l2 0.01 --dropout 0.1 --seq_type default --input_dtype set --learning_rate 0.0001 --verbose 0
python -m mfp --dataset_name rico --data_dir .cache/flex-dm/original/data/rico/rico --job-dir .cache/flex-dm/s5/s5prep-20261206T1253JST/runs/rico/original/exp_ft/seed-<seed>/original-cli-run --seed <seed> --batch_size 256 --masking_method elem_pos_attr --num_epochs 500 --validation_freq 10 --latent_dim 256 --num_blocks 4 --arch_type oneshot --block_type deepsvg --l2 0.01 --dropout 0.1 --seq_type default --input_dtype set --learning_rate 0.0001 --weights .cache/flex-dm/s5/s5prep-20261206T1253JST/runs/rico/original/imp/seed-<seed>/original-cli-run/checkpoints/best.ckpt --verbose 0
```

For Crello, substitute `crello` for `rico` in the dataset name and data/run paths; EXP-FT uses `--masking_method elem_pos_attr_img_txt` instead of `elem_pos_attr`, while IMP keeps `random`.

Run IMP before EXP-FT for each dataset and matched seed; EXP-FT configs load their corresponding IMP `best.ckpt`.

```bash
for DATASET in rico crello; do
  for SEED in 0 1 2; do
    uv run --package flex-dm --extra training traingen fit --config "models/flex-dm/configs/training/flex_dm_${DATASET}_imp.yaml" --seed_everything="${SEED}" --trainer.accelerator=cuda --trainer.devices=1 --trainer.max_epochs=500 --trainer.check_val_every_n_epoch=10 --data.init_args.num_workers=8 --trainer.default_root_dir=".cache/flex-dm/runs/${DATASET}/imp/seed-${SEED}"
    uv run --package flex-dm --extra training traingen fit --config "models/flex-dm/configs/training/flex_dm_${DATASET}_exp_ft.yaml" --seed_everything="${SEED}" --trainer.accelerator=cuda --trainer.devices=1 --trainer.max_epochs=500 --trainer.check_val_every_n_epoch=10 --data.init_args.num_workers=8 --trainer.default_root_dir=".cache/flex-dm/runs/${DATASET}/exp_ft/seed-${SEED}" --model.init_args.initializer_checkpoint_path=".cache/flex-dm/runs/${DATASET}/imp/seed-${SEED}/checkpoints/best.ckpt"
  done
done
```

Export a trained package checkpoint for evaluation.

```bash
uv run --package flex-dm --extra training flex-dm-export-training-checkpoint --checkpoint .cache/flex-dm/runs/rico/exp_ft/seed-0/checkpoints/best.ckpt --model-config .cache/flex-dm/converted/flex-dm-rico --output-dir .cache/flex-dm/evaluation/rico/seed-0
```

Evaluate the exported package checkpoint with the original protocol.

```bash
uv run --package flex-dm --extra training flex-dm-evaluate --checkpoint .cache/flex-dm/evaluation/rico/seed-0 --asset-dir .cache/flex-dm/original --dataset-name rico --task-mode elem --batch-size 1 --device cuda
uv run --package flex-dm --extra training flex-dm-evaluate --checkpoint .cache/flex-dm/evaluation/rico/seed-0 --asset-dir .cache/flex-dm/original --dataset-name rico --task-mode all_feat --batch-size 256 --device cuda
```

Convert an original TensorFlow checkpoint with the repository's conversion script.

```bash
uv run --package flex-dm --extra convert models/flex-dm/scripts/convert_original_checkpoint.py --dataset rico --variant ours-exp-ft --asset-dir .cache/flex-dm/original --output-dir .cache/flex-dm/converted/flex-dm-rico
```

Smoke-test loading and generation from a local `from_pretrained` checkpoint.

```bash
uv run --package flex-dm models/flex-dm/scripts/smoke_from_pretrained.py --checkpoint-dir .cache/flex-dm/converted/flex-dm-rico
```
