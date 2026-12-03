---
icon: lucide/dumbbell
tags:
  - Training
  - Reproducibility
---

# DS-GAN Training

This document records the current S0–S4 reproduction boundary for DS-GAN (PosterLayout) on the approved [creative-graphic-design/PKU-PosterLayout source](https://huggingface.co/datasets/creative-graphic-design/PKU-PosterLayout). S0 passes. Fresh S1 is `FAIL` under the pre-declared separate-process envelope rule. S2 is unstable at the gate boundary under the declared rule (1 of 2 fresh runs PASS). Natural S3 is `FAIL` with the cause not localized, despite identical batch streams at all 300 steps. Synchronized S3 is `FAIL under the declared rule; rule not applicable as implemented (one in-process self pair per step; lower bound); not localized to an op`: its cited round-5 trace first fails at step 2, and its gradients and optimizer state first fail at step 3. S4 passes its stated loader and evaluation checks. No S5 trained-checkpoint reproduction claim is made; it is `not-yet-run (https://github.com/creative-graphic-design/design-generators/issues/425)`.

Run commands from the repository root. Generated data, logs, checkpoints, converted pipelines, and staged evidence stay under `.cache/ds-gan/` and are not committed.

## Install

The package declares its training dependencies in the `training` extra. The vendor parity dependencies are in the `vendor` extra. The repository lockfile is used frozen after the deliberate lock update that added the training extra.

```bash
UV_FROZEN=1 uv sync --all-packages --frozen
UV_FROZEN=1 uv sync --package ds-gan --extra training --extra vendor --frozen
CUDA_VISIBLE_DEVICES="" UV_FROZEN=1 uv run --package ds-gan --extra training --extra vendor pytest models/ds-gan/tests -q
```

The audited CUDA runtime was created with Python 3.11.15, Torch `2.8.0+cu128`, and torchvision `0.23.0+cu128`. Each evidence stage writes a freeze beside its own record, such as `.cache/ds-gan/stage-evidence/round-5/s1-forward-loss/run.pip-freeze.txt`; no shared mutable freeze file is used. The round-5 freeze checksum is listed below. The evidence records synthesized venv-command provenance; the creating shell command was not captured. The wheel direct URLs and distributions are recorded in the stage `run.json` files.

| File                                                         | SHA-256                                                            |
| ------------------------------------------------------------ | ------------------------------------------------------------------ |
| `.cache/ds-gan/stage-evidence/round-5/**/run.pip-freeze.txt` | `02a1f7cfdb058ce8bfd5134c4860ea98d6385c0abf9c6e1a38804f7ee6c3346b` |

Create and populate that audited runtime with the documented commands below. Do not install `pip` into the audited venv, and do not set an evidence freeze hash from an environment variable.

```bash
export DS_GAN_AUDIT_VENV=.cache/ds-gan/runtime/audit-cu128
UV_FROZEN=1 uv venv --python 3.11 "$DS_GAN_AUDIT_VENV"
UV_FROZEN=1 uv export --frozen --package ds-gan --extra training --extra vendor --format requirements-txt --output-file .cache/ds-gan/runtime/locked-requirements.txt
UV_FROZEN=1 uv pip sync --python "$DS_GAN_AUDIT_VENV/bin/python" .cache/ds-gan/runtime/locked-requirements.txt
UV_FROZEN=1 uv pip install --python "$DS_GAN_AUDIT_VENV/bin/python" <torch-2.8.0+cu128-wheel>
UV_FROZEN=1 uv pip install --python "$DS_GAN_AUDIT_VENV/bin/python" <torchvision-0.23.0+cu128-wheel>
UV_FROZEN=1 uv pip install --python "$DS_GAN_AUDIT_VENV/bin/python" --no-deps --editable models/ds-gan
CUDA_VISIBLE_DEVICES="" "$DS_GAN_AUDIT_VENV/bin/python" -m pytest models/ds-gan/tests -q
```

The runtime records measure the package set at execution time with `uv pip freeze --python "$DS_GAN_AUDIT_VENV/bin/python"` into the stage-specific `run.pip-freeze.txt` files and record Torch and torchvision through package metadata and direct URLs. The released checkpoint is downloaded from the authors' [Google Drive weights folder](https://drive.google.com/drive/folders/1UYJ34BhqgYztfh5n5A4GU4nqgboPtoWS); its measured SHA-256 is listed below. The two pinned backbone downloads are:

| File                                         | SHA-256                                                            |
| -------------------------------------------- | ------------------------------------------------------------------ |
| `.cache/ds-gan/original/DS-GAN-Epoch300.pth` | `d1afdf0a4965229122f111a842a8afabaca94ef2501ad156a930193994b6bf15` |

```bash
mkdir -p .cache/ds-gan/backbones
curl -L --fail --output .cache/ds-gan/backbones/resnet50_a1_0-14fe96d1.pth https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-rsb-weights/resnet50_a1_0-14fe96d1.pth
curl -L --fail --output .cache/ds-gan/backbones/resnet18-5c106cde.pth https://download.pytorch.org/models/resnet18-5c106cde.pth
echo 14fe96d1f9fb311a60490082d2077e6e60427dcfe21839ddf934cce948f72b0f .cache/ds-gan/backbones/resnet50_a1_0-14fe96d1.pth | sha256sum -c
echo 5c106cde386e87d4033832f2996f5493238eda96ccf559d1d62760c4de0613f8 .cache/ds-gan/backbones/resnet18-5c106cde.pth | sha256sum -c
UV_FROZEN=1 uv run --package ds-gan --extra download models/ds-gan/scripts/download_original.py --output-dir .cache/ds-gan/original
echo d1afdf0a4965229122f111a842a8afabaca94ef2501ad156a930193994b6bf15 .cache/ds-gan/original/DS-GAN-Epoch300.pth | sha256sum -c
```

The ordered inference and conversion workflow is in [`REPRODUCING.md`](https://github.com/creative-graphic-design/design-generators/blob/main/models/ds-gan/REPRODUCING.md).

## Data

The approved source is [creative-graphic-design/PKU-PosterLayout](https://huggingface.co/datasets/creative-graphic-design/PKU-PosterLayout), configuration `default`, revision `af3a6fdadeaf604fec8a735fd05043e44b93879d`, with 9,974 train rows and 905 TEST rows. The source fields are mapped by the bridge manifest `.cache/ds-gan/bridge/pku_posterlayout_manifest.json` to the vendor poster, canvas, saliency maps, and annotations. The source has no missing vendor-required fields.

The bridge transforms annotations from pixel `ltrb` to normalized center `xywh`, filters the `INVALID` class, merges the two saliency maps by pixelwise maximum, resizes training inputs to 350x240, and retains the TEST canvas at 513x750. S4 re-hashes the source Arrow/metadata inputs and all bridge PNG/annotation outputs; both hash checks pass in `.cache/ds-gan/stage-evidence/round-5/s4-evaluation/run.json`.

## Configs

Training configuration is [`ds_gan_pku_posterlayout.yaml`](https://github.com/creative-graphic-design/design-generators/blob/main/models/ds-gan/configs/training/ds_gan_pku_posterlayout.yaml). It is consumed by `traingen fit`, configures the CSV logger and ModelCheckpoint callback, and supplies the non-null ResNet-50 and ResNet-18 paths pinned above. The recipe uses batch size 128, 300 epochs, 32 layout elements, generator-before-discriminator Adam updates, and epoch-stepped `MultiStepLR` schedulers.

## Scheduler and Recipe Notes

The generator and discriminator learning-rate groups are measured from the package and vendor optimizer objects in S0: generator head/backbone `8e-5`/`8e-6`, discriminator head/backbone `8e-4`/`8e-5`, Adam betas `(0.9, 0.999)`, epsilon `1e-8`, and no weight decay or AMSGrad. The schedulers have gamma `0.8`, generator milestones `0,50,100,150,200,250`, and discriminator milestones `0,25,50,75,100,125,150,175,200,225,250,275`; the measured scheduler objects and order are equal. The production config uses the same scheduler objects through `traingen fit`, and its checkpoint records two scheduler states.

The production adversarial ramp is `min(1, (epoch - 1) / 100)`. `training_step` passes `self.current_epoch + 1` into the package step, and the epoch-two regression test proves the ramp is nonzero. `loss_reconstruction` contributes to the backpropagated generator objective. The natural package run calls `Trainer.fit(..., datamodule=package_datamodule)` so the production `on_fit_start` RNG wiring executes; it does not inject a generator into `_torch_generator`. The real vendor loader consumes the global Torch RNG, while the production package data module uses a seeded `torch.Generator`; the seed-paired evidence records the pre-model and pre-loader RNG digests and the first loader sample IDs. Natural S3 records identical batch digests at all 300 steps. The synchronized harness aligns the package loader generator with the vendor global-RNG state at each epoch boundary; its 300 batch digests match before synchronization, so the batch-copy policy triggers zero times. This alignment is harness-only and is not a production DataModule change.

The natural layer uses independent seed-zero streams without per-step RNG restoration or an injected shared layout, and the synchronized diagnostic copies the vendor parameters, optimizer state, scheduler state, and RNG at every optimizer boundary ([issue 425 amendment](https://github.com/creative-graphic-design/design-generators/issues/425#issuecomment-6099781204)). The declared envelope rule applies to S1 and S2: separate-process self repeats are the like-for-like reference, with N≥12 per system; cross max must be no larger than the larger self max and cross median must be no larger than the larger self median. The rationale is the observed nondeterministic CUDA `nll_loss2d` reduction. The synchronized implementation uses one in-process self pair per step, so the declared separate-process rule is not applicable as implemented; that pair is a lower bound. Scheduler cadence, the natural loader deviation, and the evaluated data-path mapping are recorded here because the amendment changes how those checks are interpreted.

## Shared Library Changes

- `laygen.common.randomness.random_seed` draws an int64 seed from the supplied generator; `lib/laygen/tests/test_common.py::test_random_seed_matches_torch_draw_and_advances_generator` verifies both the value and generator advancement.
- The semantic-blank-lines baseline for `models/ds-gan/src/ds_gan/processing_ds_gan.py` changes its existing `block-end` count from `32` to `29` after the training-path formatting cleanup.

## Seed Policy

S0–S4 use fixed seed 0. The initial layout seed is derived from the global Torch RNG immediately after model construction, as recorded by the S4 RNG digests; it is not an independently asserted seed. Natural S3 has three independent 300-step vendor/package runs in separate processes. The synchronized layer has 300 optimizer-boundary steps and one in-process self pair per step, not N≥12 separate-process self repeats. S5 has no training-seed or evaluation-seed claim.

## Validation Stages

| Stage | Scope                                               | Purpose                                                                                                                                                                                                                                    |
| ----- | --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| S0    | Static configuration and initialized state parity   | Run the named fail-closed `test_s0_ds_gan_topology_guard` for parameter counts, state-dict maps with extra-key rejection, parameters and buffers, same-seed copied-weight forwards, optimizer/EMA/sampler, schedulers, and dataset checks. |
| S1    | Fixed-batch pre-optimizer trace parity              | Compare the real batch, derived layout, outputs, loss components, and total trace before optimizer mutation.                                                                                                                               |
| S2    | One optimizer-step parity                           | Compare gradients, optimizer state, post-step parameters, and scheduler objects, with the CUDA reduction cause proven by like-for-like self repeats.                                                                                       |
| S3    | Natural, synchronized, and production-wiring layers | Measure natural drift, re-synchronize each optimizer boundary, and run the real `traingen fit` logger/checkpoint/scheduler path.                                                                                                           |
| S4    | Deterministic loader and evaluation stream          | Re-hash the bridge inputs, compare the full TRAIN stream including order, transforms, labels, boxes, masks, and padding, compare TEST, then truncate padded inference rows before `eval.py:main` and compare predictions and metrics.      |
| S5    | Full-run statistical comparison                     | Not yet run for issue 425.                                                                                                                                                                                                                 |

## Stage Evidence

The audited commands use one selected CUDA device represented by `<gpu-index>` below. Evidence records carry the measured source commit, runtime distribution metadata, direct URLs, and freeze hash; the commands use cache-relative paths so they can be rerun on another host.

<!-- training-stage-evidence:generated:start -->
| Stage | Status   | Command                                                                                                                                                                                                | Checkpoint Smoke Command | Full-run Config | Artifact                                                                                                                                                                                                    | Result                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | Checkpoint Path | Checkpoint SHA-256 |
| ----- | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------ | --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------- | ------------------ |
| S0    | complete | `CUDA_VISIBLE_DEVICES=<gpu-index> CUBLAS_WORKSPACE_CONFIG=:4096:8 "$DS_GAN_AUDIT_VENV/bin/python" models/ds-gan/tests/vendor_parity/training_stage_evidence.py s0-static`                              | not required             | not required    | `.cache/ds-gan/stage-evidence/round-5/s0-static/run.json`                                                                                                                                                   | PASS at source commit d31f9e8f9173f81dd124334a49bad1697bf3cd03, artifact SHA-256 74945e8dbf503316f74e99b78f580e6baded8fb31b88582fba395e00ff5d1eef; the named test and all S0 gate fields pass.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | not required    | not required       |
| S1    | complete | `CUDA_VISIBLE_DEVICES=<gpu-index> CUBLAS_WORKSPACE_CONFIG=:4096:8 "$DS_GAN_AUDIT_VENV/bin/python" models/ds-gan/tests/vendor_parity/training_stage_evidence.py s1-forward-loss`                        | not required             | not required    | `.cache/ds-gan/stage-evidence/round-5/s1-forward-loss/run.json`                                                                                                                                             | FAIL: cause "shared nondeterministic nll_loss2d reduction; cross max 1.5 ULP vs self max 1 ULP under the pre-declared rule"; measured cross max 7.152557373046875E-7 versus larger self max 5.9604644775390625E-7, with medians 2.384185791015625E-7 versus 1.1920928955078125E-7; artifact SHA-256 ae1e764847b2c86a377b238e3acb67f91225232356854cb2e419eabd9afca479.                                                                                                                                                                                                                                                                                                                                                       | not required    | not required       |
| S2    | complete | `CUDA_VISIBLE_DEVICES=<gpu-index> CUBLAS_WORKSPACE_CONFIG=:4096:8 "$DS_GAN_AUDIT_VENV/bin/python" models/ds-gan/tests/vendor_parity/training_stage_evidence.py s2-optimizer-step for each fresh round` | not required             | not required    | `.cache/ds-gan/stage-evidence/round-4/s2-optimizer-step/run.json`; `.cache/ds-gan/stage-evidence/round-5/s2-optimizer-step/run.json`; `.cache/ds-gan/stage-evidence/round-5/s2-optimizer-step-attempts/`    | Round 4 at source commit f8a381d7f28fec6b629bcba3ebe1bc6f96455c97 is FAIL because optimizer-state cross median 9.167706593871117E-10 exceeded the larger self median 9.022187441587448E-10 (artifact SHA-256 9a33edb38ba96876cb254c4a4615759b5659b0922e84422597f70cc1e190c912). Round 5 at source commit d31f9e8f9173f81dd124334a49bad1697bf3cd03 is PASS (artifact SHA-256 f5a28d4cb77d9c45bc219c78d3552e02ea3fc46137fdc08d9ed7e79bd24f42b5). S2 is unstable at the gate boundary under the declared rule (1 of 2 fresh runs PASS). Round-4 raw repeats were overwritten by round 5 and are unrecoverable; only the round-4 run.json remains as evidence of that FAIL. Future rounds use per-round *-attempts directories. | not required    | not required       |
| S3    | complete | `"$DS_GAN_AUDIT_VENV/bin/python" models/ds-gan/tests/vendor_parity/training_stage_evidence.py s3-lockstep; then s3-lockstep-synchronized; then s3-production-wiring`                                   | not required             | not required    | `.cache/ds-gan/stage-evidence/round-5/s3-lockstep/run.json`; `.cache/ds-gan/stage-evidence/round-5/s3-lockstep-synchronized/run.json`; `.cache/ds-gan/stage-evidence/round-5/s3-production-wiring/run.json` | Natural is FAIL (artifact SHA-256 fc1cd77eeeadf47aad94f20bf7cf8d10dffd93f2abe880bfc1b0d5f2356f6186). The cited round-5 synchronized record is FAIL under the declared rule; rule not applicable as implemented (one in-process self pair per step; lower bound); not localized to an op. Its trace first fails at step 2, and its gradients and optimizer state first fail at step 3. The synchronized record SHA-256 is 85ece3c7d7c91b7af5f32b4bb01db04a4bc7771b250819f36254c51a3cb25191; production wiring is PASS (artifact SHA-256 9c43fc3d216351009221c37f15e11225a91bb861c7aee18b7cdfeb319d626495).                                                                                                                   | not required    | not required       |
| S4    | complete | `"$DS_GAN_AUDIT_VENV/bin/python" models/ds-gan/tests/vendor_parity/training_stage_evidence.py s4-bridge, then s4-evaluation`                                                                           | not required             | not required    | `.cache/ds-gan/stage-evidence/round-5/s4-bridge/run.json`; `.cache/ds-gan/stage-evidence/round-5/s4-evaluation/run.json`                                                                                    | Fresh current-commit bridge PASS (artifact SHA-256 36e08a52bd016daf098d332ec7cd1783781860b431cae98245f8ac4dc9f48cfa) and evaluation PASS (artifact SHA-256 6313bd21a62ca4fd95f50ea6cd28a7a37a2e8046fdbdb52f9e875d4d9198ff23); the full TRAIN and TEST stream gates and evaluator comparison are reported from those records.                                                                                                                                                                                                                                                                                                                                                                                                | not required    | not required       |
| S5    | pending  | `Not launched`                                                                                                                                                                                         | not required             | not required    | evaluation-path-parity: `.cache/ds-gan/stage-evidence/round-5/s4-evaluation/run.json`; `https://github.com/creative-graphic-design/design-generators/issues/425`                                            | not-yet-run                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | not required    | not required       |
<!-- training-stage-evidence:generated:end -->

## Reproduction Results

The covered dataset is PKU PosterLayout, with fixed staged seed 0 and 300-step S3 evidence. S0 passes. S1 is `FAIL` under the unchanged pre-declared rule because the shared nondeterministic `nll_loss2d` reduction produced a cross max of `7.152557373046875E-7` versus a larger self max of `5.9604644775390625E-7`; at loss magnitude approximately `4.75`, one float32 ULP is approximately `4.77e-7`, so this is approximately `1.5` ULP versus `1` ULP, a scale statement rather than a tolerance. S2 is unstable at the gate boundary under the declared rule (1 of 2 fresh runs PASS). Natural S3 is `FAIL` with cause not localized despite identical batch streams at all 300 steps. Synchronized S3 is `FAIL under the declared rule; rule not applicable as implemented (one in-process self pair per step; lower bound); not localized to an op`: the cited round-5 trace first fails at step 2, and its gradients and optimizer state first fail at step 3. The production-wiring layer and S4 are reported independently. Neither system has an S5 status because full-run retraining was not launched.

| Dataset                           | System   | Status                                                                                  | Seed scope                                          | Primary metrics                                                                                                                                                                                                                                                                                                     | Loss evidence                                                                                                                                                                  | Artifact summary                |
| --------------------------------- | -------- | --------------------------------------------------------------------------------------- | --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------- |
| PKU PosterLayout DS-GAN Epoch 300 | original | `not-yet-run (https://github.com/creative-graphic-design/design-generators/issues/425)` | fixed staged seed 0; three natural 300-step repeats | S4 `eval.py:main` output on 905 TEST rows: `metrics_val=0.8803807947019867`, `metrics_ove=0.02160755`, `metrics_ali=0.0046809901056436036`, `metrics_und_l=0.8307172`, `metrics_und_s=0.43483033932135734`, `metrics_uti=0.25395164914166374`, `metrics_occ=0.20991928398105858`, `metrics_rea=0.18753128338574718` | S2 vendor self/cross envelopes and the S3 natural envelope are in the cited JSON records                                                                                       | `.cache/ds-gan/stage-evidence/` |
| PKU PosterLayout DS-GAN Epoch 300 | package  | `not-yet-run (https://github.com/creative-graphic-design/design-generators/issues/425)` | fixed staged seed 0; three natural 300-step repeats | The same `eval.py:main` metrics and 905-row evaluation path; 4,832 valid predictions and 868 out-of-bounds predictions                                                                                                                                                                                              | S1 is `FAIL` because its gated `loss_ce` cross max exceeds the larger separate-process self max; S2 is unstable at the gate boundary; S3 numeric state equality is not claimed | `.cache/ds-gan/stage-evidence/` |

For S1 and S2, the single pre-declared rule is: separate-process self repeats are the like-for-like reference, with N≥12 per system; cross max absolute difference must be no larger than the larger self max, and cross median absolute difference must be no larger than the larger self median. The rationale is the shared nondeterministic CUDA `nll_loss2d` reduction. The synchronized layer is not applicable to this declared separate-process rule as implemented because it uses one in-process self pair per step, which is a lower bound. S2's elementwise gradient and parameter gates compare each cross element with the larger corresponding self envelope, with the measured Adam first-step probe retained for any outlier. S1 `loss_bbox` and `loss_giou` remain bitwise gates.

The fresh S1 artifact records gated `loss_ce` cross max/median absolute differences of `7.152557373046875E-7`/`2.384185791015625E-7`; its larger self max/median values are `5.9604644775390625E-7`/`1.1920928955078125E-7`. The cross max is therefore outside the declared max envelope, and its cross median is also above the larger self median. At loss magnitude approximately `4.75`, the cross max is approximately `1.5` float32 ULP versus `1` ULP for the self max; this is a scale statement, not a tolerance. The shared `nll_loss2d` warning is present, and `loss_bbox` and `loss_giou` remain bitwise equal. The fresh S2 artifact records 12 separate-process vendor and package repeats under the same rule.

S2 uses path B because strict deterministic mode raised at the vendor operation `loss_ce = F.cross_entropy(src_logits.transpose(1, 2), target_classes, self.empty_weight)` in `vendor/posterlayout-cvpr2023/RecLoss.py:119`, which lowers to CUDA `nll_loss2d`. The package uses `torch.nn.functional.cross_entropy` with the same implicit mean reduction. The warning is captured in `s2-optimizer-step/run.json`; production does not enable deterministic mode.

The round-5 S2 cross-system distributions have 12 paired comparisons: gradient max/median absolute differences `9.080395102500916E-9`/`4.249159246683121E-9`, optimizer-state `9.313225746154785E-10`/`4.511093720793724E-10`, post-step parameter `4.76837158203125E-7`/`2.384185791015625E-7`, and reconstruction loss `4.76837158203125E-7`/`0.0`. The round-5 first differing gradient magnitudes are `8.498318493366241E-9` and `9.080395102500916E-9`; its first differing optimizer-state magnitudes are `8.440110832452774E-10` and `9.022187441587448E-10`. The like-for-like elementwise gate reports zero gradient and parameter elements outside the combined self envelopes. Its maximum parameter probe is `generator.resnet_fpn.resnet_tilconv4.1.bias[57]`; all 24 measured gradients are positive, so no sign straddle occurred, and all 12 Adam first-step predictions have zero residual. The probe's cross gradient and self maxima are both `4.6202330850064754e-10`; the configured Adam values are `lr=8.000000000000001e-06`, `betas=(0.9, 0.999)`, and `eps=1e-08`. Because no parameter element was outside the combined self envelope, no sign-straddling exception was needed. This is the recorded mechanism, not a post-hoc tolerance. Round 4 remains reported separately as `FAIL`; round 5 is the one `PASS` among the two fresh runs.

The fresh natural S3 record contains three independent 300-step repeats per system in separate processes, with fresh per-run freeze files. Its artifact checksum is listed below; the result is `FAIL`, with identical batch streams, parameter cross max `0.10126656293869019` inside the larger self envelope `0.12920798361301422`, and optimizer-state cross max `0.00888778641819954` inside the larger self envelope `0.010661458596587181`; the cause is not localized. The cited round-5 synchronized 300-step record has identical vendor/package batch digests at all 300 steps and zero pre-synchronization loader mismatches. It is `FAIL under the declared rule; rule not applicable as implemented (one in-process self pair per step; lower bound); not localized to an op`. The trace first fails at step 2, and its gradients and optimizer state first fail at step 3.

| File                             | SHA-256                                                            |
| -------------------------------- | ------------------------------------------------------------------ |
| Fresh natural S3 record artifact | `fc1cd77eeeadf47aad94f20bf7cf8d10dffd93f2abe880bfc1b0d5f2356f6186` |

S4 compares the full deterministic TRAIN population of 9,974 rows in 78 batches. Every batch has equal order and equal `pixel_values`, `layout`, `labels`, `boxes`, and `mask` fields, with zero failed field comparisons. TEST has 905 rows in 227 batches, equal order, and three expected padded rows. The source has no validation split. The fresh bridge and evaluation artifact checksums are listed below. For evaluation, S4 preserves each raw vendor prediction file before canonical comparison and truncates the final padded inference batch from 908 raw rows to 905 TEST rows before `eval.py:main`; class-axis squeezing and pixel-scale conversion are only in-memory canonical comparisons. The two `.npz` prediction files are bitwise equal and both have 905 rows; their checksum and the captured evaluator stdout checksum are listed below. The vendor writes are isolated in `.cache/ds-gan/stage-evidence/round-5/s4-evaluation/vendor-overlay`; the bridge remains read-only and the stale `output` and `test_order.pt` paths are recorded by the bridge stage.

| File                                 | SHA-256                                                            |
| ------------------------------------ | ------------------------------------------------------------------ |
| Fresh bridge artifact                | `36e08a52bd016daf098d332ec7cd1783781860b431cae98245f8ac4dc9f48cfa` |
| Fresh evaluation artifact            | `6313bd21a62ca4fd95f50ea6cd28a7a37a2e8046fdbdb52f9e875d4d9198ff23` |
| Both `.npz` prediction files         | `d127e029cbdc7c1f7583ddcefeeb63f5744bad158a2963dd810f9807454df197` |
| Both captured evaluator stdout files | `449538f81d20bfd177e8f79811f05607b46d188e8752b2fe2765351b150c4ca1` |

### Comparison Scope

| Dataset                           | System | Evaluator                                                                    | Test split | Checkpoint-selection rule                                                                                                                                               | Sample count |
| --------------------------------- | ------ | ---------------------------------------------------------------------------- | ---------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------ |
| PKU PosterLayout DS-GAN Epoch 300 | both   | `vendor/posterlayout-cvpr2023/eval.py:main` on each system's raw predictions | TEST       | Authors' released `DS-GAN-Epoch300.pth`, SHA-256 `d1afdf0a4965229122f111a842a8afabaca94ef2501ad156a930193994b6bf15`, loaded into the vendor and converted package model | 905 layouts  |

## Regeneration Metadata

The round-5 S0, S1, S2, natural S3, synchronized S3, production-wiring S3, and S4 records are produced at source commit `d31f9e8f9173f81dd124334a49bad1697bf3cd03`. Every record has a stage- or run-specific `run.pip-freeze.txt` beside it, and all cited fresh freeze files have the checksum listed above. The vendor checkout is read-only at `44ee576471f3c06d06fc632f13e3f96d0c381847`. The approved source revision is `af3a6fdadeaf604fec8a735fd05043e44b93879d`. The final audited runtime measured in the fresh round-5 records is Python 3.11.15, Torch `2.8.0+cu128`, and torchvision `0.23.0+cu128`; its freeze checksum is listed above. The stage `run.json` files record the direct wheel URLs and backbone URLs and SHA-256 values.

The current `sha256sum` of `.cache/ds-gan/bridge/pku_posterlayout_manifest.json` is listed below. The bridge stage records that file hash, source hashes, bridge hashes, the read-only bridge, and the vendor write overlay; a local audit must recompute the file hash rather than copy an embedded self-hash field.

| File                                                  | SHA-256                                                            |
| ----------------------------------------------------- | ------------------------------------------------------------------ |
| `.cache/ds-gan/bridge/pku_posterlayout_manifest.json` | `0c4b673b302e7d37c7ac6fe305fe1a8c4397e48926cfdcb931e5f639a2cb7b69` |

## Training Commands

Run member tests and repository-local checks with the committed lockfile:

```bash
CUDA_VISIBLE_DEVICES="" uv run --locked --package ds-gan --extra training --extra vendor pytest models/ds-gan/tests -q
uv run --locked --all-packages --group docs ty check .
uv run --locked --package devharness devharness check jaxtyping-annotations
```

Run the production configuration through its consumer:

```bash
CUDA_VISIBLE_DEVICES=<gpu-index> UV_FROZEN=1 uv run --package ds-gan --extra training traingen fit --config models/ds-gan/configs/training/ds_gan_pku_posterlayout.yaml --trainer.devices=1
```

Run the ordered evidence stages after the worktree is committed and clean:

```bash
export DS_GAN_AUDIT_VENV=.cache/ds-gan/runtime/audit-cu128
export DSGAN_RESNET18_WEIGHTS=.cache/ds-gan/backbones/resnet18-5c106cde.pth
export DSGAN_RESNET50_WEIGHTS=.cache/ds-gan/backbones/resnet50_a1_0-14fe96d1.pth
CUDA_VISIBLE_DEVICES=<gpu-index> CUBLAS_WORKSPACE_CONFIG=:4096:8 "$DS_GAN_AUDIT_VENV/bin/python" models/ds-gan/tests/vendor_parity/training_stage_evidence.py s0-static
CUDA_VISIBLE_DEVICES=<gpu-index> CUBLAS_WORKSPACE_CONFIG=:4096:8 "$DS_GAN_AUDIT_VENV/bin/python" models/ds-gan/tests/vendor_parity/training_stage_evidence.py s1-forward-loss
CUDA_VISIBLE_DEVICES=<gpu-index> CUBLAS_WORKSPACE_CONFIG=:4096:8 "$DS_GAN_AUDIT_VENV/bin/python" models/ds-gan/tests/vendor_parity/training_stage_evidence.py s2-optimizer-step
CUDA_VISIBLE_DEVICES=<gpu-index> CUBLAS_WORKSPACE_CONFIG=:4096:8 "$DS_GAN_AUDIT_VENV/bin/python" models/ds-gan/tests/vendor_parity/training_stage_evidence.py s3-lockstep
CUDA_VISIBLE_DEVICES=<gpu-index> CUBLAS_WORKSPACE_CONFIG=:4096:8 "$DS_GAN_AUDIT_VENV/bin/python" models/ds-gan/tests/vendor_parity/training_stage_evidence.py s3-lockstep-synchronized
CUDA_VISIBLE_DEVICES=<gpu-index> CUBLAS_WORKSPACE_CONFIG=:4096:8 "$DS_GAN_AUDIT_VENV/bin/python" models/ds-gan/tests/vendor_parity/training_stage_evidence.py s3-production-wiring
CUDA_VISIBLE_DEVICES=<gpu-index> CUBLAS_WORKSPACE_CONFIG=:4096:8 "$DS_GAN_AUDIT_VENV/bin/python" models/ds-gan/tests/vendor_parity/training_stage_evidence.py s4-bridge
CUDA_VISIBLE_DEVICES=<gpu-index> CUBLAS_WORKSPACE_CONFIG=:4096:8 "$DS_GAN_AUDIT_VENV/bin/python" models/ds-gan/tests/vendor_parity/training_stage_evidence.py s4-evaluation
```

S5 is intentionally not included. No full-run training command, trained-checkpoint statistical claim, or S5-scale evaluation is supported by this document.
