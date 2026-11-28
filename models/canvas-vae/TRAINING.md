# CanvasVAE Training

Three 500-epoch RICO runs per system and three 500-epoch Crello runs per system completed; the three primary metrics pass for both datasets. The Crello comparison uses one 114,007 × 256 float32 cache from untrained original PixelVAE weights for both CanvasVAE systems. It does not verify package PixelVAE training or end-to-end PixelVAE-to-CanvasVAE reproduction. Earlier same-cache values are reference-only; the earlier different-cache comparison is superseded. Original seeds 0 and 1 stopped after non-finite training losses; package seed 0 logged one at epoch 346, did not stop, and completed all 500 epochs; each affected seed received one rerun. See the [training-reproduction guide](https://github.com/creative-graphic-design/design-generators/blob/main/docs/training-reproduction.md), [Calibration Results](#calibration-results), [Held-out Validation Results](#held-out-validation-results), and [Crello prior-run values](#crello-prior-run-values-reference-only).

Run commands from the repository root. Keep generated data, logs, checkpoints, converted local pipelines, and evaluation artifacts under `.cache/canvas-vae/`.

## Install

```bash
uv sync --package canvas-vae --extra training
```

Install the `vendor` extra for original-code references and training; it adds CUDA-enabled TensorFlow 2.15.1 and Apache Beam. For conversion, use the separate `convert` extra only with original TensorFlow checkpoint prefixes such as `initial.ckpt` and `final.ckpt`; it installs `tensorflow-cpu==2.15.1` without NVIDIA CUDA wheels. A Lightning `last.ckpt` converts without a TensorFlow extra. Keep `vendor` and `convert` in separate environments.

```bash
uv sync --package canvas-vae --extra training --extra vendor
```

## Data

| Dataset  | Source                                                                                                                                                                        | Config or path                                                                                                                                                                                                                                                                                                   |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `rico`   | [RICO semantic-annotation archive](https://storage.googleapis.com/crowdstf-rico-uiuc-4540/rico_dataset_v0.1/semantic_annotations.zip), MD5 `5dd3372e2d99b342958136e394d4de79` | `scripts/prepare_rico.py` writes `.cache/canvas-vae/data/rico/{train,val,test}.jsonl`, `vocabulary.json`, and `count.json`: both systems have 45,222 / 5,584 / 5,623 train/validation/test screens after content deduplication, filtering screens with more than 50 elements, and splitting by MD5 content hash. |
| `crello` | [Original Crello v1 archive](https://storage.googleapis.com/ailab-public/canvas-vae/crello-dataset-v1.zip)                                                                    | The completed comparison uses the same prepared splits and 114,007 × 256 posterior-mean cache from untrained, seed-0-initialized original PixelVAE weights; array SHA-256 `fc432517afc2732c0b1ff218e3b0064800ce3f27349b2d96777cb5b08be7ed1a`.                                                                    |

## Configs

Training configs live under `models/canvas-vae/configs/training`.

| Config                               | Dataset          | Seed mode                      | Purpose                                                                                                |
| ------------------------------------ | ---------------- | ------------------------------ | ------------------------------------------------------------------------------------------------------ |
| `canvas_vae_rico.yaml`               | `rico`           | default (`seed_everything: 0`) | Full run: 500 epochs of 45 batches of 1024, validation every 20 epochs.                                |
| `canvas_vae_rico_deterministic.yaml` | `rico`           | deterministic, dropout 0       | Bounded production-wiring run for step-level checks.                                                   |
| `canvas_vae_crello.yaml`             | `crello`         | default (`seed_everything: 0`) | Crello recipe: latent dimension 512, KL weight 32, and 500 epochs.                                     |
| `smoke.yaml`                         | prepared fixture | deterministic                  | CPU wiring smoke with a tiny model; pass `--model.init_args.data_dir` and `--data.init_args.data_dir`. |

## Crello Model Workflow

The Crello model consumes the source context fields, typed element fields, and verified 256-dimensional image embeddings. Its color head predicts three categorical channels, and conditional losses and metrics use the source type masks. The training config uses latent dimension 512 and KL weight 32, matching the original Crello command.

Prepare the full Crello splits and shared PixelVAE cache with [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/canvas-vae/REPRODUCING.md). S5 (the full-run statistical comparison) used the same 114,007 × 256 float32 cache for both CanvasVAE systems and the same 2,278-document test split. Its six selected runs and checkpoint hashes are recorded in `models/canvas-vae/tests/vendor_parity/metadata/crello_s5_fc432/results.json`.

For the planned full run, the loader uses eight workers, progress-bar updates are disabled, and trainer logs are emitted every 50 steps. The earlier parity stages retain the two-worker topology; batch size and precision stay unchanged.

```bash
uv run --package canvas-vae --extra training traingen fit --config models/canvas-vae/configs/training/canvas_vae_crello.yaml --trainer.accelerator=cpu --trainer.devices=1
uv run --package canvas-vae models/canvas-vae/scripts/convert_original_checkpoint.py --dataset crello --checkpoint .cache/canvas-vae/training-runs/crello/lightning_logs/version_0/checkpoints/best.ckpt --vocabulary .cache/canvas-vae/crello/package-run-1/vocabulary.json --output-dir .cache/canvas-vae/converted/crello-package
uv run --package canvas-vae --extra training models/canvas-vae/scripts/evaluate_crello.py --checkpoint .cache/canvas-vae/converted/crello-package --output .cache/canvas-vae/evaluation/crello-package.json
```

The evaluation script reports per-document masked reconstruction metrics on the Crello test split and prior-generation histogram scores for each requested seed. It loads only a package model directory written by `save_pretrained` or the conversion command above.

## Scheduler and Recipe Notes

The recipe follows the original trainer's effective behavior rather than generic Lightning defaults:

- Adam uses the Keras 2 update (`m += (g - m)(1 - beta1)`, epsilon `1e-7` added after `sqrt(v)` with bias correction folded into the step size) at a constant learning rate of `1e-3`.
- Every gradient tensor is clipped to norm 1.0 on its own (Keras `clipnorm`), inside `configure_gradient_clipping`. Lightning's `gradient_clip_val`, a global-norm clip, is rejected.
- For RICO, the loss is the per-field cross-entropy summed over valid elements and fields, averaged over the batch, plus 16 times the KL divergence averaged over batch and latent dimensions, plus `1e-6` times the squared norm of every dense and embedding weight. Crello uses the same reduction with KL weight 32.
- Batch normalization of the pooled encoder output uses the batch mean and biased batch variance with moving-average momentum 0.99. The unmodified TensorFlow 2.15 layer receives the `(batch, elements)` padding mask propagated from the pooled block and fails, while the original trainer was written for TensorFlow 2.3/2.4, whose batch normalization ignored masks.
- A batch-normalization compatibility control, `models/canvas-vae/scripts/compare_batch_norm_control.py`, checks that mask-free harness against the unmodified original code. It is not part of the parity suite and runs outside the workspace environment on TensorFlow 2.11.1, the last release before Keras `BatchNormalization.call` gained the `mask` argument in 2.12, so the original code runs there without edits: `uv run --no-project --python 3.10 --with "tensorflow-cpu==2.11.1" --with "numpy<2" --with pyyaml --with jaxtyping models/canvas-vae/scripts/compare_batch_norm_control.py`. It compares one training forward pass and one Adam step on the reference trace's first batch of 1,024 layouts, initial checkpoint, and posterior noise with the TensorFlow 2.15.1 trace, and writes `.cache/canvas-vae/reference/reports/batch_norm_control.json`. The forward and batch-normalization values are within the script's 1e-5 relative tolerance: the total-loss scalar (802.59094 on both sides; relative difference 0), the maximum relative difference across nine logits tensors (1.167085e-6), the moving-mean tensor (maximum relative difference 2.078424e-7), and the moving-variance tensor (relative difference 0). The script's strict check also requires every post-step model-state key to be within 1e-5, and only 44 of the 73 keys are, so after writing the report the script raises `AssertionError` as expected; full post-step model-state agreement is not claimed. The raw control report is retained with the campaign's archived evidence, and the result is summarized in the [S0–S4 evidence comment](https://github.com/creative-graphic-design/design-generators/issues/31#issuecomment-5963001129). Floating-point values in this summary are rounded to the digits shown; the raw report retains full precision.
- The control's report also contains a float64 update analysis that the script does not check against a limit. It covers all 71 matched trainable parameter tensors, including the two key-projection bias tensors omitted from the S2 relative-comparison population of 69 tensors. It compares each system's actual update with the Keras 2 Adam update recomputed in float64 (maximum per-system relative L2 error 2.7774e-5), and compares systems over the well-conditioned elements of each tensor, those where `sqrt(v) >= 100 * eps` (`eps=1e-7`, `v` is the Adam second moment; maximum relative L2 1.285e-5). The near-zero-gradient elements, those where `sqrt(v) < 100 * eps`, are 14.4967% of the elements of the 71 tensors and account for 99.999856% of their summed squared cross-system update difference.
- The shared S2/S3 float64-reference relative-L2 arbitration limit is `4.1e-3`. The synchronized direct comparison uses the recalibrated one-step raw-gradient limit of `3.5e-4` as its routing prefilter. The literal calibration formula would set this prefilter to `4.1e-3`, leaving no comparisons in the calibration set for arbitration; retaining `3.5e-4` is stricter because lowering the direct threshold can only reject more under the pass rule: a comparison passes when its direct error is at most the direct threshold or its arbitrated error is at most the shared limit. S3 data raised the shared limit to `4.1e-3`, while S2 arbitrated errors were at most `2.29e-4`. For any comparison above the direct threshold, both systems’ fp32 gradients must be within relative L2 `4.1e-3` of the same saved-state step recomputed in float64. Direct/arbitrated counts and maximum arbitration error are report-only.
- The direct one-step limits for raw gradients, per-tensor clipped gradients, first moments, and second moments are each `3.5e-4`. A comparison above its direct limit is checked against a float64 reference recomputed from the same one-step inputs; both systems’ fp32 values must each be within relative L2 `4.1e-3`. Clipped gradients and moments derive from the float64 gradient using the same per-tensor norm-1.0 clipping and Keras 2 Adam formulas. Direct/arbitrated counts and maximum arbitration error are report-only.
- For both RICO and Crello, update gates compare package and original gradients, then compare each system's update with its own float64 Keras-Adam reference. Package-vs-original updated-parameter differences are report-only for both the full vector and the well-conditioned elements; neither difference is calibrated or frozen as a limit ([decision record](https://github.com/creative-graphic-design/design-generators/issues/31#issuecomment-6099737572)).
- RICO full runs use `num_workers: 2` and one training process per GPU. The asserted CPU full-epoch worker-stream check matched all 45 batch hashes over the 45,222-record training split. GPU utilization, board power, process CPU, and finite-window throughput are report-only diagnostics.
- Training batches come from one endless stream of shuffled passes with 45 full batches per epoch, so batches straddle pass boundaries. Validation scores 6 batches from an ordered stream, wrapping 560 screens; testing scores all 5,623 screens once in 6 batches, with 503 in the final batch. S4 replays the original exported order through the production loaders and does not claim that native shuffles match across frameworks.
- RICO's training config keeps validation-best weights in `best.ckpt`; a separate unmonitored callback retains the rolling top-k checkpoint and updates `last.ckpt`. The RICO final checkpoint is epoch 499 at global step 22,500. Crello's package evaluation selects `best.ckpt`, saved by the `val/total_score` maximum top-1 callback; the unmonitored final-epoch checkpoint is not the selection rule. The [Lightning 2.6.5 callback source](https://github.com/Lightning-AI/pytorch-lightning/blob/2.6.5/src/lightning/pytorch/callbacks/model_checkpoint.py#L449-L496) documents checkpoint-save behavior.
- The GPU-bound check is waived for both Crello systems because one trainer core remained saturated after in-recipe worker and logging tuning. The selected eight-worker probe, with 50-update logging and no progress bar, took 76.7 seconds for 150 updates; median and mean GPU utilization were 1% and 27%. GPU utilization, board power, and CPU are report-only under the [issue 31 amendment](https://github.com/creative-graphic-design/design-generators/issues/31#issuecomment-6719758806).

The protocol's [Stage Rules](https://github.com/creative-graphic-design/design-generators/blob/main/docs/training-reproduction.md#stage-rules) apply only to components the training loop contains, so these rules are not applicable:

- Scheduler — not applicable: the training loop has no scheduler or warmup.
- Sampler — not applicable: the trainer has no timestep or importance sampler; `CrossEpochBatchSampler` only constructs the data stream.
- EMA — not applicable: training does not maintain exponential-moving-average weights.
- Automatic mixed precision (AMP) — not applicable: both systems run fp32.

- Run-completion gate — require a successful training exit and a valid checkpoint before conversion and evaluation. RICO package checkpoint metadata must report epoch 499 and global step 22,500. Crello package training stops after a batch with non-finite training loss. This matches the original trainer's `TerminateOnNaN` behavior. Evaluation selects validation-best `best.ckpt` for `val/total_score` in max mode. A missing top-k file, invalid metadata, missing exit record, or nonzero exit stops the run.

## Seed Policy

The original code sets no seed; `scripts/train_original.py` calls `tf.keras.utils.set_random_seed(seed)` before the unmodified trainer, and the package configs set `seed_everything`. Earlier staged checks inject the original posterior noise into the package and disable dropout on both sides, so they need no cross-framework RNG pairing. The comparison uses three training seeds per system, not seed-paired across frameworks, with random-generation evaluation seeds 0, 1, and 2. Each seed with non-finite training loss in its first run received one rerun; the completed run enters the comparison and the first run's best-checkpoint metrics remain instability evidence.

## Validation Stages

Floating-point maxima in this table are rounded to the digits shown; raw report artifacts retain full precision.

| Stage | Scope                                      | Purpose                                                                                                                                                                                                                                                                                                                                                                                                            |
| ----- | ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| S0    | Static config and initialized state parity | Parameter count, checkpoint key map, vocabularies, bin boundaries, initializers, optimizer and clipping constants, cadence, and effective-behavior facts of the original run.                                                                                                                                                                                                                                      |
| S1    | Fixed-batch pre-optimizer trace parity     | One real 1024-layout batch: encoder activations, posterior, logits, per-field losses, KL, L2, and total loss.                                                                                                                                                                                                                                                                                                      |
| S2    | One optimizer-step parity                  | Gradients, per-tensor clipped gradients, Adam moments, step count, post-step parameters, and batch-norm moving statistics.                                                                                                                                                                                                                                                                                         |
| S3    | Short deterministic multi-batch run        | The synchronized diagnostic checks 49 steps across 69 tensors, for 3,381 gradient comparisons and per-system update checks; package-vs-original update differences are report-only. The independent held-out normal-mode run passed under calibrated limits; see [Held-out Validation Results](#held-out-validation-results). Natural-trajectory loss differences and direct/arbitrated counts remain report-only. |
| S4    | Deterministic loader stream                | Record-level equality, vocabulary/lookups, and production DataModule/sampler/loader replay of exported train, validation, and test IDs, encoded fields, masks, and padding widths. The check does not equate native shuffle order across frameworks.                                                                                                                                                               |
| S5    | Full-run statistical comparison            | RICO and Crello each have three completed runs per system, and their three primary metrics pass. Crello uses a shared untrained-original PixelVAE cache; package PixelVAE training is not verified.                                                                                                                                                                                                                |

## Stage Evidence

An independent, from-scratch held-out run passed RICO S0–S4 after a fresh clone, submodule initialization, data preparation, and reference regeneration. The CPU suite reported 10 passed and 3 warnings in 3,591.26 seconds; the evidence bundle contained all 208 manifest entries. See the [held-out evidence comment](https://github.com/creative-graphic-design/design-generators/issues/31#issuecomment-6052063572). Crello CPU evidence passed S0–S3, and exact production-loader S4 replay passed for train, validation, and test using cache `fc432`.

The Crello loss envelope passed for three matched seeds and 1,501 updates per seed; batch-sequence mismatches: 0. The package summary median was 127.6308, within the expanded original bounds 125.7289–131.5136. The 300-step lockstep first exceeded the 1e-3 noise threshold at step 36; the package noise floor exceeded it at step 10, so the cross-system difference is attributed to floating-point noise. Evaluation-path parity passed on 2,278 test documents with zero categorical mismatches; receipt SHA-256 `fe4495c1944670d65cf63ddfc75ff8e9a55872c8789ffab7450e9be11ba9e1c7`.

The training code that ran seeds 1 and 2 is unchanged; the diff is the callback plus routing.

| Stage | Status | Command | Result | Artifact | Checkpoint Smoke Command | Full-run Config | Checkpoint Path | Checkpoint SHA-256 |
| ----- | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------- | --------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| S0 | complete | `PARITY_REQUIRE=1 CUDA_VISIBLE_DEVICES="" uv run --package canvas-vae --extra training --extra vendor --with pytest pytest models/canvas-vae/tests/vendor_parity -m "vendor_parity and training" -k s0 -rs` | The held-out run passed static configuration, initialized-state, and forward checks. The exact topology and key-map assertions passed; the 10-output forward maximum was 1.139062e-6 relative to each output maximum (limit 1e-5). The reference-run forward value remains historical in Calibration Results. | https://github.com/creative-graphic-design/design-generators/issues/31#issuecomment-6052063572 | not required | not required | not required | not required |
| S1 | complete | `PARITY_REQUIRE=1 CUDA_VISIBLE_DEVICES="" uv run --package canvas-vae --extra training --extra vendor --with pytest pytest models/canvas-vae/tests/vendor_parity -m "vendor_parity and training" -k s1 -rs` | The held-out run passed the fixed-batch trace. The maximum across activation/logit comparisons was 2.087399e-6 relative to tensor maxima (limit 1e-5); the maximum across 12 loss scalars was 1.617341e-7 (limit 1e-6). The reference-run values remain historical in Calibration Results. | https://github.com/creative-graphic-design/design-generators/issues/31#issuecomment-6052063572 | not required | not required | not required | not required |
| S2 | complete | `PARITY_REQUIRE=1 CUDA_VISIBLE_DEVICES="" uv run --package canvas-vae --extra training --extra vendor --with pytest pytest models/canvas-vae/tests/vendor_parity -m "vendor_parity and training" -k s2 -rs` | The held-out one-step command passed. Across four 69-tensor gradient families, maxima for raw gradient, clipped gradient, first moment, and second moment were 6.333509e-5, 6.333466e-5, 6.333450e-5, and 6.393008e-5 (limit 3.5e-4 each; 276 direct and 0 arbitrated). Adam-rule error was 2.7879995e-5 / 3.5e-4; cross-system well-conditioned update difference was 6.479192e-6 (report-only; former limit 1.6e-3); excluded-bias maximum absolute gradient was 7.178460e-8 / 1e-6. Moving-mean error was 1.553235e-7 / 1e-5; the moving-variance assertion also passed at 1e-5, with no separate maximum included in the supplied run summary. See Held-out Validation Results. | https://github.com/creative-graphic-design/design-generators/issues/31#issuecomment-6052063572 | not required | not required | not required | not required |
| S3 | complete | `PARITY_REQUIRE=1 CUDA_VISIBLE_DEVICES="" uv run --package canvas-vae --extra training --extra vendor --with pytest pytest models/canvas-vae/tests/vendor_parity -m "vendor_parity and training" -k s3 -rs` | The held-out synchronized 49-step check passed. The production-path loss envelope passed with three matched seeds and 1,501 updates per seed; package median 127.6308 is inside expanded original bounds 125.7289–131.5136. Batch-sequence mismatches: 0. | https://github.com/creative-graphic-design/design-generators/issues/31#issuecomment-6052063572; models/canvas-vae/tests/vendor_parity/metadata/crello_s5_fc432/results.json | `CUDA_VISIBLE_DEVICES="" uv run --locked --package canvas-vae --extra training traingen fit --config models/canvas-vae/configs/training/canvas_vae_crello.yaml --trainer.max_epochs=1 --trainer.limit_train_batches=2 --trainer.limit_val_batches=2 --trainer.check_val_every_n_epoch=1` | `models/canvas-vae/configs/training/canvas_vae_crello.yaml` | `.cache/canvas-vae/training-runs/crello/lightning_logs/version_1/checkpoints/best.ckpt` | `2e6c11d65f8ae5ede5f6304e2046481f9bfd297b7c74861f44feb9c5a565b378` |
| S4 | complete | `PARITY_REQUIRE=1 CUDA_VISIBLE_DEVICES="" uv run --package canvas-vae --extra training --extra vendor --with pytest pytest models/canvas-vae/tests/vendor_parity -m "vendor_parity and training" -k s4 -rs` | An earlier record-level comparison alone did not establish S4. The later independent RICO run passed exact production-loader replay on all three splits; the Crello production-loader replay is recorded in the current Crello evidence section. | https://github.com/creative-graphic-design/design-generators/issues/31#issuecomment-6052063572 | not required | not required | not required | not required |
| S5 | complete | `CUDA_VISIBLE_DEVICES="${GPU}" NVIDIA_TF32_OVERRIDE=0 UV_PROJECT_ENVIRONMENT="${ENV_DIR}" uv run --frozen --no-sync --project "${SOURCE_TREE}" --package canvas-vae --extra training traingen fit --config models/canvas-vae/configs/training/canvas_vae_crello.yaml --seed_everything="${SEED}" --trainer.accelerator=gpu --trainer.devices=1 --trainer.precision=32-true --trainer.max_epochs=500 --trainer.log_every_n_steps=50 --trainer.enable_progress_bar=false --data.init_args.num_workers=8 --trainer.default_root_dir="${OUTPUT_DIR}" --model.init_args.data_dir="${DATA_DIR}" --model.init_args.fixture_dir="${CACHE_DIR}" --data.init_args.data_dir="${DATA_DIR}" --data.init_args.fixture_dir="${CACHE_DIR}"` | S5 comparison complete; three primary metrics pass. Manifest launched_at=2026-11-08T18:40:13+09:00; source_commit=58f9338e40cacb448cb45e400d600e8a5b616c8a; package seed-0 rerun commit=330dcf0bdf109914e4d0b057f74f7e13baae2b59. | models/canvas-vae/tests/vendor_parity/metadata/crello_s5_fc432/manifest.json; evaluation-path-parity: .cache/canvas-vae/full-run/crello/evaluation_path_parity.receipt.json | not required | `models/canvas-vae/configs/training/canvas_vae_crello.yaml` | Validation-best `best.ckpt` for all six selected runs; paths in results.json | Per-run checkpoint SHA-256 values in results.json |

## Calibration Results

For gated quantities, each recalibrated numerical threshold uses `max(old_limit, upward_round_to_two_significant_figures(1.5 × maximum_observed))`. The calibration set includes the archived reference run, earlier independent reruns for the stages they completed, and new independent from-scratch calibration runs 1, 3, and 4. New calibration run 2's numeric reports were not retained and no values from it were used. The three retained new reports record an Intel Xeon CPU at 2.20 GHz with AVX-512 absent. Values below are historical calibration measurements; the independent held-out normal-mode results and maxima are recorded in [Held-out Validation Results](#held-out-validation-results).

| Quantity                             | Population, unit, and gate status                                                                                                                    | Old limit | Maximum observed and run                                                                  | New limit                               |
| ------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------- | --------- | ----------------------------------------------------------------------------------------- | --------------------------------------- |
| S0 output forward                    | 10 outputs from one 1,024-layout batch per run; maximum relative-to-max difference; asserted                                                         | 1e-5      | 1.266045e-6; reference run                                                                | 1e-5                                    |
| S1 activations and logits            | One exact encoder-context tensor and 14 relative-to-max comparisons from one 1,024-layout batch per run; asserted                                    | 1e-5      | 2.916977e-6; independent rerun 1                                                          | 1e-5                                    |
| S1 scalar losses                     | 12 scalars from one 1,024-layout batch per run; maximum relative-to-max difference; asserted                                                         | 1e-6      | 1.684800e-7; independent rerun 3                                                          | 1e-6                                    |
| S2 raw gradients                     | 69 trainable tensors per one-step run; relative L2; asserted direct comparison                                                                       | 1.8e-4    | 2.278771e-4; calibration run 1                                                            | 3.5e-4                                  |
| S2 clipped gradients                 | 69 trainable tensors per one-step run; relative L2; asserted direct comparison                                                                       | 1.8e-4    | 2.277752e-4; calibration run 1                                                            | 3.5e-4                                  |
| S2 first Adam moments                | 69 trainable tensors per one-step run; relative L2; asserted direct comparison                                                                       | 1.8e-4    | 2.277754e-4; calibration run 1                                                            | 3.5e-4                                  |
| S2 second Adam moments               | 69 trainable tensors per one-step run; relative L2; asserted direct comparison                                                                       | 2e-4      | 2.301702e-4; independent rerun 2                                                          | 3.5e-4                                  |
| S2 Adam update rule                  | 69 tensor updates, checked for each system; relative L2; asserted                                                                                    | 3.5e-4    | 2.829523e-5; independent rerun 1                                                          | 3.5e-4                                  |
| S2 well-conditioned update           | 69 tensor updates; cross-system relative L2 on elements where `sqrt(v) >= 1e-5`; report-only                                                         | 1.6e-3    | 2.623599e-5; independent rerun 2                                                          | none                                    |
| S2 excluded-bias gradient            | Two key-projection bias tensors × two systems; maximum absolute gradient; asserted                                                                   | 1e-6      | 6.600749e-8; reference run                                                                | 1e-6                                    |
| S2 batch-normalization statistics    | Moving mean and variance, 256 values each; maximum relative-to-max difference; asserted                                                              | 1e-5      | 2.608958e-7; calibration run 1                                                            | 1e-5                                    |
| Shared S2/S3 float64 arbitration     | Only comparisons exceeding the pre-calibration direct limit; both systems compared with the same float64 step; relative L2; asserted secondary check | 2.7e-3    | 2.696621e-3; calibration run 1                                                            | 4.1e-3                                  |
| S3 synchronized total loss           | 49 scalar comparisons per complete synchronized run; relative difference; asserted                                                                   | 1e-6      | 7.353933e-7; calibration run 3                                                            | 1.2e-6                                  |
| S3 direct-gradient routing prefilter | 3,381 cross-system gradient comparisons per complete run; relative L2; asserted routing branch                                                       | 1.8e-4    | 2.702790e-3; calibration run 1 (observed maximum, not used to recalibrate this threshold) | 3.5e-4, inherited from S2 raw gradients |
| S3 Adam update rule                  | 3,381 tensor updates, checked for each system; relative L2; asserted                                                                                 | 3.5e-4    | 3.350313e-4; independent rerun 3                                                          | 5.1e-4                                  |
| S3 well-conditioned update           | 3,381 tensor updates; cross-system relative L2 on elements where `sqrt(v) >= 1e-5`; report-only                                                      | 1.6e-3    | 4.037209e-3; calibration run 1                                                            | none                                    |
| S3 running variance                  | 49 comparisons of 256 values per complete synchronized run; maximum relative-to-max difference; asserted                                             | 1e-5      | 8.221208e-8; independent rerun 3                                                          | 1e-5                                    |
| S2 learning-rate comparison          | One-step package vs original learning rate; relative error; explicitly excluded from recalibration and report-only                                   | 1e-7      | 4.749745e-8; calibration run 4                                                            | 1e-7 (unchanged)                        |
| S4 record and stream equality        | All RICO train, validation, and test records and production-loader replay batches; exact equality; asserted                                          | exact     | No numeric tolerance; calibration reports record equality                                 | exact (unchanged)                       |

The synchronized direct-gradient threshold uses the recalibrated one-step raw-gradient limit of `3.5e-4`. Under this pass rule, a comparison passes if its direct relative-L2 error is at most the direct threshold `D`, or if it exceeds `D` and both systems' errors against the same float64 step are at most the shared arbitration limit `R`. The literal formula would set this routing prefilter to `4.1e-3`, leaving no comparisons in the calibration set for arbitration; retaining `D = 3.5e-4` deviates from the formula in the stricter direction, because lowering `D` can only reject more. The observed `2.702790e-3` direct maximum is therefore report-only, and comparisons above `3.5e-4` must pass arbitration at `R = 4.1e-3`. This single arbitration limit is shared by S2 and S3: S3 data raised it to `4.1e-3`, while S2 arbitrated errors were at most `2.29e-4`.

Direct/arbitrated counts and the maximum float64 error are report-only, not additional gates. At the pre-calibration direct thresholds, the retained one-step reports recorded 263 direct / 13 arbitrated comparisons in calibration run 1, 276 / 0 in calibration run 3, and 276 / 0 in calibration run 4, out of 276 gradient-family comparisons. The synchronized reports recorded 2,993 / 388 in the reference run, 2,946 / 435 in independent rerun 3, 2,940 / 441 in calibration run 1, 2,773 / 608 in calibration run 3, and 2,842 / 539 in calibration run 4, out of 3,381 gradient comparisons. Earlier independent rerun 1 completed only the natural trajectory in the repeated-run stage; independent rerun 2 completed through the one-step stage. These counts describe the original routing threshold and are not expected to remain the same under the recalibrated threshold.

## Held-out Validation Results

The independent, from-scratch RICO run used normal mode on a fresh clone after submodule initialization, RICO download and preparation, and reference regeneration. It ran on an Intel Xeon CPU at 2.20 GHz without AVX-512. All five S0–S4 stage commands passed, and the documented full suite reported 10 passed and 3 warnings in 3,591.26 seconds (59 minutes 51 seconds). The read-back evidence bundle contained all 208 manifest entries. A later documentation/comment-only update did not change executable checks or limits, so this result applies to the current PR head. The table reports the held-out maximum and its asserted limit; reference and calibration-set maxima remain historical in [Calibration Results](#calibration-results).

| Quantity                                      | Population and unit                                                                                           | Held-out maximum or result                                         | Asserted limit                           |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ | ---------------------------------------- |
| S0 static configuration and initialized state | Model topology, parameter count, checkpoint keys, vocabularies, bins, optimizer and cadence; exact assertions | Passed                                                             | Exact equality                           |
| S0 evaluation forward                         | 10 output tensors; maximum relative-to-max difference                                                         | 1.139062e-6                                                        | 1e-5                                     |
| S1 activations and logits                     | One exact context tensor and 14 relative-to-max comparisons from one 1,024-layout batch                       | 2.087399e-6                                                        | 1e-5                                     |
| S1 losses                                     | 12 scalar loss comparisons; relative-to-max difference                                                        | 1.617341e-7                                                        | 1e-6                                     |
| S2 raw gradients                              | 69 trainable tensors; relative L2; 276 total comparisons across four gradient families                        | 6.333509e-5; all 276 direct, 0 arbitrated                          | 3.5e-4                                   |
| S2 clipped gradients                          | 69 trainable tensors; relative L2                                                                             | 6.333466e-5                                                        | 3.5e-4                                   |
| S2 first Adam moments                         | 69 trainable tensors; relative L2                                                                             | 6.333450e-5                                                        | 3.5e-4                                   |
| S2 second Adam moments                        | 69 trainable tensors; relative L2                                                                             | 6.393008e-5                                                        | 3.5e-4                                   |
| S2 Adam update rule                           | 69 tensor updates per system; relative L2                                                                     | 2.7879995e-5                                                       | 3.5e-4                                   |
| S2 well-conditioned update                    | 69 tensors; cross-system relative L2 where `sqrt(v) >= 1e-5`; report-only                                     | 6.479192e-6                                                        | None                                     |
| S2 excluded-bias gradient                     | Two key-projection bias tensors × two systems; maximum absolute gradient                                      | 7.178460e-8                                                        | 1e-6                                     |
| S2 moving mean                                | 256 values; relative-to-max difference                                                                        | 1.553235e-7                                                        | 1e-5                                     |
| S2 moving variance                            | 256 values; relative-to-max difference                                                                        | Passed; separate maximum not included in the supplied run summary  | 1e-5                                     |
| S3 total loss                                 | 49 scalar comparisons across the synchronized run; relative difference                                        | 3.044964e-7                                                        | 1.2e-6                                   |
| S3 synchronized gradients                     | 3,381 cross-system comparisons; direct relative L2 or float64 arbitration                                     | 3,268 direct; 113 arbitrated; maximum arbitrated error 7.491022e-4 | Direct 3.5e-4; shared arbitration 4.1e-3 |
| S3 Adam update rule                           | 3,381 tensor updates per system; relative L2                                                                  | 2.973134e-4                                                        | 5.1e-4                                   |
| S3 well-conditioned update                    | 3,381 tensors; cross-system relative L2 where `sqrt(v) >= 1e-5`; report-only                                  | 1.698453e-3                                                        | None                                     |
| S3 running variance                           | 49 comparisons of 256 values; relative-to-max difference                                                      | 8.067037e-8                                                        | 1e-5                                     |
| S4 record equality                            | 45,222 / 5,584 / 5,623 train/validation/test records; 24 gates                                                | Exact; all 24 gates passed                                         | Exact equality                           |
| S4 production-loader stream replay            | 427 stream gates across train, validation, and test replay; exact equality                                    | Exact; all 427 gates passed                                        | Exact equality                           |

The RICO and Crello full-run comparisons each use three completed training runs per system and pass their three primary metrics. Crello evaluates CanvasVAE training on identical fixed embeddings; package PixelVAE training and the end-to-end pipeline are not verified.

## Reproduction Results

The RICO and Crello comparisons each use three completed training runs per system and pass all three primary metrics. The Crello comparison uses the same untrained-original PixelVAE cache for both CanvasVAE systems; it does not verify package PixelVAE training or the end-to-end pipeline. Prior same-cache values are reference-only, and the different-cache comparison is superseded.

| Dataset  | System   | Status                      | Seed scope                                | Primary metrics                                                                                          | Loss evidence                                                                                                 | Artifact summary                                                              |
| -------- | -------- | --------------------------- | ----------------------------------------- | -------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| `rico`   | original | `s5-practical-reproduction` | `training-seed n=3`                       | Sreconst 93.049884 ± 0.560324 pp; layout mIoU 56.103125 ± 1.480075 pp; Sgen 92.852189 ± 0.020325 pp      | Logged loss history for epochs 20–500 is report-only.                                                         | `.cache/canvas-vae/full-run/rico/s5_statistical_comparison.v2.json`           |
| `rico`   | package  | `s5-practical-reproduction` | `training-seed n=3`                       | Sreconst 93.086390 ± 0.173882 pp; layout mIoU 56.174088 ± 0.460258 pp; Sgen 92.740042 ± 0.155047 pp      | Logged loss history for epochs 20–500 is report-only.                                                         | `.cache/canvas-vae/full-run/rico/s5_statistical_comparison.v2.json`           |
| `crello` | original | `s5-practical-reproduction` | `training-seed n=3` (0 rerun, 1 rerun, 2) | Sreconst 0.870650 ± 0.003522; layout mIoU 0.475711 ± 0.008227; Sgen 0.901993 ± 0.001606; all three pass. | Two first runs stopped on non-finite training losses; both reruns completed.                                  | `models/canvas-vae/tests/vendor_parity/metadata/crello_s5_fc432/results.json` |
| `crello` | package  | `s5-practical-reproduction` | `training-seed n=3` (0 rerun, 1, 2)       | Sreconst 0.873021 ± 0.002683; layout mIoU 0.475874 ± 0.004098; Sgen 0.898518 ± 0.007811; all three pass. | One first run logged a non-finite training loss at epoch 346 and continued to epoch 500; its rerun completed. | `models/canvas-vae/tests/vendor_parity/metadata/crello_s5_fc432/results.json` |

The completed RICO comparison uses one final 500-epoch checkpoint per training seed, with n=3 per system, and evaluates reconstruction and layout mIoU on 5,623 test layouts. Each RICO Sgen value is the arithmetic mean of `random_total` over generation seeds 0, 1, and 2. Its primary metrics are reported in percentage points (pp).

| System   | Training seed | Sreconst (pp) | layout mIoU (pp) | Sgen (pp) |
| -------- | ------------- | ------------- | ---------------- | --------- |
| original | 0             | 92.428809     | 54.412419        | 92.843439 |
| original | 1             | 93.203380     | 56.732244        | 92.837704 |
| original | 2             | 93.517462     | 57.164711        | 92.875423 |
| package  | 0             | 92.937155     | 55.741682        | 92.838477 |
| package  | 1             | 93.044681     | 56.122697        | 92.561316 |
| package  | 2             | 93.277333     | 56.657885        | 92.820334 |

For RICO, the per-system sample standard deviation is `s = sqrt(sum((x_i - mean)^2) / (n - 1))`, with n=3 training seeds. The pooled standard deviation is `sqrt(((n_o - 1)s_o^2 + (n_p - 1)s_p^2) / (n_o + n_p - 2) )`. PASS when `|mean_p - mean_o| <= 2 × pooled SD`; otherwise CHECK. This rule was fixed before the corrected RICO package results existed. Means, sample SDs, pooled SDs, differences, and bounds below use percentage-point units.

| Primary metric | Original mean ± sample SD (pp) | Package mean ± sample SD (pp) | Pooled SD (pp) | Absolute difference (pp) | 2 × pooled SD (pp) | Decision |
| -------------- | ------------------------------ | ----------------------------- | -------------- | ------------------------ | ------------------ | -------- |
| Sreconst       | 93.049884 ± 0.560324           | 93.086390 ± 0.173882          | 0.414848       | 0.036506                 | 0.829696           | PASS     |
| layout mIoU    | 56.103125 ± 1.480075           | 56.174088 ± 0.460258          | 1.096006       | 0.070963                 | 2.192012           | PASS     |
| Sgen           | 92.852189 ± 0.020325           | 92.740042 ± 0.155047          | 0.110573       | 0.112147                 | 0.221146           | PASS     |

For Crello, Sreconst is the reconstruction score, layout mIoU measures element types, and Sgen is mean `random_total` across evaluation seeds. KL divergence is secondary. Each primary metric passes when its three-seed ranges overlap and its mean difference is at most twice the pooled sample standard deviation. The [issue 31 amendment](https://github.com/creative-graphic-design/design-generators/issues/31#issuecomment-6719758806) records this rule and the GPU-bound exception.

### Crello Shared-cache Comparison Results

Three full training runs per system enter the comparison: original seeds 0 rerun, 1 rerun, 2; package seed 0 rerun, 1, 2. Every selected run completed 500 epochs and used validation-best `best.ckpt`.

Both systems have status `s5-practical-reproduction`. Sreconst, layout mIoU, and Sgen pass the fixed comparison rule; KL is secondary. Values below are rounded to six decimals.

| System   | Training run | Completed epochs | Best-checkpoint epoch | Sreconst | Layout mIoU | KL (secondary) |     Sgen |
| -------- | ------------ | ---------------: | --------------------: | -------: | ----------: | -------------: | -------: |
| original | seed 0 rerun |              500 |                   340 | 0.873973 |    0.475849 |       0.638760 | 0.900248 |
| original | seed 1 rerun |              500 |                   420 | 0.871019 |    0.467415 |       0.627515 | 0.903411 |
| original | seed 2       |              500 |                   500 | 0.866959 |    0.483868 |       0.699094 | 0.902319 |
| package  | seed 0 rerun |              500 |                   239 | 0.874347 |    0.476819 |       0.578528 | 0.890439 |
| package  | seed 1       |              500 |                   399 | 0.869933 |    0.471386 |       0.607198 | 0.906030 |
| package  | seed 2       |              500 |                   339 | 0.874782 |    0.479417 |       0.731349 | 0.899085 |

| Primary metric | Original mean ± sample SD | Package mean ± sample SD | Absolute mean difference | Twice pooled sample SD | Ranges overlap | Decision |
| -------------- | ------------------------: | -----------------------: | -----------------------: | ---------------------: | -------------- | -------- |
| Sreconst       |       0.870650 ± 0.003522 |      0.873021 ± 0.002683 |                 0.002370 |               0.006261 | Yes            | PASS     |
| layout mIoU    |       0.475711 ± 0.008227 |      0.475874 ± 0.004098 |                 0.000163 |               0.012999 | Yes            | PASS     |
| Sgen           |       0.901993 ± 0.001606 |      0.898518 ± 0.007811 |                 0.003475 |               0.011277 | Yes            | PASS     |

Non-finite training losses occurred in two of three original first runs (seeds 0 and 1) and one of three package first runs (seed 0). Both original runs stopped after those losses; package seed 0 logged a non-finite loss at epoch 346, did not stop, and completed all 500 epochs. Their best-checkpoint test metrics are listed below as instability evidence. Each affected seed received one rerun, and all reruns completed for the comparison. `recipe-unstable (documented)` applies only if a rerun also stops early; no three-seed verdict is then available.

| System   | Seed | First-run invalid-loss record       | First-run best-checkpoint epoch | Sreconst | Layout mIoU | KL (secondary) |     Sgen |
| -------- | ---: | ----------------------------------- | ------------------------------: | -------: | ----------: | -------------: | -------: |
| original |    0 | Epoch 349, batch 2                  |                             340 | 0.872206 |    0.475703 |       0.619285 | 0.899012 |
| original |    1 | Epoch 302, batch 15                 |                             240 | 0.873911 |    0.470760 |       0.650851 | 0.893351 |
| package  |    0 | Logged at 346; completed 500 epochs |                             339 | 0.870149 |    0.468960 |       0.614124 | 0.900185 |

Package seed 2 selected epoch 339 in its completed run; that checkpoint is separate from the epoch-339 checkpoint of package seed 0's divergent first run.

The package seed-0 rerun's `metrics.csv` losses logged every 50 steps contain no non-finite values. Its maximum `val/total_score` was 0.883168 at epoch 239; `best.ckpt` records epoch 239 and global step 4,560. `CANVAS_VAE_UPDATE_TRACE` was unset, so no per-step loss trace is claimed.

The `seed-0-rerun-20261108-2155` and `seed-1-rerun-20261108-2324` launch attempts failed before training began and do not count as reruns.

The package seed-0 first run continued after a non-finite training loss was logged at epoch 346. Current code stops after that batch; `test_training.py::test_non_finite_training_loss_stops_after_its_batch` verifies the behavior.

The first package evaluation used an unmonitored final-epoch checkpoint and produced non-finite metrics. Current evaluation selects validation-best `best.ckpt`; `test_s5_seed_executor.py::test_crello_package_training_dry_run_selects_validation_best_checkpoint` verifies the route.

Original seeds 0 and 1 stopped on non-finite training losses, and both reruns completed. All six selected comparison runs used the same GPU type. Package training used PyTorch 2.13.0+cu126 because the locked CUDA 13.0 build could not initialize on the available CUDA 12.9 driver; non-CUDA packages remained at their locked versions. Earlier runs on a different GPU type were outside this comparison and did not show non-finite training losses; that difference is recorded but not identified as the cause.

The original runs and package seeds 1–2 used source commit `58f9338e40cacb448cb45e400d600e8a5b616c8a`. Package seed 0's rerun used commit `330dcf0bdf109914e4d0b057f74f7e13baae2b59`. Its stop callback changes no loss, gradient, or parameter update and only stops training after a completed batch with a non-finite loss. This control-flow change does not alter the training path measured by the lockstep probe. The commit also adds best-checkpoint routing. Package seed 0's rerun used training-config SHA-256 `64beed1cb4b66df961d696844cf91e8f1b3512c52f1ee8ff975a46c78beba644`. Package seeds 1 and 2 at `58f9338e` used SHA-256 `bc17ca3419c97ff84f43684af6f9b3be605878118aa2c84f268b910c0e84dc02`.

Package seeds 1 and 2 were re-evaluated from validation-best checkpoints in `package-best-checkpoint-eval-20261109` with `models/canvas-vae/scripts/evaluate_crello.py`. The evaluator SHA-256 is `539391cbdcbc28583b319359e72e1ef3552616186ff24cb64fa0d31d6fc436b0`. The package seed-0 rerun launch record shows one other compute application after excluding its own trainer. The original and package lanes ran concurrently on one GPU. Before launch, the GPU had no compute applications and 32,495 MiB free; `launch_s5.sh` refuses to start if any are present. A compute-app snapshot taken 15 seconds after launch lists two applications, consistent with the two lanes' own trainers. GPU telemetry is report-only.

The comparison record stores the source-tree, checkpoint, evaluation, and wrapper SHA-256 values for all selected runs. See `models/canvas-vae/tests/vendor_parity/metadata/crello_s5_fc432/results.json`.

### Crello Prior-run Values (Reference Only)

These prior values are not a current Crello result. Both the original and package runs used the `fc432` cache, but they predate the issue amendment and required pre-run checks, so their values are reference-only and do not determine the new comparison. A separate superseded comparison paired the original `fc432` cache with package cache `33f1d1757bc8ae1a6e46d0dd8bd1230c21b133d881a65dfcf1f012ff9738bb3e`; its comparison record is preserved in the manifest. The accepted original evaluation files and their hashes are also listed there.

| System   | Training seed | Sreconst    | layout mIoU  | KL (secondary) | Sgen        |
| -------- | ------------- | ----------- | ------------ | -------------- | ----------- |
| original | 0             | 0.872032387 | 0.492301007  | 0.675764561    | 0.910512368 |
| original | 1             | 0.870013236 | 0.490494062  | 0.698151807    | 0.906618396 |
| original | 2             | 0.871224274 | 0.4981364785 | 0.673853795    | 0.913015584 |
| package  | 0             | 0.870547622 | 0.495932742  | 0.675167481    | 0.905101140 |
| package  | 1             | 0.869219504 | 0.470310124  | 0.669301411    | 0.903869887 |
| package  | 2             | 0.870861908 | 0.492895239  | 0.670200745    | 0.910565873 |

The reference-only per-system means ± sample SDs are shown in native score fractions. Each Sgen seed value is the mean `random_total` over evaluation seeds 0, 1, and 2. The comparison uses only Sreconst, layout mIoU, and Sgen as primary metrics; KL is secondary.

| System   | Sreconst mean ± sample SD | layout mIoU mean ± sample SD | KL mean ± sample SD       | Sgen mean ± sample SD     |
| -------- | ------------------------- | ---------------------------- | ------------------------- | ------------------------- |
| original | 0.871089965 ± 0.001016253 | 0.493643849 ± 0.003994252    | 0.682590054 ± 0.013510695 | 0.910048783 ± 0.003223692 |
| package  | 0.870209678 ± 0.000871795 | 0.486379368 ± 0.013999002    | 0.671556546 ± 0.003159326 | 0.906512300 ± 0.003564069 |

This historical table is separate from the completed comparison. Earlier package evaluations used unmonitored final-epoch checkpoints; the completed comparison selects validation-best `best.ckpt` for both systems. Per-run checkpoint paths, epochs, hashes, source commits, evaluation hashes, and wrapper hashes are recorded in the comparison result JSON.

The pre-rebase source commits in the earlier run records map to equivalent commits in this branch: `d3f15b072c17cef14bacfe29a120e8e1b18e1fbc` → `8960f054bb87552d3e12abf591d6f4775d1f0f98`, `2e91f2e1497cbec52e9bb3608df3ed0dded618f2` → `0fc888aa6abcd8fb6804efe5a4e7b39e2aa2375f`, and `6ed7e58780fe1f69e62e1bf284f156508458bb31` → `633c987c4780e9f48c98c905f90f46ff61de0ec9`. Each pair has the same stable patch ID, and each current equivalent is an ancestor of this branch's head.

The historical cache comparison is superseded. It does not establish the planned shared-cache result or end-to-end PixelVAE-to-CanvasVAE reproduction.

### Report-only Metrics

For RICO, the epoch-500 `val_total_score` is a report-only validation score over 6,144 presentations per checkpoint (5,584 unique layouts and 560 repeated layouts), in native score-fraction units on [0, 1]. Logged training-loss values at completed epochs 20–500 and secondary evaluation metrics are report-only; their per-seed values and summaries are recorded in the RICO result JSON. Historical Crello secondary values are reference-only and do not determine the replacement comparison.

| System   | Training seed        | Epoch-500 `val_total_score` |
| -------- | -------------------- | --------------------------- |
| original | 0                    | 0.927000                    |
| original | 1                    | 0.933300                    |
| original | 2                    | 0.937100                    |
| original | n=3 mean ± sample SD | 0.932467 ± 0.005101         |
| package  | 0                    | 0.931557                    |
| package  | 1                    | 0.931643                    |
| package  | 2                    | 0.935319                    |
| package  | n=3 mean ± sample SD | 0.932840 ± 0.002148         |

The original `test_results.json` reconstruction values provide an asserted evaluator cross-check: 12 dimensionless reconstruction metrics for each of three original training seeds, 36 scalar comparisons total, all pass `abs(package evaluator value − original value) <= 1e-6 + 1e-5 × abs(original value)`. The maximum absolute gap across those 36 values is 1.2611e-7. The original unseeded random-generation values are report-only: 10 random metrics per original seed, 30 comparisons total, with no shared latents and no tolerance applied.

### Comparison Scope

Comparison Scope records the evaluation setup for each dataset comparison. The evaluator, test split, checkpoint-selection rule, and sample count below apply to both systems.

| Dataset  | System | Evaluator                                                                                    | Test split  | Checkpoint-selection rule                                                                                                                                                                                                         | Sample count                                                                                 |
| -------- | ------ | -------------------------------------------------------------------------------------------- | ----------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| `rico`   | both   | `models/canvas-vae/scripts/evaluate.py` (CPU, batch size 1,024, evaluation seeds 0, 1, 2)    | RICO test   | Train through epoch 500. For package runs, require checkpoint metadata at epoch 499 and global step 22,500; for original runs, use the final checkpoint. Convert the selected checkpoint and evaluate it with the same evaluator. | 5,623 reconstruction layouts per checkpoint; 5,623 generated layouts per evaluation seed     |
| `crello` | both   | `models/canvas-vae/scripts/evaluate_crello.py` (CPU, batch size 1,024, evaluation seeds 0–2) | Crello test | Validation-best `best.ckpt` on both systems; original monitors `val_total_score` in max mode and package monitors `val/total_score` in max mode. Both systems use cache `fc432` from untrained original PixelVAE weights.         | 2,278 reconstruction documents per checkpoint; 2,278 generated documents per evaluation seed |

The Comparison Scope `Evaluator` cell names the evaluator that the manifest's `evaluator_command` runs. The `Checkpoint-selection rule` cell summarizes the manifest's rule in portable terms.

### Paper Table 2 Context

These values are the "Oneshot Trans x1" rows of Table 2 in the [CanvasVAE ICCV 2021 paper](https://openaccess.thecvf.com/content/ICCV2021/html/Yamaguchi_CanvasVAE_Learning_To_Generate_Vector_Graphic_Documents_ICCV_2021_paper.html), one row per dataset. That row is the configuration both systems here train: a one-shot decoder with one Transformer block (`num_blocks: 1`, the original `--num-blocks` default). The values are context only and are not part of the asserted S5 comparison.

They are not directly comparable with the results above. The paper grid-searches each model's KL weight and keeps the model with the best validation Sgen. Both systems here instead use the fixed KL weights from the original README: 16 for RICO and 32 for Crello. The Crello comparison here also uses an image-embedding cache built from untrained PixelVAE weights.

The paper reports the values in percent; they are written here in pp to match the RICO tables. The Crello comparison above reports fractions, so multiply those by 100 to compare.

| Dataset | Sreconst (pp) | layout mIoU (pp) | Sgen (pp) |
| ------- | ------------- | ---------------- | --------- |
| RICO    | 94.35         | 60.42            | 93.90     |
| Crello  | 88.67         | 47.02            | 87.57     |

### S5 Evidence Hashes

The SHA-256 values for all 27 source inputs are recorded per file in `.cache/canvas-vae/full-run/rico/s5_statistical_comparison.v2.json`: six evaluation JSON files, six artifact-hash lists, three original test-result files, six training logs, three package checkpoint-gate logs, and three package metric CSV files. Those 27 file hashes were verified against the local inputs. The JSON also records the comparison script hash.

| Evidence artifact                     | SHA-256                                                            |
| ------------------------------------- | ------------------------------------------------------------------ |
| S5 comparison script                  | `ce4e5f1ff0d9ea44e1306af95f4881eeb7a25a6631733d5c7eb703c0b9a78401` |
| S5 result JSON                        | `35f43f18c5bef9ed40c0e58b1eeba6ff0dbdb0b8d542a925aa4c9a4b70664cd6` |
| Launch manifest                       | `b52d889bfc1b950237a19a512a8501b2aaac49c9b438e6f46c0cfcc8e9bcad61` |
| RICO evaluation-path parity artifact  | `2934dac2a4427d001956eea548359e4466c10e3306b9f05eb2575df8ffac6c2b` |
| Crello evaluation-path parity receipt | `fe4495c1944670d65cf63ddfc75ff8e9a55872c8789ffab7450e9be11ba9e1c7` |
| Crello comparison manifest            | `6c22a584d4d81ae7150c2ccd1b34394789b051ac5575d22645bbd5751ecf1e1d` |
| Crello comparison results             | `f78a83113329049d3e0ef2406eb6cac1c40311b0f0462a468547cbda76306583` |

The recorded hashes identify the files that ran; tracked files are reusable versions. Running them reproduces the procedure, not the byte-identical launch. Per-run lane, training-helper, and evaluator hashes are also in `results.json`.

Selected launchers:

- Original seed 0 rerun used `original_seed0_rerun_20261108-2200.sh`.
- Original seed 1 rerun used `original_seed1_rerun_snapshot_20261108-2330.sh`.
- Original seed 2 used `original_lane_seeds_1_2.sh`.
- Package seed 0 rerun used the tracked `package_lane.sh` with SHA-256 `55881e19cc048dffaf60d8f87bb41addf07d6bc4d120de71109ee14de501ad88`; it is byte-identical at commit `330dcf0b` and this head.
- Package seeds 1 and 2 used the first-run `package_lane.sh` copy with SHA-256 `7246a5518d64a46214d40968890f5706c3c3ef7b13104d41376999ee9bfa68a9`; later validation-best evaluations superseded its final-epoch evaluations.

The `original_lane.sh` row identifies the initial general-purpose lane.

| Run wrapper or helper                            | SHA-256                                                            | Tracked counterpart                                                                 | Difference from the run copy                                                                                                                                           | Use                                                                 |
| ------------------------------------------------ | ------------------------------------------------------------------ | ----------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| `check_live_freeze.py`                           | `68e394fd106ef6b11b7e22ccfd7bc2f516dcf89900ac940b47da5bcc594507c6` | `models/canvas-vae/tests/vendor_parity/crello_s5/helpers/check_live_freeze.py`      | Formatting only.                                                                                                                                                       | Environment freeze check                                            |
| `convert_original_checkpoint.py`                 | `c1b195c0bb2dc999cb165f69ff7d303aa45d178335d912fbe530fae2d03da22c` | `models/canvas-vae/scripts/convert_original_checkpoint.py`                          | Byte-identical.                                                                                                                                                        | Checkpoint conversion                                               |
| `evaluate_crello.py`                             | `539391cbdcbc28583b319359e72e1ef3552616186ff24cb64fa0d31d6fc436b0` | `models/canvas-vae/scripts/evaluate_crello.py`                                      | Byte-identical.                                                                                                                                                        | Package evaluation                                                  |
| `evaluate_original_best.py` (initial)            | `ef6e0232ac3c17a47e4733e661a6d350889d25745c216a2d2235c6779c3d7028` | Not retained                                                                        | The run copy was not retained; no selected evaluation used it.                                                                                                         | Initial evaluator                                                   |
| `evaluate_original_best.py` (corrected)          | `ab90729da2953f7a9cbd196de66ed9b1118e63fec7ee159f4cdc496bb37631ca` | `models/canvas-vae/tests/vendor_parity/crello_s5/helpers/evaluate_original_best.py` | Formatting only.                                                                                                                                                       | All selected original-system evaluations                            |
| `launch_s5.sh`                                   | `dd542ba2e2590b1d5c54f1be87aaf8f8ffb0f28e01e933d507cfacb1551d6040` | `models/canvas-vae/tests/vendor_parity/crello_s5/scripts/launch_s5.sh`              | The run copy removed the tracked refusal to launch when a manifest already exists.                                                                                     | Two-lane S5 launch                                                  |
| `original_lane.sh`                               | `fabcc0c3df4bca9d1fdc4b3b188e9b7c4f5548c875911d01b556994b4e4185af` | `models/canvas-vae/tests/vendor_parity/crello_s5/scripts/original_lane.sh`          | Pinned run parameters only.                                                                                                                                            | Initial general-purpose lane; selected runs listed below            |
| `original_lane_seeds_1_2.sh`                     | `476ab478448062de0419765714d258e770379ef9a0b6e1c6e48776f187b6890b` | No tracked counterpart                                                              | No tracked counterpart; this run copy launched original seeds 1 and 2.                                                                                                 | Original first-run seed 1 and selected seed 2                       |
| `original_seed0_rerun_20261108-2200.sh`          | `61c3b11427a89cce4ac22903958706e3e5e01bc547b0cb02a619b1782affe848` | `models/canvas-vae/tests/vendor_parity/crello_s5/scripts/original_seed0_rerun.sh`   | Pinned parameters and paths; the training and evaluation sequence matches, while the tracked script records additional wrapper hashes.                                 | Selected original seed-0 rerun                                      |
| `original_seed1_rerun_snapshot_20261108-2330.sh` | `aa517756658f700344d1bcb000f6b561dc0e07ced7a30419f2118ff42e34850b` | No tracked counterpart                                                              | No tracked counterpart; this is the retained snapshot launcher.                                                                                                        | Selected original seed-1 rerun                                      |
| `package_lane.sh`                                | `7246a5518d64a46214d40968890f5706c3c3ef7b13104d41376999ee9bfa68a9` | `models/canvas-vae/tests/vendor_parity/crello_s5/scripts/package_lane.sh`           | The run copy fixed seeds 0–2 and evaluated the final-epoch file; later validation-best evaluations superseded those results. The tracked script routes to `best.ckpt`. | Package first runs for seeds 0–2; selected first runs for seeds 1–2 |
| `package_lane.sh` (seed-0 rerun)                 | `55881e19cc048dffaf60d8f87bb41addf07d6bc4d120de71109ee14de501ad88` | `models/canvas-vae/tests/vendor_parity/crello_s5/scripts/package_lane.sh`           | Byte-identical at commit `330dcf0b` and this head.                                                                                                                     | Selected package seed-0 rerun                                       |
| `preflight_original.sh`                          | `79179320dacc880b68f514f2b6c176aeb335dcb817340d5ab5d556d9795245df` | `models/canvas-vae/tests/vendor_parity/crello_s5/scripts/preflight_original.sh`     | Pinned run parameters only.                                                                                                                                            | Original-system startup preflight                                   |
| `preflight_package.sh`                           | `e2777a7c41a8a677b4cdb682d0739daf8aabd7f651bf75b490938c195cd182ae` | `models/canvas-vae/tests/vendor_parity/crello_s5/scripts/preflight_package.sh`      | Pinned run parameters only.                                                                                                                                            | Package startup preflight                                           |
| `source_tree_guard.py`                           | `5a003019bf9cd66f99bd5504869dffef2d2593116f36121973368735bf82af0b` | `models/canvas-vae/scripts/source_tree_guard.py`                                    | Byte-identical.                                                                                                                                                        | Per-seed source check                                               |
| `telemetry.sh`                                   | `a8c73fa660926228529535fe98e0de615ba613183f619ea2b9ea92e206285cbf` | `models/canvas-vae/tests/vendor_parity/crello_s5/scripts/telemetry.sh`              | Pinned run parameters only.                                                                                                                                            | Report-only GPU telemetry                                           |
| `train_original_best.py`                         | `d6ab5a2220d59d98e48b51c9bde4ae69e49952f79c0bf3a0fb6dc5b8ee39ec29` | `models/canvas-vae/tests/vendor_parity/crello_s5/helpers/train_original_best.py`    | Byte-identical.                                                                                                                                                        | Original training                                                   |
| `write_manifest.py`                              | `0ca35605951b8737d4ad2281489d127196c0d2d6af29088f14dd9528126dfb24` | `models/canvas-vae/tests/vendor_parity/crello_s5/scripts/write_manifest.py`         | The run copy wrote a smaller pre-launch manifest; the tracked script builds the full manifest.                                                                         | Run-record generation                                               |

## Regeneration Metadata

The complete-data original-code references were generated at commit [`374e56e`](https://github.com/creative-graphic-design/design-generators/commit/374e56ed7f23364cacad17d9648021631d5e9b55) from the public RICO semantic-annotation archive. Original preprocessing used Apache Beam 2.76.0 with `FnApiRunner`, one worker, and `in_memory` mode, which retained the full data set. The reference generation and agreement checks ran on Google Colab CPU with Python 3.11, TensorFlow 2.15.1, PyTorch 2.13.0, Lightning 2.6.5, and Transformers 5.13.0, using fp32 and `NVIDIA_TF32_OVERRIDE=0`; the original reference used TensorFlow seed 0 with op determinism and dropout 0, and the package side injected the original posterior noise. The S2 and S3 gradient checks use a direct relative-L2 threshold of `3.5e-4`; above it, both systems must be within `4.1e-3` relative L2 of the same saved-state float64 step. The final S0-S4 run and TF 2.11.1 control result are summarized in the [S0–S4 evidence comment](https://github.com/creative-graphic-design/design-generators/issues/31#issuecomment-5963001129). The earlier [S0–S2 summary](https://github.com/creative-graphic-design/design-generators/issues/31#issuecomment-5948477063) and [S3–S4 summary](https://github.com/creative-graphic-design/design-generators/issues/31#issuecomment-5950282344) provide optional background on the initial evidence.

```text
.cache/canvas-vae/data/semantic_annotations.zip      RICO archive
.cache/canvas-vae/data/rico/                         package splits and vocabulary counts
.cache/canvas-vae/original/data/rico/                original Beam TFRecords, vocabulary.json, count.json
.cache/canvas-vae/reference/trace/                   static.json, initial weights, step-0 trace, 50-step trajectory, per-step synchronized state
.cache/canvas-vae/reference/trace-repeat/            repeated original trajectory for the run-to-run envelope
.cache/canvas-vae/reference/stream/                  original records and stream orders
.cache/canvas-vae/reference/reports/                 measured differences per stage
```

The original record function emits all eligible screens, but the multi-threaded Beam runner can drop a run-dependent handful. Generating the original TFRecords with one worker in `in_memory` mode retains all eligible records; S4 confirms exact content-hash and per-field equality with the package for all three splits.

## Training Commands

The S5 seed queue requires an artifact repository and a Colab accelerator value supplied at launch; pass `--hub-repo '<your-hub-repo>'` and `--colab-accelerator '<accelerator>'`. The accelerator is sent directly to Colab and has no repository default.

Launch the RICO queue after its manifest is ready.

```bash
uv run --package canvas-vae models/canvas-vae/scripts/s5_seed_queue.py --manifest .cache/canvas-vae/full-run/rico/manifest.json --launch --hub-repo '<your-hub-repo>' --colab-accelerator '<accelerator>'
```

Run the staged parity checks after generating references with [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/canvas-vae/REPRODUCING.md).

```bash
PARITY_REQUIRE=1 CUDA_VISIBLE_DEVICES="" uv run --package canvas-vae --extra training --extra vendor --with pytest pytest models/canvas-vae/tests/vendor_parity -m "vendor_parity and training" -rs
```

Train on RICO.

```bash
CUDA_VISIBLE_DEVICES=<gpu-index> uv run --package canvas-vae --extra training traingen fit --config models/canvas-vae/configs/training/canvas_vae_rico.yaml --trainer.devices=1
```

Train the original code with a seed.

Original GPU training and evaluation set `TF_ENABLE_ONEDNN_OPTS=0` and `NVIDIA_TF32_OVERRIDE=0`. The S0–S4 references ran on CPU with oneDNN at its default. Default settings stopped the original GPU smoke before its first batch because TensorFlow lacked a GPU `_MklLayerNorm` kernel ([issue #62607](https://github.com/tensorflow/tensorflow/issues/62607)). With `TF_ENABLE_ONEDNN_OPTS=0`, one 1,024-layout GPU training batch ran. Inference: oneDNN selects CPU kernels, so this setting should not change GPU-side calculations. We did not verify that with a paired GPU numerical comparison because the default-setting run failed before training.

```bash
TF_ENABLE_ONEDNN_OPTS=0 NVIDIA_TF32_OVERRIDE=0 CUDA_VISIBLE_DEVICES=<gpu-index> uv run --package canvas-vae --extra vendor models/canvas-vae/scripts/train_original.py --seed 0 --job-dir .cache/canvas-vae/original/jobs/rico-seed0
```

Convert an original TensorFlow checkpoint prefix. Original `final.ckpt` and reference `initial.ckpt` are TensorFlow prefixes and need the `convert` extra.

```bash
uv run --package canvas-vae --extra convert models/canvas-vae/scripts/convert_original_checkpoint.py --checkpoint .cache/canvas-vae/original/jobs/rico-seed0/checkpoints/final.ckpt --vocabulary .cache/canvas-vae/original/data/rico/vocabulary.json --output-dir .cache/canvas-vae/converted-trained/rico-original-seed0
```

Convert a package Lightning checkpoint. A `last.ckpt` generated by the current configs uses PyTorch loading and needs no TensorFlow extra. For Crello, S5 uses validation-best `best.ckpt`; for RICO, use only `last.ckpt` after it passes the final-checkpoint gate.

```bash
uv run --package canvas-vae models/canvas-vae/scripts/convert_original_checkpoint.py --checkpoint .cache/canvas-vae/training-runs/rico/lightning_logs/version_0/checkpoints/last.ckpt --vocabulary .cache/canvas-vae/data/rico/vocabulary.json --output-dir .cache/canvas-vae/converted-trained/rico-package
```

Evaluate and smoke-test local loading.

```bash
uv run --package canvas-vae models/canvas-vae/scripts/evaluate.py --checkpoint .cache/canvas-vae/converted-trained/rico --output .cache/canvas-vae/evaluation/rico-package-seed0.json
uv run --package canvas-vae models/canvas-vae/scripts/smoke_from_pretrained.py --checkpoint .cache/canvas-vae/converted-trained/rico
```

## Crello CPU Parity Evidence

The Crello CPU suite passed static configuration, initialization, fixed-batch, one-step, and short-run checks under frozen limits. Production DataModule and loader replay matched the vendor stream exactly for train, validation, and test. The separate GPU lockstep and production-path loss envelope also passed; the GPU-bound check is waived for both systems, with telemetry reported only.
