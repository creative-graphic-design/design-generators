# CanvasVAE Training

RICO S5 remains pending because its training-seed application is unknown. Crello completes three 500-epoch runs per system and passes all three primary metrics. Both systems use the same 114,007 × 256 float32 cache from untrained original PixelVAE weights. The comparison does not verify package PixelVAE training or end-to-end PixelVAE-to-CanvasVAE reproduction. See the [training-reproduction guide](https://github.com/creative-graphic-design/design-generators/blob/main/docs/training-reproduction.md), [Calibration Results](#calibration-results), and [Held-out Validation Results](#held-out-validation-results).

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

Prepare the full Crello splits and shared PixelVAE cache with [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/canvas-vae/REPRODUCING.md). S5 compares both CanvasVAE systems on the same 114,007 × 256 float32 cache and 2,278-document test split.

For a full run, the loader uses eight workers, progress-bar updates are disabled, and trainer logs are emitted every 50 steps. S0–S4 use two workers; batch size and precision stay unchanged.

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
- A batch-normalization compatibility control, `models/canvas-vae/scripts/compare_batch_norm_control.py`, checks the mask-free harness against the unmodified original code. It runs outside the workspace on TensorFlow 2.11.1. This release predates the `mask` argument added to Keras `BatchNormalization.call` in 2.12, so the original code runs unchanged. Run it with `uv run --no-project --python 3.10 --with "tensorflow-cpu==2.11.1" --with "numpy<2" --with pyyaml --with jaxtyping models/canvas-vae/scripts/compare_batch_norm_control.py`. It compares one training forward pass and Adam step on a reference trace batch of 1,024 layouts, initial checkpoint, and posterior noise with the TensorFlow 2.15.1 trace. The report is `.cache/canvas-vae/reference/reports/batch_norm_control.json`. Forward and batch-normalization values are within the script's 1e-5 relative tolerance. Total loss is 802.59094 on both sides (relative difference 0). Maximum relative difference across nine logits tensors is 1.167085e-6; moving-mean maximum relative difference is 2.078424e-7; moving-variance difference is 0. The strict check requires every post-step model-state key within 1e-5. Only 44 of 73 keys meet that limit, so the script raises `AssertionError` as expected. Full post-step model-state agreement is not claimed. Floating-point values are rounded to the digits shown.
- The control's report also contains a float64 update analysis that the script does not check against a limit. It covers all 71 matched trainable parameter tensors, including the two key-projection bias tensors omitted from the S2 relative-comparison population of 69 tensors. It compares each system's actual update with the Keras 2 Adam update recomputed in float64 (maximum per-system relative L2 error 2.7774e-5), and compares systems over the well-conditioned elements of each tensor, those where `sqrt(v) >= 100 * eps` (`eps=1e-7`, `v` is the Adam second moment; maximum relative L2 1.285e-5). The near-zero-gradient elements, those where `sqrt(v) < 100 * eps`, are 14.4967% of the elements of the 71 tensors and account for 99.999856% of their summed squared cross-system update difference.
- The shared S2/S3 float64-reference relative-L2 arbitration limit is `4.1e-3`. The synchronized direct comparison uses the recalibrated one-step raw-gradient limit of `3.5e-4` as its routing prefilter. The literal calibration formula would set this prefilter to `4.1e-3`, leaving no comparisons in the calibration set for arbitration; retaining `3.5e-4` is stricter because lowering the direct threshold can only reject more under the pass rule: a comparison passes when its direct error is at most the direct threshold or its arbitrated error is at most the shared limit. S3 data raised the shared limit to `4.1e-3`, while S2 arbitrated errors were at most `2.29e-4`. For any comparison above the direct threshold, both systems’ fp32 gradients must be within relative L2 `4.1e-3` of the same saved-state step recomputed in float64. Direct/arbitrated counts and maximum arbitration error are report-only.
- The direct one-step limits for raw gradients, per-tensor clipped gradients, first moments, and second moments are each `3.5e-4`. A comparison above its direct limit is checked against a float64 reference recomputed from the same one-step inputs; both systems’ fp32 values must each be within relative L2 `4.1e-3`. Clipped gradients and moments derive from the float64 gradient using the same per-tensor norm-1.0 clipping and Keras 2 Adam formulas. Direct/arbitrated counts and maximum arbitration error are report-only.
- For both RICO and Crello, update gates compare package and original gradients, then compare each system's update with its own float64 Keras-Adam reference. Package-vs-original updated-parameter differences are report-only for both the full vector and the well-conditioned elements; neither difference is calibrated or frozen as a limit ([decision record](https://github.com/creative-graphic-design/design-generators/issues/31#issuecomment-6099737572)).
- RICO full runs use `num_workers: 2` and one training process per GPU. The asserted CPU full-epoch worker-stream check matched all 45 batch hashes over the 45,222-record training split. GPU utilization, board power, process CPU, and finite-window throughput are report-only diagnostics.
- Training batches come from one endless stream of shuffled passes with 45 full batches per epoch, so batches straddle pass boundaries. Validation scores 6 batches from an ordered stream, wrapping 560 screens; testing scores all 5,623 screens once in 6 batches, with 503 in the final batch. S4 replays the original exported order through the production loaders and does not claim that native shuffles match across frameworks.
- RICO's training config keeps validation-best weights in `best.ckpt`; a separate unmonitored callback retains the rolling top-k checkpoint and updates `last.ckpt`. The RICO final checkpoint is epoch 499 at global step 22,500. Crello's package evaluation selects `best.ckpt`, saved by the `val/total_score` maximum top-1 callback; the unmonitored final-epoch checkpoint is not the selection rule. The [Lightning 2.6.5 callback source](https://github.com/Lightning-AI/pytorch-lightning/blob/2.6.5/src/lightning/pytorch/callbacks/model_checkpoint.py#L449-L496) documents checkpoint-save behavior.
- Crello training is CPU-bound: with eight workers, 50-update logging, and no progress bar, 150 updates take 76.7 seconds; median and mean GPU utilization are 1% and 27%. The GPU-bound criterion does not apply while one trainer core remains saturated. GPU utilization, board power, and CPU are report-only.

The protocol's [Stage Rules](https://github.com/creative-graphic-design/design-generators/blob/main/docs/training-reproduction.md#stage-rules) apply only to components the training loop contains, so these rules are not applicable:

- Scheduler — not applicable: the training loop has no scheduler or warmup.
- Sampler — not applicable: the trainer has no timestep or importance sampler; `CrossEpochBatchSampler` only constructs the data stream.
- EMA — not applicable: training does not maintain exponential-moving-average weights.
- Automatic mixed precision (AMP) — not applicable: both systems run fp32.

- Run-completion gate — require a successful training exit and a valid checkpoint before conversion and evaluation. RICO package checkpoint metadata must report epoch 499 and global step 22,500. Crello package training stops after a batch with non-finite training loss. This matches the original trainer's `TerminateOnNaN` behavior. Evaluation selects validation-best `best.ckpt` for `val/total_score` in max mode. A missing top-k file, invalid metadata, missing exit record, or nonzero exit stops the run.

## Seed Policy

The original code sets no seed; `scripts/train_original.py` calls `tf.keras.utils.set_random_seed(seed)` before the unmodified trainer, and the package configs set `seed_everything`. S0–S4 inject original posterior noise into the package and disable dropout on both sides, so they need no cross-framework RNG pairing. The S5 comparison covers three training seeds per system, not seed-paired across frameworks, with random-generation evaluation seeds 0, 1, and 2.

## Validation Stages

Floating-point maxima in this table are rounded to the digits shown; raw report artifacts retain full precision.

| Stage | Scope                                      | Purpose                                                                                                                                                                                                                                                                                                                                                                                                   |
| ----- | ------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| S0    | Static config and initialized state parity | Parameter count, checkpoint key map, vocabularies, bin boundaries, initializers, optimizer and clipping constants, cadence, and effective-behavior facts of the original run.                                                                                                                                                                                                                             |
| S1    | Fixed-batch pre-optimizer trace parity     | One real 1024-layout batch: encoder activations, posterior, logits, per-field losses, KL, L2, and total loss.                                                                                                                                                                                                                                                                                             |
| S2    | One optimizer-step parity                  | Gradients, per-tensor clipped gradients, Adam moments, step count, post-step parameters, and batch-norm moving statistics.                                                                                                                                                                                                                                                                                |
| S3    | Short deterministic multi-batch run        | The synchronized diagnostic checks 49 steps across 69 tensors, for 3,381 gradient comparisons and per-system update checks; package-vs-original update differences are report-only. Held-out normal-mode validation passes under calibrated limits; see [Held-out Validation Results](#held-out-validation-results). Natural-trajectory loss differences and direct/arbitrated counts remain report-only. |
| S4    | Deterministic loader stream                | Record-level equality, vocabulary/lookups, and production DataModule/sampler/loader replay of exported train, validation, and test IDs, encoded fields, masks, and padding widths. The check does not equate native shuffle order across frameworks.                                                                                                                                                      |
| S5    | Full-run statistical comparison            | RICO S5 remains pending until training-seed application is known. Crello's three primary metrics pass; it uses a shared untrained-original PixelVAE cache, so package PixelVAE training is not verified.                                                                                                                                                                                                  |

## Stage Evidence

RICO S0–S4 pass; the CPU suite reports 10 passed and 3 warnings in 3,591.26 seconds. Crello CPU S0–S3 and exact production-loader S4 replay pass for train, validation, and test.

The Crello loss envelope passed for three matched seeds at 1,501 updates per seed with zero batch-sequence mismatches. The package summary median was 127.6308, within the expanded original bounds 125.7289–131.5136. In the 300-step lockstep, package noise first exceeded the `1e-3` threshold at step 36; its noise floor exceeded it at step 10. The cross-system difference is attributed to floating-point noise. Evaluation-path parity passed on 2,278 test documents with zero categorical mismatches; result details and the artifact SHA-256 are in [`results.json`](https://github.com/creative-graphic-design/design-generators/blob/main/models/canvas-vae/tests/vendor_parity/metadata/crello_s5_fc432/results.json).

<!-- training-stage-evidence:generated:start -->

| Stage | Status   | Command                                                                                                                                                                                                     | Checkpoint Smoke Command | Full-run Config | Artifact                                                                                         | Result                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | Checkpoint Path | Checkpoint SHA-256 |
| ----- | -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------ | --------------- | ------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------- | ------------------ |
| S0    | complete | `PARITY_REQUIRE=1 CUDA_VISIBLE_DEVICES="" uv run --package canvas-vae --extra training --extra vendor --with pytest pytest models/canvas-vae/tests/vendor_parity -m "vendor_parity and training" -k s0 -rs` | not required             | not required    | `https://github.com/creative-graphic-design/design-generators/issues/31#issuecomment-6052063572` | The held-out run passed static configuration, initialized-state, and forward checks. The exact topology and key-map assertions passed; the 10-output forward maximum was 1.139062e-6 relative to each output maximum (limit 1e-5). The reference-run forward value remains historical in Calibration Results.                                                                                                                                                                                                                                                                                                                                                                       | not required    | not required       |
| S1    | complete | `PARITY_REQUIRE=1 CUDA_VISIBLE_DEVICES="" uv run --package canvas-vae --extra training --extra vendor --with pytest pytest models/canvas-vae/tests/vendor_parity -m "vendor_parity and training" -k s1 -rs` | not required             | not required    | `https://github.com/creative-graphic-design/design-generators/issues/31#issuecomment-6052063572` | The held-out run passed the fixed-batch trace. The maximum across activation/logit comparisons was 2.087399e-6 relative to tensor maxima (limit 1e-5); the maximum across 12 loss scalars was 1.617341e-7 (limit 1e-6). The reference-run values remain historical in Calibration Results.                                                                                                                                                                                                                                                                                                                                                                                          | not required    | not required       |
| S2    | complete | `PARITY_REQUIRE=1 CUDA_VISIBLE_DEVICES="" uv run --package canvas-vae --extra training --extra vendor --with pytest pytest models/canvas-vae/tests/vendor_parity -m "vendor_parity and training" -k s2 -rs` | not required             | not required    | `https://github.com/creative-graphic-design/design-generators/issues/31#issuecomment-6052063572` | The held-out one-step command passed. Across four 69-tensor gradient families, maxima for raw gradient, clipped gradient, first moment, and second moment were 6.333509e-5, 6.333466e-5, 6.333450e-5, and 6.393008e-5 (limit 3.5e-4 each; 276 direct and 0 arbitrated). Adam-rule error was 2.7879995e-5 / 3.5e-4; cross-system well-conditioned update difference was 6.479192e-6 (report-only; former limit 1.6e-3); excluded-bias maximum absolute gradient was 7.178460e-8 / 1e-6. Moving-mean error was 1.553235e-7 / 1e-5; the moving-variance assertion also passed at 1e-5, with no separate maximum included in the supplied run summary. See Held-out Validation Results. | not required    | not required       |
| S3    | complete | `PARITY_REQUIRE=1 CUDA_VISIBLE_DEVICES="" uv run --package canvas-vae --extra training --extra vendor --with pytest pytest models/canvas-vae/tests/vendor_parity -m "vendor_parity and training" -k s3 -rs` | not required             | not required    | `https://github.com/creative-graphic-design/design-generators/issues/31#issuecomment-6052063572` | The independent RICO held-out run passed the synchronized 49-step check.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | not required    | not required       |
| S4    | complete | `PARITY_REQUIRE=1 CUDA_VISIBLE_DEVICES="" uv run --package canvas-vae --extra training --extra vendor --with pytest pytest models/canvas-vae/tests/vendor_parity -m "vendor_parity and training" -k s4 -rs` | not required             | not required    | `https://github.com/creative-graphic-design/design-generators/issues/31#issuecomment-6052063572` | The independent RICO run passed exact production-loader replay for train, validation, and test.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | not required    | not required       |
| S5    | pending  | pending                                                                                                                                                                                                     | not required             | not required    | pending                                                                                          | RICO S5 remains pending until the runs' training-seed application is recorded.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | not required    | not required       |

<!-- training-stage-evidence:generated:end -->

<!-- training-stage-evidence:generated:start -->

| Stage | Status   | Command                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | Checkpoint Smoke Command                                                                                                                                                                                                                                                                 | Full-run Config                                             | Artifact                                                                                                                                                                        | Result                                                                                                                                                                                                                                    | Checkpoint Path                                                                         | Checkpoint SHA-256                                                 |
| ----- | -------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| S0    | complete | `PARITY_REQUIRE=1 CUDA_VISIBLE_DEVICES="" uv run --package canvas-vae --extra training --extra convert --with pytest pytest models/canvas-vae/tests/vendor_parity/test_canvas_vae_crello_training_parity.py -m "vendor_parity and training" -k crello_s0_s3 -rs`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | not required                                                                                                                                                                                                                                                                             | not required                                                | `models/canvas-vae/REPRODUCING.md`                                                                                                                                              | Static configuration and initialization passed.                                                                                                                                                                                           | not required                                                                            | not required                                                       |
| S1    | complete | `PARITY_REQUIRE=1 CUDA_VISIBLE_DEVICES="" uv run --package canvas-vae --extra training --extra convert --with pytest pytest models/canvas-vae/tests/vendor_parity/test_canvas_vae_crello_training_parity.py -m "vendor_parity and training" -k crello_s0_s3 -rs`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | not required                                                                                                                                                                                                                                                                             | not required                                                | `models/canvas-vae/REPRODUCING.md`                                                                                                                                              | Fixed-batch outputs and losses passed.                                                                                                                                                                                                    | not required                                                                            | not required                                                       |
| S2    | complete | `PARITY_REQUIRE=1 CUDA_VISIBLE_DEVICES="" uv run --package canvas-vae --extra training --extra convert --with pytest pytest models/canvas-vae/tests/vendor_parity/test_canvas_vae_crello_training_parity.py -m "vendor_parity and training" -k crello_s0_s3 -rs`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | not required                                                                                                                                                                                                                                                                             | not required                                                | `models/canvas-vae/REPRODUCING.md`                                                                                                                                              | Gradients, optimizer state, and batch-normalization statistics passed.                                                                                                                                                                    | not required                                                                            | not required                                                       |
| S3    | complete | `PARITY_REQUIRE=1 CUDA_VISIBLE_DEVICES="" uv run --package canvas-vae --extra training --extra convert --with pytest pytest models/canvas-vae/tests/vendor_parity/test_canvas_vae_crello_training_parity.py -m "vendor_parity and training" -k crello_s0_s3 -rs`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | `CUDA_VISIBLE_DEVICES='' uv run --locked --package canvas-vae --extra training traingen fit --config models/canvas-vae/configs/training/canvas_vae_crello.yaml --trainer.max_epochs=1 --trainer.limit_train_batches=2 --trainer.limit_val_batches=2 --trainer.check_val_every_n_epoch=1` | not required                                                | `models/canvas-vae/tests/vendor_parity/metadata/crello_s5_fc432/results.json`; `models/canvas-vae/REPRODUCING.md`                                                               | Short-run parity checks passed. The production-path loss envelope passed with three matched seeds and 1,501 updates per seed; package median 127.6308 is inside expanded original bounds 125.7289–131.5136. Batch-sequence mismatches: 0. | `.cache/canvas-vae/training-runs/crello/lightning_logs/version_1/checkpoints/best.ckpt` | `2e6c11d65f8ae5ede5f6304e2046481f9bfd297b7c74861f44feb9c5a565b378` |
| S4    | complete | `uv run --package canvas-vae --extra convert models/canvas-vae/scripts/compare_crello_s4.py --vendor-root vendor/canvas-vae --reference-run .cache/canvas-vae/crello/reference/run-1 --package-dir .cache/canvas-vae/crello/package-run-1 --fixture-dir .cache/canvas-vae/crello/fixture`                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | not required                                                                                                                                                                                                                                                                             | not required                                                | `models/canvas-vae/REPRODUCING.md`                                                                                                                                              | Production loader replay matched the vendor train, validation, and test streams.                                                                                                                                                          | not required                                                                            | not required                                                       |
| S5    | complete | `for SEED in 0 1 2; do CUDA_VISIBLE_DEVICES="${GPU}" NVIDIA_TF32_OVERRIDE=0 UV_PROJECT_ENVIRONMENT="${ENV_DIR}" uv run --frozen --no-sync --project "${SOURCE_TREE}" --package canvas-vae --extra training traingen fit --config models/canvas-vae/configs/training/canvas_vae_crello.yaml --seed_everything="${SEED}" --trainer.accelerator=gpu --trainer.devices=1 --trainer.precision=32-true --trainer.max_epochs=500 --trainer.log_every_n_steps=50 --trainer.enable_progress_bar=false --data.init_args.num_workers=8 --trainer.default_root_dir="${OUTPUT_DIR}/seed-${SEED}" --model.init_args.data_dir="${DATA_DIR}" --model.init_args.fixture_dir="${CACHE_DIR}" --data.init_args.data_dir="${DATA_DIR}" --data.init_args.fixture_dir="${CACHE_DIR}"; done` | not required                                                                                                                                                                                                                                                                             | `models/canvas-vae/configs/training/canvas_vae_crello.yaml` | `models/canvas-vae/tests/vendor_parity/metadata/crello_s5_fc432/manifest.json`; evaluation-path-parity: `.cache/canvas-vae/full-run/crello/evaluation_path_parity.receipt.json` | S5 comparison complete; three primary metrics pass. Manifest launched_at=2026-11-08T18:40:13+09:00; source_commit=58f9338e40cacb448cb45e400d600e8a5b616c8a; package seed-0 rerun commit=330dcf0bdf109914e4d0b057f74f7e13baae2b59.         | not required                                                                            | not required                                                       |

<!-- training-stage-evidence:generated:end -->

## Calibration Results

For gated quantities, each numerical threshold uses `max(old_limit, upward_round_to_two_significant_figures(1.5 × maximum_observed))`. The table reports calibration measurements; held-out normal-mode results and maxima appear in [Held-out Validation Results](#held-out-validation-results).

| Quantity                             | Population, unit, and gate status                                                                                                                    | Old limit | Maximum observed                            | New limit                               |
| ------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------- | --------- | ------------------------------------------- | --------------------------------------- |
| S0 output forward                    | 10 outputs from one 1,024-layout batch per run; maximum relative-to-max difference; asserted                                                         | 1e-5      | 1.266045e-6                                 | 1e-5                                    |
| S1 activations and logits            | One exact encoder-context tensor and 14 relative-to-max comparisons from one 1,024-layout batch per run; asserted                                    | 1e-5      | 2.916977e-6                                 | 1e-5                                    |
| S1 scalar losses                     | 12 scalars from one 1,024-layout batch per run; maximum relative-to-max difference; asserted                                                         | 1e-6      | 1.684800e-7                                 | 1e-6                                    |
| S2 raw gradients                     | 69 trainable tensors per one-step run; relative L2; asserted direct comparison                                                                       | 1.8e-4    | 2.278771e-4                                 | 3.5e-4                                  |
| S2 clipped gradients                 | 69 trainable tensors per one-step run; relative L2; asserted direct comparison                                                                       | 1.8e-4    | 2.277752e-4                                 | 3.5e-4                                  |
| S2 first Adam moments                | 69 trainable tensors per one-step run; relative L2; asserted direct comparison                                                                       | 1.8e-4    | 2.277754e-4                                 | 3.5e-4                                  |
| S2 second Adam moments               | 69 trainable tensors per one-step run; relative L2; asserted direct comparison                                                                       | 2e-4      | 2.301702e-4                                 | 3.5e-4                                  |
| S2 Adam update rule                  | 69 tensor updates, checked for each system; relative L2; asserted                                                                                    | 3.5e-4    | 2.829523e-5                                 | 3.5e-4                                  |
| S2 well-conditioned update           | 69 tensor updates; cross-system relative L2 on elements where `sqrt(v) >= 1e-5`; report-only                                                         | 1.6e-3    | 2.623599e-5                                 | none                                    |
| S2 excluded-bias gradient            | Two key-projection bias tensors × two systems; maximum absolute gradient; asserted                                                                   | 1e-6      | 6.600749e-8                                 | 1e-6                                    |
| S2 batch-normalization statistics    | Moving mean and variance, 256 values each; maximum relative-to-max difference; asserted                                                              | 1e-5      | 2.608958e-7                                 | 1e-5                                    |
| Shared S2/S3 float64 arbitration     | Only comparisons exceeding the pre-calibration direct limit; both systems compared with the same float64 step; relative L2; asserted secondary check | 2.7e-3    | 2.696621e-3                                 | 4.1e-3                                  |
| S3 synchronized total loss           | 49 scalar comparisons per complete synchronized run; relative difference; asserted                                                                   | 1e-6      | 7.353933e-7                                 | 1.2e-6                                  |
| S3 direct-gradient routing prefilter | 3,381 cross-system gradient comparisons per complete run; relative L2; asserted routing branch                                                       | 1.8e-4    | 2.702790e-3 (observed maximum, report-only) | 3.5e-4, inherited from S2 raw gradients |
| S3 Adam update rule                  | 3,381 tensor updates, checked for each system; relative L2; asserted                                                                                 | 3.5e-4    | 3.350313e-4                                 | 5.1e-4                                  |
| S3 well-conditioned update           | 3,381 tensor updates; cross-system relative L2 on elements where `sqrt(v) >= 1e-5`; report-only                                                      | 1.6e-3    | 4.037209e-3                                 | none                                    |
| S3 running variance                  | 49 comparisons of 256 values per complete synchronized run; maximum relative-to-max difference; asserted                                             | 1e-5      | 8.221208e-8                                 | 1e-5                                    |
| S2 learning-rate comparison          | One-step package vs original learning rate; relative error; explicitly excluded from recalibration and report-only                                   | 1e-7      | 4.749745e-8                                 | 1e-7 (unchanged)                        |
| S4 record and stream equality        | All RICO train, validation, and test records and production-loader replay batches; exact equality; asserted                                          | exact     | Exact record equality                       | exact (unchanged)                       |

The synchronized direct-gradient threshold uses the recalibrated one-step raw-gradient limit of `3.5e-4`. Under this pass rule, a comparison passes if its direct relative-L2 error is at most the direct threshold `D`, or if it exceeds `D` and both systems' errors against the same float64 step are at most the shared arbitration limit `R`. The literal formula would set this routing prefilter to `4.1e-3`, leaving no comparisons in the calibration set for arbitration; retaining `D = 3.5e-4` deviates from the formula in the stricter direction, because lowering `D` can only reject more. The observed `2.702790e-3` direct maximum is therefore report-only, and comparisons above `3.5e-4` must pass arbitration at `R = 4.1e-3`. This single arbitration limit is shared by S2 and S3: S3 data raised it to `4.1e-3`, while S2 arbitrated errors were at most `2.29e-4`.

Direct/arbitrated counts and maximum float64 error are report-only diagnostics, not additional gates.

## Held-out Validation Results

The table reports each held-out maximum and asserted limit; reference and calibration-set maxima appear in [Calibration Results](#calibration-results).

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
| S2 moving variance                            | 256 values; relative-to-max difference                                                                        | Passed; no standalone maximum is reported                          | 1e-5                                     |
| S3 total loss                                 | 49 scalar comparisons across the synchronized run; relative difference                                        | 3.044964e-7                                                        | 1.2e-6                                   |
| S3 synchronized gradients                     | 3,381 cross-system comparisons; direct relative L2 or float64 arbitration                                     | 3,268 direct; 113 arbitrated; maximum arbitrated error 7.491022e-4 | Direct 3.5e-4; shared arbitration 4.1e-3 |
| S3 Adam update rule                           | 3,381 tensor updates per system; relative L2                                                                  | 2.973134e-4                                                        | 5.1e-4                                   |
| S3 well-conditioned update                    | 3,381 tensors; cross-system relative L2 where `sqrt(v) >= 1e-5`; report-only                                  | 1.698453e-3                                                        | None                                     |
| S3 running variance                           | 49 comparisons of 256 values; relative-to-max difference                                                      | 8.067037e-8                                                        | 1e-5                                     |
| S4 record equality                            | 45,222 / 5,584 / 5,623 train/validation/test records; 24 gates                                                | Exact; all 24 gates passed                                         | Exact equality                           |
| S4 production-loader stream replay            | 427 stream gates across train, validation, and test replay; exact equality                                    | Exact; all 427 gates passed                                        | Exact equality                           |

## Reproduction Results

| Dataset  | System   | Status                                           | Seed scope                      | Primary metrics                                                                                          | Loss evidence                             | Artifact summary                                                              |
| -------- | -------- | ------------------------------------------------ | ------------------------------- | -------------------------------------------------------------------------------------------------------- | ----------------------------------------- | ----------------------------------------------------------------------------- |
| `rico`   | original | `blocked (training-seed application unrecorded)` | `n=3; seed application unknown` | Sreconst 93.049884 ± 0.560324 pp; layout mIoU 56.103125 ± 1.480075 pp; Sgen 92.852189 ± 0.020325 pp      | Losses for epochs 20–500 are report-only. | `.cache/canvas-vae/full-run/rico/s5_statistical_comparison.v2.json`           |
| `rico`   | package  | `blocked (training-seed application unrecorded)` | `n=3; seed application unknown` | Sreconst 93.086390 ± 0.173882 pp; layout mIoU 56.174088 ± 0.460258 pp; Sgen 92.740042 ± 0.155047 pp      | Losses for epochs 20–500 are report-only. | `.cache/canvas-vae/full-run/rico/s5_statistical_comparison.v2.json`           |
| `crello` | original | `s5-practical-reproduction`                      | `training-seed n=3`             | Sreconst 0.870650 ± 0.003522; layout mIoU 0.475711 ± 0.008227; Sgen 0.901993 ± 0.001606; all three pass. | Selected checkpoints complete 500 epochs. | `models/canvas-vae/tests/vendor_parity/metadata/crello_s5_fc432/results.json` |
| `crello` | package  | `s5-practical-reproduction`                      | `training-seed n=3`             | Sreconst 0.873021 ± 0.002683; layout mIoU 0.475874 ± 0.004098; Sgen 0.898518 ± 0.007811; all three pass. | Selected checkpoints complete 500 epochs. | `models/canvas-vae/tests/vendor_parity/metadata/crello_s5_fc432/results.json` |

RICO metrics use one final 500-epoch checkpoint per training seed per system and evaluate reconstruction and layout mIoU on 5,623 test layouts. Training-seed application is unknown, so RICO S5 remains pending. Each RICO Sgen value is the arithmetic mean of `random_total` over generation seeds 0, 1, and 2. Its primary metrics are reported in percentage points (pp).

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

The Crello comparison covers three complete 500-epoch training seeds per system and uses validation-best `best.ckpt` checkpoints.

Both systems have status `s5-practical-reproduction`. Sreconst, layout mIoU, and Sgen pass the fixed comparison rule; KL is secondary. Values below are rounded to six decimals.

| System   | Training seed | Completed epochs | Best-checkpoint epoch | Sreconst | Layout mIoU | KL (secondary) |     Sgen |
| -------- | ------------- | ---------------: | --------------------: | -------: | ----------: | -------------: | -------: |
| original | 0             |              500 |                   340 | 0.873973 |    0.475849 |       0.638760 | 0.900248 |
| original | 1             |              500 |                   420 | 0.871019 |    0.467415 |       0.627515 | 0.903411 |
| original | 2             |              500 |                   500 | 0.866959 |    0.483868 |       0.699094 | 0.902319 |
| package  | 0             |              500 |                   239 | 0.874347 |    0.476819 |       0.578528 | 0.890439 |
| package  | 1             |              500 |                   399 | 0.869933 |    0.471386 |       0.607198 | 0.906030 |
| package  | 2             |              500 |                   339 | 0.874782 |    0.479417 |       0.731349 | 0.899085 |

| Primary metric | Original mean ± sample SD | Package mean ± sample SD | Absolute mean difference | Twice pooled sample SD | Ranges overlap | Decision |
| -------------- | ------------------------: | -----------------------: | -----------------------: | ---------------------: | -------------- | -------- |
| Sreconst       |       0.870650 ± 0.003522 |      0.873021 ± 0.002683 |                 0.002370 |               0.006261 | Yes            | PASS     |
| layout mIoU    |       0.475711 ± 0.008227 |      0.475874 ± 0.004098 |                 0.000163 |               0.012999 | Yes            | PASS     |
| Sgen           |       0.901993 ± 0.001606 |      0.898518 ± 0.007811 |                 0.003475 |               0.011277 | Yes            | PASS     |

A seed that stops on non-finite training loss must complete a valid repeat before entering the three-seed comparison. If the repeat also stops early, use `recipe-unstable (documented)` and do not report a three-seed verdict.

| System   | Seed | Invalid-loss details                | Checkpoint epoch | Sreconst | Layout mIoU | KL (secondary) |     Sgen |
| -------- | ---: | ----------------------------------- | ---------------: | -------: | ----------: | -------------: | -------: |
| original |    0 | Epoch 349, batch 2                  |              340 | 0.872206 |    0.475703 |       0.619285 | 0.899012 |
| original |    1 | Epoch 302, batch 15                 |              240 | 0.873911 |    0.470760 |       0.650851 | 0.893351 |
| package  |    0 | Logged at 346; completed 500 epochs |              339 | 0.870149 |    0.468960 |       0.614124 | 0.900185 |

The package seed-2 checkpoint at epoch 339 is distinct from the package seed-0 checkpoint at the same epoch.

Package training stops after a completed batch with a non-finite loss; `test_training.py::test_non_finite_training_loss_stops_after_its_batch` verifies the behavior.

Package evaluation selects validation-best `best.ckpt`; `test_s5_seed_executor.py::test_crello_package_training_dry_run_selects_validation_best_checkpoint` verifies the route.

All six comparison lanes used the same GPU type. Package training used PyTorch 2.13.0+cu126; non-CUDA packages remained at their locked versions.

The non-finite-loss stop callback leaves loss, gradients, and parameter updates unchanged and stops after the completed batch. It does not alter the lockstep probe path. Best-checkpoint routing selects the validation-best checkpoint. These local CanvasVAE package patches are not public upstream CanvasVAE revisions:

| Local package patch                              | Commit                                                                                                                                                              |
| ------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Source-tree guard                                | [Source-tree guard package commit](https://github.com/creative-graphic-design/design-generators/commit/58f9338e40cacb448cb45e400d600e8a5b616c8a)                    |
| Non-finite-loss stop and best-checkpoint routing | [Training-stop and checkpoint-routing package commit](https://github.com/creative-graphic-design/design-generators/commit/330dcf0bdf109914e4d0b057f74f7e13baae2b59) |

Seed-specific training-config SHA-256 values are in the [Crello manifest](https://github.com/creative-graphic-design/design-generators/blob/main/models/canvas-vae/tests/vendor_parity/metadata/crello_s5_fc432/manifest.json).

### Reference-only Crello Values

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

The values below are reference-only because they came from final-epoch checkpoints; the current comparison selects validation-best `best.ckpt` for both systems.

### Report-only Metrics

For RICO, the epoch-500 `val_total_score` is a report-only validation score over 6,144 presentations per checkpoint (5,584 unique layouts and 560 repeated layouts), in native score-fraction units on [0, 1]. Logged training-loss values at completed epochs 20–500 and secondary evaluation metrics are report-only; their per-seed values and summaries are in the RICO result JSON. Crello secondary values are reference-only and do not determine the replacement comparison.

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

All 27 source-input hashes in `.cache/canvas-vae/full-run/rico/s5_statistical_comparison.v2.json` match their local files. The set contains six evaluation JSONs, six artifact-hash lists, three original test results, six training logs, three package checkpoint-gate logs, and three package metric CSVs. The JSON also identifies the comparison script by hash.

| Evidence artifact                     | SHA-256                                                            |
| ------------------------------------- | ------------------------------------------------------------------ |
| S5 comparison script                  | `ce4e5f1ff0d9ea44e1306af95f4881eeb7a25a6631733d5c7eb703c0b9a78401` |
| S5 result JSON                        | `35f43f18c5bef9ed40c0e58b1eeba6ff0dbdb0b8d542a925aa4c9a4b70664cd6` |
| Launch manifest                       | `b52d889bfc1b950237a19a512a8501b2aaac49c9b438e6f46c0cfcc8e9bcad61` |
| RICO evaluation-path parity artifact  | `2934dac2a4427d001956eea548359e4466c10e3306b9f05eb2575df8ffac6c2b` |
| Crello evaluation-path parity receipt | `fe4495c1944670d65cf63ddfc75ff8e9a55872c8789ffab7450e9be11ba9e1c7` |
| Crello comparison manifest            | `6c22a584d4d81ae7150c2ccd1b34394789b051ac5575d22645bbd5751ecf1e1d` |
| Crello comparison results             | `f78a83113329049d3e0ef2406eb6cac1c40311b0f0462a468547cbda76306583` |

## Regeneration Metadata

The complete-data references use the [source commit](https://github.com/creative-graphic-design/design-generators/commit/374e56ed7f23364cacad17d9648021631d5e9b55) and public RICO semantic-annotation archive. Original preprocessing uses Apache Beam 2.76.0 `FnApiRunner` with one worker in `in_memory` mode. The software stack is Python 3.11, TensorFlow 2.15.1, PyTorch 2.13.0, Lightning 2.6.5, Transformers 5.13.0, fp32, and `NVIDIA_TF32_OVERRIDE=0`. The reference uses TensorFlow seed 0 with op determinism and dropout 0; the package injects the original posterior noise. S2 and S3 use a direct relative-L2 gradient threshold of `3.5e-4`; above it, each system must stay within `4.1e-3` relative L2 of the same saved-state float64 step.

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

The S5 seed executor calls the Colab CLI to launch named sessions; pass the required `--hub-repo '<your-hub-repo>'` and `--colab-accelerator '<accelerator>'` values because the accelerator has no repository default.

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
