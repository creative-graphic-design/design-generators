---
icon: lucide/dumbbell
tags:
  - Training
  - Reproducibility
  - Contributors
---

# Training Reproduction

This protocol defines the evidence needed to establish package-local training reproduction and the conditions for launching full runs or making reproduction claims. It applies when no public original weights exist, retraining is the intended weight path, or the README claims trained checkpoints reproduce the original method. Package authors collect the evidence; reviewers use it to assess full-run claims. Inference-only conversion parity does not replace training evidence.

Training-first packages must prove that package-local training can reproduce the original training behavior before they claim trained-checkpoint support. A training-first package is one whose trained weights come from retraining rather than from converting public original weights. This page is the canonical protocol for staged training reproduction, evidence recording, and pull request gating.

## Stage Overview

Run stages on one explicitly selected GPU when CUDA is involved, with fixed seeds and regenerated original-implementation evidence. Generated tensors, checkpoints, images, downloaded datasets, and full-run artifacts stay out of git; commit only metadata needed to rerun the checks.

The protocol has six ordered stages, S0 through S5. S0-S2 are exact or near-exact step-level checks, S3-S4 expand that surface to repeated training and data order, and S5 is a statistical full-run claim that must be reported separately from S0-S4.

Parity commands use `PARITY_REQUIRE=1`, a fail-closed setting that treats missing local parity assets as failures; parity here means agreement with the original implementation.

Follow the stages in order. Record S0-S2 evidence in the model issue, then record S3-S4 evidence before launching any S5-scale training or evaluation or making an S5 claim. Keep all six stages in the package's `TRAINING.md`. Missing evidence stops the claim at the current stage; S5 cannot substitute for an earlier stage.

| Stage | Scope                               | Required evidence                                                                                                                                                                                                                                                                                                                                                                   |
| ----- | ----------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| S0    | Static config and initialized state | Package and original training configs, parameter counts, state-dict key mapping, optimizer defaults, scheduler defaults, dataset encoding, and initial state agree.                                                                                                                                                                                                                 |
| S1    | Fixed-batch pre-optimizer trace     | The same batch and random-number-generator (RNG) state produce matching prepared inputs, sampled noise or timesteps, model outputs, loss components, and total loss before any optimizer mutation.                                                                                                                                                                                  |
| S2    | One optimizer step                  | One backward pass and optimizer step produce matching gradients, clipped gradients when used, optimizer state, post-step parameters, and learning rate. When clipping is used, obtain clipped-gradient and post-step evidence by stepping the package optimizer through its shipped trainer, including any framework closure; calling the clipping helper directly is insufficient. |
| S3    | N training batches                  | Record the natural trajectory and add synchronized diagnostics when needed; see [S3 Evidence Recording](#s3-evidence-recording).                                                                                                                                                                                                                                                    |
| S4    | Deterministic loader stream         | The package loader reproduces the original training sample order, transforms, masks, padding, dataset-specific class ids, and validation stream under deterministic controls.                                                                                                                                                                                                       |
| S5    | Full-run statistical comparison     | Full training and evaluation compare package checkpoints against original-code checkpoints under the original evaluation protocol, with per-dataset metrics and seed scope recorded.                                                                                                                                                                                                |

Write a JSON launch manifest before training for every full S5 run. Record `source_commit`, `config`, the evaluator command and flags in `evaluator_command`, `checkpoint_rule`, and timezone-aware ISO 8601 `launched_at`. Map each prelaunch artifact path to its SHA-256 in the `artifacts` object. In the S5 Stage Evidence row's Artifact cell, cite a repository- or cache-relative path ending in `manifest.json`. Add `; evaluation-path-parity: <path>` for the separate parity artifact.

### Checkpoint Smoke Before Full Runs

The checkpoint-smoke cutoff is October 26, 2026, at 14:08 JST (UTC+09:00). Every full-scale launch at or after the cutoff requires a bounded checkpoint smoke before launch, and every new or changed S5 (full-run statistical comparison) result from a launch at or after the cutoff records that smoke. A new or changed S5 result from a launch before the cutoff records that run's own top-k checkpoint instead. Keep unchanged S5 results as recorded; do not backfill them.

For a launch at or after the cutoff, the full-run configuration must be checked in. Run that configuration through `traingen fit` for one epoch with two training and two validation batches, using only `--config <full-run-config>`, `--trainer.max_epochs=1`, `--trainer.limit_train_batches=2`, `--trainer.limit_val_batches=2`, and the optional `--trainer.check_val_every_n_epoch=1`. In the package's `TRAINING.md` Stage Evidence table, record the smoke command in the S3 (N training batches) row's `Checkpoint Smoke Command` cell, the same checked-in path in the S5 (full-run statistical comparison) row's `Full-run Config` cell and manifest `config`, and the checkpoint file evaluation loads from a top-k save plus its SHA-256 in the S3 row's `Checkpoint Path` and `Checkpoint SHA-256` cells.

For a launch before the cutoff, set the S3 `Checkpoint Smoke Command` cell to `not required` and record the full-run top-k checkpoint path and SHA-256 in the existing S3 `Checkpoint Path` and `Checkpoint SHA-256` cells. In the S3 `Result` cell, record `saved training step=<step>; manifest launched_at=<exact timezone-aware value>`; in the S5 `Result` cell, repeat that exact `manifest launched_at` value and record `source_commit=<full commit SHA>`. The S5 `Full-run Config` cell names the checked-in configuration, and `source_commit` is recorded as launch metadata only; callback matching uses the checked-in configuration at the current commit. When the manifest is available locally, its `config`, `source_commit`, and `launched_at` must match Stage Evidence. The checkpoint filename must match a top-k ModelCheckpoint configured in the full-run YAML or Lightning's default ModelCheckpoint (`save_top_k=1`, `monitor=None`, `save_last=None`); a monitor is optional. Reject any `last*.ckpt` file.

Checkpoint count and equality between Lightning `global_step` and optimizer updates remain report-only.

Before a full-scale run is considered healthy, its launch-status update (per-run progress message) confirms that it wrote its first top-k checkpoint file through the shipped ModelCheckpoint callback (configured in the checked-in full-run config; top-k means one of the saves the callback keeps under `save_top_k`). The update lists the checkpoint file path and saved training step, plus the monitored metric value, if the callback monitors one.

Before launching S5 or making an S5 claim, also complete the [evaluation-path parity prerequisite](#evaluation-path-parity-prerequisite).

## Stage Rules

An applicable rule only applies when the package uses its named component: learning-rate scheduler, timestep or importance sampler, EMA, AMP, or multi-worker loader. The protocol uses these terms the same way in its activation, effective-behavior, and topology rules. S5 launches require the lockstep minimum, GPU-bound check, production-path loss-envelope check, approved S4/S5 data path, and evaluation-path parity prerequisite. An issue amendment can change an applicable rule. A package without runnable original evaluation, or with a nondeterministic original evaluator, must document its approved route in an amendment. Existing S5 claims are grandfathered; complete the comparison before the next S5 launch or a new or updated S5 claim. Record each inapplicable rule once, with its reason, in `TRAINING.md` under `Scheduler and Recipe Notes`. Do not use an inapplicable component to skip or weaken an applicable rule or report one as a missing check.

Only an amendment comment on the model's issue can authorize a package-specific deviation from an applicable rule. Record the accepted value, amendment URL, and replaced rule once in `Scheduler and Recipe Notes`. For example: `<S4/S5 path, source, and approval record URL>`. See [AGENTS.md](https://github.com/creative-graphic-design/design-generators/blob/main/AGENTS.md#sources-of-truth) for amendment comment rules.

### Evaluation-path parity prerequisite

The evaluation-path parity artifact is required before every S5 launch and for every S5 claim. Run the same weights and evaluation inputs through the package and original evaluation paths, using the same evaluator settings and sampling seeds. Use either the S0 initial state or a converted original checkpoint for both paths. For all bitwise-mode evaluation-path comparisons, predictions must be bitwise equal. A unit in the last place (ULP) is the spacing between adjacent finite binary64 values at a given magnitude; see [Python's `math.ulp`](https://docs.python.org/3/library/math.html#math.ulp). Record the absolute difference for every metric. A metric passes if values are bitwise equal or `abs(package - original) <= 2 * math.ulp(max(abs(package), abs(original)))`, the 2-ULP bound. This retains the recorded [evaluation-parity baseline](https://github.com/creative-graphic-design/design-generators/pull/479); larger differences fail. The original evaluator's last floating-point bits vary between runs. In tolerance mode, categorical (discretized) predictions remain bitwise equal. Continuous prediction fields (float dtype with no discretization) are recorded without a field-level gate. For each field, record the maximum and p50, p99, and p99.9 absolute, relative, and float32-ULP differences. These percentiles retain the observed center and high tail of continuous-field drift; see a [measured parity example](https://github.com/creative-graphic-design/design-generators/blob/main/models/flex-dm/README.md#parity-results). For each metric computed from a continuous field, derive a stated bound by propagating the same run's measured prediction differences into the metric. The metric passes only within that bound; every other metric retains the 2-ULP rule. Record the measured cause of continuous drift in the model's README. The artifact records the same weights, evaluation inputs, evaluator settings, and sampling seeds for both systems; generative packages are stochastic. It records both systems' predictions and metric values, prediction counts, and out-of-bounds counts in the original input frame after mapping back from any resized frame. It also records both evaluator source commits and the SHA-256 hashes of the weights, inputs, and each system's prediction file. Record the artifact path and SHA-256 in the launch manifest's `artifacts` map. The S5 Stage Evidence Artifact cell cites both the launch manifest and the evaluation-path parity artifact; the stage-evidence checker rejects an S5 claim without the evaluation-path parity reference.

### Step Parity and Full-Run Parity

S0-S2 step-level parity is necessary but not sufficient for a training reproduction claim. For each dataset covered by the claim, run S5 full-run parity and never infer full-run parity from passing step-level loss, gradient, or optimizer-state checks.

When S5 diverges, diagnose the gap in this order before claiming a bug:

1. Score both checkpoints on the same evaluation samples to separate evaluation-side differences.
2. Confirm training-input bit parity to separate data-handling differences.
3. Run multi-seed S5 checks to separate sampling stochasticity.
4. Attribute the remaining gap to the training trajectory.

To separate benign training stochasticity from a training-loop or run-configuration difference, run a full training replicate with a different seed or compare per-epoch checkpoint curves. Run-to-run variance of similar magnitude points to stochasticity; a reproducible same-direction shift points to a training-loop or run-configuration difference that should be fixed or documented.

Parity thresholds are per-dataset. Here, practical parity names an accepted full-run result, while qualitative-with-caveat names a result that retains an explicit caveat. Trajectory-sensitive metrics such as saliency and occlusion can make a model practical-parity on one dataset and qualitative-with-caveat on another. The CGB-DM reproduction recorded this pattern for CGL versus PKU, where CGL reached practical parity while PKU retained saliency/occlusion caveats despite passing S0-S2 step checks; use [issue #148](https://github.com/creative-graphic-design/design-generators/issues/148) as the reference example.

### S3 Evidence Layers

S3 begins with a natural, unsynchronized multi-step trajectory using the same seed and data for both systems. If every step meets S0-S2 requirements, the natural trajectory is S3 numerical parity `PASS`, and no synchronized layer is needed. If any natural step leaves those requirements, keep the natural record and add a synchronized diagnostic. Agreement within S0-S2, alongside the retained natural evidence, is a bounded S3 numerical `PASS`. These paths use the same tolerances. For either path, report production-path loss-envelope results separately; they do not establish numerical trajectory parity. See [S3 Evidence Recording](#s3-evidence-recording) for the pre-S5 comparison.

### Activation Thresholds

Any activation threshold or warmup condition in the loss, sampler, optimizer, exponential moving average (EMA), automatic mixed precision (AMP), or scheduler path must be crossed inside S1-S3 evidence on both systems, or S0 must prove that the original run configuration never reaches it in real runs. Tiny-config evidence that never reaches the condition does not validate the corresponding branch.

### Real-Scale Lockstep Probe

Before an S5 launch and after any training-path change, run a full-scale GPU lockstep probe for 300 optimizer updates. Copy original initial weights into the package model, use deterministic framework kernels so the same seed, source, and GPU reproduce the recorded trajectory ([PyTorch deterministic algorithms](https://docs.pytorch.org/docs/stable/generated/torch.use_deterministic_algorithms.html) and [TensorFlow op determinism](https://www.tensorflow.org/api_docs/python/tf/config/experimental/enable_op_determinism)), disable TF32 through `NVIDIA_TF32_OVERRIDE=0` and each framework API ([NVIDIA's TF32 override](https://developer.nvidia.com/blog/?p=23724), [PyTorch TF32 controls](https://docs.pytorch.org/docs/stable/notes/cuda.html), and [TensorFlow TF32 control](https://www.tensorflow.org/api_docs/python/tf/config/experimental/enable_tensor_float_32_execution)), then assert and record that each framework used by the systems reports TF32 disabled at the start of the probe and both training entry points, as required by the [previous protocol](https://github.com/creative-graphic-design/design-generators/blob/ad35427d121bfc3497fda836d2c77199a8919cc4/docs/training-reproduction.md#real-scale-lockstep-probe). Reuse matching batches, tasks, prepared inputs, random draws, dropout masks, and per-step RNG reseeding across compared trajectories. Record the cross-system phase in record mode and all noise-member traces for those same 300 updates; any early stop, non-finite metric, or invalid perturbation blocks training until its cause is fixed and a complete probe is rerun. Record each update's loss, gradient norm, maximum parameter difference, sampler state, and provenance as one JSON object per line in JSONL; this established probe length is not claimed to have a statistical derivation, and is documented by the [LayoutFormer++ lockstep probe](https://github.com/creative-graphic-design/design-generators/blob/main/models/layoutformerpp/tests/vendor_parity/run_publaynet_300_lockstep.py#L333) and [CanvasVAE S5 executor](https://github.com/creative-graphic-design/design-generators/blob/main/models/canvas-vae/scripts/s5_seed_executor.py#L34).

For new attribution evidence, compare the original-to-package cross-system trajectory against exactly nineteen package noise members with IDs 1 through 19. With no ties, the minimum rank p-value is `1/(K+1)` for K noise members, so `K=19` is the smallest count allowing `p <= 0.05` (`1/20 = 0.05`; [Phipson and Smyth](https://doi.org/10.2202/1544-6115.1585)). Each member starts from the same package weights with a fresh independent optimizer. In sorted parameter-name order and [C-order flattening](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html), use a local `numpy.random.Generator(numpy.random.PCG64(member_id))` ([PCG64](https://numpy.org/doc/stable/reference/random/bit_generators/pcg64.html) guarantees a fixed seed yields the same integer stream); draw `integers(0, 2, size=numel, dtype=numpy.int8)` once per tensor ([integers API](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.integers.html) uses a half-open range and supports the requested dtype; [NumPy dtypes](https://numpy.org/doc/stable/user/basics.types.html)), map zero to negative infinity and one to positive infinity, and apply `nextafter` once to every finite float32 parameter. Here, one ULP means the smallest representable change from a float32 value in the selected direction: `nextafter` returns its adjacent representable floating-point value ([NumPy](https://numpy.org/doc/stable/reference/generated/numpy.nextafter.html), [PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.nextafter.html)). The previous protocol used the same magnitude, moving every parameter one float32 representable value toward positive infinity ([protocol at the base revision](https://github.com/creative-graphic-design/design-generators/blob/ad35427d121bfc3497fda836d2c77199a8919cc4/docs/training-reproduction.md#real-scale-lockstep-probe)). Do not perturb buffers or optimizer state. Reject non-float32 or non-finite parameters, overflow, and shared-storage parameters. Record the NumPy version, ordered names, member ID, sign hash, before/after state hashes, and changed-scalar count.

For each update from 1 through 300, compute `abs(other_loss - base_loss) / max(abs(base_loss), 2**-23)`, using the original loss as the cross-system base and the unperturbed package loss as each noise base; this 300-update interval follows the [LayoutFormer++ probe](https://github.com/creative-graphic-design/design-generators/blob/main/models/layoutformerpp/tests/vendor_parity/run_publaynet_300_lockstep.py#L333) and [CanvasVAE executor](https://github.com/creative-graphic-design/design-generators/blob/main/models/canvas-vae/scripts/s5_seed_executor.py#L34). `2**-23` is float32 machine epsilon as defined by [NumPy's floating-point limits](https://numpy.org/doc/stable/reference/generated/numpy.finfo.html). Score each trajectory by sorting its 300 discrepancies in float64 and averaging the 150th and 151st values (one-based; `300 / 2 = 150`, then `150 + 1 = 151`). Let `b` count noise scores greater than or equal to the cross score and compute `p = (1 + b) / 20`; attribution FAIL occurs only when `b = 0` (`p = 1 / 20 = 0.05`). Ties count against rejection. There is no additional tolerance. First exceedances above `1e-3` are diagnostics only and never decide attribution; [issue #31 records the reporting role of the threshold](https://github.com/creative-graphic-design/design-generators/issues/31#issuecomment-6719758806). With 19 noise members plus the cross score, the minimum possible p-value is `1 / 20 = 0.05`, the 5% boundary.

Every cross and noise trace must contain all 300 finite, ordered updates, following the established [LayoutFormer++ probe](https://github.com/creative-graphic-design/design-generators/blob/main/models/layoutformerpp/tests/vendor_parity/run_publaynet_300_lockstep.py#L333) and [CanvasVAE executor](https://github.com/creative-graphic-design/design-generators/blob/main/models/canvas-vae/scripts/s5_seed_executor.py#L34); all nineteen unique members must be present so the rank uses the declared K=19 ensemble (`p_min = 1/(K+1) = 1/20 = 0.05`, [Phipson and Smyth](https://doi.org/10.2202/1544-6115.1585)). Missing or malformed traces, invalid perturbations, mismatched source or exogenous-stream evidence, or non-finite values produce execution INVALID; a numerical FAIL and a resource-stop INCONCLUSIVE are separate statuses. Each status blocks progression. The shared numeric evaluator checks trace values and member completeness; each runner remains responsible for proving source provenance and matching data, task, prepared-input, draw, dropout, and RNG streams. Report all member scores, diagnostics, receipts, and statuses without score-dependent replacement, retries, or early acceptance.

Under exchangeability of the cross-system and noise scores, a defect-free package has at most a 5% false-fail probability per scalar comparison. Packages with multiple gated scalar objectives must account for every comparison and cannot claim 5% per dataset without a separate joint design. Passing is bounded consistency evidence, not proof of equivalence. This rank calculation follows the finite-sample permutation correction of [Phipson and Smyth (2010)](https://doi.org/10.2202/1544-6115.1585); ensemble consistency testing has precedent in [Baker et al. (2015)](https://gmd.copernicus.org/articles/8/2829/2015/), whose empirical calibration is not transferred to training.

Report each trajectory's first relative-loss difference above `1e-3` (whose diagnostic role is recorded in [issue #31](https://github.com/creative-graphic-design/design-generators/issues/31#issuecomment-6719758806)) with the state having the largest parameter difference at that update; diagnostics do not affect attribution. Probe throughput is report-only. Keep probe scripts under `.cache` or in explicitly requested `tests/vendor_parity` tooling, and do not commit generated artifacts.

Accepted S3 results retain the rule and source under which they were recorded; they are not relabeled as passing this rule. A package runner adopts the shared implementation the next time it runs an S3 probe. Until then, its output cannot count as new-rule evidence for a new launch. Natural, synchronized, one-step, production-path loss-envelope, and later-stage requirements remain separate and unchanged.

### Vendor Stack Modes

Choose the adapter that matches the original implementation and state the mode in `TRAINING.md`. A vendor adapter is a test harness that exposes the original training step to the same comparison points as the package.

| Mode          | Use when                                                                | Adapter expectation                                                                                                                                                                              |
| ------------- | ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Lightning     | The original training loop is a Lightning module or trainer.            | Compare package [`LightningModule`](https://lightning.ai/docs/pytorch/stable/common/lightning_module.html) traces against the original module/trainer state without replacing the package model. |
| accelerate    | The original loop uses Hugging Face Accelerate or distributed wrappers. | Build a single-process deterministic adapter that preserves the original prepare, backward, optimizer, and scheduler order.                                                                      |
| plain PyTorch | The original loop is hand-written PyTorch.                              | Wrap the original step in a local reference adapter that exposes the same S0-S2 trace points as the package training module.                                                                     |

Vendor adapters are test harnesses only. Production package code must remain package-local and must not import the original implementation outside explicitly requested vendor-parity tests and documentation.

### Effective-Behavior Rule

The reproduction target is the original code's effective runtime behavior under its documented run command on the reference hardware, not the code's apparent intent. Before writing S1 fixtures, enumerate every state-dependent or device-dependent branch in the original training step, including loss-aware samplers, importance samplers, EMA warmups, AMP scale state, schedule gates, and buffer `.to(device)` update patterns.

For every enumerated branch, add an S0 assertion proving which branch executes in the original run configuration. If the original has a defect that silently disables a feature, the defect is part of the reproduction target; document it in `TRAINING.md` and codify it in an S0 regression assertion so it cannot silently un-break.

### Topology Guard

Package-model topology parity is a hard S0/S1 requirement. The package model must be in the training loop for every package-side check. Injecting the original model into a package trainer verifies only wrapper order; it is not package parity.

Every training-first package must include a named `test_s0_*` topology test before S1/S2 can be trusted. The test must assert all of the following mechanically:

- Parameter-count equality between the original model and package model for the active dataset/config.
- State-dict key coverage under an explicit name map, with missing keys rejected and every extra key explicitly enumerated and justified in an allowlist. Silent tolerance of unexpected keys is prohibited.
- Same-seed same-input forward equality with original weights copied into the package model, using the same encoded inputs, timesteps or noise, masks, and conditioning state.
- Schedule and derived-buffer equality at real dataset scale for every claimed dataset, not only tiny configs.
- Optimizer, EMA, and sampler static-state equality, including proof of which sampler branch is active in both systems.
- Tokenizer and dataset static-value equality, including vocab size, sequence length, and special ids.
- The S1/S2 package trace is produced by the package model, not by an original model object injected into the package wrapper.

Trace-surface checks and fixture-existence checks do not count as S0. If any topology guard fails, stop the S-stage claim at the failing check, document the mismatch in `TRAINING.md`, and do not launch S5 as evidence of reproduction.

### Scheduler Cadence Guard

Step-level schedulers such as warmup plus cosine decay must be wired with their original update cadence. Injecting them through [`LightningCLI`](https://lightning.ai/docs/pytorch/stable/cli/lightning_cli.html)'s top-level `lr_scheduler` field makes Lightning treat the scheduler as `interval="epoch"` unless the optimizer return value says otherwise. The run can then train for every step at the warmup-scale learning rate: loss may stay close to the original trace while generated quality collapses.

For schedulers that step every optimizer update, return the scheduler from `configure_optimizers()` with `{"scheduler": scheduler, "interval": "step"}` or inject the scheduler through `model.init_args` and construct the Lightning optimizer configuration explicitly. S2/S3 evidence must confirm that `scheduler.last_epoch` follows `trainer.global_step` and that the first few hundred learning-rate values match the original implementation.

### Dataset Coverage

S5 must cover every dataset that the original implementation trains on for the checkpoints or claims being documented. Record status per dataset even when the PR implements only one package.

Use these status values in `TRAINING.md`:

- `s5-bit-parity`: Package and original metrics and losses are bit-identical for this dataset and seed scope.
- `s5-practical-reproduction`: Full S5 metrics fall within the accepted per-dataset parity thresholds without bit-level equality; see [Step Parity and Full-Run Parity](#step-parity-and-full-run-parity).
- `s5-partial (<N>/<M> metrics within threshold)`: S5 is complete, but only the stated number of dataset metrics meet the accepted threshold.
- `recipe-unstable (documented)`: The original training recipe itself gives unstable results across seeds; the interpretation paragraph documents the instability.
- `not-yet-run (<tracking ref>)`: S5 evidence is not yet available for this dataset; the parenthetical links the issue or pull request that tracks the run.
- `blocked (<reason>)`: Required data, original code, assets, or compute are unavailable; the parenthetical states the reason.

A dataset the package does not claim uses `not-yet-run (<tracking ref>)` or `blocked (<reason>)` and the conclusion states it is not claimed.

Partial dataset coverage must be stated in the conclusion and table. A README or model card must not imply general training reproduction if S5 exists for only a subset of the original training datasets.

### Seed Policy

Training-seed n=3 is the target evidence for S5. Train the original implementation and the package implementation with three corresponding training seeds, then evaluate each final checkpoint under the agreed evaluation protocol.

Evaluation-seed n=3 on a single original/package training pair is acceptable interim evidence when full retraining is still running or too expensive for the current PR. It must be labeled `evaluation-seed n=3`, not `training-seed n=3`, and the text must state that true training-seed n=3 requires additional full runs.

Evaluation-seed evidence is weaker than training-seed evidence because it tests sampling or evaluation variance for one trained checkpoint, not retraining variance. For example, a LayoutFlow PubLayNet report that evaluates one checkpoint with three evaluation seeds must be described as `evaluation-seed n=3` interim evidence unless three matched original/package training runs also exist.

Single-seed evidence can unblock diagnosis, but it is not enough for a final reproduction claim unless the model issue explicitly narrows the claim.

#### Seed-paired claims

A seed-paired claim requires evidence from the real training entrypoints showing when and where each seed is applied. Record the seed scope, a pre-model RNG digest, a pre-loader RNG digest, and the first loader sample IDs for each system. Matching numeric seed values alone do not establish paired model initialization or paired training streams when the entrypoints apply those seeds at different times.

## Operating Details

### GPU Placement

Use `scripts/pick_free_gpus.sh <N> [exclude_csv]` before launching S5-style multi-job verification runs. The helper sorts GPUs by used memory and prints indices for the least-loaded devices, so launchers can fill idle GPUs with one job per GPU instead of hard-coding a few indices. Pass currently reserved devices, such as long-running dataset jobs, through `exclude_csv`.

Before launching the full-run seed set, run one seed briefly and confirm that the step loop is GPU-bound, with sustained GPU utilization and board power near the device limit and per-process CPU well below one saturated core. If the loop is CPU-bound, tune DataLoader workers and logging frequency within the vendor recipe first because a faster GPU shortens only the GPU fraction. The worker count changes the realized sequence of any randomness inside the dataset's `__getitem__` (PyTorch seeds each worker from the base seed plus its index), so keep the vendor's worker count for stages that compare a single seed bitwise and record any change made for full-run stages. Batch size and precision changes alter parity and require explicit approval.

```bash
mapfile -t gpus < <(scripts/pick_free_gpus.sh 6 "3,7")
CUDA_VISIBLE_DEVICES="${gpus[0]}" setsid ./train-one-seed.sh &
```

### Evidence Recording

Each training-first package should include `models/<package>/TRAINING.md`. Its `Reproduction Results` section is the durable summary; issue comments and PR bodies may quote it, but they must not be the only place where the result lives.

When auditing a pickle or Torch artifact on CPU, set `CUDA_VISIBLE_DEVICES=""` and pass `map_location="cpu"` to loaders that support it. CUDA-tagged tensors retain their device tags in serialized artifacts, so a CPU audit that does not hide CUDA can initialize an unintended GPU or fail before the artifact is inspected.

Use [docs/templates/TRAINING.template.md](templates/TRAINING.template.md) as the canonical `TRAINING.md` structure. Complete its required sections, result tables, evidence fields, and Comparison Scope for every claimed dataset.

The [training evidence checker](../scripts/check_training_stage_evidence.py) validates typed evidence fields, structural stage gates, S3 checkpoint-smoke argv, path forms, allowed placeholders, and synchronization between YAML records and generated Stage Evidence tables. Its prose check detects configured S5-claim phrases in authored prose outside generated tables; it does not interpret general English or shell syntax.

Reviewers assess whether commands can be rerun, listed seeds were applied, result text has the stated meaning, and cited artifacts support the claims. A passing checker result or a grandfathered baseline entry does not establish those facts. Document an unavailable artifact or untracked helper as a replay limitation until its source or generation command is available, and keep historical measurements separate from evidence that authorizes a new run or a broader reproduction claim.

### S3 Evidence Recording

Record the natural multi-step layer for every model with the same seed and data on both systems. Repeat it to measure the run-to-run envelope, and preserve per-step state drift, loss, gradients, post-step parameters, learning rates, the first divergence, and the envelope even when every step is within those requirements.

When natural evidence leaves the S0-S2 requirements, record the synchronized layer at every optimizer boundary. Synchronize model parameters and buffers, optimizer state, and scheduler state before the next batch, then apply the existing S0-S2 comparisons. Copy optimizer state with a `deepcopy` before `load_state_dict()` and assert independent storage for every tensor-valued state after loading. In the repository's checked torch `2.6.0+cu124` and `2.8.0+cu128` environments, same-device optimizer-state loading was empirically observed to share storage without this protection. This is an observation of those evidence runs, not a general PyTorch specification; the copy and assertion are the fail-closed requirement.

Before any S5 launch, run the original and shipped package training entry points for each claimed dataset on the same S4-verified deterministic stream, using at least three matched training seeds and resolved production configs. Each system follows its own model and optimizer initialization path; the package optimizer is stepped by its shipped trainer, and no original parameters, buffers, or optimizer state are copied into the package run. Record the batch sequence at every optimizer update. Give this comparison its own interval, independent of natural S3 length: run at least 1,500 completed optimizer updates per optimizer. This is five times the 300-update lockstep minimum, giving initialization or optimizer-path differences 1,200 more updates to shift the aggregate beyond seed-to-seed variation; the median over the full interval makes the decision depend on the sustained loss scale rather than isolated events. Derive the reference only from original production-entry-point runs over that same interval and stream, never from natural S3 adapter runs.

See the [production-path comparison rationale in PR #472](https://github.com/creative-graphic-design/design-generators/pull/472).

For each optimizer, compare the exact scalar objective used for its update; if it combines weighted loss terms, compare their actual sum, and if training uses multiple optimizers, gate each optimizer objective separately. Count completed `optimizer.step()` calls from 1 independently for each optimizer; gradient-accumulation batches and framework closure calls do not advance the update count. Align values at the original logger's native update indices; when the original logs periodically, compare only those emitted indices without editing vendor code or interpolating between events. If an original value is smoothed, record the exact rule and apply the same operation to package values over the corresponding optimizer updates. For each original seed and matched package run, take the median of aligned values across the full interval. Let `a` and `b` be the minimum and maximum original seed medians and `w = b - a`; compute one package summary as the median of the package run medians for that objective, and pass it only when it is within the inclusive expanded original range `[a - w, b + w]`.

The one-range margin on each side accommodates finite-sample endpoints while still flagging a package aggregate more than one observed seed spread beyond original behavior; this is a screening boundary, not a statistical-equivalence claim or a guarantee that every defect will move the aggregate outside it. At the three-seed minimum, under a screening model that treats this package summary as one independent draw from the distribution of original per-seed summaries, the approximate false-reject rate is 13% (87% pass). A failure should prompt diagnosis or additional original production seeds; one failure alone is not proof of a defect. Per-event differences are report-only. If three matched original and package runs or the full 1,500-update comparison are unavailable, complete them before S5. Record commands, source commits, resolved configs, initialization paths, S4 stream and seed alignment, optimizer/update mapping, objective definitions, logger intervals and smoothing, per-seed medians, original range and width, expanded bounds, package summaries, and result in an artifact cited by the S3 Stage Evidence row.

For either numerical path, report the production logger, checkpoint, and scheduler wiring as a separate result alongside the production-path loss comparison. Report the natural, synchronized, and production-path results independently, retain the natural record, and do not widen a tolerance or add a threshold without an explicit numerical justification.

Per-model `TRAINING.md` files must be result-focused. Open with the conclusion, including the reproduction verdict, covered datasets, numeric metrics, and seed scope. Include only the reproducible training, evaluation, conversion, and smoke-test procedure that maintainers should rerun. Do not include discarded attempts, failed diagnostic narratives, or process history; move that material to issue discussion only when it is still useful. The CGB-DM update is a good example of a conclusion-first report with numeric evidence and copy-pasteable commands; see [pull request #167](https://github.com/creative-graphic-design/design-generators/pull/167) for the CGB-DM example.

Write `Reproduction Results` in this order:

1. A conclusion-first paragraph stating the overall verdict, covered datasets, seed scope, and any partial coverage.
2. One merged table with dataset, system, status, seed scope, primary metrics, and loss evidence.
3. A short interpretation paragraph for deviations, mixed metrics, or known caveats.
4. Evidence locations for non-committed local artifacts, using repository-relative paths such as `.cache/<package>/...`.
5. Copy-pasteable commands to regenerate the package run, original-code run, evaluation, conversion, and [`from_pretrained`](https://huggingface.co/docs/transformers/main_classes/model) smoke test.

Use this table shape unless a model requires extra metric columns:

| Dataset     | System   | Status                      | Seed scope          | Primary metrics         | Loss evidence    | Artifact summary       |
| ----------- | -------- | --------------------------- | ------------------- | ----------------------- | ---------------- | ---------------------- |
| `<dataset>` | original | `s5-practical-reproduction` | `training-seed n=3` | `<metric mean +/- std>` | `<loss summary>` | `.cache/<package>/...` |
| `<dataset>` | package  | `s5-practical-reproduction` | `training-seed n=3` | `<metric mean +/- std>` | `<loss summary>` | `.cache/<package>/...` |

### Comparison Scope

Comparison Scope records the evaluation setup for each dataset comparison. Use one row with `System` set to `both` when the evaluator, test split, checkpoint-selection rule, and sample count apply to both systems. Use separate `package` and `original` rows when any of these values differs. The four scope fields state the evaluator used, the evaluated test split, the rule that selects the checkpoint entering evaluation, and the sample count. Sample count is the metric denominator for the reported metrics.

| Dataset     | System | Evaluator     | Test split | Checkpoint-selection rule | Sample count                      |
| ----------- | ------ | ------------- | ---------- | ------------------------- | --------------------------------- |
| `<dataset>` | both   | `<evaluator>` | `<split>`  | `<rule>`                  | `<N> layouts per evaluation seed` |

The Comparison Scope `Evaluator` cell equals the manifest's `evaluator_command`, including its command and flags. The `Checkpoint-selection rule` cell equals the manifest's `checkpoint_rule`.

Commands must run from the repository root and must not depend on untracked helper scripts unless the command that creates them is shown. This lets reviewers replay the evidence.

## Pull Request Gates

Pull requests for models whose only weight path is self-training must stay draft until S5 is confirmed for the claimed datasets. For S0-S4 infrastructure-only PRs, the PR body, README, and `TRAINING.md` must say that trained-checkpoint reproduction is not yet claimed. When S5 covers only some datasets, state partial coverage in `TRAINING.md`, the README, and the PR body.

Before applying the `parity-verified` label to an issue, follow the [model-conversion acceptance rule](https://github.com/creative-graphic-design/design-generators/blob/main/.agents/skills/design-generators-model-conversion/SKILL.md#establish-inference-parity).

```bash
CUDA_VISIBLE_DEVICES=<gpu-index> PARITY_REQUIRE=1 \
  uv run --package <package> --extra training --extra vendor pytest \
  models/<package>/tests/vendor_parity -m "vendor_parity and training" -rs
```

The package rerun must use the package model in the loop, include the topology guard, and confirm each claimed dataset's stated S5 status.

### Regression Rule

After any change to the training path, including modules, losses, samplers, configs, or data pipelines, staged evidence at or above the lowest affected stage is void. Rerun the ladder from that stage with `PARITY_REQUIRE=1` before any S5 launch or relaunch; fixing the path and immediately relaunching S5 is prohibited.

If a package run degenerates while the original self-recovers, or if a checkpoint resume degenerates again, stop consuming compute on resumes and restarts. Run the real-scale lockstep probe before launching another S5 attempt.

## Writing Rules for Reader-Facing Documentation

- Follow the [Reader-First Documentation](https://github.com/creative-graphic-design/design-generators/blob/main/AGENTS.md#reader-first-documentation) rules in `AGENTS.md`.
