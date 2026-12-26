---
icon: lucide/dumbbell
tags:
  - Training
  - Reproducibility
  - Contributors
---

# Training Reproduction

Follow this page to show that a package in this repository trains a model the way the original code does. It defines the checks to run, the results that count, and the conditions for starting a full training run or claiming that training is reproduced.

It applies when any of these is true:

- No public original weights exist.
- Retraining is the intended way to get the weights.
- The README claims that trained checkpoints reproduce the original method.

Package authors collect the evidence, and reviewers use it to assess full-run claims. Showing that converted weights give the same inference output does not replace training evidence.

A training-first package is one whose trained weights come from retraining rather than from converting public original weights. Such a package must prove that its own training can reproduce the original training behavior before it claims trained-checkpoint support.

On this page, *parity* means agreement with the original implementation. This page is the source of truth for the training stages, for how to record evidence, and for the pull request requirements.

## Stage Overview

The work has six stages, S0 to S5, and each builds on the one before. S0-S2 compare single steps and must match exactly or nearly exactly. S3 and S4 extend the comparison to repeated training and data order. S5 compares full training runs statistically and must be reported separately from S0-S4.

| Stage | What is compared | Required evidence |
| --- | --- | --- |
| S0 | Static config and initialized state | Package and original training configs, parameter counts, state-dict key mapping, optimizer defaults, scheduler defaults, dataset encoding, and initial state agree. |
| S1 | One fixed batch, before the optimizer runs | The same batch and random-number-generator (RNG) state give matching prepared inputs, sampled noise or timesteps, model outputs, loss components, and total loss. |
| S2 | One optimizer step | One backward pass and optimizer step give matching gradients, clipped gradients when used, optimizer state, post-step parameters, and learning rate. |
| S3 | N training batches | The unsynchronized trajectory of both systems, plus synchronized diagnostics when needed; see [S3 Evidence Recording](#s3-evidence-recording). |
| S4 | Deterministic loader stream | Under deterministic controls, the package loader reproduces the original training sample order, transforms, masks, padding, dataset-specific class ids, and validation stream. |
| S5 | Full training runs | Package checkpoints are compared with original-code checkpoints under the original evaluation protocol. Per-dataset metrics and seed scope are recorded. |

When S2 uses gradient clipping, step the package optimizer through its shipped trainer, including any framework closure, to get the clipped-gradient and post-step evidence. Calling the clipping helper directly is not enough.

These rules apply to every stage:

- **Order.** Follow the stages in order. Missing evidence stops the claim at the current stage, and S5 cannot substitute for an earlier stage.
- **Recording.** Record S0-S2 evidence in the model issue. Then record S3-S4 evidence before launching any S5-scale training or evaluation and before making an S5 claim. Keep all six stages in the package's `TRAINING.md`.
- **Setup.** When CUDA is involved, run stages on one explicitly selected GPU. Use fixed seeds, and regenerate the evidence from the original implementation.
- **Missing assets.** Parity commands set `PARITY_REQUIRE=1`, which makes missing local parity assets a failure.
- **Git.** Keep generated tensors, checkpoints, images, downloaded datasets, and full-run artifacts out of git. Commit only the metadata needed to rerun the checks.

### Launch Manifest

Before training for every full S5 run, write a JSON file that fixes what will be run and how it will be scored. It has these fields:

| Field | Value |
| --- | --- |
| `source_commit` | The commit of this repository that the run uses. |
| `config` | The training configuration. |
| `evaluator_command` | The evaluator command and its flags. |
| `checkpoint_rule` | The rule that selects the checkpoint to evaluate. |
| `launched_at` | The launch time in ISO 8601 format, with its timezone. |
| `artifacts` | An object that maps the path of each prelaunch artifact to its SHA-256. |

In the S5 row of the Stage Evidence table in `TRAINING.md`, the Artifact cell cites this file by a repository- or cache-relative path ending in `manifest.json`. After it, add `; evaluation-path-parity: <path>` for the separate [evaluation-path parity](#evaluation-path-parity-prerequisite) artifact.

### Checkpoint Smoke Before Full Runs

A checkpoint smoke is a very short run of the full-run configuration. It shows that the configured callback writes the checkpoint that evaluation will load.

The rule depends on when the full run is launched. The cutoff is October 26, 2026, at 14:08 JST (UTC+09:00).

- **Launch at or after the cutoff:** every full-scale launch requires a bounded checkpoint smoke first. Every new or changed S5 result from such a launch records that smoke.
- **Launch before the cutoff:** a new or changed S5 result records that run's own top-k checkpoint instead.
- **Unchanged S5 results:** keep them as recorded; do not backfill them.

A top-k checkpoint is one of the saves that Lightning's `ModelCheckpoint` callback keeps under `save_top_k`.

#### For every launch

For every new or changed S5 result, from a launch before or after the cutoff, the evidence checker requires that:

- The `Full-run Config` cell names a checked-in configuration. If the manifest is available locally, its `config` names the same path, either as a string or as `shipped_source` inside an object.
- The checkpoint filename matches a top-k `ModelCheckpoint` configured in the full-run YAML. If the YAML configures no `ModelCheckpoint`, Lightning's default one applies (`save_top_k=1`, `monitor=None`, `save_last=None`). A monitor is optional.
- The checkpoint is not a `last*.ckpt` file.

The filename is matched against the checked-in configuration at the current commit, not at the launch commit.

#### Launch at or after the cutoff

1. Check in the full-run configuration.
2. Run that configuration through `traingen fit` for one epoch with two training and two validation batches. Use only these arguments; the last one is optional:

    ```text
    --config <full-run-config>
    --trainer.max_epochs=1
    --trainer.limit_train_batches=2
    --trainer.limit_val_batches=2
    --trainer.check_val_every_n_epoch=1
    ```

3. Record the smoke in the Stage Evidence table of the package's `TRAINING.md`:

    | Row | Cell | Value |
    | --- | --- | --- |
    | S3 | `Checkpoint Smoke Command` | The smoke command. |
    | S3 | `Checkpoint Path` | The checkpoint file that evaluation loads, taken from a top-k save. |
    | S3 | `Checkpoint SHA-256` | The SHA-256 of that file. |
    | S5 | `Full-run Config` | The checked-in configuration path. The manifest's `config` has the same path. |

#### Launch before the cutoff

Record the full run's own checkpoint in the same table:

| Row | Cell | Value |
| --- | --- | --- |
| S3 | `Checkpoint Smoke Command` | `not required` |
| S3 | `Checkpoint Path` | The full run's top-k checkpoint path. |
| S3 | `Checkpoint SHA-256` | The SHA-256 of that file. |
| S3 | `Result` | `saved training step=<step>; manifest launched_at=<exact timezone-aware value>` |
| S5 | `Result` | The same `manifest launched_at` value, and `source_commit=<full commit SHA>`. |
| S5 | `Full-run Config` | The checked-in configuration path. |

If the manifest is available locally, its `source_commit` and `launched_at` must also match the Stage Evidence table. `source_commit` is recorded as launch metadata only.

#### After the launch

A full-scale run counts as healthy only after its launch-status update, the progress message for that run, confirms that the run wrote its first top-k checkpoint. The file must come from the shipped `ModelCheckpoint` callback in the checked-in full-run config. The update lists the checkpoint file path and the saved training step. If the callback monitors a metric, it also lists that metric's value.

The number of checkpoints, and whether Lightning's `global_step` equals the number of optimizer updates, are reported but never decide pass or fail.

## Stage Rules

### Requirements for every S5 launch

Every S5 launch requires all of these:

- the 300-update [real-scale lockstep probe](#real-scale-lockstep-probe);
- the GPU-bound check in [GPU Placement](#gpu-placement);
- the [production-path loss comparison](#production-path-loss-comparison);
- an approved S4/S5 data path; [Data Sources](data-sources.md) lists the approved sources;
- the [evaluation-path parity prerequisite](#evaluation-path-parity-prerequisite), which is also required for every S5 claim.

The launch also needs its [manifest](#launch-manifest) and, from the cutoff onward, a [checkpoint smoke](#checkpoint-smoke-before-full-runs).

S5 claims made before the production-path loss comparison was required stay valid without it. Complete that comparison before the next S5 launch, or before a new or updated S5 claim.

### Rules that depend on a component

Some rules name a component: a learning-rate scheduler, a timestep or importance sampler, an exponential moving average (EMA), automatic mixed precision (AMP), or a multi-worker loader. Such a rule applies only when the package uses that component. The terms have the same meaning in the activation, effective-behavior, and topology rules below.

Record each inapplicable rule once, with its reason, in `TRAINING.md` under `Scheduler and Recipe Notes`. Do not use an inapplicable component to skip or weaken an applicable rule, and do not report an inapplicable rule as a missing check.

### Deviations need an amendment

Only an amendment comment on the model's issue can authorize a package-specific deviation from an applicable rule. [AGENTS.md](https://github.com/creative-graphic-design/design-generators/blob/main/AGENTS.md#sources-of-truth) has the rules for amendment comments. Record the accepted value, the amendment URL, and the replaced rule once in `Scheduler and Recipe Notes`. For example: `<S4/S5 path, source, and approval record URL>`.

A package without a runnable original evaluation, or with a nondeterministic original evaluator, must document its approved route in an amendment.

### Evaluation-path parity prerequisite

This check shows that the package and the original code score the same model the same way. Without it, a difference in S5 metrics could come from evaluation instead of training. Its artifact is required before every S5 launch and for every S5 claim.

Run the same weights and evaluation inputs through the package and original evaluation paths, with the same evaluator settings and sampling seeds. For both paths, use either the S0 initial state or a converted original checkpoint.

The comparison runs in one of two modes:

| Value | Bitwise mode | Tolerance mode |
| --- | --- | --- |
| Categorical (discretized) predictions | Bitwise equal | Bitwise equal |
| Continuous predictions (float dtype, no discretization) | Bitwise equal | Differences recorded; no limit on the field itself |
| Metrics computed from a continuous field | 2-ULP bound | Within a bound derived from the measured prediction differences |
| All other metrics | 2-ULP bound | 2-ULP bound |

**The 2-ULP bound.** A unit in the last place (ULP) is the spacing between adjacent finite binary64 values at a given magnitude; see [Python's `math.ulp`](https://docs.python.org/3/library/math.html#math.ulp). A metric passes if the values are bitwise equal or `abs(package - original) <= 2 * math.ulp(max(abs(package), abs(original)))`. Larger differences fail. The bound exists because the original evaluator's last floating-point bits vary between runs; [pull request #479](https://github.com/creative-graphic-design/design-generators/pull/479) records the baseline. Record the absolute difference for every metric.

**Continuous fields in tolerance mode:**

- For each field, record the maximum and the p50, p99, and p99.9 of the absolute, relative, and float32-ULP differences. The percentiles show both the typical difference and the high tail.
- For each metric computed from a continuous field, derive a stated bound by propagating the same run's measured prediction differences into the metric. The metric passes only within that bound.
- Record the measured cause of the continuous drift in the model's README. The [Flex-DM README](https://github.com/creative-graphic-design/design-generators/blob/main/models/flex-dm/README.md#parity-results) is an example.

The artifact records:

- that both systems used the same weights, evaluation inputs, evaluator settings, and sampling seeds, because generative packages are stochastic;
- both systems' predictions and metric values;
- both systems' prediction counts and out-of-bounds counts, measured in the original input frame after mapping back from any resized frame;
- both evaluator source commits;
- the SHA-256 of the weights, the inputs, and each system's prediction file.

Record the artifact's path and SHA-256 in the launch manifest's `artifacts` map, and cite the artifact beside the [launch manifest](#launch-manifest) in the S5 Artifact cell. The stage-evidence checker rejects an S5 claim without that reference.

### Step Parity and Full-Run Parity

Matching single steps (S0-S2) is necessary but not sufficient for a training reproduction claim. Run the full S5 comparison for each dataset the claim covers. Never infer it from passing loss, gradient, or optimizer-state checks.

When S5 results differ, find the cause in this order before claiming a bug:

1. Score both checkpoints on the same evaluation samples, to separate evaluation-side differences.
2. Confirm that the training inputs are bitwise equal, to separate data-handling differences.
3. Run multi-seed S5 checks, to separate sampling randomness.
4. Attribute the remaining gap to the training trajectory.

To tell ordinary training randomness from a difference in the training loop or run configuration, run a full training replicate with a different seed, or compare per-epoch checkpoint curves. Run-to-run variance of similar size points to randomness. A reproducible shift in the same direction points to a training-loop or run-configuration difference, which should be fixed or documented.

Thresholds are set per dataset, so a model can have different results on different datasets. "Practical parity" names an accepted full-run result. "Qualitative-with-caveat" names a result that keeps an explicit caveat. Metrics that are sensitive to the trajectory, such as saliency and occlusion, can cause the split.

CGB-DM is the [reference example](https://github.com/creative-graphic-design/design-generators/issues/148). It reached practical parity on CGL. On PKU it passed the S0-S2 checks but kept saliency and occlusion caveats.

### Activation Thresholds

Some branches of the loss, sampler, optimizer, EMA, AMP, or scheduler start only after a threshold or warmup. S1-S3 evidence must cross every such condition on both systems, or S0 must prove that the original run configuration never reaches it in real runs. A tiny config that never reaches the condition does not validate that branch.

### Real-Scale Lockstep Probe

A lockstep probe trains the original model and the package model side by side on the same batches and random draws, and compares their losses at every optimizer update. It asks whether the two systems drift apart more than the package drifts from itself after the smallest possible change to its starting weights.

Run a full-scale GPU probe of 300 optimizer updates before an S5 launch and after any training-path change. The length is an established convention, not a statistical derivation; the [LayoutFormer++ probe](https://github.com/creative-graphic-design/design-generators/blob/main/models/layoutformerpp/tests/vendor_parity/run_publaynet_300_lockstep.py#L333) and the [CanvasVAE S5 executor](https://github.com/creative-graphic-design/design-generators/blob/main/models/canvas-vae/scripts/s5_seed_executor.py#L34) use it.

#### Probe setup

1. Copy the original initial weights into the package model.
2. Use deterministic framework kernels, so that the same seed, source, and GPU reproduce the recorded trajectory. See [PyTorch deterministic algorithms](https://docs.pytorch.org/docs/stable/generated/torch.use_deterministic_algorithms.html) and [TensorFlow op determinism](https://www.tensorflow.org/api_docs/python/tf/config/experimental/enable_op_determinism).
3. Disable TF32, a reduced-precision GPU mode, through [`NVIDIA_TF32_OVERRIDE=0`](https://developer.nvidia.com/blog/?p=23724) and each framework API ([PyTorch](https://docs.pytorch.org/docs/stable/notes/cuda.html), [TensorFlow](https://www.tensorflow.org/api_docs/python/tf/config/experimental/enable_tensor_float_32_execution)).
4. Assert and record that each framework used by the systems reports TF32 disabled, at the start of the probe and of both training entry points.
5. Reuse matching batches, tasks, prepared inputs, random draws, dropout masks, and per-step RNG reseeding across all compared trajectories.
6. Record the original-to-package trajectory (the *cross-system* phase) in record mode, and all noise-member traces, for the same 300 updates.
7. Write one JSON object per update to a JSONL file, with the loss, gradient norm, maximum parameter difference, sampler state, and provenance.

An early stop, a non-finite metric, or an invalid perturbation blocks training until its cause is fixed and a complete probe is rerun.

#### Noise members

For new attribution evidence, compare the cross-system trajectory with exactly nineteen *noise members*, with IDs 1 through 19. A noise member is a second copy of the package run whose starting parameters are each moved by one float32 step. Nineteen is the smallest count that allows `p <= 0.05`: without ties, the minimum rank p-value for K members is `1/(K+1)`, and `1/20 = 0.05` ([Phipson and Smyth, 2010](https://doi.org/10.2202/1544-6115.1585)).

Each member starts from the same package weights with a fresh independent optimizer. Create its perturbation as follows:

1. Take the parameters in sorted name order, each in [C-order flattening](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html).
2. Create a local `numpy.random.Generator(numpy.random.PCG64(member_id))`. [PCG64](https://numpy.org/doc/stable/reference/random/bit_generators/pcg64.html) gives the same integer stream for a fixed seed.
3. Draw [`integers(0, 2, size=numel, dtype=numpy.int8)`](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.integers.html) once per tensor. Map zero to negative infinity and one to positive infinity.
4. Apply [`nextafter`](https://numpy.org/doc/stable/reference/generated/numpy.nextafter.html) once, in the drawn direction, to every finite float32 parameter. It returns the adjacent representable value, which is the smallest possible change.

Do not perturb buffers or optimizer state. Reject non-float32 or non-finite parameters, overflow, and shared-storage parameters. Record the NumPy version, ordered names, member ID, sign hash, before and after state hashes, and changed-scalar count. `traingen_parity.perturbation` implements this recipe.

#### Scoring

`traingen_parity.lockstep` implements this score:

1. For each update from 1 through 300, compute `abs(other_loss - base_loss) / max(abs(base_loss), 2**-23)`. The base is the original loss for the cross-system trace and the unperturbed package loss for each noise trace. `2**-23` is [float32 machine epsilon](https://numpy.org/doc/stable/reference/generated/numpy.finfo.html).
2. Score each trajectory by its median: sort the 300 discrepancies in float64 and average the 150th and 151st values, counted from one.
3. Let `b` be the number of noise scores greater than or equal to the cross-system score, and compute `p = (1 + b) / 20`.
4. The result is FAIL only when `b = 0`, which gives `p = 0.05`. Ties count against rejection, and there is no additional tolerance.

#### Probe statuses

| Status | When |
| --- | --- |
| PASS | At least one noise score is greater than or equal to the cross-system score. |
| FAIL | `b = 0`. |
| INVALID | A trace is missing or malformed, a perturbation is invalid, source or exogenous-stream evidence does not match, or a value is non-finite. |
| INCONCLUSIVE | The probe stopped because of a resource limit. |

FAIL, INVALID, and INCONCLUSIVE each block progression. Every cross-system and noise trace must contain all 300 finite, ordered updates, and all nineteen unique members must be present.

The shared scorer checks trace values and member completeness. Each runner must still prove its source provenance and prove that the data, task, prepared-input, draw, dropout, and RNG streams match.

#### Probe reporting

- Report all member scores, diagnostics, receipts, and statuses. Do not replace members, retry, or accept early because of a score.
- For each trajectory, report the first relative-loss difference above `1e-3` and the state with the largest parameter difference at that update. These are [diagnostics only](https://github.com/creative-graphic-design/design-generators/issues/31#issuecomment-6719758806) and never decide the result.
- Report probe throughput; it never decides the result.
- Keep probe scripts under `.cache` or in explicitly requested `tests/vendor_parity` tooling, and do not commit generated artifacts.

#### What a probe result means

Passing shows consistency within these bounds; it does not prove equivalence. If the cross-system and noise scores are exchangeable, a defect-free package has at most a 5% chance of a false FAIL per scalar comparison. A package that gates several scalar objectives must account for every comparison, and cannot claim 5% per dataset without a separate joint design.

The rank calculation follows the finite-sample permutation correction of [Phipson and Smyth (2010)](https://doi.org/10.2202/1544-6115.1585). Ensemble consistency testing has precedent in [Baker et al. (2015)](https://gmd.copernicus.org/articles/8/2829/2015/), but its empirical calibration does not carry over to training.

#### Results recorded under an earlier rule

Accepted S3 results keep the rule and source under which they were recorded; do not relabel them as passing this rule. A package runner adopts the shared implementation the next time it runs an S3 probe. Until then, its output cannot count as evidence under this rule for a new launch.

This probe does not replace or change the other requirements: the natural, synchronized, and one-step comparisons, the production-path loss comparison, and the later stages.

### Vendor Stack Modes

A vendor adapter is a test harness that exposes the original training step at the same comparison points as the package. Choose the mode that matches the original implementation, and state it in `TRAINING.md`.

| Mode | Use when | What the adapter does |
| --- | --- | --- |
| Lightning | The original training loop is a Lightning module or trainer. | Compares package [`LightningModule`](https://lightning.ai/docs/pytorch/stable/common/lightning_module.html) traces with the original module or trainer state, without replacing the package model. |
| accelerate | The original loop uses Hugging Face Accelerate or distributed wrappers. | Runs a single deterministic process that keeps the original prepare, backward, optimizer, and scheduler order. |
| plain PyTorch | The original loop is hand-written PyTorch. | Wraps the original step in a local reference adapter that exposes the same S0-S2 trace points as the package training module. |

Vendor adapters are for tests only. Production package code must stay inside the package. It must not import the original implementation outside explicitly requested vendor-parity tests and documentation.

### Effective-Behavior Rule

Reproduce what the original code actually does when run with its documented command on the reference hardware, not what it appears to intend.

1. Before writing S1 fixtures, list every state-dependent or device-dependent branch in the original training step. Include loss-aware samplers, importance samplers, EMA warmups, AMP scale state, schedule gates, and buffer `.to(device)` update patterns.
2. For every listed branch, add an S0 assertion that proves which branch executes in the original run configuration.
3. If a defect in the original silently disables a feature, that defect is part of the reproduction target. Document it in `TRAINING.md`, and add an S0 regression assertion so that it cannot silently change back.

### Topology Guard

The package model and the original model must have the same structure, and the package model must be in the training loop for every package-side check. This is a hard S0/S1 requirement. Putting the original model into a package trainer verifies only the wrapper order; it is not package parity.

Every training-first package must include a named `test_s0_*` topology test before S1 or S2 can be trusted. The test must assert all of the following mechanically:

- **Parameter count:** the original and package models have equal counts for the active dataset and config.
- **State-dict keys:** an explicit name map covers the keys. Missing keys are rejected, and every extra key is listed and justified in an allowlist. Silently tolerating unexpected keys is prohibited.
- **Forward pass:** with original weights copied into the package model, the same seed and input give equal outputs. Both use the same encoded inputs, timesteps or noise, masks, and conditioning state.
- **Schedules and derived buffers:** they are equal at real dataset scale for every claimed dataset, not only for tiny configs.
- **Optimizer, EMA, and sampler static state:** they are equal, with proof of which sampler branch is active in both systems.
- **Tokenizer and dataset static values:** they are equal, including vocab size, sequence length, and special ids.
- **Trace source:** the package model produces the S1/S2 package trace, not an original model object injected into the package wrapper.

Checks that only confirm trace points or fixtures exist do not count as S0. If any topology guard fails, stop the stage claim at the failing check, document the mismatch in `TRAINING.md`, and do not launch S5 as evidence of reproduction.

### Scheduler Cadence Guard

A scheduler that steps on every optimizer update, such as warmup plus cosine decay, must keep its original update cadence. The top-level `lr_scheduler` field of [`LightningCLI`](https://lightning.ai/docs/pytorch/stable/cli/lightning_cli.html) makes Lightning treat the scheduler as `interval="epoch"`, unless the optimizer return value says otherwise. The run can then train every step at the warmup-scale learning rate: loss may stay close to the original while generated quality collapses.

For these schedulers, do one of the following:

- Return the scheduler from `configure_optimizers()` with `{"scheduler": scheduler, "interval": "step"}`.
- Inject the scheduler through `model.init_args` and construct the Lightning optimizer configuration explicitly.

S2/S3 evidence must confirm that `scheduler.last_epoch` follows `trainer.global_step`, and that the first few hundred learning-rate values match the original implementation.

### Dataset Coverage

S5 must cover every dataset that the original implementation trains on for the checkpoints or claims being documented. Record a status for each dataset, even when the PR implements only one package.

Use these status values in `TRAINING.md`:

- `s5-bit-parity`: Package and original metrics and losses are bit-identical for this dataset and seed scope.
- `s5-practical-reproduction`: Full S5 metrics fall within the accepted per-dataset parity thresholds without bit-level equality; see [Step Parity and Full-Run Parity](#step-parity-and-full-run-parity).
- `s5-partial (<N>/<M> metrics within threshold)`: S5 is complete, but only the stated number of dataset metrics meet the accepted threshold.
- `recipe-unstable (documented)`: The original training recipe itself gives unstable results across seeds; the interpretation paragraph documents the instability.
- `not-yet-run (<tracking ref>)`: S5 evidence is not yet available for this dataset; the parenthetical links the issue or pull request that tracks the run.
- `blocked (<reason>)`: Required data, original code, assets, or compute are unavailable; the parenthetical states the reason.

A dataset the package does not claim uses `not-yet-run (<tracking ref>)` or `blocked (<reason>)`, and the conclusion states that it is not claimed.

State partial dataset coverage in the conclusion and the table. A README or model card must not imply general training reproduction if S5 exists for only some of the original training datasets.

### Seed Policy

The target evidence for S5 is three training seeds per system (`training-seed n=3`). Train the original implementation and the package with three corresponding training seeds, then evaluate each final checkpoint under the agreed evaluation protocol.

When full retraining is still running or too expensive for the current PR, three evaluation seeds on a single original/package training pair are acceptable interim evidence. Label it `evaluation-seed n=3`, not `training-seed n=3`, and state that true training-seed n=3 requires additional full runs.

Evaluation-seed evidence is weaker because it measures sampling or evaluation variance for one trained checkpoint, not variance between trainings. For example, a LayoutFlow PubLayNet report that evaluates one checkpoint with three evaluation seeds is `evaluation-seed n=3` interim evidence, unless three matched original/package training runs also exist.

A single seed can unblock diagnosis, but it is not enough for a final reproduction claim unless the model issue explicitly narrows the claim.

#### Seed-paired claims

Equal seed numbers do not prove that two runs start from paired weights or see paired data, because the entry points may apply those seeds at different times. A seed-paired claim therefore requires evidence from the real training entry points showing when and where each seed is applied. For each system, record the seed scope, a digest of the RNG state before the model is built, a digest before the loader is built, and the first loader sample IDs.

## Operating Details

### GPU Placement

Before launching S5-style verification with several jobs, run `scripts/pick_free_gpus.sh <N> [exclude_csv]`. It sorts GPUs by used memory and prints the indices of the least-loaded ones, so a launcher can run one job per idle GPU instead of hard-coding indices. Pass reserved devices, such as those running long dataset jobs, through `exclude_csv`.

```bash
mapfile -t gpus < <(scripts/pick_free_gpus.sh 6 "3,7")
CUDA_VISIBLE_DEVICES="${gpus[0]}" setsid ./train-one-seed.sh &
```

**GPU-bound check.** Before launching the full-run seed set, run one seed briefly and confirm that the GPU, not the CPU, limits the step loop. GPU utilization stays high, board power is near the device limit, and per-process CPU use is well below one saturated core.

If the loop is CPU-bound, first tune DataLoader workers and logging frequency within the vendor recipe, because a faster GPU shortens only the GPU part of each step. The worker count changes the random values drawn inside the dataset's `__getitem__`, because PyTorch seeds each worker from the base seed plus its index. So keep the vendor's worker count for stages that compare a single seed bitwise, and record any change made for full-run stages. Batch size and precision changes alter parity and require explicit approval.

### Evidence Recording

Each training-first package should include `models/<package>/TRAINING.md`, based on [docs/templates/TRAINING.template.md](templates/TRAINING.template.md). Complete its required sections, result tables, evidence fields, and Comparison Scope for every claimed dataset. Its `Reproduction Results` section is the lasting summary. Issue comments and PR bodies may quote it, but must not be the only place where the result lives.

`TRAINING.md` must focus on results:

- Open with the conclusion: the reproduction verdict, covered datasets, numeric metrics, and seed scope.
- Include only the training, evaluation, conversion, and smoke-test procedure that maintainers should rerun.
- Leave out discarded attempts, failed diagnostics, and process history. Move that material to the issue only when it is still useful.

The CGB-DM report is a good example: it opens with the conclusion and has numeric evidence and copy-pasteable commands ([pull request #167](https://github.com/creative-graphic-design/design-generators/pull/167)).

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

Commands must run from the repository root. They must not depend on untracked helper scripts unless the command that creates them is shown, so that reviewers can replay the evidence.

When you audit a pickle or Torch artifact on CPU, set `CUDA_VISIBLE_DEVICES=""` and pass `map_location="cpu"` to loaders that support it. Serialized CUDA tensors keep their device tags. An audit that does not hide CUDA can therefore initialize an unintended GPU, or fail before the artifact is inspected.

#### What the checker proves

The [training evidence checker](../scripts/check_training_stage_evidence.py) validates typed evidence fields, structural stage gates, the arguments of the checkpoint smoke command, path forms, and allowed placeholders. It also checks that YAML records and generated Stage Evidence tables agree. Its prose check looks for configured S5-claim phrases outside generated tables; it does not interpret general English or shell syntax.

A passing check or a grandfathered baseline entry does not show that a result is right. Reviewers assess whether commands can be rerun, listed seeds were applied, result text has the stated meaning, and cited artifacts support the claims.

Document an unavailable artifact or untracked helper as a replay limitation until its source or generation command is available. Keep historical measurements separate from evidence that authorizes a new run or a broader reproduction claim.

### S3 Evidence Recording

S3 has up to three separate results. Report the natural, synchronized, and production-path results independently.

| Result | When | What it shows |
| --- | --- | --- |
| Natural trajectory | Always | Whether both systems stay within the S0-S2 requirements when left alone. |
| Synchronized diagnostic | When any natural step leaves those requirements | Whether each step agrees when both systems start it from the same state. |
| Production-path loss comparison | Before any S5 launch | Whether the real training entry points give losses on a similar scale. |

#### Natural trajectory

Run several training steps on both systems with the same seed and data, without synchronizing them. Do this for every model, and repeat it to measure the run-to-run range. Record per-step state drift, loss, gradients, post-step parameters, learning rates, the first divergence, and the run-to-run range, even when every step is within the requirements.

If every step meets the S0-S2 requirements, S3 numerical parity is `PASS` and no synchronized diagnostic is needed.

#### Synchronized diagnostic

If any natural step leaves the S0-S2 requirements, keep the natural record and add this diagnostic. At every optimizer boundary, synchronize model parameters and buffers, optimizer state, and scheduler state before the next batch. Then apply the same S0-S2 comparisons with the same tolerances. If they agree, S3 is a bounded numerical `PASS`, reported together with the natural evidence.

Copy optimizer state with a `deepcopy` before `load_state_dict()`, and after loading assert that every tensor-valued state has independent storage. Without the copy, loading optimizer state on the same device shared storage in the torch `2.6.0+cu124` and `2.8.0+cu128` environments checked here. That is an observation from those runs, not a general PyTorch specification; the copy and the assertion are required either way.

#### Production-path loss comparison

Before any S5 launch, compare the training losses of the original and package entry points as they are shipped. This comparison is also called the production-path loss-envelope check. It screens for differences, for example in initialization or the optimizer path, that shift the loss over many updates. It does not establish numerical parity of the trajectories. [Pull request #472](https://github.com/creative-graphic-design/design-generators/pull/472) records the rationale.

**Run.** For each claimed dataset:

- Run the original and shipped package training entry points on the same S4-verified deterministic stream, with at least three matched training seeds and resolved production configs.
- Let each system follow its own model and optimizer initialization path. The shipped trainer steps the package optimizer. Copy no original parameters, buffers, or optimizer state into the package run.
- Run at least 1,500 completed optimizer updates per optimizer, whatever the length of the natural trajectory. Record the batch sequence at every optimizer update.
- Derive the reference only from original production-entry-point runs over that same interval and stream, never from natural S3 adapter runs.

The interval is five times the 300-update lockstep minimum. The 1,200 extra updates give initialization or optimizer-path differences time to shift the result beyond seed-to-seed variation.

**Align the losses.** For each optimizer:

- Compare the exact scalar objective used for its update. If it combines weighted loss terms, compare their actual sum. If training uses multiple optimizers, gate each optimizer's objective separately.
- Count completed `optimizer.step()` calls from 1, independently for each optimizer. Gradient-accumulation batches and framework closure calls do not advance the count.
- Align values at the original logger's native update indices. If the original logs periodically, compare only those indices, without editing vendor code or interpolating.
- If an original value is smoothed, record the exact rule and apply the same operation to package values over the corresponding optimizer updates.

**Decide.** For each objective:

1. For each original seed and matched package run, take the median of the aligned values across the full interval.
2. Let `a` and `b` be the minimum and maximum of the original seed medians, and `w = b - a`.
3. Take the median of the package run medians as the package summary.
4. The objective passes only when the package summary is within `[a - w, b + w]`, including the endpoints.

Per-event differences are reported but do not decide the result. The median over the full interval makes the decision depend on the sustained loss scale rather than on isolated events.

**Read the result.** This is a screening boundary. It is not a statistical-equivalence claim, and it does not guarantee that every defect falls outside it. The margin of one range on each side allows for having few seeds, and still flags a package more than one observed seed spread away from the original.

With three seeds, a correct package is falsely rejected about 13% of the time and passes about 87% of the time. This estimate treats the package summary as one independent draw from the distribution of original per-seed summaries. One failure alone is therefore not proof of a defect. It should prompt diagnosis or additional original production seeds.

If three matched original and package runs or the full 1,500-update comparison are unavailable, complete them before S5.

**Record.** Cite one artifact in the S3 Stage Evidence row that contains:

- commands, source commits, resolved configs, and initialization paths;
- S4 stream and seed alignment, and the optimizer/update mapping;
- objective definitions, logger intervals, and smoothing;
- per-seed medians, the original range and width, the expanded bounds, package summaries, and the result.

Report the production logger, checkpoint, and scheduler wiring as a separate result alongside this comparison, whether S3 passed naturally or with synchronization. Do not widen a tolerance or add a threshold without an explicit numerical justification.

### Comparison Scope

The Comparison Scope table in `TRAINING.md` says how each dataset comparison was evaluated. Use one row with `System` set to `both` when the evaluator, test split, checkpoint-selection rule, and sample count apply to both systems. Use separate `package` and `original` rows when any of these values differs.

| Dataset     | System | Evaluator     | Test split | Checkpoint-selection rule | Sample count                      |
| ----------- | ------ | ------------- | ---------- | ------------------------- | --------------------------------- |
| `<dataset>` | both   | `<evaluator>` | `<split>`  | `<rule>`                  | `<N> layouts per evaluation seed` |

- `Evaluator` equals the manifest's `evaluator_command`, including its command and flags.
- `Test split` is the split that was evaluated.
- `Checkpoint-selection rule` equals the manifest's `checkpoint_rule`, the rule that selects the checkpoint entering evaluation.
- `Sample count` is the metric denominator for the reported metrics.

## Pull Request Gates

- Pull requests for models whose only weight path is self-training must stay draft until S5 is confirmed for the claimed datasets.
- For PRs that contain only S0-S4 infrastructure, the PR body, README, and `TRAINING.md` must say that trained-checkpoint reproduction is not yet claimed.
- When S5 covers only some datasets, state the partial coverage in `TRAINING.md`, the README, and the PR body.

Before applying the `parity-verified` label to an issue, follow the [model-conversion acceptance rule](https://github.com/creative-graphic-design/design-generators/blob/main/.agents/skills/design-generators-model-conversion/SKILL.md#establish-inference-parity), and rerun the package's training checks:

```bash
CUDA_VISIBLE_DEVICES=<gpu-index> PARITY_REQUIRE=1 \
  uv run --package <package> --extra training --extra vendor pytest \
  models/<package>/tests/vendor_parity -m "vendor_parity and training" -rs
```

The rerun must use the package model in the loop, include the topology guard, and confirm each claimed dataset's stated S5 status.

### Regression Rule

Any change to the training path, including modules, losses, samplers, configs, or data pipelines, voids the staged evidence at and above the lowest affected stage. Rerun the stages from that one up with `PARITY_REQUIRE=1` before any S5 launch or relaunch. Fixing the path and immediately relaunching S5 is prohibited.

If a package run degenerates while the original recovers by itself, or if a resumed checkpoint degenerates again, stop spending compute on resumes and restarts. Run the [real-scale lockstep probe](#real-scale-lockstep-probe) before launching another S5 attempt.

## Writing Rules for Reader-Facing Documentation

Follow the [Reader-First Documentation](https://github.com/creative-graphic-design/design-generators/blob/main/AGENTS.md#reader-first-documentation) rules in `AGENTS.md`.
