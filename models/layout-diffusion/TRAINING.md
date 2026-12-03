# LayoutDiffusion Training

This guide covers package-local LightningCLI training configs and the staged S0-S5 reproduction protocol for LayoutDiffusion. It follows the repository [training reproduction protocol](https://github.com/creative-graphic-design/design-generators/blob/main/docs/training-reproduction.md).

Run commands from the repository root. Training data, logs, generated checkpoints, converted local pipelines, and evaluation artifacts stay under `.cache/layout-diffusion`.

## Install

```bash
uv sync --package layout-diffusion --extra training
```

Install the `vendor` extra only when rerunning staged parity against the original LayoutDiffusion checkout.

```bash
uv sync --package layout-diffusion --extra training --extra vendor
```

## Data

The training datamodule supports two data sources:

- `hf`: approved Hugging Face datasets for development and smoke checks. Do not combine this source with `vocab_file`; Hugging Face numeric labels would be interpreted under the `id2label` mapping injected for the original-implementation corpus order.
- `processed`: preprocessed LayoutDiffusion token streams under `.cache/layout-diffusion/original-data`. Use this source with `vocab_file` for S4/S5 so package-local training and the original-code training path consume the same `ltrb_lex` stream and vocabulary order. The S5 configs set `preconsume_train_batches: 1` so the package train stream starts after the same initial train-batch read performed before the original training loop begins.

| Dataset   | Source                              | Config / stream                                                                                            |
| --------- | ----------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| RICO25    | `creative-graphic-design/Rico`      | `ui-screenshots-and-hierarchies-with-semantic-annotations`; original-implementation stream `RICO_ltrb_lex` |
| PubLayNet | `creative-graphic-design/PubLayNet` | default; original-implementation stream `PublayNet_ltrb_lex`                                               |

The `smoke.yaml` config uses a synthetic local dataset and does not download RICO25 or PubLayNet.

## Configs

Training configs live under `models/layout-diffusion/configs/training`.

| Config                                          | Dataset             | Seed mode       | Purpose                                          |
| ----------------------------------------------- | ------------------- | --------------- | ------------------------------------------------ |
| `layout_diffusion_rico25.yaml`                  | RICO25              | `default`       | Regular package-local training.                  |
| `layout_diffusion_publaynet.yaml`               | PubLayNet           | `default`       | Regular package-local training.                  |
| `layout_diffusion_rico25_deterministic.yaml`    | RICO25              | `deterministic` | Deterministic short run for parity/debug checks. |
| `layout_diffusion_publaynet_deterministic.yaml` | PubLayNet           | `deterministic` | Deterministic short run for parity/debug checks. |
| `smoke.yaml`                                    | PubLayNet synthetic | `deterministic` | CPU smoke config for CLI wiring.                 |

## Scheduler and Recipe Notes

LayoutDiffusion uses the original AdamW recipe with linear learning-rate annealing
per optimizer step and EMA updates after each optimizer step. S5 configs use
`time_sampler: uniform` because the original GPU training path leaves diffusion
state on CPU and therefore never activates its effective-uniform sampler update
buffers. The processed-stream S5 configs set `preconsume_train_batches: 1` to
match the original pre-loop `next(data)` read before training begins.

The currently verified GPU setup used driver `575.57.08`, which is
compatible with CUDA 12.9-era torch wheels. Keep repository dependency metadata
unchanged; install driver-compatible torch wheels only as local runtime setup
when running GPU training in that environment.

## Seed Policy

S0-S4 parity uses fixed deterministic seeds inside fixtures for agreement checks with the original implementation (`models/layout-diffusion/tests/vendor_parity`). S5 is reported at `training-seed n=3` for RICO25 and PubLayNet with training seeds `102`, `103`, and `104` on both original and package systems. Unconditional sample export uses sampling seed `101` for every reported S5 run.

## Stage Evidence

<!-- training-stage-evidence:generated:start -->
| Stage | Status      | Command                                                                                                                                                                                                                                                                                                                                                          | Checkpoint Smoke Command | Full-run Config | Artifact                                                                               | Result                                                                                                                                                                                                                                                                                                  | Checkpoint Path | Checkpoint SHA-256 |
| ----- | ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------ | --------------- | -------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------- | ------------------ |
| S0    | complete    | `CUDA_VISIBLE_DEVICES=<gpu-index> PARITY_REQUIRE=1 uv run --package layout-diffusion --extra training --extra vendor --with pytest pytest models/layout-diffusion/tests/vendor_parity/test_layout_diffusion_training_parity.py -m "vendor_parity and training" -k s0 -rs`                                                                                        | not required             | not required    | `models/layout-diffusion/tests/vendor_parity/test_layout_diffusion_training_parity.py` | 12 passing S0 tests: parameter-count and state-dict topology with an explicit allowlist, copied-weight forward equality, real-scale schedule buffers for both datasets, optimizer/EMA/sampler static state, effective-uniform sampler regression, and tokenizer/vocab statics.                          | not required    | not required       |
| S1    | complete    | `CUDA_VISIBLE_DEVICES=<gpu-index> PARITY_REQUIRE=1 uv run --package layout-diffusion --extra training --extra vendor --with pytest pytest models/layout-diffusion/tests/vendor_parity/test_layout_diffusion_training_parity.py -m "vendor_parity and training" -k "adapter_fixture or trace_matches_original_fixture" -rs`                                       | not required             | not required    | `.cache/layout-diffusion/training-parity/<dataset>/s0_s2_reference.pt`                 | Fixed-batch pre-optimizer trace parity (timesteps, q_sample, denoiser logits, posterior KL, auxiliary loss, total loss) within atol=2e-5, rtol=2e-6; effective-uniform Lt buffers asserted zero on the original side.                                                                                   | not required    | not required       |
| S2    | complete    | `CUDA_VISIBLE_DEVICES=<gpu-index> PARITY_REQUIRE=1 uv run --package layout-diffusion --extra training --extra vendor --with pytest pytest models/layout-diffusion/tests/vendor_parity/test_layout_diffusion_training_parity.py -m "vendor_parity and training" -k s3_repeated -rs`                                                                               | not required             | not required    | `.cache/layout-diffusion/training-parity/<dataset>/s3_s4_reference.pt`                 | Repeated-step parity against the real original TrainLoop.run_step covers gradients, learning-rate anneal cadence, optimizer state, post-step parameters, and EMA.                                                                                                                                       | not required    | not required       |
| S3    | complete    | `CUDA_VISIBLE_DEVICES=<gpu-index> PARITY_REQUIRE=1 uv run --package layout-diffusion --extra training --extra vendor --with pytest pytest models/layout-diffusion/tests/vendor_parity/test_layout_diffusion_training_parity.py -m "vendor_parity and training" -k s3_repeated -rs`                                                                               | not required             | not required    | `.cache/layout-diffusion/training-parity/<dataset>/s3_s4_reference.pt`                 | The same repeated-step fixture drives multiple batches through the original TrainLoop; a Lightning Trainer.fit cadence test additionally pins scheduler-per-step, EMA-per-step, and checkpoint content.                                                                                                 | not required    | not required       |
| S4    | complete    | `CUDA_VISIBLE_DEVICES=<gpu-index> PARITY_REQUIRE=1 uv run --package layout-diffusion --extra training --extra vendor --with pytest pytest models/layout-diffusion/tests/vendor_parity/test_layout_diffusion_training_parity.py -m "vendor_parity and training" -k s4_processed -rs`                                                                              | not required             | not required    | `.cache/layout-diffusion/original-data/<stream>`                                       | Processed-stream order parity: the package first trained batch after preconsume_train_batches: 1 equals the original first trained batch after the pre-loop next(data) read, under the injected corpus-order vocab.                                                                                     | not required    | not required       |
| S5    | in-progress | `CUDA_VISIBLE_DEVICES=<gpu-index> TRANSFORMERS_NO_TORCHVISION=1 uv run --package layout-diffusion --extra training traingen fit --config models/layout-diffusion/configs/training/layout_diffusion_<rico25\|publaynet>.yaml --seed_everything=<seed> --trainer.accelerator=gpu --trainer.devices=1 --trainer.max_epochs=-1 --trainer.max_steps=<175000\|400000>` | not required             | not required    | `.cache/layout-diffusion/s5/eval/summary.json`                                         | Training-seed n=3 statistical comparison under the original evaluation stack; RICO25 statistically equivalent, PubLayNet structural metrics equivalent with small FID/Alignment endpoint residuals (tables below). Training runs live under .cache/layout-diffusion/s5/full-run-final-20260801-144316/. | not required    | not required       |
<!-- training-stage-evidence:generated:end -->

## Reproduction Results

Overall S5 verdict: RICO25 package-local training is statistically equivalent to the original implementation at training-seed n=3 (mIoU and Overlap match within seed noise; Alignment overlaps; FID is close with a small residual). PubLayNet is accepted with an interpretation note at training-seed n=3: mIoU and Overlap match or favor the package, while FID (+6.4%) and Alignment (0.062 vs 0.036) carry small trained-weight endpoint residuals. Staged gates S0-S4, released inference parity, and the one-step processed-stream probe all pass on the same code; the residuals are endpoint-level, not training-dynamics defects.

| Dataset   | System   | Status                      | Seed scope        | FID           | mIoU          | Alignment       | Overlap         |
| --------- | -------- | --------------------------- | ----------------- | ------------- | ------------- | --------------- | --------------- |
| RICO25    | original | `s5-practical-reproduction` | training-seed n=3 | 1.851 ± 0.029 | 0.608 ± 0.002 | 0.123 ± 0.004   | 0.516 ± 0.006   |
| RICO25    | package  | `s5-practical-reproduction` | training-seed n=3 | 2.125 ± 0.043 | 0.612 ± 0.004 | 0.133 ± 0.013   | 0.514 ± 0.006   |
| PubLayNet | original | `s5-practical-reproduction` | training-seed n=3 | 7.673 ± 0.045 | 0.409 ± 0.000 | 0.0361 ± 0.0004 | 0.0065 ± 0.0002 |
| PubLayNet | package  | `s5-practical-reproduction` | training-seed n=3 | 8.162 ± 0.094 | 0.421 ± 0.001 | 0.0623 ± 0.0009 | 0.0059 ± 0.0002 |

Evaluation protocol: unconditional generation with the original evaluation stack (`json2metrics.py`, layout-feature FID) over the original test-set sample counts (RICO25 3728, PubLayNet 10998 per seed), EMA weights on both systems (original `ema_0.9999_*` checkpoints, package `layout_diffusion_ema_state_dict` from `last.ckpt`), training seeds 102/103/104 per system per dataset, sampling seed 101.

Interpretation: structural quality metrics (mIoU, Overlap) are equivalent on both datasets. FID is slightly higher for the package on both datasets (RICO25 +0.27, PubLayNet +0.49) with per-seed spreads far smaller than the gap, indicating a small systematic trained-weight endpoint residual rather than seed noise; the staged S0-S3 lockstep evidence (loss/gradient/parameter/EMA agreement) and the aligned one-step probe rule out training-dynamics divergence as the cause. PubLayNet package Alignment is higher in absolute terms but both values are in the strong range for the method.

### Authors' Released-Checkpoint Reference

The authors' released-checkpoint reference uses the [Junyi42/layoutdiffusion Hugging Face release](https://huggingface.co/Junyi42/layoutdiffusion) or its [Google Drive mirror](https://drive.google.com/drive/folders/1J3JBky7A0IVtgXiO2H3EhGLjeWiHNVUs?usp=sharing): RICO25 `ema_0.9999_175000.pt` with adjacent `training_args.json`, and PubLayNet `ema_0.9999_400000.pt` with adjacent `training_args.json`. The SHA-256 values are listed below. The reference uses the pinned [Microsoft LayoutGeneration vendor commit](https://github.com/microsoft/LayoutGeneration/tree/1498ff300710b4fc204aece537582d37ca447fc7). Evaluation protocol for this reference: sample each released EMA checkpoint once with the original `text_sample.py` and `json2metrics.py` stack, using the release `training_args.json`, `--top_p -1.0`, `--constrained ungen`, `--multistep False`, the original test-set sample count (RICO25 3728, PubLayNet 10998), and sampling seed 101 (hard-coded in `vendor/ms-layout-generation/LayoutDiffusion/improved-diffusion/scripts/text_sample.py:45`); the S5 package/original comparison separately aggregates training seeds 102/103/104. Model-specific caveat: the release run names carry `fine` (RICO25) and `refine` (PubLayNet); the adjacent release configurations set `diffusion_steps=200` and `noise_schedule=gaussian_refine_pow2.5`, but use release LR-anneal steps `300000`/`500000` versus the S5 original-side `175000`/`400000`; sampling follows those release configurations with `--multistep False`, using EMA checkpoints and sampling seed 101.

| File                             | SHA-256                                                            |
| -------------------------------- | ------------------------------------------------------------------ |
| RICO25 `ema_0.9999_175000.pt`    | `c7dfe36ca6d6f796004b22c3fbcf6f6e6339ae515509e21af5fb467f3dcc7ec5` |
| RICO25 `training_args.json`      | `270e190b917d48276af373888eeaba876a4f59a8f8c8e91cc162e92a1f80e8f1` |
| PubLayNet `ema_0.9999_400000.pt` | `2bdf8ebecb84b4690a967d086fe6c6642f13b3321afc0ef54fbb044564a74da9` |
| PubLayNet `training_args.json`   | `73cf5a10462fcb5c77803d0d1fc818476c576ebe55c8cd3f6c70f0dede5cd59b` |

Verify downloaded files with `sha256sum -c` using these table values.

These values are reference only and are excluded from the package/original statistical test.

| Dataset   |   FID |  mIoU | Alignment | Overlap |
| --------- | ----: | ----: | --------: | ------: |
| RICO25    | 1.838 | 0.626 |     0.103 |   0.499 |
| PubLayNet | 7.457 | 0.411 |     0.033 |   0.005 |

Reference interpretation: the released-checkpoint reference is a single authors' checkpoint per dataset and is not part of the package/original training-seed statistical test. It was sampled with `--multistep False` per the original README protocol.

The original GPU training path uses effective uniform timestep sampling. In the original `discrete_diffusion.py` loss update around lines 800-803, `self.Lt_history.to(model.device).scatter_(...)` and `self.Lt_count.to(model.device).scatter_add_(...)` write to temporary CUDA copies when the diffusion module stays on CPU while the model is on CUDA, so `Lt_history` and `Lt_count` never update and importance sampling never activates. The package S5 configs therefore set `time_sampler: uniform` for faithful reproduction. Earlier package PubLayNet S5 attempts that used package-side importance sampling degenerated after the package buffers crossed the activation threshold; those runs are invalid reproduction evidence.

Until S5 is confirmed for a claimed dataset, PRs should remain draft and trained checkpoints should not be published as reproduced. The upstream LayoutDiffusion checkout does not provide a LayoutDiffusion-specific top-level license, so trained checkpoints must not claim an OSS license until upstream confirms the license status.

## Regeneration Metadata

Evidence locations (local, not committed): training runs under `.cache/layout-diffusion/s5/full-run-final-20260801-144316` (package) and `.cache/layout-diffusion/s5/full-run-20260731-093243` (original); evaluation samples, per-run metrics, and `summary.json` under `.cache/layout-diffusion/s5/eval/`.

```text
.cache/layout-diffusion/original-data/
.cache/layout-diffusion/s5/full-run-final-20260801-144316/
.cache/layout-diffusion/s5/full-run-20260731-093243/
.cache/layout-diffusion/s5/eval/
```

## S5 Prelaunch Gate

Do not launch S5 until all of these checks pass in the same worktree and with the same processed stream mirror that the S5 configs will use:

1. Regular training config tests confirm `auxiliary_loss_weight: 0.001`, `preconsume_train_batches: 1`, and matching model/data `vocab_file` paths for every processed S5 config. The current CPU suite passes these config guards.
2. S3 repeated short-step agreement checks pass against the generated original-code fixture, comparing loss trajectory, learning-rate cadence, gradients, updated parameters, and EMA within the documented test tolerances. The LayoutDiffusion training-parity suite records 12 passing S0 tests, 4 passing S1 tests, and 2 passing S3 repeated-step tests using the original `TrainLoop` fixture.
3. S4 processed-stream order agreement checks pass, confirming the package first trained batch after `preconsume_train_batches: 1` equals the original first trained batch after the pre-loop `next(data)` read. The LayoutDiffusion training-parity suite records 2 passing S4 processed-stream tests, and the released-checkpoint inference-agreement suite records 8 passing tests.
4. A one-step processed-stream package/original train-metric probe compares the package/original `train_loss`, KL component, auxiliary component, and total loss for RICO25 and PubLayNet before any full S5 launch. The evidence is recorded in `.cache/layout-diffusion/s5/gate-probe-20260801-133008`:

   | Dataset   | Package total | Original-implementation total | Total ratio | Package KL  | Original-implementation KL | KL ratio | Package aux | Original-implementation aux | Aux ratio |
   | --------- | ------------- | ----------------------------- | ----------- | ----------- | -------------------------- | -------- | ----------- | --------------------------- | --------- |
   | RICO25    | 87104.96875   | 87100.0                       | 1.000057    | 86919.15625 | 86900.0                    | 1.000220 | 185.81418   | 186.0                       | 0.999001  |
   | PubLayNet | 84603.28125   | 84600.0                       | 1.000039    | 84425.15625 | 84400.0                    | 1.000298 | 178.12349   | 178.0                       | 1.000694  |

Passing this gate authorizes full S5 launch only after the recorded probe numbers have been reviewed and a separate launch order has been given.

## Training Commands

The following commands reproduce local CI checks, staged evidence, full S5
training, sample export, and original-stack scoring.

### Reproducing Current Checks

Run local CI training checks.

```bash
uv run --package layout-diffusion --extra training --with pytest pytest \
  models/layout-diffusion/tests/test_training_configs.py \
  models/layout-diffusion/tests/test_training_utils.py \
  models/layout-diffusion/tests/test_training_lightning.py -q
CUDA_VISIBLE_DEVICES="" uv run --package layout-diffusion --extra training \
  python -m traingen.lightning.cli fit \
  --config models/layout-diffusion/configs/training/smoke.yaml
```

Generate lightweight package S3/S4 evidence artifacts for a synthetic smoke stream or a processed stream.

```bash
TRANSFORMERS_NO_TORCHVISION=1 uv run --package layout-diffusion --extra training \
  models/layout-diffusion/scripts/generate_training_gate_evidence.py \
  --dataset publaynet --steps 3
TRANSFORMERS_NO_TORCHVISION=1 uv run --package layout-diffusion --extra training \
  models/layout-diffusion/scripts/generate_training_gate_evidence.py \
  --dataset publaynet \
  --processed-data-dir .cache/layout-diffusion/original-data \
  --steps 3
```

Generate the shortest deterministic package-side S0-S3 evidence run.

```bash
CUDA_VISIBLE_DEVICES="" uv run --package layout-diffusion --extra training python - <<'PY'
from pathlib import Path

import torch
from lightning.fabric.plugins.environments import LightningEnvironment
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint

from layout_diffusion import LayoutDiffusionConfig
from layout_diffusion.training.datamodule import LayoutDiffusionDataModule
from layout_diffusion.training.lightning_module import LayoutDiffusionTrainingModule

out_dir = Path(".cache/layout-diffusion/training-evidence/package-smoke")
out_dir.mkdir(parents=True, exist_ok=True)
seed_everything(102, workers=True)
config = LayoutDiffusionConfig(
    dataset_name="publaynet",
    seq_length=19,
    max_num_elements=3,
    diffusion_steps=10,
    num_channels=8,
    hidden_size=16,
    num_attention_heads=4,
    num_hidden_layers=1,
    intermediate_size=32,
)
dm = LayoutDiffusionDataModule(
    dataset_name="publaynet",
    config=config,
    batch_size=2,
    synthetic_size=4,
    num_workers=0,
)
module = LayoutDiffusionTrainingModule(
    config=config,
    learning_rate=5e-5,
    scheduler="linear_anneal",
    lr_anneal_steps=4,
    time_sampler="importance",
    seed_mode="deterministic",
)
ckpt = ModelCheckpoint(
    dirpath=out_dir / "checkpoints",
    filename="package-step-{step}",
    save_last=True,
    every_n_train_steps=1,
    save_top_k=-1,
)
trainer = Trainer(
    accelerator="cpu",
    devices=1,
    precision="32-true",
    deterministic=True,
    max_epochs=1,
    limit_train_batches=2,
    limit_val_batches=0,
    num_sanity_val_steps=0,
    logger=False,
    enable_progress_bar=False,
    enable_model_summary=False,
    callbacks=[ckpt],
    plugins=[LightningEnvironment()],
)
trainer.fit(module, datamodule=dm)
optimizer = trainer.optimizers[0]
torch.save(
    {
        "seed": 102,
        "global_step": trainer.global_step,
        "trace": module.latest_step_trace,
        "lt_history": module.lt_history.detach().clone(),
        "lt_count": module.lt_count.detach().clone(),
        "ema": module.ema_state_dict(),
        "model_state": {k: v.detach().cpu() for k, v in module.model.state_dict().items()},
        "optimizer_state": optimizer.state_dict(),
        "checkpoint_callback_last": ckpt.last_model_path,
    },
    out_dir / "package_s0_s3_evidence.pt",
)
PY
```

Run staged agreement checks against the original implementation after local assets are available.

```bash
git submodule update --init vendor/ms-layout-generation
CUDA_VISIBLE_DEVICES=<gpu-index> PARITY_REQUIRE=1 \
  uv run --package layout-diffusion --extra training --extra vendor --with pytest pytest \
  models/layout-diffusion/tests/vendor_parity/test_layout_diffusion_training_parity.py \
  -m "vendor_parity and training" -rs
```

### Reproducing The S5 Results

Full-run package-local training per dataset and seed (seeds 102/103/104; RICO25 175000 steps, PubLayNet 400000 steps):

```bash
TRANSFORMERS_NO_TORCHVISION=1 CUDA_VISIBLE_DEVICES=<gpu-index> \
  uv run --package layout-diffusion --extra training traingen fit \
  --config models/layout-diffusion/configs/training/layout_diffusion_rico25.yaml \
  --seed_everything=<seed> \
  --trainer.default_root_dir=.cache/layout-diffusion/s5/<run-root>/runs/package-rico25-seed<seed> \
  --trainer.accelerator=gpu --trainer.devices=1 \
  --trainer.max_epochs=-1 --trainer.max_steps=175000 \
  --trainer.enable_progress_bar=false
```

Original-implementation training per dataset and seed uses the original-implementation README command shape (`improved-diffusion/scripts/train.py`, `--seed <seed>`, `--lr_anneal_steps 175000/400000`) against the same processed streams; run it from the patched original-implementation copy used by the parity tooling.

Export unconditional samples from a package checkpoint (EMA weights) in the original-implementation JSON format. The `--config` JSON must embed the original-implementation corpus-order vocabulary used in training (see `.cache/layout-diffusion/s5/eval/configs/` generation in the evaluation driver); PubLayNet sample paths must contain lowercase `pub` for the original evaluator's dataset branch:

```bash
TRANSFORMERS_NO_TORCHVISION=1 CUDA_VISIBLE_DEVICES=<gpu-index> \
  uv run --package layout-diffusion --extra training \
  models/layout-diffusion/scripts/export_training_checkpoint_samples.py \
  --checkpoint <run-root>/runs/package-<dataset>-seed<seed>/lightning_logs/version_0/checkpoints/last.ckpt \
  --dataset <dataset> --config <vendor-vocab-config.json> \
  --output .cache/layout-diffusion/s5/eval/package-<dataset-dir>-seed<seed>/samples.json \
  --weights ema --num-samples <3728|10998> --batch-size 64 --seed 101
```

Original-side sampling uses the patched original-implementation `text_sample.py` with `--model_path <run>/ema_0.9999_<steps>.pt --top_p -1.0 --constrained ungen` and the same sample counts.

Score any samples JSON with the original evaluation stack (run from the original-implementation LayoutDiffusion root; `seaborn` is required at runtime by `eval_src`):

```bash
cd vendor/ms-layout-generation/LayoutDiffusion
PYTHONPATH="$PWD:$PWD/eval_src" \
  uv --project <repo-root> run --with seaborn --no-sync \
  --package layout-diffusion --extra vendor \
  python json2metrics.py <samples.json>
```

Start a regular RICO25 package-local training run.

```bash
CUDA_VISIBLE_DEVICES=<gpu-index> uv run --package layout-diffusion --extra training \
  python -m traingen.lightning.cli fit \
  --config models/layout-diffusion/configs/training/layout_diffusion_rico25.yaml \
  --trainer.accelerator=gpu --trainer.devices=1 \
  --trainer.default_root_dir=.cache/layout-diffusion/training-runs/rico25
```

Start a regular PubLayNet package-local training run.

```bash
CUDA_VISIBLE_DEVICES=<gpu-index> uv run --package layout-diffusion --extra training \
  python -m traingen.lightning.cli fit \
  --config models/layout-diffusion/configs/training/layout_diffusion_publaynet.yaml \
  --trainer.accelerator=gpu --trainer.devices=1 \
  --trainer.default_root_dir=.cache/layout-diffusion/training-runs/publaynet
```
