# LayoutFlow Training

This guide covers package-local LightningCLI training configs, full training runs, trained-checkpoint conversion, and the staged training-parity checks described in the [training reproduction protocol](https://github.com/creative-graphic-design/design-generators/blob/main/docs/training-reproduction.md).

Run commands from the repository root. Training data, generated checkpoints, CSV logs, and converted local pipelines stay under `.cache/layout-flow`.

## Install

```bash
uv sync --package layout-flow --extra training
```

Install the `vendor` extra only when rerunning staged parity against `vendor/layout-flow`.

```bash
uv sync --package layout-flow --extra training --extra vendor
```

Full RICO25 and PubLayNet runs fit on one 80 GB GPU with the default batch size of 512 used by the LayoutFlow reference setup. For smaller GPUs, lower `data.init_args.batch_size` and increase gradient accumulation only after rerunning the deterministic parity checks, because batch shape and optimizer order are part of the parity surface.

## Data

The training datamodule expects the LayoutFlow HDF5 files used by the original implementation. Keep them under `.cache/layout-flow/data` with this layout:

```text
.cache/layout-flow/data/
  rico25/
    ldm_rico_train.h5
    ldm_rico_val.h5
    ldm_rico_test.h5
  publaynet/
    publaynet_train.h5
    publaynet_val.h5
    publaynet_test.h5
```

The package configs point at those directories by default. If the files live elsewhere, override the datamodule path from LightningCLI:

```bash
uv run --package layout-flow --extra training \
  traingen fit \
  --config models/layout-flow/configs/training/layoutflow_rico25.yaml \
  --data.init_args.data_path /path/to/rico25
```

## Configs

Training configs live under `models/layout-flow/configs/training`.

| Config                                    | Dataset   | Seed mode       | Purpose                                          |
| ----------------------------------------- | --------- | --------------- | ------------------------------------------------ |
| `layoutflow_rico25.yaml`                  | RICO25    | `default`       | Regular LightningCLI training.                   |
| `layoutflow_publaynet.yaml`               | PubLayNet | `default`       | Regular LightningCLI training.                   |
| `layoutflow_rico25_deterministic.yaml`    | RICO25    | `deterministic` | Deterministic short run for parity/debug checks. |
| `layoutflow_publaynet_deterministic.yaml` | PubLayNet | `deterministic` | Deterministic short run for parity/debug checks. |
| `smoke.yaml`                              | PubLayNet | `deterministic` | CPU smoke config for CLI wiring.                 |

`default` preserves the LayoutFlow training seed policy used by regular runs. `deterministic` applies the `traingen-parity` determinism controls for fixed-batch trace and optimizer-step checks.

## Scheduler and Recipe Notes

Full RICO25 and PubLayNet runs disable the plateau scheduler and package-local
FID validation (`scheduler=null`, `fid_calc_every_n=0`) until package-local FID
validation is implemented. Deterministic configs preserve fixed-batch trace and
optimizer-step parity controls before recipe changes are used for full runs.

## Seed Policy

RICO25 and PubLayNet full-run evidence is reported at `training-seed n=3` with training seeds `42975`, `42976`, and `42977`. Evaluation uses fixed seed `42975` for the recorded summaries produced with the original implementation's protocol.

## Validation Stages

| Stage | Scope                                      | Purpose                                                                                                                                                                       |
| ----- | ------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| S0    | Static config and initialized state parity | Confirms the package-local Lightning module starts from the same state as the original-implementation training module.                                                        |
| S1    | Fixed-batch pre-optimizer trace parity     | Confirms batch preparation, condition masking, flow sampling, forward output, and loss tensors before optimizer mutation.                                                     |
| S2    | One optimizer-step parity                  | Confirms one update produces matching parameter state.                                                                                                                        |
| S3    | Deterministic multi-batch short run        | Confirms repeated loader, logging, accumulation, clipping, checkpoint writing, and scheduler configuration wiring over more than one batch.                                   |
| S4    | Deterministic loader stream                | Confirms package-local train and validation loaders reproduce the original-implementation sample order, transform, mask, padding, and class ids under deterministic controls. |
| S5    | Full-run statistical comparison            | Compares full RICO25 and PubLayNet learning behavior against the original-implementation training setup.                                                                      |

## Stage Evidence

<!-- training-stage-evidence:generated:start -->
| Stage | Status   | Command                                                                                                                                                                                                                                                                                                                                                                                                                                    | Checkpoint Smoke Command | Full-run Config | Artifact                                                                     | Result                                                                                                                                                                                                                                                                                                                                                  | Checkpoint Path | Checkpoint SHA-256 |
| ----- | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------ | --------------- | ---------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------- | ------------------ |
| S0    | complete | `CUDA_VISIBLE_DEVICES=<gpu-index> PARITY_REQUIRE=1 uv run --package layout-flow --extra training --extra vendor pytest models/layout-flow/tests/vendor_parity/test_layout_flow_training_parity.py -m "vendor_parity and training" -rs`                                                                                                                                                                                                     | not required             | not required    | `models/layout-flow/tests/vendor_parity/test_layout_flow_training_parity.py` | Static state parity is exact on a synthetic PubLayNet-shaped batch.                                                                                                                                                                                                                                                                                     | not required    | not required       |
| S1    | complete | `CUDA_VISIBLE_DEVICES=<gpu-index> PARITY_REQUIRE=1 uv run --package layout-flow --extra training --extra vendor pytest models/layout-flow/tests/vendor_parity/test_layout_flow_training_parity.py -m "vendor_parity and training" -rs`                                                                                                                                                                                                     | not required             | not required    | `models/layout-flow/tests/vendor_parity/test_layout_flow_training_parity.py` | Fixed-batch pre-optimizer trace parity is exact on a synthetic PubLayNet-shaped batch.                                                                                                                                                                                                                                                                  | not required    | not required       |
| S2    | complete | `CUDA_VISIBLE_DEVICES=<gpu-index> PARITY_REQUIRE=1 uv run --package layout-flow --extra training --extra vendor pytest models/layout-flow/tests/vendor_parity/test_layout_flow_training_parity.py -m "vendor_parity and training" -rs`                                                                                                                                                                                                     | not required             | not required    | `models/layout-flow/tests/vendor_parity/test_layout_flow_training_parity.py` | One optimizer-step parity is exact on a synthetic PubLayNet-shaped batch.                                                                                                                                                                                                                                                                               | not required    | not required       |
| S3    | complete | `CUDA_VISIBLE_DEVICES=<gpu-index> CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=models/layout-flow/src:lib/laygen/src:lib/traingen-parity/src uv run --package layout-flow --no-sync --with 'diffusers[torch]>=0.36.0' --with 'transformers>=5.0.0' --with jaxtyping --with einops --with safetensors --with huggingface-hub --with h5py --with h5pickle --with lightning models/layout-flow/scripts/training_stage_evidence.py s3-short-run` | not required             | not required    | `.cache/layout-flow/stage-evidence/s3-short-run/summary.json`                | PASS on the PubLayNet fixture on the selected GPU with seed 42975: 4 deterministic training steps, accumulation=2, gradient clipping=0.5, CSV logging, and three checkpoints were written; the scheduler probe records ReduceLROnPlateau monitor FID_Layout with frequency 20 while runtime scheduling remains disabled like current full-run commands. | not required    | not required       |
| S4    | complete | `PARITY_REQUIRE=1 PYTHONPATH=models/layout-flow/src:lib/laygen/src:lib/traingen-parity/src uv run --package layout-flow --no-sync --with 'diffusers[torch]>=0.36.0' --with 'transformers>=5.0.0' --with jaxtyping --with einops --with safetensors --with huggingface-hub --with h5py --with h5pickle --with lightning models/layout-flow/scripts/training_stage_evidence.py s4-loader-stream`                                             | not required             | not required    | `.cache/layout-flow/stage-evidence/s4-loader-stream/summary.json`            | PASS on PubLayNet fixture with seed 314159: 4 shuffled train batches and 2 validation batches match the original-implementation sample order, xywh transform, masks, padding, and class ids.                                                                                                                                                            | not required    | not required       |
| S5    | pending  | `CUDA_VISIBLE_DEVICES=<gpu-index> uv run --package layout-flow --extra training traingen fit --config models/layout-flow/configs/training/layoutflow_<rico25\|publaynet>.yaml --model.init_args.scheduler=null --model.init_args.fid_calc_every_n=0 --trainer.accelerator=gpu --trainer.devices=1 --trainer.max_epochs=1000`                                                                                                               | not required             | not required    | `.cache/layout-flow/full-run/`                                               | RICO25 is statistically equivalent at training-seed n=3; PubLayNet is acceptable at training-seed n=3.                                                                                                                                                                                                                                                  | not required    | not required       |
<!-- training-stage-evidence:generated:end -->

## Reproduction Results

LayoutFlow training reproduction is achieved. RICO25 is statistically equivalent on training-seed n=3: FID 5.7111 +/- 0.7459 ours vs. 6.3907 +/- 0.8031 original-implementation, mIoU 0.5562 +/- 0.0102 ours vs. 0.5631 +/- 0.0200 original-implementation; PubLayNet is acceptable on training-seed n=3: FID 13.6507 +/- 1.1766 ours vs. 13.9420 +/- 2.4765 original-implementation, mIoU 0.4151 +/- 0.0014 ours vs. 0.4229 +/- 0.0092 original-implementation.

The RICO25 and PubLayNet numbers use training seeds `42975`, `42976`, and `42977`, epoch 1000, and fixed evaluation seed `42975`.

| Dataset   | System                  | Status                      | Stat scope        |                FID |         Alignment |           Overlap |              mIoU | Loss evidence |
| --------- | ----------------------- | --------------------------- | ----------------- | -----------------: | ----------------: | ----------------: | ----------------: | ------------- |
| RICO25    | original implementation | `s5-practical-reproduction` | training-seed n=3 |  6.3907 +/- 0.8031 | 0.2236 +/- 0.0163 | 0.5735 +/- 0.0365 | 0.5631 +/- 0.0200 | -             |
| RICO25    | ours                    | `s5-practical-reproduction` | training-seed n=3 |  5.7111 +/- 0.7459 | 0.2359 +/- 0.0086 | 0.5730 +/- 0.0202 | 0.5562 +/- 0.0102 | -             |
| PubLayNet | original implementation | `s5-practical-reproduction` | training-seed n=3 | 13.9420 +/- 2.4765 | 0.1219 +/- 0.0098 | 0.0390 +/- 0.0147 | 0.4229 +/- 0.0092 | -             |
| PubLayNet | ours                    | `s5-practical-reproduction` | training-seed n=3 | 13.6507 +/- 1.1766 | 0.1160 +/- 0.0008 | 0.0363 +/- 0.0069 | 0.4151 +/- 0.0014 | -             |

### Authors' Released-Checkpoint Reference

The authors' released-checkpoint reference uses the [JulianGuerreiro/LayoutFlow Hugging Face release](https://huggingface.co/JulianGuerreiro/LayoutFlow): `checkpoints/checkpoint_RICO_LayoutFlow.ckpt` and `checkpoints/checkpoint_PubLayNet_LayoutFlow.ckpt`, under the pinned [JulianGuerreiro/LayoutFlow vendor commit](https://github.com/JulianGuerreiro/LayoutFlow/tree/8e0b8b697540c32bcfc10f21125c1dd3ce8df287). Their SHA-256 values are listed below. Evaluation protocol: vendor `src/test.py` with `task=uncond`, `cond_mask=uncond`, `ode_solver=euler`, `model.inference_steps=100`, `calc_miou=True`, `multirun=False`, fixed evaluation seed `42975`, and 2000 generated samples compared with the full test sets (3729 RICO25 and 10998 PubLayNet layouts). Model-specific caveat: “The provided weights are also not the original weights we used in the paper, as we re-trained the model after refactoring.”

| File                                               | SHA-256                                                            |
| -------------------------------------------------- | ------------------------------------------------------------------ |
| `checkpoints/checkpoint_RICO_LayoutFlow.ckpt`      | `c684dbc71ed20a0fd6b49a7ba794055bcfcd494b81856015189d31152d86bc7c` |
| `checkpoints/checkpoint_PubLayNet_LayoutFlow.ckpt` | `af5d5ca96009e2f373c3659760e0297678f9cb994a08239cb316ad6b3386e4ee` |

Verify the downloaded checkpoint files with:

```bash
printf '%s  %s\n' 'c684dbc71ed20a0fd6b49a7ba794055bcfcd494b81856015189d31152d86bc7c' 'checkpoints/checkpoint_RICO_LayoutFlow.ckpt' 'af5d5ca96009e2f373c3659760e0297678f9cb994a08239cb316ad6b3386e4ee' 'checkpoints/checkpoint_PubLayNet_LayoutFlow.ckpt' | sha256sum -c
```

These values are reference only and are excluded from the package/original statistical test.

| Dataset   |    FID | Alignment | Overlap |   mIoU |
| --------- | -----: | --------: | ------: | -----: |
| RICO25    | 2.2276 |    0.1400 |  0.4992 | 0.5872 |
| PubLayNet | 8.6823 |    0.0707 |  0.0117 | 0.4195 |

Reference interpretation: the RICO25 reference FID is 2.2276 versus 6.3907 for this section's original-implementation result. The released weights are post-refactor retrained weights; this is a single released checkpoint with fixed evaluation seed 42975, and this comparison makes no claim about the cause of the difference.

## Regeneration Metadata

Evidence is recorded in the [RICO25 issue #149 comment](https://github.com/creative-graphic-design/design-generators/issues/149#issuecomment-5060415006), the [PubLayNet issue #149 comment](https://github.com/creative-graphic-design/design-generators/issues/149#issuecomment-5077346498), `.cache/layout-flow/full-run/eval-rico25-n3/vendor-protocol/summary_mean_std.csv`, and `.cache/layout-flow/full-run/eval-publaynet/training-seed-n3-vendor-protocol/summary_mean_std.csv`.

## Training Commands

### Reproducing These Results

1. Train the package-local implementation from the repository root.

```bash
CUDA_VISIBLE_DEVICES=<gpu-index> uv run --package layout-flow --extra training \
  traingen fit \
  --config models/layout-flow/configs/training/layoutflow_<rico25|publaynet>.yaml \
  --model.init_args.scheduler=null --model.init_args.fid_calc_every_n=0 \
  --trainer.accelerator=gpu --trainer.devices=1 --trainer.max_epochs=1000 \
  --trainer.limit_val_batches=0 --trainer.num_sanity_val_steps=0 \
  --data.init_args.batch_size=512 \
  --trainer.default_root_dir=.cache/layout-flow/full-run/ours-<rico25|publaynet>
```

2. Train the original-implementation baseline from `vendor/layout-flow`.

```bash
cd vendor/layout-flow
CUDA_VISIBLE_DEVICES=<gpu-index> python src/train.py \
  experiment=LayoutFlow_<RICO|PubLayNet> dataset=<RICO|PubLayNet> model=LayoutFlow \
  trainer.max_epochs=1000 model.scheduler=null model.fid_calc_every_n=0 \
  +trainer.limit_val_batches=0 +trainer.num_sanity_val_steps=0 \
  dataset.dataset.data_path=../../.cache/layout-flow/data/<rico25|publaynet>
```

3. Evaluate with the original-implementation protocol from `vendor/layout-flow`.

```bash
cd vendor/layout-flow
CUDA_VISIBLE_DEVICES=<gpu-index> LAYOUTFLOW_EVAL_SEED=<42975|42976|42977> \
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
uv run --project ../.. --package layout-flow --extra vendor --with rootutils \
  src/test.py \
  checkpoint=../../.cache/layout-flow/full-run/<vendor-dataset>/checkpoints/last.ckpt \
  model=LayoutFlow dataset=<RICO|PubLayNet> task=uncond cond_mask=uncond \
  ode_solver=euler model.inference_steps=100 calc_miou=True multirun=False \
  dataset.dataset.data_path=../../.cache/layout-flow/data/<rico25|publaynet>
```

For package-local checkpoints, replace the checkpoint path with `../../.cache/layout-flow/full-run/<ours-dataset>/eval-vendor-protocol/last-vendor-compatible.ckpt` after converting the raw package checkpoint to the original-implementation-compatible format.

## Launch Training

Start a regular RICO25 training run. Until package-local FID validation is implemented, disable the plateau scheduler and validation batches for full training.

```bash
uv run --package layout-flow --extra training \
  traingen fit \
  --config models/layout-flow/configs/training/layoutflow_rico25.yaml \
  --model.init_args.scheduler=null \
  --model.init_args.fid_calc_every_n=0 \
  --trainer.limit_val_batches=0 \
  --trainer.num_sanity_val_steps=0
```

Start a regular PubLayNet training run.

```bash
uv run --package layout-flow --extra training \
  traingen fit \
  --config models/layout-flow/configs/training/layoutflow_publaynet.yaml \
  --model.init_args.scheduler=null \
  --model.init_args.fid_calc_every_n=0 \
  --trainer.limit_val_batches=0 \
  --trainer.num_sanity_val_steps=0
```

Use CLI overrides for short checks, smaller GPUs, or full-run scheduling changes:

```bash
uv run --package layout-flow --extra training \
  traingen fit \
  --config models/layout-flow/configs/training/layoutflow_rico25.yaml \
  --trainer.max_epochs=1000 \
  --data.init_args.batch_size=256 \
  --trainer.limit_train_batches=20
```

For a controlled full run that keeps only the best checkpoint and `last.ckpt`, add a small runtime config and pass it after the package config:

```bash
mkdir -p .cache/layout-flow/training-runs/rico25
cat > .cache/layout-flow/training-runs/rico25/runtime.yaml <<'YAML'
trainer:
  accelerator: gpu
  devices: 1
  max_epochs: 1000
  limit_val_batches: 0
  num_sanity_val_steps: 0
  default_root_dir: .cache/layout-flow/training-runs/rico25
  logger:
    class_path: lightning.pytorch.loggers.CSVLogger
    init_args:
      save_dir: .cache/layout-flow/training-runs/rico25
      name: csv
  callbacks:
    - class_path: lightning.pytorch.callbacks.ModelCheckpoint
      init_args:
        dirpath: .cache/layout-flow/training-runs/rico25/checkpoints
        filename: checkpoint-{epoch:04d}-{train_loss_epoch:.6f}
        monitor: train_loss_epoch
        mode: min
        save_top_k: 1
        save_last: true
data:
  init_args:
    batch_size: 512
    num_workers: 12
model:
  init_args:
    scheduler: null
    fid_calc_every_n: 0
YAML
CUDA_VISIBLE_DEVICES=<gpu-index> \
uv run --package layout-flow --extra training \
  traingen fit \
  --config models/layout-flow/configs/training/layoutflow_rico25.yaml \
  --config .cache/layout-flow/training-runs/rico25/runtime.yaml
```

Start a deterministic short run on one selected GPU. Set `CUBLAS_WORKSPACE_CONFIG` before the process starts.

```bash
CUDA_VISIBLE_DEVICES=<gpu-index> CUBLAS_WORKSPACE_CONFIG=:4096:8 \
uv run --package layout-flow --extra training \
  traingen fit \
  --config models/layout-flow/configs/training/layoutflow_rico25_deterministic.yaml \
  --trainer.limit_train_batches=2
```

Run the CPU smoke config when checking CLI wiring without training data coverage claims.

```bash
uv run --package layout-flow --extra training \
  traingen fit \
  --config models/layout-flow/configs/training/smoke.yaml
```

## Outputs And Resume

The runtime config above writes outputs below the selected Lightning `default_root_dir`:

```text
.cache/layout-flow/training-runs/<dataset>/
  checkpoints/
    checkpoint-epoch=....ckpt
    last.ckpt
  csv/
    version_0/
      metrics.csv
      hparams.yaml
```

CSV metrics can be inspected directly or opened from the run directory. If a run is configured with `TensorBoardLogger`, launch TensorBoard against the configured logger directory:

```bash
uv run --with tensorboard tensorboard --logdir .cache/layout-flow/training-runs
```

Resume from the latest checkpoint with `--ckpt_path`:

```bash
uv run --package layout-flow --extra training \
  traingen fit \
  --config models/layout-flow/configs/training/layoutflow_rico25.yaml \
  --ckpt_path .cache/layout-flow/training-runs/rico25/checkpoints/last.ckpt
```

## S0-S2 Parity Rerun

S0-S2 parity instantiates the original-implementation training module from `vendor/layout-flow`, copies its synthetic initialized state into the package-local LightningModule, and compares static state, fixed-batch pre-optimizer traces, and one optimizer step through `traingen-parity`.

```bash
git submodule update --init vendor/layout-flow
```

```bash
CUDA_VISIBLE_DEVICES=<gpu-index> PARITY_REQUIRE=1 \
  uv run --package layout-flow --extra training --extra vendor pytest \
  models/layout-flow/tests/vendor_parity/test_layout_flow_training_parity.py \
  -m "vendor_parity and training" -rs
```

Use `deterministic` configs when rerunning S0-S2 or debugging equivalence failures. Use the default configs for full learning runs after deterministic parity is green. Scheduler-enabled equivalence belongs to the S3 and S4 checks above, while the current full-run commands disable the plateau scheduler until package-local validation metrics are implemented.

## Convert A Trained Checkpoint

After training, convert a Lightning checkpoint to a local `diffusers` pipeline directory. The converter accepts both original `model.*` keys and package-local training `model.backbone.*` keys.

```bash
uv run --package layout-flow models/layout-flow/scripts/convert_original_checkpoint.py \
  --dataset rico25 \
  --checkpoint .cache/layout-flow/training-runs/rico25/checkpoints/<ckpt>.ckpt \
  --output-dir .cache/layout-flow/converted-trained/rico25
```

Run a local `from_pretrained` smoke test after conversion:

```bash
uv run --package layout-flow python - <<'PY'
from layout_flow import LayoutFlowPipeline

pipe = LayoutFlowPipeline.from_pretrained(".cache/layout-flow/converted-trained/rico25")
out = pipe(condition_type="unconditional", num_inference_steps=2)
print(out.bbox.shape, out.labels.shape, out.mask.shape)
PY
```
