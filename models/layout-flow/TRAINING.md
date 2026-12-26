# LayoutFlow Training

This package can train LayoutFlow on RICO25 and PubLayNet. Three models per dataset were trained with this package and three with the original code, under the same settings. For every score, the ranges of one standard deviation around the two means overlap.

Both have a much worse FID than the weights the authors released. On RICO25, the mean FID is 5.71 for this package and 6.39 for the original code, against 2.23 for the released weights. FID is the distance between generated and real layouts, so lower is better. To generate layouts, use the converted released weights from [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-flow/REPRODUCING.md).

Run all commands from the repository root unless a step says otherwise. Data, checkpoints and results go under `.cache/layout-flow/`, which git ignores.

## Install

```bash
uv sync --package layout-flow --extra training
```

To convert a checkpoint or to rerun the comparison, also check out the original code. The comparison also needs the `vendor` extra.

```bash
git submodule update --init vendor/layout-flow
uv sync --package layout-flow --extra training --extra vendor
```

## Data

The authors publish the prepared data in the `dataset/` folder of their [Hugging Face repository](https://huggingface.co/JulianGuerreiro/LayoutFlow/tree/main/dataset). Download the files below and place them like this:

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

| Dataset   | Source                                         | Config or path                      |
| --------- | ---------------------------------------------- | ----------------------------------- |
| RICO25    | `dataset/rico` in the authors' repository      | `.cache/layout-flow/data/rico25`    |
| PubLayNet | `dataset/publaynet` in the authors' repository | `.cache/layout-flow/data/publaynet` |

The RICO25 files number the element types differently from the names in the original code and in this package; see the [README](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-flow/README.md#bias-risks-and-limitations). This does not affect training.

Training opens the train and validation files. The test files are needed only for scoring. If the files are elsewhere, add `--data.init_args.data_path <directory>` to the training command.

## Configs

The configs are in `models/layout-flow/configs/training`.

| Config                                    | Dataset   | Seed mode     | Purpose                                                                     |
| ----------------------------------------- | --------- | ------------- | --------------------------------------------------------------------------- |
| `layoutflow_rico25.yaml`                  | RICO25    | default       | Full training                                                               |
| `layoutflow_publaynet.yaml`               | PubLayNet | default       | Full training                                                               |
| `layoutflow_rico25_deterministic.yaml`    | RICO25    | deterministic | Debugging with repeatable results                                           |
| `layoutflow_publaynet_deterministic.yaml` | PubLayNet | deterministic | Debugging with repeatable results                                           |
| `smoke.yaml`                              | PubLayNet | deterministic | A short run on the CPU, to test the installation; needs the PubLayNet files |

## Training Commands

The four configs for RICO25 and PubLayNet do not run as they are. All four turn on a learning-rate schedule that stops training with an error, for two different reasons:

- **`layoutflow_rico25.yaml` and `layoutflow_publaynet.yaml`:** after 20 epochs, the schedule needs an FID score, which this package does not compute.
- **The two deterministic configs:** at the end of the first epoch, there is a division by zero. They set `fid_calc_every_n` to 0, and the schedule uses this value as its interval.

The first two configs also train for only 200 epochs with batch size 256, not with the settings of the results below. The deterministic ones train on two batches.

A second config file turns the schedule off and sets the recorded settings. It also saves the losses and, after each epoch, the checkpoint. Without `save_on_train_epoch_end`, a run without validation saves no checkpoint until it ends. Do not add `monitor: train_loss_epoch` to the checkpoint settings: `last.ckpt` is then written only when the training loss improves, so it may not be the model of the last epoch.

```bash
mkdir -p .cache/layout-flow/training-runs/rico25
cat > .cache/layout-flow/training-runs/rico25/runtime.yaml <<'YAML'
seed_everything: 42975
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
        filename: checkpoint-{epoch:04d}
        save_top_k: 1
        save_last: true
        save_on_train_epoch_end: true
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

For PubLayNet, replace `rico25` with `publaynet` everywhere. Batch size 512 fits on one GPU with 80 GB.

This writes two checkpoints to `.cache/layout-flow/training-runs/rico25/checkpoints/`: `last.ckpt` and `checkpoint-epoch=0999.ckpt`. Both hold the model after the last epoch. The losses go to `csv/version_0/metrics.csv` next to it. A second run adds files, such as `last-v1.ckpt` and `csv/version_1/`, instead of replacing the first ones.

Continue a stopped run with the same configs:

```bash
CUDA_VISIBLE_DEVICES=<gpu-index> \
uv run --package layout-flow --extra training \
  traingen fit \
  --config models/layout-flow/configs/training/layoutflow_rico25.yaml \
  --config .cache/layout-flow/training-runs/rico25/runtime.yaml \
  --ckpt_path .cache/layout-flow/training-runs/rico25/checkpoints/last.ckpt
```

Convert a checkpoint into a pipeline directory and load it once:

```bash
uv run --package layout-flow models/layout-flow/scripts/convert_original_checkpoint.py \
  --dataset rico25 \
  --checkpoint .cache/layout-flow/training-runs/rico25/checkpoints/last.ckpt \
  --output-dir .cache/layout-flow/converted-trained/rico25
uv run --package layout-flow models/layout-flow/scripts/smoke_from_pretrained.py \
  --path .cache/layout-flow/converted-trained/rico25
```

For debugging, run two batches with repeatable results, on a GPU or on the CPU:

```bash
CUDA_VISIBLE_DEVICES=<gpu-index> CUBLAS_WORKSPACE_CONFIG=:4096:8 \
uv run --package layout-flow --extra training \
  traingen fit \
  --config models/layout-flow/configs/training/layoutflow_rico25_deterministic.yaml \
  --model.init_args.scheduler=null
uv run --package layout-flow --extra training \
  traingen fit \
  --config models/layout-flow/configs/training/smoke.yaml \
  --trainer.limit_train_batches=2
```

## Reproduction Results

Both versions were trained with the same settings, and the recorded results are for the model after epoch 1,000. The checkpoint settings of these runs are not recorded. Values are the mean and standard deviation over three training seeds, rounded.

- **FID:** the distance between generated and real layouts, measured on the features of a small pretrained network. Lower is better.
- **Alignment:** how far each element's edges and center are from lining up with another element, times 100. Lower is better.
- **Overlap:** how much of each element is covered by other elements. Lower is better. On RICO25, the original script leaves out list items, cards, background images and modals, which often contain other elements.
- **mIoU:** how well the boxes match those of the most similar real layouts with the same element types. Higher is better.

`s5-practical-reproduction` is this repository's [status code](https://github.com/creative-graphic-design/design-generators/blob/main/docs/training-reproduction.md#dataset-coverage) for full-training scores within an accepted threshold. No threshold was recorded before these runs, so here it only means that the comparison is complete.

| Dataset   | System   | Status                      | Seed scope        |          FID |     Alignment |       Overlap |          mIoU |
| --------- | -------- | --------------------------- | ----------------- | -----------: | ------------: | ------------: | ------------: |
| RICO25    | original | `s5-practical-reproduction` | training-seed n=3 |  6.39 ± 0.80 | 0.224 ± 0.016 | 0.574 ± 0.037 | 0.563 ± 0.020 |
| RICO25    | package  | `s5-practical-reproduction` | training-seed n=3 |  5.71 ± 0.75 | 0.236 ± 0.009 | 0.573 ± 0.020 | 0.556 ± 0.010 |
| PubLayNet | original | `s5-practical-reproduction` | training-seed n=3 | 13.94 ± 2.48 | 0.122 ± 0.010 | 0.039 ± 0.015 | 0.423 ± 0.009 |
| PubLayNet | package  | `s5-practical-reproduction` | training-seed n=3 | 13.65 ± 1.18 | 0.116 ± 0.001 | 0.036 ± 0.007 | 0.415 ± 0.001 |

For each score, the ranges of one standard deviation around the two means overlap. No statistical test was run, and three seeds are few. The package's mean mIoU is lower on both datasets, and its mean RICO25 alignment is worse.

### Scores of the Released Weights

The same measurement on the one checkpoint per dataset that the authors released:

| Dataset   |  FID | Alignment | Overlap |  mIoU |
| --------- | ---: | --------: | ------: | ----: |
| RICO25    | 2.23 |     0.140 |   0.499 | 0.587 |
| PubLayNet | 8.68 |     0.071 |   0.012 | 0.420 |

The gap to the released weights has not been explained. By default, the original code lowers the learning rate and picks the checkpoint based on FID during training. Both versions here were trained without these two features. Whether this causes the gap was not tested. The authors also state that the released weights are not the ones used in the paper, and that their scores are very close to those in the paper.

All scores on this page come from the original evaluation script. It generates 2,000 layouts from scratch, with `inference_steps=100`, and compares them with the full test set: 3,729 layouts for RICO25 and 10,998 for PubLayNet.

## Scheduler and Recipe Notes

| Setting                | Runs above                                   | `layoutflow_rico25.yaml` and `layoutflow_publaynet.yaml`      |
| ---------------------- | -------------------------------------------- | ------------------------------------------------------------- |
| Epochs                 | 1,000                                        | 200                                                           |
| Batch size             | 512                                          | 256                                                           |
| Optimizer              | AdamW, learning rate 5e-4, betas (0.9, 0.98) | the same                                                      |
| Learning-rate schedule | none                                         | `ReduceLROnPlateau` on FID, which this package cannot compute |
| Validation             | none                                         | none; this package has no validation step                     |

On a smaller GPU, lower `data.init_args.batch_size`. The results then no longer correspond to the ones above.

## Seed Policy

- **Training:** seeds 42975, 42976 and 42977 for both versions.
- **Evaluation:** seed 42975 for every model.

These are the recorded seeds. How they were set is not recorded. The configs for full training set no seed themselves; the second config file above does, with `seed_everything`.

## Validation Stages

The comparison with the original code had six stages, named S0 to S5. S0 to S2 use one generated batch and a small network with the same starting weights in both versions. S3 and S4 use small generated files in the PubLayNet format.

| Stage | What it checks                                                    | Result                                            |
| ----- | ----------------------------------------------------------------- | ------------------------------------------------- |
| S0    | The structure of the network, and two training settings           | equal                                             |
| S1    | One forward pass and the loss                                     | equal                                             |
| S2    | One optimizer step                                                | equal                                             |
| S3    | Four training steps of this package, with checkpoints and logging | passes; no comparison with the original           |
| S4    | The order and content of four training and two validation batches | equal                                             |
| S5    | Fully trained models                                              | see [Reproduction Results](#reproduction-results) |

## Stage Evidence

This table lists the recorded command and output file for each stage. It still marks S5 as pending, and its S5 result text is also outdated: no test of statistical equivalence was run. Use the results above.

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

## Rerun the Comparison

Check out the original code first, with `git submodule update --init vendor/layout-flow`. Then run the checks of stages S0 to S2:

```bash
CUDA_VISIBLE_DEVICES=<gpu-index> PARITY_REQUIRE=1 \
  uv run --package layout-flow --extra training --extra vendor --with pytest pytest \
  models/layout-flow/tests/vendor_parity/test_layout_flow_training_parity.py \
  -m "vendor_parity and training" -rs
```

Expect `3 passed`. The commands in the table above leave out `--with pytest`. If another `pytest` is installed on your machine, they can use that one, skip all tests and still succeed.

Train the original code on RICO25 with the same settings:

```bash
root=$PWD
cd vendor/layout-flow
CUDA_VISIBLE_DEVICES=<gpu-index> WANDB_MODE=offline \
uv run --project ../.. --package layout-flow --extra vendor --with rootutils --with wandb \
  src/train.py \
  experiment=LayoutFlow_RICO dataset=RICO model=LayoutFlow model.sampler.out_dim=9 \
  trainer.max_epochs=1000 trainer.devices=1 model.scheduler=null model.fid_calc_every_n=0 \
  +trainer.limit_val_batches=0 trainer.num_sanity_val_steps=0 \
  checkpoint.monitor=null checkpoint.save_top_k=1 \
  +checkpoint.save_last=true +checkpoint.save_on_train_epoch_end=true \
  checkpoint.dirpath=../../.cache/layout-flow/full-run/original-rico25/checkpoints \
  dataset.dataset.data_path=../../.cache/layout-flow/data/rico25
cd "$root"
```

For PubLayNet, replace `RICO` with `PubLayNet`, `rico25` with `publaynet`, and `out_dim=9` with `out_dim=7`. By default, the original code saves checkpoints only when it computes FID. The first four `checkpoint` options save the model after every epoch instead, so `last.ckpt` also exists after an interrupted run. The second checkpoint file has `FID_Layout=0.00` in its name, which is not a score.

To continue an interrupted run, set `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` and add `ckpt_path=<path to last.ckpt>` to the same command.

The training script has no seed option. It always sets the GPU seed to 42975, and leaves the seed for the initial weights and the order of the data open.

Score that model with the original evaluation script:

```bash
root=$PWD
cd vendor/layout-flow
mkdir -p results
CUDA_VISIBLE_DEVICES=<gpu-index> TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
uv run --project ../.. --package layout-flow --extra vendor --with rootutils \
  src/test.py \
  checkpoint=../../.cache/layout-flow/full-run/original-rico25/checkpoints/last.ckpt \
  model=LayoutFlow dataset=RICO task=uncond cond_mask=uncond \
  ode_solver=euler model.inference_steps=100 calc_miou=True multirun=False \
  dataset.dataset.data_path=../../.cache/layout-flow/data/rico25
cd "$root"
```

To score the released weights, set `checkpoint` to `../../.cache/layout-flow/original/checkpoints/checkpoint_RICO_LayoutFlow.ckpt`. This script has no seed option either, so a new run gives different values. Alignment varies most, because a few layouts with large values dominate its mean.

The script cannot load a model trained with this package. Such a checkpoint has other names for the weights and lacks the model settings that the script reads. The recorded runs used a converted file, `.cache/layout-flow/full-run/<ours-dataset>/eval-vendor-protocol/last-vendor-compatible.ckpt`, but the repository has no script that creates it.

## Regeneration Metadata

Trained models, scores and stage outputs are not in the repository. They were written to:

```text
.cache/layout-flow/full-run/
.cache/layout-flow/stage-evidence/
```

The original code was used at [this version](https://github.com/JulianGuerreiro/LayoutFlow/tree/8e0b8b697540c32bcfc10f21125c1dd3ce8df287), which `vendor/layout-flow` points to. The released weights are in the authors' [Hugging Face repository](https://huggingface.co/JulianGuerreiro/LayoutFlow). Download them with `bash models/layout-flow/reproduce/get-assets.sh` and check them with this command:

```bash
root=$PWD
cd .cache/layout-flow/original
printf '%s  %s\n' 'c684dbc71ed20a0fd6b49a7ba794055bcfcd494b81856015189d31152d86bc7c' 'checkpoints/checkpoint_RICO_LayoutFlow.ckpt' 'af5d5ca96009e2f373c3659760e0297678f9cb994a08239cb316ad6b3386e4ee' 'checkpoints/checkpoint_PubLayNet_LayoutFlow.ckpt' | sha256sum -c
cd "$root"
```
