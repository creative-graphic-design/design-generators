---
icon: lucide/dumbbell
tags:
  - Training
  - Reproducibility
---

# PixelVAE Training

This guide shows how to train PixelVAE on Crello and export the image encoder that CanvasVAE uses.

It is not yet known whether training with this package gives the same quality as the original TensorFlow code. One 250-epoch run of each system has finished, with seed 0, but neither was evaluated on the test set. The planned comparison with three runs per system is [deferred because of its compute cost](https://github.com/creative-graphic-design/design-generators/issues/31#issuecomment-6719758806). On CPU, single training steps from the same weights stay within fixed limits of the original code, but some of these limits are large.

Run commands from the repository root. Data, logs, checkpoints, and embeddings go under `.cache/pixel-vae/` and are not committed.

## Install

```bash
uv sync --package pixel-vae --extra training
```

To also run the original TensorFlow code for the comparison, add two extras:

```bash
uv sync --package pixel-vae --extra training --extra vendor --extra parity
```

The `vendor` extra installs TensorFlow, which makes training stop with an error. Before you train, run the first command again to remove it.

## Data

Training reads the original Crello v1 archive, not the hosted dataset.

| Dataset   | Source                                                                                                                                                                       | Training / validation images | Prepared files                        |
| --------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------- | ------------------------------------- |
| Crello v1 | [Original archive](https://storage.googleapis.com/ailab-public/canvas-vae/crello-dataset-v1.zip), SHA-256 `f6cab2d0c4d888f5082e3b19cfa841c6f483cecdfcbc02a30bc87bd3393cf91e` | 89,545 / 11,690              | `.cache/pixel-vae/data/crello-image/` |

### Build the Filtered Crello Image Records

These commands download the 3 GB archive and run the [original image preprocessing](https://github.com/CyberAgentAILab/canvas-vae/blob/bc1e2072ba3a253f1b099e8b0c604f6051e787da/src/preprocess/preprocess/transforms/generate_crello_image.py) on CPU. It keeps the PNG previews of `imageElement`, `maskElement`, and `svgElement`, and removes exact duplicates within each split. They use the `canvas-vae` package because its `vendor` extra installs the TensorFlow and Apache Beam versions that the original code needs.

```bash
git submodule update --init vendor/canvas-vae
uv sync --frozen --package canvas-vae --extra vendor
mkdir -p .cache/pixel-vae/crello-v1-source .cache/pixel-vae/data
curl --fail --location \
  https://storage.googleapis.com/ailab-public/canvas-vae/crello-dataset-v1.zip \
  --output .cache/pixel-vae/crello-dataset-v1.zip
echo 'f6cab2d0c4d888f5082e3b19cfa841c6f483cecdfcbc02a30bc87bd3393cf91e  .cache/pixel-vae/crello-dataset-v1.zip' | sha256sum --check
unzip -q .cache/pixel-vae/crello-dataset-v1.zip -d .cache/pixel-vae/crello-v1-source
PYTHONPATH=vendor/canvas-vae/src/preprocess CUDA_VISIBLE_DEVICES='' TF_ENABLE_ONEDNN_OPTS=0 \
  uv run --frozen --no-sync --package canvas-vae --extra vendor python -m preprocess crello-image \
  --input-path .cache/pixel-vae/crello-v1-source \
  --output-path .cache/pixel-vae/data/crello-image \
  --runner DirectRunner --direct_num_workers 0 --direct_running_mode multi_threading
```

Then install the training environment again. This removes the TensorFlow packages, which make training stop with an error:

```bash
uv sync --package pixel-vae --extra training
```

The output directory contains `count.json`, with the number of images per split, and TFRecord files with one `image` field per example. Do not redistribute the archive or the images.

## Training Commands

### Train the Model

```bash
uv run --package pixel-vae --extra training traingen fit \
  --config models/pixel-vae/configs/training/pixel_vae_crello.yaml
```

This trains for 250 epochs of 1,400 batches on one GPU. Checkpoints are saved under `.cache/pixel-vae/training-runs/crello/lightning_logs/version_N/checkpoints/`:

- `best.ckpt` has the weights with the lowest validation reconstruction loss. Use it for the encoder.
- `last.ckpt` has the latest weights and the optimizer state. Use it to resume training.

Set `PIXELVAE_EPOCH_TIMING_FILE` to a file path to record the duration of each epoch.

### Export the Encoder

```bash
uv run --package pixel-vae --extra training models/pixel-vae/scripts/export_trained_encoder.py \
  --checkpoint .cache/pixel-vae/training-runs/crello/lightning_logs/version_0/checkpoints/best.ckpt \
  --output-dir .cache/pixel-vae/encoder-trained
```

Lightning numbers each new run, so change `version_0` if you train more than once. The exported encoder has 2,880,032 parameters and loads with `PixelVAEEncoder.from_pretrained`.

### Resume Training

To resume, add `--ckpt_path` with the path of `last.ckpt`, `--trainer.max_epochs=-1`, and `--trainer.max_steps=350000`, which is the number of steps of the full run. Lightning's restored epoch counter can be ahead of the real epoch, so an epoch limit can stop training too early.

Also set `--data.init_args.sampler_start_epoch` to the number of finished epochs and `--data.init_args.sampler_start_global_step` to the step of the checkpoint, 1,400 per epoch. The data loader starts to read ahead at once, so it must know the epoch before it starts.

A resumed run writes to a new `version_N` directory and starts a new `best.ckpt` there. Before you export the encoder, compare the lowest `val_reconstruction` in the logs of both runs, and use the `best.ckpt` of the better run.

### Run the CPU Comparison

This command checks single training steps against the original code. [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/pixel-vae/REPRODUCING.md) explains the steps and the output. First move or remove `.cache/pixel-vae/crello-dataset-v1.zip` and `.cache/pixel-vae/crello-v1-tfrecords`. The script stops if either of them or its output directory exists. Replace `<full-sha>` with the output of `git rev-parse HEAD`. The script installs TensorFlow, so run the first command under [Install](#install) again before you train.

```bash
PIXELVAE_PARITY_DIR=.cache/pixel-vae/parity/run-<full-sha> \
  bash models/pixel-vae/scripts/run_cpu_parity_acceptance.sh
```

### Train in Segments on Colab

[`run_crello_training_segment.sh`](https://github.com/creative-graphic-design/design-generators/blob/main/models/pixel-vae/scripts/run_crello_training_segment.sh) splits the 250 epochs over several Google Colab sessions. It is for maintainers: it needs input files on the Hugging Face Hub and a wrapper command, `colab-gpu-run`, which are not public. Everyone else should use the training command above.

The script needs `uv` 0.12.22, one GPU, and batch size 64. It takes its inputs as `--hub-input name=location`:

| Name                | When                           | Input                                                                                                                                                  |
| ------------------- | ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `source`            | Always                         | GitHub archive of this repository at a full commit SHA                                                                                                 |
| `data_tar`          | Always                         | `hf://models/<owner>/<repo>/<file>` archive with the image records under `original-run-2/crello-image/`                                                |
| `attribution`       | Always                         | `hf://models/<owner>/<repo>/<file>` report of the 300-step comparison, with SHA-256 `99030e6a1b53303898851707cb1f31b67a681e59b295f20408635b89738d1b17` |
| `resume` and `best` | Every segment except the first | `hf://models/<owner>/<repo>/<file>` `last.ckpt` and `best.ckpt` of the previous segment                                                                |

`PIXELVAE_RESUME_FROM` and `PIXELVAE_BEST_FROM` can name local copies of the two checkpoints instead.

- **Job name:** `pixelvae-<commit>-e<end-epoch>-a<attempt>`, with a 40-character commit and a three-digit end epoch, such as `e068`. The script reads the end epoch from this name.
- **Length:** plan at most 68 epochs per segment. The script does not check this limit.
- **Token:** put a Hub token in the file named by `PIXELVAE_HF_TOKEN_PATH`.
- **Working directory:** `PIXELVAE_WORK_ROOT`, which defaults to the current directory. `COLAB_JOB_WORK_ROOT` must contain exactly one `<job-name>/logs/job.log`.
- **Comparison with the original code:** the first segment also runs 300 steps of both systems side by side and records the differences, without a limit. After a change to the training code, update the report's SHA-256 in the script and set `PIXELVAE_RUN_LOCKSTEP=1` to repeat this.

The script does not upload its results. After you upload a segment, check the uploaded `last.ckpt`:

```bash
CUDA_VISIBLE_DEVICES= uv run --package pixel-vae --extra training \
  models/pixel-vae/scripts/audit_hub_checkpoint.py \
  --repo <owner>/<repo> --checkpoint <file-in-repo> --revision <commit> \
  --minimum-step <last-step-of-the-previous-segment> \
  --output .cache/pixel-vae/segment-audit.json
```

It needs a stored Hub token, and it fails if it sees a GPU or if the checkpoint's step is not above `--minimum-step`; use 0 for the first segment. Compare the SHA-256 and step that it prints with `checkpoints.last_sha256` and `segment.global_step` in the segment's report, `reports/segment-eNNN.json`. Then start the next segment from that file.

## Configs

There is one config, in `models/pixel-vae/configs/training/`.

| Config                  | Dataset   | Purpose                                                       |
| ----------------------- | --------- | ------------------------------------------------------------- |
| `pixel_vae_crello.yaml` | Crello v1 | Original training settings: 250 epochs, batch size 64, seed 0 |

## Reproduction Results

The full comparison with the original code has not been run, so there are no test scores.

| Dataset   | System   | Status                                                                                                                                                                     | Seed scope      | Primary metrics | Loss evidence                                                                                  | Artifact summary                                                            |
| --------- | -------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------- | --------------- | ---------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| Crello v1 | original | `not-yet-run (planned S5 three-seed trainings deferred for compute limit: https://github.com/creative-graphic-design/design-generators/issues/31#issuecomment-6719758806)` | Training seed 0 | No test scores  | 250 epochs finished. Validation reconstruction loss 184.70 at epoch 250, from latent means     | None                                                                        |
| Crello v1 | package  | `not-yet-run (planned S5 three-seed trainings deferred for compute limit: https://github.com/creative-graphic-design/design-generators/issues/31#issuecomment-6719758806)` | Training seed 0 | No test scores  | 250 epochs finished. Validation reconstruction loss 193.7491 at epoch 249, from random latents | Not published; checksums in [Regeneration Metadata](#regeneration-metadata) |

Do not compare the two loss values. The original code computes validation from the mean of the latent distribution. The package run drew random latent vectors instead, which also affected the choice of its best checkpoint. The package now uses the mean, like the original.

The [CanvasVAE comparison on Crello](https://github.com/creative-graphic-design/design-generators/blob/main/models/canvas-vae/TRAINING.md) does not test PixelVAE training. It uses embeddings from the original PixelVAE before any training.

### Comparison Scope

The planned comparison follows the original evaluation.

| Dataset   | System | Evaluator                                                               | Test split     | Checkpoint-selection rule             | Sample count  |
| --------- | ------ | ----------------------------------------------------------------------- | -------------- | ------------------------------------- | ------------- |
| Crello v1 | both   | Reconstruction loss, KL divergence, and total loss of the original code | Crello v1 test | Lowest validation reconstruction loss | 11,428 images |

## Validation Stages

The package is compared with the original code in stages, as defined in the [training-reproduction guide](https://github.com/creative-graphic-design/design-generators/blob/main/docs/training-reproduction.md). S0 to S4 pass.

| Stage | What is compared                                                                  |
| ----- | --------------------------------------------------------------------------------- |
| S0    | Configuration, weight names, and converted initial weights                        |
| S1    | Outputs and losses for one batch                                                  |
| S2    | Gradients, optimizer state, and weights after one training step                   |
| S3    | Losses, outputs, and weights over three training steps                            |
| S4    | Image selection, PNG decoding, batch order, and saving and loading of the encoder |
| S5    | Test losses after full training; not run                                          |

[PARITY_PROTOCOL.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/pixel-vae/PARITY_PROTOCOL.md) has the measured differences and limits for S1 to S4. The batch order in S4 is checked against the package's own fixed order, not against the shuffling of the original code.

## Stage Evidence

This table is generated from [`training-evidence.yaml`](https://github.com/creative-graphic-design/design-generators/blob/main/models/pixel-vae/training-evidence.yaml). It gives the command and result of each stage.

<!-- training-stage-evidence:generated:start -->
| Stage | Status   | Command                                                                                                                               | Checkpoint Smoke Command | Full-run Config                                           | Artifact                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | Result                                                                                                                                                                                                                                                                                                                                                                    | Checkpoint Path | Checkpoint SHA-256 |
| ----- | -------- | ------------------------------------------------------------------------------------------------------------------------------------- | ------------------------ | --------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------- | ------------------ |
| S0    | complete | `PIXELVAE_PARITY_DIR=.cache/pixel-vae/parity/run-<full-sha> bash models/pixel-vae/scripts/run_cpu_parity_acceptance.sh`               | not required             | not required                                              | `.cache/pixel-vae/parity/run-<full-sha>/input-selection-plan.json`; `.cache/pixel-vae/parity/run-<full-sha>/archive-dimensions.json`; `.cache/pixel-vae/parity/run-<full-sha>/diagnostic/s1-diagnostic.json`; `.cache/pixel-vae/parity/run-<full-sha>/diagnostic/inputs.json`; `.cache/pixel-vae/parity/run-<full-sha>/calibration/repeat-1.inputs.json`; `.cache/pixel-vae/parity/run-<full-sha>/calibration/repeat-2.inputs.json`; `.cache/pixel-vae/parity/run-<full-sha>/calibration/repeat-3.inputs.json`; `.cache/pixel-vae/parity/run-<full-sha>/calibration/repeat-1.json`; `.cache/pixel-vae/parity/run-<full-sha>/calibration/repeat-2.json`; `.cache/pixel-vae/parity/run-<full-sha>/calibration/repeat-3.json` | Pass; exact config, complete key map, and bitwise state tensors for one deterministic untrained state.                                                                                                                                                                                                                                                                    | not required    | not required       |
| S1    | complete | `PIXELVAE_PARITY_DIR=.cache/pixel-vae/parity/run-<full-sha> bash models/pixel-vae/scripts/run_cpu_parity_acceptance.sh`               | not required             | not required                                              | `.cache/pixel-vae/parity/run-<full-sha>/diagnostic/s1-diagnostic.json`; `.cache/pixel-vae/parity/run-<full-sha>/input-selection-plan.json`; `.cache/pixel-vae/parity/run-<full-sha>/diagnostic/inputs.json`; `.cache/pixel-vae/parity/run-<full-sha>/calibration/repeat-1.inputs.json`; `.cache/pixel-vae/parity/run-<full-sha>/calibration/repeat-2.inputs.json`; `.cache/pixel-vae/parity/run-<full-sha>/calibration/repeat-3.inputs.json`; `.cache/pixel-vae/parity/run-<full-sha>/heldout.inputs.json`; `.cache/pixel-vae/parity/run-<full-sha>/calibration/repeat-1.json`; `.cache/pixel-vae/parity/run-<full-sha>/calibration/repeat-2.json`; `.cache/pixel-vae/parity/run-<full-sha>/calibration/repeat-3.json`     | Pass; all 6 held-out forward and loss metrics met their frozen limits.                                                                                                                                                                                                                                                                                                    | not required    | not required       |
| S2    | complete | `PIXELVAE_PARITY_DIR=.cache/pixel-vae/parity/run-<full-sha> bash models/pixel-vae/scripts/run_cpu_parity_acceptance.sh`               | not required             | not required                                              | `.cache/pixel-vae/parity/run-<full-sha>/calibration/repeat-1.json`; `.cache/pixel-vae/parity/run-<full-sha>/calibration/repeat-2.json`; `.cache/pixel-vae/parity/run-<full-sha>/calibration/repeat-3.json`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | Pass; all 6 held-out gradient and optimizer metrics met their frozen limits.                                                                                                                                                                                                                                                                                              | not required    | not required       |
| S3    | complete | `PIXELVAE_PARITY_DIR=.cache/pixel-vae/parity/run-<full-sha> bash models/pixel-vae/scripts/run_cpu_parity_acceptance.sh`               | not required             | not required                                              | `.cache/pixel-vae/parity/run-<full-sha>/calibration/repeat-1.json`; `.cache/pixel-vae/parity/run-<full-sha>/calibration/repeat-2.json`; `.cache/pixel-vae/parity/run-<full-sha>/calibration/repeat-3.json`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | Pass; all 4 held-out metrics in the existing three-step model trace met their frozen limits.                                                                                                                                                                                                                                                                              | not required    | not required       |
| S4    | complete | `PARITY_REQUIRE=1 uv run --package pixel-vae --extra training --group dev pytest models/pixel-vae/tests/test_training.py -m training` | not required             | not required                                              | `models/pixel-vae/tests/test_training.py`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Pass on CPU. The S4 legacy-order expectation is package-derived; the 41-PNG fixture's first 20 batch tensors (batch size 2) match the package-deterministic stream at epochs 1 and 11 with six workers, persistent workers, and pinned memory. The dedupe fixture asserts 89,545 train and 11,690 validation records, plus 1,400 and 183 batch-size-64 batches per epoch. | not required    | not required       |
| S5    | pending  | `uv run --package pixel-vae --extra training traingen fit --config models/pixel-vae/configs/training/pixel_vae_crello.yaml`           | not required             | `models/pixel-vae/configs/training/pixel_vae_crello.yaml` | pending                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | Not run; see Reproduction Results.                                                                                                                                                                                                                                                                                                                                        | not required    | not required       |
<!-- training-stage-evidence:generated:end -->

## Scheduler and Recipe Notes

- **Optimizer:** Adam with the Keras update rule and a constant learning rate of 1e-4. There is no schedule or warmup.
- **Loss:** reconstruction of alpha, and of RGB where alpha is at least 16 out of 255, plus 100 times the KL divergence. An L2 penalty of 1e-6 applies to the two dense layers that predict the latent distribution.
- **Validation:** after every epoch.
- **Precision:** 32-bit floats, without mixed precision. PyTorch still lets the GPU use the lower-precision TF32 format for convolutions, which is its default.
- **Not used:** there is no timestep sampler and no moving average of the weights.

### Data Loading

The main process fixes the shuffle order, so the number of workers does not change it. A test checks that the first 20 batches are the same with six workers at epochs 1 and 11.

Six workers are the default because they were the fastest in a test on a machine with eight virtual CPUs: 22.009 batches per second, against 7.754, 10.676, and 18.213 with 0, 2, and 4 workers. Each value was measured over 128 batches. The GPU speed was not measured.

## Seed Policy

The config sets the training seed to 0. Both finished runs used this seed. The planned comparison needs three seeds per system.

The CPU comparison uses TensorFlow's initial weights for seed 0, copied to PyTorch.

## Regeneration Metadata

The generated files are in these directories:

```text
.cache/pixel-vae/data/crello-image/          filtered training images
.cache/pixel-vae/parity/                     reports of the CPU comparison
.cache/pixel-vae/training-runs/crello/       logs and checkpoints
```

The package run used PyTorch 2.13.0 with CUDA 13.0 and with CUDA 12.6. If your GPU driver is too old for the locked CUDA 13.0 build, use the CUDA 12.6 build.

The files of that run are not published. The checksums identify them if you have a copy:

| File                                                      | SHA-256                                                            |
| --------------------------------------------------------- | ------------------------------------------------------------------ |
| `best.ckpt`, epoch 249                                    | `1f2db7a9013ad296307ec1413701392596884dcd80c49e863e901dfba2d27c65` |
| Encoder exported from `best.ckpt`, `model.safetensors`    | `b7925fe15d057925d2b3c28cebe920aa7bb5b88d9988d29e450610b7ba5c9c22` |
| `last.ckpt`, epoch 250                                    | `ab2c0249f08302c5fd81e5fdaf01cf1d16e9c866e2877fe69311077e32eaae87` |
| Encoder file from `last.ckpt`                             | `dd8ed8e8a85bae96eeba8a2cbf5cfdad7b5e23a5456f856039db63ef279a53f2` |
| Embeddings of 114,007 images from the `last.ckpt` encoder | `33f1d1757bc8ae1a6e46d0dd8bd1230c21b133d881a65dfcf1f012ff9738bb3e` |
| Encoder weights that made these embeddings                | `1c3345e75e57add7fc529dd02fee01a5550f48ac09b8e798e51ca570fa9ac62e` |
| Package list with PyTorch for CUDA 12.6                   | `67127ccc31819828846e2cd41bada86d37800801436cb47461aff4d4a248f149` |
| Package list with PyTorch for CUDA 13.0                   | `5edbe286b3b2851230c36f3b92c659e95923e8e3f7780810f5d52c2e97cc274a` |

The embeddings come from `last.ckpt`, not from `best.ckpt`. The CanvasVAE comparison does not use them.
