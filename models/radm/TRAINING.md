---
icon: lucide/dumbbell
tags:
  - Training
  - Reproducibility
  - RADM
---

# RADM Training

This package can train RADM (Relation-Aware Diffusion Model) on the CGL-Dataset V2 posters. To compare it with the authors' code, both were trained for the full 250,000 steps with three random seeds each. The score ranges of the two systems overlap on all five layout metrics. The trained weights are not identical.

Before you rely on this result:

- The rule for calling the scores a match was chosen after the scores were known.
- About a third of the training images have no text features in the released dataset. Both systems were trained with that gap.
- The separate CGL-v2 configuration has never been trained.

## Install

Run all commands from the repository root. Generated files go under `.cache/radm/`.

```bash
uv sync --package radm --extra training
```

To compare with the original code, also install the `vendor` extra, which adds Detectron2. The tests and the original scoring script need two more packages.

```bash
uv sync --package radm --extra training --extra vendor
uv pip install pytest opencv-python-headless
export RADM_REFERENCE_VENV="$PWD/.venv"
git submodule update --init vendor/radm
echo '__pycache__/' >> "$(git -C vendor/radm rev-parse --absolute-git-dir)/info/exclude"
```

The last line makes Git ignore Python's cache folders in the original code. The comparison launcher refuses to start if it finds untracked files there, and running the original code creates these folders.

## Data

Training uses the dataset the RADM authors released as `RADM_dataset.tar.gz`. The public [CGL-Dataset V2 loader][cgl-dataset-v2-loader] downloads the same archive. Its license is unconfirmed. Extract the archive so that `.cache/radm/data/cgl/` contains:

```text
annotations/train.json       annotations/test.json
images/train/                images/test/
text_features/train/         text_features/test/
```

[cgl-dataset-v2-loader]: https://github.com/creative-graphic-design/huggingface-datasets/blob/4f0ce401c81320d96c87d588ae9b6b569635494e/datasets/CGLDatasetV2/CGLDatasetV2.py#L48-L73

| Split    | Annotated images | With text features | Without text features |
| -------- | ---------------: | -----------------: | --------------------: |
| Training |           60,548 |             39,921 |          20,627 (34%) |
| Test     |            1,035 |                995 |               40 (4%) |

Images without text features get all-zero features that are masked out, in this package and in the original code alike. The gap therefore does not favor either system. It may affect a comparison with the paper, because it is unknown how many images had text features in the paper's experiments ([issue 544](https://github.com/creative-graphic-design/design-generators/issues/544), [JD-GenX/RADM issue 7](https://github.com/JD-GenX/RADM/issues/7)).

**Avoid dots in the dataset path when you run the original code.** It cuts the file path at the first dot, so with a path such as `.cache/radm/data/cgl` it finds no text features and silently trains without them. The comparison launcher below rejects paths with dots.

To compare with the original code, make a symlink to the dataset. Put it outside the repository, because the launcher refuses to start if the repository has untracked files. No folder in the link's own path may have a dot in its name:

```bash
ln -s "$PWD/.cache/radm/data/cgl" "$HOME/radm-cgl"
export RADM_CGL_DATA_ROOT="$HOME/radm-cgl"
export RADM_S4_DATA_ROOT="$RADM_CGL_DATA_ROOT"
```

The training loop [below](#train-both-systems-for-the-comparison) passes the first variable to the launcher. The comparison tests read the second.

The dataset names five element types, but the authors' configuration predicts only the first four. This package does the same, so it never predicts the fifth, highlighted text.

## Configs

The configurations are in `models/radm/configs/training`.

| Config                       | Dataset                                         | Purpose                                                  |
| ---------------------------- | ----------------------------------------------- | -------------------------------------------------------- |
| `radm_cgl.yaml`              | CGL-Dataset V2                                  | Full training run; used for the results below            |
| `radm_cgl_v2.yaml`           | CGL-v2                                          | Reads `.cache/radm/data/cgl-v2/`; never trained          |
| `effective_radm_config.yaml` | both                                            | Record of the authors' settings; not a run configuration |
| `radm_s0_deterministic.yaml` | CGL-Dataset V2, training split                  | Checks the model's initial state; does no training       |
| `radm_smoke.yaml`            | Small test data in the CGL layout, not included | One training step of a small model on the CPU            |

`radm_cgl_v2.yaml` is meant for [creative-graphic-design/CGL-Dataset-v2](https://huggingface.co/datasets/creative-graphic-design/CGL-Dataset-v2). The license of that dataset is unconfirmed.

`radm_smoke.yaml` does not run on the data described above. It expects text features with 16 numbers instead of 768, and features for every image.

## Training commands

### Train the package alone

The configuration reads the dataset from `.cache/radm/data/cgl/`. To try the setup, train for two batches. This writes to `.cache/radm/trial/`:

```bash
CUDA_VISIBLE_DEVICES=<gpu-index> uv run --package radm --extra training traingen fit --config models/radm/configs/training/radm_cgl.yaml \
  --trainer.max_epochs=1 --trainer.limit_train_batches=2 --trainer.limit_val_batches=2 \
  --trainer.logger.init_args.save_dir=.cache/radm/trial \
  --trainer.callbacks.init_args.dirpath=.cache/radm/trial/checkpoints
```

Then start the full run:

```bash
CUDA_VISIBLE_DEVICES=<gpu-index> uv run --package radm --extra training traingen fit --config models/radm/configs/training/radm_cgl.yaml \
  --trainer.callbacks+=lightning.pytorch.callbacks.ModelCheckpoint \
  --trainer.callbacks.dirpath=.cache/radm/training-runs/cgl/periodic \
  --trainer.callbacks.every_n_train_steps=5000
```

The first run downloads the ResNet-50 starting weights to `.cache/radm/weights/R-50.pkl` and checks their SHA-256. The final checkpoint goes to `.cache/radm/training-runs/cgl/checkpoints/`.

**Keep the last three options.** They save the newest state every 5,000 steps. Without them, an interrupted run leaves no checkpoint, because the configuration saves only after validation, which happens once, after step 250,000. To continue an interrupted run, add `--ckpt_path="<file>"` with the newest file in `periodic/`. A resumed run has not been compared with an uninterrupted one.

The conversion script does not accept the trained checkpoints. [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/radm/REPRODUCING.md#results-and-limitations) has a short script that turns one into a pipeline for `from_pretrained`.

Plan for a long run. One update took about 1.5 seconds on an A100, which is more than four days for 250,000 updates. In that [measurement](https://github.com/creative-graphic-design/design-generators/issues/261#issuecomment-6675591463), the GPU was busy about 44% of the time and one CPU core was fully loaded.

### Train both systems for the comparison

The launcher `models/radm/scripts/train_cgl_s5.py` trains one system with one seed. Before you start, you need:

- a Python environment with Detectron2, and its path in `$RADM_REFERENCE_VENV`, as set up under [Install](#install)
- one CUDA GPU
- the original code in `vendor/radm`, at the commit this repository pins
- no uncommitted or untracked files in the repository or in `vendor/radm`
- a dataset path without dots, in `$RADM_CGL_DATA_ROOT`
- a new output directory for every system and seed
- a file that records the evaluator check described under [How the comparison was made](#how-the-comparison-was-made)

The launcher only checks that this last file exists and stores its SHA-256. The repository has no script that writes the file; the check itself is `models/radm/tests/vendor_parity/test_s5_evaluation_end_to_end.py`.

The loop below runs six full trainings one after another. An interrupted package run cannot be continued, because the launcher adds no periodic checkpoint. Save the loop as `.cache/radm/train_all.sh`, fill in the two placeholders, and run `bash .cache/radm/train_all.sh` from the repository root.

```bash
set -euo pipefail
export SOURCE_COMMIT="$(git rev-parse HEAD)"
# Replace this with the record you made for this commit.
EVALUATION_PATH_PARITY_ARTIFACT="/path/to/evaluation-path-parity.json"
: "${RADM_CGL_DATA_ROOT:?Set this to the visible dot-free CGL data path}"
for SEED in 1 2 3; do
  for ARM in package original; do
    if [[ "$ARM" == package ]]; then
      OMP_NUM_THREADS=1
    else
      OMP_NUM_THREADS=4
    fi
    PATH="$RADM_REFERENCE_VENV/bin:$PATH" PYTHONPATH=models/radm/src:lib/traingen/src:lib/traingen-parity/src:lib/laygen/src:lib/posgen/src UV_FROZEN=1 CUDA_VISIBLE_DEVICES=<device> PYTHONUNBUFFERED=1 OMP_NUM_THREADS="$OMP_NUM_THREADS" "$RADM_REFERENCE_VENV/bin/python" models/radm/scripts/train_cgl_s5.py --arm "$ARM" --seed "$SEED" --data-root "$RADM_CGL_DATA_ROOT" --source-commit "$SOURCE_COMMIT" --output-dir ".cache/radm/s5/cgl/$SOURCE_COMMIT/$ARM-seed-$SEED" --evaluation-path-parity-artifact "$EVALUATION_PATH_PARITY_ARTIFACT"
  done
done
```

Before training starts, the launcher writes `manifest.json` to the output directory. The file records the code versions, the configuration, the dataset, the hardware, and the command that evaluates the final checkpoint.

Detectron2 0.6 expects an older Pillow. For runs of the original code, the launcher adds `models/radm/scripts/vendor_compat` to `PYTHONPATH`, which restores the missing `PIL.Image.LINEAR` name. The original code downloads its own copy of the ResNet-50 starting weights.

### Evaluate a package checkpoint

This command evaluates the final checkpoint of one package run. It stops if the checkpoint, seed, configuration, or dataset path does not match the run's `manifest.json`. Set `SEED` and `RUN_DIR` to the seed and output directory of that run.

```bash
SEED=1
RUN_DIR="$PWD/.cache/radm/s5/cgl/$(git rev-parse HEAD)/package-seed-$SEED"
CUDA_VISIBLE_DEVICES=<device> PYTHONPATH="$PWD/models/radm/scripts/vendor_compat:$PWD/models/radm/src:$PWD/lib/traingen/src:$PWD/lib/traingen-parity/src:$PWD/lib/laygen/src:$PWD/lib/posgen/src" "$RADM_REFERENCE_VENV/bin/python" models/radm/tests/vendor_parity/evaluate_radm_checkpoint.py --checkpoint "$RUN_DIR/checkpoints/epoch=0-step=250000.ckpt" --manifest "$RUN_DIR/manifest.json" --seed "$SEED" --data-root "$RADM_CGL_DATA_ROOT" --output-dir "$RUN_DIR/evaluation" --device cuda
```

The original `metrics.py` computes the five layout scores from the predictions. Running the file directly does not work, because it contains fixed paths of its authors. This block calls its main function with your paths instead:

```bash
PREDICTIONS="$RUN_DIR/evaluation/coco_instances_results.json"
PYTHONPATH="$PWD/vendor/radm" "$RADM_REFERENCE_VENV/bin/python" - "$RADM_CGL_DATA_ROOT" "$PREDICTIONS" <<'PY'
import sys

from metrics import main

data, predictions = sys.argv[1:]
main(f"{data}/annotations/test.json", predictions, f"{data}/images/test", ".cache/radm/vis_example/")
PY
```

The block also draws every layout and writes the pictures to `.cache/radm/vis_example/`.

### Evaluate an original checkpoint

The original code evaluates its final checkpoint at the end of training. The predictions are in the run's output directory, in `inference/coco_instances_results.json`. To score them, set `PREDICTIONS` to that file and run the rest of the scoring block above.

This block repeats the evaluation. It reads the command from the run's `manifest.json` and starts it in the folder that the launcher recorded there, `vendor/radm`. The recorded command sets `PYTHONPATH` itself, including the Pillow fix.

```bash
RUN_DIR="$PWD/.cache/radm/s5/cgl/$(git rev-parse HEAD)/original-seed-1"
CUDA_VISIBLE_DEVICES=<device> "$RADM_REFERENCE_VENV/bin/python" - "$RUN_DIR/manifest.json" <<'PY'
import json
import subprocess
import sys

with open(sys.argv[1]) as file:
    manifest = json.load(file)
subprocess.run(manifest["evaluator_command"], cwd=manifest["evaluator_cwd"], check=True)
PY
```

The new predictions go to `evaluation/inference/coco_instances_results.json` in the same output directory.

### Rerun the comparison tests

```bash
CUDA_VISIBLE_DEVICES=<device> RADM_REFERENCE_DEVICE=cuda PARITY_REQUIRE=1 UV_FROZEN=1 "$RADM_REFERENCE_VENV/bin/python" -m pytest models/radm/tests/vendor_parity -m "vendor_parity and training" -rs
```

The test of stage S1, `test_s1_radm_fixed_batch_pre_optimizer_parity`, currently stops with `Float did not match Double`. It compares the original's 64-bit box values with 32-bit copies from the package.

The tests need these files:

- the dataset at `.cache/radm/data/cgl/`, and the symlink to it from [Data](#data)
- the starting weights at `.cache/radm/weights/R-50.pkl`; the two-batch trial under [Train the package alone](#train-the-package-alone) downloads them

The longer tests also need the variables below. Without `RADM_RUN_300_LOCKSTEP`, the 300-step test is skipped. Without `RADM_S4_DATA_ROOT`, the tests on real data look for a folder `radm-cgl/` or `radm_cgl/` in the repository and fail.

| Variable                                                                                 | Value                                                            | Test                   |
| ---------------------------------------------------------------------------------------- | ---------------------------------------------------------------- | ---------------------- |
| `RADM_S4_DATA_ROOT`                                                                      | The same dot-free path as `RADM_CGL_DATA_ROOT`                   | all tests on real data |
| `RADM_RUN_300_LOCKSTEP`                                                                  | `1`                                                              | 300 training steps     |
| `RADM_S4_ALLOW_MISSING`                                                                  | `1`; accepts images without text features                        | data order             |
| `RADM_S4_ARCHIVE_SHA256`                                                                 | SHA-256 of your `RADM_dataset.tar.gz`                            | data order             |
| `RADM_E2E_PACKAGE_CHECKPOINT`, `RADM_E2E_VENDOR_CHECKPOINT`, `RADM_E2E_PACKAGE_MANIFEST` | The same weights in both formats, and the package run's manifest | evaluators             |

This repository has no script that writes weights of this package in the format of the original code, which the evaluator test needs.

The data-order test and the 300-step test do not overwrite their reports. Before you run them again, move `.cache/radm/s4/loader-stream.json`, and `run-004-record.jsonl` and `run-004-lockstep-300.jsonl` in `.cache/radm/s5-preflight/`, to another folder.

## Reproduction results

The package and the original code produce layouts with overlapping score ranges on CGL-Dataset V2. The status `s5-practical-reproduction` means that full training runs passed the comparison rule below, without identical weights. CGL-v2 is not part of this comparison, and nothing has been trained on it.

Scores are the mean ± sample standard deviation over training seeds 1, 2, and 3, with one evaluation per seed. They are rounded to four decimal places.

| Dataset        | System   | Status                                         |       `R_ove` ↓ |       `R_ali` ↓ |       `R_und` ↑ |       `R_occ` ↑ |       `R_com` ↓ |
| -------------- | -------- | ---------------------------------------------- | --------------: | --------------: | --------------: | --------------: | --------------: |
| CGL-Dataset V2 | original | `s5-practical-reproduction`                    | 0.0870 ± 0.0012 | 0.0059 ± 0.0004 | 0.9744 ± 0.0042 | 0.9974 ± 0.0006 | 8.0682 ± 0.3150 |
| CGL-Dataset V2 | package  | `s5-practical-reproduction`                    | 0.0841 ± 0.0044 | 0.0064 ± 0.0009 | 0.9685 ± 0.0052 | 0.9948 ± 0.0030 | 8.1064 ± 0.0615 |
| CGL-v2         | original | `blocked (not part of the planned comparison)` |         not run |         not run |         not run |         not run |         not run |
| CGL-v2         | package  | `blocked (not part of the planned comparison)` |         not run |         not run |         not run |         not run |         not run |

The arrows show whether lower or higher is better.

- `R_ove`: how much elements overlap, leaving out underlays and embellishments.
- `R_ali`: how far elements are from being aligned with each other.
- `R_und`: how much of an element each underlay covers. For every underlay, only the best-covered element counts.
- `R_occ`: the share of test images that get at least one element.
- `R_com`: how busy the background is behind the logo.

### CGL-Dataset V2 S5 Comparison Results

All five scores pass. A score passes when both conditions hold:

1. The original and package ranges over the three seeds overlap.
2. The two means differ by at most twice the pooled sample standard deviation.

This rule was [chosen after the scores were known](https://github.com/creative-graphic-design/design-generators/issues/261#issuecomment-6840240139). With three seeds per system, it can miss small differences.

| Score   | Difference of means | Allowed difference | Ranges overlap | Result |
| ------- | ------------------: | -----------------: | -------------- | ------ |
| `R_ove` |              0.0029 |             0.0065 | yes            | pass   |
| `R_ali` |              0.0006 |             0.0014 | yes            | pass   |
| `R_und` |              0.0059 |             0.0094 | yes            | pass   |
| `R_occ` |              0.0026 |             0.0042 | yes            | pass   |
| `R_com` |              0.0382 |             0.4539 | yes            | pass   |

Scores for each seed:

| System   | Seed | `R_ove` | `R_ali` | `R_und` | `R_occ` | `R_com` |
| -------- | ---: | ------: | ------: | ------: | ------: | ------: |
| original |    1 |  0.0882 |  0.0063 |  0.9792 |  0.9971 |  8.4317 |
| original |    2 |  0.0857 |  0.0057 |  0.9716 |  0.9971 |  7.8748 |
| original |    3 |  0.0870 |  0.0056 |  0.9725 |  0.9981 |  7.8980 |
| package  |    1 |  0.0806 |  0.0075 |  0.9745 |  0.9942 |  8.1260 |
| package  |    2 |  0.0891 |  0.0059 |  0.9652 |  0.9923 |  8.0375 |
| package  |    3 |  0.0826 |  0.0059 |  0.9658 |  0.9981 |  8.1558 |

### Comparison with the paper

Neither system reproduces the paper's overlap score: elements overlap almost twice as much as in [Table 1 of the paper](https://arxiv.org/html/2306.09086v2#S5.T1). `R_und` is slightly worse than in the paper, and `R_ali` and `R_com` are better. `R_occ` is equal for the original code and slightly worse for the package.

| Score     |  Paper | Original code | Package |
| --------- | -----: | ------------: | ------: |
| `R_ove` ↓ |  0.046 |         0.087 |   0.084 |
| `R_ali` ↓ |  0.008 |         0.006 |   0.006 |
| `R_und` ↑ |  0.983 |         0.974 |   0.968 |
| `R_occ` ↑ |  0.997 |         0.997 |   0.995 |
| `R_com` ↓ | 10.260 |         8.068 |   8.106 |

The released code does not follow the paper's settings. Its [main][radm-config] and [base][radm-base-config] configurations train for 250,000 steps on images with a short edge of 480 to 800 pixels. The [paper][radm-paper-settings] describes 100 epochs with batch size 16 on 384 × 600 images.

[radm-config]: https://github.com/JD-GenX/RADM/blob/413f87a45760ceac5635b6a08c8047f86478acf5/configs/radm.yaml
[radm-base-config]: https://github.com/JD-GenX/RADM/blob/413f87a45760ceac5635b6a08c8047f86478acf5/configs/Base-RADM.yaml
[radm-paper-settings]: https://arxiv.org/html/2306.09086v2#S5.SS1

### Comparison Scope

Both systems were scored on all 1,035 test images with one sampling step, class threshold 0.25, and duplicate-removal (NMS) threshold 0.15. The evaluation seed equals the training seed. The original `metrics.py` computed all scores, in the same way for both systems. Each checkpoint was evaluated once.

| Dataset        | System   | Evaluator                                                                                                    | Test split | Checkpoint-selection rule                 | Sample count          |
| -------------- | -------- | ------------------------------------------------------------------------------------------------------------ | ---------- | ----------------------------------------- | --------------------- |
| CGL-Dataset V2 | original | end-of-training Detectron2 evaluation; saved predictions scored with `vendor/radm/metrics.py`                | test       | final weights, `model_final.pth`          | 1,035 images per seed |
| CGL-Dataset V2 | package  | `models/radm/tests/vendor_parity/evaluate_radm_checkpoint.py --seed N`; scored with `vendor/radm/metrics.py` | test       | final weights, `epoch=0-step=250000.ckpt` | 1,035 images per seed |
| CGL-v2         | both     | not run                                                                                                      | not run    | not run                                   | not run               |

The package run keeps the checkpoint with the lowest validation loss. Validation runs only once, after step 250,000, so this is always the final checkpoint.

## How the comparison was made

Before the full training runs, the package and the original code were compared step by step. The checks form six stages, named S0 to S5, each building on the one before.

| Stage | What it checks                                                           | Result                                                                                                                                               |
| ----- | ------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| S0    | Settings and starting weights                                            | Same settings; the 265 pretrained ResNet-50 tensors are equal; all 445 parameters use the same initialization method                                 |
| S1    | One batch, up to the loss and before the weights change                  | All recorded values identical                                                                                                                        |
| S2    | One weight update                                                        | All recorded values identical                                                                                                                        |
| S3    | 300 updates in step, then three independent 1,500-update runs per system | 300 updates identical; losses of the independent runs agree within the allowed range                                                                 |
| S4    | Training data order, and both evaluators on the same weights             | All 3,784 batches of the training stream match: images and labels exactly, boxes within 1e-6 of the image size; both evaluators found 4,511 elements |
| S5    | Full training with three seeds per system                                | All five scores pass; see [the results](#cgl-dataset-v2-s5-comparison-results)                                                                       |

What these checks do not cover:

- The S1 result comes from an earlier version of the code. The test has [stopped working](#rerun-the-comparison-tests) since then.
- S1, S2, and the 300 updates of S3 feed the original code's batches to the package. The package's own data loading is checked in S4.
- The 300 identical updates use PyTorch's deterministic mode. Full training does not, so its weights differ between systems.
- In S4, text features and masks were compared on one training image and one test image.
- The output files of S1 and S2 were not kept. Only their checksums remain, in the table below.
- The `manifest.json` files of the full runs do not name the evaluator check they relied on, although the repository's rules ask for it.
- The evaluator report of S4 leaves out how many boxes lie outside the image. A [separate count](https://github.com/creative-graphic-design/design-generators/issues/261#issuecomment-6840240139) of its saved predictions found 2 for each system.
- Neither system met the repository's requirement that the GPU limit the training speed. The runs went ahead under recorded exceptions for [the package](https://github.com/creative-graphic-design/design-generators/issues/261#issuecomment-6675591463) and [the original code](https://github.com/creative-graphic-design/design-generators/issues/261#issuecomment-6355442878).

One recorded run of several stage S0 test files against the [original RADM code](https://github.com/JD-GenX/RADM/tree/413f87a45760ceac5635b6a08c8047f86478acf5) ended with 23 passed. The table under [Stage evidence](#stage-evidence) has a run with more tests, which ended with 29 passed. The test in `test_s0_radm_topology.py` compares the settings. In it, text encoding fields are derived from the selected mapper: the size and the number of text features come from the original's data loader. The class-mapping and derived-output guards make the test fail if the package lists other element types than the original, or predicts other ones.

## Scheduler and recipe notes

The package follows the authors' released configuration.

| Setting                | Value                                                                                      |
| ---------------------- | ------------------------------------------------------------------------------------------ |
| Optimizer              | AdamW, learning rate 2.5e-5, weight decay 1e-4                                             |
| Batch size             | 16, on one GPU, in 32-bit precision                                                        |
| Length                 | 250,000 updates                                                                            |
| Learning-rate schedule | Starts at 1% and rises over 1,000 updates; divided by 10 after 150,000 and 220,000 updates |
| Gradient clipping      | Norm of the whole model limited to 1.0                                                     |
| Diffusion              | 1,000 noise levels in training, one sampling step in evaluation, signal scale 2.0          |
| Boxes                  | 100 candidate boxes, six refinement heads                                                  |
| Data loading           | No worker processes; wide and tall images are put in separate batches                      |

Weight averaging (EMA) and mixed precision (AMP) are not used. Keep Lightning's `gradient_clip_val` at `0.0`: the optimizer already clips the gradients, and setting both would clip twice.

### Backbone weights

Training starts from Detectron2's copy of the torchvision ImageNet ResNet-50, [`R-50.pkl`](https://dl.fbaipublicfiles.com/detectron2/ImageNetPretrained/torchvision/R-50.pkl). To store it elsewhere, set `model.init_args.pretrained_backbone_weights`.

Do not replace it with torchvision's current default weights, which are a [newer version](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html), or with Detectron2's `MSRA/R-50.pkl`, which was trained differently. The file is licensed under [CC BY-SA 3.0](https://github.com/facebookresearch/detectron2/blob/main/MODEL_ZOO.md#imagenet-pretrained-models), so credit the source and keep the same license if you share it or an adaptation.

### Details that must match the original code

If you change the training code, keep these details. The package matches the original code in each of them, and the tests check them, except for the order in the last point.

- Clip target boxes to the image after resizing it.
- Pass timesteps to the time embedding as 64-bit integers.
- Compute box updates in the original order, including the limit on width and height before the exponential.
- Scale boxes to pixels before converting them to 32-bit floats.
- Store pooled image features in one contiguous block of memory.
- Initialize the refinement heads with the same methods in the same order.

## Seed policy

The full comparison uses training seeds 1, 2, and 3 for each system. The same seed controls the initial weights, the data order, and the evaluation. Stages S0 to S4 use fixed test seeds that say nothing about variation between training runs.

## Stage evidence

This table is generated from `training-evidence.yaml` and holds the exact commands, files, and checksums for each stage. The commands assume the environment variables from [Rerun the comparison tests](#rerun-the-comparison-tests). The recorded runs used an NVIDIA A100-SXM4-80GB with PyTorch 2.8.0, torchvision 0.23.0, Detectron2 0.6, and CUDA 12.8.

<!-- training-stage-evidence:generated:start -->
| Stage | Status   | Command                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | Checkpoint Smoke Command                                                                                                                                | Full-run Config                              | Artifact                                                                                                                                                                                                                                                                                | Result                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | Checkpoint Path                                                                                                | Checkpoint SHA-256                                                 |
| ----- | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| S0    | complete | `CUDA_VISIBLE_DEVICES=<device> RADM_REFERENCE_DEVICE=cuda PARITY_REQUIRE=1 UV_FROZEN=1 "$RADM_REFERENCE_VENV/bin/python" -m pytest models/radm/tests/vendor_parity/test_s0_reference_adapter.py models/radm/tests/vendor_parity/test_s0_radm_topology.py models/radm/tests/test_training_s0_contracts.py -m 'not integration' -q -rs; RADM_R50_WEIGHTS=.cache/radm/weights/R-50.pkl PARITY_REQUIRE=1 UV_FROZEN=1 "$RADM_REFERENCE_VENV/bin/python" -m pytest models/radm/tests/vendor_parity/test_radm_pretrained_backbone.py::test_s0_training_module_initializes_backbone_from_converted_r50 -q -rs` | not required                                                                                                                                            | not required                                 | `models/radm/configs/training/effective_radm_config.yaml`; `models/radm/src/radm/training/r50_weights_manifest.json`; `models/radm/tests/vendor_parity/test_radm_pretrained_backbone.py`                                                                                                | Asserted static gate: 29 passed; initializer-scheme table: 445 rows and 0 mismatches. The focused construction test passes with all 265 converted ResNet body tensors equal and package-owned FPN initialization retained.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | not required                                                                                                   | not required                                                       |
| S1    | complete | `CUDA_VISIBLE_DEVICES=<device> RADM_REFERENCE_DEVICE=cuda PARITY_REQUIRE=1 UV_FROZEN=1 RADM_S1_EVIDENCE_PATH=.cache/radm/s1/run-commit-41bfead.json "$RADM_REFERENCE_VENV/bin/python" -m pytest models/radm/tests/vendor_parity/test_s1_radm_training.py::test_s1_radm_fixed_batch_pre_optimizer_parity -s -q -rs`                                                                                                                                                                                                                                                                                     | not required                                                                                                                                            | not required                                 | `.cache/radm/s1/run-commit-41bfead.json`                                                                                                                                                                                                                                                | Asserted gate over the one-batch population; no first divergence, maximum absolute and relative errors 0.0. The artifact is not retained in the current reference cache; SHA-256 9bdcba760376942031ee50e148f42ae14810c5837951987a42949cacab6ec0aa is the value recorded at the time.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | not required                                                                                                   | not required                                                       |
| S2    | complete | `CUDA_VISIBLE_DEVICES=<device> RADM_REFERENCE_DEVICE=cuda PARITY_REQUIRE=1 UV_FROZEN=1 RADM_S2_EVIDENCE_PATH=.cache/radm/s2/run-commit-41bfead.json "$RADM_REFERENCE_VENV/bin/python" -m pytest models/radm/tests/vendor_parity/test_s1_radm_training.py::test_s2_radm_one_optimizer_step_parity -s -q -rs`                                                                                                                                                                                                                                                                                            | not required                                                                                                                                            | not required                                 | `.cache/radm/s2/run-commit-41bfead.json`                                                                                                                                                                                                                                                | Asserted gate over the one-step population; no first divergence, maximum absolute and relative errors 0.0. The artifact is not retained in the current reference cache; SHA-256 77044ab34d395f4deb36b38f20923ebfbc8722d1c22fe4470a09660c52ecb555 is the value recorded at the time.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | not required                                                                                                   | not required                                                       |
| S3    | complete | `PARITY_REQUIRE=1 "$RADM_REFERENCE_VENV/bin/python" -m pytest models/radm/tests/vendor_parity/test_radm_300_lockstep.py::test_radm_300_step_cgl_lockstep -s -q -rs; aggregate_envelope.py`                                                                                                                                                                                                                                                                                                                                                                                                             | `traingen fit --config models/radm/configs/training/radm_cgl.yaml --trainer.max_epochs=1 --trainer.limit_train_batches=2 --trainer.limit_val_batches=2` | not required                                 | `.cache/radm/s5/cgl/prelaunch-4e5c31d/lockstep/evidence.jsonl`; `.cache/radm/s5/cgl/prelaunch-4e5c31d/envelope/envelope-summary.json`; `.cache/radm/s5/cgl/prelaunch-4e5c31d/envelope/aggregate_envelope.py`; `.cache/radm/s5/cgl/prelaunch-4e5c31d/smoke/checkpoint-verification.json` | PASS: the checkpoint smoke saved top-k epoch=0-step=2.ckpt at global_step=2. Lockstep passed 300/300 steps with all recorded loss, gradient, postclip-gradient, parameter, and optimizer-state differences at 0.0; batch order and RNG matched 300/300. The three-seed × 1,500-update loss envelope passes for both arms. Rounded to six decimal places, original seed medians are 13.499905, 13.262735, and 12.595873; package medians are 13.808274, 13.373419, and 13.486192; the package median 13.486192 is inside the inclusive original envelope [11.691840, 14.403937]. Artifact SHA-256 values for the lockstep evidence, envelope summary, aggregation script, and checkpoint smoke are b7302b27a6ecc12461f06a04ff34217a5678d28f4a01c7ea8dca7503c47fcb68, e8bf7dfc70730239782c0850ff71d2e8e0e8e22d9973a6480d22efecf4d53d3e, c7effcdb97771c16893819a93e32b562c7f25fa759a9e2eea1bfaa3bdcb99937, and 6868f4f257351f838f3684d839a66d8f1fa2c7398f29fef03821c841d57b9760, respectively. | `.cache/radm/s5/cgl/prelaunch-4e5c31d/smoke/cwd/.cache/radm/training-runs/cgl/checkpoints/epoch=0-step=2.ckpt` | `6f069f600805698862d460e8050421fd899467e5a99bbdb53157da55063788c0` |
| S4    | complete | `PARITY_REQUIRE=1 "$RADM_REFERENCE_VENV/bin/python" -m pytest models/radm/tests/vendor_parity/test_s4_radm_loader_stream.py::test_s4_radm_loader_stream_parity -s -q -rs; evaluation test test_s5_package_and_vendor_evaluators_use_the_same_checkpoint_and_images`                                                                                                                                                                                                                                                                                                                                    | not required                                                                                                                                            | not required                                 | `.cache/radm/s5/cgl/prelaunch-4e5c31d/s4/report.json`; `.cache/radm/s5/cgl/prelaunch-4e5c31d/evaluation/evaluation-identity-report.json`                                                                                                                                                | PASS: the full train stream matched for 3,784 batches / 60,544 images; audited train/test samples had matching text features and masks with 768 and 4,608 valid nonzero feature elements, respectively. Evaluation-path parity passed with test text enabled; package-loader replay and vendor audit each found 995 valid nonzero test images, while 40 images used the missing-feature zero fallback. The saved predictions contain 4,511 predictions per system; a read-only count found 2 out-of-bounds boxes in 2 images per system, measured in the original input frame. SHA-256 values are cb6f3952f32dde3bb83c71a23cd630c0d3c0a29c1ca4439f4be9d8d1910713de for the stream report and 8b73707122f54d464d06d43d8d28e99d4dbd930cf3d169ec2c9980080fa2650e for the evaluation identity report.                                                                                                                                                                                           | not required                                                                                                   | not required                                                       |
| S5    | complete | `python models/radm/scripts/train_cgl_s5.py --arm "$ARM" --seed "$SEED" --data-root "$RADM_CGL_DATA_ROOT" --source-commit "$SOURCE_COMMIT" --output-dir "$OUTPUT_ROOT" (CLI shape; the manifests do not retain the shell command). The manifests record the training seed, data-root alias and target, output_root, and runtime.omp_num_threads. Original-arm manifests also record the compatibility path as vendor_compatibility.pythonpath_entry. The manifests do not record the full PYTHONPATH, PATH, UV_FROZEN, PYTHONUNBUFFERED, or CUDA_VISIBLE_DEVICES.`                                     | not required                                                                                                                                            | `models/radm/configs/training/radm_cgl.yaml` | `.cache/radm/s5/cgl/production-4e5c31d/{package,original}-seed-{1,2,3}/manifest.json`; evaluation-path-parity: `.cache/radm/s5/cgl/prelaunch-4e5c31d/evaluation/evaluation-identity-report.json`                                                                                        | Six original and package runs of CGL-Dataset V2 launched on 2026-11-06 JST from source commit 4e5c31d44052ae0f8f682c073ba6ab9d940be503 and completed later. Both systems pass all five primary metrics under the accepted rule, with status s5-practical-reproduction; see [CGL-Dataset V2 S5 Comparison Results](#cgl-dataset-v2-s5-comparison-results). The manifests record runtime.omp_num_threads as 1 for package runs and 4 for original runs. The package config is models/radm/configs/training/ radm_cgl.yaml (SHA-256 fe21473130ef86caebd0da991cc7b8e692fe3d3010af172b06c6363b8f76683e); the original config is vendor/radm/configs/radm.yaml (SHA-256 66757da8054edf7a491a5147ba65acc63fe7898f6fb6a70d97f7fd4b507a0856).                                                                                                                                                                                                                                                        | not required                                                                                                   | not required                                                       |
<!-- training-stage-evidence:generated:end -->

## Regeneration metadata

The files behind these results are not in the repository. If you have a copy, this table identifies the dataset, the full runs, and a measurement of how busy the GPU was. Paths are relative to `.cache/radm/`. The files of stages S1 to S4 are in the table under [Stage evidence](#stage-evidence).

| File                                                                      | SHA-256                                                            |
| ------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| Dataset: extracted files of `RADM_dataset.tar.gz`, hashed by the launcher | `6ca8d9221f2c1a17a771036d480d74df71e908bd58a8f3ed3017ed4a2f1e4c15` |
| `s5/cgl/production-4e5c31d/package-seed-1/manifest.json`                  | `f92fb3f77f05639187538fe4d8f239e2196b338056e0689d56c78ea58d40f690` |
| `s5/cgl/production-4e5c31d/package-seed-2/manifest.json`                  | `d89ae03c20721b430edebee39dac72e735284dc1e2437172e8198987f7764bce` |
| `s5/cgl/production-4e5c31d/package-seed-3/manifest.json`                  | `c4251f60880b9dcb82c94fe2a1dd5933f6faa38351cbc5dc07bf2db8262deb7c` |
| `s5/cgl/production-4e5c31d/original-seed-1/manifest.json`                 | `c66a862e6f835a3d04581e7b4496886d1027d2000d8760ee34dad873f1c3e9df` |
| `s5/cgl/production-4e5c31d/original-seed-2/manifest.json`                 | `dfbc118a27c348fc4cab811b201dba019a7458ecb68f086dd7fb7d34ceb402b9` |
| `s5/cgl/production-4e5c31d/original-seed-3/manifest.json`                 | `325bb2a78cfa2aeea268977b3f09e840b36e782bd4d02f83751121d6b9d33b31` |
| `s5/cgl/prelaunch-4e5c31d/gpu-bound/seed-1-steps300-500.json`             | `3b58a296b2f450a201272d7ab34cf494d5e568091a58c6ef00fd7a6f8e91a9e2` |
| `s5/cgl/prelaunch-4e5c31d/logs/gpu-bound-seed1.log`                       | `61ae87225c7a2bec62d050cd63e4c5f340aa9142fc106db097fc9b7dba5c06d5` |

The unrounded scores are in `s5/cgl/production-4e5c31d/scoring/`, one `<system>-seed-<seed>-vendor-metrics.json` per run.
