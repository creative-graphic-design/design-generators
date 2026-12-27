---
icon: lucide/dumbbell
tags:
  - Training
  - Reproducibility
---

# DS-GAN Training

This package can train DS-GAN on PKU-PosterLayout, but nobody has yet run the full 300 epochs with it. So far, training here has only been compared with the authors' code over short runs of up to 300 steps, which is less than four epochs. Several of these comparisons fail.

| What was compared with the original code                          | Result                                                                                         |
| ----------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| Model, starting weights, optimizer, and learning-rate schedule    | Match                                                                                          |
| Training loss on one batch                                        | **Fails**: the difference is tiny, but larger than between repeated runs of one system         |
| One optimizer update                                              | **Unstable**: passed in one of two runs                                                        |
| 300 steps, each system on its own                                 | **Fails**; cause unknown                                                                       |
| 300 steps, both systems reset to the same state before each step  | **Fails** from step 2; cause unknown                                                           |
| Training data, test images, and scores of the released checkpoint | Match                                                                                          |
| Full training                                                     | Not run ([issue 425](https://github.com/creative-graphic-design/design-generators/issues/425)) |

Do not assume that a model trained here is as good as the authors' checkpoint. To use that checkpoint instead, follow [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/ds-gan/REPRODUCING.md).

## Install

Run all commands from the repository root. Generated files go under `.cache/ds-gan/`.

```bash
UV_FROZEN=1 uv sync --package ds-gan --extra training
```

## Data

Training uses [PKU-PosterLayout](https://huggingface.co/datasets/creative-graphic-design/PKU-PosterLayout), with 9,974 training posters and 905 test images. It has no validation split.

The training code does not download the dataset. It reads it from `~/.cache/huggingface/datasets`, even if `HF_HOME` or `HF_DATASETS_CACHE` names another directory. Load the dataset once to fill the cache; the download is about 7 GB and takes about 14 GB of disk space:

```bash
uv run --package ds-gan --extra training python -c "from datasets import load_dataset; load_dataset('creative-graphic-design/PKU-PosterLayout', 'default', revision='af3a6fdadeaf604fec8a735fd05043e44b93879d')"
```

If your cache is in another directory, for example `$HF_HOME/datasets`, link the dataset to the place where training and the comparison commands look for it:

```bash
mkdir -p ~/.cache/huggingface/datasets
ln -s <cache-directory>/creative-graphic-design___pku-poster_layout ~/.cache/huggingface/datasets/
```

Without a link, add `--data.cache_dir=<cache-directory>` to the training command and set `DSGAN_HF_CACHE=<cache-directory>` for the comparison commands. `s3-production-wiring` still needs the link, because it always reads the home directory.

If several versions of the dataset are cached, the code uses only the last one in name order. The revision above is the one used for the results on this page.

Images are resized to 350 × 240 pixels, and the two saliency maps are merged by taking the larger value at each pixel. Elements marked `INVALID` are left out.

Training also needs two pretrained ResNet backbones. The last two commands check that the files are complete:

```bash
mkdir -p .cache/ds-gan/backbones
curl -L --fail --output .cache/ds-gan/backbones/resnet50_a1_0-14fe96d1.pth https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-rsb-weights/resnet50_a1_0-14fe96d1.pth
curl -L --fail --output .cache/ds-gan/backbones/resnet18-5c106cde.pth https://download.pytorch.org/models/resnet18-5c106cde.pth
echo 14fe96d1f9fb311a60490082d2077e6e60427dcfe21839ddf934cce948f72b0f .cache/ds-gan/backbones/resnet50_a1_0-14fe96d1.pth | sha256sum -c
echo 5c106cde386e87d4033832f2996f5493238eda96ccf559d1d62760c4de0613f8 .cache/ds-gan/backbones/resnet18-5c106cde.pth | sha256sum -c
```

## Configs

The one configuration, [`ds_gan_pku_posterlayout.yaml`](https://github.com/creative-graphic-design/design-generators/blob/main/models/ds-gan/configs/training/ds_gan_pku_posterlayout.yaml), uses the authors' settings: 300 epochs, batch size 128, and up to 32 elements per layout. It keeps the checkpoint of the latest epoch.

The number of GPUs differs. The original script splits each batch over four GPUs, so its batch normalization sees 32 images at a time. The command below uses one GPU, where it sees all 128. The comparisons on this page used one GPU for both systems.

## Training Commands

### Train the model

```bash
CUDA_VISIBLE_DEVICES=<gpu-index> UV_FROZEN=1 uv run --package ds-gan --extra training traingen fit --config models/ds-gan/configs/training/ds_gan_pku_posterlayout.yaml --trainer.devices=1
```

Checkpoints go to `.cache/ds-gan/training-runs/pku_posterlayout/checkpoints/`. A later run writes to the same directory and adds a suffix, such as `last-v1.ckpt`, instead of replacing the first files. The settings of each run are saved in `version_<number>` next to it.

Losses are not saved, because the training code does not log them. The package also has no script that turns such a checkpoint into a pipeline for `from_pretrained`; the conversion script in [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/ds-gan/REPRODUCING.md) reads only the authors' format.

### Check the code

Run these after you change the training code. They need no GPU. The tests that compare with the original code are left out here, because they need the files from the next section:

```bash
CUDA_VISIBLE_DEVICES="" uv run --locked --package ds-gan --extra training --extra vendor --with pytest pytest models/ds-gan/tests -m "not vendor_parity" -q
uv run --locked --all-packages --group docs ty check .
uv run --locked --package devharness devharness check jaxtyping-annotations
```

### Rerun the comparison

You need one CUDA GPU, a clean git checkout with no uncommitted or untracked files, the dataset and backbones from [Data](#data), and the original code:

```bash
git submodule update --init vendor/posterlayout-cvpr2023
```

The results on this page used Python 3.11, Torch 2.8.0, and torchvision 0.23.0, both built for CUDA 12.8. To build the same environment, replace the two placeholders with the wheel files or their URLs. Do not install `pip` into it, because the scripts record the list of installed packages.

```bash
export DS_GAN_AUDIT_VENV=.cache/ds-gan/runtime/audit-cu128
UV_FROZEN=1 uv venv --python 3.11 "$DS_GAN_AUDIT_VENV"
UV_FROZEN=1 uv export --frozen --package ds-gan --extra training --extra vendor --format requirements-txt --output-file .cache/ds-gan/runtime/locked-requirements.txt
UV_FROZEN=1 uv pip sync --python "$DS_GAN_AUDIT_VENV/bin/python" .cache/ds-gan/runtime/locked-requirements.txt
UV_FROZEN=1 uv pip install --python "$DS_GAN_AUDIT_VENV/bin/python" <torch-2.8.0+cu128-wheel>
UV_FROZEN=1 uv pip install --python "$DS_GAN_AUDIT_VENV/bin/python" <torchvision-0.23.0+cu128-wheel>
UV_FROZEN=1 uv pip install --python "$DS_GAN_AUDIT_VENV/bin/python" --no-deps --editable models/ds-gan
```

The last comparison, of the released checkpoint's scores, also needs that checkpoint and its converted form:

```bash
UV_FROZEN=1 uv run --package ds-gan --extra download models/ds-gan/scripts/download_original.py --output-dir .cache/ds-gan/original
echo d1afdf0a4965229122f111a842a8afabaca94ef2501ad156a930193994b6bf15 .cache/ds-gan/original/DS-GAN-Epoch300.pth | sha256sum -c
bash models/ds-gan/reproduce/convert-checkpoints.sh
```

Then set these variables. Each result is written to `.cache/ds-gan/stage-evidence/<run-name>/<comparison>/run.json`. Choose a new run name each time: the scripts refuse to overwrite a named run, but without a name they overwrite earlier results.

```bash
export DSGAN_EVIDENCE_RUN=<run-name>
export DSGAN_RESNET18_WEIGHTS=.cache/ds-gan/backbones/resnet18-5c106cde.pth
export DSGAN_RESNET50_WEIGHTS=.cache/ds-gan/backbones/resnet50_a1_0-14fe96d1.pth
export CUDA_VISIBLE_DEVICES=<gpu-index>
export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

Run `s4-bridge` first. It writes the dataset in the file layout the original code reads, and every other comparison except `s3-production-wiring` uses those files. It makes the files read-only, so before you run it again, make them writable with `chmod -R u+w .cache/ds-gan/bridge`.

```bash
"$DS_GAN_AUDIT_VENV/bin/python" models/ds-gan/tests/vendor_parity/training_stage_evidence.py s4-bridge
"$DS_GAN_AUDIT_VENV/bin/python" models/ds-gan/tests/vendor_parity/training_stage_evidence.py s0-static
"$DS_GAN_AUDIT_VENV/bin/python" models/ds-gan/tests/vendor_parity/training_stage_evidence.py s1-forward-loss
"$DS_GAN_AUDIT_VENV/bin/python" models/ds-gan/tests/vendor_parity/training_stage_evidence.py s2-optimizer-step
"$DS_GAN_AUDIT_VENV/bin/python" models/ds-gan/tests/vendor_parity/training_stage_evidence.py s3-lockstep
"$DS_GAN_AUDIT_VENV/bin/python" models/ds-gan/tests/vendor_parity/training_stage_evidence.py s3-lockstep-synchronized
"$DS_GAN_AUDIT_VENV/bin/python" models/ds-gan/tests/vendor_parity/training_stage_evidence.py s3-production-wiring
"$DS_GAN_AUDIT_VENV/bin/python" models/ds-gan/tests/vendor_parity/training_stage_evidence.py s4-evaluation
```

A command that finds a mismatch still ends normally. Read the `result` field in its `run.json` for `PASS` or `FAIL`.

## Reproduction Results

No model has been trained in full with either system here, so there are no training scores to compare.

| Dataset                           | System   | Status                                                                                  | Longest training comparison |
| --------------------------------- | -------- | --------------------------------------------------------------------------------------- | --------------------------- |
| PKU PosterLayout DS-GAN Epoch 300 | original | `not-yet-run (https://github.com/creative-graphic-design/design-generators/issues/425)` | 300 steps, three repeats    |
| PKU PosterLayout DS-GAN Epoch 300 | package  | `not-yet-run (https://github.com/creative-graphic-design/design-generators/issues/425)` | 300 steps, three repeats    |

Numbers below are rounded. The exact values are in the `run.json` files named under [Stage Evidence](#stage-evidence).

### Loss on one batch: fails

The two box losses are exactly equal. The classification loss is not: PyTorch computes it on the GPU in a way that varies slightly from run to run, even within one system. The two systems differ by more than either differs from itself, so the comparison fails. The differences are tiny next to the total loss of about 4.8, but the median difference is twice the median between repeated runs.

| Classification loss                      | Largest difference | Median difference |
| ---------------------------------------- | -----------------: | ----------------: |
| Package against original                 |             7.2e-7 |            2.4e-7 |
| Larger of the two run-to-run differences |             6.0e-7 |            1.2e-7 |

### One optimizer update: unstable

This comparison ran twice and passed once, so its result cannot be relied on. The failing run missed the limit for the optimizer state: the median difference was 9.17e-10, and the limit was 9.02e-10. Only the summary of the failing run survives; the individual runs, 12 for each system, were overwritten.

In the passing run, the package and the original differed as follows:

| Quantity                    | Largest difference | Median difference |
| --------------------------- | -----------------: | ----------------: |
| Gradients                   |             9.1e-9 |            4.2e-9 |
| Optimizer state             |            9.3e-10 |           4.5e-10 |
| Parameters after the update |             4.8e-7 |            2.4e-7 |
| Generator loss              |             4.8e-7 |                 0 |

### 300 steps: fails

**Each system on its own.** Both systems saw identical batches at all 300 steps, but their training states did not stay identical, which is what this comparison requires. The cause has not been found. After 300 steps, the largest differences between the systems were smaller than the largest differences between repeated runs of one system:

| Largest difference after 300 steps | Package against original | Between runs of one system |
| ---------------------------------- | -----------------------: | -------------------------: |
| Parameters                         |                     0.10 |                       0.13 |
| Optimizer state                    |                   0.0089 |                     0.0107 |

**Reset before each step.** Here the package is given the original's weights, optimizer state, and random state before every step. The model outputs and losses first exceed the limit at step 2, and the gradients and optimizer state at step 3. No single operation has been identified as the cause.

This second result is hard to interpret. The limit is meant to come from at least 12 separate repeats per system, but this comparison uses only one repeat per step. That can make the limit too strict.

### Layout scores of the released checkpoint

This comparison tests inference and scoring, not training. The authors' checkpoint was run through the original code and through this package's pipeline, and both outputs were scored with the original `eval.py`. The predictions and all eight scores are identical. Elements that cover less than 0.1% of the canvas count as almost empty and are left out of the other seven scores.

| Score on 905 test images                     | Name in `eval.py` | Better |  Value |
| -------------------------------------------- | ----------------- | ------ | -----: |
| Share of elements that are not almost empty  | `metrics_val`     | higher | 0.8804 |
| Overlap between texts and logos              | `metrics_ove`     | lower  | 0.0216 |
| Misalignment                                 | `metrics_ali`     | lower  | 0.0047 |
| Share of an element that its underlay covers | `metrics_und_l`   | higher | 0.8307 |
| Underlays that fully contain another element | `metrics_und_s`   | higher | 0.4348 |
| Use of the unimportant image area            | `metrics_uti`     | higher | 0.2540 |
| Covering of important image regions          | `metrics_occ`     | lower  | 0.2099 |
| Busy background behind text                  | `metrics_rea`     | lower  | 0.1875 |

`metrics_und_s` is too generous: `eval.py` compares the right edge of the inner element with itself, so an element that sticks out on the right still counts as contained.

The checkpoint predicted 4,832 elements. Of these, 868 extend beyond the edge of the canvas.

### Comparison Scope

| Dataset                           | System | Evaluator                                                                    | Test split | Checkpoint-selection rule                                                                                                                                               | Sample count |
| --------------------------------- | ------ | ---------------------------------------------------------------------------- | ---------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------ |
| PKU PosterLayout DS-GAN Epoch 300 | both   | `vendor/posterlayout-cvpr2023/eval.py:main` on each system's raw predictions | TEST       | Authors' released `DS-GAN-Epoch300.pth`, SHA-256 `d1afdf0a4965229122f111a842a8afabaca94ef2501ad156a930193994b6bf15`, loaded into the vendor and converted package model | 905 layouts  |

## How the comparison was made

This repository checks training in [six stages](https://github.com/creative-graphic-design/design-generators/blob/main/docs/training-reproduction.md#stage-overview), S0 to S5. For DS-GAN they cover:

| Stage | What is compared                                                                                           | Result             |
| ----- | ---------------------------------------------------------------------------------------------------------- | ------------------ |
| S0    | Weights at the start, optimizer and schedule settings, model output, and one data batch                    | Pass               |
| S1    | The loss on one batch, before any update                                                                   | Fail               |
| S2    | Gradients, optimizer state, and weights after one update                                                   | One pass, one fail |
| S3    | 300 steps without resets, 300 steps with a reset before each step, and a short run of the training command | Fail, fail, pass   |
| S4    | All training batches in order, the images of all test batches, and the scores of the released checkpoint   | Pass               |
| S5    | Fully trained models                                                                                       | Not run            |

**S1 and S2.** The two box losses must be exactly equal. The classification loss varies from run to run, so the quantities it affects must only stay within [a limit](#scheduler-and-recipe-notes).

**S3, training command.** The third S3 check runs `traingen fit` for at most one epoch. It passes because the command finished, saved a checkpoint, and stepped both learning-rate schedules. It says nothing about training quality.

**S4, data.** All 78 training batches match in order, images, labels, boxes, and masks. For the 227 test batches only the images were compared, because that split has no annotations. They match too. The original code fills its last test batch with three repeated images; these are removed before scoring.

## Scheduler and Recipe Notes

Both networks use Adam with betas 0.9 and 0.999, epsilon 1e-8, and no weight decay. The learning rate is multiplied by 0.8 at fixed epochs. The first of these is epoch 0, so training starts below the configured rate:

| Network       | Part          | Configured rate | Rate at the start | Multiplied by 0.8        |
| ------------- | ------------- | --------------: | ----------------: | ------------------------ |
| Generator     | Backbone      |            1e-5 |              8e-6 | At 0 and every 50 epochs |
| Generator     | Other weights |            1e-4 |              8e-5 | At 0 and every 50 epochs |
| Discriminator | Backbone      |            1e-4 |              8e-5 | At 0 and every 25 epochs |
| Discriminator | Other weights |            1e-3 |              8e-4 | At 0 and every 25 epochs |

In each step the generator is updated before the discriminator. The adversarial losses of both networks have weight 0 in the first epoch, and the weight grows by 0.01 per epoch until it reaches 1. The generator's reconstruction loss counts fully from the start.

**Random numbers.** In both systems, NumPy draws the classes of the starting layouts, and PyTorch draws their boxes and shuffles the training data. The original code uses the global random states of the two libraries. This package uses its own seeded generators, one for NumPy and one for PyTorch. With seed 0, both systems give the same batches for the 300 steps compared.

**Limit for S1, S2, and the comparison with resets.** Each system is run at least 12 times in separate processes. The largest and the median difference between the systems must be no larger than the same figures within one system, taking the system that varies more. This replaces an earlier rule, under which the difference had to stay within the variation of both systems. The limit was set before the runs reported here, but after earlier runs had failed a test of exact equality ([record](https://github.com/creative-graphic-design/design-generators/issues/425#issuecomment-6099781204)). The comparison with resets uses only one repeat per step, so it does not follow this rule fully.

S2 also checks every single value, so it can fail although the largest and the median difference are within the limit. No gradient may differ between the systems by more than it varies within the system that varies more. The same holds for each updated weight, unless its gradient changes sign between runs and the Adam formula explains the difference exactly. At least one weight with such a sign change must be found and explained this way.

## Seed Policy

All comparisons use seed 0. The 300-step comparison was repeated three times with that same seed, to measure run-to-run variation. No result here shows how training varies with other seeds.

## Stage Evidence

The table below is generated from `training-evidence.yaml` and gives the command, result file, and checksum for each stage. "Natural" means that each system trains on its own, and "synchronized" means that both are reset to the same state before each step. "Envelope", "self", and "cross" refer to the limit [explained above](#scheduler-and-recipe-notes). Files under `.cache/` are not published.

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

## Regeneration Metadata

The results come from [this version of the package](https://github.com/creative-graphic-design/design-generators/commit/d31f9e8f9173f81dd124334a49bad1697bf3cd03), except for the failing S2 run, which used an earlier one. They use the [pinned original code](https://github.com/pku-icst-mipl/posterlayout-cvpr2023/tree/44ee576471f3c06d06fc632f13e3f96d0c381847) and the [pinned dataset](https://huggingface.co/datasets/creative-graphic-design/PKU-PosterLayout/tree/af3a6fdadeaf604fec8a735fd05043e44b93879d).

A rerun that gives the same results produces prediction and score files with the checksums below. The other checksums, also those of the `run.json` files in the table above, only identify the recorded files. A rerun can change them, because several of these files contain details such as process numbers and local paths.

| File                                                                             | SHA-256                                                            |
| -------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| Dataset file list, `.cache/ds-gan/bridge/pku_posterlayout_manifest.json`         | `0c4b673b302e7d37c7ac6fe305fe1a8c4397e48926cfdcb931e5f639a2cb7b69` |
| Installed packages, `.cache/ds-gan/stage-evidence/round-5/**/run.pip-freeze.txt` | `02a1f7cfdb058ce8bfd5134c4860ea98d6385c0abf9c6e1a38804f7ee6c3346b` |
| Predictions of the released checkpoint, same for both systems (`.npz`)           | `d127e029cbdc7c1f7583ddcefeeb63f5744bad158a2963dd810f9807454df197` |
| Printed scores of the released checkpoint, same for both systems (`.txt`)        | `449538f81d20bfd177e8f79811f05607b46d188e8752b2fe2765351b150c4ca1` |
