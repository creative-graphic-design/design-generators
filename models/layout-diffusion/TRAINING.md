# LayoutDiffusion Training

This package can train LayoutDiffusion on RICO25 and PubLayNet, but its models have a worse FID than those of the original code. FID measures how far the generated layouts are from real ones (lower is better). Over three training seeds, FID is 2.13 against 1.85 on RICO25 and 8.16 against 7.67 on PubLayNet. On PubLayNet, elements also line up less well: the alignment score is 1.7 times as high (lower is better). These gaps are several times larger than the variation between seeds, and their cause is not known. [Reproduction Results](#reproduction-results) has all scores.

The recorded package models may also not come from the end of training: see [Which Checkpoint Was Scored](#which-checkpoint-was-scored).

To generate layouts, use the converted released weights from [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-diffusion/REPRODUCING.md).

Run all commands from the repository root unless a step says otherwise. Data, checkpoints and results go under `.cache/layout-diffusion/`, which git ignores.

## Install

```bash
uv sync --package layout-diffusion --extra training
```

Test the installation. This needs no data and runs on the CPU:

```bash
uv run --package layout-diffusion --extra training --with pytest pytest \
  models/layout-diffusion/tests/test_training_configs.py \
  models/layout-diffusion/tests/test_training_utils.py \
  models/layout-diffusion/tests/test_training_lightning.py -q
CUDA_VISIBLE_DEVICES="" uv run --package layout-diffusion --extra training \
  traingen fit \
  --config models/layout-diffusion/configs/training/smoke.yaml
```

## Data

Train on the prepared token files that the authors publish. Download them, about 1.5 GB together with the released weights, then copy them to the names the configs expect. The vocabulary file sets which number stands for which element type, so it must come from the same source.

```bash
bash models/layout-diffusion/reproduce/get-assets.sh
original=.cache/layout-diffusion/original
data=.cache/layout-diffusion/original-data
for stream in RICO_ltrb_lex PublayNet_ltrb_lex; do
  mkdir -p "$data/$stream"
  cp "$original/data/processed_datasets/$stream/src1_train.txt" "$data/$stream/train.txt"
  cp "$original/data/processed_datasets/$stream/src1_valid.txt" "$data/$stream/val.txt"
  cp "$original/data/processed_datasets/$stream/src1_test.txt" "$data/$stream/test.txt"
done
cp "$original/results/checkpoint/discrete_gaussian_pow2.5_aux_lex_ltrb_200_fine_4e5/vocab.json" "$data/RICO_ltrb_lex/"
cp "$original/results/checkpoint/gaussian_refine_pow2.5_aux_lex_ltrb_200_5e5_pub/vocab.json" "$data/PublayNet_ltrb_lex/"
```

| Dataset   | Source                                                                                 | Config or path                                             |
| --------- | -------------------------------------------------------------------------------------- | ---------------------------------------------------------- |
| RICO25    | the authors' [Hugging Face repository](https://huggingface.co/Junyi42/layoutdiffusion) | `.cache/layout-diffusion/original-data/RICO_ltrb_lex`      |
| PubLayNet | the authors' [Hugging Face repository](https://huggingface.co/Junyi42/layoutdiffusion) | `.cache/layout-diffusion/original-data/PublayNet_ltrb_lex` |

## Configs

The configs are in `models/layout-diffusion/configs/training`.

| Config                                          | Dataset           | Seed mode     | Purpose                                                                   |
| ----------------------------------------------- | ----------------- | ------------- | ------------------------------------------------------------------------- |
| `layout_diffusion_rico25.yaml`                  | RICO25            | default       | Full training                                                             |
| `layout_diffusion_publaynet.yaml`               | PubLayNet         | default       | Full training                                                             |
| `layout_diffusion_rico25_deterministic.yaml`    | RICO25            | deterministic | Two training batches and a validation on the CPU, with repeatable results |
| `layout_diffusion_publaynet_deterministic.yaml` | PubLayNet         | deterministic | Two training batches and a validation on the CPU, with repeatable results |
| `smoke.yaml`                                    | generated layouts | deterministic | A short run on the CPU, to test the installation without data             |

## Training Commands

The configs alone train for one epoch. The options below set the same number of steps as in the recorded runs. Run the command once per dataset and seed. The recorded runs use the seeds 102, 103 and 104.

```bash
dataset=rico25 # or publaynet
steps=175000 # or 400000 for publaynet
seed=102 # then 103 and 104
TRANSFORMERS_NO_TORCHVISION=1 CUDA_VISIBLE_DEVICES=<gpu-index> \
  uv run --package layout-diffusion --extra training traingen fit \
  --config "models/layout-diffusion/configs/training/layout_diffusion_$dataset.yaml" \
  --seed_everything="$seed" \
  --trainer.default_root_dir=".cache/layout-diffusion/training-runs/$dataset-seed$seed" \
  --trainer.accelerator=gpu --trainer.devices=1 \
  --trainer.max_epochs=-1 --trainer.max_steps="$steps" \
  --trainer.callbacks.init_args.monitor=null \
  --trainer.enable_progress_bar=false
```

The model after the last step is saved as `lightning_logs/version_0/checkpoints/last.ckpt` in the run directory. A second run with the same settings writes to `version_1`.

Keep `--trainer.callbacks.init_args.monitor=null`. Without it, `last.ckpt` is written only when the validation loss improves, so it holds the model with the lowest validation loss and not the last one.

The conversion script reads only the authors' format, so a trained checkpoint cannot be loaded with `from_pretrained` yet. The export script in [Score the Models](#score-the-models) generates layouts from it.

## Reproduction Results

The scores are for layouts generated from scratch. FID and mIoU compare them with the test set. Values are the mean and standard deviation over three training seeds, rounded.

- **FID:** the distance between generated and real layouts, measured on the features of a small pretrained network. Lower is better.
- **Alignment:** how far each element's edges and center are from lining up with another element, times 100. Lower is better.
- **Overlap:** how much of each element is covered by other elements. Lower is better. On RICO25, list items, cards, background images and modals are left out.
- **mIoU:** how well the boxes match those of the most similar real layouts with the same element types. Higher is better.

`s5-practical-reproduction` is this repository's [status code](https://github.com/creative-graphic-design/design-generators/blob/main/docs/training-reproduction.md#dataset-coverage) for full-training scores within an accepted threshold. No threshold was recorded before these runs, so here it only means that the comparison is complete. It does not mean that the scores are equal: the FID of this package is worse than the original's, and on PubLayNet the alignment is worse too. The generated table under [Stage Evidence](#stage-evidence) still marks S5 as in progress.

| Dataset   | System   | Status                      | Seed scope        |           FID |       Alignment |         Overlap |          mIoU |
| --------- | -------- | --------------------------- | ----------------- | ------------: | --------------: | --------------: | ------------: |
| RICO25    | original | `s5-practical-reproduction` | training-seed n=3 | 1.851 ± 0.029 |   0.123 ± 0.004 |   0.516 ± 0.006 | 0.608 ± 0.002 |
| RICO25    | package  | `s5-practical-reproduction` | training-seed n=3 | 2.125 ± 0.043 |   0.133 ± 0.013 |   0.514 ± 0.006 | 0.612 ± 0.004 |
| PubLayNet | original | `s5-practical-reproduction` | training-seed n=3 | 7.673 ± 0.045 | 0.0361 ± 0.0004 | 0.0065 ± 0.0002 | 0.409 ± 0.000 |
| PubLayNet | package  | `s5-practical-reproduction` | training-seed n=3 | 8.162 ± 0.094 | 0.0623 ± 0.0009 | 0.0059 ± 0.0002 | 0.421 ± 0.001 |

No statistical test was run, and three seeds are few. For these scores, the ranges of one standard deviation around the two means do not overlap:

- **RICO25:** FID, which is 15% higher (worse) with this package.
- **PubLayNet:** all four. With this package, FID is 6% higher and alignment is 1.7 times as high (both worse). Overlap and mIoU are better.

For the other three RICO25 scores, these ranges overlap.

The comparisons of single training steps, of the first batch and of the first loss found no difference that explains the gaps. They cover only the start of training, and they do not compare the training loop of this package with the original one.

All scores come from the original evaluation script, with 3,728 generated layouts per model for RICO25 and 10,998 for PubLayNet. Both versions use the averaged weights (EMA). Each version generated its layouts with its own code. Generation from given types (`label`) and refinement were not scored.

### Which Checkpoint Was Scored

The recorded package scores come from `last.ckpt`. The training command recorded in [Stage Evidence](#stage-evidence) does not set `monitor=null`, and with the locked Lightning version `last.ckpt` is then the model with the lowest validation loss. The original models come from the last step. The recorded package models may therefore have been trained for fewer steps than the original ones. The repository does not record their step, and it was not tested whether this contributes to the gaps.

### Scores of the Released Weights

The same measurement on the one checkpoint per dataset that the authors released:

| Dataset   |   FID | Alignment | Overlap |  mIoU |
| --------- | ----: | --------: | ------: | ----: |
| RICO25    | 1.838 |     0.103 |   0.499 | 0.626 |
| PubLayNet | 7.457 |     0.033 |   0.005 | 0.411 |

The released weights were saved at step 175,000 for RICO25 and 400,000 for PubLayNet, the number of steps set for the runs above. Their learning rate decreased more slowly: it was set to reach zero at 300,000 and 500,000 steps.

## Scheduler and Recipe Notes

| Setting                | RICO25                         | PubLayNet                      |
| ---------------------- | ------------------------------ | ------------------------------ |
| Training steps         | 175,000                        | 400,000                        |
| Batch size             | 64                             | 64                             |
| Learning rate          | 4e-5, decreasing linearly to 0 | 5e-5, decreasing linearly to 0 |
| Optimizer              | AdamW, no weight decay         | AdamW, no weight decay         |
| Weight averaging (EMA) | 0.9999                         | 0.9999                         |
| Diffusion steps        | 200                            | 200                            |
| Auxiliary loss weight  | 0.001                          | 0.001                          |
| Vocabulary size        | 159                            | 139                            |

Three settings follow the original code. Keep them if you want comparable results:

- `time_sampler: uniform` draws all diffusion steps equally often. The original code has a sampler that prefers steps with a high loss, but it never becomes active in GPU training, because its loss history is written to a temporary copy. Do not turn it on for PubLayNet: in earlier runs here, training degenerated once it became active.
- `preconsume_train_batches: 1` skips the first batch, because the original code reads one batch before training starts. This package skips one batch in every epoch, while the original code skips one only once. Whether this affects the scores was not tested.
- `processed_stream_rng_warmup: true` draws some unused random numbers before the data is shuffled, as the original code does. Without it, the data comes in another order.

## Seed Policy

- **Training:** seeds 102, 103 and 104 for both versions.
- **Generating layouts for the scores:** seed 101 for every model. The original script has this value built in.

## Validation Stages

The comparison with the original code had six stages, named S0 to S5. S1 to S3 use a very small model and generated data.

| Stage | What it checks                                                                       | Result                                            |
| ----- | ------------------------------------------------------------------------------------ | ------------------------------------------------- |
| S0    | Model structure, one forward pass, noise schedule, optimizer settings and vocabulary | 12 tests pass                                     |
| S1    | Intermediate values and the loss of one step                                         | equal within `atol=2e-5, rtol=2e-6`               |
| S2    | Loss, total size of the gradients, learning rate, and weights over three steps       | within the limits described below                 |
| S3    | The same steps, run by the original training loop and one by one with this package   | same test and limits as S2                        |
| S4    | The first training batch from the real data, against the expected order              | equal                                             |
| S5    | Fully trained models                                                                 | see [Reproduction Results](#reproduction-results) |

**Limits of S2 and S3.** The learning rate must be equal, the losses must agree within `rel=2e-5, abs=2e-4`, and the total size (norm) of the gradients within `rel=5e-5, abs=2e-4`. Single gradients and the optimizer state are not compared, although the S2 row under [Stage Evidence](#stage-evidence) names both. The weights and averaged weights must agree within `atol=3e-4, rtol=1e-4`. This says little, because the learning rates of the three steps add up to only 2.25e-4, so even wrong updates could stay within the limit.

**Limits of S4.** The test does not run the data loader of the original code. It rebuilds the expected order with PyTorch and reads the authors' file with the tokenizer of this package.

No test compares the training loop of this package, which `traingen fit` uses, with the original one. A test of this package alone checks that the loop updates the learning rate and the averaged weights after every step and saves the averaged weights.

The loss of the first training step was also compared for the full model on real data. The original code logs only three digits.

| Dataset   | Package loss | Original loss | Package auxiliary loss | Original auxiliary loss |
| --------- | -----------: | ------------: | ---------------------: | ----------------------: |
| RICO25    |       87,105 |        87,100 |                  185.8 |                     186 |
| PubLayNet |       84,603 |        84,600 |                  178.1 |                     178 |

## Stage Evidence

This table lists the recorded command and output file for each stage. It still marks S5 as in progress, and its S5 text is outdated: the results are not "statistically equivalent". For S5, use the results and the commands above.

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

## Rerun the Comparison

All steps in this section need a GPU, except the scoring itself.

### Prepare the Original Code

The original code needs a small change to run with current PyTorch versions. [Generate References](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-diffusion/REPRODUCING.md#generate-references) makes that change in a copy, `.cache/layout-diffusion/vendor_run/improved-diffusion`. Run that step once, then correct the link to the data next to the copy, and install the extras. Leave out the second line if you already have the copy.

```bash
git submodule update --init vendor/ms-layout-generation
bash models/layout-diffusion/reproduce/generate-references.sh <gpu-index>
ln -sfn ../original/data .cache/layout-diffusion/vendor_run/data
uv sync --package layout-diffusion --extra training --extra vendor
```

### Check the Training Steps

The first command records training steps of the original code. The second runs the tests of stages S0 to S4. Both need the files from [Data](#data).

```bash
CUDA_VISIBLE_DEVICES=<gpu-index> \
  uv run --package layout-diffusion --extra training --extra vendor \
  models/layout-diffusion/tests/vendor_parity/layout_diffusion_training_reference.py
CUDA_VISIBLE_DEVICES=<gpu-index> PARITY_REQUIRE=1 \
  uv run --package layout-diffusion --extra training --extra vendor --with pytest pytest \
  models/layout-diffusion/tests/vendor_parity/test_layout_diffusion_training_parity.py \
  -m "vendor_parity and training" -rs
```

### Train the Original Code

This is the training command of the [original README](https://github.com/microsoft/LayoutGeneration/tree/main/LayoutDiffusion), with one process instead of two (RICO25) or four (PubLayNet). Every process uses its own batch of 64, so only one process gives the batch size of this package. The repository does not record how many processes the original runs in the table used.

```bash
root=$PWD
dataset=rico25 # or publaynet
stream=RICO_ltrb_lex # or PublayNet_ltrb_lex
steps=175000 # or 400000
lr=4e-5 # or 5e-5
vocab_size=159 # or 139
seed=102 # then 103 and 104
cd .cache/layout-diffusion/vendor_run/improved-diffusion
CUDA_VISIBLE_DEVICES=<gpu-index> PYTHONPATH="$PWD" \
  uv --project "$root" run --package layout-diffusion --extra vendor \
  --with spacy --with pyyaml --with sacremoses \
  scripts/train.py \
  --checkpoint_path "$root/.cache/layout-diffusion/training-runs/original-$dataset-seed$seed" \
  --model_arch transformer --modality e2e-tgt --experiment random \
  --e2e_train "../data/processed_datasets/$stream" \
  --save_interval 50000 --lr "$lr" --lr_anneal_steps "$steps" \
  --batch_size 64 --seed "$seed" --dropout 0.1 --weight_decay 0.0 \
  --diffusion_steps 200 --noise_schedule gaussian_refine_pow2.5 \
  --use_kl False --learn_sigma False --aux_loss True --alignment_loss False \
  --rescale_timesteps False --predict_xstart True --training_mode discrete1 \
  --seq_length 121 --num_channels 128 --padding_mode pad \
  --vocab_size "$vocab_size" --submit False
cd "$root"
```

The original code uses MPI, so an MPI library such as Open MPI must be installed. The averaged weights are saved as `ema_0.9999_175000.pt` for RICO25 and `ema_0.9999_400000.pt` for PubLayNet.

### Score the Models

First generate layouts from a trained package checkpoint. The script reads the vocabulary from the converted released weights, which use the same one. [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-diffusion/REPRODUCING.md#convert-checkpoints) explains how to create them. The output path for PubLayNet must contain `pub`, because the original script uses the path to recognize the dataset.

```bash
dataset=rico25 # or publaynet
count=3728 # or 10998 for publaynet
seed=102 # the training seed: 102, 103 or 104
TRANSFORMERS_NO_TORCHVISION=1 CUDA_VISIBLE_DEVICES=<gpu-index> \
  uv run --package layout-diffusion --extra training \
  models/layout-diffusion/scripts/export_training_checkpoint_samples.py \
  --checkpoint ".cache/layout-diffusion/training-runs/$dataset-seed$seed/lightning_logs/version_0/checkpoints/last.ckpt" \
  --dataset "$dataset" \
  --config ".cache/layout-diffusion/converted/layout-diffusion-$dataset/tokenizer/layout_config.json" \
  --output ".cache/layout-diffusion/evaluation/package-$dataset-seed$seed/samples.json" \
  --weights ema --num-samples "$count" --batch-size 64 --seed 101
```

For a checkpoint of the original code, generate the same number of layouts with its own script. It always uses seed 101.

```bash
root=$PWD
dataset=rico25 # or publaynet
count=3728 # or 10998 for publaynet
steps=175000 # or 400000
seed=102 # the training seed: 102, 103 or 104
mkdir -p ".cache/layout-diffusion/evaluation/original-$dataset-seed$seed"
cd .cache/layout-diffusion/vendor_run/improved-diffusion
CUDA_VISIBLE_DEVICES=<gpu-index> PYTHONPATH="$PWD" \
  uv --project "$root" run --package layout-diffusion --extra vendor \
  --with spacy --with pyyaml --with sacremoses \
  scripts/text_sample.py \
  --model_path "$root/.cache/layout-diffusion/training-runs/original-$dataset-seed$seed/ema_0.9999_$steps.pt" \
  --out_dir "$root/.cache/layout-diffusion/evaluation/original-$dataset-seed$seed" \
  --batch_size 64 --num_samples "$count" \
  --top_p -1.0 --constrained ungen --multistep False
cd "$root"
```

The layouts are in the file whose name ends in `_elem1.json`.

Score either file with the original evaluation script. It reads its files from the current directory, so make a copy with the downloaded data next to it:

```bash
root=$PWD
evaluation="$root/.cache/layout-diffusion/vendor_run/evaluation"
mkdir -p "$evaluation"
cp -r vendor/ms-layout-generation/LayoutDiffusion/{json2metrics.py,eval_src} "$evaluation"
ln -sfn "$root/.cache/layout-diffusion/original/data" "$evaluation/data"
cd "$evaluation"
PYTHONPATH="$PWD:$PWD/eval_src" \
  uv --project "$root" run --package layout-diffusion --extra vendor \
  json2metrics.py "$root/<samples>.json"
cd "$root"
```

It prints mIoU, overlap, alignment and FID, and writes `processed.pt` next to the layouts.

## Regeneration Metadata

Trained models, scores and test outputs are not in the repository. The recorded results were written to:

```text
.cache/layout-diffusion/s5/full-run-final-20260801-144316/
.cache/layout-diffusion/s5/eval/summary.json
.cache/layout-diffusion/training-parity/
```

The scores of the released weights use the files below from the authors' [Hugging Face repository](https://huggingface.co/Junyi42/layoutdiffusion), which are also on [Google Drive](https://drive.google.com/drive/folders/1J3JBky7A0IVtgXiO2H3EhGLjeWiHNVUs?usp=sharing), and [this version of the original code](https://github.com/microsoft/LayoutGeneration/tree/1498ff300710b4fc204aece537582d37ca447fc7). Compare the output of `sha256sum` with the table:

| File                             | SHA-256                                                            |
| -------------------------------- | ------------------------------------------------------------------ |
| RICO25 `ema_0.9999_175000.pt`    | `c7dfe36ca6d6f796004b22c3fbcf6f6e6339ae515509e21af5fb467f3dcc7ec5` |
| RICO25 `training_args.json`      | `270e190b917d48276af373888eeaba876a4f59a8f8c8e91cc162e92a1f80e8f1` |
| PubLayNet `ema_0.9999_400000.pt` | `2bdf8ebecb84b4690a967d086fe6c6642f13b3321afc0ef54fbb044564a74da9` |
| PubLayNet `training_args.json`   | `73cf5a10462fcb5c77803d0d1fc818476c576ebe55c8cd3f6c70f0dede5cd59b` |

It is not confirmed which license covers the original LayoutDiffusion code and weights. Do not publish a trained checkpoint under an open-source license until the authors confirm it.
