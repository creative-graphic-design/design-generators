---
icon: lucide/dumbbell
tags:
  - Training
  - Reproducibility
  - Layout-Corrector
---

# Layout-Corrector Training

This package can train the corrector for RICO25 and PubLayNet, but no model has been trained to the end. It is therefore not known whether a fully trained model reaches the quality of the original. Two shorter comparisons with the original code gave identical results on both datasets:

- **Training:** the first 300 training steps match bit for bit.
- **Generation:** with the released weights, both versions generate identical layouts for the test set, so the scores are the same too.

The full comparison was stopped because the original training code is too slow; see [Why Full Training Was Not Compared](#why-full-training-was-not-compared). Nothing was run for Crello. To generate layouts, use the converted released weights from [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-corrector/REPRODUCING.md).

Run all commands from the repository root. Data, checkpoints and results go under `.cache/layout-corrector/`, which git ignores.

## Install

```bash
uv sync --package layout-corrector --extra training --extra vendor
```

The `vendor` extra is needed too: it contains the library that reads the training data.

To rerun the comparison with the original code, check out the original code too. The comparison also needs a special environment; see [Rerun the Comparison](#rerun-the-comparison).

```bash
git submodule update --init vendor/layout-corrector vendor/layout-dm
```

## Data

The corrector learns to judge the output of a trained [LayoutDM](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-dm/README.md) model, whose weights stay fixed. The configs therefore need the LayoutDM weights and data that the LayoutDM authors released. This command downloads both to `.cache/layout-dm/original/download/`:

```bash
bash models/layout-dm/reproduce/get-assets.sh
```

| Dataset   | Source                                                                                                                                                              | Config or path                                                                                                    |
| --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| RICO25    | LayoutDM authors' release; the dataset is also on the Hub as [creative-graphic-design/Rico](https://huggingface.co/datasets/creative-graphic-design/Rico)           | `datasets/rico25-max25/processed/{train,val,test}.pt`; `pretrained_weights/layoutdm_rico/0/best_model.pt`         |
| PubLayNet | LayoutDM authors' release; the dataset is also on the Hub as [creative-graphic-design/PubLayNet](https://huggingface.co/datasets/creative-graphic-design/PubLayNet) | `datasets/publaynet-max25/processed/{train,val,test}.pt`; `pretrained_weights/layoutdm_publaynet/0/best_model.pt` |
| Crello    | [cyberagent/crello](https://huggingface.co/datasets/cyberagent/crello)                                                                                              | no config; not run yet ([issue 426](https://github.com/creative-graphic-design/design-generators/issues/426))     |

## Configs

The configs are in `models/layout-corrector/configs/training`.

| Config                                         | Dataset   | Seed mode     | Purpose                                                       |
| ---------------------------------------------- | --------- | ------------- | ------------------------------------------------------------- |
| `layoutcorrector_rico25.yaml`                  | RICO25    | default       | Full training                                                 |
| `layoutcorrector_publaynet.yaml`               | PubLayNet | default       | Full training                                                 |
| `layoutcorrector_rico25_deterministic.yaml`    | RICO25    | deterministic | Two batches on one GPU with repeatable results, for debugging |
| `layoutcorrector_publaynet_deterministic.yaml` | PubLayNet | deterministic | Two batches on one GPU with repeatable results, for debugging |

## Training Commands

Train a corrector for 50 epochs. The configs set no seed and use all visible GPUs, so set both:

```bash
CUDA_VISIBLE_DEVICES=<gpu-index> uv run --package layout-corrector --extra training --extra vendor \
  traingen fit \
  --config models/layout-corrector/configs/training/layoutcorrector_<rico25|publaynet>.yaml \
  --seed_everything 42975 --trainer.devices=1 \
  --trainer.default_root_dir=.cache/layout-corrector/training-runs/<rico25|publaynet>
```

Check a config without training by adding `--print_config`:

```bash
uv run --package layout-corrector --extra training --extra vendor traingen fit \
  --config models/layout-corrector/configs/training/layoutcorrector_rico25.yaml \
  --print_config
```

A checkpoint trained with this package cannot be loaded with `from_pretrained` yet. The conversion script reads only the format of the original code: a directory with `config.yaml` and `best_model.pt`. For a model trained with the original code, run it like this:

```bash
bash models/layout-corrector/reproduce/get-assets.sh
bash models/layout-corrector/reproduce/convert-checkpoints.sh
uv run --package layout-corrector --extra convert \
  models/layout-corrector/scripts/convert_original_checkpoint.py \
  --dataset rico25 \
  --corrector-job-dir <original-training-directory> \
  --layout-dm-dir .cache/layout-corrector/converted/layoutdm/rico25/0 \
  --output-dir .cache/layout-corrector/converted-trained/rico25
uv run --package layout-corrector models/layout-corrector/scripts/smoke_from_pretrained.py \
  --path .cache/layout-corrector/converted-trained/rico25
```

The first command downloads the released weights. The second converts the LayoutDM model that the pipeline includes. The last one loads the result and generates one layout.

## Reproduction Results

The Status column uses the [status codes of this repository](https://github.com/creative-graphic-design/design-generators/blob/main/docs/training-reproduction.md#dataset-coverage). `blocked` means that the full training comparison could not be done, for the reason in brackets. `not-yet-run` means that there is no result yet. No pass threshold was recorded for the full comparison, and there are no scores of fully trained models to compare.

| Dataset   | Status                                                                                             | Full training | First 300 training steps | Generation with the released weights |
| --------- | -------------------------------------------------------------------------------------------------- | ------------- | ------------------------ | ------------------------------------ |
| RICO25    | blocked (the original training code is too slow for full runs)                                     | not compared  | identical                | identical layouts and scores         |
| PubLayNet | blocked (the original training code is too slow for full runs)                                     | not compared  | identical                | identical layouts and scores         |
| Crello    | not-yet-run ([issue 426](https://github.com/creative-graphic-design/design-generators/issues/426)) | not compared  | not run                  | not run                              |

### Scores of the Released Weights

These scores belong to the models that the authors trained, not to models trained with this package. The original code and this package give the same values. FID measures how far the generated layouts are from real ones; lower is better. Coverage is the share of real layouts that have a similar generated layout; higher is better. Both are rounded to three decimals.

| Dataset   | What is given   | Layouts |    FID | Coverage | Elements | Elements outside the page |
| --------- | --------------- | ------: | -----: | -------: | -------: | ------------------------: |
| RICO25    | nothing         |   1,000 |  5.069 |    0.488 |   10,842 |                       968 |
| RICO25    | types           |   4,218 |  2.518 |    0.805 |   47,129 |                     4,405 |
| RICO25    | types and sizes |   4,218 |  2.022 |    0.856 |   47,129 |                     4,616 |
| PubLayNet | nothing         |   1,000 | 11.461 |    0.167 |    9,017 |                         1 |
| PubLayNet | types           |  11,142 |  5.725 |    0.666 |  119,402 |                         5 |
| PubLayNet | types and sizes |  11,142 |  2.763 |    0.738 |  119,402 |                         3 |

Elements outside the page are counted but not removed before scoring. About 9% to 10% of the RICO25 elements are affected, in both versions.

### Comparison Scope

This is how the scores above were computed:

| Dataset   | System | Evaluator                                                                                      | Test split | Checkpoint-selection rule                   | Sample count                                                   |
| --------- | ------ | ---------------------------------------------------------------------------------------------- | ---------- | ------------------------------------------- | -------------------------------------------------------------- |
| RICO25    | both   | original `corrector_test_eval.py` and `calc_metrics.py`                                        | TEST       | released LayoutDM and corrector with seed 0 | 1,000 with nothing given; 4,218 with types or types and sizes  |
| PubLayNet | both   | original `corrector_test_eval.py` and `calc_metrics.py`                                        | TEST       | released LayoutDM and corrector with seed 0 | 1,000 with nothing given; 11,142 with types or types and sizes |
| Crello    | both   | not run ([issue 426](https://github.com/creative-graphic-design/design-generators/issues/426)) | none       | none; no Crello layouts were scored         | not measured                                                   |

Both scripts are in `vendor/layout-corrector/bin/`. The original code names the three settings `unconditional`, `c` and `cwh`. The runs use 100 steps, correction at steps 10, 20 and 30, batch size 512, and no Gumbel noise. For layouts from scratch, the original script always generates 1,000.

The original code and this package each used their own sampler. `completion` and `refinement` were not compared. For `refinement` the two differ: the original code moves positions and sizes, while this package currently keeps the given elements and adds more.

### Why Full Training Was Not Compared

The plan was to train both versions for 50 epochs with three seeds. The original code assigns every training batch to position clusters with scikit-learn on the CPU, so the GPU is idle most of the time. On RICO25 it reaches 0.51 steps per second, with about 1.6% GPU use. Limiting it to one CPU thread (`OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`) gives 1.83 steps per second. Training alone would take about 308 hours on two GPUs. The runs were stopped before any model was finished. The decision is recorded in [issue 426](https://github.com/creative-graphic-design/design-generators/issues/426#issuecomment-6342278281).

## Scheduler and Recipe Notes

These settings are the same for RICO25 and PubLayNet:

| Setting                | Value                                                                                          |
| ---------------------- | ---------------------------------------------------------------------------------------------- |
| Epochs                 | 50                                                                                             |
| Batch size             | 64                                                                                             |
| Data loader workers    | 16                                                                                             |
| Optimizer              | AdamW, learning rate 5e-4, betas (0.9, 0.98), weight decay 0.1                                 |
| Gradient clipping      | norm 1.0                                                                                       |
| Learning-rate schedule | halved when the validation loss stops improving for more than two epochs (`ReduceLROnPlateau`) |

## Seed Policy

- **Initial weights (S0):** seed 123.
- **Training steps (S1 to S3):** seed 42975. In S1 and S2, the random state is saved before the original runs and restored before the package runs, so both draw the same numbers. In S3, each version draws its own numbers, and none are shared or reset between steps.
- **Order of the data (S4):** seed 314159.
- **Generating layouts for the scores (S4):** seed 0.

## Validation Stages

The comparison with the original code was planned in six stages, named S0 to S5. The first five pass for RICO25 and PubLayNet.

| Stage | What it checks                                                                       | Result                                                                                 |
| ----- | ------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------- |
| S0    | Initial weights, settings and data                                                   | equal                                                                                  |
| S1    | One forward pass and the loss                                                        | equal                                                                                  |
| S2    | The gradients and one optimizer step                                                 | equal                                                                                  |
| S3    | 300 training steps with validation and the learning-rate schedule                    | equal bit for bit                                                                      |
| S4    | The order of the training data, and the layouts and scores with the released weights | equal                                                                                  |
| S5    | Fully trained models                                                                 | stopped; see [Why Full Training Was Not Compared](#why-full-training-was-not-compared) |

## Stage Evidence

This table lists the recorded command and output files for each stage. Its S1 row also mentions gradients, but they are first compared in S2.

<!-- training-stage-evidence:generated:start -->
| Stage | Status      | Command                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | Checkpoint Smoke Command | Full-run Config | Artifact                                                                                                                                                                                                                                                                                                                                                           | Result                                                                                                                                                                                                                                                                   | Checkpoint Path | Checkpoint SHA-256 |
| ----- | ----------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------ | --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------- | ------------------ |
| S0    | complete    | `CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" UV_FROZEN=1 LAYOUT_CORRECTOR_AUDIT_VENV=.cache/layout-corrector/runtime LAYOUT_CORRECTOR_TORCH_WHEEL="$LAYOUT_CORRECTOR_TORCH_WHEEL" LAYOUT_CORRECTOR_TORCHVISION_WHEEL="$LAYOUT_CORRECTOR_TORCHVISION_WHEEL" LAYOUT_DM_CACHE="$LAYOUT_DM_CACHE" LAYOUT_CORRECTOR_EVIDENCE_WORKERS=16 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PARITY_REQUIRE=1 PYTHONPATH="$PWD/lib/traingen-parity/src:$PWD/lib/traingen/src:$PWD/lib/laygen/src:$PWD/models/layout-dm/src:$PWD/models/layout-corrector/src" ./.cache/layout-corrector/runtime/bin/pytest models/layout-corrector/tests/vendor_parity/test_layout_corrector_training_parity.py -m 'vendor_parity and training' -k test_s0_training_static_state_matches_vendor -q`                                                                                                                                                                                                                                                                                                                                                                                                                                                            | not required             | not required    | `.cache/layout-corrector/stage-evidence/s0-static/rico25/summary.json`; `.cache/layout-corrector/stage-evidence/s0-static/publaynet/summary.json`                                                                                                                                                                                                                  | PASS for both datasets; initialized model state, topology, optimizer, scheduler, and static dataset state agree.                                                                                                                                                         | not required    | not required       |
| S1    | complete    | `CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" UV_FROZEN=1 LAYOUT_CORRECTOR_AUDIT_VENV=.cache/layout-corrector/runtime LAYOUT_CORRECTOR_TORCH_WHEEL="$LAYOUT_CORRECTOR_TORCH_WHEEL" LAYOUT_CORRECTOR_TORCHVISION_WHEEL="$LAYOUT_CORRECTOR_TORCHVISION_WHEEL" LAYOUT_DM_CACHE="$LAYOUT_DM_CACHE" LAYOUT_CORRECTOR_EVIDENCE_WORKERS=16 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PARITY_REQUIRE=1 PYTHONPATH="$PWD/lib/traingen-parity/src:$PWD/lib/traingen/src:$PWD/lib/laygen/src:$PWD/models/layout-dm/src:$PWD/models/layout-corrector/src" ./.cache/layout-corrector/runtime/bin/pytest models/layout-corrector/tests/vendor_parity/test_layout_corrector_training_parity.py -m 'vendor_parity and training' -k test_s1_fixed_batch_pre_optimizer_trace_matches_vendor -q`                                                                                                                                                                                                                                                                                                                                                                                                                                                  | not required             | not required    | `.cache/layout-corrector/stage-evidence/s1-fixed-batch/rico25/summary.json`; `.cache/layout-corrector/stage-evidence/s1-fixed-batch/publaynet/summary.json`                                                                                                                                                                                                        | PASS for both datasets; pre-optimizer losses, gradients, and parameter registration match.                                                                                                                                                                               | not required    | not required       |
| S2    | complete    | `CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" UV_FROZEN=1 LAYOUT_CORRECTOR_AUDIT_VENV=.cache/layout-corrector/runtime LAYOUT_CORRECTOR_TORCH_WHEEL="$LAYOUT_CORRECTOR_TORCH_WHEEL" LAYOUT_CORRECTOR_TORCHVISION_WHEEL="$LAYOUT_CORRECTOR_TORCHVISION_WHEEL" LAYOUT_DM_CACHE="$LAYOUT_DM_CACHE" LAYOUT_CORRECTOR_EVIDENCE_WORKERS=16 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PARITY_REQUIRE=1 PYTHONPATH="$PWD/lib/traingen-parity/src:$PWD/lib/traingen/src:$PWD/lib/laygen/src:$PWD/models/layout-dm/src:$PWD/models/layout-corrector/src" ./.cache/layout-corrector/runtime/bin/pytest models/layout-corrector/tests/vendor_parity/test_layout_corrector_training_parity.py -m 'vendor_parity and training' -k test_s2_one_optimizer_step_matches_vendor -q`                                                                                                                                                                                                                                                                                                                                                                                                                                                               | not required             | not required    | `.cache/layout-corrector/stage-evidence/s2-optimizer-step/rico25/summary.json`; `.cache/layout-corrector/stage-evidence/s2-optimizer-step/publaynet/summary.json`                                                                                                                                                                                                  | PASS for both datasets; gradients, clipping, optimizer state, post-step parameters, and scheduler boundary match.                                                                                                                                                        | not required    | not required       |
| S3    | complete    | `CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" CUBLAS_WORKSPACE_CONFIG=:4096:8 UV_FROZEN=1 LAYOUT_CORRECTOR_AUDIT_VENV=.cache/layout-corrector/runtime LAYOUT_CORRECTOR_TORCH_WHEEL="$LAYOUT_CORRECTOR_TORCH_WHEEL" LAYOUT_CORRECTOR_TORCHVISION_WHEEL="$LAYOUT_CORRECTOR_TORCHVISION_WHEEL" LAYOUT_DM_CACHE="$LAYOUT_DM_CACHE" LAYOUT_CORRECTOR_DIAGNOSTIC_TAG=head-74eff797 LAYOUT_CORRECTOR_EVIDENCE_WORKERS=16 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PARITY_REQUIRE=1 PYTHONPATH="$PWD/lib/traingen-parity/src:$PWD/lib/traingen/src:$PWD/lib/laygen/src:$PWD/models/layout-dm/src:$PWD/models/layout-corrector/src" ./.cache/layout-corrector/runtime/bin/pytest models/layout-corrector/tests/vendor_parity/test_layout_corrector_training_parity.py -m 'vendor_parity and training' -k test_s3_natural_lockstep_matches_vendor -q`                                                                                                                                                                                                                                                                                                                                                                                   | not required             | not required    | `.cache/layout-corrector/stage-evidence/s3-lockstep/head-74eff797/rico25/summary.json`; `.cache/layout-corrector/stage-evidence/s3-lockstep/head-74eff797/rico25/trace.jsonl`; `.cache/layout-corrector/stage-evidence/s3-lockstep/head-74eff797/publaynet/summary.json`; `.cache/layout-corrector/stage-evidence/s3-lockstep/head-74eff797/publaynet/trace.jsonl` | PASS for 300 natural production steps on both datasets; losses, gradients, optimizer state, parameters, RNG, importance probabilities, scheduler state, and validation traces match bit for bit. The synchronized diagnostic was omitted after the natural trace passed. | not required    | not required       |
| S4    | complete    | `CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" PYTHONHASHSEED=0 UV_FROZEN=1 LAYOUT_CORRECTOR_AUDIT_VENV=.cache/layout-corrector/runtime LAYOUT_CORRECTOR_TORCH_WHEEL="$LAYOUT_CORRECTOR_TORCH_WHEEL" LAYOUT_CORRECTOR_TORCHVISION_WHEEL="$LAYOUT_CORRECTOR_TORCHVISION_WHEEL" LAYOUT_DM_CACHE="$LAYOUT_DM_CACHE" LAYOUT_CORRECTOR_EVIDENCE_WORKERS=16 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PARITY_REQUIRE=1 LAYOUT_CORRECTOR_EVAL_ASSET_ROOT="$LAYOUT_CORRECTOR_EVAL_ASSET_ROOT" LAYOUT_CORRECTOR_EVAL_PIPELINE_ROOT="$LAYOUT_CORRECTOR_EVAL_PIPELINE_ROOT" LAYOUT_CORRECTOR_S4_REUSE_VENDOR=1 LAYOUT_CORRECTOR_S4_VENDOR_SCRATCH_ROOT="$LAYOUT_CORRECTOR_S4_VENDOR_SCRATCH_ROOT" LAYOUT_CORRECTOR_S4_VENDOR_SWEEP_COMMIT=74eff797f8101eee6bbc5b0493361c2ee353fb87 LAYOUT_CORRECTOR_S4_DEVICE="$LAYOUT_CORRECTOR_S4_DEVICE" PYTHONPATH="$PWD/lib/traingen-parity/src:$PWD/lib/traingen/src:$PWD/lib/laygen/src:$PWD/models/layout-dm/src:$PWD/models/layout-corrector/src" ./.cache/layout-corrector/runtime/bin/pytest models/layout-corrector/tests/vendor_parity/test_layout_corrector_training_parity.py -m vendor_parity -k 'test_s4_loader_stream_matches_vendor or test_s4_test_evaluation_path_matches_vendor' -q` | not required             | not required    | `.cache/layout-corrector/stage-evidence/loader-stream/rico25/summary.json`; `.cache/layout-corrector/stage-evidence/loader-stream/publaynet/summary.json`; `.cache/layout-corrector/stage-evidence/evaluation-path/rico25/summary.json`; `.cache/layout-corrector/stage-evidence/evaluation-path/publaynet/summary.json`                                           | PASS for both datasets. The 16-worker loader streams match; fresh vendor outputs with Hydra overrides match package predictions, FID, and coverage for unconditional, c, and cwh.                                                                                        | not required    | not required       |
| S5    | in-progress | `uv run --package layout-corrector --extra training traingen fit --config models/layout-corrector/configs/training/layoutcorrector_rico25.yaml --trainer.devices=1 --seed_everything 42975; ./vendor/layout-corrector/bin/corrector_train.sh rico25 layout_corrector "$LAYOUT_CORRECTOR_ORIGINAL_ASSET_ROOT/pretrained_weights/rico25/layoutdm" seed=42975`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | not required             | not required    | `.cache/layout-corrector/full-run/{rico25,publaynet}/manifest.json`; evaluation-path-parity: `.cache/layout-corrector/stage-evidence/evaluation-path/{rico25,publaynet}/summary.json`                                                                                                                                                                              | blocked (the original trainer failed the GPU-bound preflight; the owner stopped the full-run comparison before the three-seed comparison).                                                                                                                               | not required    | not required       |
<!-- training-stage-evidence:generated:end -->

## Rerun the Comparison

The recorded comparison ran in one fixed environment with Python 3.11.15, PyTorch 2.8.0 and TorchVision 0.23.0 for CUDA 12.8. This script copies that environment for your checkout and checks its versions. It needs the existing environment and the TorchVision wheel as local paths; it cannot build the environment from scratch.

```bash
LAYOUT_CORRECTOR_SOURCE_RUNTIME=<source-runtime> \
LAYOUT_CORRECTOR_TORCHVISION_WHEEL=<torchvision-wheel> \
  scripts/build_layout_corrector_audit_runtime.sh
```

Then run stages S0 to S3 and the data order check of S4:

```bash
export LAYOUT_CORRECTOR_AUDIT_VENV=.cache/layout-corrector/runtime
export LAYOUT_CORRECTOR_TORCH_WHEEL=<torch-wheel>
export LAYOUT_CORRECTOR_TORCHVISION_WHEEL=<torchvision-wheel>
export LAYOUT_DM_CACHE=.cache/layout-dm/original/download
CUDA_VISIBLE_DEVICES=<gpu-index> CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PARITY_REQUIRE=1 \
  .cache/layout-corrector/runtime/bin/pytest \
  models/layout-corrector/tests/vendor_parity/test_layout_corrector_training_parity.py \
  -m 'vendor_parity and training' \
  -k 'test_s0 or test_s1 or test_s2 or test_s3_natural or test_s4_loader_stream' -rs
```

The comparison of generated layouts needs more local files. Its full command is in the S4 row of the table above.

## Regeneration Metadata

Results are not in the repository. The scores and the checksums of the generated layouts are in `.cache/layout-corrector/stage-evidence/evaluation-path/<dataset>/summary.json`. That file also gives the paths of the generated layouts.

The comparison used [this version of the repository](https://github.com/creative-graphic-design/design-generators/commit/74eff797f8101eee6bbc5b0493361c2ee353fb87), [this version of Layout-Corrector](https://github.com/line/Layout-Corrector/commit/ea60d84461c88b3ca4d491cfcd3adcc0c8d0eba8) and [this version of LayoutDM](https://github.com/CyberAgentAILab/layout-dm/commit/873b5eebe4c61862e5c08a10859accf65a168dfd). For PubLayNet, the version recorded with the outputs of the original code was entered by hand, not read from a checkout.

### Input Files

Use these checksums to check that you have the same data, weights and environment. The checksum of the environment changes with the path of the checkout.

| File                                               | SHA-256                                                            |
| -------------------------------------------------- | ------------------------------------------------------------------ |
| RICO25 train split                                 | `7ae17f4f5ef5061932609e93fb6568c2b0d4bd553d27e72affa550e1686f37b9` |
| RICO25 validation split                            | `6bd5a3d0333cfb4cd97cc3e526eb580ace1959fa7b766bdbe33d9f92b0a926f5` |
| RICO25 test split                                  | `2377d2893db7d0356fd174f943f894ea40e44166f4142827137b2c7d1f217ebc` |
| PubLayNet train split                              | `efb09fd0571be3a4be07afeccdc07bc04f283f0f8b946ef742be3ef17e662d71` |
| PubLayNet validation split                         | `5725c2cae89549497c07d4ca8a96fc24a82bb397f146cc66bf3cb0388a648874` |
| PubLayNet test split                               | `392ca5119d1d8c21878f43fb9214cca705a9600e10dfac744a5624a9a48c8e73` |
| RICO25 released corrector, seed 0                  | `26eca27dcbfb0fdbabc3f45e61d700ff4437e10c3642a5b2ff4f0c1be3bc3a2f` |
| PubLayNet released corrector, seed 0               | `4aa6760952267f419f829669f99207db7673d7540a782859972bb766dea17553` |
| PyTorch 2.8.0+cu128 wheel                          | `039b9dcdd6bdbaa10a8a5cd6be22c4cb3e3589a341e5f904cbb571ca28f55bed` |
| TorchVision 0.23.0+cu128 wheel                     | `93f1b5f56b20cd6869bca40943de4fd3ca9ccc56e1b57f47c671de1cdab39cdb` |
| Package list of the environment                    | `bc89365b87e323f3c6641cd48659b04f3d7711ddb8a2ccab5d6873c2357cdec4` |
| Package list of the environment it was copied from | `3fdc59949e80293c858d8eba525ad4cd46713dd8e4ca31e8c9fab428e46cefdf` |

### Generated Layouts

Each file of generated layouts is byte-identical between the original code and this package. The scores are the same too, shown here with all digits:

| Dataset   | What is given   | SHA-256                                                            | FID                | Coverage            |
| --------- | --------------- | ------------------------------------------------------------------ | ------------------ | ------------------- |
| RICO25    | nothing         | `a8d378cba6c68d8c1a6d871532b6b19b2861f56b69b512da15d4e968e11b7869` | 5.069486887145331  | 0.4879089615931721  |
| RICO25    | types           | `9f09aadef7a62db350cedb49096f8d63c921e8925976259cb655f78eff930f31` | 2.518342496124035  | 0.8048838311996207  |
| RICO25    | types and sizes | `7013eaca68d423374e5cd80fe7244da1505dc65e8a7c6cf8b82d668cd0117bae` | 2.0221323503336066 | 0.8560929350403035  |
| PubLayNet | nothing         | `c9bc23e53f1a68dcb47104bdd9e225629e697784f7ccc4d59a8552b00658ed92` | 11.460619920552091 | 0.16657691617303896 |
| PubLayNet | types           | `ec68dd123976d0a7cad4fc53897d53f5a70827dc7bb9c50882c12907a1c7adb9` | 5.725142420400573  | 0.665948662717645   |
| PubLayNet | types and sizes | `6813a9773599f8bb81b16bbe387d8ac780f9786e9e3bbf3a13ad75bc74d30ccb` | 2.762920882279616  | 0.7379285586070723  |

### Stage Output Files

All paths start with `.cache/layout-corrector/stage-evidence/`.

| Dataset   | Stage                 | File                                               | SHA-256                                                            |
| --------- | --------------------- | -------------------------------------------------- | ------------------------------------------------------------------ |
| RICO25    | S0                    | `s0-static/rico25/summary.json`                    | `ff59f00d4ed6f6b965a9b2691a1cd419300db94b89143a99dcc4de4504c77891` |
| PubLayNet | S0                    | `s0-static/publaynet/summary.json`                 | `60aa799ede00975b0556eb8b0582dede62e4a404c6b7e5a38d6b693349a95fff` |
| RICO25    | S1                    | `s1-fixed-batch/rico25/summary.json`               | `53125eac1cd6fbe6bdbdc856b183dd4f2bf205d830aed1a8688349b741817d95` |
| PubLayNet | S1                    | `s1-fixed-batch/publaynet/summary.json`            | `2c7535c90d99867ea3df652f246954d4f4629bd1af88f816407d33bc683a9f34` |
| RICO25    | S2                    | `s2-optimizer-step/rico25/summary.json`            | `bcc1de52245735c3dc40c25890d237f0d8c474f4bfbce65840854e18a5826ab7` |
| PubLayNet | S2                    | `s2-optimizer-step/publaynet/summary.json`         | `b6c69fb6c4ea732647a1e0a814d888ee2bc6186b31a85584b8cd3a1022787c1a` |
| RICO25    | S3                    | `s3-lockstep/head-74eff797/rico25/summary.json`    | `711182c35a84b5fc217e4284e6961f1105a87bdac3f53ca599b3336a726c4738` |
| RICO25    | S3                    | `s3-lockstep/head-74eff797/rico25/trace.jsonl`     | `daaaa59c9ce4ee5b28e69338da5fc77702160b041f8430c26f273d1e5559fdc4` |
| PubLayNet | S3                    | `s3-lockstep/head-74eff797/publaynet/summary.json` | `4ea61bc48526735cd637dd2ddfe0e9350c5b19fc437afdda59ac63dee99f2a8a` |
| PubLayNet | S3                    | `s3-lockstep/head-74eff797/publaynet/trace.jsonl`  | `a3229f02459ef39e27c22f60ff0834f52ada2bac553164709eee438ec2da1c84` |
| RICO25    | S4, data order        | `loader-stream/rico25/summary.json`                | `650e32552925af74ad395c951fa21372bbb7fef612e0e5585a2b86cb5d216761` |
| PubLayNet | S4, data order        | `loader-stream/publaynet/summary.json`             | `d31cc1fd9cbefc09cbd6cb98294fb7de5232936b901bca77595eccd564e0f288` |
| RICO25    | S4, generated layouts | `evaluation-path/rico25/summary.json`              | `67a777fb290273372beeacb633852774e2e5fdb66683ff454d38a17f77de181f` |
| PubLayNet | S4, generated layouts | `evaluation-path/publaynet/summary.json`           | `f3398befdc050f3339413086340f195d3f73199f5850861cf326d118ca9362df` |
