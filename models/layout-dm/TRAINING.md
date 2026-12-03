# LayoutDM Training

This guide covers package-local LightningCLI training configs, trained-checkpoint conversion, and the staged S0-S5 reproduction protocol for LayoutDM. It follows the repository [training reproduction protocol](https://github.com/creative-graphic-design/design-generators/blob/main/docs/training-reproduction.md).

Run commands from the repository root. Training data, logs, generated checkpoints, converted local pipelines, and evaluation artifacts stay under `.cache/layout-dm`.

## Install

```bash
uv sync --package layout-dm --extra training
```

Install the `vendor` extra only when rerunning staged parity against `vendor/layout-dm`.

```bash
uv sync --package layout-dm --extra training --extra vendor
```

### GPU Environment

So far, the only verified GPU setup used driver
`575.57.08`, which is compatible with CUDA 12.9-era wheels. The repository
default torch build is `cu130` (CUDA 13.0), and GPU initialization on that
verified setup fails with `driver too old (found 12090)`. Keep the
repository torch pins and lockfile at their defaults, but before launching GPU
training in this environment, install a driver-compatible CUDA 12 torch wheel
such as `cu126` into the execution environment. This is a local runtime change
only; do not commit lockfile or `pyproject.toml` changes for the temporary torch
replacement.

## Data

The training datamodule supports two data sources:

- `hf`: approved Hugging Face datasets for development and smoke checks.
- `processed`: preprocessed LayoutDM `.pt` splits under `<data-dir>/<dataset>-max<S>/processed/{train,val,test}.pt`. Use this source for S5 so package-local training and original-code training consume the same sample stream.

| Dataset   | Source                              | Config                                                     |
| --------- | ----------------------------------- | ---------------------------------------------------------- |
| RICO25    | `creative-graphic-design/Rico`      | `ui-screenshots-and-hierarchies-with-semantic-annotations` |
| PubLayNet | `creative-graphic-design/PubLayNet` | default                                                    |

The `smoke.yaml` config uses a synthetic local dataset and does not download RICO25 or PubLayNet.

## Configs

Training configs live under `models/layout-dm/configs/training`.

| Config                                  | Dataset             | Seed mode       | Purpose                                          |
| --------------------------------------- | ------------------- | --------------- | ------------------------------------------------ |
| `layoutdm_rico25.yaml`                  | RICO25              | `default`       | Regular LightningCLI training.                   |
| `layoutdm_publaynet.yaml`               | PubLayNet           | `default`       | Regular LightningCLI training.                   |
| `layoutdm_rico25_deterministic.yaml`    | RICO25              | `deterministic` | Deterministic short run for parity/debug checks. |
| `layoutdm_publaynet_deterministic.yaml` | PubLayNet           | `deterministic` | Deterministic short run for parity/debug checks. |
| `smoke.yaml`                            | PubLayNet synthetic | `deterministic` | CPU smoke config for CLI wiring.                 |

## Scheduler and Recipe Notes

LayoutDM uses the original training recipe with the package-local denoiser initialization matched to the original `normal_(0, 0.02)` linear and embedding scheme. Scheduler cadence and optimizer-step behavior are covered by the S2/S3 checks when those checks are run.

## Seed Policy

RICO25 S5 evidence is reported at `training-seed n=8`. PubLayNet S5 evidence is limited to `training-seed n=3`; an n=8 expansion was attempted and stopped after the n=3 early verdict. Conditional RICO25 metrics reuse the same n=8 trained seed set without additional retraining.

## Validation Stages

| Stage | Scope                                      | Purpose                                                                                                                            |
| ----- | ------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------- |
| S0    | Static config and initialized state parity | Confirms package-local topology, parameter state, optimizer groups, scheduler defaults, and dataset encoding.                      |
| S1    | Fixed-batch pre-optimizer trace parity     | Confirms timestep sampling, `q_sample`, denoiser output, posterior KL, auxiliary loss, and total loss before optimizer mutation.   |
| S2    | One optimizer-step parity                  | Confirms gradients, clipped gradients, optimizer state, post-step params, and learning rate.                                       |
| S3    | Short deterministic multi-batch run        | Confirms loader, scheduler, clipping, and checkpoint wiring.                                                                       |
| S4    | Deterministic loader stream                | Confirms sample order, transforms, masks, padding, dataset-local class ids, and validation stream.                                 |
| S5    | Full-run statistical comparison            | Compares full RICO25 and PubLayNet learning behavior against the original-code checkpoints under the original evaluation protocol. |

## Stage Evidence

<!-- training-stage-evidence:generated:start -->
| Stage | Status   | Command                                                                                                                                                                                                                                                                                                                             | Checkpoint Smoke Command | Full-run Config | Artifact                                                                 | Result                                                                                                                                                                     | Checkpoint Path | Checkpoint SHA-256 |
| ----- | -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------ | --------------- | ------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------- | ------------------ |
| S0    | complete | `CUDA_VISIBLE_DEVICES="" PARITY_REQUIRE=1 uv run --package layout-dm --extra training --extra vendor --with pytest pytest models/layout-dm/tests/vendor_parity/test_layout_dm_training_parity.py -m "vendor_parity and training" -rs`                                                                                               | not required             | not required    | `models/layout-dm/tests/vendor_parity/test_layout_dm_training_parity.py` | Static config, topology, parameter state, optimizer groups, scheduler defaults, and dataset encoding have exact numeric parity on a fixed PubLayNet-style synthetic batch. | not required    | not required       |
| S1    | complete | `CUDA_VISIBLE_DEVICES="" PARITY_REQUIRE=1 uv run --package layout-dm --extra training --extra vendor --with pytest pytest models/layout-dm/tests/vendor_parity/test_layout_dm_training_parity.py -m "vendor_parity and training" -rs`                                                                                               | not required             | not required    | `models/layout-dm/tests/vendor_parity/test_layout_dm_training_parity.py` | Fixed-batch pre-optimizer trace parity covers timestep sampling, q_sample, denoiser output, posterior KL, auxiliary loss, and total loss.                                  | not required    | not required       |
| S2    | complete | `CUDA_VISIBLE_DEVICES="" PARITY_REQUIRE=1 uv run --package layout-dm --extra training --extra vendor --with pytest pytest models/layout-dm/tests/vendor_parity/test_layout_dm_training_parity.py -m "vendor_parity and training" -rs`                                                                                               | not required             | not required    | `models/layout-dm/tests/vendor_parity/test_layout_dm_training_parity.py` | One optimizer-step parity covers gradients, clipped gradients, optimizer state, post-step params, and learning rate.                                                       | not required    | not required       |
| S3    | pending  | not recorded                                                                                                                                                                                                                                                                                                                        | not required             | not required    | pending                                                                  | not recorded                                                                                                                                                               | not required    | not required       |
| S4    | complete | `CUDA_VISIBLE_DEVICES="" PARITY_REQUIRE=1 uv run --package layout-dm --extra training --extra vendor --with pytest pytest models/layout-dm/tests/vendor_parity/test_layout_dm_training_parity.py -m "vendor_parity and training" -rs`                                                                                               | not required             | not required    | `.cache/layout-dm/original-data`                                         | Tokenizer/loader row encoding parity and preprocessed stream reader parity are recorded for local fixtures.                                                                | not required    | not required       |
| S5    | pending  | `CUDA_VISIBLE_DEVICES=<gpu-index> uv run --package layout-dm --extra training traingen fit --config models/layout-dm/configs/training/layoutdm_<rico25\|publaynet>.yaml --data.init_args.dataset_source=processed --data.init_args.processed_data_dir=.cache/layout-dm/original-data --trainer.accelerator=gpu --trainer.devices=1` | not required             | not required    | `.cache/layout-dm/full-run/`                                             | RICO25 is statistically reproduced at training-seed n=8; PubLayNet is accepted at training-seed n=3 with no over-FID regression.                                           | not required    | not required       |
<!-- training-stage-evidence:generated:end -->

## Reproduction Results

LayoutDM package-local training currently has exact S0-S2 numeric parity on a fixed PubLayNet-style synthetic batch, plus S4 tokenizer/loader row encoding parity and preprocessed stream reader parity for local fixtures. RICO25 S5 training-seed n=8 and PubLayNet S5 training-seed n=3 have been evaluated under the original FIDNetV3 protocol. Matching the original `normal_(0, 0.02)` initialization for linear and embedding weights gives a RICO25 FID mean gap of +0.1252 at n=8; the FID ranges overlap, and Welch's t-test does not reject equality (`t=0.7331`, `p=0.4768`). With PyTorch-default initialization, the corresponding n=8 run had a larger gap (`ours=9.0264`, `vendor=7.1055`, `delta=+1.9209`, `p=0.0005`, no range overlap). The initialization match therefore resolves the established RICO25 over-FID failure.

PubLayNet's reported evidence is limited to training-seed n=3; an n=8 expansion was attempted and stopped after the n=3 early verdict. PubLayNet ours-initfix has lower FID than the original-code run (`delta=-0.5308`, Welch `t=-2.9589`, `p=0.0426`, no FID range overlap), so this result should not be described as statistically identical. The difference is in the favorable direction, and Alignment, Overlap, and mIoU do not show a significant gap (`p>0.18` with overlapping ranges). The overall S5 verdict is complete: RICO25 is statistically reproduced at n=8, and PubLayNet is accepted at n=3 with no over-FID regression or failure in which the package performs worse than the original implementation.

RICO25 conditional generation was evaluated without retraining on the same n=8 seed set using the original `trainer.test` and `eval.py` paths. The conditional names used by the original implementation are `cond=c` for category-conditioned generation, `cond=partial` for completion, and `cond=refinement` for noisy-layout refinement. Completion and refinement reproduce statistically on FID and task metrics. Category-conditioned generation has a small but Welch-significant FID gap against ours-initfix (`delta=+0.1217`, `p=0.0346`, bootstrap 95% CI `[+0.0304, +0.2190]`) even though the FID ranges overlap; therefore the category-conditioned result is close but not strict FID equality. A same-weight route-identity check reloaded the original implementation's seed-42975 checkpoint through the package denoiser, re-exported it to the original implementation checkpoint format, and then ran the same original-implementation `trainer.test cond=c` settings (`temperature=1.0`, `num_timesteps=100`, `sampling=random`, and original-implementation mask construction). The direct and re-export paths produced identical 4,218-layout outputs by SHA256, so the residual is not a conditioning-route, setting, or export bug. The best supported interpretation is that `cond=c` is sensitive to small trained-weight endpoint differences: the +0.1217 FID gap is near the same-method run-to-run floor estimated from the existing c-mode seeds, while completion, refinement, and unconditional generation remain equivalent.

| Dataset   | Status                      | Scope       | Original-implementation FID |         Ours FID |   Δ FID | Welch p | Alignment original implementation → ours | Overlap original implementation → ours | mIoU original implementation → ours | Verdict                                     |
| --------- | --------------------------- | ----------- | --------------------------: | ---------------: | ------: | ------: | ---------------------------------------: | -------------------------------------: | ----------------------------------: | ------------------------------------------- |
| RICO25    | `s5-practical-reproduction` | n=8 initfix |             7.1055 ± 0.3673 |  7.2307 ± 0.2632 | +0.1252 |  0.4768 |                          0.0019 → 0.0022 |                        0.8438 → 0.8379 |                     0.1941 → 0.1931 | statistically equivalent                    |
| PubLayNet | `s5-practical-reproduction` | n=3 initfix |            12.0617 ± 0.1665 | 11.5308 ± 0.1915 | -0.5308 |  0.0426 |                          0.0020 → 0.0021 |                        0.1295 → 0.1240 |                     0.0759 → 0.0727 | ours lower-FID side; no over-FID regression |

RICO25 and PubLayNet metrics use the original implementation's `cond=unconditional`, `num_uncond_samples=1000`, `num_timesteps=100` evaluation path with FIDNetV3. Alignment and Overlap are the original implementation's `LayoutGAN++` variants; mIoU is reported from the original implementation's `average_iou-VTN` output. Standard deviations use population standard deviation over the reported training seeds.

| Mode         | Original-implementation FID |        Ours FID |   Δ FID | Welch p | maximum_iou original implementation → ours | DocSim original implementation → ours | Verdict                                                |
| ------------ | --------------------------: | --------------: | ------: | ------: | -----------------------------------------: | ------------------------------------: | ------------------------------------------------------ |
| `c`          |             3.3863 ± 0.0825 | 3.5080 ± 0.1088 | +0.1217 |  0.0346 |                            0.2763 → 0.2739 |                       0.1673 → 0.1670 | close, but not strict FID equality; route is identical |
| `partial`    |             8.1341 ± 0.6067 | 8.1523 ± 0.3817 | +0.0182 |  0.9477 |                            0.5945 → 0.6029 |                       0.0918 → 0.0921 | equivalent                                             |
| `refinement` |             4.6356 ± 0.1029 | 4.7018 ± 0.1922 | +0.0662 |  0.4392 |                            0.3404 → 0.3409 |                       0.1971 → 0.1973 | equivalent                                             |

Overall S5 verdict: matching the original `normal_(0, 0.02)` denoiser initialization resolves the RICO25 high-FID failure. RICO25 unconditional generation is statistically equivalent at n=8. PubLayNet is accepted at n=3 because the FID difference is in the lower-FID direction for ours, with no over-FID regression. Conditional RICO25 completion and refinement are equivalent; category-conditioned `cond=c` remains close but not strictly FID-equal, and route identity shows this is a trained-weight endpoint residual rather than a conditioning-path or export bug.

RICO25 conditional metrics use `num_timesteps=100`, `sampling=random`, and the original FIDNetV3 evaluation path. For `cond=c`, FID is `t=2.3580`, `p=0.0346`, with overlapping per-seed ranges; `maximum_iou` is borderline lower for ours (`p=0.0550`) and `DocSim` is not significantly different (`p=0.1760`). Same-method c-FID spread from the existing eight seeds is of comparable scale: exact 4-vs-4 within-method splits have mean absolute gaps of `0.0652` for ours and `0.0519` for the original implementation, with p90 `0.1376` and `0.1018`; same-method bootstrap absolute-gap p95 is `0.1062` for ours and `0.0812` for the original implementation, and ours p97.5 is `0.1210`. For `cond=partial`, FID is `p=0.9477`, `maximum_iou` is `p=0.1282`, and `DocSim` is `p=0.7897`. For `cond=refinement`, FID is `p=0.4392`, `maximum_iou` is `p=0.5377`, and `DocSim` is `p=0.1189`.

### Authors' Released-Checkpoint Reference

The authors' released-checkpoint reference uses the [LayoutDM v1.0.0 release archive](https://github.com/CyberAgentAILab/layout-dm/releases/download/v1.0.0/layoutdm_starter.zip): `pretrained_weights/layoutdm_rico/{0,1,2}/best_model.pt` and `pretrained_weights/layoutdm_publaynet/{0,1,2}/best_model.pt`, extracted from `layoutdm_starter.zip` under the pinned [CyberAgentAILab/layout-dm vendor commit](https://github.com/CyberAgentAILab/layout-dm/tree/873b5eebe4c61862e5c08a10859accf65a168dfd). The archive and checkpoint SHA-256 values are listed below. Evaluation protocol: RICO25 and PubLayNet metrics use the original implementation's `cond=unconditional`, `num_uncond_samples=1000`, `num_timesteps=100` evaluation path with FIDNetV3; Alignment and Overlap are the original implementation's `LayoutGAN++` variants; mIoU is reported from the original implementation's `average_iou-VTN` output. RICO25 conditional reference uses `cond=c`, `cond=partial`, and `cond=refinement` with `num_timesteps=100`, `sampling=random`, `temperature=1.0`, and original-implementation mask construction. Model-specific caveat: mean ± population SD over the released seeds 0/1/2 (n=3).

| File                              | SHA-256                                                            |
| --------------------------------- | ------------------------------------------------------------------ |
| RICO25 `best_model.pt`, seed 0    | `7759bdf9e05cccef7a6a7e4260adc50f8c1ef6e6faa10351b79fb63f6b51c853` |
| RICO25 `best_model.pt`, seed 1    | `072437756fb4ea687cbfee42ddc07357649b1ab053b2b280470150f74f62c911` |
| RICO25 `best_model.pt`, seed 2    | `fe48ff6091915bf1d871422dc8483a469598ef085ec3edacd75d270cb1b36b68` |
| PubLayNet `best_model.pt`, seed 0 | `9f7aee8ca600cc7cc96182affc85f96ebafc2b41a9ae72b05dfacfd64e89791d` |
| PubLayNet `best_model.pt`, seed 1 | `f1ec096c6d9d7df803b08c5db5db8a7563ac48c32c17d021afcfe645b9dada0e` |
| PubLayNet `best_model.pt`, seed 2 | `732100c2b1700720db20c1f063103f1c6af8a44d8bdda28daea8405e01ad756b` |
| `layoutdm_starter.zip`            | `357a0b8cd305793164ae4e9da1033ac1b687bfd46a53716673b32c83280c443b` |

Verify downloaded files with `sha256sum -c` using these table values.

These values are reference only and are excluded from the package/original statistical test.

| Dataset   |              FID |       Alignment |         Overlap |            mIoU |
| --------- | ---------------: | --------------: | --------------: | --------------: |
| RICO25    |  6.7755 ± 0.1298 | 0.0024 ± 0.0011 | 0.8372 ± 0.0161 | 0.1896 ± 0.0011 |
| PubLayNet | 13.3220 ± 0.3105 | 0.0022 ± 0.0000 | 0.1386 ± 0.0026 | 0.0768 ± 0.0016 |

Reference interpretation: PubLayNet's released-checkpoint FID is 13.3220 versus 12.0617 for the section's original-implementation S5 result, so the released reference is higher; the released seeds 0/1/2 (n=3) are compared with our S5 seeds (n=3).

| RICO25 mode  |             FID |     maximum_iou |          DocSim |
| ------------ | --------------: | --------------: | --------------: |
| `c`          | 3.4540 ± 0.0931 | 0.2752 ± 0.0006 | 0.1674 ± 0.0005 |
| `partial`    | 8.9231 ± 0.2557 | 0.5872 ± 0.0165 | 0.0868 ± 0.0028 |
| `refinement` | 4.8509 ± 0.1255 | 0.3414 ± 0.0007 | 0.1971 ± 0.0000 |

## Regeneration Metadata

Evidence locations:

```text
.cache/layout-dm/training-runs/
.cache/layout-dm/full-run/
.cache/layout-dm/converted/
.cache/layout-dm/full-run/eval/rico25_conditional_n3/summary_n8_conditional_metrics.csv
.cache/layout-dm/full-run/eval/rico25_conditional_n3/summary_n8_conditional_stats.csv
.cache/layout-dm/full-run/eval/rico25_c_route_identity/
```

## Training Commands

### Reproducing These Results

Run the local CI training checks.

```bash
uv run --package layout-dm --extra training --with pytest pytest \
  models/layout-dm/tests -m "not vendor_parity and not integration" -q
CUDA_VISIBLE_DEVICES="" uv run --package layout-dm --extra training \
  traingen fit \
  --config models/layout-dm/configs/training/smoke.yaml
```

Run the staged agreement checks against the original implementation after the submodule and local assets are available.

```bash
git submodule update --init vendor/layout-dm
CUDA_VISIBLE_DEVICES="" PARITY_REQUIRE=1 \
  uv run --package layout-dm --extra training --extra vendor --with pytest pytest \
  models/layout-dm/tests/vendor_parity/test_layout_dm_training_parity.py \
  -m "vendor_parity and training" -rs
```

Start a regular RICO25 package-local training run.

```bash
CUDA_VISIBLE_DEVICES=<gpu-index> uv run --package layout-dm --extra training \
  traingen fit \
  --config models/layout-dm/configs/training/layoutdm_rico25.yaml \
  --data.init_args.dataset_source=processed \
  --data.init_args.processed_data_dir=.cache/layout-dm/original-data \
  --trainer.accelerator=gpu --trainer.devices=1 \
  --trainer.default_root_dir=.cache/layout-dm/training-runs/rico25
```

Start a regular PubLayNet package-local training run.

```bash
CUDA_VISIBLE_DEVICES=<gpu-index> uv run --package layout-dm --extra training \
  traingen fit \
  --config models/layout-dm/configs/training/layoutdm_publaynet.yaml \
  --data.init_args.dataset_source=processed \
  --data.init_args.processed_data_dir=.cache/layout-dm/original-data \
  --trainer.accelerator=gpu --trainer.devices=1 \
  --trainer.default_root_dir=.cache/layout-dm/training-runs/publaynet
```

Convert a trained package checkpoint to a local Diffusers pipeline directory.

```bash
uv run --package layout-dm --extra convert \
  models/layout-dm/scripts/convert_original_checkpoint.py \
  --dataset rico25 \
  --starter-dir .cache/layout-dm/starter/layoutdm_starter \
  --output-dir .cache/layout-dm/converted/layoutdm-rico25
```

Smoke-test local loading.

```bash
uv run --package layout-dm models/layout-dm/scripts/smoke_from_pretrained.py \
  --model-dir .cache/layout-dm/converted/layoutdm-rico25
```
