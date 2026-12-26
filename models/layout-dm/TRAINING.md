# LayoutDM Training

This package can train LayoutDM on RICO25 and PubLayNet with the settings of the original code (50 epochs). The main score is FID, the distance between generated and real layouts; lower is better. These are the average scores for layouts generated from scratch:

| Dataset   | Trained with this package | Trained with the original code | Weights released by the authors |
| --------- | ------------------------: | -----------------------------: | ------------------------------: |
| RICO25    |                      7.23 |                           7.11 |                            6.78 |
| PubLayNet |                     11.53 |                          12.06 |                           13.32 |

- **RICO25:** the scores of the two versions overlap over eight training seeds each. The released weights score better than both. When the element types are given, this package is slightly worse than the original code (FID 3.51 against 3.39).
- **PubLayNet:** this package scores better than the original code over three training seeds each, and the two ranges do not overlap. The released weights score worse than both.

Checkpoints trained with this package cannot be used with `LayoutDMPipeline` yet, because the conversion script reads only the weights released by the authors. To generate layouts, use the converted released weights from [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-dm/REPRODUCING.md).

Run all commands from the repository root. Data, checkpoints and results go under `.cache/layout-dm/`, which git ignores.

## Install

```bash
uv sync --package layout-dm --extra training --extra vendor
```

The `vendor` extra is needed even if you only train this package. It installs `torch-geometric`, which reads the authors' prepared data.

To rerun the comparison with the original code, also check that code out:

```bash
git submodule update --init vendor/layout-dm
```

The repository installs PyTorch built for CUDA 13.0. If training stops with `driver too old`, install a PyTorch build that your GPU driver supports, such as `cu126`, in your environment. Do not commit that change.

## Data

Download the authors' archive first. It holds the prepared training data and the bins used to turn positions and sizes into tokens, which every config except `smoke.yaml` reads.

```bash
bash models/layout-dm/reproduce/get-assets.sh
```

| Dataset   | Source                                                                                                   | Config or path                                                 |
| --------- | -------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| RICO25    | `creative-graphic-design/Rico`, configuration `ui-screenshots-and-hierarchies-with-semantic-annotations` | `rico25-max25/processed/{train,val,test}.pt` in the archive    |
| PubLayNet | `creative-graphic-design/PubLayNet`, default configuration                                               | `publaynet-max25/processed/{train,val,test}.pt` in the archive |

`--data.init_args.dataset_source` selects where the data comes from:

- `processed` reads the authors' prepared files. Use it to train on the same data as the original code.
- `hf` (default) downloads the dataset from Hugging Face. The results below do not use it.

## Configs

The configs are in `models/layout-dm/configs/training`.

| Config                                  | Dataset        | Seed mode     | Purpose                                            |
| --------------------------------------- | -------------- | ------------- | -------------------------------------------------- |
| `layoutdm_rico25.yaml`                  | RICO25         | default       | Full training                                      |
| `layoutdm_publaynet.yaml`               | PubLayNet      | default       | Full training                                      |
| `layoutdm_rico25_deterministic.yaml`    | RICO25         | deterministic | Two batches, for debugging with repeatable results |
| `layoutdm_publaynet_deterministic.yaml` | PubLayNet      | deterministic | Two batches, for debugging with repeatable results |
| `smoke.yaml`                            | generated data | deterministic | A short run on the CPU, to test the installation   |

## Training Commands

Train on RICO25. The config sets no seed, so choose one:

```bash
CUDA_VISIBLE_DEVICES=<gpu-index> uv run --package layout-dm --extra training --extra vendor \
  traingen fit \
  --config models/layout-dm/configs/training/layoutdm_rico25.yaml \
  --seed_everything <seed> \
  --data.init_args.dataset_source=processed \
  --data.init_args.processed_data_dir=.cache/layout-dm/original/download/datasets \
  --trainer.accelerator=gpu --trainer.devices=1 \
  --trainer.default_root_dir=.cache/layout-dm/training-runs/rico25
```

Train on PubLayNet:

```bash
CUDA_VISIBLE_DEVICES=<gpu-index> uv run --package layout-dm --extra training --extra vendor \
  traingen fit \
  --config models/layout-dm/configs/training/layoutdm_publaynet.yaml \
  --seed_everything <seed> \
  --data.init_args.dataset_source=processed \
  --data.init_args.processed_data_dir=.cache/layout-dm/original/download/datasets \
  --trainer.accelerator=gpu --trainer.devices=1 \
  --trainer.default_root_dir=.cache/layout-dm/training-runs/publaynet
```

Test the installation on generated data:

```bash
CUDA_VISIBLE_DEVICES="" uv run --package layout-dm --extra training \
  traingen fit \
  --config models/layout-dm/configs/training/smoke.yaml \
  --trainer.default_root_dir=.cache/layout-dm/training-runs/smoke
```

Convert the released RICO25 weights and load them once:

```bash
uv run --package layout-dm --extra convert \
  models/layout-dm/scripts/convert_original_checkpoint.py \
  --dataset rico25 \
  --starter-dir .cache/layout-dm/original/download \
  --output-dir .cache/layout-dm/converted/layoutdm-rico25
uv run --package layout-dm models/layout-dm/scripts/smoke_from_pretrained.py \
  --path .cache/layout-dm/converted/layoutdm-rico25
```

## Reproduction Results

The table compares the FID of 1,000 layouts generated from scratch per trained model. Lower is better. Values are the mean and standard deviation over training seeds, rounded.

`s5-practical-reproduction` is this repository's [status code](https://github.com/creative-graphic-design/design-generators/blob/main/docs/training-reproduction.md#dataset-coverage) for full-training scores within an accepted threshold. No threshold was recorded before these runs, so here it only means that the comparison is complete.

| Dataset   | Status                      | Seed scope        | Original FID |  Package FID | Ranges over seeds              | Released weights FID |
| --------- | --------------------------- | ----------------- | -----------: | -----------: | ------------------------------ | -------------------: |
| RICO25    | `s5-practical-reproduction` | training-seed n=8 |  7.11 ± 0.37 |  7.23 ± 0.26 | overlap                        |          6.78 ± 0.13 |
| PubLayNet | `s5-practical-reproduction` | training-seed n=3 | 12.06 ± 0.17 | 11.53 ± 0.19 | do not overlap; package better |         13.32 ± 0.31 |

The last column is the same measurement on the weights the authors released, over their three training seeds. It is for orientation and is not part of the comparison.

Welch's t-test between the original and the package gives p = 0.48 for RICO25 and p = 0.04 for PubLayNet. All p-values on this page are exploratory: no test was planned before the runs. They cover only these training seeds, and a high p-value does not show that the versions are equal.

Three more metrics look at each layout on its own. Lower is better for all three:

- **Alignment** measures how far elements are from sharing an edge or a center line.
- **Overlap** measures how much the elements cover each other.
- **mIoU** is the average overlap between pairs of elements, relative to their joint area.

On both datasets, the package is slightly worse than the original code on Alignment and slightly better on the other two. Each cell shows the original, the package, and the released weights:

| Dataset   | Alignment              | Overlap             | mIoU                |
| --------- | ---------------------- | ------------------- | ------------------- |
| RICO25    | 0.0019, 0.0022, 0.0024 | 0.844, 0.838, 0.837 | 0.194, 0.193, 0.190 |
| PubLayNet | 0.0020, 0.0021, 0.0022 | 0.130, 0.124, 0.139 | 0.076, 0.073, 0.077 |

For PubLayNet, the ranges of these three metrics overlap between the original and the package. For RICO25, these ranges are not recorded.

### Generating From Given Elements

These scores do not describe `LayoutDMPipeline`. The sampler of the original code generated the layouts, for models trained with either version. This matters for `refinement`: the original sampler moves positions and sizes, while `LayoutDMPipeline` currently returns the given elements as they are and adds more.

These RICO25 results use the same eight training seeds. The names in brackets are those of the original code.

| Mode                        | Original FID | Package FID | Welch p (exploratory) | Released weights FID |
| --------------------------- | -----------: | ----------: | --------------------: | -------------------: |
| `label` (`c`)               |  3.39 ± 0.08 | 3.51 ± 0.11 |                  0.03 |          3.45 ± 0.09 |
| `completion` (`partial`)    |  8.13 ± 0.61 | 8.15 ± 0.38 |                  0.95 |          8.92 ± 0.26 |
| `refinement` (`refinement`) |  4.64 ± 0.10 | 4.70 ± 0.19 |                  0.44 |          4.85 ± 0.13 |

With given types (`label`), this package is slightly worse: the mean difference is 0.12, with a 95% confidence interval of 0.03 to 0.22. The ranges over seeds still overlap. For comparison, two groups of four seeds of the same version differ by more than 0.10 (original) or 0.14 (package) in one of ten splits.

The difference does not come from exporting the checkpoint. Generating 4,218 layouts from a checkpoint before and after export gives identical results.

Two more metrics compare the generated layouts with real ones: Maximum IoU by how well the boxes match, and DocSim by how similar whole layouts are. Higher is better for both. Each cell shows the original, the package, and the released weights:

| Mode         | Maximum IoU         | DocSim              |
| ------------ | ------------------- | ------------------- |
| `label`      | 0.276, 0.274, 0.275 | 0.167, 0.167, 0.167 |
| `completion` | 0.595, 0.603, 0.587 | 0.092, 0.092, 0.087 |
| `refinement` | 0.340, 0.341, 0.341 | 0.197, 0.197, 0.197 |

Maximum IoU for `label` is slightly lower for this package, a borderline difference (exploratory Welch p = 0.055). The other five differences have exploratory p-values from 0.12 to 0.79.

### How the Scores Were Measured

- All scores come from the original sampler and evaluation code, with 100 generation steps, random sampling at temperature 1.0, and the FID network from the authors' archive (FIDNetV3).
- Alignment and overlap are the LayoutGAN++ variants of the original code, and mIoU is its `average_iou-VTN` output.
- Standard deviations are population standard deviations over training seeds.

## Scheduler and Recipe Notes

The configs follow the original settings:

| Setting           | RICO25 and PubLayNet                                                               |
| ----------------- | ---------------------------------------------------------------------------------- |
| Epochs            | 50                                                                                 |
| Batch size        | 64                                                                                 |
| Optimizer         | AdamW, learning rate 5e-4, betas (0.9, 0.98), weight decay 0.1                     |
| Schedule          | `ReduceLROnPlateau` on the validation loss, factor 0.5, patience 2, threshold 0.01 |
| Gradient clipping | 1.0                                                                                |

Keep the weight initialization if you change the network. Linear and embedding weights start from a normal distribution with standard deviation 0.02, as in the original code. With PyTorch's default initialization, RICO25 FID is about 1.9 higher than with the original code (9.03 against 7.11).

## Seed Policy

- **Training:** eight seeds per version on RICO25 and three on PubLayNet.
- **Released weights:** the authors' seeds 0, 1 and 2.
- **Given elements:** the same eight RICO25 models as above.

## Validation Stages

The comparison with the original code had six stages, named S0 to S5. S0 to S2 use one generated batch in the style of PubLayNet.

| Stage | What it checks                                                                      | Result                                            |
| ----- | ----------------------------------------------------------------------------------- | ------------------------------------------------- |
| S0    | Network structure, initial weights, optimizer and scheduler settings, data encoding | equal                                             |
| S1    | One forward pass and the loss                                                       | equal                                             |
| S2    | One optimizer step                                                                  | equal                                             |
| S3    | Several training steps in a row                                                     | not run                                           |
| S4    | Encoding of data rows and reading of prepared files, on small test files            | equal                                             |
| S5    | Fully trained models                                                                | see [Reproduction Results](#reproduction-results) |

## Stage Evidence

This table lists the recorded command and output file for each stage. It still marks S5 as pending, and its S5 result text is also outdated. Use the results above.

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

## Rerun the Comparison

Run the training checks against the original code. They run on the CPU.

```bash
CUDA_VISIBLE_DEVICES="" PARITY_REQUIRE=1 \
  uv run --package layout-dm --extra training --extra vendor --with pytest pytest \
  models/layout-dm/tests/vendor_parity/test_layout_dm_training_parity.py \
  -m "vendor_parity and training" -rs
```

Run the package's own tests, which do not need the original code:

```bash
uv run --package layout-dm --extra training --with pytest --with beartype pytest \
  models/layout-dm/tests -m "not vendor_parity and not integration" -q
```

## Regeneration Metadata

The results above come from these files, which are not in the repository:

```text
.cache/layout-dm/training-runs/
.cache/layout-dm/full-run/
.cache/layout-dm/converted/
.cache/layout-dm/full-run/eval/rico25_conditional_n3/summary_n8_conditional_metrics.csv
.cache/layout-dm/full-run/eval/rico25_conditional_n3/summary_n8_conditional_stats.csv
.cache/layout-dm/full-run/eval/rico25_c_route_identity/
```

The released weights come from [`layoutdm_starter.zip`](https://github.com/CyberAgentAILab/layout-dm/releases/download/v1.0.0/layoutdm_starter.zip). To check your download, run this command:

```bash
echo "357a0b8cd305793164ae4e9da1033ac1b687bfd46a53716673b32c83280c443b  .cache/layout-dm/original/layoutdm_starter.zip" | sha256sum -c
```

The archive holds these weights under `download/pretrained_weights/`:

| File                                 | SHA-256                                                            |
| ------------------------------------ | ------------------------------------------------------------------ |
| `layoutdm_rico/0/best_model.pt`      | `7759bdf9e05cccef7a6a7e4260adc50f8c1ef6e6faa10351b79fb63f6b51c853` |
| `layoutdm_rico/1/best_model.pt`      | `072437756fb4ea687cbfee42ddc07357649b1ab053b2b280470150f74f62c911` |
| `layoutdm_rico/2/best_model.pt`      | `fe48ff6091915bf1d871422dc8483a469598ef085ec3edacd75d270cb1b36b68` |
| `layoutdm_publaynet/0/best_model.pt` | `9f7aee8ca600cc7cc96182affc85f96ebafc2b41a9ae72b05dfacfd64e89791d` |
| `layoutdm_publaynet/1/best_model.pt` | `f1ec096c6d9d7df803b08c5db5db8a7563ac48c32c17d021afcfe645b9dada0e` |
| `layoutdm_publaynet/2/best_model.pt` | `732100c2b1700720db20c1f063103f1c6af8a44d8bdda28daea8405e01ad756b` |
