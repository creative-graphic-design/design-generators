---
icon: lucide/dumbbell
tags:
  - Training
  - Reproducibility
  - LayoutFormerPP
---

# LayoutFormer++ Training

We trained LayoutFormer++ with the original code and with this package on RICO25 and PubLayNet, for all six tasks. On every test metric, the score ranges of the two systems overlap.

- **What the result means:** training with this package gives scores in the same range as the original code. The runs are not identical. The original code does not seed its initial weights, so runs with the same seed number start from different weights.
- **How many runs:** each system was trained with three seeds per dataset and task. PubLayNet `label` and `label_size` have four.
- **Why two tasks have a fourth seed:** with three seeds, one metric did not overlap for each of these tasks. A rule fixed before the extra run allowed one more seed for each system, and with it all ranges overlap. See [PubLayNet scores](#publaynet-scores).
- **Training losses:** the [loss comparison](#loss-comparison) between the two training programs was run and passed for PubLayNet `label` only. We have no record of it for the other tasks or for RICO25.

The six tasks are `unconditional`, `label`, `label_size`, `relation`, `refinement` and `completion`. The [README](https://github.com/creative-graphic-design/design-generators/blob/main/models/layoutformerpp/README.md#uses) describes the inputs of each.

To train a model, read [Install](#install), [Data](#data) and [Training Commands](#training-commands). The other sections describe the comparison.

## Install

Run all commands from the repository root. To train with this package:

```bash
uv sync --package layoutformerpp --extra training
```

To also run the original code for comparison:

```bash
uv sync --package layoutformerpp --extra training --extra vendor
git submodule update --init vendor/ms-layout-generation
```

The comparison scripts need a separate environment with the exact versions used in the recorded runs: Python 3.11.15 and Torch 2.12.0 with CUDA 12.6. Install [audit_runtime_requirements.txt](https://github.com/creative-graphic-design/design-generators/blob/main/models/layoutformerpp/scripts/audit_runtime_requirements.txt) into it. Take the Torch packages from the PyTorch `cu126` index and the rest from PyPI. The scripts stop if the installed versions differ from [audit_runtime.freeze](https://github.com/creative-graphic-design/design-generators/blob/main/models/layoutformerpp/scripts/audit_runtime.freeze).

## Data

Both systems trained on the processed files that the LayoutFormer++ authors publish in [`jzy124/LayoutFormer`](https://huggingface.co/jzy124/LayoutFormer/tree/main/datasets). Download them with:

```bash
uv run --package layoutformerpp --extra download hf download jzy124/LayoutFormer --include "datasets/*" --local-dir .cache/layoutformerpp/original
```

Then use the absolute path of `.cache/layoutformerpp/original/datasets` wherever a command says `<your data root>`. A relative path fails in the PubLayNet comparison, because the original code runs in another directory. The PubLayNet launcher checks the hashes of these files before it starts.

| Dataset   | Files under the data root           | Training layouts | Test layouts |
| --------- | ----------------------------------- | ---------------: | -----------: |
| RICO25    | `rico/pre_processed_20_25/*.pt`     |           31,694 |        3,729 |
| PubLayNet | `publaynet/pre_processed_20_5/*.pt` |          311,397 |       10,998 |

The files come from RICO and PubLayNet. Hugging Face copies of the source datasets are at [`creative-graphic-design/Rico`](https://huggingface.co/datasets/creative-graphic-design/Rico) and [`creative-graphic-design/PubLayNet`](https://huggingface.co/datasets/creative-graphic-design/PubLayNet), but the package trainer reads only the processed files.

## Configs

There is one config per dataset and task in [`models/layoutformerpp/configs/training`](https://github.com/creative-graphic-design/design-generators/tree/main/models/layoutformerpp/configs/training), named `rico25_<task>.yaml` or `publaynet_<task>.yaml`.

| Setting                    | RICO25                  | PubLayNet                                                                                                                    |
| -------------------------- | ----------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| Epochs                     | 100; 150 for `relation` | 200                                                                                                                          |
| Batch size                 | 32                      | 64                                                                                                                           |
| Validation                 | every 20 epochs         | every 50 epochs                                                                                                              |
| Learning-rate warmup steps | 1,000                   | 1,000 for `label` and `unconditional`; 2,000 for `refinement`; 3,000 for `relation` and `completion`; 4,000 for `label_size` |

All configs use Adam with learning rate 1e-4, 8 layers, 8 attention heads, model width 512, dropout 0.1 and 32-bit precision. As in the original scripts, the PubLayNet `relation` model trains on all six tasks together.

## Scheduler and Recipe Notes

- **Reference:** the original code's plain PyTorch trainer, not its multi-GPU DeepSpeed trainer.
- **Learning rate:** it changes at every optimizer step. The comparison covers the warmup and the steps after it, against the scheduler from `deepspeed==0.5.10`.
- **Seeding:** both programs set the seed just before the first shuffled training loader is created. The RICO25 package runs used an earlier version that set it before building the model and dataset. Their training batches therefore came in a different order from the original's.
- **Not used in these recipes:** importance or timestep sampling, weight averaging (EMA), mixed precision, gradient clipping and data-loader worker processes.

## Seed Policy

| Dataset   | Training seeds                             | Evaluation seed                                                                                      |
| --------- | ------------------------------------------ | ---------------------------------------------------------------------------------------------------- |
| RICO25    | 0–2 for every task                         | 500 for every task                                                                                   |
| PubLayNet | 0–3 for `label` and `label_size`; else 0–2 | 500 for `label`, `label_size` and `relation`; 100 for `unconditional`, `completion` and `refinement` |

The PubLayNet evaluation seeds are the ones set in the original scripts. The RICO25 runs differ from the original scripts here: those set 100 for `unconditional`, `completion` and `refinement`. Both systems always used the same evaluation seed.

A metric passes when the lowest-to-highest range of the original scores overlaps the range of the package scores, using unrounded values. Runs with the same seed number are not compared pair by pair.

## Stage Evidence

Before comparing full training runs, we compared the two training programs step by step. All of these checks pass:

- **S0:** the settings, the learning-rate schedule and the starting weights copied from the original.
- **S1:** one fixed batch, before any weight update.
- **S2:** one optimizer update.
- **S3:** a short run of two training and two validation batches for each config, within a relative tolerance of 1e-4 and an absolute tolerance of 1e-5. It was run twice. This stage also starts the real `traingen fit` command briefly.
- **S4:** the first two training and two validation batches from each data loader.
- **S5:** the full training runs. The generated table below covers RICO25; the PubLayNet runs are in [Reproduction Results](#reproduction-results).

Short training runs of all six RICO25 configs also saved and selected a checkpoint. In the table, "2-ULP rule" means that two metric values may differ by at most two steps of 64-bit floating-point precision.

<!-- training-stage-evidence:generated:start -->
| Stage | Status   | Command                                                                                                                                                                                                                                                                                                            | Checkpoint Smoke Command                                                                                                                                                                                  | Full-run Config                                            | Artifact                                                                                                                                                                                                                        | Result                                                                                                                                                                                                                                                                                    | Checkpoint Path                                                                                                             | Checkpoint SHA-256                                                 |
| ----- | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| S0    | complete | `CUDA_VISIBLE_DEVICES=<device> PARITY_REQUIRE=1 "$LAYOUTFORMERPP_AUDIT_VENV/bin/python" -m pytest -p training_parity_record_plugin models/layoutformerpp/tests/vendor_parity/test_layoutformerpp_training_parity.py -m "vendor_parity and training" -k s0 -rs -q`                                                  | not required                                                                                                                                                                                              | not required                                               | `.cache/layoutformerpp/post-merge/layoutformerpp-staged-check-current-main-20261225-retry2/s0/record.json`                                                                                                                      | passed: 50 tests, skipped: 0, failed: 0; record SHA-256 873cf9b7c79959f50a7cc627042cb1e6daafae07c028fbc313c9489a8c26095c                                                                                                                                                                  | not required                                                                                                                | not required                                                       |
| S1    | complete | `CUDA_VISIBLE_DEVICES=<device> PARITY_REQUIRE=1 LAYOUTFORMERPP_PARITY_DATA_ROOT=<your data root> "$LAYOUTFORMERPP_AUDIT_VENV/bin/python" -m pytest -p training_parity_record_plugin models/layoutformerpp/tests/vendor_parity/test_layoutformerpp_training_parity.py -m "vendor_parity and training" -k s1 -rs -q` | not required                                                                                                                                                                                              | not required                                               | `.cache/layoutformerpp/post-merge/layoutformerpp-staged-check-current-main-20261225-retry2/s1/record.json`                                                                                                                      | passed: 12 tests, skipped: 0, failed: 0; record SHA-256 7b48f86206525a2794b40632cf936e108875201da701a9a5a647c94afd985d6d                                                                                                                                                                  | not required                                                                                                                | not required                                                       |
| S2    | complete | `CUDA_VISIBLE_DEVICES=<device> PARITY_REQUIRE=1 LAYOUTFORMERPP_PARITY_DATA_ROOT=<your data root> "$LAYOUTFORMERPP_AUDIT_VENV/bin/python" -m pytest -p training_parity_record_plugin models/layoutformerpp/tests/vendor_parity/test_layoutformerpp_training_parity.py -m "vendor_parity and training" -k s2 -rs -q` | not required                                                                                                                                                                                              | not required                                               | `.cache/layoutformerpp/post-merge/layoutformerpp-staged-check-current-main-20261225-retry2/s2/record.json`                                                                                                                      | passed: 12 tests, skipped: 0, failed: 0; record SHA-256 bfe15b296ae3d9c4fd7303d92ab5e479264f27339e97eb57565efd78a967ad86                                                                                                                                                                  | not required                                                                                                                | not required                                                       |
| S3    | complete | `CUDA_VISIBLE_DEVICES=<device> PARITY_REQUIRE=1 LAYOUTFORMERPP_PARITY_DATA_ROOT=<your data root> "$LAYOUTFORMERPP_AUDIT_VENV/bin/python" -m pytest -p training_parity_record_plugin models/layoutformerpp/tests/vendor_parity/test_layoutformerpp_training_parity.py -m "vendor_parity and training" -k s3 -rs -q` | `traingen fit --config models/layoutformerpp/configs/training/rico25_label.yaml --trainer.max_epochs=1 --trainer.limit_train_batches=2 --trainer.limit_val_batches=2 --trainer.check_val_every_n_epoch=1` | not required                                               | `.cache/layoutformerpp/post-merge/layoutformerpp-staged-check-current-main-20261225-retry2/s3/record.json`; `.cache/layoutformerpp/post-merge/layoutformerpp-staged-check-current-main-20261225-retry2/s3-repeat-2/record.json` | Repeat 1 passed 22 tests, skipped 0, failed 0; SHA-256 f0a3ca1de31000ad297291ded3e30517dc65519bbaa70e6e7dcf002c68a6f12e. Repeat 2 passed 22 tests, skipped 0, failed 0; SHA-256 68c0a0742b92f8b5c994de435efa578bc2a0a60d3b983a499a478e4af128bc0d. Fixed tolerances: rtol=1e-4, atol=1e-5. | `.cache/layoutformerpp/s5/checkpoint-smoke-20261105T022447Z/label/lightning_logs/version_0/checkpoints/epoch=0-step=2.ckpt` | `17232dd4bebf8ac688577fe3fed851f76a10fcf1c1e2976b158d633b8009c636` |
| S4    | complete | `CUDA_VISIBLE_DEVICES=<device> PARITY_REQUIRE=1 LAYOUTFORMERPP_PARITY_DATA_ROOT=<your data root> "$LAYOUTFORMERPP_AUDIT_VENV/bin/python" -m pytest -p training_parity_record_plugin models/layoutformerpp/tests/vendor_parity/test_layoutformerpp_training_parity.py -m "vendor_parity and training" -k s4 -rs -q` | not required                                                                                                                                                                                              | not required                                               | `.cache/layoutformerpp/post-merge/layoutformerpp-staged-check-current-main-20261225-retry2/s4/record.json`                                                                                                                      | passed: 13 tests, skipped: 0, failed: 0; record SHA-256 2973629696c7715092753319556d6aef3e12d2c374e734cb7e6103749c4e4634                                                                                                                                                                  | not required                                                                                                                | not required                                                       |
| S5    | complete | `python main.py --dataset rico --tasks <family evaluator task> --test --eval_seed 500 --eval_ckpt_tag s5`                                                                                                                                                                                                          | not required                                                                                                                                                                                              | `models/layoutformerpp/configs/training/rico25_label.yaml` | `.cache/layoutformerpp/s5/posthoc-parity/reconstructed-stage-evidence-20261105/manifest.json`; evaluation-path-parity: `.cache/layoutformerpp/s5/posthoc-parity/recheck-2ulp-20261105T071700Z/manifest.json`                    | Retained RICO25 S5: training seeds 0–2; ranges intersect for all eight metrics in all six families. Evaluation-path predictions match bitwise for all six; metrics match bitwise for four, and two meet the 2-ULP rule.                                                                   | not required                                                                                                                | not required                                                       |
<!-- training-stage-evidence:generated:end -->

The table's S5 command shows only the evaluator's main options. See [Training Commands](#training-commands) for what you can rerun.

### Same checkpoint through both evaluation paths

We also ran one original checkpoint per task through the original evaluator and through this package's pipeline. This separates differences in generation code from differences in training. For all twelve combinations of dataset and task, the predicted layouts of the full test set are identical.

**RICO25.** We used the checkpoints that the original code trained with seed 0, evaluation seed 500 and the pipeline's default generation settings.

- **Layouts:** for all six tasks, the 3,729 predicted test layouts are identical.
- **Metrics:** all eight metrics are identical for four tasks. For `label_size` and `refinement`, mIoU differs by about 1e-16, which is within the allowed two floating-point steps. Their other seven metrics are identical.
- **Boxes outside the canvas:** both paths give the same counts: 9 for `unconditional`, 14 for `label`, 155 for `label_size`, 533 for `relation`, 60 for `refinement` and 38 for `completion`.

**PubLayNet.** We used the checkpoints that the LayoutFormer++ authors released in [`jzy124/LayoutFormer`](https://huggingface.co/jzy124/LayoutFormer), with the evaluation seeds listed in [Seed Policy](#seed-policy). For all six tasks, the 10,998 predicted test layouts and all seven metrics are identical. The `label` and `relation` checks ran from a checkout with uncommitted changes.

The released PubLayNet checkpoints got these scores through both paths. [Metrics](#metrics) explains the columns.

| Task            |   FID |   mIoU | Alignment | Overlap | Box accuracy | Violation rate |
| --------------- | ----: | -----: | --------: | ------: | -----------: | -------------: |
| `label`         | 14.07 | 0.3349 |  0.000197 | 0.00822 |       0.1354 |              0 |
| `unconditional` | 46.52 | 0.4178 |  0.000293 | 0.00095 |            0 |              0 |
| `completion`    |  9.93 | 0.4727 |  0.000241 | 0.00204 |            0 |              0 |
| `relation`      |  4.43 | 0.3624 |  0.000164 | 0.05814 |       0.1544 |         0.0497 |
| `refinement`    | 0.083 | 0.7833 |  0.000246 | 0.00270 |       0.6509 |              0 |
| `label_size`    |  0.63 | 0.4700 |  0.000252 | 0.03790 |       0.6811 |              0 |

### Loss comparison

The [training protocol](https://github.com/creative-graphic-design/design-generators/blob/main/docs/training-reproduction.md#production-path-loss-comparison) also asks for a comparison of the training losses. Each program starts from its own random weights but reads the same batches. We ran it for PubLayNet `label` with seeds 0–2 and 1,500 updates per run. It passed:

| Seed | Original, median loss | Package, median loss |
| ---- | --------------------: | -------------------: |
| 0    |                 1.657 |                1.661 |
| 1    |                 1.662 |                1.716 |
| 2    |                 1.649 |                1.644 |

The rule compares the middle one of the three package medians, 1.661, with the range of the original medians, widened by its own width on each side: 1.637–1.674. The package value for seed 1 is outside that range on its own.

## Reproduction Results

The status `s5-practical-reproduction` means that the original and package score ranges overlap on every metric. All twelve combinations of dataset and task have it.

| Dataset                 | Status                      | Training seeds | Test metrics compared |
| ----------------------- | --------------------------- | -------------- | --------------------: |
| RICO25 label            | `s5-practical-reproduction` | 0–2            |                     8 |
| RICO25 label-size       | `s5-practical-reproduction` | 0–2            |                     8 |
| RICO25 relation         | `s5-practical-reproduction` | 0–2            |                     8 |
| RICO25 refinement       | `s5-practical-reproduction` | 0–2            |                     8 |
| RICO25 completion       | `s5-practical-reproduction` | 0–2            |                     8 |
| RICO25 unconditional    | `s5-practical-reproduction` | 0–2            |                     8 |
| PubLayNet label         | `s5-practical-reproduction` | 0–3            |                     7 |
| PubLayNet label-size    | `s5-practical-reproduction` | 0–3            |                     7 |
| PubLayNet relation      | `s5-practical-reproduction` | 0–2            |                     7 |
| PubLayNet refinement    | `s5-practical-reproduction` | 0–2            |                     7 |
| PubLayNet completion    | `s5-practical-reproduction` | 0–2            |                     7 |
| PubLayNet unconditional | `s5-practical-reproduction` | 0–2            |                     7 |

### Comparison Scope

Both systems were scored by the original evaluator on the full test split. The checkpoint with the lowest validation loss was used for each run.

| Dataset                 | System | Evaluator                             | Test split      | Checkpoint-selection rule | Sample count |
| ----------------------- | ------ | ------------------------------------- | --------------- | ------------------------- | ------------ |
| RICO25 label            | both   | original `main.py`, task `gen_t`      | full test split | lowest validation loss    | 3,729        |
| RICO25 label-size       | both   | original `main.py`, task `gen_ts`     | full test split | lowest validation loss    | 3,729        |
| RICO25 relation         | both   | original `main.py`, task `gen_r`      | full test split | lowest validation loss    | 3,729        |
| RICO25 refinement       | both   | original `main.py`, task `refinement` | full test split | lowest validation loss    | 3,729        |
| RICO25 completion       | both   | original `main.py`, task `completion` | full test split | lowest validation loss    | 3,729        |
| RICO25 unconditional    | both   | original `main.py`, task `ugen`       | full test split | lowest validation loss    | 3,729        |
| PubLayNet label         | both   | original `publaynet_gen_t.sh`         | full test split | lowest validation loss    | 10,998       |
| PubLayNet label-size    | both   | original `publaynet_gen_ts.sh`        | full test split | lowest validation loss    | 10,998       |
| PubLayNet relation      | both   | original `publaynet_gen_r.sh`         | full test split | lowest validation loss    | 10,998       |
| PubLayNet refinement    | both   | original `publaynet_refinement.sh`    | full test split | lowest validation loss    | 10,998       |
| PubLayNet completion    | both   | original `publaynet_completion.sh`    | full test split | lowest validation loss    | 10,998       |
| PubLayNet unconditional | both   | original `publaynet_ugen.sh`          | full test split | lowest validation loss    | 10,998       |

### Metrics

| Metric         | Meaning                                                                                                        |
| -------------- | -------------------------------------------------------------------------------------------------------------- |
| FID            | distance between features of generated and real layouts; lower is better                                       |
| mIoU           | Maximum IoU: box overlap after matching generated and real layouts that have the same labels; higher is better |
| Alignment      | how far related boxes are from lining up; lower is better                                                      |
| Overlap        | mean overlap between boxes in a generated layout                                                               |
| New overlap    | Overlap without list items, cards, background images and modals; reported only for RICO25                      |
| Box accuracy   | share of generated boxes the evaluator counts as correct; higher is better                                     |
| Label accuracy | share of elements with the correct label; higher is better                                                     |
| Violation rate | share of the requested relations that the layout breaks; lower is better                                       |

The score tables leave out values that are constant and the same for both systems. Label accuracy is 1 for the four tasks that take labels for every element, and 0 for `unconditional` and `completion`. Box accuracy is 0 for `unconditional` and `completion`. The violation rate is 0 for every task except `relation`.

SD is the sample standard deviation across training seeds. Scores are rounded; the overlap test used unrounded values.

### RICO25 scores

All ranges overlap across seeds 0–2. Some scores vary a lot between seeds, mainly FID for `unconditional` and `completion`. With three seeds, wide ranges overlap easily, so read those rows with care. Relative to the spread between seeds, the largest difference in means is about 1.8 pooled standard deviations, for `refinement` FID.

| Task            | Metric         | Original, mean ± SD | Package, mean ± SD |
| --------------- | -------------- | ------------------: | -----------------: |
| `unconditional` | Alignment      |   0.00060 ± 0.00067 |  0.00030 ± 0.00004 |
| `unconditional` | FID            |       71.38 ± 20.71 |      57.19 ± 10.75 |
| `unconditional` | mIoU           |     0.7733 ± 0.0349 |    0.7475 ± 0.0223 |
| `unconditional` | New overlap    |     0.5305 ± 0.0317 |    0.5680 ± 0.0720 |
| `unconditional` | Overlap        |     0.6867 ± 0.0320 |    0.7154 ± 0.0893 |
| `label`         | Alignment      |   0.00112 ± 0.00086 |  0.00054 ± 0.00032 |
| `label`         | Box accuracy   |     0.2923 ± 0.0045 |    0.2950 ± 0.0018 |
| `label`         | FID            |        21.80 ± 2.33 |       19.56 ± 1.48 |
| `label`         | mIoU           |     0.3657 ± 0.0016 |    0.3669 ± 0.0013 |
| `label`         | New overlap    |     0.8330 ± 0.0580 |    0.8112 ± 0.0469 |
| `label`         | Overlap        |     0.9859 ± 0.0637 |    0.9674 ± 0.0450 |
| `label_size`    | Alignment      |   0.00146 ± 0.00023 |  0.00126 ± 0.00008 |
| `label_size`    | Box accuracy   |     0.7379 ± 0.0012 |    0.7355 ± 0.0047 |
| `label_size`    | FID            |         3.20 ± 0.49 |        3.01 ± 0.97 |
| `label_size`    | mIoU           |     0.4954 ± 0.0017 |    0.4939 ± 0.0069 |
| `label_size`    | New overlap    |     0.9367 ± 0.0317 |    0.8936 ± 0.0521 |
| `label_size`    | Overlap        |     1.1139 ± 0.0268 |    1.0716 ± 0.0541 |
| `relation`      | Alignment      |   0.00153 ± 0.00098 |  0.00043 ± 0.00003 |
| `relation`      | Box accuracy   |     0.2894 ± 0.0034 |    0.2898 ± 0.0033 |
| `relation`      | FID            |        16.36 ± 0.72 |       16.35 ± 1.26 |
| `relation`      | mIoU           |     0.3639 ± 0.0012 |    0.3616 ± 0.0014 |
| `relation`      | New overlap    |     0.7282 ± 0.0205 |    0.7154 ± 0.0148 |
| `relation`      | Overlap        |     0.8809 ± 0.0227 |    0.8705 ± 0.0163 |
| `relation`      | Violation rate |     0.1511 ± 0.0046 |    0.1515 ± 0.0015 |
| `refinement`    | Alignment      |   0.00206 ± 0.00003 |  0.00204 ± 0.00003 |
| `refinement`    | Box accuracy   |     0.5983 ± 0.0085 |    0.6051 ± 0.0056 |
| `refinement`    | FID            |       0.135 ± 0.007 |      0.112 ± 0.018 |
| `refinement`    | mIoU           |     0.7724 ± 0.0082 |    0.7772 ± 0.0031 |
| `refinement`    | New overlap    |     0.5083 ± 0.0049 |    0.5040 ± 0.0046 |
| `refinement`    | Overlap        |     0.6793 ± 0.0040 |    0.6759 ± 0.0041 |
| `completion`    | Alignment      |   0.00078 ± 0.00071 |  0.00084 ± 0.00032 |
| `completion`    | FID            |       36.22 ± 18.77 |       26.56 ± 3.43 |
| `completion`    | mIoU           |     0.7281 ± 0.0183 |    0.7073 ± 0.0241 |
| `completion`    | New overlap    |     0.5767 ± 0.0343 |    0.5492 ± 0.0457 |
| `completion`    | Overlap        |     0.7301 ± 0.0446 |    0.7205 ± 0.0661 |

### PubLayNet scores

All ranges overlap across the seeds listed above. For two tasks this is true only with the fourth seed. With seeds 0–2, these ranges did not overlap:

| Task         | Metric  | Original, seeds 0–2 | Package, seeds 0–2 |
| ------------ | ------- | ------------------: | -----------------: |
| `label`      | Overlap |     0.00853–0.00949 |    0.00979–0.00998 |
| `label_size` | mIoU    |       0.4709–0.4725 |      0.4688–0.4708 |

The rule for adding one seed-3 run per system was fixed before those runs started. The table below includes seed 3 for both tasks.

| Task            | Metric         | Original, mean ± SD | Original, min–max |  Package, mean ± SD |  Package, min–max |
| --------------- | -------------- | ------------------: | ----------------: | ------------------: | ----------------: |
| `label`         | Box accuracy   |     0.1344 ± 0.0017 |     0.1321–0.1361 |     0.1349 ± 0.0014 |     0.1334–0.1366 |
| `label`         | FID            |        16.39 ± 0.99 |       14.94–17.07 |        16.35 ± 0.55 |       15.64–16.97 |
| `label`         | mIoU           |     0.3299 ± 0.0022 |     0.3274–0.3319 |     0.3310 ± 0.0020 |     0.3286–0.3327 |
| `label`         | Alignment      | 0.000197 ± 0.000022 | 0.000181–0.000228 | 0.000191 ± 0.000036 | 0.000157–0.000241 |
| `label`         | Overlap        |   0.00869 ± 0.00101 |   0.00733–0.00949 |   0.00931 ± 0.00117 |   0.00756–0.00998 |
| `unconditional` | FID            |        44.71 ± 0.83 |       43.82–45.47 |        44.41 ± 0.68 |       43.84–45.17 |
| `unconditional` | mIoU           |     0.4180 ± 0.0037 |     0.4147–0.4220 |     0.4183 ± 0.0061 |     0.4113–0.4224 |
| `unconditional` | Alignment      | 0.000210 ± 0.000018 | 0.000194–0.000229 | 0.000211 ± 0.000015 | 0.000194–0.000223 |
| `unconditional` | Overlap        |   0.00121 ± 0.00022 |   0.00105–0.00146 |   0.00115 ± 0.00012 |   0.00103–0.00127 |
| `completion`    | FID            |        10.85 ± 0.74 |       10.20–11.66 |        10.63 ± 0.88 |       10.03–11.64 |
| `completion`    | mIoU           |     0.4680 ± 0.0014 |     0.4666–0.4694 |     0.4697 ± 0.0024 |     0.4672–0.4721 |
| `completion`    | Alignment      | 0.000237 ± 0.000011 | 0.000225–0.000246 | 0.000227 ± 0.000006 | 0.000222–0.000233 |
| `completion`    | Overlap        |   0.00229 ± 0.00037 |   0.00199–0.00270 |   0.00232 ± 0.00010 |   0.00221–0.00239 |
| `relation`      | Box accuracy   |     0.1617 ± 0.0059 |     0.1565–0.1681 |     0.1622 ± 0.0030 |     0.1588–0.1643 |
| `relation`      | FID            |         4.49 ± 0.59 |         3.88–5.07 |         4.49 ± 0.22 |         4.35–4.75 |
| `relation`      | mIoU           |     0.3672 ± 0.0020 |     0.3651–0.3690 |     0.3658 ± 0.0008 |     0.3649–0.3666 |
| `relation`      | Alignment      | 0.000206 ± 0.000029 | 0.000177–0.000236 | 0.000215 ± 0.000019 | 0.000193–0.000227 |
| `relation`      | Overlap        |   0.05935 ± 0.00033 |   0.05912–0.05973 |   0.06024 ± 0.00328 |   0.05667–0.06312 |
| `relation`      | Violation rate |     0.0519 ± 0.0035 |     0.0479–0.0544 |     0.0543 ± 0.0051 |     0.0485–0.0580 |
| `refinement`    | Box accuracy   |     0.6443 ± 0.0079 |     0.6352–0.6489 |     0.6477 ± 0.0022 |     0.6458–0.6501 |
| `refinement`    | FID            |       0.090 ± 0.011 |       0.082–0.103 |       0.088 ± 0.009 |       0.080–0.097 |
| `refinement`    | mIoU           |     0.7792 ± 0.0054 |     0.7731–0.7833 |     0.7827 ± 0.0020 |     0.7806–0.7847 |
| `refinement`    | Alignment      | 0.000243 ± 0.000004 | 0.000239–0.000247 | 0.000249 ± 0.000005 | 0.000245–0.000254 |
| `refinement`    | Overlap        |   0.00262 ± 0.00047 |   0.00214–0.00308 |   0.00359 ± 0.00216 |   0.00219–0.00608 |
| `label_size`    | Box accuracy   |     0.6813 ± 0.0006 |     0.6808–0.6823 |     0.6813 ± 0.0009 |     0.6803–0.6823 |
| `label_size`    | FID            |         0.80 ± 0.10 |         0.69–0.94 |         0.78 ± 0.06 |         0.70–0.83 |
| `label_size`    | mIoU           |     0.4716 ± 0.0007 |     0.4709–0.4725 |     0.4707 ± 0.0016 |     0.4688–0.4727 |
| `label_size`    | Alignment      | 0.000237 ± 0.000004 | 0.000232–0.000241 | 0.000239 ± 0.000007 | 0.000231–0.000246 |
| `label_size`    | Overlap        |   0.03436 ± 0.00199 |   0.03280–0.03713 |   0.03504 ± 0.00146 |   0.03320–0.03678 |

Some PubLayNet runs were interrupted. They were restarted from the beginning or continued from a saved checkpoint, and then finished:

| Task            | Restarted from the beginning | Continued from a checkpoint               |
| --------------- | ---------------------------- | ----------------------------------------- |
| `unconditional` | package seeds 0–2            | none                                      |
| `completion`    | original seeds 0–2           | package seeds 0–2                         |
| `refinement`    | none                         | original seeds 0–2; package seeds 0 and 1 |
| `label_size`    | none                         | original seed 3 and package seed 3        |

## Regeneration Metadata

The recorded runs used one Tesla V100-SXM2-32GB GPU each. Different groups of runs used different versions of this repository:

| Runs                                                                                 | Repository commit                                                                                                        |
| ------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------ |
| Step-by-step checks (S0–S4)                                                          | [d443fff3](https://github.com/creative-graphic-design/design-generators/commit/d443fff39ffde98fb6f53d4281ce0fd4b16bddee) |
| RICO25 training                                                                      | [7ea6a89a](https://github.com/creative-graphic-design/design-generators/commit/7ea6a89a0f24283626b31bc8da2d9150f527b763) |
| RICO25 same-checkpoint comparison, package predictions                               | [704ef10a](https://github.com/creative-graphic-design/design-generators/commit/704ef10a2c16255538a7a2bf84fe36d3f54256a1) |
| RICO25 same-checkpoint comparison, comparison script                                 | [489726b9](https://github.com/creative-graphic-design/design-generators/commit/489726b9d1ac748c453d9a5894bdac3e89cec9e6) |
| PubLayNet same-checkpoint comparison: `label`, `relation` (with uncommitted changes) | [4e4d9f46](https://github.com/creative-graphic-design/design-generators/commit/4e4d9f46e5ff38fe32050664634a32433fc39261) |
| PubLayNet same-checkpoint comparison: other tasks                                    | [3de572de](https://github.com/creative-graphic-design/design-generators/commit/3de572de6c934340d0df786fe227290e6930493b) |
| PubLayNet loss comparison, `label`                                                   | [e59552d0](https://github.com/creative-graphic-design/design-generators/commit/e59552d04ee71dccfbfd2da1ef17537814f06595) |
| PubLayNet, original code: `label`, `unconditional`, `relation` seeds 0–1             | [0275181d](https://github.com/creative-graphic-design/design-generators/commit/0275181d890609f70463b02593603e8ab478477f) |
| PubLayNet, original code: all other runs                                             | [6671d4fc](https://github.com/creative-graphic-design/design-generators/commit/6671d4fcfcfa5e880a8eadcab4cf6f39dfe1c348) |
| PubLayNet, package: `label`                                                          | [e59552d0](https://github.com/creative-graphic-design/design-generators/commit/e59552d04ee71dccfbfd2da1ef17537814f06595) |
| PubLayNet, package: other tasks                                                      | [6671d4fc](https://github.com/creative-graphic-design/design-generators/commit/6671d4fcfcfa5e880a8eadcab4cf6f39dfe1c348) |

The four seed-3 runs used the launcher script with uncommitted changes, described under [Rerun the PubLayNet comparison](#rerun-the-publaynet-comparison).

The original code is [microsoft/LayoutGeneration at 1498ff30](https://github.com/microsoft/LayoutGeneration/commit/1498ff300710b4fc204aece537582d37ca447fc7).

Checkpoints, predictions and run records are too large for git. They stay on the machines that ran them and cannot be downloaded.

The table lists the main records. Their paths start at `.cache/layoutformerpp/s5/` in the repository checkout that made the runs. The exceptions are the last package evaluations, `package-full-test-eval-20261219T101642Z/` and `label-size-b-seed3-resume-20261223T115945+0900-package-evaluation/`, which are in a separate output folder.

| Record                                                                                | Path in the run outputs                                                                        |
| ------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| RICO25 training runs and scores                                                       | `posthoc-parity/reconstructed-20261104/manifest.json`                                          |
| RICO25 same-checkpoint comparison                                                     | `posthoc-parity/recheck-2ulp-20261105T071700Z/manifest.json`                                   |
| PubLayNet same-checkpoint comparison: `label`, `label_size`, `relation`, `refinement` | `publaynet-gates/evaluation-path-parity-trained-20261106T023744+0900/<task>/parity.json`       |
| PubLayNet same-checkpoint comparison: `completion`, `unconditional`                   | `publaynet-gates/evaluation-path-parity-trained-clean-20261106T025841+0900/<task>/parity.json` |
| PubLayNet loss comparison, `label`                                                    | `prechecks/loss-envelope-20261128T110506Z/result.json`                                         |
| PubLayNet original runs, except `completion`                                          | `publaynet-campaign-20261123/`                                                                 |
| PubLayNet original `completion` runs                                                  | `attempts/release-restarts-20261202T183545/completion/`                                        |
| PubLayNet package evaluation: `label`, `unconditional`                                | `package-full-test-eval-20261205T173932+0900/`                                                 |
| PubLayNet package evaluation: other tasks                                             | `package-full-test-eval-20261219T101642Z/`                                                     |
| PubLayNet package evaluation: `label` seed 3                                          | `publaynet-campaign-20261123/label/seed-3/package-evaluation/`                                 |
| PubLayNet package evaluation: `label_size` seed 3                                     | `label-size-b-seed3-resume-20261223T115945+0900-package-evaluation/`                           |

These SHA-256 values identify the recorded files. The launcher checks the PubLayNet configs itself.

| File                                         | SHA-256                                                            |
| -------------------------------------------- | ------------------------------------------------------------------ |
| Config `rico25_unconditional.yaml`           | `1bddb8e6dbdb4615c88b02aaabad54138362f47d5641d07826e9a4bfbd6a1749` |
| Config `rico25_label.yaml`                   | `1b16d07f3095dd67bdf381abc0b2215ac8cf145a39ad9551f21d9782fd350620` |
| Config `rico25_label_size.yaml`              | `85d404d8aa9e6a99e06cfb7b56495bfaf10f248f46c0c807dd72f46ca8344c0e` |
| Config `rico25_relation.yaml`                | `5de5d45d5d9983f98145ea328da1b1b57750100e5e3a7e5ef454e68283f74710` |
| Config `rico25_refinement.yaml`              | `eaa3c301ef1f7b4951c7064a25e10dbfb638c25b05bd9defbbebc53b714caa54` |
| Config `rico25_completion.yaml`              | `071c5abb14b267c72a5574fccfa85d916311ad5eafaa0c15deae8c5de23ff9c8` |
| RICO25 training record                       | `f62956b66de9e55ce747c7b2f5f95c9b76b983ff0e4811d7c61f18cf736fa9d3` |
| RICO25 same-checkpoint comparison record     | `f59a023a30b4d4776929ef2d137f8abc8ae5247cb476e328e461aa734ee17042` |
| Record of the six short RICO25 training runs | `1f874462706a1d007e36c1efad2d24b95eb6b6e47b8bd75acd95917fac50b6c4` |

## Training Commands

### Train with this package

This command trains one RICO25 task with one seed. Change `TASK` and `SEED` for other runs, and use a new `RUN` name each time. For PubLayNet, replace `rico25` with `publaynet`.

```bash
TASK=label; SEED=0; RUN=my-run
CUDA_VISIBLE_DEVICES=<device> LAYOUTFORMERPP_PARITY_DATA_ROOT=<your data root> uv run --package layoutformerpp --extra training traingen fit --config "models/layoutformerpp/configs/training/rico25_${TASK}.yaml" --trainer.devices=1 --seed_everything=false --data.seed="$SEED" --trainer.default_root_dir=".cache/layoutformerpp/s5/current/runs/${RUN}/package-rico25_${TASK}-seed${SEED}"
```

The best checkpoint is saved under the `--trainer.default_root_dir` directory. Give each seed its own directory so that runs do not overwrite each other.

### Rerun the step-by-step checks

This runs S0–S4 and needs one Tesla V100 GPU, the exact-version environment from [Install](#install) and a checkout without uncommitted changes. Set `LAYOUTFORMERPP_AUDIT_VENV` to the environment's path relative to the repository root.

```bash
export LAYOUTFORMERPP_AUDIT_VENV=<your audit venv>
CUDA_VISIBLE_DEVICES=<device> PARITY_REQUIRE=1 LAYOUTFORMERPP_PARITY_DATA_ROOT=<your data root> "$LAYOUTFORMERPP_AUDIT_VENV/bin/python" models/layoutformerpp/scripts/run_training_parity_campaign.py --attempt my-attempt
```

Results go to `.cache/layoutformerpp/post-merge/<attempt>/`. The script stops if that attempt name already exists. It sets the other variables that the commands in the Stage Evidence table need.

### Rerun the PubLayNet comparison

The launcher runs one system, task and seed at a time. For `original`, it trains and evaluates. For `package`, it trains and exports the best checkpoint in the original format. It needs the exact-version environment and a checkout without uncommitted changes.

Write the absolute path of the data root to a local file. The launcher reads the path from this file:

```bash
echo "LAYOUTFORMERPP_DATA_ROOT=$PWD/.cache/layoutformerpp/original/datasets" > <your data-root env file>
```

Then train both systems:

```bash
export PACKAGE_ENV=<your audit venv> LAYOUTFORMERPP_DATA_ROOT_ENV_FILE=<your data-root env file> CAMPAIGN_ROOT=.cache/layoutformerpp/s5/publaynet/my-campaign
TASK=relation; SEED=0; GPU=<physical GPU index>
"$PACKAGE_ENV/bin/python" models/layoutformerpp/scripts/publaynet_s5/launch_track.py "$CAMPAIGN_ROOT" "$TASK" "$SEED" original "$GPU"
"$PACKAGE_ENV/bin/python" models/layoutformerpp/scripts/publaynet_s5/launch_track.py "$CAMPAIGN_ROOT" "$TASK" "$SEED" package "$GPU"
```

Then score the package checkpoint with the original evaluator. The evaluator reads `vocab.json`, which only the original run writes, so copy it first. All paths must be absolute because the evaluator runs in another directory.

```bash
export PACKAGE_ENV="$(realpath -s "$PACKAGE_ENV")" LAYOUTFORMERPP_DATA_ROOT_ENV_FILE="$(realpath "$LAYOUTFORMERPP_DATA_ROOT_ENV_FILE")"
RUN_DIR="$PWD/$CAMPAIGN_ROOT/$TASK/seed-$SEED"; SCRIPTS="$PWD/models/layoutformerpp/scripts/publaynet_s5"; EVALUATOR=publaynet_gen_r.sh
cp "$RUN_DIR/original/vendor-output/vocab.json" "$RUN_DIR/package/vendor-output/"
"$PACKAGE_ENV/bin/python" "$SCRIPTS/generate_vendor_bin.py" "$RUN_DIR/package/vendor-bin"
export LAYOUTFORMERPP_VENDOR_BOOTSTRAP="$SCRIPTS/vendor_main_bootstrap.py" LAYOUTFORMERPP_VENDOR_CACHE="$RUN_DIR/package/vendor-cache" LAYOUTFORMERPP_TRAIN_SEED="$SEED" WANDB_MODE=disabled
(cd vendor/ms-layout-generation/LayoutFormer++/src && CUDA_VISIBLE_DEVICES="$GPU" PATH="$RUN_DIR/package/vendor-bin:$PATH" bash "scripts/$EVALUATOR" test <your data root> "$RUN_DIR/package/vendor-output" basic 1 s5)
```

Set `EVALUATOR` to the script listed for the task in [Comparison Scope](#comparison-scope).

- **Seed 3:** the launcher accepts only seeds 0–2. The four recorded seed-3 runs, for `label` and `label_size`, used the launcher with uncommitted changes. The changes allowed seed 3, let the launcher run while it was itself modified, and kept extra manifest fields. The training and test commands were the same. To repeat these runs, extend the seed check on a local branch and commit the change.
- **Interrupted runs:** add `--resume` to continue. A `package` run also needs `--durable-root <directory>`, both when it starts and when it resumes.

### Rerun the RICO25 comparison

You can train the package on RICO25 with the command above. The full RICO25 comparison cannot be rerun from the repository alone. No command here trains the original code on RICO25 or exports a RICO25 package checkpoint for the original evaluator.

The same-checkpoint comparison can be rerun only where the recorded RICO25 evaluation runs are available, under `.cache/layoutformerpp/s5/current/eval/`. It checks one task at a time:

```bash
TASK=label
CUDA_VISIBLE_DEVICES=<device> "$LAYOUTFORMERPP_AUDIT_VENV/bin/python" models/layoutformerpp/tests/vendor_parity/run_evaluation_path_parity.py --mode orchestrate --vendor-src vendor/ms-layout-generation/LayoutFormer++/src --data-root <your data root> --family "$TASK" --seed 0 --output ".cache/layoutformerpp/s5/posthoc-parity/my-attempt/${TASK}"
```
