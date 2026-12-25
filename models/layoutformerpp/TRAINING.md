---
icon: lucide/dumbbell
tags:
  - Training
  - Reproducibility
  - LayoutFormerPP
---

# LayoutFormer++ Training

RICO25 meets `s5-practical-reproduction` for all six families. Original and package min–max ranges intersect on all eight metrics across training seeds 0–2. PubLayNet meets the same criterion for all six families. For `label`, overlap ranges did not intersect across seeds 0–2; its one-pair seed-3 extension rule was fixed before launch, and all seven ranges intersect across seeds 0–3. For `label_size`, mIoU ranges did not intersect across seeds 0–2; its one-pair seed-3 extension rule was fixed before launch, and all seven ranges intersect across seeds 0–3. The `unconditional`, `completion`, `relation`, and `refinement` ranges intersect across seeds 0–2. These are unpaired range comparisons; matching seed numbers do not pair runs. The RICO25 package source applies its seed before model and dataset construction. The original applies it before the first shuffled loader, so same-numbered seeds produce different data orders. Original model initialization is unseeded, so same-numbered seeds do not produce identical initial weights. Staged S0–S4 checks pass for current source. RICO25 evaluation-path parity covers inference only.

This report gives researchers and maintainers LayoutFormer++ reproduction results and commands to rerun the evidence checks. RICO25 is the 25-category split of the RICO interface-layout benchmark. Its six task families generate layouts from these conditions: `unconditional` uses no layout condition; `label` takes labels; `label_size` takes labels with matching boxes; `relation` takes labels and relation tuples; `completion` and `refinement` take partial layouts with labels, boxes, and a mask. The [LayoutFormer++ usage guide](https://github.com/creative-graphic-design/design-generators/blob/main/models/layoutformerpp/README.md#uses) lists the public input shapes. Each dataset-family pair is one recipe, giving 12 configurations per implementation across RICO25 and PubLayNet.

The six reproduction stages are S0 (configuration and initialization), S1 (fixed-batch pre-optimizer trace), S2 (one optimizer update), S3 (short multi-batch trajectory), S4 (deterministic data-loader stream), and S5 (full-run comparison). The S3 numerical check uses fixed tolerances. The protocol also defines a pre-S5 production loss-envelope gate based on per-seed median losses from each system's own training entry point, at least three matched seeds, and 1,500 updates per optimizer; the staged records here do not claim that check.

The RICO25 evaluator reports eight metrics. `alignment` is the mean score for how related boxes line up; `bbox_acc` is the share of boxes scored correct by the evaluator. FID is Fréchet Inception Distance over generated and reference layout features. `label_acc` is the share of generated elements scored with the correct label. `mIoU` is the mean intersection-over-union of predicted and target boxes; `new_overlap` is the mean overlap score for newly generated boxes. `overlap` is the mean overlap score across predicted boxes. `violation_rate` is the number of violating relation pairs divided by evaluated relation pairs. PubLayNet reports seven metrics. Its vendor evaluator does not calculate `new_overlap`.

Run commands from the repository root. Keep generated evidence, logs, data, and checkpoints under `.cache/layoutformerpp/`. Keep the authoritative processed data outside repository artifacts and provide it through `LAYOUTFORMERPP_PARITY_DATA_ROOT=<your data root>`.

## Install

```bash
uv sync --package layoutformerpp --extra training
uv sync --package layoutformerpp --extra training --extra vendor
```

The vendor extra is needed for original-implementation reference checks. The package training path uses the package-local DataModule and Lightning module.

The audited runtime requirements are in `models/layoutformerpp/scripts/audit_runtime_requirements.txt` and `models/layoutformerpp/scripts/audit_runtime.freeze`; obtain torch-family packages from the cu126 PyTorch index and all other packages from PyPI, using the pinned versions in those files.

## Data

| Dataset   | Source                                                                                                   | Required runtime input                                                                                |
| --------- | -------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| RICO25    | [`creative-graphic-design/Rico`](https://huggingface.co/datasets/creative-graphic-design/Rico)           | Approved processed RICO25 data supplied through `LAYOUTFORMERPP_PARITY_DATA_ROOT=<your data root>`    |
| PubLayNet | [`creative-graphic-design/PubLayNet`](https://huggingface.co/datasets/creative-graphic-design/PubLayNet) | Approved processed PubLayNet data supplied through `LAYOUTFORMERPP_PARITY_DATA_ROOT=<your data root>` |

The fixed-batch checks use the repository's source-shaped fixtures. The repeated training and loader-stream checks compare the original loader with the package-local DataModule and DataLoader on the approved processed splits. Missing parity data fails the run.

## Configs

Training configs live under `models/layoutformerpp/configs/training`. The RICO25 families use the `rico25_` prefix and the PubLayNet families use the `publaynet_` prefix; each family has `label`, `label_size`, `relation`, `refinement`, `completion`, and `unconditional` variants.

## Scheduler and Recipe Notes

The reference mode is the plain-PyTorch basic training path. The parity harness compares the package scheduler, optimizer defaults, loss inputs, data encoding, task identifiers, and seed-order behavior with the original implementation. The original scheduler reference is constructed from pinned `deepspeed==0.5.10` inside the audited runtime; S0 crosses the warmup boundary and S3 uses that pinned sequence as its reference. Current-source S0–S3 evidence covers scheduler behavior, and S4 evidence covers the loader streams.

Current source and the original apply the seed immediately before the first shuffled training loader. RICO25 S5 package results use the [source commit](https://github.com/creative-graphic-design/design-generators/commit/7EA6A89A0F24283626B31BC8DA2D9150F527B763), which applied the package seed before model and dataset construction.

Sampler rule: not applicable because these recipes do not use a timestep or importance sampler. EMA rule: not applicable because the recipes disable EMA. AMP rule: not applicable because the training configs use `precision: 32-true`. Multi-worker loader rule: not applicable because the package DataModule uses `num_workers=0` for the compared streams. Scheduler cadence is applicable and is covered by the S2 and S3 evidence.

The campaign runner normalizes the runtime freeze from sorted `uv pip freeze` output, replacing repository and wheel paths with stable package paths and versions. It compares that listing with `models/layoutformerpp/scripts/audit_runtime.freeze`, runs the CUDA smoke first, then executes the staged checks. `models/layoutformerpp/scripts/training_parity_record_plugin.py` writes create-only redacted records.

## Seed Policy

RICO25 covers training seeds 0–2 for both systems. PubLayNet covers seeds 0–2 for `unconditional`, `completion`, `relation`, and `refinement`. It covers seeds 0–3 for `label` and `label_size`, each after one seed-3 extension pair whose pass rule was fixed before launch. Across seeds 0–2, `label` overlap ranges and `label_size` mIoU ranges did not intersect. All seven metric ranges for each family intersect across seeds 0–3. Both evaluations use seed 500 and the full TEST split. Verdicts use unpaired, unrounded min/max range intersection for each applicable metric; matching seed numbers do not pair initial weights or training-data streams. RICO25 evaluation-path parity compares each family's training-seed-0 vendor checkpoint on both inference paths with the same evaluator settings, inputs, and evaluation seed.

## Evidence Validity

S0–S4 are complete for current source. The RICO25 S5 evidence row remains `in-progress` because its cited manifest and evaluation-path parity artifacts are absent at their recorded paths.

## Stage Evidence

The S0–S4 results below pass for current source.

The campaign runner supplies `PYTHONPATH`, `PARITY_REQUIRE`, `LAYOUTFORMERPP_AUDIT_VENV`, `LAYOUTFORMERPP_RECORD_DIR`, `LAYOUTFORMERPP_RUN_STAGE`, `LAYOUTFORMERPP_RUN_REPEAT`, `LAYOUTFORMERPP_RUN_STARTED_AT`, `LAYOUTFORMERPP_SOURCE_COMMIT`, `LAYOUTFORMERPP_RUNTIME_FREEZE_SHA256`, `LAYOUTFORMERPP_RUNTIME_FREEZE_RELATIVE`, `LAYOUTFORMERPP_REPORT_DATA_ROOT`, and `LAYOUTFORMERPP_REPORT_REPO_ROOT` to each Stage Evidence command. The launch shell supplies `CUDA_VISIBLE_DEVICES` and `LAYOUTFORMERPP_PARITY_DATA_ROOT=<your data root>`.

<!-- training-stage-evidence:generated:start -->

| Stage | Status      | Command                                                                                                                                                                                                                                                                                                            | Checkpoint Smoke Command                                                                                                                                                                                  | Full-run Config                                            | Artifact                                                                                                                                                                                                                        | Result                                                                                                                                                                                                                                                                                    | Checkpoint Path                                                                                                             | Checkpoint SHA-256                                                 |
| ----- | ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| S0    | complete    | `CUDA_VISIBLE_DEVICES=<device> PARITY_REQUIRE=1 "$LAYOUTFORMERPP_AUDIT_VENV/bin/python" -m pytest -p training_parity_record_plugin models/layoutformerpp/tests/vendor_parity/test_layoutformerpp_training_parity.py -m "vendor_parity and training" -k s0 -rs -q`                                                  | not required                                                                                                                                                                                              | not required                                               | `.cache/layoutformerpp/post-merge/layoutformerpp-staged-check-current-main-20261225-retry2/s0/record.json`                                                                                                                      | passed: 50 tests, skipped: 0, failed: 0; record SHA-256 873cf9b7c79959f50a7cc627042cb1e6daafae07c028fbc313c9489a8c26095c                                                                                                                                                                  | not required                                                                                                                | not required                                                       |
| S1    | complete    | `CUDA_VISIBLE_DEVICES=<device> PARITY_REQUIRE=1 LAYOUTFORMERPP_PARITY_DATA_ROOT=<your data root> "$LAYOUTFORMERPP_AUDIT_VENV/bin/python" -m pytest -p training_parity_record_plugin models/layoutformerpp/tests/vendor_parity/test_layoutformerpp_training_parity.py -m "vendor_parity and training" -k s1 -rs -q` | not required                                                                                                                                                                                              | not required                                               | `.cache/layoutformerpp/post-merge/layoutformerpp-staged-check-current-main-20261225-retry2/s1/record.json`                                                                                                                      | passed: 12 tests, skipped: 0, failed: 0; record SHA-256 7b48f86206525a2794b40632cf936e108875201da701a9a5a647c94afd985d6d                                                                                                                                                                  | not required                                                                                                                | not required                                                       |
| S2    | complete    | `CUDA_VISIBLE_DEVICES=<device> PARITY_REQUIRE=1 LAYOUTFORMERPP_PARITY_DATA_ROOT=<your data root> "$LAYOUTFORMERPP_AUDIT_VENV/bin/python" -m pytest -p training_parity_record_plugin models/layoutformerpp/tests/vendor_parity/test_layoutformerpp_training_parity.py -m "vendor_parity and training" -k s2 -rs -q` | not required                                                                                                                                                                                              | not required                                               | `.cache/layoutformerpp/post-merge/layoutformerpp-staged-check-current-main-20261225-retry2/s2/record.json`                                                                                                                      | passed: 12 tests, skipped: 0, failed: 0; record SHA-256 bfe15b296ae3d9c4fd7303d92ab5e479264f27339e97eb57565efd78a967ad86                                                                                                                                                                  | not required                                                                                                                | not required                                                       |
| S3    | complete    | `CUDA_VISIBLE_DEVICES=<device> PARITY_REQUIRE=1 LAYOUTFORMERPP_PARITY_DATA_ROOT=<your data root> "$LAYOUTFORMERPP_AUDIT_VENV/bin/python" -m pytest -p training_parity_record_plugin models/layoutformerpp/tests/vendor_parity/test_layoutformerpp_training_parity.py -m "vendor_parity and training" -k s3 -rs -q` | `traingen fit --config models/layoutformerpp/configs/training/rico25_label.yaml --trainer.max_epochs=1 --trainer.limit_train_batches=2 --trainer.limit_val_batches=2 --trainer.check_val_every_n_epoch=1` | not required                                               | `.cache/layoutformerpp/post-merge/layoutformerpp-staged-check-current-main-20261225-retry2/s3/record.json`; `.cache/layoutformerpp/post-merge/layoutformerpp-staged-check-current-main-20261225-retry2/s3-repeat-2/record.json` | Repeat 1 passed 22 tests, skipped 0, failed 0; SHA-256 f0a3ca1de31000ad297291ded3e30517dc65519bbaa70e6e7dcf002c68a6f12e. Repeat 2 passed 22 tests, skipped 0, failed 0; SHA-256 68c0a0742b92f8b5c994de435efa578bc2a0a60d3b983a499a478e4af128bc0d. Fixed tolerances: rtol=1e-4, atol=1e-5. | `.cache/layoutformerpp/s5/checkpoint-smoke-20261105T022447Z/label/lightning_logs/version_0/checkpoints/epoch=0-step=2.ckpt` | `17232dd4bebf8ac688577fe3fed851f76a10fcf1c1e2976b158d633b8009c636` |
| S4    | complete    | `CUDA_VISIBLE_DEVICES=<device> PARITY_REQUIRE=1 LAYOUTFORMERPP_PARITY_DATA_ROOT=<your data root> "$LAYOUTFORMERPP_AUDIT_VENV/bin/python" -m pytest -p training_parity_record_plugin models/layoutformerpp/tests/vendor_parity/test_layoutformerpp_training_parity.py -m "vendor_parity and training" -k s4 -rs -q` | not required                                                                                                                                                                                              | not required                                               | `.cache/layoutformerpp/post-merge/layoutformerpp-staged-check-current-main-20261225-retry2/s4/record.json`                                                                                                                      | passed: 13 tests, skipped: 0, failed: 0; record SHA-256 2973629696c7715092753319556d6aef3e12d2c374e734cb7e6103749c4e4634                                                                                                                                                                  | not required                                                                                                                | not required                                                       |
| S5    | in-progress | `python main.py --dataset rico --tasks <family evaluator task> --test --eval_seed 500 --eval_ckpt_tag s5`                                                                                                                                                                                                          | not required                                                                                                                                                                                              | `models/layoutformerpp/configs/training/rico25_label.yaml` | `.cache/layoutformerpp/s5/posthoc-parity/reconstructed-stage-evidence-20261105/manifest.json`; evaluation-path-parity: `.cache/layoutformerpp/s5/posthoc-parity/recheck-2ulp-20261105T071700Z/manifest.json`                    | Retained RICO25 S5: training seeds 0–2; ranges intersect for all eight metrics in all six families. Evaluation-path predictions match bitwise for all six; metrics match bitwise for four, and two meet the 2-ULP rule.                                                                   | not required                                                                                                                | not required                                                       |

<!-- training-stage-evidence:generated:end -->

The six checked-in RICO25 family configs match their `config_sha256` values in the campaign manifests. All six one-epoch checkpoint smokes passed with two training and two validation batches and produced a top-k checkpoint named `epoch=0-step=2.ckpt`. The S3 row uses `rico25_label.yaml`. The smoke environment used Python `3.11.15`, Torch `2.12.0+cu126`, and CUDA build `12.6`; the normalized runtime freeze and manifest checksums are listed below.

| File                       | SHA-256                                                            |
| -------------------------- | ------------------------------------------------------------------ |
| Recorded S5 runtime freeze | `7D05FC1E0D322BF2C6332B0DAB36A0C039EDAE90AD4507468B107C829047C9FB` |
| Smoke manifest             | `1F874462706A1D007E36C1EFAD2D24B95EB6B6E47B8BD75ACD95917FAC50B6C4` |

| Family        | Checked-in config                                                  | Config SHA-256, equal to campaign launch records                   |
| ------------- | ------------------------------------------------------------------ | ------------------------------------------------------------------ |
| unconditional | `models/layoutformerpp/configs/training/rico25_unconditional.yaml` | `1bddb8e6dbdb4615c88b02aaabad54138362f47d5641d07826e9a4bfbd6a1749` |
| label         | `models/layoutformerpp/configs/training/rico25_label.yaml`         | `1b16d07f3095dd67bdf381abc0b2215ac8cf145a39ad9551f21d9782fd350620` |
| label_size    | `models/layoutformerpp/configs/training/rico25_label_size.yaml`    | `85d404d8aa9e6a99e06cfb7b56495bfaf10f248f46c0c807dd72f46ca8344c0e` |
| relation      | `models/layoutformerpp/configs/training/rico25_relation.yaml`      | `5de5d45d5d9983f98145ea328da1b1b57750100e5e3a7e5ef454e68283f74710` |
| refinement    | `models/layoutformerpp/configs/training/rico25_refinement.yaml`    | `eaa3c301ef1f7b4951c7064a25e10dbfb638c25b05bd9defbbebc53b714caa54` |
| completion    | `models/layoutformerpp/configs/training/rico25_completion.yaml`    | `071c5abb14b267c72a5574fccfa85d916311ad5eafaa0c15deae8c5de23ff9c8` |

The PubLayNet S5 runs used the same recorded dependency inventory as RICO25. Their six configs match the hashes in the run manifests:

| Family        | Checked-in config                                                     | Config SHA-256, equal to run manifests                             |
| ------------- | --------------------------------------------------------------------- | ------------------------------------------------------------------ |
| unconditional | `models/layoutformerpp/configs/training/publaynet_unconditional.yaml` | `7987c2d3ec2a51cae692b4df952a9fe93e59b49107ca4b5628d294375a5a66ff` |
| label         | `models/layoutformerpp/configs/training/publaynet_label.yaml`         | `eb894893bec4db7360834423526dbc6c2dd36888b5f798cdbe4ad4f715176eb7` |
| label_size    | `models/layoutformerpp/configs/training/publaynet_label_size.yaml`    | `4e3a404d9e2ff5579c65d272eea8e7de3de34ec9e150cb6b596a7782d13483eb` |
| relation      | `models/layoutformerpp/configs/training/publaynet_relation.yaml`      | `bec3d4e340dc8ebf2c3ee585ceb6586e8a29250e5f1a9117a1a301bbd2665edd` |
| refinement    | `models/layoutformerpp/configs/training/publaynet_refinement.yaml`    | `18e270aac3612f0e05e7aeb8b431d9d44693639637f551df638b9ed375344d3c` |
| completion    | `models/layoutformerpp/configs/training/publaynet_completion.yaml`    | `e7fd9ab67d0dd782e222dfe33ea2b839eeace6d736090473ca83d3db6a0ba9ca` |

The S5 manifest records the six config hashes; its path and SHA-256 appear below. The parity manifest lists the six family artifacts and their SHA-256 values.

## Reproduction Results

RICO25 meets `s5-practical-reproduction` for all six families, with intersecting ranges for all 48 comparisons across training seeds 0–2. PubLayNet meets it for all six families. For `label`, overlap ranges missed across seeds 0–2; its one-pair seed-3 rule was fixed before launch, and all seven ranges intersect across seeds 0–3. For `label_size`, mIoU ranges missed across seeds 0–2; its one-pair seed-3 rule was fixed before launch, and all seven ranges intersect across seeds 0–3. The other four families have all seven ranges intersecting across seeds 0–2. Both datasets use evaluation seed 500 on the full TEST split. RICO25 results use the [package source commit](https://github.com/creative-graphic-design/design-generators/commit/7EA6A89A0F24283626B31BC8DA2D9150F527B763). Current-source staged S0–S4 checks pass.

| Dataset                 | System           | Status                      | Seed scope                   | Primary metrics                 | Loss evidence   | Artifact summary                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| ----------------------- | ---------------- | --------------------------- | ---------------------------- | ------------------------------- | --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| RICO25 label            | vendor + package | `s5-practical-reproduction` | training 0–2; evaluation 500 | eight metrics; ranges intersect | not used for S5 | `.cache/layoutformerpp/s5/posthoc-parity/reconstructed-20261104/manifest.json`                                                                                                                                                                                                                                                                                                                                                                   |
| RICO25 label-size       | vendor + package | `s5-practical-reproduction` | training 0–2; evaluation 500 | eight metrics; ranges intersect | not used for S5 | `.cache/layoutformerpp/s5/posthoc-parity/reconstructed-20261104/manifest.json`                                                                                                                                                                                                                                                                                                                                                                   |
| RICO25 relation         | vendor + package | `s5-practical-reproduction` | training 0–2; evaluation 500 | eight metrics; ranges intersect | not used for S5 | `.cache/layoutformerpp/s5/posthoc-parity/reconstructed-20261104/manifest.json`                                                                                                                                                                                                                                                                                                                                                                   |
| RICO25 refinement       | vendor + package | `s5-practical-reproduction` | training 0–2; evaluation 500 | eight metrics; ranges intersect | not used for S5 | `.cache/layoutformerpp/s5/posthoc-parity/reconstructed-20261104/manifest.json`                                                                                                                                                                                                                                                                                                                                                                   |
| RICO25 completion       | vendor + package | `s5-practical-reproduction` | training 0–2; evaluation 500 | eight metrics; ranges intersect | not used for S5 | `.cache/layoutformerpp/s5/posthoc-parity/reconstructed-20261104/manifest.json`                                                                                                                                                                                                                                                                                                                                                                   |
| RICO25 unconditional    | vendor + package | `s5-practical-reproduction` | training 0–2; evaluation 500 | eight metrics; ranges intersect | not used for S5 | `.cache/layoutformerpp/s5/posthoc-parity/reconstructed-20261104/manifest.json`                                                                                                                                                                                                                                                                                                                                                                   |
| PubLayNet label         | vendor + package | `s5-practical-reproduction` | training 0–3; evaluation 500 | seven metrics; ranges intersect | not used for S5 | original: `.cache/layoutformerpp/s5/publaynet-campaign-20261123/label/seed-{0,1,2,3}/original/vendor-output/gen_t/s5/` (original implementation checkout); package seeds 0–2: `.cache/layoutformerpp/s5/package-full-test-eval-20261205T173932+0900/label/seed-{0,1,2}/vendor-output/gen_t/s5/`; seed 3: `.cache/layoutformerpp/s5/publaynet-campaign-20261123/label/seed-3/package-evaluation/run-20261212T124142+0900/vendor-output/gen_t/s5/` |
| PubLayNet label-size    | vendor + package | `s5-practical-reproduction` | training 0–3; evaluation 500 | seven metrics; ranges intersect | not used for S5 | original: `.cache/layoutformerpp/s5/publaynet-campaign-20261123/label_size/seed-{0,1,2,3}/original/vendor-output/gen_ts/s5/`; package seeds 0–2: `package-full-test-eval-20261219T101642Z/label_size/seed-{0,1,2}/vendor-output/gen_ts/s5/`; seed 3: `label-size-b-seed3-resume-20261223T115945+0900-package-evaluation/vendor-output/gen_ts/s5/`                                                                                                |
| PubLayNet relation      | vendor + package | `s5-practical-reproduction` | training 0–2; evaluation 500 | seven metrics; ranges intersect | not used for S5 | original seeds 0–1: `.cache/layoutformerpp/s5/publaynet-campaign-20261123/relation/seed-{0,1}/original/vendor-output/gen_r/s5/` (original implementation checkout); seed 2: same relative path in the seed-2 checkout; package: `package-full-test-eval-20261219T101642Z/relation/seed-{0,1,2}/vendor-output/gen_r/s5/` in the separate evaluation output folder                                                                                 |
| PubLayNet refinement    | vendor + package | `s5-practical-reproduction` | training 0–2; evaluation 500 | seven metrics; ranges intersect | not used for S5 | original: `.cache/layoutformerpp/s5/publaynet-campaign-20261123/refinement/seed-{0,1,2}/original/vendor-output/refinement/s5/`; package: `package-full-test-eval-20261219T101642Z/refinement/seed-{0,1,2}/vendor-output/refinement/s5/` in the separate evaluation output folder                                                                                                                                                                 |
| PubLayNet completion    | vendor + package | `s5-practical-reproduction` | training 0–2; evaluation 500 | seven metrics; ranges intersect | not used for S5 | original: `.cache/layoutformerpp/s5/attempts/release-restarts-20261202T183545/completion/seed-{0,1,2}/original/vendor-output/completion/s5/`; package: `package-full-test-eval-20261219T101642Z/completion/seed-{0,1,2}/vendor-output/completion/s5/` in the separate evaluation output folder                                                                                                                                                   |
| PubLayNet unconditional | vendor + package | `s5-practical-reproduction` | training 0–2; evaluation 500 | seven metrics; ranges intersect | not used for S5 | original: `.cache/layoutformerpp/s5/publaynet-campaign-20261123/unconditional/seed-{0,1,2}/original/vendor-output/ugen/s5/` (original implementation checkout); package: `.cache/layoutformerpp/s5/package-full-test-eval-20261205T173932+0900/unconditional/seed-{0,1,2}/vendor-output/ugen/s5/`                                                                                                                                                |

The original implementation checkout is the repository copy used for original runs. Each `.cache` path is relative to the repository checkout that contains its run files. Evaluation-folder paths are relative to the separate output root containing completed package evaluations. The seed-2 checkout is the repository copy containing relation seed 2. For future reruns, place new artifacts under `.cache/layoutformerpp/s5/publaynet/<family>/` in the selected repository checkout.

### Comparison Scope

The staged evaluator is the LayoutFormer++ training parity harness. It compares both systems on the train and validation loader paths for the approved processed dataset inputs. Full-run checkpoint selection and evaluation metrics appear below.

| Dataset                 | System | Evaluator               | Test split           | Checkpoint-selection rule | Sample count                          |
| ----------------------- | ------ | ----------------------- | -------------------- | ------------------------- | ------------------------------------- |
| RICO25 label            | both   | training parity harness | train and validation | not applicable            | `2` train plus `2` validation batches |
| RICO25 label-size       | both   | training parity harness | train and validation | not applicable            | `2` train plus `2` validation batches |
| RICO25 relation         | both   | training parity harness | train and validation | not applicable            | `2` train plus `2` validation batches |
| RICO25 refinement       | both   | training parity harness | train and validation | not applicable            | `2` train plus `2` validation batches |
| RICO25 completion       | both   | training parity harness | train and validation | not applicable            | `2` train plus `2` validation batches |
| RICO25 unconditional    | both   | training parity harness | train and validation | not applicable            | `2` train plus `2` validation batches |
| PubLayNet label         | both   | training parity harness | train and validation | not applicable            | `2` train plus `2` validation batches |
| PubLayNet label-size    | both   | training parity harness | train and validation | not applicable            | `2` train plus `2` validation batches |
| PubLayNet relation      | both   | training parity harness | train and validation | not applicable            | `2` train plus `2` validation batches |
| PubLayNet refinement    | both   | training parity harness | train and validation | not applicable            | `2` train plus `2` validation batches |
| PubLayNet completion    | both   | training parity harness | train and validation | not applicable            | `2` train plus `2` validation batches |
| PubLayNet unconditional | both   | training parity harness | train and validation | not applicable            | `2` train plus `2` validation batches |

### S5 Full-Run Evaluation Scope

The S5 evaluator is the vendor `main.py` entry point. Run `python main.py --dataset rico --tasks <family evaluator task> --test --eval_seed 500 --eval_ckpt_tag s5` with each family's resolved arguments from its evaluation record.

| Dataset                 | System           | Evaluator                                                                                                                                | Test split     | Checkpoint-selection rule                                                      | Sample count               |
| ----------------------- | ---------------- | ---------------------------------------------------------------------------------------------------------------------------------------- | -------------- | ------------------------------------------------------------------------------ | -------------------------- |
| RICO25                  | vendor + package | `vendor/ms-layout-generation/LayoutFormer++/src/main.py`                                                                                 | `rico/test`    | package: minimum aggregate `val_loss` checkpoint; vendor: `best_epoch` pointer | 3,729 per evaluation       |
| PubLayNet label         | both             | `(cd vendor/ms-layout-generation/LayoutFormer++/src && bash scripts/publaynet_gen_t.sh test "$DATA_ROOT" "$OUTPUT_DIR" basic 1 s5)`      | PubLayNet TEST | package: minimum aggregate `val_loss` checkpoint; vendor: `best_epoch` pointer | 10,998 per evaluation seed |
| PubLayNet label_size    | both             | `(cd vendor/ms-layout-generation/LayoutFormer++/src && bash scripts/publaynet_gen_ts.sh test "$DATA_ROOT" "$OUTPUT_DIR" basic 1 s5)`     | PubLayNet TEST | package: minimum aggregate `val_loss` checkpoint; vendor: `best_epoch` pointer | 10,998 per evaluation seed |
| PubLayNet relation      | both             | `(cd vendor/ms-layout-generation/LayoutFormer++/src && bash scripts/publaynet_gen_r.sh test "$DATA_ROOT" "$OUTPUT_DIR" basic 1 s5)`      | PubLayNet TEST | package: minimum aggregate `val_loss` checkpoint; vendor: `best_epoch` pointer | 10,998 per evaluation seed |
| PubLayNet refinement    | both             | `(cd vendor/ms-layout-generation/LayoutFormer++/src && bash scripts/publaynet_refinement.sh test "$DATA_ROOT" "$OUTPUT_DIR" basic 1 s5)` | PubLayNet TEST | package: minimum aggregate `val_loss` checkpoint; vendor: `best_epoch` pointer | 10,998 per evaluation seed |
| PubLayNet completion    | both             | `(cd vendor/ms-layout-generation/LayoutFormer++/src && bash scripts/publaynet_completion.sh test "$DATA_ROOT" "$OUTPUT_DIR" basic 1 s5)` | PubLayNet TEST | package: minimum aggregate `val_loss` checkpoint; vendor: `best_epoch` pointer | 10,998 per evaluation seed |
| PubLayNet unconditional | both             | `(cd vendor/ms-layout-generation/LayoutFormer++/src && bash scripts/publaynet_ugen.sh test "$DATA_ROOT" "$OUTPUT_DIR" basic 1 s5)`       | PubLayNet TEST | package: minimum aggregate `val_loss` checkpoint; vendor: `best_epoch` pointer | 10,998 per evaluation seed |

Evaluation-path parity compares both paths using the same training-seed-0 vendor checkpoint, resolved family settings, evaluation seed 500, and RICO25 TEST inputs. Its manifest records the source revisions, input hashes, and six family artifacts.

| File                                                                                  | SHA-256                                                            |
| ------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| `.cache/layoutformerpp/s5/posthoc-parity/recheck-2ulp-20261105T071700Z/manifest.json` | `f59a023a30b4d4776929ef2d137f8abc8ae5247cb476e328e461aa734ee17042` |

### S5 Evaluation-Path Parity

Both paths use the same seed-0 vendor checkpoint, resolved family settings, evaluation seed 500, and all 3,729 RICO25 TEST layouts. The package calls public `LayoutFormerPPPipeline.from_pretrained` with published decoding defaults; the runner does not rebuild or pass vendor constraint logic. Original predictions use the [pinned Microsoft evaluator commit](https://github.com/microsoft/LayoutGeneration/commit/1498ff300710b4fc204aece537582d37ca447fc7), and package predictions use the [pipeline source commit](https://github.com/creative-graphic-design/design-generators/commit/704ef10a2c16255538a7a2bf84fe36d3f54256a1). The comparison runner uses the [saved-output runner commit](https://github.com/creative-graphic-design/design-generators/commit/489726b9d1ac748c453d9a5894bdac3e89cec9e6); it compares saved predictions and metrics without rerunning inference or the original evaluator.

Predictions match bitwise for all six families. Metrics match bitwise for four families. The `label_size` mIoU values `0.49364049868866455` and `0.49364049868866466` differ by `1.1102230246251565e-16`, exactly 2 ULP at 0.49. The `refinement` mIoU values `0.7643045336663307` and `0.7643045336663308` differ by `1.1102230246251565e-16`, 1 ULP at that magnitude. Both pass the 2-ULP rule; every other metric is bitwise equal. An out-of-bounds (OOB) count is the number of predicted boxes outside the original input frame.

| Family        | Prediction commits (vendor / package)                                                   | Comparison runner commit                   | Predictions bitwise equal | Metrics bitwise equal | Metrics accepted | Metric difference (package − original)                                                                                                                                | OOB original/package | Parity artifact and SHA-256                                                                                                                                            |
| ------------- | --------------------------------------------------------------------------------------- | ------------------------------------------ | ------------------------- | --------------------- | ---------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| unconditional | `1498ff300710b4fc204aece537582d37ca447fc7` / `704ef10a2c16255538a7a2bf84fe36d3f54256a1` | `489726b9d1ac748c453d9a5894bdac3e89cec9e6` | true                      | true                  | yes              | all eight metrics bitwise equal                                                                                                                                       | 9/9                  | `.cache/layoutformerpp/s5/posthoc-parity/recheck-2ulp-20261105T071700Z/unconditional/parity.json` (`3ac5cb7dc24eb31b075f20737cc710948a7fb1cdcb3c607750766fcd1d5741ab`) |
| label         | `1498ff300710b4fc204aece537582d37ca447fc7` / `704ef10a2c16255538a7a2bf84fe36d3f54256a1` | `489726b9d1ac748c453d9a5894bdac3e89cec9e6` | true                      | true                  | yes              | all eight metrics bitwise equal                                                                                                                                       | 14/14                | `.cache/layoutformerpp/s5/posthoc-parity/recheck-2ulp-20261105T071700Z/label/parity.json` (`20f2d43c8a1189ea663061cf6bcd40b0851f0ea90bc65ba940ec38c624c6cc36`)         |
| label_size    | `1498ff300710b4fc204aece537582d37ca447fc7` / `704ef10a2c16255538a7a2bf84fe36d3f54256a1` | `489726b9d1ac748c453d9a5894bdac3e89cec9e6` | true                      | false                 | yes              | mIoU original `0.49364049868866455`; package `0.49364049868866466`; delta and absolute difference `1.1102230246251565e-16` (2 ULP); other seven metrics bitwise equal | 155/155              | `.cache/layoutformerpp/s5/posthoc-parity/recheck-2ulp-20261105T071700Z/label_size/parity.json` (`f474a7f87470dbe5e20c6fb2b49db1c5f1a1e4c06f406c12814d184814a6333b`)    |
| relation      | `1498ff300710b4fc204aece537582d37ca447fc7` / `704ef10a2c16255538a7a2bf84fe36d3f54256a1` | `489726b9d1ac748c453d9a5894bdac3e89cec9e6` | true                      | true                  | yes              | all eight metrics bitwise equal                                                                                                                                       | 533/533              | `.cache/layoutformerpp/s5/posthoc-parity/recheck-2ulp-20261105T071700Z/relation/parity.json` (`d48fe7e29fb8867df55b6512e0a54c6c365e09f377866fee245793a1e1e395e9`)      |
| refinement    | `1498ff300710b4fc204aece537582d37ca447fc7` / `704ef10a2c16255538a7a2bf84fe36d3f54256a1` | `489726b9d1ac748c453d9a5894bdac3e89cec9e6` | true                      | false                 | yes              | mIoU original `0.7643045336663307`; package `0.7643045336663308`; delta and absolute difference `1.1102230246251565e-16` (1 ULP); other seven metrics bitwise equal   | 60/60                | `.cache/layoutformerpp/s5/posthoc-parity/recheck-2ulp-20261105T071700Z/refinement/parity.json` (`6f7220e76d92940e56824e49fea4afdb2be8ad521e6f350208f3d726c829927c`)    |
| completion    | `1498ff300710b4fc204aece537582d37ca447fc7` / `704ef10a2c16255538a7a2bf84fe36d3f54256a1` | `489726b9d1ac748c453d9a5894bdac3e89cec9e6` | true                      | true                  | yes              | all eight metrics bitwise equal                                                                                                                                       | 38/38                | `.cache/layoutformerpp/s5/posthoc-parity/recheck-2ulp-20261105T071700Z/completion/parity.json` (`6d0c35497539be935a4ca861666298939e45b3d3d96c3cbc1f0694a3ffff20df`)    |

The runner records original and package values, package-minus-original delta, absolute difference, and comparison case for every metric. Predictions must be bitwise equal. Each metric passes when the binary64 values are equal or `abs(package - original) <= 2 * math.ulp(max(abs(package), abs(original)))`; a larger difference fails.

### RICO25 three-seed S5 metrics

Each value is the mean ± sample standard deviation across training seeds 0–2 for evaluation seed 500. The verdict uses unpaired, unrounded min/max range intersection for each metric; Δ/σ uses pooled sample standard deviation and is report-only. Means and sample standard deviations are rounded to six decimals, Δ/σ to three decimals; `not defined` means pooled sample standard deviation is zero.

| Family        | Metric         | Vendor mean ± SD      | Package mean ± SD     | Ranges intersect | Δ/σ (report-only) |
| ------------- | -------------- | --------------------- | --------------------- | ---------------- | ----------------- |
| unconditional | alignment      | 0.000604 ± 0.000671   | 0.000298 ± 0.000037   | yes              | -0.643            |
| unconditional | bbox_acc       | 0.000000 ± 0.000000   | 0.000000 ± 0.000000   | yes              | not defined       |
| unconditional | fid            | 71.377748 ± 20.709848 | 57.189807 ± 10.754078 | yes              | -0.860            |
| unconditional | label_acc      | 0.000000 ± 0.000000   | 0.000000 ± 0.000000   | yes              | not defined       |
| unconditional | mIoU           | 0.773253 ± 0.034851   | 0.747503 ± 0.022345   | yes              | -0.880            |
| unconditional | new_overlap    | 0.530536 ± 0.031699   | 0.568032 ± 0.072011   | yes              | 0.674             |
| unconditional | overlap        | 0.686729 ± 0.032002   | 0.715415 ± 0.089252   | yes              | 0.428             |
| unconditional | violation_rate | 0.000000 ± 0.000000   | 0.000000 ± 0.000000   | yes              | not defined       |
| label         | alignment      | 0.001116 ± 0.000865   | 0.000536 ± 0.000317   | yes              | -0.891            |
| label         | bbox_acc       | 0.292289 ± 0.004505   | 0.294989 ± 0.001814   | yes              | 0.786             |
| label         | fid            | 21.797342 ± 2.331120  | 19.561880 ± 1.480448  | yes              | -1.145            |
| label         | label_acc      | 1.000000 ± 0.000000   | 1.000000 ± 0.000000   | yes              | not defined       |
| label         | mIoU           | 0.365724 ± 0.001597   | 0.366942 ± 0.001320   | yes              | 0.832             |
| label         | new_overlap    | 0.833023 ± 0.058000   | 0.811227 ± 0.046869   | yes              | -0.413            |
| label         | overlap        | 0.985945 ± 0.063651   | 0.967414 ± 0.044961   | yes              | -0.336            |
| label         | violation_rate | 0.000000 ± 0.000000   | 0.000000 ± 0.000000   | yes              | not defined       |
| label_size    | alignment      | 0.001456 ± 0.000230   | 0.001260 ± 0.000080   | yes              | -1.138            |
| label_size    | bbox_acc       | 0.737945 ± 0.001245   | 0.735515 ± 0.004703   | yes              | -0.706            |
| label_size    | fid            | 3.200331 ± 0.493546   | 3.006926 ± 0.973540   | yes              | -0.251            |
| label_size    | label_acc      | 1.000000 ± 0.000000   | 1.000000 ± 0.000000   | yes              | not defined       |
| label_size    | mIoU           | 0.495399 ± 0.001675   | 0.493888 ± 0.006890   | yes              | -0.301            |
| label_size    | new_overlap    | 0.936665 ± 0.031662   | 0.893638 ± 0.052140   | yes              | -0.998            |
| label_size    | overlap        | 1.113906 ± 0.026794   | 1.071584 ± 0.054098   | yes              | -0.991            |
| label_size    | violation_rate | 0.000000 ± 0.000000   | 0.000000 ± 0.000000   | yes              | not defined       |
| relation      | alignment      | 0.001526 ± 0.000980   | 0.000429 ± 0.000033   | yes              | -1.582            |
| relation      | bbox_acc       | 0.289439 ± 0.003394   | 0.289777 ± 0.003326   | yes              | 0.101             |
| relation      | fid            | 16.359654 ± 0.716409  | 16.353267 ± 1.255906  | yes              | -0.006            |
| relation      | label_acc      | 1.000000 ± 0.000000   | 1.000000 ± 0.000000   | yes              | not defined       |
| relation      | mIoU           | 0.363895 ± 0.001220   | 0.361642 ± 0.001363   | yes              | -1.743            |
| relation      | new_overlap    | 0.728202 ± 0.020464   | 0.715350 ± 0.014839   | yes              | -0.719            |
| relation      | overlap        | 0.880878 ± 0.022663   | 0.870539 ± 0.016347   | yes              | -0.523            |
| relation      | violation_rate | 0.151051 ± 0.004617   | 0.151499 ± 0.001525   | yes              | 0.130             |
| refinement    | alignment      | 0.002061 ± 0.000026   | 0.002041 ± 0.000035   | yes              | -0.655            |
| refinement    | bbox_acc       | 0.598306 ± 0.008504   | 0.605102 ± 0.005645   | yes              | 0.942             |
| refinement    | fid            | 0.135199 ± 0.006722   | 0.111623 ± 0.017722   | yes              | -1.759            |
| refinement    | label_acc      | 1.000000 ± 0.000000   | 1.000000 ± 0.000000   | yes              | not defined       |
| refinement    | mIoU           | 0.772383 ± 0.008185   | 0.777226 ± 0.003134   | yes              | 0.781             |
| refinement    | new_overlap    | 0.508284 ± 0.004928   | 0.504018 ± 0.004595   | yes              | -0.895            |
| refinement    | overlap        | 0.679272 ± 0.003985   | 0.675939 ± 0.004127   | yes              | -0.821            |
| refinement    | violation_rate | 0.000000 ± 0.000000   | 0.000000 ± 0.000000   | yes              | not defined       |
| completion    | alignment      | 0.000777 ± 0.000707   | 0.000837 ± 0.000324   | yes              | 0.110             |
| completion    | bbox_acc       | 0.000000 ± 0.000000   | 0.000000 ± 0.000000   | yes              | not defined       |
| completion    | fid            | 36.215005 ± 18.767991 | 26.564235 ± 3.434770  | yes              | -0.715            |
| completion    | label_acc      | 0.000000 ± 0.000000   | 0.000000 ± 0.000000   | yes              | not defined       |
| completion    | mIoU           | 0.728138 ± 0.018269   | 0.707292 ± 0.024083   | yes              | -0.975            |
| completion    | new_overlap    | 0.576700 ± 0.034335   | 0.549157 ± 0.045742   | yes              | -0.681            |
| completion    | overlap        | 0.730054 ± 0.044647   | 0.720508 ± 0.066074   | yes              | -0.169            |
| completion    | violation_rate | 0.000000 ± 0.000000   | 0.000000 ± 0.000000   | yes              | not defined       |

### PubLayNet S5 metrics

Each value is the mean ± sample standard deviation across training seeds for evaluation seed 500. Means and sample standard deviations are rounded to nine decimal places; min–max endpoints are unrounded, and range intersections use the unrounded values. The PubLayNet evaluator reports seven metrics because it does not calculate `new_overlap`.

#### label (training seeds 0–3)

| Metric         |  Original mean ± sample SD |                           Original min–max range |   Package mean ± sample SD |                            Package min–max range | Ranges intersect |
| -------------- | -------------------------: | -----------------------------------------------: | -------------------------: | -----------------------------------------------: | ---------------- |
| bbox_acc       |  0.134353969 ± 0.001731150 |        [0.1320842057466507, 0.13612771034240723] |  0.134948976 ± 0.001434884 |        [0.13344207406044006, 0.1366247981786728] | yes              |
| label_acc      |  0.999999940 ± 0.000000000 |         [0.9999999403953552, 0.9999999403953552] |  0.999999940 ± 0.000000000 |         [0.9999999403953552, 0.9999999403953552] | yes              |
| fid            | 16.389068605 ± 0.991727557 |         [14.940714070961121, 17.065543289349534] | 16.348619297 ± 0.554421280 |          [15.637448855880422, 16.96868231556445] | yes              |
| mIoU           |  0.329860933 ± 0.002227265 |        [0.3273752904408436, 0.33192223189147774] |  0.331042730 ± 0.001963510 |        [0.32857893409719574, 0.3327243125720858] | yes              |
| alignment      |  0.000197376 ± 0.000022183 | [0.00018100784129860653, 0.00022831205421738773] |  0.000191011 ± 0.000035996 | [0.00015680875131355643, 0.00024096323060191405] | yes              |
| overlap        |  0.008692495 ± 0.001010450 |     [0.007325636911308214, 0.009487639551034467] |  0.009313417 ± 0.001168638 |      [0.007564594404106249, 0.00997540183120312] | yes              |
| violation_rate |  0.000000000 ± 0.000000000 |                                       [0.0, 0.0] |  0.000000000 ± 0.000000000 |                                       [0.0, 0.0] | yes              |

Across seeds 0–2, the original overlap range [0.008531671998167832, 0.009487639551034467] and package range [0.009786360406626138, 0.00997540183120312] did not intersect. One pre-registered original/package extension pair at seed 3 was added; across seeds 0–3, all seven metric ranges intersect.

#### unconditional (training seeds 0–2)

| Metric         |  Original mean ± sample SD |                          Original min–max range |   Package mean ± sample SD |                           Package min–max range | Ranges intersect |
| -------------- | -------------------------: | ----------------------------------------------: | -------------------------: | ----------------------------------------------: | ---------------- |
| bbox_acc       |  0.000000000 ± 0.000000000 |                                      [0.0, 0.0] |  0.000000000 ± 0.000000000 |                                      [0.0, 0.0] | yes              |
| label_acc      |  0.000000000 ± 0.000000000 |                                      [0.0, 0.0] |  0.000000000 ± 0.000000000 |                                      [0.0, 0.0] | yes              |
| fid            | 44.708657598 ± 0.832353269 |          [43.82306754699181, 45.47488679066228] | 44.410337609 ± 0.681313290 |        [43.844439917511494, 45.166580920855125] | yes              |
| mIoU           |  0.417964734 ± 0.003702483 |       [0.4147057633107009, 0.42199061550144956] |  0.418256636 ± 0.006062822 |      [0.41129651565787506, 0.42238889141798186] | yes              |
| alignment      |  0.000210395 ± 0.000017639 | [0.0001939422511271112, 0.00022901874884502188] |  0.000210988 ± 0.000014811 | [0.0001944479877581687, 0.00022302686829535456] | yes              |
| overlap        |  0.001210140 ± 0.000221977 |  [0.0010492928010098477, 0.0014633925912575449] |  0.001152145 ± 0.000118545 |  [0.0010318337493412152, 0.0012688403389669934] | yes              |
| violation_rate |  0.000000000 ± 0.000000000 |                                      [0.0, 0.0] |  0.000000000 ± 0.000000000 |                                      [0.0, 0.0] | yes              |

#### completion (training seeds 0–2)

| Metric         |  Original mean ± sample SD |                          Original min–max range |   Package mean ± sample SD |                           Package min–max range | Ranges intersect |
| -------------- | -------------------------: | ----------------------------------------------: | -------------------------: | ----------------------------------------------: | ---------------- |
| bbox_acc       |  0.000000000 ± 0.000000000 |                                      [0.0, 0.0] |  0.000000000 ± 0.000000000 |                                      [0.0, 0.0] | yes              |
| label_acc      |  0.000000000 ± 0.000000000 |                                      [0.0, 0.0] |  0.000000000 ± 0.000000000 |                                      [0.0, 0.0] | yes              |
| fid            | 10.854438901 ± 0.742147745 |         [10.200857830627058, 11.66123684587211] | 10.627685875 ± 0.884793063 |         [10.03356535568679, 11.644554699845514] | yes              |
| mIoU           |  0.467987073 ± 0.001411719 |        [0.466586638773805, 0.46940981293626044] |  0.469687708 ± 0.002449541 |      [0.46720511977043583, 0.47210280649250286] | yes              |
| alignment      |  0.000237147 ± 0.000011220 | [0.00022458051924079928, 0.0002461607029241472] |  0.000226528 ± 0.000006028 | [0.0002222192089054002, 0.00023341630565658928] | yes              |
| overlap        |  0.002291723 ± 0.000366473 |    [0.001993801695536539, 0.002700942151707709] |  0.002324994 ± 0.000102024 |  [0.0022075592668318413, 0.0023918085647959054] | yes              |
| violation_rate |  0.000000000 ± 0.000000000 |                                      [0.0, 0.0] |  0.000000000 ± 0.000000000 |                                      [0.0, 0.0] | yes              |

#### relation (training seeds 0–2)

| Metric         | Original mean ± sample SD |                           Original min–max range |  Package mean ± sample SD |                            Package min–max range | Ranges intersect |
| -------------- | ------------------------: | -----------------------------------------------: | ------------------------: | -----------------------------------------------: | ---------------- |
| bbox_acc       | 0.161743735 ± 0.005909410 |       [0.15648725628852844, 0.16814002394676208] | 0.162169104 ± 0.002980159 |       [0.15877261757850647, 0.16434615850448608] | yes              |
| label_acc      | 0.999999940 ± 0.000000000 |         [0.9999999403953552, 0.9999999403953552] | 0.999999940 ± 0.000000000 |         [0.9999999403953552, 0.9999999403953552] | yes              |
| fid            | 4.487021745 ± 0.592394337 |           [3.881488024170551, 5.065338484359245] | 4.490485371 ± 0.222882014 |           [4.3491463797196275, 4.74741774347234] | yes              |
| mIoU           | 0.367178931 ± 0.001980539 |         [0.36506455410271804, 0.368990833601055] | 0.365786237 ± 0.000831700 |       [0.36492110113677606, 0.36657988591105006] | yes              |
| alignment      | 0.000206220 ± 0.000029183 | [0.00017735546910197813, 0.00023571213891801862] | 0.000214848 ± 0.000018565 | [0.00019344493781702654, 0.00022658912027150724] | yes              |
| overlap        | 0.059354985 ± 0.000326740 |      [0.059121508505246424, 0.05972838500499987] | 0.060237512 ± 0.003279900 |      [0.056668743806220334, 0.06311992257245307] | yes              |
| violation_rate | 0.051926798 ± 0.003501169 |       [0.04791561955959587, 0.05436944122724591] | 0.054301455 ± 0.005110682 |     [0.048476504738387126, 0.058033405447142035] | yes              |

Each original and package relation evaluation exited with code 0. All six `results.pkl` files contain 10,998 rows with 10,998 unique layout names.

#### refinement (training seeds 0–2)

| Metric         | Original mean ± sample SD |                          Original min–max range |  Package mean ± sample SD |                           Package min–max range | Ranges intersect |
| -------------- | ------------------------: | ----------------------------------------------: | ------------------------: | ----------------------------------------------: | ---------------- |
| bbox_acc       | 0.644266367 ± 0.007860226 |        [0.6351916193962097, 0.6489446759223938] | 0.647664269 ± 0.002178727 |        [0.6458243727684021, 0.6500701308250427] | yes              |
| label_acc      | 0.999999940 ± 0.000000000 |        [0.9999999403953552, 0.9999999403953552] | 0.999999940 ± 0.000000000 |        [0.9999999403953552, 0.9999999403953552] | yes              |
| fid            | 0.090018178 ± 0.011004218 |      [0.08179917246684454, 0.10251986609409869] | 0.088398052 ± 0.008665404 |      [0.07978538962623816, 0.09711525115784525] | yes              |
| mIoU           | 0.779191088 ± 0.005368748 |        [0.7731048639511822, 0.7832549171170888] | 0.782655814 ± 0.002047741 |        [0.7806344006231267, 0.7847289051457098] | yes              |
| alignment      | 0.000242828 ± 0.000004091 | [0.00023915367559522904, 0.0002472358534543206] | 0.000248953 ± 0.000004704 | [0.0002448501412764635, 0.00025408737925013846] | yes              |
| overlap        | 0.002615393 ± 0.000470951 |    [0.002139603479990541, 0.003081352108308664] | 0.003590486 ± 0.002163138 |   [0.0021949548659808862, 0.006082279016122653] | yes              |
| violation_rate | 0.000000000 ± 0.000000000 |                                      [0.0, 0.0] | 0.000000000 ± 0.000000000 |                                      [0.0, 0.0] | yes              |

#### label_size (training seeds 0–3; one pre-registered extension)

| Metric         | Original mean ± sample SD |                           Original min–max range |  Package mean ± sample SD |                           Package min–max range | Ranges intersect |
| -------------- | ------------------------: | -----------------------------------------------: | ------------------------: | ----------------------------------------------: | ---------------- |
| bbox_acc       | 0.681319058 ± 0.000641316 |          [0.680802047252655, 0.6822524666786194] | 0.681272805 ± 0.000893584 |        [0.6803027987480164, 0.6822675466537476] | yes              |
| label_acc      | 0.999999940 ± 0.000000000 |         [0.9999999403953552, 0.9999999403953552] | 0.999999940 ± 0.000000000 |        [0.9999999403953552, 0.9999999403953552] | yes              |
| fid            | 0.798448045 ± 0.104786616 |          [0.6909247925621571, 0.940526240317638] | 0.777167056 ± 0.061090671 |        [0.6970382306657825, 0.8331994653937613] | yes              |
| mIoU           | 0.471595916 ± 0.000674126 |         [0.470859219392336, 0.47248727108034605] | 0.470679703 ± 0.001624743 |       [0.4688067313653282, 0.47274728614524697] | yes              |
| alignment      | 0.000237383 ± 0.000004138 | [0.00023166304949502113, 0.00024140381033615338] | 0.000239111 ± 0.000007435 | [0.0002314065068662876, 0.00024616675531235533] | yes              |
| overlap        | 0.034362553 ± 0.001993544 |      [0.032796899944889386, 0.03713154731190714] | 0.035038991 ± 0.001464519 |      [0.03320000983975216, 0.03678393745611053] | yes              |
| violation_rate | 0.000000000 ± 0.000000000 |                                       [0.0, 0.0] | 0.000000000 ± 0.000000000 |                                      [0.0, 0.0] | yes              |

Across seeds 0–2, the original mIoU range [0.470859219392336, 0.47248727108034605] and package range [0.4688067313653282, 0.4708247950694963] did not intersect. One seed-3 extension pair followed the pre-registered rule fixed before launch. Across seeds 0–3, all seven metric ranges intersect, so `label_size` meets `s5-practical-reproduction`. Both runs stopped on December 22, 2026, when storage ran out (original after epoch 101; package after epoch 124). They resumed from those checkpoints on December 23, 2026.

Run history shows which PubLayNet jobs began at epoch 0 and ran without interruption, which restarted from zero, and which continued from checkpoints. Label original and package seeds 0–3 ran uninterrupted from epoch 0. Unconditional original seeds 0–2 ran uninterrupted from epoch 0; package seeds 0–2 restarted from zero. Completion original seeds 0–2 restarted from zero; package seeds 0–2 continued from checkpoints at epochs 3, 106, and 105, respectively. Relation original and package seeds 0–2 ran uninterrupted from epoch 0, with no recorded restart. Refinement original seeds 0–2 and package seed 2 ran uninterrupted from epoch 0; package seeds 0 and 1 continued from checkpoints at epochs 20 and 3, respectively. Label_size seeds 0–2 ran uninterrupted from epoch 0; seed 3 continued from the original epoch-101 and package epoch-124 checkpoints.

## Regeneration Metadata

The source commit identifies the code used, and the dependency-inventory SHA-256 identifies the package versions used for each evidence set:

| Evidence set                                                             | Source commit SHA-1                        | Dependency inventory SHA-256                                       |
| ------------------------------------------------------------------------ | ------------------------------------------ | ------------------------------------------------------------------ |
| Staged S0–S4                                                             | `d443fff39ffde98fb6f53d4281ce0fd4b16bddee` | `7D05FC1E0D322BF2C6332B0DAB36A0C039EDAE90AD4507468B107C829047C9FB` |
| RICO25 S5                                                                | `7EA6A89A0F24283626B31BC8DA2D9150F527B763` | `7D05FC1E0D322BF2C6332B0DAB36A0C039EDAE90AD4507468B107C829047C9FB` |
| PubLayNet S5 original launcher: label, unconditional, relation seeds 0–1 | `0275181D890609F70463B02593603E8AB478477F` | `7D05FC1E0D322BF2C6332B0DAB36A0C039EDAE90AD4507468B107C829047C9FB` |
| PubLayNet S5 original launcher: other runs                               | `6671D4FCFCFA5E880A8EADCAB4CF6F39DFE1C348` | `7D05FC1E0D322BF2C6332B0DAB36A0C039EDAE90AD4507468B107C829047C9FB` |
| PubLayNet S5 package: label                                              | `E59552D04EE71DCCFBFD2DA1EF17537814F06595` | `7D05FC1E0D322BF2C6332B0DAB36A0C039EDAE90AD4507468B107C829047C9FB` |
| PubLayNet S5 package: other five families                                | `6671D4FCFCFA5E880A8EADCAB4CF6F39DFE1C348` | `7D05FC1E0D322BF2C6332B0DAB36A0C039EDAE90AD4507468B107C829047C9FB` |
| PubLayNet vendor evaluator                                               | `1498FF300710B4FC204AECE537582D37CA447FC7` | `7D05FC1E0D322BF2C6332B0DAB36A0C039EDAE90AD4507468B107C829047C9FB` |

The PubLayNet vendor evaluator source is [Microsoft LayoutGeneration at the recorded revision](https://github.com/microsoft/LayoutGeneration/commit/1498ff300710b4fc204aece537582d37ca447fc7). Recorded runs used one Tesla V100-SXM2-32GB per run. Each full-TEST result contains 10,998 unique layouts; evaluation uses seed 500 and checkpoint tag `s5`.

For reruns, keep each family and training seed's launch manifest, selected checkpoint, `metrics.pkl`, and `results.pkl` under `.cache/layoutformerpp/s5/publaynet/<family>/seed-<seed>/{original,package}/`. Generated tensors, checkpoints, and predictions remain outside git.

### RICO25 parity manifest digest

| Artifact                                                                       | Purpose                  | SHA-256 and verification                                                                                                                                                 |
| ------------------------------------------------------------------------------ | ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `.cache/layoutformerpp/s5/posthoc-parity/reconstructed-20261104/manifest.json` | S5 and parity provenance | `F62956B66DE9E55CE747C7B2F5F95C9B76B983FF0E4811D7C61F18CF736FA9D3`; verify with `sha256sum .cache/layoutformerpp/s5/posthoc-parity/reconstructed-20261104/manifest.json` |

The CUDA preflight runs a small matrix multiplication on the selected CUDA device and stops before parity if the check fails.

The runtime and campaign artifacts are cache-local and ignored; no generated tensors, checkpoints, images, downloaded datasets, or full-run artifacts belong in git.

## Training Commands

Set `LAYOUTFORMERPP_AUDIT_VENV=<your audit venv>` to the selected audited interpreter directory before the campaign command.

```bash
CUDA_VISIBLE_DEVICES=<device> PARITY_REQUIRE=1 LAYOUTFORMERPP_PARITY_DATA_ROOT=<your data root> "$LAYOUTFORMERPP_AUDIT_VENV/bin/python" models/layoutformerpp/scripts/run_training_parity_campaign.py --attempt "$LAYOUTFORMERPP_ATTEMPT" # Start the campaign.
```

Set `LAYOUTFORMERPP_ATTEMPT` to a new name before running the campaign. The runner refuses to overwrite an existing attempt directory.

Before a new S5 training run, complete S0–S4 and evaluation-path parity. The package owner sets the training-compute scope based on datasets, task families, training seeds, and available GPU budget, then records it in [Issue 265](https://github.com/creative-graphic-design/design-generators/issues/265). Run one family and one seed per command, using a new attempt directory for each run.

```bash
FAMILY=label; TRAINING_SEED=0; ATTEMPT=example-s5-attempt; CUDA_VISIBLE_DEVICES=<device> LAYOUTFORMERPP_PARITY_DATA_ROOT=<your data root> uv run --package layoutformerpp --extra training traingen fit --config "models/layoutformerpp/configs/training/rico25_${FAMILY}.yaml" --trainer.devices=1 --seed_everything=false --data.seed="$TRAINING_SEED" --trainer.default_root_dir=".cache/layoutformerpp/s5/current/runs/${ATTEMPT}/package-rico25_${FAMILY}-seed${TRAINING_SEED}"
```

For a new PubLayNet S5 run, complete S0–S4 and evaluation-path parity first. The tracked launcher runs the original training and test phases or the package training and checkpoint export, and records the family config and seed; it accepts training seeds 0–2. Set `PACKAGE_ENV` to the audited training environment and `LAYOUTFORMERPP_DATA_ROOT_ENV_FILE` to a local file containing the approved processed data root. Launch one family, seed, and system at a time.

All four seed-3 runs, original and package for `label` and `label_size`, used `launch_track.py` with uncommitted local changes. The changes accepted seed 3, allowed the launcher file to be the only tracked change, and preserved extra launch-manifest fields. They left the generated training and test commands unchanged. The committed launcher accepts seeds 0–2 only. To rerun seed 3, extend the launcher's seed check on a local branch and commit it; the launcher requires a clean tracked tree. Set `FAMILY` to `label` or `label_size`, and `TRAINING_SEED` to `3`, in the commands below.
Run the original implementation through the launcher: it passes the training seed through a generated Python shim to the vendor bootstrap, while the vendor script alone chooses a random seed. The interrupted `label_size` seed-3 runs continued with the launcher's `--resume` and `--durable-root` options.

```bash
FAMILY=relation; TRAINING_SEED=0; CAMPAIGN_ROOT=.cache/layoutformerpp/s5/publaynet/example; PACKAGE_ENV=<your audited training environment>; LAYOUTFORMERPP_DATA_ROOT_ENV_FILE=<your data-root env file>; PHYSICAL_GPU_INDEX=<selected physical GPU index>
CAMPAIGN_ROOT="$CAMPAIGN_ROOT" PACKAGE_ENV="$PACKAGE_ENV" LAYOUTFORMERPP_DATA_ROOT_ENV_FILE="$LAYOUTFORMERPP_DATA_ROOT_ENV_FILE" "$PACKAGE_ENV/bin/python" models/layoutformerpp/scripts/publaynet_s5/launch_track.py "$CAMPAIGN_ROOT" "$FAMILY" "$TRAINING_SEED" original "$PHYSICAL_GPU_INDEX"
CAMPAIGN_ROOT="$CAMPAIGN_ROOT" PACKAGE_ENV="$PACKAGE_ENV" LAYOUTFORMERPP_DATA_ROOT_ENV_FILE="$LAYOUTFORMERPP_DATA_ROOT_ENV_FILE" "$PACKAGE_ENV/bin/python" models/layoutformerpp/scripts/publaynet_s5/launch_track.py "$CAMPAIGN_ROOT" "$FAMILY" "$TRAINING_SEED" package "$PHYSICAL_GPU_INDEX"
```

Evaluate a trained checkpoint with the vendor evaluator and its resolved family settings.

```bash
"$LAYOUTFORMERPP_AUDIT_VENV/bin/python" vendor/ms-layout-generation/LayoutFormer++/src/main.py --dataset rico --tasks <family evaluator task> --test --eval_seed 500 --eval_ckpt_tag s5
```

For PubLayNet, set `DATA_ROOT` to the approved processed data root and `OUTPUT_DIR` to the directory containing the selected `s5` checkpoint. Choose the family-specific wrapper from the S5 Evaluation Scope table; each wrapper uses evaluation seed 500 and checkpoint tag `s5`.

```bash
FAMILY=relation; EVALUATOR=publaynet_gen_r.sh; DATA_ROOT="$LAYOUTFORMERPP_PARITY_DATA_ROOT"; OUTPUT_DIR=".cache/layoutformerpp/s5/publaynet/${FAMILY}/seed-0/package/vendor-output"; (cd vendor/ms-layout-generation/LayoutFormer++/src && bash "scripts/${EVALUATOR}" test "$DATA_ROOT" "$OUTPUT_DIR" basic 1 s5)
```

Run evaluation-path parity for one family with training-seed 0. The runner loads each system's resolved settings and evaluation environment from its S5 record, checks the three processed-split hashes before vendor dataset code, and writes a new cache-local record.

```bash
FAMILY=label; PARITY_OUTPUT=.cache/layoutformerpp/s5/posthoc-parity/new-attempt/${FAMILY}; CUDA_VISIBLE_DEVICES=<device> "$LAYOUTFORMERPP_AUDIT_VENV/bin/python" models/layoutformerpp/tests/vendor_parity/run_evaluation_path_parity.py --mode orchestrate --vendor-src vendor/ms-layout-generation/LayoutFormer++/src --data-root "$LAYOUTFORMERPP_PARITY_DATA_ROOT" --family "$FAMILY" --seed 0 --output "$PARITY_OUTPUT" # Run the selected family's comparison.
```

RICO25 full-run reproduction is complete for the six families above. Any future RICO25 run requires complete S0–S4 evidence and evaluation-path parity; the package owner records its compute scope in [Issue 265](https://github.com/creative-graphic-design/design-generators/issues/265). PubLayNet full-run evaluation uses the family wrapper, evaluation seed 500, and all 10,998 TEST layouts.

Relative callback `dirpath` values resolve under `trainer.default_root_dir`; give each seed a distinct root. Durable resume is opt-in. The launcher sets `CAMPAIGN_ROOT`, `LAYOUTFORMERPP_CHECKPOINT_IDENTITY`, and `LAYOUTFORMERPP_LAUNCH_MANIFEST`. It also sets `LAYOUTFORMERPP_DURABLE_ROOT` and `LAYOUTFORMERPP_DURABLE_TRACK_RELATIVE`. Set the identity's absolute checkpoint path to the callback path resolved from that seed's root. The fit command above needs none of the durable settings.
