---
icon: lucide/dumbbell
tags:
  - Training
  - Reproducibility
  - RADM
---

# RADM Training

RADM CGL-Dataset V2 S5 is `s5-practical-reproduction` for both systems: all five primary metrics pass the declared comparison rule. The comparison covers training seeds 1–3 and one evaluation per training seed, using the same evaluation seed. The result is practical reproduction without bitwise parity. See [the training design](https://github.com/creative-graphic-design/design-generators/issues/261) for scope and [CGL-Dataset V2 S5 Comparison Results](#cgl-dataset-v2-s5-comparison-results) for values and decisions.

## Result at a glance

The original RADM mapper derives text-feature filenames from the visible image path, so use a dot-free data-root path to keep valid text features reachable. The CGL-Dataset V2 S5 comparison passes all five primary metrics under the declared rule; see [CGL-Dataset V2 S5 Comparison Results](#cgl-dataset-v2-s5-comparison-results).

Text features were present for 39,921 of 60,548 CGL-Dataset V2 training samples; 20,627 samples (about 34%) had no feature file. Test features were present for 995 of 1,035 samples. Both arms handled missing features identically by zero-filling and fully masking them, so original-vs-package parity is unaffected. Comparison with the paper is conditional because the coverage used in its experiments is unknown ([issue #544](https://github.com/creative-graphic-design/design-generators/issues/544); [JD-GenX/RADM#7](https://github.com/JD-GenX/RADM/issues/7)).

The current package evaluator reads CGL test features. `test_package_checkpoint_evaluator_reads_test_text_features` (`models/radm/tests/vendor_parity/test_s5_evaluation_end_to_end.py#L225`; vendor_parity, not run by default) verifies this. `test_vendor_evaluator_command_uses_absolute_visible_data_root` (`models/radm/tests/vendor_parity/test_s5_evaluation_end_to_end.py#L251`; vendor_parity, not run by default) checks the vendor command. It sets `DATASETS.TEXT_FEATURE_PATH` to the visible root's `text_features` directory.

## Install

Run commands from the repository root. Keep generated data, logs, checkpoints, converted local pipelines, and evaluation artifacts under `.cache/radm/`.

```bash
uv sync --package radm --extra training
```

Install the `vendor` extra only for original-code parity checks.

```bash
uv sync --package radm --extra training --extra vendor
```

## Data

The CGL-Dataset V2 S5 comparison uses the RADM authors' release distributed as `RADM_dataset.tar.gz`. The public [CGLDatasetV2 loader][cgl-dataset-v2-loader] names `creative-graphic-design/CGL-Dataset-v2` and downloads that archive.

[cgl-dataset-v2-loader]: https://github.com/creative-graphic-design/huggingface-datasets/blob/4f0ce401c81320d96c87d588ae9b6b569635494e/datasets/CGLDatasetV2/CGLDatasetV2.py#L48-L73

The release archive and extracted dataset have the same data-tree digest under the launcher's algorithm; its SHA-256 is listed in the Checksum Reference table. The source contains 60,548 annotated training images (60,561 image files and 39,921 text-feature files) and 1,035 test images (995 text rows and feature files).

The archive may be stored under `.cache/radm/data/cgl/` with source annotations, images, and text features. For original-code runs, pass a dot-free visible path string to the dataset root; a dot-free symlink alias is valid even when its target contains `.cache`, and the alias must not be resolved before it reaches the vendor mapper. The S5 launcher rejects any data-root component containing a dot. For images that genuinely have no feature file, training uses the vendor's all-padding zero-feature fallback. Package and original-code runs use the source five-label order and the released four-output-class configuration.

The visible alias behavior is checked by `test_dot_free_data_root_makes_relative_alias_absolute_without_resolving` (`models/radm/tests/test_training_data_paths.py#L177`). `test_dot_free_data_root_rejects_dotted_components` (`models/radm/tests/test_training_data_paths.py#L197`) rejects dotted components. Both arms receive the same absolute alias, checked by `test_s5_launcher_builds_same_absolute_data_root_for_both_arms` (`models/radm/tests/test_training_data_paths.py#L227`).

For a missing feature file, the package returns all-zero features with an all-padding mask. `test_missing_text_features_use_zero_features_and_padding_mask` (`models/radm/tests/test_training_data_paths.py#L207`) checks the CPU fallback values, mask, and shapes. The real mapper comparison returns `fallback_equal` in the S4 result. Separately, `test_s4_radm_loader_stream_parity` (`models/radm/tests/vendor_parity/test_s4_radm_loader_stream.py#L693`; vendor_parity, not run by default) checks the full loader stream. The five-label vocabulary and four output classes are checked by `test_s0_effective_config_exposes_four_class_five_label_discrepancy` (`models/radm/tests/test_training_s0_contracts.py#L331`).

Training RoI inputs scale normalized boxes before casting to float32. `test_training_rois_match_vendor_scale_then_float32_order` (`models/radm/tests/test_training_surfaces.py#L422`) checks the order.

| Dataset        | Source                                                                                        | Config or path                                                                 |
| -------------- | --------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| CGL-Dataset V2 | RADM authors' `RADM_dataset.tar.gz` release ([loader][cgl-dataset-v2-loader])                 | `.cache/radm/data/cgl/`                                                        |
| CGL-v2         | `creative-graphic-design/CGL-Dataset-v2`; separate config, not run in S5; license unconfirmed | `.cache/radm/data/cgl-v2/` and `models/radm/configs/training/radm_cgl_v2.yaml` |

## Configs

| Config                       | Dataset        | Seed mode               | Purpose                                                           |
| ---------------------------- | -------------- | ----------------------- | ----------------------------------------------------------------- |
| `effective_radm_config.yaml` | CGL and CGL-v2 | captured static state   | Effective model, optimizer, scheduler, sampler, and input record. |
| `radm_cgl.yaml`              | CGL-Dataset V2 | package training recipe | Full CGL training configuration used for S5.                      |
| `radm_cgl_v2.yaml`           | CGL-v2         | package default         | Separate CGL-v2 configuration; no S5 result is claimed.           |
| `radm_s0_deterministic.yaml` | CGL fixture    | parity seed             | Initialized-state wiring.                                         |
| `radm_smoke.yaml`            | CGL fixture    | deterministic           | Package-local smoke and configuration checks.                     |

The pipeline save/load test checks that the reloaded pipeline returns a valid layout-output schema: `test_pipeline_save_pretrained_round_trip` (`models/radm/tests/test_pipeline.py#L56`). The denoiser save/load test checks that `sample_step` survives the round trip: `test_denoiser_save_pretrained_round_trips_sample_step` (`models/radm/tests/test_pipeline.py#L66`).

### Backbone initialization

The CGL and CGL-v2 training recipes select Detectron2's converted torchvision ImageNet R-50 artifact at the [stable public URL](https://dl.fbaipublicfiles.com/detectron2/ImageNetPretrained/torchvision/R-50.pkl); its SHA-256 is checked before loading. The official [Detectron2 conversion script](https://github.com/facebookresearch/detectron2/blob/main/tools/convert-torchvision-to-d2.py) names `resnet50-19c8e357.pth` as its source and maps the torchvision checkpoint into Detectron2 keys, so the matching torchvision ImageNet V1 tensors are equivalent after that key conversion. The current torchvision `DEFAULT` alias is V2; the distinct Detectron2 `ImageNetPretrained/MSRA/R-50.pkl` artifact uses the MSRA/Caffe weights. Neither is a substitute for the pinned torchvision artifact. The official [TorchVision ResNet-50 weights page](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html) documents the V1/V2 distinction. The [Detectron2 Model Zoo](https://github.com/facebookresearch/detectron2/blob/main/MODEL_ZOO.md#imagenet-pretrained-models) lists the artifact under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), which requires attribution and ShareAlike when redistributing the weights or adaptations; package training downloads it into the local cache and does not commit or republish it. The package maps all `265` ResNet body tensors to package keys and leaves FPN initialization unchanged. RGB input uses pixel mean `[123.675, 116.280, 103.530]` and standard deviation `[58.395, 57.120, 57.375]`, with `STRIDE_IN_1X1=False`, matching the torchvision conversion convention. The default cache path is `.cache/radm/weights/R-50.pkl`; select another path with `model.init_args.pretrained_backbone_weights`.

The converted ResNet body tensors are checked by `test_s0_training_module_initializes_backbone_from_converted_r50`. See `models/radm/tests/vendor_parity/test_radm_pretrained_backbone.py#L45` (vendor_parity, not run by default). FPN initialization preservation is checked by `test_load_pretrained_r50_maps_resnet_and_keeps_fpn_initialization` (`models/radm/tests/test_pretrained.py#L69`).

## Scheduler and recipe notes

The effective recipe uses AdamW with learning rate `2.5e-5`, weight decay `1e-4`, batch size `16`, full-model gradient clipping at `1.0`, warmup factor `0.01` for `1,000` optimizer steps, milestones `150,000` and `220,000`, maximum `250,000` optimizer steps, `1,000` diffusion timesteps, `SNR_SCALE=2.0`, `SAMPLE_STEP=1`, `100` proposals, six repeated heads, and FP32 arithmetic. The package optimizer owns clipping: Lightning keeps `gradient_clip_val=0.0`, and the optimizer runs the automatic-optimization closure before clipping the current full-model gradient once.

The effective-config check covers the optimizer, learning rate, weight decay, clip norm, warmup iterations, milestones, maximum iteration count, batch size, and worker count. `test_s0_effective_config_captures_optimizer_scheduler_and_sampler_state` (`models/radm/tests/test_training_s0_contracts.py#L352`) verifies these fields. `test_s0_optimizer_is_the_only_gradient_clipping_owner` (`models/radm/tests/test_training_s0_contracts.py#L199`) checks that the optimizer owns clipping.

The current Lightning clipping path is checked by `test_lightning_optimizer_clips_current_step_gradient` (`models/radm/tests/test_training_gradient_clipping.py#L89`).

The scheduler is checked at optimizer-step cadence. `test_optimizer_scheduler_parity_and_training_module_paths` (`models/radm/tests/test_training_surfaces.py#L347`) checks the interval. The timestep sampler is checked in the fixed-batch and multi-batch traces. `test_s1_radm_fixed_batch_pre_optimizer_parity` compares source and package timestep tensors (`models/radm/tests/vendor_parity/test_s1_radm_training.py#L1796`; vendor_parity, not run by default). The multi-batch `test_s3_radm_deterministic_multi_batch_parity` records per-step RNG states, not sampled timestep values. `models/radm/tests/vendor_parity/test_s1_radm_training.py#L2216` is vendor_parity, not run by default. EMA and AMP do not apply to the recorded loop. The parity configuration uses `num_workers=0`.

`test_s0_radm_topology` (`models/radm/tests/vendor_parity/test_s0_radm_topology.py#L174`; vendor_parity, not run by default) compares EMA and AMP runtime state with the reference.

The S0 topology test verifies that text encoding fields are derived from the selected mapper, with class-mapping and derived-output guards active. The topology run recorded 23 passed against the [original RADM code at revision](https://github.com/JD-GenX/RADM/tree/413f87a45760ceac5635b6a08c8047f86478acf5). The current topology gate is `test_s0_radm_topology` (`models/radm/tests/vendor_parity/test_s0_radm_topology.py#L174`). The fixed-head initializer test is `test_s0_radm_init_scheme_matches_vendor` (`models/radm/tests/vendor_parity/test_s0_radm_topology.py#L223`). It compares 445 mapped parameter rows with zero mismatches. Every package/vendor row uses the same initializer scheme and arguments. The head fix uses the vendor `xavier_uniform*`, focal-prior, GRAM/final-layer, and time-MLP initialization calls at the same construction point and in the same order.

The pre-S5 lockstep gate requires equal initial state, aligned RNG and batches, matching step-1 forward and loss surfaces, and a passing step-1 gradient tolerance. Natural long-run comparisons are report-only. The [issue 261 lockstep amendment](https://github.com/creative-graphic-design/design-generators/issues/261#issuecomment-5318097501) defines this criterion.

Production CGL uses `trainer.deterministic: false`; deterministic controls remain enabled for the parity lockstep. Package throughput over updates 301–341 is `1.500405` seconds per update, above the [GPU-bound criterion](https://github.com/creative-graphic-design/design-generators/blob/main/docs/training-reproduction.md#gpu-placement). Package S5 seeds 1–3 use the GPU-bound deviation (see [recipe amendment](https://github.com/creative-graphic-design/design-generators/issues/261#issuecomment-6675591463)).

The production config behavior is checked by `test_s0_cgl_production_config_disables_deterministic_algorithms` (`models/radm/tests/test_training_s0_contracts.py#L55`).

The CGL S5 result uses the range-overlap rule for five primary metrics: `R_ove`, `R_ali`, `R_und`, `R_occ`, and `R_com`. A metric passes when the original and package three-seed ranges overlap and their means differ by no more than twice the pooled sample standard deviation. All five metrics must pass; otherwise, the result is `CHECK`. Both systems are `s5-practical-reproduction` without bitwise parity.

The [comparison amendment](https://github.com/creative-graphic-design/design-generators/issues/261#issuecomment-6840240139) explains the range-overlap rule used for this comparison.

### Pre-launch gates

- The [source commit](https://github.com/creative-graphic-design/design-generators/commit/4e5c31d44052ae0f8f682c073ba6ab9d940be503) passes the pre-launch checks with a shared dot-free data-root path. `test_s5_launcher_writes_manifest_before_training` (`models/radm/tests/test_training_data_paths.py#L452`) checks that the manifest contains source revisions and resolved paths for `radm`, `laygen`, `posgen`, `traingen`, and `traingen_parity`, all inside the checkout, before training starts.
- The launch manifest contains runtime versions, CUDA and GPU details, worker and thread counts, data-root hashes, text-feature counts, artifact hashes, and launch time. Evaluator commands use absolute environment paths; the validation record contains evaluator checkout commit and working-tree status.
- The [evaluation-path prerequisite](https://github.com/creative-graphic-design/design-generators/blob/main/docs/training-reproduction.md#evaluation-path-parity-prerequisite) requires per-system prediction counts and a manifest reference to the artifact path and SHA-256. The S5 report and manifests do not contain those fields; the current launcher rejects a missing evaluation-path artifact, as `test_s5_launcher_requires_evaluation_path_parity_artifact` (`models/radm/tests/test_training_data_paths.py#L1082`) verifies. The saved predictions contain 4,511 predictions per system and 2 out-of-bounds boxes in 2 images per system, measured in the original input frame.
- The tracked `sitecustomize.py` restores `PIL.Image.LINEAR` before Detectron2 imports it for original-code training and evaluation. `test_original_arm_manifest_records_the_tracked_compatibility_module` (`models/radm/tests/test_training_data_paths.py#L315`) checks the module setup.
- Regular member tests exclude modules marked `vendor_parity`. The regular suite covers CPU regressions for automatic-optimization clipping, configuration round-trip, and RoI layout.

## Seed policy

S0–S4 fixtures use the parity seed and are not training-seed or evaluation-seed results.

The package and vendor use uniform shuffles with the same sampler behavior, and S4 regression tests cover aspect-ratio grouping. `test_s4_radm_loader_stream_parity` (`models/radm/tests/vendor_parity/test_s4_radm_loader_stream.py#L693`; vendor_parity, not run by default) checks package/vendor loader-stream parity. `test_s0_training_sampler_matches_seeded_grouped_full_batches` (`models/radm/tests/test_training_s0_contracts.py#L823`) checks the package's seeded aspect-ratio batch sampler. The CGL S5 comparison uses three training seeds per system and one evaluation per training seed, with matching training and evaluation seeds. All five primary metrics pass the range-overlap and twice-pooled-sample-standard-deviation rule.

## Validation stages

| Stage | Scope                                                                                                                                                    | Purpose                                                                                                                                                                                                    |
| ----- | -------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| S0    | Static configuration and initialized package/reference state                                                                                             | Asserted gate over the S0 test population. The CGL backbone test verifies that all `265` ResNet body tensors exactly match the converted torchvision checkpoint. FPN initialization remains package-owned. |
| S1    | One source-generated `64x64` RGB batch with two labeled boxes, two `768-D` feature rows, and six fixture tensors                                         | Asserted gate over the named batch and surfaces; all recorded pre-optimizer comparisons passed with no first divergence.                                                                                   |
| S2    | One optimizer step covering loss, gradients, clipped gradients, parameters, optimizer state, learning rates, and scheduler state                         | Asserted gate over the named step under the recorded S2 tolerance; no first divergence.                                                                                                                    |
| S3    | `300` synchronized real-CGL lockstep steps with text, plus three matched production runs of `1,500` updates per arm using `trainer.deterministic: false` | PASS for the current text-conditioned lockstep and loss envelope.                                                                                                                                          |
| S4    | Mapper and train/test text-feature checks across `3,784` full training batches containing `60,544` images                                                | PASS for current train/test feature and mask parity.                                                                                                                                                       |
| S5    | Three package and three original `250,000`-step CGL-Dataset V2 runs from source commit `4e5c31d44052ae0f8f682c073ba6ab9d940be503`                        | Both systems pass all five primary metrics under the accepted rule; see [CGL-Dataset V2 S5 Comparison Results](#cgl-dataset-v2-s5-comparison-results).                                                     |

## Stage evidence

For every real-CGL parity command below, set `RADM_S4_DATA_ROOT="$RADM_CGL_DATA_ROOT"` where `RADM_CGL_DATA_ROOT` is the visible dot-free path string passed to both arms. A symlink alias may point into `.cache`; do not resolve it before it reaches the vendor. The current records use an NVIDIA A100-SXM4-80GB, Torch `2.8.0+cu128`, torchvision `0.23.0+cu128`, Detectron2 `0.6`, and CUDA `12.8`.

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

### S5 launch manifests

| Arm      | Training seed | Manifest                                                              | SHA-256                                                            |
| -------- | ------------: | --------------------------------------------------------------------- | ------------------------------------------------------------------ |
| package  |             1 | `.cache/radm/s5/cgl/production-4e5c31d/package-seed-1/manifest.json`  | `f92fb3f77f05639187538fe4d8f239e2196b338056e0689d56c78ea58d40f690` |
| package  |             2 | `.cache/radm/s5/cgl/production-4e5c31d/package-seed-2/manifest.json`  | `d89ae03c20721b430edebee39dac72e735284dc1e2437172e8198987f7764bce` |
| package  |             3 | `.cache/radm/s5/cgl/production-4e5c31d/package-seed-3/manifest.json`  | `c4251f60880b9dcb82c94fe2a1dd5933f6faa38351cbc5dc07bf2db8262deb7c` |
| original |             1 | `.cache/radm/s5/cgl/production-4e5c31d/original-seed-1/manifest.json` | `c66a862e6f835a3d04581e7b4496886d1027d2000d8760ee34dad873f1c3e9df` |
| original |             2 | `.cache/radm/s5/cgl/production-4e5c31d/original-seed-2/manifest.json` | `dfbc118a27c348fc4cab811b201dba019a7458ecb68f086dd7fb7d34ceb402b9` |
| original |             3 | `.cache/radm/s5/cgl/production-4e5c31d/original-seed-3/manifest.json` | `325bb2a78cfa2aeea268977b3f09e840b36e782bd4d02f83751121d6b9d33b31` |

The table reports per-window loss ratios for data without text features. Those values do not pass the current text-conditioned S3 gate. Original seed medians were `12.812211`, `13.244657`, and `13.722355`; package medians were `14.361951`, `14.498386`, and `14.253334`.

| Seed | Steps 0–499 | Steps 500–999 | Steps 1000–1499 | Package seed median | Vendor seed median |
| ---- | ----------: | ------------: | --------------: | ------------------: | -----------------: |
| 1    |    0.978101 |      1.042902 |        1.055591 |           14.361951 |          13.722355 |
| 2    |    1.004259 |      1.070608 |        1.057021 |           14.498386 |          13.244657 |
| 3    |    0.972847 |      1.058110 |        1.055414 |           14.253334 |          12.812211 |

S1, S2, and fixture-level S3 lockstep gates copy vendor state into the package model and drive steps manually; they do not exercise the production data path. Current S4 compares text features and masks for train and test, with nonzero valid features in both splits.

## Reproduction results

The current text-conditioned CGL S5 comparison requires effective full-model gradient clipping under Lightning automatic optimization.

Current S3, S4, and evaluation-path parity checks pass. The six CGL-Dataset V2 S5 comparisons for seeds 1–3 pass all five primary metrics under the declared rule. CGL-Dataset V2 S5 status is `s5-practical-reproduction`; see [CGL-Dataset V2 S5 Comparison Results](#cgl-dataset-v2-s5-comparison-results). The separate CGL-v2 configuration remains outside the planned S5 scope.

| Dataset        | System   | Status                                       | Seed scope                                                                                            | Primary metrics                                                                                                                                      | Loss evidence                                                             | Artifact summary                                                                                                                                                                                                                                                                              |
| -------------- | -------- | -------------------------------------------- | ----------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| CGL-Dataset V2 | original | `s5-practical-reproduction`                  | `training-seed n=3 (1, 2, 3)`; one evaluation per training seed; evaluation seed equals training seed | R_ove 0.086968 ± 0.001240; R_ali 0.005873 ± 0.000388; R_und 0.974431 ± 0.004154; R_occ 0.997424 ± 0.000558; R_com 8.068155 ± 0.315034; all five pass | Three-seed × 1,500-update production-path loss envelope passed before S5. | `.cache/radm/s5/cgl/production-4e5c31d/original-seed-{1,2,3}/manifest.json`; scoring: `.cache/radm/s5/cgl/production-4e5c31d/scoring/original-seed-{1,2,3}-vendor-metrics.json`; amendment: `https://github.com/creative-graphic-design/design-generators/issues/261#issuecomment-6840240139` |
| CGL-Dataset V2 | package  | `s5-practical-reproduction`                  | `training-seed n=3 (1, 2, 3)`; one evaluation per training seed; evaluation seed equals training seed | R_ove 0.084101 ± 0.004411; R_ali 0.006427 ± 0.000908; R_und 0.968488 ± 0.005203; R_occ 0.994847 ± 0.002952; R_com 8.106396 ± 0.061521; all five pass | Three-seed × 1,500-update production-path loss envelope passed before S5. | `.cache/radm/s5/cgl/production-4e5c31d/package-seed-{1,2,3}/manifest.json`; scoring: `.cache/radm/s5/cgl/production-4e5c31d/scoring/package-seed-{1,2,3}-vendor-metrics.json`; amendment: `https://github.com/creative-graphic-design/design-generators/issues/261#issuecomment-6840240139`   |
| CGL-v2         | original | `blocked (CGL-v2 outside approved S5 scope)` | not run                                                                                               | not measured                                                                                                                                         | Outside approved S5 scope.                                                | `.cache/radm/data/cgl-v2/`                                                                                                                                                                                                                                                                    |
| CGL-v2         | package  | `blocked (CGL-v2 outside approved S5 scope)` | not run                                                                                               | not measured                                                                                                                                         | Outside approved S5 scope.                                                | `models/radm/configs/training/radm_cgl_v2.yaml`                                                                                                                                                                                                                                               |

### CGL-Dataset V2 S5 Comparison Results

Each training seed contributes one final checkpoint and one evaluation, with evaluation seed equal to training seed. Both systems have status `s5-practical-reproduction`; all five primary metrics pass. Values are rounded to six decimals.

| System   | Training/evaluation seed |  `R_ove` |  `R_ali` |  `R_und` |  `R_occ` |  `R_com` |
| -------- | -----------------------: | -------: | -------: | -------: | -------: | -------: |
| original |                        1 | 0.088205 | 0.006318 | 0.979199 | 0.997101 | 8.431677 |
| original |                        2 | 0.085725 | 0.005686 | 0.971601 | 0.997101 | 7.874757 |
| original |                        3 | 0.086974 | 0.005614 | 0.972491 | 0.998068 | 7.898030 |
| package  |                        1 | 0.080616 | 0.007476 | 0.974486 | 0.994203 | 8.125959 |
| package  |                        2 | 0.089061 | 0.005892 | 0.965194 | 0.992271 | 8.037473 |
| package  |                        3 | 0.082627 | 0.005914 | 0.965782 | 0.998068 | 8.155757 |

| Primary metric | Original mean ± sample SD | Package mean ± sample SD | Absolute mean difference | Twice pooled sample SD | Ranges overlap | Decision |
| -------------- | ------------------------: | -----------------------: | -----------------------: | ---------------------: | -------------- | -------- |
| `R_ove`        |       0.086968 ± 0.001240 |      0.084101 ± 0.004411 |                 0.002866 |               0.006480 | Yes            | PASS     |
| `R_ali`        |       0.005873 ± 0.000388 |      0.006427 ± 0.000908 |                 0.000555 |               0.001397 | Yes            | PASS     |
| `R_und`        |       0.974431 ± 0.004154 |      0.968488 ± 0.005203 |                 0.005943 |               0.009415 | Yes            | PASS     |
| `R_occ`        |       0.997424 ± 0.000558 |      0.994847 ± 0.002952 |                 0.002576 |               0.004248 | Yes            | PASS     |
| `R_com`        |       8.068155 ± 0.315034 |      8.106396 ± 0.061521 |                 0.038242 |               0.453942 | Yes            | PASS     |

### Comparison with the paper

The paper reports Table 1 values with P-prefixed metric names. The S5 means below are copied from the preceding result table.

| Metric (paper direction) | Paper “Ours” | Original S5 mean ± sample SD | Package S5 mean ± sample SD |
| ------------------------ | -----------: | ---------------------------: | --------------------------: |
| `P_ove` / `R_ove` ↓      |        0.046 |          0.086968 ± 0.001240 |         0.084101 ± 0.004411 |
| `P_ali` / `R_ali` ↓      |        0.008 |          0.005873 ± 0.000388 |         0.006427 ± 0.000908 |
| `P_und` / `R_und` ↑      |        0.983 |          0.974431 ± 0.004154 |         0.968488 ± 0.005203 |
| `P_occ` / `R_occ` ↑      |        0.997 |          0.997424 ± 0.000558 |         0.994847 ± 0.002952 |
| `P_com` / `R_com` ↓      |       10.260 |          8.068155 ± 0.315034 |         8.106396 ± 0.061521 |

Released RADM settings differ from the paper's: 250,000 iterations and multi-scale 480–800 short-edge sizes ([1], [2]) versus 100 epochs, batch size 16, and images normalized to 384 × 600 ([3]).

[1]: https://github.com/JD-GenX/RADM/blob/413f87a45760ceac5635b6a08c8047f86478acf5/configs/radm.yaml
[2]: https://github.com/JD-GenX/RADM/blob/413f87a45760ceac5635b6a08c8047f86478acf5/configs/Base-RADM.yaml
[3]: https://arxiv.org/html/2306.09086v2#S5.SS1

Paper Table 1 calls P_com a composition-relevant measure; vendor `R_com` is the mean Sobel-gradient magnitude of text-region crops. Values and directions are from [Table 1](https://arxiv.org/html/2306.09086v2#S5.T1).

The S5 claim is parity with the original code, not with the paper's numbers.

### Comparison Scope

| Dataset        | System   | Evaluator                                                                                                                                        | Test split                | Checkpoint-selection rule                                                                   | Sample count                                                                                                                                                          |
| -------------- | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------- | ------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| CGL-Dataset V2 | original | End-of-training Detectron2 evaluation; saved predictions scored with `vendor/radm/metrics.py`                                                    | CGL-Dataset V2 test split | `model_final.pth` from each current original run                                            | `1,035` layouts per evaluation; one evaluation per training seed with evaluation seed equal to training seed; one inference step; class threshold `0.25`; NMS `0.15`. |
| CGL-Dataset V2 | package  | Forward replay: `models/radm/tests/vendor_parity/evaluate_radm_checkpoint.py --seed N --evaluation-seed N`; scored with `vendor/radm/metrics.py` | CGL-Dataset V2 test split | Top-k terminal `checkpoints/epoch=0-step=250000.ckpt` validated against its launch manifest | `1,035` layouts per evaluation; one evaluation per training seed with evaluation seed equal to training seed; one inference step; class threshold `0.25`; NMS `0.15`. |
| CGL-v2         | both     | Not run; separate config outside approved S5 scope                                                                                               | Not run; separate config  | Not run; separate config                                                                    | Not run; separate config                                                                                                                                              |

The CGL [`train_dataloader`](https://github.com/creative-graphic-design/design-generators/blob/e087ee2f596d59749a3f76fdb01bfb4acea4a984/models/radm/src/radm/training/datamodule.py#L171-L188) exposes `effective.max_iter` batches per epoch; the shipped recipe provides at least 250,000 batches, so its first scheduled validation occurs at the end of that epoch and Lightning's default `{epoch}-{step}` filename is `epoch=0-step=250000.ckpt`.

Evaluator commands built by the current launcher pass the training seed to both evaluators. `test_evaluator_command_names_the_terminal_checkpoint` (`models/radm/tests/test_training_data_paths.py#L269`) checks both seed arguments and the environment paths.

The original evaluator commands require the Pillow-compatibility `PYTHONPATH` under `vendor_compatibility.pythonpath_entry`. Metrics use the evaluation-seed scope named in the S5 comparison tables. The text-conditioned shared-weight check uses no test-time flip, fixed `800/1333` resizing, and original-input-frame boxes.

### Text-feature-absent diagnostic

These diagnostic predictions omit source text features, so they do not represent the current text-conditioned S5 comparison. Values are rounded to four decimal places, and each row names its evaluator.

| Seed | System   | Prediction evaluator                                                                       | Predictions | `R_ove` | `R_ali` | `R_und` | `R_occ` | `R_com` |
| ---- | -------- | ------------------------------------------------------------------------------------------ | ----------: | ------: | ------: | ------: | ------: | ------: |
| 1    | original | `models/radm/tests/vendor_parity/evaluate_radm_checkpoint.py::evaluate_package_checkpoint` |       4,635 |  0.0840 |  0.0056 |  0.9752 |  0.9990 |  7.9188 |
| 1    | package  | `models/radm/tests/vendor_parity/evaluate_radm_checkpoint.py::evaluate_package_checkpoint` |       5,867 |  0.0660 |  0.0073 |  0.9093 |  0.9990 |  8.3357 |
| 2    | original | `vendor/radm/train_net.py --eval-only --resume`                                            |       4,625 |  0.0869 |  0.0071 |  0.9783 |  0.9981 |  7.7286 |
| 2    | package  | `.cache/radm/s5/cgl/terminal-evaluation-driver.py`; metrics: `vendor/radm/metrics.py`      |       5,642 |  0.0740 |  0.0071 |  0.9157 |  1.0000 |  7.9484 |
| 3    | original | `vendor/radm/train_net.py --eval-only --resume`                                            |       4,643 |  0.0864 |  0.0062 |  0.9758 |  0.9981 |  7.5926 |
| 3    | package  | `.cache/radm/s5/cgl/terminal-evaluation-driver.py`; metrics: `vendor/radm/metrics.py`      |       5,784 |  0.0698 |  0.0070 |  0.9240 |  1.0000 |  8.0223 |

Without source text features, aggregate means ± sample standard deviations are `R_ove` `0.0857 ± 0.0015` versus `0.0700 ± 0.0040`, `R_ali` `0.0063 ± 0.0008` versus `0.0071 ± 0.0001`, `R_und` `0.9764 ± 0.0016` versus `0.9163 ± 0.0074`, `R_occ` `0.9984 ± 0.0006` versus `0.9997 ± 0.0006`, and `R_com` `7.7467 ± 0.1638` versus `8.1021 ± 0.2057` for original versus package. The headline shift is stated only for `R_ove`, `R_und`, and prediction count. `R_ali` and `R_occ` ranges overlap; `R_com` ranges do not. These report-only observations do not establish equivalence or non-equivalence for the current S5 comparison.

| Seed | System   | Canonical prediction file                                                                                                             | SHA-256                                                            | Count | Producing run                                                                           |
| ---- | -------- | ------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ | ----: | --------------------------------------------------------------------------------------- |
| 1    | original | `.cache/radm/s5/cgl/evaluation-check/cross-eval/seed-1/original-weights-package-v7/package-inference/coco_instances_results.json`     | `1f59d0ee55bedcdccff26749bbec7cc70fc08256bfdbbf401a5d099b8315dfdf` | 4,635 | `.cache/radm/s5/cgl/evaluation-check/cross-eval/seed-1/original-weights-package-v7`     |
| 1    | package  | `.cache/radm/s5/cgl/evaluation-check/cross-eval/seed-1/package-terminal-fixed/package-inference/coco_instances_results.json`          | `daa7a1f06b8a9b5a3ae7dac6eff3fe4417e25aaf4917c4674ebe666b13ed0441` | 5,867 | `.cache/radm/s5/cgl/evaluation-check/cross-eval/seed-1/package-terminal-fixed`          |
| 2    | original | `.cache/radm/s5/cgl/evaluation-check/cross-eval/seed-2/source-vendor-default/inference/coco_instances_results.json`                   | `7b541c6eb0e00f6d798eedfbea7e1bafd7e39fd3c467c33c84f76e68f7936d0f` | 4,625 | `.cache/radm/s5/cgl/evaluation-check/cross-eval/seed-2/source-vendor-default`           |
| 2    | package  | `.cache/radm/s5/cgl/evaluation-check/cross-eval/seed-2/package-terminal-vendor-default/package-inference/coco_instances_results.json` | `fa7e65f01ccbc3e796ecc46ca08d7eb9321af5e9617b9a17bb5a34c4c2b184ee` | 5,642 | `.cache/radm/s5/cgl/evaluation-check/cross-eval/seed-2/package-terminal-vendor-default` |
| 3    | original | `.cache/radm/s5/cgl/evaluation-check/cross-eval/seed-3/source-vendor-default/inference/coco_instances_results.json`                   | `fac4151b10f4517878db11b17006460866af885c392b27ae2949e6b78a542c7a` | 4,643 | `.cache/radm/s5/cgl/evaluation-check/cross-eval/seed-3/source-vendor-default`           |
| 3    | package  | `.cache/radm/s5/cgl/evaluation-check/cross-eval/seed-3/package-terminal-vendor-default/package-inference/coco_instances_results.json` | `a073441e682f175d6494f13138d0e6103187ae62a86ec83a384838ddd9c9df86` | 5,784 | `.cache/radm/s5/cgl/evaluation-check/cross-eval/seed-3/package-terminal-vendor-default` |

### Fixed-evaluator 2×2 check

Each cell compares its named prediction file through the fixed evaluator. Values are rounded to six decimal places here and to four decimal places in the diagnostic table above; the JSON artifact stores full parsed precision.

| Weights         | Evaluator               | Prediction file (SHA-256)                                                                                                                                                                              | Predictions |  `R_ove` |  `R_ali` |  `R_und` |  `R_occ` |  `R_com` |
| --------------- | ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------: | -------: | -------: | -------: | -------: | -------: |
| Original seed 1 | Vendor evaluator        | `.cache/radm/s5/cgl/evaluation-check/cross-eval/seed-1/source-current/inference/coco_instances_results.json` (`830e66c30c82d36c46a890387135ad51548274c0f9fb7e4871d4dea80af6ae3d`)                      |       4,635 | 0.083973 | 0.005604 | 0.975199 | 0.999034 | 7.918761 |
| Original seed 1 | Fixed package evaluator | `.cache/radm/s5/cgl/evaluation-check/cross-eval/seed-1/original-weights-package-v7/package-inference/coco_instances_results.json` (`1f59d0ee55bedcdccff26749bbec7cc70fc08256bfdbbf401a5d099b8315dfdf`) |       4,635 | 0.083973 | 0.005604 | 0.975199 | 0.999034 | 7.918761 |
| Package seed 1  | Vendor evaluator        | `.cache/radm/s5/cgl/evaluation-check/cross-eval/seed-1/package-weights-vendor/output/inference/coco_instances_results.json` (`9fc0b98cdb2fcd9f9bd9b303b88c325e6c98da4f7b7b1b6529297b01d999bb1e`)       |       5,867 | 0.065992 | 0.007271 | 0.909264 | 0.999034 | 8.335750 |
| Package seed 1  | Fixed package evaluator | `.cache/radm/s5/cgl/evaluation-check/cross-eval/seed-1/package-terminal-fixed/package-inference/coco_instances_results.json` (`daa7a1f06b8a9b5a3ae7dac6eff3fe4417e25aaf4917c4674ebe666b13ed0441`)      |       5,867 | 0.065992 | 0.007271 | 0.909264 | 0.999034 | 8.335750 |

### Reference behavior

The package matches the original behavior for target clipping, timestep dtype, bbox-delta expression, ROI layout, and head initialization. The corresponding source changes are recorded here:

| Behavior              | Source change                                                                                                          |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| Target clipping       | [Commit](https://github.com/creative-graphic-design/design-generators/commit/49544780e4cd98fd990fc03e08aec9108db5e2a6) |
| Timestep dtype        | [Commit](https://github.com/creative-graphic-design/design-generators/commit/d1d596db6fab41178a8d60d9bb98a16cb0ad18c5) |
| Bbox-delta expression | [Commit](https://github.com/creative-graphic-design/design-generators/commit/63837415c53d0b14eaaa2fb9c117f816895ebfc8) |
| ROI layout            | [Commit](https://github.com/creative-graphic-design/design-generators/commit/722bdd55fdeb9c9afbb489e84075a91eef666c30) |
| Head initialization   | [Commit](https://github.com/creative-graphic-design/design-generators/commit/41bfead59988cb953636043d9a0ef95de635d63f) |

The target path now performs post-transform clipping of XYXY target coordinates to the resized image bounds, mirroring Detectron2 `transform_instance_annotations` after `apply_box`. Resize-coordinate truncation is preserved. `test_s4_aligned_train_mapper_fixture_matches_vendor` pins it (`models/radm/tests/vendor_parity/test_s4_radm_loader_stream.py#L675`; vendor_parity, not run by default). The nested S4 stream gate, `test_s4_radm_loader_stream_parity`, pins it (`models/radm/tests/vendor_parity/test_s4_radm_loader_stream.py#L693`; vendor_parity, not run by default).

The time path now passes vendor `int64` timesteps directly into the time MLP. `test_time_embedding_keeps_vendor_integer_timestep_path` compares the fixed timestep batch bitwise with the vendor embedding. `models/radm/tests/vendor_parity/test_radm_parity.py#L207` is vendor_parity, not run by default.

The bbox-delta path now follows the vendor's indexed `0::4` extraction, pre-exponential `dw` and `dh` clamp, width/height multiplication, and indexed writes into a zero tensor. `test_box_delta_expression_matches_vendor_source` pins that output (`models/radm/tests/vendor_parity/test_radm_parity.py#L267`; vendor_parity, not run by default).

The ROI path now explicitly allocates the package `_roi_features` output contiguously and fills level-selected rows with `index_put_`. Its CPU contract is stride `[12544, 49, 7, 1]`. `test_roi_index_put_uses_contiguous_layout_for_training_and_inference` checks this layout (`models/radm/tests/test_training_s0_contracts.py#L507`).

The package stage0 level0 output-gradient is contiguous `[12544, 49, 7, 1]`, while the source tensor is channels-last `[12544, 1, 1792, 256]`. Exact-head S2 and the 300-step lockstep check backward and trajectory behavior.

The head path now applies the vendor `xavier_uniform_`, focal-prior, GRAM/final-layer, and time-MLP initialization schemes at construction. `test_s0_radm_init_scheme_matches_vendor` compares all `445` mapped rows. It fails closed on any mismatch (`models/radm/tests/vendor_parity/test_s0_radm_topology.py#L223`; vendor_parity, not run by default). These are package fixes.

The S1–S3 fixtures feed batches through the vendor `dataset_mapper`; they bypass the changed package mapper path, which the S4 full-stream comparison and mapper-oracle test exercise.

The package evaluator implementation is at the [source commit](https://github.com/creative-graphic-design/design-generators/commit/ba158e016ebe8fb510d75076254d0792cb313c75).

### Runtime

Use `"$RADM_REFERENCE_VENV/bin/python"` with Torch `2.8.0+cu128` and CUDA `12.8` for the reference checks.

## Regeneration Metadata

Artifact paths, source revisions, and SHA-256 values for these checks are listed in the Stage Evidence and result tables.

## Training commands

Run the staged parity checks with the audited CUDA runtime specified in the evidence table.

```bash
CUDA_VISIBLE_DEVICES=<device> RADM_REFERENCE_DEVICE=cuda PARITY_REQUIRE=1 UV_FROZEN=1 "$RADM_REFERENCE_VENV/bin/python" -m pytest models/radm/tests/vendor_parity -m "vendor_parity and training" -rs
```

Run both CGL S5 arms from the same source commit and dot-free data-root string. The launcher converts a relative path to an absolute path lexically, then passes that same path to either arm without resolving symlinks; a dot-free alias may point into `.cache`. Before training starts, it requires clean repository and vendor source trees, verifies that the checked-out RADM vendor commit matches the root gitlink, requires annotation-matched text features in both splits and an available CUDA device, and refuses an existing output directory. From this revision onward, it writes `manifest.json` before training with both source revisions, resolved source paths for all five workspace packages, the named evaluation-path parity artifact path and SHA-256, arm config and SHA-256, evaluator and terminal-checkpoint rules, runtime versions, CUDA/GPU and thread details, worker count, hashes for the data-root alias and target, per-split feature counts, the original-arm Pillow compatibility module and SHA-256, and a timezone-aware launch time. The evaluator checkout commit and working-tree status go in `validation.json`, not the launch manifest. The tracked `sitecustomize.py` restores `PIL.Image.LINEAR` before Detectron2 imports it in the original training and evaluation processes. Repeat for each training seed and use a new output directory for every arm/seed pair.

The source preflight is checked by `test_s5_source_tree_must_be_clean_and_vendor_must_match_gitlink` (`models/radm/tests/test_training_data_paths.py#L797`). The text-feature preflight is checked by `test_empty_text_feature_splits_fail_before_subprocess` (`models/radm/tests/test_training_data_paths.py#L1156`).

```bash
set -euo pipefail
export SOURCE_COMMIT="$(git rev-parse HEAD)"
# Replace both values with the artifact generated for this source commit.
EVALUATION_PATH_PARITY_ARTIFACT="/path/to/evaluation-path-parity.json"
EVALUATION_PATH_PARITY_ARTIFACT_SHA256="<sha256-of-evaluation-path-parity.json>"
test "$(shasum -a 256 "$EVALUATION_PATH_PARITY_ARTIFACT" | awk '{print $1}')" = "$EVALUATION_PATH_PARITY_ARTIFACT_SHA256"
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

Package terminal evaluation requires a `package` launch manifest whose training seed, config path and SHA-256, max steps, and checkpoint-rule path match the evaluated run. The manifest's `output_root` must equal the directory containing the manifest, and the resolved checkpoint must match the checkpoint-rule path with `global_step` `250,000`. `test_s5_launcher_writes_manifest_before_training` (`models/radm/tests/test_training_data_paths.py#L452`) covers manifest validation. `test_package_cgl_validation_only_selects_the_terminal_top_k_checkpoint` (`models/radm/tests/test_training_data_paths.py#L345`) checks top-k selection.

### Package checkpoint evaluation

Set the training seed and run directory for the package checkpoint. The evaluator requires the visible data-root alias in the manifest and verifies that the package resolves inside this checkout.

The launcher manifest contains resolved workspace package paths. Evaluator commands use absolute `PYTHONPATH` entries for the tracked Pillow compatibility module and workspace roots required by that arm. Evaluation writes the evaluator checkout commit, working-tree status, resolved package paths, and evaluation seed to `validation.json`, not the launch manifest. `test_s5_evaluator_writes_validation_record_to_output_dir` (`models/radm/tests/test_training_data_paths.py#L941`) checks output timing and evaluation seed.

```bash
set -euo pipefail
test -n "$RADM_REFERENCE_VENV"
test -n "$RADM_CGL_DATA_ROOT"
SEED=1
RUN_DIR=".cache/radm/s5/cgl/production-4e5c31d/package-seed-$SEED"
PYTHONPATH="$PWD/models/radm/scripts/vendor_compat:$PWD/models/radm/src:$PWD/lib/traingen/src:$PWD/lib/traingen-parity/src:$PWD/lib/laygen/src:$PWD/lib/posgen/src" "$RADM_REFERENCE_VENV/bin/python" models/radm/tests/vendor_parity/evaluate_radm_checkpoint.py --checkpoint "$RUN_DIR/checkpoints/epoch=0-step=250000.ckpt" --manifest "$RUN_DIR/manifest.json" --seed "$SEED" --data-root "$RADM_CGL_DATA_ROOT" --output-dir "$RUN_DIR/evaluation" --device cuda
```

## References and deviations

The package conversion is tracked by [issue 35](https://github.com/creative-graphic-design/design-generators/issues/35). [Issue 261](https://github.com/creative-graphic-design/design-generators/issues/261), [its lockstep amendment](https://github.com/creative-graphic-design/design-generators/issues/261#issuecomment-5318097501), and [its validation-target diagnostic](https://github.com/creative-graphic-design/design-generators/issues/261#issuecomment-5933760418) describe the training design and validation targets.

Current text-conditioned S3, S4, and evaluation-path evidence passes. The six CGL-Dataset V2 S5 comparisons for seeds 1–3 pass all five primary metrics under the declared rule. See [CGL-Dataset V2 S5 Comparison Results](#cgl-dataset-v2-s5-comparison-results) for scope and results.

### Checksum Reference

| File or artifact                                                                                     | SHA-256                                                            |
| ---------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| CGL-Dataset V2 extracted data tree                                                                   | `6ca8d9221f2c1a17a771036d480d74df71e908bd58a8f3ed3017ed4a2f1e4c15` |
| `.cache/radm/s5/cgl/prelaunch-4e5c31d/gpu-bound/seed-1-steps300-500.json`                            | `3b58a296b2f450a201272d7ab34cf494d5e568091a58c6ef00fd7a6f8e91a9e2` |
| `.cache/radm/s5/cgl/prelaunch-4e5c31d/logs/gpu-bound-seed1.log`                                      | `61ae87225c7a2bec62d050cd63e4c5f340aa9142fc106db097fc9b7dba5c06d5` |
| Package S3 trajectory, process 1                                                                     | `35709b4a11c16b5500a3f3174b0ea29c12380f850616b26c3724bc2fa434a1aa` |
| Package S3 trajectory, process 2                                                                     | `4c46ca94a6a797fb0704927143449d0a63058514c3bc5d8a9e20505b130c8494` |
| Vendor S3 trajectory, process 1                                                                      | `d8d7ee58f53e421ef2c18623d29c25383f40334b440ff63b3e4b465abe4c458f` |
| Vendor S3 trajectory, process 2                                                                      | `b2e7d378d9b4d48dbaff28a45969d748064132b5cfb23453b5f876884d2827c0` |
| Package S3 aggregate model state, first differing step                                               | `4f38663e7c9e109a4461bd8ad22f0f3e31a509d8254bb54e54b2708347a5c734` |
| Vendor S3 aggregate model state, first differing step                                                | `713d53f4154bd60d18032fa979fafb5f206bfcf9562c390ce725cdb1f6ca9172` |
| Package S3 final-state file                                                                          | `24e332d5b6ff3fa9d2fe6fe5cd5de23a922e55ec1fa2dd393e1df554c617de4d` |
| Vendor S3 final-state file                                                                           | `6ea906eb6320b19407d8148c6ef14e7699a53ac0525548fcd838c5af1752fdec` |
| `.cache/radm/full-run/cgl/evaluation-path-parity.json`                                               | `1cc7b4c2f2d5a5371c3469f27596710096ba364f6df6320ce9f35b35f05fd191` |
| `.cache/radm/s5/cgl/original-seed-1/model_final.pth`                                                 | `55aca7804d6e3472bbfb913867865f556481872de9fb5db63ac9ed46fa2d523d` |
| `.cache/radm/s5/cgl/evaluation-check/cross-eval/seed-1/original-weights-package/model_original.ckpt` | `fe3be66ef92edcbb25c51051eb1c005d442bda274b68c960161d5f0cb0281f1c` |
| `.cache/radm/s4/run-022-full-stream.json`                                                            | `75092fbc8a3f8679919f3cbae664235265eb1efdd83682e03f589eb7ae466314` |
