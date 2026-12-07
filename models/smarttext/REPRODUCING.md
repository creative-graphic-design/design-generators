# Reproducing SmartText

This guide reproduces SmartText agreement checks against the original implementation using three vendored demo images. It downloads the released checkpoints, generates references, converts weights, and runs parity and loading checks. All generated files stay under `.cache/smarttext/`.

## Prerequisites

| Step                | Availability and required inputs                  | Runtime and extras                            | Resources and evidence                                                           | Outputs                                     |
| ------------------- | ------------------------------------------------- | --------------------------------------------- | -------------------------------------------------------------------------------- | ------------------------------------------- |
| Get Assets          | Runnable                                          | `smarttext`; `download` extra                 | Network access; CPU; SHA-256 checks for both checkpoints                         | `.cache/smarttext/original/`                |
| Check Data          | Not applicable: no independent data check exists. | None                                          | Vendored demo images and font are consumed directly                              | None                                        |
| Generate References | Runnable                                          | `smarttext`; `vendor` extra                   | One CUDA device; deterministic algorithms, cuDNN and TF32 disabled, threads 1    | `.cache/smarttext/references/`              |
| Convert Checkpoints | Runnable                                          | `smarttext`; `convert` extra                  | SMT and BASNet checkpoints; CPU; strict conversion report                        | `.cache/smarttext/converted/smarttext-smt/` |
| Smoke-Test Loading  | Runnable                                          | `smarttext`                                   | CPU; synthetic inference checks bbox shape and id-to-label mapping               | Printed smoke-test result                   |
| Run Parity Checks   | Runnable                                          | `smarttext`; `vendor`; `pytest`; `pytest-cov` | Same CUDA device; BASNet and SmartText consumers over 3 images and 43 candidates | Parity results in the test output           |

Workflow order: Get Assets, Check Data, Generate References, Convert Checkpoints, Smoke-Test Loading, then Run Parity Checks.

Install `uv` and initialize the read-only SmartText source checkout and its submodules:

```bash
git submodule update --init vendor/smarttext
```

The pinned source revision is recorded by the repository submodule. The source provides demo images in `vendor/smarttext/test_data/SMT` and the `verdanab.ttf` font in `vendor/smarttext/test_data/Fonts`. The reference step runs the original Python consumer code through a package shim; the vendor tree remains unchanged. Review the [upstream SmartText README](https://github.com/intchous/SmartText/blob/master/README.md) before redistributing source code. The package [licensing note](https://github.com/creative-graphic-design/design-generators/blob/main/models/smarttext/README.md) flags review of upstream code and converted-weight redistribution.

The reference and parity wrappers take one GPU index or UUID as `GPU_ID` and set `CUDA_VISIBLE_DEVICES` themselves. Use the same device for both steps. Conversion and loading checks run on CPU.

## Get Assets

Download both released checkpoints and verify their SHA-256 hashes:

```bash
bash models/smarttext/reproduce/get-assets.sh
```

The command writes `.cache/smarttext/original/SMT.pth`, `.cache/smarttext/original/gdi-basnet.pth`, and `.cache/smarttext/original/manifest.json`; SHA-256 hashes for both checkpoints follow.

| File                                       | SHA-256                                                            |
| ------------------------------------------ | ------------------------------------------------------------------ |
| `.cache/smarttext/original/SMT.pth`        | `6449d9ba931ea5f6c4688c566ca9542626a5c9e453f732f3ef12345e61f3a85c` |
| `.cache/smarttext/original/gdi-basnet.pth` | `765035edb07d31207e12be8a692c04dbbff98703ebd33ee5dcc7b75219fe0140` |

## Check Data

Not applicable: the reference-generation command consumes the vendored demo images and font directly, with no separate data check.

## Generate References

The original RoI/RoD CUDA extensions do not build against the current PyTorch extension API. The reference command keeps `vendor/` read-only and imports the original Python code with the package's PyTorch RoI/RoD shim. The shim ports the vendor formulas. RoIAlign uses the scaled box lattice and bilinear interpolation. RoDAlign uses the whole-feature lattice and masks the inside of the scaled box. Both average variants apply the original 2x2 stride-1 pooling.

The command enables deterministic algorithms, disables TF32 and cuDNN, and fixes the KMeans seed and threadpool used by vendor `cal_best_color`. With cuDNN enabled, the first cross-process drift appears at the scorer's first ShuffleNetV2 convolution (`Feat_ext.feature3.0.0`) by a few float32 ULPs even with deterministic algorithms enabled. Compare reference and converted tensors on the same device because cross-device CPU/CUDA BASNet execution can introduce float32 drift around `6.8e-4`. Set `GPU_ID` to one available CUDA device index or UUID. This command generates references for three demo images.

```bash
bash models/smarttext/reproduce/generate-references.sh "$GPU_ID"
```

## Convert Checkpoints

Convert both original checkpoints into the package format on CPU:

```bash
bash models/smarttext/reproduce/convert-checkpoints.sh
```

The converted SmartText checkpoint is written to `.cache/smarttext/converted/smarttext-smt/`; the BASNet consumer checkpoint is stored alongside it for parity checks.

## Smoke-Test Loading

Load the converted SmartText checkpoint and verify its output interface on CPU:

```bash
bash models/smarttext/reproduce/smoke-test-loading.sh
```

The smoke test checks that the output bounding boxes have shape `(batch, 8, 4)` and that the id-to-label mapping is available.

## Run Parity Checks

Run SmartText consumer parity on the same GPU used to generate references. The suite checks the BASNet saliency consumer and downstream outputs for three images and 43 candidates: candidate JSON, scorer inputs and raw scores, selected indices, and text colors. Missing references fail the checks instead of being generated implicitly.

```bash
bash models/smarttext/reproduce/run-parity-checks.sh "$GPU_ID"
```

The recorded result is:

```text
case_count=3, candidate_total=43, saliency_max_abs_diff=0.0, scores_max_abs_diff=0.0, scorer_pixel_values_max_abs_diff=0.0, scorer_boxes_max_abs_diff=0.0, candidate_json_mismatches=0, selected_index_mismatches=0, text_color_mismatches=0.
```

## Results and Limitations

This workflow checks checkpoint loading and same-device agreement between the converted package and the original SmartText and BASNet consumers for the three vendored demo images. It does not establish training reproducibility or agreement on other devices, datasets, or runtime configurations. Small CPU/CUDA BASNet differences can occur as described above.
