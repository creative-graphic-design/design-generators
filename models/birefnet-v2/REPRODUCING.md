# Reproducing BiRefNet-V2 DIS5K

This guide converts the DINOv3-L DIS5K checkpoint and compares the converted model with the original inference implementation at the [pinned source revision](https://github.com/ZhengPeng7/BiRefNet-V2/tree/48156c6d3e6966f61755604aa681a423e2e68d49). The package commands use the repository workspace lock and require Python 3.11 or later. The source checkpoint is about 625 MB. The upstream code is MIT-licensed. The weights contain DINOv3-derived weights; DINOv3 License section 1(b)(i) permits redistribution only under that agreement with a copy of the license. See the [pinned upstream MIT license](https://github.com/ZhengPeng7/BiRefNet-V2/blob/48156c6d3e6966f61755604aa681a423e2e68d49/LICENSE) and the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md).

The converted model and processor use [`🤗transformers`](https://huggingface.co/docs/transformers/index) interfaces.

Run these steps in order: install the locked environment, fetch pinned assets, run checkpoint-free tests, generate deterministic inputs, convert and round-trip weights, and compare outputs. The `birefnet-v2` workspace dependency on `birefnet` provides the shared image-processor implementation; the V2 subclass keeps its serialized class name.

## Prerequisites

Run from the repository root in a Python 3.11 or later environment with `uv` installed. The first step regenerates the workspace lock and installs `birefnet-v2`, its `birefnet` workspace dependency, and the original-source inference dependencies. Colab CPU High-RAM is used for the recorded parity because it holds the reference and package models together.

| Step                | Availability and required inputs | Runtime and extras                                | Resources and evidence                                 | Outputs                                                        |
| ------------------- | -------------------------------- | ------------------------------------------------- | ------------------------------------------------------ | -------------------------------------------------------------- |
| Get Assets          | Runnable                         | CPU; `birefnet-v2` vendor extra                   | Pinned source commit and public DIS5K checkpoint       | `.cache/birefnet-v2/reference` and `.cache/birefnet-v2/source` |
| Check Data          | Runnable                         | Locked package development group and vendor extra | Checkpoint-free tests and coverage-free fixture checks | Passing package tests                                          |
| Generate References | Runnable                         | Locked package vendor extra                       | Fixed seed and deterministic geometry                  | Three reproducible RGB PNG inputs                              |
| Convert Checkpoints | Runnable                         | Locked package vendor extra                       | Strict key and shape validation; checkpoint SHA-256    | `transformers` model and processor files                       |
| Smoke-Test Loading  | Runnable                         | Locked package environment                        | Exact safetensors hash after save and reload           | Round-trip report                                              |
| Run Parity Checks   | Runnable                         | Locked package vendor extra; CPU High-RAM         | Reference and converted model, three generated inputs  | Per-input parity JSON                                          |

## Get Assets

Fetch the original implementation at the pinned commit and download the public DIS5K checkpoint. Then regenerate and check `uv.lock` before synchronizing the package environment.

```bash
bash models/birefnet-v2/reproduce/get-assets.sh
```

## Check Data

Run the checkpoint-free package suite in the locked development environment. The deterministic-input test verifies that repeated generation produces byte-identical image files.

```bash
bash models/birefnet-v2/reproduce/check-data.sh
```

## Generate References

Generate `subject.png`, `fine-edges.png`, and `clutter.png` from fixed geometry and NumPy seed `20261207`. No external image asset is used.

```bash
bash models/birefnet-v2/reproduce/generate-references.sh
```

## Convert Checkpoints

The converter checks the source checkpoint SHA-256, validates every model key and tensor shape, loads strictly, and writes `config.json`, `model.safetensors`, and `preprocessor_config.json`.

```bash
bash models/birefnet-v2/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

Load the converted checkpoint with `from_pretrained`, save it with `save_pretrained`, reload it, and require identical serialized weights.

```bash
bash models/birefnet-v2/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

Compare the pinned original implementation and converted package through the marked `tests/vendor_parity` pytest test on three 1024×1024 RGB inputs. The runner verifies the reference checkout revision and rejects tracked changes before importing it. The CPU parity runner enables PyTorch deterministic algorithms and uses one CPU thread for the measured protocol. `PARITY_REQUIRE=1` makes missing reference, checkpoint, converted model, or input assets fail instead of skip. The acceptance limits are a sigmoid-mask maximum absolute error of `1e-4` and thresholded pixel agreement of `99.99%`; the “Conversion, parity, and tests” section of the [BiRefNet-V2 implementation issue](https://github.com/creative-graphic-design/design-generators/issues/690) states these limits, which match the criterion in [BiRefNet's reproduction guide](https://github.com/creative-graphic-design/design-generators/blob/main/models/birefnet/REPRODUCING.md). The test checks the generated parity report, exact input tensors, and both acceptance limits.

With default multi-threaded CPU execution, one Colab runtime measured clutter maximum absolute error `1.009e-4`, exceeding the `1e-4` limit by `9.11e-7`, with 100% thresholded agreement. An earlier multi-threaded run on another runtime measured `6.33e-05`. The first difference was one ULP in float32 at `squeeze_module.0.aspp.global_avg_pool.1`, a 1×1 convolution, after bitwise-identical backbone features. The single-thread deterministic run is reported below; a separate single-thread run on another runtime measured different maximum errors.

```bash
bash models/birefnet-v2/reproduce/run-parity-checks.sh
```

## Results and Limitations

The three fixed inputs passed on Colab CPU High-RAM with Python 3.11.18, PyTorch 2.13.0+cu130, `transformers` 5.13.0, and `timm` 1.0.27. The parity runner enabled PyTorch deterministic algorithms and used one CPU thread. Both models ran in float32 without autocast; the checkpoint stores BF16 weights, which were loaded into float32 model parameters. Preprocessing tensors matched exactly.

| Input            | Maximum absolute mask error | Thresholded pixel agreement |
| ---------------- | --------------------------: | --------------------------: |
| `subject.png`    |              `4.4703484e-7` |                      `100%` |
| `fine-edges.png` |              `5.9604645e-7` |                      `100%` |
| `clutter.png`    |              `2.5153160e-5` |                      `100%` |

A second single-thread deterministic run on another Colab CPU High-RAM runtime measured maximum errors of `4.1723251e-7` for `subject.png`, `7.4505806e-7` for `fine-edges.png`, and `2.0563602e-5` for `clutter.png` using the same input hashes and pinned source revision. The maximum errors differ between runtimes at this magnitude; thresholded agreement was `100%` in both runs. Both runs used Python 3.11.18, PyTorch 2.13.0+cu130, `transformers` 5.13.0, and `timm` 1.0.27. The CPU model was not recorded for either run.

These CPU results do not establish parity for upstream's CUDA BF16 autocast path. PyTorch may execute BF16 through emulation on devices such as T4; this run did not test CUDA execution.
