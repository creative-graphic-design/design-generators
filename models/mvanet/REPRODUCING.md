# Reproducing MVANet conversion and parity

This guide converts the authors' `Model_80.pth` checkpoint and compares the converted model with the authors' code. The converted model passed on all three test images, on a CPU: no mask probability differed by more than `2.3e-6`, and every pixel agreed after applying a 0.5 threshold. The numbers are under [Results and Limitations](#results-and-limitations).

Workflow order: Get Assets, Check Data, Generate References, Convert Checkpoints, Smoke-Test Loading, then Run Parity Checks.

## Prerequisites

You need Git, `uv`, `curl`, and network access. Run every command from the repository root. All generated files go to `.cache/mvanet/`.

The comparison only runs on a CPU and stops if it can see a GPU. On a machine with a GPU, run `export CUDA_VISIBLE_DEVICES=` first.

| Step                | Availability and required inputs                                | Runtime and extras                     | Resources and evidence | Outputs                                                     |
| ------------------- | --------------------------------------------------------------- | -------------------------------------- | ---------------------- | ----------------------------------------------------------- |
| Get Assets          | Runnable                                                        | Git; `curl`; `mvanet` with `download`  | Network                | The authors' code, `Model_80.pth`, and `natural_forest.jpg` |
| Check Data          | Not applicable: there is no dataset to check.                   | None                                   | None                   | None                                                        |
| Generate References | Not applicable: the parity check runs the authors' code itself. | None                                   | None                   | None                                                        |
| Convert Checkpoints | Runnable                                                        | `mvanet`                               | CPU                    | `.cache/mvanet/converted/`                                  |
| Smoke-Test Loading  | Runnable                                                        | `mvanet`                               | CPU                    | None                                                        |
| Run Parity Checks   | Runnable                                                        | `mvanet`, `pytest`, and `ttach==0.0.3` | CPU                    | `.cache/mvanet/parity.json` and one JSON file per image     |

## Get Assets

This step downloads the [authors' code at a fixed commit](https://github.com/qianyu-dlut/MVANet/commit/edecec5db30c1c40d5204c630ec3779a428795ee), their checkpoint, and a [CC0 forest photograph](https://commons.wikimedia.org/wiki/File:Image_of_a_forest.jpg).

```bash
bash models/mvanet/reproduce/get-assets.sh
```

The script does not check the downloads. Compare their `sha256sum` output with these values:

| File                               | SHA-256                                                            |
| ---------------------------------- | ------------------------------------------------------------------ |
| `.cache/mvanet/Model_80.pth`       | `ffec20a382b0a1832786438475e8b912a03be727a0e3197e7ab039153fb3bc46` |
| `.cache/mvanet/natural_forest.jpg` | `fad0d6b48507ac4d6792430a01470b60f926aae1ab8097ae85d8bea55d036819` |

## Check Data

Not applicable: the comparison uses only the photograph from Get Assets and two images that it generates itself.

## Generate References

Not applicable: the parity check runs the authors' code for each image, compares the results, and then removes its temporary files.

## Convert Checkpoints

This step converts `Model_80.pth` into a model folder that `from_pretrained` can load.

```bash
bash models/mvanet/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

This step checks that the converted model and image processor load from disk with `from_pretrained`. It does not run the model on an image.

```bash
bash models/mvanet/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

This step compares the converted model with the authors' code on three images: two of random noise (1024 × 1024 and 517 × 381) and the forest photograph at its original size (4160 × 3120).

```bash
bash models/mvanet/reproduce/run-parity-checks.sh
```

The test passes when all of these hold for every image:

- the preprocessed images are identical;
- the largest difference in mask probability is at most `1e-4`;
- at least 99.99% of pixels agree at a 0.5 threshold.

The mask is checked twice: once with both models given the same preprocessed image, and once for the full pipeline. The pipeline averages six flipped and scaled views and resizes the mask to the original size. The authors' code asks for a GPU in several places, so the [test script](https://github.com/creative-graphic-design/design-generators/blob/main/models/mvanet/scripts/run_vendor_parity.py) redirects those calls to the CPU without changing the calculation.

## Results and Limitations

All three images passed, and their preprocessed versions were identical. Differences are rounded to three digits.

| Image              | Largest difference, same preprocessed image | Largest difference, full pipeline | Pixels agreeing at 0.5 | Pixels that differ after rounding to 8 bits |
| ------------------ | ------------------------------------------: | --------------------------------: | ---------------------: | ------------------------------------------: |
| Noise, 1024 × 1024 |                                   `1.67e-6` |                         `3.87e-7` |                   100% |                                           8 |
| Noise, 517 × 381   |                                   `1.97e-6` |                         `4.47e-7` |                   100% |                                           0 |
| Forest photograph  |                                   `2.26e-6` |                         `9.83e-7` |                   100% |                                          70 |

The last column is for information and does not affect whether the test passes. Those pixels differ by one of the 256 gray levels.

**Your numbers can differ slightly.** The run used a Colab high-memory CPU runtime, one CPU thread, Python 3.11.18, PyTorch 2.13.0, torchvision 0.28.0, NumPy 2.4.6, Pillow 12.3.0, and `ttach` 0.0.3. PyTorch also picks different code for different CPUs. On one AMD EPYC 7B12 machine, turning off its AVX2 code with `ATEN_CPU_CAPABILITY=default` changed the first row to `1.52e-6`, `3.58e-7`, 100%, and 4 pixels.

**What this does not cover.** The comparison does not measure accuracy on DIS5K and does not cover GPU inference. The authors do not say which part of DIS5K was used to train `Model_80.pth`, and they do not state a license for it. Their code is under the MIT license.

**Attention in the Swin backbone.** MVANet uses the same shared [Swin adapter](https://github.com/creative-graphic-design/design-generators/blob/main/lib/laygen/src/laygen/nn/swin_transformer.py) as BiRefNet. Two settings match the authors' code: attention is computed in separate steps (`use_sdpa=False`), and blocked positions use the value `-100`. The [BiRefNet guide](https://github.com/creative-graphic-design/design-generators/blob/main/models/birefnet/REPRODUCING.md#results-and-limitations) explains why these settings matter.
