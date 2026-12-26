# Reproducing BiRefNet-V2 conversion and parity

This guide converts one BiRefNet-V2 checkpoint at a time and compares it with the authors' code. All nine checkpoints passed on three synthetic images, on a CPU with one thread: no mask probability differed by more than `1e-4`, and every pixel agreed after applying a 0.5 threshold. The numbers are under [Results and Limitations](#results-and-limitations).

The steps are: get the authors' code, run the package tests, draw the test images, convert a checkpoint, check that it loads, and compare the outputs.

## Prerequisites

You need Git, `uv`, network access, and Python 3.11 or later. Run every command from the repository root, and set these variables first. This example uses `dis5k_l`:

```bash
export CHECKPOINT_NAME=dis5k_l
export CHECKPOINT_PATH=.cache/birefnet-v2/source/BiRefNet-V2-DIS-epoch_32.pth
export OUTPUT_DIR=.cache/birefnet-v2/converted/$CHECKPOINT_NAME
export CONVERTED_DIR=$OUTPUT_DIR
```

`CHECKPOINT_PATH` is where the conversion step saves the authors' file. For another checkpoint, change `CHECKPOINT_NAME` and the file name at the end of `CHECKPOINT_PATH`:

| Checkpoint name | File name                                        | Training data name | Backbone  |
| --------------- | ------------------------------------------------ | ------------------ | --------- |
| `dis5k_l`       | `BiRefNet-V2-DIS-epoch_32.pth`                   | DIS5K              | DINOv3-L  |
| `cod_l`         | `BiRefNet-V2-COD-epoch_12.pth`                   | COD                | DINOv3-L  |
| `hrsod_duts_l`  | `BiRefNet-V2-HRSOD_DUTS-epoch_10.pth`            | HRSOD-DUTS         | DINOv3-L  |
| `hrsod_hu_l`    | `BiRefNet-V2-HRSOD_HU-epoch_16.pth`              | HRSOD-HU           | DINOv3-L  |
| `hrsod_dhu_l`   | `BiRefNet-V2-HRSOD_DHU-epoch_16.pth`             | HRSOD-DHU          | DINOv3-L  |
| `dis5k_s_plus`  | `BiRefNet-V2-DIS-bb_dino_v3_s_plus-epoch_36.pth` | DIS5K              | DINOv3-S+ |
| `dis5k_b`       | `BiRefNet-V2-DIS-bb_dino_v3_b-epoch_32.pth`      | DIS5K              | DINOv3-B  |
| `dis5k_h_plus`  | `BiRefNet-V2-DIS-bb_dino_v3_h_plus-epoch_30.pth` | DIS5K              | DINOv3-H+ |
| `dis5k_7b`      | `BiRefNet-V2-DIS-bb_dino_v3_7b-epoch_32.pth`     | DIS5K              | DINOv3-7B |

`dis5k_7b` needs a large machine. These figures come from one Google Colab high-memory CPU runtime with 8 CPUs, 51 GiB of memory, and 242 GB of free disk. They are not tested minimums.

| Step for `dis5k_7b`                     | Time (h:mm:ss) | Peak memory |
| --------------------------------------- | -------------: | ----------: |
| Convert, including the 13.5 GB download |        0:06:42 |     40.2 GB |
| Load and save again                     |        0:05:49 |     16.7 GB |
| Compare with the authors' code          |        1:58:12 |     40.3 GB |

| Step                | Availability and required inputs | Runtime and extras                                       | Resources and evidence | Outputs                                             |
| ------------------- | -------------------------------- | -------------------------------------------------------- | ---------------------- | --------------------------------------------------- |
| Get Assets          | Runnable                         | `birefnet-v2` with `vendor`                              | Network                | The authors' code in `.cache/birefnet-v2/reference` |
| Check Data          | Runnable                         | `birefnet-v2` with `vendor` and the `dev` group          | CPU                    | Test results                                        |
| Generate References | Runnable                         | `birefnet-v2` with `vendor`                              | CPU                    | Three images in `.cache/birefnet-v2/inputs`         |
| Convert Checkpoints | Runnable                         | `birefnet-v2` with `vendor`; also `drive` for `dis5k_7b` | CPU; network           | The converted model in `$OUTPUT_DIR`                |
| Smoke-Test Loading  | Runnable                         | `birefnet-v2`                                            | CPU                    | A second copy in `.cache/birefnet-v2/roundtrip`     |
| Run Parity Checks   | Runnable                         | `birefnet-v2` with `vendor`                              | CPU                    | `.cache/birefnet-v2/parity/$CHECKPOINT_NAME.json`   |

The authors' code is under the [MIT license](https://github.com/ZhengPeng7/BiRefNet-V2/blob/48156c6d3e6966f61755604aa681a423e2e68d49/LICENSE). The weights are derived from DINOv3 and fall under the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). If you redistribute them, section 1(b)(i) requires you to use the same terms and include a copy of the license.

## Get Assets

This step downloads the [authors' code at a fixed commit](https://github.com/ZhengPeng7/BiRefNet-V2/tree/48156c6d3e6966f61755604aa681a423e2e68d49) and installs the package. It runs `uv lock`, which can change `uv.lock` in your checkout.

```bash
bash models/birefnet-v2/reproduce/get-assets.sh
```

## Check Data

This step runs the package tests that need no checkpoint. One of them checks that the test images come out byte for byte the same each time.

```bash
bash models/birefnet-v2/reproduce/check-data.sh
```

## Generate References

This step draws the three 1024×1024 test images: `subject.png`, `fine-edges.png`, and `clutter.png`. It then prints their SHA-256 values.

```bash
bash models/birefnet-v2/reproduce/generate-references.sh
```

## Convert Checkpoints

This step downloads the authors' file, checks its SHA-256, and converts it. It stops if any weight is missing, unexpected, or the wrong shape.

```bash
bash models/birefnet-v2/reproduce/convert-checkpoints.sh "$CHECKPOINT_NAME" "$OUTPUT_DIR"
```

The output folder contains `config.json`, `model.safetensors`, `preprocessor_config.json`, and `DINOV3-LICENSE.md`. For `dis5k_7b`, `model.safetensors` is one 27 GB file. That checkpoint comes from the authors' [Google Drive folder](https://drive.google.com/drive/folders/1L1tbFVygoH4Yck_9W9L29aSZ4Kr9DGeo) and the others from their GitHub releases.

## Smoke-Test Loading

This step loads the converted model with `from_pretrained`, saves it with `save_pretrained`, loads the copy, and checks that the two weight files are identical.

```bash
bash models/birefnet-v2/reproduce/smoke-test-loading.sh "$CHECKPOINT_NAME"
```

It reads `.cache/birefnet-v2/converted/$CHECKPOINT_NAME`, so keep `OUTPUT_DIR` as set above.

## Run Parity Checks

This step runs a `pytest` test that compares the converted model with the authors' code on the three images. It loads one model at a time to save memory.

```bash
bash models/birefnet-v2/reproduce/run-parity-checks.sh "$CHECKPOINT_NAME" "$CHECKPOINT_PATH" "$CONVERTED_DIR"
```

The test passes when all of these hold:

- the preprocessed images are identical;
- the largest difference in mask probability is at most `1e-4`;
- at least 99.99% of pixels agree at a 0.5 threshold.

It fails if a file is missing or if the authors' code has been edited. It runs on one CPU thread with PyTorch's deterministic algorithms, because results vary more with several threads.

## Results and Limitations

Every checkpoint passed on all three images. The preprocessed images were identical, and all pixels agreed at the 0.5 threshold. The table shows the largest difference in mask probability over the three images, rounded to five digits. Times are for one run and are rounded.

| Checkpoint     | Largest difference |   Conversion time |   Comparison time |
| -------------- | -----------------: | ----------------: | ----------------: |
| `dis5k_l`      |        `2.5153e-5` |      not recorded |      not recorded |
| `cod_l`        |        `5.2452e-6` |            21.3 s |           614.0 s |
| `hrsod_duts_l` |        `3.6955e-6` |            33.4 s |           640.1 s |
| `hrsod_hu_l`   |        `5.4836e-6` |            23.5 s |           643.2 s |
| `hrsod_dhu_l`  |        `4.0829e-6` |            25.8 s |           652.0 s |
| `dis5k_s_plus` |        `9.4175e-6` |             8.3 s |           147.1 s |
| `dis5k_b`      |        `8.3447e-6` |            11.1 s |           237.4 s |
| `dis5k_h_plus` |        `2.3931e-5` |            47.6 s |          1185.3 s |
| `dis5k_7b`     |        `1.2904e-5` | see Prerequisites | see Prerequisites |

Differences per image were recorded for two checkpoints. In both, the cluttered image gives the largest one. A second `dis5k_l` run on another machine gave slightly different numbers, so expect yours to vary too:

| Image            | `dis5k_l`, first run | `dis5k_l`, second run |  `dis5k_7b` |
| ---------------- | -------------------: | --------------------: | ----------: |
| `subject.png`    |          `4.4703e-7` |           `4.1723e-7` | `3.5763e-7` |
| `fine-edges.png` |          `5.9605e-7` |           `7.4506e-7` | `2.9802e-7` |
| `clutter.png`    |          `2.5153e-5` |           `2.0564e-5` | `1.2904e-5` |

All runs used Colab high-memory CPU runtimes with Python 3.11.18, PyTorch 2.13.0, [`🤗transformers`](https://huggingface.co/docs/transformers/index) 5.13.0, and `timm` 1.0.27. The CPU was an Intel Xeon at 2.20 GHz, except for the two `dis5k_l` runs, where it was not recorded. The authors' files store bf16 weights, and both models ran in float32.

- **Several CPU threads can fail the check.** One `dis5k_l` run with PyTorch's default threads reached `1.009e-4` on `clutter.png`, just over the `1e-4` limit. All pixels still agreed at the 0.5 threshold.
- **GPU inference was not compared.** The authors' code normally runs in bf16 precision on a GPU.
- **Synthetic images only.** The test shows that the two implementations agree, not how good the masks are on real photos.

The model settings come from these files in the authors' code: [backbones](https://github.com/ZhengPeng7/BiRefNet-V2/blob/48156c6d3e6966f61755604aa681a423e2e68d49/models/backbones/dino_v3.py#L4-L20), [feature widths](https://github.com/ZhengPeng7/BiRefNet-V2/blob/48156c6d3e6966f61755604aa681a423e2e68d49/configs/model.py#L121-L132), [decoder](https://github.com/ZhengPeng7/BiRefNet-V2/blob/48156c6d3e6966f61755604aa681a423e2e68d49/models/birefnet_v2/decoder.py#L38-L46), and [input size](https://github.com/ZhengPeng7/BiRefNet-V2/blob/48156c6d3e6966f61755604aa681a423e2e68d49/configs/data.py#L1-L14).
