# Reproducing BiRefNet-V2 DIS5K

This guide converts a selected BiRefNet-V2 checkpoint and compares it with the original inference implementation at the [pinned source revision](https://github.com/ZhengPeng7/BiRefNet-V2/tree/48156c6d3e6966f61755604aa681a423e2e68d49). The package commands use the repository workspace lock and require Python 3.11 or later. The upstream code is MIT-licensed. The weights contain DINOv3-derived weights; DINOv3 License section 1(b)(i) permits redistribution only under that agreement with a copy of the license. See the [pinned upstream MIT license](https://github.com/ZhengPeng7/BiRefNet-V2/blob/48156c6d3e6966f61755604aa681a423e2e68d49/LICENSE) and the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md).

The converted model and processor use [`🤗transformers`](https://huggingface.co/docs/transformers/index) interfaces.

Run these steps in order: install the locked environment, fetch pinned assets, run checkpoint-free tests, generate deterministic inputs, convert and round-trip weights, and compare outputs. The `birefnet-v2` workspace dependency on `birefnet` provides the shared image-processor implementation; the V2 subclass keeps its serialized class name.

## Prerequisites

Run from the repository root in a Python 3.11 or later environment with `uv` installed. The first step regenerates the workspace lock and installs `birefnet-v2`, its `birefnet` workspace dependency, and the original-source inference dependencies. The recorded parity ran on Colab CPU High-RAM.

| Step                | Availability and required inputs | Runtime and extras                                | Resources and evidence                                 | Outputs                                  |
| ------------------- | -------------------------------- | ------------------------------------------------- | ------------------------------------------------------ | ---------------------------------------- |
| Get Assets          | Runnable                         | CPU; `birefnet-v2` vendor extra                   | Pinned source commit                                   | `.cache/birefnet-v2/reference`           |
| Check Data          | Runnable                         | Locked package development group and vendor extra | Checkpoint-free tests and coverage-free fixture checks | Passing package tests                    |
| Generate References | Runnable                         | Locked package vendor extra                       | Fixed seed and deterministic geometry                  | Three reproducible RGB PNG inputs        |
| Convert Checkpoints | Runnable                         | Locked package vendor extra; `drive` extra for 7B | Strict key and shape validation; checkpoint SHA-256    | `transformers` model and processor files |
| Smoke-Test Loading  | Runnable                         | Locked package environment                        | Exact safetensors hash after save and reload           | Round-trip report                        |
| Run Parity Checks   | Runnable                         | Locked package vendor extra; CPU High-RAM         | Sequential model loading; three generated inputs       | Per-input parity JSON                    |

| Record         | Filename                                         | Task       | Backbone  | Image size |
| -------------- | ------------------------------------------------ | ---------- | --------- | ---------- |
| `dis5k_l`      | `BiRefNet-V2-DIS-epoch_32.pth`                   | DIS5K      | DINOv3-L  | 1024×1024  |
| `cod_l`        | `BiRefNet-V2-COD-epoch_12.pth`                   | COD        | DINOv3-L  | 1024×1024  |
| `hrsod_duts_l` | `BiRefNet-V2-HRSOD_DUTS-epoch_10.pth`            | HRSOD-DUTS | DINOv3-L  | 1024×1024  |
| `hrsod_hu_l`   | `BiRefNet-V2-HRSOD_HU-epoch_16.pth`              | HRSOD-HU   | DINOv3-L  | 1024×1024  |
| `hrsod_dhu_l`  | `BiRefNet-V2-HRSOD_DHU-epoch_16.pth`             | HRSOD-DHU  | DINOv3-L  | 1024×1024  |
| `dis5k_s_plus` | `BiRefNet-V2-DIS-bb_dino_v3_s_plus-epoch_36.pth` | DIS5K      | DINOv3-S+ | 1024×1024  |
| `dis5k_b`      | `BiRefNet-V2-DIS-bb_dino_v3_b-epoch_32.pth`      | DIS5K      | DINOv3-B  | 1024×1024  |
| `dis5k_h_plus` | `BiRefNet-V2-DIS-bb_dino_v3_h_plus-epoch_30.pth` | DIS5K      | DINOv3-H+ | 1024×1024  |
| `dis5k_7b`     | `BiRefNet-V2-DIS-bb_dino_v3_7b-epoch_32.pth`     | DIS5K      | DINOv3-7B | 1024×1024  |

Checkpoint names, tasks, and files follow the pinned [upstream model zoo](https://github.com/ZhengPeng7/BiRefNet-V2/blob/48156c6d3e6966f61755604aa681a423e2e68d49/README.md#L278-L300). Backbone IDs and output indices come from upstream [`dino_v3.py`](https://github.com/ZhengPeng7/BiRefNet-V2/blob/48156c6d3e6966f61755604aa681a423e2e68d49/models/backbones/dino_v3.py#L4-L20). Feature widths come from upstream [`configs/model.py`](https://github.com/ZhengPeng7/BiRefNet-V2/blob/48156c6d3e6966f61755604aa681a423e2e68d49/configs/model.py#L121-L132). The decoder neck is defined in upstream [`decoder.py`](https://github.com/ZhengPeng7/BiRefNet-V2/blob/48156c6d3e6966f61755604aa681a423e2e68d49/models/birefnet_v2/decoder.py#L38-L46). Input size is set in upstream [`configs/data.py`](https://github.com/ZhengPeng7/BiRefNet-V2/blob/48156c6d3e6966f61755604aa681a423e2e68d49/configs/data.py#L1-L14). The 7B checkpoint is distributed in the [upstream Google Drive folder](https://drive.google.com/drive/folders/1L1tbFVygoH4Yck_9W9L29aSZ4Kr9DGeo), and its file is selected by exact filename.

## Get Assets

Fetch the original implementation at the pinned commit. The conversion command downloads the selected checkpoint and verifies its recorded SHA-256 digest. Then regenerate and check `uv.lock` before synchronizing the package environment.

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

The converter checks the source checkpoint SHA-256, validates every model key and tensor shape, loads strictly, and writes `config.json`, safetensors weights, `preprocessor_config.json`, and `DINOV3-LICENSE.md`. `transformers` 5 uses a 50 GB default shard limit; the approximately 27 GB float32 7B model is saved as one `model.safetensors` file. The converter releases the source state dictionary after loading model parameters. The maintained `gdown` library is isolated in the `drive` extra because only Google Drive source acquisition needs folder listing and exact-file selection; inference does not need it.

The DIS5K DINOv3-7B checkpoint record pins the measured SHA-256 for verification before conversion. One Colab CPU High-RAM runtime had 54,750,392,320 bytes total RAM (about 51.0 GiB) and 242,380,091,392 bytes available disk; these are observed conditions, not guaranteed minimums. The 13,475,749,713-byte source file downloaded and converted in 6:42, including download, with peak resident memory of about 40.2 GB. The 5:49 round-trip smoke test used about 16.7 GB peak resident memory, and the 1:58:12 parity run used about 40.3 GB on 8 CPUs. The converted directory contains one `model.safetensors` file of 26,950,951,068 bytes.

Run the conversion command in a Colab checkout with the repository and dependencies installed. Set `CHECKPOINT_NAME=dis5k_7b` and `OUTPUT_DIR=.cache/birefnet-v2/converted/dis5k_7b`. The converter downloads only the file with the exact checkpoint filename, verifies its recorded SHA-256, validates the model keys and shapes, and saves the converted model. Other records use the same command without the `drive` extra.

```bash
bash models/birefnet-v2/reproduce/convert-checkpoints.sh "$CHECKPOINT_NAME" "$OUTPUT_DIR"
```

## Smoke-Test Loading

Load the converted checkpoint with `from_pretrained`, save it with `save_pretrained`, reload it, and require identical serialized weights.

```bash
bash models/birefnet-v2/reproduce/smoke-test-loading.sh "$CHECKPOINT_NAME"
```

## Run Parity Checks

Compare the pinned original implementation and converted package through the marked `tests/vendor_parity` pytest test on three 1024×1024 RGB inputs. The runner verifies the reference checkout revision and rejects tracked changes before importing it. It runs the reference model, retains only predictions and input tensors, releases the model, then loads and runs the converted model. The CPU parity runner enables PyTorch deterministic algorithms and uses one CPU thread for the measured protocol. `PARITY_REQUIRE=1` makes missing reference, checkpoint, converted model, or input assets fail instead of skip. The acceptance limits are a sigmoid-mask maximum absolute error of `1e-4` and thresholded pixel agreement of `99.99%`. The “Conversion, parity, and tests” section of the [BiRefNet-V2 implementation issue](https://github.com/creative-graphic-design/design-generators/issues/690) states these limits. They match the criterion in [BiRefNet's reproduction guide](https://github.com/creative-graphic-design/design-generators/blob/main/models/birefnet/REPRODUCING.md). The test checks the generated parity report, exact input tensors, and both acceptance limits.

With default multi-threaded CPU execution, one Colab runtime measured the clutter input's maximum absolute error at `1.009e-4`. This exceeds the `1e-4` limit by `9.11e-7`, with 100% thresholded agreement. The parity runner uses one thread and deterministic algorithms. The single-thread deterministic run is reported below. A separate single-thread run on another runtime measured different maximum errors.

```bash
bash models/birefnet-v2/reproduce/run-parity-checks.sh "$CHECKPOINT_NAME" "$CHECKPOINT_PATH" "$CONVERTED_DIR"
```

Set `CHECKPOINT_NAME=dis5k_7b`, `CHECKPOINT_PATH=.cache/birefnet-v2/source/BiRefNet-V2-DIS-bb_dino_v3_7b-epoch_32.pth`, and `CONVERTED_DIR=.cache/birefnet-v2/converted/dis5k_7b` for this checkpoint.

## Results and Limitations

The eight smaller records and the 7B record passed CPU float32 parity on three fixed inputs each. Runs used Intel(R) Xeon(R) CPU @ 2.20GHz, Python 3.11.18, PyTorch 2.13.0+cu130, `transformers` 5.13.0, and `timm` 1.0.27. Earlier checkpoint times are rounded to 0.1 second, the 7B wall times are shown to the nearest second, and errors are rounded to five significant digits.

| Checkpoint     | Maximum absolute probability-mask error | Binary pixel agreement | Result |      Conversion time | Parity time |
| -------------- | --------------------------------------: | ---------------------: | ------ | -------------------: | ----------: |
| `cod_l`        |                             `5.2452e-6` |                 `100%` | pass   |               21.3 s |     614.0 s |
| `hrsod_duts_l` |                             `3.6955e-6` |                 `100%` | pass   |               33.4 s |     640.1 s |
| `hrsod_hu_l`   |                             `5.4836e-6` |                 `100%` | pass   |               23.5 s |     643.2 s |
| `hrsod_dhu_l`  |                             `4.0829e-6` |                 `100%` | pass   |               25.8 s |     652.0 s |
| `dis5k_s_plus` |                             `9.4175e-6` |                 `100%` | pass   |                8.3 s |     147.1 s |
| `dis5k_b`      |                             `8.3447e-6` |                 `100%` | pass   |               11.1 s |     237.4 s |
| `dis5k_h_plus` |                             `2.3931e-5` |                 `100%` | pass   |               47.6 s |    1185.3 s |
| `dis5k_7b`     |                             `1.2904e-5` |                 `100%` | pass   | 6:42 (with download) |     1:58:12 |

The `dis5k_l` checkpoint passed on three fixed inputs on Colab CPU High-RAM with Python 3.11.18, PyTorch 2.13.0+cu130, `transformers` 5.13.0, and `timm` 1.0.27. The parity runner enabled PyTorch deterministic algorithms and used one CPU thread. Both models ran in float32 without autocast. The checkpoint stores BF16 weights, which were loaded into float32 model parameters. Preprocessing tensors matched exactly.

| Input            | Maximum absolute mask error | Thresholded pixel agreement |
| ---------------- | --------------------------: | --------------------------: |
| `subject.png`    |              `4.4703484e-7` |                      `100%` |
| `fine-edges.png` |              `5.9604645e-7` |                      `100%` |
| `clutter.png`    |              `2.5153160e-5` |                      `100%` |

A second single-thread deterministic run on another Colab CPU High-RAM runtime measured maximum errors of `4.1723251e-7` for `subject.png`, `7.4505806e-7` for `fine-edges.png`, and `2.0563602e-5` for `clutter.png` using the same input hashes and pinned source revision. The maximum errors differ between runtimes at this magnitude; thresholded agreement was `100%` in both runs. Both runs used Python 3.11.18, PyTorch 2.13.0+cu130, `transformers` 5.13.0, and `timm` 1.0.27. The CPU model was not recorded for either run.

These CPU results do not establish parity for upstream's CUDA BF16 autocast path.
