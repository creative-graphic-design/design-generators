# Reproducing BiRefNet-V2 checkpoint conversions

This guide converts one selected BiRefNet-V2 checkpoint and compares it with the pinned reference implementation. The package supports eight records listed below. The new COD, HRSOD, and backbone-scaling records have no conversion or parity results recorded here.

The package commands use the repository workspace lock and require Python 3.11 or later. The upstream code is MIT-licensed. The weights contain DINOv3-derived weights and require the DINOv3 license copy.

## Prerequisites

| Step                | Availability and required inputs | Runtime and extras               | Resources and evidence                                        | Outputs                             |
| ------------------- | -------------------------------- | -------------------------------- | ------------------------------------------------------------- | ----------------------------------- |
| Get Assets          | Runnable                         | CPU; `birefnet-v2` vendor extra  | Reference revision `48156c6d3e6966f61755604aa681a423e2e68d49` | Reference checkout                  |
| Check Data          | Runnable                         | Locked package development group | Checkpoint-free tests                                         | Test report                         |
| Generate References | Runnable                         | CPU; vendor extra                | Fixed seed and deterministic geometry                         | Three RGB input images              |
| Convert Checkpoints | Runnable                         | CPU; vendor extra                | Recorded URL and SHA-256                                      | Model, processor, and license files |
| Smoke-Test Loading  | Runnable                         | Locked package environment       | Save and reload round trip                                    | Round-trip report                   |
| Run Parity Checks   | Runnable                         | CPU; vendor extra                | Three fixed images and parity criteria                        | Per-input parity JSON               |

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

The immutable records in `src/birefnet_v2/conversion.py` contain release URLs and SHA-256 digests. DINOv3 IDs and output indices come from upstream [`dino_v3.py`](https://github.com/ZhengPeng7/BiRefNet-V2/blob/48156c6d3e6966f61755604aa681a423e2e68d49/models/backbones/dino_v3.py#L4-L20). Feature widths come from upstream [`configs/model.py`](https://github.com/ZhengPeng7/BiRefNet-V2/blob/48156c6d3e6966f61755604aa681a423e2e68d49/configs/model.py#L121-L132). The decoder neck is defined in upstream [`decoder.py`](https://github.com/ZhengPeng7/BiRefNet-V2/blob/48156c6d3e6966f61755604aa681a423e2e68d49/models/birefnet_v2/decoder.py#L38-L46). Input size is set in upstream [`configs/data.py`](https://github.com/ZhengPeng7/BiRefNet-V2/blob/48156c6d3e6966f61755604aa681a423e2e68d49/configs/data.py#L1-L14).

Run commands from the repository root in a Python 3.11 or later environment with `uv` installed. The setup command fetches the pinned source but does not download checkpoint weights.

## Get Assets

```bash
bash models/birefnet-v2/reproduce/get-assets.sh
```

## Check Data

```bash
bash models/birefnet-v2/reproduce/check-data.sh
```

## Generate References

```bash
bash models/birefnet-v2/reproduce/generate-references.sh
```

## Convert Checkpoints

Set `CHECKPOINT_NAME` to a record and `OUTPUT_DIR` to its destination. The converter verifies SHA-256 and all state-dictionary keys and shapes.
It writes the model, processor, and `DINOV3-LICENSE.md`.

```bash
bash models/birefnet-v2/reproduce/convert-checkpoints.sh "$CHECKPOINT_NAME" "$OUTPUT_DIR"
```

Other record names are shown in the checkpoint table. Conversion stops on any missing, unexpected, or shape-mismatched key.

## Smoke-Test Loading

```bash
bash models/birefnet-v2/reproduce/smoke-test-loading.sh "$CONVERTED_DIR" "$ROUNDTRIP_DIR"
```

## Run Parity Checks

Set `CHECKPOINT_NAME`, `CHECKPOINT_PATH`, and `CONVERTED_DIR` for one record. The runner verifies the pinned clean source revision and reports CPU and software versions.

```bash
bash models/birefnet-v2/reproduce/run-parity-checks.sh "$CHECKPOINT_NAME" "$CHECKPOINT_PATH" "$CONVERTED_DIR"
```

The CPU protocol uses float32, one thread, and deterministic algorithms. It compares three fixed 1024×1024 inputs. Acceptance requires maximum probability-mask error at most `1e-4` and thresholded pixel agreement of at least `99.99%`.

## Results and Limitations

The existing report covers `dis5k_l` only. It records two single-thread CPU float32 runs on Colab CPU High-RAM. The other seven checkpoints have no recorded parity result in this guide.

The upstream CUDA BF16 autocast path has not been verified. Per-checkpoint key and shape compatibility is established only by running conversion on each released artifact.
