# Reproducing BiRefNet conversion and parity

This guide converts the 16 BiRefNet checkpoints released by the authors and compares each converted model with the authors' code. On three synthetic images, all 16 converted models passed: no mask probability differed by more than `1e-4`, and at least 99.99% of pixels agreed after applying a 0.5 threshold. The measured differences are under [Results and Limitations](#results-and-limitations).

Workflow order: Prerequisites, Get Assets, Check Data, Generate References, Convert Checkpoints, Smoke-Test Loading, Run Parity Checks, then Results and Limitations.

## Prerequisites

You need Git, `uv`, and network access. No Hugging Face token is needed. Run every command from the repository root, and set these variables first:

```bash
export BIREFNET_INPUTS_DIR=.cache/birefnet/parity-inputs
export BIREFNET_CONVERTED_ROOT=.cache/birefnet/converted
export BIREFNET_PARITY_OUTPUT=.cache/birefnet/parity-results.json
export CUDA_VISIBLE_DEVICES=
```

The empty `CUDA_VISIBLE_DEVICES` hides the GPU. The recorded results come from a CPU, and the comparison script uses a GPU if it can see one.

| Step                | Availability and required inputs                                  | Runtime and extras             | Resources and evidence                                 | Outputs                                                 |
| ------------------- | ----------------------------------------------------------------- | ------------------------------ | ------------------------------------------------------ | ------------------------------------------------------- |
| Get Assets          | Runnable                                                          | Git                            | Network                                                | The authors' code in `vendor/birefnet`                  |
| Check Data          | Runnable                                                          | `uv`; `birefnet`               | CPU                                                    | Three images in `$BIREFNET_INPUTS_DIR`                  |
| Generate References | Not applicable: the parity check runs the authors' code directly. | None                           | None                                                   | None                                                    |
| Convert Checkpoints | Runnable                                                          | `uv`; `birefnet` with `vendor` | CPU; network                                           | One folder per checkpoint in `$BIREFNET_CONVERTED_ROOT` |
| Smoke-Test Loading  | Runnable                                                          | `uv`; `birefnet`               | CPU; converted checkpoints                             | None                                                    |
| Run Parity Checks   | Runnable                                                          | `uv`; `birefnet` with `vendor` | CPU; network; stops if free memory falls below 1.5 GiB | `$BIREFNET_PARITY_OUTPUT`                               |

The conversion step downloads these fixed versions of the authors' checkpoints. The [README](https://github.com/creative-graphic-design/design-generators/blob/main/models/birefnet/README.md#supported-checkpoints) lists the backbone and input size of each one.

| Hugging Face repository                                                                                                                                    | Revision                                   | License on that page |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------ | -------------------- |
| [`ZhengPeng7/BiRefNet`](https://huggingface.co/ZhengPeng7/BiRefNet/raw/e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4/README.md)                                 | `e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4` | MIT                  |
| [`ZhengPeng7/BiRefNet_HR`](https://huggingface.co/ZhengPeng7/BiRefNet_HR/raw/a7a562f6fd16021180f2f4348f4de003a2d3d1e1/README.md)                           | `a7a562f6fd16021180f2f4348f4de003a2d3d1e1` | MIT                  |
| [`ZhengPeng7/BiRefNet-portrait`](https://huggingface.co/ZhengPeng7/BiRefNet-portrait/raw/b6561965a70070d9143fd9e558f6ca3c481510db/README.md)               | `b6561965a70070d9143fd9e558f6ca3c481510db` | MIT                  |
| [`ZhengPeng7/BiRefNet-matting`](https://huggingface.co/ZhengPeng7/BiRefNet-matting/raw/eccde0a8cbdce7ac5fecfeb06340fe7b949e85d9/README.md)                 | `eccde0a8cbdce7ac5fecfeb06340fe7b949e85d9` | MIT                  |
| [`ZhengPeng7/BiRefNet_HR-matting`](https://huggingface.co/ZhengPeng7/BiRefNet_HR-matting/raw/5d6b6f8adcb5b417c871b1d84ceaae9871355b7f/README.md)           | `5d6b6f8adcb5b417c871b1d84ceaae9871355b7f` | MIT                  |
| [`ZhengPeng7/BiRefNet_dynamic`](https://huggingface.co/ZhengPeng7/BiRefNet_dynamic/raw/280306042f57b7a33854319da62fd86aaa89ec4c/README.md)                 | `280306042f57b7a33854319da62fd86aaa89ec4c` | MIT                  |
| [`ZhengPeng7/BiRefNet_dynamic-matting`](https://huggingface.co/ZhengPeng7/BiRefNet_dynamic-matting/raw/074df545be87034e74a96bf71566ecbbc4c15f0a/README.md) | `074df545be87034e74a96bf71566ecbbc4c15f0a` | MIT                  |
| [`ZhengPeng7/BiRefNet_lite`](https://huggingface.co/ZhengPeng7/BiRefNet_lite/raw/aa62cd87eafb9cc43056d08ef3615a14628b831d/README.md)                       | `aa62cd87eafb9cc43056d08ef3615a14628b831d` | MIT                  |
| [`ZhengPeng7/BiRefNet_lite-2K`](https://huggingface.co/ZhengPeng7/BiRefNet_lite-2K/raw/3f789d2ba403e2ee59ce08ee9250d4c1c590b418/README.md)                 | `3f789d2ba403e2ee59ce08ee9250d4c1c590b418` | MIT                  |
| [`ZhengPeng7/BiRefNet_lite-matting`](https://huggingface.co/ZhengPeng7/BiRefNet_lite-matting/raw/99c33412e3f58e1f33187abdc8c435c645243690/README.md)       | `99c33412e3f58e1f33187abdc8c435c645243690` | MIT                  |
| [`ZhengPeng7/BiRefNet-HRSOD`](https://huggingface.co/ZhengPeng7/BiRefNet-HRSOD/raw/8a0b1035861383b8a63a622a89a015419194e68d/README.md)                     | `8a0b1035861383b8a63a622a89a015419194e68d` | MIT                  |
| [`ZhengPeng7/BiRefNet-DIS5K`](https://huggingface.co/ZhengPeng7/BiRefNet-DIS5K/raw/343602b3219a0e905a86c5012935d5a4a0882390/README.md)                     | `343602b3219a0e905a86c5012935d5a4a0882390` | MIT                  |
| [`ZhengPeng7/BiRefNet-COD`](https://huggingface.co/ZhengPeng7/BiRefNet-COD/raw/6aa747035f7b70caa1c66cd5c128d6e9c654ddd0/README.md)                         | `6aa747035f7b70caa1c66cd5c128d6e9c654ddd0` | MIT                  |
| [`ZhengPeng7/BiRefNet-legacy`](https://huggingface.co/ZhengPeng7/BiRefNet-legacy/raw/39bdbfc112efe2b2da0da75522fb3d5c51993f3a/README.md)                   | `39bdbfc112efe2b2da0da75522fb3d5c51993f3a` | MIT                  |
| [`ZhengPeng7/BiRefNet-DIS5K-TR_TEs`](https://huggingface.co/ZhengPeng7/BiRefNet-DIS5K-TR_TEs/raw/487f440314ea7ab8ea7d184861953a4010b55587/README.md)       | `487f440314ea7ab8ea7d184861953a4010b55587` | Not stated           |
| [`ZhengPeng7/BiRefNet_512x512`](https://huggingface.co/ZhengPeng7/BiRefNet_512x512/raw/678c37f9158280a2b3000b566ecd12bfbfd1a09c/README.md)                 | `678c37f9158280a2b3000b566ecd12bfbfd1a09c` | MIT                  |

The package does not guess a license for `BiRefNet-DIS5K-TR_TEs`. Its Hub metadata says `other`.

## Get Assets

This step downloads the [authors' code at a fixed commit](https://github.com/ZhengPeng7/BiRefNet/commit/847fd9c325820b8b1649306d9f5afe0daf937f39) into `vendor/birefnet`. Do not edit that folder.

```bash
bash models/birefnet/reproduce/get-assets.sh
```

## Check Data

This step draws three 1024×1024 RGB images: a simple foreground shape, thin branches and leaves, and a cluttered scene of overlapping shapes. The images are the same every time. They test whether the two implementations agree, not how good the masks are on real photos.

```bash
bash models/birefnet/reproduce/check-data.sh
```

## Generate References

Not applicable: the parity check runs the authors' code next to each converted model, so there are no reference files to create first.

## Convert Checkpoints

This step downloads and converts all 16 checkpoints. It stops if a converted checkpoint has missing or unexpected weights.

```bash
bash models/birefnet/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

This step loads every converted model and image processor from disk with `from_pretrained`. If it ends without an error, all of them load.

```bash
bash models/birefnet/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

This step uses `pytest` to compare every converted model with the authors' code, then runs the other package tests. It also checks the SHA-256 of each downloaded checkpoint.

```bash
bash models/birefnet/reproduce/run-parity-checks.sh
```

For each checkpoint and image it compares three things:

- the preprocessed image, which must be identical;
- the mask when both models get the same preprocessed image;
- the mask from the full process, resized to the original image size.

A mask passes when the largest difference in probability is at most `1e-4` and at least 99.99% of pixels agree at a 0.5 threshold. The measurements for each image go to the JSON file in `$BIREFNET_PARITY_OUTPUT`.

## Results and Limitations

All 48 cases (16 checkpoints × 3 images) passed on a CPU with PyTorch 2.13.0. The table shows the worst case, rounded.

| What was compared                                   | Largest difference | Lowest pixel agreement |
| --------------------------------------------------- | -----------------: | ---------------------: |
| Preprocessed image                                  |          0 (exact) |                   100% |
| Mask, both models given the same preprocessed image |           `5.3e-5` |              99.99997% |
| Mask from the full process, at the original size    |           `4.5e-5` |               99.9999% |

- These results have not been checked by a second, independent run.
- The authors' [`inference.py`](https://github.com/ZhengPeng7/BiRefNet/blob/847fd9c325820b8b1649306d9f5afe0daf937f39/inference.py) can run in bf16 precision on a GPU. That mode was not compared.

**Why the Swin backbone needs its own window code**

BiRefNet and [timm](https://github.com/huggingface/pytorch-image-models/blob/v1.0.27/timm/models/swin_transformer.py), the library that supplies the Swin backbone here, handle image borders in a different order. The [authors' code](https://github.com/ZhengPeng7/BiRefNet/blob/847fd9c325820b8b1649306d9f5afe0daf937f39/models/backbones/swin_v1.py) pads the feature map to a multiple of the window size and then shifts it. timm shifts first and pads afterward.

The order matters when the feature map does not divide evenly into windows. At 1024×1024 input, the four feature maps are 256, 128, 64, and 32 cells wide, and the Swin-L window is 12. Border cells would then share a window with different neighbors. The shared [Swin adapter](https://github.com/creative-graphic-design/design-generators/blob/main/lib/laygen/src/laygen/nn/swin_transformer.py) therefore follows the authors' order. It also takes the value used to block attention between unrelated cells, because BiRefNet uses `-inf` and MVANet uses `-100`.

**Why the attention function matters**

Attention can be computed in separate steps or with PyTorch's combined [`scaled_dot_product_attention`](https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html). The formula is the same, but the two can round differently. The authors' code uses the combined function when `SDPA_enabled=True`, and this package uses it too.

The table shows the difference at each backbone stage when the authors' code used the combined function and timm used separate steps. Each cell gives the largest absolute difference, then the largest relative difference, as defined in the [original record](https://github.com/creative-graphic-design/design-generators/blob/418f17935f69962980e0a4b9b695cb094e234dba/models/birefnet/REPRODUCING.md). With the combined function on both sides, the stages inspected and the final masks were identical for the cluttered image, the only one tested this way.

| Backbone | Stage 1               | Stage 2               | Stage 3               | Stage 4               |
| -------- | --------------------- | --------------------- | --------------------- | --------------------- |
| Swin-L   | `2.86e-6` / `2.90e-7` | `4.77e-6` / `4.08e-7` | `2.96e-4` / `1.27e-5` | `1.42e-4` / `4.49e-6` |
| Swin-T   | `2.86e-6` / `3.99e-7` | `3.81e-6` / `3.69e-7` | `7.34e-5` / `4.21e-6` | `1.53e-5` / `6.29e-7` |
