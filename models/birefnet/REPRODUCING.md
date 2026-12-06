# Reproducing BiRefNet conversion and parity

This package converts all 16 official BiRefNet checkpoints and compares each converted model with its pinned source implementation. The accepted criterion is a sigmoid-mask maximum absolute error of at most `1e-4` and at least `99.99%` pixel agreement at a `0.5` threshold, on each of three fixed 1024×1024 RGB inputs. The [BiRefNet parity amendment](https://github.com/creative-graphic-design/design-generators/issues/592#issuecomment-7332682205) records these criteria.

Checkpoint matrix:

| Hugging Face repository                                                                                                                                    | Pinned revision                            | Backbone | Default input size | Checkpoint card license   |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------ | -------- | ------------------ | ------------------------- |
| [`ZhengPeng7/BiRefNet`](https://huggingface.co/ZhengPeng7/BiRefNet/raw/e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4/README.md)                                 | `e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4` | Swin-L   | 1024×1024          | MIT                       |
| [`ZhengPeng7/BiRefNet_HR`](https://huggingface.co/ZhengPeng7/BiRefNet_HR/raw/a7a562f6fd16021180f2f4348f4de003a2d3d1e1/README.md)                           | `a7a562f6fd16021180f2f4348f4de003a2d3d1e1` | Swin-L   | 2048×2048          | MIT                       |
| [`ZhengPeng7/BiRefNet-portrait`](https://huggingface.co/ZhengPeng7/BiRefNet-portrait/raw/b6561965a70070d9143fd9e558f6ca3c481510db/README.md)               | `b6561965a70070d9143fd9e558f6ca3c481510db` | Swin-L   | 1024×1024          | MIT                       |
| [`ZhengPeng7/BiRefNet-matting`](https://huggingface.co/ZhengPeng7/BiRefNet-matting/raw/eccde0a8cbdce7ac5fecfeb06340fe7b949e85d9/README.md)                 | `eccde0a8cbdce7ac5fecfeb06340fe7b949e85d9` | Swin-L   | 1024×1024          | MIT                       |
| [`ZhengPeng7/BiRefNet_HR-matting`](https://huggingface.co/ZhengPeng7/BiRefNet_HR-matting/raw/5d6b6f8adcb5b417c871b1d84ceaae9871355b7f/README.md)           | `5d6b6f8adcb5b417c871b1d84ceaae9871355b7f` | Swin-L   | 2048×2048          | MIT                       |
| [`ZhengPeng7/BiRefNet_dynamic`](https://huggingface.co/ZhengPeng7/BiRefNet_dynamic/raw/280306042f57b7a33854319da62fd86aaa89ec4c/README.md)                 | `280306042f57b7a33854319da62fd86aaa89ec4c` | Swin-L   | 1024×1024          | MIT                       |
| [`ZhengPeng7/BiRefNet_dynamic-matting`](https://huggingface.co/ZhengPeng7/BiRefNet_dynamic-matting/raw/074df545be87034e74a96bf71566ecbbc4c15f0a/README.md) | `074df545be87034e74a96bf71566ecbbc4c15f0a` | Swin-L   | 1024×1024          | MIT                       |
| [`ZhengPeng7/BiRefNet_lite`](https://huggingface.co/ZhengPeng7/BiRefNet_lite/raw/aa62cd87eafb9cc43056d08ef3615a14628b831d/README.md)                       | `aa62cd87eafb9cc43056d08ef3615a14628b831d` | Swin-T   | 1024×1024          | MIT                       |
| [`ZhengPeng7/BiRefNet_lite-2K`](https://huggingface.co/ZhengPeng7/BiRefNet_lite-2K/raw/3f789d2ba403e2ee59ce08ee9250d4c1c590b418/README.md)                 | `3f789d2ba403e2ee59ce08ee9250d4c1c590b418` | Swin-T   | 1440×2560          | MIT                       |
| [`ZhengPeng7/BiRefNet_lite-matting`](https://huggingface.co/ZhengPeng7/BiRefNet_lite-matting/raw/99c33412e3f58e1f33187abdc8c435c645243690/README.md)       | `99c33412e3f58e1f33187abdc8c435c645243690` | Swin-T   | 1024×1024          | MIT                       |
| [`ZhengPeng7/BiRefNet-HRSOD`](https://huggingface.co/ZhengPeng7/BiRefNet-HRSOD/raw/8a0b1035861383b8a63a622a89a015419194e68d/README.md)                     | `8a0b1035861383b8a63a622a89a015419194e68d` | Swin-L   | 1024×1024          | MIT                       |
| [`ZhengPeng7/BiRefNet-DIS5K`](https://huggingface.co/ZhengPeng7/BiRefNet-DIS5K/raw/343602b3219a0e905a86c5012935d5a4a0882390/README.md)                     | `343602b3219a0e905a86c5012935d5a4a0882390` | Swin-L   | 1024×1024          | MIT                       |
| [`ZhengPeng7/BiRefNet-COD`](https://huggingface.co/ZhengPeng7/BiRefNet-COD/raw/6aa747035f7b70caa1c66cd5c128d6e9c654ddd0/README.md)                         | `6aa747035f7b70caa1c66cd5c128d6e9c654ddd0` | Swin-L   | 1024×1024          | MIT                       |
| [`ZhengPeng7/BiRefNet-legacy`](https://huggingface.co/ZhengPeng7/BiRefNet-legacy/raw/39bdbfc112efe2b2da0da75522fb3d5c51993f3a/README.md)                   | `39bdbfc112efe2b2da0da75522fb3d5c51993f3a` | Swin-L   | 1024×1024          | MIT                       |
| [`ZhengPeng7/BiRefNet-DIS5K-TR_TEs`](https://huggingface.co/ZhengPeng7/BiRefNet-DIS5K-TR_TEs/raw/487f440314ea7ab8ea7d184861953a4010b55587/README.md)       | `487f440314ea7ab8ea7d184861953a4010b55587` | Swin-L   | 1024×1024          | Not specified by the card |
| [`ZhengPeng7/BiRefNet_512x512`](https://huggingface.co/ZhengPeng7/BiRefNet_512x512/raw/678c37f9158280a2b3000b566ecd12bfbfd1a09c/README.md)                 | `678c37f9158280a2b3000b566ecd12bfbfd1a09c` | Swin-L   | 512×512            | MIT                       |

Fifteen pinned checkpoint cards declare MIT. The `BiRefNet-DIS5K-TR_TEs` card at the [pinned revision](https://huggingface.co/ZhengPeng7/BiRefNet-DIS5K-TR_TEs/commit/487f440314ea7ab8ea7d184861953a4010b55587) does not state a license. The package records its Hub metadata as `other` without inferring a license. Training data has separate terms that have not been independently cleared for redistribution.

Workflow order: Prerequisites, Get Assets, Check Data, Generate References, Convert Checkpoints, Smoke-Test Loading, Run Parity Checks, then Results and Limitations. Run commands from the repository root. Get Assets checks out the [pinned source revision](https://github.com/ZhengPeng7/BiRefNet/commit/847fd9c325820b8b1649306d9f5afe0daf937f39) into `vendor/birefnet`; leave that checkout unchanged. The commands that import the reference use the `vendor` extra.

## Prerequisites

Set output paths outside git before running the steps. The scripts require these variables and use the paths as provided:

```bash
export BIREFNET_INPUTS_DIR=.cache/birefnet/parity-inputs
export BIREFNET_CONVERTED_ROOT=.cache/birefnet/converted
export BIREFNET_PARITY_OUTPUT=.cache/birefnet/parity-results.json
export CUDA_VISIBLE_DEVICES=
```

The verified reference comparison ran on CPU without a GPU. Keep `CUDA_VISIBLE_DEVICES` empty to reproduce the CPU path. The pinned reference reads images with OpenCV and resizes them using `cv2.resize(..., interpolation=cv2.INTER_LINEAR)` in [`utils.path_to_image`](https://github.com/ZhengPeng7/BiRefNet/blob/847fd9c325820b8b1649306d9f5afe0daf937f39/utils.py#L11-L22). Package processing therefore requires `opencv-python-headless`. Public checkpoint downloads use pinned revisions and require no Hugging Face token. The pinned [`inference.py`](https://github.com/ZhengPeng7/BiRefNet/blob/847fd9c325820b8b1649306d9f5afe0daf937f39/inference.py) can use CUDA bf16 autocast, which these CPU results do not cover.

| Step                | Availability and required inputs                        | Runtime and extras                                                              | Resources and evidence                                                  | Outputs                                        |
| ------------------- | ------------------------------------------------------- | ------------------------------------------------------------------------------- | ----------------------------------------------------------------------- | ---------------------------------------------- |
| Get Assets          | Runnable                                                | Git; network access                                                             | CPU; fetches the pinned source submodule                                | `vendor/birefnet`                              |
| Check Data          | Runnable                                                | `uv`; `birefnet`; `BIREFNET_INPUTS_DIR`                                         | CPU; creates deterministic synthetic RGB inputs                         | Three files under `$BIREFNET_INPUTS_DIR`       |
| Generate References | Not applicable: parity compares the reference directly. | None                                                                            | No separate reference-generation step                                   | None                                           |
| Convert Checkpoints | Runnable                                                | `uv`; `birefnet` with `vendor`; source submodule; `BIREFNET_CONVERTED_ROOT`     | CPU; network access for public pinned checkpoints                       | One `save_pretrained` directory per checkpoint |
| Smoke-Test Loading  | Runnable                                                | `uv`; `birefnet`; converted checkpoints                                         | CPU; loads local files only                                             | Model and image-processor load results         |
| Run Parity Checks   | Runnable                                                | `uv`; `birefnet` with `vendor`; source; checkpoints; inputs; parity output path | CPU; at least 1.5 GiB available RAM; public checkpoint access as needed | Pytest results and per-image metrics JSON      |

## Get Assets

Initialize the pinned source checkout:

```bash
bash models/birefnet/reproduce/get-assets.sh
```

## Check Data

Create the three deterministic synthetic 1024×1024 RGB inputs used by the parity comparison:

```bash
bash models/birefnet/reproduce/check-data.sh
```

The generated inputs are numerical diagnostics and do not establish performance on real-world images.

## Generate References

Not applicable: the parity test runs the pinned source directly against each converted model, so no separate reference artifacts are generated.

## Convert Checkpoints

Convert all 16 public checkpoints. The script verifies missing and unexpected state-dict keys before saving each converted `save_pretrained` artifact:

```bash
bash models/birefnet/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

Load each saved model and image processor with `from_pretrained` from the local conversion directory before parity comparison:

```bash
bash models/birefnet/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

The script runs vendor parity first, then the remaining package tests. The parity test downloads each pinned checkpoint from its public Hub revision and checks its SHA-256 against package metadata. It writes per-image metrics and input hashes to the JSON path in `$BIREFNET_PARITY_OUTPUT`.

```bash
bash models/birefnet/reproduce/run-parity-checks.sh
```

## Results and Limitations

The fixed inputs are synthetic RGB patterns generated deterministically by the package script. The CPU comparison uses PyTorch `2.13.0+cu130`; the original inference script's CUDA bf16 autocast path is not covered by these results.

The figures below are existing CPU observations; this guide migration did not rerun the comparison.

**Swin numerical correspondence.**

The [pinned BiRefNet Swin implementation](https://github.com/ZhengPeng7/BiRefNet/blob/847fd9c325820b8b1649306d9f5afe0daf937f39/models/backbones/swin_v1.py) normalizes inputs and pads feature maps to window multiples. It then shifts and partitions the padded map, applies attention, reverses the windows and shift, and crops the padding. The [timm 1.0.27 Swin implementation](https://github.com/huggingface/pytorch-image-models/blob/v1.0.27/timm/models/swin_transformer.py) shifts before padding and crops before reversing the shift. At 1024×1024 input, the four stage grids are 256, 128, 64, and 32 pixels. None is divisible by the 12-pixel Swin-L window, so the order changes which boundary cells share a window. The package adapter preserves the source order and builds its attention mask from the padded, shifted grid. BiRefNet masks prohibited positions with `-inf`; the shared adapter accepts a mask value so MVANet can preserve its source value of `-100`.

The pinned source's manual attention path scales QKᵀ, adds relative-position bias and the shifted-window mask, applies softmax and attention dropout, then multiplies by V. With `SDPA_enabled=True`, it passes Q, K, V, and the combined bias/mask to PyTorch scaled dot-product attention. That operation performs the same stages together. Fused SDPA kernels can round differently from separate matrix and softmax operations. They are distinct calculation paths, so their difference is not merely operation-order rounding. See the [pinned BiRefNet attention code](https://github.com/ZhengPeng7/BiRefNet/blob/847fd9c325820b8b1649306d9f5afe0daf937f39/models/backbones/swin_v1.py) and [PyTorch SDPA documentation](https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html).

With reference `SDPA_enabled=True` and timm's CPU default `fused_attn=False`, Swin-L stage errors were `2.86e-6 / 2.90e-7`, `4.77e-6 / 4.08e-7`, `2.96e-4 / 1.27e-5`, and `1.42e-4 / 4.49e-6`. Swin-T values were `2.86e-6 / 3.99e-7`, `3.81e-6 / 3.69e-7`, `7.34e-5 / 4.21e-6`, and `1.53e-5 / 6.29e-7`. These comparisons use different attention paths and do not isolate operation-order rounding. Timm SDPA produced identical inspected backbone stages and final masks for the cluttered-input diagnostic. The full checkpoint parity runner remains the acceptance test.

**Final-output parity.**

Use three fixed 1024×1024 RGB inputs for a typical foreground, fine boundaries, and a cluttered background. The [parity amendment](https://github.com/creative-graphic-design/design-generators/issues/592#issuecomment-7332682205) specifies these cases. Preserve image hashes and keep input files outside git. Run the source and converted model on identical normalized tensors with the same device, dtype, and dependency versions. Record each image's sigmoid-mask maximum absolute difference and thresholded pixel agreement. Store source revisions, environment details, input hashes, and commands with the results. Investigate any failed threshold without relaxing it.

The CPU comparison used PyTorch `2.13.0+cu130`. Across 48 identical-tensor model comparisons, maximum sigmoid-mask error was `5.29289246e-05`; thresholded agreement was at least `99.9999702%`. All 48 preprocessing comparisons were exactly equal. Across 48 end-to-end comparisons, including bilinear mask restoration to each original image size, maximum error was `4.54485416e-05` and minimum agreement was `99.9999046%`. The generated JSON contains the three input hashes and per-image measurements. These results do not cover the original inference script's CUDA bf16 autocast path. The README parity badge remains `not-verified` until independent verification of the updated suite is complete.
