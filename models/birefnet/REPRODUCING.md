# BiRefNet conversion and parity

This package converts all 16 official BiRefNet checkpoints and compares each converted model with the corresponding pinned source implementation. The accepted output criterion is a sigmoid-mask maximum absolute error of at most `1e-4` and at least `99.99%` pixel agreement after thresholding at `0.5`, for each of three fixed 1024×1024 RGB inputs. The [BiRefNet parity amendment](https://github.com/creative-graphic-design/design-generators/issues/592#issuecomment-7332682205) records these criteria.

## Checkpoints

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

Fifteen pinned checkpoint cards declare MIT. The `BiRefNet-DIS5K-TR_TEs` card at revision `487f440314ea7ab8ea7d184861953a4010b55587` does not state a license; this package represents its Hub metadata as `other` and records the omission without inferring a license. Training data has separate dataset terms, and those terms have not been independently cleared for redistribution.

## Conversion

The currently verified setup is a CPU High-RAM Google Colab runtime. Package processing requires `opencv-python-headless` because the pinned reference's [`utils.path_to_image`](https://github.com/ZhengPeng7/BiRefNet/blob/847fd9c325820b8b1649306d9f5afe0daf937f39/utils.py#L11-L22) reads the image with OpenCV and resizes it with `cv2.resize(..., interpolation=cv2.INTER_LINEAR)`. Download only public checkpoint files from their pinned revisions; no Hugging Face token is required. The pinned [`inference.py`](https://github.com/ZhengPeng7/BiRefNet/blob/847fd9c325820b8b1649306d9f5afe0daf937f39/inference.py) uses CUDA bf16 autocast when configured; that GPU execution path is not covered by the CPU results below.

```bash
uv run --package birefnet --extra vendor models/birefnet/scripts/convert_checkpoints.py --checkpoint all --output-root /content/birefnet-converted
```

Converted `save_pretrained` artifacts are written one directory per checkpoint. Conversion checks missing and unexpected state-dict keys before saving.

## Workflow order

Workflow order: check out the pinned source and generate the three fixed inputs, convert all checkpoints, smoke-test local loading, compare reference and package outputs, then run non-parity package tests. The source checkout is `vendor/birefnet` at revision `847fd9c325820b8b1649306d9f5afe0daf937f39`; keep it unchanged. Use the `vendor` extra for commands that import the reference source.

```bash
git submodule update --init vendor/birefnet
uv run --package birefnet models/birefnet/scripts/create_parity_inputs.py --output-dir /content/birefnet-inputs
uv run --package birefnet --extra vendor models/birefnet/scripts/convert_checkpoints.py --checkpoint all --output-root /content/birefnet-converted
uv run --package birefnet models/birefnet/scripts/smoke_all.py --converted-root /content/birefnet-converted
export BIREFNET_VENDOR_REPO=vendor/birefnet
export BIREFNET_CONVERTED_ROOT=/content/birefnet-converted
export BIREFNET_INPUTS_DIR=/content/birefnet-inputs
export BIREFNET_PARITY_OUTPUT=/content/birefnet-parity.json
uv run --package birefnet --extra vendor --with pytest pytest models/birefnet/tests/vendor_parity -m vendor_parity -q
uv run --package birefnet --extra vendor --with pytest pytest models/birefnet/tests -m 'not vendor_parity' -q
```

The parity test downloads the pinned source checkpoints from their public Hub revisions, verifies each SHA-256 value against package metadata, and writes per-image metrics and input hashes to JSON. The fixed inputs are synthetic RGB patterns generated deterministically by the package script; they measure numerical agreement and do not establish performance on real-world images.

The smoke step loads each saved model and image processor with `from_pretrained` from the local conversion directory. It confirms serialization and loading for every configured checkpoint before the parity comparison.

## Swin numerical correspondence

The [pinned BiRefNet Swin implementation](https://github.com/ZhengPeng7/BiRefNet/blob/847fd9c325820b8b1649306d9f5afe0daf937f39/models/backbones/swin_v1.py) normalizes its input, pads the feature map to window multiples, shifts the padded map, applies attention to the resulting windows, reverses the windows and shift, then crops the padding. The [timm 1.0.27 Swin implementation](https://github.com/huggingface/pytorch-image-models/blob/v1.0.27/timm/models/swin_transformer.py) shifts before padding, then crops before undoing the shift. At 1024×1024 input, the four stage grids are 256, 128, 64, and 32 pixels; none is divisible by the 12-pixel Swin-L window. The different order therefore changes which boundary cells share a window. The package adapter uses the source order and builds the attention mask from the padded shifted grid. Prohibited positions use `-inf` for BiRefNet; the shared adapter accepts a mask value so MVANet can preserve its source value of `-100`.

The pinned source's manual attention path scales QKᵀ, adds relative-position bias and the shifted-window mask, applies softmax and attention dropout, then multiplies by V. With `SDPA_enabled=True`, the source passes Q, K, V, and the combined bias/mask to PyTorch scaled dot-product attention, which performs the same stages together. Fused SDPA kernels can round differently from the separate matrix and softmax operations; they are distinct calculation paths, so their difference cannot be described as operation-order rounding alone. These paths are visible in the [pinned BiRefNet attention code](https://github.com/ZhengPeng7/BiRefNet/blob/847fd9c325820b8b1649306d9f5afe0daf937f39/models/backbones/swin_v1.py) and [PyTorch SDPA documentation](https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html).

The earlier stage error measurements—Swin-L maximum absolute / relative errors of `2.86e-6 / 2.90e-7`, `4.77e-6 / 4.08e-7`, `2.96e-4 / 1.27e-5`, and `1.42e-4 / 4.49e-6`; Swin-T values of `2.86e-6 / 3.99e-7`, `3.81e-6 / 3.69e-7`, `7.34e-5 / 4.21e-6`, and `1.53e-5 / 6.29e-7`—were collected with reference `SDPA_enabled=True` and timm's CPU default `fused_attn=False`. They compared different attention calculation paths and do not isolate operation-order rounding. Enabling timm SDPA yielded identical inspected backbone stages and final masks in the single BiRefNet cluttered-input diagnostic; the full checkpoint parity runner remains the acceptance test.

## Final-output parity

Use three fixed RGB images at 1024×1024 that cover a typical foreground, fine boundaries, and a cluttered background, as specified in the [parity amendment](https://github.com/creative-graphic-design/design-generators/issues/592#issuecomment-7332682205). Preserve image hashes and keep the image files outside git. Run the source and converted model on identical normalized tensors with the same device, dtype, and dependency versions. Record each image's sigmoid-mask maximum absolute difference and thresholded pixel agreement. Keep all source revisions, environment details, input hashes, and commands with the generated results. A failed threshold must be investigated; the threshold must not be relaxed.

The CPU High-RAM Google Colab run used PyTorch `2.13.0+cu130` with no GPU and evaluated every checkpoint in a separate process. All 48 identical-tensor model comparisons passed, with maximum sigmoid-mask error `5.29289246e-05` and minimum thresholded agreement `99.9999702%`. All 48 preprocessing comparisons were exactly equal. All 48 end-to-end comparisons, including bilinear mask restoration to each original image size, passed with maximum error `4.54485416e-05` and minimum agreement `99.9999046%`. The three fixed input hashes and all per-image measurements are recorded in the generated JSON. These results do not cover the original inference script's CUDA bf16 autocast path. The README parity badge remains `not-verified` until an independent verification of the updated suite is complete.
