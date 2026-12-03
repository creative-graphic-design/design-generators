# Reproducing MVANet inference agreement

This walkthrough converts the released `Model_80.pth` checkpoint and compares package predictions with the official inference implementation on a CPU Colab runtime. The agreement case uses one deterministic synthetic 381 × 517 RGB image.

Workflow order: initialize the pinned source submodule, download the checkpoint, convert it, run the source and package comparisons, then smoke-test local loading.

## Setup

From the repository root in a CPU Colab runtime, install the model package and its checkpoint downloader. Keep all weights and outputs under `/content/.cache/mvanet/`.

```bash
git submodule update --init models/mvanet/vendor/MVANet
uv sync --package mvanet --extra download
uv run --package mvanet python -c 'import torch, timm; print(torch.__version__)'
mkdir -p /content/.cache/mvanet
```

Download the checkpoint linked by the official repository. Its SHA-256 is recorded in the conversion report.

```bash
uv run --package mvanet --extra download gdown --id 1_gabQXOF03MfXnf3EWDK1d_8wKiOemOv -O /content/.cache/mvanet/Model_80.pth
```

## Convert and compare

Convert the checkpoint, then run the parity runner against the pinned source checkout and the package on CPU. The source implementation hard-codes CUDA in its positional encoding; the runner redirects those device selections to CPU without changing tensor operations. Preprocessing uses the source's PIL bilinear resize and torchvision tensor conversion and normalization.

```bash
uv run --package mvanet python models/mvanet/scripts/convert_original_checkpoint.py --checkpoint DIS5K --source-checkpoint /content/.cache/mvanet/Model_80.pth --output-dir /content/.cache/mvanet/converted
uv run --package mvanet python models/mvanet/scripts/run_vendor_parity.py --checkpoint /content/.cache/mvanet/Model_80.pth --vendor-root models/mvanet/vendor/MVANet --model-path /content/.cache/mvanet/converted --output /content/.cache/mvanet/parity.json
PARITY_REQUIRE=1 MVANET_PARITY_RESULT=/content/.cache/mvanet/parity.json uv run --package mvanet --with pytest pytest models/mvanet/tests/vendor_parity -m vendor_parity -q
```

The runner separately compares (1) source and package outputs for the same normalized tensor, (2) source and package preprocessing tensors, and (3) the end-to-end six-view test-time augmentation result after sigmoid and bilinear resize to the source dimensions. It preserves float mask values through PIL's `F` mode for the end-to-end error metrics, and separately records differences in the source's saved 8-bit output. Mask comparisons require maximum absolute error at most `1e-4` and at least `99.99%` agreement after thresholding at `0.5`; preprocessing must be exactly equal. It records the input and checkpoint hashes and per-comparison metrics in JSON. The original checkpoint's inference keys are loaded into the source model using the official inference script's key filtering; the conversion report records ignored training-only keys.

The shared [`laygen.nn.swin_transformer`](https://github.com/creative-graphic-design/design-generators/blob/main/lib/laygen/src/laygen/nn/swin_transformer.py) adapter preserves the source's pad, shift, mask, reverse-shift, and crop order with mask value `-100`. MVANet uses manual attention (`use_sdpa=False`) because the original MVANet Swin implementation computes scaled QKᵀ, adds relative-position bias and the shifted-window mask, then applies softmax and attention dropout. See [BiRefNet's explanation of the shared Swin attention paths](https://github.com/creative-graphic-design/design-generators/blob/main/models/birefnet/REPRODUCING.md#swin-numerical-correspondence).

## Results

The named CPU High-RAM Colab run used PyTorch `2.13.0+cu130` with CUDA unavailable. On the deterministic 381 × 517 fixture, the same-tensor sigmoid-mask maximum error was `1.96695328e-6` with `100%` binary agreement. Source and package preprocessing tensors were exactly equal. The end-to-end float mask, including six-view augmentation, sigmoid, and PIL bilinear resize with float values preserved, had maximum error `4.47034836e-7` and `100%` binary agreement. The source's saved 8-bit output matched the package output at every pixel. Input SHA-256: `a86d8d0a54ea90c4cd3e5385010dcdb33869a74d8f2687ea48c620c08659caba`; checkpoint SHA-256: `ffec20a382b0a1832786438475e8b912a03be727a0e3197e7ab039153fb3bc46`. The README parity badge remains `not-verified` until an independent rerun confirms these results.

## Smoke test

Use an RGB image at `.cache/mvanet/input.jpg` and load the converted checkpoint through the public pipeline.

```bash
uv run --package mvanet python models/mvanet/scripts/smoke_from_pretrained.py --model-path .cache/mvanet/converted
```

## Scope and provenance

The source repository is pinned at `edecec5db30c1c40d5204c630ec3779a428795ee`. The upstream source code is MIT licensed. The authors published `Model_80.pth`, but the release materials do not state a separate license for the checkpoint. The released checkpoint's training subset is not identified, so no subset-specific claim is made.

Reference tensors, converted files, and downloaded weights are local generated assets. They are not committed.
