# Reproducing MVANet inference agreement

This walkthrough converts the released `Model_80.pth` checkpoint and compares package predictions with the official inference implementation on a CPU Colab runtime. The parity input matrix contains a deterministic synthetic 1024 × 1024 image, a deterministic synthetic 517 × 381 image, and a redistributable 4160 × 3120 forest photograph.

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

Download the natural-image case from [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Image_of_a_forest.jpg), which publishes the image under CC0 1.0. The runner verifies its recorded SHA-256 in the final parity JSON.

```bash
curl -L https://upload.wikimedia.org/wikipedia/commons/a/af/Image_of_a_forest.jpg -o /content/.cache/mvanet/natural_forest.jpg
```

## Convert and compare

Convert the checkpoint, then run the vendor-parity acceptance test on CPU. The test invokes the parity runner against both the pinned source checkout and the converted package, then checks the runner's saved per-case metrics. The source implementation hard-codes CUDA in its positional encoding; the runner redirects those device selections to CPU without changing tensor operations. Preprocessing uses the source's PIL bilinear resize and torchvision tensor conversion and normalization.

```bash
uv run --package mvanet models/mvanet/scripts/convert_original_checkpoint.py --checkpoint DIS5K --source-checkpoint /content/.cache/mvanet/Model_80.pth --output-dir /content/.cache/mvanet/converted
PARITY_REQUIRE=1 MVANET_PARITY_CHECKPOINT=/content/.cache/mvanet/Model_80.pth MVANET_PARITY_VENDOR_ROOT=models/mvanet/vendor/MVANet MVANET_PARITY_MODEL_PATH=/content/.cache/mvanet/converted MVANET_PARITY_NATURAL_IMAGE=/content/.cache/mvanet/natural_forest.jpg MVANET_PARITY_RESULT=/content/.cache/mvanet/parity.json uv run --package mvanet --with pytest --with ttach==0.0.3 pytest models/mvanet/tests/vendor_parity -m vendor_parity -q
```

The test launches the runner, which compares (1) source and package outputs for the same normalized tensor, (2) source and package preprocessing tensors, and (3) end-to-end masks through six-view test-time augmentation, sigmoid, and bilinear restoration to each original image size. It records float-mask metrics and the separate 8-bit output differences for every case. Preprocessing tensors must be exactly equal. Sigmoid masks must have a maximum absolute error of at most `1e-4` and at least `99.99%` agreement after thresholding at `0.5`; these acceptance limits are recorded in the [issue #591 parity amendment](https://github.com/creative-graphic-design/design-generators/issues/591#issuecomment-7373636067). The 8-bit output comparison is diagnostic and does not add an acceptance criterion. The JSON records input and checkpoint hashes and per-case metrics. The original checkpoint's inference keys are loaded into the source model using the official inference script's key filtering; the conversion report records ignored training-only keys.

The shared [`laygen.nn.swin_transformer`](https://github.com/creative-graphic-design/design-generators/blob/main/lib/laygen/src/laygen/nn/swin_transformer.py) adapter preserves the source's pad, shift, mask, reverse-shift, and crop order with mask value `-100`. MVANet uses manual attention (`use_sdpa=False`) because the original MVANet Swin implementation computes scaled QKᵀ, adds relative-position bias and the shifted-window mask, then applies softmax and attention dropout. See [BiRefNet's explanation of the shared Swin attention paths](https://github.com/creative-graphic-design/design-generators/blob/main/models/birefnet/REPRODUCING.md#swin-numerical-correspondence).

## Results

The CPU High-RAM Colab run tested two deterministic synthetic inputs and the 4160 × 3120 CC0 forest photograph. Source and package preprocessing tensors were exactly equal in all cases. Its measured results were:

| Input case                 | Same-tensor maximum error | End-to-end maximum error | Binary agreement | Returned 8-bit differences |
| -------------------------- | ------------------------: | -----------------------: | ---------------: | -------------------------: |
| Synthetic 1024 × 1024      |           `1.66893005e-6` |          `3.87430191e-7` |           `100%` |                   8 pixels |
| Synthetic 517 × 381        |           `1.96695328e-6` |          `4.47034836e-7` |           `100%` |                   0 pixels |
| Natural forest 4160 × 3120 |           `2.26497650e-6` |          `9.83476639e-7` |           `100%` |                  70 pixels |

The returned 8-bit masks differed at 78 pixels across all cases, with a maximum float difference of `0.0039215721`; this diagnostic is separate from the acceptance criteria. The natural-image checksum is listed below; the checkpoint checksum is recorded in [the package configuration](https://github.com/creative-graphic-design/design-generators/blob/main/models/mvanet/pyproject.toml). All three cases met the parity criteria on an independent CPU rerun.

| Asset                | SHA-256                                                            |
| -------------------- | ------------------------------------------------------------------ |
| Natural forest image | `fad0d6b48507ac4d6792430a01470b60f926aae1ab8097ae85d8bea55d036819` |

The three-case run used Python `3.11.18`, PyTorch `2.13.0+cu130`, NumPy `2.4.6`, Pillow `12.3.0`, torchvision `0.28.0+cu130`, and `ttach==0.0.3`; the parity runner sets one PyTorch thread. A controlled repeat of the 1024 × 1024 case on an AMD EPYC 7B12 CPU changed only PyTorch CPU dispatch: AVX2 produced same-tensor and end-to-end maximum errors of `1.6689300537109375e-6` and `3.8743019104003906e-7`, with 8 differing 8-bit pixels; `ATEN_CPU_CAPABILITY=default` produced `1.519918441772461e-6` and `3.5762786865234375e-7`, with 4 differing pixels. Both had exact preprocessing, `100%` binary agreement, and passed. PyTorch used MKL and NumPy used OpenBLAS `0.3.31.188.0`. These results demonstrate that low-`1e-6` error values and 8-bit diagnostic counts can vary with CPU dispatch. Acceptance uses the maximum absolute float-mask error limit of `1e-4` and the binary-agreement minimum of `99.99%`; 8-bit pixel counts are not a criterion.

## Smoke test

Load the converted checkpoint and image processor from the local output directory. This command checks loading only; it does not run inference.

```bash
uv run --package mvanet models/mvanet/scripts/smoke_from_pretrained.py --model-path .cache/mvanet/converted
```

## Scope and provenance

The source repository is pinned to the [MVANet source commit](https://github.com/qianyu-dlut/MVANet/commit/edecec5db30c1c40d5204c630ec3779a428795ee). The upstream source code is MIT licensed. The authors published `Model_80.pth`, but the release materials do not state a separate license for the checkpoint. The released checkpoint's training subset is not identified, so no subset-specific claim is made.

Reference tensors, converted files, and downloaded weights are local generated assets. They are not committed.
