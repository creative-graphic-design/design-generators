# Reproducing MVANet inference agreement

This guide helps package users convert the released `Model_80.pth` checkpoint and compare MVANet predictions with the pinned source implementation. Parity runs on CPU and covers deterministic synthetic images and a redistributable forest photograph.

Workflow order: Get Assets, Check Data, Generate References, Convert Checkpoints, Smoke-Test Loading, then Run Parity Checks.

## Prerequisites

Run the commands from the repository root with Git, `uv`, and `curl` available. The parity wrapper requires a CPU-only runtime and needs the source submodule, converted checkpoint, released checkpoint, and forest image prepared by Get Assets and Convert Checkpoints. The wrappers keep generated files under `.cache/mvanet/`.

| Step                | Availability and required inputs                                                                                 | Runtime and extras                                            | Resources and evidence                                                          | Outputs                                                                                |
| ------------------- | ---------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- | ------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| Get Assets          | Runnable                                                                                                         | `git`, `uv run --package mvanet --extra download`, and `curl` | Network access and disk space; initializes the pinned source and fetches assets | Source submodule, `.cache/mvanet/Model_80.pth`, and `.cache/mvanet/natural_forest.jpg` |
| Check Data          | Not applicable: Get Assets fetches the source and parity assets; no separate data-check wrapper exists.          | No separate command or extra.                                 | Run Parity Checks requires the converted model and all downloaded inputs.       | No separate outputs.                                                                   |
| Generate References | Not applicable: Run Parity Checks generates source references internally for each input case. | No separate command or extra.                                 | Runs on CPU as part of the final comparison.                                    | Temporary phase tensors are removed after each case comparison.                        |
| Convert Checkpoints | Runnable                                                                                                         | `uv run --package mvanet`                                     | Host CPU and memory for loading the released checkpoint                         | `.cache/mvanet/converted/`                                                             |
| Smoke-Test Loading  | Runnable                                                                                                         | `uv run --package mvanet`                                     | Loads the local model and image processor without running inference             | Successful local `from_pretrained` loading                                             |
| Run Parity Checks   | Runnable                                                                                                         | `uv run --package mvanet --with pytest --with ttach==0.0.3`   | CPU runtime; compares source and package outputs for all three input cases      | Aggregate and per-case JSON reports under `.cache/mvanet/`                             |

## Get Assets

This initializes the pinned source checkout, downloads the released checkpoint with `gdown`, and fetches the CC0 forest photograph from [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Image_of_a_forest.jpg). The wrapper records the asset locations and download commands in [get-assets.sh](https://github.com/creative-graphic-design/design-generators/blob/main/models/mvanet/reproduce/get-assets.sh).

```bash
bash models/mvanet/reproduce/get-assets.sh
```

The checkpoint is saved as `.cache/mvanet/Model_80.pth`; the photograph is saved as `.cache/mvanet/natural_forest.jpg`.

## Check Data

Not applicable: Get Assets fetches the source tree, checkpoint, and forest photograph, and Run Parity Checks verifies that the inputs and converted model are available.

## Generate References

Not applicable: Run Parity Checks creates source and package tensors for each planned input, compares them, and removes the temporary tensors.

## Convert Checkpoints

Convert the released checkpoint to the package format. The wrapper uses the DIS5K checkpoint mapping and writes the model files under `.cache/mvanet/converted/`; see [convert-checkpoints.sh](https://github.com/creative-graphic-design/design-generators/blob/main/models/mvanet/reproduce/convert-checkpoints.sh).

```bash
bash models/mvanet/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

Load the converted model and image processor from the local directory. This checks `from_pretrained` loading only and does not run inference; see [smoke-test-loading.sh](https://github.com/creative-graphic-design/design-generators/blob/main/models/mvanet/reproduce/smoke-test-loading.sh).

```bash
bash models/mvanet/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

Run the three-case CPU comparison with [run-parity-checks.sh](https://github.com/creative-graphic-design/design-generators/blob/main/models/mvanet/reproduce/run-parity-checks.sh). The wrapper uses deterministic synthetic cases. Their dimensions are 1024 × 1024 and 517 × 381 pixels, as defined in the [parity runner](https://github.com/creative-graphic-design/design-generators/blob/main/models/mvanet/scripts/run_vendor_parity.py#L179-L180). The downloaded forest image is used at its original size. For each case, it compares source and package outputs on one normalized input, preprocessing tensors, and final masks after six-view test-time augmentation, sigmoid, and bilinear resizing. The runner maps the source's hard-coded CUDA selections to CPU without changing tensor operations. Preprocessing uses the source PIL bilinear resize and torchvision conversion and normalization, and must match exactly. Mask error must be at most `1e-4` and binary agreement at least `99.99%` at threshold `0.5`; see [the parity criteria](https://github.com/creative-graphic-design/design-generators/issues/591#issuecomment-7373636067). Serialized 8-bit differences are diagnostic only. The JSON records input and checkpoint hashes and per-case metrics.

```bash
bash models/mvanet/reproduce/run-parity-checks.sh
```

The shared [`laygen.nn.swin_transformer`](https://github.com/creative-graphic-design/design-generators/blob/main/lib/laygen/src/laygen/nn/swin_transformer.py) adapter preserves the source's pad, shift, mask, reverse-shift, and crop order with mask value `-100`. MVANet uses manual attention (`use_sdpa=False`) because the original MVANet Swin implementation computes scaled QKᵀ, adds relative-position bias and the shifted-window mask, then applies softmax and attention dropout. See [BiRefNet's explanation of the shared Swin attention paths](https://github.com/creative-graphic-design/design-generators/blob/main/models/birefnet/REPRODUCING.md#swin-numerical-correspondence).

## Results and Limitations

The CPU High-RAM Colab run tested two deterministic synthetic inputs and the CC0 forest photograph at its original size. The synthetic dimensions follow the [parity runner's case definitions](https://github.com/creative-graphic-design/design-generators/blob/main/models/mvanet/scripts/run_vendor_parity.py#L179-L180). Source and package preprocessing tensors were exactly equal in all cases. Its measured results were:

| Input case                 | Same-tensor maximum error | End-to-end maximum error | Binary agreement | Returned 8-bit differences |
| -------------------------- | ------------------------: | -----------------------: | ---------------: | -------------------------: |
| Synthetic 1024 × 1024      |           `1.66893005e-6` |          `3.87430191e-7` |           `100%` |                   8 pixels |
| Synthetic 517 × 381        |           `1.96695328e-6` |          `4.47034836e-7` |           `100%` |                   0 pixels |
| Natural forest (original size) |           `2.26497650e-6` |          `9.83476639e-7` |           `100%` |                  70 pixels |

The returned 8-bit masks differed at 78 pixels across all cases, with a maximum float difference of `0.0039215721`; this diagnostic is separate from the acceptance criteria. All three CPU comparisons meet the parity criteria.

| Asset                     | SHA-256                                                            |
| ------------------------- | ------------------------------------------------------------------ |
| Natural forest image      | `fad0d6b48507ac4d6792430a01470b60f926aae1ab8097ae85d8bea55d036819` |
| `Model_80.pth` checkpoint | `ffec20a382b0a1832786438475e8b912a03be727a0e3197e7ab039153fb3bc46` |

The three-case run used Python `3.11.18`, PyTorch `2.13.0+cu130`, NumPy `2.4.6`, Pillow `12.3.0`, torchvision `0.28.0+cu130`, and `ttach==0.0.3`; the parity runner sets one PyTorch thread. A controlled repeat of the 1024 × 1024 case on an AMD EPYC 7B12 CPU changed only PyTorch CPU dispatch: AVX2 produced same-tensor and end-to-end maximum errors of `1.6689300537109375e-6` and `3.8743019104003906e-7`, with 8 differing 8-bit pixels; `ATEN_CPU_CAPABILITY=default` produced `1.519918441772461e-6` and `3.5762786865234375e-7`, with 4 differing pixels. Both had exact preprocessing, `100%` binary agreement, and passed. PyTorch used MKL and NumPy used OpenBLAS `0.3.31.188.0`. These results demonstrate that low-`1e-6` error values and 8-bit diagnostic counts can vary with CPU dispatch. Acceptance uses the maximum absolute float-mask error limit of `1e-4` and the binary-agreement minimum of `99.99%`; 8-bit pixel counts are not a criterion.

The source repository is pinned to the [MVANet source commit](https://github.com/qianyu-dlut/MVANet/commit/edecec5db30c1c40d5204c630ec3779a428795ee). The upstream source code is MIT licensed. The authors published `Model_80.pth`, but the release materials do not state a separate license for the checkpoint. The released checkpoint's training subset is not identified, so no subset-specific claim is made.

Reference tensors, converted files, and downloaded weights are local generated assets. They are not committed.
