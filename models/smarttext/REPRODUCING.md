# Reproducing SmartText

This guide downloads the authors' SmartText weights, converts them, and compares each step of the package with the original code on three demo images.

The original code uses CUDA extensions, `roi_align` and `rod_align`, that do not build with current PyTorch. The guide runs the original Python code with this package's PyTorch version of those formulas. The two extensions themselves are therefore not compared.

## Prerequisites

Run all commands from the repository root on a machine with `uv`. Two steps need one CUDA GPU. Set `GPU_ID` to its index or UUID, and use the same GPU for both.

Fetch the original code, which also has the demo images and the font:

```bash
git submodule update --init vendor/smarttext
```

All files stay under `.cache/smarttext/`.

| Step                | Availability and required inputs                       | Runtime and extras                            | Resources and evidence | Outputs                                    |
| ------------------- | ------------------------------------------------------ | --------------------------------------------- | ---------------------- | ------------------------------------------ |
| Get Assets          | Runnable                                               | `uv run --package smarttext --extra download` | Network                | `.cache/smarttext/original`                |
| Check Data          | Not applicable: the images come with the original code | None                                          | None                   | None                                       |
| Generate References | Runnable                                               | `uv run --package smarttext --extra vendor`   | One GPU                | `.cache/smarttext/references`              |
| Convert Checkpoints | Runnable                                               | `uv run --package smarttext --extra convert`  | CPU                    | `.cache/smarttext/converted/smarttext-smt` |
| Smoke-Test Loading  | Runnable                                               | `uv run --package smarttext`                  | CPU                    | One printed line                           |
| Run Parity Checks   | Runnable                                               | `uv run --package smarttext --extra vendor`   | Same GPU               | Pytest result                              |

## Get Assets

Download the scoring model and the BASNet model, and check their SHA-256 hashes.

```bash
bash models/smarttext/reproduce/get-assets.sh
```

The last two lines of output should end in `OK`. The script expects these hashes:

| File                                       | SHA-256                                                            |
| ------------------------------------------ | ------------------------------------------------------------------ |
| `.cache/smarttext/original/SMT.pth`        | `6449d9ba931ea5f6c4688c566ca9542626a5c9e453f732f3ef12345e61f3a85c` |
| `.cache/smarttext/original/gdi-basnet.pth` | `765035edb07d31207e12be8a692c04dbbff98703ebd33ee5dcc7b75219fe0140` |

## Check Data

Not applicable: the demo images and the font need no preparation.

## Generate References

Run the original code on three demo images with the text "ICME 2020 / 6-10 July, London". The step saves the result of every stage, from the attention map to the text color.

```bash
bash models/smarttext/reproduce/generate-references.sh "$GPU_ID"
```

The script turns off cuDNN and TF32 and uses fixed seeds, so that repeated runs give the same numbers. With cuDNN on, the scoring model differs slightly between runs, starting at its first convolution.

## Convert Checkpoints

Convert both models and save them in one folder that `from_pretrained` can load.

```bash
bash models/smarttext/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

Load the converted models and place a short text on a blank 64x64 image. The script prints the shape of the boxes and the label names.

```bash
bash models/smarttext/reproduce/smoke-test-loading.sh
```

```text
{'bbox_shape': (1, 1, 4), 'labels': {0: 'text'}}
```

Only one box fits on this small image.

## Run Parity Checks

Run the converted package on the same three images and compare every stage with the saved results. The three images have 43 proposed boxes in total. All values must be exactly equal.

```bash
bash models/smarttext/reproduce/run-parity-checks.sh "$GPU_ID"
```

The test is skipped, not failed, if the reference files or the converted models are missing. Check that pytest reports `1 passed`.

## Results and Limitations

All stages match exactly on the three images: attention maps, proposed boxes, inputs of the scoring model, scores, best three boxes, and text color.

The result holds for one GPU with the settings above. Between a CPU and a GPU, the BASNet output can differ by about `6.8e-4`. Other images and the original compiled extensions are not covered.
