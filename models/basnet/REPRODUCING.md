# Reproducing BASNet conversion and parity

This guide converts the BASNet checkpoint released with SmartText and compares the converted model with the original code. On three SmartText demo photos, the two gave exactly the same saliency maps.

The last step also tests BASNet inside the SmartText package, so it needs files from the [SmartText guide](https://github.com/creative-graphic-design/design-generators/blob/main/models/smarttext/REPRODUCING.md).

## Prerequisites

You need Git, `uv`, network access, and one CUDA GPU. Run every command from the repository root. First download the original code and demo photos, and choose a GPU:

```bash
git submodule update --init vendor/smarttext
export GPU_ID='<gpu-id>'
```

Replace `<gpu-id>` with the index of a free GPU.

| Step                | Availability and required inputs                | Runtime and extras          | Resources and evidence | Outputs                                                                  |
| ------------------- | ----------------------------------------------- | --------------------------- | ---------------------- | ------------------------------------------------------------------------ |
| Get Assets          | Runnable                                        | `smarttext` with `download` | Network                | `.cache/smarttext/original/` and `.cache/basnet/original/gdi-basnet.pth` |
| Check Data          | Not applicable: BASNet has no dataset to check. | None                        | None                   | None                                                                     |
| Generate References | Runnable                                        | `basnet` with `vendor`      | One CUDA GPU           | `saliency.pt` and `meta.json` in `.cache/basnet/references/`             |
| Convert Checkpoints | Runnable                                        | `basnet`                    | CPU                    | `.cache/basnet/converted/basnet-gdi/`                                    |
| Smoke-Test Loading  | Runnable                                        | `basnet`                    | CPU                    | None                                                                     |
| Run Parity Checks   | Runnable                                        | `basnet` and `smarttext`    | One CUDA GPU           | Test results                                                             |

To run only the package tests, which need no checkpoint or GPU:

```bash
uv run --package basnet --with pytest --with pytest-cov pytest models/basnet/tests -m "not vendor_parity"
```

## Get Assets

This step downloads the two SmartText checkpoints and copies the BASNet one, `gdi-basnet.pth`, to BASNet's folder.

```bash
bash models/basnet/reproduce/get-assets.sh
```

The script stops if the BASNet file does not have this checksum:

| File                                    | SHA-256                                                            |
| --------------------------------------- | ------------------------------------------------------------------ |
| `.cache/basnet/original/gdi-basnet.pth` | `765035edb07d31207e12be8a692c04dbbff98703ebd33ee5dcc7b75219fe0140` |

## Check Data

Not applicable: the comparison uses three demo photos that come with the original SmartText code.

## Generate References

This step runs the original BASNet code on three demo photos and saves its saliency maps for the comparison.

```bash
bash models/basnet/reproduce/generate-references.sh
```

## Convert Checkpoints

This step converts the checkpoint into a model folder that `from_pretrained` can load. It stops if any weight is missing or unexpected.

```bash
bash models/basnet/reproduce/convert-checkpoints.sh
```

It writes these files:

```text
.cache/basnet/converted/basnet-gdi/config.json
.cache/basnet/converted/basnet-gdi/model.safetensors
.cache/basnet/converted/basnet-gdi/conversion_report.json
```

## Smoke-Test Loading

This step checks that the converted model loads from disk. If it ends without an error, the model loads.

```bash
bash models/basnet/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

This step runs two `pytest` tests. The first compares the converted BASNet with the saved maps from the original code. The second runs the converted SmartText pipeline and compares it with results from the original SmartText code.

For the second test, first run the Generate References and Convert Checkpoints steps of the [SmartText guide](https://github.com/creative-graphic-design/design-generators/blob/main/models/smarttext/REPRODUCING.md). The test fails if their files are missing.

This script does not read `GPU_ID`. To use the GPU you chose, first run `export CUDA_VISIBLE_DEVICES="$GPU_ID"`.

```bash
bash models/basnet/reproduce/run-parity-checks.sh
```

Both tests require exactly equal values. The first one runs on the kind of device that made the saved maps, and it fails if that was a GPU and none is available. A GPU and a CPU can differ by about `6.8e-4` on the same input.

## Results and Limitations

The converted BASNet matched the original code exactly: all 196,608 values in the three 256×256 saliency maps were equal, with both sides run on a GPU.

- Both sides received the same prepared images, so the first test covers the network but not image resizing and normalization.
- The original BASNet code is the copy that comes with SmartText.
- Three photos are enough to show that the conversion is correct, not to measure how good the maps are.
