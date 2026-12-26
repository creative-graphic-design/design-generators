# Reproducing LayoutDETR

This guide downloads the authors' Ad Banner checkpoint, converts it, and compares its boxes with the original LayoutDETR code on one example banner.

The comparison covers the generator only. Both sides get the same BERT text tokens. The package prepares text differently when you call the pipeline, as the [README](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-detr/README.md#bias-risks-and-limitations) explains, and this guide does not test that part.

Workflow order: get assets, check data, generate references, convert checkpoints, smoke-test loading, then run parity checks.

## Prerequisites

Run all commands from the repository root on a machine with `uv` and one CUDA GPU. Set `GPU_ID` to the index or UUID of that GPU.

Install the packages and fetch the original code:

```bash
uv sync --package layout-detr --extra vendor --locked
git submodule update --init --recursive vendor/layout-detr
```

This repository pins the original LayoutDETR source revision, so you get the version used for the recorded results. The example banner, a lumber store ad with four texts, comes with that code.

| Step                | Availability and required inputs                        | Runtime and extras                              | Resources and evidence | Outputs                                                     |
| ------------------- | ------------------------------------------------------- | ----------------------------------------------- | ---------------------- | ----------------------------------------------------------- |
| Get Assets          | Runnable                                                | `uv run --package layout-detr --extra download` | Network, 2.7 GB        | `.cache/layout-detr/original`                               |
| Check Data          | Not applicable: the banner comes with the original code | None                                            | None                   | None                                                        |
| Generate References | Runnable                                                | `uv run --package layout-detr --extra vendor`   | One GPU, network       | `.cache/layout-detr/reference/lumber2`                      |
| Convert Checkpoints | Runnable                                                | `uv run --package layout-detr --extra vendor`   | One GPU                | `.cache/layout-detr/converted/layout-detr-ad-banner-strict` |
| Smoke-Test Loading  | Runnable                                                | `uv run --package layout-detr`                  | CPU                    | Two printed shapes                                          |
| Run Parity Checks   | Runnable                                                | `uv run --package layout-detr --extra vendor`   | One GPU                | Pytest result                                               |

## Get Assets

Download the released checkpoint from the authors' Google Drive.

```bash
bash models/layout-detr/reproduce/get-assets.sh
```

This guide needs nothing else. The script can also fetch files for training. Add `up-detr` for the starting weights, or `all` for those weights and the full Ad Banner dataset. The authors give 14.7 GB as the size of the dataset.

## Check Data

Not applicable: the example banner needs no preparation.

## Generate References

Run the original generator on the example banner with seed 0. The step saves the prepared input and the resulting boxes.

```bash
bash models/layout-detr/reproduce/generate-references.sh "$GPU_ID"
```

## Convert Checkpoints

Convert the released checkpoint for `from_pretrained`. The step stops if any weight is missing or left over.

```bash
bash models/layout-detr/reproduce/convert-checkpoints.sh "$GPU_ID"
```

The printed report should show 852 for `source_key_count`, `target_key_count`, and `loaded_key_count`.

The script also accepts `--partial` in place of the GPU, which skips weights that do not fit. Use it only to debug loading. It writes to `.cache/layout-detr/converted/layout-detr-ad-banner`, and the checks below do not use that folder.

## Smoke-Test Loading

Load the converted model and place two texts on a blank image. The script prints the shapes of the boxes and labels. Nine is the largest number of elements, and unused rows are masked.

```bash
bash models/layout-detr/reproduce/smoke-test-loading.sh
```

```text
{'bbox_shape': (1, 9, 4), 'labels_shape': (1, 9)}
```

## Run Parity Checks

Feed the saved input to the converted model and compare its boxes with the saved boxes. They must agree within `atol=1e-6` and `rtol=1e-6`.

```bash
bash models/layout-detr/reproduce/run-parity-checks.sh "$GPU_ID"
```

It should report `4 passed`. Missing files make the tests fail.

## Results and Limitations

All 852 weights load, and the boxes agree within the tolerance. The boxes are not identical bit by bit, because the two versions add numbers in a different order. Measured by hand, the differences were:

| Device | Largest difference | Mean difference |
| ------ | -----------------: | --------------: |
| GPU    |          `1.49e-7` |       `3.39e-8` |
| CPU    |          `1.19e-7` |       `1.82e-8` |

The result covers one banner and one seed. The reference does not use the option `--bg-preprocessing=256` from the authors' example command, so it may not match the output of that command.
