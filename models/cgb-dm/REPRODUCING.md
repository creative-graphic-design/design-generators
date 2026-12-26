# Reproducing CGB-DM Checks

This guide converts a CGB-DM checkpoint that you trained on PKU PosterLayout, loads it, and compares this package with the original code. There are no released weights to download, so you need your own checkpoint first: [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/cgb-dm/TRAINING.md) explains how to train one and holds the scores of trained models.

Workflow order: get assets, check data, generate references, convert checkpoints, smoke-test loading, then run parity checks.

## Prerequisites

Run the commands from the repository root. Before you start:

- Install the packages with `uv sync --package cgb-dm --extra vendor --extra training`. The last step needs both extras.
- Check out the original code with `git submodule update --init vendor/layout-dit`.
- Put your training checkpoint at `.cache/cgb-dm/checkpoints/example.ckpt`.
- Set `GPU_ID` to the index of one CUDA device, for example `export GPU_ID=0`.

| Step                | Availability and required inputs    | Runtime and extras                                           | Resources and evidence                      | Outputs                                                  |
| ------------------- | ----------------------------------- | ------------------------------------------------------------ | ------------------------------------------- | -------------------------------------------------------- |
| Get Assets          | Runnable                            | `cgb-dm`                                                     | none                                        | Printed directory; nothing is downloaded                 |
| Check Data          | Not applicable: no separate command | none                                                         | none                                        | none                                                     |
| Generate References | Runnable                            | `cgb-dm`                                                     | One GPU; the PKU PosterLayout data          | Metadata and image list under `.cache/cgb-dm/reference/` |
| Convert Checkpoints | Runnable                            | `cgb-dm`                                                     | Your checkpoint                             | `.cache/cgb-dm/converted/pku/`                           |
| Smoke-Test Loading  | Runnable                            | `cgb-dm`                                                     | The converted pipeline                      | Printed shape of the boxes                               |
| Run Parity Checks   | Runnable                            | `cgb-dm` with the `vendor` and `training` extras, and `pytz` | One GPU; data, image list and original code | Pytest report                                            |

## Get Assets

The data archive must be downloaded by hand, from the link in the [LayoutDiT README](https://github.com/yuli0103/LayoutDiT#download-data). It is about 13 GB. Extract it so that the PKU PosterLayout files are in `.cache/cgb-dm/datasets/pku/split`, where the later steps read them.

This command downloads nothing. It prints a reminder that names another directory, `.cache/cgb-dm/original-assets/datasets/`. Use the path above instead.

```bash
bash models/cgb-dm/reproduce/get-assets.sh
```

## Check Data

Not applicable: the next step stops with an error if the data is missing.

## Generate References

This writes the list of PKU training images in the order the original code reads them, plus a metadata file. It does not run the model.

```bash
bash models/cgb-dm/reproduce/generate-references.sh
```

## Convert Checkpoints

This turns the training checkpoint into a pipeline directory for `from_pretrained`.

```bash
bash models/cgb-dm/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

This loads the converted pipeline, runs one sampling step on a blank image, and prints the shape of the boxes. Expect `(1, 16, 4)`.

```bash
bash models/cgb-dm/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

This runs the original code and this package side by side with `pytest`. Missing data is an error, not a skipped test.

```bash
bash models/cgb-dm/reproduce/run-parity-checks.sh
```

## Results and Limitations

The checks cover PKU PosterLayout only: the first three training examples, one pass through the network, and one training step. They use newly initialized weights, not your converted checkpoint. In the training step, both sides use a copy of the original network, so it checks only this package's training code. The checks do not cover CGL, the complete 100-step sampling, or the quality of the layouts.
