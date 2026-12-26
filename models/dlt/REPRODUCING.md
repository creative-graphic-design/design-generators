# Reproducing DLT

This guide converts a PubLayNet model that you trained with the original DLT code, loads it, and compares this package with the original code. There are no released weights to download. [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/dlt/TRAINING.md) covers training with this package and the scores of trained models.

Workflow order: get assets, check data, generate references, convert checkpoints, smoke-test loading, then run parity checks.

## Prerequisites

Run the commands from the repository root. Before you start:

- Check out the original code with `git submodule update --init vendor/dlt`.
- Put your trained model directory at `.cache/dlt/original/checkpoint-799`. It must be the directory that the original code saves, not a checkpoint of this package.
- Copy the model's settings file to the name that the conversion script reads: `cp .cache/dlt/original/checkpoint-799/config.json .cache/dlt/original/checkpoint-799/model_config.json`. The original code saves only `config.json`.
- Install both extras with `uv sync --package dlt --extra training --extra vendor`. The last step stops with an error if the `training` extra is missing.
- Set `CUDA_VISIBLE_DEVICES` to one device index, for example `export CUDA_VISIBLE_DEVICES=0`. Two of the scripts require it, although no step uses the GPU.

| Step                | Availability and required inputs              | Runtime and extras                            | Resources and evidence           | Outputs                                   |
| ------------------- | --------------------------------------------- | --------------------------------------------- | -------------------------------- | ----------------------------------------- |
| Get Assets          | Not applicable: supply your own trained model | none                                          | none                             | none                                      |
| Check Data          | Not applicable: no dataset is needed          | none                                          | none                             | none                                      |
| Generate References | Runnable                                      | `dlt` with the `vendor` extra                 | none                             | `.cache/dlt/reference/publaynet-all.json` |
| Convert Checkpoints | Runnable                                      | `dlt`                                         | Your trained model               | `.cache/dlt/converted/publaynet/`         |
| Smoke-Test Loading  | Runnable                                      | `dlt`                                         | The converted pipeline           | Printed shapes of boxes and labels        |
| Run Parity Checks   | Runnable                                      | `dlt` with the `training` and `vendor` extras | Reference file and original code | Pytest report                             |

## Get Assets

Not applicable: the authors have not released weights, so there is nothing to download.

## Check Data

Not applicable: no step in this guide reads a dataset.

## Generate References

This writes a small file that records how to run the original code. It does not run the original model, so it holds no layouts to compare with.

```bash
bash models/dlt/reproduce/generate-references.sh
```

## Convert Checkpoints

This turns the trained model into a pipeline directory for `from_pretrained`. It stops with an error if you have not copied the settings file as described under [Prerequisites](#prerequisites).

```bash
bash models/dlt/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

This loads the converted pipeline, samples a layout, and prints the shapes of the boxes and labels.

```bash
bash models/dlt/reproduce/smoke-test-loading.sh
```

The last line it prints is:

```text
publaynet torch.Size([1, 9, 4]) torch.Size([1, 9]) LayoutGenerationOutput
```

A message about a missing `diffusion_pytorch_model.safetensors` file is expected, because the converted weights are saved as a `.bin` file.

## Run Parity Checks

This runs four tests with `pytest`. One checks that the reference file exists. Two compare the training code with the original: the structure and starting weights of a new model, and one forward pass with its loss on generated layouts. The fourth runs one training step of this package without comparing it.

```bash
bash models/dlt/reproduce/run-parity-checks.sh
```

Expect four passes.

## Results and Limitations

This guide shows that a trained model converts and loads. It does not show that converted models generate the same layouts as the original code, because no test here compares generated layouts.
