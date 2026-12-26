# Reproducing the LACE Checkpoints

This walkthrough downloads the authors' PubLayNet and RICO25 checkpoints, converts them for this package, and checks that they load and generate layouts. The authors' archive has no RICO13 checkpoint, so RICO13 is skipped.

Workflow order: download the checkpoints, record reference metadata, convert the checkpoints, test that the converted models load, then run the checkpoint tests.

Run every command from the repository root.

## Prerequisites

You need Git, `uv`, network access, and one CUDA GPU. Set `GPU_ID` to the index of that GPU before you start. Three commands take `GPU_ID` as their argument, but only Smoke-Test Loading runs on the GPU.

All steps run in the `lace` environment that `uv` creates, without optional extras.

| Step                | Availability and required inputs                  | Runtime and extras      | Resources and evidence          | Outputs                                                                      |
| ------------------- | ------------------------------------------------- | ----------------------- | ------------------------------- | ---------------------------------------------------------------------------- |
| Get Assets          | Runnable                                          | `uv run --package lace` | network                         | authors' code in `vendor/lace`; checkpoints in `.cache/lace/original/model/` |
| Check Data          | Not applicable: this walkthrough uses no dataset. | none                    | none                            | none                                                                         |
| Generate References | Runnable                                          | `uv run --package lace` | `GPU_ID`                        | `metadata.json` for each dataset in `.cache/lace/reference/`                 |
| Convert Checkpoints | Runnable                                          | `uv run --package lace` | files from Get Assets; no GPU   | two converted models in `.cache/lace/converted/`                             |
| Smoke-Test Loading  | Runnable                                          | `uv run --package lace` | converted models; `GPU_ID`      | one line per model in the terminal                                           |
| Run Parity Checks   | Runnable                                          | `uv run --package lace` | files from Get Assets; `GPU_ID` | test results in the terminal                                                 |

## Get Assets

```bash
bash models/lace/reproduce/get-assets.sh
```

This fetches the authors' code into `vendor/lace`, then downloads and extracts `model.tar.gz` from their [Hugging Face repository](https://huggingface.co/datasets/puar-playground/LACE). You get `publaynet_best.pt` and `rico25_best.pt` in `.cache/lace/original/model/`.

## Check Data

Not applicable: this walkthrough uses only the checkpoints and needs no dataset.

## Generate References

```bash
bash models/lace/reproduce/generate-references.sh "$GPU_ID"
```

This only writes a small `metadata.json` for each dataset, with the checkpoint path and the seed (123). It does not run the original model, and no later step reads these files.

## Convert Checkpoints

```bash
bash models/lace/reproduce/convert-checkpoints.sh
```

This writes `.cache/lace/converted/lace-publaynet` and `.cache/lace/converted/lace-rico25`, deleting any earlier version of these two directories first. Each one holds a [`🧨diffusers`](https://huggingface.co/docs/diffusers/index) pipeline and its model card.

## Smoke-Test Loading

```bash
bash models/lace/reproduce/smoke-test-loading.sh "$GPU_ID"
```

This loads each converted model with `from_pretrained` and generates one layout. It uses only two sampling steps, so the layout itself is not meaningful. Expected output:

```text
lace-publaynet (1, 25, 4) (1, 25) True
lace-rico25 (1, 25, 4) (1, 25) True
```

Each line shows the model name, the shape of the boxes, the shape of the labels, and whether all box values are between 0 and 1.

## Run Parity Checks

```bash
bash models/lace/reproduce/run-parity-checks.sh "$GPU_ID"
```

This runs `pytest` on the authors' PubLayNet and RICO25 checkpoints. Each test converts a checkpoint in memory, generates one layout, and checks the output shapes and that all box values are between 0 and 1. It does not compare the output with the original code.

Expect 2 passed and 1 skipped. The skipped test is RICO13.

## Results and Limitations

This walkthrough checks the released checkpoints and does not train a model. For training commands and results, see [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/lace/TRAINING.md).

The comparison with the original code is separate from this walkthrough. Its results are in the README under [Parity Results](https://github.com/creative-graphic-design/design-generators/blob/main/models/lace/README.md#parity-results): the denoiser and label-conditioned generation match exactly, and the other generation modes and `beautify` have not been compared. To rerun the label-conditioned comparison, you need the [processed datasets](https://github.com/creative-graphic-design/design-generators/blob/main/models/lace/TRAINING.md#data) and the separate Python environment and scoring files from [Regeneration Metadata](https://github.com/creative-graphic-design/design-generators/blob/main/models/lace/TRAINING.md#regeneration-metadata). The exact recorded environment cannot be rebuilt from this repository alone, because its package list is not included. Then run the S4 command in [Stage Evidence](https://github.com/creative-graphic-design/design-generators/blob/main/models/lace/TRAINING.md#stage-evidence).
