# Reproducing Parse-Then-Place Agreement

This guide downloads the authors' RICO finetune checkpoint, converts it, and checks the placement stage, which turns layout constraints into boxes. The check compares the package with a direct [`🤗transformers`](https://huggingface.co/docs/transformers/index) call on the same checkpoint. It does not run the original project's code.

The parser stage, which turns a description into constraints, is only loaded. The [README](https://github.com/creative-graphic-design/design-generators/blob/main/models/parse-then-place/README.md#bias-risks-and-limitations) explains why its results should not be trusted yet.

## Prerequisites

Run all commands from the repository root on a machine with `uv`. Two steps need one CUDA GPU. Set `GPU_ID` to its index or UUID, for example with `export GPU_ID=0`. All files stay under `.cache/parse-then-place/`.

| Step                | Availability and required inputs                             | Runtime and extras                  | Resources and evidence | Outputs                                           |
| ------------------- | ------------------------------------------------------------ | ----------------------------------- | ---------------------- | ------------------------------------------------- |
| Get Assets          | Runnable                                                     | `uv run --package parse-then-place` | Network                | `.cache/parse-then-place/assets`                  |
| Check Data          | Not applicable: the test file is used as the authors ship it | None                                | None                   | None                                              |
| Generate References | Runnable                                                     | `uv run --package parse-then-place` | One GPU                | `.cache/parse-then-place/reference/rico-finetune` |
| Convert Checkpoints | Runnable                                                     | `uv run --package parse-then-place` | CPU, network           | `.cache/parse-then-place/converted/rico-finetune` |
| Smoke-Test Loading  | Runnable                                                     | `uv run --package parse-then-place` | CPU                    | One printed line                                  |
| Run Parity Checks   | Runnable                                                     | `uv run --package parse-then-place` | One GPU                | Pytest result                                     |

## Get Assets

Download the parser weights, the RICO finetune placement model, and its train and test records.

```bash
bash models/parse-then-place/reproduce/get-assets.sh
```

## Check Data

Not applicable: the authors' test file needs no preparation.

## Generate References

Load the authors' placement model with `transformers` and generate five layouts for the first test record. The run uses seed 42, temperature 0.7, and at most 500 tokens, as in the original trainer.

```bash
bash models/parse-then-place/reproduce/generate-references.sh "$GPU_ID"
```

## Convert Checkpoints

Write both stages in the layout that `from_pretrained` expects. The step also downloads the base T5 model for the parser.

```bash
bash models/parse-then-place/reproduce/convert-checkpoints.sh
```

A successful conversion does not mean that the parser weights were loaded. The script skips every parser weight whose name a plain T5 does not know, without a message. The original code saves names that start with `model.`, and a plain T5 accepts only names without that prefix. The names in the authors' real file were not checked, so the number of weights that load is unknown.

## Smoke-Test Loading

Load the converted pipeline with `from_pretrained`. The script prints the dataset name and whether the parser and the placement model were found. It does not generate a layout.

```bash
bash models/parse-then-place/reproduce/smoke-test-loading.sh
```

```text
rico True True
```

## Run Parity Checks

Generate the same five layouts through the package and compare the token ids and the decoded text with the saved reference.

```bash
bash models/parse-then-place/reproduce/run-parity-checks.sh "$GPU_ID"
```

The tests are skipped, not failed, if the reference files are missing. Check that pytest reports `2 passed`.

## Results and Limitations

All five layouts match exactly, both as token ids and as text.

The check covers one test record. It loads the authors' checkpoint files on both sides, so it does not test the converted copy. The parser, the other checkpoints, and the full path from description to layout are not compared with the original project.
