---
icon: material/replay
tags:
  - posterllama
  - reproducibility
---

# Reproducing PosterLlama Prompt and Parser Agreement

This guide checks that the package writes the same prompts as the original PosterLlama code and reads its HTML answers in the same way. Everything runs on a CPU.

It does not generate poster layouts, because the package cannot run the PosterLlama model yet.

For the comparison alone, run only [Run Parity Checks](#run-parity-checks). The steps on assets, conversion, and loading show how the package saves and loads its settings.

## Prerequisites

Run all commands from the repository root on a machine with `uv`. Fetch the original code with `git submodule update --init vendor/posterllama`.

Convert Checkpoints also needs the authors' checkpoint, described under Get Assets, and a folder named `models/codeLlama-7b-hf`. The step only checks that both exist, so an empty folder is enough: `mkdir -p models/codeLlama-7b-hf`. Do not put a language model there. While that folder holds files, every `uv run` in this repository stops with an error about a missing `pyproject.toml`.

| Step                | Availability and required inputs          | Runtime and extras             | Resources and evidence | Outputs                                           |
| ------------------- | ----------------------------------------- | ------------------------------ | ---------------------- | ------------------------------------------------- |
| Get Assets          | Runnable                                  | `uv run --package posterllama` | Network                | File list, or the downloaded checkpoint           |
| Check Data          | Not applicable: the checks use no dataset | None                           | None                   | None                                              |
| Generate References | Runnable                                  | `uv run --package posterllama` | CPU, original code     | `.cache/posterllama/reference/prompt_parser.json` |
| Convert Checkpoints | Runnable                                  | `uv run --package posterllama` | CPU, checkpoint file   | `.cache/posterllama/converted`                    |
| Smoke-Test Loading  | Runnable                                  | `uv run --package posterllama` | CPU                    | One printed shape                                 |
| Run Parity Checks   | Runnable                                  | `uv run --package posterllama` | CPU, original code     | Two pytest results                                |

## Get Assets

List the files in the authors' Hub repository. This downloads nothing.

```bash
bash models/posterllama/reproduce/get-assets.sh
```

Add `--download` to fetch `pytorch_model.bin`. The last line of output is the file's nested Hub snapshot-cache path, but Convert Checkpoints expects the file directly in `.cache/posterllama/original`. This command downloads the file and links it there:

```text
checkpoint_path="$(bash models/posterllama/reproduce/get-assets.sh --download | tail -n 1)" && ln -sfn "$(realpath "$checkpoint_path")" .cache/posterllama/original/pytorch_model.bin
```

## Check Data

Not applicable: the checks use fixed text samples and no dataset.

## Generate References

Write the five prompts and the parsed box from the original code to a JSON file. The script also compares them with the package and stops at the first difference.

```bash
bash models/posterllama/reproduce/generate-references.sh
```

## Convert Checkpoints

Save the package settings together with a fixed sample answer. The step checks that the checkpoint and the language model exist, but it does not convert or save any weights. The result cannot generate layouts.

```bash
bash models/posterllama/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

Load the saved folder with `from_pretrained`, parse the sample answer, and print the shape of the boxes. The script does not print the model type.

```bash
bash models/posterllama/reproduce/smoke-test-loading.sh
```

```text
(1, 1, 4)
```

## Run Parity Checks

Run the package tests, then compare the package with the original code. The comparison covers five prompts and one parsed rectangle. It does not run full-generation parity, which would compare generated layouts.

```bash
bash models/posterllama/reproduce/run-parity-checks.sh
```

The second pytest run should report `2 passed`. It fails if the original code is missing. It does not need the files from the earlier steps.

## Results and Limitations

All five prompts match the original templates byte for byte, and the parsed box and label are the same.

The guide says nothing about the quality of PosterLlama layouts or the released weights. To generate layouts, follow the original repository.
