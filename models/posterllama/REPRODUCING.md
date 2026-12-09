---
icon: material/replay
tags:
  - posterllama
  - reproducibility
---

# Reproducing PosterLLaMA Prompt and Parser Agreement

This guide shows package contributors how to inspect assets, compare prompt and parser behavior with the original source, create a local parser smoke artifact, and run the focused checks. These steps do not reproduce full image-conditioned poster generation. Run commands from the repository root; the wrappers invoke Python through `uv run --package posterllama`.

Workflow order: Get Assets, Check Data, Generate References, Convert Checkpoints, Smoke-Test Loading, then Run Parity Checks.

## Prerequisites

The reference and parity steps require the original source at `vendor/posterllama`. The local parser recipe also requires a raw checkpoint and a CodeLLaMA or LLaMA backbone directory at `models/codeLlama-7b-hf`.

| Step                | Availability and required inputs                                    | Runtime and extras             | Resources and evidence                         | Outputs                                                                                                            |
| ------------------- | ------------------------------------------------------------------- | ------------------------------ | ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| Get Assets          | Runnable                                                            | `uv` workspace; no extra group | Network for Hub metadata; download is optional | File listing and, when downloaded, the checkpoint path in the nested Hub cache under `.cache/posterllama/original` |
| Check Data          | Not applicable: no separate data preparation or validation wrapper. | N/A                            | N/A                                            | No prepared-data output                                                                                            |
| Generate References | Runnable                                                            | `uv` workspace; no extra group | CPU and initialized original-source submodule  | Prompt and parser references at `.cache/posterllama/reference/prompt_parser.json`                                  |
| Convert Checkpoints | Runnable                                                            | `uv` workspace; no extra group | CPU; checkpoint and local backbone paths       | Parser smoke recipe at `.cache/posterllama/converted`                                                              |
| Smoke-Test Loading  | Runnable                                                            | `uv` workspace; no extra group | CPU                                            | Bounding-box shape printed to stdout                                                                               |
| Run Parity Checks   | Runnable                                                            | `uv` workspace and pytest      | CPU and initialized original-source submodule  | Package test report and prompt/parser comparisons                                                                  |

## Get Assets

The [get-assets wrapper](https://github.com/creative-graphic-design/design-generators/blob/main/models/posterllama/reproduce/get-assets.sh) lists files in the configured Hub repository. By default it only inspects metadata; pass `--download` to fetch `pytorch_model.bin`. The [asset script](https://github.com/creative-graphic-design/design-generators/blob/main/models/posterllama/scripts/download_original_assets.py) prints the downloaded file's nested Hub snapshot-cache path.

```bash
bash models/posterllama/reproduce/get-assets.sh
```

The conversion wrapper expects a flat cache path. To download the checkpoint and link the printed snapshot file without copying it, run `checkpoint_path="$(bash models/posterllama/reproduce/get-assets.sh --download | tail -n 1)" && ln -sfn "$(realpath "$checkpoint_path")" .cache/posterllama/original/pytorch_model.bin` from the repository root.

## Check Data

Not applicable: this package has no separate data preparation or validation wrapper.

## Generate References

Generate five prompt-template comparisons and one parser comparison against the original source. The wrapper writes the results to `.cache/posterllama/reference/prompt_parser.json` and needs the initialized `vendor/posterllama` source.

```bash
bash models/posterllama/reproduce/generate-references.sh
```

## Convert Checkpoints

The [conversion wrapper](https://github.com/creative-graphic-design/design-generators/blob/main/models/posterllama/reproduce/convert-checkpoints.sh) checks that the raw checkpoint alias and local backbone path exist, then saves the configured parser smoke recipe. The [conversion script](https://github.com/creative-graphic-design/design-generators/blob/main/models/posterllama/scripts/convert_original_checkpoint.py) does not map or save model weights, so this step does not produce a runnable full-generation model.

```bash
bash models/posterllama/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

Load the saved recipe with `from_pretrained`, run its deterministic parser smoke input, and print the bounding-box tensor shape. Expected stdout is `(1, 1, 4)`; it does not print the model type.

```bash
bash models/posterllama/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

The [parity wrapper](https://github.com/creative-graphic-design/design-generators/blob/main/models/posterllama/reproduce/run-parity-checks.sh) runs package tests and then the source-gated pytest suite. The source suite compares five prompt templates and one `html_to_ui.get_bbox()` result; it does not run full-generation parity.

```bash
bash models/posterllama/reproduce/run-parity-checks.sh
```

## Results and Limitations

These checks cover prompt construction, parser agreement, and local loading of a parser smoke recipe. Full image-conditioned generation and checkpoint-weight conversion remain outside this guide's reproduction claims. Full-generation parity requires a raw checkpoint, a base LLM checkpoint path, an image root, JSONL input, a fixed seed, and one selected GPU.
