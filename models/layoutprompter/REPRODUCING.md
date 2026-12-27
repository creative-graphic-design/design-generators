# Reproducing LayoutPrompter Agreement

This guide checks that the package builds the same prompt, picks the same examples, and parses an answer the same way as the original LayoutPrompter code. The input is one fixed WebUI request that gives the element types and asks for their positions.

The checks take no API key and never call a language model. They say nothing about the quality of generated layouts.

## Prerequisites

Run all commands from the repository root on a machine with Git and `uv`. A CPU is enough, and there are no weights or datasets to download. The original code is a Git submodule.

| Step                      | Availability and required inputs                         | Runtime and extras                | Resources and evidence | Outputs                                    |
| ------------------------- | -------------------------------------------------------- | --------------------------------- | ---------------------- | ------------------------------------------ |
| Get Assets                | Runnable                                                 | Git                               | Network                | `vendor/ms-layout-generation/`             |
| Check Data                | Not applicable: the fixed request is part of the package | None                              | None                   | None                                       |
| Generate References       | Runnable                                                 | `uv run --package layoutprompter` | CPU                    | `.cache/layoutprompter/vendor-golden.json` |
| Save Prompt Configuration | Not applicable: the loading step also saves              | None                              | None                   | None                                       |
| Smoke-Test Loading        | Runnable                                                 | `uv run --package layoutprompter` | CPU                    | `.cache/layoutprompter/prompt-config/`     |
| Run Parity Checks         | Runnable                                                 | `uv run --package layoutprompter` | CPU                    | Pytest result                              |

The reference script does not create its output folder, so create it first:

```bash
mkdir -p .cache/layoutprompter
```

## Get Assets

Download the original LayoutPrompter code.

```bash
bash models/layoutprompter/reproduce/get-assets.sh
```

## Check Data

Not applicable: the fixed request is defined in the package.

## Generate References

This step is optional. It runs the original code and saves its prompt, selected example ids, and parsed answer as JSON so that you can read them. The comparison below makes its own copy and does not use this file.

```bash
bash models/layoutprompter/reproduce/generate-references.sh
```

## Save Prompt Configuration

Not applicable: the next step saves the prompt configuration and reloads it.

## Smoke-Test Loading

Save a prompt configuration, reload it with `from_pretrained`, and print its dataset name. An offline stand-in replaces the language model.

```bash
bash models/layoutprompter/reproduce/smoke-test-loading.sh
```

```text
webui
```

## Run Parity Checks

Run the original code and the package on the same request and compare them. One test covers the prompt bytes, the two selected example ids, and the parsed labels and boxes.

```bash
bash models/layoutprompter/reproduce/run-parity-checks.sh
```

The test is skipped, not failed, if the original code is missing. Check that pytest reports `1 passed`.

## Results and Limitations

All three comparisons are exact matches. The [README](https://github.com/creative-graphic-design/design-generators/blob/main/models/layoutprompter/README.md#parity-results) lists them.

Only the `label` condition with the `seq` text format on WebUI is covered. The other conditions, the other datasets, and the `html` format are not compared with the original code.
