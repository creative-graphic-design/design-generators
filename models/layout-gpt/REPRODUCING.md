# Reproducing LayoutGPT Agreement

This guide checks that the package picks the same examples, builds the same prompts, and parses answers the same way as the original LayoutGPT code. The input is one query from the NSR-1K counting set with three examples.

The checks take no API key and never call a language model. They say nothing about the quality of generated layouts.

## Prerequisites

Run all commands from the repository root on a machine with Git and `uv`. A CPU is enough, and there are no weights to download. The original code and the NSR-1K files come together in one Git submodule.

| Step                      | Availability and required inputs                      | Runtime and extras            | Resources and evidence | Outputs                                                  |
| ------------------------- | ----------------------------------------------------- | ----------------------------- | ---------------------- | -------------------------------------------------------- |
| Get Assets                | Runnable                                              | Git                           | Network                | `vendor/layout-gpt`                                      |
| Check Data                | Not applicable: the data comes with the original code | None                          | None                   | None                                                     |
| Generate References       | Runnable                                              | `uv run --package layout-gpt` | CPU                    | `.cache/layout-gpt/vendor-golden.json`                   |
| Save Prompt Configuration | Runnable                                              | `uv run --package layout-gpt` | CPU                    | `.cache/layout-gpt/prompt-config/layout_gpt_config.json` |
| Smoke-Test Loading        | Runnable                                              | `uv run --package layout-gpt` | CPU                    | A success message                                        |
| Run Parity Checks         | Runnable                                              | `uv run --package layout-gpt` | CPU                    | Pytest result                                            |

## Get Assets

Download the original code and the NSR-1K files.

```bash
bash models/layout-gpt/reproduce/get-assets.sh
```

## Check Data

Not applicable: the data files are part of the original source checkout.

## Generate References

This step is optional. It runs the original code and saves its prompts, selected example ids, and parsed answers as JSON so that you can read them. The comparison below makes its own copy and does not use this file.

```bash
bash models/layout-gpt/reproduce/generate-references.sh
```

If the original code is in another folder, add `--vendor-root <path>`. A relative path starts at the repository root.

## Save Prompt Configuration

Save the prompt and parser settings.

```bash
bash models/layout-gpt/reproduce/save-prompt-configuration.sh
```

## Smoke-Test Loading

Reload the saved settings with `from_pretrained` and convert a sample answer into the package's output format.

```bash
bash models/layout-gpt/reproduce/smoke-test-loading.sh
```

```text
LayoutGPT loading smoke passed.
```

## Run Parity Checks

Run the original code and the package on the same query and compare them. The tests cover the selected example ids, the chat and completion prompts, and the parsed 2D and 3D answer lines.

```bash
bash models/layout-gpt/reproduce/run-parity-checks.sh
```

Two of the three tests need the original code. They are skipped, not failed, if it is missing. Check that pytest reports `3 passed`.

## Results and Limitations

All comparisons are exact matches. The [README](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-gpt/README.md#parity-results) lists them.

The `k-similar` comparison gives both programs the same small made-up embeddings, so CLIP itself is not tested. The `spatial` setting is not compared.
