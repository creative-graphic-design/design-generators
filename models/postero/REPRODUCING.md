# Reproducing PosterO Checks

This guide checks that the package builds the same prompt, picks the same example, and reads SVG answers in the same way as the original PosterO code. It also checks that both ask the LLM again after an invalid answer.

The checks use one small made-up case and fixed answers instead of an LLM. They need no GPU, dataset, or LLM account, and they say nothing about layout quality.

## Prerequisites

Run all commands from the repository root on a machine with `uv`. Install the package and fetch the original code:

```bash
uv sync --package postero
git submodule update --init vendor/postero
```

If you already have a copy of the original repository, set `POSTERO_VENDOR_ROOT` to its path instead of fetching it.

| Step                      | Availability and required inputs           | Runtime and extras                        | Resources and evidence | Outputs                                                   |
| ------------------------- | ------------------------------------------ | ----------------------------------------- | ---------------------- | --------------------------------------------------------- |
| Get Assets                | Not applicable: there are no weights       | None                                      | None                   | None                                                      |
| Check Data                | Not applicable: the case is in the package | None                                      | None                   | None                                                      |
| Generate References       | Runnable                                   | `uv run --package postero --extra vendor` | CPU, original code     | `models/postero/tests/vendor_parity/golden_metadata.json` |
| Save Prompt Configuration | Runnable                                   | `uv run --package postero`                | CPU                    | `.cache/postero/prompt-config/postero_config.json`        |
| Smoke-Test Loading        | Runnable                                   | `uv run --package postero`                | CPU                    | One printed shape                                         |
| Run Parity Checks         | Runnable                                   | `uv run --package postero --extra vendor` | CPU, original code     | Pytest result                                             |

## Get Assets

Not applicable: PosterO has no weights, and the checks use no dataset.

## Check Data

Not applicable: the test case is part of the package.

## Generate References

Run the original code on the test case and save its results. You can skip this step, because the file is already in the repository. Running it overwrites that file, so use `git diff` to see whether anything changed.

```bash
bash models/postero/reproduce/generate-references.sh
```

## Save Prompt Configuration

Write the default prompt and parser settings to a JSON file.

```bash
bash models/postero/reproduce/save-prompt-configuration.sh
```

## Smoke-Test Loading

Save the settings, load them again with `from_pretrained`, and run the agent with a fixed answer. The script prints the shape of the boxes.

```bash
bash models/postero/reproduce/smoke-test-loading.sh
```

```text
torch.Size([1, 10, 4])
```

The fixed answer has one box. The default settings collect 10 boxes, so the agent asks 10 times and returns the same box 10 times.

## Run Parity Checks

Run the original code and the package on the test case and compare both with the saved results.

```bash
bash models/postero/reproduce/run-parity-checks.sh
```

It should report `1 passed`. The test fails if the original code is missing.

## Results and Limitations

The prompt text, the chosen example, the label and box of the parsed answer, and the number of LLM calls after an invalid answer are all the same.

The case uses the flat prompt form (`plain`) and ranks examples by label. The nested form and feature ranking, which are the package defaults, are not compared with the original code. Answers from a real LLM are not covered.
