# Reproducing LayoutGPT Parity

This guide runs LayoutGPT's deterministic prompt and parser checks against the original implementation; it does not claim provider-backed generation quality. The supported input is the NSR-1K counting data in the original source.

Workflow order: get assets, check data, generate references, save prompt configuration, smoke-test loading, then run parity checks.

## Prerequisites

Run the commands from the repository root. Use a CPU Colab runtime with network access for source initialization and package setup. This workflow requires no GPU, learned weights, or provider call.

| Step                      | Availability and required inputs                                                                               | Runtime and extras                   | Resources and evidence                                      | Outputs                                             |
| ------------------------- | -------------------------------------------------------------------------------------------------------------- | ------------------------------------ | ----------------------------------------------------------- | --------------------------------------------------- |
| Get Assets                | Runnable                                                                                                       | Git and network access               | CPU Colab; initializes the original source                  | `vendor/layout-gpt` and its prompt and NSR-1K files |
| Check Data                | Not applicable: the original source supplies the prompt data, with no separate preparation or validation step. | —                                    | —                                                           | —                                                   |
| Generate References       | Runnable                                                                                                       | `uv` package `layout-gpt`            | CPU Colab; deterministic local generation, no provider call | `.cache/layout-gpt/vendor-golden.json`              |
| Save Prompt Configuration | Runnable                                                                                                       | `uv` package `layout-gpt`            | CPU Colab; no model weights                                 | `.cache/layout-gpt/prompt-config`                   |
| Smoke-Test Loading        | Runnable                                                                                                       | `uv` package `layout-gpt`            | CPU Colab; reloads local prompt configuration               | Verified layout output                              |
| Run Parity Checks         | Runnable                                                                                                       | `uv` package `layout-gpt` and pytest | CPU Colab; regenerates deterministic goldens in process     | Parity test results                                 |

## Get Assets

Initialize the original prompt and NSR-1K source used by the deterministic checks.

```bash
bash models/layout-gpt/reproduce/get-assets.sh
```

## Check Data

Not applicable: the original source supplies the prompt data, and this package has no independent data-preparation check.

## Generate References

Generate an inspectable golden artifact. If the source is elsewhere, pass `--vendor-root PATH`; relative paths are resolved from the repository root.

```bash
bash models/layout-gpt/reproduce/generate-references.sh
```

## Save Prompt Configuration

Save the prompt and parser configuration used by the agent at runtime.

```bash
bash models/layout-gpt/reproduce/save-prompt-configuration.sh
```

## Smoke-Test Loading

Reload the saved configuration and check conversion of a parsed result to the package layout output.

```bash
bash models/layout-gpt/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

The test regenerates its golden data in process, so it cannot pass by reading a stale generated artifact.

```bash
bash models/layout-gpt/reproduce/run-parity-checks.sh
```

## Results and Limitations

No reproduction run is claimed here. The generated JSON is an inspectable artifact; parity checks cover deterministic prompt, selection, and parser behavior without calling a provider.
