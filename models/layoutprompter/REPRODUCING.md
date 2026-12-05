# Reproducing LayoutPrompter Agreement

These deterministic CPU checks compare LayoutPrompter prompt bytes, selected exemplars, and parser outputs with the original implementation for one WebUI generation fixture. They do not call an LLM provider or compare generated layouts.

| Agreement case | Dataset | Task   | Input and output formats | Checkpoint |
| -------------- | ------- | ------ | ------------------------ | ---------- |
| Vendor fixture | WebUI   | `gent` | `seq` → `seq`            | None       |

Workflow order: prepare the original source, generate references, smoke-test prompt configuration loading, then run parity checks.

## Prerequisites

Run the commands from the repository root with `uv` available. No provider credentials, learned checkpoint, or external dataset is required. The reference source is the `ms-layout-generation` Git submodule. Package commands use the `layoutprompter` workspace environment; all checks use ordinary host CPU resources.

| Step                      | Availability and required inputs                                                           | Runtime and extras                                   | Resources and evidence                                                            | Outputs                                                            |
| ------------------------- | ------------------------------------------------------------------------------------------ | ---------------------------------------------------- | --------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| Get Assets                | Runnable                                                                                   | Git; no extra inputs                                 | Ordinary host CPU; no model execution                                             | `vendor/ms-layout-generation/`                                     |
| Check Data                | Not applicable: the parity fixture is stored in the package and needs no data preparation. | None                                                 | No external dataset evidence is required                                          | None                                                               |
| Generate References       | Runnable                                                                                   | `uv`, `layoutprompter`; initialized source submodule | Ordinary host CPU; executes original prompt, exemplar-selection, and parser paths | `.cache/layoutprompter/vendor-golden.json`                         |
| Save Prompt Configuration | Not applicable: prompt saving is part of the loading smoke operation.                      | `uv`, `layoutprompter`                               | Ordinary host CPU; the smoke uses `TestModel` without provider calls              | `.cache/layoutprompter/prompt-config/`                             |
| Smoke-Test Loading        | Runnable                                                                                   | `uv`, `layoutprompter`; no additional input          | Ordinary host CPU; saves and reloads prompt configuration                         | `.cache/layoutprompter/prompt-config/`                             |
| Run Parity Checks         | Runnable                                                                                   | `uv`, `layoutprompter`; initialized source submodule | Ordinary host CPU; compares prompt bytes, exemplar ids, and parser arrays         | Pytest result; golden data is regenerated in a temporary directory |

## Get Assets

Initialize the original LayoutPrompter source used by the reference and parity commands.

```bash
bash models/layoutprompter/reproduce/get-assets.sh
```

## Check Data

Not applicable: the deterministic web interface fixture is generated from package-local records and needs no separate data check.

## Generate References

Generate an inspectable JSON reference from the original prompt serializer, exemplar selector, and parser. The parity test generates its own reference in a temporary directory rather than reading this file.

```bash
bash models/layoutprompter/reproduce/generate-references.sh
```

Generated file:

```text
.cache/layoutprompter/vendor-golden.json
```

## Save Prompt Configuration

Not applicable: the existing load smoke test saves and reloads the prompt configuration in one operation.

## Smoke-Test Loading

Save a prompt configuration and reload it with an offline `TestModel`.

```bash
bash models/layoutprompter/reproduce/smoke-test-loading.sh
```

Output:

```text
webui
```

## Run Parity Checks

The vendor parity test compares prompt bytes, selected exemplar ids, and parser labels and bounding boxes. It makes no provider call.

```bash
bash models/layoutprompter/reproduce/run-parity-checks.sh
```

## Results and Limitations

The recorded fixture results are exact prompt-byte, exemplar-id, and parser-array matches. The package README lists the measured cases in [Parity Results](https://github.com/creative-graphic-design/design-generators/blob/main/models/layoutprompter/README.md#parity-results). This workflow covers only the documented WebUI `gent` task with `seq` input and output; it does not test provider-generated layouts or learned checkpoints.
