# Reproducing PosterO Checks

These steps compare PosterO's prompt construction, exemplar selection, SVG parsing, and retry behavior with deterministic records and the original implementation. The default checks use a fake provider and make no provider calls. They do not measure generated layout quality. PosterO has no learned checkpoint; the saved artifact contains prompt and parser configuration. The checks use in-memory records and need no dataset or checkpoint inputs.

Workflow order: select the original source, generate reference metadata, save the prompt configuration, smoke-test local loading, then run parity checks.

## Prerequisites

Run commands from the repository root. The pinned `vendor/postero` submodule supplies the original implementation. If it is empty or uninitialized, set `POSTERO_VENDOR_ROOT` to an initialized PosterO checkout outside the repository. The reference and parity scripts use that variable when set and otherwise use `vendor/postero`. Keep real provider outputs and large assets outside git.

Install package dependencies with:

```bash
uv sync --package postero
```

The `vendor` extra supplies dependencies for the original-code checks.

| Step                      | Availability and required inputs                                                            | Runtime and extras                    | Resources and evidence                                       | Outputs                                                          |
| ------------------------- | ------------------------------------------------------------------------------------------- | ------------------------------------- | ------------------------------------------------------------ | ---------------------------------------------------------------- |
| Get Assets                | Not applicable: deterministic checks need no downloaded datasets or learned checkpoints.    | Pinned vendor source described above. | No dataset or learned weights.                               | No generated assets.                                             |
| Check Data                | Not applicable: deterministic checks use in-memory records and need no dataset preparation. | No dataset runtime.                   | CPU fixture records only.                                    | No data artifacts.                                               |
| Generate References       | Runnable                                                                                    | `postero` with `--extra vendor`       | CPU; deterministic fake provider; no GPU or API credentials. | `models/postero/tests/vendor_parity/golden_metadata.json`        |
| Save Prompt Configuration | Runnable                                                                                    | `postero`                             | CPU; no provider call or GPU.                                | `.cache/postero/prompt-config/postero_config.json`               |
| Smoke-Test Loading        | Runnable                                                                                    | `postero`                             | CPU; deterministic fake provider; no GPU or API credentials. | `.cache/postero/smoke/postero_config.json` and the output shape. |
| Run Parity Checks         | Runnable                                                                                    | `postero` with `--extra vendor`       | CPU; deterministic fake provider; no GPU or API credentials. | Pytest result for prompt, exemplar, parser, and retry checks.    |

## Get Assets

Not applicable: deterministic checks need no downloaded datasets or learned checkpoints.

## Check Data

Not applicable: deterministic checks use in-memory records and need no dataset preparation.

## Generate References

This command writes golden metadata from deterministic records and the original implementation.

```bash
bash models/postero/reproduce/generate-references.sh
```

## Save Prompt Configuration

This command saves prompt and parser configuration under `.cache/postero/prompt-config`.

```bash
bash models/postero/reproduce/save-prompt-configuration.sh
```

## Smoke-Test Loading

This command saves and reloads the prompt configuration, then prints the deterministic output shape.

```bash
bash models/postero/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

The required vendor-parity suite compares prompt construction, exemplar selection, parsing, and retry calls.

```bash
bash models/postero/reproduce/run-parity-checks.sh
```

## Results and Limitations

The golden metadata records prompt identity, selected exemplars, parsed layout values, and retry calls. The parity test checks these values against the original implementation and the package. Provider-generated layouts and dataset-level quality are outside this procedure.
