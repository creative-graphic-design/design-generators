# Reproducing LayoutDM Agreement

This guide walks a contributor through LayoutDM agreement checks for RICO25 and PubLayNet from a fresh checkout. It generates references with the original implementation, converts both starter checkpoints, and compares the package outputs with those fixtures; it does not reproduce training.

| Dataset   | Checkpoint path under `download/`         | Reference fixtures                                         | Converted pipeline                               |
| --------- | ----------------------------------------- | ---------------------------------------------------------- | ------------------------------------------------ |
| RICO25    | `pretrained_weights/layoutdm_rico/0`      | `models/layout-dm/tests/vendor_parity/fixtures/rico25/`    | `.cache/layout-dm/converted/layoutdm-rico25/`    |
| PubLayNet | `pretrained_weights/layoutdm_publaynet/0` | `models/layout-dm/tests/vendor_parity/fixtures/publaynet/` | `.cache/layout-dm/converted/layoutdm-publaynet/` |

Workflow order: get assets, skip the non-applicable data check, generate references, convert checkpoints, smoke-test local loading, then run parity checks.

Run the commands from the repository root. The reference and parity steps each take one visible CUDA device index or UUID as an argument. Generated reference fixtures stay under `models/layout-dm/tests/vendor_parity/fixtures/`; converted checkpoints stay under `.cache/layout-dm/converted/`.

## Prerequisites

| Step                | Availability and required inputs                                                                                                   | Runtime and extras                                                                                 | Resources and evidence                                                                      | Outputs                                                                                            |
| ------------------- | ---------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| Get Assets          | Runnable                                                                                                                           | Git submodule support; network access; `uv` package `layout-dm`                                    | Ordinary host; the command initializes the original source and downloads the release bundle | `vendor/layout-dm` and `.cache/layout-dm/original/`, including the extracted `download/` directory |
| Check Data          | Not applicable: the package has no independent data-preparation command; the reference script creates its fixed synthetic layouts. | None                                                                                               | No separate data-preparation evidence is produced.                                          | None                                                                                               |
| Generate References | Runnable                                                                                                                           | Downloaded starter bundle and initialized source; `uv` package `layout-dm` with the `vendor` extra | One selected CUDA device; the reference script executes the original implementation         | Tokenizer, denoiser, deterministic sample, and metadata fixtures for RICO25 and PubLayNet          |
| Convert Checkpoints | Runnable                                                                                                                           | Downloaded starter bundle; `uv` package `layout-dm` with the `convert` extra                       | Ordinary host; conversion loads original checkpoint files and saves local pipelines         | `.cache/layout-dm/converted/layoutdm-rico25/` and `.cache/layout-dm/converted/layoutdm-publaynet/` |
| Smoke-Test Loading  | Runnable                                                                                                                           | Both converted checkpoint directories; `uv` package `layout-dm`                                    | Ordinary host; each pipeline loads and runs one deterministic inference step                | Printed output shapes and a local `README.md` in each converted directory                          |
| Run Parity Checks   | Runnable                                                                                                                           | Generated fixtures for both datasets; `uv` package `layout-dm`                                     | One selected CUDA device; the vendor-parity tests compare package outputs with the fixtures | Pytest results for the documented vendor-parity selection                                          |

## Get Assets

This initializes the `vendor/layout-dm` submodule pinned by this checkout, downloads `layoutdm_starter.zip`, and extracts the original release bundle for the later reference and conversion steps.

```bash
bash models/layout-dm/reproduce/get-assets.sh
```

## Check Data

Not applicable: the package has no independent data-preparation command; the reference script creates its fixed synthetic layouts.

## Generate References

This runs the vendored `vendor/layout-dm` implementation for RICO25 and PubLayNet with deterministic sampling, seed 0, and batch size 1. Set `GPU_ID` to one CUDA device index or UUID visible on your machine; the script applies it to both runs. It writes local-only parity fixtures for both datasets:

- `models/layout-dm/tests/vendor_parity/fixtures/<dataset>/tokenizer_io.pt`
- `models/layout-dm/tests/vendor_parity/fixtures/<dataset>/denoiser_forward.pt`
- `models/layout-dm/tests/vendor_parity/fixtures/<dataset>/sample_unconditional.pt`
- `models/layout-dm/tests/vendor_parity/fixtures/<dataset>/meta.json`

```bash
bash models/layout-dm/reproduce/generate-references.sh "$GPU_ID"
```

## Convert Checkpoints

This converts the RICO25 and PubLayNet checkpoints from the downloaded starter bundle into local `Diffusers` pipeline directories. Each output contains model weights, tokenizer files, scheduler and processor configuration, and a `README.md` model card.

Expected local output roots:

```text
.cache/layout-dm/converted/layoutdm-rico25/
.cache/layout-dm/converted/layoutdm-publaynet/
```

```bash
bash models/layout-dm/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

This loads both converted pipeline directories with `from_pretrained` and runs one deterministic inference step for each checkpoint.

```bash
bash models/layout-dm/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

Run the package's vendor-parity test selection with both generated fixture sets. Set `GPU_ID` to one CUDA device index or UUID visible on your machine; the script applies it to the test process.

```bash
bash models/layout-dm/reproduce/run-parity-checks.sh "$GPU_ID"
```

Expected vendor-parity result with both fixture sets present:

```text
6 passed
```

## Results and Limitations

The reference fixtures and converted pipeline directories are local artifacts. This workflow checks the documented RICO25 and PubLayNet cases; it does not train a model or publish checkpoints.
