# Reproducing Layout-Corrector Parity

This guide reproduces the original-implementation agreement checks from a fresh repository checkout.

Workflow order: Get Assets, Generate References, Convert Checkpoints, Smoke-Test Loading, then Run Parity Checks. Smoke-test the converted artifact before parity so a loading failure is found before the comparison suite runs.

## Prerequisites

Run these commands from the repository root. Initialize the original implementations once before downloading assets with `git submodule update --init vendor/layout-corrector vendor/layout-dm`.

| Step                | Availability and required inputs                                 | Runtime and extras                                                                         | Resources and evidence                                                            | Outputs                                                                                                                                                                                       |
| ------------------- | ---------------------------------------------------------------- | ------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Get Assets          | Runnable                                                         | `uv`; `layout-corrector` and `layout-dm` with the `download` extra                         | Network access for the original starter kits                                      | `.cache/layout-corrector/original/layout_corrector_starter.zip`, extracted `.cache/layout-corrector/original/layout_corrector_starter_kit/download`, and `.cache/layout-dm/original/download` |
| Check Data          | Not applicable: no separate data audit is part of this workflow. | Not applicable                                                                             | Not applicable                                                                    | No separate data-audit output                                                                                                                                                                 |
| Generate References | Runnable                                                         | `uv`; `layout-dm` with the `vendor` extra; downloaded LayoutDM starter kit                 | One selected CUDA device; deterministic RICO25 and PubLayNet reference generation | Fixtures under `models/layout-dm/tests/vendor_parity/fixtures/rico25` and `models/layout-dm/tests/vendor_parity/fixtures/publaynet`                                                           |
| Convert Checkpoints | Runnable                                                         | `uv`; `layout-dm` and `layout-corrector` with the `convert` extra; downloaded starter kits | Local checkpoint conversion and file copies                                       | Nested LayoutDM pipelines under `.cache/layout-corrector/converted/layoutdm/`; Layout-Corrector smoke checkpoint under `.cache/layout-corrector/converted/layout-corrector-rico25-smoke`      |
| Smoke-Test Loading  | Runnable                                                         | `uv`; `layout-corrector`; converted RICO25 smoke checkpoint                                | Local deterministic inference; no selected CUDA device argument                   | Printed sequence shape from the loaded pipeline                                                                                                                                               |
| Run Parity Checks   | Runnable                                                         | `uv`; `layout-corrector` with the `vendor` extra; converted nested LayoutDM pipelines      | One selected CUDA device; nine vendor parity checks                               | Pytest results with exact-match and logits-tolerance values                                                                                                                                   |

Replace `"$GPU_INDEX"` in the CUDA steps with one visible CUDA device index or UUID. Each script sets `CUDA_VISIBLE_DEVICES` for its command.

## Get Assets

```bash
bash models/layout-corrector/reproduce/get-assets.sh
```

## Check Data

Not applicable: no separate data audit is part of this workflow.

## Generate References

Generate LayoutDM reference fixtures when refreshing LayoutDM golden files. Layout-Corrector logits parity does not need committed golden tensors, but LayoutDM parity fixtures remain useful for the nested pipeline.
For `rico25` and `publaynet`, the script reads `.cache/layout-dm/original/download` and uses `--sampling deterministic`, `--seed 0`, and `--batch-size 1`.

```bash
bash models/layout-corrector/reproduce/generate-references.sh "$GPU_INDEX"
```

## Convert Checkpoints

Convert the `rico25` and `publaynet` LayoutDM checkpoints, then copy those converted pipelines into the Layout-Corrector parity directory structure. The current LayoutDM conversion script reads the released seed-0 checkpoint for each dataset and does not accept a `--seed` argument. Layout-Corrector logits parity only needs the nested tokenizer and scheduler interface, so the same converted nested LayoutDM pipeline is reused across corrector seeds. Crello-bbox uses the PubLayNet-compatible nested LayoutDM pipeline used by the parity test. The script also converts the RICO25 Layout-Corrector checkpoint for the smoke test from `.cache/layout-corrector/original/layout_corrector_starter_kit/download/pretrained_weights/rico25/layout_corrector/0` with the nested pipeline at `.cache/layout-corrector/converted/layoutdm/rico25/0`.

```bash
bash models/layout-corrector/reproduce/convert-checkpoints.sh
```

Creates LayoutDM pipelines for RICO25 and PubLayNet at seeds 0, 1, and 2, reuses the PubLayNet pipeline for Crello-bbox, and saves the RICO25 smoke checkpoint to `.cache/layout-corrector/converted/layout-corrector-rico25-smoke`.

## Smoke-Test Loading

Load the converted Layout-Corrector checkpoint with `from_pretrained` and run one deterministic correction. The command prints the generated sequence shape.

```bash
bash models/layout-corrector/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

Run the Layout-Corrector vendor parity suite. The script runs `pytest models/layout-corrector/tests/vendor_parity -q -m vendor_parity -s`; it executes nine checks and prints exact-match and logits-tolerance values.

```bash
bash models/layout-corrector/reproduce/run-parity-checks.sh "$GPU_INDEX"
```

## Results and Limitations

The Layout-Corrector logits comparison runs in-process against the original implementation and does not require committed Layout-Corrector golden tensors.
