# Reproducing Parse-Then-Place Agreement Checks

This guide checks converted Parse-Then-Place checkpoints for the RICO finetune placement model. It covers placement output agreement, checkpoint conversion, and local loading. Parser flattening is checked for conversion and loading; full parser parity is not demonstrated.

Run commands from the repository root with the workspace installed. Each wrapper invokes `uv run --package parse-then-place`; no extra package group is required. Before Generate References and Run Parity Checks, set `GPU_ID` to one visible GPU index or UUID (for example, run `export GPU_ID=0`). Those wrappers set `CUDA_VISIBLE_DEVICES` to the selected device. Commands use the package cache under `.cache/parse-then-place/`.

Workflow order: Get Assets, Check Data, Generate References, Convert Checkpoints, Smoke-Test Loading, then Run Parity Checks.

## Prerequisites

| Step                | Availability and required inputs                                                     | Runtime and extras                                                                                                  | Resources and evidence                                   | Outputs                                                                               |
| ------------------- | ------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| Get Assets          | Runnable                                                                             | `uv` workspace; no extra group                                                                                      | Network access and disk space                            | Original assets under `.cache/parse-then-place/assets`                                |
| Check Data          | Not applicable: no independent data preparation or validation command is documented. | N/A                                                                                                                 | N/A                                                      | No prepared-data output                                                               |
| Generate References | Runnable                                                                             | `uv` workspace; no extra group                                                                                      | One selected CUDA GPU; seed 42 and one RICO example      | Placement reference files under `.cache/parse-then-place/reference/rico-finetune`     |
| Convert Checkpoints | Runnable                                                                             | `uv` workspace; [`🤗transformers`](https://huggingface.co/docs/transformers/index) downloads the parser base model | CPU and network access                                   | Converted RICO finetune files under `.cache/parse-then-place/converted/rico-finetune` |
| Smoke-Test Loading  | Runnable                                                                             | `uv` workspace; no extra group                                                                                      | CPU; converted files must exist                          | Dataset name and component availability on stdout                                     |
| Run Parity Checks   | Runnable                                                                             | `uv` workspace; no extra group                                                                                      | One selected CUDA GPU; generated reference and assets    | Pytest report for stage-2 placement                                                   |

Get Assets downloads the parser state, the RICO stage-2 finetune checkpoint, and RICO stage-2 finetune train and test records. Reference generation and parity use the selected GPU.

## Get Assets

Download the original assets used by the RICO finetune workflow with [get-assets.sh](https://github.com/creative-graphic-design/design-generators/blob/main/models/parse-then-place/reproduce/get-assets.sh).

```bash
bash models/parse-then-place/reproduce/get-assets.sh
```

## Check Data

Not applicable: the package has no separate data preparation or validation command.

## Generate References

Generate outputs for one test example with seed 42. The runner retains its defaults of five returned sequences, temperature 0.7, and maximum length 500. The [generate-references.sh](https://github.com/creative-graphic-design/design-generators/blob/main/models/parse-then-place/reproduce/generate-references.sh) wrapper requires the selected GPU ID.

```bash
bash models/parse-then-place/reproduce/generate-references.sh "$GPU_ID"
```

## Convert Checkpoints

Convert the RICO finetune placement checkpoint and parser state into local pipeline files with [convert-checkpoints.sh](https://github.com/creative-graphic-design/design-generators/blob/main/models/parse-then-place/reproduce/convert-checkpoints.sh).

```bash
bash models/parse-then-place/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

Load the converted local pipeline with `from_pretrained` and print its dataset name and whether parser and placement components loaded. [smoke-test-loading.sh](https://github.com/creative-graphic-design/design-generators/blob/main/models/parse-then-place/reproduce/smoke-test-loading.sh) does not run inference.

```bash
bash models/parse-then-place/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

Compare stage-2 placement token IDs and decoded outputs with the generated reference for the stored example using [run-parity-checks.sh](https://github.com/creative-graphic-design/design-generators/blob/main/models/parse-then-place/reproduce/run-parity-checks.sh).

```bash
bash models/parse-then-place/reproduce/run-parity-checks.sh "$GPU_ID"
```

## Results and Limitations

The reference generator uses the package's `transformers` wrapper, and its metadata records `vendor_code_executed` as false. A passing parity run establishes exact stage-2 token-ID and decoded-text agreement for the stored example, not direct execution of the original implementation. Parser flattening has conversion and loading checks, but this guide does not claim full parser parity.
