# Reproducing LayoutAction

This guide reproduces the original-implementation agreement checks for the released RICO13 and PubLayNet LayoutAction checkpoints. Reference generation and parity cover both datasets; the `from_pretrained` smoke test covers only RICO13. InfoPPT is outside this workflow because its checkpoint is unavailable in the released assets.

Workflow order: download assets, check data applicability, generate references, convert checkpoints, smoke-test local loading, then run parity checks.

## Prerequisites

Run the commands from the repository root. Initialize the original implementation before generating references with `git submodule update --init vendor/layout-action`. The reference and parity scripts use the existing `GPU_ID` environment variable for one available CUDA device index or UUID; each script assigns it to `CUDA_VISIBLE_DEVICES`. The parity wrapper still requires a `GPU_ID` value when CUDA is unavailable; the tests then use CPU if PyTorch reports no CUDA device.

The asset script downloads the released Google Drive resources by default. To use an existing resource directory instead, pass its path with `--source-dir PATH`; the script copies those files into `.cache/layout-action/original` and checks the required checkpoints. Relative paths are resolved from the repository root.

| Step                | Availability and required inputs                                                                                                    | Runtime and extras                                | Resources and evidence                                                                                                             | Outputs                                                                                                                 |
| ------------------- | ----------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| Get Assets          | Runnable                                                                                                                            | `uv run --package layout-action --extra download` | Network access or an existing `--source-dir PATH`; host CPU and disk for the original checkpoints; no GPU selection                | `.cache/layout-action/original/asset_manifest.json` and the required checkpoint files                                   |
| Check Data          | Not applicable: reference generation uses fixed synthetic action-token batches, so this package has no independent data-check step. | None                                              | No data audit is run                                                                                                               | No output                                                                                                               |
| Generate References | Runnable                                                                                                                            | `uv run --package layout-action --extra vendor`   | Both released checkpoints and initialized original source; one CUDA device via `GPU_ID`; seed 42 is recorded                       | `.cache/layout-action/references/<dataset>/<command>.pt` and `.json` for both datasets and all three reference commands |
| Convert Checkpoints | Runnable                                                                                                                            | `uv run --package layout-action --extra convert`  | Both released checkpoints; host CPU; the script does not select a CUDA device                                                      | `.cache/layout-action/converted/layout-action-rico13` and `.cache/layout-action/converted/layout-action-publaynet`      |
| Smoke-Test Loading  | Runnable                                                                                                                            | `uv run --package layout-action`                  | Converted RICO13 checkpoint; uses the package's default device; no CUDA setting is supplied                                        | Prints the generated `bbox`, `labels`, and `mask` shapes                                                                |
| Run Parity Checks   | Runnable                                                                                                                            | `uv run --package layout-action pytest`           | Original source, both checkpoints, generated references, and `GPU_ID`; tests use `cuda:0` when PyTorch detects CUDA, otherwise CPU | Pytest results for both datasets and all three generation commands                                                      |

## Get Assets

See the [asset script](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-action/reproduce/get-assets.sh) for the download command.

By default it passes `--download` and `--output-dir .cache/layout-action/original`, then writes `asset_manifest.json`.

The required files are `pretrained_model_resources/Ours/rico.pth` and `pretrained_model_resources/Ours/publaynet.pth`. The InfoPPT checkpoint is optional and outside this guide.

```bash
bash models/layout-action/reproduce/get-assets.sh
```

To stage existing resources instead of downloading them, pass `--source-dir PATH` followed by the existing resource directory to the same script. The script copies that directory into the cache and fails if either required checkpoint is missing.

## Check Data

Not applicable: reference generation uses fixed synthetic action-token batches, so this package has no independent data-check step.

## Generate References

See the [reference script](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-action/reproduce/generate-references.sh) for the original-model command chain.

It uses both downloaded checkpoints with `--dataset rico` and `--dataset publaynet`, `--asset-dir .cache/layout-action/original`, and `--output-dir .cache/layout-action/references`.

The script passes `--seed 42`, `--eval-command all`, and `--num-batches 2` to generate `random_generate`, `category_generate`, and `completion_generate` references for both datasets.

The script writes one `.pt` tensor artifact and one `.json` metadata file for each command under `.cache/layout-action/references/{rico,publaynet}/`.

Set `GPU_ID` as described in Prerequisites before running the script.

```bash
bash models/layout-action/reproduce/generate-references.sh
```

## Convert Checkpoints

See the [conversion script](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-action/reproduce/convert-checkpoints.sh) for the strict conversion command chain.

The script uses `--dataset rico` and `--dataset publaynet` with `--checkpoint` paths under `.cache/layout-action/original/pretrained_model_resources/Ours/`.

It writes the converted checkpoints to `.cache/layout-action/converted/layout-action-rico13` and `.cache/layout-action/converted/layout-action-publaynet`, then prints both conversion reports.

```bash
bash models/layout-action/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

See the [loading script](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-action/reproduce/smoke-test-loading.sh) for the RICO13 loading command.

It loads the converted checkpoint with `from_pretrained` using local files only. It generates one layout with seed 42, four inference steps, and greedy sampling, then prints the `bbox`, `labels`, and `mask` shapes.

```bash
bash models/layout-action/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

See the [parity script](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-action/reproduce/run-parity-checks.sh) for the pytest command.

It sets `LAYOUT_ACTION_VENDOR_ROOT=vendor/layout-action/LayoutAction` and `LAYOUT_ACTION_ASSET_DIR=.cache/layout-action/original`.

It also sets `LAYOUT_ACTION_REFERENCE_DIR=.cache/layout-action/references`.

It runs `uv run --package layout-action pytest models/layout-action/tests -m vendor_parity` for both datasets and all three generation commands.

The suite strictly converts each original checkpoint in a temporary directory.

It compares the checkpoint digest, logits, generated token sequences, forced category labels, and decoded `bbox`, `labels`, and `mask` values with the saved references.

The parity conversion is temporary and does not replace the saved checkpoints from Convert Checkpoints.

```bash
bash models/layout-action/reproduce/run-parity-checks.sh
```

## Results and Limitations

The package README records passing parity results for two strict conversions, six fixed-input logit cases, six sampled-sequence cases, two forced-label cases, and six decoded-layout cases. These results cover only the two released datasets, RICO13 and PubLayNet; the release does not provide the InfoPPT checkpoint. The local loading smoke covers RICO13 only.

The README's [Parity Results](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-action/README.md#parity-results) section records the measured criteria and results.
