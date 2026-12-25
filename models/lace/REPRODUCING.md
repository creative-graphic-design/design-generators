# Reproducing LACE Agreement

This walkthrough prepares the public PubLayNet and RICO25 checkpoints, converts them, and runs the available loading and original-checkpoint checks. The public archive does not include a RICO13 checkpoint.

Workflow order: get assets, check data, record reference metadata, convert checkpoints, smoke-test loading, run parity checks, then review results and limitations.

Run these commands from the repository root. The wrappers also change to the repository root before running, so cache paths remain repository-relative. They use `uv run --package lace` with the package's default dependencies.

Set `GPU_ID` to one CUDA device index before GPU steps. Each GPU wrapper accepts it as its only positional argument and sets `CUDA_VISIBLE_DEVICES` from that value.

## Prerequisites

Install Git and uv, and use a checkout with network access for the LACE source submodule and public asset archive. Asset download and checkpoint conversion need no GPU. Reference metadata, parity, and loading smoke steps each select one CUDA device through `GPU_ID`.

| Step                | Availability and required inputs                                                      | Runtime and extras                                                                                                                               | Resources and evidence                                                             | Outputs                                                                                      |
| ------------------- | ------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| Get Assets          | Runnable                                                                              | `uv run --package lace`; no optional extra is selected; a fresh checkout and network access are required.                                        | Git initializes the LACE submodule; the asset script downloads the public archive. | `.cache/lace/original/model.tar.gz`, `publaynet_best.pt`, and `rico25_best.pt`.              |
| Check Data          | Not applicable: this checkpoint workflow has no separate dataset-preparation command. | No command or extra.                                                                                                                             | Agreement checks load checkpoint files directly.                                   | No data-preparation artifacts.                                                               |
| Generate References | Runnable                                                                              | `uv run --package lace`; no optional extra is selected; run after Get Assets with one `GPU_ID`.                                                  | One CUDA device; the wrapper records seed 123 for each dataset.                    | PubLayNet and RICO25 `metadata.json` files under `.cache/lace/reference/`.                   |
| Convert Checkpoints | Runnable                                                                              | `uv run --package lace`; no optional extra is selected; requires the PubLayNet and RICO25 files from Get Assets.                                 | Checkpoints are loaded on CPU.                                                     | Two converted pipelines and their `README.md` files under `.cache/lace/converted/`.          |
| Smoke-Test Loading  | Runnable                                                                              | `uv run --package lace`; no optional extra is selected; run after conversion with one `GPU_ID`.                                                  | One CUDA device; the wrapper loads each pipeline with `--device cuda`.             | One terminal line per pipeline with bounding-box shape, label shape, and an in-range result. |
| Run Parity Checks   | Runnable                                                                              | `uv run --package lace`; no optional extra is selected; run after Get Assets with one `GPU_ID`; RICO13 is skipped when its checkpoint is absent. | One CUDA device; pytest runs the LACE vendor-parity module.                        | Pytest results in the terminal; no result files are written.                                 |

## Get Assets

```bash
bash models/lace/reproduce/get-assets.sh
```

This step initializes `vendor/lace`, downloads and extracts `model.tar.gz` from the public LACE dataset repository, and prints the downloaded archive path. The public archive supplies `.cache/lace/original/model/publaynet_best.pt` and `.cache/lace/original/model/rico25_best.pt`.

## Check Data

Not applicable: the agreement steps consume the downloaded checkpoints directly and have no separate dataset-preparation or validation command.

## Generate References

```bash
bash models/lace/reproduce/generate-references.sh "$GPU_ID"
```

The wrapper records metadata for PubLayNet and RICO25 with seed 123. It writes `.cache/lace/reference/publaynet/metadata.json` and `.cache/lace/reference/rico25/metadata.json`; it does not run the original model or generate reference tensors.

## Convert Checkpoints

```bash
bash models/lace/reproduce/convert-checkpoints.sh
```

The wrapper clears and recreates `.cache/lace/converted/lace-publaynet` and `.cache/lace/converted/lace-rico25`. Each directory receives a [`🧨diffusers`](https://huggingface.co/docs/diffusers/index) pipeline saved with `save_pretrained` and a `README.md` model card.

## Smoke-Test Loading

```bash
bash models/lace/reproduce/smoke-test-loading.sh "$GPU_ID"
```

The wrapper loads both converted pipelines with `from_pretrained`, moves each to CUDA, and samples one layout using seed 0 and two inference steps. Expected output:

```text
lace-publaynet (1, 25, 4) (1, 25) True
lace-rico25 (1, 25, 4) (1, 25) True
```

The final value is true when every generated bounding-box coordinate is between 0 and 1.

## Run Parity Checks

```bash
bash models/lace/reproduce/run-parity-checks.sh "$GPU_ID"
```

With the public archive, expect 2 passed and 1 skipped because `rico13_best.pt` is absent. The test checks output shapes `(1, 25, 4)` and `(1, 25)`, and verifies bounding boxes are in the range 0 to 1.

## Results and Limitations

The staged LACE training evidence for PubLayNet and RICO25 is recorded in [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/lace/TRAINING.md), including S0-S4 commands, artifacts, and full TEST evaluation-path parity. The full training comparison has not been run to completion and has no result yet.

The package README records exact denoiser-logit results for PubLayNet and RICO25 in [Parity Results](https://github.com/creative-graphic-design/design-generators/blob/main/models/lace/README.md#parity-results). The parity wrapper above runs checkpoint smoke cases and does not recreate that denoiser comparison. Sampler loops, `beautify`, and conditional generation modes are outside the committed agreement checks.
