# Reproducing Layout FID Parity

This guide helps contributors rerun the Layout-FID evaluator's unit and original-implementation agreement checks. The runnable conversion steps cover the LayoutFlow-hosted RICO25 and PubLayNet LayoutNet checkpoints; here, `--source` identifies checkpoint provenance rather than the layout-generation method.

Workflow order: get assets, check data, generate references, convert checkpoints, smoke-test local loading, then run parity checks.

## Prerequisites

Run commands from the repository root. Keep the original sources under `vendor/` read-only; generated reference batches and converted evaluators are written under `.cache/layout-fid`.

| Step                | Availability and required inputs                                                                         | Runtime and extras        | Resources and evidence                                                       | Outputs                                                              |
| ------------------- | -------------------------------------------------------------------------------------------------------- | ------------------------- | ---------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| Get Assets          | Runnable                                                                                                 | CPU; `layout-fid`         | Stage the source checkout and released files under `vendor/`                 | Printed source URLs and expected local paths                         |
| Check Data          | Not applicable: this workflow uses precomputed reference statistics and has no dataset preparation step. | None                      | None                                                                         | None                                                                 |
| Generate References | Runnable                                                                                                 | CPU; `layout-fid`         | No original assets required; deterministic two-layout batch                  | `.cache/layout-fid/references/tiny-layout-batch.pt`                  |
| Convert Checkpoints | Runnable                                                                                                 | CPU; `layout-fid[vendor]` | LayoutFlow checkpoints and statistics under `vendor/layout-flow/pretrained/` | Converted evaluator directories under `.cache/layout-fid/converted/` |
| Smoke-Test Loading  | Runnable                                                                                                 | CPU; `layout-fid`         | Both converted evaluator directories; one feature extraction each            | Printed feature shapes                                               |
| Run Parity Checks   | Runnable                                                                                                 | CPU; `layout-fid[vendor]` | Staged original sources and checkpoints; fail-closed parity tests            | Pytest pass, skip, or failure results                                |

## Get Assets

The asset script prints source URLs and expected local paths; it does not download files. Stage the LayoutFlow checkout and its released FID checkpoint and statistics files at the listed locations before converting. The LayoutDM and RALF FIDNetV3 families remain outside these LayoutFlow conversion steps.

| Source family          | Original source                                                                                                                                                                                                                                                             | Local files used by the workflow                                                                                             |
| ---------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| `layoutflow`           | [LayoutFlow source repository](https://github.com/julianguerreiro/LayoutFlow) and [checkpoint host](https://huggingface.co/JulianGuerreiro/LayoutFlow)                                                                                                                      | `vendor/layout-flow/pretrained/fid_rico.pth.tar`, `fid_publaynet.pth.tar`, and `FIDNet_musig_{val,test}_{rico,publaynet}.pt` |
| `layoutdm`             | [LayoutDM release `v1.0.0`](https://github.com/CyberAgentAILab/layout-dm/releases/tag/v1.0.0), asset `layoutdm_starter.zip`                                                                                                                                                 | `vendor/layout-dm/download/fid_weights/FIDNetV3/...`; not used by this workflow                                              |
| `layoutdm` cross-check | 2024 Hub repositories [`layout-fidnet-v3-layoutdm-rico25`](https://huggingface.co/creative-graphic-design/layout-fidnet-v3-layoutdm-rico25) and [`layout-fidnet-v3-layoutdm-publaynet`](https://huggingface.co/creative-graphic-design/layout-fidnet-v3-layoutdm-publaynet) | `model.safetensors`; secondary tensor check outside this workflow                                                            |
| `ralf`                 | Vendored source path `vendor/ralf/image2layout/train/fid/model.py`; record the original weight release before conversion                                                                                                                                                    | PKU10 and CGL FIDNetV3 weights; not used by this workflow                                                                    |
| `ralf` cross-check     | 2024 Hub repositories [`layout-fidnet-v3-ralf-pku10`](https://huggingface.co/creative-graphic-design/layout-fidnet-v3-ralf-pku10) and [`layout-fidnet-v3-ralf-cgl`](https://huggingface.co/creative-graphic-design/layout-fidnet-v3-ralf-cgl)                               | `model.safetensors`; secondary tensor check outside this workflow                                                            |

```bash
bash models/layout-fid/reproduce/get-assets.sh
```

## Check Data

Not applicable: this workflow scores layouts against precomputed reference statistics and does not prepare a dataset.

## Generate References

Generate a deterministic CPU batch for parity debugging. The batch is written locally and is not committed.

```bash
bash models/layout-fid/reproduce/generate-references.sh
```

## Convert Checkpoints

Convert the LayoutFlow RICO25 and PubLayNet evaluator checkpoints and their validation and test reference statistics. Each command preserves the original converter arguments and writes a `save_pretrained` directory.

```bash
bash models/layout-fid/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

Load both converted evaluators from their local directories and extract a feature vector.

```bash
bash models/layout-fid/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

Run ordinary package tests followed by gated vendor parity tests. The wrapper sets `PARITY_REQUIRE=1`, so missing required original assets fail the parity run instead of being reported as skips.

```bash
bash models/layout-fid/reproduce/run-parity-checks.sh
```

## Results and Limitations

Record the actual pass, skip, and failure counts from each run. A passing command suite establishes only the checks represented by those tests; it does not claim a new full-run training result.
