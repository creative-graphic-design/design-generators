# Reproducing Layout-Flow Agreement Checks

This guide describes how to reproduce Layout-Flow agreement checks for the released PubLayNet and RICO25 checkpoints, plus an optional package-trained RICO25 checkpoint; it does not run full training.

| Dataset   | Released checkpoint                                                            | Converted pipeline                        | Generated reference                                          |
| --------- | ------------------------------------------------------------------------------ | ----------------------------------------- | ------------------------------------------------------------ |
| PubLayNet | `.cache/layout-flow/original/checkpoints/checkpoint_PubLayNet_LayoutFlow.ckpt` | `.cache/layout-flow/converted/publaynet/` | `.cache/layout-flow/golden/publaynet_vendor_vector_field.pt` |
| RICO25    | `.cache/layout-flow/original/checkpoints/checkpoint_RICO_LayoutFlow.ckpt`      | `.cache/layout-flow/converted/rico25/`    | `.cache/layout-flow/golden/rico25_vendor_vector_field.pt`    |

The optional trained-checkpoint conversion writes `.cache/layout-flow/converted-trained/rico25/`. Reference generation also writes `.cache/layout-flow/golden/summary.json`. Workflow order: get assets, check data, generate references, convert checkpoints, smoke-test loading, then run parity checks.

## Prerequisites

Run the commands from the repository root. The original source in `vendor/layout-flow` is read-only, and downloaded checkpoints, references, and converted pipelines are written under `.cache/layout-flow`. The reproduction scripts support `--help` to show their usage without starting the corresponding operation.

| Step                | Availability and required inputs                                                    | Runtime and extras                                                             | Resources and evidence                                                                                                                                                                                                                                                | Outputs                                                                                                                                           |
| ------------------- | ----------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| Get Assets          | Runnable                                                                            | Layout-Flow package.                                                           | Network access and disk space for the source and checkpoints.                                                                                                                                                                                                         | `vendor/layout-flow` and the two checkpoint files under `.cache/layout-flow/original/checkpoints/`.                                               |
| Check Data          | Not applicable: Layout-Flow has no independent data preparation or validation step. | None.                                                                          | None.                                                                                                                                                                                                                                                                 | None.                                                                                                                                             |
| Generate References | Runnable                                                                            | Layout-Flow package with `vendor` extra.                                       | One CUDA device selected through `CUDA_VISIBLE_DEVICES`; source submodule and both released checkpoints.                                                                                                                                                              | One `*_vendor_vector_field.pt` file per dataset and `summary.json` under `.cache/layout-flow/golden/`.                                            |
| Convert Checkpoints | Runnable                                                                            | Layout-Flow package with `vendor` extra for released checkpoints.              | Released checkpoint files; optionally `.cache/layout-flow/training-runs/rico25/checkpoints/<ckpt>.ckpt`.                                                                                                                                                              | `.cache/layout-flow/converted/publaynet/`, `.cache/layout-flow/converted/rico25/`, and optionally `.cache/layout-flow/converted-trained/rico25/`. |
| Smoke-Test Loading  | Runnable                                                                            | Layout-Flow package.                                                           | Converted PubLayNet and RICO25 pipelines; host CPU.                                                                                                                                                                                                                   | Successful local `from_pretrained` loading and sample inference; no new files.                                                                    |
| Run Parity Checks   | Runnable                                                                            | Layout-Flow package with `vendor` and `training` extras as used by each suite. | One CUDA device selected through `CUDA_VISIBLE_DEVICES`; generated references and released checkpoints. Training-parity inputs are described in [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-flow/TRAINING.md). | Pytest results for checkpoint and training-hook parity; no new reference files.                                                                   |

## Get Assets

This initializes the original Layout-Flow source and downloads the PubLayNet and RICO25 checkpoints.

```bash
bash models/layout-flow/reproduce/get-assets.sh
```

## Check Data

Not applicable: Layout-Flow has no separate data preparation or validation command.

## Generate References

Set `CUDA_VISIBLE_DEVICES` to exactly one available CUDA device index or UUID before running this step. The script generates reference tensors for both released checkpoints by selecting `--dataset all`.

```bash
bash models/layout-flow/reproduce/generate-references.sh
```

The script writes `.cache/layout-flow/golden/publaynet_vendor_vector_field.pt`, `.cache/layout-flow/golden/rico25_vendor_vector_field.pt`, and `.cache/layout-flow/golden/summary.json`.

## Convert Checkpoints

The script converts the released PubLayNet and RICO25 checkpoints, writing a `README.md` into each converted pipeline directory. To convert a newly trained Lightning checkpoint too, pass its repository-root-relative path as the first argument. For example, use `.cache/layout-flow/training-runs/rico25/checkpoints/<ckpt>.ckpt`; output goes to `.cache/layout-flow/converted-trained/rico25/`. The converter accepts the original vendor `model.*` keys and package-local `model.backbone.*` keys. See [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-flow/TRAINING.md) for training launch commands.

```bash
bash models/layout-flow/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

This loads the converted PubLayNet and RICO25 pipelines and runs the existing short sample smoke test on the host CPU.

```bash
bash models/layout-flow/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

Set `CUDA_VISIBLE_DEVICES` to exactly one available CUDA device index or UUID before running this step. The first suite checks both released checkpoints; the second runs the staged training-parity hooks with `PARITY_REQUIRE=1`. See [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-flow/TRAINING.md) for the training configuration list, seed modes, and training-parity rerun notes.

```bash
bash models/layout-flow/reproduce/run-parity-checks.sh
```

## Results and Limitations

This guide documents the commands and expected artifacts; it does not report a new parity run. Running the parity suites does not start full training. See [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-flow/TRAINING.md) for the training procedure and recorded training evidence.
