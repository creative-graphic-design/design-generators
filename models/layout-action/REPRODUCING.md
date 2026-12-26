# Reproducing LayoutAction

This walkthrough converts the released RICO13 and PubLayNet checkpoints and compares them with the original code. If everything works, the last step reports 8 passed tests: the converted models give the same scores, sampled tokens and decoded layouts as the original. The authors' InfoPPT checkpoint is not available, so it is not covered.

Run the steps in the order below, from the repository root.

## Prerequisites

Check out the original code:

```bash
git submodule update --init vendor/layout-action
```

The reference and comparison steps run on one CUDA GPU. Export `GPU_ID` with its index or UUID; both scripts read it from the environment and stop if it is not set. The other steps need no GPU. Memory needs were not measured.

All generated files go under `.cache/layout-action` and are not committed.

| Step                | Availability and required inputs   | Runtime and extras     | Resources and evidence | Outputs                            |
| ------------------- | ---------------------------------- | ---------------------- | ---------------------- | ---------------------------------- |
| Get Assets          | Runnable                           | `uv`, `download` extra | Network                | `.cache/layout-action/original/`   |
| Check Data          | Not applicable: no dataset is used | None                   | None                   | None                               |
| Generate References | Runnable                           | `uv`, `vendor` extra   | One CUDA GPU           | `.cache/layout-action/references/` |
| Convert Checkpoints | Runnable                           | `uv`, `convert` extra  | CPU                    | `.cache/layout-action/converted/`  |
| Smoke-Test Loading  | Runnable                           | `uv`                   | CPU                    | Printed output shapes              |
| Run Parity Checks   | Runnable                           | `uv`                   | One CUDA GPU           | Pytest result                      |

## Get Assets

This downloads the authors' Google Drive folder to `.cache/layout-action/original`. It fails if one of the two checkpoints is missing.

```bash
bash models/layout-action/reproduce/get-assets.sh
```

If you already have the folder, add `--source-dir PATH` to copy it instead of downloading it.

The script writes the SHA-256 of each checkpoint to `asset_manifest.json` in the same folder. The results below were obtained with these files:

| Checkpoint under `pretrained_model_resources/Ours` | SHA-256                                                            |
| -------------------------------------------------- | ------------------------------------------------------------------ |
| `rico.pth`                                         | `c3a65ff7c1bf996d76f56ae15070c6c41f817744e5fb91752e1cb96600231614` |
| `publaynet.pth`                                    | `08cd7d6bd2c745e90c8c7ce3c8b25627d004d7d7efc69b986e0f2b6b9e89ec17` |

## Check Data

Not applicable: the comparison starts from made-up layouts and uses no dataset.

## Generate References

This runs the original model with seed 42 on two made-up layouts per dataset. It covers the three modes of the original code: `random_generate` (from scratch), `category_generate` (labels given) and `completion_generate` (first two elements given).

```bash
bash models/layout-action/reproduce/generate-references.sh
```

Each mode gets a `.pt` file with the results and a `.json` file with the settings, in `rico` and `publaynet` under `.cache/layout-action/references`.

## Convert Checkpoints

This writes `.cache/layout-action/converted/layout-action-rico13` and `.cache/layout-action/converted/layout-action-publaynet`, which `from_pretrained` can load. It fails if any weight is missing or unused.

```bash
bash models/layout-action/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

This loads the converted RICO13 checkpoint and generates the first four tokens of one layout. PubLayNet is not loaded here.

```bash
bash models/layout-action/reproduce/smoke-test-loading.sh
```

It should print the shapes of the boxes, labels and mask. Four tokens are too few for a complete element, so the layout itself is empty.

```text
torch.Size([1, 9, 4]) torch.Size([1, 9]) torch.Size([1, 9])
```

## Run Parity Checks

This converts both checkpoints again in a temporary folder and compares them with the saved results of the original model.

```bash
bash models/layout-action/reproduce/run-parity-checks.sh
```

Expect 8 passed tests:

- Two tests check that the references came from the same checkpoint files.
- Six tests, one per dataset and mode, check that the scores for a fixed input, the sampled tokens, and the decoded boxes, labels and mask are identical. In the mode with given labels, they also check that those labels are kept.

A skipped test is not a pass: it means that a checkpoint or reference file was not found.

## Results and Limitations

The recorded run passed for both datasets, with no difference in any case. The [README](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-action/README.md#parity-results) lists the cases.

The comparison calls the model directly. It uses this package's own code to build the inputs and to turn tokens into boxes for both sides, so that code is not checked against the original. When you pass `seed`, the pipeline draws its random numbers on the CPU, so the same seed does not give the layouts that the original code samples on a GPU.

Real dataset layouts, layout quality, training and InfoPPT are not covered.
