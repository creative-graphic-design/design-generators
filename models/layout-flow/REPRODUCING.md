# Reproducing LayoutFlow

This guide downloads the LayoutFlow weights that the authors released, converts them for this package, loads them, and compares this package with the original code. It covers RICO25 and PubLayNet. It does not train a model; see [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-flow/TRAINING.md) for that.

Workflow order: get assets, check data, generate references, convert checkpoints, smoke-test loading, then run parity checks.

To only use the model, run Get Assets, Convert Checkpoints and Smoke-Test Loading.

| Dataset   | Released weights, under `.cache/layout-flow/original/checkpoints/` | Converted pipeline                        |
| --------- | ------------------------------------------------------------------ | ----------------------------------------- |
| RICO25    | `checkpoint_RICO_LayoutFlow.ckpt`                                  | `.cache/layout-flow/converted/rico25/`    |
| PubLayNet | `checkpoint_PubLayNet_LayoutFlow.ckpt`                             | `.cache/layout-flow/converted/publaynet/` |

## Prerequisites

Run the commands from the repository root. Generate References and Run Parity Checks need a GPU: set `CUDA_VISIBLE_DEVICES` to the index or UUID of one CUDA device, for example `export CUDA_VISIBLE_DEVICES=0`.

| Step                | Availability and required inputs     | Runtime and extras                                    | Resources and evidence          | Outputs                                                             |
| ------------------- | ------------------------------------ | ----------------------------------------------------- | ------------------------------- | ------------------------------------------------------------------- |
| Get Assets          | Runnable                             | `layout-flow`                                         | Network access                  | `vendor/layout-flow` and `.cache/layout-flow/original/checkpoints/` |
| Check Data          | Not applicable: no dataset is needed | none                                                  | none                            | none                                                                |
| Generate References | Runnable                             | `layout-flow` with the `vendor` extra                 | One GPU; the downloaded weights | Outputs of the original code under `.cache/layout-flow/golden/`     |
| Convert Checkpoints | Runnable                             | `layout-flow` with the `vendor` extra                 | The downloaded weights          | Two pipelines under `.cache/layout-flow/converted/`                 |
| Smoke-Test Loading  | Runnable                             | `layout-flow`                                         | Both converted pipelines        | Printed shapes of boxes and labels                                  |
| Run Parity Checks   | Runnable                             | `layout-flow` with the `vendor` and `training` extras | One GPU; the downloaded weights | Two pytest reports                                                  |

## Get Assets

This checks out the original code and downloads four weight files, about 800 MB in total. This guide uses the two whose names end in `LayoutFlow.ckpt`; the other two belong to a diffusion model of the same authors.

```bash
bash models/layout-flow/reproduce/get-assets.sh
```

## Check Data

Not applicable: the next step creates the inputs it needs.

## Generate References

This runs the original network once per dataset and saves its output as `rico25_vendor_vector_field.pt` and `publaynet_vendor_vector_field.pt`, with a `summary.json`. The later steps do not need these files. Use them if you want to inspect the original output.

```bash
bash models/layout-flow/reproduce/generate-references.sh
```

## Convert Checkpoints

This converts the released weights of both datasets into pipeline directories for `from_pretrained`.

```bash
bash models/layout-flow/reproduce/convert-checkpoints.sh
```

To also convert a RICO25 checkpoint that you trained with this package, add its path as the only argument. The result is written to `.cache/layout-flow/converted-trained/rico25/`.

## Smoke-Test Loading

This loads both converted pipelines, generates a layout with four elements in two steps, and prints the shapes of the boxes and labels.

```bash
bash models/layout-flow/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

This runs two test suites:

1. For each dataset, the released weights are loaded into the original network and into this package's network, and the outputs for a generated batch are compared. A third test compares how the two versions load training data from a small generated file. Expect `3 passed, 1 skipped`. The skipped file holds the tests of the second suite. If the `training` extra is already installed, for example after an earlier run, these tests run here too: expect `6 passed`.
2. One training step of a small network is compared in both versions. Expect `3 passed`.

```bash
bash models/layout-flow/reproduce/run-parity-checks.sh
```

## Results and Limitations

The checks compare one pass through the network per dataset, within `atol=1e-6` and `rtol=1e-5`, and one training step on generated data, which must be equal. The loaded training data must be equal too.

They do not compare a complete generation or the quality of the layouts. They also do not read the converted pipelines, so only Smoke-Test Loading tests those.

The label names in the RICO25 pipeline are wrong; see the [README](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-flow/README.md#bias-risks-and-limitations).
