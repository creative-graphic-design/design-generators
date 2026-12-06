# Reproducing LayoutGAN++ Parity

This guide reproduces the original-implementation agreement checks for the LayoutGAN++ package.

Workflow order: get assets, check data, generate references, convert checkpoints, smoke-test loading, then run parity checks.

## Prerequisites

Run the commands from the repository root. Initialize the original implementation with `git submodule update --init vendor/const-layout` before generating references. The wrappers write downloaded checkpoints, generated fixtures, and converted checkpoints under `.cache/layoutganpp/` and do not modify `vendor/const-layout`. Install the `download` extra for Get Assets, and the `training` and `vendor` extras for Run Parity Checks. Set `CUDA_VISIBLE_DEVICES` to the GPU index for Generate References and Run Parity Checks.

| Step                | Availability and required inputs                                                                                    | Runtime and extras                                                                                                                                                | Resources and evidence                                                            | Outputs                                                                     |
| ------------------- | ------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| Get Assets          | Runnable                                                                                                            | `layoutganpp` with `download` extra                                                                                                                               | CPU; network access to the original checkpoint host                               | `.cache/layoutganpp/original/layoutganpp_{rico,publaynet,magazine}.pth.tar` |
| Check Data          | Not applicable: LayoutGAN++ uses released checkpoints and synthetic label batches, so no local dataset is required. | none                                                                                                                                                              | No data-check command                                                             | No separate report                                                          |
| Generate References | Runnable                                                                                                            | `layoutganpp`; downloaded checkpoints; initialized `vendor/const-layout` submodule                                                                                | GPU selected through `CUDA_VISIBLE_DEVICES`; three golden fixtures                | `.cache/layoutganpp/fixtures/<dataset>/reference_seed0.pt`                  |
| Convert Checkpoints | Runnable                                                                                                            | `layoutganpp`; downloaded checkpoints                                                                                                                             | CPU; converted model directories                                                  | `.cache/layoutganpp/converted/layoutganpp-{rico,publaynet,magazine}/`       |
| Smoke-Test Loading  | Runnable                                                                                                            | `layoutganpp`; all three converted directories                                                                                                                    | CPU or available accelerator; one conditioned sample per directory                | Bounding-box shape for each dataset                                         |
| Run Parity Checks   | Runnable                                                                                                            | `layoutganpp` with `training` and `vendor` extras; generated fixtures, converted directories, initialized vendor submodule, and Magazine data for training parity | GPU selected through `CUDA_VISIBLE_DEVICES`; pytest pass, skip, or failure report | Bbox parity results and available training-parity checks                    |

## Get Assets

The wrapper downloads the original checkpoints for Rico, PubLayNet, and Magazine.

```bash
bash models/layoutganpp/reproduce/get-assets.sh
```

## Check Data

Not applicable: this workflow uses original checkpoints and synthetic labels; it does not require a local dataset.

## Generate References

The wrapper generates one deterministic fixture for each released dataset with seed 0 and batch size 3. Set `CUDA_VISIBLE_DEVICES` before running the wrapper to select the GPU.

```bash
bash models/layoutganpp/reproduce/generate-references.sh
```

## Convert Checkpoints

The wrapper converts the Rico, PubLayNet, and Magazine checkpoints into local model directories with weights, configuration, processor files, and model cards.

```bash
bash models/layoutganpp/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

The wrapper loads each converted checkpoint with `from_pretrained`, runs one conditioned sample, and prints its bounding-box shape. Each shape is `(1, 2, 4)`.

```bash
bash models/layoutganpp/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

The wrapper runs the vendor-parity test suite. The generated fixture comparisons expect RICO and PubLayNet bbox shapes `(3, 9, 4)` and Magazine bbox shape `(3, 33, 4)`, with `torch.testing.assert_close(atol=1e-6, rtol=1e-5)`. Training-parity tests skip when their local Magazine data is unavailable.

```bash
bash models/layoutganpp/reproduce/run-parity-checks.sh
```

## Results and Limitations

These commands reproduce the documented checkpoint conversion, local-loading, and package/vendor comparison workflow. They do not claim a new run or measured result; existing LayoutGAN++ training results are documented in [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layoutganpp/TRAINING.md).
