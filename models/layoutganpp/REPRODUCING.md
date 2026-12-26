# Reproducing LayoutGAN++ Agreement

This guide reproduces the original-implementation agreement checks for LayoutGAN++. It downloads the three released checkpoints, converts them for this package, and compares the converted models with the original code.

If you only want to generate layouts, do Get Assets, Convert Checkpoints and Smoke-Test Loading. The other steps are for checking the conversion.

## Prerequisites

Run every command from the repository root. Set up the environment and the original code first:

- `uv sync --package layoutganpp --extra download --extra training --extra vendor`
- `git submodule update --init vendor/const-layout`

Set `GPU_ID` to the index of the GPU to use, for example `GPU_ID=0`. All outputs go under `.cache/layoutganpp/`, which git ignores.

| Step                | Availability and required inputs                | Runtime and extras                                                                                         | Resources and evidence                                      | Outputs                                                                     |
| ------------------- | ----------------------------------------------- | ---------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------- | --------------------------------------------------------------------------- |
| Get Assets          | Runnable                                        | `layoutganpp` with `download` extra                                                                        | network access to the authors' server; about 100 MB of disk | `.cache/layoutganpp/original/layoutganpp_{rico,publaynet,magazine}.pth.tar` |
| Check Data          | Not applicable: this guide has no dataset step. | none                                                                                                       | none                                                        | none                                                                        |
| Generate References | Runnable                                        | `layoutganpp`; downloaded checkpoints; original code                                                       | the GPU in `$GPU_ID`                                        | `.cache/layoutganpp/fixtures/<dataset>/reference_seed0.pt`                  |
| Convert Checkpoints | Runnable                                        | `layoutganpp`; downloaded checkpoints                                                                      | CPU                                                         | `.cache/layoutganpp/converted/layoutganpp-{rico,publaynet,magazine}/`       |
| Smoke-Test Loading  | Runnable                                        | `layoutganpp`; converted checkpoints                                                                       | CPU                                                         | one printed box shape per checkpoint                                        |
| Run Parity Checks   | Runnable                                        | `layoutganpp` with `training` and `vendor` extras; reference outputs; converted checkpoints; original code | the GPU in `$GPU_ID`                                        | pytest summary                                                              |

## Get Assets

Download the RICO13, PubLayNet and Magazine checkpoints the authors published.

```bash
bash models/layoutganpp/reproduce/get-assets.sh
```

## Check Data

Not applicable: the checkpoint walkthrough uses made-up label lists and does not require a local dataset.

## Generate References

Run the original generator on three made-up label lists per dataset, with seed 0, and save its boxes. The last step compares the converted models with these files.

```bash
bash models/layoutganpp/reproduce/generate-references.sh "$GPU_ID"
```

## Convert Checkpoints

Convert the three checkpoints into [`🤗transformers`](https://huggingface.co/docs/transformers/index) `save_pretrained` directories.

```bash
bash models/layoutganpp/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

Load each converted checkpoint with `from_pretrained` and generate one layout with two elements. The script prints the box shape for each checkpoint, which should be `(1, 2, 4)`.

```bash
bash models/layoutganpp/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

Compare the converted models with the saved original boxes. The boxes must agree within `atol=1e-6` and `rtol=1e-5`.

```bash
bash models/layoutganpp/reproduce/run-parity-checks.sh "$GPU_ID"
```

The same command also runs tests that compare training steps. They are skipped if the Magazine training data is missing; [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layoutganpp/TRAINING.md) explains how to prepare it. Skipped tests check nothing, so read the skip count as well as the pass count.

## Results and Limitations

In our run, the boxes from all three converted checkpoints agreed with the original within the tolerance. The [results table](https://github.com/creative-graphic-design/design-generators/blob/main/models/layoutganpp/README.md#parity-results) lists the compared shapes.

This comparison covers three layouts per dataset and does not measure layout quality. For scores on the full test sets and for training, see [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layoutganpp/TRAINING.md).
