# Reproducing LayoutFormer++ Agreement

This guide downloads the twelve released LayoutFormer++ checkpoints, converts them for this package, and compares the converted models with the original code.

If you only want to generate layouts, do Get Assets, Convert Checkpoints and Smoke-Test Loading. The other steps are for checking the conversion.

## Prerequisites

Run every command from the repository root. Set up the environment first:

- `uv sync --package layoutformerpp`

Only [Run Parity Checks](#run-parity-checks) needs more packages and the original code:

- `uv sync --package layoutformerpp --extra vendor --extra training`
- `git submodule update --init vendor/ms-layout-generation`

The original code calls the tasks `gen_t` (label), `gen_ts` (label and size), `gen_r` (relation), `refinement`, `completion` and `ugen` (unconditional). Directory names use these names. All outputs go under `.cache/layoutformerpp/`, which git ignores.

| Step                | Availability and required inputs                | Runtime and extras                                                                          | Resources and evidence                                                                                    | Outputs                                                        |
| ------------------- | ----------------------------------------------- | ------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| Get Assets          | Runnable                                        | `layoutformerpp`                                                                            | network access to [`jzy124/LayoutFormer`](https://huggingface.co/jzy124/LayoutFormer); several GB of disk | `.cache/layoutformerpp/original/`                              |
| Check Data          | Not applicable: this guide has no dataset step. | none                                                                                        | none                                                                                                      | none                                                           |
| Generate References | Runnable                                        | `layoutformerpp`                                                                            | CPU                                                                                                       | `metadata.json` files under `.cache/layoutformerpp/reference/` |
| Convert Checkpoints | Runnable                                        | `layoutformerpp`; downloaded checkpoints                                                    | CPU; disk space for twelve models                                                                         | twelve directories under `.cache/layoutformerpp/converted/`    |
| Smoke-Test Loading  | Runnable                                        | `layoutformerpp`; converted checkpoints                                                     | CPU                                                                                                       | one printed line per checkpoint                                |
| Run Parity Checks   | Runnable                                        | `layoutformerpp` with `vendor` and `training` extras; original code; downloaded checkpoints | CPU for the checkpoint comparisons; one GPU and the datasets for the training tests                       | pytest summary                                                 |

## Get Assets

Download the twelve checkpoints and the vocabulary files the authors published.

```bash
bash models/layoutformerpp/reproduce/get-assets.sh
```

## Check Data

Not applicable: the checkpoint walkthrough needs no dataset, and the optional test data is described in Run Parity Checks.

## Generate References

Write a `metadata.json` file for each checkpoint, with its dataset, task, seed and label mapping. Despite its name, this step does not run the original model. The comparison step does that.

```bash
bash models/layoutformerpp/reproduce/generate-references.sh
```

## Convert Checkpoints

Convert all twelve checkpoints into [`🤗transformers`](https://huggingface.co/docs/transformers/index) `save_pretrained` directories. The names are `<dataset>_<task>`, such as `rico_gen_t`.

```bash
bash models/layoutformerpp/reproduce/convert-checkpoints.sh
```

The converter uses the authors' `vocab.json` if there is one. The authors published it for all PubLayNet tasks, but for RICO25 only for `gen_t` and `gen_r`. For the other four RICO25 tasks, the converter rebuilds the vocabulary from the dataset labels.

The converter also stores each task's original settings in the model config. The last column links to the lines they come from.

| Dataset   | Task         | `max_position_embeddings` | `decode_max_length` | `eval_seed` | Original task settings                                                                                                                                                                             |
| --------- | ------------ | ------------------------: | ------------------: | ----------: | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| RICO25    | `gen_t`      |                       150 |                 120 |         500 | [rico_gen_t.sh, lines 48–58](https://github.com/microsoft/LayoutGeneration/blob/1498ff300710b4fc204aece537582d37ca447fc7/LayoutFormer%2B%2B/src/scripts/rico_gen_t.sh#L48-L58)                     |
| RICO25    | `gen_ts`     |                       120 |                 120 |         500 | [rico_gen_ts.sh, lines 48–58](https://github.com/microsoft/LayoutGeneration/blob/1498ff300710b4fc204aece537582d37ca447fc7/LayoutFormer%2B%2B/src/scripts/rico_gen_ts.sh#L48-L58)                   |
| RICO25    | `gen_r`      |                       400 |                 150 |         500 | [rico_gen_r.sh, lines 48–58](https://github.com/microsoft/LayoutGeneration/blob/1498ff300710b4fc204aece537582d37ca447fc7/LayoutFormer%2B%2B/src/scripts/rico_gen_r.sh#L48-L58)                     |
| RICO25    | `refinement` |                       120 |                 120 |         100 | [rico_refinement.sh, lines 48–58](https://github.com/microsoft/LayoutGeneration/blob/1498ff300710b4fc204aece537582d37ca447fc7/LayoutFormer%2B%2B/src/scripts/rico_refinement.sh#L48-L58)           |
| RICO25    | `completion` |                       120 |                 120 |         100 | [rico_completion.sh, lines 48–58](https://github.com/microsoft/LayoutGeneration/blob/1498ff300710b4fc204aece537582d37ca447fc7/LayoutFormer%2B%2B/src/scripts/rico_completion.sh#L48-L58)           |
| RICO25    | `ugen`       |                       350 |                 120 |         100 | [rico_ugen.sh, lines 48–58](https://github.com/microsoft/LayoutGeneration/blob/1498ff300710b4fc204aece537582d37ca447fc7/LayoutFormer%2B%2B/src/scripts/rico_ugen.sh#L48-L58)                       |
| PubLayNet | `gen_t`      |                       400 |                 150 |         500 | [publaynet_gen_t.sh, lines 52–62](https://github.com/microsoft/LayoutGeneration/blob/1498ff300710b4fc204aece537582d37ca447fc7/LayoutFormer%2B%2B/src/scripts/publaynet_gen_t.sh#L52-L62)           |
| PubLayNet | `gen_ts`     |                       400 |                 150 |         500 | [publaynet_gen_ts.sh, lines 53–63](https://github.com/microsoft/LayoutGeneration/blob/1498ff300710b4fc204aece537582d37ca447fc7/LayoutFormer%2B%2B/src/scripts/publaynet_gen_ts.sh#L53-L63)         |
| PubLayNet | `gen_r`      |                       400 |                 150 |         500 | [publaynet_gen_r.sh, lines 55–65](https://github.com/microsoft/LayoutGeneration/blob/1498ff300710b4fc204aece537582d37ca447fc7/LayoutFormer%2B%2B/src/scripts/publaynet_gen_r.sh#L55-L65)           |
| PubLayNet | `refinement` |                       400 |                 150 |         100 | [publaynet_refinement.sh, lines 54–64](https://github.com/microsoft/LayoutGeneration/blob/1498ff300710b4fc204aece537582d37ca447fc7/LayoutFormer%2B%2B/src/scripts/publaynet_refinement.sh#L54-L64) |
| PubLayNet | `completion` |                       400 |                 150 |         100 | [publaynet_completion.sh, lines 50–60](https://github.com/microsoft/LayoutGeneration/blob/1498ff300710b4fc204aece537582d37ca447fc7/LayoutFormer%2B%2B/src/scripts/publaynet_completion.sh#L50-L60) |
| PubLayNet | `ugen`       |                       400 |                 150 |         100 | [publaynet_ugen.sh, lines 50–60](https://github.com/microsoft/LayoutGeneration/blob/1498ff300710b4fc204aece537582d37ca447fc7/LayoutFormer%2B%2B/src/scripts/publaynet_ugen.sh#L50-L60)             |

The pipeline does not use `decode_max_length` as stored. Unless you pass `max_length` or change the stored value, it generates up to 150 tokens for `gen_r`, input length plus one for `refinement`, and 120 for the other tasks.

## Smoke-Test Loading

Load each converted checkpoint with `from_pretrained`. The script prints the dataset, task and vocabulary size of each one. It does not generate layouts.

```bash
bash models/layoutformerpp/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

Compare the converted models with the original code. The script runs the tests marked `vendor_parity` in `models/layoutformerpp/tests/vendor_parity`.

```bash
bash models/layoutformerpp/reproduce/run-parity-checks.sh
```

Most tests fall into three groups with different needs:

| Tests                                | What they need                                                                                                                                                                                               | Without it                                    |
| ------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------- |
| Checkpoint comparisons               | original code and downloaded checkpoints                                                                                                                                                                     | skipped                                       |
| Pipeline comparisons on RICO samples | also `test.pt` in the original repository's `LayoutDiffusion/data/raw_datasets/rico/pre_processed_20_25/` directory                                                                                          | skipped; without the original code, they fail |
| Training comparisons                 | one visible Tesla V100 GPU, the processed datasets, and the environment described in [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layoutformerpp/TRAINING.md) | many fail                                     |

The remaining tests check the data loading, the resuming of a training run, and helper code. Two of them need the processed datasets and are skipped without them.

Without the original code, the script stops before it runs any test. To run only the first two groups, use `uv run --package layoutformerpp --with pytest pytest models/layoutformerpp/tests/vendor_parity/test_reference_logits.py -m vendor_parity -q`. They run on the CPU. Set `LAYOUTFORMERPP_PARITY_DEVICE` to run the RICO sample comparisons on another device.

Skipped tests check nothing, so read the skip count as well as the pass count.

## Results and Limitations

In our run, all 28 checkpoint comparisons passed with no difference: 12 of output scores, 12 of generated tokens, and 4 of constrained generation. The [results table](https://github.com/creative-graphic-design/design-generators/blob/main/models/layoutformerpp/README.md#parity-results) lists them by checkpoint.

These comparisons use one fixed two-element input per checkpoint and generate at most 12 tokens. They do not measure layout quality. For full test-set comparisons and training, see [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layoutformerpp/TRAINING.md).
