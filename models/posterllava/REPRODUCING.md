---
icon: material/replay
tags:
  - posterllava
  - reproducibility
---

# Reproducing PosterLLaVA

This guide runs the original PosterLLaVA model on the QB-Poster validation set and checks that this package can read its answers. It also compares prompts, image preparation, and JSON parsing with the original code.

It does not compare generated layouts, because this package cannot load the released weights.

The comparison with the original code needs no GPU and no weights. To run only that part, use the single test command at the end of [Run Parity Checks](#run-parity-checks).

## Prerequisites

Run all commands from the repository root on a machine with `uv`. The wrappers fetch the original code into `vendor/posterllava`.

Generate References also needs the items below. Put the files in place before you start.

| Item                         | Where it comes from                                                                           | Where to put it                                               |
| ---------------------------- | --------------------------------------------------------------------------------------------- | ------------------------------------------------------------- |
| Released weights, 24.9 GiB   | [posterllava/posterllava_v0](https://huggingface.co/posterllava/posterllava_v0)               | `pretrained_model/posterllava_v0`                             |
| QB-Poster images             | Links in the [original README](https://github.com/PosterLLaVA/PosterLLaVA)                    | `vendor/posterllava/data`                                     |
| QB-Poster validation prompts | Written by `data/qbposter/get_prompt.py` in the original repository                           | `vendor/posterllava/data/qbposter/qbposter_val_instruct.json` |
| One CUDA GPU                 | Set `GPU_ID` to its index or UUID                                                             | None                                                          |
| Python with old library pins | The commands below                                                                            | `.cache/posterllava/vendor-venv`                              |

Have at least 35 GB of free disk space before you download the weights, and keep 10 GB free afterward.

The original code needs older libraries than this repository, so it gets its own Python 3.11 environment:

```bash
uv venv .cache/posterllava/vendor-venv --python 3.11
. .cache/posterllava/vendor-venv/bin/activate
uv pip install \
  "transformers==4.31.0" \
  "accelerate==0.21.0" \
  "peft==0.4.0" \
  "timm==0.6.13" \
  "pydantic<2" \
  shortuuid \
  sentencepiece \
  pillow \
  requests \
  torch \
  torchvision
export VENDOR_PYTHON=.cache/posterllava/vendor-venv/bin/python
```

| Step                | Availability and required inputs                              | Runtime and extras             | Resources and evidence    | Outputs                        |
| ------------------- | ------------------------------------------------------------- | ------------------------------ | ------------------------- | ------------------------------ |
| Get Assets          | Not applicable: you download the files by hand                | None                           | None                      | None                           |
| Check Data          | Not applicable: the original code reads the files as they are | None                           | None                      | None                           |
| Generate References | Runnable                                                      | `VENDOR_PYTHON`                | One GPU, weights and data | `.cache/posterllava/reference` |
| Convert Checkpoints | Blocked: the license of the weights is unclear                | None                           | None                      | None                           |
| Smoke-Test Loading  | Runnable                                                      | `uv run --package posterllava` | One GPU, one image        | An error, see the step         |
| Run Parity Checks   | Runnable                                                      | `uv run --package posterllava` | CPU                       | Two pytest results             |

## Get Assets

Not applicable: no script downloads the weights or the data, so use the links under Prerequisites.

## Check Data

Not applicable: the original code reads the QB-Poster prompts and images directly.

## Generate References

Run the original model once on every validation image. The run uses seed 0 and always picks the most likely token, so it does not sample.

```bash
bash models/posterllava/reproduce/generate-references.sh "$GPU_ID" "$VENDOR_PYTHON"
```

The answers go to `posterllava_reference.json`, and the settings go to `metadata.json`. The script prints the free disk space first but does not stop if it is too low.

To check your setup without loading the model or the data, add `--prepare-only`. This writes the settings and the runner script but no answers:

```text
bash models/posterllava/reproduce/generate-references.sh "$GPU_ID" "$VENDOR_PYTHON" --prepare-only
```

## Convert Checkpoints

Blocked: the license of the weights is unclear, so there is no conversion script.

## Smoke-Test Loading

This script is meant to load the released weights and generate one layout for the image at `IMAGE`. It currently stops with an error, so you can skip it.

```bash
bash models/posterllava/reproduce/smoke-test-loading.sh "$GPU_ID" "$IMAGE"
```

```text
ValueError: Unrecognized configuration class <class 'transformers.models.llava.configuration_llava.LlavaConfig'> for this kind of AutoModel: AutoModelForCausalLM.
```

The authors saved the weights for their own LLaVA class. [`🤗transformers`](https://huggingface.co/docs/transformers/index) 5.13.0, the version in `uv.lock`, does not accept that model type as a language model.

## Run Parity Checks

Compare the package with the original code, then read the saved answers with the package.

```bash
bash models/posterllava/reproduce/run-parity-checks.sh
```

The script starts pytest twice:

- The first run compares prompts, token ids, image preparation, and JSON parsing on small inputs. It should report `1 passed`.
- The second run repeats that test and reads the answers from Generate References. It should report `2 passed`, and it fails if the answers are missing.

To run only the first test, use `PARITY_REQUIRE=1 uv run --package posterllava --with pytest pytest models/posterllava/tests/vendor_parity -m vendor_parity -k cpu_prompt_token_parser_and_padding_contract`. If you have not run any script yet, first get the original code with `git submodule update --init vendor/posterllava`.

## Results and Limitations

The small inputs match the original code exactly. In the full run, the original model answered 513 validation prompts. The package read 492 layouts. For the other 21, the original code found no valid JSON in the answer, so there was nothing to read.

Reading an answer shows only that the package accepts its format. It does not show that the package would generate the same layout.
