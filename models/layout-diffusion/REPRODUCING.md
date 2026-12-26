# Reproducing LayoutDiffusion

This guide downloads the LayoutDiffusion weights that the authors released, converts them for this package, loads them, and compares this package with the original code. It covers RICO25 and PubLayNet. It does not train a model; see [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-diffusion/TRAINING.md) for that.

Workflow order: get assets, check data, generate references, convert checkpoints, smoke-test loading, then run parity checks.

To only use the model, run Get Assets, Convert Checkpoints and Smoke-Test Loading.

| Dataset   | Released weights       | Converted pipeline                                              |
| --------- | ---------------------- | --------------------------------------------------------------- |
| RICO25    | `ema_0.9999_175000.pt` | `.cache/layout-diffusion/converted/layout-diffusion-rico25/`    |
| PubLayNet | `ema_0.9999_400000.pt` | `.cache/layout-diffusion/converted/layout-diffusion-publaynet/` |

## Prerequisites

Run the commands from the repository root. To compare with the original code, check it out first with `git submodule update --init vendor/ms-layout-generation`. Two steps need a GPU: replace `$GPU_ID` with the index of one CUDA device, such as `0`.

| Step                | Availability and required inputs              | Runtime and extras                                                         | Resources and evidence                                                                                           | Outputs                                                                  |
| ------------------- | --------------------------------------------- | -------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| Get Assets          | Runnable                                      | `layout-diffusion` with the `download` extra                               | Network access                                                                                                   | `.cache/layout-diffusion/original/`                                      |
| Check Data          | Not applicable: no separate dataset is needed | none                                                                       | none                                                                                                             | none                                                                     |
| Generate References | Runnable                                      | `layout-diffusion` with the `vendor` extra                                 | One GPU; the original code; the downloaded files                                                                 | Outputs of the original code under `.cache/layout-diffusion/references/` |
| Convert Checkpoints | Runnable                                      | `layout-diffusion`                                                         | The downloaded weights                                                                                           | Two pipelines under `.cache/layout-diffusion/converted/`                 |
| Smoke-Test Loading  | Runnable                                      | `layout-diffusion`                                                         | Both converted pipelines                                                                                         | Printed shapes of boxes, labels and masks                                |
| Run Parity Checks   | Runnable                                      | `layout-diffusion`; for the script also the `training` and `vendor` extras | One GPU; the converted pipelines; the outputs of the original code; for the script also the prepared token files | A pytest report                                                          |

## Get Assets

This downloads the released weights and the prepared data from [Junyi42/layoutdiffusion](https://huggingface.co/Junyi42/layoutdiffusion), about 1.5 GB in total.

```bash
bash models/layout-diffusion/reproduce/get-assets.sh
```

## Check Data

Not applicable: the previous step already downloads everything the other steps read.

## Generate References

This runs the original code for both datasets with seed 101 and saves its outputs as `rico25/vendor_reference.pt` and `publaynet/vendor_reference.pt`. [REFERENCE.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-diffusion/tests/vendor_parity/REFERENCE.md) lists what the files contain.

```bash
bash models/layout-diffusion/reproduce/generate-references.sh "$GPU_ID"
```

The script creates a link that points to the wrong directory. Because of it, a second run stops with `Unexpected data link target`. Before you run the script again, correct the link with `ln -sfn ../original/data .cache/layout-diffusion/vendor_run/data`.

## Convert Checkpoints

This converts the released weights of both datasets into pipeline directories for `from_pretrained`.

```bash
bash models/layout-diffusion/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

This loads both converted pipelines, runs one generation step, and prints the shapes of the boxes, labels and masks. A message that no `safetensors` file was found is expected: the conversion script saves the weights in PyTorch's own format.

```bash
bash models/layout-diffusion/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

This compares the converted pipelines with the saved outputs of the original code. The eight comparisons need nothing beyond the earlier steps:

```text
CUDA_VISIBLE_DEVICES="$GPU_ID" uv run --package layout-diffusion --with pytest pytest \
  models/layout-diffusion/tests/vendor_parity/test_layout_diffusion_parity.py \
  -m vendor_parity -rs
```

The command must report `8 passed`. A skipped test means that a file from an earlier step is missing.

The script below also runs the tests of the training code. It fails unless you first do two things: install the extras with `uv sync --package layout-diffusion --extra training --extra vendor`, and prepare the token files as described in [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-diffusion/TRAINING.md#data). Four of its tests are skipped until the reference steps in [Check the Training Steps](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-diffusion/TRAINING.md#check-the-training-steps) are recorded.

```bash
bash models/layout-diffusion/reproduce/run-parity-checks.sh "$GPU_ID"
```

## Results and Limitations

Eight tests compare the two versions, four per dataset:

- The token ids of a start input with two masked elements, selected values of the noise schedule, and one complete layout generated from scratch must be equal. For the complete layout, this package gets the number of elements that the original code drew.
- One pass through the network must agree within `rtol=2e-5` and `atol=2e-4`.

Use a GPU for the references and for the tests. On a CPU, the two tests of a complete layout fail, because the original code then takes the number of elements and the layout from the same sequence of random numbers.

The tests do not compare the conversion of boxes and labels to tokens, generation from element types, or refinement, and they do not measure the quality of the layouts.
