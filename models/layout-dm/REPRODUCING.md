# Reproducing LayoutDM

This guide downloads the LayoutDM weights that the authors released, converts them for this package, loads them, and compares this package with the original code. It covers RICO25 and PubLayNet. It does not train a model; see [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-dm/TRAINING.md) for that.

Workflow order: get assets, check data, generate references, convert checkpoints, smoke-test loading, then run parity checks.

To only use the model, run Get Assets, Convert Checkpoints and Smoke-Test Loading.

| Dataset   | Released weights, under `.cache/layout-dm/original/download/` | Converted pipeline                               |
| --------- | ------------------------------------------------------------- | ------------------------------------------------ |
| RICO25    | `pretrained_weights/layoutdm_rico/0`                          | `.cache/layout-dm/converted/layoutdm-rico25/`    |
| PubLayNet | `pretrained_weights/layoutdm_publaynet/0`                     | `.cache/layout-dm/converted/layoutdm-publaynet/` |

## Prerequisites

Run the commands from the repository root. Set `GPU_ID` to the index or UUID of one CUDA device for the two steps that need a GPU.

| Step                | Availability and required inputs     | Runtime and extras                   | Resources and evidence                                                 | Outputs                                                                             |
| ------------------- | ------------------------------------ | ------------------------------------ | ---------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| Get Assets          | Runnable                             | `layout-dm`                          | Network access                                                         | `vendor/layout-dm` and `.cache/layout-dm/original/`                                 |
| Check Data          | Not applicable: no dataset is needed | none                                 | none                                                                   | none                                                                                |
| Generate References | Runnable                             | `layout-dm` with the `vendor` extra  | One GPU; the downloaded weights                                        | Outputs of the original code under `models/layout-dm/tests/vendor_parity/fixtures/` |
| Convert Checkpoints | Runnable                             | `layout-dm` with the `convert` extra | The downloaded weights                                                 | Two pipelines under `.cache/layout-dm/converted/`                                   |
| Smoke-Test Loading  | Runnable                             | `layout-dm`                          | Both converted pipelines                                               | Printed shapes of boxes and labels                                                  |
| Run Parity Checks   | Runnable                             | `layout-dm`                          | One GPU; both converted pipelines and the outputs of the original code | Pytest report                                                                       |

## Get Assets

This checks out the original code and downloads and extracts `layoutdm_starter.zip`, which holds the weights.

```bash
bash models/layout-dm/reproduce/get-assets.sh
```

## Check Data

Not applicable: the next step creates the test layouts it needs.

## Generate References

This runs the original code on one test layout per dataset and saves its output. The files `tokenizer_io.pt`, `denoiser_forward.pt`, `sample_unconditional.pt` and `meta.json` are written for each dataset.

```bash
bash models/layout-dm/reproduce/generate-references.sh "$GPU_ID"
```

## Convert Checkpoints

This converts the released weights of both datasets into pipeline directories for `from_pretrained`:

```text
.cache/layout-dm/converted/layoutdm-rico25/
.cache/layout-dm/converted/layoutdm-publaynet/
```

```bash
bash models/layout-dm/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

This loads both converted pipelines, runs one generation step, and prints the shapes of the boxes and labels.

```bash
bash models/layout-dm/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

This compares the converted pipelines with the saved output of the original code.

```bash
bash models/layout-dm/reproduce/run-parity-checks.sh "$GPU_ID"
```

All six comparisons must pass:

```text
6 passed
```

Pytest also lists skipped tests. Three of them compare how boxes are rounded to tokens, and run only if `scikit-learn` is installed and `LAYOUT_DM_CACHE` is set to `.cache/layout-dm/original/download`. The others compare training and are covered in [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-dm/TRAINING.md#rerun-the-comparison).

## Results and Limitations

For each dataset, three tests compare the two versions:

- A layout is encoded to the same tokens and decoded to the same boxes.
- The network output is equal within `1e-5`.
- A complete generation that always takes the most likely token gives the same tokens.

They do not compare the default random sampling, the generation modes with given elements, or the quality of the layouts.
