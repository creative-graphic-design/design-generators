# Reproducing Layout-Corrector

This guide reproduces the original-implementation agreement checks for Layout-Corrector. It downloads the weights that the authors released, converts them for this package, loads them, and compares the token scores with the original code. The comparison covers RICO25, PubLayNet and Crello. It does not train a model; see [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-corrector/TRAINING.md) for that.

Workflow order: get assets, check data, generate references, convert checkpoints, smoke-test loading, then run parity checks.

To only use the model, run Get Assets, Convert Checkpoints and Smoke-Test Loading. The result is the RICO25 pipeline in `.cache/layout-corrector/converted/layout-corrector-rico25-smoke/`.

## Prerequisites

Run the commands from the repository root. To compare with the original code, check it out first with `git submodule update --init vendor/layout-corrector vendor/layout-dm`. Two steps need a GPU: replace `$GPU_INDEX` with the index or UUID of one CUDA device.

| Step                | Availability and required inputs     | Runtime and extras                                           | Resources and evidence                              | Outputs                                                                                      |
| ------------------- | ------------------------------------ | ------------------------------------------------------------ | --------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| Get Assets          | Runnable                             | `layout-corrector` and `layout-dm` with the `download` extra | Network access                                      | `.cache/layout-corrector/original/` and `.cache/layout-dm/original/`                         |
| Check Data          | Not applicable: no dataset is needed | none                                                         | none                                                | none                                                                                         |
| Generate References | Runnable                             | `layout-dm` with the `vendor` extra                          | One GPU; the downloaded LayoutDM weights            | Outputs of the original LayoutDM code under `models/layout-dm/tests/vendor_parity/fixtures/` |
| Convert Checkpoints | Runnable                             | `layout-dm` and `layout-corrector` with the `convert` extra  | The downloaded weights                              | Pipelines under `.cache/layout-corrector/converted/`                                         |
| Smoke-Test Loading  | Runnable                             | `layout-corrector`                                           | The converted RICO25 pipeline                       | The printed shape of one token sequence                                                      |
| Run Parity Checks   | Runnable                             | `layout-corrector` with the `vendor` extra                   | One GPU; the original code; the converted pipelines | A pytest report                                                                              |

## Get Assets

This downloads the authors' weights for Layout-Corrector and for LayoutDM, which it builds on.

```bash
bash models/layout-corrector/reproduce/get-assets.sh
```

## Check Data

Not applicable: the comparison uses generated inputs.

## Generate References

You can skip this step. It renews the saved outputs for the tests of the LayoutDM package, on RICO25 and PubLayNet. The Layout-Corrector tests run the original code directly and do not read these files.

```bash
bash models/layout-corrector/reproduce/generate-references.sh "$GPU_INDEX"
```

## Convert Checkpoints

This converts LayoutDM for RICO25 and PubLayNet, then builds the RICO25 Layout-Corrector pipeline from it.

```bash
bash models/layout-corrector/reproduce/convert-checkpoints.sh
```

The tests expect one LayoutDM directory for each of the three released correctors of a dataset. The script therefore copies the same LayoutDM pipeline to `layoutdm/<dataset>/0`, `1` and `2`. For Crello it copies the PubLayNet pipeline, because LayoutDM has no converted Crello weights. This is enough for the tests, which use only its vocabulary and noise schedule, but it does not generate Crello layouts.

## Smoke-Test Loading

This loads the converted RICO25 pipeline, runs one generation step, and prints the shape of the token sequence.

```bash
bash models/layout-corrector/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

This runs the tests in `models/layout-corrector/tests/vendor_parity`. Tests of the training code are skipped here, because they need more packages and settings; [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-corrector/TRAINING.md) explains how to run them.

```bash
bash models/layout-corrector/reproduce/run-parity-checks.sh "$GPU_INDEX"
```

## Results and Limitations

Nine tests compare the corrector network with the original code: three released models for each of RICO25, PubLayNet and Crello. Each test gives both versions the same generated batch, and the token scores must agree within `atol=1e-5` and `rtol=1e-5`.

These tests do not generate complete layouts. [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-corrector/TRAINING.md) has that comparison for RICO25 and PubLayNet. For Crello, no complete layouts were compared.
