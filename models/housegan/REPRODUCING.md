# Reproducing House-GAN

This walkthrough checks agreement between the converted House-GAN package and its original implementation for target set D and dataset rows 0, 6, and 42. It uses the locally staged original checkpoint and fixed seed 0; the parity test checks exact tensor equality for generator masks and decoded layouts.

Workflow order: stage assets, record the asset manifest, generate original-code references, convert the checkpoint, smoke-test loading, then run parity checks.

## Prerequisites

Run the commands from the repository root with the `housegan` workspace package available. Manually obtain the original Dropbox assets and place them under `.cache/housegan/original`; the asset script records files but does not download them. Initialize `vendor/housegan` before generating references. Use a Colab runtime with one available GPU for reference generation and parity checks, and set `GPU_ID` to that device's index in the shell before those steps. Asset recording, checkpoint conversion, and loading smoke checks use an ordinary host CPU. Keep generated references and converted files under `.cache/housegan`; these local artifacts are not committed.

| Step                | Availability and required inputs                                                                 | Runtime and extras                                                                 | Resources and evidence                                                    | Outputs                                                                 |
| ------------------- | ------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------- | ------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| Get Assets          | Runnable                                                                                         | `uv --extra download`; stage Dropbox assets under `.cache/housegan/original` first | Ordinary host CPU; records staged files without fetching them             | `.cache/housegan/original/asset_manifest.json`                          |
| Check Data          | Not applicable: the reference runner selects and loads dataset rows during reference generation. | None                                                                               | No independent data check is available.                                   | None                                                                    |
| Generate References | Runnable                                                                                         | `uv`; `GPU_ID`; vendor dependencies; stage source, dataset, and checkpoint locally | Colab GPU; target D rows 0, 6, and 42 use seed 0                          | `.cache/housegan/parity/housegan-floorplan-d/`                          |
| Convert Checkpoints | Runnable                                                                                         | `uv`; stage the original checkpoint locally                                        | Ordinary host CPU; converts target D at step 500000                       | `.cache/housegan/converted/housegan-floorplan-d/`                       |
| Smoke-Test Loading  | Runnable                                                                                         | `uv`; converted checkpoint available                                               | Ordinary host CPU; loads the checkpoint and generates one relation sample | Printed bounding-box and label shapes                                   |
| Run Parity Checks   | Runnable                                                                                         | `uv`; `GPU_ID`; `PARITY_REQUIRE=1`; reference and converted files available        | Colab GPU; compares masks and decoded layouts exactly                     | Pytest pass or a failure naming missing artifacts or mismatched outputs |

## Get Assets

This command writes an inventory for files already staged in the cache directory; it does not fetch the Dropbox assets.

```bash
bash models/housegan/reproduce/get-assets.sh
```

## Check Data

Not applicable: House-GAN has no independent data-check command; the reference runner selects and loads the requested rows.

## Generate References

The wrapper runs the original generator on target D rows 0, 6, and 42 with seed 0. It writes graph inputs, latents, masks, decoded layouts, and run metadata to the listed parity directory.

```bash
bash models/housegan/reproduce/generate-references.sh
```

## Convert Checkpoints

The wrapper converts `exp_demo_D_500000.pth` for target set D and checkpoint step 500000.

```bash
bash models/housegan/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

The smoke test loads the converted checkpoint locally and generates one relation-conditioned sample with seed 0. It prints the resulting bounding-box and label shapes.

```bash
bash models/housegan/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

The required parity test compares generator masks and decoded layouts with the saved original-code references using exact equality. `PARITY_REQUIRE=1` makes missing reference or converted files fail instead of skip.

```bash
bash models/housegan/reproduce/run-parity-checks.sh
```

## Results and Limitations

This walkthrough change does not claim a new House-GAN reproduction result. Results are produced locally when the documented steps run with the required source and assets.
