# Reproducing RADM

Use these steps to inspect and convert a local RADM checkpoint, load the converted pipeline, and run the available parity checks. The checked upstream README does not publish a RADM checkpoint, and these steps do not download assets.

## Prerequisites

Run setup and stage inputs from the repository root. Install the workspace package with `uv sync --package radm`. Install `uv sync --package radm --extra vendor` when running the original-code architecture or checkpoint parity cases; this extra provides Detectron2 and pins it to upstream `v0.6`.

The checked upstream README publishes dataset and testing-feature assets only; it publishes no released checkpoint, so a user-supplied checkpoint is required. Place a user-supplied Detectron2 checkpoint at `.cache/radm/original/radm_cgl.pth`. Generate References also requires a local checkout of [JD-GenX/RADM](https://github.com/JD-GenX/RADM) under `vendor/radm`, including `vendor/radm/train_net.py`. The wrapper records metadata for the original-code reference but does not run the original model. Stage a CGL dataset root at `.cache/radm/data/cgl` and matching text features at `.cache/radm/text_features/cgl`.

If the local CUDA toolkit does not match the installed PyTorch CUDA build, use the following command to build Detectron2 without CUDA extensions for the architecture-parity check.

```bash
CUDA_VISIBLE_DEVICES="" uv sync --package radm --extra vendor
```

The Get Assets step prints checkpoint metadata JSON to stdout; other generated outputs go under `.cache/radm/`. Keep generated reference metadata, future golden tensors, supplied and converted weights, and images out of version control. Before running Generate References or Run Parity Checks, set `GPU_ID` to one CUDA device index or UUID; the wrappers expose it as the process's only visible CUDA device.

| Step                | Availability and required inputs                          | Runtime and extras                                       | Resources and evidence                                          | Outputs                                                    |
| ------------------- | --------------------------------------------------------- | -------------------------------------------------------- | --------------------------------------------------------------- | ---------------------------------------------------------- |
| Get Assets          | Runnable                                                  | `radm`; user-supplied checkpoint at the path above.      | CPU; reads the local checkpoint.                                | JSON checkpoint metadata.                                  |
| Check Data          | Not applicable: RADM has no standalone data-check script. | None.                                                    | Data roots are listed above.                                    | None.                                                      |
| Generate References | Runnable                                                  | `radm`; checkpoint, source, CGL data, and text features. | Records the selected device; does not run the model.            | `metadata.json` under `.cache/radm/reference/cgl/`.        |
| Convert Checkpoints | Runnable                                                  | `radm`; user-supplied checkpoint at the path above.      | CPU and local storage.                                          | Converted CGL pipeline under `.cache/radm/converted/cgl/`. |
| Smoke-Test Loading  | Runnable                                                  | `radm`; converted CGL pipeline.                          | CPU; synthetic 32×32 image and two inference steps.             | Printed bounding-box and label shapes and output type.     |
| Run Parity Checks   | Runnable                                                  | `radm`, pytest, `vendor`; source and strict test assets. | GPU ID required by the wrapper; some strict cases require CUDA. | Pytest results; skipped cases depend on available inputs.  |

## Get Assets

The wrapper inspects the checkpoint at `.cache/radm/original/radm_cgl.pth`; it does not download or copy model assets.

```bash
bash models/radm/reproduce/get-assets.sh
```

## Check Data

Not applicable: RADM has no standalone data-check script.

## Generate References

This wrapper validates the local source and input paths, then writes `metadata.json` with the checkpoint hash, dataset and text-feature roots, seed, and device. The reference metadata uses seed `1` by default. It does not run the original model or generate golden tensors.

```bash
bash models/radm/reproduce/generate-references.sh "$GPU_ID"
```

## Convert Checkpoints

Convert the supplied checkpoint to a local CGL pipeline that can be loaded with `from_pretrained`.

```bash
bash models/radm/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

Load the converted pipeline and run a small synthetic image sample. This checks local loading and output shapes; it does not establish agreement with the original implementation.

```bash
bash models/radm/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

By default, the suite runs source-level checks and reports unavailable gated cases as skips. It compares the cosine beta schedule, forward diffusion `q_sample`, DDIM coefficients, and focal-style postprocessing order against the checked RADM source. The architecture-parity case requires a local Detectron2 build because the checked `RADM/head.py` `DynamicHead` depends on Detectron2 RoI pooling; with `PARITY_REQUIRE=1`, a missing dependency fails loudly. Set `PARITY_REQUIRE=1` in the shell before running the wrapper to make missing gated inputs fail; those cases can require the user-supplied checkpoint, CGL assets, Detectron2, CUDA, and test-specific paths. Review the skip summary because passing source-level checks does not mean all gated cases ran.

```bash
bash models/radm/reproduce/run-parity-checks.sh "$GPU_ID"
```

## Results and Limitations

The checked upstream README does not publish a RADM checkpoint, and checkpoint provenance and license status remain unresolved. Keep supplied and converted weights local until redistribution terms are confirmed. Reference metadata and a successful loading smoke test do not establish original-code agreement; the package reports vendor parity as unverified in its [model card](https://github.com/creative-graphic-design/design-generators/blob/main/models/radm/README.md#parity-results). Training procedures are documented separately in [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/radm/TRAINING.md).
