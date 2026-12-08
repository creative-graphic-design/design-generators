# Reproducing LayoutDETR

This guide reproduces LayoutDETR's recorded agreement checks for one Lumber 2 Ad Banner input, using the released checkpoint and original implementation. The parity check compares raw `bbox_fake` outputs with `atol=1e-6` and `rtol=1e-6`; it does not establish bitwise equality or equivalence across all LayoutDETR inputs.

| Dataset or checkpoint             | Reproduction scope                                                                              |
| --------------------------------- | ----------------------------------------------------------------------------------------------- |
| Released Ad Banner checkpoint     | `layoutdetr_ad_banner.pkl`, used for reference generation and strict conversion.                |
| Lumber 2 example                  | One fixed background, four text strings, and four labels for the recorded reference case.       |
| Up-DETR preinitialization weights | Optional download for workflows that need the preinitialization assets.                         |
| Full Ad Banner dataset            | Optional download only when needed locally; the default reproduction uses the Lumber 2 example. |

Workflow order: get assets, check data, generate references, convert checkpoints, smoke-test loading, then run parity checks.

## Prerequisites

Run commands from the repository root with Python 3.11 and `uv`. The reference implementation is in the `vendor/layout-detr` submodule. The download step needs network access; the reference, strict conversion, and parity steps each use one CUDA device selected with `GPU_ID`. Set `GPU_ID` to one device index or UUID without commas or whitespace.

From a fresh checkout, run these setup commands from the repository root:

```bash
uv sync --package layout-detr --extra vendor --locked
git submodule update --init --recursive vendor/layout-detr
```

The checkout pins the original LayoutDETR source revision through the `vendor/layout-detr` submodule entry. These setup commands prepare the environment and source; they do not generate reproduction evidence.

| Step                | Availability and required inputs                                                         | Runtime and extras                                                                                                                                                     | Resources and evidence                                                                                                  | Outputs                                                                                                                             |
| ------------------- | ---------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| Get Assets          | Runnable                                                                                 | Repository root and network access; `uv run --package layout-detr --extra download`; no GPU.                                                                           | Download the released checkpoint; optional Up-DETR weights and full Ad Banner data are separate scopes.                 | `.cache/layout-detr/original/checkpoints/layoutdetr_ad_banner.pkl` and any selected optional assets.                                |
| Check Data          | Not applicable: this workflow has no separate dataset preparation or validation command. | No additional runtime or extra.                                                                                                                                        | The recorded reference uses one image from the LayoutDETR example assets.                                               | No separate data artifact.                                                                                                          |
| Generate References | Runnable                                                                                 | Downloaded checkpoint, initialized vendor submodule, and `GPU_ID`; `uv run --package layout-detr --extra vendor`; one CUDA device.                                     | One Lumber 2 case with seed 0; the generated reference is the evidence input to parity.                                 | `.cache/layout-detr/reference/lumber2`.                                                                                             |
| Convert Checkpoints | Runnable                                                                                 | Downloaded checkpoint, initialized vendor submodule, and `GPU_ID`; strict mode uses `--extra vendor`, partial mode uses `--extra convert`.                             | Strict mode checks that all source checkpoint keys load; partial conversion is for schema and loading diagnostics only. | Strict: `.cache/layout-detr/converted/layout-detr-ad-banner-strict`; partial: `.cache/layout-detr/converted/layout-detr-ad-banner`. |
| Smoke-Test Loading  | Runnable                                                                                 | Strict converted checkpoint; `uv run --package layout-detr`; no GPU argument.                                                                                          | Loads locally with `from_pretrained` and runs the existing synthetic sample.                                            | Printed bounding-box and label shapes.                                                                                              |
| Run Parity Checks   | Runnable                                                                                 | Generated reference, strict converted checkpoint, original checkpoint, vendor submodule, and `GPU_ID`; `uv run --package layout-detr --extra vendor`; one CUDA device. | One fixed Lumber 2 input compares raw `bbox_fake` outputs from the original and converted models.                       | Pytest result for the fixed Lumber 2 case.                                                                                          |

## Get Assets

Download the released model checkpoint with the default asset scope. The wrapper also accepts `up-detr` to add the preinitialization weights or `all` to include the full Ad Banner dataset.

```bash
bash models/layout-detr/reproduce/get-assets.sh
```

## Check Data

Not applicable: the documented Lumber 2 case uses an example image and does not have a separate data-preparation or validation step.

## Generate References

Generate the original-implementation reference tensors for the fixed Lumber 2 input. The wrapper sets `--seed 0` and writes the tensors under `.cache/layout-detr/reference/lumber2`.

Keep generated reference tensors under `.cache/layout-detr/reference/` and out of version control.

```bash
bash models/layout-detr/reproduce/generate-references.sh "$GPU_ID"
```

## Convert Checkpoints

Convert the released checkpoint in strict mode. The conversion report records 852 source keys, 852 target keys, and 852 loaded keys. The wrapper's `--partial` mode is available for schema and `from_pretrained` debugging, but it is not the parity conversion.

```bash
bash models/layout-detr/reproduce/convert-checkpoints.sh "$GPU_ID"
```

## Smoke-Test Loading

Load the strict converted checkpoint locally with `from_pretrained` and run the existing synthetic sample. The smoke prints the shapes of the generated boxes and labels.

```bash
bash models/layout-detr/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

Run the required vendor-parity test against the generated Lumber 2 reference and strict converted checkpoint. It checks raw `bbox_fake` outputs with `atol=1e-6` and `rtol=1e-6`.

```bash
bash models/layout-detr/reproduce/run-parity-checks.sh "$GPU_ID"
```

## Results and Limitations

The recorded strict conversion loaded all 852 source keys. The recorded raw-output comparison passed the stated tolerance; manual probes measured GPU `max_abs=1.49e-7` and CPU `max_abs=1.19e-7`. Bitwise equality was false because floating-point operation order differs.

The reference wrapper uses `--seed 0` and omits the upstream runner's `--bg-preprocessing=256` option. The reported tolerance results describe the recorded comparison for this fixed reference case and do not establish equivalence with that upstream runner setting or with other inputs.
