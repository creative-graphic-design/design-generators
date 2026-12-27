# Reproducing RADM

This guide converts a RADM checkpoint you already have, loads the result, and compares parts of this package with the original code. The RADM authors released no checkpoint, so you must supply one.

**The conversion script accepts only checkpoints with five classes.** The authors' CGL configuration and our full [training configurations](https://github.com/creative-graphic-design/design-generators/blob/main/models/radm/TRAINING.md#configs) use four. For checkpoints trained with them, use the [short script at the end of this guide](#results-and-limitations).

These steps do not show that converted weights produce the same layouts as the original code. No such comparison has been run for the pipeline.

## Prerequisites

Run every command from the repository root. Install the package, then put these files in place. Nothing is downloaded for you.

```bash
uv sync --package radm --extra training
```

| What you need                                        | Where to put it                                               | Used by                                |
| ---------------------------------------------------- | ------------------------------------------------------------- | -------------------------------------- |
| A RADM checkpoint, trained with either code          | `.cache/radm/original/radm_cgl.pth`                           | Every step up to Smoke-Test Loading    |
| The [original code](https://github.com/JD-GenX/RADM) | `vendor/radm` (run `git submodule update --init vendor/radm`) | Generate References, Run Parity Checks |
| CGL-Dataset V2 annotations and images                | `.cache/radm/data/cgl`                                        | Generate References                    |
| The matching text features                           | `.cache/radm/text_features/cgl`                               | Generate References                    |

Some comparisons need Detectron2. The `vendor` extra installs version 0.6:

```bash
uv sync --package radm --extra training --extra vendor
```

If your CUDA toolkit does not match the installed PyTorch build, build Detectron2 without its CUDA extensions instead:

```bash
CUDA_VISIBLE_DEVICES="" uv sync --package radm --extra training --extra vendor
```

Generate References and Run Parity Checks expect a GPU as their argument, although only Run Parity Checks computes on it. Set `GPU_ID` to one CUDA device index or UUID first.

| Step                | Availability and required inputs                          | Runtime and extras           | Resources and evidence      | Outputs                                   |
| ------------------- | --------------------------------------------------------- | ---------------------------- | --------------------------- | ----------------------------------------- |
| Get Assets          | Runnable                                                  | `radm`                       | CPU; your checkpoint        | JSON summary on stdout                    |
| Check Data          | Not applicable: RADM has no standalone data-check script. | None                         | None                        | None                                      |
| Generate References | Runnable                                                  | `radm`                       | CPU; all files listed above | `.cache/radm/reference/cgl/metadata.json` |
| Convert Checkpoints | Runnable                                                  | `radm`                       | CPU; your checkpoint        | Pipeline in `.cache/radm/converted/cgl/`  |
| Smoke-Test Loading  | Runnable                                                  | `radm`                       | CPU; the converted pipeline | One line with output shapes               |
| Run Parity Checks   | Runnable                                                  | `radm`, `training`, `vendor` | One GPU; the original code  | Pytest summary                            |

Keep checkpoints, converted weights, and images out of version control.

## Get Assets

Despite its name, this step downloads nothing. It reads your checkpoint and prints a JSON summary: its top-level keys, the number of weight tensors, and whether it also holds optimizer, scheduler, or averaged (EMA) weights.

```bash
bash models/radm/reproduce/get-assets.sh
```

## Check Data

Not applicable: RADM has no standalone data-check script.

## Generate References

This step checks that the files above exist and records them in `metadata.json`, with the checkpoint's SHA-256, the seed (1), and the device. It does not run the original model, so it produces no reference layouts.

```bash
bash models/radm/reproduce/generate-references.sh "$GPU_ID"
```

## Convert Checkpoints

This step writes a pipeline directory that `from_pretrained` can load. It stops with an error if any weight in the checkpoint is missing, unknown, or of a different shape.

```bash
bash models/radm/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

This step loads the converted pipeline and runs two sampling steps on a blank 32×32 image. It prints the directory name, the box and label shapes, and the output type:

```bash
bash models/radm/reproduce/smoke-test-loading.sh
```

```text
cgl torch.Size([1, 100, 4]) torch.Size([1, 100]) LayoutGenerationOutput
```

## Run Parity Checks

This step runs the tests that compare the package with the original code.

```bash
bash models/radm/reproduce/run-parity-checks.sh "$GPU_ID"
```

Without the `training` extra, the step stops with `ModuleNotFoundError: No module named 'lightning'`. Most tests whose files are missing are skipped, so read the skip summary.

Two tests fail in the current code, whatever is installed:

- `test_scheduler_ddim_step_matches_vendor_coefficients` expects box values limited to 0–1. Neither this package nor the original code limits them in this step.
- `test_s1_radm_fixed_batch_pre_optimizer_parity` needs Detectron2 to run, and then stops with `Float did not match Double`. It compares 64-bit values from the original code with 32-bit copies from the package.

Three more tests fail unless you have the real dataset and a GPU. The dataset is `RADM_dataset.tar.gz`; [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/radm/TRAINING.md#data) names its source. Its `annotations`, `images`, and `text_features` directories each need a training and a test part.

- `test_s3_radm_production_traingen_fit_wiring` trains for two steps on the dataset in `.cache/radm/data/cgl`.
- `test_s4_aligned_train_mapper_fixture_matches_vendor` and `test_s4_radm_loader_stream_parity` compare the data loading. They also need Detectron2 and these environment variables:

| Variable                 | Value                                                                                                                                                   |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `PARITY_REQUIRE`         | `1`, which also turns missing files into failures in the other tests                                                                                    |
| `RADM_S4_DATA_ROOT`      | Path of the extracted dataset. No directory name in the full path may contain a dot, so use a link to `.cache/radm/data/cgl` whose own path has no dot. |
| `RADM_S4_ALLOW_MISSING`  | `1`, which accepts images without text features                                                                                                         |
| `RADM_S4_ARCHIVE_SHA256` | SHA-256 of `RADM_dataset.tar.gz`. The test only records it.                                                                                             |

With `PARITY_REQUIRE=1`, some of the other tests need more files and environment variables than this guide sets up.

Some tests need only the original source code. They load parts of it and compare:

- the noise schedule and the step that adds noise to boxes
- the time embedding, the box update, and the overlap loss
- the geometry relation between boxes

The test for score filtering and duplicate removal does not read the original source. It compares the package with a copy of that procedure written in the test file.

One test, `test_denoiser_architecture_parity_requires_vendor_dynamic_head`, does less than its name says. It checks that Detectron2 is installed and that the original source defines the expected classes. It does not compare the two networks.

## Results and Limitations

- Agreement between this pipeline and the original code is unverified. The [model card](https://github.com/creative-graphic-design/design-generators/blob/main/models/radm/README.md#parity-results) says the same.
- A successful conversion and loading test shows only that the files load and the output has the right shape.
- The license of the original code and of weights trained with it is unconfirmed. Keep such weights local.

**Converting a four-class checkpoint.** In Convert Checkpoints, a four-class checkpoint stops with `size mismatch for head.blocks.0.class_logits.weight`. A checkpoint trained with this package stops with `No RADM denoiser keys were found`. The script below converts both kinds. Save it as `.cache/radm/convert_trained.py`:

```python
import torch

from radm.configuration_radm import RADMConfig
from radm.conversion import build_pipeline, convert_original_state_dict

payload = torch.load(".cache/radm/original/radm_cgl.pth", map_location="cpu")
if "state_dict" in payload:  # trained with this package
    weights = {
        name.removeprefix("model."): value
        for name, value in payload["state_dict"].items()
    }
else:  # trained with the original code
    weights = convert_original_state_dict(payload["model"])

pipe = build_pipeline(RADMConfig(dataset_name="cgl", num_classes=4))
pipe.denoiser.load_state_dict(weights)
pipe.save_pretrained(".cache/radm/converted/cgl")
```

Run it, then continue with [Smoke-Test Loading](#smoke-test-loading):

```bash
uv run --package radm .cache/radm/convert_trained.py
```

[TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/radm/TRAINING.md) covers training and the comparison of trained models.
