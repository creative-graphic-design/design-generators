# Reproducing StructureDiffusion CPU Agreement

This guide compares the StructureDiffusion pipeline with the authors' method on a CPU. In the recorded run, both made exactly the same images, bit for bit, at 64×64 and 512×512 pixels.

Workflow order: prepare the environment, get the authors' code, smoke-test loading, then run the comparison. There is no model to convert, because the method only uses Stable Diffusion 1.4.

## Prerequisites

You need Git, Python with `pip`, and free disk space for the packages (at least 3 GB) and for Stable Diffusion 1.4 (about 4 GB). Run every command from the root of a [design-generators](https://github.com/creative-graphic-design/design-generators) clone.

These commands install all packages in the repository with the CPU version of PyTorch, and download the English parser models. The comparison refuses to run if PyTorch can see a GPU. `UV_NO_SYNC=1` stops `uv` from replacing the CPU version later.

```bash
python -m pip install uv
uv sync --all-packages --group dev --group docs \
  --no-install-package torch --no-install-package torchvision
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu "torch==2.13.0"
uv pip install --python .venv/bin/python "einops>=0.8"
export UV_NO_SYNC=1
.venv/bin/python -c "import stanza; stanza.download('en', processors='tokenize,pos,constituency')"
```

| Step                | Availability and required inputs                             | Runtime and extras                  | Resources and evidence                                  | Outputs                                                                                 |
| ------------------- | ------------------------------------------------------------ | ----------------------------------- | ------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| Get Assets          | Runnable                                                     | Git                                 | Network                                                 | `vendor/structured-diffusion-guidance`                                                  |
| Check Data          | Not applicable: the method uses no dataset.                  | None                                | None                                                    | None                                                                                    |
| Generate References | Not applicable: the comparison makes both images in one run. | None                                | None                                                    | None                                                                                    |
| Smoke-Test Loading  | Runnable                                                     | `structure-diffusion`               | CPU                                                     | Test result                                                                             |
| Run Parity Checks   | Runnable                                                     | `structure-diffusion` with `vendor` | CPU; about 18 minutes; network for Stable Diffusion 1.4 | A JSON report and two PNG images for each size, in `.cache/structure_diffusion/parity/` |

## Get Assets

This step downloads the authors' code as a Git submodule.

```bash
bash models/structure-diffusion/reproduce/get-assets.sh
```

## Check Data

Not applicable: the method uses no dataset.

## Generate References

Not applicable: the comparison makes the authors' image and the package's image in one run.

## Smoke-Test Loading

This step saves a tiny pipeline with random weights and loads it again. It downloads nothing.

```bash
bash models/structure-diffusion/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

This step downloads Stable Diffusion 1.4 (CreativeML OpenRAIL-M license) and runs the comparison at 64×64 pixels, then at 512×512.

```bash
bash models/structure-diffusion/reproduce/run-parity-checks.sh
```

Before the 512×512 run, the script estimates how long it will take from the time of the 64×64 run. It stops if the estimate is over 6.25 hours, which it calls the "0.5 CU cap".

Both sides use the prompt `A red car and a white sheep`, seed 42, 10 steps, guidance scale 7.5, and the same starting noise. The run passes when all of these are true:

- both sides find the same noun phrases, at the same positions in the text
- the encoded texts differ by at most 1e-6
- the images differ by less than 1e-3 on average, with pixel values from 0 to 1

The results go to `.cache/structure_diffusion/parity/`. To use another folder, set `STRUCTURE_DIFFUSION_PARITY_OUTPUT`. Do not commit these files to Git.

## Results and Limitations

Both sizes matched exactly. The run times are rounded and were measured on a CPU with two threads.

| Measurement                         | 64×64                        | 512×512                      |
| ----------------------------------- | ---------------------------- | ---------------------------- |
| Noun phrases, same on both sides    | `a red car`; `a white sheep` | `a red car`; `a white sheep` |
| Token positions, same on both sides | 1–3; 5–7                     | 1–3; 5–7                     |
| Largest difference in encoded text  | 0                            | 0                            |
| Largest pixel difference            | 0                            | 0                            |
| Run time                            | 127 seconds                  | 949 seconds                  |

For the authors' side, their phrase code and attention code run inside the standard [`🧨diffusers`](https://huggingface.co/docs/diffusers/index) pipeline. The comparison therefore does not cover how their own program loads the model or runs the sampling steps. It compares final images, not the output of each attention layer. It also does not cover `conjunction=True` or the scene-graph parser.

The full measurements, including checksums of the starting noise, are in the [recorded result](https://github.com/creative-graphic-design/design-generators/issues/485#issuecomment-6608854871).
