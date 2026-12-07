# Reproducing StructureDiffusion CPU Agreement

This guide compares StructureDiffusion with the pinned reference using CPU inference. The comparison checks noun phrases, CLIP token spans, independently assembled key/value conditioning, and final images. Both paths load and sample through [`🧨diffusers`](https://huggingface.co/docs/diffusers/index); the reference image uses the pinned reference attention processors in a separate base pipeline. The comparison does not inspect per-layer attention outputs or claim parity with the reference checkpoint loader or native sampler.

Run commands from the repository root. This code-only package performs no checkpoint conversion. It publishes code only and contains no StructureDiffusion checkpoint. It uses no dataset. Keep parity reports and generated images under `.cache/structure_diffusion/parity/` by default; set `STRUCTURE_DIFFUSION_PARITY_OUTPUT` to use another directory, and do not commit generated artifacts. The package CPU dependencies require at least 3 GB of free disk space.

Workflow order: prepare the CPU environment and reference source, smoke-test local loading with tiny components, then run the coupled 64×64 rehearsal and 512×512 image comparison.

## Prerequisites

Use a standard CPU environment with at least 3 GB of free disk space. Check out the repository revision to reproduce and run these commands from its root. Install `uv`, then prepare the workspace, CPU PyTorch, `einops`, and constituency parser with the existing package setup commands:

```bash
python -m pip install uv
uv sync --all-packages --group dev --group docs \
  --no-install-package torch --no-install-package torchvision
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu "torch==2.13.0"
uv pip install --python .venv/bin/python "einops>=0.8"
export UV_NO_SYNC=1
.venv/bin/python -c "import stanza; stanza.download('en', processors='tokenize,pos,constituency')"
```

| Step                | Availability and required inputs                                                          | Runtime and extras                        | Resources and evidence                                                                                | Outputs                                                                                                                |
| ------------------- | ----------------------------------------------------------------------------------------- | ----------------------------------------- | ----------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| Get Assets          | Runnable                                                                                  | none                                      | CPU; `git` available                                                                                  | Pinned reference submodule                                                                                             |
| Check Data          | Not applicable: no dataset inputs.                                                        | none                                      | No data audit is needed                                                                               | No data report                                                                                                         |
| Generate References | Not applicable: reference and package images are generated together during parity checks. | `structure-diffusion` with `vendor` extra | CPU; pinned reference submodule and parser model                                                      | `.cache/structure_diffusion/parity/` by default; override with `STRUCTURE_DIFFUSION_PARITY_OUTPUT`                     |
| Smoke-Test Loading  | Runnable                                                                                  | `structure-diffusion`                     | CPU; tiny randomly initialized components; local files only                                           | Pytest result                                                                                                          |
| Run Parity Checks   | Runnable                                                                                  | `structure-diffusion` with `vendor` extra | Standard CPU session; external Stable Diffusion 1.4 checkpoint and parser models download when needed | `.cache/structure_diffusion/parity/cpu-{64,512}.json`, `package-{64,512}.png`, and `reference-{64,512}.png` by default |

## Get Assets

This wrapper initializes `vendor/structured-diffusion-guidance` at the commit recorded by the repository checkout. Before parity, obtain access to the gated external `CompVis/stable-diffusion-v1-4` checkpoint and accept its CreativeML OpenRAIL-M terms. `diffusers` downloads the checkpoint and keeps it in the Hugging Face cache; this package does not provide or publish it.

```bash
bash models/structure-diffusion/reproduce/get-assets.sh
```

## Check Data

Not applicable: StructureDiffusion uses no dataset.

## Generate References

Not applicable: each parity invocation generates the package and reference images from the same prompt, seed, scheduler, and starting latent.

## Smoke-Test Loading

This local-only test saves and reloads a tiny pipeline with randomly initialized components. It does not download model weights.

```bash
bash models/structure-diffusion/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

The wrapper first runs the 64×64 rehearsal, then the 512×512 comparison. Each run uses prompt `A red car and a white sheep`, seed 42, constituency parsing, guidance scale 7.5, CPU float32, and 10 PNDM steps through `diffusers`' PLMS path with `skip_prk_steps=True`. Both paths receive the same precomputed initial latent. The reference applies the demo's prompt lowercasing before parsing and token alignment.

```bash
bash models/structure-diffusion/reproduce/run-parity-checks.sh
```

The test records phrase and token-span comparisons, key/value differences, latent digest, load and generation times, elapsed time, peak process RSS, and pixel differences. At both resolutions, the noun phrases and token spans matched, measured key/value differences were zero, and reference and package images were bit-exact. The recorded runtimes were 126.777 seconds at 64×64 and 948.902 seconds at 512×512.

## Results and Limitations

The reference attention processors generate the reference images; the test does not compare per-layer attention outputs. Both implementations use `diffusers` to load the model and run sampling, so the result does not establish parity with the reference checkpoint loader or native sampler. The package unit suite also covers the tiny local `save_pretrained` to `from_pretrained` round trip; the parity checks require the pinned reference source, parser model, and Stable Diffusion checkpoint.
