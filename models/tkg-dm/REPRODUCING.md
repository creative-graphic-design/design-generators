# TKG-DM reproduction

This guide compares TKG-DM noise transformation and one SDXL output with the pinned author implementation, checks repeatable SD 1.5 package inference, and loads both package pipelines. Reference generation, comparison, and loading run together in one acceptance test; the author implementation has no SD 1.5 pipeline. No author source or generated image fixture is tracked in this repository.

| Model family         | Checkpoint revision                        | Output                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | Acceptance scope                                               |
| -------------------- | ------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| Stable Diffusion 1.5 | `451f4fe16113bff5a5d2269ed5ad43b0592e9a14` | [512×512](https://github.com/creative-graphic-design/design-generators/blob/main/models/tkg-dm/tests/vendor_parity/test_tkg_dm_parity.py#L439-L440)                                                                                                                                                                                                                                                                                                                                          | Noise comparison and repeatable package inference              |
| SDXL                 | `462165984030d82259a11f4367a4eed129e94a7b` | [1024×1024](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/462165984030d82259a11f4367a4eed129e94a7b/unet/config.json#L202), calculated from the [default-size code](https://github.com/huggingface/diffusers/blob/v0.39.0/src/diffusers/pipelines/stable_diffusion_xl/pipeline_stable_diffusion_xl.py#L267-L273) [here](https://github.com/huggingface/diffusers/blob/v0.39.0/src/diffusers/pipelines/stable_diffusion_xl/pipeline_stable_diffusion_xl.py#L1029-L1031) | Noise comparison, author image comparison, and package loading |

Workflow order: prepare the package environment, get assets, check data, generate references, smoke-test loading, run parity checks, and review results. Data preparation and standalone reference or loading runs are not applicable; conversion is omitted because TKG-DM is code-only.

## Prerequisites

Run commands from the repository root. The currently recorded runtime used Python 3.13.16, PyTorch 2.13.0+cu130, [`🧨diffusers`](https://huggingface.co/docs/diffusers/index) 0.39.0, and [`🤗transformers`](https://huggingface.co/docs/transformers/index) 5.13.0. Both implementations use versions selected by this repository's `uv.lock` because the author source has no dependency lockfile.

Set `GPU_ID` to one CUDA device. `TKG_DM_AUTHOR_REPO` and `TKG_DM_PARITY_OUTPUT_DIR` override the checkout and generated-file paths; relative paths resolve from the repository root. By default, the scripts use the ignored repository paths `.cache/tkg-dm/author` and `.cache/tkg-dm/parity-output`.

```bash
export GPU_ID="<gpu-index>"
export TKG_DM_AUTHOR_REPO=".cache/tkg-dm/author"
export TKG_DM_PARITY_OUTPUT_DIR=".cache/tkg-dm/parity-output"
```

Prepare the package environment with the same resolver settings used for the recorded checks:

```bash
UV_NO_CONFIG=1 UV_EXCLUDE_NEWER='7 days' uv sync --package tkg-dm --locked
```

| Step                | Availability and required inputs                               | Runtime and extras                                                                               | Resources and evidence                    | Outputs                                                       |
| ------------------- | -------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ | ----------------------------------------- | ------------------------------------------------------------- |
| Get Assets          | Runnable                                                       | Git; pinned author revision                                                                      | Ordinary CPU; network access              | `$TKG_DM_AUTHOR_REPO`                                         |
| Check Data          | Not applicable: no model dataset is required.                  | None                                                                                             | No CPU or GPU work                        | No data preparation output                                    |
| Generate References | Not applicable: author references are generated during parity. | Pytest vendor-parity test                                                                        | One CUDA device                           | Author noise and SDXL image references                        |
| Smoke-Test Loading  | Not applicable: both pipeline loads run during parity.         | Pytest vendor-parity test                                                                        | One CUDA device and both base checkpoints | Both package pipeline loads                                   |
| Run Parity Checks   | Runnable                                                       | Pinned author checkout, both base checkpoints, `uv run --package tkg-dm`, pytest, and pytest-cov | One CUDA device; fixed acceptance cases   | `$TKG_DM_PARITY_OUTPUT_DIR/results.json` and package examples |

The parity wrapper assigns `GPU_ID` to `CUDA_VISIBLE_DEVICES`. The test loads the pinned base checkpoints through `diffusers`; model files are not copied into this package.

## Get Assets

The author checkout stays local under the ignored cache directory and is not redistributed. The parity test loads Stable Diffusion 1.5 and SDXL checkpoints at the revisions in the matrix above.

```bash
bash models/tkg-dm/reproduce/get-assets.sh
```

## Check Data

Not applicable: TKG-DM has no model dataset or independent data preparation step.

## Generate References

Not applicable: Author noise and SDXL image references are generated inside the parity test so both implementations share its fixed runtime, inputs, and settings.

## Smoke-Test Loading

Not applicable: The parity test loads both package pipelines with the standard `diffusers` loader and exercises their inference paths.

## Run Parity Checks

The author implementation is [`ryugo417/TKG-DM` at its pinned revision](https://github.com/ryugo417/TKG-DM/tree/6dae8837021e4dd2eeea8e53b9ca7c5c8447bd10). That repository has no declared license. Keep its checkout temporary and do not redistribute it.

The [Creative Graphic Design fork](https://github.com/creative-graphic-design/TKG-DM/tree/b1494d14b6f659d6b25a925b119a1ef4c6ddc037) is Apache-2.0 licensed ([license](https://github.com/creative-graphic-design/TKG-DM/blob/b1494d14b6f659d6b25a925b119a1ef4c6ddc037/LICENSE)). Its SD 1.5 pipeline, tests, and notebooks are not used as the author reference here. Both fork pipelines accept a `latents` argument but omit it when calling `super().prepare_latents` ([SD 1.5 source](https://github.com/creative-graphic-design/TKG-DM/blob/b1494d14b6f659d6b25a925b119a1ef4c6ddc037/src/tkg_dm/pipelines/pipeline_stable_diffusion.py#L53-L73), [SDXL source](https://github.com/creative-graphic-design/TKG-DM/blob/b1494d14b6f659d6b25a925b119a1ef4c6ddc037/src/tkg_dm/pipelines/pipeline_stable_diffusion_xl_pipeline.py#L48-L68)). This package passes caller-supplied latents to the base loader before applying its shift ([SD 1.5 source](https://github.com/creative-graphic-design/design-generators/blob/main/models/tkg-dm/src/tkg_dm/pipeline_tkg_dm.py#L346-L357), [SDXL source](https://github.com/creative-graphic-design/design-generators/blob/main/models/tkg-dm/src/tkg_dm/pipeline_tkg_dm.py#L452-L463)). The pinned author pipeline passes `negative_prompts` ([author source](https://github.com/ryugo417/TKG-DM/blob/6dae8837021e4dd2eeea8e53b9ca7c5c8447bd10/pipeline.py#L63-L68)). `diffusers` 0.39.0 names the SDXL call argument `negative_prompt` ([source](https://github.com/huggingface/diffusers/blob/v0.39.0/src/diffusers/pipelines/stable_diffusion_xl/pipeline_stable_diffusion_xl.py#L832-L835)); the parity test maps the author keyword to it ([adapter](https://github.com/creative-graphic-design/design-generators/blob/main/models/tkg-dm/tests/vendor_parity/test_tkg_dm_parity.py#L302-L313)).

The paper specifies `target_shift=0.07` for both families. The author SDXL implementation uses `0.11`, which is its default and the end-to-end reference here. SD 1.5 uses `0.07` because the author source provides no SD 1.5 pipeline. The shift raises the positive-value ratio of latent channels 1 and 2 by the specified amount. The reference and package runs share the GPU type, Python runtime, pinned `diffusers` version, base model revision, prompts, precision, scheduler, seed, and inference settings.

The test compares noise generated from the same fp16 input latent with `rtol=1e-5` and `atol=1e-6`. The SDXL normalized RGB comparison requires PSNR of at least 48 dB and MAE no greater than `1/255`. SD 1.5 package inference repeats with the same seed and settings, and the RGB outputs must be identical. The vendor-parity test defines these tolerances and limits in its [constants](https://github.com/creative-graphic-design/design-generators/blob/main/models/tkg-dm/tests/vendor_parity/test_tkg_dm_parity.py#L45-L48). It applies them in the [noise assertion](https://github.com/creative-graphic-design/design-generators/blob/main/models/tkg-dm/tests/vendor_parity/test_tkg_dm_parity.py#L237) and [SDXL image assertions](https://github.com/creative-graphic-design/design-generators/blob/main/models/tkg-dm/tests/vendor_parity/test_tkg_dm_parity.py#L367-L368).

| Setting         | Stable Diffusion 1.5                                                                    | SDXL                                       |
| --------------- | --------------------------------------------------------------------------------------- | ------------------------------------------ |
| Base model      | `stable-diffusion-v1-5/stable-diffusion-v1-5`                                           | `stabilityai/stable-diffusion-xl-base-1.0` |
| Prompt          | `yellow lemon and slice, realistic, photo-realistic, 4K, high resolution, high quality` | Same                                       |
| Negative prompt | `background, character, cartoon, anime, text, fail, low resolution`                     | Same                                       |
| Seed            | `1234`                                                                                  | `1234`                                     |
| Precision       | fp16                                                                                    | fp16                                       |
| Scheduler       | DDIM                                                                                    | DDIM                                       |
| Inference steps | 50                                                                                      | 50                                         |
| Guidance scale  | 7.5                                                                                     | 7.5                                        |
| Output          | 512×512                                                                                 | 1024×1024                                  |
| `target_shift`  | 0.07                                                                                    | 0.11                                       |

Run the combined reference, parity, loading, and network-free package checks once:

```bash
bash models/tkg-dm/reproduce/run-parity-checks.sh "$GPU_ID"
```

The wrapper requires the pinned author checkout, sets `PARITY_REQUIRE=1`, and uses `uv run --package tkg-dm` for the vendor-parity pytest selection and package tests. `diffusers` 0.39.0 resolves uncached checkpoint files through `snapshot_download` and its cache directory ([loader source](https://github.com/huggingface/diffusers/blob/v0.39.0/src/diffusers/pipelines/pipeline_utils.py#L1783-L1795)). The test writes `results.json` and both package example PNGs under `$TKG_DM_PARITY_OUTPUT_DIR`. It also writes the SDXL comparison images as `sdxl_reference.png` and `sdxl_package_parity.png`. The results record software versions, device, source and checkpoint revisions, metrics, dimensions, and image hashes. Loading uses the standard `from_pretrained` interface for both families.

## Results and Limitations

The recorded run used the pinned author source and base checkpoints above. It measured zero maximum absolute noise error for both families. SDXL and repeated SD 1.5 outputs were pixel-identical; SDXL PSNR was infinite and its MAE was zero. The SDXL criteria and noise tolerances were fixed before that run.

| Recorded image                     | SHA-256                                                            |
| ---------------------------------- | ------------------------------------------------------------------ |
| Original 512×512 SD 1.5 RGB output | `4c76d1b6af804a6660f0a5ca2b3d335118b0af497cb361e997c418c5f6becdc3` |
| SD 1.5 package example PNG         | `54ce56eb88007f66f186e0d7962586e4ace6f4ea9163aee76adc8e0ccd0c7ea7` |
| SDXL package example PNG           | `1ca97db64162d18cb78c10473c905d38f0f2b9821e8f2ca221973876ca39b4fe` |

The generated metrics and hashes are recorded in `$TKG_DM_PARITY_OUTPUT_DIR/results.json`; the example images are `sd15_readme_example.png` and `sdxl_readme_example.png` in the same directory. Check the PNG hashes with `sha256sum "$TKG_DM_PARITY_OUTPUT_DIR/sd15_readme_example.png" "$TKG_DM_PARITY_OUTPUT_DIR/sdxl_readme_example.png"`; the SD 1.5 RGB hash is the `sd15_repeatability.first_rgb_sha256` value in `results.json`. Only the two package examples are candidates for the public documentation-images dataset, under `tkg-dm/`, after their hashes are checked. The author source, base weights, parity outputs, and image fixtures must not be committed.

Stable Diffusion 1.5 agreement covers the shared noise transformation and repeatable package inference because the author repository has no SD 1.5 pipeline.
