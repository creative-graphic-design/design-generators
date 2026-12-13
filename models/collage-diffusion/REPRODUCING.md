# Reproducing Collage Diffusion

This walkthrough runs Collage Diffusion's synthetic CPU contract tests and the pinned Stable Diffusion 2.1 loading smoke test. The notebook comparison uses temporary reference code and privately staged example assets.

Workflow order: get assets, generate references, smoke-test loading, then run parity checks.

## Prerequisites

Run reproduction wrappers from the repository root. They select the collage-diffusion workspace package and its dependencies.

Use the model repository's [source-assets directory](https://huggingface.co/creative-graphic-design/collage-diffusion/tree/main/source-assets) for private notebook comparisons. The source notebook and its linked images and embeddings have no declared distribution license, so keep them and comparison outputs out of Git.

| Step                | Availability and required inputs                                                                 | Runtime and extras                            | Resources and evidence                                                      | Outputs                                 |
| ------------------- | ------------------------------------------------------------------------------------------------ | --------------------------------------------- | --------------------------------------------------------------------------- | --------------------------------------- |
| Get Assets          | Runnable                                                                                         | uv; collage-diffusion; source-assets          | Ordinary host CPU; downloads the archived source-assets directory           | .cache/collage-diffusion/source-assets/ |
| Check Data          | Not applicable: Collage Diffusion uses example image layers and has no dataset preparation step. | None                                          | No dataset evidence                                                         | None                                    |
| Generate References | Blocked: the temporary notebook comparison runner is not stored in this repository.              | Notebook and private example assets           | Reference code and assets are unavailable here                              | None                                    |
| Smoke-Test Loading  | Runnable                                                                                         | uv; collage-diffusion; pinned checkpoint      | Ordinary host CPU; loads the pinned snapshot with Euler Ancestral scheduler | Printed pipeline class                  |
| Run Parity Checks   | Runnable                                                                                         | uv; collage-diffusion; workspace dependencies | Ordinary host CPU; synthetic CPU contract tests                             | Pytest result                           |

## Get Assets

Download the model repository's source-assets directory into the package-local cache. Keep source assets out of Git.

```bash
bash models/collage-diffusion/reproduce/get-assets.sh
```

## Check Data

Not applicable: the examples use image layers and embeddings rather than a dataset.

## Generate References

Blocked: the temporary notebook comparison runner is not stored in this repository.

## Smoke-Test Loading

Load the pinned mirror with from_pretrained and Euler Ancestral so the scheduler provides sigma values required by cross-attention guidance. The notebook names the original base model, which returns HTTP 404. Use the linked pinned mirror so both comparison paths load the same snapshot.

```bash
bash models/collage-diffusion/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

Run the synthetic CPU contract suite. It does not download the Stable Diffusion checkpoint or notebook assets, and it does not run the private notebook comparison.

```bash
bash models/collage-diffusion/reproduce/run-parity-checks.sh
```

## Results and Limitations

The recorded notebook comparison used Bento Box, Cake Table, and Toy Box layers with their selected textual-inversion embeddings from `source-assets`.

The recorded independent comparison passed all six scene-and-seed conditions. Bento Box and Toy Box used strength 0.8 and noise_blur 20; Cake Table used strength 0.75 and noise_blur 10. Each scene used seeds 0 and 1 with 10 requested steps, giving 8 or 7 active steps. The Cake Table control used inversion steps [500, 1000, 1000, 1000, 100] in layer order. Setting all five steps to 1000 changed seed-0 RGB RMSE to 0.120.

The recorded comparison used torchvision 0.15.1; four Toy Box masks matched at 64×64, while antialiasing changed the maximum mask difference to 0.5504.

The notebook's example omits num_inference_steps and therefore uses 50 steps by default. The independent comparison requested 10 steps on both paths to limit runtime. Both paths used the same resized input, prompt, scheduler, settings, and seed.

The comparison recorded RGB output shapes, RMSE, maximum absolute pixel difference, PSNR, input hashes, software versions, and per-step latent differences. On divergence, it recorded the first differing stage among compositing, prompt tokens, text embeddings, initial latents, attention scores, scheduler output, per-layer mask blending, and decoding. Comparison outputs were saved only in private Hub storage.

The reference behavior preserves Pillow's RGBA paste-mask semantics, which apply alpha both as source opacity and mask opacity. With textual inversion, token spans widen one position to the left while their end remains unchanged. Attention masks use float64 bilinear resizing with align_corners=False and antialias=False. Source strength is quantized to uint8 before nearest-neighbor latent-grid resizing. Attention guidance requires scheduler sigmas. Preservation uses a timestep-dependent threshold and neighborhood dilation.

The pinned base checkpoint is [sd2-community/stable-diffusion-2-1-base](https://huggingface.co/sd2-community/stable-diffusion-2-1-base/commit/4e63672c03103b6c636b8fb4119ba982469b2955). Both comparison paths must use the same snapshot; matching weight hashes and the component-file SHA-256 manifest are recorded below.

The comparison images, latents, metrics, input assets, and private Hub location are not committed or written here. The package has no converted Collage Diffusion checkpoint; the loading smoke test uses the pinned Stable Diffusion base model.

For an external notebook comparison, check runtime and memory needs before starting, then stop the session after uploading outputs and verify that it has ended.

**Base checkpoint provenance and integrity.**

The authors' notebook names `stabilityai/stable-diffusion-2-1-base`, but that Hub repository returns HTTP 404. The comparison and package examples use `sd2-community/stable-diffusion-2-1-base` at the [pinned checkpoint revision](https://huggingface.co/sd2-community/stable-diffusion-2-1-base/commit/4e63672c03103b6c636b8fb4119ba982469b2955). The model card declares the CreativeML Open RAIL++-M license; users must review and follow those terms.

The main weight files were checked across three available copies. Their SHA-256 values match byte-for-byte:

| Copy                                         | Revision                                   | UNet SHA-256                                                       | VAE SHA-256                                                        | Text encoder SHA-256                                               |
| -------------------------------------------- | ------------------------------------------ | ------------------------------------------------------------------ | ------------------------------------------------------------------ | ------------------------------------------------------------------ |
| `sd2-community/stable-diffusion-2-1-base`    | `4e63672c03103b6c636b8fb4119ba982469b2955` | `6dfae3e5f7d459b50f4b0850ead945972c75bb0e1897628933e169eb43974214` | `a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815` | `cce6febb0b6d876ee5eb24af35e27e764eb4f9b1d0b7c026c8c3333d4cfc916c` |
| `Manojb/stable-diffusion-2-1-base`           | `0094d483a120f3f33dafbd187ea4aa60d10de75c` | same                                                               | same                                                               | same                                                               |
| `LanguageMachines/stable-diffusion-2-1-base` | `2579f99c90b5a3019fc115ee9566d5ec4f17fccf` | same                                                               | same                                                               | same                                                               |

SHA-256 values for every file used from the selected pinned snapshot:

| File                                         | SHA-256                                                            |
| -------------------------------------------- | ------------------------------------------------------------------ |
| `model_index.json`                           | `518553e098fdaa4153d9a92139e344e44f53bb329c22f383293e3099c4f1bad2` |
| `feature_extractor/preprocessor_config.json` | `2a1da83b5e1032aaeef397552ddb408dca0d8cd1dc58f61bf6abf38d6f33a0a2` |
| `scheduler/scheduler_config.json`            | `11ac5627d7df0fa344b875c4b5722b1767a8a2aa1684c2cf8b4d614300127234` |
| `text_encoder/config.json`                   | `7e33bfc475f6cf76e69b28b101993ca834d1f22ff4d35caefde32d63d4f42fba` |
| `text_encoder/model.safetensors`             | `cce6febb0b6d876ee5eb24af35e27e764eb4f9b1d0b7c026c8c3333d4cfc916c` |
| `tokenizer/merges.txt`                       | `9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a` |
| `tokenizer/special_tokens_map.json`          | `f118ab3a983206e4f32583448de6bd6aae4ee21869135cef1f5848a753cdaab6` |
| `tokenizer/tokenizer_config.json`            | `d562b18a0c6d32a168fce3d7a342fce64579ebacffb98fb71b0affc494fc32d8` |
| `tokenizer/vocab.json`                       | `e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349` |
| `unet/config.json`                           | `ce0c6d379e3b1d3e1f79338de70c80a1e36f17a6372439a8249b6fb0dfa1b608` |
| `unet/diffusion_pytorch_model.safetensors`   | `6dfae3e5f7d459b50f4b0850ead945972c75bb0e1897628933e169eb43974214` |
| `vae/config.json`                            | `424117cb534ce03497c41305ed868980123917b2b6abba4bbaa615e968772903` |
| `vae/diffusion_pytorch_model.safetensors`    | `a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815` |

Both sides of the notebook comparison use this same pinned snapshot and the file hashes listed above. The selected model copy and its weights are not redistributed by this package.
