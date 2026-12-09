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

The pinned base checkpoint is [sd2-community/stable-diffusion-2-1-base](https://huggingface.co/sd2-community/stable-diffusion-2-1-base/commit/4e63672c03103b6c636b8fb4119ba982469b2955). Matching weight hashes and the component-file SHA-256 manifest are recorded in the README's [Base Checkpoint Provenance and Integrity section](https://github.com/creative-graphic-design/design-generators/blob/main/models/collage-diffusion/README.md). Both comparison paths must use the same snapshot.

The comparison images, latents, metrics, input assets, and private Hub location are not committed or written here. The package has no converted Collage Diffusion checkpoint; the loading smoke test uses the pinned Stable Diffusion base model.

For an external notebook comparison, check runtime and memory needs before starting, then stop the session after uploading outputs and verify that it has ended.
