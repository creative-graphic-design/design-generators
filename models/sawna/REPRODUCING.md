# Reproducing SAWNA

This guide checks SAWNA against the pinned EQUES Space implementation for masked noise, generated pixels, and repeatability, with bitwise equality required for all three base checkpoints. SAWNA is code-only and has no checkpoint conversion; the acceptance test loads the original base checkpoints inside one coupled reference and package comparison.

The acceptance inputs are pinned to these source and model revisions:

| Source                                                                                                                                | Revision                                   |
| ------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------ |
| [EQUES Space](https://huggingface.co/spaces/EQUES/Space-Aware_Text-to-Image_Generation/tree/e0a8f843a0b4e62c0650b03d5f335271ecb36d0b) | `e0a8f843a0b4e62c0650b03d5f335271ecb36d0b` |
| Stable Diffusion 1.5                                                                                                                  | `451f4fe16113bff5a5d2269ed5ad43b0592e9a14` |
| Stable Diffusion 2.1                                                                                                                  | `bb2154823665391b4fb29b0b9cf82a198964ee05` |
| Stable Diffusion XL                                                                                                                   | `462165984030d82259a11f4367a4eed129e94a7b` |

Workflow order: Prerequisites → Get Assets → Check Data → Generate References → Smoke-Test Loading → Run Parity Checks → Results and Limitations.

## Prerequisites

Run these commands from the repository root. The CPU-only package tests check the package implementation without model downloads or generated artifacts:

```bash
uv run --package sawna --locked \
  --with pytest==9.1.1 --with pytest-cov==7.1.0 \
  python -m pytest models/sawna/tests --cov=sawna --cov-report=term-missing \
  -m 'not vendor_parity and not integration'
```

The acceptance run uses Python `3.11.17`, PyTorch `2.13.0+cu130`, [`🧨diffusers`](https://huggingface.co/docs/diffusers/index) `0.39.0`, [`🤗transformers`](https://huggingface.co/docs/transformers/index) `5.13.0`, Hugging Face Hub `1.23.0`, and one available GPU. It uses fp16, seed `1234`, prompt `A majestic lion in a natural landscape`, box `(0.3, 0.3, 0.7, 0.7)`, target shift `0.07`, automatic blur, 25 inference steps, guidance scale `7.5`, and no negative prompt.

The package suite has one GPU-only acceptance case; the no-GPU preflight skips it. The documented wrapper sets `PARITY_REQUIRE=1`, so the acceptance run fails if GPU access or source assets are unavailable.

The step table shows which operations run independently. Set `GPU_ID` to the one GPU the parity command should see; the wrapper sets `CUDA_VISIBLE_DEVICES` from this value.

| Step                | Availability and required inputs                                                                                                | Runtime and extras                                       | Resources and evidence                                                                 | Outputs                                                                  |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------- | -------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| Get Assets          | Not applicable: the parity command downloads the pinned Space source and base checkpoints during the coupled run.               | Hugging Face Hub access through the acceptance test.     | One GPU; three pinned base checkpoints.                                                | Cached source and model files managed by their libraries.                |
| Check Data          | Not applicable: SAWNA has no dataset input or independent data preparation step.                                                | None.                                                    | No dataset required.                                                                   | None.                                                                    |
| Generate References | Not applicable: reference and package outputs are generated together by the parity test.                                        | Same environment as Run Parity Checks.                   | One GPU; pinned Space source.                                                          | Reference tensors are recorded with parity artifacts.                    |
| Smoke-Test Loading  | Not applicable: SAWNA has no converted checkpoint; the coupled parity test loads each base checkpoint for both implementations. | Same environment as Run Parity Checks.                   | One GPU; all three pinned base checkpoints.                                            | Model-load results are part of the parity run.                           |
| Run Parity Checks   | Runnable                                                                                                                        | Python 3.11 and the pinned package extras; one `GPU_ID`. | One GPU; all three pinned checkpoints; bitwise noise, image, and repeatability checks. | `.cache/sawna/parity/` PNGs, tensor archives, and `parity-results.json`. |

## Get Assets

Not applicable: the parity command downloads the pinned Space source and base checkpoints as part of the joint run.

## Check Data

Not applicable: SAWNA does not use a dataset or require data preparation.

## Generate References

Not applicable: reference generation is coupled to parity so each reference and package comparison uses the same checkpoint, prompt, box, seed, and runtime.

## Smoke-Test Loading

Not applicable: SAWNA has no converted checkpoint for an independent smoke test; the parity test calls `from_pretrained` for all three pinned checkpoints in both paths.

## Run Parity Checks

Set `GPU_ID` in your shell to one available device, such as `0`. The wrapper runs the pinned Space comparison once and sets `CUDA_VISIBLE_DEVICES` from that value, regardless of the caller's ambient setting. Output files go to `.cache/sawna/parity` by default. Set `SAWNA_PARITY_OUTPUT_DIR` to another output directory when needed; relative values resolve from the repository root.

The acceptance test downloads the pinned [EQUES Space revision](https://huggingface.co/spaces/EQUES/Space-Aware_Text-to-Image_Generation/tree/e0a8f843a0b4e62c0650b03d5f335271ecb36d0b) and records SHA-256 hashes for `app.py` and `tkg_dm.py` from that revision:

| File                                     | SHA-256                                                            |
| ---------------------------------------- | ------------------------------------------------------------------ |
| `app.py` at the pinned Space revision    | `0e162d6e90f288d19731ac67a0cb7c7a77154221c75d71f86495172e205b5ed5` |
| `tkg_dm.py` at the pinned Space revision | `475c4b7f82e133eb7ff589dd94f08535a88cbe32b3d40ea90e7daafce8a974b7` |

```bash
bash models/sawna/reproduce/run-parity-checks.sh "$GPU_ID"
```

The command requires `PARITY_REQUIRE=1`, so missing GPU access or source assets fail instead of skipping. It preserves the existing pytest version pins and runs the coupled acceptance test for all three checkpoints.

The acceptance test downloads the pinned EQUES Space revision, runs the Space image-generation function with the pinned `TKGDMPipeline`, and compares the captured masked-noise tensor with the package result. It then compares generated pixels and runs two package calls with identically seeded generators to verify repeatability through the public `generator` argument. Noise, generated pixels, and repeated outputs must be bitwise equal.

## Results and Limitations

The recorded acceptance results show bitwise matches for masked noise, generated pixels, and repeatability on all three pinned checkpoints. The run writes one PNG and one tensor archive per checkpoint plus `parity-results.json` under `.cache/sawna/parity/` by default. The JSON records the source and model revisions, dependency versions, GPU, scheduler hashes, generation arguments, and result hashes.

The recorded comparison environment uses PyTorch `2.13.0+cu130`, `diffusers` `0.39.0`, `transformers` `5.13.0`, and Hugging Face Hub `1.23.0`.

| Example image                                  | Masked noise | Generated image | Repeatability | SHA-256                                                            |
| ---------------------------------------------- | ------------ | --------------- | ------------- | ------------------------------------------------------------------ |
| `sawna-stable-diffusion-1-5-lion-seed1234.png` | Exact match  | Exact match     | Exact match   | `6815ed8367c172d979ca977d87eea740dee8573c918358f168adef0af414626b` |
| `sawna-stable-diffusion-2-1-lion-seed1234.png` | Exact match  | Exact match     | Exact match   | `5cd7a5ecb206921409f7da41b6cf33c8e3b3c53e9b3d0d59c961bea97435e571` |
| `sawna-stable-diffusion-xl-lion-seed1234.png`  | Exact match  | Exact match     | Exact match   | `2442d20ecc3f6820bf0ca7f6f54c8555035b5bb2af21304eb45490efd9caf065` |

Verify the example image checksums after the run:

```bash
output_dir="${SAWNA_PARITY_OUTPUT_DIR:-.cache/sawna/parity}"
sha256sum \
  "$output_dir/sawna-stable-diffusion-1-5-lion-seed1234.png" \
  "$output_dir/sawna-stable-diffusion-2-1-lion-seed1234.png" \
  "$output_dir/sawna-stable-diffusion-xl-lion-seed1234.png"
```

These PNGs are the examples used by the README. Upload them to `creative-graphic-design/documentation-images` under `sawna/`, preserve their names, and verify each uploaded file by comparing its SHA-256 with the local output. Keep JSON and tensor archives with the run record outside git.

Record the package commit, GPU, runtime, elapsed time, compute-unit balance, dependency versions, scheduler hashes, generation settings, and pass and skip counts for each rerun. If a comparison is not bitwise equal, preserve the artifacts and identify the first differing tensor before proposing a tolerance. A tolerance requires a measured numerical cause and written justification before changing the comparison criterion.
