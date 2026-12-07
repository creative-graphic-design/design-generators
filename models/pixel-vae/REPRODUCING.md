# Reproducing PixelVAE CPU agreement

PixelVAE checks CPU agreement with the pinned [CanvasVAE TensorFlow source](https://github.com/CyberAgentAILab/canvas-vae) using the deterministic untrained state and, optionally, a supplied local checkpoint. The acceptance runner measures fixed model, encoder, and training-path cases; it does not train PixelVAE or claim a released checkpoint. Run commands from the repository root in a CPU environment with enough temporary disk for the private 2.99 GB Crello v1 archive and extracted TFRecords. Keep source data, checkpoints, and parity outputs under `.cache/pixel-vae/`; do not commit or publish them. Store required run evidence only in the project's private artifact repository.

Workflow order: Prerequisites, Get Assets, Check Data, Generate References, Convert Checkpoints, Smoke-Test Loading, Run Parity Checks, and Results and Limitations. Get Assets and Check Data provide a standalone source audit. The full parity runner performs its own source download and audit and requires a fresh cache, so use the standalone audit or the full runner in a given cache pass.

## Prerequisites

Initialize the read-only source submodule at the pinned CanvasVAE revision and install the CPU vendor and parity dependencies. The `vendor` extra supplies TensorFlow CPU 2.15.1; the `parity` extra supplies the Keras-compatible optimizer and trace utilities.

| Step                | Availability and required inputs                                                                       | Runtime and extras                                                                                  | Resources and evidence                                                         | Outputs                                                                                                                |
| ------------------- | ------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------- |
| Get Assets          | Runnable                                                                                               | Network access; `curl`, `stat`, and `sha256sum`                                                     | CPU; archive size and SHA-256                                                  | `.cache/pixel-vae/crello-dataset-v1.zip`                                                                               |
| Check Data          | Runnable                                                                                               | Requires downloaded archive; `uv` with the `pixel-vae` member and `vendor` extra                    | CPU; archive digest, source counts, and PNG dimensions                         | `.cache/pixel-vae/crello-v1-dimensions.json` and `.cache/pixel-vae/crello-v1-tfrecords/`                               |
| Generate References | Not applicable: original TensorFlow references are generated with comparison inside Run Parity Checks. | —                                                                                                   | CPU; isolated acceptance runner                                                | Reference and comparison reports under the selected parity directory                                                   |
| Convert Checkpoints | Runnable                                                                                               | Optional local TensorFlow checkpoint prefix; `uv` with `vendor` extra                               | CPU; TensorFlow conversion                                                     | `.cache/pixel-vae/converted/` and its `encoder/` subdirectory                                                          |
| Smoke-Test Loading  | Runnable                                                                                               | Requires converted encoder; `uv` with `pytest` and `pytest-cov`                                     | CPU; package tests and encoder load                                            | Test report and printed latent dimension                                                                               |
| Run Parity Checks   | Runnable                                                                                               | Requires initialized submodule, `vendor` and `parity` extras, and a fresh cache; `uv` with `pytest` | CPU; isolated diagnostics, calibration, frozen limits, and held-out comparison | Archive audit, selection manifest and sidecars, diagnostic and calibration records, frozen limits, and held-out report |

```bash
git submodule update --init vendor/canvas-vae
uv sync --package pixel-vae --extra vendor --extra parity
```

The encoder is a separate workspace member so CanvasVAE can load its embeddings independently. The [training reproduction protocol](https://github.com/creative-graphic-design/design-generators/blob/main/docs/training-reproduction.md) describes the shared evidence stages. [PARITY_PROTOCOL.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/pixel-vae/PARITY_PROTOCOL.md) fixes PixelVAE's CPU metrics, selection rule, and limits before comparison.

## Get Assets

The standalone preflight uses the public `crello-dataset-v1.zip` archive as private reproduction input. Do not redistribute the archive or extracted records.

| File                    | SHA-256                                                            |
| ----------------------- | ------------------------------------------------------------------ |
| `crello-dataset-v1.zip` | `f6cab2d0c4d888f5082e3b19cfa841c6f483cecdfcbc02a30bc87bd3393cf91e` |

```bash
bash models/pixel-vae/reproduce/get-assets.sh
```

The wrapper verifies the expected 2,989,732,284-byte size and prints the archive digest. The digest is recorded in the [Crello launch manifest template](https://github.com/creative-graphic-design/design-generators/blob/main/models/canvas-vae/configs/training/s5_crello_launch_manifest.template.json).

## Check Data

The audit verifies the archive digest and source document counts, extracts the TFRecords, decodes every element PNG to RGBA, and reports malformed or non-256 × 256 examples by element type.

```bash
bash models/pixel-vae/reproduce/check-data.sh
```

Invalid archive content fails the audit. The full runner repeats the audit and rejects existing archive, extraction, or output paths. Start it from a fresh `.cache/pixel-vae/` state after the standalone preflight.

## Generate References

Not applicable: original TensorFlow references are generated with comparison inside Run Parity Checks.

## Convert Checkpoints

The default conversion uses TensorFlow seed 0 to convert the deterministic untrained state into the full model and an independently loadable encoder. To convert a supplied original checkpoint, pass its local checkpoint prefix as the wrapper's only positional argument.

```bash
bash models/pixel-vae/reproduce/convert-checkpoints.sh
```

The converter writes `conversion.json`, `config.json`, and safetensors weights under `.cache/pixel-vae/converted/`; encoder-only files are under `.cache/pixel-vae/converted/encoder/`.

## Smoke-Test Loading

Run the non-parity package suite and load the converted encoder through `from_pretrained`.

```bash
bash models/pixel-vae/reproduce/smoke-test-loading.sh
```

The encoder returns the float32 posterior mean with shape `[batch, 256]`; the smoke command prints `256`. Use `eval()` and `torch.inference_mode()` for deterministic embedding export. The posterior log-variance remains available in the model output for parity diagnostics.

## Run Parity Checks

By default, the wrapper sets `PIXELVAE_PARITY_DIR` to `.cache/pixel-vae/parity/run-<full-commit-sha>` for the current commit. Set it to choose another repository-root-relative run directory. The runner keeps synthetic selector tests, member coverage checks, archive audit, input planning, a report-only diagnostic, three fresh calibrations, frozen limits, and a fresh held-out process. [PARITY_PROTOCOL.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/pixel-vae/PARITY_PROTOCOL.md) fixes input selection and metric bounds.

```bash
bash models/pixel-vae/reproduce/run-parity-checks.sh
```

The runner writes the audit, plan manifest, diagnostic report, three pre-comparison input selections, calibration records, frozen limits, and held-out report beneath the selected parity directory. Each calibration and held-out comparison runs in a separate process. The limit utility checks each selection sidecar against its metric record. It rejects repeated S1 or training IDs, unexpected indexes, mismatched source-state digests, differing configurations or TensorFlow versions, and same-process records.

## Results and Limitations

This walkthrough records commands and output locations; it does not claim that a new parity run has completed. The default converted state is deterministic and untrained. Full-run calibration and held-out claims require the frozen selection limits and reports from the acceptance runner. The encoder-only artifact supports independent `from_pretrained` loading for downstream embedding use.
