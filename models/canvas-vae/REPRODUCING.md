# Reproducing CanvasVAE Agreement Checks

This guide reproduces RICO agreement checks against the original CanvasVAE TensorFlow code and the Crello v1 data and CPU training-step checks. CanvasVAE has no released weights, so the Crello checks do not claim full training or trained-model quality. Run commands from the repository root after `git submodule update --init vendor/canvas-vae`; generated data, references, reports, and checkpoints stay under `.cache/canvas-vae/`.

Workflow order: get RICO assets, check RICO or Crello data, generate RICO references, convert and smoke-test the initial RICO checkpoint, then run RICO or Crello agreement checks.

## Prerequisites

Initialize the pinned original source before running its commands. Use separate environments for the `vendor` and `convert` extras because they install different TensorFlow runtimes.

For the RICO path, install `training` and `vendor` with `uv sync --package canvas-vae --extra training --extra vendor`. For the Crello CPU checks, use a separate environment with `uv sync --package canvas-vae --extra training --extra convert`.

| Step                | Availability and required inputs | Runtime and extras                                                                                                                                     | Resources and evidence                                                               | Outputs                                                                                         |
| ------------------- | -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------- |
| Get Assets          | Runnable                         | `uv` package `canvas-vae`; no additional inputs                                                                                                        | Network access; downloads RICO source data                                           | `.cache/canvas-vae/data/semantic_annotations.zip`                                               |
| Check Data          | Runnable                         | RICO uses `canvas-vae` with no arguments; Crello needs `--workflow crello-data`, `ENCODER_STATE_PATH`, `ENCODER_STATE_SHA256`, and the `convert` extra | CPU; Crello Beam Direct Runner needs enough RAM for the archive and prepared records | RICO splits or private Crello source, prepared runs, references, fixture, and S4 stdout summary |
| Generate References | Runnable                         | Initialized `vendor/canvas-vae`; `vendor` extra; no additional inputs                                                                                  | CPU-only parity runtime; `NVIDIA_TF32_OVERRIDE=0`                                    | RICO Beam data, trace, repeated trace, and stream references                                    |
| Convert Checkpoints | Runnable                         | `convert` extra for TensorFlow checkpoints; Lightning checkpoints need no TensorFlow extra; no additional inputs                                       | CPU; uses the RICO trace and vocabulary                                              | `.cache/canvas-vae/converted/initial`                                                           |
| Smoke-Test Loading  | Runnable                         | `canvas-vae` package; no additional inputs                                                                                                             | Loads the local converted RICO checkpoint                                            | Successful local `from_pretrained` load                                                         |
| Run Parity Checks   | Runnable                         | RICO uses `training` and `vendor` with no arguments; Crello also needs a pre-existing original-reference input and the fixture values below            | CPU-only; `PARITY_REQUIRE=1` makes missing references fail                           | RICO parity reports or Crello S0–S3 reports and test results                                    |

For Crello, run `bash models/canvas-vae/reproduce/run-parity-checks.sh --workflow crello-model "$CRELLO_FIXTURE_HUB_LOCATION" "$CRELLO_FIXTURE_ARRAY_SHA256" "$CRELLO_FIXTURE_MANIFEST_SHA256"`. These values are the fixture tree URL, the array SHA-256, and the manifest SHA-256, in that order.

Crello model parity requires the pre-existing external original-reference input `.cache/canvas-vae/crello/original-run-1/document`, including `count.json` and `vocabulary.json`. `Check Data` creates separate vendor runs under `.cache/canvas-vae/crello/reference/run-1/` and `run-2/`. It does not create `original-run-1`.

The `vendor` extra installs CUDA-enabled TensorFlow 2.15.1 and Apache Beam for the original-code workflow. The separate `convert` extra installs `tensorflow-cpu==2.15.1`, pinned Apache Beam, PyYAML, and shared parity helpers. It installs no NVIDIA CUDA wheels, so PyTorch keeps the NCCL library matching its own CUDA wheel when the Crello CPU job imports both frameworks. Original GPU training and evaluation set `NVIDIA_TF32_OVERRIDE=0` and `TF_ENABLE_ONEDNN_OPTS=0`; the documented parity commands run with CUDA hidden.

## Get Assets

Download the RICO semantic-annotation archive. Its expected MD5 is `5dd3372e2d99b342958136e394d4de79`.

```bash
bash models/canvas-vae/reproduce/get-assets.sh
```

## Check Data

The default workflow prepares RICO package splits under `.cache/canvas-vae/data/rico/`. Crello needs the frozen untrained encoder-state path and its SHA-256. Run it with `bash models/canvas-vae/reproduce/check-data.sh --workflow crello-data "$ENCODER_STATE_PATH" "$ENCODER_STATE_SHA256"`. The wrapper downloads the original v1 archive and prepares two package runs, two vendor reference runs, the embedding fixture, and the S4 loader comparison. The archive is `.cache/canvas-vae/crello/crello-dataset-v1.zip`; extracted files are under `.cache/canvas-vae/crello/source/`. Package runs are `.cache/canvas-vae/crello/package-run-1/` and `.cache/canvas-vae/crello/package-run-2/`. Vendor runs are `.cache/canvas-vae/crello/reference/run-1/` and `.cache/canvas-vae/crello/reference/run-2/`; the private fixture is `.cache/canvas-vae/crello/fixture/`. S4 prints its comparison summary to standard output. It compares serialized fields and filtered image IDs across Beam runs; repeated-image embedding differences are reported without failing that comparison. Keep the source archive, derived images and embeddings, package runs, references, and fixture private. The dimension audit reports each non-256×256 image and stops before declaring the contract verified.

```bash
bash models/canvas-vae/reproduce/check-data.sh
```

The [original Crello v1 archive](https://storage.googleapis.com/ailab-public/canvas-vae/crello-dataset-v1.zip) comes from the [pinned CanvasVAE source](https://github.com/CyberAgentAILab/canvas-vae/commit/bc1e2072ba3a253f1b099e8b0c604f6051e787da). Its SHA-256 is recorded in the [Crello launch manifest template](https://github.com/creative-graphic-design/design-generators/blob/main/models/canvas-vae/configs/training/s5_crello_launch_manifest.template.json). `count.json` lists 18,768 train, 2,315 validation, and 2,278 test documents.

The original [Crello document specification](https://github.com/CyberAgentAILab/canvas-vae/blob/bc1e2072ba3a253f1b099e8b0c604f6051e787da/src/canvas-vae/canvasvae/data/crello-document-spec.yml#L1-L99) defines context fields `id`, `group`, `format`, `category`, `canvas_width`, `canvas_height`, and `length`. The `id` field is identity metadata, not a model input. Sequence fields are `type`, `left`, `top`, `width`, `height`, `color`, `opacity`, and `image_embedding`; color has three RGB int64 channels and the embedding has 256 float32 values. The source parser gives scalar columns shape `[1]` by default, so scalar context fields use `[batch, 1]` and scalar sequence fields use `[batch, length, 1]`. Color and image embeddings use `[batch, length, 3]` and `[batch, length, 256]`. Geometry uses 64 bins over [0, 1], opacity uses 8 bins over [0, 1], and each color channel uses 16 bins over [0, 255]. String and integer vocabularies retain the source `vocabulary.json` ordering and lookup settings.

`document_id` is `crello-v1/{split}/{source id}`, where the source id is the original context `id`; split names are `train`, `val`, and `test`. `image_id` is `crello-v1/{split}/{sha256(image_bytes)}` over exact PNG bytes. Equal IDs therefore have byte-identical encoder inputs. This matches the original image transform's byte-based `Distinct` identity within each split ([image transform](https://github.com/CyberAgentAILab/canvas-vae/blob/bc1e2072ba3a253f1b099e8b0c604f6051e787da/src/preprocess/preprocess/transforms/generate_crello_image.py#L22-L60)).

The PixelVAE training population is exactly the image transform's `imageElement`, `maskElement`, and `svgElement` subset. The document transform preserves each source document ID and replaces every element's ordered `image_bytes` sequence with one embedding, without filtering element types ([document transform](https://github.com/CyberAgentAILab/canvas-vae/blob/bc1e2072ba3a253f1b099e8b0c604f6051e787da/src/preprocess/preprocess/transforms/generate_crello_document.py#L24-L49)). Therefore the encoder input and posterior-mean fixture population is every distinct PNG referenced by any element type in the document stage. This is a superset of the PixelVAE training population.

Document order is split order `train`, `val`, `test`, then UTF-8 bytewise `document_id`; element order stays as stored in the SequenceExample. Traverse documents in that order, deduplicate by `image_id` before encoding, and write one fixture row at the first occurrence of each ID. Encode unique images in canonical order with a fixed batch size of 32. Repeat the last real image to pad the final batch and discard padded outputs. The original transform batches each document's elements separately. Batch size varies by document, so TensorFlow CPU kernels can produce slightly different values for identical PNG bytes at different batch shapes. Those legacy duplicate differences are report-only; the fixture stores one canonical fixed-batch output per ID.

For a batch padded to its longest document, `element_mask[b, t]` is true exactly when `t < length[b]`. Sequence-field masks for `type`, geometry, and `opacity` equal `element_mask`. `color_mask` additionally requires type `textElement` or `coloredBackground`; `image_embedding_mask` additionally requires type `svgElement`, `imageElement`, or `maskElement`, as declared by the source specification. Padding has false masks. Non-applicable values remain in the parsed source record; masks identify where each field contributes a loss.

The canonical private fixture is a contiguous little-endian float32 `.npy` array with shape `[N, 256]`, one posterior-mean row per unique split-scoped `image_id`. Its neighboring `manifest.json` records the format version, source archive SHA-256, frozen TensorFlow encoder-state SHA-256, ordered `image_id` and row pairs, per-row embedding SHA-256 values, and `.npy` file SHA-256. `manifest.sha256` hashes the manifest itself. Values come from the deterministic untrained TensorFlow encoder state used for the Crello fixture; the fixture stores no source images. The original document transform decodes PNGs as RGBA before encoding ([document transform](https://github.com/CyberAgentAILab/canvas-vae/blob/bc1e2072ba3a253f1b099e8b0c604f6051e787da/src/preprocess/preprocess/transforms/generate_crello_document.py#L40-L49)). The v1 guide describes each element preview as 256×256 pixels; decode without resizing, cropping, or compositing and reject any decoded shape other than 256×256×4 ([dataset schema](https://github.com/CyberAgentAILab/canvas-vae/blob/bc1e2072ba3a253f1b099e8b0c604f6051e787da/docs/crello-dataset.md#L74-L90)). The fixture builder validates each cached PNG's SHA-256 against its `image_id`. It encodes each unique PNG once in the fixed batch and pairs output row `i` with manifest entry `i`. The document processor looks up the split-scoped ID and restores original element order.

## Generate References

The default workflow creates original RICO references. It runs the original Beam preprocessing, exports a trace, repeats the trace under `.cache/canvas-vae/reference/trace-repeat/`, and dumps the original data stream. Crello vendor references are generated within the `crello-data` workflow in Check Data.

```bash
bash models/canvas-vae/reproduce/generate-references.sh
```

RICO `beam` writes to `.cache/canvas-vae/original/data/rico/`. The trace exports static configuration, initial weights, the first 50 training batches with posterior noise, a fixed-batch forward and one-step trace, and a 50-step trajectory under `.cache/canvas-vae/reference/trace/`. The repeated trace measures run-to-run variation. `stream` dumps every original record and the first 90 training, 6 validation, and 6 test batches to `.cache/canvas-vae/reference/stream/`.

The Crello v1 transform calls `tf.debugging.assert_all_finite(embeddings)` without a message. TensorFlow 2.15.1 requires `message` for `verify_tensor_all_finite_v2(x, message, name=None)`, so the unmodified call raises `TypeError` before checking values ([TensorFlow implementation](https://github.com/tensorflow/tensorflow/blob/v2.15.1/tensorflow/python/ops/numerics.py#L46-L72)). `run_crello_reference.py` installs `traingen_parity.tensorflow_compat.install_assert_all_finite_compat`, which supplies a default message and retains the finite-value assertion. Non-finite embeddings still raise `tf.errors.InvalidArgumentError`; the vendor commit remains unchanged.

## Convert Checkpoints

The documented command converts `.cache/canvas-vae/reference/trace/initial/initial.ckpt` using `.cache/canvas-vae/original/data/rico/vocabulary.json`. The wrapper writes the converted artifact under `.cache/canvas-vae/converted/initial/`.

```bash
bash models/canvas-vae/reproduce/convert-checkpoints.sh
```

An original TensorFlow checkpoint prefix such as `initial.ckpt` or `final.ckpt` needs the `convert` extra. A Lightning checkpoint file uses PyTorch loading and needs no TensorFlow extra. For Crello, select validation-best `best.ckpt`; RICO uses `last.ckpt` only after the executor validates the configured final epoch and global step. Training configs select Crello `best.ckpt` by `val/total_score` in max mode with top-1 saving. A separate unmonitored callback retains a rolling epoch/step checkpoint and updates `last.ckpt`. The Crello executor copies validation-best `best.ckpt`.

## Smoke-Test Loading

Load the documented converted RICO checkpoint through the package's local `from_pretrained` path.

```bash
bash models/canvas-vae/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

The default workflow runs the RICO vendor-parity tests. `PARITY_REQUIRE=1` turns missing reference files into failures, and measured differences are written under `.cache/canvas-vae/reference/reports/`.

```bash
bash models/canvas-vae/reproduce/run-parity-checks.sh
```

An optional restricted token file can be supplied to the comparison runner with `--fixture-token-file`, or through `CANVAS_VAE_FIXTURE_TOKEN_FILE`; the runner reads and deletes the file after the Hub download. The runner reads and verifies `manifest.json`, `manifest.sha256`, and `posterior_means.npy`, checks manifest image IDs against package split order, and derives calibration limits with the recorded formula. It writes reports before assertions and evaluates canonical held-out batches only after freezing calibration limits. Its S0 command reads `count.json` and `vocabulary.json` from `.cache/canvas-vae/crello/original-run-1/document`, separate from package data at `.cache/canvas-vae/crello/package-run-1`. The workflow runs S0, S0–S3 CPU comparisons, and the marked `vendor_parity` test for `crello_s0_s3`; it does not run S4 or S5. The Check Data workflow runs S4 against train, validation, and test loader batches, then repeats each split deterministically.

## Results and Limitations

Crello CPU S0–S3 checks configuration, outputs, losses, gradients, optimizer state, and batch-normalization statistics against the pinned TensorFlow reference. All frozen limits pass. RICO and Crello updates are checked against each system's float64 Keras-Adam reference; package-versus-original parameter differences are report-only. S4 production replay matched exactly. Train: 18,768 documents, 74 batches, and 18,944 samples; validation: 2,315 documents, 10 batches, and 2,560 samples; test: 2,278 documents, 9 batches, and 2,278 samples. These checks do not run full training or evaluate a trained checkpoint, so no Crello S5 or trained-model quality result is claimed.

The vendor Crello model calls its vector metric layer on every VAE call, concatenating per-field sparse accuracy and sequence metrics. TensorFlow 2.3 squeezes the target only when target and prediction ranks match. Keras 2.15 also squeezes a trailing singleton from its result. Context targets `[batch, 1]` with logits `[batch, 1, classes]` yield rank 1; sequence metrics stay rank 2 ([TensorFlow 2.3 implementation](https://github.com/tensorflow/tensorflow/blob/v2.3.0/tensorflow/python/keras/metrics.py#L3271-L3309), [Keras 2.15 implementation](https://github.com/keras-team/tf-keras/blob/v2.15.0/tf_keras/metrics/accuracy_metrics.py#L433-L465), [vendor metric concatenation](https://github.com/CyberAgentAILab/canvas-vae/blob/bc1e2072ba3a253f1b099e8b0c604f6051e787da/src/canvas-vae/canvasvae/models/metrics.py#L142-L195)). The comparison harness installs a shared parity compatibility helper before building the reference VAE to restore the TensorFlow 2.3 output rank. Package model code does not use this parity-only shim. S0 records each vendor metric's target, prediction, and output shapes immediately before concatenation.

| File              | SHA-256                                                            |
| ----------------- | ------------------------------------------------------------------ |
| Crello v1 archive | `f6cab2d0c4d888f5082e3b19cfa841c6f483cecdfcbc02a30bc87bd3393cf91e` |
| 13-report archive | `4f1cf7c52ac43322e0f3cf249aa2ec32708ceb13044a550adf11a37f1c3eca63` |

To verify an available copy, run `sha256sum <file>` and compare it with the corresponding row. The [training reproduction protocol](https://github.com/creative-graphic-design/design-generators/blob/main/docs/training-reproduction.md) defines stages S0–S4; [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/canvas-vae/TRAINING.md) records their results.
