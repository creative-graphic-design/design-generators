# Reproducing BASNet Conversion

This guide reproduces BASNet checkpoint conversion and saliency agreement checks.

Run each applicable step from the repository root. The scripts also locate the repository root when called from another directory.

## Prerequisites

| Step                | Availability and required inputs                                               | Runtime and extras                | Resources and evidence                                                                                                                                           | Outputs                                                                  |
| ------------------- | ------------------------------------------------------------------------------ | --------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| Get Assets          | Runnable                                                                       | SmartText with `--extra download` | Ordinary host CPU, network access, and disk for the downloaded assets. The script verifies the staged GDI checkpoint checksum.                                   | `.cache/smarttext/original/` and `.cache/basnet/original/gdi-basnet.pth` |
| Check Data          | Not applicable: BASNet has no independent data preparation or validation step. | None                              | None                                                                                                                                                             | None                                                                     |
| Generate References | Runnable                                                                       | BASNet with `--extra vendor`      | Requires the GDI checkpoint and SmartText vendor data. Use one available CUDA GPU; Colab or a local CUDA host can provide it.                                    | `.cache/basnet/references/saliency.pt` and `meta.json`                   |
| Convert Checkpoints | Runnable                                                                       | BASNet                            | Requires the staged GDI checkpoint. Use an ordinary host CPU for conversion.                                                                                     | `.cache/basnet/converted/basnet-gdi/`                                    |
| Smoke-Test Loading  | Runnable                                                                       | BASNet                            | Requires converted BASNet files. Use an ordinary host CPU for the local model-loading check.                                                                     | Successful local `from_pretrained` load; no new files.                   |
| Run Parity Checks   | Runnable                                                                       | BASNet and SmartText              | Requires BASNet and SmartText references and converted checkpoints. Use the device in BASNet metadata; Colab or a local CUDA host is needed for CUDA references. | Pytest results; no new reference files.                                  |

Before Generate References, export `GPU_ID='<gpu-id>'` after replacing the placeholder with one available CUDA device index. The package tests can be run before reproduction as an optional check:

```bash
uv run --package basnet pytest models/basnet/tests -m "not vendor_parity"
```

## Get Assets

The SmartText downloader retrieves its SMT and GDI assets. This step copies the GDI checkpoint into BASNet's cache.

```bash
bash models/basnet/reproduce/get-assets.sh
```

Verify the downloaded GDI BASNet checkpoint with the SHA-256 value below.

| File                                    | SHA-256                                                            |
| --------------------------------------- | ------------------------------------------------------------------ |
| `.cache/basnet/original/gdi-basnet.pth` | `765035edb07d31207e12be8a692c04dbbff98703ebd33ee5dcc7b75219fe0140` |

The script verifies the staged checkpoint against this value before it exits.

## Check Data

Not applicable: BASNet uses SmartText's staged image data and has no separate data-check operation.

## Generate References

Generate saliency tensors with the original BASNet implementation for three SmartText test images.

```bash
bash models/basnet/reproduce/generate-references.sh
```

The script writes `saliency.pt` and `meta.json` under `.cache/basnet/references/`.

## Convert Checkpoints

Convert the staged GDI checkpoint into a local `Transformers` model directory.

```bash
bash models/basnet/reproduce/convert-checkpoints.sh
```

The conversion writes:

```text
.cache/basnet/converted/basnet-gdi/config.json
.cache/basnet/converted/basnet-gdi/model.safetensors
.cache/basnet/converted/basnet-gdi/conversion_report.json
```

## Smoke-Test Loading

Load the converted model from its local directory.

```bash
bash models/basnet/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

The BASNet check compares converted saliency with original-reference tensors on the same device. The SmartText check also requires that package's reference artifacts and converted checkpoint.

```bash
bash models/basnet/reproduce/run-parity-checks.sh
```

The parity suites require exact tensor agreement with zero relative and absolute tolerance. Cross-device CPU and CUDA execution can introduce float32 drift around `6.8e-4` for the same checkpoint and inputs.

## Results and Limitations

These recorded BASNet results are from an earlier verified run; they do not describe a run performed by this guide.

```text
BASNet pytest path: cases=3, numel=196608, max_abs_diff=0.0, mean_abs_diff=0.0, mismatched_atol0=0, pearson_corr=1.0, rtol=0, atol=0.
BASNet CUDA same-device check: cases=3, numel=196608, max_abs_diff=0.0, mean_abs_diff=0.0, mismatched_atol0=0, pearson_corr=1.0, rtol=0, atol=0.
```

The SmartText consumer parity check covers its converted pipeline against separately generated SmartText references. It does not run a SmartText asset or reference-generation workflow.
