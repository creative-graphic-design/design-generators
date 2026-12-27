# Reproducing LayouSyn Agreement

This guide downloads the authors' GRIT checkpoint, converts it, and checks that the converted model gives the same boxes as the original Lay-Your-Scene code. If you only want to run the model, stop after Smoke-Test Loading.

The comparison uses one fixed input: the caption "a person sitting on a bench" with the objects `person` and `bench`.

## Prerequisites

Run all commands from the repository root on a machine with Git, `uv`, and one CUDA GPU. Choose the GPU with `export CUDA_VISIBLE_DEVICES=<index>`. The three steps that need a GPU stop if it is unset or lists more than one device.

| Step                | Availability and required inputs           | Runtime and extras                             | Resources and evidence | Outputs                                            |
| ------------------- | ------------------------------------------ | ---------------------------------------------- | ---------------------- | -------------------------------------------------- |
| Get Assets          | Runnable                                   | `uv run --package layousyn`                    | Network                | `vendor/lay-your-scene` and the downloaded weights |
| Check Data          | Not applicable: the check needs no dataset | None                                           | None                   | None                                               |
| Generate References | Runnable                                   | `uv run --package layousyn` and `vendor` extra | One GPU, network       | `.cache/layousyn/reference`                        |
| Convert Checkpoints | Runnable                                   | `uv run --package layousyn`                    | CPU                    | `.cache/layousyn/converted`                        |
| Smoke-Test Loading  | Runnable                                   | `uv run --package layousyn`                    | One GPU                | Printed box shape and labels                       |
| Run Parity Checks   | Runnable                                   | `uv run --package layousyn`                    | One GPU                | Pytest result                                      |

## Get Assets

Download the original code and the authors' three checkpoints. The weights go to the Hugging Face cache, and the script saves their location in `.cache/layousyn/snapshot_path` for the later steps.

```bash
bash models/layousyn/reproduce/get-assets.sh
```

## Check Data

Not applicable: the input is one fixed caption with two objects.

## Generate References

Run the original code on the fixed input and save its inputs and outputs. The script loads the original T5 and SentenceTransformer text encoders. It uses seed 0, 40 denoising steps, guidance scale 2.0, and aspect ratio 1.0.

```bash
bash models/layousyn/reproduce/generate-references.sh
```

## Convert Checkpoints

Convert the GRIT checkpoint into a pipeline that `from_pretrained` can load.

```bash
bash models/layousyn/reproduce/convert-checkpoints.sh
```

The other two checkpoints are in the same download, in the folders `coco_grounded` and `grit_ft_coco_grounded`. This script does not convert them.

## Smoke-Test Loading

Load the converted pipeline with `from_pretrained` and run one denoising step. It reuses the text embeddings saved by Generate References.

```bash
bash models/layousyn/reproduce/smoke-test-loading.sh
```

```text
torch.Size([1, 60, 4]) {0: 'person', 1: 'bench'}
```

## Run Parity Checks

Compare the converted model with the saved outputs of the original code. Four `pytest -m vendor_parity` tests cover the noise schedule, the denoiser output, the first sampling step, and the final boxes. All of them require identical values.

```bash
bash models/layousyn/reproduce/run-parity-checks.sh
```

The tests are skipped, not failed, if the reference files, the converted model, or the GPU are missing. Check that pytest reports `4 passed`.

## Results and Limitations

All four tests pass with no difference. The [README](https://github.com/creative-graphic-design/design-generators/blob/main/models/layousyn/README.md#parity-results) lists them.

Exact agreement depends on GPU settings. The tests turn on TF32, a faster and less precise matrix multiplication mode, because the original code does. If you compare the two programs yourself, use the same setting in both and draw the random start on the GPU.

Only one caption and the GRIT checkpoint are covered. The text encoders are not compared, because both programs receive the same saved embeddings.
