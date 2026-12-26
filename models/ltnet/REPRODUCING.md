# Reproducing LT-Net Parity

This guide compares converted LT-Net checkpoints with the original implementation on one COCO sample and one VG-MSDN sample. It checks local checkpoint loading and selected outputs; it does not reproduce training.

Workflow order: get assets, check data, generate references, convert checkpoints, smoke-test loading, then run parity checks.

## Prerequisites

Run the commands from the repository root with Git, `uv`, `curl`, and `unzip` available. The Get Assets wrapper initializes the original Layout Transformer source, downloads both checkpoints with `uv run --package ltnet --extra download`, and prepares the COCO and VG-MSDN files used below. It downloads the VG-MSDN archive with `uv run --with gdown`.

Set `GPU_ID` to one CUDA device index before running Generate References or Run Parity Checks. Those wrappers pass it to the command as `CUDA_VISIBLE_DEVICES`. Get Assets needs network access and local disk space for the source, checkpoint, and dataset files.

| Step                | Availability and required inputs                                                                        | Runtime and extras                                                                                                           | Resources and evidence                                                         | Outputs                                                                                                                                                                                                           |
| ------------------- | ------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Get Assets          | Runnable                                                                                                | `git`, `uv run --package ltnet --extra download`, `curl`, and `unzip`; VG-MSDN archive download uses `uv run --with gdown`   | Host CPU, network access, and disk space; initializes source and prepares data | `vendor/layout-transformer/`, both checkpoint directories under `.cache/ltnet/vendor/`, and prepared files under `.cache/ltnet/data/coco/` and `.cache/ltnet/data/vg_msdn/`                                       |
| Check Data          | Not applicable: Get Assets downloads and unpacks the datasets; there is no separate data-check wrapper. | No separate command or extra.                                                                                                | Data downloads and extraction happen in Get Assets.                            | No separate outputs.                                                                                                                                                                                              |
| Generate References | Runnable                                                                                                | Inputs: source, checkpoints, and prepared data; `uv run --package ltnet --extra vendor` and the Python extras in the wrapper | One selected CUDA device; the original model processes the configured sample   | Reference tensors and metadata under `.cache/ltnet/reference/coco/` and `.cache/ltnet/reference/vg_msdn/`; object-vocabulary files under `.cache/ltnet/data/coco/` and `.cache/ltnet/data/vg_msdn/visual_genome/` |
| Convert Checkpoints | Runnable                                                                                                | Inputs: both downloaded checkpoints, source configs, and vocabulary files from Generate References; `uv run --package ltnet` | Host CPU and memory for loading each checkpoint                                | `.cache/ltnet/converted/coco/` and `.cache/ltnet/converted/vg_msdn/`                                                                                                                                              |
| Smoke-Test Loading  | Runnable                                                                                                | Inputs: both converted checkpoints; `uv run --package ltnet`                                                                 | Loads each local checkpoint and runs one sample using a saved object label     | Printed checkpoint names and bounding-box and label shapes                                                                                                                                                        |
| Run Parity Checks   | Runnable                                                                                                | Inputs: reference tensors and converted checkpoints; `uv run --package ltnet pytest`                                         | One selected CUDA device                                                       | Pytest results for COCO and VG-MSDN                                                                                                                                                                               |

## Get Assets

This initializes `vendor/layout-transformer`, downloads the COCO and VG-MSDN checkpoints, and downloads and unpacks the COCO annotations, COCO-Stuff metadata, and VG-MSDN archive. The wrapper records these commands in [get-assets.sh](https://github.com/creative-graphic-design/design-generators/blob/main/models/ltnet/reproduce/get-assets.sh).

```bash
bash models/ltnet/reproduce/get-assets.sh
```

The checkpoint files are `.cache/ltnet/vendor/coco_F_seq2seq_v9_ablation_4/checkpoint_50_0.44139538748348955.pth` and `.cache/ltnet/vendor/vg_msdn_F_seq2seq_v24/checkpoint_50_0.16316922369277578.pth`.

## Check Data

Not applicable: Get Assets downloads and unpacks the dataset files used by reference generation.

## Generate References

Set `GPU_ID` to one CUDA device index. The wrapper uses sample index `0` and seed `0` for each dataset, as shown in [generate-references.sh](https://github.com/creative-graphic-design/design-generators/blob/main/models/ltnet/reproduce/generate-references.sh). The exporter writes reference tensors and metadata to each dataset directory and creates `object_pred_id2name.json` and `object_pred_idx_to_name.pkl` from the loaded dataset vocabulary for conversion.

Keep reference tensors and metadata under `.cache/ltnet/reference/`; do not commit them.

```bash
bash models/ltnet/reproduce/generate-references.sh "$GPU_ID"
```

## Convert Checkpoints

This converts both downloaded checkpoints using their source configurations and vocabulary files created during reference generation.

```bash
bash models/ltnet/reproduce/convert-checkpoints.sh
```

The converted checkpoints are written to `.cache/ltnet/converted/coco/` and `.cache/ltnet/converted/vg_msdn/`.

## Smoke-Test Loading

This loads each converted checkpoint with `from_pretrained`, selects an object label from its saved label map, and runs one deterministic sample. The script prints each checkpoint name and its bounding-box and label shapes; it also checks that the label and mask shapes match. See [smoke-test-loading.sh](https://github.com/creative-graphic-design/design-generators/blob/main/models/ltnet/reproduce/smoke-test-loading.sh) and [smoke_from_pretrained.py](https://github.com/creative-graphic-design/design-generators/blob/main/models/ltnet/scripts/smoke_from_pretrained.py).

```bash
bash models/ltnet/reproduce/smoke-test-loading.sh
```

## Run Parity Checks

Set `GPU_ID` to one CUDA device index. The tests compare vocabulary logits, object-id logits, token-type logits, and coarse and refined boxes against saved reference tensors with zero tolerance, as implemented in [test_vendor_parity.py](https://github.com/creative-graphic-design/design-generators/blob/main/models/ltnet/tests/vendor_parity/test_vendor_parity.py).

```bash
bash models/ltnet/reproduce/run-parity-checks.sh "$GPU_ID"
```

The test module defines one case for COCO and one for VG-MSDN. With references and converted checkpoints prepared on a CUDA-enabled host, expect 2 passed.

## Results and Limitations

The reference wrappers select sample index `0` and seed `0` for each dataset. The parity checks cover the five saved model outputs listed above; they do not measure training or dataset-wide quality. See the [reference exporter](https://github.com/creative-graphic-design/design-generators/blob/main/models/ltnet/scripts/export_reference.py) for the recorded sample and seed metadata.
