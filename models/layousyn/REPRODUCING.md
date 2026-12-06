# Reproducing LayouSyn Parity

This guide reproduces agreement between the original Lay-Your-Scene implementation and converted LayouSyn weights. It uses one GRIT checkpoint and a fixed caption and concept pair.

Workflow order: get assets, check data, generate references, convert checkpoints, smoke-test loading, then run parity checks.

## Prerequisites

Run commands from the repository root. Each section script runs its package commands with `uv run --package layousyn`. Set `CUDA_VISIBLE_DEVICES` to one selected device before the GPU steps. Generate References, Smoke-Test Loading, and Run Parity Checks require one visible CUDA device. Get Assets requires network access. No separate data audit is part of this workflow.

| Step                | Availability and required inputs                                              | Runtime and extras                                                                  | Resources and evidence                                                         | Outputs                                                                       |
| ------------------- | ----------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ | ----------------------------------------------------------------------------- |
| Get Assets          | Runnable                                                                      | `uv`; `layousyn`; network access for the source submodule and Hugging Face snapshot | Host with network access; no GPU required                                      | Lay-Your-Scene submodule and snapshot path in `.cache/layousyn/snapshot_path` |
| Check Data          | Not applicable: no independent data preparation or validation command exists. | None                                                                                | No dataset audit or GPU resource                                               | None                                                                          |
| Generate References | Runnable                                                                      | `uv`; `layousyn` with the `vendor` extra; one available CUDA device                 | GPU; one visible CUDA device; loads real T5 and SentenceTransformer embeddings | `.cache/layousyn/reference/inputs.json`, `inputs.pt`, and `reference.pt`      |
| Convert Checkpoints | Runnable                                                                      | `uv`; `layousyn`; snapshot from Get Assets                                          | CPU; no GPU required                                                           | `.cache/layousyn/converted`                                                   |
| Smoke-Test Loading  | Runnable                                                                      | `uv`; `layousyn`; converted checkpoint and reference inputs                         | GPU; one visible CUDA device; uses recorded reference embeddings               | Printed layout shape and label mapping                                        |
| Run Parity Checks   | Runnable                                                                      | `uv`; `layousyn`; generated references and converted checkpoint                     | GPU; one visible CUDA device; runs the `vendor_parity` tests                   | Four checks for schedules, logits, a scheduler step, and the full sample      |

## Get Assets

The script initializes `vendor/lay-your-scene`, downloads the original snapshot, and records its returned path for later steps.

```bash
bash models/layousyn/reproduce/get-assets.sh
```

## Check Data

Not applicable: this workflow uses one fixed caption and concept pair and has no independent data preparation or validation step.

## Generate References

Generate original-code references with seed `0`, caption `a person sitting on a bench`, concepts `person` and `bench`, CFG scale `2.0`, aspect ratio `1.0`, and `40` DDIM sampling steps. The script loads real T5 and SentenceTransformer embeddings and writes `.cache/layousyn/reference/`.

```bash
bash models/layousyn/reproduce/generate-references.sh
```

## Convert Checkpoints

Convert the `grit/model.pt` checkpoint and `grit/config.json` from the downloaded snapshot into `.cache/layousyn/converted`.

```bash
bash models/layousyn/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

Load the converted pipeline with `from_pretrained` and run one inference step with embeddings from the generated reference inputs.

```bash
bash models/layousyn/reproduce/smoke-test-loading.sh
```

The recorded smoke output is:

```text
torch.Size([1, 60, 4]) {0: 'person', 1: 'bench'}
```

## Run Parity Checks

Run the marked `pytest -m vendor_parity` checks against the generated references and converted checkpoint. The recorded GPU run passed all four checks.

```bash
bash models/layousyn/reproduce/run-parity-checks.sh
```

## Results and Limitations

The recorded run checked alpha-scale and respacing, denoiser logits, the first scheduler step, and the full-sample public layout output. The reference uses the original Lay-Your-Scene implementation and its real text and concept encoders. This guide does not claim a separate dataset audit or a new reproduction run.
