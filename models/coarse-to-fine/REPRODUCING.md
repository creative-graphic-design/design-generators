# Reproducing Coarse-to-Fine Agreement

This guide reproduces RICO25 and PubLayNet Coarse-to-Fine agreement checks; reference tensors go to `.cache/coarse-to-fine/reference/rico25` and `.cache/coarse-to-fine/reference/publaynet`.

Workflow order: Get Assets → Check Data → Generate References → Convert Checkpoints → Smoke-Test Loading → Run Parity Checks.

## Prerequisites

Run commands from the repository root. Prepare the package environment once with `uv sync --package coarse-to-fine --extra vendor` and initialize the original implementation with `git submodule update --init vendor/ms-layout-generation` before the first vendor run.

Set `GPU_ID` to one CUDA device index or UUID. The reference and parity scripts apply it as `CUDA_VISIBLE_DEVICES`. Keep downloaded weights, references, and converted checkpoints under `.cache/coarse-to-fine/`; these local artifacts are not committed.

| Step                | Availability and required inputs                  | Runtime and extras     | Resources and evidence               | Outputs                                    |
| ------------------- | ------------------------------------------------- | ---------------------- | ------------------------------------ | ------------------------------------------ |
| Get Assets          | Runnable                                          | `uv`                   | CPU and network; no GPU              | Original RICO25 and PubLayNet checkpoints  |
| Check Data          | Not applicable: no independent data check exists. | None                   | None                                 | None                                       |
| Generate References | Runnable                                          | `uv; vendor`           | One CUDA device; memory not measured | RICO25 and PubLayNet reference tensors     |
| Convert Checkpoints | Runnable                                          | `uv`                   | Host CPU; memory not measured        | Converted RICO25 and PubLayNet checkpoints |
| Smoke-Test Loading  | Runnable                                          | `uv`                   | Host CPU; memory not measured        | Local loading and inference shapes         |
| Run Parity Checks   | Runnable                                          | `uv; vendor installed` | One CUDA device; memory not measured | Vendor parity test report                  |

## Get Assets

```bash
bash models/coarse-to-fine/reproduce/get-assets.sh
```

The downloader stores both public checkpoints under `.cache/coarse-to-fine/original/`, including the RICO checkpoint at `.cache/coarse-to-fine/original/ckpts/rico/checkpoint.pth.tar` and the PubLayNet checkpoint at `.cache/coarse-to-fine/original/ckpts/publaynet/checkpoint.pth.tar`.

## Check Data

Not applicable: the existing workflow has no independent data check.

## Generate References

Generate original-implementation reference tensors for both datasets with seed `0` and batch size `2`. The script writes them to `.cache/coarse-to-fine/reference/rico25` and `.cache/coarse-to-fine/reference/publaynet`.

```bash
bash models/coarse-to-fine/reproduce/generate-references.sh "$GPU_ID"
```

## Convert Checkpoints

Convert both public checkpoints into [`🤗transformers`](https://huggingface.co/docs/transformers/index)-style artifacts under `.cache/coarse-to-fine/converted/rico25` and `.cache/coarse-to-fine/converted/publaynet`.

```bash
bash models/coarse-to-fine/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

Load both converted checkpoints through `from_pretrained` and generate one layout from each.

```bash
bash models/coarse-to-fine/reproduce/smoke-test-loading.sh
```

The expected output shapes are:

```text
rico25 torch.Size([1, 20, 4]) torch.Size([1, 20])
publaynet torch.Size([1, 20, 4]) torch.Size([1, 20])
```

## Run Parity Checks

Run the vendor parity tests against the cached references for both datasets; both original checkpoints and generated references must be available.

```bash
bash models/coarse-to-fine/reproduce/run-parity-checks.sh "$GPU_ID"
```

## Results and Limitations

The workflow does not cover training or evaluation beyond the RICO25 and PubLayNet agreement checks. When both datasets' assets and references are available, the expected parity output is:

```text
4 passed
```
