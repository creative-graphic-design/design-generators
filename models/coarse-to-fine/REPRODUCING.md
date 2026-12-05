# Reproducing Coarse-to-Fine Parity

This guide reproduces the original-implementation agreement checks for the Coarse-to-Fine package.

Workflow order: download assets, generate references, convert checkpoints, run parity checks, then smoke-test local loading.

Prerequisites:

- Run commands from the repository root.
- Use `uv sync --package coarse-to-fine --extra vendor` once before the first vendor run.
- Initialize the vendor implementation with `git submodule update --init vendor/ms-layout-generation`.
- Keep downloaded weights and generated references under `.cache/coarse-to-fine/`; these files are local artifacts and are not committed.
- Set `GPU_ID` to one CUDA device index or UUID for the vendor reference and parity runs.

1. Download the public checkpoints into `.cache/coarse-to-fine/original`.

```bash
uv run --package coarse-to-fine models/coarse-to-fine/scripts/download_original.py \
  --output-dir .cache/coarse-to-fine/original
```

2. Generate vendor reference tensors.

```bash
GPU_ID="${GPU_ID:?Set GPU_ID to one CUDA device index or UUID}"
bash models/coarse-to-fine/reproduce/generate-references.sh "$GPU_ID"
```

3. Convert both public checkpoints into [`🤗transformers`](https://huggingface.co/docs/transformers/index) format.

```bash
uv run --package coarse-to-fine models/coarse-to-fine/scripts/convert_checkpoint.py \
  --checkpoint .cache/coarse-to-fine/original/ckpts/rico/checkpoint.pth.tar \
  --dataset rico25 \
  --output-dir .cache/coarse-to-fine/converted/rico25

uv run --package coarse-to-fine models/coarse-to-fine/scripts/convert_checkpoint.py \
  --checkpoint .cache/coarse-to-fine/original/ckpts/publaynet/checkpoint.pth.tar \
  --dataset publaynet \
  --output-dir .cache/coarse-to-fine/converted/publaynet
```

4. Run the pytest vendor parity tests against cached references.

```bash
GPU_ID="${GPU_ID:?Set GPU_ID to one CUDA device index or UUID}"
bash models/coarse-to-fine/reproduce/run-parity-checks.sh "$GPU_ID"
```

Expected result with the fixtures above:

```text
4 passed
```

5. Smoke-test local `from_pretrained`.

```bash
uv run --package coarse-to-fine models/coarse-to-fine/scripts/smoke_from_pretrained.py \
  --path .cache/coarse-to-fine/converted/rico25 \
  --path .cache/coarse-to-fine/converted/publaynet
```

Expected output:

```text
rico25 torch.Size([1, 20, 4]) torch.Size([1, 20])
publaynet torch.Size([1, 20, 4]) torch.Size([1, 20])
```
