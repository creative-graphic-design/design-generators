# LayoutDiffusion Reference Outputs

The tests in this directory compare this package with outputs of the original LayoutDiffusion code. The outputs are not in the repository, because they are large. This command creates them on one GPU:

```bash
CUDA_VISIBLE_DEVICES=<gpu-id> uv run --package layout-diffusion --extra vendor \
  --with spacy --with pyyaml --with sacremoses \
  models/layout-diffusion/scripts/generate_reference_outputs.py \
  --dataset all \
  --seed 101
```

The command creates a link that points to the wrong directory, so a second run stops with `Unexpected data link target`. Before you run it again, correct the link with `ln -sfn ../original/data .cache/layout-diffusion/vendor_run/data`.

It needs the original code: `git submodule update --init vendor/ms-layout-generation`. It also needs the authors' files from [Junyi42/layoutdiffusion](https://huggingface.co/Junyi42/layoutdiffusion), which `bash models/layout-diffusion/reproduce/get-assets.sh` downloads.

The command writes two files per dataset to `.cache/layout-diffusion/references/<dataset>/`:

- `vendor_reference.pt` holds the text and token ids of a start input with two masked elements. It also holds parts of the noise schedule, the output of one pass through the network, and the tokens of one complete layout generated from scratch.
- `meta.json` describes the run, including the one change made to the original code.

That change fixes how a CUDA tensor is indexed, which PyTorch 2 requires. It is made in a copy under `.cache/layout-diffusion/vendor_run/improved-diffusion`, so the checked-out original code stays unchanged.
