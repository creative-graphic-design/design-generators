---
icon: lucide:scan-search
tags:
  - Models
  - Reproducibility
---

# Reproduce LaMa inference agreement

This workflow converts released `big-lama` weights and compares the [`🤗transformers`](https://huggingface.co/docs/transformers/index) package with outputs from the pinned LaMa implementation on the same device; CUDA is the default, and `--device cpu` selects CPU for both steps. Keep checkpoints, images, and generated references outside git. Workflow order: download assets, generate references, convert the checkpoint, run bitwise parity tests, then smoke-test local serialization.

## 1. Prepare the environment

Clone the repository and initialize the pinned source checkout:

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
git submodule update --init vendor/lama
uv sync --package lama --extra vendor
```

Run both reference generation and package comparison in one Colab runtime. For CUDA, set `CUDA_VISIBLE_DEVICES=0`; for CPU, pass `--device cpu` to reference generation.

## 2. Download the released checkpoint and test images

The upstream README links to the public `big-lama.zip` mirror and the LaMa test-image folder. Download and extract both on the selected Colab runtime:

```bash
mkdir -p .cache/lama/source .cache/lama/inputs
curl -L https://huggingface.co/smartywu/big-lama/resolve/05cb2be7f8dbe6ca7c6e78f4fc827a4b2baaa4a9/big-lama.zip \
  -o .cache/lama/source/big-lama.zip
unzip -q .cache/lama/source/big-lama.zip -d .cache/lama/source
python -m pip install gdown
gdown --folder 'https://drive.google.com/drive/folders/1B2x7eQDgecTL0oh3LSIBDGj0fTxs6Ips' \
  -O .cache/lama/inputs
unzip -q .cache/lama/inputs/LaMa_test_images.zip -d .cache/lama/inputs
```

The checkpoint mirror is `smartywu/big-lama`, pinned for conversion metadata to revision `05cb2be7f8dbe6ca7c6e78f4fc827a4b2baaa4a9`. Record the extracted `config.yaml` and `models/best.ckpt` SHA-256 values with the parity artifacts. The upstream test images are supplied separately from the checkpoint.

## 3. Generate original-code references

Generate references on the selected GPU. The script adds a deterministic odd-sized image and mask to the first two sorted upstream image/mask pairs:

```bash
CUDA_VISIBLE_DEVICES=0 uv run --package lama python -c "import runpy, sys; sys.argv[0] = 'models/lama/scripts/generate_reference_outputs.py'; runpy.run_path(sys.argv[0], run_name='__main__')" \
  --device cuda \
  --model-dir "$MODEL_DIR" \
  --input-dir .cache/lama/inputs/LaMa_test_images \
  --output .cache/lama/references/reference.pt \
  --source-revision 786f5936b27fb3dacd2b1ad799e4de968ea697e7
```

The JSON metadata records the pinned source revision, config and checkpoint hashes, PyTorch version, device, case count, and comparison rule. For CPU parity, use the same command with `--device cpu` and omit `CUDA_VISIBLE_DEVICES`. Keep the tensor fixture and JSON metadata with the private parity results; neither belongs in git.

## 4. Convert the checkpoint

Set `MODEL_DIR` to the extracted directory containing `config.yaml` and `models/best.ckpt`, then convert it:

```bash
export MODEL_DIR="$PWD/.cache/lama/source/big-lama"
uv run --package lama python -c "import runpy, sys; sys.argv[0] = 'models/lama/scripts/convert_checkpoint.py'; runpy.run_path(sys.argv[0], run_name='__main__')" \
  --checkpoint "$MODEL_DIR/models/best.ckpt" \
  --output-dir .cache/lama/converted/big-lama \
  --source-revision 05cb2be7f8dbe6ca7c6e78f4fc827a4b2baaa4a9
```

Conversion fails if any generator tensor is missing or unexpected. The output contains the standard `transformers` model and processor files plus `conversion_report.json` with checkpoint and tensor-key metadata.

## 5. Run required parity and serialization checks

Run the vendor-parity suite with missing assets treated as failures:

```bash
CUDA_VISIBLE_DEVICES=0 PARITY_REQUIRE=1 uv run --package lama pytest models/lama/tests/vendor_parity -m vendor_parity
uv run --package lama pytest models/lama/tests/test_conversion_lama.py models/lama/tests/test_pipeline_lama.py
```

Parity requires bitwise equality for preprocessing tensors and completed image tensors on the same GPU, dtype, checkpoint, config, and inputs. The tests also require a successful local `save_pretrained`/`from_pretrained` round trip. Do not claim parity from skipped tests or from rounded values.

## Source correspondence

The reference is the pinned [LaMa source repository](https://github.com/advimman/lama/tree/786f5936b27fb3dacd2b1ad799e4de968ea697e7). The reference script instantiates its configured generator with `make_generator`, loads the checkpoint's generator tensors, pads inputs with its `pad_img_to_modulo`, and follows the masked-input and image-compositing operations in `DefaultInpaintingTrainingModule.forward`. This preserves the prediction path while avoiding imports from the upstream training-data stack. The package implements the configured 18-block generator and converts its generator tensors. The `timm` model catalog does not list FFC, so the Fourier-convolution layers remain package-local to preserve the checkpoint mapping.
