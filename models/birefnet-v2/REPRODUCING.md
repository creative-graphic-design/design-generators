# Reproducing BiRefNet-V2 DIS5K

This guide converts the DINOv3-L DIS5K checkpoint and compares the converted model with the original inference implementation at pinned source revision `48156c6d3e6966f61755604aa681a423e2e68d49`. All package commands use the repository workspace lock.

## Prerequisites

Use Python 3.11 or later and the `uv` version installed by the workspace environment. The source checkpoint is about 625 MB. The upstream code is MIT-licensed. The weights contain DINOv3-derived weights; DINOv3 License section 1(b)(i) permits redistribution only under that agreement with a copy of the license. See the [pinned upstream MIT license](https://github.com/ZhengPeng7/BiRefNet-V2/blob/48156c6d3e6966f61755604aa681a423e2e68d49/LICENSE) and the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE).

## Prepare the workspace

The model package is a workspace member. Regenerate the root lock, check it, then synchronize only the package and its original-source extra:

```bash
uv lock
uv lock --check
uv sync --package birefnet-v2 --extra vendor --locked
```

## Get the pinned reference and parity inputs

Clone the pinned upstream source outside the package. Generate the three deterministic synthetic RGB images from committed code; no external image license is needed.

```bash
git clone https://github.com/ZhengPeng7/BiRefNet-V2.git .cache/birefnet-v2/reference
git -C .cache/birefnet-v2/reference checkout 48156c6d3e6966f61755604aa681a423e2e68d49
uv run --package birefnet-v2 --extra vendor --locked python models/birefnet-v2/scripts/create_parity_inputs.py .cache/birefnet-v2/inputs
sha256sum .cache/birefnet-v2/inputs/*.png
```

The generator writes `subject.png`, `fine-edges.png`, and `clutter.png`. It uses fixed geometry and NumPy seed `20261207`; the unit suite checks repeat generation produces byte-identical PNG files.

## Convert the checkpoint

The converter downloads the pinned release asset, checks its SHA-256, strictly validates every model key and tensor shape, and saves standard Transformers artifacts:

```bash
uv run --package birefnet-v2 --locked python models/birefnet-v2/scripts/convert_checkpoint.py .cache/birefnet-v2/converted/DIS5K
```

The output directory contains `config.json`, `model.safetensors`, and `preprocessor_config.json` and can be loaded with `BiRefNetV2Model.from_pretrained` and `BiRefNetV2ImageProcessor.from_pretrained`.

## Run package tests and vendor parity

Run package tests without checkpoint assets:

```bash
uv run --package birefnet-v2 --group dev --extra vendor --locked python -m pytest models/birefnet-v2/tests -m 'not vendor_parity'
```

Run parity on CPU High-RAM with `--device cpu`, or on a CUDA runtime with `--device cuda`:

```bash
uv run --package birefnet-v2 --extra vendor --locked python models/birefnet-v2/scripts/run_vendor_parity.py \
  --vendor .cache/birefnet-v2/reference \
  --checkpoint .cache/birefnet-v2/source/BiRefNet-V2-DIS-epoch_32.pth \
  --converted .cache/birefnet-v2/converted/DIS5K \
  --inputs .cache/birefnet-v2/inputs/subject.png .cache/birefnet-v2/inputs/fine-edges.png .cache/birefnet-v2/inputs/clutter.png \
  --device cpu \
  --output .cache/birefnet-v2/parity.json
```

The runner compares normalized inputs and sigmoid masks. Every input must have an exact preprocessing-tensor match, mask maximum absolute error no greater than `1e-4`, and thresholded pixel agreement of at least `99.99%`. It requires at least three cases and records source revision, checkpoint and input hashes, runtime device, autocast dtype, and per-image results. CPU runs compare float32 execution after loading the BF16 checkpoint tensors into float32 model parameters. CUDA uses BF16 autocast only when the GPU reports native BF16 support; other CUDA devices, including T4, use float32 and do not verify the upstream CUDA BF16 path.

## Colab verification from an unpushed commit

The local implementation is sent as a binary Git patch, so the runtime can test the committed work without pushing the branch. This branch is based on main commit `d7f783f682bc521c20199d4fcbd11dd2aa4faec8`.

Create the patch locally and allocate one of the runtime options approved for the run:

```bash
git diff --binary origin/main...HEAD > /tmp/birefnet-v2.patch
colab new -s birefnet-v2-cpu --high-mem
```

For the T4 option, create `birefnet-v2-t4` with `colab new -s birefnet-v2-t4 --gpu T4 --high-mem` instead. Upload the patch as a single file:

```bash
colab upload -s birefnet-v2-cpu /tmp/birefnet-v2.patch /content/birefnet-v2.patch
```

Use the selected session name for the T4 option. Apply the patch and prepare the locked environment through the session's shell:

```bash
cat <<'SH' | colab console -s birefnet-v2-cpu
git clone https://github.com/creative-graphic-design/design-generators.git /content/design-generators
cd /content/design-generators
git checkout d7f783f682bc521c20199d4fcbd11dd2aa4faec8
git apply /content/birefnet-v2.patch
python -m pip install uv
uv lock
uv lock --check
uv sync --package birefnet-v2 --extra vendor --locked
SH
```

Use the selected session name in place of `birefnet-v2-cpu` for T4. Run package tests, input generation, conversion, and parity in that same shell; select `--device cpu` for CPU High-RAM or `--device cuda` for T4:

```bash
cat <<'SH' | colab console -s birefnet-v2-cpu
cd /content/design-generators
git clone https://github.com/ZhengPeng7/BiRefNet-V2.git .cache/birefnet-v2/reference
git -C .cache/birefnet-v2/reference checkout 48156c6d3e6966f61755604aa681a423e2e68d49
uv run --package birefnet-v2 --extra vendor --locked pytest models/birefnet-v2/tests -m 'not vendor_parity'
uv run --package birefnet-v2 --extra vendor --locked python models/birefnet-v2/scripts/create_parity_inputs.py .cache/birefnet-v2/inputs
sha256sum .cache/birefnet-v2/inputs/*.png
uv run --package birefnet-v2 --locked python models/birefnet-v2/scripts/convert_checkpoint.py .cache/birefnet-v2/converted/DIS5K
uv run --package birefnet-v2 --extra vendor --locked python models/birefnet-v2/scripts/run_vendor_parity.py \
  --vendor .cache/birefnet-v2/reference \
  --checkpoint .cache/birefnet-v2/source/BiRefNet-V2-DIS-epoch_32.pth \
  --converted .cache/birefnet-v2/converted/DIS5K \
  --inputs .cache/birefnet-v2/inputs/subject.png .cache/birefnet-v2/inputs/fine-edges.png .cache/birefnet-v2/inputs/clutter.png \
  --device cpu \
  --output .cache/birefnet-v2/parity.json
SH
```

Change `--device cpu` to `--device cuda` on T4. The runner detects native BF16 support and records `autocast_dtype` as `none` on T4.

After verification, retrieve the runtime-generated workspace lock and commit it locally alongside this implementation:

```bash
colab download -s birefnet-v2-cpu /content/design-generators/uv.lock /tmp/birefnet-v2-uv.lock
cp /tmp/birefnet-v2-uv.lock uv.lock
git diff --check origin/main...HEAD
git add uv.lock
git -c user.name=creative-graphic-design-dev -c user.email=176740601+creative-graphic-design-dev@users.noreply.github.com commit -m 'chore: lock BiRefNet-V2 workspace dependencies'
```

Use the T4 session name when retrieving from that option. Stop the Colab session after the files are retrieved with `colab stop -s birefnet-v2-cpu` (or the T4 session name).
