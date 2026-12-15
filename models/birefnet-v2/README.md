---
language:
  - en
license: "other"
license_name: "dinov3-license"
license_link: "https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md"
library_name: "transformers"
pipeline_tag: "other"
tags:
  - "birefnet-v2"
  - "image-segmentation"
  - "dis5k"
datasets:
  - "DIS5K"
model-index:
  - name: "BiRefNet-V2 DIS5K DINOv3-L"
    results:
      - task:
          type: "other"
          name: "Foreground-mask segmentation"
        dataset:
          type: "fixed-inputs"
          name: "Three fixed 1024x1024 RGB images"
          split: "CPU High-RAM parity fixture"
        metrics:
          - type: "vendor-parity"
            value: "tolerance-verified"
            name: "Vendor parity"
---

<!-- --8<-- [start:card] -->

# Model Card for BiRefNet-V2

[![arXiv](https://img.shields.io/static/v1?label=arXiv&message=2611.11272&color=b31b1b&style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.11272)
![venue](https://img.shields.io/static/v1?label=venue&message=arXiv+2026&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=dinov3-license&color=orange&style=flat-square)
![base](https://img.shields.io/static/v1?label=base&message=transformers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
![dataset](https://img.shields.io/static/v1?label=dataset&message=DIS5K&color=informational&style=flat-square)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=tolerance-verified&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=published-weights&color=brightgreen&style=flat-square&logo=huggingface&logoColor=white)

BiRefNet-V2 (arXiv 2026) combines DINOv3 semantic features with fine local details to predict high-resolution foreground masks for dichotomous image segmentation. The How to Get Started section below shows how to load one of its nine published checkpoints from the Hugging Face Hub with [`🤗transformers`](https://huggingface.co/docs/transformers/index) `from_pretrained`.

## Model Details

### Model Description

BiRefNet-V2 pairs a DINOv3-L backbone with bilateral reference refinement to separate intricate foreground subjects from complex backgrounds. Its processor normalizes RGB images (resizing to 1024×1024 by default) and converts output logits into full-resolution probability masks.

- **Developed by:** Zheng Peng and contributors.
- **Shared by:** creative-graphic-design.
- **Model type:** content-aware; task: saliency; conditioning: saliency.
- **Language(s) (NLP):** not applicable.
- **License:** The [upstream code](https://github.com/ZhengPeng7/BiRefNet-V2/blob/48156c6d3e6966f61755604aa681a423e2e68d49/LICENSE) is MIT-licensed. The weights contain DINOv3-derived weights; DINOv3 License section 1(b)(i) permits redistribution only under that agreement with a copy of the license. See the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md).

### Model Sources

- **Repository:** [ZhengPeng7/BiRefNet-V2](https://github.com/ZhengPeng7/BiRefNet-V2/tree/48156c6d3e6966f61755604aa681a423e2e68d49)
- **Paper:** [BiRefNet-V2](https://arxiv.org/abs/2611.11272)
- **Released weights:** [BiRefNet-V2-DIS5K](https://huggingface.co/ZhengPeng7/BiRefNet-V2-DIS5K)

## Supported Checkpoints

Nine converted checkpoint directories are published in the [BiRefNet-V2 Hub repository](https://huggingface.co/creative-graphic-design/birefnet-v2-dis). The automated publisher covers eight records; `dis5k_7b` was uploaded separately after manual conversion and loads from the Hub like the others. Checkpoint metadata follows the [pinned upstream model zoo](https://github.com/ZhengPeng7/BiRefNet-V2/blob/48156c6d3e6966f61755604aa681a423e2e68d49/README.md#L278-L300).

| Record name    | Task       | Backbone  | Hub path                   | Status            |
| -------------- | ---------- | --------- | -------------------------- | ----------------- |
| `dis5k_l`      | DIS5K      | DINOv3-L  | `checkpoints/dis5k_l`      | published-weights |
| `cod_l`        | COD        | DINOv3-L  | `checkpoints/cod_l`        | published-weights |
| `hrsod_duts_l` | HRSOD-DUTS | DINOv3-L  | `checkpoints/hrsod_duts_l` | published-weights |
| `hrsod_hu_l`   | HRSOD-HU   | DINOv3-L  | `checkpoints/hrsod_hu_l`   | published-weights |
| `hrsod_dhu_l`  | HRSOD-DHU  | DINOv3-L  | `checkpoints/hrsod_dhu_l`  | published-weights |
| `dis5k_s_plus` | DIS5K      | DINOv3-S+ | `checkpoints/dis5k_s_plus` | published-weights |
| `dis5k_b`      | DIS5K      | DINOv3-B  | `checkpoints/dis5k_b`      | published-weights |
| `dis5k_h_plus` | DIS5K      | DINOv3-H+ | `checkpoints/dis5k_h_plus` | published-weights |
| `dis5k_7b`     | DIS5K      | DINOv3-7B | `checkpoints/dis5k_7b`     | published-weights |

## Uses

### Direct Use

Use the model to estimate a foreground mask for dichotomous image segmentation and image cutout workflows.

### Downstream Use

Review the predicted mask before compositing or editing an image.

### Out-of-Scope Use

The output is not a ground-truth annotation or a guarantee of performance on domains outside the DIS5K task.

## Bias, Risks, and Limitations

CPU float32 parity against the pinned reference passed on three fixed synthetic inputs for the DINOv3-L DIS5K checkpoint and seven additional checkpoint records. It also passed for the DIS5K DINOv3-7B checkpoint; see [results](https://github.com/creative-graphic-design/design-generators/blob/main/models/birefnet-v2/REPRODUCING.md#results-and-limitations). A CPU High-RAM runtime measured 54,750,392,320 bytes of total RAM (about 51.0 GiB). Peak resident memory was about 40.2 GB for 7B conversion, 16.7 GB for round-trip smoke testing, and 40.3 GB for parity. Conversion, including the 13,475,749,713-byte source download, took 6:42. Round-trip smoke testing took 5:49, and parity took 1:58:12 on 8 CPUs. The conversion produced a single `model.safetensors` file of 26,950,951,068 bytes. These are observations from that runtime, not guaranteed minimums. The upstream CUDA BF16 autocast path has not been verified. Training datasets have separate terms; their licensing is not assessed here. The code and weights have distinct license obligations, as described above.

### Recommendations

Inspect masks on representative images before using them in a production workflow.

## How to Get Started with the Model

Load a published checkpoint from its Hub subdirectory, or follow [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/birefnet-v2/REPRODUCING.md) to convert one locally. Install this package and its shared BiRefNet processor implementation directly from the repository:

```bash
pip install \
  "birefnet @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/birefnet" \
  "birefnet-v2 @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/birefnet-v2"
```

The `birefnet` image processor provides the shared preprocessing and mask-restoration behavior.

```python
from PIL import Image
from birefnet_v2 import BiRefNetV2ImageProcessor, BiRefNetV2Model

repo_id = "creative-graphic-design/birefnet-v2-dis"
checkpoint = "checkpoints/dis5k_l"
processor = BiRefNetV2ImageProcessor.from_pretrained(
    repo_id, subfolder=checkpoint
)
model = (
    BiRefNetV2Model.from_pretrained(repo_id, subfolder=checkpoint)
    .to("cuda")
    .eval()
)
inputs = processor(Image.open("input.png"), return_tensors="pt")
inputs = {key: value.to("cuda") for key, value in inputs.items()}
mask = processor.post_process_masks(model(**inputs).logits, [(1024, 1024)])[0]
print(mask.shape)
```

```text
(1, 1024, 1024)
```

## Training Details

### Training Data

The converted checkpoint was trained for DIS5K segmentation by the upstream project. Training dataset terms are separate from the code and weight licenses described above.

### Training Procedure

This package converts and runs the released checkpoint; it does not reproduce training.

## Evaluation

### Parity Results

For `dis5k_l`, the reference and converted model were compared in CPU float32 on Colab High-RAM with Python 3.11.18, PyTorch 2.13.0+cu130, `transformers` 5.13.0, and `timm` 1.0.27. The CPU parity runner enabled PyTorch deterministic algorithms and used one thread. The checkpoint is stored in BF16 and was loaded into float32 model parameters. The committed script generated three fixed 1024×1024 RGB inputs. Their preprocessing tensors matched exactly. The acceptance limits are a maximum absolute probability-mask error (atol `1e-4`) and thresholded pixel agreement of `99.99%`. The “Conversion, parity, and tests” section of the [BiRefNet-V2 implementation issue](https://github.com/creative-graphic-design/design-generators/issues/690) states these limits. They match the criterion in [BiRefNet's reproduction guide](https://github.com/creative-graphic-design/design-generators/blob/main/models/birefnet/REPRODUCING.md). Each case passed both limits.

With default multi-threaded CPU execution, one Colab runtime measured the clutter input's maximum absolute error at `1.009e-4`. This exceeds the `1e-4` limit by `9.11e-7`, with 100% thresholded agreement. The parity runner uses one thread and deterministic algorithms. The single-thread deterministic run is reported below. A separate single-thread run on another runtime measured different maximum errors.

| Input            | Maximum absolute mask error | Thresholded pixel agreement |
| ---------------- | --------------------------: | --------------------------: |
| `subject.png`    |              `4.4703484e-7` |                      `100%` |
| `fine-edges.png` |              `5.9604645e-7` |                      `100%` |
| `clutter.png`    |              `2.5153160e-5` |                      `100%` |

The DIS5K DINOv3-7B checkpoint also passed on all three inputs. Errors below are shown to 17 significant digits, as reported by the parity JSON.

| `dis5k_7b` input | Maximum absolute mask error | Binary pixel agreement | Result |
| ---------------- | --------------------------: | ---------------------: | ------ |
| `subject.png`    |     `3.5762786865234375e-7` |                 `100%` | pass   |
| `fine-edges.png` |      `2.980232238769531e-7` |                 `100%` | pass   |
| `clutter.png`    |      `1.290440559387207e-5` |                 `100%` | pass   |

A second single-thread deterministic run for `dis5k_l` on another Colab CPU High-RAM runtime measured maximum errors of `4.1723251e-7` for `subject.png`, `7.4505806e-7` for `fine-edges.png`, and `2.0563602e-5` for `clutter.png`. It used the same input hashes and pinned source revision. The maximum errors differ between runtimes at this magnitude. Thresholded agreement was `100%` in both runs. Both runs used Python 3.11.18, PyTorch 2.13.0+cu130, `transformers` 5.13.0, and `timm` 1.0.27. The CPU model was not recorded for either run.

These CPU results do not establish parity for upstream's CUDA BF16 autocast path.

## Reproducibility

Reproduce checkpoint conversion and vendor comparison with the ordered commands in [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/birefnet-v2/REPRODUCING.md).

## Citation

```bibtex
@misc{birefnetv2,
  title = {BiRefNet-V2: Rethinking Bilateral Reference for High-Resolution Dichotomous Image Segmentation},
  author = {Zheng, Peng and Fan, Deng-Ping and Wang, Binglu and Sebe, Nicu},
  year = {2026},
  eprint = {2611.11272},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = "https://arxiv.org/abs/2611.11272",
}
```

<!-- --8<-- [end:card] -->
