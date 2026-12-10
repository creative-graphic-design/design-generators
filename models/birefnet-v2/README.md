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
  - "DIS5K"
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
![license](https://img.shields.io/static/v1?label=license&message=review-needed&color=yellow&style=flat-square)
![base](https://img.shields.io/static/v1?label=base&message=transformers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
![dataset](https://img.shields.io/static/v1?label=dataset&message=DIS5K&color=informational&style=flat-square)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=tolerance-verified&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=not-published&color=orange&style=flat-square&logo=huggingface&logoColor=white)

This package converts released BiRefNet-V2 benchmark checkpoints to [`🤗transformers`](https://huggingface.co/docs/transformers/index) models for foreground-mask prediction.

## Model Details

### Model Description

The model accepts RGB images, resizes them to 1024×1024 by default, and returns a full-resolution mask logit map. The processor applies ImageNet channel normalization and converts logits to probability masks.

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

The checkpoint records follow the [pinned upstream model zoo](https://github.com/ZhengPeng7/BiRefNet-V2/blob/48156c6d3e6966f61755604aa681a423e2e68d49/README.md#L278-L300).

| Record name    | Task       | Backbone  | Hub ID         | Status        |
| -------------- | ---------- | --------- | -------------- | ------------- |
| `dis5k_l`      | DIS5K      | DINOv3-L  | not configured | not-published |
| `cod_l`        | COD        | DINOv3-L  | not configured | not-published |
| `hrsod_duts_l` | HRSOD-DUTS | DINOv3-L  | not configured | not-published |
| `hrsod_hu_l`   | HRSOD-HU   | DINOv3-L  | not configured | not-published |
| `hrsod_dhu_l`  | HRSOD-DHU  | DINOv3-L  | not configured | not-published |
| `dis5k_s_plus` | DIS5K      | DINOv3-S+ | not configured | not-published |
| `dis5k_b`      | DIS5K      | DINOv3-B  | not configured | not-published |
| `dis5k_h_plus` | DIS5K      | DINOv3-H+ | not configured | not-published |

## Uses

### Direct Use

Use the model to estimate a foreground mask for dichotomous image segmentation and image cutout workflows.

### Downstream Use

Review the predicted mask before compositing or editing an image.

### Out-of-Scope Use

The output is not a ground-truth annotation or a guarantee of performance on domains outside the DIS5K task.

## Bias, Risks, and Limitations

This package supports eight checkpoint records. CPU float32 parity against the pinned reference passed for the DINOv3-L DIS5K checkpoint on three fixed synthetic inputs. The seven additional checkpoint records also passed CPU float32 parity on three fixed synthetic inputs each. The upstream CUDA BF16 autocast path has not been verified. Training datasets have separate terms; this package makes no claim about their licensing. The code and weights have distinct license obligations as stated above.

The seven additional parity runs used Intel(R) Xeon(R) CPU @ 2.20GHz, Python 3.11.18, PyTorch 2.13.0+cu130, `transformers` 5.13.0, and `timm` 1.0.27. Times are rounded to 0.1 second; errors are rounded to five significant digits.

| Checkpoint | Maximum absolute probability-mask error | Thresholded pixel agreement | Conversion time | Parity time |
| ---------- | ---------------------------------------: | --------------------------: | --------------: | ----------: |
| `cod_l` | `5.2452e-6` | `100%` | 21.3 s | 614.0 s |
| `hrsod_duts_l` | `3.6955e-6` | `100%` | 33.4 s | 640.1 s |
| `hrsod_hu_l` | `5.4836e-6` | `100%` | 23.5 s | 643.2 s |
| `hrsod_dhu_l` | `4.0829e-6` | `100%` | 25.8 s | 652.0 s |
| `dis5k_s_plus` | `9.4175e-6` | `100%` | 8.3 s | 147.1 s |
| `dis5k_b` | `8.3447e-6` | `100%` | 11.1 s | 237.4 s |
| `dis5k_h_plus` | `2.3931e-5` | `100%` | 47.6 s | 1185.3 s |

### Recommendations

Inspect masks on representative images before using them in a production workflow.

## How to Get Started with the Model

Convert the released checkpoint locally by following [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/birefnet-v2/REPRODUCING.md). The converted directory includes `DINOV3-LICENSE.md` alongside the model and processor files. Install this package and its shared BiRefNet processor implementation directly from the repository:

```bash
pip install \
  "birefnet @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/birefnet" \
  "birefnet-v2 @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/birefnet-v2"
```

The `birefnet` image processor provides the shared preprocessing and mask-restoration behavior.

```python
from PIL import Image
from birefnet_v2 import BiRefNetV2ImageProcessor, BiRefNetV2Model

path = ".cache/birefnet-v2/converted/dis5k_l"
processor = BiRefNetV2ImageProcessor.from_pretrained(path)
model = BiRefNetV2Model.from_pretrained(path).to("cuda").eval()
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

The reference and converted model were compared in CPU float32 on Colab High-RAM with Python 3.11.18, PyTorch 2.13.0+cu130, `transformers` 5.13.0, and `timm` 1.0.27. The CPU parity runner enabled PyTorch deterministic algorithms and used one thread. The checkpoint is stored in BF16 and was loaded into float32 model parameters. The committed script generated three fixed 1024×1024 RGB inputs. Their preprocessing tensors matched exactly. The acceptance limits are a maximum absolute probability-mask error (atol `1e-4`) and thresholded pixel agreement of `99.99%`. The “Conversion, parity, and tests” section of the [BiRefNet-V2 implementation issue](https://github.com/creative-graphic-design/design-generators/issues/690) states these limits. They match the criterion in [BiRefNet's reproduction guide](https://github.com/creative-graphic-design/design-generators/blob/main/models/birefnet/REPRODUCING.md). Each case passed both limits.

With default multi-threaded CPU execution, one Colab runtime measured the clutter input's maximum absolute error at `1.009e-4`. This exceeds the `1e-4` limit by `9.11e-7`, with 100% thresholded agreement. The parity runner uses one thread and deterministic algorithms. The single-thread deterministic run is reported below. A separate single-thread run on another runtime measured different maximum errors.

| Input            | Maximum absolute mask error | Thresholded pixel agreement |
| ---------------- | --------------------------: | --------------------------: |
| `subject.png`    |              `4.4703484e-7` |                      `100%` |
| `fine-edges.png` |              `5.9604645e-7` |                      `100%` |
| `clutter.png`    |              `2.5153160e-5` |                      `100%` |

A second single-thread deterministic run on another Colab CPU High-RAM runtime measured maximum errors of `4.1723251e-7` for `subject.png`, `7.4505806e-7` for `fine-edges.png`, and `2.0563602e-5` for `clutter.png`. It used the same input hashes and pinned source revision. The maximum errors differ between runtimes at this magnitude. Thresholded agreement was `100%` in both runs. Both runs used Python 3.11.18, PyTorch 2.13.0+cu130, `transformers` 5.13.0, and `timm` 1.0.27. The CPU model was not recorded for either run.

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
