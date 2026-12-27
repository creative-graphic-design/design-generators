---
language:
  - en
license: "apache-2.0"
library_name: "transformers"
pipeline_tag: "other"
tags:
  - "basnet"
  - "saliency-detection"
  - "content-image"
datasets:
  - "smarttext-demo"
model-index:
  - name: "BASNet"
    results:
      - task:
          type: "other"
          name: "Saliency detection"
        dataset:
          type: "smarttext-demo"
          name: "SmartText vendor demo assets"
          split: "vendor parity fixture"
        metrics:
          - type: "vendor-parity"
            value: "bit-exact"
            name: "Vendor parity"
---

<!-- --8<-- [start:card] -->

# Model Card for BASNet

[![paper](https://img.shields.io/static/v1?label=paper&message=CVPR+2019&color=blue&style=flat-square)](https://openaccess.thecvf.com/content_CVPR_2019/html/Qin_BASNet_Boundary-Aware_Salient_Object_Detection_CVPR_2019_paper.html)
![venue](https://img.shields.io/static/v1?label=venue&message=CVPR+2019&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=Apache-2.0&color=green&style=flat-square&logo=apache&logoColor=white)
![base](https://img.shields.io/static/v1?label=base&message=transformers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
![dataset](https://img.shields.io/static/v1?label=dataset&message=SmartText+demo&color=informational&style=flat-square)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=bit-exact&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=not-published&color=orange&style=flat-square&logo=huggingface&logoColor=white)

BASNet (CVPR 2019) takes an RGB image and predicts a saliency map: a grayscale map that is bright where the eye-catching objects are. It is trained to keep the edges of those objects sharp. This version loads as a [`🤗transformers`](https://huggingface.co/docs/transformers/index) model.

## Model Details

### Model Description

BASNet works in two stages. The first network predicts a rough saliency map, and the second one refines it and sharpens the object edges. The image processor resizes the input to 256×256, and resizes the finished map back to the size of your image. Values run from 0 (background) to 1 (most salient).

- **Developed by:** Xuebin Qin, Zichen Zhang, Chenyang Huang, Masood Dehghan, Osmar R. Zaiane, and Martin Jagersand.
- **Shared by:** creative-graphic-design.
- **Model type:** content-aware; task: saliency; conditioning: saliency.
- **Language(s) (NLP):** not applicable.
- **License:** Apache-2.0 for the code in this package. The released checkpoint has its own terms, which this package does not cover. Check them before you redistribute the weights.

### Model Sources

- **Repository:** [BASNet repository](https://github.com/xuebinqin/BASNet)
- **Paper:** [BASNet: Boundary-Aware Salient Object Detection](https://openaccess.thecvf.com/content_CVPR_2019/html/Qin_BASNet_Boundary-Aware_Salient_Object_Detection_CVPR_2019_paper.html)

## Supported Checkpoints

| Checkpoint | Hub ID                               | Status        |
| ---------- | ------------------------------------ | ------------- |
| GDI BASNet | `creative-graphic-design/basnet-gdi` | not-published |

This is the BASNet checkpoint that the [SmartText](https://github.com/intchous/SmartText) authors released with their text-placement model. You need to download and convert it yourself; see [How to Get Started](#how-to-get-started-with-the-model).

## Uses

### Direct Use

Find the parts of a photo that draw attention, for example to keep text and logos away from them.

### Downstream Use

The [SmartText package](https://github.com/creative-graphic-design/design-generators/tree/main/models/smarttext) uses BASNet's saliency maps to choose where to place text on a photo.

### Out-of-Scope Use

BASNet does not name the objects it finds or tell them apart. For clean, high-resolution cutouts, use a segmentation model such as [BiRefNet](https://github.com/creative-graphic-design/design-generators/tree/main/models/birefnet) instead.

## Bias, Risks, and Limitations

- The model sees a 256×256 copy of the image, so it can miss small text and thin shapes.
- Maps can be unreliable on images unlike the photos the checkpoint was trained on, such as flat graphics or transparent objects.
- Input images are resized with scikit-image if it is installed, and with Pillow otherwise. The two can give different maps. The comparison under [Evaluation](#evaluation) used scikit-image; run `pip install scikit-image` to match it.

### Recommendations

Look at the saliency maps for a few of your own images before using them to decide where to place text.

## How to Get Started with the Model

Install the package:

```bash
pip install "basnet @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/basnet"
```

The converted checkpoint is not on the Hub. Clone the repository and follow the Get Assets and Convert Checkpoints steps in [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/basnet/REPRODUCING.md):

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --package basnet
# The conversion creates `.cache/basnet/converted/basnet-gdi`.
```

Then load the converted folder and predict a saliency map:

```python
import torch
from PIL import Image

from basnet import BASNetImageProcessor, BASNetModel

model = BASNetModel.from_pretrained(".cache/basnet/converted/basnet-gdi")
# After Hub publication: from_pretrained("creative-graphic-design/basnet-gdi")
model = model.to("cuda").eval()
processor = BASNetImageProcessor.from_config(model.config)

image = Image.open("example.png").convert("RGB")
encoded = processor(image)
with torch.no_grad():
    output = model(encoded["pixel_values"].to("cuda"))

saliency = processor.postprocess_saliency(
    output.saliency[0],
    output_size=tuple(encoded["image_sizes"][0].tolist()),
)
```

`saliency` is a (height, width) tensor with the size of the input image.

## Training Details

### Training Data

The training data of the released checkpoint is not documented here. The `smarttext-demo` dataset named on this page is only a set of SmartText demo photos used for the comparison.

### Training Procedure

This package has no training code. It runs released weights.

## Evaluation

### Parity Results

On three SmartText demo photos, the converted model gave exactly the same saliency maps as the original code. Used inside the SmartText package, it also led to exactly the same text placements. Both sides must run on the same kind of device: results on a CPU and on a GPU differ slightly.

| What was compared                                                       | Cases                            | Result      |
| ----------------------------------------------------------------------- | -------------------------------- | ----------- |
| Saliency maps from BASNet, given the same prepared images               | 3 photos                         | Exact match |
| SmartText saliency maps, candidate scores, chosen boxes, and text color | 3 photos, 43 candidate positions | Exact match |

## Reproducibility

[REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/basnet/REPRODUCING.md) has the commands to download and convert the checkpoint and to repeat the comparison with the original code.

## Citation

```bibtex
@inproceedings{qin2019basnet,
  title={BASNet: Boundary-Aware Salient Object Detection},
  author={Qin, Xuebin and Zhang, Zichen and Huang, Chenyang and Dehghan, Masood and Zaiane, Osmar R. and Jagersand, Martin},
  booktitle={CVPR},
  year={2019}
}
```

<!-- --8<-- [end:card] -->
