---
language:
  - en
license: "other"
license_name: "upstream-license-review-needed"
license_link: "https://github.com/PKU-ICST-MIPL/PosterLayout-CVPR2023"
library_name: "transformers"
pipeline_tag: "other"
tags:
  - "ds-gan"
  - "posterlayout"
  - "pku-posterlayout"
  - "layout-generation"
  - "poster-generation"
datasets:
  - "creative-graphic-design/PKU-PosterLayout"
model-index:
  - name: "DS-GAN"
    results:
      - task:
          type: "other"
          name: "Content-aware poster layout generation"
        dataset:
          type: "creative-graphic-design/PKU-PosterLayout"
          name: "PKU-PosterLayout"
          config: "PKU"
          split: "test"
        metrics:
          - type: "vendor-parity"
            value: "see Parity Results"
            name: "Vendor parity"
---

<!-- --8<-- [start:card] -->

# Model Card for DS-GAN

[![paper](https://img.shields.io/static/v1?label=paper&message=CVPR+2023&color=blue&style=flat-square)](https://openaccess.thecvf.com/content/CVPR2023/html/Hsu_PosterLayout_A_New_Benchmark_and_Approach_for_Content-Aware_Visual-Textual_Presentation_CVPR_2023_paper.html)
![venue](https://img.shields.io/static/v1?label=venue&message=CVPR+2023&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=review-needed&color=yellow&style=flat-square)
![base](https://img.shields.io/static/v1?label=base&message=transformers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=PKU&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/PKU-PosterLayout)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=bit-exact&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=not-published&color=orange&style=flat-square&logo=huggingface&logoColor=white)

DS-GAN (Design Sequence GAN, from the CVPR 2023 PosterLayout paper) decides where to put text, logos, and underlays on a poster image. It takes the image and a map of its important regions, and returns element boxes and labels through a [`🤗transformers`](https://huggingface.co/docs/transformers/index)-style pipeline.

The converted weights are not on the Hugging Face Hub, because the original repository has no license for them. You can download the authors' checkpoint and convert it yourself with the steps in [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/ds-gan/REPRODUCING.md).

## Model Details

### Model Description

DS-GAN is a generative adversarial network. Its generator reads the poster image and a saliency map, which marks the regions that draw attention. It starts from a random layout and turns it into 32 element slots in one pass.

Each slot holds a class (text, logo, underlay, or empty) and a box. In the output, `bbox` holds center `xywh` boxes scaled to `[0, 1]`, `mask` marks the slots that are not empty, and `id2label` names the integer labels. Empty slots have label 0, which is also the label of text, so always use `mask` to skip them.

- **Developed by:** HsiaoYuan Hsu, Xiangteng He, Yuxin Peng, Hao Kong, and Qing Zhang.
- **Shared by:** creative-graphic-design.
- **Model type:** content-aware; task: single-task; conditioning: none.
- **Language(s) (NLP):** not applicable.
- **License:** unconfirmed; the original repository has no license file.

### Model Sources

- **Repository:** [PosterLayout-CVPR2023 repository](https://github.com/PKU-ICST-MIPL/PosterLayout-CVPR2023)
- **Paper:** [PosterLayout: A New Benchmark and Approach for Content-Aware Visual-Textual Presentation Layout](https://openaccess.thecvf.com/content/CVPR2023/html/Hsu_PosterLayout_A_New_Benchmark_and_Approach_for_Content-Aware_Visual-Textual_Presentation_CVPR_2023_paper.html)

## Supported Checkpoints

| Checkpoint                        | Hub ID                                                                                                                      | Status        |
| --------------------------------- | --------------------------------------------------------------------------------------------------------------------------- | ------------- |
| PKU PosterLayout DS-GAN Epoch 300 | [`creative-graphic-design/ds-gan-pku-posterlayout`](https://huggingface.co/creative-graphic-design/ds-gan-pku-posterlayout) | not-published |

## Uses

### Direct Use

Generate a layout for a poster image. Pass the image and its saliency. Use `saliency` for one map, or `saliency_pfpnet` and `saliency_basnet` for the two maps the authors used. Two maps are merged by taking the larger value at each pixel.

```python
from PIL import Image

from ds_gan import DSGANPipeline

pipe = DSGANPipeline.from_pretrained(
    ".cache/ds-gan/converted/ds-gan-pku-posterlayout",
    local_files_only=True,
)
image = Image.open("poster.png")
saliency = Image.open("saliency.png")
out = pipe(images=image, saliency=saliency, seed=0)
print(out.bbox, out.labels, out.mask)
```

This package does not compute saliency maps. If you pass none, the map is filled with zeros, which is not how the model was trained. The starting layout is random, so results differ from call to call unless you set `seed`.

To work with the model and the preprocessing separately, load them from their subfolders. The model then needs a starting layout, here for one image and 32 slots:

```python
from ds_gan import DSGANModel, DSGANProcessor, random_initial_layout

path = ".cache/ds-gan/converted/ds-gan-pku-posterlayout"
model = DSGANModel.from_pretrained(path, subfolder="model").eval()
processor = DSGANProcessor.from_pretrained(path, subfolder="processor")
encoded = processor(images=image, saliency=saliency)
layout = random_initial_layout(1, 32, seed=0)
out = model(**encoded, layout=layout)
decoded = processor.decode(class_probs=out.class_probs, bbox=out.bbox)
print(decoded.bbox, decoded.labels, decoded.mask)
```

### Downstream Use

The boxes can guide a poster renderer or a design tool, or serve as a baseline in poster-layout research.

### Out-of-Scope Use

DS-GAN does not draw the poster, write its text, or lay out documents without an image. You cannot request a number of elements. `num_elements`, `batch_size` and `num_inference_steps` are accepted but ignored; you get one layout per image. If you pass both `labels` and `bbox`, they replace the random starting layout, but the model may still change them. Passing only one of them has no effect.

## Bias, Risks, and Limitations

- The model was trained only on posters from PKU-PosterLayout. Its behavior on other kinds of image has not been tested here.
- It knows three element types and returns at most 32 elements per image.
- The original repository has no license file, so the terms for the weights are unclear.

### Recommendations

Check generated layouts before you use them, and evaluate the model on your own kind of poster. Confirm the license terms before you redistribute converted weights.

## How to Get Started with the Model

To use the package in your own project, install it with `pip`:

```bash
pip install \
  "laygen @ https://github.com/creative-graphic-design/design-generators/archive/main.zip#subdirectory=lib/laygen" \
  "posgen @ https://github.com/creative-graphic-design/design-generators/archive/main.zip#subdirectory=lib/posgen" \
  "ds-gan @ https://github.com/creative-graphic-design/design-generators/archive/main.zip#subdirectory=models/ds-gan"
```

You also need a converted checkpoint. The commands below clone the repository, download the authors' files, convert the checkpoint into `.cache/ds-gan/converted/ds-gan-pku-posterlayout`, and start Python. The downloads take about 1 GB of disk space, and no GPU is needed. [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/ds-gan/REPRODUCING.md) explains the steps.

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --package ds-gan
bash models/ds-gan/reproduce/get-assets.sh
bash models/ds-gan/reproduce/convert-checkpoints.sh
uv run --package ds-gan python
```

In Python, load the converted checkpoint and run it once:

```python
import torch

from ds_gan import DSGANPipeline

path = ".cache/ds-gan/converted/ds-gan-pku-posterlayout"
# After Hub publication: from_pretrained("creative-graphic-design/ds-gan-pku-posterlayout")
pipe = DSGANPipeline.from_pretrained(path, local_files_only=True)
out = pipe(pixel_values=torch.zeros(1, 4, 350, 240), seed=0)

print(out.bbox.shape)
print(out.labels.shape)
print(out.mask.shape)
```

```text
torch.Size([1, 32, 4])
torch.Size([1, 32])
torch.Size([1, 32])
```

The input here is an all-zero image with an all-zero saliency map, so the example shows only that the model loads and runs.

## Training Details

### Training Data

The model was trained on [PKU-PosterLayout](https://huggingface.co/datasets/creative-graphic-design/PKU-PosterLayout), which has 9,974 training posters and 905 test images. The [copy on the Hub](https://huggingface.co/datasets/creative-graphic-design/PKU-PosterLayout) includes the element annotations, and its dataset card gives the license CC BY-SA 4.0. For downloads from the dataset's authors, [their repository](https://github.com/PKU-ICST-MIPL/PosterLayout-CVPR2023) asks you to sign a release agreement.

### Training Procedure

The supported checkpoint was trained by the authors for 300 epochs. This package also has a training configuration, but no full run has been done with it.

In short comparisons with the original code, some checks fail: the training loss on one batch, both comparisons over 300 steps, and in one of two attempts a single optimizer update. The cause of the 300-step differences is not known. Do not assume that training with this package gives a model as good as the authors'. See [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/ds-gan/TRAINING.md) for results and commands.

## Evaluation

### Parity Results

With the authors' weights, this package gives exactly the same output as the original code on all 905 PKU-PosterLayout test images.

| Compared with the original code | Values compared            | Largest difference |
| ------------------------------- | -------------------------- | -----------------: |
| Class probabilities             | 905 images × 32 slots × 4  |                  0 |
| Boxes                           | 905 images × 32 slots × 4  |                  0 |
| Preprocessed images             | 905 images × 4 × 350 × 240 |                  0 |

The comparison covers one checkpoint and one seed. [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/ds-gan/TRAINING.md#layout-scores-of-the-released-checkpoint) lists the checkpoint's layout scores, which are also identical for both systems.

## Reproducibility

[REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/ds-gan/REPRODUCING.md) has the commands to download the original files, convert the checkpoint, load it, and rerun the comparison.

## Technical Specifications

### Model Architecture and Objective

A ResNet-50 with a feature pyramid encodes the image and the saliency map at 350 × 240 pixels. The result sets the initial state of a bidirectional LSTM, which reads the 32 slots of the starting layout and predicts a class and a box for each.

### Compute Infrastructure

Loading the pipeline and running small examples works without a GPU. The comparison with the original code needs one CUDA GPU.

## License

The code in this package is Apache-2.0. The original PosterLayout repository has no license file, so do not redistribute converted weights until their terms are confirmed.

## Citation

```bibtex
@inproceedings{hsu2023posterlayout,
  title = {PosterLayout: A New Benchmark and Approach for Content-Aware Visual-Textual Presentation Layout},
  author = {Hsu, HsiaoYuan and He, Xiangteng and Peng, Yuxin and Kong, Hao and Zhang, Qing},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year = {2023},
  pages = {6018--6026}
}
```

<!-- --8<-- [end:card] -->
