---
language:
  - en
license: "apache-2.0"
library_name: "transformers"
pipeline_tag: "image-feature-extraction"
tags:
  - "pixel-vae"
  - "crello"
  - "layout-generation"
  - "image-feature-extraction"
datasets:
  - "cyberagent/crello"
model-index:
  - name: "creative-graphic-design/pixel-vae-crello"
    results:
      - task:
          type: "image-feature-extraction"
          name: "RGBA image embedding"
        dataset:
          type: "cyberagent/crello"
          name: "Crello v1"
          config: "crello-dataset-v1.zip"
          split: "test"
        metrics:
          - type: "vendor-parity"
            value: "all 17 CPU comparisons with untrained weights met their limits; trained models not compared"
            name: "Agreement with the original implementation"
---

<!-- --8<-- [start:card] -->

# Model Card for PixelVAE

[![arXiv](https://img.shields.io/static/v1?label=arXiv&message=2108.01249&color=b31b1b&style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2108.01249)
![venue](https://img.shields.io/static/v1?label=venue&message=ICCV+2021&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=Apache-2.0&color=green&style=flat-square&logo=apache&logoColor=white)
![base](https://img.shields.io/static/v1?label=base&message=transformers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=Crello&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/cyberagent/crello)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=tolerance-verified&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=not-published&color=orange&style=flat-square&logo=huggingface&logoColor=white)

PixelVAE is an image encoder and decoder for RGBA graphic elements such as images, masks, and SVG shapes. It turns a 256 × 256 element into a 256-dimensional embedding, which [CanvasVAE](https://github.com/creative-graphic-design/design-generators/blob/main/models/canvas-vae/README.md) uses to represent the images in a design. It exposes a [`🤗transformers`](https://huggingface.co/docs/transformers/index)-compatible interface.

No pretrained weights are published, neither by the authors nor by this package, so you train the model yourself with [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/pixel-vae/TRAINING.md). With the same untrained weights, the package's embeddings, losses, and training steps stay within fixed limits of the original TensorFlow code. Some of these limits are large. One full training run of the package has finished, but it was not evaluated on the test set, so there is no evidence yet that a trained model matches the original.

## Model Details

### Model Description

A MobileNetV2 encoder predicts the mean and variance of a 256-dimensional latent vector. `PixelVAEEncoder.encode` returns the mean, without random sampling. The decoder reconstructs the image with 16 levels per RGBA channel.

- **Developed by:** Kota Yamaguchi.
- **Shared by:** creative-graphic-design.
- **Model type:** content-aware; task: evaluation; conditioning: evaluation.
- **Language(s) (NLP):** not applicable.
- **License:** Apache-2.0.

### Model Sources

- **Repository:** [PixelVAE in the CanvasVAE repository](https://github.com/CyberAgentAILab/canvas-vae/tree/bc1e2072ba3a253f1b099e8b0c604f6051e787da)
- **Paper:** [CanvasVAE, ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/html/Yamaguchi_CanvasVAE_Learning_To_Generate_Vector_Graphic_Documents_ICCV_2021_paper.html)
- **Released weights:** none.

## Supported Checkpoints

| Checkpoint | Hub ID                                     | Status        |
| ---------- | ------------------------------------------ | ------------- |
| Crello v1  | `creative-graphic-design/pixel-vae-crello` | not-published |

## Uses

### Direct Use

Use `PixelVAEEncoder` to compute the image embeddings that CanvasVAE needs for Crello documents. It accepts the 256 × 256 PNG preview of any Crello element.

### Downstream Use

CanvasVAE reads the embeddings from a file with one row per distinct image. The [encoder contract](https://github.com/creative-graphic-design/design-generators/blob/main/models/pixel-vae/EMBEDDING_CONTRACT.md) describes how to decode the images, name them, and order the rows.

### Out-of-Scope Use

PixelVAE learns to reconstruct pixels of Crello elements. It is not a general image encoder, and its embeddings have not been tested for image similarity or search.

## Bias, Risks, and Limitations

- The image processor rejects images that are not 256 × 256. It does not resize or crop them.
- The model learns only from Crello elements of three types: images, masks, and SVG shapes.
- Crello previews can contain third-party artwork. Do not redistribute the archive, the previews, or embeddings made from them.

### Recommendations

Train the encoder before you use the embeddings for anything that depends on image content. The converted checkpoint from the example below is untrained.

## How to Get Started with the Model

Install the package directly from this repository. The command includes the shared `laygen` package because it is not published on PyPI.

```bash
pip install \
  "laygen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen" \
  "pixel-vae @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/pixel-vae"
```

To run the example, clone the repository, get the original code, and convert its untrained weights. The conversion script also installs TensorFlow, which it needs, and saves an encoder in `.cache/pixel-vae/converted/encoder`. [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/pixel-vae/REPRODUCING.md) explains this step.

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
git submodule update --init vendor/canvas-vae
uv sync --package pixel-vae
bash models/pixel-vae/reproduce/convert-checkpoints.sh
uv run --package pixel-vae python
```

The last command starts Python. Enter the example there:

```python
from io import BytesIO

import torch
from PIL import Image

from pixel_vae import PixelVAEEncoder, PixelVAEImageProcessor

stream = BytesIO()
Image.new("RGBA", (256, 256)).save(stream, format="PNG")
# After Hub publication: from_pretrained("creative-graphic-design/pixel-vae-crello")
encoder = PixelVAEEncoder.from_pretrained(".cache/pixel-vae/converted/encoder").eval()
inputs = PixelVAEImageProcessor()(stream.getvalue())
with torch.inference_mode():
    embedding = encoder.encode(inputs.pixel_values)

print(embedding.shape, embedding.dtype)
```

```text
torch.Size([1, 256]) torch.float32
```

## Training Details

### Training Data

| Dataset | Dataset ID                                                               | Notes                                                                                                                                                  |
| ------- | ------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Crello  | [`cyberagent/crello`](https://huggingface.co/datasets/cyberagent/crello) | Training reads the original [Crello v1 archive](https://storage.googleapis.com/ailab-public/canvas-vae/crello-dataset-v1.zip), not the hosted dataset. |

### Training Procedure

[TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/pixel-vae/TRAINING.md) has the commands to prepare the data, train the model, and export the encoder.

#### Preprocessing

The original preprocessing selects the PNG previews of image, mask, and SVG elements and removes exact duplicates within each split. This gives 89,545 training, 11,690 validation, and 11,428 test images. The image processor scales the RGBA bytes to values between 0 and 1.

#### Training Hyperparameters

- **Training regime:** fp32, batch size 64, 250 epochs, Adam with a constant learning rate of 1e-4, KL weight 100, L2 weight 1e-6.

## Evaluation

### Testing Data, Factors & Metrics

#### Testing Data

The comparison uses Crello test images. The limits were computed from training images.

#### Metrics

Each value is the largest absolute difference between the package and the original code. Both start from the same untrained weights and read the same images on CPU.

### Parity Results

All 17 comparisons are within their limits, and all exact checks pass. Values are rounded.

| What is compared                               | Comparisons | Example                                 | Largest difference | Limit          |
| ---------------------------------------------- | ----------: | --------------------------------------- | -----------------: | -------------- |
| Converted weights                              |       exact | All weights                             |                  0 | 0              |
| PNG decoding                                   |       exact | One image per element type              |                  0 | 0              |
| Embeddings, decoder outputs, and losses        |           6 | Embedding (posterior mean)              |            9.9e-11 | `atol=1.4e-10` |
| One training step: gradients and updated state |           6 | Updated weights                         |             2.0e-4 | `atol=3.1e-4`  |
| Three training steps                           |           4 | Updated weights                         |             6.0e-4 | `atol=9.1e-4`  |
| Embeddings for each element type               |           1 | One image of each of five element types |            9.9e-11 | `atol=1.5e-10` |

The limits are absolute, and some are large. For the gradients of one step, the largest difference is 655 and the limit is 2700. The weight difference of 2.0e-4 after one step is also large: at the learning rate of 1e-4, one step moves a weight by about 1e-4 at most. So at least one weight moved in opposite directions in the two systems.

These checks do not cover trained weights. An earlier, narrower set of limits was exceeded in two comparisons and then replaced. [PARITY_PROTOCOL.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/pixel-vae/PARITY_PROTOCOL.md) lists all 17 comparisons and explains how the limits were set. It also has the unrounded values.

## Reproducibility

[REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/pixel-vae/REPRODUCING.md) has the commands to convert a checkpoint and rerun the CPU comparison.

## Technical Specifications

### Model Architecture and Objective

The encoder is the Keras MobileNetV2 network with a four-channel first convolution. Global average pooling and two dense layers give the mean and log-variance.

The decoder projects the latent vector to an 8 × 8 × 32 grid, applies five upsampling layers with transposed convolutions, and ends with one convolution. It outputs logits of shape `[batch, 256, 256, 4, 16]`.

The loss has four parts: RGB reconstruction of pixels with an alpha value of at least 16 out of 255, alpha reconstruction, KL divergence, and an L2 penalty on the two dense layers of the encoder.

### Compute Infrastructure

#### Hardware

A CPU is enough for inference and for the comparison above. Training uses one GPU.

#### Software

The model needs PyTorch and `transformers`. Converting an original checkpoint and rerunning the comparison also need TensorFlow CPU 2.15.1, which the `vendor` extra installs.

## Citation

```bibtex
@inproceedings{yamaguchi2021canvasvae,
  title={CanvasVAE: Learning to Generate Vector Graphic Documents},
  author={Yamaguchi, Kota},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
  year={2021}
}
```

<!-- --8<-- [end:card] -->
