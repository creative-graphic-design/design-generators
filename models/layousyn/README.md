---
language:
  - en
license: "cc-by-nc-4.0"
library_name: "diffusers"
pipeline_tag: "other"
tags:
  - "layousyn"
  - "layout-generation"
datasets:
  - "GRIT"
  - "COCO-grounded"
model-index:
  - name: "LayouSyn"
    results:
      - task:
          type: "other"
          name: "Layout generation"
        dataset:
          type: "unknown"
          name: "GRIT"
          config: "grounded captions"
          split: "vendor parity fixture"
        metrics:
          - type: "vendor-parity"
            value: "see Parity Results"
            name: "Vendor parity"
---

<!-- --8<-- [start:card] -->

# Model Card for LayouSyn

[![arXiv](https://img.shields.io/static/v1?label=arXiv&message=2505.04718&color=b31b1b&style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.04718)
![venue](https://img.shields.io/static/v1?label=venue&message=ICCV+2025&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=CC-BY-NC-4.0&color=orange&style=flat-square&logo=creativecommons&logoColor=white)
![base](https://img.shields.io/static/v1?label=base&message=diffusers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
![dataset](https://img.shields.io/static/v1?label=dataset&message=GRIT&color=informational&style=flat-square)
![dataset](https://img.shields.io/static/v1?label=dataset&message=COCO-grounded&color=informational&style=flat-square)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=bit-exact&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=not-published&color=orange&style=flat-square&logo=huggingface&logoColor=white)

LayouSyn, introduced in the paper Lay-Your-Scene (ICCV 2025), decides where the objects of a natural scene should go. You give it a caption and a list of objects, and a diffusion transformer returns one box per object. The object names are free text, so you are not limited to a fixed set of classes. This package runs the authors' released weights as a [`🧨diffusers`](https://huggingface.co/docs/diffusers/index) pipeline.

## Model Details

### Model Description

LayouSyn starts from random boxes and refines them over a number of denoising steps, guided by an embedding of the caption and one embedding per object. The aspect ratio of the image is a separate input.

The result has the repository's [common output fields](https://github.com/creative-graphic-design/design-generators/blob/main/docs/conventions.md#public-outputs): normalized center `xywh` boxes, labels, a mask, and `id2label`. Each layout has 60 box slots, and the mask marks the ones that hold your objects.

- **Developed by:** Divyansh Srivastava, Xiang Zhang, He Wen, Chenru Wen, and Zhuowen Tu.
- **Shared by:** creative-graphic-design.
- **Model type:** content-agnostic; task: single-task; conditioning: text.
- **Language(s) (NLP):** English captions and object names.
- **License:** CC-BY-NC-4.0.

### Model Sources

- **Repository:** [Lay-Your-Scene repository](https://github.com/mlpc-ucsd/Lay-Your-Scene)
- **Paper:** [arXiv 2505.04718](https://arxiv.org/abs/2505.04718)
- **Released weights:** [dsrivastavv/Lay-Your-Scene](https://huggingface.co/dsrivastavv/Lay-Your-Scene)

## Supported Checkpoints

The converted weights are not on the Hub yet, so you convert the authors' files yourself. The conversion guide covers the GRIT checkpoint. The other two have not been checked against the original code.

| Checkpoint                       | Hub ID                                                                                                                                    | Status        |
| -------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- | ------------- |
| GRIT                             | [`creative-graphic-design/layousyn-grit`](https://huggingface.co/creative-graphic-design/layousyn-grit)                                   | not-published |
| COCO grounded                    | [`creative-graphic-design/layousyn-coco-grounded`](https://huggingface.co/creative-graphic-design/layousyn-coco-grounded)                 | not-published |
| GRIT fine-tuned on COCO grounded | [`creative-graphic-design/layousyn-grit-ft-coco-grounded`](https://huggingface.co/creative-graphic-design/layousyn-grit-ft-coco-grounded) | not-published |

## Uses

### Direct Use

Use LayouSyn to plan object positions for a described scene, for example before drawing the scene with a box-conditioned image generator.

You need three inputs:

- the caption as `prompt`, together with its T5 embedding (`caption_embeds` and `caption_padding_mask`);
- the objects as `labels`, one name per box, so two dogs need two entries;
- the `aspect_ratio` of the image, which defaults to 1.0.

The pipeline computes the object embeddings itself if you do not pass `concept_embeds`. It does not compute the caption embedding. Only `condition_type="text"` works. Every other condition raises `NotImplementedError`.

### Downstream Use

The boxes can feed an image generator that accepts boxes, or a layout evaluation script.

### Out-of-Scope Use

LayouSyn is trained on natural scenes, not on documents, user interfaces, or posters. It returns boxes, not images. The license does not allow commercial use.

## Bias, Risks, and Limitations

- You must list the objects. The paper uses a language model to find the objects in a caption. This package does not include that step.
- Captions need an external T5 encoder, as described above.
- The boxes follow the objects and photo compositions that are common in the GRIT and COCO training data.

### Recommendations

Check that the boxes agree with words such as "left of" or "on" in your caption before you use them.

## How to Get Started with the Model

Install the package and its shared library:

```bash
pip install \
  "laygen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen" \
  "layousyn @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/layousyn"
```

To run the released model, work from a clone and follow [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layousyn/REPRODUCING.md) up to the conversion step. It writes the converted model to `.cache/layousyn/converted` and the embeddings of a sample caption to `.cache/layousyn/reference`.

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --package layousyn
uv run --package layousyn python
```

This example uses those sample embeddings. It runs a single denoising step to show the interface. Use more steps for a real layout.

```python
import torch

from layousyn import LayouSynPipeline

path = ".cache/layousyn/converted"
# After Hub publication: from_pretrained("creative-graphic-design/layousyn-grit")
pipe = LayouSynPipeline.from_pretrained(path)
pipe.to("cuda")

inputs = torch.load(".cache/layousyn/reference/inputs.pt", map_location="cpu")
out = pipe(
    prompt="a person sitting on a bench",
    labels=[["person", "bench"]],
    caption_embeds=inputs["pipeline_caption_embeds"],
    caption_padding_mask=inputs["pipeline_caption_padding_mask"],
    concept_embeds=inputs["pipeline_concept_embeds"],
    aspect_ratio=inputs["pipeline_aspect_ratio"],
    num_inference_steps=1,
    guidance_scale=2.0,
    generator=torch.Generator(device="cpu").manual_seed(0),
)

print(out.bbox.shape)
print(out.labels.shape)
print(out.id2label)
```

To try the interface without downloading weights, build a tiny untrained model. Its boxes are meaningless.

```python
import torch
from layousyn import LayouSynDiTModel, LayouSynPipeline, LayouSynProcessor, LayouSynScheduler

model = LayouSynDiTModel(
    model_name="DiT-D1-H32-N1",
    max_in_len=2,
    max_y_len=3,
    concept_in_channels=4,
    y_in_channels=4,
)
pipe = LayouSynPipeline(
    model=model,
    scheduler=LayouSynScheduler(num_train_timesteps=100),
    processor=LayouSynProcessor(max_in_len=2, max_y_len=3, concept_in_channels=4, y_in_channels=4),
)
out = pipe(
    labels=[["person", "bench"]],
    caption_embeds=torch.zeros(1, 3, 4),
    caption_padding_mask=torch.tensor([[False, True, True]]),
    concept_embeds=torch.zeros(1, 2, 4),
    num_inference_steps=1,
    guidance_scale=1.0,
    seed=0,
)
print(out.bbox.shape)
```

## Training Details

### Training Data

The authors trained one model on GRIT, one on a grounded version of COCO captions, and one on GRIT followed by COCO. The [original README](https://github.com/mlpc-ucsd/Lay-Your-Scene#training) links the COCO data. Neither dataset is on the organization's Hub.

### Training Procedure

This package has no training code. To train the model, use the original repository.

## Evaluation

### Parity Results

The converted GRIT checkpoint gives exactly the same boxes as the original code for one caption with two objects, seed 0, and 40 denoising steps on one GPU. Layout quality was not measured, and the two other checkpoints were not compared.

| Check                                 | Cases | Criterion          | Result                |
| ------------------------------------- | ----: | ------------------ | --------------------- |
| Noise schedule and selected timesteps |     1 | exact tensor match | pass; largest error 0 |
| Denoiser output                       |     1 | exact tensor match | pass; largest error 0 |
| First sampling step                   |     1 | exact tensor match | pass; largest error 0 |
| Final boxes after 40 steps            |     1 | exact tensor match | pass; largest error 0 |

## Reproducibility

[REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layousyn/REPRODUCING.md) has the commands to download and convert the released weights, load them, and repeat this comparison on one GPU.

## License

The package code is Apache-2.0. The original Lay-Your-Scene code is CC BY-NC 4.0, and converted weights must keep the non-commercial notice.

## Citation

```bibtex
@misc{srivastava2025layyourscene,
  title = {Lay-Your-Scene: Natural Scene Layout Generation with Diffusion Transformers},
  author = {Divyansh Srivastava and Xiang Zhang and He Wen and Chenru Wen and Zhuowen Tu},
  year = {2025},
  eprint = {2505.04718},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = "https://arxiv.org/abs/2505.04718"
}
```

<!-- --8<-- [end:card] -->
