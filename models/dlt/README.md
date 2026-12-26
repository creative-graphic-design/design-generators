---
language:
  - en
license: "apache-2.0"
library_name: "diffusers"
pipeline_tag: "other"
tags:
  - "dlt"
  - "layout-generation"
datasets:
  - "creative-graphic-design/PubLayNet"
  - "RICO13"
  - "creative-graphic-design/magazine"
model-index:
  - name: "DLT"
    results:
      - task:
          type: "other"
          name: "Layout generation"
        dataset:
          type: "creative-graphic-design/PubLayNet"
          name: "PubLayNet"
          split: "training reproduction fixture"
        metrics:
          - type: "training-reproduction"
            value: "see Parity Results"
            name: "Training reproduction"
---

<!-- --8<-- [start:card] -->

# Model Card for DLT

[![arXiv](https://img.shields.io/static/v1?label=arXiv&message=2303.03755&color=b31b1b&style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2303.03755)
![venue](https://img.shields.io/static/v1?label=venue&message=ICCV+2023&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=Apache-2.0&color=green&style=flat-square&logo=apache&logoColor=white)
![base](https://img.shields.io/static/v1?label=base&message=diffusers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=PubLayNet&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/PubLayNet)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=RICO13&color=informational&style=flat-square)](https://huggingface.co/datasets/creative-graphic-design/Rico)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=Magazine&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/magazine)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=practical-reproduction&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=not-published&color=orange&style=flat-square&logo=huggingface&logoColor=white)

DLT (Diffusion Layout Transformer) generates document and screen layouts. It produces element boxes and element types together, and you can fix the types, or the types and sizes, in advance. This package offers it as a [`🧨diffusers`](https://huggingface.co/docs/diffusers/index)-style pipeline.

The authors have not released trained weights, and none are on the Hub yet. To use the pipeline today, you need a model that you trained with the original code.

## Model Details

### Model Description

DLT is a diffusion transformer that removes noise from a layout step by step. It treats boxes as continuous values and element types as discrete tokens, and refines both at the same time.

The output has 9 element slots for PubLayNet and RICO13: boxes (`bbox`), integer labels (`labels`), a flag that marks the slots in use (`mask`), and the label names (`id2label`). Boxes are center `xywh` values between 0 and 1. Unused slots have label 0, which is also the first real label, so always use `mask` to skip them.

- **Developed by:** Elad Levi, Eli Brosh, Mykola Mykhailych, and Meir Perez.
- **Shared by:** creative-graphic-design.
- **Model type:** content-agnostic; task: task-agnostic; conditioning: unconditional, label, label_size.
- **Language(s) (NLP):** not applicable.
- **License:** Apache-2.0.

### Model Sources

- **Repository:** [DLT repository](https://github.com/wix-incubator/DLT)
- **Paper:** [DLT: Conditioned layout generation with Joint Discrete-Continuous Diffusion Layout Transformer](https://arxiv.org/abs/2303.03755)

## Supported Checkpoints

| Checkpoint | Hub ID                                  | Status        |
| ---------- | --------------------------------------- | ------------- |
| PubLayNet  | `creative-graphic-design/dlt-publaynet` | not-published |
| RICO13     | `creative-graphic-design/dlt-rico13`    | not-published |
| Magazine   | `creative-graphic-design/dlt-magazine`  | not-published |

## Uses

### Direct Use

Use DLT to sample layouts of document pages (PubLayNet) or mobile app screens (RICO13). `condition_type` sets what you fix in advance:

| `condition_type` | Name in the original code | Inputs                  | What stays fixed            |
| ---------------- | ------------------------- | ----------------------- | --------------------------- |
| `unconditional`  | `all`                     | optional `num_elements` | nothing                     |
| `label`          | `whole_box`               | `labels`, `bbox`        | element types               |
| `label_size`     | `loc`                     | `labels`, `bbox`        | element types and box sizes |

The `label` and `label_size` modes raise an error without `bbox`, but they do not use all of it. `label` ignores the box values, so any values of the right shape work. `label_size` uses only the widths and heights.

Layouts are sampled at random. Set `seed` to get the same layout again.

### Downstream Use

The boxes can be rendered as page or screen mockups, or used to compare layout generation models.

### Out-of-Scope Use

DLT does not look at images or read text, so it cannot place elements around the content of a poster or photo.

## Bias, Risks, and Limitations

- There is no ready-to-use checkpoint.
- Keep the default of 100 steps. A smaller `num_inference_steps` does not spread the steps over the noise levels. It leaves out the noisiest ones, although generation still starts from pure noise.
- The model does not choose the number of elements. If you do not set `num_elements`, every layout made without conditions gets 9.
- A checkpoint trained with this package cannot be converted for the pipeline yet. The conversion script reads only the format that the original code saves.
- On PubLayNet, models trained with this package differed from each other more than models trained with the original code. FID, the distance between generated and real layouts, changed by 17% to 46% between training seeds, against 2% to 4%. There were three training runs per version. The runs of this package come from a separate series whose settings are not recorded, so this may not fully apply to the current config.
- Training on Magazine is not supported yet. The package cannot handle its polygon shapes or its missing validation split.
- RICO13 uses 13 of the element types in RICO. Other types cannot be generated.
- For RICO13, the names in `id2label` do not match the original code. For example, label 0 is Toolbar in the original code, but `id2label` calls it Text. [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/dlt/TRAINING.md#data) lists the correct names.

### Recommendations

Compare several samples with different `seed` values, and check them for overlapping elements before you use them.

## How to Get Started with the Model

To use the package in your own project, install it with the shared `laygen` library:

```bash
pip install \
  "laygen @ https://github.com/creative-graphic-design/design-generators/archive/main.zip#subdirectory=lib/laygen" \
  "dlt @ https://github.com/creative-graphic-design/design-generators/archive/main.zip#subdirectory=models/dlt"
```

You also need a converted model. Clone the repository and follow [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/dlt/REPRODUCING.md) to convert a PubLayNet model that you trained with the original code. The result is in `.cache/dlt/converted/publaynet`.

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --package dlt
uv run --package dlt python
```

In Python, load the converted model and sample a layout:

```python
from dlt import DLTPipeline

# After Hub publication: from_pretrained("creative-graphic-design/dlt-publaynet")
pipe = DLTPipeline.from_pretrained(".cache/dlt/converted/publaynet")
out = pipe(batch_size=1, condition_type="unconditional", seed=0)
print(out.bbox.shape, out.labels.shape, out.mask.shape)
```

`out.bbox` has shape `(1, 9, 4)`. Skip the slots where `out.mask` is `False`.

## Training Details

### Training Data

| Dataset   | Dataset ID                                                                                                                                                               | Notes                                |
| --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------ |
| PubLayNet | [`creative-graphic-design/PubLayNet`](https://huggingface.co/datasets/creative-graphic-design/PubLayNet)                                                                 | Document pages, 5 element types      |
| RICO13    | [`creative-graphic-design/Rico`](https://huggingface.co/datasets/creative-graphic-design/Rico), configuration `ui-screenshots-and-hierarchies-with-semantic-annotations` | Mobile app screens, 13 element types |
| Magazine  | [`creative-graphic-design/magazine`](https://huggingface.co/datasets/creative-graphic-design/magazine)                                                                   | Not supported yet                    |

### Training Procedure

This package can train DLT on PubLayNet and RICO13. Each comparison with the original code uses one model per version, trained for 800 epochs. On PubLayNet, the model trained here is worse: FID is 4.4% higher, and elements overlap 10% more. On RICO13, FID is almost the same (3.48 against 3.49). Another model trained here may score much worse on PubLayNet; see [Limitations](#bias-risks-and-limitations). [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/dlt/TRAINING.md) has the commands and full results.

## Evaluation

### Parity Results

Each number compares a model trained with this package to one trained with the original code. The two models have different weights, so this is a practical training reproduction and the scores cannot match exactly. No pass threshold was recorded before the runs. FID is the distance between generated and real layouts, and the validation loss is the training loss on layouts not used for training. Lower is better for both. Values are rounded means and standard deviations over three evaluation seeds.

| Dataset   | Trained with  |         FID | Validation loss |
| --------- | ------------- | ----------: | --------------: |
| PubLayNet | original code | 2.38 ± 0.05 |   1.807 ± 0.023 |
| PubLayNet | this package  | 2.49 ± 0.05 |   1.807 ± 0.022 |
| RICO13    | original code | 3.49 ± 0.11 |   1.811 ± 0.044 |
| RICO13    | this package  | 3.48 ± 0.15 |   1.806 ± 0.040 |

The ranges on RICO13 overlap. On PubLayNet, this package has a higher FID with each of the three evaluation seeds. With the same RICO13 weights, this package and the original code get exactly the same scores.

## Reproducibility

[REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/dlt/REPRODUCING.md) converts and loads a trained PubLayNet model. It then checks that a new model has the same structure and starting weights as in the original code, and that one forward pass gives the same loss. It does not reproduce the scores above.

## License

The original DLT implementation is Apache-2.0. This converted package is Apache-2.0.

## Citation

```bibtex
@inproceedings{levi2023dlt,
  title = {DLT: Conditioned layout generation with Joint Discrete-Continuous Diffusion Layout Transformer},
  author = {Levi, Elad and Brosh, Eli and Mykhailych, Mykola and Perez, Meir},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision},
  year = {2023}
}
```

<!-- --8<-- [end:card] -->
