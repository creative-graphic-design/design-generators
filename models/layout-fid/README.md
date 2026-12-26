---
language:
  - en
license: "apache-2.0"
library_name: "transformers"
pipeline_tag: "other"
tags:
  - "layout-fid"
  - "layout-generation"
  - "layout-evaluation"
datasets:
  - "creative-graphic-design/Rico"
  - "creative-graphic-design/PubLayNet"
model-index:
  - name: "Layout FID"
    results:
      - task:
          type: "other"
          name: "Layout evaluation"
        dataset:
          type: "creative-graphic-design/Rico"
          name: "RICO25"
          config: "ui-screenshots-and-hierarchies-with-semantic-annotations"
          split: "test"
        metrics:
          - type: "vendor-parity"
            value: "see Parity Results"
            name: "Vendor parity"
---

<!-- --8<-- [start:card] -->

# Model Card for Layout FID

[![arXiv](https://img.shields.io/static/v1?label=arXiv&message=2108.00871&color=b31b1b&style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2108.00871)
![venue](https://img.shields.io/static/v1?label=venue&message=ACM+MM+2021&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=Apache-2.0&color=green&style=flat-square&logo=apache&logoColor=white)
![base](https://img.shields.io/static/v1?label=base&message=transformers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=RICO25&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/Rico)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=PubLayNet&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/PubLayNet)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=tolerance-verified&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=not-published&color=orange&style=flat-square&logo=huggingface&logoColor=white)

Layout FID (FIDNet/LayoutNet) scores generated 2D layouts by how closely they resemble real ones. A neural network turns each layout into a feature vector, and the score is the Fréchet Inception Distance (FID) between the vectors of your layouts and those of a real dataset. Lower is better. This package offers the evaluator in the style of [`🤗transformers`](https://huggingface.co/docs/transformers/index).

## Model Details

### Model Description

The evaluator is a small Transformer that reads the boxes and labels of a layout and returns 256 numbers that describe it. It does not look at rendered images.

Each converted checkpoint also contains the mean and covariance of these features for the real validation and test layouts, so you do not need the dataset to compute a score. Input boxes are center `xywh` values between 0 and 1 by default.

- **Developed by:** Kotaro Kikuchi, Edgar Simo-Serra, Mayu Otani, and Kota Yamaguchi.
- **Converted and maintained by:** creative-graphic-design.
- **Shared by:** creative-graphic-design.
- **Model type:** content-agnostic; task: evaluation; conditioning: evaluation.
- **Language(s) (NLP):** not applicable.
- **License:** Apache-2.0 for repository code.

### Model Sources

- **Paper:** [Constrained Graphic Layout Generation via Latent Optimization](https://arxiv.org/abs/2108.00871)
- **Repository:** [LayoutFlow](https://github.com/julianguerreiro/LayoutFlow), the source of the weights and statistics converted here
- **Planned sources:** [LayoutDM](https://github.com/CyberAgentAILab/layout-dm) and [RALF](https://github.com/CyberAgentAILab/RALF)

## Supported Checkpoints

| Checkpoint                     | Hub ID                                                    | Status                     |
| ------------------------------ | --------------------------------------------------------- | -------------------------- |
| RICO25 LayoutFlow LayoutNet    | `creative-graphic-design/layout-fid-rico25-layoutflow`    | not-published              |
| PubLayNet LayoutFlow LayoutNet | `creative-graphic-design/layout-fid-publaynet-layoutflow` | not-published              |
| RICO25 LayoutDM FIDNetV3       | `creative-graphic-design/layout-fid-rico25-layoutdm`      | Planned; not yet converted |
| PubLayNet LayoutDM FIDNetV3    | `creative-graphic-design/layout-fid-publaynet-layoutdm`   | Planned; not yet converted |
| PKU10 RALF FIDNetV3            | `creative-graphic-design/layout-fid-pku10-ralf`           | Planned; not yet converted |
| CGL RALF FIDNetV3              | `creative-graphic-design/layout-fid-cgl-ralf`             | Planned; not yet converted |

The last part of the name says which project released the evaluator weights. It does not limit which generator you can score: `layout-fid-rico25-layoutflow` works for RICO25 layouts from any model.

## Uses

### Direct Use

Use Layout FID to score a set of generated RICO25 or PubLayNet layouts against the real test layouts, for example to compare two generators on the same dataset.

### Downstream Use

`LayoutFIDEvaluator` can also be called during training, or in steps: `extract_features` returns the feature vectors and `compute_statistics` returns their mean and covariance. `layout_fid.metrics` has functions for the Alignment, Overlap and IoU metrics, which need no weights.

### Out-of-Scope Use

- Do not compare scores from evaluators released by different projects. Their networks and conventions differ, so the numbers are on different scales.
- Do not score layouts from other datasets. Each evaluator only knows the labels and typical layouts of its own dataset.
- The score describes a set of layouts. It cannot rate a single one.

## Bias, Risks, and Limitations

- `compute_fid` needs the evaluator loaded from a folder on your computer. Reference statistics are not read from a Hub ID, so it raises `ValueError` there.
- `compute_fid` needs at least two layouts and raises `ValueError` for one. A meaningful score needs many more.
- Only the first 20 elements of a layout are used. The rest are dropped without a warning.
- Label ids must follow the evaluator's own order. Ids in another order give a wrong score without an error, unless you also pass `id2label`, which is checked.
- A good score means that the layouts look typical for the dataset. It does not show that each one is usable.

### Recommendations

Pass `id2label` with your layouts, and set `reference_split="test"` explicitly. Report the evaluator checkpoint, dataset and split with every score, as well as `label_id_offset` if you changed it from 0.

## How to Get Started with the Model

Install the package with the shared `laygen` library:

```bash
pip install \
  "laygen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen" \
  "layout-fid @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/layout-fid"
```

The converted weights are not on the Hub yet. To create them, clone the repository and follow [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-fid/REPRODUCING.md) through its conversion step, which writes `.cache/layout-fid/converted/layout-fid-rico25-layoutflow` and `.cache/layout-fid/converted/layout-fid-publaynet-layoutflow`. A GPU is not needed.

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --package layout-fid
uv run --package layout-fid python
```

Then score a set of layouts. This example uses two, which is enough to run but too few for a meaningful score:

```python
from layout_fid import LayoutFIDEvaluator

path = ".cache/layout-fid/converted/layout-fid-rico25-layoutflow"
# After Hub publication: from_pretrained("creative-graphic-design/layout-fid-rico25-layoutflow")
evaluator = LayoutFIDEvaluator.from_pretrained(path)

fid = evaluator.compute_fid(
    bbox=[
        [[0.5, 0.5, 0.2, 0.2], [0.25, 0.25, 0.1, 0.1]],
        [[0.5, 0.05, 1.0, 0.1], [0.5, 0.5, 0.8, 0.6]],
    ],
    labels=[[0, 1], [2, 3]],
    mask=[[True, True], [True, True]],
    reference_split="test",
)
print(fid)
```

`fid` is a single number. Keep the local path for `compute_fid`: with a Hub ID, the reference statistics are not loaded and the call fails. If your layouts come from a pipeline in this repository, pass its output as `layouts=out` instead of the separate tensors.

## Training Details

### Training Data

| Dataset   | Dataset ID                                                                                               | Notes                                                             |
| --------- | -------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| RICO25    | [`creative-graphic-design/Rico`](https://huggingface.co/datasets/creative-graphic-design/Rico)           | config `ui-screenshots-and-hierarchies-with-semantic-annotations` |
| PubLayNet | [`creative-graphic-design/PubLayNet`](https://huggingface.co/datasets/creative-graphic-design/PubLayNet) | default config                                                    |

### Training Procedure

The weights and the statistics of the real layouts are the ones released with LayoutFlow. This package has no training code.

## Evaluation

The converted evaluators return the same features as the original LayoutFlow code, with no difference on the layouts compared. The distance calculation agrees with the `pytorch-fid` library within 5e-5.

### Parity Results

Features were compared on one small batch of made-up layouts per dataset, with `atol=1e-6` and `rtol=1e-5`.

| Dataset   | Largest feature difference | Validation statistics | FID of real test against real validation layouts |
| --------- | -------------------------: | --------------------- | -----------------------------------------------: |
| RICO25    |                          0 | identical             |                                     2.0987218740 |
| PubLayNet |                          0 | identical             |                                     8.1038132169 |

The last column shows how far apart two sets of real layouts are with this evaluator. The two datasets are on different scales, so do not compare scores between them.

## Reproducibility

[REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-fid/REPRODUCING.md) has the commands to convert the evaluators and compare them with the original code.

## License

This package's code is licensed under Apache-2.0. The original LayoutFlow repository is licensed under MIT; LayoutDM and RALF are licensed under Apache-2.0.

## Citation

```bibtex
@inproceedings{Kikuchi2021,
    title = {Constrained Graphic Layout Generation via Latent Optimization},
    author = {Kotaro Kikuchi and Edgar Simo-Serra and Mayu Otani and Kota Yamaguchi},
    booktitle = {ACM International Conference on Multimedia},
    series = {MM '21},
    year = {2021},
    pages = {88--96},
    doi = {10.1145/3474085.3475497}
}
```

<!-- --8<-- [end:card] -->
