---
language:
  - en
license: "mit"
library_name: "transformers"
pipeline_tag: "other"
tags:
  - "layoutformerpp"
  - "layout-generation"
datasets:
  - "creative-graphic-design/Rico"
  - "creative-graphic-design/PubLayNet"
model-index:
  - name: "LayoutFormer++"
    results:
      - task:
          type: "other"
          name: "Layout generation"
        dataset:
          type: "creative-graphic-design/Rico"
          name: "RICO25"
          config: "ui-screenshots-and-hierarchies-with-semantic-annotations"
          split: "vendor parity fixture"
        metrics:
          - type: "vendor-parity"
            value: "see Parity Results"
            name: "Vendor parity"
---

<!-- --8<-- [start:card] -->

# Model Card for LayoutFormer++

[![arXiv](https://img.shields.io/static/v1?label=arXiv&message=2208.08037&color=b31b1b&style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2208.08037)
![venue](https://img.shields.io/static/v1?label=venue&message=CVPR+2023&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=MIT&color=green&style=flat-square&logo=opensourceinitiative&logoColor=white)
![base](https://img.shields.io/static/v1?label=base&message=transformers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=RICO25&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/Rico)
[![dataset](https://img.shields.io/static/v1?label=dataset&message=PubLayNet&color=informational&style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/creative-graphic-design/PubLayNet)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=bit-exact&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=not-published&color=orange&style=flat-square&logo=huggingface&logoColor=white)

LayoutFormer++ (CVPR 2023) generates mobile UI and document layouts from the constraints you give it: element types, sizes, relations between elements, or a partial or noisy layout. It can also generate without any constraint. This package offers it as a [`🤗transformers`](https://huggingface.co/docs/transformers/index)-style pipeline.

## Model Details

### Model Description

LayoutFormer++ is an encoder-decoder Transformer that treats a layout as a sequence of tokens. The encoder reads the constraints as text-like tokens. The decoder writes one element at a time: its label, then its left, top, width and height on a 128x128 grid. For the label, label-size, relation and refinement tasks, decoding only allows tokens that fit the constraints. By default, the first three of these also step back and try again when no likely token fits.

The output holds boxes (`bbox`), integer labels (`labels`), a flag that marks the valid entries (`mask`), and the label names (`id2label`). Boxes are center `xywh` values between 0 and 1.

- **Developed by:** Zhaoyun Jiang et al.
- **Shared by:** creative-graphic-design.
- **Model type:** content-agnostic; task: task-aware; conditioning: unconditional, label, label_size, completion, refinement, relation.
- **Language(s) (NLP):** not applicable.
- **License:** MIT.

### Model Sources

- **Repository:** [Microsoft LayoutGeneration LayoutFormer++](https://github.com/microsoft/LayoutGeneration/tree/main/LayoutFormer%2B%2B)
- **Paper:** [arXiv 2208.08037](https://arxiv.org/abs/2208.08037)
- **Released weights:** [jzy124/LayoutFormer](https://huggingface.co/jzy124/LayoutFormer)

## Supported Checkpoints

There is one checkpoint for each dataset and task. Use each checkpoint only for its own task.

| Checkpoint              | Hub ID                                                                                                                                                    | Status        |
| ----------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------- |
| RICO25 label            | [`creative-graphic-design/layoutformerpp-rico25-label`](https://huggingface.co/creative-graphic-design/layoutformerpp-rico25-label)                       | not-published |
| RICO25 label-size       | [`creative-graphic-design/layoutformerpp-rico25-label-size`](https://huggingface.co/creative-graphic-design/layoutformerpp-rico25-label-size)             | not-published |
| RICO25 relation         | [`creative-graphic-design/layoutformerpp-rico25-relation`](https://huggingface.co/creative-graphic-design/layoutformerpp-rico25-relation)                 | not-published |
| RICO25 refinement       | [`creative-graphic-design/layoutformerpp-rico25-refinement`](https://huggingface.co/creative-graphic-design/layoutformerpp-rico25-refinement)             | not-published |
| RICO25 completion       | [`creative-graphic-design/layoutformerpp-rico25-completion`](https://huggingface.co/creative-graphic-design/layoutformerpp-rico25-completion)             | not-published |
| RICO25 unconditional    | [`creative-graphic-design/layoutformerpp-rico25-unconditional`](https://huggingface.co/creative-graphic-design/layoutformerpp-rico25-unconditional)       | not-published |
| PubLayNet label         | [`creative-graphic-design/layoutformerpp-publaynet-label`](https://huggingface.co/creative-graphic-design/layoutformerpp-publaynet-label)                 | not-published |
| PubLayNet label-size    | [`creative-graphic-design/layoutformerpp-publaynet-label-size`](https://huggingface.co/creative-graphic-design/layoutformerpp-publaynet-label-size)       | not-published |
| PubLayNet relation      | [`creative-graphic-design/layoutformerpp-publaynet-relation`](https://huggingface.co/creative-graphic-design/layoutformerpp-publaynet-relation)           | not-published |
| PubLayNet refinement    | [`creative-graphic-design/layoutformerpp-publaynet-refinement`](https://huggingface.co/creative-graphic-design/layoutformerpp-publaynet-refinement)       | not-published |
| PubLayNet completion    | [`creative-graphic-design/layoutformerpp-publaynet-completion`](https://huggingface.co/creative-graphic-design/layoutformerpp-publaynet-completion)       | not-published |
| PubLayNet unconditional | [`creative-graphic-design/layoutformerpp-publaynet-unconditional`](https://huggingface.co/creative-graphic-design/layoutformerpp-publaynet-unconditional) | not-published |

## Uses

### Direct Use

Pick the checkpoint for your dataset (RICO25 for mobile UI screens, PubLayNet for document pages) and your task, then call the pipeline with that task's `condition_type`.

| `condition_type` | What you pass                         | What you get                            |
| ---------------- | ------------------------------------- | --------------------------------------- |
| `unconditional`  | nothing                               | a new layout                            |
| `label`          | `labels`                              | boxes for those elements                |
| `label_size`     | `labels` and `bbox`                   | positions for elements of those sizes   |
| `relation`       | `labels` and `relations`              | boxes that aim to satisfy the relations |
| `completion`     | `labels` and `bbox` of a few elements | a full layout based on those elements   |
| `refinement`     | `labels` and `bbox` of a noisy layout | a cleaned-up version of the layout      |

`labels` is one list per layout, such as `labels=[["Text", "Image"]]`. If you pass more than one list, also set `batch_size` to their number. It is 1 by default, and the pipeline then uses only the first list, without a warning. `bbox` has one box per label. Boxes are normalized by default. For pixel boxes, pass `normalized=False` and `canvas_size=(width, height)`. `num_elements`, `num_inference_steps` and `return_intermediates` are accepted but have no effect.

Each relation is a tuple `(source_label, source_index, target_label, target_index, relation_type)`. It describes the target compared with the source, for example "the target is above the source".

- Labels in a relation are the checkpoint's own ids, which start at 1. They are not the zero-based ids in the output. `layoutformerpp.labels.RICO25_LABEL_TRANSLATION.public_to_sequence` and `PUBLAYNET_LABEL_TRANSLATION` hold the mapping.
- An index counts elements with the same label, starting at 1.
- Relation types are 0 smaller, 1 equal size, 2 larger, 3 top, 4 center, 5 bottom, 6 left and 7 right.
- A source label of `0` means the canvas. `(0, 1, 1, 1, 3)` places the first element with label id 1 at the top of the canvas. With the canvas, only types 1, 3, 4 and 5 restrict the result. The other types are accepted without an error, but no rule enforces them.
- The source element must come before the target in `labels`.

### Downstream Use

The boxes and labels can be drawn as wireframes, used to place real UI or document content, or used as a baseline when evaluating other layout models.

### Out-of-Scope Use

LayoutFormer++ sees only boxes and labels. It cannot place elements around the content of a background image, read a text prompt, or produce rendered pixels.

## Bias, Risks, and Limitations

- `completion` does not force the given elements to stay unchanged. Compare the result with your input if you need them exactly.
- Relations are not guaranteed. In models trained with this package, about 15% of the requested relations on RICO25 and 5% on PubLayNet were not met.
- In label, label-size and relation batches larger than one, the layouts affect each other. When decoding steps back, it cuts every layout in the batch to the same length.
- Elements whose label is not recognized are dropped, with a warning. The original code keeps them with an error label, so element counts and scores can differ from it.
- A box can extend past the edge of the canvas, because position and size are predicted separately.
- Training used layouts of at most 20 elements. The element types and typical arrangements are those of RICO25 and PubLayNet.

### Recommendations

Generate label, label-size and relation layouts one at a time. Check the relations you need in the result.

Every task except `refinement` samples by default, so repeated calls can give different layouts. Pass `seed` to get the same layout again, or `do_sample=False` to always take the most likely token. For varied `refinement` results, pass `do_sample=True`.

## How to Get Started with the Model

Install the package with the shared `laygen` library:

```bash
pip install \
  "laygen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen" \
  "layoutformerpp @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/layoutformerpp"
```

The converted weights are not on the Hub yet. To create them, clone the repository and follow [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layoutformerpp/REPRODUCING.md) through its conversion step. The RICO25 label checkpoint is then in `.cache/layoutformerpp/converted/rico_gen_t`.

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --package layoutformerpp
uv run --package layoutformerpp python
```

Then generate a mobile UI layout with one text element and one image:

```python
from layoutformerpp import LayoutFormerPPPipeline

path = ".cache/layoutformerpp/converted/rico_gen_t"
# After Hub publication: from_pretrained("creative-graphic-design/layoutformerpp-rico25-label")
pipe = LayoutFormerPPPipeline.from_pretrained(path)
out = pipe(condition_type="label", labels=[["Text", "Image"]], max_length=16)

print(out.bbox)
print(out.labels)
print(out.id2label)
```

`max_length` counts output tokens. Leave it out for longer layouts.

## Training Details

### Training Data

| Dataset   | Dataset ID                                                                                               | Notes                                                             |
| --------- | -------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| RICO25    | [`creative-graphic-design/Rico`](https://huggingface.co/datasets/creative-graphic-design/Rico)           | config `ui-screenshots-and-hierarchies-with-semantic-annotations` |
| PubLayNet | [`creative-graphic-design/PubLayNet`](https://huggingface.co/datasets/creative-graphic-design/PubLayNet) | default config                                                    |

### Training Procedure

The authors trained the released checkpoints. This package can also train all six tasks on both datasets.

We trained every dataset and task with the original code and with this package, using three seeds each, or four for PubLayNet label and label-size. For every test metric, the range of scores from this package overlaps the range from the original code. With three seeds, one metric in each of those two PubLayNet tasks did not overlap, so we added the fourth seed under a rule fixed beforehand. The runs are not identical, because the original code does not fix the seed of its initial weights. [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layoutformerpp/TRAINING.md) has the commands and scores.

## Evaluation

The converted checkpoints behave exactly like the original ones in our tests: same input tokens, same output scores and same generated tokens. These tests use one fixed two-element input per checkpoint and generate at most 12 tokens.

We also compared the two codes on the full test sets of RICO25 and PubLayNet, with one checkpoint per task. All predicted layouts were identical. For PubLayNet we used the authors' released checkpoints. For RICO25 we used checkpoints that we trained with the original code.

The scores of the released PubLayNet checkpoints are in [TRAINING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layoutformerpp/TRAINING.md#same-checkpoint-through-both-evaluation-paths). We did not score the released RICO25 checkpoints; see the paper.

### Parity Results

The table compares each converted checkpoint with the original code. "Score difference" is the largest absolute difference between the raw output scores. Constrained decoding was compared separately for the label and label-size tasks. In total, 28 comparisons passed.

| Dataset   | Task (original name)   | Vocabulary | Input tokens | Score difference | Generated tokens            |
| --------- | ---------------------- | ---------- | ------------ | ---------------: | --------------------------- |
| RICO25    | label (`gen_t`)        | published  | identical    |              0.0 | identical, also constrained |
| RICO25    | label-size (`gen_ts`)  | rebuilt    | identical    |              0.0 | identical, also constrained |
| RICO25    | relation (`gen_r`)     | published  | identical    |              0.0 | identical, unconstrained    |
| RICO25    | refinement             | rebuilt    | identical    |              0.0 | identical                   |
| RICO25    | completion             | rebuilt    | identical    |              0.0 | identical                   |
| RICO25    | unconditional (`ugen`) | rebuilt    | identical    |              0.0 | identical                   |
| PubLayNet | label (`gen_t`)        | published  | identical    |              0.0 | identical, also constrained |
| PubLayNet | label-size (`gen_ts`)  | rebuilt    | identical    |              0.0 | identical, also constrained |
| PubLayNet | relation (`gen_r`)     | published  | identical    |              0.0 | identical, unconstrained    |
| PubLayNet | refinement             | rebuilt    | identical    |              0.0 | identical                   |
| PubLayNet | completion             | rebuilt    | identical    |              0.0 | identical                   |
| PubLayNet | unconditional (`ugen`) | rebuilt    | identical    |              0.0 | identical                   |

"Rebuilt" means that the comparison built the vocabulary from the dataset labels, because it had no vocabulary file for that task. The authors' repository has files for all PubLayNet tasks, and for the rebuilt ones the contents are identical.

## Reproducibility

[REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/layoutformerpp/REPRODUCING.md) has the commands to download and convert the checkpoints and compare them with the original code.

## License

This package's code is licensed under Apache-2.0. The original Microsoft LayoutGeneration repository is licensed under MIT.

## Citation

```bibtex
@inproceedings{jiang2023layoutformerpp,
  title = {LayoutFormer++: Conditional Graphic Layout Generation via Constraint Serialization and Decoding Space Restriction},
  author = {Jiang, Zhaoyun and Guo, Jiaqi and Sun, Shizhao and Deng, Huayu and Wu, Zhongkai and Mijovic, Vuksan and Yang, Zijiang James and Lou, Jian-Guang and Zhang, Dongmei},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year = {2023}
}
```

<!-- --8<-- [end:card] -->
