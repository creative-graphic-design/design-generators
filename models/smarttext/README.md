---
language:
  - en
license: "other"
license_name: "upstream-license-review-needed"
license_link: "https://github.com/intchous/SmartText"
library_name: "transformers"
pipeline_tag: "other"
tags:
  - "smarttext"
  - "text-placement"
  - "poster-generation"
  - "content-image"
  - "layout-generation"
datasets:
  - "smarttext-demo"
model-index:
  - name: "SmartText"
    results:
      - task:
          type: "other"
          name: "Content-aware text placement"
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

# Model Card for SmartText

[![paper](https://img.shields.io/static/v1?label=paper&message=IEEE+TMM+2021&color=blue&style=flat-square)](https://ieeexplore.ieee.org/document/9520053)
![venue](https://img.shields.io/static/v1?label=venue&message=IEEE+TMM+2021&color=purple&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=review-needed&color=yellow&style=flat-square)
![base](https://img.shields.io/static/v1?label=base&message=transformers&color=blue&style=flat-square&logo=huggingface&logoColor=white)
![dataset](https://img.shields.io/static/v1?label=dataset&message=SmartText+demo&color=informational&style=flat-square)
![vendor-parity](https://img.shields.io/static/v1?label=vendor-parity&message=bit-exact&color=success&style=flat-square)
![hub](https://img.shields.io/static/v1?label=hub&message=not-published&color=orange&style=flat-square&logo=huggingface&logoColor=white)

SmartText (IEEE TMM 2021) finds good places for a block of text on a photo. It looks for calm areas of the image, tries many positions and font sizes there, and ranks them with a learned score for visual quality. It returns the best three boxes by default.

This package runs the authors' released models with [`🤗transformers`](https://huggingface.co/docs/transformers/index).

## Model Details

### Model Description

SmartText works in three steps:

1. A BASNet model marks the parts of the image that draw attention.
2. A search without learned weights proposes text boxes that avoid those parts.
3. A ShuffleNetV2 model scores each proposal.

The result has the repository's [common output fields](https://github.com/creative-graphic-design/design-generators/blob/main/docs/conventions.md#public-outputs): normalized center `xywh` boxes, labels, a mask, and `id2label`. Here the boxes are alternatives for the same text, sorted from best to worst, and `scores` holds their ratings. The only label is `text`.

- **Developed by:** Chenhui Li, Peiying Zhang, and Changbo Wang.
- **Shared by:** creative-graphic-design.
- **Model type:** content-aware; task: single-task; conditioning: none.
- **Language(s) (NLP):** not applicable; the text is only measured, not read.
- **License:** unclear for the original code and the weights.

### Model Sources

- **Repository:** [SmartText repository](https://github.com/intchous/SmartText)
- **Paper:** [Harmonious Textual Layout Generation over Natural Images via Deep Aesthetics Learning](https://ieeexplore.ieee.org/document/9520053)

## Supported Checkpoints

The converted weights are not on the Hub yet, so you convert the authors' files yourself.

| Checkpoint                           | Hub ID                                  | Status        |
| ------------------------------------ | --------------------------------------- | ------------- |
| SMT scoring model and BASNet, joined | `creative-graphic-design/smarttext-smt` | not-published |

## Uses

### Direct Use

Use the pipeline to place one text block, such as a title and a subtitle, on a photo. Pass the image, the text, and the font you plan to use, because the font decides how much space the text needs.

- Set `candi_res` to change how many boxes you get.
- Set `return_text_lines=True` to get one box per line of the best placement.
- Read `intermediates` in the result for a suggested text color (`text_color`) and all proposed boxes (`candidates`).
- Set `return_intermediates=True` to add the saliency map, the boxes given to the scoring model, and the prompt text.

### Downstream Use

The boxes can feed a tool that draws the text, or a comparison of text placements.

### Out-of-Scope Use

SmartText always needs an image, and only `condition_type="content_image"` works. It places one text block and not a full layout with several elements. It returns boxes and does not draw the text.

## Bias, Risks, and Limitations

- Each call handles one image.
- The text block must be smaller than the image and cover between 1/17 and 1/7 of its area at one of the font sizes that the package tries. Otherwise the call fails with a PyTorch error about the kernel size (`Kernel size can't be greater than actual input size`). A long single line is often too flat for this rule, even in a larger image. Split the text into several lines or shorten it.
- `labels`, `bbox`, `mask`, and `num_elements` are accepted but ignored.
- The original code uses its own CUDA extensions to read image regions. They do not build with current PyTorch, so this package has a PyTorch version of the same formulas. It has not been compared with the compiled extensions.
- The score reflects the taste of the people who rated the authors' training images.

### Recommendations

Look at all returned boxes, not only the first. Check that the text is easy to read on the image.

## How to Get Started with the Model

Install the package and the two packages it needs from this repository:

```bash
pip install \
  "basnet @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/basnet" \
  "laygen @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/laygen" \
  "smarttext @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=models/smarttext"
```

To get the weights, work from a clone and follow [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/smarttext/REPRODUCING.md) up to the conversion step. It writes the model to `.cache/smarttext/converted/smarttext-smt`.

```bash
git clone https://github.com/creative-graphic-design/design-generators.git
cd design-generators
uv sync --package smarttext
git submodule update --init vendor/smarttext
uv run --package smarttext python
```

Then load the model and place a two-line text on one of the authors' demo images. The submodule also has their demo font.

```python
from pathlib import Path

from PIL import Image

from smarttext import SmartTextPipeline

path = ".cache/smarttext/converted/smarttext-smt"
# After Hub publication: from_pretrained("creative-graphic-design/smarttext-smt")
pipe = SmartTextPipeline.from_pretrained(path, local_files_only=True)

demo = Path("vendor") / "smarttext" / "test_data"
output = pipe(
    Image.open(demo / "SMT" / "00001.jpg").convert("RGB"),
    prompt="ICME 2020\n6-10 July, London",
    font=str(demo / "Fonts" / "verdanab.ttf"),
)
print(output.bbox)
print(output.scores)
```

It prints up to three boxes and their scores, best first.

## Training Details

### Training Data

The original repository does not include the training images or their ratings.

### Training Procedure

This package has no training code, and neither does the original repository.

## Evaluation

### Parity Results

On three of the authors' demo images, every step gives exactly the same result as the original code. The comparison replaces the original CUDA extensions with this package's PyTorch version, so it does not test that part.

| Step                        |                  Cases | Criterion      | Result |
| --------------------------- | ---------------------: | -------------- | ------ |
| Attention maps from BASNet  |               3 images | same values    | 3/3    |
| Proposed boxes              |           43 proposals | same boxes     | 43/43  |
| Inputs of the scoring model |           43 proposals | same values    | 43/43  |
| Scores                      |           43 proposals | same values    | 43/43  |
| Best boxes                  |   top 3 for each image | same choice    | 9/9    |
| Text color                  | best box of each image | same hex color | 3/3    |

These results need the same GPU on both sides and slower, repeatable PyTorch settings. With normal settings, scores can differ in the last digits.

## Reproducibility

[REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/smarttext/REPRODUCING.md) has the commands to download and convert the released weights and to repeat this comparison on one GPU.

## License

The package code is Apache-2.0. The original repository has an MIT license file, but it names the authors of another project, Max deGroot and Ellis Brown. It is unclear whether that license covers SmartText and its weights, so ask the authors before you share either.

## Citation

```bibtex
@article{li2021harmonious,
  title={Harmonious Textual Layout Generation over Natural Images via Deep Aesthetics Learning},
  author={Li, Chenhui and Zhang, Peiying and Wang, Changbo},
  journal={IEEE Transactions on Multimedia},
  volume={24},
  pages={3416--3428},
  year={2021},
  publisher={IEEE}
}
```

<!-- --8<-- [end:card] -->
