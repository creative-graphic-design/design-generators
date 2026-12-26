---
icon: lucide/database
tags:
  - Data
  - Datasets
  - Contributors
---

# Dataset sources and shared data rules

Look here before you add or change a dataset. This page lists every dataset that a package under `lib/` or `models/` declares, the approved place to get it, and quirks that affect more than one package. Label tables, box formats, and preprocessing for one package are in that package's README.

## Dataset registry

The first column is the name a package declares in `[tool.design-generators].datasets` in its `pyproject.toml`. Add a row when you add a dataset; `tests/test_docs_generation.py` checks this table against the packages. `unverified` means that no official Hugging Face dataset repository is confirmed.

| Metadata key | Canonical dataset name | Official Hugging Face dataset ID | Source note |
| --- | --- | --- | --- |
| `ad_banner` | `Ad Banner` | unverified | Use the original distribution until the `creative-graphic-design` organization hosts a mirror. |
| `cgl` | `CGL` | [creative-graphic-design/CGL-Dataset](https://huggingface.co/datasets/creative-graphic-design/CGL-Dataset) | Shared poster label registry. Package READMEs document package-specific use. |
| `cgl_v2` | `CGL-Dataset V2` | [creative-graphic-design/CGL-Dataset-v2](https://huggingface.co/datasets/creative-graphic-design/CGL-Dataset-v2) | The public loader mirrors the release archive of the RADM authors. Its license is unconfirmed. |
| `coco` | `COCO` | unverified | LT-Net uses the scene-graph preprocessing source of the original implementation. |
| `coco-grounded` | `COCO-Caption-Grounded` | unverified | LayouSyn uses the source of the original implementation, because the organization has no import yet. |
| `DIS5K` | `DIS5K` | unverified | Used only through a released checkpoint. The checkpoint's training subset is not identified, and the package does not download dataset files. |
| `crello` | `Crello` | [cyberagent/crello](https://huggingface.co/datasets/cyberagent/crello) | Use this public source until the `creative-graphic-design` organization hosts a mirror. FlexDM, CanvasVAE, and PixelVAE also use [original archives](#original-archives). |
| `grit` | `GRIT` | unverified | LayouSyn uses the source of the original implementation, because the organization has no import yet. |
| `housegan-floorplan-vectorized` | `House-GAN vectorized floorplans` | unverified | The original files are on Dropbox, not in an official Hub dataset. |
| `magazine` | `Magazine` | [creative-graphic-design/magazine](https://huggingface.co/datasets/creative-graphic-design/magazine) | Shared layout registry. Polygons are converted to boxes. The source has only a training split. |
| `nsr-1k` | `NSR-1K` | unverified | LayoutGPT uses the original dataset JSON files. |
| `pku_posterlayout` | `PKU PosterLayout` | [creative-graphic-design/PKU-PosterLayout](https://huggingface.co/datasets/creative-graphic-design/PKU-PosterLayout) | Shared poster label registry. Package-specific mappings stay in each package. |
| `posterlayout` | `PosterLayout alias` | unverified | Shared `posgen` alias for poster-layout data. No separate official Hub dataset ID is established. |
| `publaynet` | `PubLayNet` | [creative-graphic-design/PubLayNet](https://huggingface.co/datasets/creative-graphic-design/PubLayNet) | The shared layout label registry uses five document categories. |
| `rico13` | `RICO13` | [creative-graphic-design/Rico](https://huggingface.co/datasets/creative-graphic-design/Rico) | Same hosted dataset as `RICO25`. Each package keeps its original implementation's `RICO13` mapping. |
| `rico25` | `RICO25` | [creative-graphic-design/Rico](https://huggingface.co/datasets/creative-graphic-design/Rico) | Use the `ui-screenshots-and-hierarchies-with-semantic-annotations` configuration; the default one has only metadata. FlexDM and CanvasVAE use [original archives](#original-archives). |
| `smarttext-demo` | `SmartText demo fixture` | unverified | SmartText and BASNet use local demo assets, not an official Hub dataset. |
| `vg-msdn` | `VG-MSDN` | unverified | LT-Net uses the original scene-graph source, derived from Visual Genome. |
| `web` | `WebUI` | unverified | Parse-Then-Place uses the web pretraining split of the original implementation. |
| `webui` | `WebUI alias` | unverified | Alias accepted by the shared layout registry. No separate official Hub dataset ID is confirmed. |

RADM trains on the authors' CGL-Dataset V2 release. That source is specific to RADM and does not change the shared `cgl` mapping; see [RADM Training](https://github.com/creative-graphic-design/design-generators/blob/main/models/radm/TRAINING.md).

## Original archives

These packages use the authors' original files, because no hosted dataset is confirmed to match the original data exactly.

| Package and data | Archive | Size | SHA-256 |
| --- | --- | --- | --- |
| FlexDM, Crello | [crello.zip](https://storage.googleapis.com/ailab-public/flexdm/preprocessed_data/crello.zip) | 3.66 GB | `4ad6e3d2eb366ae79fcda6d2f983defa2c9e894dd629bdcb5af05026f4fece2b` |
| FlexDM, RICO25 | [rico.zip](https://storage.googleapis.com/ailab-public/flexdm/preprocessed_data/rico.zip) | 26.7 MB | `22f9ec84a7b1e8b7113be30db66784109a3b8cc0c4d7de91af354037da42ce96` |
| CanvasVAE and PixelVAE, Crello v1 images | [crello-dataset-v1.zip](https://storage.googleapis.com/ailab-public/canvas-vae/crello-dataset-v1.zip) | 2.99 GB | `f6cab2d0c4d888f5082e3b19cfa841c6f483cecdfcbc02a30bc87bd3393cf91e` |
| CanvasVAE, RICO25 | [semantic_annotations.zip](https://storage.googleapis.com/crowdstf-rico-uiuc-4540/rico_dataset_v0.1/semantic_annotations.zip) | not recorded here | MD5 in [CanvasVAE Training](https://github.com/creative-graphic-design/design-generators/blob/main/models/canvas-vae/TRAINING.md) |

- **FlexDM** uses its archives for the data-order check and the full training runs (S4 and S5 in the [training protocol](training-reproduction.md#stage-overview)). No Hugging Face revision is verified to reproduce the paper's split and preprocessing exactly.
- **CanvasVAE and PixelVAE** use the Crello v1 archive for training and for comparing the image path with the original code.
- **CanvasVAE** uses the RICO archive because the hosted configuration lacks its content-hash split and the `textButtonClass` field. [Issue #31](https://github.com/creative-graphic-design/design-generators/issues/31) tracks a lossless hosted configuration.

Licenses:

- Neither FlexDM archive has a separate data license.
- **Crello:** the [CyberAgent dataset card](https://huggingface.co/datasets/cyberagent/crello) lists CDLA-Permissive-2.0. It says original files are not redistributed under VistaCreate terms, which still apply to those files.
- **RICO:** use is subject to the [RICO copyright policy](https://www.interactionmining.org/legal/copyright). It notes that screenshots may contain copyrighted work, and that the researcher is responsible for how they are used.

## Shared source-selection rules

1. Prefer a dataset hosted by the `creative-graphic-design` Hugging Face organization when an equivalent one exists.
2. Otherwise, use the approved original or external source. Keep the loading code behind the package processor, and record a TODO with the owning model issue.

Never download all of `PubLayNet` in tests; its full archive is about 107 GB. Use a builder, streaming, synthetic rows, or a tiny local fixture for ordinary checks.

## Shared dataset quirks

- **PubLayNet** boxes are in pixels at the source. Packages convert them to the [public box format](conventions.md#public-outputs) where required.
- **PKU PosterLayout** source tensors include an `INVALID` class. Filter or reserve it, and use pixel `ltrb` boxes before package normalization.
- **CGL-Dataset V2:** use the `ralf-style` configuration with `cgl_v2` for validation and saliency.
- **Crello v1:** keep images from the original archive, and embeddings made from them, private.

## Import candidates

These sources are approved for import into the organization later. A listing here does not mean that the import exists.

- `WebUI` processed data for Parse-Then-Place: [issue #11](https://github.com/creative-graphic-design/design-generators/issues/11)
- `COCO-17`, `COCO-Caption-Grounded`, and `NSR-1K` sources for Lay-Your-Scene and related work: [issue #45](https://github.com/creative-graphic-design/design-generators/issues/45)
- `VG-MSDN` scene-graph data for LT-Net: [issue #12](https://github.com/creative-graphic-design/design-generators/issues/12)
- `Ad Banner` and `QB-Poster` sources for LayoutDETR and PosterLLaVA: [issue #18](https://github.com/creative-graphic-design/design-generators/issues/18) and [issue #21](https://github.com/creative-graphic-design/design-generators/issues/21)
- `InfoPPT` processed presentation-layout data for LayoutAction: [issue #13](https://github.com/creative-graphic-design/design-generators/issues/13)

## Package-owned detail

For the exact dataset, labels, box geometry, split, and configuration of one package, read the `Training Data` section of its README and its `pyproject.toml`. All packages are listed in the [model package directory](https://github.com/creative-graphic-design/design-generators/tree/main/models).
