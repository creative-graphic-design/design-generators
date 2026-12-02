"""Build checkpoint-specific Hugging Face model cards."""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import ModelCard, ModelCardData

from birefnet.birefnet_checkpoints import CHECKPOINTS

HUB_REPOSITORY = "creative-graphic-design/birefnet-dis"
PARITY_PROTOCOL = (
    "https://github.com/creative-graphic-design/design-generators/issues/592"
    "#issuecomment-7332682205"
)


def build_birefnet_model_card(checkpoint_name: str) -> ModelCard:
    """Build a Hub card for one checkpoint using the official card template."""
    checkpoint = CHECKPOINTS[checkpoint_name]
    source_card = (
        f"https://huggingface.co/{checkpoint.repository}/raw/"
        f"{checkpoint.revision}/README.md"
    )
    source_license = (
        "MIT"
        if checkpoint.license == "mit"
        else f"The pinned checkpoint card does not specify a license: {source_card}"
    )
    card_data = ModelCardData(
        language=["en"],
        license=checkpoint.license,
        library_name="transformers",
        pipeline_tag="other",
        tags=["birefnet", "image-segmentation", "background-removal"],
        datasets=[],
        model_index=[
            {
                "name": f"BiRefNet {checkpoint_name}",
                "results": [
                    {
                        "task": {
                            "type": "other",
                            "name": "Foreground-mask segmentation",
                        },
                        "dataset": {
                            "type": "fixed-inputs",
                            "name": "Three fixed 1024×1024 RGB images",
                            "split": "parity-not-verified",
                        },
                        "metrics": [
                            {
                                "type": "source-parity",
                                "value": "not-verified",
                                "name": "Source parity",
                            }
                        ],
                    }
                ],
            }
        ],
    )
    return ModelCard.from_template(
        card_data,
        model_id=HUB_REPOSITORY,
        model_summary=(
            f"Converted BiRefNet checkpoint {checkpoint_name} for foreground-mask "
            "segmentation."
        ),
        model_description=(
            "This folder contains one converted official BiRefNet checkpoint. "
            "Load its config, processor, and weights with the birefnet package."
        ),
        developers="Zheng Peng and BiRefNet contributors.",
        funded_by="See the upstream project acknowledgements.",
        shared_by="creative-graphic-design",
        model_type="content-aware; task: saliency; conditioning: saliency.",
        language="The model does not process natural language inputs.",
        license=source_license,
        base_model="Converted from the official BiRefNet checkpoint listed above.",
        repo="https://github.com/ZhengPeng7/BiRefNet",
        paper="https://arxiv.org/abs/2401.03407",
        demo="https://huggingface.co/spaces/ZhengPeng7/BiRefNet_demo",
        direct_use=(
            "Predict foreground masks with BiRefNetModel and "
            "BiRefNetImageProcessor from the birefnet package."
        ),
        downstream_use="Use masks for image cutout after reviewing fine boundaries.",
        out_of_scope_use=(
            "The model is not an identity-verification, medical-segmentation, or "
            "ground-truth annotation system."
        ),
        bias_risks_limitations=(
            "Checkpoint training mixes differ and their datasets have separate "
            "terms. Dataset and commercial-use rights have not been independently "
            "established. Source parity has not yet been independently verified. "
            f"Checkpoint license: {source_license}."
        ),
        bias_recommendations=(
            "Review masks on the intended image domain, especially around thin "
            "structures and complex boundaries."
        ),
        get_started_code=(
            "from birefnet import BiRefNetImageProcessor, BiRefNetModel\n"
            f'model = BiRefNetModel.from_pretrained("{HUB_REPOSITORY}", '
            f'subfolder="checkpoints/{checkpoint_name}").to("cuda").eval()\n'
            f'processor = BiRefNetImageProcessor.from_pretrained("{HUB_REPOSITORY}", '
            f'subfolder="checkpoints/{checkpoint_name}")'
        ),
        training_data=(
            "The official checkpoints use task-specific mixes of released image "
            "datasets. Dataset terms differ and are not independently cleared here."
        ),
        preprocessing="RGB input is resized and normalized with ImageNet statistics.",
        training_regime="This package converts released weights and does not retrain them.",
        speeds_sizes_times="Conversion size and timing vary by checkpoint and runtime.",
        testing_data=(
            "Three fixed RGB images at 1024×1024 were used for parity checks. "
            f"The input dimensions follow the [BiRefNet parity protocol]({PARITY_PROTOCOL})."
        ),
        testing_factors="The 16 checkpoints are checked independently.",
        testing_metrics=(
            "For model-only and end-to-end masks, the predeclared criterion is "
            "maximum absolute error ≤1e-4 and thresholded pixel agreement ≥99.99% "
            "at 0.5. Preprocessing is compared by exact normalized input-tensor "
            f"equality. The criteria follow the [BiRefNet parity protocol]({PARITY_PROTOCOL})."
        ),
        results=(
            "A CPU High-RAM Google Colab rerun passed all 48 model-only comparisons "
            "(maximum error 5.29289246e-05; minimum agreement 99.9999702%), all 48 "
            "preprocessing comparisons (exact tensor agreement), and all 48 "
            "end-to-end comparisons after restoring masks to the source image size "
            "(maximum error 4.54485416e-05; minimum agreement 99.9999046%). "
            "Independent verification of these comparisons is pending."
        ),
        results_summary=(
            "This checkpoint met the declared model-only, preprocessing, and "
            "source-resolution end-to-end criteria on all three fixed inputs in the "
            "CPU High-RAM run. Independent verification is pending."
        ),
        model_examination="No separate interpretability study is included.",
        hardware_type="Parity measurements used a CPU high-memory Google Colab runtime.",
        hours_used="Not reported.",
        cloud_provider="Google Colab for conversion and parity runs.",
        cloud_region="Not reported.",
        co2_emitted="Not measured.",
        model_specs=f"Official BiRefNet image-segmentation checkpoint: {checkpoint_name}.",
        compute_infrastructure="See the package reproduction guide for conversion requirements.",
        hardware_requirements="GPU memory requirements vary by Swin backbone and input size.",
        software="Python 3.11+, PyTorch, torchvision, timm, and transformers.",
        citation_bibtex=(
            "@article{zheng2024birefnet,\n"
            "  title={Bilateral Reference for High-Resolution Dichotomous Image "
            "Segmentation},\n"
            "  author={Zheng, Peng and others},\n"
            "  journal={CAAI Artificial Intelligence Research},\n"
            "  year={2024}\n"
            "}"
        ),
        citation_apa="See the BibTeX citation above.",
        glossary="A mask is a per-pixel foreground probability map.",
        more_information="See the BiRefNet package README and reproduction guide.",
        model_card_authors="creative-graphic-design maintainers.",
        model_card_contact="Open an issue in creative-graphic-design/design-generators.",
    )


def write_birefnet_model_card(
    output_directory: str | Path, checkpoint_name: str
) -> Path:
    """Write the checkpoint-specific Hub card into its converted artifact folder."""
    path = Path(output_directory) / "README.md"
    path.write_text(str(build_birefnet_model_card(checkpoint_name)), encoding="utf-8")
    return path
