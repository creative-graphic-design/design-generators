"""Repository paths and policy data for model README contracts."""

from __future__ import annotations

from typing import TypeAlias

from devharness.repo import find_repo_root

REPO_ROOT = find_repo_root()
GIT_REPO_URL = "https://github.com/creative-graphic-design/design-generators.git"
ROOT_REPO_BLOB_URL = (
    "https://github.com/creative-graphic-design/design-generators/blob/main/"
)
ROOT_LIBRARY_BADGE_COLORS = {
    "laygen": "2f80ed",
    "posgen": "00a88f",
    "traingen": "27ae60",
    "traingen-parity": "9b51e0",
}
ROOT_MODEL_TABLE_HEADER = [
    "Model",
    "Task",
    "Content",
    "Venue",
    "Ckpt",
    "Train",
]
DOCS_MODEL_TABLE_HEADER = [
    *ROOT_MODEL_TABLE_HEADER[:4],
    "Weights",
    "Training",
    "Paper",
    "Docs",
]
DOCS_LIBRARY_TABLE_HEADER = ["Library", "Description", "Docs"]
MODEL_CONTENT_VALUES = ("content-agnostic", "content-aware")
IMAGE_GENERATION_CATEGORY = "image generation"
MODEL_TYPE_VALUES = (*MODEL_CONTENT_VALUES, IMAGE_GENERATION_CATEGORY)
LAYOUT_TASK_VALUES = (
    "task-agnostic",
    "task-aware",
    "single-task",
    "evaluation",
    "saliency",
)
IMAGE_GENERATION_TASK_VALUES = ("text-to-image", "image-to-image")
MODEL_CONDITIONING_ORDER = (
    "unconditional",
    "label",
    "label_size",
    "completion",
    "refinement",
    "content_image",
    "text",
    "relation",
    "hierarchical",
    "retrieval",
    "evaluation",
    "saliency",
    "none",
)
IMAGE_GENERATION_CONDITIONING_ORDER = ("layers", "text")
MODEL_MEMBER_DIRS = sorted(
    path.parent for path in (REPO_ROOT / "models").glob("*/pyproject.toml")
)
MODEL_READMES = [member_dir / "README.md" for member_dir in MODEL_MEMBER_DIRS]
MODEL_README_BASELINE_PATH = REPO_ROOT / "scripts" / "model_readme_baseline.txt"
MODEL_REPRODUCING_BASELINE_PATH = (
    REPO_ROOT / "scripts" / "reproducing_legacy_baseline.txt"
)
MODEL_REPRODUCING = [member_dir / "REPRODUCING.md" for member_dir in MODEL_MEMBER_DIRS]
LIB_MEMBER_DIRS = sorted(
    path.parent for path in (REPO_ROOT / "lib").glob("*/pyproject.toml")
)
README_LINK_CONTRACTS = [
    REPO_ROOT / "README.md",
    REPO_ROOT
    / ".claude"
    / "skills"
    / "design-generators-model-conversion"
    / "references"
    / "model-readme-template.md",
    *sorted((REPO_ROOT / "lib").glob("*/README.md")),
    *MODEL_READMES,
    *MODEL_REPRODUCING,
]
README_POLICY_DOCS = [
    REPO_ROOT / "README.md",
    *sorted((REPO_ROOT / "lib").glob("*/README.md")),
]
LIB_READMES = sorted((REPO_ROOT / "lib").glob("*/README.md"))
PyprojectValue: TypeAlias = (
    str
    | int
    | float
    | bool
    | list["PyprojectValue"]
    | dict[str, "PyprojectValue"]
    | None
)

REQUIRED_HEADINGS = [
    "# Model Card for ",
    "## Model Details",
    "### Model Description",
    "### Model Sources",
    "## Supported Checkpoints",
    "## Uses",
    "### Direct Use",
    "### Downstream Use",
    "### Out-of-Scope Use",
    "## Bias, Risks, and Limitations",
    "### Recommendations",
    "## How to Get Started with the Model",
    "## Training Details",
    "### Training Data",
    "### Training Procedure",
    "## Evaluation",
    "### Parity Results",
    "## Reproducibility",
]

BANNED_PATTERNS = [
    r"example-openai-compatible-endpoint",
    r"sk-[A-Za-z0-9]{16,}",
    r"(?<![A-Za-z0-9_.-])/tmp/",
    r"creative-graphic-design/(rico|rico25|publaynet)\b",
    r"original upstream authors; see Model Sources",
    r"is packaged for the",
    r"for the workspace",
    r"badge is",
    r"tracked in issue",
    r"verification is tracked",
    r"not recorded in the current README",
    r"documentation gap",
    r"preserved from the original README",
    r"The package preserves the upstream",
    r"preserves the upstream architecture",
    r"needed for conversion and inference",
    r"This package provides",
    r"Regular package checks",
    r"current package coverage",
    r"coverage command",
    r"for this PR",
    r"table reports",
    r"table below",
    r"section above",
    r"this README describes",
]

MODEL_README_DIRECT_USE_BANNED_PATTERNS = [
    r"\bconversion checks?\b",
    r"\bconversion experiments?\b",
    r"\bagreement checks?\b",
    r"\bparity preparation\b",
    r"\bcpu smoke tests?\b",
    r"\bvendor-parity validation\b",
]

MODEL_README_DEV_NOTE_BANNED_PATTERNS = [
    r"\bfirst package (?:scope|version)\b",
    r"\buntil maintainers\b",
    r"\buntil an org-hosted dataset\b",
    r"\bordinary tests use synthetic\b",
    r"\breturns HTTP 404\b",
]

MODEL_README_STAGE_CODE_PATTERNS = [
    r"\bS[0-5](?:-S[0-5])?\b",
    r"(?i)\bs5-practical-reproduction\b",
]

LINK_REQUIRED_DATASET_IDS = [
    "creative-graphic-design/Rico",
    "creative-graphic-design/PubLayNet",
    "creative-graphic-design/magazine",
    "cyberagent/crello",
]

EXPECTED_FRONTMATTER = {
    "mvanet": {"license": "mit", "datasets": ["DIS5K"]},
    "coarse-to-fine": {
        "license": "mit",
        "datasets": [
            "creative-graphic-design/Rico",
            "creative-graphic-design/PubLayNet",
        ],
    },
    "collage-diffusion": {"license": "apache-2.0", "datasets": []},
    "cgb-dm": {
        "license": "apache-2.0",
        "datasets": [
            "creative-graphic-design/PKU-PosterLayout",
            "creative-graphic-design/CGL-Dataset",
        ],
    },
    "ds-gan": {
        "license": "other",
        "datasets": ["creative-graphic-design/PKU-PosterLayout"],
    },
    "canvas-vae": {
        "license": "apache-2.0",
        "datasets": ["creative-graphic-design/Rico"],
    },
    "pixel-vae": {
        "license": "apache-2.0",
        "datasets": ["cyberagent/crello"],
    },
    "dlt": {
        "license": "apache-2.0",
        "datasets": [
            "creative-graphic-design/PubLayNet",
            "RICO13",
            "creative-graphic-design/magazine",
        ],
    },
    "flex-dm": {
        "license": "apache-2.0",
        "datasets": [
            "cyberagent/crello",
            "creative-graphic-design/Rico",
        ],
    },
    "housegan": {
        "license": "gpl-3.0",
        "datasets": ["housegan-floorplan-vectorized"],
    },
    "lama": {"license": "other", "datasets": []},
    "lace": {
        "license": "mit",
        "datasets": [
            "creative-graphic-design/Rico",
            "RICO13",
            "creative-graphic-design/PubLayNet",
        ],
    },
    "layousyn": {
        "license": "cc-by-nc-4.0",
        "datasets": ["GRIT", "COCO-grounded"],
    },
    "layout-corrector": {
        "license": "mit",
        "datasets": [
            "creative-graphic-design/Rico",
            "creative-graphic-design/PubLayNet",
            "cyberagent/crello",
        ],
    },
    "layout-detr": {
        "license": "apache-2.0",
        "datasets": ["ad-banner"],
    },
    "layout-dm": {
        "license": "apache-2.0",
        "datasets": [
            "creative-graphic-design/Rico",
            "creative-graphic-design/PubLayNet",
        ],
    },
    "layout-fid": {
        "license": "apache-2.0",
        "datasets": [
            "creative-graphic-design/Rico",
            "creative-graphic-design/PubLayNet",
        ],
    },
    "layout-flow": {
        "license": "mit",
        "datasets": [
            "creative-graphic-design/Rico",
            "creative-graphic-design/PubLayNet",
        ],
    },
    "layout-action": {
        "license": "other",
        "datasets": [
            "RICO13",
            "creative-graphic-design/PubLayNet",
            "InfoPPT",
        ],
    },
    "layout-vae": {
        "license": "mit",
        "datasets": ["creative-graphic-design/PubLayNet"],
    },
    "layout-gpt": {"license": "mit", "datasets": ["NSR-1K"]},
    "ltnet": {"license": "other", "datasets": ["COCO", "VG-MSDN"]},
    "layout-diffusion": {
        "license": "other",
        "datasets": [
            "creative-graphic-design/Rico",
            "creative-graphic-design/PubLayNet",
        ],
    },
    "layoutformerpp": {
        "license": "mit",
        "datasets": [
            "creative-graphic-design/Rico",
            "creative-graphic-design/PubLayNet",
        ],
    },
    "layoutganpp": {
        "license": "agpl-3.0",
        "datasets": [
            "creative-graphic-design/Rico",
            "creative-graphic-design/PubLayNet",
            "creative-graphic-design/magazine",
        ],
    },
    "layoutprompter": {
        "license": "mit",
        "datasets": [
            "creative-graphic-design/PubLayNet",
            "creative-graphic-design/Rico",
            "PosterLayout",
        ],
    },
    "parse-then-place": {
        "license": "mit",
        "datasets": ["creative-graphic-design/Rico", "Web"],
    },
    "posterllama": {
        "license": "other",
        "datasets": ["creative-graphic-design/CGL-Dataset"],
    },
    "posterllava": {
        "license": "other",
        "datasets": ["ad-banner", "CGL", "PosterLayout", "QB-Poster"],
    },
    "postero": {
        "license": "apache-2.0",
        "datasets": [
            "creative-graphic-design/PKU-PosterLayout",
            "creative-graphic-design/CGL-Dataset",
        ],
    },
    "radm": {
        "license": "other",
        "datasets": ["creative-graphic-design/CGL-Dataset"],
    },
    "ralf": {
        "license": "apache-2.0",
        "datasets": [
            "creative-graphic-design/CGL-Dataset",
            "creative-graphic-design/PKU-PosterLayout",
        ],
    },
    "smarttext": {"license": "other", "datasets": ["smarttext-demo"]},
    "basnet": {"license": "apache-2.0", "datasets": ["smarttext-demo"]},
    "structure-diffusion": {"license": "apache-2.0", "datasets": []},
    "tkg-dm": {"license": "apache-2.0", "datasets": []},
    "sawna": {"license": "apache-2.0", "datasets": []},
    "birefnet": {"license": "other", "datasets": []},
    "birefnet-v2": {"license": "other", "datasets": ["DIS5K"]},
}

EXPECTED_PIPELINE_TAGS = {"pixel-vae": "image-feature-extraction"}
EXPECTED_MODEL_INDEX_TASKS = {"pixel-vae": "image-feature-extraction"}


EXPECTED_MODEL_NAMES = {
    "mvanet": "MVANet",
    "collage-diffusion": "Collage Diffusion",
    "coarse-to-fine": "Coarse-to-Fine",
    "cgb-dm": "CGB-DM",
    "ds-gan": "DS-GAN",
    "canvas-vae": "CanvasVAE",
    "dlt": "DLT",
    "flex-dm": "Flex-DM",
    "housegan": "House-GAN",
    "lama": "LaMa",
    "lace": "LACE",
    "layousyn": "LayouSyn",
    "layout-corrector": "Layout-Corrector",
    "layout-detr": "LayoutDETR",
    "layout-dm": "LayoutDM",
    "layout-fid": "Layout FID",
    "layout-flow": "LayoutFlow",
    "layout-action": "LayoutAction",
    "layout-vae": "LayoutVAE",
    "layout-gpt": "LayoutGPT",
    "ltnet": "LT-Net",
    "layout-diffusion": "LayoutDiffusion",
    "layoutformerpp": "LayoutFormer++",
    "layoutganpp": "LayoutGAN++",
    "layoutprompter": "LayoutPrompter",
    "parse-then-place": "Parse-Then-Place",
    "pixel-vae": "PixelVAE",
    "posterllama": "PosterLlama",
    "posterllava": "PosterLLaVA",
    "postero": "PosterO",
    "radm": "RADM",
    "ralf": "RALF",
    "smarttext": "SmartText",
    "basnet": "BASNet",
    "structure-diffusion": "StructureDiffusion",
    "tkg-dm": "TKG-DM",
    "sawna": "SAWNA",
    "birefnet": "BiRefNet",
    "birefnet-v2": "BiRefNet-V2",
}

EXPECTED_REPOSITORY_LINKS = {
    "collage-diffusion": "https://github.com/VSAnimator/collage-diffusion",
    "layousyn": "https://github.com/mlpc-ucsd/Lay-Your-Scene",
    "layout-gpt": "https://github.com/UCSB-AI/LayoutGPT",
    "layout-diffusion": "https://github.com/microsoft/LayoutGeneration/tree/main/LayoutDiffusion",
    "ltnet": "https://github.com/davidhalladay/LayoutTransformer",
    "layout-action": "https://github.com/BERYLSHEEP/LayoutActionProject",
    "layoutganpp": "https://github.com/ktrk115/const_layout",
    "layout-vae": "https://github.com/Layout-Generation/layout-generation",
    "layout-detr": "https://github.com/salesforce/LayoutDETR",
    "posterllama": "https://github.com/jaepoong/PosterLlama",
    "ralf": "https://github.com/CyberAgentAILab/RALF",
    "postero": "https://github.com/theKinsley/PosterO-CVPR2025",
    "posterllava": "https://github.com/PosterLLaVA/PosterLLaVA",
    "radm": "https://github.com/JD-GenX/RADM",
    "ds-gan": "https://github.com/PKU-ICST-MIPL/PosterLayout-CVPR2023",
    "cgb-dm": "https://github.com/yuli0103/LayoutDiT",
    "canvas-vae": "https://github.com/CyberAgentAILab/canvas-vae",
    "pixel-vae": "https://github.com/CyberAgentAILab/canvas-vae",
    "dlt": "https://github.com/wix-incubator/DLT",
    "smarttext": "https://github.com/intchous/SmartText",
    "basnet": "https://github.com/xuebinqin/BASNet",
    "flex-dm": "https://github.com/CyberAgentAILab/flex-dm",
    "housegan": "https://github.com/ennauata/housegan",
    "lama": "https://github.com/advimman/lama",
    "structure-diffusion": "https://github.com/weixi-feng/Structured-Diffusion-Guidance",
    "tkg-dm": "https://github.com/ryugo417/TKG-DM",
    "sawna": "https://huggingface.co/spaces/EQUES/Space-Aware_Text-to-Image_Generation",
    "birefnet-v2": "https://github.com/ZhengPeng7/BiRefNet-V2",
}

PROMPT_ONLY_SLUGS = {"layout-gpt", "layoutprompter", "postero"}
CODE_ONLY_SLUGS = {"collage-diffusion", "sawna", "structure-diffusion", "tkg-dm"}
NO_MODEL_WEIGHTS_SLUGS = PROMPT_ONLY_SLUGS | CODE_ONLY_SLUGS
PROMPT_ONLY_STALE_PHRASES = [
    "CUDA_VISIBLE_DEVICES",
    "converted behavior follows the upstream checkpoints",
    "converted checkpoint",
    "converted checkpoints",
    "converted checkpoint directories",
    "Conversion and parity costs",
    "CUDA is required",
    "heavyweight vendor parity",
]
