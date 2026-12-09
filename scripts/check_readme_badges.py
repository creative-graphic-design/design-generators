"""Validate README badge placement, grammar, and order."""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, parse_qsl, unquote, urlparse

from devharness.hub_publishers import (
    HUB_BADGE_COLORS,
    assert_hub_badge_matches_publisher,
    discover_publishers,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BADGE_RE = re.compile(
    r"(?P<linked>\[)?!\[(?P<alt>[^\]]*)\]\((?P<url>https://(?:img\.shields\.io|codecov\.io)/[^)]+)\)"
    r"(?:\]\((?P<link>[^)]+)\))?"
)
PERCENT_ENCODED_RE = re.compile(r"%([0-9A-Fa-f]{2})")
UNRESERVED_URI_CHAR_RE = re.compile(r"[A-Za-z0-9._~-]")
VENUE_YEAR_RE = re.compile(r"\S.* (?:19|20)\d{2}")
FRONTMATTER_SPDX_BADGE_MESSAGES = {
    "mit": "MIT",
    "apache-2.0": "Apache-2.0",
    "gpl-3.0": "GPL-3.0",
    "agpl-3.0": "AGPL-3.0",
    "cc-by-nc-4.0": "CC-BY-NC-4.0",
    "bsd-3-clause": "BSD-3-Clause",
}
REVIEW_NEEDED_LICENSE_NAMES = frozenset(
    {"upstream-license-review-needed", "lama-checkpoint-terms-not-stated"}
)
BADGE_DOCS = [
    REPO_ROOT / "README.md",
    REPO_ROOT / "docs" / "index.md",
    *sorted((REPO_ROOT / "lib").glob("*/README.md")),
    *sorted((REPO_ROOT / "models").glob("*/README.md")),
    *sorted((REPO_ROOT / "models").glob("*/REPRODUCING.md")),
]

ROOT_ORDER = ["CI", "codecov", "docs", "license", "python", "uv", "models"]
LAYGEN_ORDER = ["package", "license", "python", "core", "extras", "docs"]
POSGEN_ORDER = ["package", "license", "python", "runtime", "status", "docs"]
TRAINGEN_ORDER = ["package", "license", "python", "runtime", "docs"]
TRAINGEN_PARITY_ORDER = ["package", "license", "python", "runtime", "docs"]
MODEL_ORDER = [
    ("paper", "arXiv", "OpenReview", "DOI"),
    ("venue",),
    ("license",),
    ("base",),
    ("dataset", "task"),
    ("vendor-parity",),
    ("hub",),
]

VERIFIED_SIMPLE_ICON_SLUGS = {
    "adobe",
    "android",
    "apache",
    "arxiv",
    "canva",
    "creativecommons",
    "doi",
    "figma",
    "githubactions",
    "googledocs",
    "googlenews",
    "googlescholar",
    "huggingface",
    "opensourceinitiative",
    "pydantic",
    "python",
    "readthedocs",
    "uv",
}
RUNTIME_BADGE_POLICY = {
    "transformers": ("yellow", "huggingface"),
    "diffusers": ("red", "huggingface"),
    "pydantic-ai": ("violet", "pydantic"),
}
DATASET_BADGE_POLICY = {
    "RICO25": ("blue", "android"),
    "RICO13": ("blue", "android"),
    "PubLayNet": ("informational", "googledocs"),
    "Crello": ("violet", "canva"),
    "Magazine": ("orange", "googlenews"),
    "CGL": ("red", "adobe"),
    "PKU": ("blueviolet", "figma"),
    "PKU-PosterLayout": ("blueviolet", "figma"),
}
ROOT_VENUE_BADGE_COLORS = {
    "AAAI 2022": "2f5f8f",
    "AAAI 2023": "2f5f8f",
    "ACM MM 2021": "0085ca",
    "arXiv 2024": "b31b1b",
    "CVPR 2019": "0076a8",
    "CVPR 2021": "0076a8",
    "CVPR 2023": "0076a8",
    "CVPR 2024": "0076a8",
    "CVPR 2025": "0076a8",
    "CIKM 2023": "6b7280",
    "ECCV 2020": "009688",
    "ECCV 2024": "009688",
    "ICCV 2019": "0066cc",
    "ICCV 2021": "0066cc",
    "ICCV 2023": "0066cc",
    "ICCV 2025": "0066cc",
    "ICLR 2024": "00a88f",
    "NeurIPS 2023": "4b2e83",
    "TMM 2021": "00629b",
}
ROOT_TASK_BADGE_COLORS = {
    "task-agnostic": "2f80ed",
    "task-aware": "9b51e0",
    "single-task": "6b7280",
    "evaluation": "6b7280",
    "saliency": "f39c12",
    "text-to-image": "6b7280",
    "image-to-image": "6b7280",
}
ROOT_CONTENT_BADGE_COLORS = {
    "content-agnostic": "2f80ed",
    "content-aware": "eb5757",
    "text": "2f80ed",
    "layers": "eb5757",
    "layers + text": "eb5757",
}
ROOT_TASK_BADGE_ICONS = {
    "task-agnostic": "🎯",
    "task-aware": "🎯",
    "single-task": "🎯",
    "evaluation": "🎯",
    "saliency": "🎯",
    "text-to-image": "🎨",
    "image-to-image": "🎨",
}
ROOT_CONTENT_BADGE_ICONS = {
    "content-agnostic": "🖼️",
    "content-aware": "🖼️",
    "text": "📝",
    "layers": "🧩",
    "layers + text": "🧩",
}
ROOT_LIBRARY_BADGE_COLORS = {
    "laygen": "2f80ed",
    "posgen": "00a88f",
    "traingen": "27ae60",
    "traingen-parity": "9b51e0",
}

DOCS_URL = "https://creative-graphic-design.github.io/design-generators/"
CODECOV_URL = "https://codecov.io/gh/creative-graphic-design/design-generators"
CODECOV_BADGE_URL = f"{CODECOV_URL}/graph/badge.svg?token=482TEUSZJ5"
DATASET_LINKS = {
    "RICO25": "https://huggingface.co/datasets/creative-graphic-design/Rico",
    "RICO13": "https://huggingface.co/datasets/creative-graphic-design/Rico",
    "PubLayNet": "https://huggingface.co/datasets/creative-graphic-design/PubLayNet",
    "Crello": "https://huggingface.co/datasets/cyberagent/crello",
    "Magazine": "https://huggingface.co/datasets/creative-graphic-design/magazine",
    "CGL": "https://huggingface.co/datasets/creative-graphic-design/CGL-Dataset",
    "PKU": "https://huggingface.co/datasets/creative-graphic-design/PKU-PosterLayout",
    "PKU-PosterLayout": "https://huggingface.co/datasets/creative-graphic-design/PKU-PosterLayout",
}
PAPER_LINKS = {
    ("arXiv", "2611.11272"): "https://arxiv.org/abs/2611.11272",
    ("arXiv", "2404.07445"): "https://arxiv.org/abs/2404.07445",
    ("arXiv", "2411.15580"): "https://arxiv.org/abs/2411.15580",
    ("arXiv", "2109.07161"): "https://arxiv.org/abs/2109.07161",
    (
        "paper",
        "CVPR 2019",
    ): "https://openaccess.thecvf.com/content_CVPR_2019/html/Qin_BASNet_Boundary-Aware_Salient_Object_Detection_CVPR_2019_paper.html",
    (
        "paper",
        "CVPR 2023",
    ): "https://openaccess.thecvf.com/content/CVPR2023/html/Hsu_PosterLayout_A_New_Benchmark_and_Approach_for_Content-Aware_Visual-Textual_Presentation_CVPR_2023_paper.html",
    (
        "paper",
        "CVPR 2025",
    ): "https://openaccess.thecvf.com/content/CVPR2025/html/Hsu_PosterO_Structuring_Layout_Trees_to_Enable_Language_Models_in_Generalized_CVPR_2025_paper.html",
    ("paper", "AAAI 2022"): "https://ojs.aaai.org/index.php/AAAI/article/view/19994",
    (
        "paper",
        "CVPR 2021",
    ): "https://openaccess.thecvf.com/content/CVPR2021/html/Yang_LayoutTransformer_Scene_Layout_Generation_With_Conceptual_and_Spatial_Diversity_CVPR_2021_paper.html",
    (
        "paper",
        "AAAI 2023",
    ): "https://ojs.aaai.org/index.php/AAAI/article/view/26277",
    ("OpenReview", "kJ0qp9Xdsh"): "https://openreview.net/forum?id=kJ0qp9Xdsh",
    ("arXiv", "2108.00871"): "https://arxiv.org/abs/2108.00871",
    ("arXiv", "2208.08037"): "https://arxiv.org/abs/2208.08037",
    ("arXiv", "2108.01249"): "https://arxiv.org/abs/2108.01249",
    ("arXiv", "2212.09877"): "https://arxiv.org/abs/2212.09877",
    ("arXiv", "2303.03755"): "https://arxiv.org/abs/2303.03755",
    ("arXiv", "2303.00262"): "https://arxiv.org/abs/2303.00262",
    ("arXiv", "2303.08137"): "https://arxiv.org/abs/2303.08137",
    ("arXiv", "2303.18248"): "https://arxiv.org/abs/2303.18248",
    ("arXiv", "2303.11589"): "https://arxiv.org/abs/2303.11589",
    ("arXiv", "2305.15393"): "https://arxiv.org/abs/2305.15393",
    ("arXiv", "2306.09086"): "https://arxiv.org/abs/2306.09086",
    ("arXiv", "2308.12700"): "https://arxiv.org/abs/2308.12700",
    ("arXiv", "2311.06495"): "https://arxiv.org/abs/2311.06495",
    ("arXiv", "2311.13602"): "https://arxiv.org/abs/2311.13602",
    ("arXiv", "2212.05032"): "https://arxiv.org/abs/2212.05032",
    ("arXiv", "2403.18187"): "https://arxiv.org/abs/2403.18187",
    ("arXiv", "2401.03407"): "https://arxiv.org/abs/2401.03407",
    ("arXiv", "2404.00995"): "https://arxiv.org/abs/2404.00995",
    ("arXiv", "2406.02884"): "https://arxiv.org/abs/2406.02884",
    ("arXiv", "2407.15233"): "https://arxiv.org/abs/2407.15233",
    ("arXiv", "2409.16689"): "https://arxiv.org/abs/2409.16689",
    ("arXiv", "2505.04718"): "https://arxiv.org/abs/2505.04718",
    ("arXiv", "1907.10719"): "https://arxiv.org/abs/1907.10719",
    ("arXiv", "2003.06988"): "https://arxiv.org/abs/2003.06988",
    ("DOI", "10.1145/3474085.3475497"): "https://doi.org/10.1145/3474085.3475497",
    ("DOI", "10.1145/3721250.3743023"): "https://doi.org/10.1145/3721250.3743023",
    ("paper", "IEEE TMM 2021"): "https://ieeexplore.ieee.org/document/9520053",
}
HUB_LINKS = {
    "coarse-to-fine": "https://huggingface.co/creative-graphic-design/coarse-to-fine-rico25",
    "lama": "https://huggingface.co/creative-graphic-design/lama",
    "lace": "https://huggingface.co/creative-graphic-design/lace-publaynet",
    "layousyn": "https://huggingface.co/creative-graphic-design/layousyn-grit",
    "layout-corrector": "https://huggingface.co/creative-graphic-design/layout-corrector-rico25",
    "layout-dm": "https://huggingface.co/creative-graphic-design/layoutdm-rico25",
    "layout-flow": "https://huggingface.co/creative-graphic-design/layout-flow-rico25",
    "layout-diffusion": "https://huggingface.co/creative-graphic-design/layout-diffusion-rico25",
    "layoutformerpp": "https://huggingface.co/creative-graphic-design/layoutformerpp-rico25-label",
    "layoutganpp": "https://huggingface.co/creative-graphic-design/layoutganpp-rico",
    "parse-then-place": "https://huggingface.co/creative-graphic-design/parse-then-place-rico-finetune",
    "sawna": "https://huggingface.co/creative-graphic-design/sawna",
}


@dataclass(frozen=True)
class Badge:
    path: Path
    line: int
    alt: str
    url: str
    link: str | None
    label: str
    message: str | None
    color: str | None
    logo: str | None


def _is_root_readme(path: Path) -> bool:
    return path in {REPO_ROOT / "README.md", REPO_ROOT / "docs" / "index.md"}


def _semantic_label(alt: str, query_label: str) -> str:
    alt_prefix, separator, _ = alt.partition(":")
    if query_label == ">" and (not separator or not alt_prefix):
        raise AssertionError(
            f"badge with label=> must use '<semantic label>: ...' alt text: {alt!r}"
        )

    return alt_prefix


def _allowed_logos(path: Path, label: str, message: str | None) -> set[str | None]:
    if label == "CI":
        return {"githubactions"}
    if label == "coverage":
        return {None}

    if label == "docs":
        return {"readthedocs"}
    if label == "license":
        if message == "Apache-2.0":
            return {"apache"}
        if message and message.startswith("CC-"):
            return {"creativecommons"}

        if message in {"MIT", "GPL-3.0", "AGPL-3.0", "BSD-3-Clause"}:
            return {"opensourceinitiative"}
        return {None}

    if label == "python":
        return {"python"}
    if label == "uv":
        return {"uv"}

    if label in {"models", "package", "core", "extras", "runtime", "status"}:
        return {None}

    if label == "arXiv":
        return {"arxiv"}
    if label == "DOI":
        return {"doi"}
    if label in {"paper", "OpenReview"}:
        return {None}

    if label == "venue":
        return {None}

    if label == "model":
        return {None}

    if label == "library":
        return {None}

    if label == "task":
        return {None}

    if label == "content":
        return {None}

    if label == "framework":
        policy = RUNTIME_BADGE_POLICY.get(message or "")
        return {policy[1]} if policy else set()

    if label == "base":
        if _is_root_readme(path):
            policy = RUNTIME_BADGE_POLICY.get(message or "")
            return {policy[1]} if policy else set()
        return {"pydantic"} if message == "pydantic-ai" else {"huggingface"}

    if label == "dataset":
        if _is_root_readme(path):
            return {None}
        return {None, "huggingface"}

    if label == "training":
        return {None}

    if label == "checkpoint":
        return {None}

    if label == "hub":
        if message == "n/a":
            return {None}
        return {"huggingface"}

    if label == "vendor-parity":
        return {None}
    raise AssertionError(f"no badge logo rule for label={label!r} message={message!r}")


def _expected_color(path: Path, label: str, message: str | None) -> str | None:
    if label == "CI":
        return None
    if label == "coverage":
        return None
    if label == "docs":
        return None

    if label == "license":
        if message in {"Apache-2.0", "MIT", "BSD-3-Clause"}:
            return "green"
        if message in {"AGPL-3.0", "CC-BY-NC-4.0", "GPL-3.0"}:
            return "orange"
        if message == "review-needed":
            return "yellow"
        if message:
            return "orange"

    if label in {"python", "package", "paper", "OpenReview", "DOI"}:
        return "blue"

    if label == "model":
        if _is_root_readme(path):
            return None
        return "blue"

    if label == "library":
        if _is_root_readme(path) and message in ROOT_LIBRARY_BADGE_COLORS:
            return ROOT_LIBRARY_BADGE_COLORS[message]
        return "blue"

    if label == "task":
        if _is_root_readme(path) and message in ROOT_TASK_BADGE_COLORS:
            return ROOT_TASK_BADGE_COLORS[message]
        return "purple"

    if label == "content":
        if _is_root_readme(path) and message in ROOT_CONTENT_BADGE_COLORS:
            return ROOT_CONTENT_BADGE_COLORS[message]
        return "purple"

    if label == "framework" and message:
        policy = RUNTIME_BADGE_POLICY.get(message)
        if policy is not None:
            return policy[0]

    if label == "base" and message and _is_root_readme(path):
        policy = RUNTIME_BADGE_POLICY.get(message)
        if policy is not None:
            return policy[0]

    if label == "base":
        return "blue"
    if label == "arXiv":
        return "b31b1b"

    if label in {"uv", "extras", "runtime"}:
        return "informational"

    if label == "dataset":
        if _is_root_readme(path):
            return None
        return "informational"

    if label == "venue":
        return (
            ROOT_VENUE_BADGE_COLORS.get(message, "purple")
            if _is_root_readme(path)
            else "purple"
        )

    if label == "models":
        return "purple"

    if label == "vendor-parity" and message in {"not-run", "not-verified"}:
        return "lightgrey"

    if label == "core" or label == "vendor-parity":
        return "success"
    if label == "status":
        return "lightgrey"
    if label == "checkpoint" and message == "ckpt":
        return "success"

    if label == "training":
        if message == "train":
            return "success"
        if message == "n/a":
            return "lightgrey"

    if label == "hub":
        if message in HUB_BADGE_COLORS:
            return HUB_BADGE_COLORS[message]

        return "lightgrey" if message == "n/a" else "orange"
    raise AssertionError(f"no badge color rule for label={label!r} message={message!r}")


def _expected_icon(path: Path, label: str, message: str | None) -> str | None:
    if not _is_root_readme(path) or message is None:
        return None

    if label == "task":
        return ROOT_TASK_BADGE_ICONS.get(message)

    if label == "content":
        return ROOT_CONTENT_BADGE_ICONS.get(message)

    return None


def _iter_badges(path: Path) -> list[Badge]:
    badges: list[Badge] = []
    text = path.read_text(encoding="utf-8")
    for match in BADGE_RE.finditer(text):
        url = match.group("url")
        line = text.count("\n", 0, match.start()) + 1
        parsed = urlparse(url)
        if parsed.netloc == "codecov.io":
            if url != CODECOV_BADGE_URL:
                raise AssertionError(
                    f"{path}:{line}: unexpected Codecov badge URL: {url}"
                )

            if match.group("alt") != "codecov":
                raise AssertionError(
                    f"{path}:{line}: Codecov badge alt must be codecov: {url}"
                )

            badges.append(
                Badge(
                    path=path,
                    line=line,
                    alt=match.group("alt"),
                    url=url,
                    link=match.group("link"),
                    label="codecov",
                    message=None,
                    color=None,
                    logo=None,
                )
            )
            continue
        if parsed.netloc != "img.shields.io":
            raise AssertionError(f"{path}: non-static shields badge URL: {url}")

        if " " in url:
            raise AssertionError(f"{path}: badge URL contains a literal space: {url}")

        query = parse_qs(parsed.query)
        if parsed.path == "/static/v1":
            if "label" not in query or "message" not in query or "color" not in query:
                raise AssertionError(
                    f"{path}: badge missing label/message/color: {url}"
                )
        elif not (
            parsed.path.startswith("/github/actions/workflow/status/")
            or parsed.path
            == "/github/deployments/creative-graphic-design/design-generators/github-pages"
        ):
            raise AssertionError(f"{path}: unsupported shields badge path: {url}")

        if "label" not in query:
            raise AssertionError(f"{path}: badge missing label: {url}")
        else:
            label = _semantic_label(match.group("alt"), query["label"][0])
        message = query.get("message", [None])[0]
        if parsed.path == "/static/v1":
            for key, value in (("label", label), ("message", message)):
                if value is not None and "--" in value:
                    raise AssertionError(
                        f"{path}:{line}: static/v1 badge {key} must not contain '--': {url}"
                    )

        color = query.get("color", [None])[0]
        logo = query.get("logo", [None])[0]
        expected_icon = _expected_icon(path, label, message)
        if expected_icon is not None and query["label"][0] != expected_icon:
            raise AssertionError(
                f"{path}:{line}: badge {label!r} icon {query['label'][0]!r} "
                f"!= {expected_icon!r}: {url}"
            )

        allowed_logos = _allowed_logos(path, label, message)
        if logo not in allowed_logos:
            raise AssertionError(
                f"{path}: badge {label!r} logo {logo!r} not in {allowed_logos!r}: {url}"
            )

        if logo is None:
            if "logoColor" in query:
                raise AssertionError(f"{path}: logoColor requires logo: {url}")
        elif logo not in VERIFIED_SIMPLE_ICON_SLUGS:
            raise AssertionError(f"{path}: unverified Simple Icons slug {logo!r}")
        elif query.get("logoColor") != ["white"]:
            raise AssertionError(f"{path}: badge logoColor must be white: {url}")

        expected_color = _expected_color(path, label, message)
        if expected_color is not None and color != expected_color:
            raise AssertionError(
                f"{path}: badge {label!r} color {color!r} != {expected_color!r}: {url}"
            )

        badges.append(
            Badge(
                path=path,
                line=line,
                alt=match.group("alt"),
                url=url,
                link=match.group("link"),
                label=label,
                message=message,
                color=color,
                logo=logo,
            )
        )
    return badges


def _badge_labels(path: Path) -> list[str]:
    return [badge.label for badge in _iter_badges(path)]


def _expected_link(badge: Badge) -> str | None:
    if badge.label == "codecov":
        return CODECOV_URL
    if badge.label == "docs":
        return DOCS_URL
    if badge.label == "dataset":
        if badge.message in DATASET_LINKS:
            return DATASET_LINKS[badge.message]
        if badge.logo == "huggingface":
            raise AssertionError(
                f"{badge.path}:{badge.line}: Hugging Face dataset badge {badge.message!r} must have an explicit DATASET_LINKS entry"
            )

        return None
    if badge.label == "hub":
        if badge.message in {"n/a", "not-published"}:
            return None
        return HUB_LINKS.get(badge.path.parent.name)
    if badge.label == "library" and badge.message:
        return (
            f"api/libraries/{badge.message}/"
            if badge.path == REPO_ROOT / "docs" / "index.md"
            else f"lib/{badge.message}/README.md"
        )
    if badge.label in {"paper", "OpenReview", "arXiv", "DOI"} and badge.message:
        return PAPER_LINKS[(badge.label, unquote(badge.message))]
    return None


def _assert_badge_links() -> None:
    for path in BADGE_DOCS:
        for badge in _iter_badges(path):
            if badge.label == "hub" and badge.message in {"n/a", "not-published"}:
                if badge.link is not None:
                    raise AssertionError(
                        f"{badge.path}:{badge.line}: hub badge {badge.message!r} must not link to an unpublished Hub repo"
                    )

                continue
            expected = _expected_link(badge)
            if expected is None:
                continue
            if badge.link != expected:
                raise AssertionError(
                    f"{path}:{badge.line}: badge {badge.label!r} link {badge.link!r} != {expected!r}"
                )


def _assert_hub_badge_status() -> None:
    publisher_modes = {
        publisher.directory.name: publisher.publishes_weights
        for publisher in discover_publishers(REPO_ROOT)
    }
    for path in sorted((REPO_ROOT / "models").glob("*/README.md")):
        messages = [
            badge.message
            for badge in _iter_badges(path)
            if badge.label == "hub" and badge.message is not None
        ]
        assert_hub_badge_matches_publisher(
            path.parent.name,
            messages,
            publisher_modes,
        )


def _assert_prefix(path: Path, expected: list[str]) -> None:
    labels = _badge_labels(path)
    if labels[: len(expected)] != expected:
        raise AssertionError(
            f"{path}: badge order {labels[: len(expected)]} != {expected}"
        )


MODEL_BADGE_QUERY_ORDER = ("label", "message", "color", "style", "logo", "logoColor")


def _frontmatter_scalar(text: str, key: str) -> str | None:
    if not text.startswith("---\n"):
        return None

    end = text.find("\n---\n", 4)
    if end == -1:
        return None

    frontmatter = text[4:end]
    match = re.search(
        rf"^{re.escape(key)}:\s*[\"']?([^\"'\n]+)[\"']?\s*$", frontmatter, re.MULTILINE
    )
    return match.group(1) if match else None


def _assert_package_badge_format(
    path: Path, badges: list[Badge], *, is_model: bool = True
) -> None:
    for badge in badges:
        if is_model and badge.label == "framework":
            raise AssertionError(
                f"{path}:{badge.line}: model README must use 'base' instead of 'framework' badge: {badge.url}"
            )

        if ":" in badge.alt or badge.alt != badge.label:
            raise AssertionError(
                f"{path}:{badge.line}: package README badge alt text must be label-only and match label {badge.label!r}, got {badge.alt!r}"
            )

        parsed = urlparse(badge.url)
        if parsed.path != "/static/v1":
            continue

        if "%20" in parsed.query:
            raise AssertionError(
                f"{path}:{badge.line}: package README badge query must use '+' instead of '%20': {badge.url}"
            )

        for match in PERCENT_ENCODED_RE.finditer(parsed.query):
            decoded = chr(int(match.group(1), 16))
            if UNRESERVED_URI_CHAR_RE.fullmatch(decoded):
                raise AssertionError(
                    f"{path}:{badge.line}: package README badge query must not "
                    f"percent-encode unreserved character {decoded!r} ({match.group(0)}): {badge.url}"
                )

        query_pairs = parse_qsl(parsed.query, keep_blank_values=True)
        query_label = dict(query_pairs).get("label")
        if query_label is not None and badge.alt != query_label:
            raise AssertionError(
                f"{path}:{badge.line}: package README badge alt text must match label {query_label!r}, got {badge.alt!r}"
            )

        keys = [key for key, _ in query_pairs]
        known = [key for key in keys if key in MODEL_BADGE_QUERY_ORDER]
        expected = sorted(known, key=MODEL_BADGE_QUERY_ORDER.index)
        if known != expected:
            raise AssertionError(
                f"{path}:{badge.line}: package README badge query order {known} != {expected}: {badge.url}"
            )


def _assert_model_badge_format(path: Path, badges: list[Badge]) -> None:
    _assert_package_badge_format(path, badges, is_model=True)


def _assert_venue_and_paper_naming(path: Path, badges: list[Badge]) -> None:
    for badge in badges:
        if badge.label not in {"venue", "paper"} or badge.message is None:
            continue

        message = badge.message
        if VENUE_YEAR_RE.fullmatch(message) is None:
            raise AssertionError(
                f"{path}:{badge.line}: {badge.label} badge {message!r} must include a 4-digit year (e.g., 'arXiv 2024')"
            )

        if "ACMMM" in message:
            raise AssertionError(
                f"{path}:{badge.line}: {badge.label} badge {message!r} must use 'ACM MM' instead of 'ACMMM'"
            )

        if message.startswith("TMM "):
            raise AssertionError(
                f"{path}:{badge.line}: {badge.label} badge {message!r} must use 'IEEE TMM' instead of 'TMM'"
            )


def _assert_license_badge_matches_frontmatter(
    path: Path, text: str, badges: list[Badge]
) -> None:
    frontmatter_license = _frontmatter_scalar(text, "license")
    if frontmatter_license is None:
        return

    license_badges = [badge for badge in badges if badge.label == "license"]
    if len(license_badges) != 1:
        return

    badge = license_badges[0]
    if frontmatter_license == "other":
        license_name = _frontmatter_scalar(text, "license_name")
        if not license_name:
            return

        expected = (
            "review-needed"
            if license_name in REVIEW_NEEDED_LICENSE_NAMES
            else license_name
        )
    else:
        expected = FRONTMATTER_SPDX_BADGE_MESSAGES.get(frontmatter_license)
        if expected is None:
            return

    if badge.message != expected:
        raise AssertionError(
            f"{path}:{badge.line}: license badge {badge.message!r} does not match "
            f"frontmatter license ({frontmatter_license!r}); expected {expected!r}"
        )


def _assert_lib_badges(path: Path, expected: list[str]) -> None:
    badges = _iter_badges(path)
    _assert_package_badge_format(path, badges, is_model=False)
    labels = [badge.label for badge in badges]
    if labels[: len(expected)] != expected:
        raise AssertionError(
            f"{path}: badge order {labels[: len(expected)]} != {expected}"
        )


def _assert_model_order(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    badges = _iter_badges(path)
    _assert_model_badge_format(path, badges)
    _assert_venue_and_paper_naming(path, badges)
    _assert_license_badge_matches_frontmatter(path, text, badges)
    labels = [badge.label for badge in badges]
    if not labels:
        raise AssertionError(f"{path}: no badges found")

    cursor = 0
    for aliases in MODEL_ORDER:
        positions = [
            i
            for i, label in enumerate(labels[cursor:], start=cursor)
            if label in aliases
        ]
        if not positions:
            raise AssertionError(f"{path}: missing badge for {aliases}")

        cursor = positions[-1] + 1 if aliases[0] == "dataset" else positions[0] + 1

    h1 = re.search(r"^# .+$", text, re.MULTILINE)
    if h1 is None:
        raise AssertionError(f"{path}: missing H1")

    after_h1 = text[h1.end() :].lstrip()
    if not after_h1.startswith("![") and not after_h1.startswith("[!["):
        raise AssertionError(f"{path}: badges must be directly below the H1")


def check() -> None:
    _assert_prefix(REPO_ROOT / "README.md", ROOT_ORDER)
    _assert_lib_badges(REPO_ROOT / "lib" / "laygen" / "README.md", LAYGEN_ORDER)
    _assert_lib_badges(REPO_ROOT / "lib" / "posgen" / "README.md", POSGEN_ORDER)
    _assert_lib_badges(REPO_ROOT / "lib" / "traingen" / "README.md", TRAINGEN_ORDER)
    _assert_lib_badges(
        REPO_ROOT / "lib" / "traingen-parity" / "README.md", TRAINGEN_PARITY_ORDER
    )
    for path in sorted((REPO_ROOT / "models").glob("*/README.md")):
        _assert_model_order(path)
    _assert_hub_badge_status()
    _assert_badge_links()


def main() -> int:
    try:
        check()
    except AssertionError as exc:
        print(exc, file=sys.stderr)
        return 1
    print("README badge checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
