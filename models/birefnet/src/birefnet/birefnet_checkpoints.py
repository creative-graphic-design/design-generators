"""Pinned public BiRefNet checkpoints and their reference revisions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

from laygen.nn.swin_transformer import SwinArchitecture


@dataclass(frozen=True)
class Checkpoint:
    """A Hugging Face checkpoint pinned to immutable source revisions."""

    repository: str
    revision: str
    backbone: SwinArchitecture
    image_size: tuple[int, int] = (1024, 1024)
    license: Literal["mit", "other"] = "mit"


CHECKPOINTS: Final[dict[str, Checkpoint]] = {
    "BiRefNet": Checkpoint(
        "ZhengPeng7/BiRefNet",
        "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4",
        "swin_large_patch4_window12_384",
    ),
    "BiRefNet_HR": Checkpoint(
        "ZhengPeng7/BiRefNet_HR",
        "a7a562f6fd16021180f2f4348f4de003a2d3d1e1",
        "swin_large_patch4_window12_384",
        (2048, 2048),
    ),
    "BiRefNet-portrait": Checkpoint(
        "ZhengPeng7/BiRefNet-portrait",
        "b6561965a70070d9143fd9e558f6ca3c481510db",
        "swin_large_patch4_window12_384",
    ),
    "BiRefNet-matting": Checkpoint(
        "ZhengPeng7/BiRefNet-matting",
        "eccde0a8cbdce7ac5fecfeb06340fe7b949e85d9",
        "swin_large_patch4_window12_384",
    ),
    "BiRefNet_HR-matting": Checkpoint(
        "ZhengPeng7/BiRefNet_HR-matting",
        "5d6b6f8adcb5b417c871b1d84ceaae9871355b7f",
        "swin_large_patch4_window12_384",
        (2048, 2048),
    ),
    "BiRefNet_dynamic": Checkpoint(
        "ZhengPeng7/BiRefNet_dynamic",
        "280306042f57b7a33854319da62fd86aaa89ec4c",
        "swin_large_patch4_window12_384",
    ),
    "BiRefNet_dynamic-matting": Checkpoint(
        "ZhengPeng7/BiRefNet_dynamic-matting",
        "074df545be87034e74a96bf71566ecbbc4c15f0a",
        "swin_large_patch4_window12_384",
    ),
    "BiRefNet_lite": Checkpoint(
        "ZhengPeng7/BiRefNet_lite",
        "aa62cd87eafb9cc43056d08ef3615a14628b831d",
        "swin_tiny_patch4_window7_224",
    ),
    "BiRefNet_lite-2K": Checkpoint(
        "ZhengPeng7/BiRefNet_lite-2K",
        "3f789d2ba403e2ee59ce08ee9250d4c1c590b418",
        "swin_tiny_patch4_window7_224",
        (1440, 2560),
    ),
    "BiRefNet_lite-matting": Checkpoint(
        "ZhengPeng7/BiRefNet_lite-matting",
        "99c33412e3f58e1f33187abdc8c435c645243690",
        "swin_tiny_patch4_window7_224",
    ),
    "BiRefNet-HRSOD": Checkpoint(
        "ZhengPeng7/BiRefNet-HRSOD",
        "8a0b1035861383b8a63a622a89a015419194e68d",
        "swin_large_patch4_window12_384",
    ),
    "BiRefNet-DIS5K": Checkpoint(
        "ZhengPeng7/BiRefNet-DIS5K",
        "343602b3219a0e905a86c5012935d5a4a0882390",
        "swin_large_patch4_window12_384",
    ),
    "BiRefNet-COD": Checkpoint(
        "ZhengPeng7/BiRefNet-COD",
        "6aa747035f7b70caa1c66cd5c128d6e9c654ddd0",
        "swin_large_patch4_window12_384",
    ),
    "BiRefNet-legacy": Checkpoint(
        "ZhengPeng7/BiRefNet-legacy",
        "39bdbfc112efe2b2da0da75522fb3d5c51993f3a",
        "swin_large_patch4_window12_384",
    ),
    "BiRefNet-DIS5K-TR_TEs": Checkpoint(
        "ZhengPeng7/BiRefNet-DIS5K-TR_TEs",
        "487f440314ea7ab8ea7d184861953a4010b55587",
        "swin_large_patch4_window12_384",
        license="other",
    ),
    "BiRefNet_512x512": Checkpoint(
        "ZhengPeng7/BiRefNet_512x512",
        "678c37f9158280a2b3000b566ecd12bfbfd1a09c",
        "swin_large_patch4_window12_384",
        (512, 512),
    ),
}
