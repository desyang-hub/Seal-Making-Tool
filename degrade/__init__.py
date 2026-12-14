# -*- coding: utf-8 -*-
"""印章数据退化工具。"""

from .realistic import (  # noqa: F401
    DegradeConfig,
    DocumentDegrader,
    PRESET_NAMES,
    degrade_image,
    guess_label_kind,
    normalize_mask,
    preset,
)

__all__ = [
    "DegradeConfig",
    "DocumentDegrader",
    "PRESET_NAMES",
    "degrade_image",
    "guess_label_kind",
    "normalize_mask",
    "preset",
]
