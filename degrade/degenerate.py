# -*- coding: utf-8 -*-
"""旧退化接口兼容层。

早期版本的 ``degrade/degenerate.py`` 直接按 mask 重绘印章颜色，并把
``0/255`` 掩膜当作 ``0/1`` 使用，容易把印章区域涂成纯色块。这里保留原函数名，
内部改为调用 :mod:`degrade.realistic` 的受控退化引擎。

新代码建议直接使用::

    from degrade.realistic import DocumentDegrader, preset

    deg = DocumentDegrader(preset("scan"), seed=0)
    state = deg.sample_state(h, w)
    image, mask, ops = deg.apply_image(image, state, mask)
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .realistic import (  # noqa: F401  （便于旧代码从本模块导入）
    DegradeConfig,
    DocumentDegrader,
    PRESET_NAMES,
    degrade_image,
    normalize_mask,
    preset,
)


def apply_random_aging_degradation(image: np.ndarray,
                                   stamp_mask: Optional[np.ndarray] = None,
                                   preset_name: str = "scan",
                                   seed: Optional[int] = None) -> np.ndarray:
    """对图像施加受控的真实感退化。

    Args:
        image: BGR 图像。
        stamp_mask: 可选的印章掩膜，支持 0/1、0/255 或软掩膜。
        preset_name: ``mild`` / ``scan`` / ``photo`` / ``copy`` / ``aged``。
        seed: 随机种子，便于复现。

    Returns:
        退化后的 BGR 图像。mask 不会被修改。
    """
    out, _ = degrade_image(image, stamp_mask, preset_name=preset_name, seed=seed)
    return out
