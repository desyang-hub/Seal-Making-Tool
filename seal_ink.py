# -*- coding: utf-8 -*-
"""印章“印泥化”：把设计稿印章退化成“印泥盖在纸上”的统计，并支持批量合成。

包含：
1. 单张印章印泥化：``degrade_seal_to_paper`` / ``process_sample``；
2. 批量印章印泥化：``build_ink_dataset``（多进程并行，只输出印章 + mask）；
3. 命令行入口：``python seal_ink.py --seals ... -o output``。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


@dataclass
class SealInkConfig:
    """印章“印泥化”参数。"""

    density_range: Tuple[float, float] = (0.65, 1.0)
    bleed_sigma: Tuple[float, float] = (0.8, 2.0)
    dilate_range: Tuple[float, float] = (1.0, 1.15)
    drop_p: float = 0.05
    illum_strength: float = 0.6
    noise_gain: float = 1.0
    # 未提供背景参考（bg_patch=None）时使用的默认噪声标准差
    noise_sigma: float = 2.0


# ------------------------------------------------------------------
# 输入规整
# ------------------------------------------------------------------
def _to_float_mask(mask: np.ndarray) -> np.ndarray:
    """mask 归一化到 [0,1] float32。兼容 0/255 uint8、0/1、float。"""
    m = mask.astype(np.float32)
    if m.max() > 1.5:
        m = m / 255.0
    return np.clip(m, 0.0, 1.0)


def _as_bgr_float(img: np.ndarray) -> np.ndarray:
    """任意通道/类型转 BGR float32 [0,255]。灰度复制到 3 通道。"""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img.astype(np.float32)


# ------------------------------------------------------------------
# 5 个辅助算子
# ------------------------------------------------------------------
def gaussian_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    """高斯模糊，sigma<=0 时原样返回。"""
    if sigma is None or sigma <= 1e-3:
        return arr
    k = int(max(3, 2 * round(3.0 * sigma) + 1))
    if k % 2 == 0:
        k += 1
    return cv2.GaussianBlur(arr, (k, k), sigmaX=sigma, sigmaY=sigma,
                            borderType=cv2.BORDER_REPLICATE)


def sample_ink_density_field(rng, shape, low=0.65, high=1.0, coarse=4) -> np.ndarray:
    """低频浓淡场：模拟印泥厚度不均。返回 [low, high] 的 H×W float32。

    低频（coarse×coarse）+ 中频（h/16×w/16）两层叠加，避免纯平滑。
    """
    h, w = shape[:2]
    ch, cw = max(2, min(coarse, h)), max(2, min(coarse, w))
    base = rng.uniform(low, high, size=(ch, cw)).astype(np.float32)
    field = cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC)

    ch2, cw2 = max(2, h // 16), max(2, w // 16)
    mid = rng.uniform(low, high, size=(ch2, cw2)).astype(np.float32)
    mid = cv2.resize(mid, (w, h), interpolation=cv2.INTER_CUBIC)

    field = 0.7 * field + 0.3 * mid
    return np.clip(field, low, high).astype(np.float32)


def sample_speckle_field(rng, shape, drop_p=0.05, block=8) -> np.ndarray:
    """飞白/缺墨掩膜，返回 [0,1] float32。drop_p 是被削弱像素的比例。

    用低分辨率随机场插值成块状飞白，避免像素级椒盐感。
    """
    h, w = shape[:2]
    if drop_p <= 0:
        return np.ones((h, w), dtype=np.float32)

    ch, cw = max(2, h // block), max(2, w // block)
    coarse = rng.uniform(0.0, 1.0, size=(ch, cw)).astype(np.float32)
    field = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_LINEAR)

    thr = float(np.quantile(field, drop_p))
    weak = field < thr
    strength = rng.uniform(0.0, 0.4, size=(h, w)).astype(np.float32)  # 削弱后保留 0~0.4
    return np.where(weak, strength, 1.0).astype(np.float32)


def estimate_local_noise(bg_patch, sigma_min=1.0, sigma_max=20.0) -> float:
    """用中值滤波残差的 MAD 估计背景噪声 std（对边缘鲁棒）。

    比"全局 std"准：纸张纹理/文字边缘会被中值滤波保留，残差主要反映噪声。
    """
    gray = bg_patch if bg_patch.ndim == 2 else cv2.cvtColor(bg_patch, cv2.COLOR_BGR2GRAY)
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    med = cv2.medianBlur(gray, 3).astype(np.float32)
    diff = gray.astype(np.float32) - med
    mad = float(np.median(np.abs(diff)))
    sigma = 1.4826 * mad          # MAD -> std 的一致性系数
    return float(np.clip(sigma, sigma_min, sigma_max))


def estimate_illumination(bg_patch, strength=0.6, max_gain=0.25, max_side=256) -> np.ndarray:
    """低频亮度场，归一化到 1 附近。返回 [1-max_gain, 1+max_gain] 的 H×W float32。

    - 先降采样到 max_side 再估计，避免大图高斯核过慢；
    - strength 控制调制幅度，防止把印章拉爆/压死；
    - patch 太小无法估计时返回全 1。
    """
    gray = bg_patch if bg_patch.ndim == 2 else cv2.cvtColor(bg_patch, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    scale = min(1.0, float(max_side) / float(max(h, w)))
    small = gray if scale >= 1.0 else cv2.resize(
        gray, (max(1, int(w * scale)), max(1, int(h * scale))),
        interpolation=cv2.INTER_AREA)

    sigma = max(small.shape) / 12.0
    if sigma < 2.0:
        return np.ones((h, w), dtype=np.float32)

    illum = gaussian_blur(small.astype(np.float32), sigma)
    if scale < 1.0:
        illum = cv2.resize(illum, (w, h), interpolation=cv2.INTER_LINEAR)
    illum = illum / (float(illum.mean()) + 1e-6)
    illum = 1.0 + float(strength) * (illum - 1.0)
    return np.clip(illum, 1.0 - max_gain, 1.0 + max_gain).astype(np.float32)


def sample_illumination_field(rng, shape, strength=0.6, max_gain=0.25,
                              coarse=4) -> np.ndarray:
    """无背景参考时合成一个低频光照场，归一化到 1 附近。"""
    h, w = shape[:2]
    ch, cw = max(2, min(coarse, h)), max(2, min(coarse, w))
    base = rng.uniform(1.0 - max_gain, 1.0 + max_gain,
                       size=(ch, cw)).astype(np.float32)
    field = cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC)
    field = 1.0 + float(strength) * (field - 1.0)
    return np.clip(field, 1.0 - max_gain, 1.0 + max_gain).astype(np.float32)


# ------------------------------------------------------------------
# 主函数：印泥化
# ------------------------------------------------------------------
def degrade_seal_to_paper(
    seal: np.ndarray,
    mask: np.ndarray,
    bg_patch: Optional[np.ndarray],
    rng: np.random.Generator,
    density_range=(0.65, 1.0),
    bleed_sigma=(0.8, 2.0),
    dilate_range=(1.0, 1.15),
    drop_p=0.05,
    illum_strength=0.6,
    noise_gain=1.0,
    return_uint8=True,
    config: Optional[SealInkConfig] = None,
):
    """把"设计稿印章"退化成"印泥盖在纸上"（只做印章退化，不做合成）。

    传入 ``config`` 时使用配置中的参数，其余单个参数将被忽略。

    Args:
        seal: 设计稿印章图。
        mask: 印章掩膜（0/1、0/255 或 float 均可）。
        bg_patch: 可选的背景参考块，用于估计噪声/光照；
            为 ``None`` 时使用 ``config.noise_sigma`` 和合成低频光照。
        rng: 随机数生成器。

    Returns:
        seal_deg:   BGR uint8（或 float32，看 return_uint8），已含噪声/光照；
        alpha_soft: float32 [0,1]，**物理覆盖度 mask**，包含浓淡/渗染/飞白/膨胀。

    注意：alpha_soft 已经包含了全部印章退化信息，下游合成时直接用它做
    alpha blend，不要再从 seal 颜色反推 alpha。
    """
    if config is not None:
        density_range = config.density_range
        bleed_sigma = config.bleed_sigma
        dilate_range = config.dilate_range
        drop_p = config.drop_p
        illum_strength = config.illum_strength
        noise_gain = config.noise_gain
        noise_sigma = config.noise_sigma
    else:
        noise_sigma = 2.0

    seal_f = _as_bgr_float(seal)                 # H×W×3 float32
    alpha = _to_float_mask(mask)                 # H×W float32
    h, w = alpha.shape

    if bg_patch is not None:
        bg_f = _as_bgr_float(bg_patch)
        if bg_f.shape[:2] != (h, w):
            bg_f = cv2.resize(bg_f, (w, h), interpolation=cv2.INTER_LINEAR)
        bg_noise = estimate_local_noise(bg_patch)
        illum = estimate_illumination(bg_patch, strength=float(illum_strength))
    else:
        bg_noise = float(noise_sigma)
        illum = sample_illumination_field(
            rng, (h, w), strength=float(illum_strength))

    # --- 1) 浓淡不均：乘到 alpha 上（颜色不动，靠覆盖度表达浓淡） ---
    density = sample_ink_density_field(rng, (h, w),
                                       low=density_range[0], high=density_range[1])
    alpha = alpha * density

    # --- 2) 边缘渗染：软 alpha + 轻微膨胀 ---
    alpha = gaussian_blur(alpha, float(rng.uniform(*bleed_sigma)))
    alpha = np.clip(alpha * float(rng.uniform(*dilate_range)), 0.0, 1.0)

    # --- 3) 飞白 / 缺墨 ---
    alpha = alpha * sample_speckle_field(rng, (h, w), drop_p=float(drop_p))

    # --- 4) 噪声匹配：印章区域也有和背景同量级的噪声 ---
    noise = rng.normal(0.0, bg_noise * float(noise_gain),
                       size=seal_f.shape).astype(np.float32)
    seal_f = seal_f + noise

    # --- 5) 光照匹配：印章区域受同一低频光照调制 ---
    seal_f = seal_f * illum[..., None]

    seal_f = np.clip(seal_f, 0, 255)
    seal_out = seal_f.astype(np.uint8) if return_uint8 else seal_f
    return seal_out, alpha.astype(np.float32)

# ------------------------------------------------------------------
# 封装：单样本处理
# ------------------------------------------------------------------
def normalize_mask(mask: np.ndarray) -> np.ndarray:
    """把 0/1、0/255、float 掩膜统一成 uint8 0/255。"""
    return (_to_float_mask(mask) > 0.5).astype(np.uint8) * 255


def derive_mask_from_seal(seal: np.ndarray, threshold: int = 245) -> np.ndarray:
    """从印章图推导二值掩膜：RGBA 优先用 alpha，白底图用“非白”区域。"""
    if seal.ndim == 3 and seal.shape[2] == 4:
        alpha = seal[:, :, 3]
        if int(alpha.min()) < 250:
            return (alpha > 127).astype(np.uint8) * 255
    bgr = _as_bgr_float(seal)
    fg = np.min(bgr, axis=2) < float(threshold)
    return fg.astype(np.uint8) * 255


def process_sample(
    seal: np.ndarray,
    mask: Optional[np.ndarray],
    rng: np.random.Generator,
    doc: Optional[np.ndarray] = None,
    config: Optional[SealInkConfig] = None,
) -> Dict[str, np.ndarray]:
    """单张印章印泥化退化，只输出退化后的印章与对应 mask。

    Args:
        seal: 设计稿印章图。
        mask: 印章 mask；``None`` 时自动从印章图推导。
        rng: 随机数生成器。
        doc: 可选的真实文档图，用于裁一块同尺寸背景估计噪声/光照；
            为 ``None`` 时使用 ``config.noise_sigma`` 和合成低频光照。
        config: 印泥化参数。

    Returns:
        dict:
        - ``seal``: 印泥化后的印章（BGR uint8）
        - ``mask``: 对应的物理覆盖度 mask（float32 [0,1]）
    """
    seal_bgr = _as_bgr_float(seal)
    h, w = seal_bgr.shape[:2]
    if mask is None:
        mask_in = derive_mask_from_seal(seal)
    else:
        m = mask
        if m.ndim == 3:
            m = cv2.cvtColor(m[:, :, :3], cv2.COLOR_BGR2GRAY)
        mask_in = _to_float_mask(m)
        if mask_in.shape[:2] != (h, w):
            is_binary = bool(np.all((mask_in == 0.0) | (mask_in == 1.0)))
            interp = cv2.INTER_NEAREST if is_binary else cv2.INTER_LINEAR
            mask_in = cv2.resize(mask_in, (w, h), interpolation=interp)

    bg_patch = None
    if doc is not None:
        doc_f = _as_bgr_float(doc)
        dh, dw = doc_f.shape[:2]
        if dh < h or dw < w:
            scale = max(h / float(dh), w / float(dw))
            new_w = max(w, int(np.ceil(dw * scale)))
            new_h = max(h, int(np.ceil(dh * scale)))
            doc_f = cv2.resize(doc_f, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            dh, dw = doc_f.shape[:2]
        y1 = int(rng.integers(0, dh - h + 1))
        x1 = int(rng.integers(0, dw - w + 1))
        bg_patch = np.clip(doc_f[y1:y1 + h, x1:x1 + w], 0, 255).astype(np.uint8).copy()

    seal_deg, mask_soft = degrade_seal_to_paper(
        seal, mask_in, bg_patch, rng, config=config)
    return {
        "seal": seal_deg,
        "mask": mask_soft.astype(np.float32),
    }


# ------------------------------------------------------------------
# 批量 I/O 与并行处理
# ------------------------------------------------------------------
def read_image(path: str, flags: int = cv2.IMREAD_UNCHANGED) -> np.ndarray:
    """读取图像，兼容中文路径。"""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, flags) if data.size else None
    if img is None:
        raise IOError("读取失败: " + path)
    return img


def write_image(path: str, image: np.ndarray) -> None:
    """写入图像，兼容中文路径并自动创建目录。"""
    ext = os.path.splitext(path)[1].lower() or ".png"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        raise IOError("编码失败: " + path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    buf.tofile(path)


def _index_dir(root: Optional[str]) -> Tuple[Dict[str, str], Dict[str, str]]:
    """返回 (按相对路径去扩展名的索引, 按文件名 stem 的索引)。"""
    by_rel: Dict[str, str] = {}
    by_stem: Dict[str, str] = {}
    if not root:
        return by_rel, by_stem
    for dirpath, _dirs, names in os.walk(root):
        for name in sorted(names):
            if os.path.splitext(name)[1].lower() not in IMAGE_EXTS:
                continue
            path = os.path.join(dirpath, name)
            rel = os.path.relpath(path, root)
            key = os.path.splitext(rel)[0]
            by_rel[key] = path
            stem = os.path.splitext(name)[0]
            by_stem.setdefault(stem, path)
    return by_rel, by_stem


def _lookup(index: Tuple[Dict[str, str], Dict[str, str]], key: str) -> Optional[str]:
    by_rel, by_stem = index
    if key in by_rel:
        return by_rel[key]
    return by_stem.get(os.path.basename(key))


def _list_images(root: str) -> List[str]:
    by_rel, _by_stem = _index_dir(root)
    return [by_rel[key] for key in sorted(by_rel)]


def _sample_seed(base_seed: Optional[int], key: str) -> Optional[int]:
    if base_seed is None:
        return None
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "little")
    return int((int(base_seed) + value) % (2 ** 63 - 1))


def _out_path(root: str, sub: str, name: str, ext: str = ".png") -> str:
    return os.path.join(root, sub, name + ext)


_WORKER: Dict[str, object] = {}
_DOC_CACHE: "OrderedDict[str, np.ndarray]" = OrderedDict()


def _init_worker(config: SealInkConfig, out_root: str, docs: List[str],
                 cache_size: int, mask_npy: bool) -> None:
    _WORKER.clear()
    _DOC_CACHE.clear()
    _WORKER.update({
        "config": config,
        "out_root": out_root,
        "docs": docs,
        "cache_size": cache_size,
        "mask_npy": mask_npy,
    })
    cv2.setNumThreads(1)


def _cached_doc(path: str) -> np.ndarray:
    if path in _DOC_CACHE:
        _DOC_CACHE.move_to_end(path)
        return _DOC_CACHE[path]
    doc = read_image(path, cv2.IMREAD_COLOR)
    cap = max(1, int(_WORKER.get("cache_size", 8)))
    _DOC_CACHE[path] = doc
    while len(_DOC_CACHE) > cap:
        _DOC_CACHE.popitem(last=False)
    return doc


def _process(task: Tuple[str, str, Optional[str], Optional[int]]):
    name, seal_path, mask_path, seed = task
    try:
        rng = np.random.default_rng(seed)
        seal = read_image(seal_path, cv2.IMREAD_UNCHANGED)
        mask = read_image(mask_path, cv2.IMREAD_UNCHANGED) if mask_path else None

        docs = _WORKER["docs"]
        doc = None
        if docs:
            doc_path = docs[int(rng.integers(0, len(docs)))]  # type: ignore[index]
            doc = _cached_doc(doc_path)

        res = process_sample(seal, mask, rng, doc=doc,
                             config=_WORKER["config"])  # type: ignore[arg-type]

        out_root = str(_WORKER["out_root"])
        write_image(_out_path(out_root, "seals", name), res["seal"])
        mask_u8 = np.clip(res["mask"] * 255.0 + 0.5, 0, 255).astype(np.uint8)
        write_image(_out_path(out_root, "masks", name), mask_u8)

        if bool(_WORKER["mask_npy"]):
            npy_path = _out_path(out_root, "masks_npy", name, ".npy")
            parent = os.path.dirname(npy_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            np.save(npy_path, res["mask"])
        return name, None
    except Exception as err:  # 单样本失败只记录，不中断
        return name, "{}: {}".format(type(err).__name__, err)


def _expected_outputs(out_root: str, name: str, mask_npy: bool) -> List[str]:
    paths = [
        _out_path(out_root, "seals", name),
        _out_path(out_root, "masks", name),
    ]
    if mask_npy:
        paths.append(_out_path(out_root, "masks_npy", name, ".npy"))
    return paths


def build_ink_dataset(
    seals_dir: str,
    output_dir: str,
    masks_dir: Optional[str] = None,
    docs_dir: Optional[str] = None,
    repeat: int = 1,
    seed: Optional[int] = None,
    config: Optional[SealInkConfig] = None,
    workers: Optional[int] = None,
    cache_size: int = 8,
    overwrite: bool = False,
    limit: int = 0,
    mask_npy: bool = False,
    save_meta: bool = True,
) -> Dict[str, object]:
    """批量生成印章“印泥化”结果（多进程），只输出印章和对应 mask。

    输出结构::

        output_dir/
        ├── seals/      # 印泥化后的印章图（BGR PNG）
        ├── masks/      # 对应的物理覆盖度 mask（8-bit PNG，0~255）
        ├── masks_npy/  # 可选：float32 mask（--mask-npy）
        └── meta.json

    不做背景裁剪与合成：如果提供了 ``docs_dir``，仅从中随机裁一块背景
    用于估计噪声/光照；不提供时使用 ``config.noise_sigma`` 和合成光照。

    Args:
        seals_dir: 印章设计图文件夹（递归读取）。
        output_dir: 输出根目录。
        masks_dir: 印章 mask 文件夹；不传时自动从印章图推导。
        docs_dir: 可选的文档图文件夹，仅用于噪声/光照参考。
        repeat: 每张印章生成的样本数。
        seed: 随机种子；每个样本由 seed + 输出名派生稳定子种子。
        config: 印泥化参数。
        workers: 进程数；None 自动（CPU 核数，最多 8），1 为单进程。
        cache_size: 每个进程缓存的文档数（LRU）。
        overwrite: 覆盖已存在的输出。
        limit: 只处理前 N 张印章，0 表示全部。
        mask_npy: 是否额外保存 float32 mask 的 .npy。
        save_meta: 是否写 meta.json。
    """
    if not os.path.isdir(seals_dir):
        raise NotADirectoryError("印章文件夹不存在: {}".format(seals_dir))
    if masks_dir is not None and not os.path.isdir(masks_dir):
        raise NotADirectoryError("mask 文件夹不存在: {}".format(masks_dir))
    if docs_dir is not None and not os.path.isdir(docs_dir):
        raise NotADirectoryError("文档文件夹不存在: {}".format(docs_dir))
    repeat = int(repeat)
    if repeat < 1:
        raise ValueError("repeat 必须 >= 1")
    cache_size = int(cache_size)
    if cache_size < 1:
        raise ValueError("cache_size 必须 >= 1")

    cfg = config if config is not None else SealInkConfig()
    if cfg.density_range[0] > cfg.density_range[1]:
        raise ValueError("density_range 下限不能大于上限")
    if cfg.bleed_sigma[0] > cfg.bleed_sigma[1]:
        raise ValueError("bleed_sigma 下限不能大于上限")
    if cfg.dilate_range[0] > cfg.dilate_range[1]:
        raise ValueError("dilate_range 下限不能大于上限")
    if not (0.0 <= cfg.drop_p <= 1.0):
        raise ValueError("drop_p 需在 [0, 1] 内")
    if cfg.illum_strength < 0.0 or cfg.noise_gain < 0.0 or cfg.noise_sigma < 0.0:
        raise ValueError("illum_strength / noise_gain / noise_sigma 不能为负")

    docs: List[str] = []
    if docs_dir is not None:
        docs = _list_images(docs_dir)
        if not docs:
            raise ValueError("文档文件夹中没有图像: {}".format(docs_dir))

    seal_rel, _ = _index_dir(seals_dir)
    mask_idx = _index_dir(masks_dir)
    keys = sorted(seal_rel.keys())
    if limit and limit > 0:
        keys = keys[:int(limit)]
    if not keys:
        raise ValueError("印章文件夹中没有图像: {}".format(seals_dir))

    out_root = os.path.abspath(output_dir)
    os.makedirs(out_root, exist_ok=True)

    tasks: List[Tuple[str, str, Optional[str], Optional[int]]] = []
    missing_masks: List[str] = []
    skipped = 0
    for rel_key in keys:
        seal_path = seal_rel[rel_key]
        mask_path: Optional[str] = None
        if masks_dir is not None:
            mask_path = _lookup(mask_idx, rel_key)
            if mask_path is None:
                missing_masks.append(rel_key)
                continue
        for rep in range(repeat):
            name = rel_key if repeat == 1 else "{}_{:03d}".format(rel_key, rep)
            expected = _expected_outputs(out_root, name, mask_npy)
            if not overwrite and all(os.path.exists(p) for p in expected):
                skipped += 1
                continue
            tasks.append((name, seal_path, mask_path,
                          _sample_seed(seed, name)))

    total = len(tasks)
    worker_count = workers
    if worker_count is None or int(worker_count) <= 0:
        worker_count = max(1, min(os.cpu_count() or 1, 8))
    worker_count = max(1, min(int(worker_count), max(1, total)))

    print("待处理 {} 个样本（跳过已存在 {}，缺 mask {}），{} 进程".format(
        total, skipped, len(missing_masks), worker_count))

    failed: List[Dict[str, str]] = []
    finished = 0
    started = time.time()

    def _consume(result):
        nonlocal finished
        name, err = result
        if err:
            failed.append({"file": name, "error": err})
        else:
            finished += 1
        if (finished + len(failed)) % 200 == 0:
            print("  进度: {}/{}".format(finished + len(failed), total))

    if worker_count == 1 or total == 0:
        _init_worker(cfg, out_root, docs, cache_size, mask_npy)
        for task in tasks:
            _consume(_process(task))
    else:
        with ProcessPoolExecutor(
                max_workers=worker_count,
                initializer=_init_worker,
                initargs=(cfg, out_root, docs, cache_size, mask_npy)) as pool:
            for result in pool.map(_process, tasks, chunksize=8):
                _consume(result)

    elapsed = time.time() - started
    summary: Dict[str, object] = {
        "seals": len(keys),
        "docs": len(docs),
        "repeat": repeat,
        "total": total,
        "finished": finished,
        "skipped": skipped,
        "missing_masks": missing_masks,
        "failed": failed,
        "workers": worker_count,
        "elapsed_sec": round(elapsed, 3),
        "output_dir": out_root,
    }

    if save_meta:
        meta = {
            "script": "seal_ink.py",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "seed": seed,
            "repeat": repeat,
            "config": asdict(cfg),
            "streams": {
                "seals": os.path.abspath(seals_dir),
                "masks": os.path.abspath(masks_dir) if masks_dir else None,
                "docs": os.path.abspath(docs_dir) if docs_dir else None,
            },
            "summary": summary,
        }
        with open(os.path.join(out_root, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    return summary

# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------
def _build_config_from_args(args: argparse.Namespace) -> SealInkConfig:
    cfg = SealInkConfig()
    if args.density_min is not None or args.density_max is not None:
        lo = cfg.density_range[0] if args.density_min is None else args.density_min
        hi = cfg.density_range[1] if args.density_max is None else args.density_max
        cfg.density_range = (float(lo), float(hi))
    if args.bleed_min is not None or args.bleed_max is not None:
        lo = cfg.bleed_sigma[0] if args.bleed_min is None else args.bleed_min
        hi = cfg.bleed_sigma[1] if args.bleed_max is None else args.bleed_max
        cfg.bleed_sigma = (float(lo), float(hi))
    if args.dilate_min is not None or args.dilate_max is not None:
        lo = cfg.dilate_range[0] if args.dilate_min is None else args.dilate_min
        hi = cfg.dilate_range[1] if args.dilate_max is None else args.dilate_max
        cfg.dilate_range = (float(lo), float(hi))
    if args.drop_p is not None:
        cfg.drop_p = float(args.drop_p)
    if args.illum_strength is not None:
        cfg.illum_strength = float(args.illum_strength)
    if args.noise_gain is not None:
        cfg.noise_gain = float(args.noise_gain)
    if args.noise_sigma is not None:
        cfg.noise_sigma = float(args.noise_sigma)
    return cfg


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="印章“印泥化”数据集生成（多进程）")
    parser.add_argument("--seals", required=True, help="印章设计图文件夹")
    parser.add_argument("--masks", default=None,
                        help="印章 mask 文件夹（可选；不传则从印章图推导）")
    parser.add_argument("--docs", default=None,
                        help="可选：文档图文件夹，仅用于估计噪声/光照；"
                             "不传则使用内置合成噪声/光照")
    parser.add_argument("-o", "--output", required=True, help="输出根目录")
    parser.add_argument("--repeat", type=int, default=1,
                        help="每张印章生成的样本数")
    parser.add_argument("--seed", type=int, default=None, help="随机种子")
    parser.add_argument("-j", "--workers", type=int, default=0,
                        help="进程数，0=自动（最多 8），1=单进程")
    parser.add_argument("--cache-size", type=int, default=8,
                        help="每进程缓存的文档数")
    parser.add_argument("--overwrite", action="store_true",
                        help="覆盖已存在的输出")
    parser.add_argument("--limit", type=int, default=0,
                        help="只处理前 N 张印章，0=全部")
    parser.add_argument("--mask-npy", "--alpha-npy", dest="mask_npy",
                        action="store_true",
                        help="额外保存 float32 mask 的 .npy")
    parser.add_argument("--no-meta", action="store_true", help="不写 meta.json")
    parser.add_argument("--density-min", type=float, default=None,
                        help="印泥浓淡场下限，默认 0.65")
    parser.add_argument("--density-max", type=float, default=None,
                        help="印泥浓淡场上限，默认 1.0")
    parser.add_argument("--bleed-min", type=float, default=None,
                        help="边缘渗染 sigma 下限，默认 0.8")
    parser.add_argument("--bleed-max", type=float, default=None,
                        help="边缘渗染 sigma 上限，默认 2.0")
    parser.add_argument("--dilate-min", type=float, default=None,
                        help="膨胀系数下限，默认 1.0")
    parser.add_argument("--dilate-max", type=float, default=None,
                        help="膨胀系数上限，默认 1.15")
    parser.add_argument("--drop-p", type=float, default=None,
                        help="飞白/缺墨比例，默认 0.05")
    parser.add_argument("--illum-strength", type=float, default=None,
                        help="光照匹配强度，默认 0.6")
    parser.add_argument("--noise-gain", type=float, default=None,
                        help="有背景参考时的噪声匹配增益，默认 1.0")
    parser.add_argument("--noise-sigma", type=float, default=None,
                        help="无背景参考时的默认噪声标准差，默认 2.0")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    cfg = _build_config_from_args(args)
    try:
        summary = build_ink_dataset(
            seals_dir=args.seals,
            docs_dir=args.docs,
            output_dir=args.output,
            masks_dir=args.masks,
            repeat=args.repeat,
            seed=args.seed,
            config=cfg,
            workers=None if args.workers <= 0 else args.workers,
            cache_size=args.cache_size,
            overwrite=args.overwrite,
            limit=args.limit,
            mask_npy=args.mask_npy,
            save_meta=not args.no_meta,
        )
    except (ValueError, NotADirectoryError) as err:
        parser.error(str(err))
        return

    print("完成: {} 个样本，跳过 {}，失败 {}，缺 mask {}，用时 {:.2f}s".format(
        summary["finished"], summary["skipped"], len(summary["failed"]),
        len(summary["missing_masks"]), summary["elapsed_sec"]))
    if summary["failed"]:
        print("失败列表（最多显示 10 条）:")
        for item in summary["failed"][:10]:  # type: ignore[index]
            print("  {} -> {}".format(item["file"], item["error"]))
    print("输出目录: {}".format(summary["output_dir"]))


if __name__ == "__main__":
    main()
