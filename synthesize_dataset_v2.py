# -*- coding: utf-8 -*-
"""印章文档合成数据集生成 v2：颜色 / 墨量解耦 + 物理一致的 Alpha 融合 + 域增强。

本版本在 ``synthesize_dataset_v1.py`` 基础上修正了以下问题：

1. **颜色与墨量解耦**
   v1 把渐变直接乘进印章 RGB，又从乘过渐变的图反推 α，导致“淡处既暗又透明”
   的双重衰减。v2 把印章统一表示为 ``(color, alpha)``：

   - 白底扫描印章：``alpha = (255 - min(B,G,R)) / norm``，再对颜色做
     un-premultiply，得到“纯印泥色 + 覆盖度”；
   - 纯形状标签：``alpha = 形状掩膜 × 渐变``，``color = 随机印泥色``，
     不再从颜色反推 α。

   融合时 ``out = doc*(1-α) + color*α``，淡处是“少量纯红”，而不是“暗红块”。

2. **RGBA 透明背景 / 阈值背景检测**
   背景判定只用 RGB，A 通道单独作为覆盖度；背景阈值使用 248，并在阈值失效时
   用大津法兜底。透明背景不会再因为 A=0 而被判成“非白”，进而整图变成掩膜。

3. **alpha 归一化更稳健**
   白底扫描印章一律除以 255，保留真实墨量（最深只有 0.8 就保持 0.8）；
   只有形状标签才把 alpha 归一化到 1，并用 99 分位而不是 max，抗噪点。

4. **输出尺寸与增强后的印章一致**
   先对印章做增强，再按增强后印章的高宽随机裁剪一块同尺寸文档区域，二者
   直接融合，全程不做缩放；image / mask / clean 三者尺寸与增强后的印章一致。
   文档小于印章时用纸面色补齐（仍不缩放）。增强后的印章尺寸会随旋转、尺度
   增强变化；如需固定尺寸，可把 ``max_angle`` 设为 0 并调整尺度增强范围。

5. **几何增强更贴近真实盖章**
   旋转限制在 ±20°（可配），默认不翻转；新增边缘晕染、重影/双印、局部缺墨、
   alpha 噪声。

6. **文档端域增强**
   亮度/对比度、Gamma、光照不均、轻微模糊、高斯噪声、JPEG 伪影，缩小合成域
   与真实域的 gap。

7. **融合方式显式可选**
   ``alpha``（默认，v1 语义的修正版）/ ``multiply``（保留黑字，更像透明颜料）
   / ``darken``。

8. **其他**
   - 进程内缓存改为 LRU，并支持文档降采样，降低多进程 OOM 风险；
   - ``build_dataset`` 与 CLI 默认值统一；
   - 可选输出 YOLO 格式 bbox 标签（``boxes/{name}.txt``）；
   - 输出 ``meta.json`` 记录配置，便于论文实验复现。

输出结构::

    dataset/
    ├── images/000000.png   # 带章合成图
    ├── masks/000000.png    # GT 印章掩膜（0/255）
    ├── clean/000000.png    # 与带章图同一背景的干净图（已做文档增强）
    ├── boxes/000000.txt    # 可选：YOLO bbox（class cx cy w h，归一化）
    └── meta.json           # 生成配置与统计

用法::

    from synthesize_dataset_v2 import build_dataset

    build_dataset("assets", "seals", "dataset", repeat=5, seed=0)
    build_dataset("assets", "seals", "dataset", repeat=5, seed=0, workers=8)

命令行::

    python synthesize_dataset_v2.py assets seals -o dataset --repeat 5 --seed 0 -j 8

Windows 下在其他脚本中调用 ``build_dataset`` 时，请放在 ``if __name__ == "__main__":`` 内。

注意：``split_dataset.py`` 目前只处理 images/masks/clean 三个子目录，若启用了
``save_boxes=True``，划分数据集时需要把 ``boxes`` 一并加入其 ``SUBDIRS``。
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from collections import OrderedDict
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import cv2
import numpy as np

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

# ------------------------------------------------------------------
# 默认参数：build_dataset 与 CLI 共用，避免两处默认值不一致
# ------------------------------------------------------------------
DEFAULT_FLIP_P = 0.0
DEFAULT_OPACITY_RANGE = (0.5, 1.0)
DEFAULT_MAX_ANGLE = 20.0
DEFAULT_BLEND_MODE = "alpha"
DEFAULT_GT_THRESHOLD = 0.25
DEFAULT_CACHE_SIZE = 8
DEFAULT_SEAL_CACHE_SIZE = 64
DEFAULT_DOC_MAX_SIDE = 0
DEFAULT_MIN_GT_AREA = 16

BG_THRESHOLD = 248.0   # 背景判定阈值（RGB 三通道都 >= 该值才视为纸面）

DEFAULT_AUG: Dict[str, object] = {
    # 几何
    "scale_range": (0.5, 1.4),
    "translate": 0.08,
    # colorize 标签的 alpha 渐变
    "gradient_low": (0.60, 0.90),
    # 边缘晕染 / 重影 / 缺墨 / 噪声
    "bleed_p": 0.50,
    "bleed_sigma": (0.3, 1.2),
    "ghost_p": 0.15,
    "ghost_shift": 0.03,
    "ghost_weight": (0.15, 0.45),
    "dropout_p": 0.25,
    "dropout_max": 3,
    "alpha_noise_p": 0.30,
    "alpha_noise_sigma": 0.03,
    # 颜色抖动
    "jitter_hue": 6.0,
    "jitter_sat": (0.85, 1.15),
    "jitter_val": (0.85, 1.15),
    # 文档端增强
    "doc_aug": True,
    "doc_gain": (0.90, 1.10),
    "doc_bias": (-12.0, 12.0),
    "doc_gamma_p": 0.40,
    "doc_gamma": (0.85, 1.20),
    "doc_illum_p": 0.40,
    "doc_illum_amp": 0.12,
    "doc_blur_p": 0.20,
    "doc_blur_sigma": (0.3, 0.8),
    "doc_noise_p": 0.30,
    "doc_noise_sigma": (2.0, 6.0),
    "doc_jpeg_p": 0.30,
    "doc_jpeg_quality": (60, 95),
}


class SealAsset(NamedTuple):
    """一个印章资产：纯印泥色图 + 逐像素覆盖度（墨量）。

    ``color`` 为 None 表示“形状标签”，需在增强时随机生成印泥色；
    ``alpha`` 为 float32，范围 0~1，表示印泥覆盖度，而不是颜色深浅。
    """

    color: Optional[np.ndarray]
    alpha: np.ndarray
    colorize: bool


# ------------------------------------------------------------------
# 基础 I/O
# ------------------------------------------------------------------
def _imread(path: str, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    """读取图像，兼容中文路径。"""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, flags) if data.size else None
    if img is None:
        raise IOError("图像读取失败: {}".format(path))
    return img


def _imwrite(path: str, image: np.ndarray) -> None:
    """保存图像（PNG 无损），兼容中文路径。"""
    ext = os.path.splitext(path)[1].lower() or ".png"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        raise IOError("图像编码失败: {}".format(path))
    buf.tofile(path)


def _list_images(directory: str, exts: Sequence[str] = IMAGE_EXTS) -> List[str]:
    paths: List[str] = []
    for root, _dirs, names in os.walk(directory):
        for name in names:
            if os.path.splitext(name)[1].lower() in exts:
                paths.append(os.path.join(root, name))
    return sorted(paths)


# ------------------------------------------------------------------
# 印章加载：输出 (color, alpha) 解耦表示
# ------------------------------------------------------------------
def _robust_background(bgr: np.ndarray, threshold: float) -> np.ndarray:
    """估计背景掩膜（True=纸面/透明区域）。

    先用“三通道都接近白色”的阈值，阈值失效（近白背景几乎没有）时，
    对彩色紧贴裁剪的印章直接视为整图都是印章；对灰底扫描图用大津法兜底。
    """
    bg = np.all(bgr >= threshold, axis=2)
    frac = float(bg.mean())
    if frac >= 0.9995:
        return bg
    if frac >= 0.005:
        return bg

    # 近白背景太少：判断是“紧贴裁剪的印章”还是“灰底扫描”
    hsv = cv2.cvtColor(bgr.astype(np.uint8), cv2.COLOR_BGR2HSV)
    if float(np.median(hsv[:, :, 1])) >= 80.0 or float(np.median(bgr.min(axis=2))) <= 60.0:
        return np.zeros_like(bg)

    gray = cv2.cvtColor(bgr.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    _thr, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = binary == 0
    ink_frac = float(ink.mean())
    if ink_frac < 0.02:
        return np.ones_like(bg)
    if ink_frac > 0.98:
        return np.zeros_like(bg)
    return ~ink


def _normalize_alpha(alpha: np.ndarray) -> np.ndarray:
    """把形状标签的 alpha 峰值拉到 1（仅用于标签图）。

    用非零像素的 99 分位而不是 max，避免单个噪点把整体拉暗。
    """
    values = alpha[alpha > 1e-6]
    if values.size == 0:
        return alpha.astype(np.float32)
    peak = float(np.percentile(values, 99.0))
    if peak <= 1e-6:
        return alpha.astype(np.float32)
    return np.clip(alpha / peak, 0.0, 1.0).astype(np.float32)


def _opaque_ink(bgr: np.ndarray, region: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """从不透明白底印章估计 (纯印泥色, 覆盖度)。

    ``density = 255 - min(B,G,R)`` 表示“离白色有多远”，即墨量，一律除以 255，
    保留真实墨量（最深只有 0.8 就保持 0.8，不再被 max/peak 拉满）。
    颜色用 un-premultiply：``color = (pixel - 255*(1-alpha)) / alpha``，
    这样淡处 alpha 低但颜色仍是饱和印泥色。
    """
    mn = bgr.min(axis=2)
    density = 255.0 - mn
    density[~region] = 0.0

    if not region.any():
        return bgr.astype(np.uint8), np.zeros(region.shape, np.float32)

    alpha = np.clip(density / 255.0, 0.0, 1.0).astype(np.float32)
    alpha[~region] = 0.0

    a = alpha[..., None]
    color = np.where(a > 1e-3,
                     (bgr - 255.0 * (1.0 - a)) / np.maximum(a, 1e-3),
                     bgr)
    color = np.clip(color, 0.0, 255.0)

    # 极淡处的 un-premultiply 噪声很大，用墨水主体色填充
    strong = region & (alpha >= 0.5)
    if strong.any():
        med = np.median(color[strong], axis=0)
        color[alpha < 0.15] = med

    return color.astype(np.uint8), alpha


def _asset_from_alpha(bgr: np.ndarray, a_ch: np.ndarray) -> SealAsset:
    """处理带真实 alpha 通道的 PNG：A 通道即覆盖度。"""
    transp = a_ch < 0.05
    premultiplied = bool(transp.any() and bgr[transp].mean() < 20.0)
    if premultiplied:
        color = bgr / np.maximum(a_ch[..., None], 1e-3)
    else:
        color = bgr.copy()
    color = np.clip(color, 0.0, 255.0)

    strong = a_ch > 0.5
    if strong.any():
        med = np.median(color[strong], axis=0)
        color[a_ch < 0.15] = med
        sat = float(med.max() - med.min())
        mean = float(med.mean())
        # 透明底 + 纯白/纯黑形状：这是标签，需要随机印泥色
        if float(med.min()) > 240.0 or (sat < 20.0 and mean < 100.0):
            return SealAsset(None, _normalize_alpha(a_ch), True)

    alpha = np.clip(a_ch, 0.0, 1.0).astype(np.float32)
    return SealAsset(color.astype(np.uint8), alpha, False)


def load_seal(path: str, bg_threshold: float = BG_THRESHOLD) -> SealAsset:
    """加载印章，返回 ``SealAsset(color, alpha, colorize)``。

    - 单通道：视为二值标签，alpha = (img > 127)，随机印泥色；
    - 四通道：若存在真正的透明区域，A 通道作为覆盖度；否则按白底图处理；
    - 三通道：白底彩色印章按墨量估计覆盖度并 un-premultiply；纯白/纯黑
      形状标签则改用随机印泥色。
    """
    img = _imread(path, cv2.IMREAD_UNCHANGED)
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[:, :, 0]
    if img.ndim == 2:
        alpha = np.where(img > 127, 1.0, 0.0).astype(np.float32)
        return SealAsset(None, alpha, True)

    if img.ndim == 3 and img.shape[2] == 2:  # 灰度 + alpha
        gray = img[:, :, 0]
        img = np.dstack([gray, gray, gray, img[:, :, 1]])
    if img.ndim == 3 and img.shape[2] > 4:
        img = img[:, :, :4]

    bgr = img[:, :, :3].astype(np.float32)
    bg = _robust_background(bgr, bg_threshold)
    region = ~bg
    h, w = bg.shape

    if img.shape[2] == 4:
        a_ch = img[:, :, 3].astype(np.float32) / 255.0
        transparent_frac = float(np.mean(a_ch < 0.05))
        # 只有真正透明的像素占比 >0.5% 时才认为 A 通道是覆盖度，
        # 避免“不透明白底 + 抗锯齿软边”被误判成整张图都是印章。
        if transparent_frac > 0.005:
            return _asset_from_alpha(bgr, a_ch)

    if not region.any():
        return SealAsset(None, np.zeros((h, w), np.float32), True)

    med = np.median(bgr[region], axis=0)
    sat = float(med.max() - med.min())
    mean = float(med.mean())

    # 纯白形状标签：只有形状，没有颜色
    if float(med.min()) > 240.0:
        return SealAsset(None, region.astype(np.float32), True)

    # 黑/灰形状标签：用灰度做覆盖度，颜色随机
    if sat < 20.0 and mean < 100.0:
        gray = cv2.cvtColor(bgr.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        alpha = np.clip((255.0 - gray) / 255.0, 0.0, 1.0)
        alpha[~region] = 0.0
        return SealAsset(None, _normalize_alpha(alpha), True)

    color, alpha = _opaque_ink(bgr, region)
    return SealAsset(color, alpha, False)


# ------------------------------------------------------------------
# 颜色 / 渐变 / 几何增强
# ------------------------------------------------------------------
def _random_ink_color(rng: np.random.Generator) -> np.ndarray:
    """随机印泥颜色（BGR）：以红色为主，亮度和饱和度在合理范围内。"""
    if rng.random() < 0.85:
        hue = int(rng.integers(0, 11))
    else:
        hue = int(rng.integers(170, 181))
    sat = int(rng.integers(150, 256))
    val = int(rng.integers(190, 256))  # v1 最低 110，容易生成过暗的“黑红”
    hsv = np.uint8([[[hue, sat, val]]])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]


def _gradient_map(height: int, width: int, rng: np.random.Generator,
                  low_range: Tuple[float, float]) -> np.ndarray:
    """随机方向的线性渐变系数图（low~1.0），用于形状标签的墨量变化。"""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    theta = float(rng.uniform(0.0, 2.0 * np.pi))
    proj = xx * np.cos(theta) + yy * np.sin(theta)
    span = float(proj.max() - proj.min())
    proj = (proj - proj.min()) / (span if span > 1e-6 else 1.0)
    low = float(rng.uniform(low_range[0], low_range[1]))
    return (low + (1.0 - low) * proj).astype(np.float32)


def jitter_color(color: np.ndarray, rng: np.random.Generator,
                 cfg: Dict[str, object]) -> np.ndarray:
    """对印泥色做 HSV 抖动。"""
    hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV).astype(np.float32)
    hue_shift = float(rng.uniform(-float(cfg["jitter_hue"]), float(cfg["jitter_hue"])))
    hsv[:, :, 0] = (hsv[:, :, 0] + hue_shift) % 180.0
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * float(rng.uniform(*cfg["jitter_sat"])), 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * float(rng.uniform(*cfg["jitter_val"])), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def _scale_pair(color: Optional[np.ndarray], alpha: np.ndarray,
                scale: float) -> Tuple[Optional[np.ndarray], np.ndarray]:
    if abs(scale - 1.0) < 1e-3:
        return color, alpha
    h, w = alpha.shape
    size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    if color is not None:
        color = cv2.resize(color, size, interpolation=cv2.INTER_LINEAR)
    alpha = cv2.resize(alpha, size, interpolation=cv2.INTER_LINEAR)
    return color, alpha.astype(np.float32)


def _rotate_pair(color: Optional[np.ndarray], alpha: np.ndarray,
                 angle: float) -> Tuple[Optional[np.ndarray], np.ndarray]:
    if abs(angle) < 1e-3:
        return color, alpha
    h, w = alpha.shape
    center = (w / 2.0 - 0.5, h / 2.0 - 0.5)
    mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos, sin = abs(mat[0, 0]), abs(mat[0, 1])
    new_w = int(np.ceil(h * sin + w * cos))
    new_h = int(np.ceil(h * cos + w * sin))
    mat[0, 2] += new_w / 2.0 - center[0]
    mat[1, 2] += new_h / 2.0 - center[1]
    if color is not None:
        color = cv2.warpAffine(color, mat, (new_w, new_h), flags=cv2.INTER_LINEAR,
                               borderValue=(255, 255, 255))
    alpha = cv2.warpAffine(alpha, mat, (new_w, new_h), flags=cv2.INTER_LINEAR,
                           borderValue=0.0)
    return color, alpha.astype(np.float32)


def _translate_pair(color: Optional[np.ndarray], alpha: np.ndarray,
                    tx: int, ty: int) -> Tuple[Optional[np.ndarray], np.ndarray]:
    if tx == 0 and ty == 0:
        return color, alpha
    mat = np.float32([[1, 0, tx], [0, 1, ty]])
    size = (alpha.shape[1], alpha.shape[0])
    if color is not None:
        color = cv2.warpAffine(color, mat, size, flags=cv2.INTER_LINEAR,
                               borderValue=(255, 255, 255))
    alpha = cv2.warpAffine(alpha, mat, size, flags=cv2.INTER_LINEAR, borderValue=0.0)
    return color, alpha.astype(np.float32)


def _augment_alpha(alpha: np.ndarray, rng: np.random.Generator,
                   cfg: Dict[str, object]) -> np.ndarray:
    """对墨量图做真实盖章常见的退化：晕染、重影、缺墨、噪声。"""
    h, w = alpha.shape
    out = alpha.astype(np.float32).copy()
    if h < 3 or w < 3:
        return np.clip(out, 0.0, 1.0)

    # 边缘晕染：印泥在纸上轻微扩散
    if rng.random() < float(cfg["bleed_p"]):
        sigma = float(rng.uniform(*cfg["bleed_sigma"]))
        if sigma > 0.05:
            out = cv2.GaussianBlur(out, (0, 0), sigma)

    # 重影 / 双印：轻微错位的第二次盖印
    if rng.random() < float(cfg["ghost_p"]):
        max_shift = max(1, int(round(float(cfg["ghost_shift"]) * min(h, w))))
        dx = int(rng.integers(-max_shift, max_shift + 1))
        dy = int(rng.integers(-max_shift, max_shift + 1))
        if dx or dy:
            mat = np.float32([[1, 0, dx], [0, 1, dy]])
            shifted = cv2.warpAffine(out, mat, (w, h), flags=cv2.INTER_LINEAR,
                                     borderValue=0.0)
            weight = float(rng.uniform(*cfg["ghost_weight"]))
            out = np.maximum(out, weight * shifted)

    # 局部缺墨：随机椭圆内降低覆盖度
    max_drop = int(cfg["dropout_max"])
    if max_drop > 0 and rng.random() < float(cfg["dropout_p"]):
        ys, xs = np.nonzero(out > 0.2)
        if ys.size:
            n = int(rng.integers(1, max_drop + 1))
            radius = max(3, min(h, w) // 12 + 1)
            for _ in range(n):
                idx = int(rng.integers(0, ys.size))
                cy, cx = int(ys[idx]), int(xs[idx])
                ra = int(rng.integers(2, radius + 1))
                rb = int(rng.integers(2, radius + 1))
                ang = float(rng.uniform(0.0, 180.0))
                strength = float(rng.uniform(0.3, 0.9))
                scratch = np.ones((h, w), np.float32)
                cv2.ellipse(scratch, (cx, cy), (ra, rb), ang, 0, 360,
                            (1.0 - strength), -1)
                out *= scratch

    # 墨量噪声
    if rng.random() < float(cfg["alpha_noise_p"]):
        sigma = float(cfg["alpha_noise_sigma"])
        out += rng.normal(0.0, sigma, out.shape).astype(np.float32)

    return np.clip(out, 0.0, 1.0)


def augment_seal(asset: SealAsset, rng: np.random.Generator,
                 flip_p: float = DEFAULT_FLIP_P,
                 max_angle: float = DEFAULT_MAX_ANGLE,
                 aug: Optional[Dict[str, object]] = None
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """印章端增强，返回 (纯印泥色图, 墨量图)。

    几何变换只作用于 alpha（colorize 的形状标签在最后生成常量颜色）；
    扫描印章的 color 与 alpha 一起变换。颜色和墨量始终分开处理。
    增强后的尺寸就是后续文档裁剪与融合的尺寸，不再额外缩放。
    """
    cfg = DEFAULT_AUG if aug is None else aug
    color = None if asset.color is None else asset.color.copy()
    alpha = np.clip(asset.alpha.astype(np.float32), 0.0, 1.0)

    # 1) 小角度旋转（真实盖章几乎不会倒置）
    angle = float(rng.uniform(-max_angle, max_angle))
    color, alpha = _rotate_pair(color, alpha, angle)

    # 2) 平移（±8% 尺寸），移出画布的部分视为盖印残缺
    h, w = alpha.shape
    tr = float(cfg["translate"])
    tx = int(rng.integers(-max(1, int(w * tr)), max(1, int(w * tr)) + 1))
    ty = int(rng.integers(-max(1, int(h * tr)), max(1, int(h * tr)) + 1))
    color, alpha = _translate_pair(color, alpha, tx, ty)

    # 3) 翻转（默认关闭；文字印章翻转会造成明显分布偏差）
    if rng.random() < flip_p:
        axis = 1 if rng.random() < 0.5 else 0
        if color is not None:
            color = cv2.flip(color, axis)
        alpha = cv2.flip(alpha, axis)

    # 4) 尺度（0.5~1.4 倍），增强后的尺寸即最终合成尺寸
    color, alpha = _scale_pair(color, alpha, float(rng.uniform(*cfg["scale_range"])))
    h, w = alpha.shape

    # 5) 颜色：形状标签生成随机印泥色，扫描印章做颜色抖动
    if color is None:
        ink = _random_ink_color(rng)
        color = np.empty((h, w, 3), np.uint8)
        color[:] = ink
    else:
        color = jitter_color(color, rng, cfg)

    # 6) 形状标签：渐变只乘到墨量上，不乘到颜色上
    if asset.colorize:
        alpha *= _gradient_map(h, w, rng, cfg["gradient_low"])

    # 7) 真实盖章退化
    alpha = _augment_alpha(alpha, rng, cfg)
    alpha[alpha < 0.02] = 0.0
    return color, alpha.astype(np.float32)


# ------------------------------------------------------------------
# 文档端增强
# ------------------------------------------------------------------
def augment_document(doc: np.ndarray, rng: np.random.Generator,
                     cfg: Dict[str, object]) -> np.ndarray:
    """模拟拍照/扫描文档的亮度、光照、噪声与 JPEG 伪影。"""
    if not bool(cfg["doc_aug"]):
        return doc.copy()

    out = doc.astype(np.float32)
    out = out * float(rng.uniform(*cfg["doc_gain"])) + float(rng.uniform(*cfg["doc_bias"]))

    if rng.random() < float(cfg["doc_gamma_p"]):
        gamma = float(rng.uniform(*cfg["doc_gamma"]))
        out = 255.0 * np.power(np.clip(out, 0.0, 255.0) / 255.0, gamma)

    h, w = out.shape[:2]
    if h >= 2 and w >= 2 and rng.random() < float(cfg["doc_illum_p"]):
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        proj = xx * np.cos(theta) + yy * np.sin(theta)
        span = float(proj.max() - proj.min())
        proj = (proj - proj.min()) / (span if span > 1e-6 else 1.0) - 0.5
        amp = float(rng.uniform(-float(cfg["doc_illum_amp"]), float(cfg["doc_illum_amp"])))
        out *= (1.0 + amp * proj)[..., None]

    out = np.clip(out, 0.0, 255.0)

    if h >= 3 and w >= 3 and rng.random() < float(cfg["doc_blur_p"]):
        sigma = float(rng.uniform(*cfg["doc_blur_sigma"]))
        if sigma > 0.05:
            out = cv2.GaussianBlur(out, (0, 0), sigma)

    if rng.random() < float(cfg["doc_noise_p"]):
        sigma = float(rng.uniform(*cfg["doc_noise_sigma"]))
        out += rng.normal(0.0, sigma, out.shape).astype(np.float32)

    out = np.clip(out, 0.0, 255.0).astype(np.uint8)

    # JPEG 伪影：模拟真实扫描/拍照后的压缩
    if rng.random() < float(cfg["doc_jpeg_p"]):
        q_low, q_high = cfg["doc_jpeg_quality"]
        quality = int(rng.integers(int(q_low), int(q_high) + 1))
        ok, buf = cv2.imencode(".jpg", out,
                               [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if decoded is not None:
                out = decoded

    return out


# ------------------------------------------------------------------
# 融合 / GT
# ------------------------------------------------------------------
def alpha_blend(doc: np.ndarray, color: np.ndarray, alpha: np.ndarray,
                opacity: float = 1.0, mode: str = DEFAULT_BLEND_MODE) -> np.ndarray:
    """按逐像素覆盖度融合印章。

    Args:
        doc: 文档背景（BGR）。
        color: 纯印泥色（BGR）。
        alpha: 墨量（0~1）。
        opacity: 全局不透明度系数。
        mode: ``alpha``    ``I = (1-a)*doc + a*color``（默认，v1 语义修正版）；
              ``multiply`` ``I = doc * (1 - a*(1-color/255))``，黑字保持黑色；
              ``darken``   ``I = min(doc, alpha 混合结果)``。
    """
    if opacity <= 0.0:
        return doc.copy()

    a = np.clip(alpha * float(opacity), 0.0, 1.0)[..., None].astype(np.float32)
    d = doc.astype(np.float32)
    c = color.astype(np.float32)

    if mode == "alpha":
        out = d * (1.0 - a) + c * a
    elif mode == "multiply":
        trans = 1.0 - a * (1.0 - c / 255.0)
        out = d * trans
    elif mode == "darken":
        out = np.minimum(d, d * (1.0 - a) + c * a)
    else:
        raise ValueError("未知融合模式: {}".format(mode))

    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _alpha_to_mask(effective_alpha: np.ndarray, threshold: float,
                   min_area: int = DEFAULT_MIN_GT_AREA) -> np.ndarray:
    """按有效覆盖度生成 GT 掩膜，并去掉小噪点。"""
    mask = np.where(effective_alpha >= threshold, 255, 0).astype(np.uint8)
    if mask.any() and min_area > 0:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, n):
            if int(stats[i, cv2.CC_STAT_AREA]) < min_area:
                mask[labels == i] = 0
    return mask


def _bbox_from_mask(mask: np.ndarray) -> Optional[Tuple[float, float, float, float]]:
    """YOLO 格式 bbox：(cx, cy, w, h)，均按图像宽高归一化。"""
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    h, w = mask.shape
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    cx = (x0 + x1 + 1) / 2.0 / float(w)
    cy = (y0 + y1 + 1) / 2.0 / float(h)
    bw = (x1 - x0 + 1) / float(w)
    bh = (y1 - y0 + 1) / float(h)
    return cx, cy, bw, bh


def _pad_document(doc: np.ndarray, min_h: int, min_w: int,
                  rng: np.random.Generator) -> np.ndarray:
    """文档小于印章时用纸面色补齐，保持原分辨率、不做缩放。"""
    h, w = doc.shape[:2]
    if h >= min_h and w >= min_w:
        return doc

    pad_h = max(0, min_h - h)
    pad_w = max(0, min_w - w)
    border = np.concatenate([doc[0, :, :], doc[-1, :, :],
                             doc[:, 0, :], doc[:, -1, :]], axis=0)
    paper = tuple(int(v) for v in np.median(border, axis=0))

    top = int(rng.integers(0, pad_h + 1))
    left = int(rng.integers(0, pad_w + 1))
    return cv2.copyMakeBorder(doc, top, pad_h - top, left, pad_w - left,
                              cv2.BORDER_CONSTANT, value=paper)


def synthesize_sample(
    doc: np.ndarray,
    asset: SealAsset,
    rng: np.random.Generator,
    flip_p: float = DEFAULT_FLIP_P,
    max_angle: float = DEFAULT_MAX_ANGLE,
    opacity_range: Tuple[float, float] = DEFAULT_OPACITY_RANGE,
    blend_mode: str = DEFAULT_BLEND_MODE,
    gt_threshold: float = DEFAULT_GT_THRESHOLD,
    aug: Optional[Dict[str, object]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[Tuple[float, float, float, float]]]:
    """合成单张样本：增强印章 -> 随机裁剪同尺寸文档 -> 文档增强 -> 直接融合。

    文档裁剪块与增强后的印章尺寸完全一致，融合过程不做任何缩放；
    image / mask / clean 三者尺寸相同，且等于增强后的印章尺寸。

    Returns:
        (合成图, GT掩膜, 干净文档裁剪块, YOLO bbox 或 None)
    """
    cfg = DEFAULT_AUG if aug is None else aug

    # 先增强印章，增强后的高宽就是文档裁剪与融合的尺寸
    color, alpha = augment_seal(asset, rng,
                                flip_p=flip_p, max_angle=max_angle, aug=cfg)
    h, w = alpha.shape

    # 文档小于印章时用纸面色补齐（不缩放）
    doc = _pad_document(doc, h, w, rng)
    doc_h, doc_w = doc.shape[:2]
    y1 = int(rng.integers(0, doc_h - h + 1))
    x1 = int(rng.integers(0, doc_w - w + 1))
    crop = doc[y1:y1 + h, x1:x1 + w].copy()

    # 文档端增强（clean 保存增强后的背景，保证与带章图同域）
    clean = augment_document(crop, rng, cfg)

    # 文档块与印章同尺寸，直接逐像素融合，不做缩放或画布填充
    opacity = float(rng.uniform(opacity_range[0], opacity_range[1]))
    image = alpha_blend(clean, color, alpha, opacity, blend_mode)

    effective = alpha * opacity
    gt = _alpha_to_mask(effective, gt_threshold)
    if not gt.any():  # 极淡样本兜底：按原始覆盖度取核心区域
        gt = _alpha_to_mask(alpha, max(0.05, gt_threshold * 0.5))
    bbox = _bbox_from_mask(gt)

    return image, gt, clean, bbox


# ------------------------------------------------------------------
# 多进程：worker 内的进程级 LRU 缓存
# ------------------------------------------------------------------
_CONFIG: Dict[str, object] = {}
_DOC_CACHE: "OrderedDict[str, np.ndarray]" = OrderedDict()
_SEAL_CACHE: "OrderedDict[str, SealAsset]" = OrderedDict()


def _init_worker(config: Dict[str, object]) -> None:
    """进程初始化：写入配置、清空缓存，并限制 OpenCV 内部线程。"""
    global _CONFIG
    _CONFIG = config
    _DOC_CACHE.clear()
    _SEAL_CACHE.clear()
    cv2.setNumThreads(1)


def _cached_doc(path: str) -> np.ndarray:
    """按需读取文档并缓存（LRU），可选降采样以降低多进程内存占用。"""
    if path in _DOC_CACHE:
        _DOC_CACHE.move_to_end(path)
        return _DOC_CACHE[path]

    doc = _imread(path, cv2.IMREAD_COLOR)
    max_side = int(_CONFIG.get("doc_max_side", DEFAULT_DOC_MAX_SIDE))
    if max_side > 0:
        h, w = doc.shape[:2]
        if max(h, w) > max_side:
            scale = max_side / float(max(h, w))
            doc = cv2.resize(doc, (max(1, int(round(w * scale))),
                                   max(1, int(round(h * scale)))),
                             interpolation=cv2.INTER_AREA)

    cap = max(1, int(_CONFIG.get("cache_size", DEFAULT_CACHE_SIZE)))
    _DOC_CACHE[path] = doc
    while len(_DOC_CACHE) > cap:
        _DOC_CACHE.popitem(last=False)
    return doc


def _cached_seal(path: str) -> SealAsset:
    if path in _SEAL_CACHE:
        _SEAL_CACHE.move_to_end(path)
        return _SEAL_CACHE[path]

    asset = load_seal(path)
    cap = max(1, int(_CONFIG.get("seal_cache_size", DEFAULT_SEAL_CACHE_SIZE)))
    _SEAL_CACHE[path] = asset
    while len(_SEAL_CACHE) > cap:
        _SEAL_CACHE.popitem(last=False)
    return asset


def _write_box(path: str, bbox: Optional[Tuple[float, float, float, float]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        if bbox is not None:
            f.write("0 {:.6f} {:.6f} {:.6f} {:.6f}\n".format(*bbox))


def _process_sample(task: Tuple[str, str, str, int]) -> Tuple[str, str, str, Optional[str]]:
    """生成并保存单个样本（进程池任务，入参/返回值均可 pickle）。"""
    seal_path, doc_path, name, sample_seed = task
    try:
        asset = _cached_seal(seal_path)
        doc = _cached_doc(doc_path)
        rng = np.random.default_rng(sample_seed)

        image, gt, clean, bbox = synthesize_sample(
            doc, asset, rng,
            flip_p=float(_CONFIG["flip_p"]),
            max_angle=float(_CONFIG["max_angle"]),
            opacity_range=tuple(_CONFIG["opacity_range"]),      # type: ignore[arg-type]
            blend_mode=str(_CONFIG["blend_mode"]),
            gt_threshold=float(_CONFIG["gt_threshold"]),
            aug=_CONFIG["aug"],                                  # type: ignore[arg-type]
        )

        _imwrite(os.path.join(str(_CONFIG["images"]), name + ".png"), image)
        _imwrite(os.path.join(str(_CONFIG["masks"]), name + ".png"), gt)
        if bool(_CONFIG["save_clean"]):
            _imwrite(os.path.join(str(_CONFIG["clean"]), name + ".png"), clean)
        if bool(_CONFIG["save_boxes"]):
            _write_box(os.path.join(str(_CONFIG["boxes"]), name + ".txt"), bbox)

        return name, seal_path, doc_path, None
    except Exception as err:  # 单样本失败只记录，不中断整体
        return name, seal_path, doc_path, "{}: {}".format(type(err).__name__, err)


def _jsonable(value):
    """把配置中的 tuple / numpy 标量转换成可 JSON 序列化的对象。"""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def build_dataset(
    docs_dir: str,
    seals_dir: str,
    output_dir: str,
    repeat: int = 1,
    seed: Optional[int] = None,
    save_clean: bool = True,
    flip_p: float = DEFAULT_FLIP_P,
    opacity_range: Tuple[float, float] = DEFAULT_OPACITY_RANGE,
    max_angle: float = DEFAULT_MAX_ANGLE,
    blend_mode: str = DEFAULT_BLEND_MODE,
    gt_threshold: float = DEFAULT_GT_THRESHOLD,
    doc_aug: bool = True,
    save_boxes: bool = False,
    cache_size: int = DEFAULT_CACHE_SIZE,
    doc_max_side: int = DEFAULT_DOC_MAX_SIDE,
    workers: Optional[int] = None,
) -> Dict[str, object]:
    """批量生成印章合成数据集（多进程并行，颜色 / 墨量解耦融合）。

    先增强印章，再随机裁剪同尺寸文档区域并直接融合，不做缩放；
    image / mask / clean 三者尺寸相同，且等于增强后的印章尺寸。

    Args:
        docs_dir: 无印章文档图像文件夹（递归读取）。
        seals_dir: 印章/印章标签图像文件夹（递归读取）。
        output_dir: 输出根目录，生成 images/ masks/ clean/（可选 boxes/）。
        repeat: 每个印章文件生成多少张样本。
        seed: 随机种子，便于复现（每个任务有独立子种子，与进程数无关）。
        save_clean: 是否保存融合前的干净文档裁剪块。
        flip_p: 水平/垂直翻转概率，默认 0（文字印章翻转不真实）。
        opacity_range: 印章全局不透明度采样区间，默认 (0.5, 1.0)。
        max_angle: 最大旋转角度（度），默认 ±20°。
        blend_mode: ``alpha`` / ``multiply`` / ``darken``。
        gt_threshold: 生成 GT 掩膜的有效覆盖度阈值。
        doc_aug: 是否对文档端做亮度/噪声/JPEG 等域增强。
        save_boxes: 是否额外输出 YOLO bbox 标签。
        cache_size: 每个进程缓存的文档数（LRU）。
        doc_max_side: 文档长边上限，0 表示不降采样。
        workers: 进程数；None 自动（CPU 核数，最多 8），1 表示单进程。

    Returns:
        汇总 dict：docs / seals / total / workers / output_dir / failed 等。

    Note:
        Windows 下若在其他脚本中调用本函数，务必放在 ``if __name__ == "__main__":``
        保护内，否则多进程启动子进程时会重复执行主模块。
    """
    if not os.path.isdir(docs_dir):
        raise NotADirectoryError("文档文件夹不存在: {}".format(docs_dir))
    if not os.path.isdir(seals_dir):
        raise NotADirectoryError("印章文件夹不存在: {}".format(seals_dir))
    if blend_mode not in ("alpha", "multiply", "darken"):
        raise ValueError("blend_mode 仅支持 alpha / multiply / darken")

    docs = _list_images(docs_dir)
    seals = _list_images(seals_dir)
    if not docs:
        raise ValueError("文档文件夹中没有图像: {}".format(docs_dir))
    if not seals:
        raise ValueError("印章文件夹中没有图像: {}".format(seals_dir))

    low, high = float(opacity_range[0]), float(opacity_range[1])
    if not 0.0 <= low <= high <= 1.0:
        raise ValueError("opacity_range 需满足 0 <= min <= max <= 1，当前为 {}".format(opacity_range))
    if not 0.0 <= max_angle <= 180.0:
        raise ValueError("max_angle 需在 [0, 180] 内")
    if not 0.0 < gt_threshold <= 1.0:
        raise ValueError("gt_threshold 需在 (0, 1] 内")
    if int(cache_size) < 1:
        raise ValueError("cache_size 至少为 1")
    if int(doc_max_side) < 0:
        raise ValueError("doc_max_side 不能为负")

    out_images = os.path.join(output_dir, "images")
    out_masks = os.path.join(output_dir, "masks")
    out_clean = os.path.join(output_dir, "clean")
    out_boxes = os.path.join(output_dir, "boxes")
    os.makedirs(out_images, exist_ok=True)
    os.makedirs(out_masks, exist_ok=True)
    if save_clean:
        os.makedirs(out_clean, exist_ok=True)
    if save_boxes:
        os.makedirs(out_boxes, exist_ok=True)

    repeat = max(1, int(repeat))
    failed: List[Dict[str, str]] = []

    # 父进程先校验印章，过滤空掩膜/损坏文件
    valid_seals: List[str] = []
    for seal_path in seals:
        try:
            asset = load_seal(seal_path)
            if float(asset.alpha.max()) < 0.05 or int(np.count_nonzero(asset.alpha > 0.05)) < 8:
                failed.append({"file": seal_path, "error": "印章覆盖度为空或过小"})
            else:
                valid_seals.append(seal_path)
        except Exception as err:
            failed.append({"file": seal_path, "error": "{}: {}".format(type(err).__name__, err)})

    if not valid_seals:
        raise ValueError("没有可用的印章图像: {}".format(seals_dir))

    total = len(valid_seals) * repeat
    default_workers = max(1, min(os.cpu_count() or 1, 8))
    worker_count = default_workers if workers is None else int(workers)
    worker_count = max(1, min(worker_count, total))

    aug = dict(DEFAULT_AUG)
    aug["doc_aug"] = bool(doc_aug)

    config: Dict[str, object] = {
        "images": out_images,
        "masks": out_masks,
        "clean": out_clean,
        "boxes": out_boxes,
        "save_clean": save_clean,
        "save_boxes": save_boxes,
        "flip_p": float(flip_p),
        "opacity_range": (low, high),
        "max_angle": float(max_angle),
        "blend_mode": blend_mode,
        "gt_threshold": float(gt_threshold),
        "cache_size": int(cache_size),
        "seal_cache_size": DEFAULT_SEAL_CACHE_SIZE,
        "doc_max_side": int(doc_max_side),
        "aug": aug,
    }

    def _tasks():
        gen_rng = np.random.default_rng(seed)
        for index in range(total):
            seal_path = valid_seals[index // repeat]
            doc_path = docs[int(gen_rng.integers(0, len(docs)))]
            yield (seal_path, doc_path, "{:06d}".format(index),
                   int(gen_rng.integers(0, 2 ** 31 - 1)))

    finished = 0
    if worker_count == 1:
        _init_worker(config)
        for task in _tasks():
            _name, seal_path, doc_path, err = _process_sample(task)
            if err:
                failed.append({"file": "{} -> {}".format(seal_path, doc_path), "error": err})
            else:
                finished += 1
    else:
        pool = mp.Pool(processes=worker_count, initializer=_init_worker, initargs=(config,))
        try:
            for _name, seal_path, doc_path, err in pool.imap_unordered(
                    _process_sample, _tasks(), chunksize=8):
                if err:
                    failed.append({"file": "{} -> {}".format(seal_path, doc_path), "error": err})
                else:
                    finished += 1
        finally:
            pool.close()
            pool.join()

    summary: Dict[str, object] = {
        "docs": len(docs),
        "seals": len(seals),
        "valid_seals": len(valid_seals),
        "repeat": repeat,
        "total": finished,
        "workers": worker_count,
        "output_dir": os.path.abspath(output_dir),
        "failed": failed,
    }

    # 记录配置，便于论文实验复现
    meta = {
        "script": "synthesize_dataset_v2.py",
        "version": 2,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": seed,
        "config": _jsonable({k: v for k, v in config.items()
                             if k not in ("images", "masks", "clean", "boxes")}),
        "summary": _jsonable(summary),
    }
    with open(os.path.join(output_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="颜色/墨量解耦的印章合成数据集生成 v2")
    parser.add_argument("docs", help="无印章文档图像文件夹")
    parser.add_argument("seals", help="印章/印章标签图像文件夹")
    parser.add_argument("-o", "--output", default="dataset", help="输出文件夹")
    parser.add_argument("--repeat", type=int, default=1, help="每个印章文件生成的样本数")
    parser.add_argument("--seed", type=int, default=None, help="随机种子")
    parser.add_argument("--flip-p", type=float, default=DEFAULT_FLIP_P, help="翻转概率，默认 0")
    parser.add_argument("--opacity-min", type=float, default=DEFAULT_OPACITY_RANGE[0],
                        help="印章最小不透明度")
    parser.add_argument("--opacity-max", type=float, default=DEFAULT_OPACITY_RANGE[1],
                        help="印章最大不透明度")
    parser.add_argument("--max-angle", type=float, default=DEFAULT_MAX_ANGLE,
                        help="最大旋转角度（度），默认 20")
    parser.add_argument("--blend", choices=["alpha", "multiply", "darken"],
                        default=DEFAULT_BLEND_MODE, help="融合模式，默认 alpha")
    parser.add_argument("--gt-threshold", type=float, default=DEFAULT_GT_THRESHOLD,
                        help="GT 掩膜的有效覆盖度阈值")
    parser.add_argument("--no-doc-aug", action="store_true", help="关闭文档端域增强")
    parser.add_argument("--save-boxes", action="store_true", help="额外输出 YOLO bbox 标签")
    parser.add_argument("--cache-size", type=int, default=DEFAULT_CACHE_SIZE,
                        help="每个进程缓存的文档数")
    parser.add_argument("--doc-max-side", type=int, default=DEFAULT_DOC_MAX_SIDE,
                        help="文档长边上限，0 表示不降采样")
    parser.add_argument("--no-clean", action="store_true", help="不保存干净文档裁剪块")
    parser.add_argument("-j", "--workers", type=int, default=0,
                        help="并行进程数，0=自动（CPU 核数，最多 8），1=单进程")
    args = parser.parse_args()

    summary = build_dataset(
        args.docs,
        args.seals,
        args.output,
        repeat=args.repeat,
        seed=args.seed,
        save_clean=not args.no_clean,
        flip_p=args.flip_p,
        opacity_range=(args.opacity_min, args.opacity_max),
        max_angle=args.max_angle,
        blend_mode=args.blend,
        gt_threshold=args.gt_threshold,
        doc_aug=not args.no_doc_aug,
        save_boxes=args.save_boxes,
        cache_size=args.cache_size,
        doc_max_side=args.doc_max_side,
        workers=None if args.workers <= 0 else args.workers,
    )

    print("文档 {} 张，印章 {} 张（可用 {}），每张印章生成 {} 个样本".format(
        summary["docs"], summary["seals"], summary["valid_seals"], summary["repeat"]))
    print("共生成 {} 个样本（{} 进程）-> {}".format(
        summary["total"], summary["workers"], summary["output_dir"]))
    if summary["failed"]:
        print("失败 {} 项:".format(len(summary["failed"])))
        for item in summary["failed"]:
            print("  {} -> {}".format(item["file"], item["error"]))


if __name__ == "__main__":
    main()
