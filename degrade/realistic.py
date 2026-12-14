# -*- coding: utf-8 -*-
"""受控的真实文档退化引擎（印章数据专用）。

设计原则
--------
1. **参数有上限**：所有操作的幅度都限制在常见扫描件 / 拍照件的范围内，
   不会把合成图变成“另一类数据”。
2. **可复现**：每条样本由独立随机种子驱动，同一 seed 结果一致。
3. **多流一致**：image / label / mask / pure-seal 共享同一几何变换；
   mask 只用最近邻，绝不插值出非 0/255 值。
   image 与 label 共用同一个 state 时，颗粒/高斯/信号相关/椒盐等随机场
   已在 state 中预采样，可做到**同一套退化参数同步退化**。
4. **不重绘印章**：印章只在原图上做墨量、缺墨、轻微晕染调制，
   不会按 mask 重新填成纯色块，因此不会丢失印章文字和边缘细节。

预设
----
- ``mild``：轻微退化，接近高质量扫描；
- ``scan``：普通办公扫描（默认）；
- ``photo``：手机拍照，光照不均、噪声和透视稍强；
- ``copy``：复印 / 二次扫描，对比度更高、缺墨更明显；
- ``aged``：老旧纸张，泛黄和污渍稍强但仍受控。

典型用法::

    from degrade.realistic import DocumentDegrader, preset

    deg = DocumentDegrader(preset("scan"), seed=0)
    state = deg.sample_state(h, w)
    image, mask, ops = deg.apply_image(image, state, mask)
    # GT 与 image 用同一个 state 同步退化（只差印章本身）
    label = deg.apply_label(label, state, "label_image")

    # 纯印章独立退化（可选）
    pure = deg.apply_seal_image(pure_seal, state)

批量混合多种预设见 ``batch_degenerate.py --preset mix``。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


# ------------------------------------------------------------------
# 配置
# ------------------------------------------------------------------
@dataclass
class DegradeConfig:
    """退化参数。所有区间均为闭区间 ``(min, max)``。"""

    name: str = "scan"

    # ---- 几何 ----
    geom_p: float = 0.60
    angle_range: Tuple[float, float] = (-0.5, 0.5)       # 度
    perspective_p: float = 0.0
    perspective_amp: float = 0.004                      # 相对边长
    resample_p: float = 0.60
    resample_range: Tuple[float, float] = (0.88, 1.0)   # 下采样后回升

    # ---- 亮度 / 色偏 / 光照 ----
    tone_p: float = 1.0
    gain_range: Tuple[float, float] = (0.94, 1.04)
    gamma_range: Tuple[float, float] = (0.93, 1.08)
    tint_p: float = 0.60
    tint_bgr: Tuple[float, float, float] = (-1.5, 0.5, 2.5)  # 满强度时的 BGR 偏移
    shading_p: float = 0.70
    shading_amp: float = 0.05
    vignette_p: float = 0.35
    vignette_amp: float = 0.08

    # ---- 纸张纹理 / 污渍 ----
    grain_p: float = 0.80
    grain_sigma: Tuple[float, float] = (0.6, 2.0)
    grain_blur: Tuple[float, float] = (0.5, 1.5)
    stain_p: float = 0.12
    stain_radius: Tuple[float, float] = (0.02, 0.06)    # 相对短边
    stain_alpha: Tuple[float, float] = (0.03, 0.07)

    # ---- 模糊 ----
    blur_p: float = 0.55
    blur_sigma: Tuple[float, float] = (0.25, 0.80)
    motion_p: float = 0.0
    motion_ksize: Tuple[int, int] = (2, 3)

    # ---- 传感器噪声 ----
    noise_p: float = 0.85
    noise_sigma: Tuple[float, float] = (1.0, 4.0)
    shot_p: float = 0.25
    shot_strength: Tuple[float, float] = (0.02, 0.10)
    sp_p: float = 0.30
    sp_amount: Tuple[float, float] = (0.00002, 0.00020)
    jpeg_p: float = 0.60
    jpeg_quality: Tuple[int, int] = (75, 95)

    # ---- 对比度 ----
    clahe_p: float = 0.15
    clahe_clip: Tuple[float, float] = (1.0, 1.8)

    # ---- 印章墨量（只在 mask 内、且有颜色的像素上生效）----
    seal_density_p: float = 0.60
    seal_density_amp: float = 0.12
    seal_dropout_p: float = 0.20
    seal_dropout_alpha: Tuple[float, float] = (0.05, 0.18)
    seal_bleed_p: float = 0.25
    seal_bleed_sigma: Tuple[float, float] = (0.4, 1.0)


# ------------------------------------------------------------------
# 预设
# ------------------------------------------------------------------
def preset(name: str) -> DegradeConfig:
    """返回命名预设。未知名称抛出 ``ValueError``。"""
    key = str(name).strip().lower()
    base = DegradeConfig(name=key)

    if key == "mild":
        return replace(
            base,
            geom_p=0.35, angle_range=(-0.25, 0.25), resample_p=0.35,
            resample_range=(0.94, 1.0),
            gain_range=(0.97, 1.02), gamma_range=(0.96, 1.04),
            tint_p=0.35, shading_p=0.45, shading_amp=0.03,
            vignette_p=0.20, vignette_amp=0.05,
            grain_sigma=(0.4, 1.2), stain_p=0.06, stain_alpha=(0.02, 0.05),
            blur_p=0.35, blur_sigma=(0.20, 0.55),
            noise_sigma=(0.8, 2.5), shot_p=0.15, shot_strength=(0.01, 0.05),
            sp_p=0.20, sp_amount=(0.00001, 0.00008),
            jpeg_p=0.45, jpeg_quality=(85, 96),
            clahe_p=0.08,
            seal_density_p=0.40, seal_density_amp=0.08,
            seal_dropout_p=0.12, seal_bleed_p=0.15,
        )

    if key == "scan":
        return base

    if key == "photo":
        return replace(
            base,
            geom_p=0.70, angle_range=(-1.2, 1.2),
            perspective_p=0.25, perspective_amp=0.004,
            resample_p=0.20,
            gain_range=(0.90, 1.08), gamma_range=(0.90, 1.12),
            tint_p=0.70, tint_bgr=(-2.0, 0.0, 4.0),
            shading_p=0.85, shading_amp=0.08,
            vignette_p=0.60, vignette_amp=0.12,
            grain_sigma=(1.0, 3.0), stain_p=0.15,
            blur_p=0.30, blur_sigma=(0.30, 1.00),
            noise_sigma=(2.0, 6.0), shot_p=0.40, shot_strength=(0.03, 0.14),
            sp_p=0.35,
            jpeg_p=0.80, jpeg_quality=(70, 92),
            seal_density_p=0.60, seal_density_amp=0.15,
        )

    if key == "copy":
        return replace(
            base,
            geom_p=0.40, angle_range=(-0.4, 0.4),
            resample_p=0.40, resample_range=(0.90, 1.0),
            gain_range=(0.90, 1.00), gamma_range=(1.00, 1.15),
            tint_p=0.20, shading_p=0.30, shading_amp=0.03,
            vignette_p=0.20,
            grain_sigma=(0.5, 1.5), stain_p=0.08,
            blur_p=0.50, blur_sigma=(0.40, 0.90),
            noise_sigma=(1.0, 3.0),
            jpeg_p=0.50, jpeg_quality=(75, 92),
            clahe_p=0.30, clahe_clip=(1.2, 2.2),
            seal_density_p=0.70, seal_density_amp=0.18,
            seal_dropout_p=0.30, seal_dropout_alpha=(0.08, 0.22),
            seal_bleed_p=0.30,
        )

    if key == "aged":
        return replace(
            base,
            geom_p=0.50, angle_range=(-0.6, 0.6),
            resample_p=0.50,
            gain_range=(0.88, 0.98), gamma_range=(0.95, 1.12),
            tint_p=0.90, tint_bgr=(-6.0, 1.0, 10.0),
            shading_p=0.80, shading_amp=0.07,
            vignette_p=0.50, vignette_amp=0.12,
            grain_sigma=(1.0, 3.0),
            stain_p=0.35, stain_radius=(0.03, 0.10), stain_alpha=(0.04, 0.12),
            blur_p=0.50,
            noise_sigma=(1.5, 4.0),
            jpeg_p=0.50, jpeg_quality=(78, 92),
            seal_density_p=0.70, seal_density_amp=0.18,
            seal_dropout_p=0.35, seal_dropout_alpha=(0.08, 0.25),
            seal_bleed_p=0.35,
        )

    raise ValueError(
        "未知预设: {}；可选 mild / scan / photo / copy / aged".format(name))


PRESET_NAMES: Tuple[str, ...] = ("mild", "scan", "photo", "copy", "aged")


# ------------------------------------------------------------------
# 基础工具
# ------------------------------------------------------------------
def _chance(rng: np.random.Generator, p: float) -> bool:
    return float(rng.random()) < float(p)


def _as_bgr(image: np.ndarray) -> np.ndarray:
    """统一成 uint8 BGR；灰度转三通道，RGBA 丢弃 alpha。"""
    if image is None:
        raise ValueError("输入图像为空")
    img = image
    if img.dtype != np.uint8:
        img = img.astype(np.float32)
        if img.size and float(np.nanmax(img)) <= 1.0:
            img = img * 255.0
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 1:
        return cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 4:
        return img[:, :, :3].copy()
    if img.ndim == 3 and img.shape[2] == 3:
        return img.copy()
    raise ValueError("不支持的图像形状: {}".format(img.shape))


def normalize_mask(mask: np.ndarray) -> np.ndarray:
    """把任意二值/软掩膜统一成 uint8 ``{0, 255}``。"""
    if mask is None:
        raise ValueError("mask 为空")
    m = mask
    if m.ndim == 3:
        m = cv2.cvtColor(m[:, :, :3], cv2.COLOR_BGR2GRAY)
    if m.dtype != np.uint8:
        mf = m.astype(np.float32)
        if mf.size and float(np.nanmax(mf)) <= 1.0:
            mf = mf * 255.0
        m = np.clip(mf, 0, 255).astype(np.uint8)
    elif m.size and int(m.max()) <= 1:
        m = m * 255
    return np.where(m > 127, 255, 0).astype(np.uint8)


def guess_label_kind(label: np.ndarray) -> str:
    """粗略判断 labels 是“图像”还是“标签图”。

    - 单通道 -> ``label_map``；
    - 三通道但颜色种类很少（<=64）-> ``label_map``；
    - 其余 -> ``label_image``。
    """
    if label.ndim == 2 or (label.ndim == 3 and label.shape[2] == 1):
        return "label_map"
    flat = label.reshape(-1, label.shape[2])
    if flat.shape[0] > 200000:
        step = max(1, flat.shape[0] // 200000)
        flat = flat[::step]
    if np.unique(flat, axis=0).shape[0] <= 64:
        return "label_map"
    return "label_image"


# ------------------------------------------------------------------
# 退化引擎
# ------------------------------------------------------------------
class DocumentDegrader:
    """有状态的退化器：先采样一次参数，再应用到所有数据流。"""

    def __init__(self, config: Optional[DegradeConfig] = None,
                 seed: Optional[int] = None):
        if config is None:
            config = preset("scan")
        elif isinstance(config, str):
            config = preset(config)
        self.cfg = config
        self.rng = np.random.default_rng(seed)

    # ---------- 低自由度随机场 ----------
    def _smooth_field(self, h: int, w: int, cell_px: float = 64.0) -> np.ndarray:
        """生成平滑随机场，归一化到 [-1, 1]。"""
        gh = max(2, int(np.ceil(h / float(cell_px))) + 1)
        gw = max(2, int(np.ceil(w / float(cell_px))) + 1)
        field = self.rng.normal(0.0, 1.0, (gh, gw)).astype(np.float32)
        field = cv2.GaussianBlur(field, (0, 0), 1.0)
        field = cv2.resize(field, (w, h), interpolation=cv2.INTER_CUBIC)
        peak = float(np.max(np.abs(field)))
        if peak > 1e-6:
            field /= peak
        return field.astype(np.float32)

    def _vignette_map(self, h: int, w: int) -> np.ndarray:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        rx, ry = max(w / 2.0, 1.0), max(h / 2.0, 1.0)
        r = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
        return np.clip((r - 0.55) / 0.80, 0.0, 1.0).astype(np.float32)

    # ---------- 采样 ----------
    def sample_state(self, h: int, w: int) -> Dict[str, object]:
        cfg = self.cfg
        st: Dict[str, object] = {"h": int(h), "w": int(w), "ops": {}}
        ops: Dict[str, float] = st["ops"]  # type: ignore[assignment]

        # 1) 分辨率退化：先降后升，模拟扫描/翻拍
        st["resample"] = None
        if _chance(self.rng, cfg.resample_p):
            factor = float(self.rng.uniform(*cfg.resample_range))
            if factor < 0.999:
                st["resample"] = factor
                ops["resample"] = factor

        # 2) 小角度旋转 + 可选轻透视
        st["geom"] = None
        st["perspective"] = False
        if _chance(self.rng, cfg.geom_p):
            angle = float(self.rng.uniform(*cfg.angle_range))
            max_tx = max(1, int(round(w * 0.004)))
            max_ty = max(1, int(round(h * 0.004)))
            tx = float(self.rng.integers(-max_tx, max_tx + 1))
            ty = float(self.rng.integers(-max_ty, max_ty + 1))
            mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
            mat[0, 2] += tx
            mat[1, 2] += ty

            if _chance(self.rng, cfg.perspective_p):
                amp = float(cfg.perspective_amp)
                src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
                jitter = self.rng.uniform(-amp, amp, (4, 2)).astype(np.float32)
                dst = src + jitter * np.float32([w, h])
                persp = cv2.getPerspectiveTransform(src, dst)
                mat3 = np.vstack([mat, [0.0, 0.0, 1.0]]).astype(np.float64)
                st["geom"] = (persp @ mat3).astype(np.float64)
                st["perspective"] = True
            else:
                st["geom"] = mat.astype(np.float64)
            ops["geometry"] = abs(angle)

        # 3) 亮度 / Gamma / 色偏
        tone = _chance(self.rng, cfg.tone_p)
        st["gain"] = float(self.rng.uniform(*cfg.gain_range)) if tone else 1.0
        st["gamma"] = float(self.rng.uniform(*cfg.gamma_range)) if tone else 1.0
        st["tint"] = None
        if _chance(self.rng, cfg.tint_p):
            strength = float(self.rng.uniform(0.30, 1.0))
            st["tint"] = (np.asarray(cfg.tint_bgr, np.float32) * strength)
            ops["tint"] = strength

        # 4) 低频光照 / 暗角
        st["shading"] = None
        if _chance(self.rng, cfg.shading_p):
            amp = float(cfg.shading_amp) * float(self.rng.uniform(0.5, 1.0))
            st["shading"] = self._smooth_field(h, w, 64.0) * amp
            ops["shading"] = amp
        st["vignette"] = None
        if _chance(self.rng, cfg.vignette_p):
            amp = float(cfg.vignette_amp) * float(self.rng.uniform(0.4, 1.0))
            st["vignette"] = self._vignette_map(h, w) * amp
            ops["vignette"] = amp

        # 5) 纸张颗粒 / 污渍
        st["grain_sigma"] = (float(self.rng.uniform(*cfg.grain_sigma))
                             if _chance(self.rng, cfg.grain_p) else 0.0)
        st["grain_blur"] = float(self.rng.uniform(*cfg.grain_blur))
        stains: List[Tuple[float, float, float, float, float, float,
                            Tuple[int, int, int]]] = []
        if _chance(self.rng, cfg.stain_p):
            n = int(self.rng.integers(1, 3))
            short = max(1, min(h, w))
            for _ in range(n):
                radius = float(self.rng.uniform(*cfg.stain_radius)) * short
                alpha = float(self.rng.uniform(*cfg.stain_alpha))
                cx = float(self.rng.uniform(0, w - 1))
                cy = float(self.rng.uniform(0, h - 1))
                rx = radius * float(self.rng.uniform(0.7, 1.3))
                ry = radius * float(self.rng.uniform(0.7, 1.3))
                angle = float(self.rng.uniform(0, 180))
                # 暖灰 / 淡褐色，BGR
                color = (int(self.rng.integers(120, 165)),
                         int(self.rng.integers(140, 185)),
                         int(self.rng.integers(160, 205)))
                stains.append((cx, cy, rx, ry, angle, alpha, color))
            ops["stains"] = float(len(stains))
        st["stains"] = stains

        # 6) 模糊
        st["blur_sigma"] = 0.0
        if _chance(self.rng, cfg.blur_p):
            st["blur_sigma"] = float(self.rng.uniform(*cfg.blur_sigma))
            ops["blur"] = st["blur_sigma"]
        st["motion"] = None
        if _chance(self.rng, cfg.motion_p):
            k = int(self.rng.integers(cfg.motion_ksize[0], cfg.motion_ksize[1] + 1))
            angle = float(self.rng.uniform(0, 180))
            st["motion"] = (k, angle)
            ops["motion"] = float(k)

        # 7) 噪声
        st["noise_sigma"] = (float(self.rng.uniform(*cfg.noise_sigma))
                             if _chance(self.rng, cfg.noise_p) else 0.0)
        st["shot_strength"] = (float(self.rng.uniform(*cfg.shot_strength))
                               if _chance(self.rng, cfg.shot_p) else 0.0)
        st["sp_amount"] = (float(self.rng.uniform(*cfg.sp_amount))
                           if _chance(self.rng, cfg.sp_p) else 0.0)

        # 预先采样所有随机噪声场：image 与 label 复用同一个 state，
        # 因此颗粒、高斯噪声、信号相关噪声、椒盐噪声的随机场完全一致。
        grain_sigma = float(st["grain_sigma"])
        st["grain_field"] = None
        if grain_sigma > 0.0:
            coarse = self.rng.normal(0.0, grain_sigma, (h, w)).astype(np.float32)
            coarse = cv2.GaussianBlur(coarse, (0, 0), float(st["grain_blur"]))
            fine = self.rng.normal(0.0, grain_sigma * 0.5,
                                   (h, w, 3)).astype(np.float32)
            st["grain_field"] = (coarse[:, :, None] + fine).astype(np.float32)

        noise_sigma = float(st["noise_sigma"])
        st["noise_field"] = (
            self.rng.normal(0.0, noise_sigma, (h, w, 3)).astype(np.float32)
            if noise_sigma > 0.0 else None)

        shot = float(st["shot_strength"])
        st["shot_field"] = (
            self.rng.normal(0.0, 1.0, (h, w, 3)).astype(np.float32)
            if shot > 0.0 else None)

        sp = float(st["sp_amount"])
        st["sp_ys"] = None
        st["sp_xs"] = None
        st["sp_vals"] = None
        if sp > 0.0:
            n = int(sp * h * w)
            if n > 0:
                st["sp_ys"] = self.rng.integers(0, h, n)
                st["sp_xs"] = self.rng.integers(0, w, n)
                st["sp_vals"] = self.rng.choice(
                    np.array([0.0, 255.0], np.float32), n)

        st["jpeg_quality"] = (int(self.rng.integers(cfg.jpeg_quality[0],
                                                    cfg.jpeg_quality[1] + 1))
                              if _chance(self.rng, cfg.jpeg_p) else 0)

        # 8) 轻微局部对比度
        st["clahe_clip"] = (float(self.rng.uniform(*cfg.clahe_clip))
                            if _chance(self.rng, cfg.clahe_p) else 0.0)

        # 9) 印章墨量：平滑场 + 柔和缺墨
        st["seal_density"] = None
        if _chance(self.rng, cfg.seal_density_p):
            amp = float(cfg.seal_density_amp) * float(self.rng.uniform(0.5, 1.0))
            st["seal_density"] = self._smooth_field(h, w, 48.0) * amp
            ops["seal_density"] = amp
        st["seal_dropout"] = None
        if _chance(self.rng, cfg.seal_dropout_p):
            alpha = float(self.rng.uniform(*cfg.seal_dropout_alpha))
            field = self._smooth_field(h, w, 16.0)
            # 只保留正值并压缩，形成局部缺墨
            dropout = np.clip((field - 0.15) / 0.85, 0.0, 1.0) * alpha
            st["seal_dropout"] = dropout.astype(np.float32)
            ops["seal_dropout"] = alpha
        st["seal_bleed_sigma"] = (float(self.rng.uniform(*cfg.seal_bleed_sigma))
                                  if _chance(self.rng, cfg.seal_bleed_p) else 0.0)
        if st["seal_bleed_sigma"] > 0:
            ops["seal_bleed"] = st["seal_bleed_sigma"]

        return st

    # ---------- 几何 ----------
    def apply_geometry(self, image: np.ndarray, state: Dict[str, object],
                       kind: str = "image") -> np.ndarray:
        """把同一几何变换应用到一路数据。

        kind:
            ``image`` / ``label_image``：线性插值、边界反射；
            ``mask`` / ``label_map``：最近邻、边界补 0。
        """
        out = image
        is_map = kind in ("mask", "label_map")
        factor = state.get("resample")
        if factor is not None:
            h, w = out.shape[:2]
            sw = max(1, int(round(w * float(factor))))
            sh = max(1, int(round(h * float(factor))))
            down = cv2.INTER_NEAREST if is_map else cv2.INTER_AREA
            up = cv2.INTER_NEAREST if is_map else cv2.INTER_LINEAR
            out = cv2.resize(out, (sw, sh), interpolation=down)
            out = cv2.resize(out, (w, h), interpolation=up)

        mat = state.get("geom")
        if mat is not None:
            h, w = out.shape[:2]
            if state.get("perspective"):
                out = cv2.warpPerspective(
                    out, np.asarray(mat, np.float64), (w, h),
                    flags=cv2.INTER_NEAREST if is_map else cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT if is_map else cv2.BORDER_REFLECT_101,
                    borderValue=0,
                )
            else:
                out = cv2.warpAffine(
                    out, np.asarray(mat, np.float64)[:2], (w, h),
                    flags=cv2.INTER_NEAREST if is_map else cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT if is_map else cv2.BORDER_REFLECT_101,
                    borderValue=0,
                )

        if kind == "mask":
            out = normalize_mask(out)
        return out

    # ---------- 印章调制 ----------
    @staticmethod
    def _paper_color(image: np.ndarray, region: Optional[np.ndarray] = None) -> np.ndarray:
        if region is not None:
            pixels = image[region < 0.5]
            if pixels.size < 300:
                pixels = image.reshape(-1, image.shape[2])
        else:
            pixels = image.reshape(-1, image.shape[2])
        return np.percentile(pixels, 95, axis=0).astype(np.float32)

    def apply_seal_effects(self, image: np.ndarray, mask: Optional[np.ndarray],
                           state: Dict[str, object],
                           pure_seal: bool = False) -> np.ndarray:
        """只在印章区域做墨量 / 缺墨 / 晕染调制，不重绘颜色。"""
        if pure_seal:
            # 纯印章：自动判断白底 / 黑底，取“非背景”区域
            border = np.concatenate([
                image[:2].reshape(-1, 3), image[-2:].reshape(-1, 3),
                image[:, :2].reshape(-1, 3), image[:, -2:].reshape(-1, 3),
            ], axis=0)
            bg_mean = float(np.median(border, axis=0).mean())
            if bg_mean < 110.0:
                region = (np.max(image, axis=2) > 20).astype(np.float32)
            else:
                region = (np.min(image, axis=2) < 245).astype(np.float32)
        elif mask is not None:
            region = (normalize_mask(mask) > 127).astype(np.float32)
        else:
            return image

        if float(region.max()) <= 0.0:
            return image

        cfg = self.cfg
        out = image.astype(np.float32)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1].astype(np.float32) / 255.0
        val = hsv[:, :, 2].astype(np.float32) / 255.0

        inside = region > 0.5
        sat_med = float(np.median(sat[inside])) if inside.any() else 0.0
        if sat_med < 0.08:
            # 黑色 / 低饱和印章：用暗度作为权重
            weight = np.clip((0.80 - val) / 0.60, 0.0, 1.0)
        else:
            # 红 / 蓝等彩色印章：用饱和度作为权重，避开压住的黑色正文
            weight = np.clip((sat - 0.03) / 0.25, 0.0, 1.0)
        weight = (weight * region).astype(np.float32)

        # 1) 墨量不均
        density = state.get("seal_density")
        if isinstance(density, np.ndarray):
            out *= (1.0 + density[:, :, None] * weight[:, :, None])

        # 2) 局部缺墨：向纸张颜色靠拢
        dropout = state.get("seal_dropout")
        if isinstance(dropout, np.ndarray):
            paper = self._paper_color(image, region)
            alpha = (dropout * weight)[:, :, None]
            out = out * (1.0 - alpha) + paper.reshape(1, 1, 3) * alpha

        # 3) 边缘轻微晕染：把印章颜色向扩张环内扩散
        bleed_sigma = float(state.get("seal_bleed_sigma", 0.0) or 0.0)
        if bleed_sigma > 0.05:
            hard = (region > 0.5).astype(np.uint8) * 255
            dilated = cv2.dilate(hard, np.ones((3, 3), np.uint8), iterations=1)
            ring = (dilated.astype(np.float32) / 255.0) - region
            ring = np.clip(ring, 0.0, 1.0)
            soft = cv2.GaussianBlur(ring, (0, 0), bleed_sigma)
            soft = (soft * weight).astype(np.float32)[:, :, None]
            ink = cv2.GaussianBlur(out, (0, 0), bleed_sigma)
            out = out * (1.0 - 0.35 * soft) + ink * (0.35 * soft)

        return np.clip(out, 0.0, 255.0).astype(np.uint8)

    # ---------- 光度 / 噪声 ----------
    @staticmethod
    def _motion_blur(image: np.ndarray, motion: Tuple[int, float]) -> np.ndarray:
        k, angle = motion
        k = max(2, int(k))
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1.0 / k
        rot = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), angle, 1.0)
        kernel = cv2.warpAffine(kernel, rot, (k, k))
        s = float(kernel.sum())
        if s > 1e-6:
            kernel /= s
        return cv2.filter2D(image, -1, kernel)

    @staticmethod
    def _clahe(image: np.ndarray, clip: float) -> np.ndarray:
        lab = cv2.cvtColor(np.clip(image, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(8, 8)).apply(l)
        return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR).astype(np.float32)

    @staticmethod
    def _apply_stain(image: np.ndarray,
                     stain: Tuple[float, float, float, float, float,
                                  float, Tuple[int, int, int]]) -> np.ndarray:
        cx, cy, rx, ry, angle, alpha, color = stain
        h, w = image.shape[:2]
        alpha_map = np.zeros((h, w), np.float32)
        cv2.ellipse(alpha_map, (int(round(cx)), int(round(cy))),
                    (max(1, int(round(rx))), max(1, int(round(ry)))),
                    angle, 0, 360, 1.0, -1)
        sigma = max(1.0, min(h, w) * 0.012)
        alpha_map = cv2.GaussianBlur(alpha_map, (0, 0), sigma) * float(alpha)
        # 尽量不污染黑色正文
        paper_weight = np.clip((image.min(axis=2) - 110.0) / 100.0, 0.0, 1.0)
        a = (alpha_map * paper_weight)[:, :, None]
        return image * (1.0 - a) + np.asarray(color, np.float32).reshape(1, 1, 3) * a

    def apply_photometric(self, image: np.ndarray,
                          state: Dict[str, object]) -> np.ndarray:
        """纸张 / 光照 / 模糊 / 传感器噪声 / JPEG，不含印章区域调制。"""
        alpha: Optional[np.ndarray] = None
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3 and image.shape[2] == 1:
            image = cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3 and image.shape[2] == 4:
            alpha = image[:, :, 3:4].copy()
            image = image[:, :, :3]

        out = image.astype(np.float32)

        # 亮度与 Gamma
        out *= float(state.get("gain", 1.0))
        gamma = float(state.get("gamma", 1.0))
        if abs(gamma - 1.0) > 1e-4:
            out = 255.0 * np.power(np.clip(out, 0.0, 255.0) / 255.0, gamma)

        # 轻微色偏
        tint = state.get("tint")
        if isinstance(tint, np.ndarray):
            out += tint.reshape(1, 1, 3)

        # 低频光照 + 暗角
        shading = state.get("shading")
        if isinstance(shading, np.ndarray):
            out *= (1.0 + shading[:, :, None])
        vignette = state.get("vignette")
        if isinstance(vignette, np.ndarray):
            out *= (1.0 - vignette[:, :, None])

        # 污渍
        for stain in state.get("stains", []):  # type: ignore[union-attr]
            out = self._apply_stain(out, stain)

        out = np.clip(out, 0.0, 255.0)

        # 模糊
        blur_sigma = float(state.get("blur_sigma", 0.0) or 0.0)
        if blur_sigma > 0.05:
            out = cv2.GaussianBlur(out, (0, 0), blur_sigma)
        motion = state.get("motion")
        if motion is not None:
            out = self._motion_blur(out, motion)  # type: ignore[arg-type]

        # 局部对比度
        clahe_clip = float(state.get("clahe_clip", 0.0) or 0.0)
        if clahe_clip > 0.0:
            out = self._clahe(out, clahe_clip)

        # 纸张颗粒：使用 state 中预采样的随机场，保证 image/label 一致
        grain_field = state.get("grain_field")
        if isinstance(grain_field, np.ndarray) and grain_field.shape[:2] == out.shape[:2]:
            out += grain_field

        # 传感器噪声：高斯 + 信号相关，同样使用预采样随机场
        noise_field = state.get("noise_field")
        if isinstance(noise_field, np.ndarray) and noise_field.shape[:2] == out.shape[:2]:
            out += noise_field
        shot = float(state.get("shot_strength", 0.0) or 0.0)
        shot_field = state.get("shot_field")
        if (shot > 0.0 and isinstance(shot_field, np.ndarray)
                and shot_field.shape[:2] == out.shape[:2]):
            out += (shot_field * np.sqrt(np.clip(out, 0.0, 255.0)) * shot)

        # 椒盐噪声：极稀疏（预采样位置与取值）
        ys = state.get("sp_ys")
        xs = state.get("sp_xs")
        vals = state.get("sp_vals")
        if (isinstance(ys, np.ndarray) and isinstance(xs, np.ndarray)
                and isinstance(vals, np.ndarray) and ys.size > 0):
            valid = ((ys >= 0) & (ys < out.shape[0])
                     & (xs >= 0) & (xs < out.shape[1]))
            if bool(np.all(valid)):
                out[ys, xs, :] = vals[:, None]

        out = np.clip(out, 0.0, 255.0).astype(np.uint8)

        # 模拟扫描 / 拍照后的 JPEG 压缩
        quality = int(state.get("jpeg_quality", 0) or 0)
        if quality > 0:
            ok, buf = cv2.imencode(".jpg", out,
                                   [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            if ok:
                decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if decoded is not None:
                    out = decoded
        if alpha is not None:
            out = np.dstack([out, np.clip(alpha, 0, 255).astype(np.uint8)])
        return out

    # ---------- 对外接口 ----------
    def apply_image(self, image: np.ndarray, state: Dict[str, object],
                    mask: Optional[np.ndarray] = None
                    ) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, float]]:
        """对带章图像做完整退化，返回 (图像, 几何对齐后的 mask, 操作记录)。"""
        src = _as_bgr(image)
        state_size = (int(state.get("h", -1)), int(state.get("w", -1)))
        if tuple(src.shape[:2]) != state_size:
            raise ValueError("图像尺寸 {} 与 state 尺寸 {} 不一致".format(
                tuple(src.shape[:2]), state_size))
        out = self.apply_geometry(src, state, "image")

        mask_geo: Optional[np.ndarray] = None
        if mask is not None:
            if tuple(mask.shape[:2]) != tuple(src.shape[:2]):
                raise ValueError("mask 尺寸 {} 与图像尺寸 {} 不一致".format(
                    mask.shape[:2], src.shape[:2]))
            mask_geo = self.apply_geometry(normalize_mask(mask), state, "mask")

        out = self.apply_seal_effects(out, mask_geo, state, pure_seal=False)
        out = self.apply_photometric(out, state)
        return out, mask_geo, dict(state.get("ops", {}))  # type: ignore[arg-type]

    def apply_label(self, label: np.ndarray, state: Dict[str, object],
                    kind: str = "label_image") -> np.ndarray:
        """对干净文档 GT / 标签图做退化。

        - ``label_image``：几何变换 + 与 image **同步**的光度/噪声退化。
          所有随机场已在 state 中预采样，因此背景退化与 image 完全一致，
          两者差异只来自印章本身。
        - ``label_map``：只做最近邻几何变换，不做光度退化。
        """
        if kind == "image":
            kind = "label_image"
        elif kind == "map":
            kind = "label_map"
        state_size = (int(state.get("h", -1)), int(state.get("w", -1)))
        if tuple(label.shape[:2]) != state_size:
            raise ValueError("label 尺寸 {} 与 state 尺寸 {} 不一致，无法同步退化".format(
                tuple(label.shape[:2]), state_size))
        out = self.apply_geometry(label, state, kind)
        if kind == "label_image":
            out = self.apply_photometric(out, state)
        return out

    def apply_seal_image(self, seal: np.ndarray,
                         state: Optional[Dict[str, object]] = None
                         ) -> np.ndarray:
        """对纯印章图做退化：几何 + 墨量调制，不叠加纸张光照/污渍。"""
        src = _as_bgr(seal)
        size = (int(src.shape[0]), int(src.shape[1]))
        state_size = (int(state.get("h", -1)), int(state.get("w", -1))) if state else (-1, -1)
        if state is None or state_size != size:
            state = self.sample_state(*src.shape[:2])
        out = self.apply_geometry(src, state, "image")
        return self.apply_seal_effects(out, None, state, pure_seal=True)


# ------------------------------------------------------------------
# 便捷函数
# ------------------------------------------------------------------
def degrade_image(image: np.ndarray,
                  mask: Optional[np.ndarray] = None,
                  preset_name: str = "scan",
                  seed: Optional[int] = None
                  ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """单图退化快捷入口。"""
    deg = DocumentDegrader(preset(preset_name), seed=seed)
    state = deg.sample_state(*image.shape[:2])
    out, mask_out, _ = deg.apply_image(image, state, mask)
    return out, mask_out
