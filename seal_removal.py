# -*- coding: utf-8 -*-
"""印章去除：检测图像中的红色印章，并用文档背景色（或周围像素）填补。

默认印章颜色覆盖多种红色类别：正红、朱红、暗红/印泥、粉红（半透明印章叠加纸面）。
背景色通过统计非红色像素得到（Otsu 分出纸面与文字，取纸面像素的中位数颜色）。

用法（单张图）：:

    from seal_removal import remove_seal

    res = remove_seal("doc.jpg")          # mode="color" 用背景色填充
    cv2.imwrite("clean.png", res.image)   # res.mask 为印章掩膜，res.background 为估计的背景色

用法（整个文件夹）：:

    from seal_removal import remove_seal_folder

    summary = remove_seal_folder("input", "output", mode="inpaint")
    print(summary)

命令行::

    python seal_removal.py input_dir -o output_dir --mode color --dilate 2
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from color_detector import build_mask, load_image

# 支持的图像扩展名
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

HSVValue = Tuple[int, int, int]
RangePair = Tuple[HSVValue, HSVValue]

# 不同类别的红色（OpenCV 口径：H 0~180，S/V 0~255）
SEAL_HSV_RANGES: List[RangePair] = [
    # 正红：最常见的印章红
    ((0, 43, 46), (10, 255, 255)),
    ((156, 43, 46), (180, 255, 255)),
    # 朱红/亮红：偏橙、饱和度高的红
    ((0, 100, 100), (14, 255, 255)),
    ((166, 100, 100), (180, 255, 255)),
    # 暗红/印泥：V 较低，但仍有明显红色分量
    ((0, 60, 30), (10, 255, 160)),
    ((158, 60, 30), (180, 255, 160)),
    # 粉红/浅红：半透明印章叠加在白纸上，饱和度低、亮度高
    ((0, 18, 140), (8, 150, 255)),
    ((172, 18, 140), (180, 150, 255)),
]


@dataclass
class SealRemovalResult:
    image: np.ndarray                     # 去除印章后的图像（BGR）
    mask: np.ndarray                      # 印章掩膜（255=印章）
    background: HSVValue                  # 估计/指定的背景色（BGR）
    seal_pixels: int                      # 印章掩膜像素数

    @property
    def has_seal(self) -> bool:
        return self.seal_pixels > 0


def build_seal_mask(
    bgr: np.ndarray,
    ranges: Optional[Sequence[RangePair]] = None,
    dilate: int = 2,
    protect_dark: int = 0,
) -> np.ndarray:
    """生成印章掩膜。

    Args:
        bgr: BGR 图像。
        ranges: 红色区间列表，默认 SEAL_HSV_RANGES。
        dilate: 掩膜外扩像素数，用于覆盖抗锯齿产生的红边（0 表示不扩）。
        protect_dark: 大于 0 时，掩膜内 V 低于该值的像素视为黑色文字保留不填充。
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = build_mask(hsv, ranges if ranges is not None else SEAL_HSV_RANGES, kernel_size=3)

    if protect_dark > 0:
        mask[hsv[:, :, 2] < protect_dark] = 0  # 保留深色笔画

    if dilate > 0:
        size = dilate * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        mask = cv2.dilate(mask, kernel)
    return mask


def estimate_background_color(bgr: np.ndarray, mask: Optional[np.ndarray] = None) -> HSVValue:
    """统计文档背景色：排除印章像素，用 Otsu 分出纸面与文字，取纸面像素的中位数。

    Args:
        bgr: BGR 图像。
        mask: 需要排除的区域（如印章掩膜），255 处的像素不参与统计。
    """
    # 大图先缩放，背景色统计无需全分辨率
    max_side = max(bgr.shape[:2])
    if max_side > 1000:
        scale = 1000.0 / max_side
        small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if mask is not None:
            mask = cv2.resize(mask, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    else:
        small = bgr

    pixels = small.reshape(-1, 3) if mask is None else small[mask == 0]
    if pixels.size == 0:
        return 255, 255, 255

    gray = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2GRAY).ravel()
    thresh, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    paper = pixels[gray >= thresh]
    # 纸面像素过少（如深色文档）时退回全部像素
    if len(paper) < max(100, int(0.05 * len(pixels))):
        paper = pixels

    bg = np.median(paper, axis=0)
    return int(round(bg[0])), int(round(bg[1])), int(round(bg[2]))


def remove_seal(
    image: Union[str, np.ndarray],
    ranges: Optional[Sequence[RangePair]] = None,
    mode: str = "color",
    dilate: int = 2,
    protect_dark: int = 0,
    inpaint_radius: int = 3,
    feather: float = 1.0,
    bg_color: Optional[HSVValue] = None,
) -> SealRemovalResult:
    """去除图像中的红色印章。

    Args:
        image: BGR 图像数组或图像路径。
        ranges: 红色 HSV 区间列表，默认 SEAL_HSV_RANGES。
        mode: 填充方式。
            - "color": 用统计得到的背景色填充（默认）；
            - "inpaint": 用周围非红色像素做 Telea 修复，适合背景有渐变/纹理的扫描件。
        dilate: 掩膜外扩像素，覆盖红边。
        protect_dark: 保留深色笔画（V 小于该值的像素不填充），0 表示不启用。
        inpaint_radius: inpaint 模式的修复半径。
        feather: color 模式下边缘羽化强度（高斯 sigma），0 表示硬边。
        bg_color: 直接指定背景色，不传则自动统计。

    Returns:
        SealRemovalResult。
    """
    bgr = load_image(image)
    mask = build_seal_mask(bgr, ranges, dilate, protect_dark)
    seal_pixels = int(cv2.countNonZero(mask))

    bg = bg_color or estimate_background_color(bgr, mask)
    if seal_pixels == 0:
        return SealRemovalResult(bgr.copy(), mask, bg, 0)

    if mode == "inpaint":
        out = cv2.inpaint(bgr, mask, max(1, int(inpaint_radius)), cv2.INPAINT_TELEA)
    else:
        base = bgr.copy()
        base[mask > 0] = np.array(bg, np.uint8)
        if feather and feather > 0:
            # 掩膜羽化后与原图混合，避免填出色块硬边
            alpha = cv2.GaussianBlur(mask, (0, 0), feather).astype(np.float32) / 255.0
            alpha = np.clip(alpha * 1.15, 0.0, 1.0)[:, :, None]
            out = bgr.astype(np.float32) * (1.0 - alpha) + base.astype(np.float32) * alpha
            out = np.clip(out, 0, 255).astype(np.uint8)
        else:
            out = base

    return SealRemovalResult(out, mask, bg, seal_pixels)


def _collect_images(input_dir: str, recursive: bool, exts: Sequence[str]) -> List[str]:
    paths: List[str] = []
    if recursive:
        for root, _dirs, names in os.walk(input_dir):
            for name in names:
                if os.path.splitext(name)[1].lower() in exts:
                    paths.append(os.path.join(root, name))
    else:
        for name in os.listdir(input_dir):
            path = os.path.join(input_dir, name)
            if os.path.isfile(path) and os.path.splitext(name)[1].lower() in exts:
                paths.append(path)
    return sorted(paths)


def _write_image(path: str, image: np.ndarray) -> None:
    """保存图像，使用 imencode+tofile 以兼容中文路径。"""
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        raise IOError("图像编码失败: {}".format(path))
    buf.tofile(path)


def remove_seal_folder(
    input_dir: str,
    output_dir: Optional[str] = None,
    recursive: bool = True,
    suffix: str = "",
    save_mask: bool = False,
    ranges: Optional[Sequence[RangePair]] = None,
    mode: str = "color",
    dilate: int = 2,
    protect_dark: int = 0,
    inpaint_radius: int = 3,
    feather: float = 1.0,
    exts: Sequence[str] = IMAGE_EXTS,
) -> Dict[str, object]:
    """批量去除文件夹内所有图像的红色印章。

    Args:
        input_dir: 输入文件夹。
        output_dir: 输出文件夹，默认在输入文件夹旁创建 "<输入名>_clean"。
        recursive: 是否递归处理子文件夹。
        suffix: 输出文件名追加的后缀，如 "_clean"；默认空（文件名不变，靠目录区分）。
        save_mask: 是否同时保存印章掩膜到 <output_dir>/masks/ 下。
        ranges / mode / dilate / protect_dark / inpaint_radius / feather: 见 remove_seal。
        exts: 参与处理的图像扩展名。

    Returns:
        汇总信息 dict（total / removed / no_seal / failed / details）。
    """
    if not os.path.isdir(input_dir):
        raise NotADirectoryError("输入文件夹不存在: {}".format(input_dir))
    if output_dir is None:
        output_dir = os.path.normpath(input_dir) + "_clean"
    os.makedirs(output_dir, exist_ok=True)

    paths = _collect_images(input_dir, recursive, exts)
    details: List[Dict[str, object]] = []
    failed: List[Dict[str, str]] = []
    removed = 0

    for src in paths:
        rel = os.path.relpath(src, input_dir)
        rel_dir = os.path.dirname(rel)
        stem, ext = os.path.splitext(os.path.basename(rel))
        dst_dir = os.path.join(output_dir, rel_dir) if rel_dir else output_dir
        os.makedirs(dst_dir, exist_ok=True)
        dst = os.path.join(dst_dir, stem + suffix + ext.lower())

        try:
            res = remove_seal(
                src,
                ranges=ranges,
                mode=mode,
                dilate=dilate,
                protect_dark=protect_dark,
                inpaint_radius=inpaint_radius,
                feather=feather,
            )
            _write_image(dst, res.image)
            if save_mask:
                mask_dir = os.path.join(output_dir, "masks", rel_dir) if rel_dir else os.path.join(output_dir, "masks")
                os.makedirs(mask_dir, exist_ok=True)
                _write_image(os.path.join(mask_dir, stem + ".png"), res.mask)
            if res.has_seal:
                removed += 1
            details.append({
                "file": rel,
                "output": dst,
                "seal_pixels": res.seal_pixels,
                "background": res.background,
            })
        except Exception as err:  # 单张失败不影响其他文件
            failed.append({"file": rel, "error": "{}: {}".format(type(err).__name__, err)})

    summary: Dict[str, object] = {
        "input_dir": os.path.abspath(input_dir),
        "output_dir": os.path.abspath(output_dir),
        "total": len(paths),
        "removed": removed,
        "no_seal": len(details) - removed,
        "failed": failed,
        "details": details,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="批量去除图像中的红色印章")
    parser.add_argument("input", help="输入文件夹")
    parser.add_argument("-o", "--output", default=None, help="输出文件夹，默认 <输入>_clean")
    parser.add_argument("--mode", choices=["color", "inpaint"], default="color",
                        help="color: 背景色填充（默认）；inpaint: 周围像素修复")
    parser.add_argument("--dilate", type=int, default=2, help="掩膜外扩像素，默认 2")
    parser.add_argument("--protect-dark", type=int, default=0,
                        help="保留 V 值低于该阈值的深色笔画，0 表示不启用")
    parser.add_argument("--radius", type=int, default=3, help="inpaint 修复半径")
    parser.add_argument("--feather", type=float, default=1.0, help="color 模式边缘羽化强度")
    parser.add_argument("--suffix", default="", help="输出文件名后缀，如 _clean")
    parser.add_argument("--save-mask", action="store_true", help="同时保存印章掩膜")
    parser.add_argument("--no-recursive", action="store_true", help="不递归子文件夹")
    args = parser.parse_args()

    summary = remove_seal_folder(
        args.input,
        args.output,
        recursive=not args.no_recursive,
        suffix=args.suffix,
        save_mask=args.save_mask,
        mode=args.mode,
        dilate=args.dilate,
        protect_dark=args.protect_dark,
        inpaint_radius=args.radius,
        feather=args.feather,
    )

    print("输入: {}".format(summary["input_dir"]))
    print("输出: {}".format(summary["output_dir"]))
    print("共 {} 张，去除印章 {} 张，无印章 {} 张，失败 {} 张".format(
        summary["total"], summary["removed"], summary["no_seal"], len(summary["failed"])))
    for item in summary["failed"]:
        print("  [失败] {} -> {}".format(item["file"], item["error"]))
    for item in summary["details"]:
        print("  {}  印章像素={}  背景色(BGR)={}".format(
            item["file"], item["seal_pixels"], item["background"]))


if __name__ == "__main__":
    main()
