# -*- coding: utf-8 -*-
"""批量图像 resize 工具。

输入一个文件夹，把其中所有图像按指定尺寸/倍数缩放后保存到输出文件夹；
输出文件名与原文件保持一致，递归处理时保留相对目录结构。

用法::

    # 只给宽度，高度按比例
    python resize_images.py input -o output --width 1024

    # 只给高度，宽度按比例
    python resize_images.py input -o output --height 512

    # 保持宽高比，缩放到 1024x1024 框内（不一定正好 1024x1024）
    python resize_images.py input -o output --width 1024 --height 1024

    # 强制拉伸到精确的 1024x1024
    python resize_images.py input -o output --width 1024 --height 1024 --stretch

    # 等比缩放 0.5 倍
    python resize_images.py input -o output --scale 0.5

    # 长边限制在 1600 以内（只缩小，不放大）
    python resize_images.py input -o output --max-side 1600

也支持在代码中调用::

    from resize_images import resize_folder

    summary = resize_folder("input", "output", width=1024, height=1024)
    summary["resized"], summary["failed"]
"""

from __future__ import annotations

import argparse
import os
import shutil
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
NO_ALPHA_EXTS = (".jpg", ".jpeg", ".bmp")
INTERP_FLAGS = {
    "nearest": cv2.INTER_NEAREST,
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
    "area": cv2.INTER_AREA,
    "lanczos4": cv2.INTER_LANCZOS4,
}


def _imread(path: str) -> np.ndarray:
    """读取图像，兼容中文路径；保留原始通道数与位深。"""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if data.size else None
    if img is None:
        raise IOError("图像读取失败: {}".format(path))
    return img


def _imwrite(path: str, image: np.ndarray, quality: int = 95) -> None:
    """保存图像，兼容中文路径，并根据扩展名处理通道与位深。"""
    ext = os.path.splitext(path)[1].lower()
    out = image

    # JPEG / BMP 不支持 alpha，先丢弃透明通道
    if ext in NO_ALPHA_EXTS and out.ndim == 3 and out.shape[2] == 4:
        out = cv2.cvtColor(out, cv2.COLOR_BGRA2BGR)

    # JPEG 只支持 8 位
    if ext in (".jpg", ".jpeg") and out.dtype != np.uint8:
        if out.dtype == np.uint16:
            out = (out / 257.0).round().clip(0, 255).astype(np.uint8)
        else:
            out = cv2.normalize(out, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    params: List[int] = []
    if ext in (".jpg", ".jpeg"):
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    elif ext == ".webp":
        params = [int(cv2.IMWRITE_WEBP_QUALITY), int(quality)]

    ok, buf = cv2.imencode(ext, out, params)
    if not ok:
        raise IOError("图像编码失败: {}".format(path))
    buf.tofile(path)


def _list_images(directory: str, recursive: bool,
                 exclude_dir: Optional[str] = None) -> List[str]:
    """列出目录中的图像；可递归，并排除输出目录子树。"""
    paths: List[str] = []
    exclude_abs = os.path.abspath(exclude_dir) if exclude_dir else None

    if recursive:
        for root, dirs, names in os.walk(directory):
            if exclude_abs:
                dirs[:] = [d for d in dirs
                           if os.path.abspath(os.path.join(root, d)) != exclude_abs]
            for name in names:
                if os.path.splitext(name)[1].lower() in IMAGE_EXTS:
                    paths.append(os.path.join(root, name))
    else:
        for name in os.listdir(directory):
            path = os.path.join(directory, name)
            if os.path.isfile(path) and os.path.splitext(name)[1].lower() in IMAGE_EXTS:
                paths.append(path)

    return sorted(paths)


def _validate_target(width: Optional[int], height: Optional[int],
                     scale: Optional[float], max_side: Optional[int],
                     stretch: bool) -> None:
    """校验缩放目标：width/height、scale、max_side 三者只能选一组。"""
    has_wh = width is not None or height is not None
    modes = int(has_wh) + int(scale is not None) + int(max_side is not None)
    if modes != 1:
        raise ValueError("请且只指定一种缩放方式: --width/--height、--scale 或 --max-side")
    if width is not None and width <= 0:
        raise ValueError("--width 必须大于 0")
    if height is not None and height <= 0:
        raise ValueError("--height 必须大于 0")
    if scale is not None and scale <= 0:
        raise ValueError("--scale 必须大于 0")
    if max_side is not None and max_side <= 0:
        raise ValueError("--max-side 必须大于 0")
    if stretch and not (width is not None and height is not None):
        raise ValueError("--stretch 需要同时指定 --width 和 --height")


def _compute_size(h: int, w: int,
                  width: Optional[int], height: Optional[int],
                  scale: Optional[float], max_side: Optional[int],
                  stretch: bool, no_upscale: bool) -> Tuple[int, int]:
    """按给定规则计算目标 (宽, 高)。"""
    if scale is not None:
        s = float(scale)
        if no_upscale:
            s = min(s, 1.0)
        new_w, new_h = w * s, h * s
    elif max_side is not None:
        # 长边限制只缩小，不放大
        s = min(1.0, float(max_side) / float(max(h, w)))
        new_w, new_h = w * s, h * s
    elif width is not None and height is not None:
        if stretch:
            new_w, new_h = float(width), float(height)
        else:
            s = min(float(width) / w, float(height) / h)
            if no_upscale:
                s = min(s, 1.0)
            new_w, new_h = w * s, h * s
    elif width is not None:
        s = float(width) / w
        if no_upscale:
            s = min(s, 1.0)
        new_w, new_h = w * s, h * s
    else:
        s = float(height) / h
        if no_upscale:
            s = min(s, 1.0)
        new_w, new_h = w * s, h * s

    new_w = max(1, int(round(new_w)))
    new_h = max(1, int(round(new_h)))
    if no_upscale and (new_w > w or new_h > h):
        new_w, new_h = w, h
    return new_w, new_h


def _pick_interpolation(sx: float, sy: float, requested: str) -> int:
    """缩小默认用 INTER_AREA，放大默认用 INTER_LINEAR。"""
    if requested != "auto":
        return INTERP_FLAGS[requested]
    if sx <= 1.0 and sy <= 1.0:
        return cv2.INTER_AREA
    return cv2.INTER_LINEAR


def resize_folder(
    input_dir: str,
    output_dir: str,
    width: Optional[int] = None,
    height: Optional[int] = None,
    scale: Optional[float] = None,
    max_side: Optional[int] = None,
    stretch: bool = False,
    no_upscale: bool = False,
    interpolation: str = "auto",
    quality: int = 95,
    recursive: bool = True,
    skip_existing: bool = False,
    quiet: bool = False,
) -> Dict[str, object]:
    """批量 resize 文件夹中的图像，输出文件名与相对目录保持不变。

    Args:
        input_dir: 输入图像文件夹。
        output_dir: 输出图像文件夹；不能与输入文件夹相同。
        width: 目标宽度；只给宽度时高度按原比例计算。
        height: 目标高度；只给高度时宽度按原比例计算。
        scale: 缩放倍数，如 0.5 / 2.0。
        max_side: 长边上限，只缩小、不放大。
        stretch: 同时给 width/height 时，强制拉伸到精确尺寸；
            默认保持宽高比，缩放到目标框内。
        no_upscale: 不允许放大；目标尺寸超过原图时保持原尺寸。
        interpolation: ``auto`` / ``nearest`` / ``linear`` / ``cubic`` /
            ``area`` / ``lanczos4``。``auto`` 时缩小用 AREA、放大用 LINEAR。
        quality: JPEG/WebP 保存质量，1~100。
        recursive: 是否递归处理子目录；递归时保留相对目录结构。
        skip_existing: 输出文件已存在时跳过。
        quiet: 是否关闭逐文件进度输出。

    Returns:
        汇总 dict：total / resized / copied / skipped / failed 等。
    """
    if not os.path.isdir(input_dir):
        raise NotADirectoryError("输入文件夹不存在: {}".format(input_dir))
    if os.path.abspath(input_dir) == os.path.abspath(output_dir):
        raise ValueError("输出文件夹不能与输入文件夹相同")
    if interpolation not in ("auto",) + tuple(INTERP_FLAGS):
        raise ValueError("不支持的插值方式: {}".format(interpolation))
    if not 1 <= int(quality) <= 100:
        raise ValueError("quality 需在 1~100 之间")
    _validate_target(width, height, scale, max_side, stretch)

    paths = _list_images(input_dir, recursive, exclude_dir=output_dir)
    if not paths:
        raise ValueError("输入文件夹中没有图像: {}".format(input_dir))

    os.makedirs(output_dir, exist_ok=True)

    total = len(paths)
    resized = 0
    copied = 0
    skipped = 0
    failed: List[Dict[str, str]] = []

    for index, src in enumerate(paths, 1):
        rel = os.path.relpath(src, input_dir)
        dst = os.path.join(output_dir, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)

        if skip_existing and os.path.exists(dst):
            skipped += 1
            if not quiet:
                print("[{}/{}] skip  {}".format(index, total, rel))
            continue

        try:
            img = _imread(src)
            h, w = img.shape[:2]
            new_w, new_h = _compute_size(h, w, width, height, scale, max_side,
                                         stretch, no_upscale)

            if new_w == w and new_h == h:
                # 不需要缩放时直接复制，避免重新编码损失
                shutil.copy2(src, dst)
                copied += 1
                status = "copy"
            else:
                interp = _pick_interpolation(new_w / float(w), new_h / float(h),
                                             interpolation)
                out = cv2.resize(img, (new_w, new_h), interpolation=interp)
                _imwrite(dst, out, quality)
                resized += 1
                status = "{}x{} -> {}x{}".format(w, h, new_w, new_h)

            if not quiet:
                print("[{}/{}] {}  {}".format(index, total, status, rel))
        except Exception as err:
            failed.append({"file": rel,
                           "error": "{}: {}".format(type(err).__name__, err)})
            if not quiet:
                print("[{}/{}] FAIL  {}  {}".format(index, total, rel, err))

    return {
        "input_dir": os.path.abspath(input_dir),
        "output_dir": os.path.abspath(output_dir),
        "total": total,
        "resized": resized,
        "copied": copied,
        "skipped": skipped,
        "failed": failed,
        "config": {
            "width": width,
            "height": height,
            "scale": scale,
            "max_side": max_side,
            "stretch": stretch,
            "no_upscale": no_upscale,
            "interpolation": interpolation,
            "quality": int(quality),
            "recursive": recursive,
            "skip_existing": skip_existing,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="批量图像 resize 工具")
    parser.add_argument("input", help="输入图像文件夹")
    parser.add_argument("-o", "--output", required=True, help="输出图像文件夹")
    parser.add_argument("--width", type=int, default=None,
                        help="目标宽度；只给一个时按比例计算另一个")
    parser.add_argument("--height", type=int, default=None,
                        help="目标高度；只给一个时按比例计算另一个")
    parser.add_argument("--scale", type=float, default=None,
                        help="缩放倍数，如 0.5 / 2.0")
    parser.add_argument("--max-side", type=int, default=None,
                        help="长边上限（只缩小，不放大）")
    parser.add_argument("--stretch", action="store_true",
                        help="同时给宽高时强制拉伸到精确尺寸；默认保持宽高比")
    parser.add_argument("--no-upscale", action="store_true",
                        help="不放大：目标尺寸超过原图时保持原尺寸")
    parser.add_argument("--interpolation", choices=["auto"] + list(INTERP_FLAGS),
                        default="auto", help="插值方式，默认 auto")
    parser.add_argument("--quality", type=int, default=95,
                        help="JPEG/WebP 质量 1~100，默认 95")
    parser.add_argument("--no-recursive", action="store_true",
                        help="只处理输入文件夹第一层")
    parser.add_argument("--skip-existing", action="store_true",
                        help="输出文件已存在时跳过")
    parser.add_argument("--quiet", action="store_true", help="不打印逐文件进度")
    args = parser.parse_args()

    try:
        summary = resize_folder(
            args.input,
            args.output,
            width=args.width,
            height=args.height,
            scale=args.scale,
            max_side=args.max_side,
            stretch=args.stretch,
            no_upscale=args.no_upscale,
            interpolation=args.interpolation,
            quality=args.quality,
            recursive=not args.no_recursive,
            skip_existing=args.skip_existing,
            quiet=args.quiet,
        )
    except Exception as err:
        parser.error(str(err))

    print("输入 {} 张图像 -> {}".format(summary["total"], summary["output_dir"]))
    print("缩放 {} 张，原样复制 {} 张，跳过 {} 张，失败 {} 张".format(
        summary["resized"], summary["copied"], summary["skipped"],
        len(summary["failed"])))
    if summary["failed"]:
        print("失败列表:")
        for item in summary["failed"]:
            print("  {} -> {}".format(item["file"], item["error"]))


if __name__ == "__main__":
    main()
