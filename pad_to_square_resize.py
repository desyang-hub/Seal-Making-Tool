# -*- coding: utf-8 -*-
"""把印章图像、对应 mask（可选标签）统一处理为 size×size（默认 256x256）。

流程：
  1) 以 max(h, w) 为边长，用纯色把图 pad 成正方形（原图居中）；
  2) 直接 resize 到 size×size。
     图像 pad 默认白色 (255)，mask pad 默认黑色 (0)，
     标签 pad 默认 255（忽略区），均可通过参数调整。

图像与 mask 按文件名 stem 配对（支持 --mask-suffix _mask）；
给 --labels 时，标签也按 stem 与图像/mask 同步配对处理（同样走最近邻，
避免产生非法的标签值）。标签为可选项，一旦提供则必须一一匹配，
缺失标签的样本整对跳过。输出统一为 PNG 无损，镜像输入相对目录结构。

用法::

    # 常见：images/ 与 masks/ 两个文件夹，文件名相同
    python pad_to_square_resize.py --images images --masks masks -o out -j 8

    # 额外带标签文件夹（与图像同名）
    python pad_to_square_resize.py --images images --masks masks \
        --labels labels -o out -j 8

    # 同一文件夹、mask 用 _mask 后缀区分
    python pad_to_square_resize.py --images dataset --masks dataset -o out \
        --mask-suffix _mask -j 8

    # 改输出尺寸 / 填充色
    python pad_to_square_resize.py --images images --masks masks -o out \
        --size 512 --image-fill 255 --mask-fill 0 --label-fill 255
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import List, Optional, Tuple

import cv2
import numpy as np

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


# ------------------------------------------------------------------
# I/O：兼容中文路径
# ------------------------------------------------------------------
def _imread(path: str, flags: int = cv2.IMREAD_UNCHANGED) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, flags) if data.size else None
    if img is None:
        raise IOError("图像读取失败: {}".format(path))
    return img


def _imwrite(path: str, image: np.ndarray) -> None:
    ext = os.path.splitext(path)[1].lower() or ".png"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        raise IOError("图像编码失败: {}".format(path))
    buf.tofile(path)


def _list_images(directory: str) -> List[str]:
    paths: List[str] = []
    for root, _dirs, names in os.walk(directory):
        for name in names:
            if os.path.splitext(name)[1].lower() in IMAGE_EXTS:
                paths.append(os.path.join(root, name))
    return sorted(paths)


# ------------------------------------------------------------------
# 核心处理
# ------------------------------------------------------------------
def _ensure_uint8(img: np.ndarray) -> np.ndarray:
    """兜底：把非常规 dtype 转成 uint8（保留常见 8/16/float 语义）。"""
    if img.dtype == np.uint8:
        return img
    if img.dtype == np.uint16:
        return (img // 257).astype(np.uint8)
    if np.issubdtype(img.dtype, np.floating):
        m = float(np.nanmax(img)) if img.size else 1.0
        if m <= 1.5:
            return np.clip(img * 255.0, 0, 255).round().astype(np.uint8)
        return np.clip(img, 0, 255).round().astype(np.uint8)
    return img.astype(np.uint8)


def _pad_value(img: np.ndarray, fill: int):
    """根据通道数构造 copyMakeBorder 的常量填充值。"""
    if img.ndim == 3:
        return tuple([int(fill)] * img.shape[2])
    return int(fill)


def pad_to_square(img: np.ndarray, fill: int) -> np.ndarray:
    """用纯色把 img pad 成正方形，原图居中（差 1 像素时右下多 1）。"""
    h, w = img.shape[:2]
    side = max(h, w)
    top = (side - h) // 2
    bottom = side - h - top
    left = (side - w) // 2
    right = side - w - left
    if top == 0 and bottom == 0 and left == 0 and right == 0:
        return img
    return cv2.copyMakeBorder(
        img, top, bottom, left, right, cv2.BORDER_CONSTANT,
        value=_pad_value(img, fill),
    )


def resize_to(img: np.ndarray, size: int, is_mask: bool) -> np.ndarray:
    h, w = img.shape[:2]
    if h == size and w == size:
        return img
    if is_mask:
        interp = cv2.INTER_NEAREST
    else:
        interp = cv2.INTER_AREA if max(h, w) > size else cv2.INTER_LINEAR
    return cv2.resize(img, (size, size), interpolation=interp)


def _process_pair(task: Tuple) -> Tuple[str, Optional[str]]:
    """单组图像/mask/标签处理，返回 (src, err)。err=None 表示成功。

    task 为
      (img_path, mask_path, label_path, img_out, mask_out, label_out,
       size, image_fill, mask_fill, label_fill)
    其中 label_path / label_out 可为 None（未启用标签）。
    """
    (img_path, mask_path, label_path, img_out, mask_out, label_out,
     size, image_fill, mask_fill, label_fill) = task
    try:
        img = _ensure_uint8(_imread(img_path))
        mask = _ensure_uint8(_imread(mask_path))

        img_sq = pad_to_square(img, image_fill)
        mask_sq = pad_to_square(mask, mask_fill)

        img_final = resize_to(img_sq, size, is_mask=False)
        mask_final = resize_to(mask_sq, size, is_mask=True)

        os.makedirs(os.path.dirname(img_out) or ".", exist_ok=True)
        os.makedirs(os.path.dirname(mask_out) or ".", exist_ok=True)
        _imwrite(img_out, img_final)
        _imwrite(mask_out, mask_final)

        if label_path is not None and label_out is not None:
            # 标签与 mask 同规则：最近邻缩放，避免插值出非法标签值
            label = _ensure_uint8(_imread(label_path))
            label_sq = pad_to_square(label, label_fill)
            label_final = resize_to(label_sq, size, is_mask=True)
            os.makedirs(os.path.dirname(label_out) or ".", exist_ok=True)
            _imwrite(label_out, label_final)
        return img_path, None
    except Exception as err:
        return img_path, "{}: {}".format(type(err).__name__, err)


# ------------------------------------------------------------------
# 配对
# ------------------------------------------------------------------
def _find_companion(directory: str, target_stem: str) -> Optional[str]:
    """在 directory 中按 stem 寻找任意支持的图像扩展名，找不到返回 None。"""
    for ext in IMAGE_EXTS:
        cand = os.path.join(directory, target_stem + ext)
        if os.path.exists(cand):
            return cand
    return None


def build_pairs(
    images_dir: str,
    masks_dir: str,
    mask_suffix: str = "",
    labels_dir: Optional[str] = None,
    label_suffix: str = "",
) -> Tuple[List[Tuple[str, str, Optional[str], str]], List[Tuple[str, str]]]:
    """按相对路径 stem 配对，返回 (pairs, missing)。

    pairs 元素：(img_path, mask_path, label_path, out_stem)
        label_path 在未提供 labels_dir 时为 None。
    missing 元素：(img_path, 原因)，如 "缺少 mask" / "缺少标签"。
    out_stem 是相对 images_dir 去掉扩展名的路径，用于镜像输出目录。
    """
    imgs = _list_images(images_dir)
    images_abs = os.path.abspath(images_dir)

    # 同目录 + 后缀模式：跳过 mask / 标签文件自身
    skip_suffixes: List[str] = []
    if images_abs == os.path.abspath(masks_dir) and mask_suffix:
        skip_suffixes.append(mask_suffix)
    # labels 与图像同目录（或未指定 labels 时）说明后缀文件就混在图像目录中，
    # 需要显式跳过；labels 在独立目录时不影响图像枚举。
    labels_share_images = labels_dir is None or images_abs == os.path.abspath(labels_dir)
    if labels_share_images and label_suffix:
        skip_suffixes.append(label_suffix)

    pairs: List[Tuple[str, str, Optional[str], str]] = []
    missing: List[Tuple[str, str]] = []

    for img_path in imgs:
        rel = os.path.relpath(img_path, images_dir)
        stem, _ext = os.path.splitext(rel)
        if any(stem.endswith(s) for s in skip_suffixes):
            continue

        mask_path = _find_companion(masks_dir, stem + mask_suffix)
        if mask_path is None:
            missing.append((img_path, "缺少 mask"))
            continue

        label_path: Optional[str] = None
        if labels_dir is not None:
            label_path = _find_companion(labels_dir, stem + label_suffix)
            if label_path is None:
                missing.append((img_path, "缺少标签"))
                continue

        pairs.append((img_path, mask_path, label_path, stem))
    return pairs, missing


# ------------------------------------------------------------------
# 主流程
# ------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="印章图像+mask（+可选标签）：先 pad 成正方形，再 resize 到指定尺寸（默认 256x256）"
    )
    parser.add_argument("--images", required=True, help="印章图像文件夹")
    parser.add_argument("--masks", required=True, help="印章 mask 文件夹")
    parser.add_argument("--labels", default=None,
                        help="标签图像文件夹（可选；按 stem 与图像/mask 同步处理）")
    parser.add_argument("-o", "--output", default="pad_to_square", help="输出根目录")
    parser.add_argument("--size", type=int, default=256, help="输出边长（默认 256）")
    parser.add_argument("--image-fill", type=int, default=255,
                        help="图像 pad 填充值（默认 255 白）")
    parser.add_argument("--mask-fill", type=int, default=0,
                        help="mask pad 填充值（默认 0 黑；若 mask 白=背景黑=印章请设 255）")
    parser.add_argument("--label-fill", type=int, default=255,
                        help="标签 pad 填充值（默认 255，常用作忽略区；按标签约定可改 0）")
    parser.add_argument("--mask-suffix", default="",
                        help="mask 文件名相对图像的额外后缀，例如 _mask")
    parser.add_argument("--label-suffix", default="",
                        help="标签文件名相对图像的额外后缀，例如 _label")
    parser.add_argument("--out-images", default="images", help="输出图像子目录名")
    parser.add_argument("--out-masks", default="masks", help="输出 mask 子目录名")
    parser.add_argument("--out-labels", default="labels", help="输出标签子目录名")
    parser.add_argument("-j", "--workers", type=int, default=1, help="进程数")
    args = parser.parse_args()

    if args.size <= 0:
        raise ValueError("--size 必须为正整数")
    if not os.path.isdir(args.images):
        raise NotADirectoryError("图像文件夹不存在: {}".format(args.images))
    if not os.path.isdir(args.masks):
        raise NotADirectoryError("mask 文件夹不存在: {}".format(args.masks))
    if args.labels is not None and not os.path.isdir(args.labels):
        raise NotADirectoryError("标签文件夹不存在: {}".format(args.labels))

    pairs, missing = build_pairs(
        args.images, args.masks, args.mask_suffix,
        labels_dir=args.labels, label_suffix=args.label_suffix,
    )
    if not pairs:
        raise ValueError(
            "没有找到匹配的图像/mask/标签对。请检查文件名、--mask-suffix / --label-suffix，"
            "或 --images/--masks/--labels 目录。"
        )
    if missing:
        print("警告: {} 张图像缺少配对文件（已跳过）".format(len(missing)))
        for p, reason in missing[:5]:
            print("  {}（{}）".format(p, reason))
        if len(missing) > 5:
            print("  ...")

    out_images_dir = os.path.join(args.output, args.out_images)
    out_masks_dir = os.path.join(args.output, args.out_masks)
    os.makedirs(out_images_dir, exist_ok=True)
    os.makedirs(out_masks_dir, exist_ok=True)

    out_labels_dir: Optional[str] = None
    if args.labels is not None:
        out_labels_dir = os.path.join(args.output, args.out_labels)
        os.makedirs(out_labels_dir, exist_ok=True)

    tasks = []
    for img_path, mask_path, label_path, stem in pairs:
        img_out = os.path.join(out_images_dir, stem + ".png")
        mask_out = os.path.join(out_masks_dir, stem + ".png")
        label_out = None
        if label_path is not None and out_labels_dir is not None:
            label_out = os.path.join(out_labels_dir, stem + ".png")
        tasks.append((img_path, mask_path, label_path, img_out, mask_out, label_out,
                      args.size, args.image_fill, args.mask_fill, args.label_fill))

    failed: List[Tuple[str, str]] = []
    ok = 0
    if args.workers <= 1:
        for t in tasks:
            src, err = _process_pair(t)
            if err:
                failed.append((src, err))
            else:
                ok += 1
    else:
        with ProcessPoolExecutor(max_workers=int(args.workers)) as pool:
            futures = [pool.submit(_process_pair, t) for t in tasks]
            for fut in as_completed(futures):
                src, err = fut.result()
                if err:
                    failed.append((src, err))
                else:
                    ok += 1

    print("处理完成：成功 {} / 共 {}，失败 {}".format(ok, len(tasks), len(failed)))
    print("输出图像: {}".format(os.path.abspath(out_images_dir)))
    print("输出 mask: {}".format(os.path.abspath(out_masks_dir)))
    if out_labels_dir is not None:
        print("输出标签: {}".format(os.path.abspath(out_labels_dir)))
    if failed:
        print("失败明细:")
        for src, err in failed:
            print("  {} -> {}".format(src, err))


if __name__ == "__main__":
    main()