# -*- coding: utf-8 -*-
"""生成退化前后对比图，便于快速调参。

用法::

    python -m degrade.preview --images dataset/images --masks dataset/masks \
        -o preview --count 4 --presets mild,scan,photo,aged --seed 0

输出 ``preview/preview_000.png`` 等，每行一张原图及其不同预设的退化结果。
"""

from __future__ import annotations

import argparse
import os
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .realistic import (
    DocumentDegrader,
    PRESET_NAMES,
    normalize_mask,
    preset,
)


def _imread(path: str, flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def _imwrite(path: str, image: np.ndarray) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    ext = os.path.splitext(path)[1].lower() or ".png"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        raise IOError("图像编码失败: {}".format(path))
    buf.tofile(path)


def _list_images(root: str) -> List[str]:
    paths: List[str] = []
    for dirpath, _dirs, names in os.walk(root):
        for name in sorted(names):
            if os.path.splitext(name)[1].lower() in (
                    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"):
                paths.append(os.path.join(dirpath, name))
    return sorted(paths)


def _fit_tile(image: np.ndarray, height: int, width: int) -> np.ndarray:
    h, w = image.shape[:2]
    scale = min(width / float(w), height / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    tile = np.full((height, width, 3), 255, np.uint8)
    x = (width - nw) // 2
    y = (height - nh) // 2
    tile[y:y + nh, x:x + nw] = resized
    return tile


def _label_tile(tile: np.ndarray, text: str) -> np.ndarray:
    out = tile.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1] - 1, 22), (0, 0, 0), -1)
    cv2.putText(out, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="印章数据退化预览")
    parser.add_argument("--images", required=True, help="合成图文件夹")
    parser.add_argument("--masks", default=None, help="印章掩膜文件夹（可选）")
    parser.add_argument("-o", "--output", default="preview", help="输出文件夹")
    parser.add_argument("--presets", default=",".join(PRESET_NAMES),
                        help="逗号分隔的预设列表")
    parser.add_argument("--count", type=int, default=4, help="生成多少组对比图")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument("--tile-height", type=int, default=360,
                        help="每个预览块的高度")
    parser.add_argument("--tile-width", type=int, default=360,
                        help="每个预览块的宽度")
    args = parser.parse_args()

    presets = [p.strip() for p in str(args.presets).split(",") if p.strip()]
    for name in presets:
        preset(name)  # 提前校验

    images = _list_images(args.images)
    if not images:
        raise ValueError("没有找到图像: {}".format(args.images))
    if args.count > 0:
        images = images[:args.count]

    mask_map = {}
    if args.masks:
        for path in _list_images(args.masks):
            mask_map[os.path.splitext(os.path.basename(path))[0]] = path

    for index, img_path in enumerate(images):
        key = os.path.splitext(os.path.basename(img_path))[0]
        image = _imread(img_path, cv2.IMREAD_COLOR)
        if image is None:
            print("跳过读取失败: {}".format(img_path))
            continue
        mask = None
        mask_path = mask_map.get(key)
        if mask_path:
            mask = _imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                mask = normalize_mask(mask)

        tiles = [_label_tile(_fit_tile(image, args.tile_height, args.tile_width),
                             "original")]
        for name in presets:
            deg = DocumentDegrader(preset(name), seed=args.seed + index)
            state = deg.sample_state(*image.shape[:2])
            out, _mask_out, _ops = deg.apply_image(image, state, mask)
            tiles.append(_label_tile(
                _fit_tile(out, args.tile_height, args.tile_width), name))

        sheet = np.hstack(tiles)
        out_path = os.path.join(args.output, "preview_{:03d}.png".format(index))
        _imwrite(out_path, sheet)
        print("已生成: {}  ({})".format(out_path, key))

    print("预览目录: {}".format(os.path.abspath(args.output)))


if __name__ == "__main__":
    main()
