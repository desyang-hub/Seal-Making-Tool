# -*- coding: utf-8 -*-
"""基于 OpenCV 的 HSV 颜色检测与分割。

流程：
1. BGR 图像 -> HSV 空间（OpenCV 的 H 范围为 0~180）；
2. 每种颜色可定义多段 HSV 区间（如红色跨越 H=0 两端），用 cv2.inRange 逐段取并集；
3. 形态学开/闭运算去噪，连通域面积过滤小噪点；
4. 输出每种颜色的掩膜、统计信息（面积/占比/连通域）与带标注的可视化图。

用法::

    from color_detector import detect_colors, COLOR_HSV_RANGES

    result = detect_colors("image.jpg", COLOR_HSV_RANGES, min_area=80)
    print(result.stats)                 # {颜色: {area, ratio, region_count}}
    cv2.imwrite("mask_red.png", result.masks["红"])
    cv2.imwrite("vis.png", result.vis)
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

HSVValue = Tuple[int, int, int]
RangePair = Tuple[HSVValue, HSVValue]
FlatRange = Tuple[int, int, int, int, int, int]
# 颜色定义：单个 (lower, upper)、扁平 6 元组，或区间对列表 [(lower, upper), ...]
ColorRanges = Union[RangePair, FlatRange, Sequence[RangePair], Sequence[FlatRange]]

# 用户提供的 HSV 区间（OpenCV 口径：H 0~180，S/V 0~255）
COLOR_HSV_RANGES: Dict[str, List[RangePair]] = {
    "黑": [((0, 0, 0), (180, 255, 46))],
    "灰": [((0, 0, 46), (180, 43, 220))],
    "白": [((0, 0, 221), (180, 30, 255))],
    "红": [((0, 43, 46), (10, 255, 255)), ((156, 43, 46), (180, 255, 255))],  # 红色分两段
    "橙": [((11, 43, 46), (25, 255, 255))],
    "黄": [((26, 43, 46), (34, 255, 255))],
    "绿": [((35, 43, 46), (77, 255, 255))],
    "青": [((78, 43, 46), (99, 255, 255))],
    "蓝": [((100, 43, 46), (124, 255, 255))],
    "紫": [((125, 43, 46), (155, 255, 255))],
}

# cv2.putText 不支持中文，可视化时使用英文标签
COLOR_LABELS: Dict[str, str] = {
    "黑": "black",
    "灰": "gray",
    "白": "white",
    "红": "red",
    "橙": "orange",
    "黄": "yellow",
    "绿": "green",
    "青": "cyan",
    "蓝": "blue",
    "紫": "purple",
}


@dataclass
class ColorRegion:
    """一个连通域（同色前景块）。"""

    color: str
    x: int
    y: int
    w: int
    h: int
    area: int

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h


@dataclass
class ColorDetectionResult:
    masks: Dict[str, np.ndarray]
    regions: List[ColorRegion]
    stats: Dict[str, Dict[str, Union[int, float]]]
    vis: np.ndarray

    def mask(self, color: str) -> np.ndarray:
        return self.masks[color]

    def regions_of(self, color: str) -> List[ColorRegion]:
        return [r for r in self.regions if r.color == color]


def normalize_ranges(ranges: ColorRanges) -> List[RangePair]:
    """把各种写法统一成 [(lower, upper), ...]。

    支持：
    - ((0, 43, 46), (10, 255, 255))                 单个区间
    - (0, 43, 46, 10, 255, 255)                     扁平写法
    - [((0, 43, 46), (10, 255, 255))]               区间列表
    - [((0, 43, 46), (10, 255, 255)), (...)]        多段区间（如红色）
    """
    if not ranges:
        return []
    if _is_range_pair(ranges):
        return [(_to_hsv_value(ranges[0]), _to_hsv_value(ranges[1]))]
    if _is_flat_range(ranges):
        nums = [float(v) for v in ranges]
        return [(_to_hsv_value(nums[:3]), _to_hsv_value(nums[3:]))]

    pairs: List[RangePair] = []
    for item in ranges:
        pairs.extend(normalize_ranges(item))
    return pairs


def _is_flat_range(value) -> bool:
    """判断是否为 (h1, s1, v1, h2, s2, v2) 形式的扁平区间。"""
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != 6:
        return False
    try:
        [float(x) for x in value]
    except (TypeError, ValueError):
        return False
    return True


def _is_range_pair(value) -> bool:
    """判断是否为 ((h,s,v), (h,s,v)) 形式的单个区间。"""
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != 2:
        return False
    if not all(isinstance(b, (list, tuple, np.ndarray)) and len(b) == 3 for b in value):
        return False
    try:
        [float(x) for b in value for x in b]
    except (TypeError, ValueError):
        return False
    return True


def _to_hsv_value(value) -> HSVValue:
    hsv = [int(np.clip(round(float(v)), 0, 255)) for v in value]
    hsv[0] = min(hsv[0], 180)  # OpenCV 的 H 通道上限为 180
    return hsv[0], hsv[1], hsv[2]


def _ensure_bgr(image: np.ndarray) -> np.ndarray:
    if image is None:
        raise ValueError("输入图像为空")
    if image.dtype == np.float32 or image.dtype == np.float64:
        image = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def load_image(image: Union[str, np.ndarray]) -> np.ndarray:
    """读取图像：既接受文件路径（兼容中文路径），也接受已有的 BGR 数组。"""
    if not isinstance(image, str):
        return _ensure_bgr(image)
    data = np.fromfile(image, dtype=np.uint8)  # np.fromfile 兼容中文路径
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise ValueError("图像读取失败: {}".format(image))
    return img


def build_mask(hsv: np.ndarray, ranges: ColorRanges, kernel_size: int = 3) -> np.ndarray:
    """在 HSV 图像上按颜色区间生成二值掩膜（多段区间取并集）。

    Args:
        hsv: cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV) 的结果。
        ranges: 颜色区间，见 normalize_ranges。
        kernel_size: 形态学核大小，<=1 表示不做形态学处理。
    """
    pairs = normalize_ranges(ranges)
    if not pairs:
        raise ValueError("颜色区间为空，无法生成掩膜")

    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lower, upper in pairs:
        part = cv2.inRange(hsv, np.array(lower, np.uint8), np.array(upper, np.uint8))
        cv2.bitwise_or(mask, part, dst=mask)

    if kernel_size and kernel_size > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)   # 去掉孤立噪点
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)  # 填补空洞
    return mask


def _filter_components(mask: np.ndarray, color: str, min_area: int) -> Tuple[np.ndarray, List[ColorRegion]]:
    """按连通域面积过滤，返回清理后的掩膜与保留下来的区域列表。"""
    num, labels, comp_stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num <= 1:
        return mask, []

    areas = comp_stats[1:, cv2.CC_STAT_AREA]
    keep_ids = [int(i) + 1 for i in np.nonzero(areas >= min_area)[0]]
    if not keep_ids:
        return np.zeros_like(mask), []

    cleaned = (np.isin(labels, keep_ids).astype(np.uint8)) * 255
    regions = [
        ColorRegion(
            color=color,
            x=int(comp_stats[i, cv2.CC_STAT_LEFT]),
            y=int(comp_stats[i, cv2.CC_STAT_TOP]),
            w=int(comp_stats[i, cv2.CC_STAT_WIDTH]),
            h=int(comp_stats[i, cv2.CC_STAT_HEIGHT]),
            area=int(comp_stats[i, cv2.CC_STAT_AREA]),
        )
        for i in keep_ids
    ]
    return cleaned, regions


def _draw_result(
    bgr: np.ndarray,
    masks: Mapping[str, np.ndarray],
    regions: Sequence[ColorRegion],
    labels: Mapping[str, str],
) -> np.ndarray:
    """在原图上绘制轮廓与标签，轮廓颜色取该掩膜区域的平均 BGR 色。"""
    vis = bgr.copy()
    for name, mask in masks.items():
        if cv2.countNonZero(mask) == 0:
            continue
        mean_bgr = cv2.mean(bgr, mask=mask)[:3]
        draw_color = tuple(int(np.clip(c, 0, 255)) for c in mean_bgr)
        # 平均色接近纯黑/纯白时，用绿色保证可见性
        if sum(draw_color) < 90 or sum(draw_color) > 720:
            draw_color = (0, 255, 0)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, draw_color, 2)

    for r in regions:
        label = "{} {}x{}".format(labels.get(r.color, r.color), r.w, r.h)
        org = (r.x, max(r.y - 6, 12))
        cv2.putText(vis, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def detect_colors(
    image: Union[str, np.ndarray],
    color_ranges: Optional[Mapping[str, ColorRanges]] = None,
    min_area: int = 50,
    kernel_size: int = 3,
    draw: bool = True,
    labels: Optional[Mapping[str, str]] = None,
) -> ColorDetectionResult:
    """对输入图像做多颜色检测/分割。

    Args:
        image: BGR 图像数组，或图像文件路径。
        color_ranges: {颜色名: HSV 区间或区间列表}，默认使用 COLOR_HSV_RANGES。
        min_area: 连通域最小面积（像素），小于该值的块被丢弃（设为 0 可保留全部）。
        kernel_size: 形态学核大小，用于去噪；<=1 关闭。
        draw: 是否生成带轮廓/标签的可视化图。
        labels: 可视化标签映射，默认 COLOR_LABELS（cv2.putText 不支持中文）。

    Returns:
        ColorDetectionResult：各颜色掩膜、连通域列表、统计信息、可视化图。
    """
    if isinstance(image, str):
        bgr = load_image(image)
    else:
        bgr = _ensure_bgr(image)

    ranges_map = COLOR_HSV_RANGES if color_ranges is None else color_ranges
    label_map = COLOR_LABELS if labels is None else labels

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    total_pixels = float(bgr.shape[0] * bgr.shape[1])

    masks: Dict[str, np.ndarray] = {}
    regions: List[ColorRegion] = []
    stats: Dict[str, Dict[str, Union[int, float]]] = {}

    for name, ranges in ranges_map.items():
        mask = build_mask(hsv, ranges, kernel_size)
        mask, color_regions = _filter_components(mask, name, max(int(min_area), 0))
        area = int(cv2.countNonZero(mask))
        masks[name] = mask
        regions.extend(color_regions)
        stats[name] = {
            "area": area,
            "ratio": round(area / total_pixels, 6),
            "region_count": len(color_regions),
        }

    vis = _draw_result(bgr, masks, regions, label_map) if draw else bgr.copy()
    return ColorDetectionResult(masks=masks, regions=regions, stats=stats, vis=vis)


def extract_color(
    image: Union[str, np.ndarray],
    color_ranges: ColorRanges,
    kernel_size: int = 3,
    min_area: int = 50,
) -> np.ndarray:
    """只保留指定颜色的像素，其余置黑。"""
    bgr = load_image(image)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = build_mask(hsv, color_ranges, kernel_size)
    mask, _ = _filter_components(mask, "color", max(int(min_area), 0))
    return cv2.bitwise_and(bgr, bgr, mask=mask)


def main() -> None:
    parser = argparse.ArgumentParser(description="基于 HSV 区间的颜色检测")
    parser.add_argument("image", help="输入图像路径")
    parser.add_argument("-o", "--out-dir", default="output", help="输出目录")
    parser.add_argument("--min-area", type=int, default=50, help="连通域最小面积")
    parser.add_argument("--kernel", type=int, default=3, help="形态学核大小")
    args = parser.parse_args()

    result = detect_colors(args.image, min_area=args.min_area, kernel_size=args.kernel)
    os.makedirs(args.out_dir, exist_ok=True)

    cv2.imencode(".png", result.vis)[1].tofile(os.path.join(args.out_dir, "vis.png"))
    for name, mask in result.masks.items():
        if mask.any():
            cv2.imencode(".png", mask)[1].tofile(os.path.join(args.out_dir, "mask_{}.png".format(name)))

    for name, info in result.stats.items():
        if info["area"]:
            print("{}: 面积={} 占比={:.2%} 连通域={}".format(
                name, info["area"], info["ratio"], info["region_count"]))
    print("结果已保存到: {}".format(os.path.abspath(args.out_dir)))


if __name__ == "__main__":
    main()
