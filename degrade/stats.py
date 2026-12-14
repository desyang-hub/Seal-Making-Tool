# -*- coding: utf-8 -*-
"""统计图像域指标，用于对比真实文档与退化后合成数据。

指标（均在灰度 / HSV 上计算）：
- ``brightness``：灰度均值；
- ``contrast``：灰度标准差；
- ``p1`` / ``p99``：灰度 1% / 99% 分位；
- ``sat``：HSV 饱和度均值；
- ``sharpness``：Laplacian 方差，越高越锐；
- ``noise``：高通残差标准差，越高噪声越强；
- ``dark_ratio``：灰度 < 64 的像素比例，反映文字密度。

用法::

    python -m degrade.stats real_docs dataset/images dataset_degraded/images
    python -m degrade.stats real_docs dataset_degraded/images --limit 200 --json stats.json
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
METRICS = ("brightness", "contrast", "p1", "p99", "sat",
           "sharpness", "noise", "dark_ratio")


def _imread(path: str) -> Optional[np.ndarray]:
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _list_images(root: str) -> List[str]:
    paths: List[str] = []
    for dirpath, _dirs, names in os.walk(root):
        for name in sorted(names):
            if os.path.splitext(name)[1].lower() in IMAGE_EXTS:
                paths.append(os.path.join(dirpath, name))
    return sorted(paths)


def image_metrics(image: np.ndarray) -> Dict[str, float]:
    if image.ndim == 2:
        gray = image
        hsv = None
    else:
        gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2HSV)
    gray_f = gray.astype(np.float32)
    p1, p99 = np.percentile(gray_f, (1, 99))
    blur = cv2.GaussianBlur(gray_f, (0, 0), 1.2)
    noise = float((gray_f - blur).std())
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    sat = float(hsv[:, :, 1].mean()) if hsv is not None else 0.0
    return {
        "brightness": float(gray_f.mean()),
        "contrast": float(gray_f.std()),
        "p1": float(p1),
        "p99": float(p99),
        "sat": sat,
        "sharpness": float(lap.var()),
        "noise": noise,
        "dark_ratio": float((gray_f < 64).mean()),
    }


def collect(root: str, limit: int = 0) -> Tuple[List[Dict[str, float]], List[str]]:
    paths = _list_images(root)
    if limit and limit > 0:
        paths = paths[:int(limit)]
    rows: List[Dict[str, float]] = []
    failed: List[str] = []
    for path in paths:
        image = _imread(path)
        if image is None:
            failed.append(path)
            continue
        rows.append(image_metrics(image))
    return rows, failed


def summarize(rows: Sequence[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    if not rows:
        return {}
    result: Dict[str, Dict[str, float]] = {}
    for name in METRICS:
        values = np.asarray([r[name] for r in rows], np.float64)
        result[name] = {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "p10": float(np.percentile(values, 10)),
            "p90": float(np.percentile(values, 90)),
        }
    return result


def _print_group(name: str, n: int,
                 summary: Dict[str, Dict[str, float]]) -> None:
    print("\n[{}]  n={}".format(name, n))
    print("  {:<12} {:>10} {:>10} {:>10} {:>10}".format(
        "metric", "mean", "std", "p10", "p90"))
    for metric in METRICS:
        if metric not in summary:
            continue
        s = summary[metric]
        print("  {:<12} {:>10.2f} {:>10.2f} {:>10.2f} {:>10.2f}".format(
            metric, s["mean"], s["std"], s["p10"], s["p90"]))


def main() -> None:
    parser = argparse.ArgumentParser(description="对比真实文档与退化数据的域指标")
    parser.add_argument("dirs", nargs="+", help="待统计的图像文件夹（递归）")
    parser.add_argument("--limit", type=int, default=0,
                        help="每个文件夹最多统计多少张，0=全部")
    parser.add_argument("--json", default=None, help="可选：保存统计结果 JSON")
    args = parser.parse_args()

    output: Dict[str, object] = {}
    for root in args.dirs:
        if not os.path.isdir(root):
            print("跳过不存在的目录: {}".format(root))
            continue
        rows, failed = collect(root, args.limit)
        summary = summarize(rows)
        name = os.path.basename(os.path.normpath(root)) or root
        output[name] = {
            "path": os.path.abspath(root),
            "count": len(rows),
            "failed": failed,
            "metrics": summary,
        }
        _print_group(name, len(rows), summary)
        if failed:
            print("  读取失败 {} 张".format(len(failed)))

    if args.json:
        parent = os.path.dirname(os.path.abspath(args.json))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        print("\n统计结果已保存: {}".format(os.path.abspath(args.json)))


if __name__ == "__main__":
    main()
