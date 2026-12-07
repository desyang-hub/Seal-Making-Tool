# -*- coding: utf-8 -*-
"""按比例把印章合成数据集划分为 train / val / test。

输入目录（``synthesize_dataset.py`` / ``synthesize_dataset_v1.py`` /
``synthesize_dataset_v2.py`` 的输出）::

    dataset/
    ├── images/000000.png   带章合成图
    ├── masks/000000.png    GT 掩膜
    ├── clean/000000.png    干净文档
    └── boxes/000000.txt    可选，v2 的 YOLO bbox 标签

输出（默认 ``dataset_split/``，目录结构与输入一致）::

    dataset_split/
    ├── train/{images,masks,clean[,boxes]}
    ├── val/{images,masks,clean[,boxes]}
    └── test/{images,masks,clean[,boxes]}

划分按样本（同名的 images/masks/clean 视为一个样本），用固定 seed 打乱后
按 7:1:2 切分，保证可复现；三份数据互不重叠。``boxes/`` 是可选子目录：
存在时按同名 stem 一起迁移；某个样本缺少 bbox 时只跳过该 bbox，不影响样本划分。

用法::

    from split_dataset import split_dataset

    split_dataset("dataset", "dataset_split", ratios=(0.7, 0.1, 0.2), seed=0)
    split_dataset("dataset", mode="hardlink")   # 硬链接，不占额外空间

命令行::

    python split_dataset.py dataset -o dataset_split --mode copy

Windows 下：``--mode symlink`` 需要管理员权限或开发者模式，一般用 ``copy`` / ``hardlink``。
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
from typing import Dict, List, Optional, Sequence, Tuple

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
BOX_EXTS = (".txt",)
SPLIT_NAMES = ("train", "val", "test")
SUBDIRS = ("images", "masks", "clean")
OPTIONAL_SUBDIRS = ("boxes",)


def _list_files(directory: str, exts: Sequence[str] = IMAGE_EXTS) -> Dict[str, str]:
    """返回 {文件名主干: 完整路径}。"""
    files: Dict[str, str] = {}
    if not os.path.isdir(directory):
        return files
    for name in sorted(os.listdir(directory)):
        stem, ext = os.path.splitext(name)
        if ext.lower() in exts:
            files[stem] = os.path.join(directory, name)
    return files


def _transfer(src: str, dst: str, mode: str) -> str:
    """把单个文件放入输出目录，返回实际使用的方式（hardlink/copy/symlink）。"""
    if os.path.lexists(dst):
        os.remove(dst)
    if mode == "hardlink":
        try:
            os.link(src, dst)  # 同一磁盘卷上不占额外空间
            return "hardlink"
        except OSError:
            shutil.copy2(src, dst)  # 跨卷/不支持时退回复制
            return "copy"
    if mode == "symlink":
        os.symlink(os.path.abspath(src), dst)
        return "symlink"
    shutil.copy2(src, dst)
    return "copy"


def split_dataset(
    dataset_dir: str,
    output_dir: Optional[str] = None,
    ratios: Tuple[float, float, float] = (0.7, 0.1, 0.2),
    seed: int = 0,
    mode: str = "copy",
    overwrite: bool = False,
    verbose: bool = True,
) -> Dict[str, object]:
    """按比例划分数据集。

    Args:
        dataset_dir: 含 images/ masks/ clean/ 的数据集目录。
        output_dir: 输出目录，默认 ``<dataset_dir>_split``。
        ratios: (train, val, test) 比例，三者之和需为 1。
        seed: 打乱样本顺序的随机种子，保证划分可复现。
        mode: 文件写入方式：``copy``（复制）、``hardlink``（硬链接，失败自动退回复制）、
            ``symlink``（软链接）。
        overwrite: 输出目录非空时是否清空已有的 train/val/test 后重写。
        verbose: 是否打印进度。

    Returns:
        汇总 dict：total / splits / skipped / output_dir / 实际写入方式统计。
    """
    if not os.path.isdir(dataset_dir):
        raise NotADirectoryError("数据集目录不存在: {}".format(dataset_dir))
    if mode not in ("copy", "hardlink", "symlink"):
        raise ValueError("mode 仅支持 copy / hardlink / symlink，当前: {}".format(mode))

    r_train, r_val, r_test = (float(r) for r in ratios)
    if abs(r_train + r_val + r_test - 1.0) > 1e-6 or min(r_train, r_val, r_test) < 0:
        raise ValueError("ratios 需非负且和为 1，当前为 {}".format(ratios))

    source: Dict[str, Dict[str, str]] = {
        sub: _list_files(os.path.join(dataset_dir, sub)) for sub in SUBDIRS
    }
    for sub in OPTIONAL_SUBDIRS:
        source[sub] = _list_files(os.path.join(dataset_dir, sub), BOX_EXTS)

    present_subs = [sub for sub in SUBDIRS if source[sub]]
    present_optional = [sub for sub in OPTIONAL_SUBDIRS if source[sub]]
    all_subs = present_subs + present_optional
    if "images" not in present_subs or "masks" not in present_subs:
        raise ValueError("数据集目录需包含 images/ 与 masks/ 子目录: {}".format(dataset_dir))

    all_stems = sorted(source["images"])
    if not all_stems:
        raise ValueError("images/ 目录中没有可划分的图像: {}".format(dataset_dir))

    stems: List[str] = []
    skipped: List[Dict[str, object]] = []
    for stem in all_stems:
        missing = [sub for sub in present_subs if stem not in source[sub]]
        if missing:
            skipped.append({"stem": stem, "missing": missing})
        else:
            stems.append(stem)
    if not stems:
        raise ValueError("没有 images/masks(/clean) 三者齐全的样本")

    if output_dir is None:
        output_dir = os.path.normpath(dataset_dir) + "_split"
    if os.path.isdir(output_dir) and os.listdir(output_dir):
        if not overwrite:
            raise FileExistsError(
                "输出目录非空，如需覆盖请设置 overwrite=True 或 --overwrite: {}".format(output_dir))
        for name in SPLIT_NAMES:  # 只清理本脚本管理的三份划分
            path = os.path.join(output_dir, name)
            if os.path.isdir(path):
                shutil.rmtree(path)

    random.Random(seed).shuffle(stems)

    n = len(stems)
    n_train = int(n * r_train)
    n_val = int(n * r_val)
    n_test = n - n_train - n_val
    subsets = {
        "train": stems[:n_train],
        "val": stems[n_train:n_train + n_val],
        "test": stems[n_train + n_val:],
    }

    for split in SPLIT_NAMES:
        for sub in all_subs:
            os.makedirs(os.path.join(output_dir, split, sub), exist_ok=True)

    stats: Dict[str, int] = {}
    used: Dict[str, int] = {"copy": 0, "hardlink": 0, "symlink": 0}
    optional_missing: Dict[str, int] = {sub: 0 for sub in present_optional}

    for split in SPLIT_NAMES:
        subset = subsets[split]
        total = len(subset)
        for i, stem in enumerate(subset, 1):
            for sub in present_subs:
                src = source[sub][stem]
                dst = os.path.join(output_dir, split, sub, os.path.basename(src))
                used[_transfer(src, dst, mode)] += 1
            for sub in present_optional:
                src = source[sub].get(stem)
                if src is None:
                    optional_missing[sub] += 1
                    continue
                dst = os.path.join(output_dir, split, sub, os.path.basename(src))
                used[_transfer(src, dst, mode)] += 1
            if verbose and (i % 500 == 0 or i == total):
                print("\r  {}: {}/{}".format(split, i, total), end="", flush=True)
        if verbose:
            print("\r  {}: {} 个样本{}".format(split, total, " " * 20))
        stats[split] = total

    return {
        "dataset_dir": os.path.abspath(dataset_dir),
        "output_dir": os.path.abspath(output_dir),
        "total": n,
        "splits": stats,
        "skipped": skipped,
        "files": used,
        "subdirs": all_subs,
        "required_subdirs": present_subs,
        "optional_subdirs": present_optional,
        "optional_missing": optional_missing,
        "seed": seed,
        "ratios": (r_train, r_val, r_test),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="按比例划分印章合成数据集（train/val/test）")
    parser.add_argument("dataset", help="数据集目录（含 images/ masks/ clean/）")
    parser.add_argument("-o", "--output", default=None, help="输出目录，默认 <数据集>_split")
    parser.add_argument("--ratios", default="0.7,0.1,0.2", help="train,val,test 比例，默认 0.7,0.1,0.2")
    parser.add_argument("--seed", type=int, default=0, help="随机种子，默认 0")
    parser.add_argument("--mode", choices=["copy", "hardlink", "symlink"], default="copy",
                        help="文件写入方式，默认 copy")
    parser.add_argument("--overwrite", action="store_true", help="输出目录非空时覆盖已有划分")
    args = parser.parse_args()

    parts = [p.strip() for p in args.ratios.split(",") if p.strip()]
    if len(parts) != 3:
        parser.error("--ratios 需要 3 个逗号分隔的数字，如 0.7,0.1,0.2")
    ratios = tuple(float(p) for p in parts)

    summary = split_dataset(
        args.dataset,
        args.output,
        ratios=ratios,
        seed=args.seed,
        mode=args.mode,
        overwrite=args.overwrite,
    )

    print("数据集: {}".format(summary["dataset_dir"]))
    print("输出:   {}".format(summary["output_dir"]))
    print("共 {} 个样本 -> train {} / val {} / test {}".format(
        summary["total"],
        summary["splits"]["train"],
        summary["splits"]["val"],
        summary["splits"]["test"]))
    print("写入方式: {}".format(
        ", ".join("{}={}".format(k, v) for k, v in summary["files"].items() if v)))
    if summary["skipped"]:
        print("跳过 {} 个缺少配对文件的样本".format(len(summary["skipped"])))
        for item in summary["skipped"][:5]:
            print("  {} 缺少 {}".format(item["stem"], "/".join(item["missing"])))
    optional_missing = summary.get("optional_missing") or {}
    for sub, count in optional_missing.items():
        if count:
            print("可选子目录 {} 缺少 {} 个同名文件（不影响样本划分）".format(sub, count))


if __name__ == "__main__":
    main()
