#!python
# coding=utf-8
"""对合成印章数据集做受控的真实感退化（批处理）。

支持的数据流（按文件名 stem 自动配对）::

    dataset/
    ├── images/   # 必选：带章合成图（LQ）
    ├── masks/    # 可选：印章二值掩膜
    ├── labels/   # 可选：干净文档 / 标签图（GT）
    └── seals/    # 可选：纯印章图

输出结构与输入一致，默认保存为 PNG，避免二次 JPEG 压缩。默认
``images`` 与图像型 ``labels`` 共用同一个 state 同步退化（几何、光照、模糊、
噪声、污渍、JPEG 参数完全一致，随机场也完全一致），两者差异只来自印章本身；
``masks`` 只做几何对齐；``seals`` 可通过 ``--seal-mode degrade`` 单独做墨量调制。

用法::

    # 默认按权重混合 mild / scan / photo / copy / aged
    python batch_degenerate.py \
        --images dataset/images \
        --masks dataset/masks \
        --labels dataset/clean \
        -o dataset_degraded \
        --preset mix --seed 0 -j 8

    # 只使用部分预设，并自定义权重
    python batch_degenerate.py ... --preset mild,scan,photo \
        --preset-weights mild:2,scan:3,photo:1

    # 只看前 20 张、开启覆盖
    python batch_degenerate.py --images ... -o ... --limit 20 --overwrite

    # 纯印章也做墨量退化
    python batch_degenerate.py ... --seals dataset/seals --seal-mode degrade
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from degrade.realistic import (
    DocumentDegrader,
    PRESET_NAMES,
    guess_label_kind,
    normalize_mask,
    preset,
)

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

# 混合预设的默认权重：普通扫描为主，重退化只占少量
DEFAULT_PRESET_WEIGHTS: Dict[str, float] = {
    "mild": 3.0,
    "scan": 4.0,
    "photo": 2.0,
    "copy": 1.0,
    "aged": 1.0,
}

# 进程内配置（由 initializer 写入）
_WORKER: Dict[str, object] = {}


# ------------------------------------------------------------------
# I/O：兼容中文路径
# ------------------------------------------------------------------
def _imread(path: str, flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def _imwrite(path: str, image: np.ndarray) -> None:
    ext = os.path.splitext(path)[1].lower() or ".png"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        raise IOError("图像编码失败: {}".format(path))
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    buf.tofile(path)


# ------------------------------------------------------------------
# 索引与配对
# ------------------------------------------------------------------
def _index_dir(root: Optional[str]) -> Tuple[Dict[str, str], Dict[str, str]]:
    """返回 (按相对路径去扩展名的索引, 按文件名 stem 的索引)。"""
    by_rel: Dict[str, str] = {}
    by_stem: Dict[str, str] = {}
    if not root:
        return by_rel, by_stem
    for dirpath, _dirs, names in os.walk(root):
        for name in names:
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


def _sample_seed(base_seed: Optional[int], key: str) -> Optional[int]:
    """由 base_seed + 样本 key 派生稳定子种子，与任务顺序无关。"""
    if base_seed is None:
        return None
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "little")
    return int((int(base_seed) + value) % (2 ** 63 - 1))


def parse_preset_spec(spec: str) -> List[str]:
    """解析 ``--preset``：``mix`` / 单个名称 / 逗号分隔列表。"""
    text = str(spec).strip().lower()
    if not text:
        raise ValueError("--preset 不能为空")
    if text == "mix":
        return list(PRESET_NAMES)
    names = [part.strip() for part in text.split(",") if part.strip()]
    unknown = [name for name in names if name not in PRESET_NAMES]
    if unknown:
        raise ValueError("未知预设 {}；可选 {}".format(
            unknown, ", ".join(PRESET_NAMES)))
    # 去重并保持顺序
    return list(dict.fromkeys(names))


def parse_preset_weights(spec: Optional[str], names: Sequence[str]) -> List[float]:
    """解析 ``--preset-weights``，返回与 ``names`` 对齐的归一化权重。"""
    if len(names) == 1:
        return [1.0]

    if not spec:
        raw = {name: DEFAULT_PRESET_WEIGHTS.get(name, 1.0) for name in names}
    else:
        raw: Dict[str, float] = {}
        for part in str(spec).split(","):
            part = part.strip()
            if not part:
                continue
            if ":" not in part:
                raise ValueError(
                    "--preset-weights 格式应为 name:weight，例如 mild:3,scan:4")
            name, value = (item.strip() for item in part.split(":", 1))
            if name not in names:
                raise ValueError(
                    "权重中的预设 {} 不在 --preset 列表 {}".format(name, list(names)))
            try:
                weight = float(value)
            except ValueError:
                raise ValueError("预设 {} 的权重不是数字: {}".format(name, value))
            if weight < 0:
                raise ValueError("预设 {} 的权重不能为负".format(name))
            raw[name] = weight

    values = [raw.get(name, 0.0) for name in names]
    total = sum(values)
    if total <= 0:
        raise ValueError("预设权重之和必须大于 0")
    return [value / total for value in values]


def assign_presets(keys: Sequence[str], names: Sequence[str],
                   weights: Sequence[float], base_seed: Optional[int]
                   ) -> Dict[str, str]:
    """按权重为整批样本分配预设。

    使用“最大余数法”确定各预设数量，再对分配结果做一次可复现打乱，
    因此既保证比例接近权重，也能在数据集较小时覆盖到每种预设。
    """
    if not keys:
        return {}
    if len(names) == 1:
        return {key: names[0] for key in keys}

    n = len(keys)
    ideal = np.asarray(weights, np.float64) * n
    counts = np.floor(ideal).astype(np.int64)
    remainder = int(n - counts.sum())
    if remainder > 0:
        order = np.argsort(-(ideal - counts), kind="stable")
        for i in range(remainder):
            counts[order[i % len(order)]] += 1

    # 样本数足够时保证每种预设至少出现一次，避免小数据集缺少某些风格
    if n >= len(names):
        for i in range(len(names)):
            if counts[i] == 0:
                donor = int(np.argmax(counts))
                if counts[donor] > 1:
                    counts[donor] -= 1
                    counts[i] = 1

    pool: List[str] = []
    for name, count in zip(names, counts):
        pool.extend([name] * int(count))

    rng = np.random.default_rng(base_seed)
    rng.shuffle(pool)
    return dict(zip(keys, pool))


def _out_path(out_root: str, sub: str, key: str, ext: str) -> str:
    return os.path.join(out_root, sub, key + ext)


# ------------------------------------------------------------------
# 单样本处理
# ------------------------------------------------------------------
def _init_worker(preset_cfgs: Dict[str, object], out_root: str, label_mode: str,
                 label_kind: str, seal_mode: str, out_ext: str) -> None:
    _WORKER.clear()
    _WORKER.update({
        "presets": preset_cfgs,
        "out_root": out_root,
        "label_mode": label_mode,
        "label_kind": label_kind,
        "seal_mode": seal_mode,
        "out_ext": out_ext,
    })
    cv2.setNumThreads(1)


def _process(task: Tuple[str, str, Optional[str], Optional[str],
                       Optional[str], Optional[int], str]):
    key, img_path, mask_path, label_path, seal_path, seed, preset_name = task
    preset_cfgs = _WORKER["presets"]
    cfg = preset_cfgs[preset_name]  # type: ignore[index]
    out_root = str(_WORKER["out_root"])
    out_ext = str(_WORKER["out_ext"])
    label_mode = str(_WORKER["label_mode"])
    label_kind = str(_WORKER["label_kind"])
    seal_mode = str(_WORKER["seal_mode"])

    try:
        image = _imread(img_path, cv2.IMREAD_COLOR)
        if image is None:
            raise IOError("图像读取失败")
        h, w = image.shape[:2]

        mask = None
        if mask_path:
            mask = _imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise IOError("mask 读取失败: {}".format(mask_path))
            if tuple(mask.shape[:2]) != (h, w):
                raise ValueError("mask 尺寸 {} 与图像 {} 不一致".format(
                    mask.shape[:2], (h, w)))
            mask = normalize_mask(mask)

        label = None
        if label_path:
            label = _imread(label_path, cv2.IMREAD_UNCHANGED)
            if label is None:
                raise IOError("label 读取失败: {}".format(label_path))
            if tuple(label.shape[:2]) != (h, w):
                raise ValueError("label 尺寸 {} 与图像 {} 不一致".format(
                    label.shape[:2], (h, w)))

        seal = None
        if seal_path:
            seal = _imread(seal_path, cv2.IMREAD_UNCHANGED)
            if seal is None:
                raise IOError("纯印章读取失败: {}".format(seal_path))

        deg = DocumentDegrader(cfg, seed=seed)
        state = deg.sample_state(h, w)
        out_image, out_mask, ops = deg.apply_image(image, state, mask)
        _imwrite(_out_path(out_root, "images", key, out_ext), out_image)

        if out_mask is not None:
            _imwrite(_out_path(out_root, "masks", key, out_ext), out_mask)

        if label is not None and label_mode != "none":
            kind = label_kind
            if kind == "auto":
                kind = guess_label_kind(label)
            elif kind == "image":
                kind = "label_image"
            elif kind == "map":
                kind = "label_map"
            if label_mode in ("sync", "degrade"):
                # image 与 label 共用同一个 state：几何 + 全局随机场完全同步
                out_label = deg.apply_label(label, state, kind)
            else:
                out_label = deg.apply_geometry(label, state, kind)
            _imwrite(_out_path(out_root, "labels", key, out_ext), out_label)

        if seal is not None and seal_mode != "none":
            if tuple(seal.shape[:2]) == (h, w):
                seal_state = state
            else:
                seal_state = deg.sample_state(*seal.shape[:2])
            out_seal = deg.apply_geometry(seal, seal_state, "image")
            if seal_mode == "degrade":
                out_seal = deg.apply_seal_effects(out_seal, None, seal_state,
                                                  pure_seal=True)
            _imwrite(_out_path(out_root, "seals", key, out_ext), out_seal)

        return key, preset_name, ops, None
    except Exception as err:  # 单样本失败只记录，不中断
        return key, preset_name, {}, "{}: {}".format(type(err).__name__, err)


def _expected_outputs(out_root: str, key: str, out_ext: str,
                      has_mask: bool, has_label: bool, has_seal: bool,
                      label_mode: str, seal_mode: str) -> List[str]:
    paths = [_out_path(out_root, "images", key, out_ext)]
    if has_mask:
        paths.append(_out_path(out_root, "masks", key, out_ext))
    if has_label and label_mode != "none":
        paths.append(_out_path(out_root, "labels", key, out_ext))
    if has_seal and seal_mode != "none":
        paths.append(_out_path(out_root, "seals", key, out_ext))
    return paths


# ------------------------------------------------------------------
# 主流程
# ------------------------------------------------------------------
def run(args: argparse.Namespace) -> Dict[str, object]:
    if not os.path.isdir(args.images):
        raise NotADirectoryError("images 文件夹不存在: {}".format(args.images))

    img_rel, _ = _index_dir(args.images)
    mask_idx = _index_dir(args.masks)
    label_idx = _index_dir(args.labels)
    seal_idx = _index_dir(args.seals)

    keys = sorted(img_rel.keys())
    if args.limit and args.limit > 0:
        keys = keys[:int(args.limit)]

    out_root = os.path.abspath(args.output)
    os.makedirs(out_root, exist_ok=True)
    out_ext = args.ext if str(args.ext).startswith(".") else "." + str(args.ext)

    preset_names = parse_preset_spec(args.preset)
    preset_weights = parse_preset_weights(
        getattr(args, "preset_weights", None), preset_names)

    # 权重为 0 的预设不参与本批数据，便于用 --preset mix + 权重直接选子集
    active = [(name, weight) for name, weight in zip(preset_names, preset_weights)
              if weight > 0.0]
    preset_names = [name for name, _weight in active]
    preset_weights = [weight for _name, weight in active]
    total_active = sum(preset_weights)
    preset_weights = [weight / total_active for weight in preset_weights]
    preset_cfgs = {name: preset(name) for name in preset_names}

    pending: List[Tuple[str, str, Optional[str], Optional[str], Optional[str]]] = []
    skipped = 0
    missing = Counter()
    for key in keys:
        img_path = img_rel[key]
        mask_path = _lookup(mask_idx, key)
        label_path = _lookup(label_idx, key)
        seal_path = _lookup(seal_idx, key)
        if args.masks and mask_path is None:
            missing["mask"] += 1
        if args.labels and label_path is None:
            missing["label"] += 1
        if args.seals and seal_path is None:
            missing["seal"] += 1

        expected = _expected_outputs(
            out_root, key, out_ext,
            has_mask=mask_path is not None,
            has_label=label_path is not None,
            has_seal=seal_path is not None,
            label_mode=args.label_mode,
            seal_mode=args.seal_mode,
        )
        if not args.overwrite and expected and all(os.path.exists(p) for p in expected):
            skipped += 1
            continue

        pending.append((key, img_path, mask_path, label_path, seal_path))

    # 只在真正要处理的样本上分配预设，保证混合比例不被跳过项影响
    pending_keys = [item[0] for item in pending]
    preset_map = assign_presets(pending_keys, preset_names, preset_weights,
                                args.seed)
    tasks: List[Tuple[str, str, Optional[str], Optional[str], Optional[str],
                      Optional[int], str]] = [
        (key, img_path, mask_path, label_path, seal_path,
         _sample_seed(args.seed, key), preset_map[key])
        for key, img_path, mask_path, label_path, seal_path in pending
    ]

    total = len(tasks)
    worker_count = args.workers
    if worker_count <= 0:
        worker_count = max(1, min(os.cpu_count() or 1, 8))
    worker_count = max(1, min(worker_count, max(1, total)))

    preset_desc = (preset_names[0] if len(preset_names) == 1
                   else "mix({})".format(",".join(preset_names)))
    print("待处理 {} 张（跳过已存在 {} 张），{} 进程，预设 {}".format(
        total, skipped, worker_count, preset_desc))

    op_count: Counter = Counter()
    op_sum = defaultdict(float)
    preset_count: Counter = Counter()
    failed: List[Dict[str, str]] = []
    finished = 0
    started = time.time()

    def _consume(result):
        nonlocal finished
        key, preset_name, ops, err = result
        if err:
            failed.append({"file": key, "error": err})
        else:
            finished += 1
            preset_count[preset_name] += 1
            for name, value in ops.items():
                op_count[name] += 1
                if isinstance(value, (int, float, np.floating, np.integer)):
                    op_sum[name] += float(value)
        if (finished + len(failed)) % 200 == 0:
            print("  进度: {}/{}".format(finished + len(failed), total))

    if worker_count == 1 or total == 0:
        _init_worker(preset_cfgs, out_root, args.label_mode, args.label_kind,
                     args.seal_mode, out_ext)
        for task in tasks:
            _consume(_process(task))
    else:
        with ProcessPoolExecutor(
                max_workers=worker_count,
                initializer=_init_worker,
                initargs=(preset_cfgs, out_root, args.label_mode, args.label_kind,
                          args.seal_mode, out_ext)) as pool:
            for result in pool.map(_process, tasks, chunksize=8):
                _consume(result)

    elapsed = time.time() - started
    summary: Dict[str, object] = {
        "preset": args.preset,
        "presets": list(preset_names),
        "preset_weights": dict(zip(preset_names, preset_weights)),
        "preset_counts": dict(preset_count),
        "images": len(keys),
        "total": total,
        "finished": finished,
        "skipped": skipped,
        "failed": failed,
        "missing": dict(missing),
        "workers": worker_count,
        "elapsed_sec": round(elapsed, 3),
        "output_dir": out_root,
    }

    meta = {
        "script": "batch_degenerate.py",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": args.seed,
        "preset": args.preset,
        "presets": list(preset_names),
        "preset_weights": dict(zip(preset_names, preset_weights)),
        "preset_counts": dict(preset_count),
        "configs": {name: asdict(cfg) for name, cfg in preset_cfgs.items()},
        "streams": {
            "images": os.path.abspath(args.images),
            "masks": os.path.abspath(args.masks) if args.masks else None,
            "labels": os.path.abspath(args.labels) if args.labels else None,
            "seals": os.path.abspath(args.seals) if args.seals else None,
        },
        "label_mode": args.label_mode,
        "label_kind": args.label_kind,
        "seal_mode": args.seal_mode,
        "summary": summary,
        "op_counts": dict(op_count),
        "op_means": {k: (v / max(1, op_count[k])) for k, v in op_sum.items()},
    }
    if not args.no_meta:
        with open(os.path.join(out_root, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="对合成印章数据集做受控的真实感退化")
    parser.add_argument("--images", required=True, help="带章合成图文件夹")
    parser.add_argument("--masks", default=None, help="印章掩膜文件夹（可选）")
    parser.add_argument("--labels", default=None,
                        help="干净文档 / 标签图文件夹（可选）")
    parser.add_argument("--seals", default=None, help="纯印章文件夹（可选）")
    parser.add_argument("-o", "--output", required=True, help="输出根目录")
    parser.add_argument("--preset", default="mix",
                        help="单个预设、mix、或逗号分隔列表，如 "
                             "mix / scan / mild,scan,photo；默认 mix")
    parser.add_argument("--preset-weights", default=None,
                        help="混合预设权重，如 mild:3,scan:4,photo:2,copy:1,aged:1；"
                             "未列出的预设权重为 0；默认偏重 mild/scan")
    parser.add_argument("--seed", type=int, default=None,
                        help="随机种子；相同 seed + 文件名结果可复现")
    parser.add_argument("-j", "--workers", type=int, default=0,
                        help="进程数，0=自动（最多 8），1=单进程")
    parser.add_argument("--label-mode",
                        choices=["sync", "degrade", "align", "none"],
                        default="sync",
                        help="labels 处理方式：sync 与 image 使用同一套退化参数/"
                             "随机场同步退化（默认），degrade 为 sync 的旧别名，"
                             "align 只做几何对齐，none 原样复制")
    parser.add_argument("--label-kind", choices=["auto", "image", "map"],
                        default="auto", help="labels 类型，默认自动判断")
    parser.add_argument("--seal-mode", choices=["none", "align", "degrade"],
                        default="align",
                        help="纯印章处理方式：align 只做几何对齐（默认），"
                             "degrade 追加墨量调制，none 原样复制")
    parser.add_argument("--ext", default=".png", help="输出后缀，默认 .png")
    parser.add_argument("--overwrite", action="store_true",
                        help="覆盖已存在的输出（默认跳过）")
    parser.add_argument("--limit", type=int, default=0,
                        help="只处理前 N 张，0 表示全部")
    parser.add_argument("--no-meta", action="store_true",
                        help="不写 meta.json")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        summary = run(args)
    except ValueError as err:
        parser.error(str(err))
        return
    print("完成: {} 张，跳过 {} 张，失败 {} 张，用时 {:.2f}s".format(
        summary["finished"], summary["skipped"], len(summary["failed"]),
        summary["elapsed_sec"]))
    if summary.get("preset_counts"):
        print("预设分布: {}".format(summary["preset_counts"]))
    if summary["missing"]:
        print("缺少配对: {}".format(summary["missing"]))
    if summary["failed"]:
        print("失败列表（最多显示 10 条）:")
        for item in summary["failed"][:10]:  # type: ignore[index]
            print("  {} -> {}".format(item["file"], item["error"]))
    print("输出目录: {}".format(summary["output_dir"]))


if __name__ == "__main__":
    main()
