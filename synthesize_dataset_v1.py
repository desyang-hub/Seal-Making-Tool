# -*- coding: utf-8 -*-
"""印章文档合成数据集生成（百分比 / Alpha 融合 + 数据增强）v1。

与 ``synthesize_dataset.py``（线性加深版）的区别：
线性加深会让文档黑色字符保持黑色，不会被印章覆盖；本版本改为**百分比融合**，
即 I = (1-α)·Id + α·Is，α 由印章墨量决定（越接近白色的地方越透明），
因此印章压在文字上时文字会被印泥“盖住”，更接近真实盖印场景。

流程：
1. 印章端：加载印章/印章标签图像 -> 旋转、平移、翻转、尺度、颜色变换、颜色渐变；
2. 文档端：随机选一张无印章文档，按印章尺寸随机位置裁剪出同大小区域；
3. 融合：按逐像素不透明度 α 做百分比混合，α = 归一化墨量 × 全局不透明度（随机采样）；
4. 标签：增强后的印章二值掩膜作为 GT，另存融合前的干净文档裁剪块，构成 (带章图, 干净图, 掩膜) 三元组。
   三者统一保存为无损 PNG，避免 JPEG 压缩在印章边缘引入伪影，影响像素级训练与评测。

用法::

    from synthesize_dataset_v1 import build_dataset

    build_dataset("assets", "seals", "dataset", repeat=5, seed=0)          # 自动多进程
    build_dataset("assets", "seals", "dataset", repeat=5, workers=8)       # 指定 8 进程

    # dataset/images/000000.png  带章合成图（无损）
    # dataset/masks/000000.png   GT 印章掩膜
    # dataset/clean/000000.png   干净文档裁剪块

命令行::

    python synthesize_dataset_v1.py assets seals -o dataset --repeat 5 --seed 0 -j 8

Windows 下在其他脚本中调用 build_dataset 时，请放在 ``if __name__ == "__main__":`` 内。
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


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


def load_seal(path: str) -> Tuple[Optional[np.ndarray], np.ndarray, bool]:
    """加载印章图像，返回 (彩色印章图, 掩膜, 是否需要随机着色)。

    标签约定：纯白背景即非印章区域，只有 RGB(A) 各通道同时为 255 才是背景，
    其余像素（含淡粉色印泥、半透明与抗锯齿边缘）都算印章。

    - 四通道（RGBA 标签）：RGB 作为印章颜色；
    - 三通道：同样以纯白 (255,255,255) 为背景，保留原色；
    - 单通道：视为二值标签，掩膜取 >127，随机着色。
    """
    img = _imread(path, cv2.IMREAD_UNCHANGED)
    if img.ndim == 2:
        mask = np.where(img > 127, 255, 0).astype(np.uint8)
        return None, mask, True

    bgr = img[:, :, :3].copy()

    # 只要有一个通道不是 255，就属于印章区域
    background = np.all(img == 255, axis=2)
    mask = np.where(background, 0, 255).astype(np.uint8)

    colorize = False
    if np.any(mask):
        # 标签只有形状（RGB 近乎全白）时无法直接使用颜色，改为随机印泥着色
        median_bgr = np.median(bgr[mask > 0], axis=0)
        colorize = bool(median_bgr.min() > 240)
    return bgr, mask, colorize


def _random_ink_color(rng: np.random.Generator) -> np.ndarray:
    """随机印泥颜色（BGR）：色相落在红色两侧，饱和度/亮度随机，模拟不同印泥与力度。"""
    hue = int(rng.integers(0, 11)) if rng.random() < 0.8 else int(rng.integers(170, 181))
    sat = int(rng.integers(140, 256))
    val = int(rng.integers(110, 256))
    hsv = np.uint8([[[hue, sat, val]]])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]


def _gradient_map(height: int, width: int, rng: np.random.Generator) -> np.ndarray:
    """随机方向的线性渐变系数图（0.55~1.0），模拟印泥深浅不均。"""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    theta = rng.uniform(0.0, 2.0 * np.pi)
    proj = xx * np.cos(theta) + yy * np.sin(theta)
    span = float(proj.max() - proj.min())
    proj = (proj - proj.min()) / (span if span > 1e-6 else 1.0)
    low = float(rng.uniform(0.55, 0.85))
    return low + (1.0 - low) * proj


def colorize_mask(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """把二值印章掩膜着色成带渐变的印泥图。"""
    color = _random_ink_color(rng).astype(np.float32)
    grad = _gradient_map(mask.shape[0], mask.shape[1], rng)
    seal = color[None, None, :] * grad[:, :, None]
    return np.clip(seal, 0, 255).astype(np.uint8)


def jitter_color(seal: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """对彩色印章做颜色变换：色相微移、饱和度/亮度抖动。"""
    hsv = cv2.cvtColor(seal, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] = (hsv[:, :, 0] + float(rng.uniform(-6, 6))) % 180.0
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * float(rng.uniform(0.85, 1.15)), 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * float(rng.uniform(0.80, 1.15)), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def _scale_pair(seal: np.ndarray, mask: np.ndarray, scale: float) -> Tuple[np.ndarray, np.ndarray]:
    if abs(scale - 1.0) < 1e-3:
        return seal, mask
    h, w = mask.shape
    size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    seal = cv2.resize(seal, size, interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    return seal, mask


def _rotate_pair(seal: np.ndarray, mask: np.ndarray, angle: float) -> Tuple[np.ndarray, np.ndarray]:
    """绕中心旋转，并扩展画布保证印章不被裁掉。"""
    h, w = mask.shape
    center = (w / 2.0 - 0.5, h / 2.0 - 0.5)
    mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos, sin = abs(mat[0, 0]), abs(mat[0, 1])
    new_w = int(np.ceil(h * sin + w * cos))
    new_h = int(np.ceil(h * cos + w * sin))
    mat[0, 2] += new_w / 2.0 - center[0]
    mat[1, 2] += new_h / 2.0 - center[1]
    seal = cv2.warpAffine(seal, mat, (new_w, new_h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    mask = cv2.warpAffine(mask, mat, (new_w, new_h), flags=cv2.INTER_NEAREST, borderValue=0)
    return seal, mask


def _translate_pair(seal: np.ndarray, mask: np.ndarray, tx: int, ty: int) -> Tuple[np.ndarray, np.ndarray]:
    mat = np.float32([[1, 0, tx], [0, 1, ty]])
    size = (mask.shape[1], mask.shape[0])
    seal = cv2.warpAffine(seal, mat, size, flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    mask = cv2.warpAffine(mask, mat, size, flags=cv2.INTER_NEAREST, borderValue=0)
    return seal, mask


def augment_seal(
    seal: Optional[np.ndarray],
    mask: np.ndarray,
    doc_size: Tuple[int, int],
    rng: np.random.Generator,
    flip_p: float = 0.2,
    colorize: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """印章端数据增强：旋转 -> 平移 -> 翻转 -> 尺度 -> 颜色变换 -> 颜色渐变。

    Args:
        seal: 印章彩色图（BGR）；为 None 时按掩膜随机着色。
        mask: 印章掩膜（255=印章）。
        doc_size: 目标文档的 (高, 宽)，用于限制增强后印章的尺寸。
        rng: 随机数生成器。
        flip_p: 水平/垂直翻转概率。
        colorize: 是否在增强后重新随机着色（二值标签印章适用）。
    """
    if seal is None:
        seal = colorize_mask(mask, rng)

    doc_h, doc_w = doc_size

    # 1) 旋转（-180°~180°）
    seal, mask = _rotate_pair(seal, mask, float(rng.uniform(-180.0, 180.0)))

    # 2) 平移（±8% 尺寸），移出画布的部分被视为盖印残缺
    h, w = mask.shape
    tx = int(rng.integers(-int(0.08 * w), int(0.08 * w) + 1))
    ty = int(rng.integers(-int(0.08 * h), int(0.08 * h) + 1))
    seal, mask = _translate_pair(seal, mask, tx, ty)

    # 3) 翻转
    if rng.random() < flip_p:
        seal, mask = cv2.flip(seal, 1), cv2.flip(mask, 1)
    if rng.random() < flip_p:
        seal, mask = cv2.flip(seal, 0), cv2.flip(mask, 0)

    # 4) 尺度（0.5~1.4 倍），并保证不超过文档尺寸
    seal, mask = _scale_pair(seal, mask, float(rng.uniform(0.5, 1.4)))
    h, w = mask.shape
    fit = min(1.0, doc_h / float(h), doc_w / float(w))
    if fit < 1.0:
        seal, mask = _scale_pair(seal, mask, fit)
        h, w = mask.shape

    # 5) 颜色变换 + 6) 颜色渐变
    if colorize:
        seal = colorize_mask(mask, rng)
    else:
        seal = jitter_color(seal, rng)
        grad = _gradient_map(h, w, rng)
        seal = np.clip(seal.astype(np.float32) * grad[:, :, None], 0, 255).astype(np.uint8)

    mask = np.where(mask > 127, 255, 0).astype(np.uint8)
    return seal, mask


def ink_alpha(seal: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """由印章图估计逐像素不透明度 α（0~1）：越接近白色越透明，墨量最深处为 1。

    用“与白色的偏离程度”作为墨量：``density = 255 - min(B, G, R)``，
    再按掩膜内最大值归一化，这样淡粉色印泥也能得到完整的不透明度分布，
    而不是因为整体偏亮就几乎透明。
    """
    alpha = np.zeros(mask.shape, dtype=np.float32)
    region = mask > 0
    if not np.any(region):
        return alpha

    density = 255.0 - seal.min(axis=2).astype(np.float32)
    peak = float(density[region].max())
    if peak <= 1e-3:
        # 印章区近乎纯白（只给了形状），退化为实心盖印
        alpha[region] = 1.0
        return alpha

    alpha[region] = density[region] / peak
    return alpha


def alpha_blend(doc: np.ndarray, seal: np.ndarray, mask: np.ndarray, opacity: float = 1.0) -> np.ndarray:
    """百分比（Alpha）融合：I = (1-α)·Id + α·Is，只在掩膜内生效。

    Args:
        doc: 文档背景裁剪块。
        seal: 印章图像（BGR）。
        mask: 印章掩膜（255=印章）。
        opacity: 全局不透明度系数（0~1），与逐像素墨量相乘得到最终 α。

    与线性加深不同，黑色字符不再保持纯黑：α 较高处会被印泥颜色替换，
    从而模拟真实印章覆盖背景文字的效果；纸面则按 α 与印泥色混合。
    """
    if opacity <= 0:
        return doc.copy()

    alpha = ink_alpha(seal, mask) * float(np.clip(opacity, 0.0, 1.0))
    a = alpha[:, :, None]
    out = doc.astype(np.float32) * (1.0 - a) + seal.astype(np.float32) * a
    return np.clip(out, 0, 255).astype(np.uint8)


def synthesize_sample(
    doc: np.ndarray,
    seal: Optional[np.ndarray],
    mask: np.ndarray,
    rng: np.random.Generator,
    colorize: bool = False,
    flip_p: float = 0.2,
    opacity_range: Tuple[float, float] = (0.7, 1.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """合成单张样本：增强印章 -> 随机裁文档 -> 百分比融合。

    Args:
        opacity_range: 全局不透明度的采样区间，越小印章越透明、文字透出越多。

    Returns:
        (合成图, GT掩膜, 干净文档裁剪块, 裁剪区域[y1,y2,x1,x2])
    """
    seal, mask = augment_seal(seal, mask, doc.shape[:2], rng, flip_p=flip_p, colorize=colorize)
    h, w = mask.shape

    y1 = int(rng.integers(0, doc.shape[0] - h + 1))
    x1 = int(rng.integers(0, doc.shape[1] - w + 1))
    crop = doc[y1:y1 + h, x1:x1 + w].copy()

    opacity = float(rng.uniform(opacity_range[0], opacity_range[1]))
    image = alpha_blend(crop, seal, mask, opacity)

    region = np.array([y1, y1 + h, x1, x1 + w], dtype=np.int32)
    return image, mask, crop, region


# ------------------------------------------------------------------
# 多进程：worker 内的进程级缓存（每个进程只初始化一次）
# ------------------------------------------------------------------
_CONFIG: Dict[str, object] = {}
_DOC_CACHE: Dict[str, "np.ndarray"] = {}
_SEAL_CACHE: Dict[str, Tuple[Optional["np.ndarray"], "np.ndarray", bool]] = {}


def _init_worker(config: Dict[str, object]) -> None:
    """进程初始化：写入配置、清空缓存，并限制 OpenCV 内部线程避免与多进程争抢。"""
    global _CONFIG
    _CONFIG = config
    _DOC_CACHE.clear()
    _SEAL_CACHE.clear()
    cv2.setNumThreads(1)


def _cached_doc(path: str) -> "np.ndarray":
    """按需读取文档图像并缓存（每个进程内复用，减少重复解码）。"""
    doc = _DOC_CACHE.get(path)
    if doc is None:
        if len(_DOC_CACHE) >= int(_CONFIG.get("cache_size", 32)):
            _DOC_CACHE.clear()  # 简单容量控制，避免大文件夹占满内存
        doc = _imread(path, cv2.IMREAD_COLOR)
        _DOC_CACHE[path] = doc
    return doc


def _cached_seal(path: str):
    item = _SEAL_CACHE.get(path)
    if item is None:
        if len(_SEAL_CACHE) >= 64:
            _SEAL_CACHE.clear()
        item = load_seal(path)
        _SEAL_CACHE[path] = item
    return item


def _process_sample(task: Tuple[str, str, str, int]) -> Tuple[str, str, str, Optional[str]]:
    """生成并保存单个样本（进程池任务，入参/返回值均可 pickle）。"""
    seal_path, doc_path, name, sample_seed = task
    try:
        seal_img, seal_mask, colorize = _cached_seal(seal_path)
        doc = _cached_doc(doc_path)
        rng = np.random.default_rng(sample_seed)
        image, gt, clean, _ = synthesize_sample(
            doc, seal_img, seal_mask, rng,
            colorize=colorize,
            flip_p=float(_CONFIG["flip_p"]),
            opacity_range=tuple(_CONFIG["opacity_range"]),
        )

        _imwrite(os.path.join(str(_CONFIG["images"]), name + ".png"), image)
        _imwrite(os.path.join(str(_CONFIG["masks"]), name + ".png"), gt)
        if _CONFIG["save_clean"]:
            _imwrite(os.path.join(str(_CONFIG["clean"]), name + ".png"), clean)
        return name, seal_path, doc_path, None
    except Exception as err:  # 单样本失败只记录，不中断整体
        return name, seal_path, doc_path, "{}: {}".format(type(err).__name__, err)


def build_dataset(
    docs_dir: str,
    seals_dir: str,
    output_dir: str,
    repeat: int = 1,
    seed: Optional[int] = None,
    save_clean: bool = True,
    flip_p: float = 0.2,
    opacity_range: Tuple[float, float] = (0.7, 1.0),
    workers: Optional[int] = None,
) -> Dict[str, object]:
    """批量生成印章合成数据集（多进程并行，百分比融合）。

    Args:
        docs_dir: 无印章文档图像文件夹（递归读取）。
        seals_dir: 印章/印章标签图像文件夹（递归读取）。
        output_dir: 输出根目录，生成 images/ masks/ clean/ 三个子目录。
        repeat: 每个印章文件生成多少张样本。
        seed: 随机种子，便于复现（每个任务有独立子种子，与进程数无关）。
        save_clean: 是否保存融合前的干净文档裁剪块。
        flip_p: 水平/垂直翻转概率。
        opacity_range: 印章全局不透明度采样区间，默认 (0.7, 1.0)。
        workers: 进程数；None 自动（CPU 核数，最多 8），1 表示单进程（调试用）。

    Returns:
        汇总 dict：total / failed / output_dir / workers 等。

    Note:
        Windows 下若在其他脚本中调用本函数，务必放在 ``if __name__ == "__main__":``
        保护内，否则多进程启动子进程时会重复执行主模块。
    """
    if not os.path.isdir(docs_dir):
        raise NotADirectoryError("文档文件夹不存在: {}".format(docs_dir))
    if not os.path.isdir(seals_dir):
        raise NotADirectoryError("印章文件夹不存在: {}".format(seals_dir))

    docs = _list_images(docs_dir)
    seals = _list_images(seals_dir)
    if not docs:
        raise ValueError("文档文件夹中没有图像: {}".format(docs_dir))
    if not seals:
        raise ValueError("印章文件夹中没有图像: {}".format(seals_dir))

    out_images = os.path.join(output_dir, "images")
    out_masks = os.path.join(output_dir, "masks")
    out_clean = os.path.join(output_dir, "clean")
    os.makedirs(out_images, exist_ok=True)
    os.makedirs(out_masks, exist_ok=True)
    if save_clean:
        os.makedirs(out_clean, exist_ok=True)

    repeat = max(1, int(repeat))
    failed: List[Dict[str, str]] = []

    # 父进程先校验印章，过滤空掩膜/损坏文件，避免每个子任务重复报错
    valid_seals: List[str] = []
    for seal_path in seals:
        try:
            _color, seal_mask, _colorize = load_seal(seal_path)
            if np.any(seal_mask):
                valid_seals.append(seal_path)
            else:
                failed.append({"file": seal_path, "error": "印章掩膜为空"})
        except Exception as err:
            failed.append({"file": seal_path, "error": "{}: {}".format(type(err).__name__, err)})

    if not valid_seals:
        raise ValueError("没有可用的印章图像: {}".format(seals_dir))

    total = len(valid_seals) * repeat
    # 每样本计算量小、受磁盘写入限制，进程数过多反而变慢，默认上限 8
    default_workers = max(1, min(os.cpu_count() or 1, 8))
    worker_count = default_workers if workers is None else int(workers)
    worker_count = max(1, min(worker_count, total))

    low, high = float(opacity_range[0]), float(opacity_range[1])
    if not 0.0 <= low <= high <= 1.0:
        raise ValueError("opacity_range 需满足 0 <= min <= max <= 1，当前为 {}".format(opacity_range))

    config: Dict[str, object] = {
        "images": out_images,
        "masks": out_masks,
        "clean": out_clean,
        "save_clean": save_clean,
        "flip_p": float(flip_p),
        "opacity_range": (low, high),
        "cache_size": 32,
    }

    def _tasks():
        gen_rng = np.random.default_rng(seed)
        for index in range(total):
            seal_path = valid_seals[index // repeat]
            doc_path = docs[int(gen_rng.integers(0, len(docs)))]
            yield seal_path, doc_path, "{:06d}".format(index), int(gen_rng.integers(0, 2 ** 31 - 1))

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

    return {
        "docs": len(docs),
        "seals": len(seals),
        "repeat": repeat,
        "total": finished,
        "workers": worker_count,
        "output_dir": os.path.abspath(output_dir),
        "failed": failed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="百分比融合的印章合成数据集生成")
    parser.add_argument("docs", help="无印章文档图像文件夹")
    parser.add_argument("seals", help="印章/印章标签图像文件夹")
    parser.add_argument("-o", "--output", default="dataset", help="输出文件夹")
    parser.add_argument("--repeat", type=int, default=1, help="每个印章文件生成的样本数")
    parser.add_argument("--seed", type=int, default=None, help="随机种子")
    parser.add_argument("--flip-p", type=float, default=0, help="翻转概率")
    parser.add_argument("--opacity-min", type=float, default=0.5, help="印章最小不透明度")
    parser.add_argument("--opacity-max", type=float, default=1.0, help="印章最大不透明度")
    parser.add_argument("--no-clean", action="store_true", help="不保存干净文档裁剪块")
    parser.add_argument("-j", "--workers", type=int, default=1,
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
        workers=None if args.workers <= 0 else args.workers,
    )
    print("文档 {} 张，印章 {} 张，每张印章生成 {} 个样本".format(
        summary["docs"], summary["seals"], summary["repeat"]))
    print("共生成 {} 个样本（{} 进程）-> {}".format(
        summary["total"], summary["workers"], summary["output_dir"]))
    if summary["failed"]:
        print("失败 {} 项:".format(len(summary["failed"])))
        for item in summary["failed"]:
            print("  {} -> {}".format(item["file"], item["error"]))


if __name__ == "__main__":
    main()
