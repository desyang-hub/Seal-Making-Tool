#!python
# coding=utf-8
"""一站式：合成印章数据集 + 受控真实感退化。

分两阶段执行，便于中间结果复用与排查：

1. ``synthesize_dataset_v2.build_dataset`` 生成
   ``<output>_synth/{images,masks,clean}``；
2. ``batch_degenerate.run`` 把合成结果退化为
   ``<output>/{images,masks,labels}``。

默认 ``labels`` 与 ``images`` 使用同一套退化参数和同一组随机场同步退化，
两者差异只来自印章本身（``--label-mode sync``）。

用法::

    # 默认按权重混合多种退化预设
    python build_realistic_dataset.py docs seals -o dataset_real \
        --repeat 10 --seed 0 -j 8

    # 自定义混合权重
    python build_realistic_dataset.py docs seals -o dataset_real \
        --repeat 10 --seed 0 -j 8 \
        --preset-weights mild:3,scan:4,photo:2,copy:1,aged:1

    # 保留中间合成结果（默认保留），完成后删除
    python build_realistic_dataset.py docs seals -o dataset_real --cleanup

Windows 下多进程必须放在 ``if __name__ == "__main__":`` 内，命令行入口已处理。
"""

from __future__ import annotations

import argparse
import os
import shutil
from types import SimpleNamespace

from batch_degenerate import run as run_degrade
from synthesize_dataset_v2 import build_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="合成印章数据集并做受控真实感退化")
    parser.add_argument("docs", help="无印章文档图像文件夹")
    parser.add_argument("seals", help="印章 / 印章标签图像文件夹")
    parser.add_argument("-o", "--output", required=True,
                        help="最终退化数据集目录")
    parser.add_argument("--repeat", type=int, default=1,
                        help="每张印章生成的样本数")
    parser.add_argument("--seed", type=int, default=None, help="随机种子")
    parser.add_argument("--max-angle", type=float, default=20.0,
                        help="合成阶段印章最大旋转角度")
    parser.add_argument("--opacity-min", type=float, default=0.3,
                        help="合成阶段印章最小不透明度")
    parser.add_argument("--opacity-max", type=float, default=0.9,
                        help="合成阶段印章最大不透明度")
    parser.add_argument("--blend", choices=["alpha", "multiply", "darken"],
                        default="alpha", help="合成阶段融合模式")
    parser.add_argument("--no-doc-aug", action="store_true",
                        help="关闭合成阶段的文档域增强")
    parser.add_argument("--preset", default="mix",
                        help="退化预设：mix / 单个预设 / 逗号列表；默认 mix")
    parser.add_argument("--preset-weights", default=None,
                        help="混合预设权重，如 mild:3,scan:4,photo:2,copy:1,aged:1；"
                             "未列出的预设权重为 0")
    parser.add_argument("--label-mode",
                        choices=["sync", "degrade", "align", "none"],
                        default="sync",
                        help="labels 处理方式：sync 与 image 同步退化（默认），"
                             "align 只几何对齐，none 原样复制")
    parser.add_argument("--seal-mode", choices=["none", "align", "degrade"],
                        default="none", help="纯印章流处理方式（本脚本默认不输出）")
    parser.add_argument("-j", "--workers", type=int, default=0,
                        help="进程数，0=自动（最多 8），1=单进程")
    parser.add_argument("--doc-max-side", type=int, default=0,
                        help="合成阶段文档长边上限，0=不降采样")
    parser.add_argument("--synth-dir", default=None,
                        help="中间合成结果目录，默认 <output>_synth")
    parser.add_argument("--cleanup", action="store_true",
                        help="退化完成后删除中间合成目录")
    parser.add_argument("--overwrite", action="store_true",
                        help="覆盖已存在的退化输出")
    parser.add_argument("--limit", type=int, default=0,
                        help="只处理前 N 张（调试用）")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    output = os.path.abspath(args.output)
    synth_dir = os.path.abspath(args.synth_dir or (output + "_synth"))
    if os.path.abspath(synth_dir) == output:
        raise ValueError("--synth-dir 不能与 --output 相同")

    print("=" * 60)
    print("阶段 1/2：合成数据集")
    print("=" * 60)
    synth_summary = build_dataset(
        args.docs,
        args.seals,
        synth_dir,
        repeat=args.repeat,
        seed=args.seed,
        save_clean=True,
        opacity_range=(args.opacity_min, args.opacity_max),
        max_angle=args.max_angle,
        blend_mode=args.blend,
        doc_aug=not args.no_doc_aug,
        save_boxes=False,
        doc_max_side=args.doc_max_side,
        workers=None if args.workers <= 0 else args.workers,
    )
    print("合成完成: {} 张 -> {}".format(synth_summary["total"], synth_dir))
    if synth_summary.get("failed"):
        print("合成失败 {} 项（详见 {}/meta.json）".format(
            len(synth_summary["failed"]), synth_dir))

    print("=" * 60)
    print("阶段 2/2：真实感退化")
    print("=" * 60)
    degrade_args = SimpleNamespace(
        images=os.path.join(synth_dir, "images"),
        masks=os.path.join(synth_dir, "masks"),
        labels=os.path.join(synth_dir, "clean"),
        seals=None,
        output=output,
        preset=args.preset,
        preset_weights=args.preset_weights,
        seed=args.seed,
        workers=args.workers,
        label_mode=args.label_mode,
        label_kind="image",  # v2 的 clean/ 是无印章文档 GT，按图像插值
        seal_mode=args.seal_mode,
        ext=".png",
        overwrite=args.overwrite,
        limit=args.limit,
        no_meta=False,
    )
    degrade_summary = run_degrade(degrade_args)

    print("最终数据集: {}".format(output))
    if args.cleanup:
        if os.path.isdir(synth_dir):
            shutil.rmtree(synth_dir)
            print("已删除中间合成目录: {}".format(synth_dir))


if __name__ == "__main__":
    main()
