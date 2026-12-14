# -*- coding: utf-8 -*-
"""单张印章“印泥化”示例（只输出退化后的印章与对应 mask）。

批量处理请使用：

    python seal_ink.py --seals assets/seal --masks assets/mask \
        -o output/seal_ink --repeat 4 --seed 0 -j 8
"""

import os

import numpy as np

from seal_ink import SealInkConfig, process_sample, read_image, write_image

SEAL_PATH = r"assets\seal\122020_2011_n_2_2(218)b_0_2_0.png"
MASK_PATH = r"assets\mask\122020_2011_n_2_2(218)b_0_2_0.png"
# 可选：仅用于估计噪声/光照，不做合成
DOC_PATH = r"assets\labels\122020_2011_n_2_2(218)b_0_2_0.png"


def main():
    seal = read_image(SEAL_PATH)
    mask = read_image(MASK_PATH)
    doc = read_image(DOC_PATH)
    rng = np.random.default_rng(0)
    res = process_sample(seal, mask, rng, doc=doc, config=SealInkConfig())

    out_dir = os.path.join("output", "seal_ink_demo")
    os.makedirs(out_dir, exist_ok=True)
    write_image(os.path.join(out_dir, "seal.png"), res["seal"])
    mask_u8 = np.clip(res["mask"] * 255.0 + 0.5, 0, 255).astype(np.uint8)
    write_image(os.path.join(out_dir, "mask.png"), mask_u8)
    print("已生成示例: {}".format(os.path.abspath(out_dir)))


if __name__ == "__main__":
    main()
