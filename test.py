# -*- coding: utf-8 -*-
"""单张印章“印泥化”示例。

批量处理请使用：

    python seal_ink.py --seals assets/seal --masks assets/mask \
        --docs assets/labels -o output/seal_ink --repeat 4 --seed 0 -j 8
"""

import os

import numpy as np

from seal_ink import SealInkConfig, process_sample, read_image, write_image

SEAL_PATH = r"assets\seal\122020_2011_n_2_2(218)b_0_2_0.png"
MASK_PATH = r"assets\mask\122020_2011_n_2_2(218)b_0_2_0.png"
DOC_PATH = r"assets\labels\122020_2011_n_2_2(218)b_0_2_0.png"


def main():
    seal = read_image(SEAL_PATH)
    mask = read_image(MASK_PATH)
    doc = read_image(DOC_PATH)
    rng = np.random.default_rng(0)
    res = process_sample(seal, mask, doc, rng, config=SealInkConfig())

    out_dir = os.path.join("output", "seal_ink_demo")
    os.makedirs(out_dir, exist_ok=True)
    write_image(os.path.join(out_dir, "image.png"), res["image"])
    write_image(os.path.join(out_dir, "label.png"), res["label"])
    write_image(os.path.join(out_dir, "seal_deg.png"), res["seal"])
    write_image(os.path.join(out_dir, "alpha.png"),
                (res["alpha"] * 255).astype(np.uint8))
    write_image(os.path.join(out_dir, "mask.png"), res["mask"])
    print("已生成示例: {}".format(os.path.abspath(out_dir)))


if __name__ == "__main__":
    main()
