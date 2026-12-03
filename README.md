# 印章去除（Seal Removal）

基于 OpenCV 的红色印章检测、去除与合成数据生成工具，包含三个可独立使用的模块：

| 模块 | 作用 |
| --- | --- |
| [`color_detector.py`](color_detector.py) | 按 HSV 区间做多颜色分割，输出二值掩膜、连通域统计与可视化图 |
| [`seal_removal.py`](seal_removal.py) | 检测红色印章并用文档背景色（或周围像素）填补，支持文件夹批处理 |
| [`synthesize_dataset.py`](synthesize_dataset.py) | 按“线性加深 + 数据增强”方案合成 `(带章图, 干净图, 掩膜)` 数据集，支持多进程 |

## 目录结构

```
.
├── color_detector.py       # HSV 颜色检测 / 分割
├── seal_removal.py         # 印章去除（单图 + 批量）
├── synthesize_dataset.py   # 印章合成数据集生成
└── README.md
```

## 环境依赖

- Python >= 3.8（开发环境 Python 3.9.12）
- opencv-python >= 4.5（开发环境 4.7.0）
- numpy（开发环境 1.26.4）

```bash
pip install opencv-python numpy
```

## 快速开始

### 1. 颜色检测

```python
import cv2
from color_detector import detect_colors, extract_color, COLOR_HSV_RANGES

result = detect_colors("doc.jpg", COLOR_HSV_RANGES, min_area=50)

result.masks["红"]        # 该颜色的二值掩膜（已去噪 + 面积过滤）
result.stats["红"]        # {'area': 9911, 'ratio': 0.0351, 'region_count': 1}
result.regions_of("红")   # [ColorRegion(color='红', x=380, y=20, w=81, h=91, area=7367)]
result.vis                # 带轮廓与标签的可视化图
cv2.imwrite("mask.png", result.masks["红"])
```

```bash
python color_detector.py doc.jpg -o output --min-area 50 --kernel 3
```

颜色区间支持三种写法：

```python
"红": [((0, 43, 46), (10, 255, 255)), ((156, 43, 46), (180, 255, 255))]  # 多段，自动取并集
"黄": ((26, 43, 46), (34, 255, 255))        # 单段区间
"绿": (35, 43, 46, 77, 255, 255)            # 扁平 6 元组
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `color_ranges` | `COLOR_HSV_RANGES` | `{颜色名: 区间}`，H 取 0~180，S/V 取 0~255 |
| `min_area` | 50 | 连通域最小面积，小于该值的噪点被丢弃 |
| `kernel_size` | 3 | 形态学核大小，`<=1` 关闭去噪 |

### 2. 印章去除

```python
from seal_removal import remove_seal, remove_seal_folder

# 单张
res = remove_seal("doc.jpg", mode="color")
res.image        # 去除后的图像
res.mask         # 印章掩膜
res.background   # 统计得到的背景色 (BGR)
res.seal_pixels  # 印章像素数，0 表示未检测到

# 整个文件夹（递归、保持相对目录结构）
summary = remove_seal_folder("input", "output", mode="color", save_mask=True)
print(summary["removed"], summary["failed"])
```

```bash
python seal_removal.py input -o output --mode color --dilate 2 --save-mask
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `mode` | `"color"` | `color` 用统计背景色填充；`inpaint` 用周围非红像素做 Telea 修复 |
| `dilate` | 2 | 掩膜外扩像素，覆盖印章抗锯齿红边 |
| `protect_dark` | 0 | 保留 V 低于该值的深色笔画（保住压住的正文），0 表示不启用 |
| `inpaint_radius` | 3 | `inpaint` 模式修复半径 |
| `feather` | 1.0 | `color` 模式边缘羽化强度，0 为硬边 |
| `bg_color` | `None` | 直接指定背景色，默认自动统计 |

背景色估计：排除印章像素后，用 Otsu 把纸面与文字分开，取纸面像素的中位数颜色。

### 3. 合成数据集

```python
from synthesize_dataset import build_dataset

summary = build_dataset(
    docs_dir="docs",         # 无印章文档文件夹
    seals_dir="seals",       # 印章 / 印章标签文件夹
    output_dir="dataset",
    repeat=10,               # 每张印章生成多少样本
    seed=0,                  # 固定种子，结果与进程数无关
    workers=0,               # 0/None 自动（CPU 核数，最多 8）
)
```

```bash
python synthesize_dataset.py docs seals -o dataset --repeat 10 --seed 0 -j 0
```

输出结构（全部为无损 PNG）：

```
dataset/
├── images/000000.png   # 合成后的带章文档
├── masks/000000.png    # GT 印章掩膜（0/255）
└── clean/000000.png    # 融合前的干净文档裁剪块
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `repeat` | 1 | 每张印章生成的样本数 |
| `seed` | `None` | 随机种子；每个任务使用独立子种子，因此与进程数无关 |
| `save_clean` | `True` | 是否保存干净文档裁剪块 |
| `flip_p` | 0.2 | 水平/垂直翻转各自的发生概率 |
| `workers` | `None` | 进程数，`None` 自动（最多 8），1 为单进程 |

合成流程：

1. **印章增强**：旋转（±180°，扩展画布）→ 平移（±8%）→ 翻转 → 尺度（0.5~1.4，自适应不超过文档尺寸）→ 颜色变换 → 颜色渐变。
2. **文档裁剪**：随机选一张文档，按增强后印章的尺寸在随机位置裁出同大小区域。
3. **线性加深**：`I = clip(Is + Id - 255, 0, 255)`，**仅在印章掩膜内生效**。文档黑字与印章混合后仍为 0，不会被掩盖；纯白纸面与印章混合后正好等于印章色。
4. **标签**：增强后的印章掩膜二值化作为 GT。

印章标签的读取约定（`load_seal`）：

- 彩色标签（RGB / RGBA）：**各通道同时为 255 的像素才是背景**，其余像素（含淡粉色印泥、半透明与抗锯齿边缘）都算印章区域；
- 若印章区域颜色近乎纯白（标签只提供形状），自动随机着色为红/朱红/暗红印泥并叠加渐变；
- 单通道标签：按 `>127` 二值化后随机着色。

## 注意事项

- **Windows 多进程**：在其他脚本中调用 `build_dataset` 时，必须放在 `if __name__ == "__main__":` 内，否则子进程会重复执行主模块。命令行入口已自带保护。
- **印章压字**：默认策略会把红色区域整块填成背景色，被覆盖的文字会一并被抹掉；需要保字时用 `protect_dark=90` 左右，或改用 `mode="inpaint"`。
- **合成样本为单枚印章**：一个标签文件对应一张样本；需要论文中的多章叠加时，可在同一裁剪窗口内对多枚印章依次调用 `linear_burn` 并对掩膜取并集。
- **无损输出**：合成数据一律保存为 PNG，避免 JPEG 压缩在印章边缘产生伪影、影响像素级训练与评测。
- **性能**：单样本计算量小且受磁盘写入限制，进程数超过 8 通常不再加速；同一 `seed` 下不同 `workers` 生成的样本逐字节一致。
