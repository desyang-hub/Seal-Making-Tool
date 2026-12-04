# 印章去除（Seal Removal）

基于 OpenCV 的红色印章检测、去除、合成数据生成与数据集划分工具，各模块可独立使用：

| 模块 | 作用 |
| --- | --- |
| [`color_detector.py`](color_detector.py) | 按 HSV 区间做多颜色分割，输出二值掩膜、连通域统计与可视化图 |
| [`seal_removal.py`](seal_removal.py) | 检测红色印章并用文档背景色（或周围像素）填补，支持文件夹批处理 |
| [`synthesize_dataset.py`](synthesize_dataset.py) | 线性加深（Linear Burn）版数据集合成，保留背景黑字 |
| [`synthesize_dataset_v1.py`](synthesize_dataset_v1.py) | 百分比（Alpha）融合版数据集合成，印章会覆盖背景文字 |
| [`split_dataset.py`](split_dataset.py) | 按比例把数据集划分为 train / val / test |

## 目录结构

```
.
├── color_detector.py        # HSV 颜色检测 / 分割
├── seal_removal.py          # 印章去除（单图 + 批量）
├── synthesize_dataset.py     # 合成数据集：线性加深版
├── synthesize_dataset_v1.py  # 合成数据集：百分比融合版
├── split_dataset.py          # 数据集划分 train/val/test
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

提供两种融合方式，流程完全一致，只有“印章与文档如何叠加”不同：

| 版本 | 融合公式 | 背景黑字表现 |
| --- | --- | --- |
| `synthesize_dataset.py` | `I = clip(Is + Id - 255, 0, 255)`（线性加深） | 黑字与印章混合后仍为 0，**不被印章覆盖** |
| `synthesize_dataset_v1.py` | `I = (1-α)·Id + α·Is`（百分比 / Alpha 融合） | α 越高文字越被印泥盖住，**模拟真实盖印** |

两种版本都只在印章掩膜内生效，输出结构相同：

```
dataset/
├── images/000000.png   # 合成后的带章文档
├── masks/000000.png    # GT 印章掩膜（0/255）
└── clean/000000.png    # 融合前的干净文档裁剪块
```

#### 3.1 线性加深版

```python
from synthesize_dataset import build_dataset

summary = build_dataset("docs", "seals", "dataset", repeat=10, seed=0, workers=8)
```

```bash
python synthesize_dataset.py docs seals -o dataset --repeat 10 --seed 0 -j 0
```

#### 3.2 百分比融合版

```python
from synthesize_dataset_v1 import build_dataset

summary = build_dataset("docs", "seals", "dataset", repeat=10, seed=0,
                        opacity_range=(0.7, 1.0))   # 默认：半透明到不透明
```

```bash
python synthesize_dataset_v1.py docs seals -o dataset --repeat 10 --seed 0 -j 0 \
    --opacity-min 0.7 --opacity-max 0.9
```

`α` 的构造：先算逐像素墨量 `density = 255 - min(B, G, R)`，在掩膜内按最大值归一化为 0~1，再乘以随机采样的全局不透明度 `opacity`。这样淡粉色印泥也能得到完整的透明度分布，不会因为整体偏亮而几乎不可见。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `repeat` | 1 | 每张印章生成的样本数 |
| `seed` | `None` | 随机种子；每个任务使用独立子种子，因此与进程数无关 |
| `save_clean` | `True` | 是否保存干净文档裁剪块 |
| `flip_p` | 0.2 | 水平/垂直翻转各自的发生概率 |
| `opacity_range` | `(0.7, 1.0)` | 仅 v1：印章全局不透明度采样区间，越小文字透出越多 |
| `workers` | `None` | 进程数，`None` 自动（最多 8），1 为单进程 |

合成流程：

1. **印章增强**：旋转（±180°，扩展画布）→ 平移（±8%）→ 翻转 → 尺度（0.5~1.4，自适应不超过文档尺寸）→ 颜色变换 → 颜色渐变。
2. **文档裁剪**：随机选一张文档，按增强后印章的尺寸在随机位置裁出同大小区域。
3. **融合**：按上表选择线性加深或百分比融合，只在印章掩膜内生效。
4. **标签**：增强后的印章掩膜二值化作为 GT。

印章标签的读取约定（`load_seal`）：

- 彩色标签（RGB / RGBA）：**各通道同时为 255 的像素才是背景**，其余像素（含淡粉色印泥、半透明与抗锯齿边缘）都算印章区域；
- 若印章区域颜色近乎纯白（标签只提供形状），自动随机着色为红/朱红/暗红印泥并叠加渐变；
- 单通道标签：按 `>127` 二值化后随机着色。

### 4. 数据集划分

```python
from split_dataset import split_dataset

summary = split_dataset(
    "dataset", "dataset_split",
    ratios=(0.7, 0.1, 0.2),   # train : val : test
    seed=0,                   # 固定种子，划分可复现
    mode="copy",              # copy / hardlink / symlink
)
summary["splits"]   # {'train': 4667, 'val': 666, 'test': 1335}
```

```bash
python split_dataset.py dataset -o dataset_split --mode hardlink --seed 0
```

输出结构与输入一致：

```
dataset_split/
├── train/{images,masks,clean}
├── val/{images,masks,clean}
└── test/{images,masks,clean}
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `output_dir` | `<数据集>_split` | 输出目录 |
| `ratios` | `(0.7, 0.1, 0.2)` | 三份比例，和为 1；按 `int(n·r)` 切分，余数归入 test |
| `seed` | 0 | 打乱顺序的随机种子，同 seed 划分结果一致 |
| `mode` | `copy` | `hardlink` 不占额外空间（失败自动退回复制）；`symlink` 在 Windows 需权限 |
| `overwrite` | `False` | 输出目录非空时需显式开启，只会清理其中的 train/val/test |

划分以同名三件套为一个样本；缺少 `masks` 或 `clean` 的样本会被跳过并记录在 `summary["skipped"]`。

## 注意事项

- **Windows 多进程**：在其他脚本中调用 `build_dataset` 时，必须放在 `if __name__ == "__main__":` 内，否则子进程会重复执行主模块。命令行入口已自带保护。
- **印章压字**：`seal_removal` 默认会把红色区域整块填成背景色，被覆盖的文字会一并被抹掉；需要保字时用 `protect_dark=90` 左右，或改用 `mode="inpaint"`。
- **合成样本为单枚印章**：一个标签文件对应一张样本；需要论文中的多章叠加时，可在同一裁剪窗口内对多枚印章依次调用融合函数并对掩膜取并集。
- **无损输出**：合成数据一律保存为 PNG，避免 JPEG 压缩在印章边缘产生伪影、影响像素级训练与评测。
- **性能**：单样本计算量小且受磁盘写入限制，进程数超过 8 通常不再加速；同一 `seed` 下不同 `workers` 生成的样本逐字节一致。
- **数据划分**：三种子目录（images/masks/clean）始终一起迁移，不会出现样本残缺；源数据集只读，划分不修改原文件。
