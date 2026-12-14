# 印章去除（Seal Removal）

基于 OpenCV 的红色印章检测、去除、合成数据生成与数据集划分工具，各模块可独立使用：

| 模块 | 作用 |
| --- | --- |
| [`color_detector.py`](color_detector.py) | 按 HSV 区间做多颜色分割，输出二值掩膜、连通域统计与可视化图 |
| [`seal_removal.py`](seal_removal.py) | 检测红色印章并用文档背景色（或周围像素）填补，支持文件夹批处理 |
| [`synthesize_dataset.py`](synthesize_dataset.py) | 线性加深（Linear Burn）版数据集合成，保留背景黑字 |
| [`synthesize_dataset_v1.py`](synthesize_dataset_v1.py) | 百分比（Alpha）融合版数据集合成，印章会覆盖背景文字 |
| [`synthesize_dataset_v2.py`](synthesize_dataset_v2.py) | 颜色/墨量解耦版：更真实的印泥覆盖、按印章尺寸裁剪融合与文档域增强 |
| [`split_dataset.py`](split_dataset.py) | 按比例把数据集划分为 train / val / test |
| [`batch_degenerate.py`](batch_degenerate.py) | 对合成数据集做受控的真实感退化（扫描 / 拍照 / 复印 / 老化） |
| [`build_realistic_dataset.py`](build_realistic_dataset.py) | 一站式：v2 合成 + 受控退化 |
| [`seal_ink.py`](seal_ink.py) | 印章“印泥化”：浓淡、渗染、飞白、噪声/光照匹配，支持批量多进程 |
| [`degrade/`](degrade/) | 退化引擎：几何、光照、纸张纹理、传感器噪声、印章墨量调制 |

## 目录结构

```
.
├── color_detector.py        # HSV 颜色检测 / 分割
├── seal_removal.py          # 印章去除（单图 + 批量）
├── synthesize_dataset.py     # 合成数据集：线性加深版
├── synthesize_dataset_v1.py  # 合成数据集：百分比融合版
├── synthesize_dataset_v2.py  # 合成数据集：颜色/墨量解耦版
├── split_dataset.py          # 数据集划分 train/val/test
├── batch_degenerate.py       # 数据集真实感退化（批处理）
├── build_realistic_dataset.py # 一站式：合成 + 退化
├── seal_ink.py               # 印章“印泥化”核心 + 批量多进程 CLI
├── test.py                   # 单张印泥化示例
├── degrade/
│   ├── realistic.py          # 受控退化引擎（核心）
│   ├── degenerate.py         # 旧接口兼容层
│   ├── preview.py            # 退化预设对比预览
│   └── stats.py              # 真实/合成/退化数据域指标对比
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

提供三种合成方式。前两种流程完全一致，只有“印章与文档如何叠加”不同；v2 在 v1 基础上把颜色与墨量解耦，并加入按印章尺寸裁剪融合与文档域增强：

| 版本 | 融合公式 | 背景黑字表现 |
| --- | --- | --- |
| `synthesize_dataset.py` | `I = clip(Is + Id - 255, 0, 255)`（线性加深） | 黑字与印章混合后仍为 0，**不被印章覆盖** |
| `synthesize_dataset_v1.py` | `I = (1-α)·Id + α·Is`（百分比 / Alpha 融合） | α 越高文字越被印泥盖住，**模拟真实盖印** |
| `synthesize_dataset_v2.py` | `I = (1-a)·Id + a·Ic`（颜色/墨量解耦） | 默认同上；`multiply` / `darken` 模式可保留黑字 |

输出结构（v1/v2 相同；v2 额外支持可选 bbox 与元信息）：

```
dataset/
├── images/000000.png   # 合成后的带章文档
├── masks/000000.png    # GT 印章掩膜（0/255）
├── clean/000000.png    # 融合前的干净文档裁剪块
├── boxes/000000.txt    # v2 可选：YOLO bbox（class cx cy w h）
└── meta.json           # v2：生成配置与统计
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

> v1 的 CLI 默认值与函数默认值不同：CLI 为 `flip_p=0`、`opacity=(0.5, 1.0)`，而 `build_dataset` 为 `flip_p=0.2`、`opacity=(0.7, 1.0)`。v2 已把两者统一为 `flip_p=0`、`opacity=(0.5, 1.0)`。

合成流程：

1. **印章增强**：旋转（±180°，扩展画布）→ 平移（±8%）→ 翻转 → 尺度（0.5~1.4，自适应不超过文档尺寸）→ 颜色变换 → 颜色渐变。
2. **文档裁剪**：随机选一张文档，按增强后印章的尺寸在随机位置裁出同大小区域。
3. **融合**：按上表选择线性加深或百分比融合，只在印章掩膜内生效。
4. **标签**：增强后的印章掩膜二值化作为 GT。

印章标签的读取约定（`load_seal`）：

- 彩色标签（RGB / RGBA）：**各通道同时为 255 的像素才是背景**，其余像素（含淡粉色印泥、半透明与抗锯齿边缘）都算印章区域；
- 若印章区域颜色近乎纯白（标签只提供形状），自动随机着色为红/朱红/暗红印泥并叠加渐变；
- 单通道标签：按 `>127` 二值化后随机着色。

#### 3.3 颜色/墨量解耦版（推荐）

v2 的核心变化是把印章拆成 `color`（纯印泥色）与 `alpha`（覆盖度/墨量），避免 v1 中“渐变既压暗颜色、又降低 alpha”的双重衰减：

- 白底扫描印章：`alpha = (255 - min(B,G,R)) / 255`，颜色用 un-premultiply 还原为纯印泥色；
- 纯形状标签：`color = 随机印泥色`，`alpha = 形状掩膜 × 渐变`，不再从颜色反推 alpha；
- RGBA 印章：只用 RGB 判背景，A 通道单独作覆盖度；真正透明像素占比不足 0.5% 时按不透明白底图处理；
- GT 掩膜：直接取印章的非全 255 区域（透明底取 A>0），不按 alpha 密度阈值裁剪，保证与印章形状严格一致；
- 输出尺寸 = 输入印章图像尺寸：在印章尺寸内增强后，从文档随机裁剪同尺寸区域直接融合，不缩放、不补边；`images` / `masks` / `clean` 三者一致；
- 融合：`I = Id·(1-a) + Ic·a`，淡处是“少量饱和红”，不会出现“暗红不透明块”。

```python
from synthesize_dataset_v2 import build_dataset

summary = build_dataset(
    "docs", "seals", "dataset",
    repeat=10, seed=0, workers=8,
    max_angle=20.0,                # 小角度旋转，避免倒立文字
    blend_mode="alpha",            # alpha / multiply / darken
    doc_aug=True,                  # 文档端亮度/噪声/JPEG 增强
    save_boxes=False,              # 需要检测标签时开启
)
```

```bash
python synthesize_dataset_v2.py docs seals -o dataset --repeat 10 --seed 0 -j 8 \
    --max-angle 20 --blend alpha --doc-max-side 2048
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `flip_p` | `0.0` | 翻转概率，默认关闭（文字印章翻转不真实） |
| `opacity_range` | `(0.5, 1.0)` | 印章全局不透明度采样区间 |
| `max_angle` | `20.0` | 最大旋转角度（度） |
| `blend_mode` | `"alpha"` | `alpha` / `multiply` / `darken` |
| `doc_aug` | `True` | 文档端亮度/光照/噪声/JPEG 增强 |
| `save_boxes` | `False` | 额外输出 `boxes/{stem}.txt` |
| `cache_size` | `8` | 每进程 LRU 缓存的文档数 |
| `doc_max_side` | `0` | 文档长边上限，0 表示不降采样 |

输出尺寸 = 输入印章图像尺寸 = 文档裁剪尺寸，融合过程不做缩放、不补边。文档必须不小于印章尺寸，否则该样本会失败并记录在 `failed` 中；`images` / `masks` / `clean` 三者尺寸一致。

合成流程：

1. **印章加载**：拆成 `(color, alpha)`；透明 PNG 用 A 作覆盖度，白底扫描用墨量估计；
2. **印章增强**：小角度旋转 → 平移 → 颜色抖动 → 晕染 / 重影 / 缺墨 / alpha 噪声；
3. **文档裁剪**：按输入印章图像的高宽随机裁剪文档区域（不缩放、不补边），再做亮度 / 光照 / 噪声 / JPEG 增强；文档必须不小于印章尺寸；
4. **融合与标签**：按 `blend_mode` 融合，直接使用印章形状掩膜作为 GT，可选 YOLO bbox。

注意：v2 的 `load_seal` 返回 `SealAsset(color, alpha, colorize, mask)`，`alpha` 为 0~1 浮点覆盖度，`mask` 为 0/255 印章形状掩膜；与 v1 的接口不兼容。`augment_seal` / `synthesize_sample` 也改为接收 `SealAsset`，`augment_seal` 返回 `(color, alpha, mask)`。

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

输出结构与输入一致（`boxes/` 仅在输入存在时创建）：

```
dataset_split/
├── train/{images,masks,clean[,boxes]}
├── val/{images,masks,clean[,boxes]}
└── test/{images,masks,clean[,boxes]}
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `output_dir` | `<数据集>_split` | 输出目录 |
| `ratios` | `(0.7, 0.1, 0.2)` | 三份比例，和为 1；按 `int(n·r)` 切分，余数归入 test |
| `seed` | 0 | 打乱顺序的随机种子，同 seed 划分结果一致 |
| `mode` | `copy` | `hardlink` 不占额外空间（失败自动退回复制）；`symlink` 在 Windows 需权限 |
| `overwrite` | `False` | 输出目录非空时需显式开启，只会清理其中的 train/val/test |

划分以同名三件套为一个样本；缺少 `masks` 或 `clean` 的样本会被跳过并记录在 `summary["skipped"]`。`boxes/` 是可选子目录：存在时按同名 stem 一起迁移，某个样本缺少 bbox 时只跳过该 bbox（记录在 `summary["optional_missing"]`），不影响样本划分。

### 5. 真实感退化（推荐在合成之后执行）

`degrade/realistic.py` 把“加噪”拆成一组建模过的、有上限的操作，避免早期脚本
（把 `0/255` 掩膜当 `0/1`、按 mask 重绘纯色印章、较强运动模糊/降采样/泛黄）
把合成图变成与常见文档差异过大的“另一类数据”。

核心约束：

- **不重绘印章**：只在原图上做墨量不均、局部缺墨、边缘轻微晕染，保留印章文字、
  边缘和压住的正文；
- **参数有界**：旋转一般 ≤0.5°、降采样 ≥0.88、JPEG 质量 ≥75、色偏和污渍幅度
  都很小，预设 `aged` 才会稍强；
- **多流一致**：`images` / `labels` / `masks` / `seals` 共享同一次几何变换；
  `masks` 只用最近邻并重新二值化，不会产生中间灰度；
- **image / label 同步退化**：`labels` 默认与 `images` 使用同一个 state 同步退化
  （同一套几何、光照、模糊、噪声、污渍、JPEG 参数，同一组随机场），两者差异只来自
  印章本身；需要 GT 保持干净时改用 `--label-mode align`；
- **混合预设**：默认 `--preset mix`，按权重给每张样本分配不同退化强度，而不是
  整库只用一种；同一张图的 image / label / mask 使用同一个预设和同一次几何变换；
- **可复现**：`--seed` + 文件名派生稳定子种子，与进程数、任务顺序无关。

输入/输出约定（按文件名 stem 自动配对）：

```
dataset/                     dataset_degraded/
├── images/   # 必选          ├── images/   # 完整退化（LQ）
├── masks/    # 可选          ├── masks/    # 几何对齐后的掩膜
├── labels/   # 可选          ├── labels/   # 默认与 image 同步退化
└── seals/    # 可选          └── seals/    # 默认只做几何对齐
```

> 在印章去除任务中，`labels/` 是**无印章文档 GT**（v2 的 `clean/`）。
> 默认 `--label-mode sync`：`images` 与图像型 `labels` 共用同一个 state，几何、
> 光照、模糊、颗粒、高斯/信号相关/椒盐噪声、污渍、JPEG 参数与随机场完全一致，
> 因此同一位置只有印章本身不同。若希望 GT 保持绝对干净，使用
> `--label-mode align`（只做几何对齐）；分割标签图会走 `label_map` 分支，
> 只做最近邻几何变换，不叠加光度退化。

**一站式（推荐）**：先按 v2 合成，再退化，最后删除中间结果：

```bash
python build_realistic_dataset.py docs seals -o dataset_real \
    --repeat 10 --seed 0 -j 8 --preset mix --cleanup
```

等价的分步命令：

```bash
python synthesize_dataset_v2.py docs seals -o dataset_synth --repeat 10 --seed 0 -j 8
python batch_degenerate.py --images dataset_synth/images \
    --masks dataset_synth/masks --labels dataset_synth/clean \
    -o dataset_real --preset mix --seed 0 -j 8
```

自定义混合比例（不写时默认 `mild:3,scan:4,photo:2,copy:1,aged:1`）：

```bash
python batch_degenerate.py ... --preset mix \
    --preset-weights mild:2,scan:4,photo:2,copy:1,aged:1
```

单独对已有数据退化：

```bash
# 默认混合多种预设
python batch_degenerate.py \
    --images dataset/images \
    --masks dataset/masks \
    --labels dataset/clean \
    -o dataset_degraded \
    --preset mix --seed 0 -j 8

# 只用其中几种，并自定义权重
python batch_degenerate.py ... --preset mild,scan,photo \
    --preset-weights mild:2,scan:3,photo:1

# 纯印章也做墨量退化；labels 默认与 image 同步退化
python batch_degenerate.py \
    --images dataset/images --masks dataset/masks \
    --labels dataset/clean --seals dataset/seals \
    -o dataset_degraded --seal-mode degrade

# 先拿 20 张看效果
python batch_degenerate.py --images dataset/images -o preview_out \
    --preset mix --limit 20 --overwrite
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--preset` | `mix` | `mix` / 单个预设 / 逗号列表，如 `mild,scan,photo` |
| `--preset-weights` | 见下 | 混合权重，如 `mild:3,scan:4,photo:2,copy:1,aged:1` |
| `--seed` | `None` | 固定种子后结果可复现 |
| `--label-mode` | `sync` | `sync` 与 image 使用同一套参数/随机场同步退化（默认）；`degrade` 为旧别名；`align` 只几何对齐；`none` 原样复制 |
| `--label-kind` | `auto` | `image`（干净文档图）/ `map`（分割标签图）；`auto` 按通道数和颜色种类判断 |
| `--seal-mode` | `align` | `align` 只几何对齐；`degrade` 追加印章墨量调制；`none` 原样复制 |
| `--ext` | `.png` | 输出后缀，默认无损 PNG |
| `--overwrite` | `False` | 默认跳过已存在的输出 |
| `--limit` | `0` | 只处理前 N 张 |
| `-j` / `--workers` | `0` | 0 自动（最多 8），1 单进程 |

预设强度（均为受控范围，不是“越强越好”）：

| 预设 | 默认权重 | 适用场景 | 主要变化 |
| --- | --- | --- | --- |
| `mild` | 3 | 高质量扫描 | 轻微旋转、噪声、JPEG |
| `scan` | 4 | 普通办公扫描 | 小角度、轻模糊、传感器噪声、轻色偏 |
| `photo` | 2 | 手机拍照 | 光照不均、暗角、透视、噪声稍强 |
| `copy` | 1 | 复印 / 二次扫描 | 对比度更高、缺墨更明显 |
| `aged` | 1 | 老旧纸张 | 泛黄和污渍稍强，但仍限制在可读范围内 |

`--preset mix` 使用“最大余数法”按权重计算各预设数量，再用 `--seed` 打乱到具体
文件，因此既不会整库只有一种风格，也能在样本数足够时保证每种预设至少出现一次。
未在 `--preset-weights` 中列出的预设权重为 0，因此
`--preset mix --preset-weights mild:2,scan:2,photo:1` 等价于只启用这三类。
实际分布会写入 `meta.json` 的 `preset_counts` / `preset_weights`，便于论文复现。
单张样本的预设由整批分配结果决定，和进程数、任务顺序无关。

Python API：

```python
from degrade.realistic import DocumentDegrader, preset, degrade_image

# 单图
out, mask_out = degrade_image(image, mask, preset_name="scan", seed=0)

# 多流共享同一次退化
deg = DocumentDegrader(preset("scan"), seed=0)
state = deg.sample_state(h, w)
out_image, out_mask, ops = deg.apply_image(image, state, mask)
out_label = deg.apply_geometry(label, state, "label_image")  # 或 label_map
out_seal = deg.apply_seal_image(pure_seal, state)
```

可视化调参：

```bash
python -m degrade.preview --images dataset/images --masks dataset/masks \
    -o preview --count 4 --presets mild,scan,photo,copy,aged --seed 0
```

每个 `preview/preview_XXX.png` 是一行：原图 + 各预设结果。

量化对比真实文档、合成图和退化图的域指标（亮度、对比度、饱和度、锐度、噪声、
暗像素比例）：

```bash
python -m degrade.stats real_docs dataset/images dataset_degraded/images \
    --limit 200 --json stats.json
```

建议流程：`build_realistic_dataset.py`（或 v2 合成 + `batch_degenerate.py`）→
`degrade.stats` 对比真实文档 → 根据指标和 `degrade.preview` 调整预设。若退化后
的亮度/对比度/噪声明显偏离真实分布，优先换更轻的预设（`mild` / `scan`），而不是
继续增大参数。

旧接口 `from degrade.degenerate import apply_random_aging_degradation` 仍然可用，
内部已改为调用新引擎；新代码建议直接用 `degrade.realistic`。

### 6. 印章“印泥化”

`seal_ink.py` 把设计稿印章退化成“印泥盖在纸上”的统计：

- 浓淡不均：低频 + 中频墨量场乘到覆盖度 alpha 上；
- 边缘渗染：软 alpha + 高斯模糊 + 轻微膨胀；
- 飞白 / 缺墨：块状随机场削弱局部覆盖度；
- 噪声/光照匹配：从随机裁出的真实文档背景估计噪声标准差和低频光照场；
- 合成：用物理覆盖度 `alpha_soft` 做 alpha blend，不从印章颜色反推 alpha。

输出结构（`repeat=1` 时文件名为 `{stem}.png`，`repeat>1` 时为 `{stem}_{rep:03d}.png`）：

```
output/
├── images/      # 印泥化印章合成到文档背景后的带章图
├── labels/      # 对应干净背景块（GT）
├── seals/       # 印泥化后的纯印章图
├── alphas/      # 物理覆盖度 alpha_soft（8-bit PNG）
├── masks/       # 二值印章掩膜（0/255）
├── alphas_npy/  # 可选：float32 alpha（--alpha-npy）
└── meta.json    # 参数、随机种子、统计
```

批量处理（多进程）：

```bash
python seal_ink.py \
    --seals assets/seal \
    --masks assets/mask \
    --docs assets/labels \
    -o output/seal_ink_dataset \
    --repeat 4 --seed 0 -j 8
```

不传 `--masks` 时自动从印章图推导掩膜（RGBA 用 alpha，白底图用“非白”区域）。
`-j` 为进程数，0 自动（最多 8），1 为单进程；每个进程用 LRU 缓存文档；
同一 `seed` 下不同进程数输出逐字节一致。

Python API：

```python
from seal_ink import SealInkConfig, process_sample, build_ink_dataset, read_image

# 单样本
res = process_sample(seal, mask, doc, rng, config=SealInkConfig())
res["image"], res["label"], res["seal"], res["alpha"], res["mask"]

# 批量
summary = build_ink_dataset(
    "assets/seal", "assets/labels", "output/seal_ink_dataset",
    masks_dir="assets/mask", repeat=4, seed=0,
    config=SealInkConfig(), workers=8,
)
```

可用 CLI 参数覆盖印泥化参数：`--density-min/max`、`--bleed-min/max`、
`--dilate-min/max`、`--drop-p`、`--illum-strength`、`--noise-gain`。
单张示例见 [`test.py`](test.py)。

`seal_ink.py` 的输出目录可直接接现有同步退化流程（`images` / `labels` / `masks`
同名配对）：

```bash
python batch_degenerate.py \
    --images output/seal_ink_dataset/images \
    --masks output/seal_ink_dataset/masks \
    --labels output/seal_ink_dataset/labels \
    -o output/seal_ink_degraded \
    --preset mix --seed 0 -j 8
```

## 注意事项

- **Windows 多进程**：在其他脚本中调用 `build_dataset` 时，必须放在 `if __name__ == "__main__":` 内，否则子进程会重复执行主模块。命令行入口已自带保护。
- **印章压字**：`seal_removal` 默认会把红色区域整块填成背景色，被覆盖的文字会一并被抹掉；需要保字时用 `protect_dark=90` 左右，或改用 `mode="inpaint"`。
- **合成样本为单枚印章**：一个标签文件对应一张样本；需要论文中的多章叠加时，可在同一裁剪窗口内对多枚印章依次调用融合函数并对掩膜取并集。
- **无损输出**：合成数据一律保存为 PNG，避免 JPEG 压缩在印章边缘产生伪影、影响像素级训练与评测。
- **性能**：单样本计算量小且受磁盘写入限制，进程数超过 8 通常不再加速；同一 `seed` 下不同 `workers` 生成的样本逐字节一致。
- **数据划分**：images/masks/clean 始终一起迁移，不会出现样本残缺；v2 的 `boxes/` 作为可选子目录按同名样本迁移。源数据集只读，划分不修改原文件。
