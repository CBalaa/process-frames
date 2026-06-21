# Process Frames: Lattice Occupancy Tracking

这个项目用于处理显微图像或类似点阵图像的连续 TIFF 帧序列。它会把每一帧配准到同一个参考坐标系中，检测白色亮点，聚类得到稳定的 lattice site，判断每个 site 在每一帧中是否被占据，并输出白点出现或消失事件。项目还包含一个静态网页事件复核工具，用于按帧、按位置、按置信度检查检测结果。

当前默认参数针对 `movie1-0710` 这组帧序列调过，默认分析帧号为 `126..866`，参考帧为 `126`。

## 能做什么

- 读取按数字命名的 `.tif` 帧，例如 `126.tif`、`127.tif`、`866.tif`。
- 对图像下半部分或指定 ROI 做亮点增强，抑制边界和无效区域。
- 使用点特征匹配和 OpenCV ECC 做帧间配准，把所有帧映射到参考帧坐标系。
- 对每帧的配准质量做 QC，低质量帧不会参与 site 构建和事件判定。
- 在已对齐图像中检测白点局部峰值，并跨帧聚类成稳定的 lattice site。
- 给每个 site 在每一帧打分，并用双阈值、可见性判断和时间平滑得到占位状态。
- 检测 appeared/disappeared 事件，并记录事件发生帧、site 坐标、before/after 稳定窗口和置信度。
- 输出 CSV、JSON、调试图和累计事件图。
- 生成本地网页 viewer，用于筛选、放大、对比配准、检查事件窗口和导出人工复核结果。

## 仓库结构

```text
.
├── detect_lattice_occupancy.py     # 主流水线：配准、检测、site 构建、占位和事件输出
├── generate_event_viewer.py        # 根据主流水线输出生成静态事件复核网页
├── serve_event_viewer_gradio.py    # 可选：用 Gradio iframe 发布静态 viewer
├── lattice/                        # 图像处理、配准、检测、占位、事件和可视化模块
├── configs/movie1_0710.yaml        # 本次数据集的参数记录和调参参考
├── requirements.txt                # 主流水线依赖
└── README.md
```

下面这些目录通常是本地数据或生成物，已经在 `.gitignore` 中排除，不会推送到 GitHub：

```text
movie1-0710/          # 原始 TIFF 帧和本地视频
output_movie1_0710/   # 分析输出、调试图和 viewer 资源
.venv/
.gradio/
.tmp/
__pycache__/
```

## 安装

推荐使用 Conda 或 venv 创建干净环境。主流水线只需要 NumPy 和 OpenCV headless。

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

如果需要运行 Gradio 分享服务，额外安装：

```bash
python -m pip install gradio
```

## 输入数据要求

输入目录中需要有按帧号命名的 TIFF 文件：

```text
movie1-0710/
  126.tif
  127.tif
  ...
  866.tif
```

文件名必须能解析为整数帧号。非数字命名的 `.tif` 会被忽略。脚本只处理 `--start` 到 `--end` 范围内实际存在的帧，并会在 `summary.json` 中记录缺失帧。

## 快速运行

基础运行：

```bash
python detect_lattice_occupancy.py \
  --input movie1-0710 \
  --start 126 \
  --end 866 \
  --ref 126 \
  --out output_movie1_0710
```

如果后续要生成事件 viewer，需要保存对齐后的帧：

```bash
python detect_lattice_occupancy.py \
  --input movie1-0710 \
  --start 126 \
  --end 866 \
  --ref 126 \
  --out output_movie1_0710 \
  --save-aligned
```

生成静态 viewer：

```bash
python generate_event_viewer.py \
  --input movie1-0710 \
  --output output_movie1_0710 \
  --viewer output_movie1_0710/event_viewer
```

打开本地网页：

```text
output_movie1_0710/event_viewer/index.html
```

也可以启动简单 HTTP 服务：

```bash
cd output_movie1_0710/event_viewer
python -m http.server 8000
```

可选：用 Gradio 发布 viewer：

```bash
python serve_event_viewer_gradio.py \
  --viewer output_movie1_0710/event_viewer \
  --host 0.0.0.0 \
  --port 7860 \
  --share
```

## 主流水线做了什么

### 1. 帧索引

`lattice.io.load_frame_index` 会扫描输入目录里的 `.tif`，按数字帧号排序。缺失帧不会导致程序退出，但会记录到 `summary.json`。

### 2. 预处理和有效区域

`lattice.preprocess` 会构建分析 mask，并对图像做增强：

- 排除图像边缘 `--border-margin`。
- 排除上方区域 `--y-min`。
- 排除右侧边缘 `--crop-right`。
- 可选限制 ROI：`--roi x1,y1,x2,y2`。
- 用 CLAHE、white top-hat、unsharp mask 和 DoG 增强白点响应。

### 3. 配准

每一帧会被对齐到参考帧坐标系。配准分两层：

- 点特征配准：从 DoG 响应中找亮点，用 RANSAC 估计局部 affine/translation 初值。
- ECC 配准：基于增强图像做 OpenCV ECC，对 affine、euclidean、translation 模型做配准尝试。

程序不会简单相信配准结果，还会检查：

- ECC 相关系数是否达到 `--min-cc`。
- dot registration inlier 数和 RMSE 是否可靠。
- 相邻可靠 anchor 的位移跳变是否过大。
- 当前帧和 anchor 的残差是否过高。
- warping 后仍可见的有效区域比例是否足够。

不可靠帧仍会写出 QC 和预览图，但不会用于构建 site、状态平滑和事件检测。

### 4. 白点检测和 site 构建

在已对齐帧上，`lattice.spot_detection.detect_spots_from_dog` 会寻找 DoG 局部极大值。所有可靠帧中的检测点会被聚类到参考坐标系，得到候选 lattice site。

核心参数：

- `--detection-percentile`: 每帧检测阈值分位数。
- `--local-max-distance`: 局部峰值去重半径。
- `--match-radius`: 跨帧聚类成同一个 site 的半径。
- `--min-site-support`: 一个 site 至少需要被多少次检测支持。

### 5. 占位状态判定

对每个 site，每帧计算一个亮点 score：

- site 中心小圆内取最大响应；
- 外圈取背景中位数；
- score = 中心响应 - 背景响应。

程序用低/高双阈值把 score 分成：

- `state=1`: present，占据或白点存在；
- `state=0`: absent，未占据或白点不存在；
- `state=-1`: uncertain、out_of_view 或低配准质量导致不能判断。

默认阈值来自所有有效 score 的 35/65 分位数，也可以手动指定：

```bash
--low-threshold VALUE
--high-threshold VALUE
```

之后会做时间平滑：

- 填补两侧状态一致的短暂 uncertain 段；
- 三帧多数滤波；
- 删除短于 `--stable-len` 的短暂状态跳变。

### 6. 事件检测

事件来自每个 site 的平滑状态序列。默认 `--stable-len 3` 时：

- appeared: 连续 3 帧 absent 后，连续 3 帧 present；
- disappeared: 连续 3 帧 present 后，连续 3 帧 absent。

事件检测要求 before/after 窗口中的帧都可见且配准可靠。输出事件包含：

- `event_frame`: 新状态开始稳定的第一帧；
- `site_id`;
- `event_type`: `appeared` 或 `disappeared`;
- `x_ref`, `y_ref`: 参考坐标系中的位置；
- `confidence`;
- `before_frames`, `after_frames`;
- 可见帧计数。

## 主要输出

默认输出目录为 `output_movie1_0710/`：

```text
output_movie1_0710/
  sites.csv
  occupancy_long.csv
  events.csv
  registration_qc.csv
  summary.json
  annotated/
    frame_XXXX.png
    cumulative_appeared.png
    cumulative_disappeared.png
    cumulative_all_events.png
  debug/
    detections/
    alignment_overlay/
    score_maps/
    visibility/
    preprocess/
```

如果使用 `--save-aligned`，还会输出：

```text
output_movie1_0710/aligned/frame_XXXX.png
```

### `sites.csv`

每一行是一个参考坐标系中的 lattice site：

- `site_id`: site 编号；
- `x_ref`, `y_ref`: 参考坐标；
- `support_count`: 跨帧检测支持次数；
- `mean_score`: 该 site 检测响应均值；
- `site_type`: 当前 site 类型标签。

### `occupancy_long.csv`

长表格式，每行是一个 `(frame, site)` 观测：

- `score`: 当前帧当前 site 的亮点响应；
- `raw_state`: 未平滑前状态；
- `state`: 平滑后状态；
- `confidence`: 状态置信度；
- `visible`: site 在当前帧是否可见；
- `state_reason`: `present`、`absent`、`out_of_view`、`low_registration` 或 `uncertain`。

### `events.csv`

正式事件列表。它是后续 viewer 的主要输入。

### `registration_qc.csv`

每帧配准质量记录，包含：

- `cc`: ECC 相关系数；
- `motion_model`;
- `reliable`;
- `anchor_frame`;
- 累计 warp 参数 `dx/dy/a00/a01/a10/a11`;
- 相邻 anchor 位移和残差；
- dot registration 的 matches、inliers、RMSE；
- `visible_fraction`;
- `notes`。

### `summary.json`

运行摘要，包含参数、帧数、缺失帧、site 数、事件数、阈值、低质量配准帧数量、平均可见比例和输出路径。

## Event Viewer

`generate_event_viewer.py` 会把主流水线输出转换成一个静态网页，主要文件包括：

```text
output_movie1_0710/event_viewer/
  index.html
  app.js
  style.css
  viewer_data.js
  events_by_frame.csv
  events_filtered_high_confidence.csv
  change_candidates.csv
```

viewer 支持：

- 按帧范围、事件类型、site id、置信度、registration cc、空间区域筛选；
- 时间轴查看事件分布；
- Frame 模式查看单帧事件；
- Spatial overview 模式查看所有筛选事件在参考坐标系中的空间分布；
- Registration 模式对比当前帧与参考帧或上一帧；
- Raw、Enhanced、Split 三种图像源显示；
- 查看某个事件的 before/after 稳定窗口；
- 标记人工复核状态并导出 review CSV。

生成 viewer 前需要先用 `--save-aligned` 运行主流水线，否则缺少网页需要的对齐帧资源。

## 常用参数

### 输入输出

```bash
--input DIR
--start FRAME
--end FRAME
--ref FRAME
--out DIR
--save-aligned
```

### 分析区域

```bash
--roi x1,y1,x2,y2
--crop-right 50
--y-min 40
--border-margin 8
```

### 白点检测

```bash
--dot-sigma-small 1.1
--dot-sigma-large 4.0
--top-hat-radius 5
--unsharp-sigma 1.0
--unsharp-amount 1.2
--local-max-distance 4
--detection-percentile 98.5
--max-detections-per-frame 2500
```

### site 和占位

```bash
--match-radius 5
--site-radius 4
--min-site-support 2
--stable-len 3
--low-threshold VALUE
--high-threshold VALUE
```

### 配准质量控制

```bash
--disable-dot-registration
--dot-match-radius 8
--dot-ransac-reproj-threshold 3
--dot-reliable-rmse 2
--min-dot-matches 30
--max-dot-features 900
--max-dot-registration-jump 20
--max-neighbor-registration-jump 12
--max-ecc-dot-delta 4
--neighbor-residual-reliable 0.22
--min-registration-visible-fraction 0.65
--ecc-max-iter 500
--ecc-eps 1.0e-6
--min-cc 0.6
```

## 调参建议

- 检测点太少：降低 `--detection-percentile`，或适当减小 `--top-hat-radius`。
- 噪声点太多：提高 `--detection-percentile`，增大 `--local-max-distance`，或提高 `--min-site-support`。
- site 被拆成多个点：增大 `--match-radius`。
- 相邻 site 被合并：减小 `--match-radius` 或 `--site-radius`。
- 事件抖动多：增大 `--stable-len`，或手动设置 `--low-threshold` 和 `--high-threshold` 拉开状态判定区间。
- 配准误差导致误报：查看 `registration_qc.csv` 和 `debug/alignment_overlay/`，必要时提高 `--min-cc`、降低允许跳变或扩大有效 ROI。
- 图像边缘误判：增大 `--border-margin`、`--crop-right` 或设置更精确的 `--roi`。

## 注意事项

- `configs/movie1_0710.yaml` 是参数记录和调参参考；当前主脚本通过 CLI 参数运行，不会自动读取该 YAML。
- 原始帧、视频和输出图通常很大，不建议直接提交到 GitHub 普通仓库。需要共享大数据时，建议使用 Git LFS、对象存储或单独的数据发布方式。
- `opencv-python-headless` 适合服务器和无界面环境。如果要在本机用 OpenCV GUI 窗口，可自行换成 `opencv-python`。
- viewer 是静态网页，核心分析结果已经写进 `viewer_data.js`，不需要后端服务即可打开。
