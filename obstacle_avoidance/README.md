# 双目视觉避障

双目深度估计与列投影避障以 **LiteAnyStereo V2-M (`LAS2_M.pth`)** 作为项目主体深度估计算法，并以 **FoundationStereo (`ViT-S`)** 作为参考对比基准。实时语义分割采用 **SCTNet-S**，直接输入矫正后的左目图像，与深度分支并行运行。整体架构见 [系统架构](docs/architecture.md)。

## 项目结构

新增并行语义与深度模块：SCTNet-S 与 LiteAnyStereo V2-M 同帧并行，输出与深度图像素对齐的分割、目标框/距离及候选朝向角。语义分支不再分割或检查水池墙壁与池底，仅分割前景障碍物（`obstacle`，合并珊瑚、假山等前景障碍）与墙面观察窗玻璃（`glass`），其余池壁/池底/水体均作为通用背景（`background`）。见 [融合设计与训练要求](docs/semantic_depth_design.md)。当前稀疏多边形标签尚未经人工审核，结果仅作研发预览，不能作为控制安全保证。FoundationStereo 仍作为深度参考。

```powershell
# 直接在任意工作目录下运行主体流水线（无需手动设置 PYTHONPATH）
$py = 'D:\Documents\Project\BJTU_Under_Water_Visual_System\.venv\Scripts\python.exe'
& $py src/pipeline.py
# 或从父项目根目录执行：
# uv run python obstacle_avoidance/src/pipeline.py
# 等效入口：& $py src/main.py

# 如需运行扩展离线导出脚本：
& $py tools/semantic_depth_demo.py --output-dir dev/semantic_depth_demo --start-frame 0 --max-frames 3652 --no-record
```

默认语义分割权重位于 `models/convnext_tiny_fpn_best.pt`（在 `src/config.py` 与 `config/semantic_avoidance.yaml` 中均以项目相对路径配置）。输入单帧左右拼接图可在 `tools/semantic_depth_demo.py` 中添加 `--stereo-image path/to/stereo.png`。主体流水线每轮执行默认用同一编号 `XXX` 保存三路同步录像：原始双目 `outputs/raw_data/raw_data_XXX.mp4`、带语义叠加和轨迹的 RGB `outputs/output_data/output_data_XXX.mp4`、3D 点云和轨迹 `outputs/reproject_data/reproject_data_XXX.mp4`。未验证几何和水下类别时，角度是相机坐标系候选值且 `control_ready=false`。

```text
obstacle_avoidance/                 # 可直接作为子项目迁入 BJTU_Under_Water_Visual_System/
├── config/                         # 双目标定与流水线 YAML 配置（全部使用项目相对路径）
├── models/                         # 随子项目部署的正式生产模型权重（如 convnext_tiny_fpn_best.pt）
├── outputs/                        # 正式主体流水线输出（raw_data/、output_data/、reproject_data/，Git 忽略）
├── dev/                            # 开发实验、训练权重与中间产物（Git 忽略）
├── videos/                          # 原始双目输入视频（如 merged_raw.avi）
├── src/                            # 核心模块（无 __init__.py，统一采用同级裸模块导入）
│   ├── config.py                   # 全局用户超参数配置（全部相对路径，通过 __file__ 动态定位）
│   ├── main.py                     # 统一启动入口（调用 pipeline.main()，与兄弟子项目对齐）
│   ├── pipeline.py                 # 主体端到端感知避障流水线（支持任意目录直接运行 python pipeline.py）
│   ├── depth/                      # 双目深度估计子包（主体 LiteAnyStereo V2-M + 参考对比 FoundationStereo）
│   │   ├── geometry.py             # 双目拆分、标定/仿射矫正与带符号视差平移
│   │   ├── liteanystereo.py        # 主体深度估计算法：LiteAnyStereo V2-M (默认 LAS2-M)
│   │   ├── comparison/
│   │   │   └── foundation_stereo.py # 效果对比深度重建基准：FoundationStereo (ViT-S / ViT-L)
│   │   └── estimator.py            # StereoDepthEstimator 与主体/对比匹配器工厂
│   ├── algorithms/
│   │   ├── avoidance.py            # 列投影避障规划器
│   │   └── waypoint_planner.py     # 3D RGB-D 连续前向航点规划器
│   ├── segmentation/               # 多架构语义分割（原始 12 类输出）、玻璃邻域深度重建、并行推理与融合
│   └── visualization/
│       ├── preview.py              # 离线避障预览渲染
│       ├── depth_report.py         # 深度伪彩色与通用 HUD 绘制工具
│       ├── pointcloud.py           # 目标级 3D 点云反投影（仅障碍物+玻璃高亮）与 Z-Buffer 渲染
│       ├── recorder.py             # 主体流水线每轮执行双视频自动保存
│       └── semantic.py             # 原始多类 RGB 掩膜+图例+航点可视化
├── tools/
│   ├── replay_video.py             # 离线避障回放（默认主体 LiteAnyStereo V2-M）
│   ├── stereo_depth_demo.py        # 交互式可视化 & 主体(LAS2-M) vs FoundationStereo 参考对比导出
│   ├── semantic_depth_demo.py      # 分割、深度、障碍掩膜与 3D 航点可视化 Demo
│   └── pointcloud_waypoint_demo.py # RGB + 3D 点云反投影 + 3D 航点规划导出
└── tests/                          # 自动化单元测试（无须 PYTHONPATH，支持 unittest / pytest）
```

## 双目避障回放

推荐使用已配置 CUDA PyTorch 与依赖的 Python 环境在项目根目录运行。用户指定的 BJTU 环境路径是 `D:\Documents\Project\BJTU_Under_Water_Visual_System\.venv\Scripts\python.exe`；如果该环境的基础 Python 已失效，先修复环境，或临时使用本次已验证的 `D:\Tools\MiniForge3\python.exe`：

```powershell
$py = "D:\Tools\MiniForge3\python.exe"
$env:PYTHONPATH = (Resolve-Path src).Path
$env:HF_ENDPOINT = "https://hf-mirror.com"

# 默认使用主体深度估计算法 LiteAnyStereo V2-M 回放
& $py tools/replay_video.py --config config/replay_avoidance.yaml --start-frame 1780 --max-frames 60 --output-dir dev/replay_las2_m

# 切换为参考对比基准 FoundationStereo 回放
& $py tools/replay_video.py --config config/replay_avoidance.yaml --comparison foundation_stereo --start-frame 1780 --max-frames 30 --output-dir dev/replay_foundation_compare
```

每次回放指定一个新输出目录。输出包括逐帧航向或停止记录 `commands.jsonl`、统计 `summary.json` 和可播放的 `preview.mp4`。可用 `--max-frames 100` 快速检查，或加 `--no-preview` 仅导出结果。

### 接入自己的立体匹配器

用 `--matcher package.module:function` 覆盖默认 `LiteAnyStereo V2-M`，或设置 YAML 中的 `depth.primary.entry_point`。函数接收同尺寸的矫正后 BGR 双目图，返回与左图对应的 `H×W` 浮点视差图。视差为带符号的像素值 `x_left - x_right`，无效值用 `NaN`。模型若输出缩放视差、低分辨率视差或相反符号，须在适配函数中换回此约定。模型可在模块内初始化一次并逐帧复用。

### 投影与部署参数

从图像 20% 高度开始统计前视距离内的像素。占该列统计区域全部像素数超过 20% 的列记为占据。有效深度覆盖不足的列记为未知，和占据列一样划断通道。对连续空闲列，按 `ceil(fx × clearance_width_m / passage_depth_m)` 计算所需像素宽度。回放将鱼的体长和余量合并为可配置的横向净宽代理。通道深度取相邻占据边界的较近估计，缺少占据边界时取前视距离。通过宽度筛选后，选择中心最靠近画面中线的通道，输出相对相机光轴的航向弧度，向右为正。

当前配置用视频特征匹配估计右目垂直对齐，并以 `0.40 m` 为暂定净宽、`1.8 m` 为暂定前视距离。`geometry_verified=false` 表示深度尺度和航向均用于离线调试。部署时设置实测鱼体尺寸及余量，使用对应视频或相机的标定及已验证的相机坐标变换，并在控制端实现航向和停止消息的接收。

标定模式可用以下结构替换 YAML 中的 `geometry`，路径相对配置文件。

```yaml
geometry:
    mode: calibration
    path: your_camera/camera_parameters.yaml
    image_size: [640, 480]
    translation_unit: mm
    rotation_convention: matlab
    swap_views: false
    verified: false
```

提供 OpenCV 旋转矩阵时使用 `rotation_convention: opencv`。若匹配器输入已矫正，可用 `mode: rectified`，直接配置 `fx`、`cx`、带符号的水平平移 `tx_m` 和主点差 `disparity_offset_px`。核对图像顺序、对极残差和已知距离后，再设置 `verified: true`。

## 深度估计模型配置

`config/replay_avoidance.yaml` 的 `depth` 节点将深度估计清晰划分为两层：

- **主体深度估计算法 (`depth.primary`)**：`LiteAnyStereo V2-M`（`type: liteanystereo`, `version: las2`, `model_size: m`, `LAS2_M.pth`）；延迟、深度尺度和目标场景边界效果应以对应实测记录为准。
- **零样本参考基准 (`depth.comparison.foundation_stereo`)**：`FoundationStereo`（`type: foundation_stereo`, `variant: standard` / `ViT-S`, `11-33-40/model_best_bp2.pth`, `valid_iters: 32`, `mixed_precision: true`），作为高精度零样本双目深度参考值与对比基准。

上述模型均通过 `shift_px: 24` 在推理前平移右图并在输出视差中减回，兼容本视频负值带符号视差偏移（`disparity_offset_px = -22`），并直接输出神经网络原始视差与米制深度（已移除未使用的视差后处理滤波模块）。

## 主体 vs 对比重建可视化 Demo

`tools/stereo_depth_demo.py` 提供交互式 PyQt5 界面与离线对比导出，默认以三联并排同屏对比 `RECTIFIED LEFT`、`LITEANYSTEREO V2-M [PRIMARY]` 与 `FOUNDATIONSTEREO [COMPARE]`，并计算主体模型相对参考基准的深度一致性指标（MAE、中位绝对差、航向状态一致率）：

```powershell
$py = "D:\Tools\MiniForge3\python.exe"
$env:PYTHONPATH = (Resolve-Path src).Path
$env:HF_ENDPOINT = "https://hf-mirror.com"

# 启动交互式对比界面
& $py tools/stereo_depth_demo.py

# 离线导出主体 vs FoundationStereo 参考对比视频、关键帧与 summary.json
& $py tools/stereo_depth_demo.py --export-dir dev/las2_m_vs_foundation --start-frame 1780 --max-frames 30
```

## 语义分割模块与多源场景训练

当前语义模块已集成基于 2,006 帧多源拼接总数据集 `datasets/underwater_seg_combined`（由 `datasets/floordata` 1,203 帧与重命名清洗后的 `datasets/merged_raw_trim20s_step4_autolabel` 803 帧拼接而成）训练与选型后的最优架构 **ConvNeXt-Tiny + PPM-FPN (`convnext_tiny_fpn`)**（默认生产权重已归档至 `models/convnext_tiny_fpn_best.pt`，对应训练日志位于 `dev/combined_convnext_tiny_fpn_final/`），与 LiteAnyStereo V2-M 同帧并行运行。全部 4 个候选架构（`convnext_tiny_fpn`、`pvt_v2_b2_segformer`、`mobilenetv4_fpn`、`sctnet_s`）的完整对比指标、分源验证结果与复现命令见 [语义分割选型与验证记录](docs/semantic_model_research.md)。

语义分支直接处理矫正后的左图（仅执行 RGB 转换与 ImageNet 归一化），**直接输出原始 12 类语义预测结果**（默认置信度阈值 `0.30`），在 RGB 画面按类别分色叠加，为有效分割区域绘制同色底框的类别名称（忽略零碎小区域），并附底部图例。融合阶段仅将障碍物类与玻璃（`mirror`）送入避障规划，并对透明/反光玻璃利用周围非玻璃有效深度重建参考深度；3D 点云仅反投影并高亮障碍物与玻璃目标像素（不再反投影全部背景 RGB 像素）。当前 `domain_validated` 仍为 `false`。

RGB 显示为障碍物与玻璃连通区域追加 `Z=...m`：Z 是相机前向深度，而非欧氏距离或安全间距，统计同帧融合 `effective_depth_m` / `effective_valid_mask` 中的有限正值中位数。至少需要 12 个有效像素且覆盖区域的 10%，否则显示 `Z=N/A`；玻璃使用重建参考深度并标记 `(est.)`。对象区域保留原 RGB 与类别叠加，不作局部深度着色，也不显示轨迹距离刻度；轨迹首尾航点仍标注各自规划 Z，不能视为该处实测距离。

显示回归检查：`python -m unittest discover -s tests -p 'test_rgb_object_depth.py' -v`。真实录像验证使用 `python src/pipeline.py --start-frame 550 --max-frames 3 --warmup 1 --output-dir dev/verify_rgb_depth_labels --no-show`，将三路录像限定在开发目录（此项专门验证录像，因此启用录制；普通 smoke 使用 `--no-record`）。

```powershell
$py = 'D:\Documents\Project\BJTU_Under_Water_Visual_System\.venv\Scripts\python.exe'
& $py src/pipeline.py --start-frame 100 --stride 30 --max-frames 116 --warmup 10
& $py tools/merge_semantic_datasets.py --overwrite
& $py tools/semantic_depth_demo.py --config config/semantic_avoidance.yaml --output-dir dev/semantic_depth_verify --start-frame 100 --stride 30 --max-frames 116 --no-record
```

## SCTNet-S 场景适配训练

数据标注由 `config/pool_sparse_annotations.json`（提取前景障碍与非玻璃墙/池底负样本）与 `config/obstacle_glass_annotations.json`（22 帧墙面观察窗玻璃与水面反光 ignore 区域）共同合成，未标注像素保持 ignore index `255`。训练按稀疏验证 balanced 得分（mIoU 与最弱类 IoU 均值）及验证损失保存最佳检查点，再对留出帧（`2700`、`3100`、`3300`）逐帧评估：

```powershell
$project = 'D:\Documents\Project\BJTU_Under_Water_Visual_System'
$env:PYTHONPATH = (Resolve-Path src).Path
uv run --project $project --no-sync python tools/train_pool_sctnet.py --steps 800 --output dev/sctnet_obstacle_glass_new --class-weights 1,2.0,2.5 --crop-weights 0.35,0.35,0.30 --selection balanced
```

模型训练三类：`background`（非目标通用背景）、`glass`（墙面玻璃）和 `obstacle`（前景障碍物）；水面玻璃倒影与模糊边界映射为 ignore (`255`)。标注为辅助稀疏多边形，不等同于人工真值；`sparse_test_metrics.json` 只统计留出评估帧的多边形像素，且所有帧来自同一视频，不代表独立泛化性能。正式验收前保持 `domain_validated: false`。
