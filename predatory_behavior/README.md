# Predatory Behavior Light-Group Perception (`predatory_behavior`)

本目录是仿蝠鲼水下机器人捕食行为视觉感知模块的完整工程目录，目录结构对齐 `BJTU_Under_Water_Visual_System/lateral_docking`，可独立运行，也可直接并入主仓库作为子模块运行。

## Directory Structure

```text
predatory_behavior/
├── config/                  # 相机标定参数 (camera_parameters.yaml)
├── datasets/                # 保留的最新 5 个仿真训练/评估数据集及 probes/ 探测样本
├── docs/                    # 方案规划与设计文档
├── models/                  # 训练好的 YOLO 群检测权重及基础预训练权重 (yolov8n.pt)
├── outputs/                 # 运行输出 (output_data/, raw_data/, traj_data/) 与训练记录 (runs/)
├── report/                  # 技术报告 (Markdown/PDF)、插图脚本及历史演示视频 (videos/)
├── scripts/                 # 端侧启动脚本 (predatory_behavior.sh)
├── src/                     # 机器人端核心流水线 (main.py, roi_detector.py, detect.py, spot_selector.py, detector.py, solver.py, config.py, tools.py)
├── tests/                   # 单元测试与冒烟测试 (unittest / pytest)
├── tools/                   # 离线训练、指标评估、可视化及视频生成脚本
│   ├── simulator/           # Blender 水下多光点仿真数据生成与 3D 布局配置器
│   └── debug/               # 临时实验与验证脚本归档
└── videos/                  # 测试输入视频
    ├── real/                # 现实采集视频 (data_01.mp4 ~ data_08.mp4)
    └── sim/                 # 仿真测试视频 (sim_swim_3_5m.mp4)
```

## Quick Start

本工程已适配 `BJTU_Under_Water_Visual_System/.venv`（`uv` 构建，Python 3.10 / PyTorch 2.8+cu128 / Ultralytics 8.3.228 / OpenCV 4.12 / ONNX 1.20 + ONNX Runtime GPU 1.23 / NumPy 2.2）。`src/config.py` 基于包根目录（`Path(__file__).resolve().parents[1]`）动态解析默认路径，因此在当前目录或上级主仓库目录均可直接运行：

```powershell
# 使用主仓库 uv 虚拟环境在本目录内运行
& "D:\Documents\Project\BJTU_Under_Water_Visual_System\.venv\Scripts\python.exe" src/main.py

# 或放入 BJTU_Under_Water_Visual_System/ 后使用 uv 运行
uv run python predatory_behavior/src/main.py
```

- 权重文件 `models/roi_group_best.pt`（及 `roi_group_sim_only.pt`、`scalene_group_best.pt`）均已适配 `ultralytics==8.3.228`，并提供配套导出和验证的 `models/roi_group_best.onnx`（可通过 `src/config.py` 中 `ROI_MODEL_PATH` 在 `.pt` / `.onnx` / `.engine` 间切换）。
- `BJTU_Under_Water_Visual_System/.venv` 默认包含 `serial==0.0.97`（非 `pyserial`）；若需在硬件端开启 `SERIAL_ENABLED = True`，请安装 `pyserial`。

默认输入可在 `src/config.py` 中切换仿真视频（`videos/sim/sim_swim_3_5m.mp4`）、现实采集视频（`videos/real/data_01.mp4` ~ `data_08.mp4`）或实机摄像头；相机内参来自 `config/camera_parameters.yaml`（OpenCV YAML 格式）。在线识别采用 **GPU 大 ROI 粗检 → ROI 框内精细光点提取** 的两阶段架构（面向 Jetson Orin NX 尽量把算力卸载至 GPU、降低 CPU 占用）。

## Algorithm Overview

固定手性非等边三点标记物理坐标（单位：米，OpenCV 坐标系）：

```text
( 0.100, -0.300, 0.000)
(-0.245,  0.300, 0.000)
( 0.245,  0.300, 0.000)
```

- `src/roi_detector.py`：GPU 加速 YOLO 大 ROI 目标检测模块（支持 `.pt` / `.onnx` / Jetson Orin NX TensorRT `.engine` FP16，默认权重 `models/roi_group_best.pt`），自动融合重叠预测框并按 `ROI_PAD_PX` / `ROI_PAD_RATIO` 外扩为大 ROI 框，显著降低 Orin NX CPU 负载。
- `src/detect.py` & `src/spot_selector.py`：迁移自 `lateral_docking` 的传统视觉光点特征提取与聚类模块，提供 `detect_in_rois()` 仅在每个 YOLO 大 ROI 裁剪区内运行亚像素提点并还原全图坐标。
- `src/detector.py`：`GroupDetector` 串联 `ROIDetector`（YOLO GPU）→ `detect_in_rois()` → 按 ROI 独立三点拼装（加碎片兜底）及水面镜像/暗弱鬼影剔除，并在可视化画面中绘制青色 `ROI#` 大框与内部三点。
- `src/solver.py`：接收 `detector.py` 提取的亚像素三光点质心，枚举全部 6 种对应执行 P3P + LM 精化，经深度、倾角、重投影误差与时序跳变门控后输出目标系与相机系双向 6-DoF 位姿（`target_*` / `camera_*`，ZYX RPY）。
- `src/main.py`：输出 `outputs/output_data/output_*.avi`（单画面识别可视化视频，DIVX 编码，以对应目录内所有文件计数作为后缀）、`outputs/traj_data/traj_*.csv` 及 `outputs/raw_data/raw_data_*.avi`（`DEBUG=True` 时弹窗显示 `RAW | RECOGNITION` 左右对比）；已验证的基准结果保存为 `outputs/output_data/light_group_pose_report.mp4` 和 `outputs/traj_data/light_group_pose.csv`。可选串口默认关闭，开启后每帧输出 `[group_count,id,target_x,target_y,target_z,roll,pitch,yaw,azimuth,distance,valid,...]`。

## Tests & Offline Tools

```powershell
# 运行全部单元测试
python -m unittest discover -s tests -p "*.py" -v

# 采集仿真 + 实采联合 YOLO ROI 数据集
python tools/collect_roi_dataset.py --out datasets/dataset_roi_combined

# 训练 YOLO ROI 光点群检测器
python tools/train_group_detector.py --data datasets/dataset_roi_combined/data.yaml --epochs 45

# 在 Jetson Orin NX 上导出 TensorRT FP16 ROI 引擎
python tools/export_roi_model.py --weights models/roi_group_best.pt --format engine --half

# 生成 6-DoF 位姿并排报告视频
python tools/make_pose_report_video.py --src datasets/dataset_arc_45_130_approach
```

仿真数据生成与 3D 布局编辑器用法参见 [tools/simulator/README.md](tools/simulator/README.md)。
