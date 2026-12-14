# -*- coding: utf-8 -*-
"""Runtime configuration for the robot-ready light-group pipeline."""
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parents[1]

# VIDEO_PATH = str(_PKG_ROOT / "videos" / "sim" / "sim_swim_3_5m.mp4")
VIDEO_PATH = str(_PKG_ROOT / "videos" / "real" / "data_02.mp4")
CONFIG_PATH = str(_PKG_ROOT / "config" / "camera_parameters.yaml")
SAVE_PATH = str(_PKG_ROOT / "outputs")

DEBUG = True  # True: 使用 cv2.imshow 实时显示 RGB 原图 + 可视化输出拼接画面；False: 关闭窗口
SAVE_OUTPUT = True
FLIP = 0

CAMERA_FX = 457.01
CAMERA_FY = 457.01
CAMERA_CX = 320.0
CAMERA_CY = 240.0

# ---------------------------------------------------------------------------
# GPU 加速 YOLO 大 ROI 目标检测（roi_detector.py -> detect.detect_in_rois）
# ---------------------------------------------------------------------------
# 先在 GPU 上用 YOLO（支持 .pt / .onnx / Orin NX TensorRT .engine）划出各三点集群的大 ROI 框，
# 再仅对 ROI 裁剪区运行 detect.py 亚像素提点，显著降低 CPU 占用并隔离多群目标。
ROI_ENABLED = True                # True: 启用 YOLO 大 ROI 粗检 + 框内精细提点；False: 全图直接提点
ROI_DEVICE = "cuda"               # "cuda" 或 "cpu"（CUDA 不可用时自动回退）
ROI_MODEL_PATH = str(_PKG_ROOT / "models" / "roi_group_best.pt")  # 支持 .pt / .onnx / .engine (TensorRT)
ROI_CONF = 0.30                   # YOLO ROI 检测置信度阈值
ROI_IOU = 0.50                    # YOLO NMS IoU 阈值
ROI_IMGSZ = 640                   # YOLO 输入尺寸
ROI_HALF = True                   # CUDA 上启用 FP16 推理（Orin NX 强烈建议开启）
ROI_PAD_PX = 4                    # 紧致 ROI 框四周固定留边（YOLO 已按三点外接框+5~10px 训练）
ROI_PAD_RATIO = 0.02              # 紧致 ROI 框按宽高比例微调外扩
ROI_MERGE_GAP_PX = 4              # 相邻/重叠预测框预融合间距阈值（像素）
ROI_MAX_BOXES = 12                # 单帧最多保留的 ROI 框数量

# ---------------------------------------------------------------------------
# 光点特征提取（detect.py）与镜像点剔除（迁移自 lateral_docking）
# ---------------------------------------------------------------------------
MAX_GROUPS = 8
MIRROR_MODULE = 1                 # 0: 不剔除镜像点, 1: 剔除水面/墙面镜像点与暗弱鬼影群
SPOT_MAX_CANDIDATES = 12          # 单个聚类内参与三点群拼装的最大候选光点数
SPOT_CLUSTER_EDGE_FACTOR = 2.5    # 光点分组：MST 中长于 (该倍数 × 中位边长) 的连线视为组间距离
SPOT_CLUSTER_MIN_EDGE_PX = 15.0   # 光点分组：切分阈值下限（像素）
SPOT_MIN_AREA_RATIO = 0.1         # 候选点数超过上限时，低于主光点中位面积该比例的微弱反光点优先剔除
SPOT_MIN_GROUP_AREA_RATIO = 0.25  # 多组光点并存时，中位面积低于最强组该比例的暗弱鬼影组予以忽略
SPOT_MAX_EDGE_COST = 0.65         # 非等边三点标记边长比残差上限
# detect.py 门控参数（默认对齐 lateral_docking，适度放宽以兼顾紧邻池窗光点与远端仿真帧）
SPOT_MIN_GREEN_SHARE = 0.75       # 边缘绿色占比下限（lateral_docking 默认 0.90）
SPOT_MAX_BG_RATIO = 0.15          # 非饱和点背景环亮度比上限（lateral_docking 默认 0.08）
SPOT_MAX_ELONG = 4.0              # 未分裂光核长短轴比上限（lateral_docking 默认 3.0）

# Object coordinates of the three-spot marker in metres (OpenCV: X right, Y down).
# Ordered counter-clockwise around the centroid starting from the top spot M0:
#   M0 = top-right, M1 = bottom-left, M2 = bottom-right.
MARKER_OBJECT_POINTS = (
    ( 0.100, -0.300, 0.000),
    (-0.245,  0.300, 0.000),
    ( 0.245,  0.300, 0.000),
)
MARKER_WIDTH_M = 0.490  # retained for compatibility with older callers
SPOTS_PER_GROUP = 3
LABEL_PAD_PX = 8.0

DIST_MIN_M = 0.25
DIST_MAX_M = 8.0
TEMPORAL_JUMP_GUARD_M = 0.6

# P3P acceptance gates.  They are deliberately configuration values so the
# same code can be tuned for the real camera without changing the solver.
POSE_REPROJ_MAX_PX = 0.5
POSE_MAX_TILT_DEG = 88.0
POSE_MAX_JUMP_M = 0.6
POSE_MAX_ROT_JUMP_DEG = 45.0
POSE_REACQUIRE_FRAMES = 5
POSE_MIN_DEPTH_M = 0.25
POSE_MAX_DEPTH_M = 8.0
POSE_AXIS_LENGTH_M = 0.20

SERIAL_PORT = "/dev/ttyTHS1"
SERIAL_BAUD = 115200
SERIAL_ENABLED = False
