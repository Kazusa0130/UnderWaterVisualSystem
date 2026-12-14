"""项目全局用户超参数配置（全相对路径，支持任意工作目录与跨机器迁移）。

说明：
- 本文件中的所有路径默认均采用**相对本子项目根目录（obstacle_avoidance/）的相对路径**，
  不使用硬编码绝对路径；无论项目独立存放还是放入 ``BJTU_Under_Water_Visual_System/obstacle_avoidance/``，
  也无论从哪个工作目录执行 ``python .../src/pipeline.py``，均通过 ``PROJECT_ROOT`` 自动精确定位。
- 用户可直接修改以下常量切换输入视频、输出目录、模型权重和推理超参数；
  命令行显式传入的参数（如 ``--video``、``--model``）优先级高于本文件默认值。
"""

from __future__ import annotations

from pathlib import Path


# 动态定位当前子项目根目录（obstacle_avoidance/），不硬编码绝对路径、不依赖当前工作目录 (CWD)
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]


# =============================================================================
# 1. 目录与输出路径（均为相对 PROJECT_ROOT 的相对路径）
# =============================================================================
OUTPUT_DIR: str = "outputs"          # 主体流水线正式输出根目录（raw_data/、output_data/、reproject_data/）
RAW_DATA_SUBDIR: str = "raw_data"    # 原始双目输入视频存放子目录
OUTPUT_DATA_SUBDIR: str = "output_data"  # RGB + 语义叠加与轨迹视频子目录
REPROJECT_DATA_SUBDIR: str = "reproject_data"  # 3D 反投影点云与轨迹视频子目录
DEV_DIR: str = "dev"                 # 开发实验、训练过程、冒烟验证与中间产物根目录


# =============================================================================
# 2. 输入视频与数据集路径（相对 PROJECT_ROOT）
# =============================================================================
VIDEO_PATH: str = "videos/merged_raw.avi"

COMBINED_DATASET_DIR: str = "datasets/underwater_seg_combined"
FLOORDATA_DATASET_DIR: str = "datasets/floordata"
MERGED_RAW_AUTOLABEL_DIR: str = "datasets/merged_raw_trim20s_step4_autolabel/labelme"


# =============================================================================
# 3. YAML 配置文件路径（相对 PROJECT_ROOT）
# =============================================================================
REPLAY_CONFIG_PATH: str = "config/replay_avoidance.yaml"
SEMANTIC_CONFIG_PATH: str = "config/semantic_avoidance.yaml"


# =============================================================================
# 4. 模型权重路径与推理设备（相对 PROJECT_ROOT）
# =============================================================================
# 生产语义分割权重放在 models/ 下（与主体项目 lateral_docking/models、swarm_following/models 对齐）
SEMANTIC_MODEL_PATH: str = "models/convnext_tiny_fpn_best.pt"
SEMANTIC_ARCHITECTURE: str = "convnext_tiny_fpn"

# SCTNet-S 预训练权重路径（仅训练/使用 sctnet_s 时需要）
SCTNET_ADE_WEIGHTS_PATH: str = "models/sctnet_s_ade.pth"

# 主体双目深度模型 LiteAnyStereo V2-M 源码与权重（为 None 时自动从本地缓存 / HF_ENDPOINT 加载 LAS2_M.pth）
LITEANYSTEREO_REPO_DIR: str = "src/third_party/liteanystereo_src"
LITEANYSTEREO_CHECKPOINT_PATH: str | None = None
LITEANYSTEREO_VERSION: str = "las2"
LITEANYSTEREO_MODEL_SIZE: str = "m"

DEVICE: str = "cuda:0"
USE_HALF: bool = True
HF_ENDPOINT: str = "https://hf-mirror.com"


# =============================================================================
# 5. 语义融合、避障规划与自动录像运行超参数
# =============================================================================
CONFIDENCE_THRESHOLD: float = 0.30
MIN_COMPONENT_PIXELS: int = 64
DETECTION_CLASSES: tuple[str, ...] = (
    "mirror",
    "door",
    "coral",
    "mountain",
    "circle",
    "硅胶样机",
    "产品样机",
)
GLASS_CLASSES: tuple[str, ...] = ("mirror",)
DOMAIN_VALIDATED: bool = False

# 默认回放/执行参数（python pipeline.py 无参数运行时生效）
START_FRAME: int = 0
MAX_FRAMES: int = 0                  # 0 表示处理至视频末尾全部帧
FRAME_STRIDE: int = 1
WARMUP_FRAMES: int = 5
SHOW_PREVIEW: bool = False           # True 时弹出 OpenCV 实时 RGB 预览窗口（按 q 退出）
WINDOW_NAME: str = "Underwater Obstacle Avoidance Pipeline"

# 3D 航点避障核心超参数
ROBOT_RADIUS_M: float = 0.22
SEMANTIC_MARGIN_M: float = 0.14
WAYPOINT_LOOKAHEAD_M: float = 2.2
MAX_HEADING_DEG: float = 32.0
NUM_WAYPOINTS: int = 5

# 3D 点云反投影可视化核心超参数
POINTCLOUD_MIN_DEPTH_M: float = 0.20
POINTCLOUD_MAX_DEPTH_M: float = 4.50
POINTCLOUD_COLOR_MODE: str = "rgb"
POINTCLOUD_ONLY_SEMANTIC_TARGETS: bool = True
POINTCLOUD_HIGHLIGHT_GLASS: bool = True
POINTCLOUD_GLASS_COLOR_BGR: tuple[int, int, int] = (220, 85, 215)

# 主体流水线自动录像配置（原始双目、RGB 结果与 3D 点云共用运行编号）
RECORDING_ENABLED: bool = True
RECORDING_CODEC: str = "h264"
RECORDING_EXTENSION: str = ".mp4"
RECORDING_INDEX_WIDTH: int = 3
RECORDING_SYNC_PAIR_INDEX: bool = True
DEFAULT_FPS: float = 5.0


def resolve_project_path(path: Path | str) -> Path:
    """将相对路径按本子项目根目录 PROJECT_ROOT 解析为实际可用路径；若本身为绝对路径则直接返回。"""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else (PROJECT_ROOT / candidate)
