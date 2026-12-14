from pathlib import Path

# 锚定到项目根目录（src/ 的上一级），保证任意 CWD 下路径都可解析
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
BASE_DIR = str(PROJECT_ROOT) + "/"


def resolve_project_path(path: Path | str) -> Path:
    """将相对路径按本项目根目录 PROJECT_ROOT 解析为实际可用路径；若本身为绝对路径则直接返回。"""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else (PROJECT_ROOT / candidate)

# ---- 主线检测：YOLO11s manta ----
DETECTOR_BACKEND = "yolo11"
BACKEND_WEIGHTS = {"yolo11": str(PROJECT_ROOT / "models/yolo11s_manta.pt")}
DETECT_IMGSZ = 640
BACKEND_IMGSZ = {}
WEIGHTS_PATH = BACKEND_WEIGHTS[DETECTOR_BACKEND]

# ---- 低分救援距离门（修复③：謵杀 242px 漂移捕获，不动 ReID）----
# 低分检出（conf < CONF_MAX）若距上一帧所有轨迹均超过 MAX_DIST_PX，则丢弃——
# 它只可能被低分救援段远距离捕获；高分检出不受限（新目标合法新生不受影响）。
RESCUE_GATE_ENABLED = True
RESCUE_GATE_MAX_DIST_PX = 150.0    # 低分检出到最近轨迹的距离上限
RESCUE_GATE_CONF_MAX = 0.5         # 低分阈值：conf 低于此才受距离门约束

CAMERA_YAML = str(BASE_DIR + "config/stereo_camera_npu/camera_parameters.yaml")

# ---- 输入模式（INPUT_MODE 开关） ----
# "following_data1" = 旧并排片（默认沿用）：CAMERA_INDEX 为 1280x480 左右并排双目，
#                     pipeline 旧预处理 resize(W*2,H)→拆左右→cv2.flip(-1)，行为零变化；
# "stereo_new"      = 新双目独立文件：CAMERA_INDEX_LEFT/RIGHT 为 640x480@30fps 正立
#                     左右目，直读（不 resize 不拆半不翻转，与 bench raw 预设/detect
#                     评测口径一致；立体矫正因新相机与 config 两套标定匹配未确认而
#                     不套用，深度可靠性由 src/probe_depth_stereo_new.py 量化结论决定）。
INPUT_MODE = "stereo_new"
CAMERA_INDEX_LEFT = str(BASE_DIR + "videos/left.mp4v")
CAMERA_INDEX_RIGHT = str(BASE_DIR + "videos/right.mp4v")

CAMERA_INDEX = str(BASE_DIR + "videos/following_data1.mp4")
WIDTH = 640
HEIGHT = 480
FPS = 20
CONF = 0.7
MAX_DEPTH = 7000.0
MAX_AXIS = 5000.0
SERIAL_PORT = "/dev/ttyTHS0"
SERIAL_BAUD = 115200
SERIAL_ENABLED = False
SEND_ON_EMPTY = True
SHOW_FPS = True
SHOW_IMSHOW = True

BLACK_LOWER = (0, 0, 0)
BLACK_UPPER = (128, 128, 128)

YELLOW_LOWER = (20, 80, 80)
YELLOW_UPPER = (40, 255, 255)
RED_LOWER_1 = (0, 80, 80)
RED_UPPER_1 = (10, 255, 255)
RED_LOWER_2 = (170, 80, 80)
RED_UPPER_2 = (180, 255, 255)
MIN_ROI_SIZE = 2
MIN_COLOR_AREA = 200
SHOW_MASK = True
MASK_ALPHA = 0.1

# ---- 双目深度并行模块（拷贝自 obstacle_avoidance/src/depth/：LiteAnyStereo V2-M 主体） ----
# 结构：与目标检测+追踪全链路同帧并行执行（独立工作线程 + 独立 CUDA stream），
# 追踪结束后按最终识别/追踪目标框在稠密深度图上估计深度 Z 与三维欧氏距离 D，并输出可视化。
DEPTH_ENABLED = True
# True=后台线程（含独立 CUDA stream）与检测/追踪并行；False=主循环同步计算
DEPTH_PARALLEL = True
# 深度估计后端：
#   "liteanystereo" = 拷贝自 obstacle_avoidance 的 LiteAnyStereo V2-M (LAS2-M) 深度学习双目估计（默认）；
DEPTH_BACKEND = "liteanystereo"
# LiteAnyStereo V2 源码与推理参数（供 src/depth/liteanystereo.py 直接读取）
LITEANYSTEREO_REPO_DIR: str = "src/third_party/liteanystereo_src"
LITEANYSTEREO_CHECKPOINT_PATH: str | None = None
LITEANYSTEREO_VERSION: str = "las2"
LITEANYSTEREO_MODEL_SIZE: str = "m"
LITEANYSTEREO_MAX_DISP: int = 192
LITEANYSTEREO_SHIFT_PX: int = 24
LITEANYSTEREO_DEVICE: str = "auto"      # "auto" / "cuda" / "cuda:0" / "cpu"
LITEANYSTEREO_PRECISION: str = "fp16"   # "fp16" / "bf16" / "fp32"（CPU 自动回退 fp32）
HF_ENDPOINT: str = "https://hf-mirror.com"

# 标定/对齐剖面：
#   - "raw_affine"（stereo_new 默认）：保持左目原图坐标 1:1 对齐（与 YOLO/追踪框像素零错位），
#     右目通过标定仿射矩阵 DEPTH_RIGHT_AFFINE 做亚像素垂直对齐（中位残差 ~0.49px）；
#   - "rectified"（following_data1 自动选用）：输入左右目已由 StereoFrameSource 立体矫正；
#   - "npu_rect_dyshift" / "npu_rect" / "itr_rect" / "itr_rect_dyshift" / "raw"：兼容旧剖面。
DEPTH_PROFILE = "raw_affine"
# stereo_new (videos/left.mp4v + right.mp4v) 实测右目→左目行对齐仿射矩阵（2515 内点中位残差 0.49px）
DEPTH_RIGHT_AFFINE = (
    (1.0, 0.0, 0.0),
    (0.001246, 0.998988, 29.41611),
)
DEPTH_DISPARITY_OFFSET_PX = 0.0
DEPTH_RIGHT_DY_PX = 58        # npu_rect_dyshift 剖面下的经验垂直对齐量
# 目标框前景核心采样比例（取框中心 60% 子区降低水体背景污染，不足时回退整框）
DEPTH_BOX_CORE_FRAC = 0.60
DEPTH_MIN_VALID_RATIO = 0.25  # 框内有效视差像素占比门槛（低于此值深度判无效）
DEPTH_MIN_VALID_PIXELS = 20   # 框内有效视差像素数下限
# 尺度是否经过真值/棋盘格验证：置 False 时串口默认不下发深度控制量（DEPTH_GATE_SERIAL）
DEPTH_SCALE_VERIFIED = False
DEPTH_GATE_SERIAL = True      # True：深度未验证或本帧无效时，串口不发该目标控制量
DEPTH_MAX_MM = MAX_DEPTH      # 深度量程上界（mm），超界判无效（复用 MAX_DEPTH=7000）

# ---- 深度与目标距离输出可视化开关（src/depth_visualizer.py） ----
DEPTH_VIS_ENABLED = True
DEPTH_VIS_SIDE_BY_SIDE = True     # True=左屏追踪+目标深度/距离标注、右屏稠密深度伪彩图+目标投影
DEPTH_VIS_MAX_M = 4.0             # 伪彩深度图显示量程上限（m）
DEPTH_VIS_SHOW_COLORBAR = True    # 右屏底部绘制深度色阶标尺

WINDOW_NAME = "YOLO11 + HybridSORT + LAS2-M"

# ---- 检测（predictor 模式）与跟踪 ----
DEVICE = "cuda"  # YOLO 检测推理设备："cuda" / "cpu"
# predictor 端低阈值：低分框仅供跟踪器二次关联救援已有轨迹，不新建轨迹
CONF_DET = 0.25

# ---- track 模块（多目标跟踪）参数：唯一来源 ----
# 生产默认追踪器 hybridsort（boxmot 25.0.0 HybridSort）。运行依赖：主环境 python 无
# boxmot，必须用 track/envs/mot venv 解释器运行（src/main.py / src/run_effect_video.py）；
# 该 venv 以 --system-site-packages 继承主环境 torch/ultralytics/opencv，ReID 权重
# osnet_x0_25_msmt17.pt 已随包部署。主线仅保留 HybridSORT。
# 口径与逐项实测见 README_TRACK_TUNE.md §7（2026-11-04 二轮参数扫描）：
# 通用三项经 create_tracker(...) 显式传入，hybridsort 专有三项在 track/adapters.py 读取本文件。
TRACKER_NAME = "hybridsort"
# 轨迹丢失多少帧后移除（30fps≈3s）。实测 max_age=60 → mean_ids 8.67→9.67（碎片化）；
# 120 → 8.33 但会加剧 coasting 幽灵轨迹存活（见 report_diag_id_switch.md §7.3），故保留 90。
TRACK_MAX_AGE = 90
# 轨迹连续命中多少帧后才输出（过滤误检）。3→5：与 inertia=0.15 配合时 id 切换 0.149→0.075/100帧，
# mean_ids 不变（8.67→8.67），代价是个别极短轨迹（short_ids 0→0.33）。
TRACK_MIN_HITS = 5
# 关联相似度门（HybridSORT 的 iou_threshold）；0.4 实测 mean_ids 8.67→9.0。
TRACK_IOU_THRESH = 0.3
# hybridsort 专有：关联几何（iou/giou/diou/ciou）；ciou 实测 mean_ids 9.0，劣于 diou 的 8.67。
TRACK_HYBRIDSORT_ASSO_FUNC = "diou"
# hybridsort 专有：运动一致性权重（关联代价里四角点速度方向一致性的权重）。
# 0.074→0.15：id 切换减半、mean_ids 不变；再往上（≥1.0）按算法语义会过度依赖运动预测、
# 机动目标易跟丢，本轮未实测故未采纳。
TRACK_HYBRIDSORT_INERTIA = 0.15
# hybridsort 专有：高分/低分切分阈值 + 新轨迹诞生门（≥此值才进第一段关联并可新建轨迹）。
# 0.386 为 2026-11-03 调优值；0.45 实测 mean_ids 8.67→9.0（新目标建立变慢）。
TRACK_HYBRIDSORT_DET_THRESH = 0.386
# 外观（ReID）推理设备：0=第一块 GPU（三段子集 67.9→44.0 ms/帧、全量 15 段 61.4→41.5，
# 全部检测/跟踪指标逐项不变；注意本环境须传整数 0，传字符串 "cuda" 会被 ultralytics
# 写进 CUDA_VISIBLE_DEVICES 而报 Invalid CUDA device）。"cpu"=纯 CPU；CUDA 不可用时
# track/adapters.py 自动回落 cpu。
TRACK_REID_DEVICE = 0

# ---- 轨迹级倒影运动识别（src/motion_mirror_recognizer.py，已并入主算法 pipeline.py） ----
# 两种 INPUT_MODE 都适用：following_data1 的 flip/拆半只改坐标符号，
# "vx 同向、vy 反向" 的镜像约束不变。
TRACK_MOTION_GUARD_ENABLED = True
TRACK_MOTION_GUARD_WINDOW_S = 0.75
TRACK_MOTION_GUARD_PAIR_SCORE_MIN = 0.68
TRACK_MOTION_GUARD_POSITION_WEIGHT = 0.30
TRACK_MOTION_GUARD_VELOCITY_WEIGHT = 0.20
TRACK_MOTION_GUARD_RELEASE_SCORE_MIN = 0.55
TRACK_MOTION_GUARD_RELEASE_HOLD_S = 0.30
# 生产策略：倒影轨迹不下发串口控制量（跟随载体不能去追水面镜像），
# 但仍在画面里标注（Mirror: id<原像>）并保留在 tracker 输出中。
TRACK_MOTION_GUARD_SERIAL_GATE = True
# True = 已识别的倒影轨迹从本帧输出中移除（下游完全看不到）；默认 False，
# 保持"识别-标注-门控"的保守策略，避免误判时直接丢真目标。
TRACK_MOTION_GUARD_SUPPRESS = False

# ---- 轨迹倒影可视化子模块（src/motion_mirror_visualizer.py） ----
# 可视化只消费 tracker 输出和倒影角色映射，不参与识别、过滤或串口决策。
TRACK_MOTION_VISUALIZATION_ENABLED = True
TRACK_MOTION_VISUALIZATION_TRAIL_S = 0.8
TRACK_MOTION_VISUALIZATION_TRAILS = True
TRACK_MOTION_VISUALIZATION_LABELS = True
TRACK_MOTION_VISUALIZATION_BOXES = True

SAVE_PATH = BASE_DIR + "outputs/"
SAVE_OUTPUT = True
SAVE_RAW_VIDEO = True
SAVE_OUTPUT_VIDEO = True
SAVE_SERIAL_LOG = True
