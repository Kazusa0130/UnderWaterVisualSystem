MODEL_PATH = "./lateral_docking/models/best_0813.pt"
VIDEO_PATH = "./lateral_docking/videos/2026_1204/raw_data_1.avi"
# VIDEO_PATH = "./lateral_docking/videos/2026_1019/data0.avi"# VIDEO_PATH = 0
# VIDEO_PATH = 0
CONFIG_PATH = "./lateral_docking/config/stereo_camera_npu_1019/camera_parameters.yaml"
SAVE_PATH = "./lateral_docking/outputs/"

DEBUG = True
SAVE_OUTPUT = True


SERIAL_PORT = '/dev/ttyTHS1'
SERIAL_BAUD = 115200
SERIAL_ENABLED = False  # True: 启用串口输出；False: 禁用（开发环境建议关闭）

FLIP = 1 # 传感器安装带来的倒置问题

# YOLO 类别 ID 配置
YOLO_CORNER_CLASS_ID = 0   # 四个角点的类别 ID
YOLO_CENTER_CLASS_ID = 1   # 中心光点的类别 ID

# ---------------------------------------------------------------------------
# 光点特征提取（detect.py）与镜像点剔除
# ---------------------------------------------------------------------------
# 水面/墙面会把目标 LED 阵列反射成第二组光点（倒影位于真实目标上方，即图像 y 更小）。
MIRROR_MODULE = 1  # 0: 不剔除镜像点, 1: 剔除镜像点（保留图像最下方的一组光点，与原 sort_points_ 规则一致）
SPOT_MAX_CANDIDATES = 6          # 参与五点假设搜索的最大候选光点数（每多一个点，PnP 次数约增加 4~5 倍）
SPOT_CLUSTER_EDGE_FACTOR = 2.5   # 光点分组：最小生成树中长于 (该倍数 x 中位边长) 的连线视为组间距离
SPOT_CLUSTER_MIN_EDGE_PX = 15.0  # 光点分组：切分阈值下限（像素）
SPOT_MIN_AREA_RATIO = 0.1        # 候选点数超过上限时，低于主光点中位面积该比例的微弱反光点优先剔除
SPOT_MIN_GROUP_AREA_RATIO = 0.25 # 多组光点并存时，中位面积低于最强组该比例的暗弱鬼影组（如侧墙反光）予以忽略
MIRROR_MAX_ABS_ROLL_DEG = 90.0   # 五点解的 |roll| 超过该值视为倒影（目标上下颠倒）而丢弃；None 表示不检查

# ---------------------------------------------------------------------------
# 角点几何校验（论文 4.3 节：SVM 替换为几何约束）
# ---------------------------------------------------------------------------
GEOMETRY_REJECT_INVALID = True       # 校验失败时是否拒绝该帧检测
GEOMETRY_MIN_AREA_PX2 = 100.0        # 最小四边形面积（px^2）
GEOMETRY_MAX_ASPECT_RATIO = 5.0      # 最大宽高比
GEOMETRY_MIN_ANGLE_DEG = 30.0        # 最小内角（度）

# ---------------------------------------------------------------------------
# PnP 物理门限
# ---------------------------------------------------------------------------
PNP_MIN_DEPTH_M = 0.4                # 最小有效深度（m）
PNP_MAX_RANGE_M = 50.0               # 最大有效距离（m）

# 轨迹可视化配置 (用于 visualize_traj.py 脚本)
# 实时3D可视化已移除，使用 visualize_traj.py 进行离线可视化
OBJ_LENGTH = 0.60  # m - 目标长度（用于可视化）
OBJ_WIDTH = 0.46   # m - 目标宽度（用于可视化）

# 实时位姿可视化总开关（仅 matplotlib 后端）
ENABLE_LIVE_VIZ = False  # True: 启用实时位姿窗口；False: 禁用（开发环境建议关闭）
LIVE_VIZ_BACKEND = "matplotlib"  # 已移除 Open3D，仅支持 "matplotlib"
LIVE_VIZ_FPS = 15  # 可视化窗口目标刷新率

# ---------------------------------------------------------------------------
# 多假设 PnP 参数（论文 5.2 节：多组 P3P 解过滤）
# ---------------------------------------------------------------------------
MULTIHYPOTHESIS_4P = True        # 4 点模式启用多假设 PnP（枚举 3 点子集 + 完整 4 点）
REPROJ_ERROR_THRESHOLD = 50.0    # 像素，重投影误差超过此阈值判为无效解（放宽以适应检测噪声）


# ---------------------------------------------------------------------------
# 远/近两层输出（near_range.py）：每帧只调用一次 detect.py，两层共用其光点
# ---------------------------------------------------------------------------
# 远处（mode = 0）：五点 PnP 搜索，输出相机在目标坐标系 O 下的位姿 [x, y, z, roll, pitch, yaw]（米、度）。
#   只有 4 个光点时不再解 4 点 PnP：光点没有类别，4 个点常是"3 个角点 + 中心灯"，按 4 角点解出的位姿是错的。
# 近处（mode = 1）：逐帧由两个门控决定，两者都满足才输出近处结果，否则该帧照常走远处：
#   1. 五点门控：本帧五点 PnP 没有解出，且之前已连续 LOST_FRAMES_BEFORE_NEAR 帧没有解出；
#      只要某帧五点解出，该帧就输出五点位姿（mode = 0）。
#   2. 距离门控：最近一个被采纳的五点解距离（O 系 Z）小于 CLOSE_DISTANCE_THRESHOLD_M。
#      采纳条件：重投影误差不超过 CLOSE_POSE_MAX_REPROJ_PX，且距离与上一个这样的解相差不超过 CLOSE_POSE_MAX_JUMP（相对值），
#      以剔除反光/池灯较多时偶发的跳变错误解。
#   近处跟踪图像中心处的光点，输出 [dx, dy, z, 0, 0, 0]：
#     dx, dy = 光点坐标 - 图像中心，单位像素（x 向右、y 向下为正）
#     z      = sqrt(K / 光点面积)，单位米；光点面积为 detect.py 的亮核像素数
#   mode 可能逐帧在 0、1 之间切换，下位机按 mode 区分单位（0：米/度，1：像素/米）。
CLOSE_DISTANCE_THRESHOLD_M = 1.0     # 距离门控（m）：最近一个被采纳的五点解距离小于此值时打开
CLOSE_POSE_MAX_JUMP = 0.3            # 被采纳的五点解与上一个相比距离的最大相对变化（0.3 = 30%）
CLOSE_POSE_MAX_REPROJ_PX = 10.0      # 被采纳的五点解的最大重投影误差（px），误差大的多是错误对应
LOST_FRAMES_BEFORE_NEAR = 5          # 五点门控：连续多少帧没有五点解后（从下一帧起）才输出近处结果
NEAR_TRACK_GATE_PX = 25.0            # 被跟踪光点相邻两帧的最大位移（px）；超出则重新取最靠近图像中心的光点
NEAR_AREA_RATIO = None               # 上式中的 K（px*m^2）；None：取最近一个被采纳的近处五点解上被跟踪光点的 面积 x z^2

ENABLE_TRACK_MODE_COLUMN = False     # CSV 是否附加 mode 列（0 = 五点位姿，1 = 近处；近处行的 x/y 为像素）


