# Blender 水下多光点仿真数据生成

支持两个平台（同一脚本，自动兼容 4.5 / 5.2 API 差异）：

- Windows 本机 Blender 5.2.2 LTS：`D:\App\Blender\blender.exe`（推荐，Eevee 走 RTX GPU，约 0.5s/帧）
- WSL 便携版 Blender 4.5.9 LTS：`~/tools/blender-4.5.9-linux-x64/blender`（备用）

## 用法

Windows 版（WSL 终端里调用，注意脚本和输出路径用 Windows 格式）：

```bash
cd /mnt/d/App/Blender
./blender.exe -b -P "D:\Documents\Project\predatory_behavior\tools\simulator\blender_lightspot_gen.py" -- \
    --n 100 --out "D:\Documents\Project\predatory_behavior\datasets\dataset_sim" \
    --res 640 --spots-min 2 --spots-max 8 --seed 0
```

或在 Windows 的 cmd / PowerShell 里：

```cmd
D:\App\Blender\blender.exe -b -P D:\Documents\Project\predatory_behavior\tools\simulator\blender_lightspot_gen.py -- --n 100 --out D:\Documents\Project\predatory_behavior\datasets\dataset_sim --res 640 --spots-min 2 --spots-max 8 --seed 0
```

WSL 备用版：

```bash
cd tools/simulator
~/tools/blender-4.5.9-linux-x64/blender -b -P blender_lightspot_gen.py -- \
    --n 100 --out ../../datasets/dataset_sim --res 640 --spots-min 2 --spots-max 8 --seed 0
```

输出 YOLO 数据集结构：

```
dataset_sim/
  images/000000.png ...
  labels/000000.txt ...   # 每行: 0 cx cy w h  (归一化)
```

## 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--n` | 8 | 渲染帧数 |
| `--res` | 640 | 图像边长（正方形） |
| `--spots-min/max` | 2 / 8 | 每帧光点数量范围 |
| `--samples` | 64 | Cycles 采样数（仅 `--engine CYCLES` 时有效） |
| `--engine` | BLENDER_EEVEE | Eevee 快；Cycles 更真实但慢 |
| `--seed` | 0 | 随机种子，可复现 |

## 场景说明

- 相机位于 y=0 朝 +Y 拍摄，24mm 广角，带逐帧小幅俯仰/偏航扰动
- 水体为大立方体 Principled Volume（吸收+前向散射，蓝绿色调），密度逐帧随机 0.01~0.06 模拟浊度
- 光点为自发光球体（5 种颜色，半径 0.04~0.18m，强度 30~300），光晕由体积散射自然形成
- 标签 = 光点球心投影坐标，包围盒按几何半径 ×2 扩展以覆盖光晕；完全出画的光点不标注

## 已知事项

- Blender 5.x 中 Eevee 引擎标识为 `BLENDER_EEVEE`，4.2~4.5 为 `BLENDER_EEVEE_NEXT`，脚本两者都支持
- WSL 便携版无头运行时开头的 `EGL Error (0x3009)` 可忽略，不影响渲染结果
- WSL 版首帧有 ~30s 着色器编译开销，后续帧约 10s/帧（320px）；Windows 版走 GPU，3 帧总计约 30s（含启动）

## 非等边三点标记（当前默认）

当前默认光点群已切换为非等边三点标记（用户坐标，y 向下）：右上 (0.100, -0.300)、左下 (-0.245, 0.300)、右下 (0.245, 0.300)，即 0.490m 宽 x 0.6m 高的手性三角形（三边 0.490/0.617/0.692m 互异，P3P 无对称歧义）。几何由 marker_group_verts(center, tilt, spin, scale) 生成：模板 x 面内自转(spin) x 平面旋转(tilt) + 缩放(scale，默认 1.0 = 物理尺寸)；旧配置的 side 字段自动映射为 scale。场景配置见 groups_config_scalene.json（spin_deg=0 为正立标准构型）。另：3D 配置器 config_editor.html 预览仍为等边三角形，待后续更新。

## 光点群（等边三角形编队）靠近仿真：`blender_triangle_approach.py`

针对"相机匀速靠近光点群"的数据采集场景：

- 3 个及以上光点群（`--groups`，默认 3），相邻群中心间距 1.5m（`--group-spacing`），从左到右排开；每群 3 个绿色自发光点，三点共面构成等边三角形（`--side` 边长=群内光点间距，默认 0.5m，平面法向大致朝相机、带随机小倾角）
- 主视相机从距光点群参考面 5m 处（`--dist-start`）以 0.2m/s（`--speed`）匀速靠近至 2m（`--dist-end`）停下，全程 15s，30fps 共 451 帧
- 相机带垂直抖动 + 左右晃动：垂直方向是 3 个随机分量（频率从 0.5~1.2 / 1.6~2.6 / 3.2~4.5Hz 三个分带各抽一个，幅度 0.03~0.08m、相位随机，种子可复现）叠加 ±0.02m 逐帧噪声，轨迹非周期化；左右方向为 1.3Hz / 0.06m 正弦 + 噪声（`--shake-amp-x` / `--shake-freq-x`）；轨迹打关键帧后开 Eevee 运动模糊（快门 1 帧），光点形成随瞬时速度方向变化的模糊拖尾
- 每帧输出 YOLO 标签（每个光点一行），`meta.json` 记录群布局真值

```cmd
D:\App\Blender\blender.exe -b -P D:\Documents\Project\predatory_behavior\tools\simulator\blender_triangle_approach.py -- --out D:\Documents\Project\predatory_behavior\datasets\dataset_triangle_approach --res 640 --fps 30 --groups 3 --seed 0
```

### 用 config 文件指定光点群布局（xyz + rpy）

不给 `--config` 时群布局由脚本程序化生成（`--groups` / `--group-spacing` / `--side` + seed 随机倾角）。给定时从 JSON 逐群实例化，位置朝向完全显式可控：

```cmd
D:\App\Blender\blender.exe -b -P D:\Documents\Project\predatory_behavior\tools\simulator\blender_triangle_approach.py -- --out <输出目录> --res 640 --fps 30 --config D:\Documents\Project\predatory_behavior\tools\simulator\groups_config.example.json
```

配置格式（见 `groups_config.example.json` / `groups_config.editor_test.json`）：

- 坐标约定：世界系 y≈0 是 5m 参考面（相机从 y=-5 走到 y=-2，朝 +Y 看），群中心 y 建议保持在 ±0.5m 内
- 每群字段：`center: [x, y, z]`（米），`rpy_deg: [roll, pitch, yaw]`（欧拉角 XYZ，度）；`(90, 0, 0)` 时三角形平面正对相机；`spin_deg` 为面内自转（度，默认 0，不改变法向）
- `defaults` 里的 `side`（三角形边长）/ `spot_radius` / `color`（RGB 0~1）/ `strength`（发光强度）可被每群单独覆盖
- 群数量至少 3；解析后的布局真值（含每群三点世界坐标）会写入输出目录的 `meta.json`

### 可视化配置器 `config_editor.html`

单文件零依赖，浏览器直接打开即可。3D 界面，10m×10m×5m 长方体，ROS 右手坐标系（原点在长方体一角，X 前 / Y 左 / Z 上，轴线从原点向外延伸）：

- **view 模式**（初始）：左键拖拽旋转视角，滚轮缩放，Shift+滚轮调整取点深度；鼠标悬停长方体内部时，对应点用红/绿/蓝虚线投影到 X/Y/Z 轴并显示坐标读数
- **edit 模式**：三段放置——右键点击长方体内一点确定群中心 → 移动鼠标预览法向箭头、左键确认法向量（右手系）→ 移动鼠标实时旋转平面内三角形（顶点0 跟随鼠标方向，绕法向右手系取角）、左键确认形态完成放置；右键 / Esc 取消
- 面板可编辑每群位置（ROS 坐标）、法向量、面内自转、边长、半径、颜色、强度；"正对相机" = 法向 (−1,0,0)
- 导出 JSON 自动把 ROS 坐标/法向转换为 Blender 世界坐标 + rpy_deg + spin_deg，可直接喂给仿真脚本；导入时反向还原
- 相机出发点 (0,5,2.5) 与视场边界射线、5m 参考面（虚线框）都在场景中画出；超出 2m 停止位置视场的群会在列表和面板中显示 ⚠

渲染完成后用 OpenCV 合成主视相机完整视频，并生成首/中/末帧标注核验图：

```cmd
python D:\Documents\Project\predatory_behavior\tools\simulator\make_approach_video.py --dataset D:\Documents\Project\predatory_behavior\datasets\dataset_arc_45_130_approach
```

输出 `dataset_triangle_approach/approach.mp4`（640×640 @ 30fps，15s）及 `images/*_check.png` 核验图。

注意：

- 光点外观对标真实水下录像：发光强度 20 让核心白热化（Standard 视图变换下绿通道饱和、核心呈白绿色），外围大光晕由合成器 Fog Glow 产生（阈值 0.1，size 8，strength 1.6）；环境光压暗到接近全黑，水底材质近黑，看不到明显地平线
- Blender 5.x 合成器是节点组 API（`scene.compositing_node_group`），Glare 节点的模式/质量等参数已改为输入 socket，枚举值用显示名（如 `"Fog Glow"`），且节点组内需显式放 Render Layers 节点取渲染结果
- 水体浑浊度由体积密度控制（当前 0.12，前向散射 0.5），环境光调亮后雾感更明显
- 光点群从左到右（X 负→正）均布，18mm 镜头保证 2m 近端仍在视场内
- 运动模糊需要相机位姿是关键帧动画（Eevee 从相邻关键帧采样子帧位置），不能只在渲染循环里改 `cam.location`；首末帧前后各多打 1 帧 padding，否则端点帧模糊减半

## 左右横移靠近与并排展示视频

`blender_triangle_approach.py` 支持 `--lateral-amp` / `--lateral-freq` / `--lateral-phase` 控制机器人游向光点群时的左-右横移：横移为正弦轨迹（默认 0.1Hz，15s 内 1.5 个周期），开启后相机偏航/俯仰逐帧跟随场景中心（注视跟踪），保证光点群在最大横移+最近距离下仍在视场内；关键帧同时包含位置与旋转。

报告展示视频（左原始 / 右识别，含每群方位角与距离读数）：

```cmd
python tools/make_lateral_report_video.py --weights models/scalene_group_best.pt --src datasets/dataset_lateral_approach
```

输出 `dataset_lateral_approach/lateral_report.mp4`（1280x680@30fps）与逐帧解算数据 `lateral_recognition.csv`；451 帧全部检出完整 3 群。

S 型路线版本：`--lateral-amp 1.2 --lateral-freq 0.06667`（单周期，顶视图为 S 形：中心→左极值→右极值→回中心），输出 `dataset_s_approach/s_report.mp4` 与 `s_recognition.csv`；451 帧同样 100% 全群检出。

当前 S 版本（曲线航向）：`--lateral-amp 1.8 --lateral-freq 0.06667 --lateral-phase 1.5708 --heading tangent` — 幅度 1.8m，航向不再注视跟踪场景中心，而是沿曲线切线前进（机器人朝运动方向转弯，不含高频抖动）；过中线时航向摆至 ±75°，光点群周期性出入视场（全群可见帧约 11%，集中在两侧极值附近），识别管线对出画帧自然输出 0 群。

长版本（当前）：`--speed 0.06 --lateral-amp 1.8 --lateral-freq 0.04 --lateral-phase 1.5708 --heading tangent` — 前进 0.06m/s，接近过程 50s / 1501 帧，含 2 个完整 S 周期（5 个横移极值）；输出同目录 `s_report.mp4`（1501 帧，50s）与 `s_recognition.csv`。

当前采用低弧度参数：`--lateral-amp 0.4 --lateral-freq 0.02`（单周期，±0.4m），航向摆动收敛到 ±40°（视场半角以内），识别连续性大幅提升：≥1 群可见 100%、全 3 群可见 36%（仅过中线时远侧群短暂出画）；视频脚本含最多 3 群先验截断（按置信度），避免末端大模糊拖尾误检。

单群正对相机版本：`groups_config_single.json`（单群、正立正对） + 同款低弧度 S 路线→ `dataset_s_single_approach/single_report.mp4`（1501 帧 50s，识别 100%（弧线半径距离读数 3.20-4.80m，az <=0.5deg））。注：配置路径模式下群数量不受 >=3 限制。光点默认为手电式组件（--light-style flashlight）：发光球 + 不透光反光杯半球罩(前孔 55°) + 亚克力镜片(Fresnel · 透明 · 微光泽)，光只从标记法向一侧发出；--light-style bare 可切回裸球。

弧线摆动版本：`--route arc --dist-base 4 --dist-swing 1 --az-swing 30 --az-cycles 2 --az-phase 90` → 相机在以光点群为圆心、半径 3-5m 的圆弧上从左到右往返摂检(方位角 ±30°, 2 个往返周期/50s)，注视跟踪标记中心→ `dataset_arc_swing_approach/arc_swing_report.mp4`(左原始/右识别，含 az/d 读数)。

直线接近版本：不传 --lateral-*（无横移、航向恒为前视） + `groups_config_single.json`→ `dataset_straight_approach/straight_report.mp4`（1501 帧 50s，识别 100%，az -0.3..+5.9deg，d 1.81..4.76m）。

## 光点群检测训练集：`blender_dataset_gen.py`

与 `blender_triangle_approach.py` 共享场景代码，但每帧重新随机化（群数量 3~4、位置/朝向/自转/边长、相机距离 2.2~4.8m、水体浊度 0.06~0.15），标注为**光点群级别**的 YOLO 包围盒（class 0 = light_group）：

```cmd
D:\App\Blender\blender.exe -b -P D:\Documents\Project\predatory_behavior\tools\simulator\blender_dataset_gen.py -- --n 800 --out D:\Documents\Project\predatory_behavior\datasets\dataset_groups --res 640 --seed 1
```

输出 `images/train|val` + `labels/train|val` + `data.yaml` + `meta.jsonl`（每帧真值）。

## 真实水池反光与背光干扰模拟：`blender_disturbances.py`

针对真实水池视频（`videos/real/data_01..03.mp4`）中的强干扰场景，`blender_triangle_approach.py` 与 `blender_dataset_gen.py` 均已接入统一干扰模块 `blender_disturbances.py`：

- **背光池窗（`pool_window`）**：目标后方 2.2~4.6 m 处的高亮青白色单/双层观察窗 + 深色窗框栅格 + 面光源体积散射背光。
- **顶部/壁面点光源（`ceiling_lights`）**：上方及背景散落的蓝色、青白色与偶发暖橙色灯珠干扰。
- **水面镜面反射与倒影（`water_surface`）**：目标上方带波纹起伏的半透反光水面 + 物理镜像倒影（不写入真值标签，专门测试/训练抗镜像能力）。
- **湿滑池底绿光反光（`floor_reflection`）**：低粗糙度波纹池底 + EEVEE 光追 + 光点真实绿光点光源，在池底形成拉长绿光反光条。
- **侧壁反光条纹与背光雾散（`wall_glint` / `backlight_haze`）**：高长宽比金属/亚克力高光条纹及环境前向散射雾感。

常用命令示例：

```cmd
:: 1) 生成拟真水池干扰的靠近验证序列
D:\App\Blender\blender.exe -b -P D:\Documents\Project\predatory_behavior\tools\simulator\blender_triangle_approach.py -- ^
    --out D:\Documents\Project\predatory_behavior\datasets\dataset_realistic_disturbance ^
    --res 640 --fps 30 --groups 3 --light-style bare --disturbance realistic --seed 7

:: 2) 生成随机反光/背光干扰 + 15% 纯干扰负样本的 YOLO 训练集
D:\App\Blender\blender.exe -b -P D:\Documents\Project\predatory_behavior\tools\simulator\blender_dataset_gen.py -- ^
    --n 300 --out D:\Documents\Project\predatory_behavior\datasets\dataset_sim_disturbed ^
    --res 640 --groups-min 1 --groups-max 4 --dist-min 1.2 --dist-max 4.8 ^
    --light-style bare --disturbance random --neg-ratio 0.15 --seed 42
```

支持预设 `--disturbance none|light|realistic|heavy|random`（默认 `none` 保持旧脚本完全兼容）、整体强度系数 `--disturbance-strength`，以及细粒度关闭开关 `--no-backlight-window` / `--no-ceiling-lights` / `--no-water-surface` / `--no-floor-reflection` / `--no-wall-glint` / `--no-backlight-haze`。

## 训练与偏差可视化（项目根目录）

```cmd
python tools/train_group_detector.py --data datasets/dataset_groups_scalene_combined_45130_v2/data.yaml --epochs 60
python tools/visualize_deviation.py --weights models/scalene_group_best.pt --src datasets/dataset_arc_45_130_approach/images
```

- 训练：YOLOv8n 单类别，RTX 5060 约 8 分钟/60 轮；`workers` 需 <=2（默认 8 会触发 Windows 页面文件不足 WinError 1455）
- 可视化：逐帧推理靠近序列，检测框中心即光点群中心，输出标注视频 `approach_detect.mp4`、偏差曲线 `deviation.png`、数据 `deviation.csv`；群跨帧编号按框中心 x 从左到右排序，内置重复框合并（IoU/中心距贪心去重）
- 注意 ultralytics/matplotlib 安装在用户目录（`%APPDATA%\Python\Python312\site-packages`），部分 shell 环境下需确认 user site-packages 在 sys.path
- Windows 版 640px 约 0.5s/帧（含合成器光晕），451 帧总计约 4 分钟


