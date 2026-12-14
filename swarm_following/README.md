# 水下集群跟随：主线算法

当前仅接入：YOLO11s manta → 低分救援距离门 → HybridSORT → 纯运动倒影识别 → 可视化与控制门控。LAS2-M 双目稠密深度与检测跟踪并行运行，在最终轨迹框上估计 Z、XYZ 和欧氏距离 D。

倒影配对只消费跟踪器的中心轨迹、框宽与可选卡尔曼速度，不估计水面、不读取边界先验，也不在跟踪前按区域删除倒影。识别与可视化为独立模块；可视化只消费角色映射。详见 `docs/MOTION_MIRROR_GUARD.md`。

```powershell
track/envs/mot/Scripts/python.exe src/main.py
track/envs/mot/Scripts/python.exe src/run_effect_video.py --max-frames 120 --style clean
```

所有输入路径和参数在 `src/config.py`。当前使用 `videos/left.mp4v` / `right.mp4v`、`models/yolo11s_manta.pt`、BoxMOT 25.0.0 HybridSORT、LAS2-M。深度初始化异常直接报错；显式关闭深度时只保留视觉跟踪与无效深度标志，不回退到其他算法。

`DEPTH_SCALE_VERIFIED=False`，绝对尺度尚未验证；`SERIAL_ENABLED=False`。倒影默认保留轨迹和标注，通过角色映射拦截对应控制输出。请勿把示意图中的深度或轨迹数值当作测量结果。

运行合同检查：

```powershell
track/envs/mot/Scripts/python.exe src/test_pipeline.py
track/envs/mot/Scripts/python.exe tests/test_motion_only_pipeline.py
track/envs/mot/Scripts/python.exe tests/test_depth_integration.py
track/envs/mot/Scripts/python.exe tests/test_motion_mirror_modules.py
track/envs/mot/Scripts/python.exe tests/test_track_motion_guard.py
track/envs/mot/Scripts/python.exe tests/test_mainline_contract.py
```

清理和恢复说明：`docs/MAINLINE_CLEANUP.md`。架构图：`outputs/mainline_architecture/`。
