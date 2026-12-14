# 主线 HybridSORT 跟踪模块

仅保留 HybridSORT 入口，配置位于 `src/config.py`。检测由 YOLO11s 完成；本模块负责运动预测、外观特征和弱线索关联，输出稳定 ID。深度在跟踪完成后附着到最终目标框。

```powershell
track/envs/mot/Scripts/python.exe src/main.py
track/envs/mot/Scripts/python.exe src/run_effect_video.py --max-frames 120 --style clean
```

`base.py` 定义数据契约；`adapters.py` 适配 BoxMOT 25.0.0 HybridSort。OSNet ReID 依赖与现有虚拟环境保留。其他跟踪器的项目接入已移出；第三方 BoxMOT 包内文件不裁剪，以免破坏依赖。

清理范围与恢复位置见 `docs/MAINLINE_CLEANUP.md`。
