import os
import runpy
import tempfile

os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(tempfile.gettempdir(), "ultralytics_cfg"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
tools_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
script = os.path.join(tools_dir, "make_lateral_report_video.py")
runpy.run_path(script, run_name="__main__")
