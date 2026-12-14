import glob, json, os, tempfile
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(tempfile.gettempdir(), "ultralytics_cfg"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
import cv2
pkg_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ultralytics import YOLO
root = os.path.join(pkg_root, "datasets", "dataset_lateral_approach")
meta = json.load(open(os.path.join(root, "meta.json"), encoding="utf-8"))
frames = sorted(glob.glob(os.path.join(root, "images", "*.png")))[::10]
model = YOLO(os.path.join(pkg_root, "outputs", "runs", "scalene_group_yolov8n_v4", "weights", "best.pt"))
counts = {c: [] for c in (0.10, 0.15, 0.20, 0.25, 0.35)}
for p in frames:
    img = cv2.imread(p)
    r = model.predict(img, conf=0.10, verbose=False)[0]
    confs = [float(x) for x in r.boxes.conf.tolist()]
    for c in counts:
        counts[c].append(sum(v >= c for v in confs))
for c, vals in counts.items():
    n = len(vals)
    print(f"conf={c:.2f} sample={n} full3={100*sum(v==3 for v in vals)/n:.1f}% mean_groups={sum(vals)/n:.2f} zero={100*sum(v==0 for v in vals)/n:.1f}%")
