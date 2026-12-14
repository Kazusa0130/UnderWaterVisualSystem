import glob, json, os, sys, tempfile
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(tempfile.gettempdir(), "ultralytics_cfg"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
import cv2
root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(root, "tools"))
from ultralytics import YOLO
from evaluate_indicators import merge_duplicates
seq = os.path.join(root, "datasets", "dataset_lateral_approach")
meta = json.load(open(os.path.join(seq, "meta.json"), encoding="utf-8"))
frames = sorted(glob.glob(os.path.join(seq, "images", "*.png")))[::10]
model = YOLO(os.path.join(root, "outputs", "runs", "scalene_group_yolov8n_v4", "weights", "best.pt"))
counts = {c: [] for c in (0.10, 0.15, 0.20, 0.25, 0.35)}
for p in frames:
    img = cv2.imread(p)
    r = model.predict(img, conf=0.10, verbose=False)[0]
    raw = []
    for b in r.boxes:
        x0, y0, x1, y1 = b.xyxy[0].tolist()
        raw.append(((x0+x1)/2, (y0+y1)/2, (x0,y0,x1,y1), float(b.conf)))
    for c in counts:
        d = merge_duplicates([x for x in raw if x[3] >= c])[:len(meta["groups"])]
        counts[c].append(len(d))
for c, vals in counts.items():
    n=len(vals)
    print(f"conf={c:.2f} full3={100*sum(v==3 for v in vals)/n:.1f}% mean_groups={sum(vals)/n:.2f} zero={100*sum(v==0 for v in vals)/n:.1f}%")
