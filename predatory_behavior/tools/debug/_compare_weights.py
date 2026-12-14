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
weights = sorted(glob.glob(os.path.join(root, "outputs", "runs", "scalene_group_yolov8n*", "weights", "best.pt")))
for wp in weights:
    model = YOLO(wp)
    vals = []
    for p in frames:
        r = model.predict(cv2.imread(p), conf=0.10, verbose=False)[0]
        raw=[]
        for b in r.boxes:
            x0,y0,x1,y1=b.xyxy[0].tolist()
            raw.append(((x0+x1)/2,(y0+y1)/2,(x0,y0,x1,y1),float(b.conf)))
        vals.append(len(merge_duplicates(raw)[:len(meta["groups"])]))
    name=wp.split(os.sep)[-3]
    print(f"{name}: full3={100*sum(v==3 for v in vals)/len(vals):.1f}% mean={sum(vals)/len(vals):.2f} zero={100*sum(v==0 for v in vals)/len(vals):.1f}%")
