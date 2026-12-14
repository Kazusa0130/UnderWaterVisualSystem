"""Extract raw rectified pool views for reviewed sparse polygon supervision."""

from pathlib import Path
import sys
import json

import cv2

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
from pipeline import StereoVideoPipeline
from depth import StereoDepthEstimator


def main():
    folder = ROOT / "datasets/pool_sparse"
    folder.mkdir(parents=True, exist_ok=True)
    with_source = StereoVideoPipeline(ROOT / "config/replay_avoidance.yaml")
    try:
        estimator = StereoDepthEstimator(with_source.geometry, lambda left, right: None)
        frame_ids = sorted(set([0, 500, 1000, 1500, 1700, 1760, 1780, 1790, 1799,
                                1820, 1880, 1900, 1920, 1950, 1980, 2000, 2050,
                                2100, 2200, 2300, 2400, 2500, 2600, 2700, 2800,
                                2900, 3000, 3100, 3200, 3300, 3400]))
        frames = []
        for frame_id in frame_ids:
            left, right = estimator.rectify_pair(*with_source.read_stereo(frame_id))
            cv2.imwrite(str(folder / f"frame_{frame_id:04d}.png"), left)
            tile = left.copy()
            cv2.putText(tile, str(frame_id), (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            frames.append(tile)
        import numpy as np

        thumb_w, thumb_h = 320, 240
        thumbs = []
        for frame_id, frame in zip(frame_ids, frames):
            thumb = cv2.resize(frame, (thumb_w, thumb_h))
            cv2.putText(thumb, str(frame_id), (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 0, 255), 2)
            thumbs.append(thumb)
        for start in range(0, len(thumbs), 12):
            batch = thumbs[start:start + 12]
            blank = np.zeros((thumb_h, thumb_w, 3), np.uint8)
            batch.extend([blank] * (12 - len(batch)))
            rows = [np.hstack(batch[idx:idx + 4]) for idx in range(0, 12, 4)]
            cv2.imwrite(str(folder / f"review_{start // 12}.jpg"), np.vstack(rows))
        (folder / "source.json").write_text(json.dumps({"video": str(with_source.video_path),
                 "frame_ids": frame_ids, "preprocessing": "none", "geometry": with_source.config["geometry"]}, indent=2))
    finally:
        with_source.close()


if __name__ == "__main__":
    main()
