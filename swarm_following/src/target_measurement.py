"""Measure tracked targets using the current depth backend."""

from dataclasses import dataclass
import math

from frame_processor import FramePacket
from vision_utils import find_black_center


@dataclass(frozen=True)
class TargetMeasurement:
    track_id: int
    center: tuple[int, int]
    cam_x: float
    cam_y: float
    depth_mm: float
    depth_ok: bool
    distance_mm: float = 0.0
    depth_conf: float = 0.0


class TargetMeasurer:
    def __init__(self, depth_estimator, depth_runner):
        self.depth_estimator = depth_estimator
        self.depth_runner = depth_runner

    def bounds(self, packet: FramePacket, target) -> tuple[int, int, int, int] | None:
        height, width = packet.left.shape[:2]
        x1 = max(0, min(int(target.x1), width - 1))
        y1 = max(0, min(int(target.y1), height - 1))
        x2 = max(0, min(int(target.x2), width))
        y2 = max(0, min(int(target.y2), height))
        min_width = 8
        if x2 - x1 < min_width or y2 - y1 < 8:
            return None
        return x1, y1, x2, y2

    def measure(self, packet: FramePacket, target, bounds: tuple[int, int, int, int]
                ) -> TargetMeasurement | None:
        x1, y1, x2, y2 = bounds
        roi = packet.left[y1:y2, x1:x2]
        local_center = find_black_center(roi)
        if local_center is None:
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        else:
            cx, cy = local_center[0] + x1, local_center[1] + y1

        if self.depth_runner is None:
            cam_x = cam_y = depth = distance = conf = 0.0
            valid = False
        else:
            depth = float(target.depth_mm) if target.depth_mm is not None else 0.0
            valid = bool(target.depth_valid) and depth > 0
            conf = float(getattr(target, "depth_conf", 0.0) or 0.0)
            if valid:
                module = self.depth_runner.module
                cam_x_attr = getattr(target, "cam_x_mm", None)
                cam_y_attr = getattr(target, "cam_y_mm", None)
                dist_attr = getattr(target, "distance_mm", None)
                if cam_x_attr is not None and cam_y_attr is not None and dist_attr is not None:
                    cam_x = float(cam_x_attr)
                    cam_y = float(cam_y_attr)
                    distance = float(dist_attr)
                else:
                    cam_x = (cx - module.cx) * depth / module.fx
                    cam_y = (cy - module.cy) * depth / module.fy
                    distance = math.sqrt(cam_x * cam_x + cam_y * cam_y + depth * depth)
            else:
                cam_x = cam_y = depth = distance = 0.0
        return TargetMeasurement(
            int(target.track_id), (cx, cy), cam_x, cam_y, depth, valid,
            distance_mm=distance, depth_conf=conf,
        )
