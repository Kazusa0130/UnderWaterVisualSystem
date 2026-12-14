"""Main stream rendering, window input and video sinks."""

from dataclasses import dataclass
import time

import cv2

from depth_visualizer import _draw_pill, format_depth_distance
from motion_mirror_visualizer import FONT, id_color
from target_measurement import TargetMeasurement


def draw_measurement(frame, measurement: TargetMeasurement, bounds, label, area,
                     roles: dict[int, int], smoothed: float | None, *, depth_unverified: bool) -> None:
    def draw_text(text, point, color=(0, 0, 255), scale=0.48):
        cv2.putText(frame, text, point, FONT, scale, color, 1, cv2.LINE_AA)

    cx, cy = measurement.center
    x1, y1, x2, y2 = bounds
    track_id = measurement.track_id
    display_id = roles.get(track_id, track_id)
    color = id_color(display_id)
    role = "Mirror" if track_id in roles else "Track"
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    draw_text(f"{role}: id {display_id}", (x1, max(14, y1 - 20)), color, 0.50)
    draw_text(f"cls:{label} area:{area}", (x1, max(28, y1 - 5)), (0, 255, 0), 0.42)
    z_mm = smoothed if smoothed is not None else (measurement.depth_mm if measurement.depth_ok else None)
    dist_mm = measurement.distance_mm if measurement.distance_mm > 0 else z_mm
    valid = (smoothed is not None) or measurement.depth_ok
    depth_text = format_depth_distance(z_mm, dist_mm, valid, unverified=depth_unverified)
    (_, th), baseline = cv2.getTextSize(depth_text, FONT, 0.44, 1)
    pill_h = th + baseline + 6
    pill_y = y2 + 2 if (y2 + pill_h + 2) < frame.shape[0] else max(2, y2 - pill_h - 2)
    _draw_pill(
        frame,
        depth_text,
        x1,
        pill_y,
        accent_color=color,
        text_color=(235, 224, 96) if valid else (176, 168, 156),
        scale=0.44,
    )
    cv2.circle(frame, (cx, cy), 4, color, -1)


@dataclass
class StreamOutput:
    raw_writer: cv2.VideoWriter | None
    video_writer: cv2.VideoWriter | None
    window_name: str | None
    show_fps: bool

    def write_raw(self, frame) -> None:
        if self.raw_writer is not None:
            self.raw_writer.write(frame)

    def present(self, frame, *, has_tracks: bool, started: float) -> bool:
        if self.window_name is not None and has_tracks:
            cv2.imshow(self.window_name, frame)
        if self.video_writer is not None:
            self.video_writer.write(frame)
        if self.show_fps:
            print(f"Total CostTime: {time.time() - started:.4f}")
        if self.window_name is None:
            return True
        if not has_tracks:
            cv2.imshow(self.window_name, frame)
        key = cv2.waitKey(1) & 0xFF
        if has_tracks and key == ord("w"):
            cv2.waitKey(0)
        return has_tracks or key != ord("q")
