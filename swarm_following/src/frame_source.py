"""Adapt OpenCV captures to the main pipeline's frame input."""

import cv2

from frame_processor import FramePacket


class StereoFrameSource:
    def __init__(self, capture, *, separate: bool, size: tuple[int, int],
                 fallback_fps: float, rectify):
        self.capture = capture
        self.separate = separate
        self.width, self.height = size
        self.rectify = rectify
        left_capture = capture[0] if separate else capture
        self.fps = float(left_capture.get(cv2.CAP_PROP_FPS) or 0.0) or fallback_fps

    def read(self, index: int) -> FramePacket | None:
        if self.separate:
            ok_l, left = self.capture[0].read()
            ok_r, right = self.capture[1].read()
            if not (ok_l and ok_r):
                return None
        else:
            ok, combined = self.capture.read()
            if not ok:
                return None
            combined = cv2.resize(combined, (2 * self.width, self.height),
                                  interpolation=cv2.INTER_AREA)
            left = cv2.flip(combined[:, self.width:], -1)
            right = cv2.flip(combined[:, :self.width], -1)
            left, right = self.rectify(left, right)
        return FramePacket(index, index / max(self.fps, 1e-6), left, right)
