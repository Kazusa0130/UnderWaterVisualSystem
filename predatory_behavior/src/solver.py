# -*- coding: utf-8 -*-
"""Three-spot group extraction, P3P pose solving, and report visualization.

The detector supplies a group bounding box and three 2D spot centroids. This
module orders the three 2D points counter-clockwise around their centroid with
the top-most point as M0, matches them directly against ``MARKER_OBJECT_POINTS``
(M0=top, M1=bottom-left, M2=bottom-right), and solves the full 6-DoF pose via
P3P + LM refinement.

Following ``lateral_docking``, the reported pose is converted from the native
OpenCV solvePnP frame into the docking output target frame **O** (origin at
target ``(0, 0, 0)``, right-handed physical frame: ``+X`` right, ``+Y`` up,
``+Z`` toward camera), with ``(roll, pitch, yaw)`` measuring camera deviation
from an ideal head-on upright pose in ``(-180, 180]`` degrees.
"""
import math
from typing import List, Optional, Tuple

import cv2
import numpy as np

from config import (
    CAMERA_FX, CAMERA_FY, CAMERA_CX, CAMERA_CY,
    MARKER_OBJECT_POINTS, SPOTS_PER_GROUP,
    DIST_MIN_M, DIST_MAX_M,
    POSE_REPROJ_MAX_PX, POSE_MAX_TILT_DEG, POSE_MAX_JUMP_M,
    POSE_MAX_ROT_JUMP_DEG, POSE_REACQUIRE_FRAMES,
    POSE_MIN_DEPTH_M, POSE_MAX_DEPTH_M, POSE_AXIS_LENGTH_M,
)


OBJECT_POINTS = np.asarray(MARKER_OBJECT_POINTS, dtype=np.float64)
OBJECT_CENTER = OBJECT_POINTS.mean(axis=0)


def order_points_ccw_from_top(points) -> Tuple[int, int, int]:
    """Order 3 image points counter-clockwise around their centroid, M0 = top-most.

    In OpenCV image coordinates (u right, v down), visual counter-clockwise
    angle around ``(cx, cy)`` increases with ``atan2(cy - v, u - cx)``.
    For an upright 1-top / 2-bottom marker this maps:
      M0 = top-most, M1 = bottom-left, M2 = bottom-right.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(3, 2)
    cx = float(pts[:, 0].mean())
    cy = float(pts[:, 1].mean())
    top_idx = min(range(3), key=lambda i: (float(pts[i, 1]), float(pts[i, 0])))
    top_ang = math.atan2(cy - float(pts[top_idx, 1]), float(pts[top_idx, 0]) - cx)
    others = [i for i in range(3) if i != top_idx]
    others.sort(
        key=lambda i: (
            (math.atan2(cy - float(pts[i, 1]), float(pts[i, 0]) - cx) - top_ang)
            % (2.0 * math.pi)
        )
    )
    return (int(top_idx), int(others[0]), int(others[1]))


def _tri_area_px(cents) -> float:
    (xa, ya), (xb, yb), (xc, yc) = cents
    return abs((xb - xa) * (yc - ya) - (xc - xa) * (yb - ya)) / 2.0


def _cents_ok(cents) -> bool:
    if cents is None or len(cents) != SPOTS_PER_GROUP:
        return False
    for i in range(3):
        for j in range(i + 1, 3):
            if math.dist(cents[i], cents[j]) < 5.0:
                return False
    return _tri_area_px(cents) >= 20.0


def _split_two(g, ys, xs):
    """Split one connected component containing two bright cores."""
    pts = np.stack([xs, ys]).astype(np.float64)
    mu = pts.mean(axis=1, keepdims=True)
    _, _, u = np.linalg.svd(pts - mu, full_matrices=False)
    axis = u[:, 0]
    proj = (pts - mu).T @ axis
    order = np.argsort(proj)
    xs_s, ys_s = xs[order], ys[order]
    prof = g[ys_s, xs_s].astype(np.float64)
    k = 5
    sm = np.convolve(prof, np.ones(k) / k, mode="same")
    i1 = int(np.argmax(sm))
    guard = max(2, k)
    sm2 = sm.copy()
    sm2[max(0, i1 - guard): i1 + guard] = -1.0
    i2 = int(np.argmax(sm2))
    lo, hi = (i1, i2) if i1 < i2 else (i2, i1)
    if hi - lo < 2:
        return None
    cut = lo + int(np.argmin(sm[lo:hi + 1]))
    result = []
    for a, b in ((0, cut + 1), (cut, len(order))):
        if b - a < 2:
            return None
        idx = order[a:b]
        weights = g[ys_s[idx], xs_s[idx]]
        if float(weights.sum()) <= 0:
            return None
        result.append((float((xs_s[idx] * weights).sum() / weights.sum()),
                       float((ys_s[idx] * weights).sum() / weights.sum())))
    return result


def _wrap_pi(angle: float) -> float:
    """Wrap an angle in radians to the half-open interval ``(-pi, pi]``."""
    wrapped = (float(angle) + math.pi) % (2.0 * math.pi) - math.pi
    if wrapped <= -math.pi + 1e-12:
        wrapped = math.pi
    return wrapped


class GroupSolver:
    """Extract three spots and estimate one complete pose for each group."""

    # Permutation mapping the docking output-frame axes to the standard ZYX
    # axes used by the Euler helpers (matches lateral_docking):
    #   output Z (line of sight, toward camera) -> roll-about-X
    #   output X (lateral / right)              -> pitch-about-Y
    #   output Y (vertical / up)                -> yaw-about-Z
    _DOCK_AXIS_PERM = np.array(
        [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    # Native solvePnP target frame (X-right, Y-down, Z-away-from-camera) ->
    # docking output frame O (X-right, Y-up, Z-toward-camera).
    # 180 deg rotation about the X (right) axis: diag(1, -1, -1).
    _M_NATIVE_TO_OUT = np.diag([1.0, -1.0, -1.0])
    # Orientation of an ideal head-on, upright camera expressed in output
    # frame O (camera +Z = -Z_o, image-right = +X_o, image-down = -Y_o).
    _R_HEADON_OUT = np.diag([1.0, -1.0, -1.0])

    @staticmethod
    def rotation_matrix_to_euler_angles(
        rotation: np.ndarray,
    ) -> Tuple[float, float, float]:
        """Decompose a 3x3 rotation matrix into ZYX Euler angles (radians)."""
        r = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
        sy = math.hypot(float(r[0, 0]), float(r[1, 0]))
        if sy >= 1e-6:
            roll = math.atan2(float(r[2, 1]), float(r[2, 2]))
            pitch = math.atan2(float(-r[2, 0]), sy)
            yaw = math.atan2(float(r[1, 0]), float(r[0, 0]))
        else:
            roll = math.atan2(float(-r[1, 2]), float(r[1, 1]))
            pitch = math.atan2(float(-r[2, 0]), sy)
            yaw = 0.0
        return roll, pitch, yaw

    @staticmethod
    def euler_angles_to_rotation_matrix(
        roll: float, pitch: float, yaw: float
    ) -> np.ndarray:
        """Construct a 3x3 rotation matrix R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
        ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
        rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        return rz @ ry @ rx

    @classmethod
    def docking_euler_to_rotation_output(
        cls, roll: float, pitch: float, yaw: float
    ) -> np.ndarray:
        """Reconstruct camera rotation in output frame O from docking RPY (rad)."""
        r_std = cls.euler_angles_to_rotation_matrix(roll, pitch, yaw)
        p = cls._DOCK_AXIS_PERM
        r_delta = p.T @ r_std @ p
        return r_delta @ cls._R_HEADON_OUT

    @staticmethod
    def get_camera_pose_in_target_frame(
        rvec: Optional[np.ndarray],
        tvec: Optional[np.ndarray],
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Convert solvePnP target-in-camera (rvec, tvec) to native camera-in-target."""
        if rvec is None or tvec is None:
            return None, None
        r_target_to_cam, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3))
        r_cam_to_target = r_target_to_cam.T
        rvec_cam, _ = cv2.Rodrigues(r_cam_to_target)
        tvec_cam = -r_cam_to_target @ np.asarray(tvec, dtype=np.float64).reshape(3)
        return rvec_cam.reshape(3), tvec_cam.reshape(3)

    @classmethod
    def get_camera_pose_euler_in_target_frame(
        cls,
        rvec: Optional[np.ndarray],
        tvec: Optional[np.ndarray],
    ) -> Tuple[
        Optional[np.ndarray],
        Optional[np.ndarray],
        Optional[float],
        Optional[float],
        Optional[float],
    ]:
        """Calculate camera pose + docking RPY in output target frame O.

        Output frame O (origin at target ``(0, 0, 0)``, right-handed):
            - ``X``: right (positive toward image right; camera on target's left has X < 0)
            - ``Y``: up    (positive upward; camera above target has Y > 0)
            - ``Z``: toward camera (normal to target plane, positive in front)

        Returned ``(roll, pitch, yaw)`` are in radians in ``(-pi, pi]`` relative
        to an ideal head-on upright camera (which yields ``0, 0, 0``):
            - ``yaw``:   heading about vertical ``+Y_o`` (camera pans left -> positive)
            - ``pitch``: tilt about lateral ``+X_o`` (nose up -> positive)
            - ``roll``:  bank about line-of-sight ``+Z_o`` (toward camera)
        """
        rvec_cam, tvec_cam = cls.get_camera_pose_in_target_frame(rvec, tvec)
        if rvec_cam is None or tvec_cam is None:
            return None, None, None, None, None

        r_cam_to_target_native, _ = cv2.Rodrigues(rvec_cam)
        m = cls._M_NATIVE_TO_OUT
        r_cam_out = m @ r_cam_to_target_native
        tvec_out = m @ tvec_cam

        r_delta = r_cam_out @ cls._R_HEADON_OUT.T
        p = cls._DOCK_AXIS_PERM
        r_std = p @ r_delta @ p.T
        roll, pitch, yaw = cls.rotation_matrix_to_euler_angles(r_std)
        roll = _wrap_pi(roll)
        pitch = _wrap_pi(pitch)
        yaw = _wrap_pi(yaw)

        rvec_out, _ = cv2.Rodrigues(r_cam_out)
        return rvec_out.reshape(3), tvec_out.reshape(3), roll, pitch, yaw

    def __init__(self, config_path: str = "",
                 dist_range: Tuple[float, float] = (DIST_MIN_M, DIST_MAX_M),
                 jump_guard_m: float = POSE_MAX_JUMP_M,
                 rotation_jump_guard_deg: float = POSE_MAX_ROT_JUMP_DEG,
                 reacquire_frames: int = POSE_REACQUIRE_FRAMES,
                 debug: bool = False, marker_width_m: float = 0.490,
                 label_pad_px: float = 16.0) -> None:
        # marker_width_m and label_pad_px remain accepted for callers copied
        # from the previous box-width solver; pose scale now comes from PnP.
        del marker_width_m, label_pad_px
        self.fx = float(CAMERA_FX)
        self.fy = float(CAMERA_FY)
        self.cx = float(CAMERA_CX)
        self.cy = float(CAMERA_CY)
        self.dist_coeffs = np.zeros((5, 1), dtype=np.float64)
        if config_path:
            fs = cv2.FileStorage(config_path, cv2.FILE_STORAGE_READ)
            if fs.isOpened():
                matrix = fs.getNode("camera_matrix").mat()
                distortion = fs.getNode("distortion_coefficients").mat()
                if matrix is not None and matrix.shape == (3, 3):
                    self.fx = float(matrix[0, 0])
                    self.fy = float(matrix[1, 1])
                    self.cx = float(matrix[0, 2])
                    self.cy = float(matrix[1, 2])
                if distortion is not None:
                    self.dist_coeffs = np.asarray(distortion,
                                                  dtype=np.float64).reshape(-1, 1)
                fs.release()
        self.camera_matrix = np.array([
            [self.fx, 0.0, self.cx],
            [0.0, self.fy, self.cy],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        self.dist_min_m, self.dist_max_m = map(float, dist_range)
        self.jump_guard_m = float(jump_guard_m)
        self.rotation_jump_guard_deg = float(rotation_jump_guard_deg)
        self.reacquire_frames = max(1, int(reacquire_frames))
        self.debug = debug
        self._prev_pose = {}
        self._miss_count = {}
        self._last_frame = {}

    def reset(self) -> None:
        self._prev_pose.clear()
        self._miss_count.clear()
        self._last_frame.clear()

    # ------------------------------------------------------------------
    # Spot extraction
    # ------------------------------------------------------------------
    def extract_spot_centroids(
        self, image, bbox,
    ) -> Optional[List[Tuple[float, float]]]:
        """Extract three intensity-weighted green spot centers in pixels."""
        x0, y0, x1, y1 = [int(round(v)) for v in bbox]
        pad = 12
        x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
        x1, y1 = min(image.shape[1], x1 + pad), min(image.shape[0], y1 + pad)
        green = image[y0:y1, x0:x1, 1].astype(np.float32)
        if green.size == 0 or float(green.max()) < 60.0:
            return None

        for threshold in (220, 200, 180, 160, 140, 120):
            if float(green.max()) <= threshold + 5:
                continue
            mask = (green > threshold).astype(np.uint8)
            count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
            components = sorted(range(1, count),
                                key=lambda j: -stats[j, cv2.CC_STAT_AREA])
            largest = stats[components[0], cv2.CC_STAT_AREA] if components else 0
            components = [
                j for j in components
                if stats[j, cv2.CC_STAT_AREA] >= max(3, 0.12 * largest)
            ]
            if len(components) >= SPOTS_PER_GROUP:
                cents = []
                for component in components[:SPOTS_PER_GROUP]:
                    ys, xs = np.nonzero(labels == component)
                    weights = green[ys, xs]
                    cents.append((float((xs * weights).sum() / weights.sum()) + x0,
                                  float((ys * weights).sum() / weights.sum()) + y0))
                if _cents_ok(cents):
                    return cents
            if 1 <= len(components) < SPOTS_PER_GROUP and threshold <= 140:
                ys, xs = np.nonzero(labels == components[0])
                split = _split_two(green, ys, xs)
                if split is not None:
                    cents = [(a + x0, b + y0) for a, b in split]
                    for component in components[1:]:
                        ys, xs = np.nonzero(labels == component)
                        weights = green[ys, xs]
                        cents.append((float((xs * weights).sum() / weights.sum()) + x0,
                                      float((ys * weights).sum() / weights.sum()) + y0))
                    if len(cents) == SPOTS_PER_GROUP and _cents_ok(cents):
                        return cents

        # Peak fallback handles small motion-blurred or merged LED cores.
        work = cv2.GaussianBlur(green, (0, 0), 1.0)
        cents = []
        for _ in range(SPOTS_PER_GROUP):
            _, peak, _, location = cv2.minMaxLoc(work)
            if peak < max(60.0, float(green.max()) * 0.32):
                break
            px, py = int(location[0]), int(location[1])
            cents.append((float(px + x0), float(py + y0)))
            cv2.circle(work, (px, py), 6, 0.0, -1)
        return cents if _cents_ok(cents) else None

    # ------------------------------------------------------------------
    # P3P / pose
    # ------------------------------------------------------------------
    def _candidate_valid(self, rvec, tvec):
        translation = np.asarray(tvec, dtype=np.float64).reshape(3)
        min_depth = min(POSE_MIN_DEPTH_M, self.dist_min_m)
        if not np.all(np.isfinite(translation)) or translation[2] <= min_depth:
            return None
        rotation, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
        center = rotation @ OBJECT_CENTER + translation
        distance = float(np.linalg.norm(center))
        if not (min_depth <= center[2] <= POSE_MAX_DEPTH_M):
            return None
        if not (self.dist_min_m <= distance <= self.dist_max_m):
            return None
        all_points = rotation @ OBJECT_POINTS.T + translation.reshape(3, 1)
        if np.any(all_points[2, :] <= 0):
            return None
        # Use the normal magnitude for the tilt gate. Its sign only ranks the
        # two planar branches; the point labels do not define winding.
        normal = rotation[:, 2]
        tilt = math.degrees(math.acos(float(np.clip(abs(normal[2]), 0.0, 1.0))))
        if tilt > POSE_MAX_TILT_DEG:
            return None
        return rotation, center, distance, tilt, normal

    def _solve_pose(self, group_id: int, cents,
                    frame_index: Optional[int] = None):
        if (
            frame_index is not None
            and group_id in self._prev_pose
            and group_id in self._last_frame
            and (frame_index - self._last_frame[group_id]) >= self.reacquire_frames
        ):
            # Target disappeared for several frames; clear stale temporal lock.
            self._prev_pose.pop(group_id, None)
            self._miss_count.pop(group_id, None)

        image_points = np.asarray(cents, dtype=np.float64).reshape(3, 2)
        previous = self._prev_pose.get(group_id)
        perm = order_points_ccw_from_top(image_points)
        ordered = image_points[list(perm)]
        candidates = []
        try:
            count, rvecs, tvecs = cv2.solveP3P(
                OBJECT_POINTS, ordered, self.camera_matrix,
                self.dist_coeffs, flags=cv2.SOLVEPNP_P3P,
            )
        except cv2.error:
            count, rvecs, tvecs = 0, [], []
        for index in range(int(count)):
            rvec = np.asarray(rvecs[index], dtype=np.float64).reshape(3, 1)
            tvec = np.asarray(tvecs[index], dtype=np.float64).reshape(3, 1)
            try:
                rvec, tvec = cv2.solvePnPRefineLM(
                    OBJECT_POINTS, ordered, self.camera_matrix,
                    self.dist_coeffs, rvec, tvec,
                )
            except cv2.error:
                pass
            physical = self._candidate_valid(rvec, tvec)
            if physical is None:
                continue
            rotation, center, distance, tilt, normal = physical
            projected, _ = cv2.projectPoints(
                OBJECT_POINTS, rvec, tvec, self.camera_matrix,
                self.dist_coeffs,
            )
            error = float(np.mean(np.linalg.norm(
                projected.reshape(3, 2) - ordered, axis=1)))
            if error > POSE_REPROJ_MAX_PX:
                continue
            jump = 0.0
            rot_jump = 0.0
            if previous is not None:
                jump = float(np.linalg.norm(center - previous["center"]))
                if jump > self.jump_guard_m:
                    continue
                relative_rotation = previous["rotation"].T @ rotation
                rot_jump = math.degrees(math.acos(float(np.clip(
                    (np.trace(relative_rotation) - 1.0) / 2.0,
                    -1.0, 1.0,
                ))))
                if rot_jump > self.rotation_jump_guard_deg:
                    continue
            candidates.append({
                "rvec": rvec.reshape(3),
                "tvec": tvec.reshape(3),
                "rotation": rotation,
                "center": center,
                "distance": distance,
                "tilt_deg": tilt,
                "error": error,
                "jump": jump,
                "rot_jump": rot_jump,
                "front_penalty": 0 if normal[2] <= 0.0 else 1,
                "perm": perm,
            })
        if not candidates:
            if group_id in self._prev_pose:
                misses = self._miss_count.get(group_id, 0) + 1
                self._miss_count[group_id] = misses
                if misses >= self.reacquire_frames:
                    self._prev_pose.pop(group_id, None)
                    self._miss_count[group_id] = 0
                    return self._solve_pose(group_id, cents, frame_index=frame_index)
            return None
        if previous is not None:
            # While tracking, stay on the temporally continuous P3P branch.
            best = min(candidates, key=lambda item: (
                item["rot_jump"] / 15.0 + item["jump"] * 2.0,
                item["error"],
                item["tilt_deg"],
            ))
        else:
            # On cold start, prefer the more face-on planar P3P branch (smaller
            # tilt) rather than locking onto a grazing (~87 deg) branch.
            best = min(candidates, key=lambda item: (
                item["tilt_deg"],
                item["error"],
                item["front_penalty"],
            ))
        self._prev_pose[group_id] = best
        self._miss_count[group_id] = 0
        if frame_index is not None:
            self._last_frame[group_id] = int(frame_index)
        return best

    def solve_group(self, group_id: int, image, bbox,
                    cents: Optional[List[Tuple[float, float]]] = None,
                    frame_index: Optional[int] = None) -> dict:
        """Return a detection plus full pose; ``valid`` gates pose use."""
        cents = cents if cents is not None else self.extract_spot_centroids(image, bbox)
        x0, y0, x1, y1 = [float(v) for v in bbox]
        if cents:
            center_u = sum(point[0] for point in cents) / len(cents)
            center_v = sum(point[1] for point in cents) / len(cents)
        else:
            center_u, center_v = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        dx_px, dy_px = center_u - self.cx, center_v - self.cy
        result = {
            "valid": False,
            "az_deg": math.degrees(math.atan2(dx_px, self.fx)),
            "dist_m": None,
            "dx_px": dx_px, "dy_px": dy_px,
            "cx_px": center_u, "cy_px": center_v,
            "cents": cents or [],
            "x_m": None, "y_m": None, "z_m": None,
            "target_x_m": None, "target_y_m": None, "target_z_m": None,
            "roll_deg": None, "pitch_deg": None, "yaw_deg": None,
            "camera_x_m": None, "camera_y_m": None, "camera_z_m": None,
            "camera_roll_deg": None, "camera_pitch_deg": None,
            "camera_yaw_deg": None,
            "reproj_px": None, "tilt_deg": None,
            "rvec": None, "tvec": None,
            "rvec_out": None, "tvec_out": None,
            "matched_indices": None,
        }
        if not _cents_ok(cents):
            return result
        pose = self._solve_pose(group_id, cents, frame_index=frame_index)
        if pose is None:
            return result
        center = pose["center"]
        rvec_out, tvec_out, roll_rad, pitch_rad, yaw_rad = (
            self.get_camera_pose_euler_in_target_frame(pose["rvec"], pose["tvec"])
        )
        roll_deg = math.degrees(roll_rad)
        pitch_deg = math.degrees(pitch_rad)
        yaw_deg = math.degrees(yaw_rad)
        x_o, y_o, z_o = float(tvec_out[0]), float(tvec_out[1]), float(tvec_out[2])
        result.update({
            "valid": True,
            "az_deg": math.degrees(math.atan2(float(center[0]), float(center[2]))),
            "dist_m": float(np.linalg.norm(tvec_out)),
            "x_m": x_o, "y_m": y_o, "z_m": z_o,
            "target_x_m": float(center[0]), "target_y_m": float(center[1]),
            "target_z_m": float(center[2]),
            "roll_deg": roll_deg, "pitch_deg": pitch_deg, "yaw_deg": yaw_deg,
            "camera_x_m": x_o, "camera_y_m": y_o, "camera_z_m": z_o,
            "camera_roll_deg": roll_deg,
            "camera_pitch_deg": pitch_deg, "camera_yaw_deg": yaw_deg,
            "reproj_px": pose["error"], "tilt_deg": pose["tilt_deg"],
            "rvec": pose["rvec"], "tvec": pose["tvec"],
            "rvec_out": rvec_out, "tvec_out": tvec_out,
            "matched_indices": pose["perm"],
        })
        return result

    # ------------------------------------------------------------------
    # Report video visualization
    # ------------------------------------------------------------------
    @staticmethod
    def _text(frame, text, origin, colour, scale=0.42, thickness=1):
        cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale,
                    colour, thickness, cv2.LINE_AA)

    def visualize(self, frame, items) -> None:
        """Draw group boxes, all points, PnP axes, and full pose readout."""
        height, width = frame.shape[:2]
        cv2.drawMarker(frame, (int(round(self.cx)), int(round(self.cy))),
                       (255, 255, 255), cv2.MARKER_CROSS, 16, 1)
        for item in items:
            bbox = item.get("bbox")
            if bbox is None:
                continue
            x0, y0, x1, y1 = [int(round(v)) for v in bbox]
            valid = bool(item.get("valid"))
            colour = (0, 255, 0) if valid else (0, 165, 255)
            cv2.rectangle(frame, (x0, y0), (x1, y1), colour, 1)
            cents = item.get("cents") or []
            matched = item.get("matched_indices")
            for index, point in enumerate(cents):
                pixel = (int(round(point[0])), int(round(point[1])))
                cv2.circle(frame, pixel, 4, colour, -1)
                label = f"P{index}"
                label_colour = colour
                if matched is not None:
                    for object_index, image_index in enumerate(matched):
                        if image_index == index:
                            label = f"M{object_index}"
                            label_colour = (0, 255, 255)
                            break
                # Place the matched 3D object-point index clearly at the lower-right of the 2D spot.
                tx = max(2, min(width - 28, pixel[0] + 8))
                ty = max(14, min(height - 4, pixel[1] + 16))
                self._text(frame, label, (tx, ty), label_colour, scale=0.46)
            if len(cents) == 3:
                ordered = cents
                if matched is not None:
                    ordered = [cents[index] for index in matched]
                polygon = np.asarray(ordered, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(frame, [polygon], True, colour, 1, cv2.LINE_AA)
            center_pixel = (int(round(item["cx_px"])), int(round(item["cy_px"])))
            cv2.drawMarker(frame, center_pixel, colour, cv2.MARKER_CROSS, 10, 1)
            cv2.arrowedLine(frame,
                            (int(round(self.cx)), int(round(self.cy))),
                            center_pixel, (0, 200, 255), 1, tipLength=0.02)

            if valid:
                rvec = np.asarray(item["rvec"], dtype=np.float64).reshape(3, 1)
                tvec = np.asarray(item["tvec"], dtype=np.float64).reshape(3, 1)
                # Transform output frame O unit axes (+X right, +Y up, +Z toward
                # camera) into native target coordinates via _M_NATIVE_TO_OUT.T
                # so the projected RGB arrows match lateral_docking frame O.
                axis_object = np.vstack(
                    [np.zeros((1, 3)), self._M_NATIVE_TO_OUT.T * POSE_AXIS_LENGTH_M]
                ).astype(np.float64)
                axis_pixels, _ = cv2.projectPoints(
                    axis_object, rvec, tvec, self.camera_matrix, self.dist_coeffs
                )
                projected_f = axis_pixels.reshape(-1, 2)
                if np.all(np.isfinite(projected_f)):
                    projected = np.clip(
                        np.round(projected_f), -10000, 10000
                    ).astype(np.int32)
                    origin = (int(projected[0, 0]), int(projected[0, 1]))
                    for endpoint, axis_colour in zip(
                        projected[1:], ((0, 0, 255), (0, 255, 0), (255, 0, 0))
                    ):
                        cv2.arrowedLine(
                            frame, origin,
                            (int(endpoint[0]), int(endpoint[1])),
                            axis_colour, 3, cv2.LINE_AA,
                        )

        # Top-left HUD matching lateral_docking (Yaw/Pitch/Roll/X/Y/Z in
        # output frame O, Red/Green/Blue color-coded). Single-group frames use
        # the exact lateral_docking coordinates and scale; multi-group frames
        # tile compact columns so groups never overlap.
        if len(items) == 1:
            item = items[0]
            if item.get("valid"):
                x_t = float(item["camera_x_m"])
                y_t = float(item["camera_y_m"])
                z_t = float(item["camera_z_m"])
                roll_deg = float(item["camera_roll_deg"])
                pitch_deg = float(item["camera_pitch_deg"])
                yaw_deg = float(item["camera_yaw_deg"])
                hud_rows = (
                    (f"Yaw: {yaw_deg:.2f}", 35, (0, 0, 255)),
                    (f"Pitch: {pitch_deg:.2f}", 65, (0, 255, 0)),
                    (f"Roll: {roll_deg:.2f}", 95, (255, 0, 0)),
                    (f"X: {x_t:.2f}m", 125, (0, 0, 255)),
                    (f"Y: {y_t:.2f}m", 155, (0, 255, 0)),
                    (f"Z: {z_t:.2f}m", 185, (255, 0, 0)),
                )
                for text, y_pos, text_colour in hud_rows:
                    self._text(frame, text, (20, y_pos), text_colour,
                               scale=0.7, thickness=2)
            else:
                cents_n = len(item.get("cents") or [])
                self._text(frame, f"Pose: Invalid ({cents_n}/3)",
                           (20, 35), (0, 165, 255), scale=0.7, thickness=2)
        elif len(items) > 1:
            col_w = 158
            cols = max(1, (width - 16) // col_w)
            for idx, item in enumerate(items):
                col = idx % cols
                row = idx // cols
                tx = 16 + col * col_w
                ty = 28 + row * 145
                gid = item.get("group_id", idx)
                valid = bool(item.get("valid"))
                header_colour = (0, 255, 0) if valid else (0, 165, 255)
                self._text(frame, f"G{gid}", (tx, ty), header_colour,
                           scale=0.55, thickness=2)
                if valid:
                    hud_rows = (
                        (f"Yaw: {float(item['camera_yaw_deg']):.2f}", (0, 0, 255)),
                        (f"Pitch: {float(item['camera_pitch_deg']):.2f}", (0, 255, 0)),
                        (f"Roll: {float(item['camera_roll_deg']):.2f}", (255, 0, 0)),
                        (f"X: {float(item['camera_x_m']):.2f}m", (0, 0, 255)),
                        (f"Y: {float(item['camera_y_m']):.2f}m", (0, 255, 0)),
                        (f"Z: {float(item['camera_z_m']):.2f}m", (255, 0, 0)),
                    )
                    for row_i, (text, text_colour) in enumerate(hud_rows):
                        self._text(frame, text, (tx, ty + 20 + row_i * 19),
                                   text_colour, scale=0.50, thickness=1)
                else:
                    cents_n = len(item.get("cents") or [])
                    self._text(frame, f"Invalid ({cents_n}/3)", (tx, ty + 20),
                               (0, 165, 255), scale=0.46, thickness=1)

        # Bottom-right mode + reprojection error readout (matches lateral_docking).
        valid_items = [it for it in items if it.get("valid") and it.get("reproj_px") is not None]
        if valid_items:
            err = (
                float(valid_items[0]["reproj_px"])
                if len(valid_items) == 1
                else float(max(it["reproj_px"] for it in valid_items))
            )
            br_lines = ("3-point", f"Reproj: {err:.2f}px")
            line_h = 26
            for idx, line in enumerate(br_lines):
                (tw, _), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
                y_pos = height - 10 - (len(br_lines) - 1 - idx) * line_h
                self._text(frame, line, (max(8, width - tw - 10), y_pos),
                           (0, 255, 255), scale=0.65, thickness=2)
        return frame

