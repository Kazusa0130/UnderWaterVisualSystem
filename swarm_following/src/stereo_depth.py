from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

import config as cfg


@dataclass
class StereoConfig:
    k1: np.ndarray
    d1: np.ndarray
    k2: np.ndarray
    d2: np.ndarray
    r: np.ndarray
    t: np.ndarray
    image_size: tuple


class StereoRectifier:
    def __init__(self, config: StereoConfig):
        self.config = config
        self._init_rectify_maps()

    def _init_rectify_maps(self):
        flags = cv2.CALIB_ZERO_DISPARITY
        r1, r2, p1, p2, q, _, _ = cv2.stereoRectify(
            self.config.k1,
            self.config.d1,
            self.config.k2,
            self.config.d2,
            self.config.image_size,
            self.config.r,
            self.config.t,
            flags=flags,
            alpha=0,
        )
        self.q = q
        self.left_map1, self.left_map2 = cv2.initUndistortRectifyMap(
            self.config.k1,
            self.config.d1,
            r1,
            p1,
            self.config.image_size,
            cv2.CV_16SC2,
        )
        self.right_map1, self.right_map2 = cv2.initUndistortRectifyMap(
            self.config.k2,
            self.config.d2,
            r2,
            p2,
            self.config.image_size,
            cv2.CV_16SC2,
        )


    def rectify(self, left: np.ndarray, right: np.ndarray):
        left_rectified = cv2.remap(left, self.left_map1, self.left_map2, cv2.INTER_LINEAR)
        right_rectified = cv2.remap(right, self.right_map1, self.right_map2, cv2.INTER_LINEAR)
        return left_rectified, right_rectified




def load_stereo_config(yaml_path: str, image_size: tuple):
    with Path(yaml_path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    k1 = np.array(data["Left"]["CameraMatrix"]["data"], dtype=np.float32).reshape(3, 3)
    d1 = np.array(data["Left"]["distortion_coefficients"]["data"], dtype=np.float32).reshape(1, 5)
    k2 = np.array(data["Right"]["CameraMatrix"]["data"], dtype=np.float32).reshape(3, 3)
    d2 = np.array(data["Right"]["distortion_coefficients"]["data"], dtype=np.float32).reshape(1, 5)
    r = np.array(data["RotationMatrix"]["data"], dtype=np.float32).reshape(3, 3)
    t = np.array(data["TranslationVector"]["data"], dtype=np.float32).reshape(3, 1)
    return StereoConfig(k1=k1, d1=d1, k2=k2, d2=d2, r=r, t=t, image_size=image_size)


