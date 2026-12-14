"""Official SCTNet-S inference structure, with local PyTorch-only framework compatibility."""

import ast
from pathlib import Path
import types

import cv2
import numpy as np
import torch

from config import PROJECT_ROOT as ROOT
from segmentation.base import SemanticResult

TRAIN_NAMES = ("background", "glass", "obstacle")
RUNTIME_IDS = np.array([0, 1, 2], dtype=np.uint8)
OBSTACLE_SOURCE_NAMES = frozenset({"coral", "artificial_rock", "other_obstacle"})


def remap_annotation_ids(source_mask, source_names, ignore_index=255):
    if source_mask.ndim != 2 or not np.issubdtype(source_mask.dtype, np.integer):
        raise ValueError("Expected a 2D integer annotation mask")
    target = np.full(source_mask.shape, ignore_index, dtype=np.uint8)
    for source_id, name in enumerate(source_names):
        if name == "glass":
            target[source_mask == source_id] = TRAIN_NAMES.index("glass")
        elif name in OBSTACLE_SOURCE_NAMES or name == "obstacle":
            target[source_mask == source_id] = TRAIN_NAMES.index("obstacle")
    return target


def build_sctnet(classes=6):
    source = ROOT / "src/third_party/sctnet/speed/SCTNet.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module.startswith(("mmcv", "mmseg")):
            node.module = "segmentation.sct_compat"
            node.names = [name for name in node.names if name.name != "ConvModule"]
    tree.body = [node for node in tree.body if not isinstance(node, ast.ImportFrom) or node.names]
    module = types.ModuleType("sctnet_official")
    exec(compile(ast.fix_missing_locations(tree), str(source), "exec"), module.__dict__)
    return module.SCTNet_S(num_classes=classes)


def image_tensor(image, device):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
    rgb = (rgb - np.array([123.675, 116.28, 103.53], np.float32)) / np.array([58.395, 57.12, 57.375], np.float32)
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).unsqueeze(0).to(device)


class SctnetSegmenter:
    def __init__(self, checkpoint, device="cuda:0", half=True):
        self.device = device
        self.half = half and device.startswith("cuda")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if tuple(payload["class_names"]) != TRAIN_NAMES:
            raise ValueError("SCTNet checkpoint class names mismatch")
        self.model = build_sctnet(len(TRAIN_NAMES))
        self.model.load_state_dict(payload["model"], strict=True)
        self.model.to(device).eval()

    def __call__(self, image):
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
            raise ValueError("Expected H x W x 3 uint8 BGR")
        tensor = image_tensor(image, self.device)
        with torch.inference_mode(), torch.autocast("cuda", enabled=self.half):
            logits = self.model(tensor)
            confidence, labels = logits.float().softmax(1).max(1)
        return SemanticResult(
            RUNTIME_IDS[labels[0].cpu().numpy()],
            confidence[0].cpu().numpy(),
            class_names=TRAIN_NAMES,
        )
