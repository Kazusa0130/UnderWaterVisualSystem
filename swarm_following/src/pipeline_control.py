"""Follow policy, distance history and serial transport."""

from collections import deque
from dataclasses import dataclass
import time

import numpy as np

from target_measurement import TargetMeasurement


def serial_send_decision(depth_ok: bool, motion_reflection: bool, *,
                         depth_runner_enabled: bool, depth_scale_verified: bool,
                         depth_gate_serial: bool, motion_serial_gate: bool,
                         ) -> tuple[bool, bool]:
    """Return whether to send and whether the motion gate blocked the command."""
    if depth_runner_enabled and not (depth_ok and (depth_scale_verified or not depth_gate_serial)):
        return False, False
    if motion_reflection and motion_serial_gate:
        return False, True
    return True, False


@dataclass(frozen=True)
class FollowCommand:
    x: float
    y: float
    z: float
    distance: float

    @classmethod
    def from_measurement(cls, measurement: TargetMeasurement):
        x, y, z = (measurement.cam_x / 10.0, measurement.cam_y / 10.0,
                   measurement.depth_mm / 10.0)
        return cls(-x, -y, abs(z), (x * x + y * y + z * z) ** 0.5)


@dataclass(frozen=True)
class FollowPolicy:
    max_depth: float
    max_axis: float
    depth_runner_enabled: bool
    depth_scale_verified: bool
    depth_gate_serial: bool
    motion_serial_gate: bool
    send_on_empty: bool


class SerialSink:
    def __init__(self, port=None, log=None):
        self.port = port
        self.log = log

    def send(self, command: FollowCommand) -> None:
        if self.port is None:
            return
        x, y, z, distance = command.x, command.y, command.z, command.distance
        payload = f"[{x:.2f},{y:.2f},{z:.2f},{distance:.2f},{y:.2f},{z:.2f}]\r\n"
        self.port.write(payload.encode("utf-8"))
        if self.log is not None:
            self.log.write(f"{time.time():.3f} {payload}")


class FollowController:
    def __init__(self, policy: FollowPolicy, sink: SerialSink):
        self.policy = policy
        self.sink = sink
        self.distances = deque(maxlen=10)
        self.empty_count = 0
        self.motion_gated = 0

    def on_empty(self) -> None:
        self.empty_count += 1
        if self.policy.send_on_empty and self.empty_count % 5 == 0:
            self.sink.send(FollowCommand(0.0, 0.0, 0.0, 0.0))

    def on_measurement(self, m: TargetMeasurement, *, is_reflection: bool) -> float | None:
        policy = self.policy
        if policy.depth_runner_enabled and not m.depth_ok:
            self.distances.clear()
            return None
        self.distances.append(m.depth_mm)
        smoothed = float(np.mean(self.distances))
        if not (0 < smoothed < policy.max_depth and abs(m.cam_x) < policy.max_axis
                and abs(m.cam_y) < policy.max_axis):
            return None
        self.empty_count = 0
        send, blocked = serial_send_decision(
            m.depth_ok, is_reflection, depth_runner_enabled=policy.depth_runner_enabled,
            depth_scale_verified=policy.depth_scale_verified,
            depth_gate_serial=policy.depth_gate_serial, motion_serial_gate=policy.motion_serial_gate,
        )
        if blocked and self.sink.port is not None:
            self.motion_gated += 1
        if send:
            self.sink.send(FollowCommand.from_measurement(m))
        return smoothed
