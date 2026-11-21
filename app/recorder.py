"""Record demonstrations: joints, wrist camera and wrist tracker on one clock (docs/decisions.md A2).

The one clock is the host's monotonic clock. A joint sample is stamped at the middle of its request to
the controller (the controller's own millisecond count is kept beside it); a camera frame and a tracker
pose are stamped when they are read. An episode is one .npz file:
  t_joint [n] ns, glove_ms [n], servo_deg [n, 13], hand_deg [n, 13], current_ma [n, 13],
  t_camera [m] ns, frames [m, h, w, 3] uint8, t_tracker [k] ns, pose [k, 7] (x, y, z in m; quaternion x, y, z, w),
  joint_names, hand_names, size, rates.
RealSenseCamera and ViveTracker need pyrealsense2 and openvr; neither is a dependency of this repo, and
neither has been run against hardware yet (README: what is left).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from app.link import GloveClient
from cad import kinematics as K
from cad import parameters as P

JOINT_HZ, CAMERA_HZ, TRACKER_HZ = 100, 30, 100


class SimCamera:
    """A synthetic wrist view: one bar per joint, as long as the joint is flexed. read() -> uint8 [48, 64, 3]."""

    def __init__(self, angles: Callable[[], tuple[float, ...]]) -> None:
        self.angles = angles

    def read(self) -> np.ndarray:
        frame = np.zeros((48, 64, 3), np.uint8)
        for j, (deg, joint) in enumerate(zip(self.angles(), P.JOINTS)):
            length = round(63 * min(max((deg - joint.lo) / (joint.hi - joint.lo), 0.0), 1.0))
            frame[3 * j + 4 : 3 * j + 6, : length + 1] = (40 + 16 * j, 200, 255 - 16 * j)
        return frame


class SimTracker:
    """A wrist that circles slowly. read() -> (x, y, z, qx, qy, qz, qw)."""

    def __init__(self, clock: Callable[[], int]) -> None:
        self.clock = clock

    def read(self) -> tuple[float, ...]:
        t = self.clock() / 1e9
        return (0.3 + 0.05 * math.cos(t), 0.05 * math.sin(t), 0.2, 0.0, 0.0, math.sin(t / 4), math.cos(t / 4))


class RealSenseCamera:
    """Colour frames from a RealSense (the D405 of bom/excluded.csv). Untested without the camera."""

    def __init__(self, width: int = 640, height: int = 480, fps: int = CAMERA_HZ) -> None:
        import pyrealsense2 as rs

        self._pipe, config = rs.pipeline(), rs.config()
        config.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
        self._pipe.start(config)

    def read(self) -> np.ndarray:
        return np.asanyarray(self._pipe.wait_for_frames().get_color_frame().get_data())


class ViveTracker:
    """Pose of the first SteamVR generic tracker (the VIVE Tracker of bom/excluded.csv). Untested without it."""

    def __init__(self) -> None:
        import openvr

        self._vr, self._openvr = openvr.init(openvr.VRApplication_Other), openvr
        self._index = next(i for i in range(openvr.k_unMaxTrackedDeviceCount)
                           if self._vr.getTrackedDeviceClass(i) == openvr.TrackedDeviceClass_GenericTracker)  # fmt: skip

    def read(self) -> tuple[float, ...]:
        poses = self._vr.getDeviceToAbsoluteTrackingPose(self._openvr.TrackingUniverseStanding, 0.0,
                                                         self._openvr.k_unMaxTrackedDeviceCount)  # fmt: skip
        m = np.array(poses[self._index].mDeviceToAbsoluteTracking.m)  # 3 x 4
        r, w = m[:, :3], math.sqrt(max(0.0, 1.0 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
        k = 4 * w or 1.0
        return (*m[:, 3], (r[2, 1] - r[1, 2]) / k, (r[0, 2] - r[2, 0]) / k, (r[1, 0] - r[0, 1]) / k, w)


class Recorder:
    """Samples the three streams at their own rates from one loop, all stamped by `clock` (nanoseconds)."""

    def __init__(self, glove: GloveClient, camera=None, tracker=None, size: str = "M",
                 clock: Callable[[], int] = time.monotonic_ns, sleep: Callable[[float], None] = time.sleep) -> None:  # fmt: skip
        self.glove, self.camera, self.tracker, self.size = glove, camera, tracker, size
        self.clock, self.sleep = clock, sleep
        self.reset()

    def reset(self) -> None:
        self.joint, self.frames, self.poses = [], [], []

    def sample_joints(self) -> None:
        s = self.glove.heartbeat()  # also keeps the link alive: recording never drives the joints
        hand = K.hand_angles(P.HANDS[self.size], s.named())
        self.joint.append((s.host_ns, s.glove_ms, s.angles, tuple(hand[n] for n in K.HAND_NAMES), s.currents))

    def record(self, seconds: float) -> None:
        """Run the loop for `seconds` of the clock. Each stream is taken when its next time comes up."""
        start = self.clock()
        due = {"joint": start, "camera": start, "tracker": start}
        period = {"joint": 1e9 / JOINT_HZ, "camera": 1e9 / CAMERA_HZ, "tracker": 1e9 / TRACKER_HZ}
        while (now := self.clock()) - start < seconds * 1e9:
            if now >= due["joint"]:
                self.sample_joints()
                due["joint"] += period["joint"]
            if self.camera is not None and now >= due["camera"]:
                self.frames.append((self.clock(), self.camera.read()))
                due["camera"] += period["camera"]
            if self.tracker is not None and now >= due["tracker"]:
                self.poses.append((self.clock(), self.tracker.read()))
                due["tracker"] += period["tracker"]
            self.sleep(max(0.0, (min(due.values()) - self.clock()) / 1e9))

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            t_joint=np.array([r[0] for r in self.joint], np.int64), glove_ms=np.array([r[1] for r in self.joint], np.int64),
            servo_deg=np.array([r[2] for r in self.joint]), hand_deg=np.array([r[3] for r in self.joint]),
            current_ma=np.array([r[4] for r in self.joint]),
            t_camera=np.array([f[0] for f in self.frames], np.int64), frames=np.array([f[1] for f in self.frames], np.uint8),
            t_tracker=np.array([p[0] for p in self.poses], np.int64), pose=np.array([p[1] for p in self.poses]),
            joint_names=np.array(P.JOINT_NAMES), hand_names=np.array(K.HAND_NAMES), size=np.array(self.size),
            rates=np.array([JOINT_HZ, CAMERA_HZ, TRACKER_HZ]),
        )  # fmt: skip
        return path
