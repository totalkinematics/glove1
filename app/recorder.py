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
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from app.link import GloveClient, GloveError
from cad import kinematics as K
from cad import parameters as P

JOINT_HZ, CAMERA_HZ, TRACKER_HZ = 100, 30, 100


def quaternion(r) -> tuple[float, float, float, float]:
    """Rotation matrix -> unit quaternion (x, y, z, w), by Shepperd's method: it divides by the largest of the four
    candidates, so it holds at half turns, where the trace alone goes to zero."""
    r = np.asarray(r, float)
    t = r[0, 0] + r[1, 1] + r[2, 2]
    if t >= max(r[0, 0], r[1, 1], r[2, 2]):
        w = math.sqrt(max(0.0, 1.0 + t)) / 2
        k = 4 * w
        q = ((r[2, 1] - r[1, 2]) / k, (r[0, 2] - r[2, 0]) / k, (r[1, 0] - r[0, 1]) / k, w)
    elif r[0, 0] >= r[1, 1] and r[0, 0] >= r[2, 2]:
        x = math.sqrt(max(0.0, 1.0 + r[0, 0] - r[1, 1] - r[2, 2])) / 2
        k = 4 * x
        q = (x, (r[0, 1] + r[1, 0]) / k, (r[0, 2] + r[2, 0]) / k, (r[2, 1] - r[1, 2]) / k)
    elif r[1, 1] >= r[2, 2]:
        y = math.sqrt(max(0.0, 1.0 - r[0, 0] + r[1, 1] - r[2, 2])) / 2
        k = 4 * y
        q = ((r[0, 1] + r[1, 0]) / k, y, (r[1, 2] + r[2, 1]) / k, (r[0, 2] - r[2, 0]) / k)
    else:
        z = math.sqrt(max(0.0, 1.0 - r[0, 0] - r[1, 1] + r[2, 2])) / 2
        k = 4 * z
        q = ((r[0, 2] + r[2, 0]) / k, (r[1, 2] + r[2, 1]) / k, z, (r[1, 0] - r[0, 1]) / k)
    n = math.sqrt(sum(v * v for v in q))  # a tracker's matrix is only nearly orthonormal
    return tuple(float(v / n) for v in q)


class SimCamera:
    """A synthetic wrist view: one bar per joint, as long as the joint is flexed. read() -> uint8 [48, 64, 3]."""

    blocking = False

    def __init__(self, angles: Callable[[], tuple[float, ...]]) -> None:
        self.angles = angles

    def read(self) -> np.ndarray:
        frame = np.zeros((48, 64, 3), np.uint8)
        for j, (deg, joint) in enumerate(zip(self.angles(), P.JOINTS)):
            length = round(63 * min(max((deg - joint.lo) / (joint.hi - joint.lo), 0.0), 1.0))
            frame[3 * j + 4 : 3 * j + 6, : length + 1] = (40 + 16 * j, 200, 255 - 16 * j)
        return frame

    def close(self) -> None:
        pass


class SimTracker:
    """A wrist that circles slowly. read() -> (x, y, z, qx, qy, qz, qw)."""

    def __init__(self, clock: Callable[[], int]) -> None:
        self.clock = clock

    def read(self) -> tuple[float, ...]:
        t = self.clock() / 1e9
        return (0.3 + 0.05 * math.cos(t), 0.05 * math.sin(t), 0.2, 0.0, 0.0, math.sin(t / 4), math.cos(t / 4))

    def close(self) -> None:
        pass


class RealSenseCamera:
    """Colour frames from a RealSense (the D405 of bom/excluded.csv). Untested without the camera."""

    blocking = True

    def __init__(self, width: int = 640, height: int = 480, fps: int = CAMERA_HZ) -> None:
        import pyrealsense2 as rs

        self._pipe, config = rs.pipeline(), rs.config()
        config.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
        self._pipe.start(config)

    def read(self) -> np.ndarray | None:
        # get_data() is a view into a frame librealsense frees once the frameset goes: hold both while copying it out
        frames = self._pipe.wait_for_frames()
        colour = frames.get_color_frame()
        if not colour:
            return None
        return np.array(colour.get_data(), copy=True)

    def close(self) -> None:
        pipe, self._pipe = self._pipe, None
        if pipe is not None:
            pipe.stop()

    def __enter__(self) -> RealSenseCamera:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


class ViveTracker:
    """Pose of the first SteamVR generic tracker (the VIVE Tracker of bom/excluded.csv). Untested without it."""

    def __init__(self) -> None:
        import openvr

        self._vr, self._openvr = openvr.init(openvr.VRApplication_Other), openvr
        index = next((i for i in range(openvr.k_unMaxTrackedDeviceCount)
                      if self._vr.getTrackedDeviceClass(i) == openvr.TrackedDeviceClass_GenericTracker), None)  # fmt: skip
        if index is None:
            self.close()
            raise RuntimeError("no SteamVR generic tracker found")
        self._index = index

    def read(self) -> tuple[float, ...] | None:
        poses = self._vr.getDeviceToAbsoluteTrackingPose(self._openvr.TrackingUniverseStanding, 0.0,
                                                         self._openvr.k_unMaxTrackedDeviceCount)  # fmt: skip
        pose = poses[self._index]
        if not (pose.bDeviceIsConnected and pose.bPoseIsValid):
            return None
        m = np.array(pose.mDeviceToAbsoluteTracking.m)  # 3 x 4
        if not np.all(np.isfinite(m)):
            return None
        return (*(float(v) for v in m[:, 3]), *quaternion(m[:, :3]))

    def close(self) -> None:
        if self._vr is not None:
            self._vr = None
            self._openvr.shutdown()

    def __enter__(self) -> ViveTracker:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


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
        """Run the loop for `seconds` of the clock. Each stream is taken when its next time comes up.
        Refuses to record when the servo bus is down, skips invalid tracker poses, and decouples blocking
        real-time camera reads onto a background thread so 100 Hz joint logging never stalls (GLOVE1-FWA-9)."""
        if self.glove.query().get("bus") != "ok":
            raise GloveError("servo bus is down (hub switched off?): refusing to record empty joint samples")
        start = self.clock()
        end_ns = start + seconds * 1e9
        async_cam = self.camera is not None and getattr(self.camera, "blocking", True) and self.clock is time.monotonic_ns
        # only the streams that are there: an absent one left due at start, and the loop slept for zero, spinning
        period = {"joint": 1e9 / JOINT_HZ}
        if self.camera is not None and not async_cam:
            period["camera"] = 1e9 / CAMERA_HZ
        if self.tracker is not None:
            period["tracker"] = 1e9 / TRACKER_HZ
        due = dict.fromkeys(period, start)

        cam_stop = threading.Event()
        cam_frames: list[tuple[int, np.ndarray]] = []
        cam_err: list[BaseException] = []
        cam_thread: threading.Thread | None = None
        if async_cam:
            cam_period_s = 1.0 / CAMERA_HZ

            def _cam_worker() -> None:
                try:
                    while not cam_stop.is_set() and self.clock() < end_ns:
                        t_frame = time.monotonic()
                        frame = self.camera.read()
                        ts = self.clock()
                        if frame is not None and ts <= end_ns:
                            cam_frames.append((ts, frame))
                        wait_s = cam_period_s - (time.monotonic() - t_frame)
                        if wait_s > 0.0:
                            cam_stop.wait(wait_s)
                except BaseException as exc:
                    cam_err.append(exc)

            cam_thread = threading.Thread(target=_cam_worker, daemon=True)
            cam_thread.start()

        joint_samples = 0
        try:
            while (now := self.clock()) < end_ns:
                if cam_err:
                    raise cam_err[0]
                for stream in due:
                    if now < due[stream]:
                        continue
                    if stream == "joint":
                        self.sample_joints()
                        joint_samples += 1
                        if joint_samples % JOINT_HZ == 0 and self.glove.query().get("bus") != "ok":
                            raise GloveError("servo bus went down during recording")
                    elif stream == "camera":
                        frame = self.camera.read()
                        if frame is not None:
                            self.frames.append((self.clock(), frame))
                    else:
                        pose = self.tracker.read()
                        if pose is not None:
                            self.poses.append((self.clock(), pose))
                    due[stream] = max(due[stream] + period[stream], now)  # a slow read is no burst of catch-up samples
                self.sleep(max(0.0, (min(due.values()) - self.clock()) / 1e9))
        finally:
            if cam_thread is not None:
                cam_stop.set()
                cam_thread.join(timeout=2.0)
                self.frames.extend(cam_frames)
        if cam_err:
            raise cam_err[0]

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
