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
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from app.io_utils import atomic_write, validate_output_path
from app.link import GloveClient, GloveError, SerialLink
from app.mapping import _preview, finite_real, hand_angles_with_overshoot, hand_size_overshoot_hint, validate_hand_size
from cad import kinematics as K
from cad import parameters as P

JOINT_HZ, CAMERA_HZ, TRACKER_HZ = 100, 30, 100
CAMERA_START_TIMEOUT_MS = 5000  # cold-start stream warmup exceeds steady-state CAMERA_TIMEOUT_MS
CAMERA_TIMEOUT_MS = 200  # bounded wait_for_frames timeout (6x 30 Hz period, << CAMERA_JOIN_TIMEOUT_S)
CAMERA_JOIN_TIMEOUT_S = 2.0


def _stop_camera_thread(
    cam_thread: threading.Thread | None,
    cam_stop: threading.Event,
    timeout_s: float = CAMERA_JOIN_TIMEOUT_S,
) -> bool:
    """Signal cam_stop and join cam_thread if started; return True iff a joined thread is still alive.

    Calling cam_stop.set() unconditionally first establishes a happens-before edge: if a newly spawned OS
    thread was interrupted inside Thread.start() before _started.set(), it observes cam_stop.is_set() on
    entry to _cam_worker() and exits without touching the camera, while any thread that already reached
    _started.set() is joined cleanly before returning. Returning True only when join() actually ran and
    timed out ensures an unjoined startup-race thread is never misclassified as hung (NEON-R43-2,
    CARBON-R43-1, CARBON-R44-1).
    """
    cam_stop.set()
    if cam_thread is None:
        return False
    joined = False
    started = getattr(cam_thread, "_started", None)
    if cam_thread.is_alive() or (started.is_set() if started is not None else cam_thread.ident is not None):
        try:
            cam_thread.join(timeout=timeout_s)
            joined = True
        except RuntimeError:
            if cam_thread.is_alive():
                cam_thread.join(timeout=timeout_s)
                joined = True
    if not joined and cam_thread.is_alive():
        cam_thread.join(timeout=timeout_s)
        joined = True
    return cam_thread.is_alive() if joined else False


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

    def __init__(self, width: int = 640, height: int = 480, fps: int = CAMERA_HZ,
                 timeout_ms: int = CAMERA_TIMEOUT_MS,
                 start_timeout_ms: int = CAMERA_START_TIMEOUT_MS) -> None:  # fmt: skip
        import pyrealsense2 as rs

        self._timeout_ms = timeout_ms
        self._pipe, config = rs.pipeline(), rs.config()
        config.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
        self._pipe.start(config)
        try:
            self._pipe.wait_for_frames(start_timeout_ms)
        except BaseException:
            try:
                self.close()
            except Exception:
                pass
            raise

    def read(self) -> np.ndarray | None:
        pipe = self._pipe
        if pipe is None:
            return None
        # Bounded timeout prevents 5 s librealsense stalls on disconnect; hold frameset while copying buffer out.
        frames = pipe.wait_for_frames(self._timeout_ms)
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
        try:
            index = next((i for i in range(openvr.k_unMaxTrackedDeviceCount)
                          if self._vr.getTrackedDeviceClass(i) == openvr.TrackedDeviceClass_GenericTracker), None)  # fmt: skip
            if index is None:
                raise RuntimeError("no SteamVR generic tracker found")
        except BaseException:
            try:
                self.close()
            except Exception:
                pass
            raise
        self._index = index

    def read(self) -> tuple[float, ...] | None:
        vr = self._vr
        if vr is None:
            return None
        poses = vr.getDeviceToAbsoluteTrackingPose(self._openvr.TrackingUniverseStanding, 0.0,
                                                   self._openvr.k_unMaxTrackedDeviceCount)  # fmt: skip
        pose = poses[self._index]
        if not (pose.bDeviceIsConnected and pose.bPoseIsValid):
            return None
        m = np.array(pose.mDeviceToAbsoluteTracking.m)  # 3 x 4
        if not np.all(np.isfinite(m)):
            return None
        return (*(float(v) for v in m[:, 3]), *quaternion(m[:, :3]))

    def close(self) -> None:
        vr, self._vr = self._vr, None
        if vr is not None:
            self._openvr.shutdown()

    def __enter__(self) -> ViveTracker:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


MAX_CONSECUTIVE_STALE = 3
"""Consecutive failed firmware ticks (`bus_err` from `Q`, matching firmware `BUS_ERROR_LIMIT = 3`) before Recorder
aborts on a sustained bus outage: never aborts on 1-2 missed ticks regardless of host phase, 20 ms span, or
separated single-tick misses (OPUS-R9-1, OPUS-R10-2)."""
_MAX_CLOCK_SKEW_MS = 100.0


def validate_episode_output_path(path: str | Path) -> Path:
    """Validate and normalize an episode output path to `.npz`, rejecting directories, non-regular files,
    broken symlinks, invalid ancestors, overlong names/paths, and unwritable targets or parent directories."""
    return validate_output_path(path, label="episode output path", suffix=".npz", temp_suffix=".tmp.npz")


class Recorder:
    """Samples the three streams at their own rates from one loop, all stamped by `clock` (nanoseconds)."""

    def __init__(self, glove: GloveClient, camera=None, tracker=None, size: str = "M",
                 clock: Callable[[], int] = time.monotonic_ns, sleep: Callable[[float], None] = time.sleep,
                 require_home: bool | None = None) -> None:  # fmt: skip
        self.hand = validate_hand_size(size)
        self.glove, self.camera, self.tracker, self.size = glove, camera, tracker, size
        self.clock, self.sleep = clock, sleep
        self.require_home = require_home
        self._cam_thread: threading.Thread | None = None
        self._in_record: bool = False
        self._record_require_homed: bool = False
        self._saw_homed: bool = False
        self._last_glove_ms: int | None = None
        self._last_host_ns: int | None = None
        self.reset()

    @property
    def camera_thread_alive(self) -> bool:
        return self._cam_thread is not None and self._cam_thread.is_alive()

    def reset(self) -> None:
        self.joint, self.frames, self.poses = [], [], []
        self.model_overshoot_samples = 0
        self._last_glove_ms = None
        self._last_host_ns = None
        self._saw_homed = False

    def _effective_require_homed(self) -> bool:
        return self._record_require_homed or self._saw_homed or (
            isinstance(self.glove.link, SerialLink) if self.require_home is None else bool(self.require_home)
        )

    def _validate_worn_query(self, q: dict[str, str]) -> None:
        if q.get("en") != "0":
            self._abort_enabled()
        self.glove._validate_status(q, allow_execution=False, require_home=False)

    def _append_joint(self, s) -> None:
        named = s.named()
        try:
            hand, overshoot = hand_angles_with_overshoot(self.hand, named)
        except K.Unreachable:
            if self._effective_require_homed():
                q = self.glove.query()
                self._validate_worn_query(q)
                if q.get("homed") != "1":
                    raise GloveError("controller reset during recording (home lost)") from None
            raise
        if overshoot:
            self.model_overshoot_samples += 1
        self.joint.append((s.host_ns, s.glove_ms, s.angles, tuple(hand[n] for n in K.HAND_NAMES), s.currents))

    def _abort_enabled(self) -> None:
        """Release active torque immediately and abort recording: recording is a worn, unpowered workflow."""
        try:
            self.glove.stop()
        except Exception:
            pass
        raise GloveError("joints are enabled: release the glove (X) before recording")

    def _check_stale_or_abort(
        self, msg: str, *, require_homed: bool = False, home_was_known: bool = True
    ) -> tuple[bool, int, dict[str, str]]:
        """Consult the controller's authoritative saturating `bus_err` count on a stale sample (OPUS-R10-2, CARBON-R11-2/3).
        Returns `(recovered, bus_err, query)` where `recovered` is True when `bus == 'ok'`, and raises GloveError once
        consecutive failed firmware ticks reach `MAX_CONSECUTIVE_STALE` or if a homed controller resets."""
        q = self.glove.query()
        self._validate_worn_query(q)
        if require_homed and q.get("homed") != "1":
            if home_was_known:
                raise GloveError("controller reset during recording (home lost)")
            raise GloveError("the controller has no home set; calibrate or pass --home before recording")
        if q["bus"] == "ok":
            return True, 0, q
        err_ticks = int(q["bus_err"])
        if err_ticks >= MAX_CONSECUTIVE_STALE:
            raise GloveError(msg)
        return False, err_ticks, q

    def sample_joints(self) -> None:
        s = self.glove.heartbeat()  # also keeps the link alive: recording never drives the joints
        if s.enabled:
            self._abort_enabled()
        req_homed = self._effective_require_homed()
        clock_jump = False
        if self._last_glove_ms is not None:
            elapsed_ms = (s.glove_ms - self._last_glove_ms) & 0xFFFFFFFF
            clock_jump = elapsed_ms >= 0x80000000
            if not clock_jump and self._last_host_ns is not None:
                host_elapsed_ms = (s.host_ns - self._last_host_ns) / 1e6
                clock_jump = host_elapsed_ms < 0.0 or abs(elapsed_ms - host_elapsed_ms) > _MAX_CLOCK_SKEW_MS
        home_was_known = self._record_require_homed or self._saw_homed
        if not s.fresh:
            _, _, q = self._check_stale_or_abort(
                "servo bus went down during recording (stale joint sample)",
                require_homed=req_homed,
                home_was_known=home_was_known,
            )
            if q.get("homed") == "1":
                self._saw_homed = True
            self._last_glove_ms = s.glove_ms
            self._last_host_ns = s.host_ns
            return  # tolerate 1..2 transient missed firmware ticks without logging frozen angles (OPUS-R8-1/R10-2)
        observed_homed = False
        if not self._in_record or clock_jump:
            q = self.glove.query()
            self._validate_worn_query(q)
            if req_homed and q.get("homed") != "1":
                if home_was_known:
                    raise GloveError("controller reset during recording (home lost)")
                raise GloveError("the controller has no home set; calibrate or pass --home before recording")
            observed_homed = q.get("homed") == "1"
        self._append_joint(s)
        if observed_homed:
            self._saw_homed = True
        self._last_glove_ms = s.glove_ms
        self._last_host_ns = s.host_ns

    def record(self, seconds: float) -> None:
        """Run the loop for `seconds` of the clock. Each stream is taken when its next time comes up.
        Refuses to record when the servo bus is down or joints are enabled, skips invalid tracker poses, and
        decouples blocking real-time camera reads onto a background thread so 100 Hz joint logging never stalls (GLOVE1-FWA-9)."""
        seconds_f = finite_real(seconds, "seconds")
        if not (seconds_f > 0.0):
            raise ValueError(f"seconds must be a finite positive number, got {_preview(seconds)}")
        if self.camera_thread_alive:
            raise RuntimeError("previous camera reader thread is still running")
        require_home = self._effective_require_homed()
        q_chk = self.glove.check(
            allow_execution=False,
            require_home=True if require_home else self.require_home,
            refuse_enabled=True,
        )  # recording is worn: refuse enabled/execution/mismatched-limits/unhomed controller (safety S1, DF-M1)
        if q_chk.get("bus") != "ok":
            raise GloveError("servo bus is down (hub switched off?): refusing to record empty joint samples")
        was_homed = require_home or q_chk.get("homed") == "1"
        saw_homed_before = self._saw_homed
        last_glove_ms_before = self._last_glove_ms
        last_host_ns_before = self._last_host_ns
        joint_start = len(self.joint)
        frames_start = len(self.frames)
        poses_start = len(self.poses)
        overshoot_start = self.model_overshoot_samples
        start = self.clock()
        end_ns = start + seconds_f * 1e9
        async_cam = self.camera is not None and getattr(self.camera, "blocking", True) and self.clock is time.monotonic_ns
        # only the streams that are there: an absent one left due at start, and the loop slept for zero, spinning
        period = {"joint": 1e9 / JOINT_HZ}
        if self.camera is not None and not async_cam:
            period["camera"] = 1e9 / CAMERA_HZ
        if self.tracker is not None:
            period["tracker"] = 1e9 / TRACKER_HZ
        due = dict.fromkeys(period, start)

        cam_stop = threading.Event()
        cam_lock = threading.Lock()
        cam_frames: list[tuple[int, np.ndarray]] = []
        cam_err: list[BaseException] = []
        cam_thread: threading.Thread | None = None
        cam_hung = False
        err: BaseException | None = None
        succeeded = False
        joined = False
        try:
            self._in_record = True
            self._record_require_homed = was_homed
            if was_homed:
                self._saw_homed = True
            self._last_glove_ms = None
            self._last_host_ns = None
            if async_cam:
                cam_period_s = 1.0 / CAMERA_HZ

                def _cam_worker() -> None:
                    try:
                        while not cam_stop.is_set() and self.clock() < end_ns:
                            t_frame = time.monotonic()
                            frame = self.camera.read()
                            ts = self.clock()
                            if frame is not None and ts <= end_ns:
                                with cam_lock:
                                    cam_frames.append((ts, frame))
                            wait_s = cam_period_s - (time.monotonic() - t_frame)
                            if wait_s > 0.0:
                                cam_stop.wait(wait_s)
                    except BaseException as exc:
                        with cam_lock:
                            cam_err.append(exc)

                t = threading.Thread(target=_cam_worker, daemon=True)
                cam_thread = self._cam_thread = t
                t.start()
            while (now := self.clock()) < end_ns:
                with cam_lock:
                    loop_err = cam_err[0] if cam_err else None
                if loop_err is not None:
                    raise loop_err
                for stream in due:
                    if now < due[stream]:
                        continue
                    if stream == "joint":
                        self.sample_joints()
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
            # Unified post-loop tail check and minimum-sample settle loop (OPUS-R10-2, CARBON-R11-1):
            # - Zero extra H traffic on normal recordings (`bus=ok` with >= 1 captured joint sample).
            # - Sleeps only *before* subsequent retries (never sleeping after the final poll without re-checking).
            # - Tolerates 1-2 missed firmware ticks (including early OS timer wakeup, separated 1-tick misses where
            #   >= 40 ms of controller and host monotonic clock elapses with 0 < bus_err < 3 proving an intervening
            #   good tick, and an async single-tick miss on short recordings needing their first fresh sample), while
            #   aborting on any sustained outage (`bus_err >= MAX_CONSECUTIVE_STALE`) or stalled controller.
            q_tail = self.glove.query()
            self._validate_worn_query(q_tail)
            if self._effective_require_homed() and q_tail.get("homed") != "1":
                raise GloveError("controller reset during recording (home lost)")
            if q_tail.get("homed") == "1":
                self._saw_homed = True
            if q_tail["bus"] != "ok" and int(q_tail["bus_err"]) >= MAX_CONSECUTIVE_STALE:
                raise GloveError("servo bus went down during recording")
            if q_tail["bus"] != "ok" or len(self.joint) == joint_start:
                max_polls = 16
                first_stale: tuple[int, int] | None = None
                recovery_span_ms = (MAX_CONSECUTIVE_STALE + 1) * P.CONTROL_PERIOD_MS
                for poll_idx in range(max_polls):
                    if poll_idx > 0:
                        self.sleep(1.0 / JOINT_HZ)
                    s = self.glove.heartbeat()
                    if s.enabled:
                        self._abort_enabled()
                    if s.fresh:
                        q_fresh = self.glove.query()
                        self._validate_worn_query(q_fresh)
                        if self._effective_require_homed() and q_fresh.get("homed") != "1":
                            raise GloveError("controller reset during recording (home lost)")
                        if q_fresh.get("homed") == "1":
                            self._saw_homed = True
                        if len(self.joint) == joint_start:
                            self._append_joint(s)
                        self._last_glove_ms = s.glove_ms
                        self._last_host_ns = s.host_ns
                        break
                    recovered, err_ticks, q_poll = self._check_stale_or_abort(
                        "servo bus went down during recording",
                        require_homed=self._effective_require_homed(),
                    )
                    if q_poll.get("homed") == "1":
                        self._saw_homed = True
                    if recovered:
                        if len(self.joint) > joint_start:
                            self._last_glove_ms = s.glove_ms
                            self._last_host_ns = s.host_ns
                            break
                        first_stale = None
                        continue
                    if first_stale is None:
                        first_stale = (s.glove_ms, s.host_ns)
                    else:
                        elapsed_ms = (s.glove_ms - first_stale[0]) & 0xFFFFFFFF
                        host_elapsed_ms = (s.host_ns - first_stale[1]) / 1e6
                        if (
                            elapsed_ms >= 0x80000000
                            or host_elapsed_ms < 0.0
                            or abs(elapsed_ms - host_elapsed_ms) > _MAX_CLOCK_SKEW_MS
                        ):
                            # Signed backward glove_ms jump or large forward clock skew (e.g. >=24.85 d uptime reboot
                            # wraparound): re-anchor and keep polling so wraparound never satisfies recovery_span_ms.
                            first_stale = (s.glove_ms, s.host_ns)
                        elif (
                            len(self.joint) > joint_start
                            and err_ticks > 0
                            and q_poll.get("reason") != "fault"
                            and elapsed_ms >= recovery_span_ms
                            and host_elapsed_ms >= recovery_span_ms
                        ):
                            # At least MAX_CONSECUTIVE_STALE ticks elapsed on both controller and host monotonic clocks
                            # yet bus_err < 3: at least one good firmware tick occurred in between (separated misses).
                            self._last_glove_ms = s.glove_ms
                            self._last_host_ns = s.host_ns
                            break
                else:
                    msg = (
                        "servo bus went down during recording (no fresh joint samples)"
                        if len(self.joint) == joint_start
                        else "servo bus went down during recording"
                    )
                    raise GloveError(msg)
            succeeded = True
        finally:
            self._in_record = False
            self._record_require_homed = False
            try:
                if _stop_camera_thread(cam_thread, cam_stop, CAMERA_JOIN_TIMEOUT_S):
                    cam_hung = True
                else:
                    self._cam_thread = None
                with cam_lock:
                    err = cam_err[0] if cam_err else None
                joined = True
            finally:
                if succeeded and joined and err is None and not cam_hung:
                    if cam_thread is not None:
                        with cam_lock:
                            self.frames.extend(cam_frames)
                else:
                    del self.joint[joint_start:]
                    del self.frames[frames_start:]
                    del self.poses[poses_start:]
                    self.model_overshoot_samples = overshoot_start
                    self._saw_homed = saw_homed_before
                    self._last_glove_ms = last_glove_ms_before
                    self._last_host_ns = last_host_ns_before
        if err is not None:
            raise err
        if cam_hung:
            raise RuntimeError("camera reader thread did not stop cleanly")
        take_overshoot = self.model_overshoot_samples - overshoot_start
        if take_overshoot > 0:
            noun = "sample" if take_overshoot == 1 else "samples"
            print(
                f"note: {take_overshoot} {noun} exceeded the size-{self.size} hand model in a tight fist: "
                f"{hand_size_overshoot_hint(self.size)}",
                file=sys.stderr,
            )

    def save(self, path: Path) -> Path:
        out = validate_episode_output_path(path)
        servo_deg = np.array([r[2] for r in self.joint], float) if self.joint else np.empty((0, len(P.JOINTS)), float)
        hand_deg = np.array([r[3] for r in self.joint], float) if self.joint else np.empty((0, len(K.HAND_NAMES)), float)
        current_ma = np.array([r[4] for r in self.joint], float) if self.joint else np.empty((0, len(P.JOINTS)), float)
        frames = np.array([f[1] for f in self.frames], np.uint8) if self.frames else np.empty((0, 0, 0, 3), np.uint8)
        pose = np.array([p[1] for p in self.poses], float) if self.poses else np.empty((0, 7), float)
        t_joint = np.array([r[0] for r in self.joint], np.int64)
        glove_ms = np.array([r[1] for r in self.joint], np.int64)
        t_camera = np.array([f[0] for f in self.frames], np.int64)
        t_tracker = np.array([p[0] for p in self.poses], np.int64)
        joint_names = np.array(P.JOINT_NAMES)
        hand_names = np.array(K.HAND_NAMES)
        size = np.array(self.size)
        rates = np.array([JOINT_HZ, CAMERA_HZ, TRACKER_HZ])

        def _write(fh) -> None:
            np.savez_compressed(
                fh,
                t_joint=t_joint, glove_ms=glove_ms,
                servo_deg=servo_deg, hand_deg=hand_deg, current_ma=current_ma,
                t_camera=t_camera, frames=frames,
                t_tracker=t_tracker, pose=pose,
                joint_names=joint_names, hand_names=hand_names, size=size,
                rates=rates,
            )  # fmt: skip

        atomic_write(out, _write, mode="wb", suffix=".tmp.npz", label="episode output path")
        return out
