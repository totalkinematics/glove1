"""Run a policy on the glove (docs/decisions.md A4).

A policy is anything with act(observation) -> 13 servo-angle goals in degrees from home. The observation
is what the recorder stores, live: servo_deg, hand_deg, current_ma, frame, pose, t (seconds since start).
The runner sends each action as a position goal; the controller holds it with its own PD loop, inside its
joint limits and under its torque cap, and releases the joints if the runner stops talking.
"""

from __future__ import annotations

import importlib
import lzma
import struct
import threading
import time
import zipfile
import zlib
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np

from app.link import GloveClient, GloveError, SerialLink, State
from app.mapping import _preview, finite_real, finite_vector, validate_hand_size
from app.recorder import CAMERA_HZ, CAMERA_JOIN_TIMEOUT_S
from cad import kinematics as K
from cad import parameters as P


class ReplayPolicy:
    """Plays a recorded episode back: at time t it asks for the servo angles the recording had at t."""

    def __init__(self, episode: Path) -> None:
        try:
            with zipfile.ZipFile(episode, "r"):
                pass
            loaded = np.load(episode, allow_pickle=False)
        except zipfile.BadZipFile as exc:
            raise ValueError(f"episode {episode} is not a valid .npz archive: {exc}") from exc
        except (
            OSError,
            lzma.LZMAError,
            zipfile.LargeZipFile,
            struct.error,
            OverflowError,
            zlib.error,
            NotImplementedError,
            ValueError,
            EOFError,
            RuntimeError,
        ) as exc:
            raise ValueError(f"episode {episode} is corrupt or unreadable: {exc}") from exc
        if not isinstance(loaded, np.lib.npyio.NpzFile):
            if hasattr(loaded, "close"):
                loaded.close()
            raise ValueError(f"episode {episode} is not a valid .npz archive")
        try:
            with loaded as data:  # closes the file; the arrays are copied out below
                missing = sorted({"t_joint", "servo_deg", "joint_names"} - set(data.files))
                if missing:
                    raise ValueError(f"episode {episode} is missing required arrays: {', '.join(missing)}")
                raw_names = np.array(data["joint_names"])
                if raw_names.ndim != 1:
                    raise ValueError(f"episode {episode} joint_names must be 1-D, got shape {raw_names.shape}")
                names = [str(n) for n in raw_names]
                raw_t = np.array(data["t_joint"])
                raw_servo = np.array(data["servo_deg"])
        except (
            zipfile.BadZipFile,
            zipfile.LargeZipFile,
            lzma.LZMAError,
            struct.error,
            OverflowError,
            zlib.error,
            NotImplementedError,
            OSError,
            ValueError,
            EOFError,
            TypeError,
            KeyError,
            RuntimeError,
        ) as exc:
            if isinstance(exc, ValueError) and str(exc).startswith(f"episode {episode}"):
                raise
            raise ValueError(f"episode {episode} is corrupt or unreadable: {exc}") from exc
        if names != list(P.JOINT_NAMES):
            raise ValueError(f"episode {episode} was recorded with another joint table: {names}")
        if raw_t.dtype.kind not in ("i", "u", "f"):
            raise ValueError(f"episode {episode} timestamps t_joint must be real numeric values, got dtype {raw_t.dtype}")
        if raw_servo.dtype.kind not in ("i", "u", "f"):
            raise ValueError(f"episode {episode} servo_deg must be real numeric values, got dtype {raw_servo.dtype}")
        servo_deg = raw_servo.astype(np.float64)
        if raw_t.ndim != 1 or len(raw_t) == 0 or servo_deg.shape != (len(raw_t), len(P.JOINTS)):
            raise ValueError(f"episode {episode} has no joint samples, or servo_deg is {servo_deg.shape}, not (n, {len(P.JOINTS)})")
        if not np.all(np.isfinite(servo_deg)):
            raise ValueError(f"episode {episode} servo_deg contains non-finite values")
        if not np.all(np.abs(servo_deg) < 2.0e7):
            raise ValueError(f"episode {episode} servo_deg exceeds controller angle bound (< 2e7 deg)")
        if raw_t.dtype.kind in ("i", "u"):
            if len(raw_t) > 1 and not np.all(raw_t[1:] >= raw_t[:-1]):
                raise ValueError(f"episode {episode} timestamps t_joint must be finite and non-decreasing")
            span = int(raw_t[-1]) - int(raw_t[0])
            if raw_t.dtype.kind == "u":
                t_s = (raw_t - raw_t[0]).astype(np.float64) / 1e9
            elif span <= 0x7FFFFFFFFFFFFFFF:
                t_s = (raw_t.astype(np.int64) - np.int64(raw_t[0])).astype(np.float64) / 1e9
            else:
                t0 = int(raw_t[0])
                t_s = np.fromiter(((int(x) - t0) / 1e9 for x in raw_t), dtype=np.float64, count=len(raw_t))
        else:
            if not np.all(np.isfinite(raw_t)):
                raise ValueError(f"episode {episode} timestamps t_joint must be finite and non-decreasing")
            t_f64 = raw_t.astype(np.float64)
            if not np.all(np.isfinite(t_f64)) or (len(t_f64) > 1 and not np.all(t_f64[1:] >= t_f64[:-1])):
                raise ValueError(f"episode {episode} timestamps t_joint must be finite and non-decreasing")
            with np.errstate(over="ignore", invalid="ignore"):
                delta = t_f64 - t_f64[0]
                t_s = delta / 1e9
            if not np.all(np.isfinite(delta)):
                raise ValueError(f"episode {episode} timestamps t_joint span overflows float64")
        if not np.all(np.isfinite(t_s)) or (len(t_s) > 1 and not np.all(t_s[1:] >= t_s[:-1])):
            raise ValueError(f"episode {episode} timestamps t_joint must produce finite non-decreasing relative times")
        self.t = t_s
        self.servo_deg = servo_deg

    def act(self, observation: Mapping[str, object]) -> np.ndarray:
        if not isinstance(observation, Mapping) or "t" not in observation:
            raise ValueError("observation must be a mapping containing 't'")
        t_val = finite_real(observation["t"], "observation time t")
        if t_val < self.t[0]:
            return self.servo_deg[0].copy()
        if t_val >= self.t[-1]:
            return self.servo_deg[-1].copy()
        idx = int(np.searchsorted(self.t, t_val, side="right"))
        t0 = float(self.t[idx - 1])
        t1 = float(self.t[idx])
        dt = t1 - t0
        if not (dt > 0.0):
            return self.servo_deg[idx].copy()
        alpha = (t_val - t0) / dt
        if not (alpha > 0.0):
            return self.servo_deg[idx - 1].copy()
        if alpha >= 1.0:
            return self.servo_deg[idx].copy()
        return (1.0 - alpha) * self.servo_deg[idx - 1] + alpha * self.servo_deg[idx]


def load_policy(spec: str):
    """'path/to/episode.npz' for a replay, or 'package.module:factory' for a factory that returns a policy."""
    if spec.endswith(".npz"):
        return ReplayPolicy(Path(spec))
    module, sep, factory = spec.partition(":")
    if not sep or not module.strip() or not factory.strip() or ":" in factory or module.startswith("."):
        raise ValueError(f"invalid policy spec {spec!r}: expected 'path/to/episode.npz' or 'package.module:factory'")
    fn = getattr(importlib.import_module(module), factory)
    if not callable(fn):
        raise ValueError(f"policy factory {spec!r} is not callable")
    policy = fn()
    if not callable(getattr(policy, "act", None)):
        raise ValueError(f"policy from {spec!r} ({policy!r}) must define a callable act(observation) method")
    return policy


class Runner:
    def __init__(self, glove: GloveClient, policy, camera=None, tracker=None, size: str = "M", hz: float = 50.0,
                 clock: Callable[[], int] = time.monotonic_ns, sleep: Callable[[float], None] = time.sleep,
                 allow_execution: bool = False, require_home: bool | None = None) -> None:  # fmt: skip
        """allow_execution: accept a controller in execution mode, for a bench run with nothing in the glove.
        hz must be above 1000 / LINK_TIMEOUT_MS: a slower runner would have the controller release between steps."""
        if not callable(getattr(policy, "act", None)):
            raise ValueError(f"policy {policy!r} must define a callable act(observation) method")
        hz_f = finite_real(hz, "hz")
        if not (hz_f > 1000.0 / P.LINK_TIMEOUT_MS):  # also refuses 0, nan and inf (no period at all)
            raise ValueError(f"hz {hz_f} must be above {1000.0 / P.LINK_TIMEOUT_MS:g}: the controller releases after {P.LINK_TIMEOUT_MS} ms")
        hand = validate_hand_size(size)
        self.glove, self.policy, self.camera, self.tracker = glove, policy, camera, tracker
        self.allow_execution = allow_execution
        self.require_home = require_home
        self.hand, self.period_ns, self.clock, self.sleep = hand, 1e9 / hz_f, clock, sleep
        self._cam_thread: threading.Thread | None = None
        self._cam_lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._async_cam = False

    @property
    def camera_thread_alive(self) -> bool:
        return self._cam_thread is not None and self._cam_thread.is_alive()

    def observe(self, state: State, t: float) -> dict:
        try:
            hand = K.hand_angles(self.hand, state.named())
            hand_deg = np.array([hand[n] for n in K.HAND_NAMES])
        except K.Unreachable:
            hand_deg = None  # bench/execution servo-limit corners need not correspond to an anatomical pose (GLOVE1-FWA-13)
        pose_raw = self.tracker.read() if self.tracker is not None else None
        if self._async_cam:
            with self._cam_lock:
                frame = self._latest_frame
        else:
            frame = self.camera.read() if self.camera is not None else None
        return {
            "t": t, "servo_deg": np.array(state.angles), "hand_deg": hand_deg,
            "current_ma": np.array(state.currents),
            "frame": frame,
            "pose": np.array(pose_raw) if pose_raw is not None else None,
        }  # fmt: skip

    def _abort_glove_enabled(self) -> None:
        try:
            self.glove.stop()
        except Exception:
            pass
        raise GloveError("the glove's joints are already enabled: release the glove (X) before running a policy")

    def run(self, seconds: float) -> list[State]:
        """Run the policy for `seconds`, then release the joints. Returns the states seen.
        Decouples blocking real-time camera reads onto a background thread so 50 Hz position commands never
        stall or trip the controller's 100 ms link timeout (Council R6, CARBON-R6-2)."""
        seconds_f = finite_real(seconds, "seconds")
        if not (seconds_f > 0.0):
            raise ValueError(f"seconds must be a finite positive number, got {_preview(seconds)}")
        if self.camera_thread_alive:
            raise RuntimeError("previous camera reader thread is still running")
        # Query first so an unexpectedly enabled glove is disarmed via X before check() refreshes the 100 ms link
        # timer and raises, and latch homed=1 before enable() so mid-handshake resets fail closed (CARBON-R25-1/2).
        q_init = self.glove.query()
        if q_init.get("en") != "0":
            self._abort_glove_enabled()
        req_home = isinstance(self.glove.link, SerialLink) if self.require_home is None else bool(self.require_home)
        if q_init.get("homed") == "1" and self.require_home is not False:
            req_home = True
        self.glove.check(
            allow_execution=self.allow_execution,
            require_home=req_home,
            refuse_enabled=True,
        )
        states: list[State] = []
        async_cam = self.camera is not None and getattr(self.camera, "blocking", True) and self.clock is time.monotonic_ns
        cam_stop = threading.Event()
        cam_err: list[BaseException] = []
        cam_thread: threading.Thread | None = None
        cam_hung = False
        run_err: BaseException | None = None
        try:
            state = self.glove.enable()
            q_en = self.glove.query()
            if q_en.get("en") != "1":
                raise GloveError(f"the glove did not stay enabled ({q_en.get('reason', 'unknown')}): aborting policy run")
            self.glove._validate_status(q_en, allow_execution=self.allow_execution, require_home=req_home)
            start = self.clock()
            end_ns = start + seconds_f * 1e9
            if async_cam:
                cam_period_s = 1.0 / CAMERA_HZ
                with self._cam_lock:
                    self._latest_frame = None
                self._async_cam = True

                def _cam_worker() -> None:
                    try:
                        while not cam_stop.is_set() and self.clock() < end_ns:
                            t_frame = time.monotonic()
                            frame = self.camera.read()
                            if frame is not None and not cam_stop.is_set():
                                with self._cam_lock:
                                    self._latest_frame = frame
                            wait_s = cam_period_s - (time.monotonic() - t_frame)
                            if wait_s > 0.0:
                                cam_stop.wait(wait_s)
                    except BaseException as exc:
                        with self._cam_lock:
                            cam_err.append(exc)

                cam_thread = threading.Thread(target=_cam_worker, daemon=True)
                self._cam_thread = cam_thread
                cam_thread.start()

            while (now := self.clock()) < end_ns:
                if async_cam:
                    with self._cam_lock:
                        err = cam_err[0] if cam_err else None
                    if err is not None:
                        raise err
                raw_action = self.policy.act(self.observe(state, (now - start) / 1e9))
                action = finite_vector(
                    raw_action,
                    len(P.JOINTS),
                    "policy action",
                    message=f"a policy must return {len(P.JOINTS)} finite servo angles",
                )
                state = self.glove.position(action)
                states.append(state)
                self.sleep(max(0.0, (now + self.period_ns - self.clock()) / 1e9))
        except BaseException as exc:
            run_err = exc
            cam_stop.set()
            try:
                self.glove.stop()
            except Exception:
                pass
            raise
        else:
            cam_stop.set()
            self.glove.stop()
        finally:
            cam_stop.set()
            if cam_thread is not None:
                cam_thread.join(timeout=CAMERA_JOIN_TIMEOUT_S)
                if cam_thread.is_alive():
                    cam_hung = True
                else:
                    self._cam_thread = None
            self._async_cam = False
            with self._cam_lock:
                self._latest_frame = None
                err = cam_err[0] if cam_err else None
        if run_err is None:
            if err is not None:
                raise err
            if cam_hung:
                raise RuntimeError("camera reader thread did not stop cleanly")
        return states
