"""Run a policy on the glove (docs/decisions.md A4).

A policy is anything with act(observation) -> 13 servo-angle goals in degrees from home. The observation
is what the recorder stores, live: servo_deg, hand_deg, current_ma, frame, pose, t (seconds since start).
The runner sends each action as a position goal; the controller holds it with its own PD loop, inside its
joint limits and under its torque cap, and releases the joints if the runner stops talking.
"""

from __future__ import annotations

import importlib
import math
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from app.link import GloveClient, State
from cad import kinematics as K
from cad import parameters as P


class ReplayPolicy:
    """Plays a recorded episode back: at time t it asks for the servo angles the recording had at t."""

    def __init__(self, episode: Path) -> None:
        with np.load(episode) as data:  # closes the file; the arrays are copied out below
            names = [str(n) for n in data["joint_names"]] if "joint_names" in data else None
            t_joint, servo_deg = np.array(data["t_joint"]), np.array(data["servo_deg"], float)
        if names != list(P.JOINT_NAMES):
            raise ValueError(f"episode {episode} was recorded with another joint table: {names}")
        if t_joint.ndim != 1 or len(t_joint) == 0 or servo_deg.shape != (len(t_joint), len(P.JOINTS)):
            raise ValueError(f"episode {episode} has no joint samples, or servo_deg is {servo_deg.shape}, not (n, {len(P.JOINTS)})")
        if not np.all(np.isfinite(t_joint)) or (len(t_joint) > 1 and not np.all(np.diff(t_joint) >= 0)):
            raise ValueError(f"episode {episode} timestamps t_joint must be finite and non-decreasing")
        if not np.all(np.isfinite(servo_deg)):
            raise ValueError(f"episode {episode} servo_deg contains non-finite values")
        self.t = (t_joint - t_joint[0]) / 1e9
        self.servo_deg = servo_deg

    def act(self, observation: dict) -> np.ndarray:
        return np.array([np.interp(observation["t"], self.t, self.servo_deg[:, j]) for j in range(self.servo_deg.shape[1])])


def load_policy(spec: str):
    """'path/to/episode.npz' for a replay, or 'package.module:factory' for a factory that returns a policy."""
    if spec.endswith(".npz"):
        return ReplayPolicy(Path(spec))
    module, _, factory = spec.partition(":")
    return getattr(importlib.import_module(module), factory)()


class Runner:
    def __init__(self, glove: GloveClient, policy, camera=None, tracker=None, size: str = "M", hz: float = 50.0,
                 clock: Callable[[], int] = time.monotonic_ns, sleep: Callable[[float], None] = time.sleep,
                 allow_execution: bool = False) -> None:  # fmt: skip
        """allow_execution: accept a controller in execution mode, for a bench run with nothing in the glove.
        hz must be above 1000 / LINK_TIMEOUT_MS: a slower runner would have the controller release between steps."""
        if not (math.isfinite(hz) and hz > 1000.0 / P.LINK_TIMEOUT_MS):  # also refuses 0, nan and inf (no period at all)
            raise ValueError(f"hz {hz} must be above {1000.0 / P.LINK_TIMEOUT_MS:g}: the controller releases after {P.LINK_TIMEOUT_MS} ms")
        self.glove, self.policy, self.camera, self.tracker = glove, policy, camera, tracker
        self.allow_execution = allow_execution
        self.hand, self.period_ns, self.clock, self.sleep = P.HANDS[size], 1e9 / hz, clock, sleep

    def observe(self, state: State, t: float) -> dict:
        try:
            hand = K.hand_angles(self.hand, state.named())
            hand_deg = np.array([hand[n] for n in K.HAND_NAMES])
        except K.Unreachable:
            hand_deg = None  # bench/execution servo-limit corners need not correspond to an anatomical pose (GLOVE1-FWA-13)
        pose_raw = self.tracker.read() if self.tracker is not None else None
        return {
            "t": t, "servo_deg": np.array(state.angles), "hand_deg": hand_deg,
            "current_ma": np.array(state.currents),
            "frame": self.camera.read() if self.camera is not None else None,
            "pose": np.array(pose_raw) if pose_raw is not None else None,
        }  # fmt: skip

    def run(self, seconds: float) -> list[State]:
        """Run the policy for `seconds`, then release the joints. Returns the states seen."""
        self.glove.check(allow_execution=self.allow_execution)
        states: list[State] = []
        try:
            state = self.glove.enable()
            start = self.clock()
            while (now := self.clock()) - start < seconds * 1e9:
                action = np.asarray(self.policy.act(self.observe(state, (now - start) / 1e9)), float)
                if action.shape != (len(P.JOINTS),) or not np.all(np.isfinite(action)):
                    raise ValueError("a policy must return 13 finite servo angles")
                state = self.glove.position(action)
                states.append(state)
                self.sleep(max(0.0, (now + self.period_ns - self.clock()) / 1e9))
        except BaseException:
            try:
                self.glove.stop()
            except Exception:
                pass
            raise
        else:
            self.glove.stop()
        return states
