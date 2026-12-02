"""Run a policy on the glove (docs/decisions.md A4).

A policy is anything with act(observation) -> 13 servo-angle goals in degrees from home. The observation
is what the recorder stores, live: servo_deg, hand_deg, current_ma, frame, pose, t (seconds since start).
The runner sends each action as a position goal; the controller holds it with its own PD loop, inside its
joint limits and under its torque cap, and releases the joints if the runner stops talking.
"""

from __future__ import annotations

import importlib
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
        data = np.load(episode)
        self.t = (data["t_joint"] - data["t_joint"][0]) / 1e9
        self.servo_deg = data["servo_deg"]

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
        """allow_execution: accept a controller in execution mode, for a bench run with nothing in the glove."""
        self.glove, self.policy, self.camera, self.tracker = glove, policy, camera, tracker
        self.allow_execution = allow_execution
        self.hand, self.period_ns, self.clock, self.sleep = P.HANDS[size], 1e9 / hz, clock, sleep

    def observe(self, state: State, t: float) -> dict:
        hand = K.hand_angles(self.hand, state.named())
        return {
            "t": t, "servo_deg": np.array(state.angles), "hand_deg": np.array([hand[n] for n in K.HAND_NAMES]),
            "current_ma": np.array(state.currents),
            "frame": self.camera.read() if self.camera is not None else None,
            "pose": np.array(self.tracker.read()) if self.tracker is not None else None,
        }  # fmt: skip

    def run(self, seconds: float) -> list[State]:
        """Run the policy for `seconds`, then release the joints. Returns the states seen."""
        self.glove.check(allow_execution=self.allow_execution)
        state, states = self.glove.enable(), []
        start = self.clock()
        try:
            while (now := self.clock()) - start < seconds * 1e9:
                action = np.asarray(self.policy.act(self.observe(state, (now - start) / 1e9)), float)
                if action.shape != (len(P.JOINTS),) or not np.all(np.isfinite(action)):
                    raise ValueError("a policy must return 13 finite servo angles")
                state = self.glove.position(action)
                states.append(state)
                self.sleep(max(0.0, (now + self.period_ns - self.clock()) / 1e9))
        finally:
            self.glove.stop()
        return states
