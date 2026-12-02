"""Joint-level teleoperation of hand1, with a force-feedback path (docs/decisions.md A1, A3).

Each cycle: read the glove, turn its servo angles into the operator's joint angles through the linkage,
map them to hand1's 18 joints, send them; read hand1's joint load, map it back to the operator's joints and
through the linkage to servo currents, send those to the glove. The glove's controller clamps whatever
arrives to its cap, so nothing here is a safety limit; the bridge scales each arm's currents to fit under
the cap only so that a strong load keeps its direction instead of being clipped servo by servo.

hand1 as built has hobby servos and measures nothing. Hand1.loads() reports stiffness times how far each
joint's estimate lags its target, and hand1's estimate catches its slewed target within every tick on the
joints the glove drives, so with the real hand1 the load, and the feedback, are zero. Only SimHand1's
`blocked` makes them otherwise. Feedback from the real hand needs hand1 to measure position or current.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from app.link import GloveClient, State
from app.mapping import HAND1, HAND1_NAMES, feedback_torques, servo_currents, to_hand1
from cad import kinematics as K
from cad import parameters as P

HAND1_SLEW_DEG_PER_S, HAND1_TIMEOUT_MS, HAND1_PERIOD_MS = 360.0, 300, 10  # hand1 rules E3 and E5
ARM_JOINTS = [[i for i, n in enumerate(P.JOINT_NAMES) if n.startswith(arm)] for arm in (*P.FINGERS, "thumb")]


class Hand1:
    """hand1 over its own line protocol (hand1 rule E2): E, X, P <18 deg>, Q."""

    STIFFNESS_NM_PER_DEG = 0.01  # tracking load per degree of lag

    def __init__(self, link) -> None:
        self.link = link

    def _ok(self, line: str) -> str:
        reply = self.link.request(line)
        if not reply.startswith(("OK", "Q ")):
            raise RuntimeError(f"hand1 {line[:1]}: {reply}")
        return reply

    def enable(self) -> None:
        self._ok("E")

    def stop(self) -> None:
        self._ok("X")

    def command(self, goals: Mapping[str, float]) -> None:
        self._ok("P " + " ".join(f"{goals[n]:.2f}" for n in HAND1_NAMES))

    def loads(self) -> dict[str, float]:
        reply = self._ok("Q")
        halves = reply.split("|")
        head = halves[0].split()
        if len(head) >= 3 and head[1] != "1":  # hand1 stopped itself (timeout, host, rail, board): stop, not drive a limp hand
            raise RuntimeError(f"hand1 is not enabled: {head[2]}")
        try:  # a reply cut short by a timeout, or carrying nan, is not a load on fewer joints
            target = [float(v) for v in head[4:]]
            estimate = [float(v) for v in halves[1].split()] if len(halves) == 2 else []
        except ValueError:
            target = estimate = []
        n = len(HAND1_NAMES)
        if len(target) != n or len(estimate) != n or not all(math.isfinite(v) for v in target + estimate):
            raise RuntimeError(f"hand1 Q: malformed reply {reply[:60]!r}")
        return {name: self.STIFFNESS_NM_PER_DEG * (t - e) for name, t, e in zip(HAND1_NAMES, target, estimate)}


class SimHand1:
    """A stand-in for hand1 that speaks the same four commands: goals slew, and an obstacle can hold a joint.

    blocked: hand1 joint -> the angle it cannot pass (an object in the grasp). Use it as a link:
    Hand1(SimHand1(...)). Time comes from the given millisecond clock.
    """

    def __init__(self, clock_ms, blocked: Mapping[str, float] | None = None) -> None:
        self.clock_ms, self.blocked = clock_ms, dict(blocked or {})
        self.enabled, self.reason = False, "boot"
        self.goal = dict.fromkeys(HAND1_NAMES, 0.0)
        self.target, self.estimate = dict(self.goal), dict(self.goal)
        self._last = self._last_cmd = clock_ms()

    def _run(self) -> None:
        now = self.clock_ms()
        while self._last + HAND1_PERIOD_MS <= now:
            self._last += HAND1_PERIOD_MS
            if self.enabled and self._last - self._last_cmd > HAND1_TIMEOUT_MS:
                self.enabled, self.reason = False, "timeout"
            if not self.enabled:
                continue
            step = HAND1_SLEW_DEG_PER_S * HAND1_PERIOD_MS / 1000.0
            for n in HAND1_NAMES:
                self.target[n] += min(max(self.goal[n] - self.target[n], -step), step)
                self.estimate[n] = min(self.target[n], self.blocked.get(n, 1e9))

    def request(self, line: str) -> str:
        self._run()
        cmd, _, args = line.partition(" ")
        if cmd == "E":
            self.enabled, self.reason = True, "none"
        elif cmd == "X":
            self.enabled, self.reason = False, "host"
        elif cmd == "P":
            values = [float(v) for v in args.split()]
            if len(values) != len(HAND1_NAMES):
                return "ERR bad pose"
            self.goal = {n: min(max(v, HAND1[n][1]), HAND1[n][2]) for n, v in zip(HAND1_NAMES, values)}  # as hand1 does
            self._last_cmd = self.clock_ms()
            return f"OK P clamped={sum(self.goal[n] != v for n, v in zip(HAND1_NAMES, values))}"
        elif cmd == "Q":
            t = " ".join(f"{self.target[n]:.2f}" for n in HAND1_NAMES)
            e = " ".join(f"{self.estimate[n]:.2f}" for n in HAND1_NAMES)
            return f"Q {int(self.enabled)} {self.reason} 0 {t} | {e}"
        else:
            return "ERR unknown command"
        self._last_cmd = self.clock_ms()
        return f"OK {cmd}"


class Bridge:
    """One operator, one glove, one hand1."""

    def __init__(self, glove: GloveClient, hand1: Hand1, size: str = "M", feedback_gain: float = 1.0) -> None:
        self.glove, self.hand1, self.hand, self.gain = glove, hand1, P.HANDS[size], feedback_gain
        self.currents = [0.0] * len(P.JOINTS)
        self.cap_ma = float(P.WORN_CURRENT_CAP_MA)

    def start(self) -> None:
        self.glove.check()  # teleop is worn: an execution-mode controller (D2 jumper left on) is refused here
        self.currents = [0.0] * len(P.JOINTS)  # a reused bridge sends no feedback left over from its last run
        self.cap_ma = float(self.glove.query()["cap_ma"])
        state = self.glove.enable()
        self.hand1.command(to_hand1(K.hand_angles(self.hand, state.named())))  # E sends hand1 to its last pose: make that this one
        self.hand1.enable()

    def step(self) -> tuple[State, dict[str, float], dict[str, float]]:
        """One cycle. Returns the glove state, the goals sent to hand1 and the torque asked on the operator."""
        state = self.glove.torque(self.currents)  # last cycle's feedback out, this cycle's angles back
        operator = K.hand_angles(self.hand, state.named())
        goals = to_hand1(operator)
        self.hand1.command(goals)
        torque = feedback_torques(self.hand1.loads(), self.gain)
        currents = servo_currents(self.hand, operator, torque)
        for arm in ARM_JOINTS:  # one arm's servos share a linkage: scale them together
            peak = max(abs(currents[j]) for j in arm)
            if peak > self.cap_ma:
                for j in arm:
                    currents[j] *= self.cap_ma / peak
        self.currents = currents
        return state, goals, torque

    def stop(self) -> None:
        """The glove on the wearer's hand first: a hung hand1 link would hold its release for a whole serial timeout."""
        try:
            self.glove.stop()
        finally:
            self.hand1.stop()
