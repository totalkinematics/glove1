"""Joint-level teleoperation of hand1, with a force-feedback path (docs/decisions.md A1, A3).

Each cycle: read the glove, turn its servo angles into the operator's joint angles through the linkage,
map them to hand1's 18 joints, send them; read hand1's joint load, map it back to the operator's joints and
through the linkage to servo currents, send those to the glove. The glove's controller clamps whatever
arrives to its cap, so nothing here is a safety limit; the bridge scales each arm's currents to fit under
the cap only so that a strong load keeps its direction instead of being clipped servo by servo.

hand1 as built has hobby servos and measures nothing. Hand1.loads() reports stiffness times how far each
joint's estimate lags its target, counted on a joint only once its estimate has reached its target since E:
hand1's estimate catches its slewed target within every tick on the joints the glove drives, but E from off jumps
the target to the pose and the estimate then follows at servo speed for up to about 0.2 s, and that travel is not a load
(Neon re-check 2026-12-02, glove1-code-6 F1: it pushed the wearer at the full cap). So with the real hand1 the
load, and the feedback, are zero. Only SimHand1's `blocked` makes them otherwise. Feedback from the real hand needs hand1 to measure position or current.
"""

from __future__ import annotations

import contextlib
import math
import re
import struct
from collections.abc import Mapping

from app.link import _ASCII_FLOAT_RE, _ASCII_UINT_RE, GloveClient, GloveError, LinkError, SerialLink, State
from app.mapping import (
    HAND1,
    HAND1_NAMES,
    _preview,
    feedback_torques,
    finite_real,
    finite_vector,
    hand_angles_with_overshoot,
    servo_currents,
    to_hand1,
    validate_hand_size,
)
from app.sim import fixed2
from cad import kinematics as K
from cad import parameters as P

HAND1_SLEW_DEG_PER_S, HAND1_TIMEOUT_MS, HAND1_PERIOD_MS = 360.0, 300, 10  # hand1 rules E3 and E5
HAND1_SERIAL_BAUD = 115200
HAND1_LINE_MAX_LEN = 256  # tkhand firmware/config.h LINE_MAX_LEN
HAND1_SYNC_TAG_MAX_LEN = 64  # hand1 firmware/src/controller.h SYNC_TAG_MAX_LEN
HAND1_RAIL_MIN_V, HAND1_RAIL_NOMINAL_V, HAND1_RAIL_LOW_PERIODS = 4.5, 5.5, 3  # hand1 rule E11
HAND1_SERIAL_TIMEOUT_S = 0.05  # matches hand1 app/client.py SerialLink (well inside glove1's 100 ms link timeout)
START_HOME_TOL_DEG = 15.0  # max operator-joint distance from K.HAND_HOME to start teleop without --allow-curled
# How fast hand1's estimate follows its target, joint degrees per second: servo speed over ratio (tkhand
# firmware/src/controller.cpp tick(), cad/parameters.py); tests/test_mapping.py holds it to a hand1 checkout.
HAND1_EST_DEG_PER_S = {"index_mcp_abd": 763.9, "index_mcp_flex": 1010.6, "index_pip_flex": 1103.5, "middle_mcp_abd": 734.7, "middle_mcp_flex": 963.2, "middle_pip_flex": 1053.8, "ring_mcp_abd": 763.9, "ring_mcp_flex": 1008.5, "ring_pip_flex": 1102.3, "pinky_mcp_abd": 908.1, "pinky_mcp_flex": 1173.4, "pinky_pip_flex": 1284.6, "thumb_cmc_rot": 458.3, "thumb_cmc_abd": 824.3, "thumb_mcp_flex": 908.3, "wrist_pitch": 205.6, "wrist_yaw": 114.1, "forearm_roll": 364.9}
_HAND1_SEP_RE = re.compile(r"[ \t,]+")
_HAND1_ALNUM_RE = re.compile(rf"\A[0-9A-Za-z]{{1,{HAND1_SYNC_TAG_MAX_LEN}}}\Z", re.ASCII)
_HAND1_STOP_REASONS = frozenset({"boot", "host", "timeout", "rail", "board"})


def _parse_hand1_float(token: str) -> float | None:
    """Mirror hand1 firmware/src/controller.cpp parse_float(): plain ASCII float, flush |d| < 1e-30 to 0.0,
    narrowed to IEEE-754 float32 with |v| < 1e6."""
    if not _ASCII_FLOAT_RE.fullmatch(token):
        return None
    try:
        d = float(token)
    except ValueError:
        return None
    if not (-1.0e7 < d < 1.0e7):
        return None
    if abs(d) < 1.0e-30:
        d = 0.0
    v = struct.unpack("<f", struct.pack("<f", d))[0]
    return v if -1.0e6 < v < 1.0e6 else None


class Hand1:
    """hand1 over its own line protocol (hand1 rule E2): E, X, P <18 deg>, Q."""

    STIFFNESS_NM_PER_DEG = 0.01  # tracking load per degree of lag

    def __init__(self, link) -> None:
        self.link = link
        self._settled = [False] * len(HAND1_NAMES)  # per joint: its estimate has reached its target since E

    def _mark_link_dirty(self) -> None:
        mark = getattr(self.link, "mark_dirty", None)
        if callable(mark):
            mark()

    def _protocol_error(self, message: str) -> RuntimeError:
        self._mark_link_dirty()
        return RuntimeError(message)

    def _ok(self, line: str, prefixes: tuple[str, ...] = (), *, exact: str | None = None) -> str:  # each command's own reply, so a stray line is no answer
        reply = self.link.request(line)
        if "\x00" in reply or not reply.isascii() or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in reply):
            raise self._protocol_error(f"hand1 {line[:1]}: invalid reply {reply[:60]!r}")
        if exact is not None:
            if reply != exact:
                raise self._protocol_error(f"hand1 {line[:1]}: {reply}")
        elif not reply.startswith(prefixes):
            raise self._protocol_error(f"hand1 {line[:1]}: {reply}")
        return reply

    def enable(self) -> None:
        self._settled = [False] * len(HAND1_NAMES)  # E from off jumps the target: the estimate's travel is no load
        self._ok("E", exact="OK E")

    def stop(self) -> None:
        self._ok("X", exact="OK X")

    def command(self, goals: Mapping[str, float]) -> None:
        if not isinstance(goals, Mapping):
            raise ValueError("hand1 P: goals must be a mapping")
        vals: list[float] = []
        for n in HAND1_NAMES:
            if n not in goals:
                raise ValueError(f"hand1 P: missing goal {n!r}")
            fv = finite_real(goals[n], f"hand1 P: goal for {n!r}")
            vals.append(min(max(fv, -9999.0), 9999.0))
        reply = self._ok("P " + " ".join(f"{v:.2f}" for v in vals), ("OK P clamped=",))
        clamped_raw = reply[len("OK P clamped=") :]
        if not _ASCII_UINT_RE.fullmatch(clamped_raw) or int(clamped_raw) > len(HAND1_NAMES):
            raise self._protocol_error(f"hand1 P: malformed reply {reply[:60]!r}")

    def limits(self) -> dict[str, tuple[str, float, float]]:
        """The joint table flashed on hand1, as app.mapping.HAND1 holds it: name -> (code, lo, hi), in hand1's joint
        order, which is the order P's angles go in. hand1's L answers `L <code> <name> <lo> <hi> <home>; ...` (tkhand
        firmware/src/controller.cpp)."""
        reply = self._ok("L", ("L ",))
        out: dict[str, tuple[str, float, float]] = {}
        for row in reply[1:].split(";"):
            tokens = row.split()
            if len(tokens) != 5 or not all(_ASCII_FLOAT_RE.fullmatch(v) for v in tokens[2:]):
                raise self._protocol_error(f"hand1 L: malformed reply {reply[:60]!r}")
            try:
                code, name, lo, hi, home = tokens[0], tokens[1], *(float(v) for v in tokens[2:])
            except ValueError:
                raise self._protocol_error(f"hand1 L: malformed reply {reply[:60]!r}") from None
            if name in out or not (
                math.isfinite(lo)
                and math.isfinite(hi)
                and math.isfinite(home)
                and abs(lo) < 2.0e7
                and abs(hi) < 2.0e7
                and abs(home) < 2.0e7
                and lo < hi
            ):
                raise self._protocol_error(f"hand1 L: malformed reply {reply[:60]!r}")
            out[name] = (code, lo, hi)
        if len(out) != len(HAND1_NAMES):
            raise self._protocol_error(f"hand1 L: malformed reply {reply[:60]!r}")
        return out

    def _query(self) -> tuple[bool, str, list[float], list[float]]:
        reply = self._ok("Q", ("Q ",))
        halves = reply.split("|")
        if len(halves) != 2:
            raise self._protocol_error(f"hand1 Q: malformed reply {reply[:60]!r}")
        head = halves[0].split()
        est_tokens = halves[1].split()
        n = len(HAND1_NAMES)
        if (
            len(head) != 4 + n
            or head[0] != "Q"
            or not ((head[1] == "1" and head[2] == "none") or (head[1] == "0" and head[2] in _HAND1_STOP_REASONS))
            or not _ASCII_UINT_RE.fullmatch(head[3])
            or int(head[3]) > 0xFFFFFFFF
            or len(est_tokens) != n
            or not all(_ASCII_FLOAT_RE.fullmatch(v) for v in head[4:])
            or not all(_ASCII_FLOAT_RE.fullmatch(v) for v in est_tokens)
        ):
            raise self._protocol_error(f"hand1 Q: malformed reply {reply[:60]!r}")
        try:  # a reply cut short by a timeout, or carrying nan, is not a load on fewer joints
            target = [float(v) for v in head[4:]]
            estimate = [float(v) for v in est_tokens]
        except ValueError:
            raise self._protocol_error(f"hand1 Q: malformed reply {reply[:60]!r}") from None
        if not all(math.isfinite(v) and abs(v) < 2.0e7 for v in target + estimate):
            raise self._protocol_error(f"hand1 Q: malformed reply {reply[:60]!r}")
        return head[1] == "1", head[2], target, estimate

    def _disarm_if_enabled(self) -> None:
        try:
            should_stop = self._query()[0]
        except Exception:
            should_stop = True
        if should_stop:
            with contextlib.suppress(Exception):
                self.stop()

    def check_disabled(self) -> None:
        """Read-only Q check before teleop starts: disarm via X and refuse if hand1 is already enabled
        (failing closed by sending X if Q itself fails or is malformed/non-18-joint)."""
        try:
            enabled, _, _, _ = self._query()
        except Exception:
            with contextlib.suppress(Exception):
                self.stop()
            raise
        if enabled:
            with contextlib.suppress(Exception):
                self.stop()
            raise GloveError("hand1 is already enabled: stop hand1 (X) before starting teleop")

    def loads(self) -> dict[str, float]:
        enabled, reason, target, estimate = self._query()
        if not enabled:  # hand1 stopped itself (timeout, host, rail, board): stop, not drive a limp hand
            raise RuntimeError(f"hand1 is not enabled: {reason}")
        self._settled = [s or abs(t - e) < 0.005 for s, t, e in zip(self._settled, target, estimate)]  # Q prints 2 decimals
        return {name: self.STIFFNESS_NM_PER_DEG * (t - e) if s else 0.0
                for name, t, e, s in zip(HAND1_NAMES, target, estimate, self._settled)}  # fmt: skip


class SimHand1:
    """A stand-in for hand1 that answers the bridge's commands (E, X, H, V / V <seq>, P <18 deg>, Q, L) as hand1's
    firmware does (hand1 firmware/src/controller.cpp >= 51eef2a / audit20261207/hand1-firmware-app-r17, including
    alphanumeric `V <seq>` echo and `|d| < 1e-30` float32 flush): goals slew at hand1's rate and the estimate follows
    them at servo speed; E from off goes straight to the latest pose, unslewed, and after a stop only once a new P has
    come; P refuses a value that is not a number and changes nothing; only E, H and P keep the hand on, not Q or V,
    and Q's third field is the uint32 ms since the last of them; fail("board") stops within one period and fail("rail")
    debounces across HAND1_RAIL_LOW_PERIODS (3) periods. An obstacle can hold a joint, which real hand1 cannot sense.

    blocked: hand1 joint -> the angle it cannot pass (an object in the grasp). Use it as a link:
    Hand1(SimHand1(...)). Time comes from the given millisecond clock.
    """

    def __init__(self, clock_ms, blocked: Mapping[str, float] | None = None) -> None:
        self.clock_ms, self.blocked = clock_ms, dict(blocked or {})
        self.enabled, self.reason, self.need_pose, self.fault = False, "boot", False, None  # boot goals are home
        self.goal = dict.fromkeys(HAND1_NAMES, 0.0)
        self.target, self.estimate = dict(self.goal), dict(self.goal)
        self.limits = dict(HAND1)  # the joint table flashed on this hand: L reports it; a test may make it stale
        self.homes = dict.fromkeys(HAND1_NAMES, 0.0)  # L home column (tkhand cad/parameters.py: all 0.0)
        self.rail_v = HAND1_RAIL_NOMINAL_V
        self._low_rail = 0
        self._last = self._last_cmd = int(clock_ms()) & 0xFFFFFFFF

    def fail(self, reason: str | None) -> None:
        """A servo board that stops answering ("board") or a servo rail that drops ("rail"); None clears it."""
        self.fault = reason
        if reason == "rail":
            self.rail_v = 0.0
        else:
            self.rail_v = HAND1_RAIL_NOMINAL_V
            self._low_rail = 0

    def mark_dirty(self) -> None:
        pass

    def close(self) -> None:
        """Nothing to free: here so teleop closes a simulated hand1 as it does a serial one."""

    def _stop(self, reason: str) -> None:
        self.enabled, self.reason, self.need_pose = False, reason, True  # the goals stay; the next E waits for a new P

    def _run(self, now_ms: int | None = None) -> None:
        now = int(self.clock_ms() if now_ms is None else now_ms) & 0xFFFFFFFF
        dt = (now - self._last) & 0xFFFFFFFF
        if dt >= 0x80000000:
            return  # signed backward clock jitter: never advance ticks backwards
        while dt >= HAND1_PERIOD_MS:
            if not self.enabled:
                steps = dt // HAND1_PERIOD_MS
                self._last = (self._last + steps * HAND1_PERIOD_MS) & 0xFFFFFFFF
                break
            self._last = (self._last + HAND1_PERIOD_MS) & 0xFFFFFFFF
            dt -= HAND1_PERIOD_MS
            if ((self._last - self._last_cmd) & 0xFFFFFFFF) > HAND1_TIMEOUT_MS:
                self._stop("timeout")
                continue
            if self.fault == "rail" or not (self.rail_v >= HAND1_RAIL_MIN_V):
                self._low_rail += 1
                if self._low_rail >= HAND1_RAIL_LOW_PERIODS:
                    self._stop("rail")
                    continue
            else:
                self._low_rail = 0
            step = HAND1_SLEW_DEG_PER_S * HAND1_PERIOD_MS / 1000.0
            for n in self.limits:
                home = self.homes.get(n, 0.0)
                goal = self.goal.get(n, home)
                target = self.target.get(n, home)
                target += min(max(goal - target, -step), step)
                self.target[n] = target
                est = HAND1_EST_DEG_PER_S.get(n, HAND1_SLEW_DEG_PER_S) * HAND1_PERIOD_MS / 1000.0  # the estimate follows at servo speed, as hand1's does
                cur_est = self.estimate.get(n, home)
                self.estimate[n] = cur_est + min(max(min(target, self.blocked.get(n, 1e9)) - cur_est, -est), est)
            if self.fault == "board":
                self._stop("board")

    def request(self, line: str) -> str:
        if not isinstance(line, str) or "\r" in line or "\n" in line:
            raise ValueError("request line must be a str without CR or LF")
        now = int(self.clock_ms()) & 0xFFFFFFFF
        self._run(now)
        if len(line.replace("\x00", "").encode()) > HAND1_LINE_MAX_LEN:
            return "ERR line too long"
        if "\x00" in line:
            return "ERR bad byte in line"
        if not line:
            raise LinkError("no reply to ''")
        if self.enabled and ((now - self._last_cmd) & 0xFFFFFFFF) > HAND1_TIMEOUT_MS:
            self._stop("timeout")
        since = (now - self._last_cmd) & 0xFFFFFFFF
        tokens = [t for t in _HAND1_SEP_RE.split(line) if t]
        if not tokens:
            return "ERR empty command"
        if len(tokens) > max(len(HAND1_NAMES), len(self.limits)) + 2:
            return "ERR too many fields"
        if len(tokens[0]) != 1 or not tokens[0].isascii():
            return "ERR unknown command"
        cmd = tokens[0].upper()
        nt = len(tokens)
        if cmd == "H" and nt == 1:
            self._last_cmd = now
            return "OK H"
        if cmd == "V" and (nt == 1 or (nt == 2 and _HAND1_ALNUM_RE.fullmatch(tokens[1]))):
            return f"V hand1 0.1.0 {tokens[1]}" if nt == 2 else "V hand1 0.1.0"
        if cmd == "E" and nt == 1:
            if self.fault == "board":
                if self.enabled:
                    self._stop("board")
                return "ERR board A not answering"
            if self.fault == "rail" or not (self.rail_v >= HAND1_RAIL_MIN_V):
                if self.enabled:
                    self._stop("rail")
                return f"ERR no servo power: rail {fixed2(self.rail_v)} V, needs {fixed2(HAND1_RAIL_MIN_V)} V"
            if not self.enabled and self.need_pose:
                return "ERR send P first: after a stop E needs a new pose"
            if not self.enabled:
                self.target = {n: self.goal.get(n, self.homes.get(n, 0.0)) for n in self.limits}  # straight to the latest pose sent, unslewed, as hand1 does from off; the estimate follows
                for n in self.limits:
                    self.estimate.setdefault(n, self.homes.get(n, 0.0))
            self.enabled, self._low_rail, self.reason, self._last_cmd = True, 0, "none", now
            return "OK E"
        if cmd == "X" and nt == 1:
            self._stop("host")
            return "OK X"
        if cmd == "P" and nt == len(self.limits) + 1:
            limit_items = list(self.limits.items())
            values = []
            for (n, (code, lo, hi)), t in zip(limit_items, tokens[1:]):
                v = _parse_hand1_float(t)
                if v is None:  # all-or-nothing, as hand1 does
                    return f"ERR bad angle for {code}"
                values.append((n, v, min(max(v, lo), hi)))
            self.goal = {n: c for n, _, c in values}  # as hand1 does
            self.need_pose, self._last_cmd = False, now
            return f"OK P clamped={sum(c != v for _, v, c in values)}"
        if cmd == "L" and nt == 1:  # hand1's form: L <code> <name> <lo> <hi> <home>; ...
            return "L" + ";".join(
                f" {code} {n} {fixed2(lo)} {fixed2(hi)} {fixed2(self.homes.get(n, 0.0))}" for n, (code, lo, hi) in self.limits.items()
            )
        if cmd == "Q" and nt == 1:  # a query neither drives the hand nor keeps it on (hand1 M16)
            t = " ".join(fixed2(self.target.get(n, self.homes.get(n, 0.0))) for n in self.limits)
            e = " ".join(fixed2(self.estimate.get(n, self.homes.get(n, 0.0))) for n in self.limits)
            return f"Q {int(self.enabled)} {self.reason} {since} {t} | {e}"
        return "ERR unknown command or wrong arguments"


class Bridge:
    """One operator, one glove, one hand1."""

    def __init__(self, glove: GloveClient, hand1: Hand1, size: str = "M", feedback_gain: float = 1.0,
                 allow_curled: bool = False, start_tol_deg: float = START_HOME_TOL_DEG,
                 require_home: bool | None = None) -> None:  # fmt: skip
        gain_f = finite_real(feedback_gain, "feedback_gain")
        if gain_f < 0.0:
            raise ValueError(f"feedback_gain {_preview(feedback_gain)} must be a non-negative finite number")
        tol_f = finite_real(start_tol_deg, "start_tol_deg")
        if tol_f < 0.0:
            raise ValueError(f"start_tol_deg {_preview(start_tol_deg)} must be a non-negative finite number")
        hand = validate_hand_size(size)
        self.glove, self.hand1, self.hand, self.gain = glove, hand1, hand, gain_f
        self.allow_curled, self.start_tol_deg = allow_curled, tol_f
        self.require_home = require_home
        self.currents = [0.0] * len(P.JOINTS)
        self.cap_ma = float(P.WORN_CURRENT_CAP_MA)
        self._glove_enabled = False
        self._hand1_enabled = False
        self._last_goals: dict[str, float] | None = None
        self.model_overshoot_steps: int = 0

    def _rollback(self) -> None:
        if self._glove_enabled:
            self._glove_enabled = False
            with contextlib.suppress(BaseException):
                self.glove.stop()
        if self._hand1_enabled:
            self._hand1_enabled = False
            with contextlib.suppress(BaseException):
                self.hand1.stop()

    def start(self) -> None:
        # Teleop is worn: refuse an already-enabled glove (disarming via X before L), execution mode,
        # mismatched limits, and unhomed hardware (safety S1, DF-M1, CARBON-R25-1, OPUS-R26-2).
        req_home = isinstance(self.glove.link, SerialLink) if self.require_home is None else bool(self.require_home)
        q_init = self.glove.check(require_home=self.require_home, refuse_enabled=True)
        if q_init.get("homed") == "1" and self.require_home is not False:
            req_home = True
        self.currents = [0.0] * len(P.JOINTS)  # a reused bridge sends no feedback left over from its last run
        self._last_goals = None
        self.model_overshoot_steps = 0
        self.hand1.check_disabled()  # disarm any already-enabled hand1 before checking limits or pose (CARBON-R27-2)
        try:
            flashed = self.hand1.limits()  # before anything is enabled: a hand1 flashed from another table is refused
        except Exception:
            self.hand1._disarm_if_enabled()
            raise
        if list(flashed.items()) != list(HAND1.items()):  # in order too: P's angles go in hand1's joint order
            self.hand1._disarm_if_enabled()
            wrong = sorted(n for n in set(flashed) | set(HAND1) if flashed.get(n) != HAND1.get(n)) or ["the joint order"]
            raise RuntimeError(f"hand1's flashed limits differ from app/mapping.py HAND1 on {', '.join(wrong)}: "
                               "reflash hand1 or update the table")  # fmt: skip
        # Re-verify glove after hand1.limits() in case the controller reset during hand1's serial handshake (CARBON-R24-1).
        status = self.glove.check_disabled()
        cap_ma = self.glove._validate_status(status, allow_execution=False, require_home=req_home)
        if status.get("homed") == "1" and self.require_home is not False:
            req_home = True
        if status.get("bus") != "ok":
            raise GloveError("the glove's servo bus is down (hub switched off?): cannot read starting pose")
        self.cap_ma = float(cap_ma)
        # Read operator pose while both hands are still unpowered (GLOVE1-FWA-7, CROSS-03).
        try:
            state = self.glove.heartbeat()
        except Exception:
            with contextlib.suppress(Exception):
                self.glove.stop()
            raise
        if state.enabled:
            self.glove._abort_enabled()
        if not state.fresh:
            raise GloveError("the glove's servo bus is down (hub switched off?): cannot read starting pose")
        operator, overshoot = hand_angles_with_overshoot(self.hand, state.named())
        if overshoot:
            for f in overshoot:
                operator[f"{f}_pip"] = P.FINGER_PIP[1]
        goals = to_hand1(operator)  # validate finite non-bool operator pose before curled check and hand1 command
        if not self.allow_curled:
            curled = [n for n in K.HAND_NAMES if abs(operator[n] - K.HAND_HOME[n]) > self.start_tol_deg]
            if curled:
                raise RuntimeError(
                    f"open your hand before starting teleop ({', '.join(curled)} more than {self.start_tol_deg:g} deg "
                    "from open home; pass --allow-curled to start curled anyway)"
                )
        self._last_goals = dict(goals)
        self._glove_enabled = False
        self._hand1_enabled = False
        self.hand1.check_disabled()  # verify hand1 is unpowered before P can refresh its 300 ms timer or move servos
        try:
            self.hand1.command(goals)  # verify hand1 link and pose while unpowered (E jumps to this pose)
        except Exception:
            self.hand1._disarm_if_enabled()
            raise
        # Re-verify glove after hand1.command() before energizing either device (CARBON-R24-1).
        pre_en = self.glove.check_disabled()
        self.glove._validate_status(pre_en, allow_execution=False, require_home=req_home)
        if pre_en.get("homed") == "1" and self.require_home is not False:
            req_home = True
        if pre_en.get("bus") != "ok":
            raise GloveError("the glove's servo bus is down (hub switched off?): cannot start teleop")
        try:
            # Enable glove BEFORE hand1: glove.enable() may commit XL330 EEPROM (~2.1-2.8 s realistic worst case,
            # 3.72 s sketch all-deadline upper bound, 4.5 s host ENABLE_TIMEOUT_S >> hand1's 300 ms timeout) and
            # finishes at 0 mA with a fresh link clock, while hand1.enable() takes ~7 ms (max 50 ms serial timeout
            # << glove1's 100 ms link timeout). Mark both before enabling so any error or KeyboardInterrupt
            # mid-enable unconditionally sends X to both devices (glove first).
            self._glove_enabled = True
            self._hand1_enabled = True
            self.glove.enable()
            # Re-verify after glove.enable() (while glove sits at 0 mA and before hand1.enable() snaps hand1)
            # so a reset onto unhomed/bench state right at E rolls back cleanly before energizing hand1.
            q_en = self.glove.query()
            if q_en.get("en") != "1":
                raise GloveError(f"the glove did not stay enabled ({q_en.get('reason', 'unknown')}): aborting teleop start")
            self.glove._validate_status(q_en, allow_execution=False, require_home=req_home)
            self.hand1.enable()
        except BaseException:
            self._rollback()
            raise

    def step(self) -> tuple[State, dict[str, float], dict[str, float]]:
        """One cycle. Returns the glove state, the goals sent to hand1 and the torque asked on the operator."""
        state = self.glove.torque(self.currents)  # last cycle's feedback out, this cycle's angles back
        operator, overshoot = hand_angles_with_overshoot(self.hand, state.named())
        if overshoot:
            self.model_overshoot_steps += 1
            prev = self._last_goals
            for f in overshoot:
                operator[f"{f}_pip"] = prev[f"{f}_pip_flex"] if prev is not None else P.FINGER_PIP[1]
        goals = to_hand1(operator)
        if overshoot and self._last_goals is not None:
            for f in overshoot:
                goals[f"{f}_pip_flex"] = self._last_goals[f"{f}_pip_flex"]
                if f == "ring":
                    goals["pinky_pip_flex"] = self._last_goals["pinky_pip_flex"]
        self._last_goals = dict(goals)
        self.hand1.command(goals)
        torque = feedback_torques(self.hand1.loads(), self.gain)
        op_for_fb = operator
        if overshoot:
            op_for_fb = dict(operator)
            for f in overshoot:
                for axis in ("abd", "mcp", "pip"):
                    torque[f"{f}_{axis}"] = 0.0
                    op_for_fb[f"{f}_{axis}"] = K.HAND_HOME[f"{f}_{axis}"]
        raw_currents = servo_currents(self.hand, op_for_fb, torque, cap_ma=self.cap_ma)
        if overshoot:
            for f in overshoot:
                for axis in ("abd", "mcp", "pip"):
                    raw_currents[P.JOINT_NAMES.index(f"{f}_{axis}")] = 0.0
        self.currents = finite_vector(raw_currents, len(P.JOINTS), "servo currents", message="servo currents must be finite")
        return state, goals, torque

    def stop(self) -> None:
        """The glove on the wearer's hand first: a hung hand1 link would hold its release for a whole serial timeout."""
        glove_err: BaseException | None = None
        try:
            self.glove.stop()
        except BaseException as exc:
            glove_err = exc
        finally:
            self._glove_enabled = False
        try:
            self.hand1.stop()
        except BaseException:
            if glove_err is None:
                raise
        finally:
            self._hand1_enabled = False
        if glove_err is not None:
            raise glove_err
