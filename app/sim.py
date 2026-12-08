"""Simulated glove1: the firmware's rules in Python, thirteen pretend servos, and a hand to move them.

SimController mirrors firmware/src/controller.cpp line for line (same commands, replies, clamp, range
rule, link timeout); tests/test_app.py replays one script through both and compares every reply, so the
two cannot drift. SimBus mirrors tests/fake_bus.hpp. SimGlove adds what the tests' fake does not need:
joints that move, driven by a simulated operator's hand or, with no hand in the glove, by the servos.
Times are integer milliseconds supplied by the caller.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping

from app.mapping import validate_hand_size
from cad import kinematics as K
from cad import parameters as P

N = len(P.JOINTS)
HOME_COUNTS = P.SERVO_COUNTS_PER_REV // 2
DEG_PER_COUNT = 360.0 / P.SERVO_COUNTS_PER_REV
ZERO_TRIM_LIMIT_COUNTS = round(P.ZERO_TRIM_LIMIT_DEG * P.SERVO_COUNTS_PER_REV / 360)
BUS_ERROR_LIMIT = 3
LINE_MAX_BYTES = 512  # sizeof Controller::line_ (firmware/src/controller.h): >= 512 non-NUL bytes -> overlong
RETURN_DELAY_2US = 5  # firmware/src/controller.h; tests/test_firmware.py holds the two equal
ADDR = {"hw_error": 70, "return_delay": 9, "drive": 10, "mode": 11, "current_limit": 38, "torque": 64, "watchdog": 98, "goal": 102, "position": 132}
CURRENT_MODE = 0
BLANK = " \t\r\n,"
_V_SEQ_RE = re.compile(r"\A[0-9A-Za-z]{1,64}\Z", re.ASCII)


def fixed2(v: float) -> str:
    if not (-2.0e7 < v < 2.0e7):  # NaN, inf or out of 32-bit fixed-point range (matches controller.cpp)
        return "nan"
    c = int(v * 100.0 + (0.5 if v >= 0.0 else -0.5))
    return f"{'-' if c < 0 else ''}{abs(c) // 100}.{abs(c) % 100:02d}"


def _number(s: str, i: int) -> tuple[float, int] | None:
    """Mirror firmware/src/controller.cpp number() bit for bit: ASCII digits only,
    same IEEE-754 double accumulation order, and v >= 1.0e6 check before sign."""
    n = len(s)
    while i < n and s[i] in BLANK:
        i += 1
    sign, v, scale = 1.0, 0.0, 1.0
    if i < n and s[i] in "+-":
        sign = -1.0 if s[i] == "-" else 1.0
        i += 1
    digits = 0
    while i < n and "0" <= s[i] <= "9":
        v = v * 10.0 + (ord(s[i]) - 48)
        i += 1
        digits += 1
    if i < n and s[i] == ".":
        i += 1
        while i < n and "0" <= s[i] <= "9":
            scale *= 0.1
            v += (ord(s[i]) - 48) * scale
            i += 1
            digits += 1
    if not digits or (i < n and s[i] not in BLANK) or v >= 1.0e6:
        return None
    return sign * v, i


def numbers(args: str) -> list[float] | None:
    values: list[float] = []
    i = 0
    for _ in range(N):
        parsed = _number(args, i)
        if parsed is None:
            return None
        v, i = parsed
        values.append(v)
    n = len(args)
    while i < n and args[i] in BLANK:
        i += 1
    return values if i == n else None


def _integer(s: str, i: int) -> tuple[int, int] | None:
    """Mirror firmware/src/controller.cpp integer(): plain ASCII integer without decimal point, |v| < 1e6."""
    n = len(s)
    while i < n and s[i] in BLANK:
        i += 1
    sign = 1
    if i < n and s[i] in "+-":
        sign = -1 if s[i] == "-" else 1
        i += 1
    digits = 0
    v = 0
    while i < n and "0" <= s[i] <= "9":
        if v < 1_000_000:
            v = v * 10 + (ord(s[i]) - 48)
        i += 1
        digits += 1
    if not digits or (i < n and s[i] not in BLANK) or v >= 1_000_000:
        return None
    return sign * v, i


def integers(args: str) -> list[int] | None:
    values: list[int] = []
    i = 0
    for _ in range(N):
        parsed = _integer(args, i)
        if parsed is None:
            return None
        v, i = parsed
        values.append(v)
    n = len(args)
    while i < n and args[i] in BLANK:
        i += 1
    return values if i == n else None


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


class Servo:
    def __init__(self) -> None:
        self.drive, self.mode, self.current_limit, self.torque, self.watchdog = 0, 3, 1750, 0, 0  # as shipped
        self.return_delay = 250  # as shipped: 500 us
        self.hw_error = 0  # Hardware Error Status: a servo in shutdown acknowledges Torque Enable 1 and stays off
        self.position, self.goal, self.quiet_ms, self.tripped = HOME_COUNTS, 0, 0, False

    def driving(self) -> bool:
        return bool(self.torque) and not self.tripped


class SimBus:
    """Register-level servos with the control-table rules the safety checks lean on (tests/fake_bus.hpp)."""

    def __init__(self) -> None:
        self.servo = [Servo() for _ in range(N)]
        self.dead = -1
        self.power = True
        self.deaf, self.deaf_writes, self.eeprom_writes = -1, 0, 0
        self.fail_frames = 0
        self.fail_reads = 0  # the next read_state calls fail; writes still land (tests/fake_bus.hpp)
        self.max_goal = 0
        self.refused = 0
        self.hw_alert = False

    def _find(self, dxl_id: int) -> int:
        for j, joint in enumerate(P.JOINTS):
            if joint.dxl_id == dxl_id:
                return -1 if j == self.dead or not self.power else j
        return -1

    def advance(self, ms: int) -> None:
        for s in self.servo:
            s.quiet_ms += ms
            if s.torque and s.watchdog and s.quiet_ms > s.watchdog * 20:
                s.tripped = True

    def _goal(self, s: Servo, ma: int) -> bool:
        self.max_goal = max(self.max_goal, abs(ma))
        if abs(ma) > s.current_limit:
            self.refused += 1
            return False
        if s.tripped:
            return False
        s.goal = ma
        return True

    def write(self, dxl_id: int, addr: int, value: int) -> bool:
        j = self._find(dxl_id)
        if j < 0:
            return False
        if j == self.deaf and self.deaf_writes > 0:
            self.deaf_writes -= 1
            return False
        s = self.servo[j]
        s.quiet_ms = 0
        if addr == ADDR["torque"]:
            if not (value and s.hw_error):
                s.torque = value
        elif addr in (ADDR["return_delay"], ADDR["drive"], ADDR["mode"], ADDR["current_limit"]):
            if s.torque:
                return False
            self.eeprom_writes += 1
            if addr == ADDR["mode"]:
                s.mode, s.goal = value, s.current_limit  # a change of mode sets Goal Current to the Current Limit
            elif addr == ADDR["drive"]:
                s.drive = value
            elif addr == ADDR["return_delay"]:
                s.return_delay = value
            else:
                s.current_limit = value
        elif addr == ADDR["goal"]:
            return self._goal(s, value)
        elif addr == ADDR["watchdog"]:
            s.watchdog = value
            if not value:
                s.tripped = False
        else:
            return False
        return True

    def read(self, dxl_id: int, addr: int) -> int | None:
        j = self._find(dxl_id)
        if j < 0:
            return None
        s = self.servo[j]
        s.quiet_ms = 0
        return {ADDR["torque"]: s.torque, ADDR["hw_error"]: s.hw_error, ADDR["return_delay"]: s.return_delay, ADDR["drive"]: s.drive, ADDR["mode"]: s.mode, ADDR["current_limit"]: s.current_limit, ADDR["goal"]: s.goal, ADDR["position"]: s.position}.get(addr)

    def _frame(self) -> bool:
        if self.fail_frames > 0:
            self.fail_frames -= 1
            return False
        if not self.power:
            return False
        for s in self.servo:
            s.quiet_ms = 0
        return self.dead < 0

    def read_us(self) -> int:
        return 0  # nothing measures it here, as in tests/fake_bus.hpp

    def read_state(self) -> tuple[list[int], list[int]] | None:
        self.hw_alert = False
        if self.fail_reads > 0:
            self.fail_reads -= 1
            return None
        had_fail_frame = self.fail_frames > 0
        if not self._frame():
            # Upstream servos 0..dead-1 answered before servo `dead` timed out in the Sync Read frame.
            if not had_fail_frame and self.power and self.dead > 0:
                self.hw_alert = any(s.hw_error != 0 for s in self.servo[: self.dead])
            return None
        self.hw_alert = any(s.hw_error != 0 for s in self.servo)
        return [s.position for s in self.servo], [s.goal if s.driving() else 0 for s in self.servo]

    def write_currents(self, ma: list[int]) -> bool:
        had_fail_frame = self.fail_frames > 0
        if not self._frame():
            # Broadcast Sync Write has no reply: if power is on and only one servo is dead, live servos still receive it.
            if not had_fail_frame and self.power and self.dead >= 0:
                for j, (s, v) in enumerate(zip(self.servo, ma)):
                    if j != self.dead:
                        self._goal(s, v)
            return False
        for s, v in zip(self.servo, ma):
            self._goal(s, v)
        return True


class SimController:
    """firmware/src/controller.cpp in Python."""

    def __init__(self, bus: SimBus, execution_mode: bool = False) -> None:
        self.bus, self.execution = bus, execution_mode
        self.cap_ma = P.EXEC_CURRENT_CAP_MA if execution_mode else P.WORN_CURRENT_CAP_MA
        self.enabled = self.fault = self.position_mode = self.fresh = self.homed = False
        self.off = [False] * N  # released, but its torque-off not yet confirmed
        self.reason = "boot"
        self.last_cmd_ms = self.last_tick_ms = self.last_read_ms = self.bus_errors = 0
        self.zero, self.pos = [HOME_COUNTS] * N, [HOME_COUNTS] * N
        self.angle, self.rate, self.want_ma = [0.0] * N, [0.0] * N, [0.0] * N
        self.goal, self.target, self.measured_ma = [0.0] * N, [0.0] * N, [0] * N

    def configure(self, dxl_id: int) -> bool:
        bus = self.bus

        keys = ("return_delay", "drive", "mode", "current_limit")

        def read_back() -> tuple[int | None, ...]:
            out = []
            for key in keys:
                out.append(bus.read(dxl_id, ADDR[key]))
                if out[-1] is None:
                    break
            return (*out, *[None] * (len(keys) - len(out)))

        def right() -> bool:
            return delay == RETURN_DELAY_2US and drive == 0 and mode == CURRENT_MODE and limit == self.cap_ma

        ok = bus.write(dxl_id, ADDR["torque"], 0) and bus.write(dxl_id, ADDR["watchdog"], 0)
        delay, drive, mode, limit = read_back() if ok else (None,) * 4
        ok = limit is not None
        if ok and not right():  # EEPROM: write only individual registers that differ (GLOVE1-FWA-3)
            if delay != RETURN_DELAY_2US:
                ok = ok and bus.write(dxl_id, ADDR["return_delay"], RETURN_DELAY_2US)
            if drive != 0:
                ok = ok and bus.write(dxl_id, ADDR["drive"], 0)
            if limit != self.cap_ma:
                ok = ok and bus.write(dxl_id, ADDR["current_limit"], self.cap_ma)
            if mode != CURRENT_MODE:
                ok = ok and bus.write(dxl_id, ADDR["mode"], CURRENT_MODE)
            delay, drive, mode, limit = read_back() if ok else (None,) * 4
            ok = limit is not None
        goal = bus.read(dxl_id, ADDR["goal"]) if ok and bus.write(dxl_id, ADDR["goal"], 0) else None
        hw = bus.read(dxl_id, ADDR["hw_error"]) if goal is not None else None  # a servo latched in shutdown is refused
        return goal == 0 and hw == 0 and right()

    def begin(self, now_ms: int) -> bool:
        now_ms &= 0xFFFFFFFF
        self.last_cmd_ms = self.last_tick_ms = self.last_read_ms = now_ms
        self.enabled = self.fault = self.position_mode = self.fresh = self.homed = False
        self.bus_errors = 0
        self.off = [False] * N
        self.zero, self.pos = [HOME_COUNTS] * N, [HOME_COUNTS] * N
        self.angle, self.rate, self.want_ma = [0.0] * N, [0.0] * N, [0.0] * N
        self.goal, self.target, self.measured_ma = [0.0] * N, [0.0] * N, [0] * N
        self.bus.write_currents([0] * N)  # a reset under a live hub: every goal to zero first
        for j, joint in enumerate(P.JOINTS):
            self.off[j] = not self.configure(joint.dxl_id)  # retried by tick(), which polls nobody meanwhile
            if self.off[j]:
                self.fault = True
        self.reason = "fault" if self.fault else "boot"
        self.tick(now_ms)
        return not self.fault

    def limit(self, j: int, want: float, deg: float) -> float:
        if j < 0 or j >= N or want != want or deg != deg:
            return 0.0
        ma = clamp(want, -float(self.cap_ma), float(self.cap_ma))
        if (deg >= P.JOINTS[j].hi and ma > 0.0) or (deg <= P.JOINTS[j].lo and ma < 0.0):
            ma = 0.0
        return ma

    def release(self, reason: str) -> None:
        self.bus.write_currents([0] * N)
        self.off = [not self.bus.write(j.dxl_id, ADDR["torque"], 0) for j in P.JOINTS]
        if any(self.off):
            self.fresh = False
        self.enabled, self.reason = False, reason
        self.want_ma = [0.0] * N

    def _read_angles(self, dt: float) -> bool:
        state = self.bus.read_state()
        if state is None:
            self.fresh = False
            return False
        self.fresh = True
        position, self.measured_ma = state
        for j, joint in enumerate(P.JOINTS):
            self.pos[j] = position[j]
            deg = joint.sign * (position[j] - self.zero[j]) * DEG_PER_COUNT
            self.rate[j] = (deg - self.angle[j]) / dt if dt > 0.0 else 0.0
            self.angle[j] = deg
        return True

    def _check_link_timeout(self, now_ms: int) -> None:
        age = (now_ms - self.last_cmd_ms) & 0xFFFFFFFF
        if age >= 0x80000000:
            age -= 0x100000000
        if self.enabled and age > P.LINK_TIMEOUT_MS:
            self.release("link")

    def tick(self, now_ms: int) -> None:
        now_ms &= 0xFFFFFFFF
        raw_dt = (now_ms - self.last_tick_ms) & 0xFFFFFFFF
        if raw_dt >= 0x80000000:
            raw_dt = 0
        dt = min(raw_dt, 50) / 1000.0
        self.last_tick_ms = now_ms
        self._check_link_timeout(now_ms)
        pending = False
        for j, joint in enumerate(P.JOINTS):
            if self.off[j]:
                self.off[j] = not self.bus.write(joint.dxl_id, ADDR["torque"], 0)
            pending = pending or self.off[j]
        self.fresh = False
        if pending:
            if self.bus_errors < BUS_ERROR_LIMIT:
                self.bus_errors += 1
            return
        raw_read = (now_ms - self.last_read_ms) & 0xFFFFFFFF
        if raw_read >= 0x80000000:
            raw_read = 0
        if self._read_angles(raw_read / 1000.0):  # rate over the time since the last good read
            self.last_read_ms = now_ms
            if self.bus.hw_alert and self.enabled:
                self.fault = True
                self.release("fault")
        elif self.bus.hw_alert and self.enabled:
            self.fault = True
            self.release("fault")
        else:
            if self.bus_errors < BUS_ERROR_LIMIT:
                self.bus_errors += 1
            if self.bus_errors >= BUS_ERROR_LIMIT and self.enabled:
                self.release("bus")
        if not self.enabled:
            if self.fresh:
                self.bus_errors = 0
            return
        if not self.fresh:  # nothing is driven from an angle this tick did not read
            self.bus.write_currents([0] * N)
            return
        out = []
        for j, joint in enumerate(P.JOINTS):
            want = self.want_ma[j]
            if self.position_mode:
                step = P.SLEW_DEG_PER_S * dt
                self.target[j] += clamp(self.goal[j] - self.target[j], -step, step)
                want = P.POSITION_KP_MA_PER_DEG * (self.target[j] - self.angle[j]) - P.POSITION_KD_MA_PER_DEG_S * self.rate[j]
            ma = self.limit(j, want, self.angle[j])
            out.append(joint.sign * int(ma + (0.5 if ma >= 0.0 else -0.5)))
        if self.bus.write_currents(out):
            self.bus_errors = 0
        else:
            if self.bus_errors < BUS_ERROR_LIMIT:
                self.bus_errors += 1
            if self.bus_errors >= BUS_ERROR_LIMIT:
                self.release("bus")

    def _state_line(self, now_ms: int) -> str:
        angles = " ".join(fixed2(a) for a in self.angle)
        currents = " ".join(str(j.sign * m) for j, m in zip(P.JOINTS, self.measured_ma))
        return f"S {now_ms & 0xFFFFFFFF} {1 if self.enabled else 0} {1 if self.fresh else 0} {angles} {currents}"

    def handle(self, line: str, now_ms: int) -> tuple[bool, str]:
        now_ms &= 0xFFFFFFFF
        self._check_link_timeout(now_ms)
        if len(line.replace("\x00", "").encode()) >= LINE_MAX_BYTES:
            return False, "ERR line too long"
        if "\x00" in line:
            return False, "ERR bad byte in line"
        s = line.lstrip(BLANK)
        cmd, args = s[:1], s[1:]
        bare = not args.strip(BLANK)
        mode = "execution" if self.execution else "worn"
        ok, state, reply = True, False, ""
        if cmd and args and args[0] not in BLANK:
            ok, reply = False, "ERR unknown command"
        elif cmd == "V":
            seq = args.strip(BLANK)
            if not seq:
                reply = f"OK {P.FIRMWARE_NAME} {P.FIRMWARE_VERSION} {P.SERVO_MODEL} {mode} cap_ma={self.cap_ma}"
            elif _V_SEQ_RE.fullmatch(seq):
                reply = f"OK {P.FIRMWARE_NAME} {P.FIRMWARE_VERSION} {P.SERVO_MODEL} {mode} cap_ma={self.cap_ma} {seq}"
            else:
                ok, reply = False, "ERR unknown command"
        elif cmd == "H" and bare:
            state = True
        elif cmd == "X" and bare:
            self.release("stop")
            reply = "OK"
        elif cmd == "E" and bare:
            self.enabled, self.fault = False, False
            self.bus.write_currents([0] * N)
            for j, joint in enumerate(P.JOINTS):
                if self.configure(joint.dxl_id):
                    self.off[j] = False
                else:
                    self.fault = True
            if self.fault:
                self.release("fault")
                ok, reply = False, "ERR fault: a servo did not confirm its setup or reports a hardware error"
            elif not self._read_angles(0.0):  # the pose the goals start from, and the one E answers with
                if self.bus.hw_alert:
                    self.fault = True
                    self.release("fault")
                    ok, reply = False, "ERR fault: a servo reports a hardware error"
                else:
                    self.release("bus")
                    ok, reply = False, "ERR bus: the servos' angles could not be read"
            elif self.bus.hw_alert:
                self.fault = True
                self.release("fault")
                ok, reply = False, "ERR fault: a servo reports a hardware error"
            else:
                self.last_read_ms = now_ms
                on = True
                for j, joint in enumerate(P.JOINTS):
                    self.want_ma[j] = 0.0
                    self.goal[j] = self.target[j] = self.angle[j]
                    on = on and self.bus.write(joint.dxl_id, ADDR["watchdog"], P.SERVO_BUS_WATCHDOG_MS // 20)
                    on = on and self.bus.write(joint.dxl_id, ADDR["torque"], 1)
                    on = on and self.bus.read(joint.dxl_id, ADDR["torque"]) == 1  # acknowledged is not switched on
                self.position_mode = False
                if on:
                    self.enabled, self.bus_errors, self.reason, state = True, 0, "none", True
                else:
                    self.release("bus")
                    ok, reply = False, "ERR bus: a servo did not take the enable"
        elif cmd in ("T", "P"):
            v = numbers(args)
            if v is None:
                ok, reply = False, "ERR need 13 numbers"
            elif not self.enabled:
                ok, reply = False, f"ERR disabled: {self.reason}"
            else:
                for j, joint in enumerate(P.JOINTS):
                    if cmd == "T":
                        self.want_ma[j] = v[j]
                    else:
                        self.goal[j] = clamp(v[j], joint.lo, joint.hi)
                        if not self.position_mode:
                            self.target[j] = self.angle[j]
                self.position_mode = cmd == "P"
                state = True
        elif cmd == "Q" and bare:
            reply = (f"OK en={1 if self.enabled else 0} reason={self.reason} mode={mode} cap_ma={self.cap_ma}"
                     f" age_ms={(now_ms - self.last_cmd_ms) & 0xFFFFFFFF} bus={'ok' if self.fresh else 'down'}"
                     f" read_us={self.bus.read_us()} bus_err={self.bus_errors} homed={1 if self.homed else 0}")  # fmt: skip
        elif cmd == "L" and bare:
            reply = "OK " + " ".join(f"{j.name}={fixed2(j.lo)}:{fixed2(j.hi)}" for j in P.JOINTS)
        elif cmd == "Z":
            listing = args.strip(BLANK) == "?"
            if not listing and self.enabled:
                ok, reply = False, "ERR release the joints first (X)"
            elif not listing:
                v = None if bare else integers(args)
                ok = bare or v is not None
                bus_down = False
                if bare and any(self.off):
                    bus_down, ok = True, False
                zero = []
                for j, joint in enumerate(P.JOINTS):
                    if not ok:
                        break
                    if v is not None:
                        raw = v[j]
                    else:
                        raw = self.bus.read(joint.dxl_id, ADDR["position"])
                        if raw is None:
                            bus_down, ok = True, False
                            break
                    ok = HOME_COUNTS - ZERO_TRIM_LIMIT_COUNTS <= raw <= HOME_COUNTS + ZERO_TRIM_LIMIT_COUNTS
                    zero.append(raw)
                if ok:
                    self.homed = True
                    self.zero = zero
                    for j, joint in enumerate(P.JOINTS):
                        if v is not None:
                            if self.fresh:
                                self.angle[j] = joint.sign * (self.pos[j] - self.zero[j]) * DEG_PER_COUNT
                        else:
                            self.pos[j] = zero[j]
                            self.angle[j] = 0.0
                        self.rate[j] = 0.0
                elif bus_down:
                    self.fresh = False
                    reply = "ERR home: servo bus down"
                else:
                    reply = "ERR home must be 13 counts within the trim limit of mid travel"
            if ok:
                reply = "OK " + " ".join(str(z) for z in self.zero)
        else:
            ok, reply = False, "ERR unknown command"
        if ok:
            self.last_cmd_ms = now_ms
        if ok and state:
            reply = self._state_line(now_ms)
        return ok, reply


class SimGlove:
    """A glove on the bench: controller, servos, and something moving the joints.

    operator: time in seconds -> hand pose (cad.kinematics names). The servos sit where that hand puts them;
    each joint of the hand gives YIELD_DEG_PER_NM to the torque the servos put on it through the linkage,
    and stays inside the operator's range.
    With operator None nothing is in the glove: a servo's current turns its joint against the gearbox's own
    drag, reaching FREE_DEG_S_PER_MA after MOTOR_LAG_S (execution on the bench; the numbers are estimates).
    """

    YIELD_DEG_PER_NM = 100.0
    FREE_DEG_S_PER_MA = 1.5  # about the servo's no-load speed over its stall current
    LAG_S = 0.03
    MOTOR_LAG_S = 0.05

    def __init__(self, operator: Callable[[float], Mapping[str, float]] | None = None, size: str = "M",
                 execution_mode: bool = False) -> None:  # fmt: skip
        self.hand = validate_hand_size(size)
        self.bus = SimBus()
        self.controller = SimController(self.bus, execution_mode)
        self.operator = operator
        self.deg = [0.0] * N  # true servo angles from home
        self.speed = [0.0] * N
        self.now_ms = self.start_ms = self._elapsed_ms = 0

    def begin(self, now_ms: int) -> None:
        now32 = int(now_ms) & 0xFFFFFFFF
        self.now_ms = self.start_ms = now32  # the operator's time starts here
        self._elapsed_ms = 0
        if self.operator is not None:
            held = K.servo_angles(self.hand, K.full(self.operator(0.0)))
            self.deg = [held[j.name] for j in P.JOINTS]
        self.speed = [0.0] * N
        self._place()
        self.controller.begin(now32)

    def _place(self) -> None:
        for s, joint, deg in zip(self.bus.servo, P.JOINTS, self.deg):
            s.position = HOME_COUNTS + round(joint.sign * deg / DEG_PER_COUNT)

    def tick(self, now_ms: int) -> None:
        now32 = int(now_ms) & 0xFFFFFFFF
        raw_dt = (now32 - self.now_ms) & 0xFFFFFFFF
        if raw_dt >= 0x80000000:
            raw_dt = 0
        self.now_ms = now32
        self._elapsed_ms += raw_dt
        dt = raw_dt / 1000.0
        self.bus.advance(raw_dt)
        drive = [j.sign * (s.goal if s.driving() else 0) for j, s in zip(P.JOINTS, self.bus.servo)]
        if self.operator is None:
            self.speed = [w + (self.FREE_DEG_S_PER_MA * i - w) * dt / self.MOTOR_LAG_S for w, i in zip(self.speed, drive)]
            self.deg = [clamp(d + w * dt, j.lo - 5, j.hi + 5) for d, w, j in zip(self.deg, self.speed, P.JOINTS)]
        else:
            q = K.full(self.operator(self._elapsed_ms / 1000.0))
            if any(drive):  # torque on the hand's joints = J^T (servo torque)
                servo_nm = [P.servo_torque_nm(i) for i in drive]
                for name, nm in zip(K.HAND_NAMES, K.jacobian(self.hand, q).T @ servo_nm):
                    q[name] = clamp(q[name] + self.YIELD_DEG_PER_NM * float(nm), *K.HAND_RANGE[name])
            held = K.servo_angles(self.hand, q)
            blend = 1.0 - math.exp(-dt / self.LAG_S)
            self.deg = [d + (held[j.name] - d) * blend for d, j in zip(self.deg, P.JOINTS)]
        self._place()
        self.controller.tick(now32)

    def handle(self, line: str, now_ms: int) -> str:
        return self.controller.handle(line, now_ms)[1]
