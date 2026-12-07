"""Links and a client for glove1 (and the line protocol of docs/wiring.md).

The same GloveClient calls drive the real controller over USB serial (SerialLink) or the simulated glove
in-process (SimLink). Every state the client returns carries two times: the controller's own millisecond
count and the host clock's reading at the middle of the request, which is the one clock the recorder
stamps everything with (decisions A2).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from app.sim import SimGlove
from cad import parameters as P

N = len(P.JOINTS)


class LinkError(RuntimeError):
    """The link did not answer."""


class GloveError(RuntimeError):
    """The glove answered with an error, or with something the client cannot parse."""


class ManualClock:
    """A clock the tests turn by hand. Reads in nanoseconds, like time.monotonic_ns."""

    def __init__(self, start_ns: int = 0) -> None:
        self.now_ns = start_ns

    def __call__(self) -> int:
        return self.now_ns

    def advance_ms(self, ms: float) -> None:
        self.now_ns += round(ms * 1e6)


class SimLink:
    """In-process link to a SimGlove, which ticks every CONTROL_PERIOD_MS of the given clock."""

    def __init__(self, sim: SimGlove | None = None, clock: Callable[[], int] = time.monotonic_ns) -> None:
        self.sim, self.clock = sim or SimGlove(), clock
        self.connected = True
        self._last_ms = clock() // 1_000_000
        self.sim.begin(self._last_ms)

    def poll(self) -> None:
        now = self.clock() // 1_000_000
        while self._last_ms + P.CONTROL_PERIOD_MS <= now:
            self._last_ms += P.CONTROL_PERIOD_MS
            self.sim.tick(self._last_ms)

    def request(self, line: str) -> str:
        self.poll()
        if not self.connected:
            raise LinkError("link down")
        return self.sim.handle(line, self.clock() // 1_000_000)

    def close(self) -> None:
        self.connected = False


class SerialLink:
    """USB serial link to the controller."""

    def __init__(self, port: str, baud: int = P.USB_BAUD, timeout_s: float = 0.5) -> None:  # E configures 13 servos
        import serial  # pyserial

        try:  # pyserial's POSIX backend lets termios.error, which is neither of the others, out of tcflush on an unplug
            import termios

            posix = (termios.error,)
        except ImportError:
            posix = ()
        self._serial_error = (serial.SerialException, OSError, *posix)  # SerialTimeoutException (a blocked write) is one
        try:  # a write that cannot go out times out as a read does, rather than block the caller's release
            self._port = serial.Serial(port, baud, timeout=timeout_s, write_timeout=timeout_s)
        except self._serial_error as e:
            raise LinkError(f"cannot open {port}: {e}") from e

    def poll(self) -> None:
        pass

    def request(self, line: str) -> str:
        try:
            self._port.reset_input_buffer()
            self._port.write((line + "\n").encode())
            raw = self._port.readline()
        except self._serial_error as e:  # unplugged, or a write that timed out
            raise LinkError(f"{line[:1]!r}: {e}") from e
        if not raw:
            raise LinkError(f"no reply to {line[:1]!r}")
        if not raw.endswith(b"\n"):  # the read timed out mid-line: part of a reply is not a reply
            raise LinkError(f"reply to {line[:1]!r} cut short: {raw[:40]!r}")
        reply = raw.decode(errors="replace").strip()
        if not reply:
            raise LinkError(f"no reply to {line[:1]!r}")
        return reply

    def close(self) -> None:
        self._port.close()


@dataclass(frozen=True)
class State:
    host_ns: int  # host clock at the middle of the request
    glove_ms: int  # the controller's own clock
    enabled: bool
    angles: tuple[float, ...]  # servo angles, degrees from home, joint order
    currents: tuple[float, ...]  # measured, mA, joint sign

    def named(self) -> dict[str, float]:
        return dict(zip(P.JOINT_NAMES, self.angles))


class GloveClient:
    def __init__(self, link, clock: Callable[[], int] = time.monotonic_ns) -> None:
        self.link, self.clock = link, clock

    def _ok(self, line: str) -> str:
        reply = self.link.request(line)
        if not reply.startswith("OK"):
            raise GloveError(f"{line[:1]}: {reply}")
        return reply[2:].strip()

    def _state(self, line: str) -> State:
        t0 = self.clock()
        reply = self.link.request(line)
        t1 = self.clock()
        tokens = reply.split()
        if len(tokens) != 3 + 2 * N or tokens[0] != "S":
            raise GloveError(f"{line[:1]}: {reply}")
        values = [float(t) for t in tokens[3:]]
        return State((t0 + t1) // 2, int(tokens[1]), tokens[2] == "1", tuple(values[:N]), tuple(values[N:]))

    def version(self) -> str:
        return self._ok("V")

    def query(self) -> dict[str, str]:
        return dict(item.split("=", 1) for item in self._ok("Q").split())

    def limits(self) -> dict[str, tuple[float, float]]:
        out = {}
        for item in self._ok("L").split():
            name, span = item.split("=")
            out[name] = tuple(float(v) for v in span.split(":"))
        return out

    def check(self, allow_execution: bool = False) -> None:
        """Refuse to run against a controller whose joint table or cap differs from this checkout's, and, unless
        allow_execution, one in execution mode: its cap is for the bench with nothing in the glove (safety S1)."""
        want = {j.name: (j.lo, j.hi) for j in P.JOINTS}
        if self.limits() != want:
            raise GloveError("the controller's joint limits differ from cad/parameters.py: reflash it")
        mode = self.query()
        if mode["mode"] != "worn" and not (allow_execution and mode["mode"] == "execution"):
            raise GloveError(f"the controller is in {mode['mode']} mode (cap {mode['cap_ma']} mA), not worn: take the "
                             "jumper off D2 and reset it; only a bench run with nothing in the glove asks for execution mode")  # fmt: skip
        cap = P.EXEC_CURRENT_CAP_MA if mode["mode"] == "execution" else P.WORN_CURRENT_CAP_MA
        if int(mode["cap_ma"]) != cap:
            raise GloveError(f"the controller's cap {mode['cap_ma']} mA is not this checkout's {cap} mA")

    def enable(self) -> State:
        return self._state("E")

    def stop(self) -> None:
        self._ok("X")

    def heartbeat(self) -> State:
        return self._state("H")

    def torque(self, ma) -> State:
        """Ask for joint currents (mA, joint sign). The controller clamps them to its cap; the clip here only
        keeps a wild request inside what the protocol can carry."""
        return self._state("T " + " ".join(f"{min(max(v, -9999.0), 9999.0):.1f}" for v in ma))

    def position(self, deg) -> State:
        """Ask for servo-angle goals (degrees from home). The controller clamps them to the joint limits."""
        return self._state("P " + " ".join(f"{v:.2f}" for v in deg))

    def present_counts(self) -> list[int]:
        """Each servo's present position in counts: the home in use plus the state line's angles."""
        if self.query().get("bus") != "ok":
            raise GloveError("servo bus is down (hub switched off?): cannot read present servo counts")
        zero = [int(v) for v in self._ok("Z ?").split()]
        angles = self.heartbeat().angles
        return [z + round(j.sign * a * P.SERVO_COUNTS_PER_REV / 360.0) for z, j, a in zip(zero, P.JOINTS, angles)]

    def set_home(self, counts=None) -> list[int]:
        """Take the present pose as home, or restore saved counts (docs/calibration.md)."""
        return [int(v) for v in self._ok("Z" if counts is None else "Z " + " ".join(str(int(c)) for c in counts)).split()]
