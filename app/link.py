"""Links and a client for glove1 (and the line protocol of docs/wiring.md).

The same GloveClient calls drive the real controller over USB serial (SerialLink) or the simulated glove
in-process (SimLink). Every state the client returns carries two times: the controller's own millisecond
count and the host clock's reading at the middle of the request, which is the one clock the recorder
stamps everything with (decisions A2).
"""

from __future__ import annotations

import contextlib
import math
import re
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from app.mapping import _preview, finite_int_vector, finite_real, finite_vector
from app.sim import SimGlove
from cad import parameters as P

N = len(P.JOINTS)
HOME_COUNTS = P.SERVO_COUNTS_PER_REV // 2
ZERO_TRIM_LIMIT_COUNTS = round(P.ZERO_TRIM_LIMIT_DEG * P.SERVO_COUNTS_PER_REV / 360)
# E configures all 13 servos and may commit up to 4 XL330 EEPROM writes per servo:
# 2.14-2.79 s realistic worst case (40-50 ms EEPROM, fast RAM; DF-3), 3.72 s sketch all-deadline upper bound.
ENABLE_TIMEOUT_S = 4.5
_QUERY_REQUIRED_KEYS = frozenset({"en", "reason", "mode", "cap_ma", "age_ms", "bus", "read_us", "bus_err", "homed"})
_GLOVE_STOP_REASONS = frozenset({"boot", "stop", "link", "bus", "fault"})
_CAPTURE = object()
_MAX_BAUD = 0x7FFFFFFF  # C signed 32-bit int max for macOS pyserial IOSSIOSPEED
_MAX_TIMEOUT_S = 3600.0
_ASCII_UINT_RE = re.compile(r"\A[0-9]{1,20}\Z", re.ASCII)  # firmware put_uint() emits at most 20 ASCII digits (uint64)
_ASCII_FLOAT_RE = re.compile(r"\A[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z", re.ASCII)
_GLOVE1_NAME_BYTES = P.FIRMWARE_NAME.encode("ascii")
_HAND1_NAME_BYTES = b"hand1"
_SEMVER_BYTES_RE = re.compile(rb"\A[0-9]+\.[0-9]+\.[0-9]+\Z")
_IDENT_BYTES_RE = re.compile(rb"\A[A-Za-z0-9][A-Za-z0-9._-]*\Z")
_ASCII_UINT_BYTES_RE = re.compile(rb"\A[0-9]{1,20}\Z")
_SYNC_SEQ_LOCK = threading.Lock()
_SYNC_SESSION = 0


def _fresh_sync_seq() -> int:
    """Start each SerialLink session in a fresh, non-repeating numeric band so a stale
    prior-session V <seq> reply surviving in device EP3/ReplyTx can never false-match
    the new session's startup resync (NEON-R17-1)."""
    global _SYNC_SESSION
    with _SYNC_SEQ_LOCK:
        _SYNC_SESSION += 1
        session = _SYNC_SESSION
    return (session << 40) | (secrets.randbelow(1 << 39) + 1)


def _validate_request_line(line: str) -> bytes:
    """Validate a non-empty single-line printable ASCII command and encode it with a LF terminator."""
    if not isinstance(line, str) or not line or not line.isascii() or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in line):
        raise ValueError("request line must be non-empty single-line printable ASCII without CR, LF, NUL, or control characters")
    return (line + "\n").encode("ascii")


def _validate_port(port: object) -> str:
    if (
        not isinstance(port, str)
        or not port
        or not port.strip()
        or not port.isprintable()
        or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in port)
    ):
        raise ValueError(f"port must be a non-empty printable serial device path, got {_preview(port)}")
    return port


def _validate_baud(baud: object) -> int:
    if isinstance(baud, bool) or not isinstance(baud, int) or not (1 <= baud <= _MAX_BAUD):
        raise ValueError(f"baud must be an integer in 1..{_MAX_BAUD}, got {_preview(baud)}")
    return baud


def _validate_timeout_s(timeout_s: object) -> float:
    val = finite_real(timeout_s, "timeout_s")
    if not (0.0 < val <= _MAX_TIMEOUT_S):
        raise ValueError(f"timeout_s must be in (0, {_MAX_TIMEOUT_S:g}], got {_preview(timeout_s)}")
    return val


def _is_sync_reply(stripped: bytes, seq_bytes: bytes) -> bool:
    """Match an exact clean printable-ASCII V <seq> sync reply from either glove1 or hand1."""
    if not stripped or not all(0x20 <= b < 0x7F for b in stripped):
        return False
    parts = stripped.split(b" ")
    if (
        len(parts) == 7
        and parts[0] == b"OK"
        and parts[1] == _GLOVE1_NAME_BYTES
        and _SEMVER_BYTES_RE.fullmatch(parts[2]) is not None
        and _IDENT_BYTES_RE.fullmatch(parts[3]) is not None
        and parts[4] in (b"worn", b"execution")
        and parts[5].startswith(b"cap_ma=")
        and _ASCII_UINT_BYTES_RE.fullmatch(parts[5][7:]) is not None
        and parts[6] == seq_bytes
    ):
        return True
    if (
        len(parts) == 4
        and parts[0] == b"V"
        and parts[1] == _HAND1_NAME_BYTES
        and _SEMVER_BYTES_RE.fullmatch(parts[2]) is not None
        and parts[3] == seq_bytes
    ):
        return True
    return False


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
        self._last_ms = (clock() // 1_000_000) & 0xFFFFFFFF
        self.sim.begin(self._last_ms)

    def poll(self, now_ms: int | None = None) -> None:
        now = (self.clock() // 1_000_000 if now_ms is None else int(now_ms)) & 0xFFFFFFFF
        dt = (now - self._last_ms) & 0xFFFFFFFF
        if dt >= 0x80000000:
            return  # signed backward clock jitter: never advance ticks backwards
        while dt >= P.CONTROL_PERIOD_MS:
            self._last_ms = (self._last_ms + P.CONTROL_PERIOD_MS) & 0xFFFFFFFF
            dt -= P.CONTROL_PERIOD_MS
            self.sim.tick(self._last_ms)

    def request(self, line: str, timeout_s: float | None = None) -> str:
        _validate_request_line(line)
        if timeout_s is not None:
            _validate_timeout_s(timeout_s)
        now = (self.clock() // 1_000_000) & 0xFFFFFFFF
        self.poll(now)
        if not self.connected:
            raise LinkError("link down")
        return self.sim.handle(line, now)

    def mark_dirty(self) -> None:
        pass

    def close(self) -> None:
        self.connected = False


class SerialLink:
    """USB serial link to the controller."""

    _dirty_tx: bool = True
    _first_flush: bool = False
    _sync_seq: int = 0
    _closed: bool = False

    def __init__(self, port: str, baud: int = P.USB_BAUD, timeout_s: float = 0.5) -> None:  # E configures 13 servos
        port = _validate_port(port)
        baud = _validate_baud(baud)
        timeout_val = _validate_timeout_s(timeout_s)

        import serial  # pyserial

        try:  # pyserial's POSIX backend lets termios.error, which is neither of the others, out of tcflush on an unplug
            import termios

            posix = (termios.error,)
        except ImportError:
            posix = ()
        self._serial_error = (serial.SerialException, OSError, *posix)  # SerialTimeoutException (a blocked write) is one
        self._timeout_s = timeout_val
        self._dirty_tx = True  # resync any stale device-side partial line or unread reply on port open (DF-2)
        self._first_flush = True
        self._sync_seq = _fresh_sync_seq()
        self._closed = False
        try:  # a write that cannot go out times out as a read does, rather than block the caller's release
            self._port = serial.Serial(port, baud, timeout=timeout_val, write_timeout=timeout_val)
        except self._serial_error as e:
            raise LinkError(f"cannot open {port}: {e}") from e

    def poll(self) -> None:
        pass

    def mark_dirty(self) -> None:
        """Arm V <seq> resync before the next command (NEON-R17-1)."""
        self._dirty_tx = True

    def _reset_output_buffer(self) -> None:
        reset_out = getattr(self._port, "reset_output_buffer", None)
        if reset_out is not None:
            try:
                reset_out()
            except self._serial_error:
                pass

    def _write_all(self, data: bytes) -> None:
        written = self._port.write(data)
        if written is not None and written < len(data):
            raise OSError(f"short serial write ({written}/{len(data)})")

    def _readline_nonempty(self, timeout_s: float | None = None) -> bytes:
        """Read one newline-terminated non-empty reply line within the deadline, skipping standalone
        blank CR/LF or NUL+CR/LF framing separators (e.g. glove1/hand1 ReplyTx recovery separator).
        Non-empty poisoned prefixes (b'<prefix>\\x00\\r\\n') are returned so request() rejects them immediately."""
        budget = _validate_timeout_s(self._timeout_s if timeout_s is None else timeout_s)
        deadline = time.monotonic() + budget
        prev = getattr(self._port, "timeout", self._timeout_s)
        timeout_changed = False
        try:
            if timeout_s is not None and budget != prev:
                timeout_changed = True
                self._port.timeout = budget
            for _ in range(64):
                raw = self._port.readline()
                if not raw.endswith(b"\n"):
                    return raw
                if raw.strip(b"\x00\r\n"):
                    return raw
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return b""
                timeout_changed = True
                self._port.timeout = remaining
            return b""
        finally:
            if timeout_changed:
                try:
                    self._port.timeout = prev
                except self._serial_error:
                    pass

    def _flush_dirty_tx(self, *, timeout_s: float | None = None, reset_out: bool = True) -> None:
        """Poison and discard any partial line left in glove1's Controller::feed or hand1's LineReader
        after port open or a failed/short/interrupted/timed-out/corrupt transaction using b'\\x00\\n'
        (never bare b'\\n', which could run a valid prefix), then send a monotonic session-unique sync
        tag 'V <seq>\\n' and drain replies until the exact tagged V reply arrives (NEON-R17-1)."""
        self._port.reset_input_buffer()
        if self._sync_seq == 0:
            self._sync_seq = _fresh_sync_seq()
        self._sync_seq += 1
        seq_bytes = str(self._sync_seq).encode("ascii")
        self._write_all(b"\x00\nV " + seq_bytes + b"\n")
        base_timeout = _validate_timeout_s(self._timeout_s)
        budget = base_timeout if timeout_s is None else _validate_timeout_s(timeout_s)
        if self._first_flush:
            self._first_flush = False
            if base_timeout >= 0.5:
                budget = max(budget, ENABLE_TIMEOUT_S)
        deadline = time.monotonic() + budget
        prev = getattr(self._port, "timeout", self._timeout_s)
        timeout_changed = False
        try:
            if budget != prev:
                timeout_changed = True
                self._port.timeout = budget
            for _ in range(1024):
                raw = self._port.readline()
                if not raw.endswith(b"\n"):
                    break
                stripped = raw[:-2] if raw.endswith(b"\r\n") else raw[:-1]
                if _is_sync_reply(stripped, seq_bytes):
                    self._port.reset_input_buffer()
                    self._dirty_tx = False
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                timeout_changed = True
                self._port.timeout = remaining
        finally:
            if timeout_changed:
                try:
                    self._port.timeout = prev
                except self._serial_error:
                    pass
        if reset_out:
            self._reset_output_buffer()
        raise LinkError("no reply to dirty-TX flush")

    def request(self, line: str, timeout_s: float | None = None) -> str:
        wire = _validate_request_line(line)
        req_timeout = None if timeout_s is None else _validate_timeout_s(timeout_s)
        if self._closed or self._port is None:
            raise LinkError("serial link is closed")
        try:
            if self._dirty_tx:
                try:
                    self._flush_dirty_tx(timeout_s=req_timeout, reset_out=(line != "X"))
                except LinkError:
                    if line == "X":
                        # _flush_dirty_tx() already wrote b"\x00\nV <seq>\n" to poison any partial line; even if
                        # the controller is still busy (e.g. Ctrl-C during a slow E), put X\n on the wire right
                        # behind it so release runs in FIFO order as soon as the controller finishes (DF-6).
                        try:
                            self._write_all(wire)
                        except self._serial_error:
                            pass
                    raise
            self._port.reset_input_buffer()
            self._dirty_tx = True
            self._write_all(wire)
            raw = self._readline_nonempty(req_timeout)
        except LinkError:
            self._dirty_tx = True
            raise
        except self._serial_error as e:  # unplugged, short write, or a write that timed out
            self._dirty_tx = True
            self._reset_output_buffer()
            raise LinkError(f"{line[:1]!r}: {e}") from e
        except BaseException:
            self._dirty_tx = True
            self._reset_output_buffer()
            raise
        if not raw:
            raise LinkError(f"no reply to {line[:1]!r}")
        if not raw.endswith(b"\n"):  # the read timed out mid-line: part of a reply is not a reply
            raise LinkError(f"reply to {line[:1]!r} cut short: {raw[:40]!r}")
        if b"\x00" in raw:  # ReplyTx aborted this reply mid-line with the NUL+CR/LF poison separator (CARBON-R8-1)
            raise LinkError(f"reply to {line[:1]!r} aborted mid-line: {raw[:40]!r}")
        line_bytes = raw[:-2] if raw.endswith(b"\r\n") else raw[:-1]
        try:
            reply = line_bytes.decode("ascii")
        except UnicodeDecodeError:
            raise LinkError(f"non-ASCII reply to {line[:1]!r}: {raw[:40]!r}") from None
        if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in reply):
            raise LinkError(f"control byte in reply to {line[:1]!r}: {raw[:40]!r}")
        if not reply.strip():
            raise LinkError(f"no reply to {line[:1]!r}")
        self._dirty_tx = False
        return reply

    def close(self) -> None:
        if self._closed:
            return
        port = getattr(self, "_port", None)
        if port is None:
            self._closed = True
            return
        try:
            port.close()
        except self._serial_error as e:
            raise LinkError(f"cannot close port: {e}") from e
        finally:
            self._closed = True
            self._port = None


@dataclass(frozen=True)
class State:
    host_ns: int  # host clock at the middle of the request
    glove_ms: int  # the controller's own clock
    enabled: bool
    angles: tuple[float, ...]  # servo angles, degrees from home, joint order
    currents: tuple[float, ...]  # measured, mA, joint sign
    fresh: bool = True  # the controller's last tick or E read every servo

    def named(self) -> dict[str, float]:
        return dict(zip(P.JOINT_NAMES, self.angles))


class GloveClient:
    def __init__(self, link, clock: Callable[[], int] = time.monotonic_ns) -> None:
        self.link, self.clock = link, clock

    def _mark_link_dirty(self) -> None:
        mark = getattr(self.link, "mark_dirty", None)
        if callable(mark):
            mark()

    def _protocol_error(self, message: str) -> GloveError:
        self._mark_link_dirty()
        return GloveError(message)

    def _request(self, line: str, timeout_s: float | None = None) -> str:
        if timeout_s is not None and isinstance(self.link, SerialLink):
            reply = self.link.request(line, timeout_s=timeout_s)
        else:
            reply = self.link.request(line)
        if "\x00" in reply:
            raise self._protocol_error(f"{line[:1]}: reply aborted mid-line: {reply[:40]!r}")
        if not reply.isascii() or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in reply):
            raise self._protocol_error(f"{line[:1]}: non-ASCII or control reply: {reply[:40]!r}")
        return reply

    def _ok(self, line: str) -> str:
        reply = self._request(line)
        if reply != "OK" and not reply.startswith("OK "):
            raise self._protocol_error(f"{line[:1]}: {reply}")
        return reply[2:].strip()

    def _state(self, line: str, timeout_s: float | None = None, *, require_enabled: bool = False) -> State:
        t0 = self.clock()
        reply = self._request(line, timeout_s=timeout_s)
        t1 = self.clock()
        tokens = reply.split()
        if len(tokens) != 4 + 2 * N or tokens[0] != "S" or tokens[2] not in ("0", "1") or tokens[3] not in ("0", "1"):
            raise self._protocol_error(f"{line[:1]}: {reply}")
        if require_enabled and tokens[2] != "1":
            raise self._protocol_error(f"{line[:1]}: unexpected disabled state reply: {reply}")
        if not _ASCII_UINT_RE.fullmatch(tokens[1]) or not all(_ASCII_FLOAT_RE.fullmatch(t) for t in tokens[4:]):
            raise self._protocol_error(f"{line[:1]}: {reply}")
        try:
            glove_ms = int(tokens[1])
            values = [float(t) for t in tokens[4:]]
        except ValueError:
            raise self._protocol_error(f"{line[:1]}: {reply}") from None
        if not (0 <= glove_ms <= 0xFFFFFFFF) or not all(math.isfinite(v) and abs(v) < 2.0e7 for v in values):
            raise self._protocol_error(f"{line[:1]}: invalid state value in {reply}")
        return State((t0 + t1) // 2, glove_ms, tokens[2] == "1", tuple(values[:N]), tuple(values[N:]), fresh=tokens[3] == "1")

    def version(self) -> str:
        body = self._ok("V")
        tokens = body.split()
        if len(tokens) != 5 or tokens[3] not in ("worn", "execution") or not tokens[4].startswith("cap_ma="):
            raise self._protocol_error(f"V: malformed reply {body!r}")
        cap_val = tokens[4].split("=", 1)[1]
        if not _ASCII_UINT_RE.fullmatch(cap_val):
            raise self._protocol_error(f"V: malformed reply {body!r}")
        return body

    def query(self) -> dict[str, str]:
        body = self._ok("Q")
        out: dict[str, str] = {}
        for item in body.split():
            if "=" not in item:
                raise self._protocol_error(f"Q: malformed field {item!r} in {body!r}")
            key, val = item.split("=", 1)
            if not key or not val or key in out:
                raise self._protocol_error(f"Q: invalid or duplicate field {item!r} in {body!r}")
            out[key] = val
        if not (_QUERY_REQUIRED_KEYS <= out.keys()):
            missing = sorted(_QUERY_REQUIRED_KEYS - out.keys())
            raise self._protocol_error(f"Q: missing required fields {missing} in {body!r}")
        en = out["en"]
        reason = out["reason"]
        if (
            en not in ("0", "1")
            or not ((en == "1" and reason == "none") or (en == "0" and reason in _GLOVE_STOP_REASONS))
            or out["mode"] not in ("worn", "execution")
            or out["bus"] not in ("ok", "down")
            or out["homed"] not in ("0", "1")
        ):
            raise self._protocol_error(f"Q: malformed status fields in {body!r}")
        for num_key in ("cap_ma", "age_ms", "read_us", "bus_err"):
            if not _ASCII_UINT_RE.fullmatch(out[num_key]):
                raise self._protocol_error(f"Q: non-integer {num_key}={out[num_key]!r} in {body!r}")
        return out

    def limits(self) -> dict[str, tuple[float, float]]:
        body = self._ok("L")
        out: dict[str, tuple[float, float]] = {}
        for item in body.split():
            if "=" not in item:
                raise self._protocol_error(f"L: malformed item {item!r}")
            name, span = item.split("=", 1)
            parts = span.split(":")
            if not name or name in out or len(parts) != 2:
                raise self._protocol_error(f"L: invalid or duplicate limit {item!r}")
            if not (_ASCII_FLOAT_RE.fullmatch(parts[0]) and _ASCII_FLOAT_RE.fullmatch(parts[1])):
                raise self._protocol_error(f"L: non-numeric limit {item!r}")
            try:
                lo, hi = float(parts[0]), float(parts[1])
            except ValueError:
                raise self._protocol_error(f"L: non-numeric limit {item!r}") from None
            if not (math.isfinite(lo) and math.isfinite(hi) and abs(lo) < 2.0e7 and abs(hi) < 2.0e7 and lo < hi):
                raise self._protocol_error(f"L: invalid limit bounds {item!r}")
            out[name] = (lo, hi)
        if len(out) != N:
            raise self._protocol_error(f"L: expected {N} joint limits, got {len(out)}")
        return out

    def _validate_status(
        self,
        status: dict[str, str],
        *,
        allow_execution: bool = False,
        require_home: bool = False,
    ) -> int:
        mode_name = status.get("mode")
        cap_raw = status.get("cap_ma")
        if mode_name not in ("worn", "execution") or not isinstance(cap_raw, str) or not _ASCII_UINT_RE.fullmatch(cap_raw):
            raise GloveError(f"Q: missing or invalid mode/cap_ma in {status!r}")
        try:
            got_cap = int(cap_raw)
        except ValueError:
            raise GloveError(f"Q: invalid cap_ma {cap_raw!r}") from None
        if mode_name != "worn" and not (allow_execution and mode_name == "execution"):
            raise GloveError(f"the controller is in {mode_name} mode (cap {cap_raw} mA), not worn: take the "
                             "jumper off D2 and reset it; only a bench run with nothing in the glove asks for execution mode")  # fmt: skip
        cap = P.EXEC_CURRENT_CAP_MA if mode_name == "execution" else P.WORN_CURRENT_CAP_MA
        if got_cap != cap:
            raise GloveError(f"the controller's cap {cap_raw} mA is not this checkout's {cap} mA")
        if require_home and status.get("homed") != "1":
            raise GloveError("the controller has no home set (rebooted?): pass --home FILE or call set_home() first (docs/calibration.md section 1)")
        return got_cap

    def _abort_enabled(self) -> None:
        try:
            self.stop()
        except Exception:
            pass
        raise GloveError("the glove's joints are already enabled: release the glove (X) before starting")

    def _disarm_if_enabled(self) -> None:
        try:
            should_stop = self.query().get("en") != "0"
        except Exception:
            should_stop = True
        if should_stop:
            with contextlib.suppress(Exception):
                self.stop()

    def check_disabled(self) -> dict[str, str]:
        """Query Q and refuse if enabled, failing closed by sending X on any Q error or en != '0'."""
        try:
            status = self.query()
        except Exception:
            with contextlib.suppress(Exception):
                self.stop()
            raise
        if status.get("en") != "0":
            self._abort_enabled()
        return status

    def check(
        self,
        allow_execution: bool = False,
        require_home: bool | None = None,
        *,
        refuse_enabled: bool = False,
    ) -> dict[str, str]:
        """Refuse to run against a controller whose joint table or cap differs from this checkout's, and, unless
        allow_execution, one in execution mode: its cap is for the bench with nothing in the glove (safety S1).
        When require_home is True (or None on a hardware SerialLink), also refuse a controller that has not
        received Z since boot (DF-M1, CARBON-R17-4). When refuse_enabled is True, query, disarm via X (including
        fail-closed on a failed or unparseable Q), and validate status before checking limits, disarm if limits()
        fails or mismatches, then re-query Q after limits() to verify en==0 and return fresh status."""
        explicit_no_home = require_home is False
        req_home = isinstance(self.link, SerialLink) if require_home is None else bool(require_home)
        was_homed = False
        if refuse_enabled:
            pre_status = self.check_disabled()
            self._validate_status(pre_status, allow_execution=allow_execution, require_home=req_home)
            was_homed = pre_status.get("homed") == "1"
        want = [(j.name, (j.lo, j.hi)) for j in P.JOINTS]
        try:
            got_limits = list(self.limits().items())
        except Exception:
            if refuse_enabled:
                self._disarm_if_enabled()
            raise
        if got_limits != want:
            if refuse_enabled:
                self._disarm_if_enabled()
            raise GloveError("the controller's joint limits or joint order differ from cad/parameters.py: reflash it")
        status = self.check_disabled() if refuse_enabled else self.query()
        self._validate_status(
            status,
            allow_execution=allow_execution,
            require_home=req_home or (was_homed and not explicit_no_home),
        )
        return status

    def enable(self) -> State:
        return self._state("E", timeout_s=ENABLE_TIMEOUT_S, require_enabled=True)

    def stop(self) -> None:
        reply = self._request("X")
        if reply != "OK":
            raise self._protocol_error(f"X: {reply}")

    def heartbeat(self) -> State:
        return self._state("H")

    def _finite_vector(self, values, what: str) -> list[float]:
        return finite_vector(values, N, what, message=f"{what} must be {N} finite numbers", err_type=GloveError)

    def torque(self, ma) -> State:
        """Ask for joint currents (mA, joint sign). The controller clamps them to its cap; the clip here only
        keeps a wild request inside what the protocol can carry."""
        vec = self._finite_vector(ma, "torque")
        return self._state("T " + " ".join(f"{min(max(v, -9999.0), 9999.0):.1f}" for v in vec), require_enabled=True)

    def position(self, deg) -> State:
        """Ask for servo-angle goals (degrees from home). The controller clamps them to the joint limits; the clip
        here only keeps a wild request inside what the protocol can carry."""
        vec = self._finite_vector(deg, "position")
        return self._state("P " + " ".join(f"{min(max(v, -9999.0), 9999.0):.2f}" for v in vec), require_enabled=True)

    def _parse_counts(self, body: str) -> list[int]:
        tokens = body.split()
        if len(tokens) != N:
            raise self._protocol_error(f"Z: expected {N} counts, got {len(tokens)}")
        if not all(_ASCII_UINT_RE.fullmatch(t) for t in tokens):
            raise self._protocol_error(f"Z: malformed counts {body!r}")
        counts = [int(t) for t in tokens]
        lo, hi = HOME_COUNTS - ZERO_TRIM_LIMIT_COUNTS, HOME_COUNTS + ZERO_TRIM_LIMIT_COUNTS
        if not all(lo <= c <= hi for c in counts):
            raise self._protocol_error(f"Z: home counts outside trim limit [{lo}, {hi}]: {counts!r}")
        return counts

    def present_counts(self) -> list[int]:
        """Each servo's present position in counts: the home in use plus the state line's angles."""
        if self.query().get("bus") != "ok":
            raise GloveError("servo bus is down (hub switched off?): cannot read present servo counts")
        zero = self._parse_counts(self._ok("Z ?"))
        state = self.heartbeat()
        if not state.fresh:
            raise GloveError("servo bus is down (hub switched off?): cannot read present servo counts")
        if self._parse_counts(self._ok("Z ?")) != zero:
            raise GloveError("controller home counts changed mid-read (rebooted?): retry reading present servo counts")
        angles = state.angles
        return [z + round(j.sign * a * P.SERVO_COUNTS_PER_REV / 360.0) for z, j, a in zip(zero, P.JOINTS, angles)]

    def _set_home_ok(self, cmd: str) -> list[int]:
        try:
            return self._parse_counts(self._ok(cmd))
        except GloveError as exc:
            msg = str(exc)
            if "release the joints first" in msg:
                with contextlib.suppress(Exception):
                    self.stop()
            elif not msg.startswith("Z: ERR home"):
                self._disarm_if_enabled()
            raise
        except Exception:
            self._disarm_if_enabled()
            raise

    def set_home(self, counts=_CAPTURE) -> list[int]:
        """Take the present pose as home (no argument), or restore saved integer counts (docs/calibration.md)."""
        if counts is _CAPTURE:
            return self._set_home_ok("Z")
        ints = finite_int_vector(counts, N, "home counts", message=f"home counts must be {N} integers", err_type=GloveError)
        lo, hi = HOME_COUNTS - ZERO_TRIM_LIMIT_COUNTS, HOME_COUNTS + ZERO_TRIM_LIMIT_COUNTS
        if not all(lo <= c <= hi for c in ints):
            raise GloveError(f"home counts outside trim limit [{lo}, {hi}]: {_preview(ints)}")
        got = self._set_home_ok("Z " + " ".join(str(c) for c in ints))
        if got != ints:
            err = self._protocol_error(f"Z: controller stored {got}, sent {ints}")
            self._disarm_if_enabled()
            raise err
        return got
