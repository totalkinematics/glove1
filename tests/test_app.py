"""App acceptance (docs/spec.md): the simulated glove is the firmware; recording on one clock; the hand1
bridge, with force feedback from a simulated hand1's obstacle; the policy runner. Everything here runs without hardware."""

from __future__ import annotations

import dataclasses
import functools
import json
import math
import subprocess
import types

import numpy as np
import pytest

from app import main as cli
from app.link import GloveClient, GloveError, LinkError, ManualClock, SerialLink, SimLink
from app.mapping import HAND1_NAMES
from app.policy import ReplayPolicy, Runner
from app.recorder import CAMERA_HZ, JOINT_HZ, Recorder, SimCamera, SimTracker
from app.sim import SimBus, SimController, SimGlove
from app.teleop import Bridge, Hand1, SimHand1
from cad import kinematics as K
from cad import parameters as P
from tests.test_firmware import build

N = len(P.JOINTS)


class Rig:
    """A simulated glove on a clock the test turns by hand."""

    def __init__(self, operator=None, execution_mode: bool = False, size: str = "M") -> None:
        self.clock = ManualClock(5_000_000_000)
        self.sim = SimGlove(operator, size, execution_mode)
        self.link = SimLink(self.sim, self.clock)
        self.glove = GloveClient(self.link, self.clock)

    def sleep(self, seconds: float) -> None:
        self.clock.advance_ms(seconds * 1000)
        self.link.poll()

    def ms(self) -> int:
        return self.clock() // 1_000_000

    def torque_on(self) -> int:
        return sum(1 for s in self.sim.bus.servo if s.torque)


def closing_hand(t: float) -> dict[str, float]:
    k = min(t / 2.0, 1.0)
    return {"index_mcp": 80 * k, "index_pip": 70 * k, "middle_mcp": 60 * k, "thumb_opp": 30 + 30 * k}


# --- The simulator is the firmware ---------------------------------------------------------------
def replay_script() -> list[str]:
    rng = np.random.default_rng(5)
    lines = ["V", "Q", "L", "T " + " ".join(["0"] * N), "E",
             "P " + " ".join(["2.45"] * N), "@ 50", "H", "P " + " ".join(["-5.15"] * N), "@ 50", "H",
             "@ 30", "H", "Z", "X", "Z", "Z ?", "E"]
    for i in range(120):
        values = rng.uniform(-900, 900, N) if i % 4 else rng.uniform(-60, 60, N)
        is_pos = i % 5 == 0
        fmt = ".2f" if is_pos else ".1f"
        lines.append(("P " if is_pos else "T ") + " ".join(f"{v:{fmt}}" for v in values))
        lines.append(f"! {rng.integers(0, N)} {2048 + int(rng.integers(-700, 700))}")
        lines.append(f"@ {int(rng.choice([10, 10, 20, 50]))}")
        if i % 17 == 0:
            lines += ["Q", "bogus", "T 1 2", "H now", f"@ {int(rng.choice([90, 110, 250]))}", "H", "Q", "E"]
    lines += ["X", "~ 0", "@ 30", "H", "Q", "~ 1", "@ 20", "H", "Q",
              "E", "@ 20", "~ 0", "X", "@ 10", "Q", "Z", "Z foo", "Z 1 2 3", "Z " + " ".join(["10000000"] * N),
              "Z ?", "Z ?x", "Z 2048+2048 " + " ".join(["2048"] * (N - 2)), "Z " + " ".join(["2048"] * (N + 1)),
              "Z " + " ".join(["2050"] * N), "~ 1", "@ 20", "Q",
              "Z 2048 2048 2148 " + " ".join(["2048"] * 10), "Z 1 2 3", "Z ?", "E",
              # NEON-R24-1 / OPUS-R24-1 / CARBON-R24-3: succeeding re-entrant E zeroes want_ma & clears position_mode,
              # exact G06 middle_pip 45.0 deg (+512 counts) clamps outward torque, and glued T tokens are refused.
              "T " + " ".join(["100.0"] * N), "@ 10", "E", "@ 10", "H",
              "P " + " ".join(["15.0"] * N), "@ 10", "X", "E", "! 0 2148", "@ 10", "H",
              "P " + " ".join(["15.0"] * N), "@ 10", "E", "! 0 2198", "@ 10", "H",
              "Z " + " ".join(["2048"] * N), "X", "Z " + " ".join(["2048"] * N), "E",
              "! 5 2560", "T " + " ".join(["100.0"] * N), "@ 10", "H",
              "T " + " ".join(["-100.0"] * N), "@ 10", "H",
              "T 1-2 3 4 5 6 7 8 9 10 11 12 13",
              "P " + " ".join(["500"] * N), "@ 400", "Q"]
    return lines


@pytest.mark.parametrize("execution", [False, True])
def test_simulator_and_firmware_give_the_same_replies(tmp_path, execution):
    """One script through firmware/src/controller.cpp and through app/sim.py: every reply must match."""
    script = (["# execution"] if execution else []) + replay_script()
    exe = build(tmp_path, "firmware_replay.cpp")
    fw_run = subprocess.run([str(exe)], input="\n".join(script) + "\n", capture_output=True, text=True, timeout=60)
    assert fw_run.returncode == 0 and fw_run.stderr.strip() == "", fw_run.stdout + fw_run.stderr
    firmware = fw_run.stdout.splitlines()
    bus = SimBus()
    sim, now, mine = SimController(bus, execution), 0, []
    mine.append("BEGIN ok" if sim.begin(now) else "BEGIN fault")
    for line in script:
        if line.startswith("#"):
            continue
        if line.startswith("@"):
            for _ in range(0, int(line[1:]), P.CONTROL_PERIOD_MS):
                now += P.CONTROL_PERIOD_MS
                bus.advance(P.CONTROL_PERIOD_MS)
                sim.tick(now)
        elif line.startswith("!"):
            j, counts = (int(v) for v in line[1:].split())
            bus.servo[j].position = counts
        elif line.startswith("~"):
            bus.power = int(line[1:]) != 0
        else:
            mine.append(sim.handle(line, now)[1])
    assert len(firmware) == len(mine) > 150
    assert firmware == mine
    assert bus.max_goal == sim.cap_ma and bus.refused == 0


def test_sim_controller_enable_reset_and_exact_limit_boundaries():
    """Pin app/sim.py safety guards directly (NEON-R24-1 SIM1/SIM2/SIM3, CARBON-R24-3):
    re-entrant E zeroes want_ma, E clears position_mode across X->E and re-entrant E, and limit() enforces >= / <=."""
    from app.sim import HOME_COUNTS

    bus = SimBus()
    sim = SimController(bus)
    assert sim.begin(1000)
    assert sim.handle("E", 1000)[0]
    assert sim.handle("T " + " ".join(["100.0"] * N), 1000)[0]
    sim.tick(1010)
    assert all(s.goal == j.sign * 100 for s, j in zip(bus.servo, P.JOINTS))
    # Succeeding re-entrant E zeroes want_ma so the next tick writes 0 mA without a new T.
    assert sim.handle("E", 1010)[0]
    sim.tick(1020)
    assert sim.enabled and all(s.goal == 0 for s in bus.servo)

    # E clears position_mode after both P -> X -> E and P -> re-entrant E.
    for reentrant in (False, True):
        bus2 = SimBus()
        sim2 = SimController(bus2)
        assert sim2.begin(1000) and sim2.handle("E", 1000)[0]
        assert sim2.handle("P " + " ".join(["15.0"] * N), 1000)[0]
        sim2.tick(1010)
        assert bus2.servo[0].goal != 0
        if not reentrant:
            assert sim2.handle("X", 1010)[0]
        assert sim2.handle("E", 1010)[0]
        for s in bus2.servo:
            s.position = HOME_COUNTS + 100
        sim2.tick(1020)
        assert sim2.enabled and all(s.goal == 0 for s in bus2.servo)

    # Exact deg == hi and deg == lo boundaries in SimController.limit() and end-to-end G06 middle_pip at JOINTS[5].hi.
    for j, joint in enumerate(P.JOINTS):
        assert sim.limit(j, 100.0, joint.hi) == 0.0
        assert sim.limit(j, -100.0, joint.hi) == -100.0
        assert sim.limit(j, -100.0, joint.lo) == 0.0
        assert sim.limit(j, 100.0, joint.lo) == 100.0
    hi5_counts = math.ceil(P.JOINTS[5].hi * P.SERVO_COUNTS_PER_REV / 360.0)
    bus.servo[5].position = HOME_COUNTS + P.JOINTS[5].sign * hi5_counts
    assert sim.handle("T " + " ".join(["100.0"] * N), 1020)[0]
    sim.tick(1030)
    assert sim.angle[5] >= P.JOINTS[5].hi and bus.servo[5].goal == 0
    assert sim.handle("T " + " ".join(["-100.0"] * N), 1030)[0]
    sim.tick(1040)
    assert bus.servo[5].goal == P.JOINTS[5].sign * -100


# --- Client, cap and link loss, as the app sees them -------------------------------------------------
def test_client_reads_the_glove_and_checks_it_matches_this_checkout():
    rig = Rig(closing_hand)
    assert rig.glove.version().startswith(f"glove1 0.1.0 XL330-M077-T worn cap_ma={P.WORN_CURRENT_CAP_MA}")
    rig.glove.check()
    rig.sleep(1.0)
    state = rig.glove.heartbeat()
    want = K.servo_angles(P.HANDS["M"], closing_hand(1.0))
    assert not state.enabled and state.fresh and state.glove_ms == rig.ms()
    assert max(abs(state.named()[n] - want[n]) for n in P.JOINT_NAMES) < 1.5  # the sim lags the hand a little
    back = K.hand_angles(P.HANDS["M"], state.named())
    assert back["index_mcp"] == pytest.approx(40.0, abs=2.0) and back["ring_mcp"] == pytest.approx(0.0, abs=0.5)


def test_no_command_from_the_app_can_exceed_the_cap():
    rig = Rig(closing_hand)
    rig.glove.enable()
    for _ in range(30):
        state = rig.glove.torque([5000.0, -5000.0] * 6 + [5000.0])
        rig.sleep(0.01)
    assert max(abs(c) for c in state.currents) == P.WORN_CURRENT_CAP_MA == rig.sim.bus.max_goal
    assert all(s.current_limit == P.WORN_CURRENT_CAP_MA for s in rig.sim.bus.servo)
    with pytest.raises(GloveError):
        rig.glove.position([float("nan")] * N)


def test_a_silent_host_releases_every_joint_within_the_stated_time():
    rig = Rig(closing_hand)
    rig.glove.enable()
    rig.glove.torque([200.0] * N)
    rig.sleep(P.LINK_TIMEOUT_MS / 1000)
    assert rig.torque_on() == N
    rig.link.close()  # the app dies with the controller still powered (a pulled cable kills the controller: safety S2)
    rig.sleep((P.RELEASE_TIME_MS - P.LINK_TIMEOUT_MS) / 1000)
    assert rig.torque_on() == 0 and rig.sim.controller.reason == "link"
    with pytest.raises(LinkError):
        rig.glove.heartbeat()


def test_serial_link_turns_port_faults_and_cut_lines_into_link_errors(monkeypatch):  # Neon review 2026-12-02, minor
    """The same SerialLink drives hand1 in teleop: a write that blocks, a line cut short by the read timeout, or an
    unplugged port must each come out as LinkError, so the caller's finally releases the glove."""
    import serial

    opened = {}

    class Port:
        def __init__(self, port, baud, timeout=None, write_timeout=None):
            opened.update(timeout=timeout, write_timeout=write_timeout)
            if port == "/dev/gone":
                raise OSError(2, "No such file or directory")
            self.replies, self.fail_write, self.fail_read, self.fail_reset = [], False, False, False
            self._sync = []

        def reset_input_buffer(self):
            if self.fail_reset:  # pyserial's POSIX tcflush on an unplugged port (Neon re-check, glove1-code-6 F2)
                import termios

                raise termios.error(9, "Bad file descriptor")

        def write(self, data):
            if self.fail_write:
                raise serial.SerialTimeoutException("Write timeout")
            if data.startswith(b"\x00\nV ") and data.endswith(b"\n"):
                seq = data[len(b"\x00\nV ") : -1]
                self._sync.extend([
                    b"ERR bad byte in line\r\n",
                    f"OK glove1 0.1.0 XL330-M077-T worn cap_ma={P.WORN_CURRENT_CAP_MA} ".encode("ascii") + seq + b"\r\n",
                ])
            return len(data)

        def readline(self):
            if self.fail_read:
                raise serial.SerialException("device reports readiness to read but returned no data")
            if self._sync:
                return self._sync.pop(0)
            return self.replies.pop(0) if self.replies else b""

        def close(self):
            pass

    monkeypatch.setattr(serial, "Serial", Port)
    link = SerialLink("/dev/fake")
    assert opened["write_timeout"] is not None and opened["write_timeout"] == opened["timeout"]
    link._port.replies = [b"OK\r\n", b"OK P clam"]
    assert link.request("X") == "OK"
    with pytest.raises(LinkError, match="cut short"):  # the read timed out mid-line
        link.request("P")
    with pytest.raises(LinkError):  # nothing at all
        link.request("Q")
    link._port.fail_write = True
    with pytest.raises(LinkError):
        link.request("X")
    link._port.fail_write, link._port.fail_read = False, True
    with pytest.raises(LinkError):
        link.request("X")
    link._port.fail_read, link._port.fail_reset = False, True
    with pytest.raises(LinkError):
        link.request("X")
    with pytest.raises(LinkError, match="cannot open"):
        SerialLink("/dev/gone")


def test_present_counts_read_back_every_servo():
    """Home is taken one arm at a time (docs/calibration.md section 1): the app reads the counts back."""
    rig = Rig(None)
    rig.glove.set_home([2048 + 30 * j for j in range(N)])
    # Zero elapsed ticks after set_home(): present_counts() must already match true positions (GLOVE1-FWA-5, FWA-10).
    assert rig.glove.present_counts() == [s.position for s in rig.sim.bus.servo]
    rig.sim.deg = [7.5 * (j - 6) for j in range(N)]
    rig.sleep(0.02)
    assert rig.glove.present_counts() == [s.position for s in rig.sim.bus.servo] != [2048] * N


# --- Recorder --------------------------------------------------------------------------------------
def test_recorder_puts_joints_camera_and_tracker_on_one_clock(tmp_path):
    rig = Rig(closing_hand)
    recorder = Recorder(rig.glove, SimCamera(lambda: rig.glove.heartbeat().angles), SimTracker(rig.clock), clock=rig.clock,
                        sleep=lambda s: rig.sleep(max(s, 0.001)))  # fmt: skip
    start = rig.clock()
    recorder.record(2.0)
    data = np.load(recorder.save(tmp_path / "episode.npz"))
    assert len(data["t_joint"]) == pytest.approx(2 * JOINT_HZ, abs=3) and len(data["t_camera"]) == pytest.approx(2 * CAMERA_HZ, abs=2)
    assert len(data["t_tracker"]) == len(data["pose"]) and data["frames"].shape[1:] == (48, 64, 3)
    for stream in ("t_joint", "t_camera", "t_tracker"):  # one clock: every stamp inside the same two seconds
        t = data[stream]
        assert np.all(np.diff(t) > 0) and start <= t[0] and t[-1] <= start + 2.01e9
    # the controller's own clock runs with the host's: the two differ by a constant
    offset = data["t_joint"] / 1e6 - data["glove_ms"]
    assert np.ptp(offset) <= P.CONTROL_PERIOD_MS
    # and the recording is the hand that was moving: index MCP closes at 40 deg/s
    k = np.argmin(np.abs(data["t_joint"] - (start + 1e9)))
    index_mcp = list(data["hand_names"]).index("index_mcp")
    assert data["hand_deg"][k, index_mcp] == pytest.approx(40.0, abs=2.0)
    assert data["frames"][-1].sum() != data["frames"][0].sum()  # the picture moved too
    assert rig.torque_on() == 0  # recording never switches a joint on


def test_recorder_sleeps_between_joint_samples_when_there_is_no_camera_or_tracker():  # Neon review 2026-12-02, M22 group
    """The default recording is joints alone: the loop must sleep until the next joint sample, not spin at zero."""
    rig = Rig(closing_hand)
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        if len(sleeps) > 1000:
            raise RuntimeError("the recorder is spinning")
        rig.sleep(s)

    recorder = Recorder(rig.glove, clock=rig.clock, sleep=sleep)
    recorder.record(0.5)
    assert len(recorder.joint) == pytest.approx(0.5 * JOINT_HZ, abs=2)
    assert sum(1 for s in sleeps if s <= 0.0) <= 1 and len(sleeps) <= 0.5 * JOINT_HZ + 2


def test_tracker_quaternion_is_unit_at_every_rotation_including_half_turns():  # Neon review 2026-12-02, M22 group
    from app.recorder import quaternion

    half_z = np.diag([-1.0, -1.0, 1.0])  # 180 deg about z: the trace formula divided by zero here
    assert np.allclose(np.abs(quaternion(half_z)), [0.0, 0.0, 1.0, 0.0])
    rng = np.random.default_rng(2)
    for _ in range(200):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        x, y, z, w = q
        r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])  # fmt: skip
        got = np.array(quaternion(r))
        assert np.linalg.norm(got) == pytest.approx(1.0) and min(np.abs(got - q).max(), np.abs(got + q).max()) < 1e-9


def test_realsense_frame_is_copied_out_of_the_librealsense_buffer(monkeypatch):  # Neon review 2026-12-02, M22 group
    import sys
    import types

    buffer = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    rs = types.SimpleNamespace(stream=types.SimpleNamespace(color=0), format=types.SimpleNamespace(rgb8=0))
    frame = types.SimpleNamespace(get_color_frame=lambda: types.SimpleNamespace(get_data=lambda: buffer))
    rs.pipeline = lambda: types.SimpleNamespace(start=lambda config: None, wait_for_frames=lambda timeout_ms=5000: frame)
    rs.config = lambda: types.SimpleNamespace(enable_stream=lambda *a: None)
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs)
    from app.recorder import RealSenseCamera

    image = RealSenseCamera().read()
    assert np.array_equal(image, buffer) and not np.shares_memory(image, buffer)  # the frame is freed after read()


# --- Teleoperation of hand1 ----------------------------------------------------------------------------
def teleop(blocked: dict[str, float] | None, seconds: float = 2.5):
    rig = Rig(closing_hand)
    hand1 = SimHand1(rig.ms, blocked)
    bridge = Bridge(rig.glove, Hand1(hand1))
    bridge.start()
    history = []
    for _ in range(int(seconds * 100)):
        history.append(bridge.step())
        rig.sleep(0.01)
    return rig, hand1, history


def test_teleop_drives_hand1_joint_for_joint():
    rig, hand1, history = teleop(None)
    _, goals, torque = history[-1]
    assert set(goals) == set(HAND1_NAMES)
    assert goals["index_mcp_flex"] == pytest.approx(80.0, abs=2.0) and goals["index_pip_flex"] == pytest.approx(70.0, abs=2.0)
    assert goals["middle_mcp_flex"] == pytest.approx(60.0, abs=2.0) and goals["thumb_cmc_rot"] == pytest.approx(60.0, abs=2.0)
    assert abs(goals["ring_mcp_flex"]) < 1.0 and goals["pinky_mcp_flex"] == goals["ring_mcp_flex"]
    assert hand1.estimate["index_mcp_flex"] == pytest.approx(80.0, abs=2.0)  # hand1 got there
    assert max(abs(v) for v in torque.values()) < 0.005  # at rest on a free hand1 nothing pushes back


def test_teleop_poses_hand1_before_enabling_it_and_stops_when_hand1_stops():
    rig = Rig(closing_hand)
    hand1 = SimHand1(rig.ms)
    sent = []
    bridge = Bridge(rig.glove, Hand1(type("Log", (), {"request": lambda _, line: sent.append(line[0]) or hand1.request(line)})()))
    bridge.start()
    assert sent == ["Q", "L", "Q", "P", "E"]  # disabled checked at entry & pre-P; limits verified; hand1's E goes to operator pose
    bridge.step()
    hand1.enabled, hand1.reason = False, "timeout"
    with pytest.raises(RuntimeError, match="timeout"):
        bridge.step()
    bridge.stop()
    assert rig.torque_on() == 0 and sent[-1] == "X"
    assert hand1.request("P " + " ".join(["500"] * len(HAND1_NAMES))) == f"OK P clamped={len(HAND1_NAMES)}"  # clamps, as hand1 does


def test_bridge_stop_lets_go_of_the_worn_glove_before_it_waits_on_hand1():  # Neon review 2026-12-02, M22
    """A hung hand1 link costs its whole serial timeout. The glove on the wearer's hand is released first."""
    rig = Rig(closing_hand)
    hand1 = SimHand1(rig.ms)
    glove_on_at_hand1_stop = []

    class Hung:
        def request(self, line):
            if line[0] == "X":
                glove_on_at_hand1_stop.append(rig.torque_on())
                raise LinkError("no reply to 'X'")
            return hand1.request(line)

    bridge = Bridge(rig.glove, Hand1(Hung()))
    bridge.currents = [100.0] * N  # left over from an earlier run of the same bridge
    bridge.start()
    assert bridge.currents == [0.0] * N  # step 1 sends no stale feedback
    bridge.step()
    assert rig.torque_on() == N
    with pytest.raises(LinkError):
        bridge.stop()
    assert glove_on_at_hand1_stop == [0] and rig.torque_on() == 0


def test_a_glove_reading_no_hand_can_make_stops_the_bridge_and_releases():  # Neon review 2026-12-02, M23
    """A servo vector inside the firmware's limits that the linkage cannot turn into a hand pose raises K.Unreachable
    in the bridge's step; teleop's finally then stops the bridge, which lets go of the glove first."""
    from tests.helpers import firmware_box_samples

    def unreachable(s) -> bool:  # by the thumb, whose reading raised a bare math domain error before
        try:
            K.hand_angles(P.HANDS["M"], s)
        except K.Unreachable as e:
            return "thumb" in str(e)
        return False

    bad = next(s for s in firmware_box_samples(500, 3) if unreachable(s))
    rig = Rig(closing_hand)
    hand1 = SimHand1(rig.ms)
    bridge = Bridge(rig.glove, Hand1(type("L", (), {"request": lambda _, line: hand1.request(line)})()))
    bridge.start()
    bridge.step()
    assert rig.torque_on() == N
    real = rig.glove.torque
    rig.glove.torque = lambda currents: dataclasses.replace(real(currents), angles=tuple(bad[n] for n in P.JOINT_NAMES))
    with pytest.raises(K.Unreachable):
        bridge.step()
    bridge.stop()
    assert rig.torque_on() == 0 and not hand1.enabled


def test_hand1_replies_that_are_short_or_malformed_stop_the_bridge():  # Neon review 2026-12-02, cross-repo
    """A Q reply cut short by a timeout, or carrying nan, must not become a load on fewer joints."""
    n = len(HAND1_NAMES)
    good = "Q 1 none 0 " + " ".join(["1.00"] * n) + " | " + " ".join(["1.00"] * n)
    bad = [
        "Q 1 none 0 " + " ".join(["1.00"] * n) + " | " + " ".join(["1.00"] * (n - 3)),  # estimate cut short
        "Q 1 none 0 " + " ".join(["1.00"] * (n - 1)) + " | " + " ".join(["1.00"] * n),  # target short
        "Q 1 none 0 " + " ".join(["1.00"] * n),  # no estimate half
        "Q 1 none 0 " + " ".join(["nan"] * n) + " | " + " ".join(["1.00"] * n),
    ]

    class Canned:
        def __init__(self, reply):
            self.reply = reply

        def request(self, line):
            return self.reply

    assert Hand1(Canned(good)).loads() == dict.fromkeys(HAND1_NAMES, 0.0)
    for reply in bad:
        with pytest.raises(RuntimeError, match="hand1 Q"):
            Hand1(Canned(reply)).loads()
    for line, call in (("E", Hand1.enable), ("X", Hand1.stop), ("Q", Hand1.loads)):  # another command's reply is no answer
        with pytest.raises(RuntimeError, match=f"hand1 {line}"):
            call(Hand1(Canned("OK P clamped=0")))  # Neon re-check 2026-12-02, glove1-code-5 R2


def test_bridge_checks_hand1s_flashed_limits_before_it_enables_anything():  # Neon review 2026-12-02, cross-repo
    """A hand1 flashed from an older joint table would be driven against limits this checkout does not hold."""
    from app.mapping import HAND1

    rig = Rig(closing_hand)
    hand1 = SimHand1(rig.ms)
    assert Hand1(hand1).limits() == HAND1
    hand1.limits = dict(HAND1, index_mcp_flex=("J02", 0.0, 80.0))  # an older table on the hand
    sent = []

    class Log:
        def request(self, line):
            sent.append(line[0])
            return hand1.request(line)

    with pytest.raises(RuntimeError, match="limits"):
        Bridge(rig.glove, Hand1(Log())).start()
    assert sent == ["Q", "L", "Q"] and rig.torque_on() == 0 and not hand1.enabled
    with pytest.raises(RuntimeError, match="hand1 L"):
        Hand1(type("Cut", (), {"request": lambda _, line: "L J01 index_mcp_abd -15.00"})()).limits()
    # Neon re-check 2026-12-02, glove1-code-5 R1: P's angles go in hand1's joint order, so a table with the same rows in
    # another order is refused, and so is a row named twice or a limit that is not a number
    hand1.limits = dict(reversed(list(HAND1.items())))
    with pytest.raises(RuntimeError, match="joint order"):
        Bridge(rig.glove, Hand1(hand1)).start()
    for reply in ("L J01 a -15.00 15.00 0.00; J02 a 0.00 90.00 0.00", "L J01 a -15.00 nan 0.00", "L J01 a -15.00 15.00 inf"):
        with pytest.raises(RuntimeError, match="hand1 L"):
            Hand1(type("Bad", (), {"request": lambda _, line, r=reply: r})()).limits()
    assert rig.torque_on() == 0 and not hand1.enabled


def test_teleop_closes_both_serial_links(monkeypatch, tmp_path):  # Neon review 2026-12-02, cross-repo
    clock = ManualClock(5_000_000_000)
    links: list[SimLink] = []
    closed = []

    def _fake_sleep(s: float) -> None:
        clock.advance_ms(max(s, 0.001) * 1000)
        for lnk in links:
            if lnk.connected:
                lnk.poll()

    class FakeSerial:
        def __init__(self, port, baud=P.USB_BAUD, timeout_s=0.5):
            self.port = port
            self.timeout_s = timeout_s
            if port == "glove":
                self.inner = SimLink(SimGlove(cli.demo_operator), clock)
                links.append(self.inner)
            else:
                self.inner = SimHand1(lambda: clock() // 1_000_000)

        def request(self, line):
            return self.inner.request(line)

        def close(self):
            closed.append(self.port)
            if isinstance(self.inner, SimLink):
                self.inner.close()

    home = tmp_path / "home.json"
    home.write_text(json.dumps([2048] * N))
    monkeypatch.setattr(cli, "SerialLink", FakeSerial)
    monkeypatch.setattr(cli, "GloveClient", functools.partial(cli.GloveClient, clock=clock))
    monkeypatch.setattr(
        cli,
        "time",
        types.SimpleNamespace(monotonic=lambda: clock() / 1e9, monotonic_ns=clock, sleep=_fake_sleep),
    )
    assert cli.main(["teleop", "--port", "glove", "--hand1-port", "hand1", "--home", str(home), "--seconds", "0.1"]) == 0
    assert sorted(closed) == ["glove", "hand1"]


def test_simulated_hand1_answers_as_hand1s_firmware_does():  # Neon review 2026-12-02, cross-repo; Audit 2026-12-07 CROSS-07
    """hand1 firmware/src/controller.cpp: E from off goes straight to the latest pose, and after a stop only
    once a new P has come; P refuses a value that is not a number; Q neither drives nor keeps the hand on, and reports
    the ms since the last command; a board fault stops in 1 period and a rail fault debounces across 3 periods."""
    now = [0]
    hand1 = SimHand1(lambda: now[0])
    n = len(HAND1_NAMES)
    assert hand1.request("P " + " ".join(["50"] * n)).startswith("OK P")
    assert hand1.request("E") == "OK E"
    assert hand1.target == hand1.goal  # unslewed, as hand1 does from off
    assert hand1.estimate["thumb_cmc_rot"] == 0.0  # the estimate has not moved yet: it follows at servo speed
    now[0] += 10
    hand1.request("Q")
    assert hand1.estimate["thumb_cmc_rot"] == pytest.approx(4.583, abs=1e-3)  # 458.3 joint deg/s for one 10 ms period
    assert hand1.request("P " + " ".join(["nan"] + ["10"] * (n - 1))) == "ERR bad angle for J01"
    assert hand1.goal["index_mcp_flex"] == 50.0  # all-or-nothing
    now[0] += 40
    assert hand1.request("Q").split()[3] == "50"  # Q is not a command: 10 + 40 ms since E
    for _ in range(40):  # only Q for 400 ms: hand1 times out
        now[0] += 10
        hand1.request("Q")
    assert hand1.request("Q").split()[1:3] == ["0", "timeout"]
    assert hand1.request("E").startswith("ERR send P first")  # the goals may be the grasp it stopped in
    assert hand1.request("P " + " ".join(["0"] * n)).startswith("OK P") and hand1.request("E") == "OK E"
    # Board fault trips in 1 period (10 ms).
    hand1.fail("board")
    now[0] += 10
    with pytest.raises(RuntimeError, match="board"):
        Hand1(hand1).loads()
    hand1.fail(None)
    assert hand1.request("P " + " ".join(["0"] * n)).startswith("OK P") and hand1.request("E") == "OK E"
    # Rail fault debounces across RAIL_LOW_PERIODS = 3 periods (30 ms) and formats rail voltage in E error.
    hand1.fail("rail")
    now[0] += 20  # 2 periods: still riding out dip
    assert hand1.request("Q").split()[1] == "1"
    now[0] += 10  # 3rd period: trips rail
    with pytest.raises(RuntimeError, match="rail"):
        Hand1(hand1).loads()
    assert "ERR no servo power: rail " in hand1.request("E")
    hand1.fail(None)
    assert hand1.request("P " + " ".join(["0"] * n)).startswith("OK P") and hand1.request("E") == "OK E"


def curled_then_open(t: float) -> dict[str, float]:
    return {"index_mcp": 70, "index_pip": 60, "middle_mcp": 65, "ring_mcp": 60, "thumb_opp": 70} if t < 1.0 else {}


def test_teleop_start_and_restart_push_nothing_while_hand1_catches_up():  # Neon re-check 2026-12-02, glove1-code-6 F1
    """hand1's E from off jumps its target to the operator's pose and its estimate follows at servo speed, up to about
    0.2 s; that lag is travel, not a load. Started curled, and restarted open after stopping curled (the lag then
    points the other way, closing the hand), the glove must push nothing on the wearer while hand1 catches up."""
    rig = Rig(curled_then_open)
    hand1 = SimHand1(rig.ms)
    bridge = Bridge(rig.glove, Hand1(hand1), allow_curled=True)
    for i in range(2):  # at 0 s, curled; then at 1.4 s, open after a stop at 0.4 s with hand1 still curled
        bridge.start()
        if i == 0:
            assert hand1.target["index_mcp_flex"] == pytest.approx(70.0, abs=1.0)
            assert hand1.estimate["index_mcp_flex"] == pytest.approx(0.0, abs=0.1)
        else:
            assert hand1.target["index_mcp_flex"] == pytest.approx(0.0, abs=1.0)
            assert hand1.estimate["index_mcp_flex"] == pytest.approx(70.0, abs=1.0)
        lag = max(abs(hand1.target[n] - hand1.estimate[n]) for n in HAND1_NAMES)
        assert lag > 20.0  # the simulated hand1 lags after E as hand1 does: the case is exercised
        for _ in range(40):
            state, _, torque = bridge.step()
            assert all(v == 0.0 for v in torque.values()) and all(c == 0 for c in state.currents)
            rig.sleep(0.01)
        assert all(abs(hand1.target[n] - hand1.estimate[n]) < 0.01 for n in HAND1_NAMES)  # caught up
        bridge.stop()
        rig.sleep(1.0)
    assert rig.sim.bus.max_goal == 0


def test_teleop_feeds_a_simulated_hand1_obstacle_back_to_the_same_joint_under_the_cap():
    rig, hand1, history = teleop({"index_mcp_flex": 30.0})  # an object stops hand1's index MCP at 30 deg
    state, goals, torque = history[-1]
    assert hand1.estimate["index_mcp_flex"] == 30.0 and goals["index_mcp_flex"] > 50.0  # the operator is still pushing past it
    # the operator's index MCP is pushed back towards extension, and no other joint is
    assert torque["index_mcp"] < -0.2
    assert all(abs(v) < 0.005 for name, v in torque.items() if name != "index_mcp")
    # the bridge scales the index arm's three currents together to fit the cap, so the push keeps its direction
    index = [P.JOINT_NAMES.index(n) for n in ("index_abd", "index_mcp", "index_pip")]
    assert max(abs(state.currents[j]) for j in index) == P.WORN_CURRENT_CAP_MA == rig.sim.bus.max_goal
    assert all(state.currents[j] == 0 for j in range(N) if j not in index)
    servo_nm = np.array([P.servo_torque_nm(ma) for ma in state.currents])
    operator = K.hand_angles(P.HANDS["M"], state.named())
    felt = dict(zip(K.HAND_NAMES, K.jacobian(P.HANDS["M"], operator).T @ servo_nm))
    assert felt["index_mcp"] < -0.02 and abs(felt["index_pip"]) < 0.01 and abs(felt["index_abd"]) < 0.01
    # and the push shows: the simulated finger gives, so the glove reads less flexion than the hand asked for
    free = K.hand_angles(P.HANDS["M"], teleop(None)[2][-1][0].named())["index_mcp"]
    assert operator["index_mcp"] < free - 1.0


def test_worn_workflows_refuse_an_execution_mode_glove():  # Neon review 2026-12-02, C3
    """The D2 jumper left on after a bench run doubles the cap. Teleop is worn: it must refuse, before any torque."""
    rig = Rig(closing_hand, execution_mode=True)
    with pytest.raises(GloveError, match="execution"):
        rig.glove.check()
    rig.glove.check(allow_execution=True)  # a bench run with nothing in the glove asks for it by name
    rec = Recorder(rig.glove, clock=rig.clock, sleep=lambda s: rig.sleep(max(s, 0.001)))
    with pytest.raises(GloveError, match="execution"):
        rec.record(0.05)
    assert len(rec.joint) == 0 and rig.torque_on() == 0
    bridge = Bridge(rig.glove, Hand1(SimHand1(rig.ms)))
    with pytest.raises(GloveError, match="execution"):
        bridge.start()
    assert rig.torque_on() == 0 and not rig.sim.controller.enabled

    class Still:
        def act(self, observation):
            return [0.0] * N

    with pytest.raises(GloveError, match="execution"):
        Runner(rig.glove, Still(), clock=rig.clock, sleep=lambda s: rig.sleep(max(s, 0.001))).run(0.1)
    assert rig.torque_on() == 0
    with pytest.raises(SystemExit):  # the command line will not even ask for it on teleop
        cli.main(["teleop", "--sim", "--execution", "--seconds", "0.1"])


# --- Policy runner -------------------------------------------------------------------------------------
def test_policy_runner_replays_a_recording_and_releases_at_the_end(tmp_path):
    source = Rig(closing_hand)
    recorder = Recorder(source.glove, clock=source.clock, sleep=lambda s: source.sleep(max(s, 0.001)))
    recorder.record(2.5)
    episode = recorder.save(tmp_path / "demo.npz")

    rig = Rig(None, execution_mode=True)  # nothing in the glove: the servos move it
    runner = Runner(rig.glove, ReplayPolicy(episode), clock=rig.clock, sleep=lambda s: rig.sleep(max(s, 0.001)), allow_execution=True)
    states = runner.run(3.0)
    want = K.servo_angles(P.HANDS["M"], closing_hand(2.5))
    assert max(abs(states[-1].named()[n] - want[n]) for n in P.JOINT_NAMES) < 2.0  # it ends where the demonstration did
    assert rig.sim.bus.max_goal <= P.EXEC_CURRENT_CAP_MA
    assert rig.torque_on() == 0 and rig.sim.controller.reason == "stop"


def test_replay_policy_and_runner_refuse_what_they_cannot_run(tmp_path):  # Neon review 2026-12-02, glove1 minor
    """An episode recorded with another joint table, with no joint samples, or the wrong width is refused when it is
    loaded, and a runner slower than the controller's link timeout is refused before it enables anything."""
    good = {"t_joint": np.array([0, 10_000_000], np.int64), "servo_deg": np.zeros((2, N)), "joint_names": np.array(P.JOINT_NAMES)}
    np.savez(tmp_path / "good.npz", **good)
    assert ReplayPolicy(tmp_path / "good.npz").act({"t": 0.005}).shape == (N,)
    np.savez(tmp_path / "names.npz", **(good | {"joint_names": np.array(list(reversed(P.JOINT_NAMES)))}))
    np.savez(tmp_path / "empty.npz", **(good | {"t_joint": np.array([], np.int64), "servo_deg": np.zeros((0, N))}))
    np.savez(tmp_path / "shape.npz", **(good | {"servo_deg": np.zeros((2, N - 1))}))
    for bad in ("names", "empty", "shape"):
        with pytest.raises(ValueError, match="episode"):
            ReplayPolicy(tmp_path / f"{bad}.npz")
    rig = Rig(None, execution_mode=True)
    for hz in (1000 / P.LINK_TIMEOUT_MS, 5.0, 0.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="hz"):
            Runner(rig.glove, ReplayPolicy(tmp_path / "good.npz"), hz=hz, allow_execution=True)
    assert rig.torque_on() == 0


def test_policy_runner_rejects_a_bad_action_and_still_releases():
    class Broken:
        def act(self, observation):
            return [0.0] * 12

    rig = Rig(None, execution_mode=True)
    with pytest.raises(ValueError):
        Runner(rig.glove, Broken(), clock=rig.clock, sleep=lambda s: rig.sleep(max(s, 0.001)), allow_execution=True).run(1.0)
    assert rig.torque_on() == 0


def test_command_line_runs_every_mode_in_simulation(tmp_path, monkeypatch, capsys):
    # CARBON-R30-1: drive all CLI sim modes on a deterministic ManualClock (zero real-clock / OS-preemption flakes).
    clock = ManualClock(5_000_000_000)
    active_links: list[SimLink] = []
    orig_sim_link = cli.SimLink
    sleeps = [0]

    def _make_sim_link(sim=None, _clock=None):
        link = orig_sim_link(sim, clock)
        active_links.append(link)
        return link

    def _fake_sleep(s: float) -> None:
        sleeps[0] += 1
        clock.advance_ms(max(s, 0.001) * 1000)
        for lnk in active_links:
            if lnk.connected:
                lnk.poll()

    monkeypatch.setattr(cli, "SimLink", _make_sim_link)
    monkeypatch.setattr(cli, "GloveClient", functools.partial(cli.GloveClient, clock=clock))
    monkeypatch.setattr(cli, "Recorder", functools.partial(cli.Recorder, clock=clock, sleep=_fake_sleep))
    monkeypatch.setattr(cli, "Runner", functools.partial(cli.Runner, clock=clock, sleep=_fake_sleep))
    monkeypatch.setattr(
        cli,
        "time",
        types.SimpleNamespace(monotonic=lambda: clock() / 1e9, monotonic_ns=clock, sleep=_fake_sleep),
    )

    out = tmp_path / "cli.npz"
    assert cli.main(["info", "--sim"]) == 0
    home = tmp_path / "home.json"
    assert cli.main(["home", "--sim", "--home", str(home)]) == 0 and len(first := json.loads(home.read_text())) == N
    assert cli.main(["home", "--sim", "--home", str(home), "--arm", "thumb"]) == 0
    assert json.loads(home.read_text())[:9] == first[:9]  # the finger arms keep their home
    assert cli.main(["info", "--sim", "--home", str(home)]) == 0
    assert cli.main(["record", str(out), "--sim", "--seconds", "0.5"]) == 0 and out.exists()
    assert cli.main(["teleop", "--sim", "--seconds", "0.3"]) == 0
    assert cli.main(["run", str(out), "--sim", "--execution", "--seconds", "0.5"]) == 0
    assert cli.main(["hold", "index_pip=5000", "--sim", "--seconds", "0.2"]) == 0
    assert sleeps[0] > 0
    text = capsys.readouterr().out
    assert f"index_pip: {P.WORN_CURRENT_CAP_MA} mA measured" in text and "'bus': 'ok'" in text
    assert "joint samples" in text and "last hand1 goals" in text and f"execution cap_ma={P.EXEC_CURRENT_CAP_MA}" in text
    assert math.isfinite(float(np.load(out)["servo_deg"].sum()))
