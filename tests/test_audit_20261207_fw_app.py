"""Regression tests for 2026-12-07 audit findings (GLOVE1-FWA-1..14, CROSS-03, CROSS-07)."""

from __future__ import annotations

import json

import pytest

from app import main as cli
from app.link import GloveClient, GloveError, ManualClock, SimLink
from app.sim import SimGlove
from cad import parameters as P

N = len(P.JOINTS)


def _sync_replies(data: bytes, *, hand1: bool = False) -> list[bytes]:
    """Build [ERR bad byte in line, V <seq>] replies for SerialLink's b'\\x00\\nV <seq>\\n' dirty-TX flush."""
    if not (data.startswith(b"\x00\nV ") and data.endswith(b"\n")):
        return []
    seq = data[len(b"\x00\nV ") : -1]
    v_line = (
        b"V hand1 0.1.0 " + seq + b"\r\n"
        if hand1
        else f"OK {P.FIRMWARE_NAME} {P.FIRMWARE_VERSION} {P.SERVO_MODEL} worn cap_ma={P.WORN_CURRENT_CAP_MA} ".encode("ascii")
        + seq
        + b"\r\n"
    )
    return [b"ERR bad byte in line\r\n", v_line]


def _rig(operator=None, execution_mode: bool = False, size: str = "M"):
    clock = ManualClock(5_000_000_000)
    sim = SimGlove(operator, size, execution_mode)
    link = SimLink(sim, clock)
    glove = GloveClient(link, clock)
    return clock, sim, link, glove


def _patch_cli_clock(monkeypatch, *, start_ns: int = 5_000_000_000, patch_sim_link: bool = True):
    """Patch app.main onto a deterministic ManualClock so CLI loops never depend on real wall time (CARBON-R30-1)."""
    import functools
    import types

    clock = ManualClock(start_ns)
    active_links: list[SimLink] = []
    orig_sim_link = cli.SimLink

    def register(link: SimLink) -> SimLink:
        active_links.append(link)
        return link

    def _make_sim_link(sim=None, _clock=None):
        return register(orig_sim_link(sim, clock))

    def _fake_sleep(s: float) -> None:
        clock.advance_ms(max(s, 0.001) * 1000)
        for lnk in active_links:
            if lnk.connected:
                lnk.poll()

    if patch_sim_link:
        monkeypatch.setattr(cli, "SimLink", _make_sim_link)
    monkeypatch.setattr(cli, "GloveClient", functools.partial(cli.GloveClient, clock=clock))
    monkeypatch.setattr(cli, "Recorder", functools.partial(cli.Recorder, clock=clock, sleep=_fake_sleep))
    monkeypatch.setattr(cli, "Runner", functools.partial(cli.Runner, clock=clock, sleep=_fake_sleep))
    monkeypatch.setattr(
        cli,
        "time",
        types.SimpleNamespace(monotonic=lambda: clock() / 1e9, monotonic_ns=clock, sleep=_fake_sleep),
    )
    return clock, _fake_sleep, register


# --- GLOVE1-FWA-5: Z immediate angle refresh, bus=down refusal, home --arm & info --home ----------------
def test_fwa5_set_home_updates_angles_immediately_without_tick():
    """Z and Z <counts> must refresh angle_ immediately so present_counts() never double-counts."""
    clock, sim, link, glove = _rig(None)
    # Move joint 0 by +100 counts (index_abd, sign=+1) and tick once so controller sees it.
    sim.deg[0] = 100.0 * 360.0 / P.SERVO_COUNTS_PER_REV
    clock.advance_ms(P.CONTROL_PERIOD_MS)
    link.poll()
    assert sim.bus.servo[0].position == 2148
    # Exact home --arm sequence: set_home(start) immediately followed by present_counts() with ZERO ticks elapsed!
    start = [2148] + [2048] * (N - 1)
    glove.set_home(start)
    assert glove.heartbeat().angles[0] == pytest.approx(0.0, abs=0.01)
    assert glove.present_counts()[0] == 2148  # previously 2248 (double-counted +100!)


def test_fwa5_present_counts_and_bare_z_refuse_bus_down():
    """present_counts() (used by home --arm) and bare Z must fail when hub power is off (bus=down)."""
    clock, sim, link, glove = _rig(None)
    sim.bus.power = False
    clock.advance_ms(P.CONTROL_PERIOD_MS)
    link.poll()
    assert glove.query()["bus"] == "down"
    with pytest.raises(GloveError, match="bus"):
        glove.present_counts()
    with pytest.raises(GloveError):
        glove.set_home()  # bare Z


def test_fwa5_info_with_home_file_reflects_home_immediately(tmp_path, capsys, monkeypatch):
    """main.py info --home FILE must display post-home angles immediately without waiting for a 10 ms tick."""
    home = tmp_path / "home.json"
    home.write_text(json.dumps([2148] + [2048] * (N - 1)))
    clock, sim, link, _ = _rig(None)
    sim.deg[0] = 100.0 * 360.0 / P.SERVO_COUNTS_PER_REV
    clock.advance_ms(P.CONTROL_PERIOD_MS)
    link.poll()
    monkeypatch.setattr(cli, "SimLink", lambda *a, **kw: link)
    assert cli.main(["info", "--sim", "--home", str(home)]) == 0
    out = capsys.readouterr().out
    # With zero=2148 and servo[0]=2148, index_abd should read 0 deg, not 9 deg!
    assert "'index_abd': 0" in out


# --- GLOVE1-FWA-6 & GLOVE1-FWA-3 (host): GloveClient validation and SerialLink E timeout ----------------
class _CannedLink:
    def __init__(self, replies: dict[str, str]):
        self.replies = replies

    def request(self, line: str) -> str:
        cmd = line.split()[0]
        return self.replies[cmd]


def test_fwa6_check_rejects_reordered_and_duplicate_limits():
    """GloveClient.check() must verify exact joint order; limits() must reject duplicates and malformed spans."""
    reversed_l = "OK " + " ".join(f"{j.name}={j.lo:.2f}:{j.hi:.2f}" for j in reversed(P.JOINTS))
    good_q = f"OK en=0 reason=boot mode=worn cap_ma={P.WORN_CURRENT_CAP_MA} age_ms=0 bus=ok read_us=0 bus_err=0 homed=0"
    client = GloveClient(_CannedLink({"L": reversed_l, "Q": good_q}))
    with pytest.raises(GloveError, match="limits|order"):
        client.check()

    dup_l = "OK index_abd=-16.00:19.00 index_abd=-16.00:19.00"
    with pytest.raises(GloveError):
        GloveClient(_CannedLink({"L": dup_l})).limits()

    for bad_l in ("OK index_abd=-16.00:nan", "OK index_abd=bad", "OK index_abd=1:2:3", "OK index_abd=10.0:5.0"):
        with pytest.raises(GloveError):
            GloveClient(_CannedLink({"L": bad_l})).limits()


def test_fwa6_torque_and_position_reject_non_finite_and_wrong_length():
    """±inf/nan or wrong-length torque/position vectors must raise GloveError without driving servos."""
    clock, sim, link, glove = _rig(None)
    glove.enable()
    for bad in ([float("inf")] * N, [float("-inf")] * N, [float("nan")] * N, [0.0] * (N - 1)):
        with pytest.raises(GloveError):
            glove.torque(bad)
        with pytest.raises(GloveError):
            glove.position(bad)
    clock.advance_ms(P.CONTROL_PERIOD_MS)
    link.poll()
    assert sim.bus.max_goal == 0


def test_fwa6_state_and_query_reject_nan_and_malformed_replies():
    """Malformed/nan replies in _state(), query(), and check() must raise GloveError, not raw ValueError/KeyError."""
    bad_states = [
        "S 100 1 1 " + " ".join(["nan"] + ["0.00"] * (N - 1)) + " " + " ".join(["0"] * N),
        "S 100 1 1 " + " ".join(["inf"] + ["0.00"] * (N - 1)) + " " + " ".join(["0"] * N),
        "S 100 2 1 " + " ".join(["0.00"] * N) + " " + " ".join(["0"] * N),
        "S 100 1 2 " + " ".join(["0.00"] * N) + " " + " ".join(["0"] * N),
        "S 100 1 " + " ".join(["0.00"] * N) + " " + " ".join(["0"] * N),  # missing fresh token
        "S not_an_int 1 1 " + " ".join(["0.00"] * N) + " " + " ".join(["0"] * N),
    ]
    for reply in bad_states:
        with pytest.raises(GloveError):
            GloveClient(_CannedLink({"H": reply})).heartbeat()

    # Stray V reply to Q (missing '=') must raise GloveError, not raw ValueError.
    with pytest.raises(GloveError):
        GloveClient(_CannedLink({"Q": "OK glove1 0.1.0 XL330-M077-T worn cap_ma=155"})).query()

    good_l = "OK " + " ".join(f"{j.name}={j.lo:.2f}:{j.hi:.2f}" for j in P.JOINTS)
    for bad_q in ("OK en=0 reason=boot", "OK mode=worn cap_ma=oops"):
        with pytest.raises(GloveError):
            GloveClient(_CannedLink({"L": good_l, "Q": bad_q})).check()


def test_fwa3_serial_link_uses_extended_timeout_for_enable_and_restores_default(monkeypatch):
    """GloveClient.enable() must pass an extended timeout (>= 1.5 s) on SerialLink for XL330 EEPROM writes."""
    import serial

    from app.link import ENABLE_TIMEOUT_S, SerialLink

    seen_timeouts: list[tuple[bytes, float]] = []

    class FakePort:
        def __init__(self, port, baud, timeout=None, write_timeout=None):
            self.timeout = timeout
            self.write_timeout = write_timeout
            self._last_write = b""
            self._sync: list[bytes] = []

        def reset_input_buffer(self):
            pass

        def write(self, data):
            self._last_write = bytes(data)
            self._sync.extend(_sync_replies(self._last_write))
            return len(data)

        def readline(self):
            seen_timeouts.append((self._last_write, self.timeout))
            if self._sync:
                return self._sync.pop(0)
            return ("S 10 1 1 " + " ".join(["0.00"] * N) + " " + " ".join(["0"] * N) + "\n").encode()

        def close(self):
            pass

    monkeypatch.setattr(serial, "Serial", FakePort)
    link = SerialLink("/dev/fake", timeout_s=0.5)
    glove = GloveClient(link)
    glove.enable()
    e_timeouts = [t for w, t in seen_timeouts if w == b"E\n"]
    assert e_timeouts == [pytest.approx(ENABLE_TIMEOUT_S)]
    assert ENABLE_TIMEOUT_S == pytest.approx(4.5)
    assert link._port.timeout == pytest.approx(0.5)  # restored after E
    glove.heartbeat()
    h_timeouts = [t for w, t in seen_timeouts if w == b"H\n"]
    assert h_timeouts == [pytest.approx(0.5)]


# --- GLOVE1-FWA-7, GLOVE1-FWA-8, GLOVE1-FWA-14, CROSS-03: teleop startup safety & Jacobian --------------
def test_cross03_bridge_start_refuses_curled_hand_accepts_hand_home_and_allows_override():
    """Bridge.start() refuses a curled hand by default, accepts HAND_HOME (non-zero thumb), and supports allow_curled."""
    from app.teleop import Bridge, Hand1, SimHand1
    from cad import kinematics as K

    curled_pose = {"index_mcp": 65.0, "index_pip": 60.0, "middle_mcp": 60.0}
    clock, sim, link, glove = _rig(lambda _t: curled_pose)
    # Advance sim so servos settle at the curled pose before start().
    for _ in range(30):
        clock.advance_ms(P.CONTROL_PERIOD_MS)
        link.poll()
    hand1 = SimHand1(lambda: clock() // 1_000_000)
    bridge = Bridge(glove, Hand1(hand1))
    with pytest.raises(RuntimeError, match="index_mcp"):
        bridge.start()
    assert sum(1 for s in sim.bus.servo if s.torque) == 0
    assert not hand1.enabled

    # Explicit opt-in allows curled start.
    Bridge(glove, Hand1(hand1), allow_curled=True).start()
    assert sum(1 for s in sim.bus.servo if s.torque) == N and hand1.enabled
    Bridge(glove, Hand1(hand1)).stop()

    # Open hand at HAND_HOME (including thumb_opp=30, thumb_abd=20, thumb_mcp=10, thumb_ip=10) must be accepted!
    clock2, sim2, link2, glove2 = _rig(lambda _t: K.HAND_HOME)
    clock2.advance_ms(P.CONTROL_PERIOD_MS)
    link2.poll()
    hand1_open = SimHand1(lambda: clock2() // 1_000_000)
    b2 = Bridge(glove2, Hand1(hand1_open))
    b2.start()
    assert sum(1 for s in sim2.bus.servo if s.torque) == N and hand1_open.enabled
    b2.stop()


def test_fwa7_bridge_start_rolls_back_both_devices_on_failure():
    """Either hand1 or glove failure during Bridge.start() must roll back and leave both devices stopped."""
    from app.teleop import Bridge, Hand1, SimHand1

    # Case 1: hand1 rail fault -> glove is immediately stopped by rollback.
    clock, sim, link, glove = _rig(lambda _t: {})
    hand1 = SimHand1(lambda: clock() // 1_000_000)
    hand1.fail("rail")
    with pytest.raises(RuntimeError, match="servo power|rail"):
        Bridge(glove, Hand1(hand1)).start()
    assert sum(1 for s in sim.bus.servo if s.torque) == 0
    assert not sim.controller.enabled and not hand1.enabled

    # Case 2: glove fails E (servo 2 missing) -> both devices stay stopped.
    hand1.fail(None)
    sim.bus.dead = 2  # servo 2 missing -> glove E fails with ERR fault
    with pytest.raises(GloveError):
        Bridge(glove, Hand1(hand1)).start()
    assert sum(1 for s in sim.bus.servo if s.torque) == 0
    assert not hand1.enabled


def test_fwa7_cross03_main_teleop_preserves_startup_error_and_uses_hand1_50ms_timeout(monkeypatch, tmp_path):
    """main.py teleop opens hand1 with 50 ms timeout (matching tkhand) and never masks primary startup/loop errors."""
    from app.link import LinkError

    opened: dict[str, dict] = {}
    closed: list[str] = []

    class FakeSerial:
        def __init__(self, port, baud=P.USB_BAUD, timeout_s=0.5):
            opened[port] = {"baud": baud, "timeout_s": timeout_s}
            self.port = port
            self.inner = SimLink(SimGlove(cli.demo_operator), ManualClock(5_000_000_000)) if port == "glove" else None

        def request(self, line):
            if self.port == "hand1":
                raise LinkError(f"no reply to {line[:1]!r}")
            return self.inner.request(line)

        def close(self):
            closed.append(self.port)

    home = tmp_path / "home.json"
    home.write_text(json.dumps([2048] * N))
    monkeypatch.setattr(cli, "SerialLink", FakeSerial)
    with pytest.raises(LinkError, match="no reply to 'Q'"):
        cli.main(["teleop", "--port", "glove", "--hand1-port", "hand1", "--home", str(home), "--seconds", "0.1"])
    assert opened["hand1"]["timeout_s"] == pytest.approx(0.05)
    assert sorted(closed) == ["glove", "hand1"]


def test_fwa8_servo_currents_short_circuits_zero_torque_and_handles_boundary(monkeypatch):
    """servo_currents() must skip K.jacobian() when torque is all zeros and handle boundary Unreachable cleanly."""
    from app import mapping as M
    from cad import kinematics as K

    def boom(*_a, **_kw):
        raise AssertionError("K.jacobian should not be called for zero torque")

    monkeypatch.setattr(K, "jacobian", boom)
    zero = dict.fromkeys(K.HAND_NAMES, 0.0)
    assert M.servo_currents(P.HANDS["M"], K.HAND_HOME, zero) == [0.0] * N

    # Non-zero torque when central-difference K.jacobian raises Unreachable on one side: must fall back cleanly.
    monkeypatch.setattr(K, "jacobian", lambda *_a, **_kw: (_ for _ in ()).throw(K.Unreachable("boundary")))
    res = M.servo_currents(P.HANDS["M"], K.HAND_HOME, {**zero, "index_mcp": -0.02})
    assert len(res) == N and all(isinstance(v, float) for v in res)
    assert any(abs(v) > 0.0 for v in res[:3])  # one-sided difference succeeded on index arm


def test_opus_r5_1_mapping_singularity_guard_zeroes_singular_arm_only():
    """At a reachable near-singular index pose (cond > _MAX_ARM_COND), servo_currents() must zero the
    singular arm instead of amplifying torque into millions of mA, while keeping healthy arms finite and non-zero."""
    import math

    import numpy as np

    from app import mapping as M
    from cad import kinematics as K

    hand = P.HANDS["M"]
    servo_pose = dict.fromkeys(P.JOINT_NAMES, 0.0)
    servo_pose["index_abd"], servo_pose["index_mcp"], servo_pose["index_pip"] = -5.41, 17.67, -3.47
    q = K.hand_angles(hand, servo_pose)
    j_mat = K.jacobian(hand, q)
    assert np.linalg.cond(j_mat[:3, :3]) > M._MAX_ARM_COND
    assert np.linalg.cond(j_mat[9:13, 9:13]) < M._MAX_ARM_COND

    tau = {**dict.fromkeys(K.HAND_NAMES, 0.0), "index_mcp": 0.02, "thumb_mcp": 0.02}
    res = M.servo_currents(hand, q, tau)
    assert len(res) == N and all(math.isfinite(v) for v in res)
    assert res[:3] == [0.0, 0.0, 0.0]  # near-singular index arm zeroed by cond guard (OPUS-R5-1, PM14)
    assert any(abs(v) > 1.0 for v in res[9:13])  # healthy thumb arm still receives non-zero feedback


# --- GLOVE1-FWA-9 & GLOVE1-FWA-13: Recorder, sensors, PolicyRunner, CLI edge cases ----------------------
def test_fwa9_recorder_refuses_bus_down():
    """Recorder.record() must refuse to log all-zero episodes when servo bus is down."""
    from app.recorder import Recorder

    clock, sim, link, glove = _rig(None)
    sim.bus.power = False
    clock.advance_ms(P.CONTROL_PERIOD_MS)
    link.poll()
    rec = Recorder(glove, clock=clock, sleep=lambda s: (clock.advance_ms(s * 1000), link.poll()))
    with pytest.raises(GloveError, match="bus"):
        rec.record(0.2)
    assert len(rec.joint) == 0


def test_fwa9_vive_tracker_honors_pose_valid_and_closes(monkeypatch):
    """ViveTracker raises RuntimeError if missing, returns None when occluded, and shuts down OpenVR on close()."""
    import sys
    import types

    from app.recorder import Recorder, ViveTracker

    shutdowns = []
    pose_state = {"connected": True, "valid": False, "mat": [[0.0] * 4 for _ in range(3)]}

    class FakeVR:
        def __init__(self, has_tracker: bool):
            self.has_tracker = has_tracker

        def getTrackedDeviceClass(self, idx):
            return 3 if (self.has_tracker and idx == 2) else 0

        def getDeviceToAbsoluteTrackingPose(self, *_a):
            p = types.SimpleNamespace(
                bDeviceIsConnected=pose_state["connected"],
                bPoseIsValid=pose_state["valid"],
                mDeviceToAbsoluteTracking=types.SimpleNamespace(m=pose_state["mat"]),
            )
            return [p] * 4

    has_tracker = [False]
    ov = types.SimpleNamespace(
        VRApplication_Other=0,
        TrackingUniverseStanding=1,
        k_unMaxTrackedDeviceCount=4,
        TrackedDeviceClass_GenericTracker=3,
        init=lambda _mode: FakeVR(has_tracker[0]),
        shutdown=lambda: shutdowns.append(True),
    )
    monkeypatch.setitem(sys.modules, "openvr", ov)

    # No tracker present -> RuntimeError (not StopIteration) and OpenVR shut down cleanly.
    with pytest.raises(RuntimeError, match="tracker"):
        ViveTracker()
    assert len(shutdowns) == 1

    has_tracker[0] = True
    tracker = ViveTracker()
    assert tracker.read() is None  # occluded (bPoseIsValid=False): must NOT return (0,0,0,0,0,0,1)
    # Recorder skips occluded None poses instead of logging zeros.
    clock, sim, link, glove = _rig(lambda _t: {})
    rec = Recorder(glove, tracker=tracker, clock=clock, sleep=lambda s: (clock.advance_ms(max(s, 0.001) * 1000), link.poll()))
    rec.record(0.05)
    assert len(rec.poses) == 0

    pose_state["valid"] = True
    pose_state["mat"] = [[1.0, 0.0, 0.0, 0.1], [0.0, 1.0, 0.0, 0.2], [0.0, 0.0, 1.0, 0.3]]
    got = tracker.read()
    assert got is not None and got[:3] == pytest.approx((0.1, 0.2, 0.3))
    tracker.close()
    tracker.close()  # idempotent
    assert len(shutdowns) == 2


def test_fwa9_realsense_handles_missing_frame_and_closes(monkeypatch):
    """RealSenseCamera handles missing color frames without AttributeError and stops pipeline on close()."""
    import sys
    import types

    from app.recorder import RealSenseCamera

    stopped = []
    color_frame = [None]
    rs = types.SimpleNamespace(
        stream=types.SimpleNamespace(color=0),
        format=types.SimpleNamespace(rgb8=0),
        config=lambda: types.SimpleNamespace(enable_stream=lambda *a: None),
        pipeline=lambda: types.SimpleNamespace(
            start=lambda cfg: None,
            stop=lambda: stopped.append(True),
            wait_for_frames=lambda timeout_ms=5000: types.SimpleNamespace(get_color_frame=lambda: color_frame[0]),
        ),
    )
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs)
    cam = RealSenseCamera()
    assert cam.read() is None
    cam.close()
    cam.close()  # idempotent
    assert len(stopped) == 1


def test_fwa9_blocking_camera_decoupled_onto_background_thread():
    """A blocking camera read() runs on a background thread and must NOT stall joint sampling in Recorder."""
    import threading
    import time
    import numpy as np

    from app.recorder import Recorder

    main_tid = threading.get_ident()
    cam_tids: list[int] = []
    cam_in_read = threading.Event()
    cam_release = threading.Event()
    cam_two_frames = threading.Event()
    joints_while_cam_blocked = 0
    valid_frames_returned = 0

    class BlockingCamera:
        def read(self):
            nonlocal valid_frames_returned
            cam_tids.append(threading.get_ident())
            if not cam_release.is_set():
                cam_in_read.set()
                cam_release.wait(timeout=2.0)
                return None  # empty frame must NOT terminate the background reader loop
            valid_frames_returned += 1
            if valid_frames_returned >= 2:
                cam_two_frames.set()
            return np.full((4, 4, 3), valid_frames_returned, np.uint8)

    sim = SimGlove(lambda _t: {})
    glove = GloveClient(SimLink(sim))

    def adaptive_sleep(dt: float):
        if cam_release.is_set():
            time.sleep(dt)

    rec = Recorder(glove, camera=BlockingCamera(), sleep=adaptive_sleep)
    orig_sample = rec.sample_joints
    calls = 0

    def tracked_sample():
        nonlocal calls, joints_while_cam_blocked
        calls += 1
        orig_sample()
        if calls == 1:
            assert cam_in_read.wait(timeout=2.0), "blocking camera thread never entered read() concurrently"
        if cam_in_read.is_set() and not cam_release.is_set():
            joints_while_cam_blocked += 1
            if joints_while_cam_blocked >= 3:
                cam_release.set()

    rec.sample_joints = tracked_sample
    try:
        rec.record(0.75)
    finally:
        cam_release.set()
    assert cam_tids and all(tid != main_tid for tid in cam_tids), "blocking camera must run off the joint loop thread"
    assert joints_while_cam_blocked >= 3, (
        f"joint sampling stalled while camera.read() was blocked (only {joints_while_cam_blocked} concurrent samples)"
    )
    assert cam_two_frames.is_set(), "camera reader loop did not continue reading past an empty frame for >=2 valid frames"
    assert len(rec.frames) >= 2, f"expected >=2 recorded frames from background loop, got {len(rec.frames)}"
    assert int(rec.frames[0][1][0, 0, 0]) == 1 and int(rec.frames[1][1][0, 0, 0]) == 2


def test_fwa13_runner_observe_handles_unreachable_and_replay_validates_inputs(tmp_path):
    """Runner.observe() tolerates bench Unreachable servo poses; ReplayPolicy rejects non-monotonic or NaN episodes."""
    import numpy as np

    from app.policy import ReplayPolicy, Runner
    from cad import kinematics as K
    from tests.helpers import firmware_box_samples

    bad_servo = None
    for s in firmware_box_samples(500, 3):
        try:
            K.hand_angles(P.HANDS["M"], s)
        except K.Unreachable:
            bad_servo = s
            break
    assert bad_servo is not None

    clock, sim, link, glove = _rig(None, execution_mode=True)
    runner = Runner(glove, type("P", (), {"act": lambda _, obs: [0.0] * N})(), clock=clock, allow_execution=True)
    state = glove.heartbeat()
    import dataclasses

    bad_state = dataclasses.replace(state, angles=tuple(bad_servo[n] for n in P.JOINT_NAMES))
    obs = runner.observe(bad_state, 0.1)
    assert obs["hand_deg"] is None and obs["servo_deg"].shape == (N,)

    # ReplayPolicy validation: non-monotonic t_joint, 2D t_joint, non-finite servo_deg
    base = {"t_joint": np.array([0, 10_000_000], np.int64), "servo_deg": np.zeros((2, N)), "joint_names": np.array(P.JOINT_NAMES)}
    np.savez(tmp_path / "nonmono.npz", **(base | {"t_joint": np.array([20_000_000, 10_000_000], np.int64)}))
    np.savez(tmp_path / "nan.npz", **(base | {"servo_deg": np.full((2, N), np.nan)}))
    np.savez(tmp_path / "ndim.npz", **(base | {"t_joint": np.array([[0], [10_000_000]], np.int64)}))
    for name in ("nonmono", "nan", "ndim"):
        with pytest.raises(ValueError, match="episode"):
            ReplayPolicy(tmp_path / f"{name}.npz")


def test_fwa13_cli_validates_seconds_hold_and_closes_link_on_check_error(monkeypatch, tmp_path):
    """CLI rejects --seconds <= 0 and bad hold mA cleanly via ap.error, and closes link even when check() fails."""
    for argv in (
        ["teleop", "--sim", "--seconds", "0"],
        ["hold", "index_pip=100", "--sim", "--seconds", "0"],
        ["record", "out.npz", "--sim", "--seconds", "-1"],
        ["run", "ep.npz", "--sim", "--seconds", "nan"],
        ["hold", "index_pip=abc", "--sim", "--seconds", "0.1"],
        ["hold", "index_pip=inf", "--sim", "--seconds", "0.1"],
        ["hold", "index_pip", "--sim", "--seconds", "0.1"],
    ):
        with pytest.raises(SystemExit):
            cli.main(argv)

    closed = []

    class FakePortLink:
        def __init__(self, port, baud=P.USB_BAUD, timeout_s=0.5):
            self.inner = SimLink(SimGlove(None, execution_mode=True), ManualClock(5_000_000_000))

        def request(self, line):
            return self.inner.request(line)

        def close(self):
            closed.append(True)

    home = tmp_path / "home.json"
    home.write_text(json.dumps([2048] * N))
    monkeypatch.setattr(cli, "SerialLink", FakePortLink)
    with pytest.raises(GloveError, match="execution"):
        cli.main(["teleop", "--port", "/dev/fake", "--hand1-port", "/dev/h1", "--home", str(home), "--seconds", "0.1"])
    assert closed == [True]


# --- CROSS-07: SimHand1 firmware parity & live cross-repo glove1 <-> tkhand wire contract ---------------
def test_cross07_simhand1_matches_hand1_firmware_rail_format_and_debounce():
    """SimHand1 matches tkhand firmware: 3-tick rail debounce (RAIL_LOW_PERIODS=3) and voltage rail error format."""
    from app.mapping import HAND1_NAMES
    from app.teleop import HAND1_PERIOD_MS, SimHand1

    now = [0]
    hand1 = SimHand1(lambda: now[0])
    assert hand1.request("P " + " ".join(["0"] * len(HAND1_NAMES))).startswith("OK P")
    assert hand1.request("E") == "OK E"
    # Rail drop must debounce across 2 ticks (20 ms) and trip on the 3rd tick (30 ms), matching RAIL_LOW_PERIODS = 3.
    hand1.fail("rail")
    now[0] += HAND1_PERIOD_MS
    assert hand1.request("Q").split()[1] == "1"  # tick 1: still enabled
    now[0] += HAND1_PERIOD_MS
    assert hand1.request("Q").split()[1] == "1"  # tick 2: still enabled
    now[0] += HAND1_PERIOD_MS
    assert hand1.request("Q").split()[1:3] == ["0", "rail"]  # tick 3: tripped
    # E under rail fault must include the voltage format matching tkhand/firmware/src/controller.cpp.
    e_reply = hand1.request("E")
    assert e_reply.startswith("ERR no servo power: rail ") and "needs 4.50 V" in e_reply


def _load_tkhand_simulated_hand():
    """Dynamically load sibling tkhand/hand1's SimulatedHand without polluting glove1's sys.modules['cad']."""
    import importlib.util
    import os
    import sys
    import types
    from pathlib import Path

    from tests.test_mapping import find_hand1_repo

    repo = find_hand1_repo(os.environ, Path(__file__).resolve().parents[2])
    params_path = repo / "cad" / "parameters.py"
    sim_path = repo / "app" / "sim.py"
    if not (params_path.exists() and sim_path.exists()):
        pytest.skip(f"no hand1/tkhand checkout with app/sim.py at {repo}")

    saved = {k: sys.modules.get(k) for k in ("cad", "cad.parameters")}
    try:
        spec_p = importlib.util.spec_from_file_location("_tkhand_parameters", params_path)
        tk_params = importlib.util.module_from_spec(spec_p)
        sys.modules["_tkhand_parameters"] = tk_params
        spec_p.loader.exec_module(tk_params)

        fake_cad = types.ModuleType("cad")
        fake_cad.parameters = tk_params
        sys.modules["cad"] = fake_cad
        sys.modules["cad.parameters"] = tk_params

        spec_s = importlib.util.spec_from_file_location("_tkhand_sim", sim_path)
        tk_sim = importlib.util.module_from_spec(spec_s)
        sys.modules["_tkhand_sim"] = tk_sim
        spec_s.loader.exec_module(tk_sim)
        return tk_sim.SimulatedHand, tk_params
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_cross07_live_bridge_against_tkhand_simulated_hand():
    """End-to-end wire contract test: glove1 Bridge talking directly to tkhand's real SimulatedHand."""
    from app.mapping import HAND1_NAMES
    from app.teleop import Bridge, Hand1

    SimulatedHand, tk_params = _load_tkhand_simulated_hand()

    open_pose: dict[str, float] = {}
    phase = {"closing": False, "t0": 0.0}

    def operator(t: float) -> dict[str, float]:
        if not phase["closing"]:
            return open_pose
        k = min((t - phase["t0"]) / 1.0, 1.0)
        return {
            "index_mcp": 80.0 * k,
            "index_pip": 70.0 * k,
            "middle_mcp": 60.0 * k,
            "ring_mcp": 50.0 * k,
            "thumb_opp": 30.0 + 30.0 * k,
        }

    clock, sim_glove, link, glove = _rig(operator)

    class TkHandLink:
        """Minimal tick-driven wire adapter around tkhand.app.sim.SimulatedHand."""

        def __init__(self) -> None:
            self.hand = SimulatedHand()
            self._last_ms = clock() // 1_000_000
            self.hand.begin(self._last_ms)
            self.sent: list[str] = []

        def _poll(self) -> None:
            now = clock() // 1_000_000
            while self._last_ms + tk_params.CONTROL_PERIOD_MS <= now:
                self._last_ms += tk_params.CONTROL_PERIOD_MS
                self.hand.tick(self._last_ms)

        def request(self, line: str) -> str:
            self._poll()
            self.sent.append(line.split()[0])
            return self.hand.handle(line, clock() // 1_000_000)[1]

    tk_link = TkHandLink()
    bridge = Bridge(glove, Hand1(tk_link))

    # 1 & 2. Startup: entry Q disabled check + L handshake + pre-P Q disabled check + P + E on open HAND_HOME pose.
    bridge.start()
    assert tk_link.sent == ["Q", "L", "Q", "P", "E"]
    assert tk_link.hand.enabled and sum(1 for s in sim_glove.bus.servo if s.torque) == N

    # 3. Closed-loop motion for 1.5 s: verify driven joints track with exact signs and zero spurious feedback.
    phase["closing"] = True
    phase["t0"] = 0.0
    for _ in range(150):
        state, goals, torque = bridge.step()
        clock.advance_ms(P.CONTROL_PERIOD_MS)
        link.poll()
    assert goals["index_mcp_flex"] == pytest.approx(80.0, abs=2.5)
    assert goals["index_pip_flex"] == pytest.approx(70.0, abs=2.5)
    assert goals["middle_mcp_flex"] == pytest.approx(60.0, abs=2.5)
    assert goals["pinky_mcp_flex"] == pytest.approx(goals["ring_mcp_flex"], abs=1e-6)
    assert goals["thumb_cmc_rot"] == pytest.approx(60.0, abs=2.5)
    # Estimates match targets on all 15 driven joints -> real hand1 gives zero force feedback!
    idx_mcp = HAND1_NAMES.index("index_mcp_flex")
    assert tk_link.hand.estimate[idx_mcp] == pytest.approx(80.0, abs=3.0)
    assert all(abs(v) < 0.005 for v in torque.values())

    # 4. Rail drop debounce (RAIL_LOW_PERIODS = 3 = 30 ms): rides out 20 ms, trips on 3rd tick!
    tk_link._poll()  # sync tkhand clock to current time before injecting the rail drop
    tk_link.hand.rail_v = 3.0
    clock.advance_ms(20)
    link.poll()
    bridge.step()  # 2 ticks of low rail: still enabled!
    clock.advance_ms(10)
    link.poll()
    with pytest.raises(RuntimeError, match="rail"):
        bridge.step()  # 3rd tick: hand1 tripped on rail!
    bridge.stop()
    assert sum(1 for s in sim_glove.bus.servo if s.torque) == 0 and not tk_link.hand.enabled

    # 5. E11 post-stop contract: bare E is refused until a fresh P; recovery after rail & open hand succeeds!
    tk_link.hand.rail_v = tk_params.SERVO_BUS_V
    assert tk_link.request("E").startswith("ERR send P first")
    phase["closing"] = False
    for _ in range(40):  # operator returns to open HAND_HOME
        clock.advance_ms(P.CONTROL_PERIOD_MS)
        link.poll()
    bridge.start()
    assert tk_link.hand.enabled and sum(1 for s in sim_glove.bus.servo if s.torque) == N
    bridge.stop()


# --- Council R2 fixes: NEON-1 & CARBON-1 (Bridge.start enable order & mid-enable rollback) -------------
def test_neon1_bridge_start_survives_slow_glove_enable_without_hand1_timeout():
    """A 400 ms XL330 EEPROM glove.enable() (> HAND1_TIMEOUT_MS=300 ms) must NOT time out hand1 during Bridge.start()."""
    from app.teleop import Bridge, Hand1, SimHand1

    clock, sim, link, glove = _rig(lambda _t: {})
    hand1 = SimHand1(lambda: clock() // 1_000_000)
    sent_hand1: list[str] = []

    class SlowEnableLink:
        def request(self, line: str, timeout_s=None) -> str:
            if line == "E":
                clock.advance_ms(400)  # realistic XL330 EEPROM commit delay > HAND1_TIMEOUT_MS (300 ms)
            return link.request(line, timeout_s=timeout_s)

    class SpyHand1Link:
        def request(self, line: str) -> str:
            sent_hand1.append(line.split()[0])
            return hand1.request(line)

    slow_glove = GloveClient(SlowEnableLink(), clock)
    bridge = Bridge(slow_glove, Hand1(SpyHand1Link()))
    bridge.start()
    assert sent_hand1 == ["Q", "L", "Q", "P", "E"]
    assert hand1.enabled and sim.controller.enabled and sum(1 for s in sim.bus.servo if s.torque) == N
    # Immediate step must succeed (hand1 did NOT time out during glove.enable()).
    clock.advance_ms(P.CONTROL_PERIOD_MS)
    link.poll()
    bridge.step()
    bridge.stop()
    assert not hand1.enabled and sum(1 for s in sim.bus.servo if s.torque) == 0


@pytest.mark.parametrize("exc_cls", [KeyboardInterrupt, GloveError])
def test_carbon1_bridge_start_rolls_back_both_devices_on_interrupt_during_glove_enable(exc_cls):
    """If glove.enable() raises after E energized the worn glove, Bridge.start() unconditionally sends X to both devices."""
    from app.teleop import Bridge, Hand1, SimHand1

    clock, sim, link, _ = _rig(lambda _t: {})
    hand1 = SimHand1(lambda: clock() // 1_000_000)
    stops: list[str] = []

    class InterruptOnGloveE:
        def request(self, line: str, timeout_s=None) -> str:
            reply = link.request(line, timeout_s=timeout_s)
            if line == "X":
                stops.append("glove")
            if line == "E":
                raise exc_cls("interrupted after E reached glove")
            return reply

    class SpyHand1Link:
        def request(self, line: str) -> str:
            if line == "X":
                stops.append("hand1")
            return hand1.request(line)

    bridge = Bridge(GloveClient(InterruptOnGloveE(), clock), Hand1(SpyHand1Link()))
    with pytest.raises(exc_cls):
        bridge.start()
    # Zero elapsed ticks: both devices immediately stopped via X, glove released first.
    assert sum(1 for s in sim.bus.servo if s.torque) == 0
    assert not sim.controller.enabled and not hand1.enabled
    assert stops == ["glove", "hand1"]


@pytest.mark.parametrize("exc_cls", [KeyboardInterrupt, RuntimeError])
def test_carbon1_bridge_start_rolls_back_both_devices_on_interrupt_during_hand1_enable(exc_cls):
    """If hand1.enable() raises after E energized hand1, Bridge.start() stops glove first and then hand1 immediately."""
    from app.teleop import Bridge, Hand1, SimHand1

    clock, sim, link, _ = _rig(lambda _t: {})
    hand1 = SimHand1(lambda: clock() // 1_000_000)
    stops: list[str] = []

    class SpyGloveLink:
        def request(self, line: str, timeout_s=None) -> str:
            if line == "X":
                stops.append("glove")
            return link.request(line, timeout_s=timeout_s)

    class InterruptOnHand1E:
        def request(self, line: str) -> str:
            reply = hand1.request(line)
            if line == "X":
                stops.append("hand1")
            if line == "E":
                raise exc_cls("interrupted after E reached hand1")
            return reply

    bridge = Bridge(GloveClient(SpyGloveLink(), clock), Hand1(InterruptOnHand1E()))
    with pytest.raises(exc_cls):
        bridge.start()
    assert sum(1 for s in sim.bus.servo if s.torque) == 0
    assert not sim.controller.enabled and not hand1.enabled
    assert stops == ["glove", "hand1"]


@pytest.mark.parametrize("exc_cls", [KeyboardInterrupt, GloveError])
def test_carbon1_runner_run_stops_glove_on_interrupt_during_enable_and_preserves_error(exc_cls):
    """Runner.run() wraps enable() so any error/KeyboardInterrupt sends X immediately without masking primary errors."""
    from app.link import LinkError
    from app.policy import Runner

    clock, sim, link, _ = _rig(None, execution_mode=True)

    class InterruptOnE:
        def __init__(self, fail_stop: bool = False) -> None:
            self.fail_stop = fail_stop

        def request(self, line: str, timeout_s=None) -> str:
            if line == "X" and self.fail_stop:
                raise LinkError("port gone on stop")
            reply = link.request(line, timeout_s=timeout_s)
            if line == "E":
                raise exc_cls("interrupted after E reached glove")
            return reply

    policy = type("P", (), {"act": lambda _, obs: [0.0] * N})()
    runner = Runner(GloveClient(InterruptOnE(), clock), policy, clock=clock, allow_execution=True)
    with pytest.raises(exc_cls):
        runner.run(0.2)
    assert sum(1 for s in sim.bus.servo if s.torque) == 0 and not sim.controller.enabled

    # Secondary LinkError from stop() must not mask the primary exception from enable().
    runner2 = Runner(GloveClient(InterruptOnE(fail_stop=True), clock), policy, clock=clock, allow_execution=True)
    with pytest.raises(exc_cls):
        runner2.run(0.2)


# --- Council R2 fixes: NEON-2, CARBON-2, NEON-4 (Recorder camera race, close, pose shape, bus tail) ---
def test_neon2_carbon2_realsense_uses_bounded_timeout_and_guards_closed_pipe(monkeypatch):
    """RealSenseCamera warms up in __init__ (5 s, stopping pipe on failure), uses 200 ms in read(), and guards close()."""
    import sys
    import threading
    import time
    import types
    import numpy as np

    from app.recorder import CAMERA_START_TIMEOUT_MS, CAMERA_TIMEOUT_MS, RealSenseCamera, Recorder

    seen_timeouts: list[int] = []
    stops: list[int] = []
    buf = np.zeros((2, 2, 3), np.uint8)
    first_frame_ms = 350
    got_async_frame = threading.Event()

    def fake_wait(timeout_ms: int = 5000):
        idx = len(seen_timeouts)
        seen_timeouts.append(timeout_ms)
        needed = first_frame_ms if idx == 0 else 33
        if timeout_ms < needed:
            raise RuntimeError(f"Frame didn't arrive within {timeout_ms}")
        if idx >= 2:
            got_async_frame.set()
        return types.SimpleNamespace(get_color_frame=lambda: types.SimpleNamespace(get_data=lambda: buf))

    rs = types.SimpleNamespace(
        stream=types.SimpleNamespace(color=0),
        format=types.SimpleNamespace(rgb8=0),
        config=lambda: types.SimpleNamespace(enable_stream=lambda *a: None),
        pipeline=lambda: types.SimpleNamespace(
            start=lambda cfg: None, stop=lambda: stops.append(1), wait_for_frames=fake_wait
        ),
    )
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs)
    cam = RealSenseCamera()
    frame = cam.read()
    assert frame is not None and seen_timeouts == [CAMERA_START_TIMEOUT_MS, CAMERA_TIMEOUT_MS]

    # Cold-start camera (350 ms first frame, 33 ms steady-state) records cleanly after __init__ warmup.
    sim = SimGlove(lambda _t: {})
    waited_async = [False]

    def _sleep_wait_cam(dt: float) -> None:
        if not waited_async[0]:
            waited_async[0] = True
            assert got_async_frame.wait(timeout=2.0), "async RealSense reader thread never entered read()"
        time.sleep(min(dt, 0.01))

    rec = Recorder(GloveClient(SimLink(sim)), camera=cam, sleep=_sleep_wait_cam)
    rec.record(0.35)
    assert got_async_frame.is_set()
    assert len(rec.frames) >= 1
    cam.close()
    assert cam.read() is None and len(stops) == 1

    # If startup warmup fails in __init__ (including KeyboardInterrupt or failing stop()), pipe.stop() must be called
    # and the primary error must propagate unmasked (OPUS-R3-2: c4 & c5).
    for exc_cls, stop_raises in [(RuntimeError, False), (KeyboardInterrupt, False), (RuntimeError, True)]:
        fail_stops: list[int] = []

        def fail_wait(timeout_ms: int = 5000, _exc_cls=exc_cls):
            raise _exc_cls(f"Frame didn't arrive within {timeout_ms}")

        def fail_stop(_stop_raises=stop_raises, _stops=fail_stops):
            _stops.append(1)
            if _stop_raises:
                raise OSError("usb disconnected during stop")

        rs_fail = types.SimpleNamespace(
            stream=types.SimpleNamespace(color=0),
            format=types.SimpleNamespace(rgb8=0),
            config=lambda: types.SimpleNamespace(enable_stream=lambda *a: None),
            pipeline=lambda: types.SimpleNamespace(
                start=lambda cfg: None, stop=fail_stop, wait_for_frames=fail_wait
            ),
        )
        monkeypatch.setitem(sys.modules, "pyrealsense2", rs_fail)
        with pytest.raises(exc_cls, match="Frame didn't arrive within 5000"):
            RealSenseCamera()
        assert fail_stops == [1]


def test_neon2_carbon2_recorder_raises_on_hung_camera_and_avoids_concurrent_close(monkeypatch, tmp_path):
    """A stalled camera exceeding join timeout raises cleanly, never races camera.close(), and still closes tracker."""
    import functools
    import threading
    import time
    import numpy as np

    from app import recorder as rec_mod

    monkeypatch.setattr(rec_mod, "CAMERA_JOIN_TIMEOUT_S", 0.15, raising=False)
    orig_cli_recorder = cli.Recorder
    release_cam = threading.Event()
    entered_read = threading.Event()
    events: list[str] = []

    class HungCamera:
        blocking = True

        def read(self):
            entered_read.set()
            release_cam.wait(timeout=5.0)
            events.append("read_exit")
            return np.zeros((2, 2, 3), np.uint8)

        def close(self):
            events.append("camera_close")

    class SpyTracker:
        def read(self):
            return None

        def close(self):
            events.append("tracker_close")

    try:
        # 1. Direct Recorder raises RuntimeError instead of silently returning partial frames.
        sim = SimGlove(lambda _t: {})
        glove = GloveClient(SimLink(sim))
        waited1 = [False]

        def _sleep1(dt: float) -> None:
            if not waited1[0]:
                waited1[0] = True
                assert entered_read.wait(timeout=2.0), "hung camera thread never entered read()"
            time.sleep(min(dt, 0.01))

        rec = rec_mod.Recorder(glove, camera=HungCamera(), sleep=_sleep1)
        with pytest.raises(RuntimeError, match="camera"):
            rec.record(0.35)
        assert entered_read.is_set()
        assert rec.camera_thread_alive
    finally:
        release_cam.set()
        if rec._cam_thread is not None:
            rec._cam_thread.join(timeout=1.0)

    # 2. CLI path with hanging camera skips concurrent camera.close() and still calls tracker.close().
    events.clear()
    release_cam.clear()
    entered_read.clear()
    exited_read = threading.Event()

    class HungCamera2:
        blocking = True

        def read(self):
            entered_read.set()
            release_cam.wait(timeout=5.0)
            exited_read.set()
            return np.zeros((2, 2, 3), np.uint8)

        def close(self):
            events.append("camera_close")

    rec_home = tmp_path / "home.json"
    rec_home.write_text(json.dumps([2048] * N))
    try:
        sim2 = SimGlove(lambda _t: {})
        waited2 = [False]

        def _sleep2(dt: float) -> None:
            if not waited2[0]:
                waited2[0] = True
                assert entered_read.wait(timeout=2.0), "CLI hung camera thread never entered read()"
            time.sleep(min(dt, 0.01))

        monkeypatch.setattr(cli, "SerialLink", lambda *a, **kw: SimLink(sim2))
        monkeypatch.setattr(cli, "RealSenseCamera", HungCamera2)
        monkeypatch.setattr(cli, "ViveTracker", SpyTracker)
        monkeypatch.setattr(cli, "Recorder", functools.partial(orig_cli_recorder, sleep=_sleep2))
        with pytest.raises(RuntimeError, match="camera"):
            cli.main(["record", str(tmp_path / "hung.npz"), "--port", "/dev/fake", "--home", str(rec_home), "--camera", "--tracker", "--seconds", "0.35"])
        assert entered_read.is_set()
        assert "camera_close" not in events  # must NOT call pipe.stop() concurrently with live read()!
        assert "tracker_close" in events  # tracker.close() MUST still run!
    finally:
        release_cam.set()
        exited_read.wait(timeout=1.0)

    # 3. Clean camera error propagates out of Recorder/CLI and thread exits BEFORE camera.close().
    fail_events: list[str] = []
    fail_entered = threading.Event()

    class FailingCamera:
        blocking = True

        def read(self):
            fail_events.append("read_fail")
            fail_entered.set()
            raise RuntimeError("USB camera disconnected")

        def close(self):
            fail_events.append("camera_close")

    class SpyTracker3:
        def read(self):
            return None

        def close(self):
            fail_events.append("tracker_close")

    sim3 = SimGlove(lambda _t: {})
    waited3 = [False]

    def _sleep3(dt: float) -> None:
        if not waited3[0]:
            waited3[0] = True
            assert fail_entered.wait(timeout=2.0), "failing camera thread never entered read()"
        time.sleep(min(dt, 0.01))

    monkeypatch.setattr(cli, "SerialLink", lambda *a, **kw: SimLink(sim3))
    monkeypatch.setattr(cli, "RealSenseCamera", FailingCamera)
    monkeypatch.setattr(cli, "ViveTracker", SpyTracker3)
    monkeypatch.setattr(cli, "Recorder", functools.partial(orig_cli_recorder, sleep=_sleep3))
    with pytest.raises(RuntimeError, match="USB camera disconnected"):
        cli.main(["record", str(tmp_path / "fail.npz"), "--port", "/dev/fake", "--home", str(rec_home), "--camera", "--tracker", "--seconds", "1.0"])
    assert fail_events == ["read_fail", "camera_close", "tracker_close"]


def test_neon2_main_record_always_closes_tracker_and_preserves_primary_error(monkeypatch, tmp_path):
    """camera.close() errors must never skip tracker.close() or mask a primary recording exception."""
    import numpy as np

    closed: list[str] = []

    class BadCloseCamera:
        blocking = False

        def read(self):
            return np.zeros((2, 2, 3), np.uint8)

        def close(self):
            closed.append("camera")
            raise RuntimeError("camera close failed")

    class GoodTracker:
        def read(self):
            return None

        def close(self):
            closed.append("tracker")

    monkeypatch.setattr(cli, "RealSenseCamera", BadCloseCamera)
    monkeypatch.setattr(cli, "ViveTracker", GoodTracker)

    home_file = tmp_path / "home.json"
    home_file.write_text(json.dumps([2048] * N))

    # Case A: record succeeds, camera.close() raises -> tracker.close() still runs and camera close error propagates.
    clock1, _, reg1 = _patch_cli_clock(monkeypatch, patch_sim_link=False)
    sim1 = SimGlove(lambda _t: {})
    monkeypatch.setattr(cli, "SerialLink", lambda *a, **kw: reg1(SimLink(sim1, clock1)))
    with pytest.raises(RuntimeError, match="camera close failed"):
        cli.main(["record", str(tmp_path / "a.npz"), "--port", "/dev/fake", "--home", str(home_file), "--camera", "--tracker", "--seconds", "0.05"])
    assert closed == ["camera", "tracker"]

    # Case B: record fails (bus down) AND camera.close() raises -> tracker.close() runs AND GloveError is NOT masked!
    closed.clear()
    clock2, _, reg2 = _patch_cli_clock(monkeypatch, patch_sim_link=False)
    sim2 = SimGlove(lambda _t: {})
    link2 = reg2(SimLink(sim2, clock2))
    sim2.bus.power = False
    clock2.advance_ms(P.CONTROL_PERIOD_MS)
    link2.poll()
    monkeypatch.setattr(cli, "SerialLink", lambda *a, **kw: link2)
    with pytest.raises(GloveError, match="bus"):
        cli.main(["record", str(tmp_path / "b.npz"), "--port", "/dev/fake", "--home", str(home_file), "--camera", "--tracker", "--seconds", "0.05"])
    assert closed == ["camera", "tracker"]


def test_carbon2_recorder_save_preserves_2d_pose_shape_when_occluded(tmp_path):
    """When all tracker reads are occluded (None), Recorder.save() must write pose with shape (0, 7), not (0,)."""
    import numpy as np

    from app.recorder import Recorder

    class OccludedTracker:
        def read(self):
            return None

    clock, sim, link, glove = _rig(lambda _t: {})
    rec = Recorder(glove, tracker=OccludedTracker(), clock=clock, sleep=lambda s: (clock.advance_ms(max(s, 0.001) * 1000), link.poll()))
    rec.record(0.05)
    out = rec.save(tmp_path / "occluded.npz")
    with np.load(out) as data:
        assert data["pose"].shape == (0, 7)
        assert data["pose"][:, :3].shape == (0, 3)
        assert data["frames"].shape == (0, 0, 0, 3)


def test_neon4_recorder_detects_bus_down_on_short_recording_and_final_tail():
    """Recorder.record() must raise GloveError if servo bus drops during a < 1.0 s clip or in a final < 1.0 s tail."""
    from app.recorder import Recorder

    # Subcase A: 0.5 s recording (< 1.0 s), hub dies at sample 5.
    clock, sim, link, glove = _rig(lambda _t: {})
    rec = Recorder(glove, clock=clock, sleep=lambda s: (clock.advance_ms(max(s, 0.001) * 1000), link.poll()))
    orig_sample = rec.sample_joints

    def drop_at_5():
        orig_sample()
        if len(rec.joint) == 5:
            sim.bus.power = False

    rec.sample_joints = drop_at_5
    with pytest.raises(GloveError, match="bus"):
        rec.record(0.5)

    # Subcase B: 1.3 s recording, hub dies in the final 0.3 s tail (at sample 110).
    clock2, sim2, link2, glove2 = _rig(lambda _t: {})
    rec2 = Recorder(glove2, clock=clock2, sleep=lambda s: (clock2.advance_ms(max(s, 0.001) * 1000), link2.poll()))
    orig_sample2 = rec2.sample_joints

    def drop_at_110():
        orig_sample2()
        if len(rec2.joint) == 110:
            sim2.bus.power = False

    rec2.sample_joints = drop_at_110
    with pytest.raises(GloveError, match="bus"):
        rec2.record(1.3)


# --- Council R2 fixes: NEON-3 (re-entrant E zeroing) & CARBON-4 (SimController 32-bit rollover parity) ---
def test_neon3_sim_reentrant_enable_zeroes_all_currents_before_configure():
    """SimController.handle('E') must zero all 13 Goal Currents before configure() touches Servo 0."""
    from app.sim import ADDR, SimBus, SimController

    bus = SimBus()
    ctrl = SimController(bus)
    assert ctrl.begin(1000)
    assert ctrl.handle("E", 1000)[0] and ctrl.enabled
    assert ctrl.handle("T " + " ".join(["155.0"] * N), 1000)[0]
    ctrl.tick(1010)
    assert bus.servo[-1].driving() and abs(bus.servo[-1].goal) == P.WORN_CURRENT_CAP_MA

    seen_goal_at_cfg0: list[int] = []
    orig_write = bus.write

    def spy_write(dxl_id: int, addr: int, value: int) -> bool:
        if not seen_goal_at_cfg0 and dxl_id == P.JOINTS[0].dxl_id and addr == ADDR["torque"] and value == 0:
            seen_goal_at_cfg0.append(bus.servo[-1].goal)
        return orig_write(dxl_id, addr, value)

    bus.write = spy_write
    bus.dead = 0
    ok, _ = ctrl.handle("E", 1010)
    assert not ok and not ctrl.enabled
    assert seen_goal_at_cfg0 == [0]


def test_carbon4_sim_matches_firmware_across_32bit_millis_rollover(tmp_path):
    """SimController must match C++ Controller byte-for-byte across 32-bit millis() wraparound (rate, S, Q age_ms)."""
    import subprocess

    from app.sim import SimBus, SimController
    from tests.test_firmware import build

    start_ms = 0xFFFFFFFA  # 6 ms before 32-bit wraparound
    script = [
        f"# start {start_ms}",
        "E",
        "P " + " ".join(["0.0"] * N),
        "! 0 2060",  # +12 counts on joint 0 right across 0xFFFFFFFA -> 0x00000004 (10 ms -> rate != 0, -KD active)
        "@ 10",
        "Q",  # age_ms must be 10 (NOT -4294967286)
        "H",  # S 4 1 ... and measured current must include -KD * rate damping
        "@ 10",
        "H",
        "@ 120",  # link timeout across post-rollover timestamps
        "Q",
    ]
    exe = build(tmp_path, "firmware_replay.cpp")
    fw_run = subprocess.run([str(exe)], input="\n".join(script) + "\n", capture_output=True, text=True, timeout=60)
    assert fw_run.returncode == 0 and fw_run.stderr.strip() == "", fw_run.stdout + fw_run.stderr
    fw_out = fw_run.stdout.splitlines()

    # Run Python SimController both with pre-wrapped uint32 timestamps and unbounded monotonic timestamps (> 2**32).
    for wrap_input in (True, False):
        bus = SimBus()
        sim = SimController(bus)
        now = start_ms
        py_out = ["BEGIN ok" if sim.begin(now) else "BEGIN fault"]
        for line in script[1:]:
            if line.startswith("@"):
                for _ in range(0, int(line[1:]), P.CONTROL_PERIOD_MS):
                    now = (now + P.CONTROL_PERIOD_MS) & 0xFFFFFFFF if wrap_input else now + P.CONTROL_PERIOD_MS
                    bus.advance(P.CONTROL_PERIOD_MS)
                    sim.tick(now)
            elif line.startswith("!"):
                j, counts = (int(v) for v in line[1:].split())
                bus.servo[j].position = counts
            else:
                py_out.append(sim.handle(line, now)[1])
        assert py_out == fw_out
        assert any("age_ms=10 " in line for line in py_out)
        assert any(line.startswith("S 4 1 ") for line in py_out)


def test_opus_r5_1_sim_link_timeout_spans_32bit_millis_wraparound(tmp_path):
    """When the last command lands BEFORE 0xFFFFFFFF and LINK_TIMEOUT_MS expires AFTER wraparound,
    SimController must release with reason=link matching C++ replay byte-for-byte (OPUS-R5-1, PM9c)."""
    import subprocess

    from app.sim import SimBus, SimController
    from tests.test_firmware import build

    start_ms = 0xFFFFFFA0  # 4294967200: 96 ms before 32-bit wraparound
    script = [
        f"# start {start_ms}",
        "E",
        "P " + " ".join(["0.0"] * N),
        "@ 150",  # 96 ms before wrap + 54 ms after wrap: age_ms=150 > 100 must release on link timeout
        "Q",
        "H",
    ]
    exe = build(tmp_path, "firmware_replay.cpp")
    fw_run = subprocess.run([str(exe)], input="\n".join(script) + "\n", capture_output=True, text=True, timeout=60)
    assert fw_run.returncode == 0 and fw_run.stderr.strip() == "", fw_run.stdout + fw_run.stderr
    fw_out = fw_run.stdout.splitlines()

    for wrap_input in (True, False):
        bus = SimBus()
        sim = SimController(bus)
        now = start_ms
        py_out = ["BEGIN ok" if sim.begin(now) else "BEGIN fault"]
        for line in script[1:]:
            if line.startswith("@"):
                for _ in range(0, int(line[1:]), P.CONTROL_PERIOD_MS):
                    now = (now + P.CONTROL_PERIOD_MS) & 0xFFFFFFFF if wrap_input else now + P.CONTROL_PERIOD_MS
                    bus.advance(P.CONTROL_PERIOD_MS)
                    sim.tick(now)
            else:
                py_out.append(sim.handle(line, now)[1])
        assert py_out == fw_out
        assert any("en=0 reason=link " in line and "age_ms=150 " in line for line in py_out)
        assert any(line.startswith("S 54 0 ") for line in py_out)


# --- Council R2 fixes: NEON-5 & CARBON-3 (partial Sync Read upstream 0x80 HW alert parity in SimController) ---
def test_neon5_carbon3_sim_partial_sync_read_upstream_hw_alert_releases_on_tick_1():
    """Upstream servo hw_error + downstream servo dropout in one Sync Read must release SimController on tick 1 as fault."""
    from app.sim import SimBus, SimController

    bus = SimBus()
    ctrl = SimController(bus)
    assert ctrl.begin(1000)
    assert ctrl.handle("E", 1000)[0] and ctrl.enabled
    assert ctrl.handle("T " + " ".join(["100.0"] * N), 1000)[0]
    ctrl.tick(1010)
    assert ctrl.enabled and all(s.torque == 1 for s in bus.servo)

    # Upstream servo 11 sets hw_error while downstream servo 12 drops out: tick 1 must immediately release as fault!
    bus.servo[N - 2].hw_error = 0x01
    bus.dead = N - 1
    ctrl.tick(1020)
    assert not ctrl.enabled and ctrl.fault and ctrl.reason == "fault"
    assert all(s.torque == 0 and s.goal == 0 for s in bus.servo[:-1])


# --- Council R3 fixes: OPUS-1 (E pose read upstream 0x80 HW alert parity) ---
def test_neon5_sim_enable_pose_read_upstream_hw_alert_reports_fault():
    """If E's pose Sync Read fails with an upstream 0x80 alert, SimController reports fault with firmware parity (OPUS-1)."""
    from app.sim import SimBus, SimController

    class SpyBus(SimBus):
        def __init__(self) -> None:
            super().__init__()
            self.armed = False

        def read_state(self) -> tuple[list[int], list[int]] | None:
            if self.armed:
                self.armed = False
                self.servo[N - 2].hw_error = 0x01
                self.dead = N - 1
            return super().read_state()

    bus = SpyBus()
    ctrl = SimController(bus)
    assert ctrl.begin(1000) and not ctrl.fault and not ctrl.enabled
    bus.armed = True
    ok, reply = ctrl.handle("E", 1000)
    assert not bus.armed
    assert not ok
    assert not ctrl.enabled
    assert ctrl.fault
    assert ctrl.reason == "fault"
    assert reply == "ERR fault: a servo reports a hardware error"
    assert all(s.torque == 0 for s in bus.servo)


# --- Council R3 fixes: OPUS-2 (Recorder re-entry refusal while previous camera reader thread is still alive) ---
def test_opus2_recorder_refuses_reentry_while_previous_camera_thread_alive(monkeypatch):
    """Calling Recorder.record() while a previous hung camera reader thread is still alive must fail immediately without spawning a second reader."""
    import threading
    import numpy as np

    from app import recorder as rec_mod

    monkeypatch.setattr(rec_mod, "CAMERA_JOIN_TIMEOUT_S", 0.15, raising=False)
    orig_thread = rec_mod.threading.Thread
    created_threads: list[threading.Thread] = []

    def spy_thread(*args, **kwargs):
        t = orig_thread(*args, **kwargs)
        created_threads.append(t)
        return t

    monkeypatch.setattr(rec_mod.threading, "Thread", spy_thread)

    release_cam = threading.Event()
    entered_read = threading.Event()
    count_lock = threading.Lock()
    read_calls = 0

    class HungCamera:
        blocking = True

        def read(self):
            nonlocal read_calls
            with count_lock:
                read_calls += 1
            entered_read.set()
            release_cam.wait(timeout=5.0)
            return np.zeros((2, 2, 3), np.uint8)

        def close(self):
            pass

    import time

    sim = SimGlove(lambda _t: {})
    glove = GloveClient(SimLink(sim))
    waited_hung = [False]

    def _sleep_reentry(dt: float) -> None:
        if not waited_hung[0]:
            waited_hung[0] = True
            assert entered_read.wait(timeout=2.0), "hung camera thread never entered read()"
        time.sleep(min(dt, 0.01))

    rec = rec_mod.Recorder(glove, camera=HungCamera(), sleep=_sleep_reentry)
    try:
        with pytest.raises(RuntimeError, match="did not stop cleanly"):
            rec.record(0.35)
        assert entered_read.is_set()
        assert rec.camera_thread_alive
        hung_thread = rec._cam_thread
        assert hung_thread is not None and hung_thread is created_threads[0]
        assert len(created_threads) == 1
        with count_lock:
            assert read_calls == 1
        joints_before = len(rec.joint)

        # Second record() while hung_thread is still alive must fail immediately at entry without starting a second reader.
        with pytest.raises(RuntimeError, match="previous camera reader thread is still running"):
            rec.record(0.05)
        assert rec._cam_thread is hung_thread
        assert rec.camera_thread_alive
        assert len(created_threads) == 1
        with count_lock:
            assert read_calls == 1
        assert len(rec.joint) == joints_before
    finally:
        release_cam.set()
        for t in created_threads:
            if t.is_alive():
                t.join(timeout=1.0)

    # Once the hung reader exits, camera_thread_alive clears and subsequent recording succeeds cleanly.
    assert not rec.camera_thread_alive
    rec.record(0.05)
    assert not rec.camera_thread_alive
    assert len(created_threads) == 2


# --- Council R5 fixes: CARBON-R5-1 (SerialLink short/partial write dirty-TX flush & ReplyTx blank CR/LF) ---
def test_carbon_r5_1_serial_link_flushes_dirty_tx_before_stop_on_glove_and_hand1(monkeypatch):
    """A partial write timeout or KeyboardInterrupt on glove1 or hand1 must poison the partial firmware line with
    b'\\x00\\n' so the immediate emergency stop() ('X\\n') lands on a clean line instead of concatenating."""
    import serial

    from app.link import LinkError, SerialLink
    from app.teleop import Bridge, Hand1, SimHand1

    clock, sim_glove, _, _ = _rig(lambda _t: {})
    sim_hand1 = SimHand1(lambda: clock() // 1_000_000)

    class WirePort:
        """Models USB wire byte stream into glove1 Controller::feed or hand1 LineReader + ReplyTx."""

        def __init__(self, kind: str) -> None:
            self.kind = kind
            self.timeout = 0.5
            self.write_timeout = 0.5
            self.rx_line = bytearray()
            self.rx_bad_byte = False
            self.rx_overlong = False
            self.tx_queue: list[bytes] = []
            self.writes: list[bytes] = []
            self.out_resets = 0
            self.inject_mode: str | None = None  # "timeout_partial" | "short_write" | "kbint_partial"
            self.inject_prefix_len = 12
            self.prepend_blank_once = False

        def reset_input_buffer(self) -> None:
            self.tx_queue.clear()

        def reset_output_buffer(self) -> None:
            self.out_resets += 1

        def _feed_wire_bytes(self, data: bytes) -> None:
            for b in data:
                if b == ord("\n"):
                    if self.rx_overlong:
                        reply = "ERR line too long"
                    elif self.rx_bad_byte:
                        reply = "ERR bad byte in line"
                    else:
                        line = self.rx_line.decode("ascii", "replace")
                        if self.kind == "glove":
                            reply = sim_glove.handle(line, clock() // 1_000_000)
                        else:
                            reply = sim_hand1.request(line)
                    self.rx_line.clear()
                    self.rx_bad_byte = False
                    self.rx_overlong = False
                    if self.prepend_blank_once:
                        self.prepend_blank_once = False
                        self.tx_queue.append(b"\r\n")
                    self.tx_queue.append((reply + "\r\n").encode("ascii"))
                elif b == 0:
                    self.rx_bad_byte = True
                elif len(self.rx_line) < 511:
                    self.rx_line.append(b)
                else:
                    self.rx_overlong = True

        def write(self, data: bytes) -> int:
            self.writes.append(bytes(data))
            mode = self.inject_mode
            if mode is not None:
                self.inject_mode = None
                cut = min(self.inject_prefix_len, max(1, len(data) - 1))
                self._feed_wire_bytes(data[:cut])
                if mode == "timeout_partial":
                    raise serial.SerialTimeoutException("Write timeout")
                if mode == "short_write":
                    return cut
                if mode == "kbint_partial":
                    raise KeyboardInterrupt("Ctrl-C mid-write")
            self._feed_wire_bytes(data)
            return len(data)

        def readline(self) -> bytes:
            return self.tx_queue.pop(0) if self.tx_queue else b""

        def close(self) -> None:
            pass

    ports = {"/dev/glove": WirePort("glove"), "/dev/hand1": WirePort("hand1")}
    monkeypatch.setattr(serial, "Serial", lambda port, baud, timeout=None, write_timeout=None: ports[port])

    from app.link import HOME_COUNTS

    glove_link = SerialLink("/dev/glove", timeout_s=0.5)
    hand1_link = SerialLink("/dev/hand1", timeout_s=0.05)
    glove = GloveClient(glove_link, clock)
    glove.set_home([HOME_COUNTS] * N)  # hardware SerialLink Bridge.start() requires homed==1 (CARBON-R17-4)
    bridge = Bridge(glove, Hand1(hand1_link))

    # Case 1: Partial write timeout on glove.torque() -> immediate bridge.stop() must flush with \x00\n and stop BOTH!
    bridge.start()
    bridge.step()
    clock.advance_ms(P.CONTROL_PERIOD_MS)
    sim_glove.tick(clock() // 1_000_000)
    assert sim_glove.controller.enabled and sim_hand1.enabled

    ports["/dev/glove"].inject_mode = "timeout_partial"
    with pytest.raises(LinkError, match="Write timeout"):
        bridge.glove.torque([100.0] * N)
    assert ports["/dev/glove"].out_resets == 1
    assert sim_glove.controller.enabled  # still driving before stop()
    bridge.stop()
    assert not sim_glove.controller.enabled and sum(1 for s in sim_glove.bus.servo if s.torque) == 0
    assert not sim_hand1.enabled
    assert any(w.startswith(b"\x00\nV ") and w.endswith(b"\n") for w in ports["/dev/glove"].writes)

    # Case 2: Partial write timeout on hand1.command() + ReplyTx blank CR/LF -> immediate bridge.stop() stops BOTH!
    bridge.start()
    ports["/dev/hand1"].inject_mode = "timeout_partial"
    ports["/dev/hand1"].prepend_blank_once = True  # ReplyTx recovery CR/LF right before poison ERR
    with pytest.raises(LinkError, match="Write timeout"):
        bridge.hand1.command(dict.fromkeys(sim_hand1.goal, 0.0))
    assert ports["/dev/hand1"].out_resets == 1
    assert sim_hand1.enabled
    bridge.stop()
    assert not sim_glove.controller.enabled and not sim_hand1.enabled
    assert any(w.startswith(b"\x00\nV ") and w.endswith(b"\n") for w in ports["/dev/hand1"].writes)

    # Case 3: Short write return (< len(data)) raises LinkError, marks dirty TX, and next stop() poisons & succeeds.
    bridge.start()
    ports["/dev/glove"].inject_mode = "short_write"
    with pytest.raises(LinkError, match="short serial write"):
        bridge.glove.torque([50.0] * N)
    assert ports["/dev/glove"].out_resets == 2
    bridge.stop()
    assert not sim_glove.controller.enabled and not sim_hand1.enabled

    # Case 4: KeyboardInterrupt mid-write leaves dirty TX armed, resets output buffer, and immediate stop() succeeds.
    bridge.start()
    ports["/dev/glove"].inject_mode = "kbint_partial"
    with pytest.raises(KeyboardInterrupt):
        bridge.glove.torque([50.0] * N)
    assert ports["/dev/glove"].out_resets == 3
    bridge.stop()
    assert not sim_glove.controller.enabled and not sim_hand1.enabled


def test_carbon_r5_1_serial_link_skips_replytx_blank_crlf_and_handles_timeout_and_owed_poison(monkeypatch):
    """SerialLink skips leading blank CR/LF framing lines (hand1 ReplyTx) within remaining budget, fails on EOF/cut-short,
    recovers owed late poison ERR replies, and never masks KeyboardInterrupt when restoring timeout on unplugged port."""
    import serial

    from app.link import LinkError, SerialLink

    class ScriptedPort:
        def __init__(self, port, baud, timeout=None, write_timeout=None) -> None:
            self._timeout = timeout
            self.write_timeout = write_timeout
            self.seen_timeouts: list[float] = []
            self.replies: list[bytes] = []
            self.writes: list[bytes] = []
            self.fail_timeout_set = False
            self.kbint_on_read = False
            self.return_zero_write = False
            self.auto_poison = True
            self._sync: list[bytes] = []

        @property
        def timeout(self):
            return self._timeout

        @timeout.setter
        def timeout(self, val):
            if self.fail_timeout_set:
                raise serial.SerialException("port unplugged during restore")
            self._timeout = val
            self.seen_timeouts.append(val)

        def reset_input_buffer(self) -> None:
            pass

        def reset_output_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            self.writes.append(bytes(data))
            if self.return_zero_write:
                self.return_zero_write = False
                return 0
            if self.auto_poison:
                self._sync.extend(_sync_replies(data, hand1=True))
            return len(data)

        def readline(self) -> bytes:
            if self.kbint_on_read:
                self.kbint_on_read = False
                raise KeyboardInterrupt("Ctrl-C during readline")
            if self._sync:
                return self._sync.pop(0)
            return self.replies.pop(0) if self.replies else b""

        def close(self) -> None:
            pass

    monkeypatch.setattr(serial, "Serial", ScriptedPort)
    link = SerialLink("/dev/hand1", timeout_s=0.2)

    # 1. Leading blank CR/LF from hand1 ReplyTx is skipped and real reply returned; default timeout restored.
    link._port.replies = [b"\r\n", b"\r\n", b"OK P clamped=0\r\n"]
    assert link.request("P 0") == "OK P clamped=0"
    assert link._port.timeout == pytest.approx(0.2)
    assert all(t > 0.0 for t in link._port.seen_timeouts)

    # 2. Blank CR/LF followed by EOF (timeout) still raises LinkError; blank + cut-short raises cut short.
    link._port.replies = [b"\r\n", b""]
    with pytest.raises(LinkError, match="no reply"):
        link.request("P 0")
    link._port.replies = [b"\r\n", b"OK P clam"]
    with pytest.raises(LinkError, match="cut short"):
        link.request("P 0")

    # 3. Zero-byte short write raises LinkError and marks _dirty_tx; tagged V <seq> drains stale prior replies and ERRs.
    link._port.replies = [b"OK\r\n"]
    assert link.request("X") == "OK"  # resync cleanly after section 2's cut-short reply (DF-1)
    link._port.auto_poison = False
    link._port.return_zero_write = True
    with pytest.raises(LinkError, match="short serial write"):
        link.request("H")
    # First recovery flush times out (no reply to \x00\nV <seq1>\n) -> leaves _dirty_tx=True.
    link._port.replies = [b""]
    with pytest.raises(LinkError, match="dirty-TX flush"):
        link.request("X")
    seq1 = link._sync_seq
    seq2 = seq1 + 1
    # Second recovery flush drains stale S, flush #1's ERR and V <seq1>, flush #2's ERR, and syncs on exact V <seq2>!
    link._port.replies = [
        b"S 100 1 1 " + b"0.00 " * 13 + b"0 " * 12 + b"0\r\n",
        b"ERR bad byte in line\r\n",
        f"V hand1 0.1.0 {seq1}\r\n".encode("ascii"),
        b"ERR bad byte in line\r\n",
        f"V hand1 0.1.0 {seq2}\r\n".encode("ascii"),
        b"OK X\r\n",
    ]
    assert link.request("X") == "OK X"

    # 4. Unplugged port failing self._port.timeout restore in finally: must NOT mask KeyboardInterrupt!
    link._port.kbint_on_read = True
    link._port.replies = []
    # Trigger timeout change via explicit timeout_s so finally: attempts to restore self._port.timeout.
    orig_read = link._port.readline

    def kbint_then_unplug():
        link._port.fail_timeout_set = True
        return orig_read()

    link._port.readline = kbint_then_unplug
    with pytest.raises(KeyboardInterrupt, match="Ctrl-C during readline"):
        link.request("E", timeout_s=2.0)


def test_r6_serial_link_never_swallows_genuine_err_line_too_long_as_owed_poison(monkeypatch):
    """After a timed-out dirty-TX flush attempt leaves _owed_poison_errs > 0 and attempt 2's
    reset_input_buffer() discards attempt 1's late ERR, a genuine 'ERR line too long' reply to the
    recovery request must NEVER be swallowed into LinkError (late owed poison replies from empty-buffer
    b'\\x00\\n' retries can only ever be 'ERR bad byte in line')."""
    import serial

    from app.link import LinkError, SerialLink

    class FlushPort:
        def __init__(self, port, baud, timeout=None, write_timeout=None) -> None:
            self.timeout = timeout
            self.write_timeout = write_timeout
            self.rx_queue: list[bytes] = []
            self.writes: list[bytes] = []
            self.fail_next_write = False
            self.on_write_replies: list[list[bytes]] = []

        def reset_input_buffer(self) -> None:
            self.rx_queue.clear()

        def reset_output_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            self.writes.append(bytes(data))
            if self.fail_next_write:
                self.fail_next_write = False
                raise serial.SerialTimeoutException("partial write")
            if self.on_write_replies:
                nxt = self.on_write_replies.pop(0)
                self.rx_queue.extend(nxt(data) if callable(nxt) else nxt)
            return len(data)

        def readline(self) -> bytes:
            return self.rx_queue.pop(0) if self.rx_queue else b""

        def close(self) -> None:
            pass

    monkeypatch.setattr(serial, "Serial", FlushPort)
    link = SerialLink("/dev/glove", timeout_s=0.2)
    port = link._port
    # Complete open-time resync (DF-2) before testing mid-session flush recovery.
    port.on_write_replies = [_sync_replies, [b"OK\r\n"]]
    assert link.request("X") == "OK" and not link._dirty_tx

    # Case 1: Dirty TX -> flush attempt 1 times out -> attempt 1's late ERR arrives and is cleared/drained
    # by attempt 2's V <seq> flush -> recovery request sends an overlong line and gets genuine
    # "ERR line too long": MUST return "ERR line too long", NOT swallow it!
    port.fail_next_write = True
    with pytest.raises(LinkError, match="partial write"):
        link.request("T 0")
    port.on_write_replies = [[]]  # flush attempt 1 gets no reply before timeout
    with pytest.raises(LinkError, match="dirty-TX flush"):
        link.request("X")
    port.rx_queue.append(b"ERR bad byte in line\r\n")
    port.on_write_replies = [
        _sync_replies,  # reply to attempt 2's b"\x00\nV <seq2>\n"
        [b"ERR line too long\r\n"],  # genuine reply to the overlong command
    ]
    assert link.request("A" * 600) == "ERR line too long"
    assert not link._dirty_tx

    # Case 2: Dirty >510B partial -> flush attempt 1 times out -> attempt 2's V <seq2> flush drains attempt 1's
    # "ERR line too long" + stale V <seq1> + attempt 2's "ERR bad byte in line" and syncs on V <seq2>,
    # then returns genuine "ERR line too long" verbatim!
    port.fail_next_write = True
    with pytest.raises(LinkError, match="partial write"):
        link.request("A" * 600)
    port.on_write_replies = [[]]
    with pytest.raises(LinkError, match="dirty-TX flush"):
        link.request("X")
    seq1 = link._sync_seq
    port.on_write_replies = [
        lambda d: [
            b"ERR line too long\r\n",
            f"OK glove1 0.1.0 XL330-M077-T worn cap_ma={P.WORN_CURRENT_CAP_MA} {seq1}\r\n".encode("ascii"),
            *_sync_replies(d),
        ],
        [b"ERR line too long\r\n"],
    ]
    assert link.request("B" * 600) == "ERR line too long"
    assert not link._dirty_tx

    # Case 3: With _dirty_tx armed after a timed-out flush, a request containing NUL ("\x00") is rejected
    # with ValueError BEFORE touching the wire or altering dirty-TX state; the next valid request flushes cleanly.
    port.fail_next_write = True
    with pytest.raises(LinkError, match="partial write"):
        link.request("T 0")
    port.on_write_replies = [[]]
    with pytest.raises(LinkError, match="dirty-TX flush"):
        link.request("X")
    writes_before = len(port.writes)
    with pytest.raises(ValueError):
        link.request("H\x00bad")
    assert len(port.writes) == writes_before and link._dirty_tx
    port.rx_queue.append(b"ERR bad byte in line\r\n")
    port.on_write_replies = [
        _sync_replies,
        [b"OK\r\n"],
    ]
    assert link.request("X") == "OK"
    assert not link._dirty_tx


# --- Council R5 fixes: CARBON-R5-2 (fresh_ cleared on failed E pose read, dead-bus release/Z, unconfirmed X) ---
def test_carbon_r5_2_failed_enable_or_unconfirmed_release_clears_fresh_immediately():
    """With zero elapsed ticks after a failed E pose read, dead-hub E/Z, or unconfirmed torque-off X,
    Q must report bus=down and present_counts() / Recorder must refuse stale angles immediately."""
    from app.recorder import Recorder

    # 1. Failed E pose read (fail_reads=1) -> immediate Q bus=down and present_counts()/Recorder refusal.
    clock, sim, link, glove = _rig(None)
    assert glove.query()["bus"] == "ok"
    sim.bus.fail_reads = 1
    with pytest.raises(GloveError, match="ERR bus"):
        glove.enable()
    assert glove.query()["bus"] == "down"
    with pytest.raises(GloveError, match="bus"):
        glove.present_counts()
    rec = Recorder(glove, clock=clock, sleep=lambda s: (clock.advance_ms(s * 1000), link.poll()))
    with pytest.raises(GloveError, match="bus"):
        rec.record(0.1)

    # 2. Failed E on dead hub (power=False -> release("fault") fails torque-off) -> immediate Q bus=down.
    clock2, sim2, link2, glove2 = _rig(None)
    assert glove2.query()["bus"] == "ok"
    sim2.bus.power = False
    with pytest.raises(GloveError, match="ERR fault"):
        glove2.enable()
    assert glove2.query()["bus"] == "down"
    with pytest.raises(GloveError, match="bus"):
        glove2.present_counts()

    # 3. Unconfirmed TORQUE_ENABLE=0 on X (deaf servo, off[5]=True) -> immediate Q bus=down.
    clock3, sim3, link3, glove3 = _rig(None)
    glove3.enable()
    sim3.bus.deaf = 5
    sim3.bus.deaf_writes = 10
    glove3.stop()
    assert sim3.bus.servo[5].driving()
    assert glove3.query()["bus"] == "down"
    with pytest.raises(GloveError, match="bus"):
        glove3.present_counts()

    # 4. Control: X on a healthy bus keeps bus=ok and present_counts() working with zero ticks elapsed.
    clock4, sim4, link4, glove4 = _rig(None)
    glove4.enable()
    glove4.stop()
    assert glove4.query()["bus"] == "ok"
    assert len(glove4.present_counts()) == N

    # 5. Bare Z on dead bus also clears bus=ok immediately (zero ticks elapsed).
    clock5, sim5, link5, glove5 = _rig(None)
    assert glove5.query()["bus"] == "ok"
    sim5.bus.power = False
    with pytest.raises(GloveError, match="bus down"):
        glove5.set_home()
    assert glove5.query()["bus"] == "down"


# --- Council R5 fixes: CARBON-R5-3 (GloveClient.position wire-range clip & SimController 512B parity) ---
def test_carbon_r5_3_position_clips_large_finite_values_and_runner_survives_unclipped_policy():
    """Large finite position goals (|v| >= 1e6, e.g. unclipped policy output 1e9/-1e9) must clip on the wire like
    torque() and clamp cleanly to joint limits instead of failing with 'ERR need 13 numbers'."""
    from app.policy import Runner

    clock, sim, link, glove = _rig(None, execution_mode=True)
    glove.enable()
    for extreme, expected_bound in ((1e6, "hi"), (1e9, "hi"), (-1e9, "lo")):
        state = glove.position([extreme] * N)
        assert state.enabled
        for j, joint in enumerate(P.JOINTS):
            assert sim.controller.goal[j] == pytest.approx(getattr(joint, expected_bound))
    # Non-finite values must still be rejected.
    for bad in ([float("inf")] * N, [float("-inf")] * N, [float("nan")] * N):
        with pytest.raises(GloveError):
            glove.position(bad)
    glove.stop()

    # Policy Runner with unclipped finite 1e9 / -1e9 actions completes cleanly under cap and releases.
    step_idx = [0]

    class WildPolicy:
        def act(self, observation):
            step_idx[0] += 1
            return [1e9 if step_idx[0] % 2 else -1e9] * N

    runner = Runner(
        glove,
        WildPolicy(),
        clock=clock,
        sleep=lambda s: (clock.advance_ms(max(s, 0.001) * 1000), link.poll()),
        allow_execution=True,
    )
    states = runner.run(0.1)
    assert len(states) >= 3
    assert sim.bus.max_goal <= P.EXEC_CURRENT_CAP_MA
    assert not sim.controller.enabled and sum(1 for s in sim.bus.servo if s.torque) == 0


def test_carbon_r5_3_sim_controller_matches_cpp_feed_on_512_byte_line_limit(tmp_path):
    """SimController.handle() must match C++ Controller::feed() on 511 vs 512 byte lines, overlong-over-NUL
    precedence, and not refreshing last_cmd_ms on overlong rejection."""
    import subprocess
    from pathlib import Path

    from app.sim import SimBus, SimController
    from tests.test_firmware import CXX, FW

    cases = [
        ("511_spaces_H", " " * 510 + "H"),
        ("512_spaces_H", " " * 511 + "H"),
        ("520_spaces_H", " " * 520 + "H"),
        ("511_x_plus_nul", "x" * 511 + "\x00"),
        ("512_x_plus_nul", "x" * 512 + "\x00"),
        ("520_x_plus_nul", "x" * 520 + "\x00"),
    ]

    # Run Python SimController and verify link-timeout non-refresh on overlong line.
    py_results: dict[str, str] = {}
    for name, line in cases:
        bus = SimBus()
        ctrl = SimController(bus)
        assert ctrl.begin(1000) and ctrl.handle("E", 1000)[0]
        ok, reply = ctrl.handle(line, 1090)
        py_results[name] = reply
        if name == "511_spaces_H":
            assert ok and reply.startswith("S 1090 1 ")
            assert ctrl.last_cmd_ms == 1090
        elif name == "511_x_plus_nul":
            assert not ok and reply == "ERR bad byte in line"
            assert ctrl.last_cmd_ms == 1000
        else:
            assert not ok and reply == "ERR line too long"
            assert ctrl.last_cmd_ms == 1000
            ctrl.tick(1110)  # 110 ms since E -> rejected overlong line must NOT keep link alive
            assert not ctrl.enabled and ctrl.reason == "link"

    if not CXX:
        pytest.skip("no host C++ compiler")

    # Compile a tiny C++ Controller::feed() probe and verify exact byte-for-byte parity on every case.
    probe = tmp_path / "feed_parity_probe.cpp"
    probe.write_text(
        '#include <stdio.h>\n'
        '#include "fake_bus.hpp"\n'
        'static void run_case(const char *name, const char *buf, size_t n) {\n'
        '  FakeBus bus;\n'
        '  glove1::Controller c(bus, false);\n'
        '  char reply[512];\n'
        '  c.begin(1000);\n'
        '  c.handle("E", 1000, reply, sizeof reply);\n'
        '  for (size_t i = 0; i < n; i++) c.feed(buf[i], 1090, reply, sizeof reply);\n'
        '  c.feed(\'\\n\', 1090, reply, sizeof reply);\n'
        '  printf("%s|%s\\n", name, reply);\n'
        '}\n'
        'int main() {\n'
        '  char b1[511]; for (int i = 0; i < 510; i++) b1[i] = \' \'; b1[510] = \'H\'; run_case("511_spaces_H", b1, 511);\n'
        '  char b2[512]; for (int i = 0; i < 511; i++) b2[i] = \' \'; b2[511] = \'H\'; run_case("512_spaces_H", b2, 512);\n'
        '  char b3[521]; for (int i = 0; i < 520; i++) b3[i] = \' \'; b3[520] = \'H\'; run_case("520_spaces_H", b3, 521);\n'
        '  char b4[512]; for (int i = 0; i < 511; i++) b4[i] = \'x\'; b4[511] = \'\\0\'; run_case("511_x_plus_nul", b4, 512);\n'
        '  char b5[513]; for (int i = 0; i < 512; i++) b5[i] = \'x\'; b5[512] = \'\\0\'; run_case("512_x_plus_nul", b5, 513);\n'
        '  char b6[521]; for (int i = 0; i < 520; i++) b6[i] = \'x\'; b6[520] = \'\\0\'; run_case("520_x_plus_nul", b6, 521);\n'
        '  return 0;\n'
        '}\n'
    )
    from tests.test_firmware import HOST_CXX_FLAGS, _sanitizer_flags

    exe = tmp_path / "feed_parity_probe"
    root = Path(__file__).resolve().parents[1]
    comp = subprocess.run(
        [CXX, *HOST_CXX_FLAGS, *_sanitizer_flags(), "-I", str(FW), "-I", str(root / "tests"),
         str(FW / "src" / "controller.cpp"), str(probe), "-o", str(exe)],
        capture_output=True, text=True, timeout=120,
    )
    assert comp.returncode == 0, comp.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0 and run.stderr.strip() == "", run.stdout + run.stderr
    cpp_results = dict(row.split("|", 1) for row in run.stdout.splitlines())
    assert py_results == cpp_results


# --- Council R6 fixes: NEON-R6-2 (SimController pre-command LINK_TIMEOUT_MS enforcement) ---------------
def test_neon_r6_2_sim_controller_enforces_link_timeout_before_refreshing_last_cmd_ms():
    """A late command arriving past LINK_TIMEOUT_MS before tick() must release all joints with reason='link'
    and never refresh last_cmd_ms to suppress link-loss release (including across 32-bit millis() wraparound)."""
    from app.sim import SimBus, SimController

    t_cmd = "T " + " ".join(["155.0"] * N)
    p_cmd = "P " + " ".join(["10.0"] * N)

    # 1. Late T at age=101 ms and 151 ms before tick(): releases immediately and refuses T.
    for late_ms in (P.LINK_TIMEOUT_MS + 1, 151):
        bus = SimBus()
        ctrl = SimController(bus)
        assert ctrl.begin(1000) and ctrl.handle("E", 1000)[0]
        assert ctrl.handle(t_cmd, 1000)[0]
        ctrl.tick(1010)
        assert ctrl.enabled and all(s.torque == 1 for s in bus.servo)
        ok, reply = ctrl.handle(t_cmd, 1000 + late_ms)
        assert not ok and reply == "ERR disabled: link"
        assert not ctrl.enabled and ctrl.reason == "link"
        assert all(s.torque == 0 and s.goal == 0 for s in bus.servo)

    # 2. Late P at age=101 ms: releases immediately and refuses P.
    bus = SimBus()
    ctrl = SimController(bus)
    assert ctrl.begin(1000) and ctrl.handle("E", 1000)[0]
    ok, reply = ctrl.handle(p_cmd, 1000 + P.LINK_TIMEOUT_MS + 1)
    assert not ok and reply == "ERR disabled: link"
    assert not ctrl.enabled and ctrl.reason == "link" and all(s.torque == 0 for s in bus.servo)

    # 3. Late H and Q at age=109 ms: release immediately and report disabled/link.
    bus_h = SimBus()
    ctrl_h = SimController(bus_h)
    assert ctrl_h.begin(1000) and ctrl_h.handle("E", 1000)[0]
    ok_h, reply_h = ctrl_h.handle("H", 1109)
    assert ok_h and reply_h.startswith("S 1109 0 ")
    assert not ctrl_h.enabled and ctrl_h.reason == "link" and all(s.torque == 0 for s in bus_h.servo)

    bus_q = SimBus()
    ctrl_q = SimController(bus_q)
    assert ctrl_q.begin(1000) and ctrl_q.handle("E", 1000)[0]
    ok_q, reply_q = ctrl_q.handle("Q", 1109)
    assert ok_q and "en=0 reason=link" in reply_q and "age_ms=109" in reply_q
    assert not ctrl_q.enabled and ctrl_q.reason == "link" and all(s.torque == 0 for s in bus_q.servo)

    # 4. Late X (stays stopped) and late E (cleanly re-enables with zeroed goals).
    bus_xe = SimBus()
    ctrl_xe = SimController(bus_xe)
    assert ctrl_xe.begin(1000) and ctrl_xe.handle("E", 1000)[0]
    ok_x, reply_x = ctrl_xe.handle("X", 1150)
    assert ok_x and reply_x == "OK" and not ctrl_xe.enabled and ctrl_xe.reason == "stop"
    assert ctrl_xe.handle("E", 1150)[0] and ctrl_xe.enabled
    assert ctrl_xe.handle(t_cmd, 1150)[0]
    ctrl_xe.tick(1160)
    ok_e, reply_e = ctrl_xe.handle("E", 1310)
    assert ok_e and reply_e.startswith("S 1310 1 ") and ctrl_xe.enabled and ctrl_xe.reason == "none"
    assert all(s.goal == 0 for s in bus_xe.servo)

    # 5. Exact boundary (age == 100 ms) stays enabled; 32-bit wraparound past 100 ms releases.
    bus_w = SimBus()
    ctrl_w = SimController(bus_w)
    assert ctrl_w.begin(0xFFFFFFC0) and ctrl_w.handle("E", 0xFFFFFFC0)[0]
    assert ctrl_w.handle(t_cmd, 0x00000024)[0] and ctrl_w.enabled  # exact 100 ms: accepted
    ok_w, reply_w = ctrl_w.handle(t_cmd, 0x00000089)  # +101 ms past 0x24: released
    assert not ok_w and reply_w == "ERR disabled: link"
    assert not ctrl_w.enabled and ctrl_w.reason == "link" and all(s.torque == 0 for s in bus_w.servo)

    # 6. Overlong / NUL lines past LINK_TIMEOUT_MS release immediately too.
    bus_b = SimBus()
    ctrl_b = SimController(bus_b)
    assert ctrl_b.begin(1000) and ctrl_b.handle("E", 1000)[0]
    ok_o, reply_o = ctrl_b.handle("x" * 512, 1105)
    assert not ok_o and reply_o == "ERR line too long" and not ctrl_b.enabled and ctrl_b.reason == "link"
    assert ctrl_b.handle("E", 1105)[0]
    ok_n, reply_n = ctrl_b.handle("H\x00", 1210)
    assert not ok_n and reply_n == "ERR bad byte in line" and not ctrl_b.enabled and ctrl_b.reason == "link"


# --- Council R6 fixes: CARBON-R6-1 (app.main info handles K.Unreachable on bench poses) ----------------
def test_carbon_r6_1_info_handles_unreachable_bench_pose_without_crashing(capsys, monkeypatch):
    """Following docs/calibration.md section 4 (hold index_pip=5000 on an empty glove, then Ctrl-C, then info),
    app.main info must catch K.Unreachable, print status and all servo angles, and return 0."""
    from cad import kinematics as K

    clock = ManualClock(1_000_000_000)
    sim = SimGlove(operator=None)
    link = SimLink(sim, clock)
    glove = GloveClient(link, clock)
    glove.enable()
    for _ in range(30):
        glove.torque([5000.0 if n == "index_pip" else 0.0 for n in P.JOINT_NAMES])
        clock.advance_ms(P.CONTROL_PERIOD_MS)
        link.poll()
    clock.advance_ms(150)
    link.poll()  # silent host -> link release

    # Sanity check: the resulting empty-glove bench pose is genuinely K.Unreachable for both M and L.
    for size in P.SIZES:
        with pytest.raises(K.Unreachable):
            K.hand_angles(P.HANDS[size], glove.heartbeat().named())

    class _PersistentLink:
        """Wraps SimLink without disconnecting on close() so we can inspect both sizes M and L."""

        def request(self, line: str, timeout_s=None) -> str:
            return link.request(line, timeout_s=timeout_s)

        def close(self) -> None:
            pass

    monkeypatch.setattr(cli, "SerialLink", lambda port: _PersistentLink())
    for size in P.SIZES:
        assert cli.main(["info", "--port", "bench", "--size", size]) == 0
        out = capsys.readouterr().out
        assert "'reason': 'link'" in out and "'bus': 'ok'" in out
        assert "servo joints, deg:" in out and "'index_pip':" in out
        assert "unreachable" in out.lower()


# --- Council R6 fixes: CARBON-R6-2 (Runner async camera decoupling & main.py run --camera/--tracker) ---
def test_carbon_r6_2_runner_decouples_blocking_camera_without_tripping_link_timeout(monkeypatch):
    """A blocking 150 ms camera.read() (> LINK_TIMEOUT_MS = 100 ms) must run off the 50 Hz control thread
    so Runner never stalls or trips link-loss release; camera errors propagate and hung threads stop the glove first."""
    import threading
    import time

    import numpy as np

    import app.policy as policy_mod
    from app.policy import Runner

    # 1. Slow blocking camera (>150 ms first frame) must NOT stall 50 Hz loop or trip LINK_TIMEOUT_MS.
    main_tid = threading.get_ident()
    cam_tids: list[int] = []
    cam_in_read = threading.Event()
    cam_release = threading.Event()
    seen_frame1 = threading.Event()
    got_frame2 = threading.Event()
    frame_seq = [0]
    steps_while_blocked = [0]
    block_start = [0.0]
    block_elapsed = [0.0]
    seen_frame_vals: list[int | None] = []

    class SlowBlockingCamera:
        blocking = True

        def read(self):
            cam_tids.append(threading.get_ident())
            if frame_seq[0] == 0:
                block_start[0] = time.monotonic()
                cam_in_read.set()
                cam_release.wait(timeout=2.0)
                block_elapsed[0] = time.monotonic() - block_start[0]
            elif frame_seq[0] == 1:
                seen_frame1.wait(timeout=2.0)
            frame_seq[0] += 1
            val = frame_seq[0]
            if val >= 2:
                got_frame2.set()
            return np.full((4, 4, 3), val, np.uint8)

    def _paced_sim_link(sim_dev: SimGlove, step_ms: float = 20.0) -> SimLink:
        """Keep SimController's link clock deterministic so OS preemption cannot spuriously trip LINK_TIMEOUT_MS."""
        clk = ManualClock(5_000_000_000)
        lnk = SimLink(sim_dev, clk)
        orig_req = lnk.request

        def _req(line: str, timeout_s=None) -> str:
            if line.startswith("P "):
                clk.advance_ms(step_ms)
            return orig_req(line, timeout_s=timeout_s)

        lnk.request = _req  # type: ignore[method-assign]
        return lnk

    sim = SimGlove(operator=None, execution_mode=True)
    glove = GloveClient(_paced_sim_link(sim))

    class InspectPolicy:
        def act(self, obs):
            frame = obs["frame"]
            val = None if frame is None else int(frame[0, 0, 0])
            seen_frame_vals.append(val)
            if val == 1:
                seen_frame1.set()
            if not cam_release.is_set():
                if not cam_in_read.is_set():
                    assert cam_in_read.wait(timeout=2.0), "blocking camera thread never started"
                steps_while_blocked[0] += 1
                # Hold the camera blocked for > 150 ms (> LINK_TIMEOUT_MS = 100 ms) and >= 8 control ticks!
                if steps_while_blocked[0] >= 8 and (time.monotonic() - block_start[0]) >= 0.15:
                    cam_release.set()
            return [0.0] * N

    runner = Runner(glove, InspectPolicy(), camera=SlowBlockingCamera(), hz=50.0, allow_execution=True)
    try:
        states = runner.run(0.75)
    finally:
        cam_release.set()
        seen_frame1.set()
    assert len(states) >= 12
    assert cam_tids and all(tid != main_tid for tid in cam_tids), "blocking camera must run off the control thread"
    assert steps_while_blocked[0] >= 8 and block_elapsed[0] >= 0.15
    assert got_frame2.is_set()
    assert 1 in seen_frame_vals and any(v is not None and v >= 2 for v in seen_frame_vals)
    assert sum(1 for s in sim.bus.servo if s.torque) == 0 and sim.controller.reason == "stop"
    assert not runner.camera_thread_alive

    # 2. Camera error on background thread propagates cleanly and releases all 13 joints.
    sim_err = SimGlove(operator=None, execution_mode=True)
    glove_err = GloveClient(_paced_sim_link(sim_err))
    fail_entered = threading.Event()

    class FailingCamera:
        blocking = True

        def read(self):
            fail_entered.set()
            raise RuntimeError("realsense disconnected")

    waited_err = [False]

    def _sleep_err(dt: float) -> None:
        if not waited_err[0]:
            waited_err[0] = True
            assert fail_entered.wait(timeout=2.0), "failing camera thread never entered read()"
        time.sleep(min(dt, 0.01))

    runner_err = Runner(
        glove_err,
        type("P", (), {"act": lambda _, obs: [0.0] * N})(),
        camera=FailingCamera(),
        hz=50.0,
        sleep=_sleep_err,
        allow_execution=True,
    )
    with pytest.raises(RuntimeError, match="realsense disconnected"):
        runner_err.run(1.0)
    assert sum(1 for s in sim_err.bus.servo if s.torque) == 0
    assert not runner_err.camera_thread_alive

    # 3. Hung camera thread: glove.stop() runs BEFORE join timeout, camera_thread_alive stays True, re-entry refused.
    monkeypatch.setattr(policy_mod, "CAMERA_JOIN_TIMEOUT_S", 0.05)
    hung_release = threading.Event()
    hung_entered = threading.Event()
    sim_hung = SimGlove(operator=None, execution_mode=True)
    glove_hung = GloveClient(_paced_sim_link(sim_hung))
    stop_at = [0.0]
    orig_stop = glove_hung.stop

    def tracked_stop():
        stop_at[0] = time.monotonic()
        return orig_stop()

    glove_hung.stop = tracked_stop

    class HungCamera:
        blocking = True

        def read(self):
            hung_entered.set()
            hung_release.wait(timeout=2.0)
            return None

    waited_hung = [False]

    def _sleep_hung(dt: float) -> None:
        if not waited_hung[0]:
            waited_hung[0] = True
            assert hung_entered.wait(timeout=2.0), "hung camera thread never entered read()"
        time.sleep(min(dt, 0.01))

    runner_hung = Runner(
        glove_hung,
        type("P", (), {"act": lambda _, obs: [0.0] * N})(),
        camera=HungCamera(),
        hz=50.0,
        sleep=_sleep_hung,
        allow_execution=True,
    )
    try:
        t0 = time.monotonic()
        with pytest.raises(RuntimeError, match="camera reader thread did not stop cleanly"):
            runner_hung.run(0.35)
        done_t = time.monotonic()
        assert hung_entered.is_set()
        assert runner_hung.camera_thread_alive
        assert sum(1 for s in sim_hung.bus.servo if s.torque) == 0
        # stop() must happen BEFORE the 50 ms join timeout!
        assert stop_at[0] > t0 and (done_t - stop_at[0]) >= 0.04
        with pytest.raises(RuntimeError, match="still running"):
            runner_hung.run(0.05)
    finally:
        hung_release.set()
        if runner_hung._cam_thread is not None:
            runner_hung._cam_thread.join(timeout=1.0)


def test_carbon_r6_2_main_run_wires_camera_and_tracker_with_cleanup_and_rejects_unused_flags(monkeypatch, tmp_path):
    """app.main run must wire --camera and --tracker into Runner with safe try/finally cleanup (including
    skipping concurrent camera.close() if the reader thread hung), and reject --camera/--tracker on other commands."""
    import threading

    import numpy as np

    import app.policy as policy_mod

    run_home = tmp_path / "home.json"
    run_home.write_text(json.dumps([2048] * N))

    # 1. --port with --camera --tracker opens both, passes them to Runner, and closes both cleanly (deterministic ManualClock).
    events: list[str] = []
    observed: list[tuple[bool, bool]] = []
    orig_glove_client = cli.GloveClient
    orig_runner = cli.Runner
    orig_time = cli.time
    run_clock, _, reg_run = _patch_cli_clock(monkeypatch, patch_sim_link=False)

    class FakePort:
        def __init__(self, port, baud=P.USB_BAUD, timeout_s=0.5):
            self.inner = reg_run(SimLink(SimGlove(None, execution_mode=True), run_clock))

        def request(self, line, timeout_s=None):
            return self.inner.request(line, timeout_s=timeout_s)

        def close(self):
            events.append("link.close")
            self.inner.close()

    class FakeCam:
        blocking = True

        def __init__(self):
            events.append("cam.open")

        def read(self):
            return np.ones((4, 4, 3), np.uint8)

        def close(self):
            events.append("cam.close")

    class FakeTrk:
        def __init__(self):
            events.append("trk.open")

        def read(self):
            return (0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0)

        def close(self):
            events.append("trk.close")

    class SpyPolicy:
        def act(self, obs):
            observed.append((obs["frame"] is not None, obs["pose"] is not None))
            return [0.0] * N

    monkeypatch.setattr(cli, "SerialLink", FakePort)
    monkeypatch.setattr(cli, "RealSenseCamera", FakeCam)
    monkeypatch.setattr(cli, "ViveTracker", FakeTrk)
    monkeypatch.setattr(cli, "load_policy", lambda _spec: SpyPolicy())

    assert cli.main(["run", "fake:policy", "--port", "p", "--home", str(run_home), "--execution", "--camera", "--tracker", "--seconds", "0.12"]) == 0
    assert "cam.open" in events and "trk.open" in events
    assert "cam.close" in events and "trk.close" in events and "link.close" in events
    assert any(has_frame and has_pose for has_frame, has_pose in observed)

    # 2. If ViveTracker init fails after RealSenseCamera opened, camera.close() still runs and tracker error propagates.
    events.clear()

    class BrokenTrk:
        def __init__(self):
            raise RuntimeError("no tracker attached")

    monkeypatch.setattr(cli, "ViveTracker", BrokenTrk)
    with pytest.raises(RuntimeError, match="no tracker attached"):
        cli.main(["run", "fake:policy", "--port", "p", "--home", str(run_home), "--execution", "--camera", "--tracker", "--seconds", "0.1"])
    assert events == ["cam.open", "cam.close", "link.close"]

    # 3. If camera reader thread hangs past join timeout, main.py skips concurrent camera.close() but still closes tracker & link.
    #    Keep Runner on real time.monotonic_ns so async_cam spawns the real thread, while giving the simulated glove its
    #    own ManualClock so OS preemption cannot trip SimController's 100 ms link timeout before join() runs.
    import functools

    events.clear()
    monkeypatch.setattr(policy_mod, "CAMERA_JOIN_TIMEOUT_S", 0.05)
    monkeypatch.setattr(cli, "GloveClient", orig_glove_client)
    monkeypatch.setattr(cli, "time", orig_time)
    hung_release = threading.Event()
    hung_entered = threading.Event()
    waited_run_hung = [False]

    def _hung_run_sleep(dt: float) -> None:
        if not waited_run_hung[0]:
            waited_run_hung[0] = True
            assert hung_entered.wait(timeout=2.0), "CLI hung camera thread never entered read()"
        orig_time.sleep(min(dt, 0.01))

    monkeypatch.setattr(cli, "Runner", functools.partial(orig_runner, sleep=_hung_run_sleep))

    class HungFakePort:
        def __init__(self, port, baud=P.USB_BAUD, timeout_s=0.5):
            self._clock = ManualClock(5_000_000_000)
            self.inner = SimLink(SimGlove(None, execution_mode=True), self._clock)

        def request(self, line, timeout_s=None):
            if line.startswith("P "):
                self._clock.advance_ms(20)
            return self.inner.request(line, timeout_s=timeout_s)

        def close(self):
            events.append("link.close")
            self.inner.close()

    class HungFakeCam(FakeCam):
        def read(self):
            hung_entered.set()
            hung_release.wait(timeout=2.0)
            return None

    monkeypatch.setattr(cli, "SerialLink", HungFakePort)
    monkeypatch.setattr(cli, "RealSenseCamera", HungFakeCam)
    monkeypatch.setattr(cli, "ViveTracker", FakeTrk)
    try:
        with pytest.raises(RuntimeError, match="camera reader thread did not stop cleanly"):
            cli.main(["run", "fake:policy", "--port", "p", "--home", str(run_home), "--execution", "--camera", "--tracker", "--seconds", "0.35"])
        assert hung_entered.is_set()
    finally:
        hung_release.set()
    monkeypatch.setattr(cli, "Runner", orig_runner)
    assert "cam.close" not in events
    assert "trk.close" in events and "link.close" in events

    # 4. --sim --camera --tracker wires SimCamera and SimTracker so policy observes frame + pose (deterministic ManualClock).
    _patch_cli_clock(monkeypatch)
    sim_obs: list[tuple[tuple | None, tuple | None]] = []

    class SimSpyPolicy:
        def act(self, obs):
            sim_obs.append((None if obs["frame"] is None else obs["frame"].shape, None if obs["pose"] is None else obs["pose"].shape))
            return [0.0] * N

    monkeypatch.setattr(cli, "load_policy", lambda _spec: SimSpyPolicy())
    assert cli.main(["run", "fake:policy", "--sim", "--execution", "--camera", "--tracker", "--seconds", "0.1"]) == 0
    assert sim_obs and all(f_shape == (48, 64, 3) and p_shape == (7,) for f_shape, p_shape in sim_obs)

    # 5. Commands that do not use --camera / --tracker reject them cleanly instead of silently ignoring.
    for argv in (
        ["info", "--sim", "--camera"],
        ["info", "--sim", "--tracker"],
        ["teleop", "--sim", "--camera", "--seconds", "0.1"],
        ["hold", "index_pip=50", "--sim", "--tracker", "--seconds", "0.1"],
    ):
        with pytest.raises(SystemExit):
            cli.main(argv)


# --- Council R7 fixes: OPUS-R7-1 (hermetic --clean --build-path OpenRB-150 warning gate) ---------------
def test_opus_r7_1_openrb_warning_gate_is_hermetic_against_build_cache(tmp_path):
    """The OpenRB-150 zero-warnings gate must pass --clean and a private --build-path so cached .o files
    (from a prior test run or a default-warning-level README compile) can never hide a warning.
    Also isolates ARDUINO_BUILD_CACHE_PATH under tmp_path so pytest never leaks sketches/<md5> into OS caches."""
    import os
    import shutil
    import subprocess

    import tests.test_firmware as tfw

    cli_bin = shutil.which("arduino-cli")
    if not cli_bin:
        pytest.skip("arduino-cli not installed")
    cores = subprocess.run([cli_bin, "core", "list"], capture_output=True, text=True, timeout=120).stdout
    if "OpenRB-150" not in cores:
        pytest.skip("OpenRB-150 board package not installed")

    fw_copy = tmp_path / "firmware"
    shutil.copytree(tfw.FW, fw_copy)
    # CARBON-R38-3: normalize user write bits on the scratch copy so the test stays hermetic from chmod a-w checkouts.
    fw_copy.chmod(0o700)
    for item in fw_copy.rglob("*"):
        if not item.is_symlink():
            item.chmod(0o700 if item.is_dir() else 0o600)
    ctrl_cpp = fw_copy / "src" / "controller.cpp"
    src = ctrl_cpp.read_text()
    marker = "bool Controller::begin(uint32_t now_ms) {"
    assert marker in src
    ctrl_cpp.write_text(src.replace(marker, marker + "\n  int unused_probe_variable = 3;", 1))

    build_dir = tmp_path / "build"
    out_dir = tmp_path / "out"
    cache_dir = tmp_path / "arduino_cache"
    cache_env = {**os.environ, "ARDUINO_BUILD_CACHE_PATH": str(cache_dir)}
    cmd = tfw._openrb_compile_cmd(cli_bin, fw_copy, build_dir, out_dir)
    assert "--clean" in cmd and "--build-path" in cmd

    # Run 1 and back-to-back Run 2 against the same build/out paths must BOTH report the warning.
    for run_idx in (1, 2):
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env=cache_env)
        combined = r.stdout + r.stderr
        assert r.returncode == 0, combined[-2000:]
        assert "unused_probe_variable" in combined and "warning:" in combined.lower(), f"run {run_idx} missed warning:\n{combined[-2000:]}"

    # Warming arduino-cli's cache (isolated under tmp_path) via README's default-warning build must NOT defeat Run 3.
    readme_build = subprocess.run(
        [cli_bin, "compile", "-b", tfw.FQBN, "--output-dir", str(tmp_path / "readme_out"), str(fw_copy)],
        capture_output=True, text=True, timeout=900, env=cache_env,
    )
    assert readme_build.returncode == 0, (readme_build.stdout + readme_build.stderr)[-2000:]
    assert (cache_dir / "sketches").is_dir()
    r3 = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env=cache_env)
    combined3 = r3.stdout + r3.stderr
    assert r3.returncode == 0, combined3[-2000:]
    assert "unused_probe_variable" in combined3 and "warning:" in combined3.lower(), f"run 3 missed warning:\n{combined3[-2000:]}"


# --- Council R7/R8 fixes: OPUS-R7-2 & OPUS-R8-1 (S-line fresh flag, transient tolerance, sustained-outage abort) ---
def test_opus_r7_2_recorder_aborts_immediately_on_subsecond_servo_bus_outage():
    """A sustained sub-second servo-bus outage (>= 3 ticks, matching firmware BUS_ERROR_LIMIT) strictly between
    once-a-second boundaries (e.g. 0.3-0.8 s, 1.2-1.95 s, or 0.45-0.49 s) must surface fresh=0 on the S state line
    and cause Recorder to raise GloveError without storing any frozen joint angles."""
    from app.recorder import MAX_CONSECUTIVE_STALE, Recorder

    for outage_start, outage_end in ((0.3, 0.8), (1.2, 1.95), (0.45, 0.49)):
        clock, sim, link, glove = _rig(cli.demo_operator)
        start_ns = clock()

        def sleep_with_outage(s: float, lo: float = outage_start, hi: float = outage_end) -> None:
            clock.advance_ms(max(s, 0.001) * 1000)
            elapsed_s = (clock() - start_ns) / 1e9
            sim.bus.power = not (lo <= elapsed_s < hi)
            link.poll()

        rec = Recorder(glove, clock=clock, sleep=sleep_with_outage)
        with pytest.raises(GloveError, match="bus|stale"):
            rec.record(2.0)
        # Must abort at the outage without storing any frozen samples during the outage window.
        assert all((r[0] - start_ns) / 1e9 < outage_start + 0.015 for r in rec.joint)

    # Direct SimController & GloveClient S-line fresh flag parity: 1..2 stale ticks are skipped without storing,
    # and the MAX_CONSECUTIVE_STALE-th (3rd) consecutive stale sample aborts with GloveError.
    clock2, sim2, link2, glove2 = _rig(cli.demo_operator)
    s_ok = glove2.heartbeat()
    assert s_ok.fresh is True
    sim2.bus.power = False
    clock2.advance_ms(P.CONTROL_PERIOD_MS)
    link2.poll()
    s_stale = glove2.heartbeat()
    assert s_stale.fresh is False
    rec_direct = Recorder(glove2, clock=clock2, sleep=lambda s: (clock2.advance_ms(max(s, 0.001) * 1000), link2.poll()))
    for _ in range(MAX_CONSECUTIVE_STALE - 1):
        rec_direct.sample_joints()
        assert rec_direct.joint == []
        clock2.advance_ms(P.CONTROL_PERIOD_MS)
        link2.poll()
    with pytest.raises(GloveError, match="bus|stale"):
        rec_direct.sample_joints()
    assert rec_direct.joint == []
    sim2.bus.power = True
    clock2.advance_ms(P.CONTROL_PERIOD_MS)
    link2.poll()
    assert glove2.heartbeat().fresh is True


def test_opus_r8_1_recorder_tolerates_transient_read_glitches(tmp_path, monkeypatch):
    """OPUS-R8-1: 1 or 2 transient failed servo reads (within firmware BUS_ERROR_LIMIT=3) must skip stale ticks
    without storing frozen angles and complete the recording, including via `record --sim`."""
    import numpy as np

    from app.recorder import Recorder

    for fail_count in (1, 2):
        clock, sim, link, glove = _rig(cli.demo_operator)
        injected = [False]
        start_ns = clock()

        def sleep_with_glitch(s: float, n: int = fail_count) -> None:
            clock.advance_ms(max(s, 0.001) * 1000)
            elapsed_s = (clock() - start_ns) / 1e9
            if not injected[0] and elapsed_s >= 1.0:
                sim.bus.fail_reads = n
                injected[0] = True
            link.poll()

        rec = Recorder(glove, clock=clock, sleep=sleep_with_glitch)
        rec.record(2.0)
        assert len(rec.joint) == 200 - fail_count, (fail_count, len(rec.joint))
        ts = np.array([r[0] for r in rec.joint], dtype=np.int64)
        gaps_ms = np.diff(ts) / 1e6
        expected_gap_ms = (fail_count + 1) * P.CONTROL_PERIOD_MS
        assert np.count_nonzero(np.isclose(gaps_ms, expected_gap_ms, atol=0.5)) == 1
        assert np.all(gaps_ms <= expected_gap_ms + 0.5)

    # CLI `record --sim --seconds 1` with 1 transient failed read mid-recording still writes the .npz file
    # deterministically under ManualClock (OPUS-R29-1: zero real-clock flake under CPU load).
    import functools

    cli_clock, cli_sim, cli_link, _ = _rig(cli.demo_operator)

    def _cli_sleep(s: float) -> None:
        cli_clock.advance_ms(max(s, 0.001) * 1000)
        cli_link.poll()

    orig_sample = Recorder.sample_joints
    count = [0]

    def _inject_once(self):
        count[0] += 1
        if count[0] == 30:
            cli_sim.bus.fail_reads = 1
        return orig_sample(self)

    monkeypatch.setattr(cli, "SimLink", lambda *_a, _l=cli_link, **_kw: _l)
    monkeypatch.setattr(cli, "GloveClient", functools.partial(cli.GloveClient, clock=cli_clock))
    monkeypatch.setattr(cli, "Recorder", functools.partial(Recorder, clock=cli_clock, sleep=_cli_sleep))
    monkeypatch.setattr(Recorder, "sample_joints", _inject_once)
    out = tmp_path / "transient.npz"
    assert cli.main(["record", str(out), "--sim", "--seconds", "1.0"]) == 0
    assert out.exists()
    assert count[0] >= 100
    with np.load(out) as d:
        assert len(d["t_joint"]) == 99, len(d["t_joint"])
        cli_gaps_ms = np.diff(d["t_joint"]) / 1e6
        assert np.all(cli_gaps_ms > 0)
        assert np.count_nonzero(np.isclose(cli_gaps_ms, 2 * P.CONTROL_PERIOD_MS, atol=0.5)) == 1
        assert np.all(cli_gaps_ms <= 2 * P.CONTROL_PERIOD_MS + 0.5)


# --- Council R7 fixes: OPUS-R7-3 (record --sim honors --camera and --tracker flags like run) -----------
def test_opus_r7_3_record_sim_honors_camera_and_tracker_flags(tmp_path, monkeypatch):
    """record --sim must honor --camera and --tracker exactly as run --sim and the CLI help specify:
    no flags -> joint-only (0 frames, 0 poses); --camera -> frames only; --tracker -> poses only;
    --camera --tracker -> both."""
    import numpy as np

    _patch_cli_clock(monkeypatch)

    joints_only = tmp_path / "joints.npz"
    assert cli.main(["record", str(joints_only), "--sim", "--seconds", "0.2"]) == 0
    with np.load(joints_only) as d:
        assert len(d["t_joint"]) > 0
        assert d["frames"].shape == (0, 0, 0, 3) and len(d["t_camera"]) == 0
        assert d["pose"].shape == (0, 7) and len(d["t_tracker"]) == 0

    cam_only = tmp_path / "cam.npz"
    assert cli.main(["record", str(cam_only), "--sim", "--camera", "--seconds", "0.2"]) == 0
    with np.load(cam_only) as d:
        assert len(d["t_camera"]) > 0 and d["frames"].shape[1:] == (48, 64, 3)
        assert d["pose"].shape == (0, 7) and len(d["t_tracker"]) == 0

    trk_only = tmp_path / "trk.npz"
    assert cli.main(["record", str(trk_only), "--sim", "--tracker", "--seconds", "0.2"]) == 0
    with np.load(trk_only) as d:
        assert d["frames"].shape == (0, 0, 0, 3) and len(d["t_camera"]) == 0
        assert len(d["t_tracker"]) > 0 and d["pose"].shape[1:] == (7,)

    both = tmp_path / "both.npz"
    assert cli.main(["record", str(both), "--sim", "--camera", "--tracker", "--seconds", "0.2"]) == 0
    with np.load(both) as d:
        assert len(d["t_camera"]) > 0 and d["frames"].shape[1:] == (48, 64, 3)
        assert len(d["t_tracker"]) > 0 and d["pose"].shape[1:] == (7,)


# --- Council R8 fixes: CARBON-R8-1 (ReplyTx mid-line poison marker & SerialLink/GloveClient hardening) ---
def test_carbon_r8_1_mid_line_dropped_replies_poisoned_and_rejected_end_to_end(tmp_path, monkeypatch):
    """End-to-end C++ (Controller + ReplyTx under ASan+UBSan) -> Python (SerialLink + GloveClient):
    mid-line dropped S, Z, Q, L, and OK (X) replies must emit '\\x00\\r\\n' and raise LinkError,
    while a standalone post-drain '\\x00\\r\\n' separator is skipped so recovery Q/X succeeds."""
    import subprocess
    from pathlib import Path

    import serial

    from app.link import LinkError, SerialLink
    from tests.test_firmware import CXX, FW, HOST_CXX_FLAGS, _sanitizer_flags

    if not CXX:
        pytest.skip("no host C++ compiler")

    probe = tmp_path / "reply_tx_poison_probe.cpp"
    probe.write_text(
        '#include <stdio.h>\n'
        '#include <string.h>\n'
        '#include "fake_bus.hpp"\n'
        '#include "src/serial_tx.hpp"\n'
        'struct Sink {\n'
        '  uint8_t wire[4096];\n'
        '  size_t len = 0;\n'
        '  bool busy = false;\n'
        '  int availableForWrite() const { return busy ? 0 : 63; }\n'
        '  size_t write(const uint8_t *d, size_t n) {\n'
        '    if (busy || n == 0 || n > 63) return 0;\n'
        '    for (size_t i = 0; i < n && len < sizeof wire; ++i) wire[len++] = d[i];\n'
        '    busy = true;\n'
        '    return n;\n'
        '  }\n'
        '};\n'
        'static void advance_head(glove1::ReplyTx &tx, Sink &s, size_t target) {\n'
        '  char pad[64];\n'
        '  size_t sent = 0;\n'
        '  while (sent < target) {\n'
        '    size_t rem = target - sent;\n'
        '    size_t lb = rem >= 63 ? 63 : rem;\n'
        '    if (lb < 2) { lb = 63; target += glove1::ReplyTx::CAPACITY; }\n'
        '    memset(pad, \'p\', lb - 2);\n'
        '    pad[lb - 2] = 0;\n'
        '    tx.send_line(pad, 1000);\n'
        '    while (tx.pending()) { tx.pump(s, 1000); s.busy = false; }\n'
        '    sent += lb;\n'
        '  }\n'
        '  s.len = 0;\n'
        '}\n'
        'static void dump_case(const char *tag, const char *payload, size_t head, int chunks_before_stall) {\n'
        '  glove1::ReplyTx tx;\n'
        '  Sink s;\n'
        '  advance_head(tx, s, head);\n'
        '  tx.send_line(payload, 1000);\n'
        '  for (int i = 0; i < chunks_before_stall; ++i) { tx.pump(s, 1000 + (uint32_t)i); if (i + 1 < chunks_before_stall) s.busy = false; }\n'
        '  tx.pump(s, 1000 + (uint32_t)chunks_before_stall + glove1::ReplyTx::STALL_TIMEOUT_MS);\n'
        '  s.busy = false;\n'
        '  tx.pump(s, 1070);\n'
        '  printf("%s|", tag);\n'
        '  for (size_t i = 0; i < s.len; ++i) printf("%02x", (unsigned)s.wire[i]);\n'
        '  printf("\\n");\n'
        '}\n'
        'int main() {\n'
        '  FakeBus bus;\n'
        '  glove1::Controller c(bus, false);\n'
        '  char reply[512];\n'
        '  c.begin(1000);\n'
        '  c.handle("E", 1000, reply, sizeof reply);\n'
        '  for (int j = 0; j < NUM_JOINTS; ++j) bus.servo[j].position = glove1::HOME_COUNTS - JOINTS[j].sign * (j < 7 ? 200 : 50);\n'
        '  char t_cmd[256] = "T";\n'
        '  for (int j = 0; j < NUM_JOINTS; ++j) strcat(t_cmd, j == 0 ? " 100.0" : (j == 1 ? " 10.0" : (j == NUM_JOINTS - 1 ? " -155.0" : " 0.0")));\n'
        '  c.handle(t_cmd, 1000, reply, sizeof reply);\n'
        '  c.tick(1010);\n'
        '  bus.advance(CONTROL_PERIOD_MS);\n'
        '  c.tick(1020);\n'
        '  c.handle("H", 1020, reply, sizeof reply);\n'
        '  dump_case("S", reply, 0, 2);  // 126 B prefix ending in " -15" (true G13 is -155)\n'
        '  c.handle("X", 1010, reply, sizeof reply);\n'
        '  dump_case("X", reply, glove1::ReplyTx::CAPACITY - 2, 1);  // "OK" before "\\r\\n"\n'
        '  char z_cmd[256] = "Z";\n'
        '  for (int j = 0; j < NUM_JOINTS; ++j) strcat(z_cmd, " 2348");\n'
        '  c.handle(z_cmd, 1010, reply, sizeof reply);\n'
        '  dump_case("Z", reply, glove1::ReplyTx::CAPACITY - 66, 2);  // truncated at " 234"\n'
        '  c.handle("Q", 1010, reply, sizeof reply);\n'
        '  dump_case("Q", reply, glove1::ReplyTx::CAPACITY - 56, 1);  // truncated right before " read_us=0"\n'
        '  c.handle("L", 1010, reply, sizeof reply);\n'
        '  dump_case("L", reply, glove1::ReplyTx::CAPACITY - 48, 1);  // truncated after 2 joints\n'
        '  return 0;\n'
        '}\n'
    )

    exe = tmp_path / "reply_tx_poison_probe"
    root = Path(__file__).resolve().parents[1]
    comp = subprocess.run(
        [CXX, *HOST_CXX_FLAGS, *_sanitizer_flags(), "-I", str(FW), "-I", str(root / "tests"),
         str(FW / "src" / "controller.cpp"), str(probe), "-o", str(exe)],
        capture_output=True, text=True, timeout=120,
    )
    assert comp.returncode == 0, comp.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0 and run.stderr.strip() == "", run.stdout + run.stderr
    wire_by_tag = {tag: bytes.fromhex(hx) for tag, hx in (row.split("|", 1) for row in run.stdout.splitlines())}
    assert set(wire_by_tag) == {"S", "X", "Z", "Q", "L"}
    for tag, raw in wire_by_tag.items():
        assert raw.endswith(b"\x00\r\n"), (tag, raw)
    # Pin exact silent-forgery cut points before the NUL+CR/LF poison marker (CARBON-R8-1).
    assert wire_by_tag["S"][:-3].endswith(b" -15"), wire_by_tag["S"]
    assert wire_by_tag["X"][:-3] == b"OK", wire_by_tag["X"]
    assert wire_by_tag["Z"][:-3].endswith(b" 234"), wire_by_tag["Z"]
    assert b"read_us" not in wire_by_tag["Q"] and wire_by_tag["Q"][:-3].endswith(b"bus=ok"), wire_by_tag["Q"]
    assert wire_by_tag["L"][:-3].count(b"=") == 2, wire_by_tag["L"]

    class WireFeedPort:
        def __init__(self, port, baud, timeout=None, write_timeout=None) -> None:
            self.timeout = timeout
            self.write_timeout = write_timeout
            self.lines: list[bytes] = []
            self._sync: list[bytes] = []

        def reset_input_buffer(self) -> None:
            pass

        def reset_output_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            self._sync.extend(_sync_replies(data))
            return len(data)

        def readline(self) -> bytes:
            if self._sync:
                return self._sync.pop(0)
            return self.lines.pop(0) if self.lines else b""

        def close(self) -> None:
            pass

    monkeypatch.setattr(serial, "Serial", WireFeedPort)
    link = SerialLink("/dev/fake", timeout_s=0.2)
    glove = GloveClient(link)

    for tag, call in (
        ("S", glove.heartbeat),
        ("X", glove.stop),
        ("Z", glove.set_home),
        ("Q", glove.query),
        ("L", glove.limits),
    ):
        link._port.lines = wire_by_tag[tag].splitlines(keepends=True)
        with pytest.raises(LinkError, match="aborted mid-line"):
            call()

    # Post-drain standalone poison separator b"\x00\r\n" is skipped cleanly so recovery Q and X succeed.
    link._port.lines = [b"\x00\r\n", b"OK en=1 reason=none mode=worn cap_ma=155 age_ms=5 bus=ok read_us=3130 bus_err=0 homed=1\r\n"]
    assert glove.query()["en"] == "1"
    link._port.lines = [b"\x00\r\n", b"OK\r\n"]
    glove.stop()


def test_carbon_r8_1_client_and_link_reject_poison_newlines_and_truncated_replies(monkeypatch):
    """Defense-in-depth: SerialLink rejects embedded CR/LF and poisoned flush ERRs; GloveClient rejects
    embedded NUL, non-exact X replies, truncated V/Q/L/Z replies, and out-of-trim Z counts."""
    import serial

    from app.link import LinkError, SerialLink

    class SpyPort:
        def __init__(self, port, baud, timeout=None, write_timeout=None) -> None:
            self.timeout = timeout
            self.write_timeout = write_timeout
            self.writes: list[bytes] = []
            self.replies: list[bytes] = []

        def reset_input_buffer(self) -> None:
            pass

        def reset_output_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            self.writes.append(bytes(data))
            return len(data)

        def readline(self) -> bytes:
            return self.replies.pop(0) if self.replies else b""

        def close(self) -> None:
            pass

    monkeypatch.setattr(serial, "Serial", SpyPort)
    link = SerialLink("/dev/fake", timeout_s=0.2)

    # 1. SerialLink.request rejects embedded \r or \n with ValueError before touching the serial port.
    assert link._dirty_tx  # starts dirty on port open (DF-2)
    for bad_req in ("H\nE", "H\rE", "X\n", "\r"):
        with pytest.raises(ValueError, match="CR|LF"):
            link.request(bad_req)
    assert link._port.writes == [] and link._dirty_tx

    # 2. _flush_dirty_tx() skips standalone b"\x00\r\n" and rejects poisoned aborted sync lines until clean V <seq> arrives.
    link._dirty_tx = True
    next_seq = link._sync_seq + 1
    v_ok = f"OK glove1 0.1.0 XL330-M077-T worn cap_ma={P.WORN_CURRENT_CAP_MA} {next_seq}".encode("ascii")
    link._port.replies = [b"\x00\r\n", b"ERR bad byte in line\r\n", v_ok + b"\x00\r\n", v_ok + b"\r\n", b"OK\r\n"]
    assert link.request("X") == "OK"
    link._dirty_tx = True
    next_seq2 = link._sync_seq + 1
    v_ok2 = f"OK glove1 0.1.0 XL330-M077-T worn cap_ma={P.WORN_CURRENT_CAP_MA} {next_seq2}".encode("ascii")
    link._port.replies = [v_ok2 + b"\x00\r\n"]
    with pytest.raises(LinkError, match="dirty-TX flush"):
        link.request("X")
    link._dirty_tx = False

    # 3. GloveClient._request rejects NUL in reply even over a non-SerialLink transport.
    for cmd, call in (
        ("H", lambda c: c.heartbeat()),
        ("X", lambda c: c.stop()),
        ("Q", lambda c: c.query()),
        ("L", lambda c: c.limits()),
        ("Z", lambda c: c.set_home()),
        ("V", lambda c: c.version()),
    ):
        with pytest.raises(GloveError, match="aborted"):
            call(GloveClient(_CannedLink({cmd: "OK\x00"})))

    # 4. GloveClient.stop() requires exact "OK" (rejects stale OK <...> prefixes from V/Q/L/Z or "OKAY").
    for bad_x in (
        "OK glove1 0.1.0 XL330-M077-T worn cap_ma=155",
        "OK en=0 reason=boot mode=worn cap_ma=155 age_ms=0 bus=ok read_us=0 bus_err=0",
        "OK 2048 " + " ".join(["2048"] * (N - 1)),
        "OKAY",
    ):
        with pytest.raises(GloveError):
            GloveClient(_CannedLink({"X": bad_x})).stop()
    GloveClient(_CannedLink({"X": "OK"})).stop()

    # 5. GloveClient.limits() rejects truncated L replies (fewer than N joints).
    for bad_l in ("OK", "OK index_abd=-16.00:19.00 index_mcp=-50.00:40.00"):
        with pytest.raises(GloveError):
            GloveClient(_CannedLink({"L": bad_l})).limits()

    # 6. GloveClient.query() rejects missing required keys, empty values, or malformed field domains.
    for bad_q in (
        "OK en=0 reason=fault mode=worn cap_ma=155 age_ms=1000000 bus=ok",  # missing read_us & bus_err
        "OK en=0 reason=fault mode=worn cap_ma=155 age_ms=1000000 bus=ok read_us=0",  # missing bus_err (CARBON-R11-3)
        "OK en=0 reason=fault mode=worn cap_ma=155 age_ms=1000000 bus=ok read_us= bus_err=0",  # empty val
        "OK en=0 reason=fault mode=worn cap_ma=155 age_ms=1000000 bus=o read_us=0 bus_err=0",  # truncated bus
        "OK en=2 reason=fault mode=worn cap_ma=155 age_ms=1000000 bus=ok read_us=0 bus_err=0",  # invalid en
        "OK en=0 reason=fault mode=wor cap_ma=155 age_ms=1000000 bus=ok read_us=0 bus_err=0",  # truncated mode
        "OK en=0 reason=fault mode=worn cap_ma=155 age_ms=1000000 bus=ok read_us=abc bus_err=0",  # bad int
        "OK en=0 reason=fault mode=worn cap_ma=155 age_ms=1000000 bus=ok read_us=0 bus_err=abc",  # bad bus_err
    ):
        with pytest.raises(GloveError):
            GloveClient(_CannedLink({"Q": bad_q})).query()

    # 7. GloveClient.version() rejects truncated V replies.
    for bad_v in (
        "OK",
        "OK glove1 0.1.0 XL330-M077-T",
        "OK glove1 0.1.0 XL330-M077-T wor cap_ma=155",
        "OK glove1 0.1.0 XL330-M077-T worn cap_ma=",
    ):
        with pytest.raises(GloveError):
            GloveClient(_CannedLink({"V": bad_v})).version()

    # 8. GloveClient.set_home() rejects truncated Z count (234 outside trim limit 1479..2617) or wrong count length.
    for bad_z in (
        "OK " + " ".join(["2348"] * (N - 1) + ["234"]),
        "OK " + " ".join(["2348"] * (N - 1)),
    ):
        with pytest.raises(GloveError):
            GloveClient(_CannedLink({"Z": bad_z})).set_home()


# --- Council R8 fixes: CARBON-R8-4 (Bridge.__init__ validation & ViveTracker init/close/read guards) ---
def test_carbon_r8_4_bridge_validates_gain_and_tol_and_vive_tracker_guards_lifecycle(monkeypatch):
    """Bridge.__init__ must reject negative/non-finite feedback_gain or start_tol_deg with ValueError,
    and ViveTracker must close OpenVR on any __init__ exception and return None from read() after close()."""
    import sys
    import types

    from app.recorder import ViveTracker
    from app.teleop import Bridge, Hand1, SimHand1

    clock, _, _, glove = _rig(lambda _t: {})
    hand1 = Hand1(SimHand1(lambda: clock() // 1_000_000))

    # 1. Bridge.__init__ rejects negative / NaN / inf feedback_gain and start_tol_deg; accepts 0.0.
    for bad in (-1.0, -1e-9, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="feedback_gain"):
            Bridge(glove, hand1, feedback_gain=bad)
        with pytest.raises(ValueError, match="start_tol_deg"):
            Bridge(glove, hand1, start_tol_deg=bad)
    ok_bridge = Bridge(glove, hand1, feedback_gain=0.0, start_tol_deg=0.0)
    assert ok_bridge.gain == 0.0 and ok_bridge.start_tol_deg == 0.0

    # 2. ViveTracker.__init__ calls shutdown() on enumeration error or KeyboardInterrupt (even if shutdown() raises),
    #    without masking the primary exception; ViveTracker.read() returns None after close().
    for exc_cls, shutdown_raises in [(RuntimeError, False), (KeyboardInterrupt, False), (RuntimeError, True)]:
        shutdowns: list[int] = []

        class FailingEnumVR:
            def getTrackedDeviceClass(self, _idx, _exc_cls=exc_cls):
                raise _exc_cls("SteamVR enumeration failed")

        def spy_shutdown(_raises=shutdown_raises, _calls=shutdowns):
            _calls.append(1)
            if _raises:
                raise OSError("openvr shutdown error")

        ov = types.SimpleNamespace(
            VRApplication_Other=0,
            TrackingUniverseStanding=1,
            k_unMaxTrackedDeviceCount=4,
            TrackedDeviceClass_GenericTracker=3,
            init=lambda _mode, _vr=FailingEnumVR: _vr(),
            shutdown=spy_shutdown,
        )
        monkeypatch.setitem(sys.modules, "openvr", ov)
        with pytest.raises(exc_cls, match="SteamVR enumeration failed"):
            ViveTracker()
        assert shutdowns == [1]

    # Post-close read() returns None instead of raising AttributeError.
    post_shutdowns: list[int] = []

    class GoodVR:
        def getTrackedDeviceClass(self, idx):
            return 3 if idx == 0 else 0

        def getDeviceToAbsoluteTrackingPose(self, *_a):
            raise AssertionError("must not query OpenVR after close()")

    ov_ok = types.SimpleNamespace(
        VRApplication_Other=0,
        TrackingUniverseStanding=1,
        k_unMaxTrackedDeviceCount=4,
        TrackedDeviceClass_GenericTracker=3,
        init=lambda _mode: GoodVR(),
        shutdown=lambda: post_shutdowns.append(1),
    )
    monkeypatch.setitem(sys.modules, "openvr", ov_ok)
    tracker = ViveTracker()
    tracker.close()
    assert tracker.read() is None
    assert post_shutdowns == [1]



def test_carbon_r9_1_bare_z_refuses_without_polling_when_torque_off_unconfirmed() -> None:
    """CARBON-R9-1: while any servo has an unconfirmed torque-off pending, bare Z must refuse
    with 'ERR home: servo bus down' without issuing bus.read() (which would reset the XL330
    Bus Watchdog and capture home on a still-driving joint while Q reports bus=down)."""
    from app.sim import HOME_COUNTS

    clock, sg, link, _glove = _rig(None)
    now_ms = lambda: clock() // 1_000_000  # noqa: E731
    ok, _ = sg.controller.handle("E", now_ms())
    assert ok
    ok, _ = sg.controller.handle("T " + " ".join(["100"] * len(P.JOINTS)), now_ms())
    assert ok
    for _ in range(2):
        clock.advance_ms(P.CONTROL_PERIOD_MS)
        link.poll()

    sg.bus.deaf = 5
    sg.bus.deaf_writes = 100000
    sg.bus.fail_frames = 1
    ok, rep = sg.controller.handle("X", now_ms())
    assert ok and rep == "OK"
    assert sg.bus.servo[5].driving() and sg.bus.servo[5].goal == 100

    clock.advance_ms(P.CONTROL_PERIOD_MS)
    link.poll()
    ok, q_rep = sg.controller.handle("Q", now_ms())
    assert ok and "bus=down" in q_rep

    zeros_before = list(sg.controller.zero)
    sg.bus.servo[5].position = HOME_COUNTS + 40
    # Repeated bare Z attempts every 40 ms must refuse, leave zero unchanged, and never reset quiet_ms.
    for _ in range(3):
        ok, z_rep = sg.controller.handle("Z", now_ms())
        assert not ok and z_rep == "ERR home: servo bus down"
        assert sg.controller.zero == zeros_before
        ok_q, q_z = sg.controller.handle("Z ?", now_ms())
        assert ok_q and q_z.startswith("OK ")
        for _ in range(4):
            clock.advance_ms(P.CONTROL_PERIOD_MS)
            link.poll()

    assert not sg.bus.servo[5].driving(), (
        f"servo 5 stayed driving past {P.SERVO_BUS_WATCHDOG_MS} ms watchdog during bare Z attempts"
    )
    # Explicit Z <13 counts> still works without polling when hub/bus is down.
    explicit = " ".join(str(HOME_COUNTS + 1) for _ in P.JOINTS)
    ok, z_set = sg.controller.handle(f"Z {explicit}", now_ms())
    assert ok and z_set == f"OK {explicit}"


def test_neon_r9_1_and_carbon_r9_2_recorder_stale_reset_empty_episode_and_seconds_validation(
    tmp_path,
) -> None:
    """NEON-R9-1 & CARBON-R9-2:
    - Recorder.record() resets stale-tick tracking on startup & confirmed bus=ok tail so stale
      counts never bleed across recordings or confirmed recovery.
    - Short record(seconds) encountering 1..2 transient misses still captures >= 1 fresh joint
      sample (so saved .npz always loads in ReplayPolicy) or raises if the bus stays down.
    - Recorder.record(seconds) and Runner.run(seconds) reject bool/non-finite/<=0 durations
      before energizing servo torque."""
    from app.policy import ReplayPolicy, Runner
    from app.recorder import Recorder

    clock, sg, link, glove = _rig(cli.demo_operator)
    rec = Recorder(glove, clock=clock, sleep=lambda s: (clock.advance_ms(max(s, 0.001) * 1000), link.poll()))

    # 1) Programmatic seconds validation on both Recorder.record and Runner.run (zero torque on failure).
    class ZeroPolicy:
        def act(self, _obs):
            return [0.0] * len(P.JOINTS)

    runner = Runner(glove, ZeroPolicy(), clock=clock, sleep=lambda s: (clock.advance_ms(max(s, 0.001) * 1000), link.poll()))
    for bad in (0.0, -1.0, float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(ValueError, match="seconds"):
            rec.record(bad)
        with pytest.raises(ValueError, match="seconds"):
            runner.run(bad)
        assert sum(s.torque for s in sg.bus.servo) == 0

    # 2) NEON-R9-1 / CARBON-R9-2: 2 stale ticks at tail of recording 1 recover before tail query();
    #    stale tracking must reset so a single stale tick afterwards does not falsely abort.
    clock.advance_ms(20)
    link.poll()
    orig_hb = glove.heartbeat
    hb_count = 0

    def flaky_tail_hb():
        nonlocal hb_count
        hb_count += 1
        st = orig_hb()
        if hb_count in (3, 4):  # last 2 ticks of 0.04 s record are stale, then bus is ok
            return type(st)(st.host_ns, st.glove_ms, st.enabled, st.angles, st.currents, False)
        return st

    glove.heartbeat = flaky_tail_hb
    rec.record(0.04)
    assert not hasattr(rec, "_consecutive_stale") and not hasattr(rec, "_clear_stale")
    n_after_rec1 = len(rec.joint)
    assert n_after_rec1 == 2  # only the 2 fresh ticks were logged; the 2 stale tail ticks were skipped
    # One more real failed tick right after confirmed bus=ok must be tolerated (bus_err=1, not abort, nothing appended).
    glove.heartbeat = orig_hb
    sg.bus.fail_reads = 1
    clock.advance_ms(P.CONTROL_PERIOD_MS)
    link.poll()
    assert glove.query()["bus_err"] == "1"
    rec.sample_joints()
    assert len(rec.joint) == n_after_rec1
    # Starting a new recording after bus recovers appends fresh samples cleanly.
    clock.advance_ms(P.CONTROL_PERIOD_MS)
    link.poll()
    assert glove.query()["bus"] == "ok" and glove.query()["bus_err"] == "0"
    rec.record(0.03)
    assert len(rec.joint) > n_after_rec1

    # 3) CARBON-R9-2: short record(0.015) whose 1..2 loop ticks are transiently stale must still capture
    #    a fresh joint sample once the bus recovers so ReplayPolicy accepts the saved episode.
    rec2 = Recorder(glove, clock=clock, sleep=lambda s: (clock.advance_ms(max(s, 0.001) * 1000), link.poll()))
    calls = 0

    def transient_two_miss_hb():
        nonlocal calls
        calls += 1
        st = orig_hb()
        if calls <= 2:
            return type(st)(st.host_ns, st.glove_ms, st.enabled, st.angles, st.currents, False)
        return st

    glove.heartbeat = transient_two_miss_hb
    rec2.record(0.015)
    assert len(rec2.joint) >= 1
    ep = rec2.save(tmp_path / "short_ep.npz")
    pol = ReplayPolicy(ep)
    assert len(pol.t) == len(rec2.joint)

    # 4) If the bus stays down through the tail check, record() must raise GloveError.
    rec3 = Recorder(glove, clock=clock, sleep=lambda s: (clock.advance_ms(max(s, 0.001) * 1000), link.poll()))
    glove.heartbeat = orig_hb
    sg.bus.power = False
    clock.advance_ms(20)
    link.poll()
    with pytest.raises(GloveError, match="servo bus is down"):
        rec3.record(0.02)
    sg.bus.power = True
    clock.advance_ms(20)
    link.poll()


def test_opus_r9_1_recorder_tolerates_two_tick_glitch_under_phase_and_jitter() -> None:
    """OPUS-R9-1: counting stale ticks by controller glove_ms (not host sample count) means a 2-tick
    bus glitch never aborts across host phase x pre-glitch sample lateness, while a sustained 4-tick
    outage always aborts."""
    from app.recorder import Recorder

    def run_case(phase_ms: float, late_ms: float, fail_ticks: int) -> int:
        clock, sim, link, glove = _rig(cli.demo_operator)
        # Align controller tick on 10 ms boundaries and start host loop offset by phase_ms.
        clock.advance_ms(phase_ms)
        start_ns = clock()
        glitch_at_ms = 100
        injected = [False]
        late_done = [False]

        def jitter_sleep(s: float) -> None:
            dt_ms = max(s, 0.001) * 1000.0
            cur_ms = (clock() - start_ns) / 1e6
            # Make the sample just before the glitch run late by late_ms.
            if not late_done[0] and cur_ms + dt_ms >= glitch_at_ms - 10.0:
                late_done[0] = True
                clock.advance_ms(dt_ms + late_ms)
            else:
                clock.advance_ms(dt_ms)
            if not injected[0] and (clock() - start_ns) / 1e6 >= glitch_at_ms - 10.0:
                injected[0] = True
                sim.bus.fail_reads = fail_ticks
            link.poll()

        rec = Recorder(glove, clock=clock, sleep=jitter_sleep)
        rec.record(0.30)
        return len(rec.joint)

    # Sweep host phase x pre-glitch lateness: 2-tick glitches MUST NEVER abort (0/100 aborts).
    for phase in (0.0, 1.0, 3.0, 5.0, 7.0, 9.0, 9.5):
        for late in (0.0, 0.5, 1.0, 3.0, 5.0, 7.0, 9.0, 9.5):
            n = run_case(phase, late, fail_ticks=2)
            assert n >= 20, (phase, late, n)

    # Sustained outage (4+ failed ticks) MUST ALWAYS abort across phases and lateness.
    for phase in (0.0, 5.0, 9.5):
        for late in (0.0, 5.0, 9.5):
            with pytest.raises(GloveError, match="bus|stale"):
                run_case(phase, late, fail_ticks=4)


def test_opus_r10_1_2_3_z_parity_bus_err_saturation_and_path_a_b_recorder() -> None:
    """NEON-R10-1 / OPUS-R10-1..3:
    1. While torque-off is unconfirmed, malformed/over-range explicit `Z` commands return the
       trim-limit error (matching C++ controller.cpp) rather than 'ERR home: servo bus down'.
    2. `bus_err` in `Q` tracks exact consecutive failed firmware ticks and saturates at BUS_ERROR_LIMIT (3).
    3. Recorder Path A (2-tick glitch spanning >= 20 ms of controller clock) and Path B (two separated
       1-tick misses with an unobserved good tick in between) NEVER abort, while 3 consecutive failed
       firmware ticks abort immediately."""
    from app.recorder import MAX_CONSECUTIVE_STALE, Recorder

    # 1. NEON-R10-1 / OPUS-R10-1: Z malformed/over-range explicit args vs bare Z during pending off_
    clock, sg, link, _glove = _rig(None)
    now_ms = lambda: clock() // 1_000_000  # noqa: E731
    assert sg.controller.handle("E", now_ms())[0]
    clock.advance_ms(20)
    link.poll()
    sg.bus.power = False
    assert sg.controller.handle("X", now_ms())[0]
    clock.advance_ms(10)
    link.poll()
    assert sg.controller.handle("Z", now_ms()) == (False, "ERR home: servo bus down")
    for bad_z in ("Z foo", "Z 1 2 3", "Z " + " ".join(["10000000"] * len(P.JOINTS))):
        assert sg.controller.handle(bad_z, now_ms()) == (
            False,
            "ERR home must be 13 counts within the trim limit of mid travel",
        ), bad_z

    # 2. OPUS-R10-3: bus_err saturates at 3 across sustained disabled outage and resets on recovery.
    sg.bus.power = True
    clock.advance_ms(20)
    link.poll()
    assert _glove.query()["bus_err"] == "0"
    sg.bus.power = False
    for expected in ("1", "2", "3", "3", "3"):
        clock.advance_ms(P.CONTROL_PERIOD_MS)
        link.poll()
        q = _glove.query()
        assert q["bus"] == "down" and q["bus_err"] == expected, (expected, q)
    sg.bus.power = True
    clock.advance_ms(P.CONTROL_PERIOD_MS)
    link.poll()
    assert _glove.query()["bus"] == "ok" and _glove.query()["bus_err"] == "0"

    # 3. OPUS-R10-2 Path A (2-tick glitch whose observed S lines span 20 ms: D, D+10, D+20) &
    #    Path B (two separated 1-tick misses at D and D+20 with unobserved good tick at D+10):
    #    neither aborts because firmware reports bus_err < 3; 3 consecutive misses (bus_err=3) abort.
    c2, sg2, l2, g2 = _rig(cli.demo_operator)
    rec = Recorder(g2, clock=c2, sleep=lambda s: (c2.advance_ms(max(s, 0.001) * 1000), l2.poll()))
    # Path A: 2 failed ticks, polled at D, D+10, AND D+20 (simulated 20 ms stale span before tick D+20 runs)
    sg2.bus.fail_reads = 2
    c2.advance_ms(P.CONTROL_PERIOD_MS)
    l2.poll()
    rec.sample_joints()  # tick 1 fails: bus_err=1
    c2.advance_ms(P.CONTROL_PERIOD_MS)
    l2.poll()
    rec.sample_joints()  # tick 2 fails: bus_err=2
    # Simulate host heartbeat arriving 20 ms after first stale sample while controller is still at bus_err=2
    orig_hb = g2.heartbeat
    st2 = orig_hb()
    g2.heartbeat = lambda: type(st2)(st2.host_ns, st2.glove_ms + 10, st2.enabled, st2.angles, st2.currents, False)
    rec.sample_joints()  # 20 ms span from first stale, STILL bus_err=2 -> must NOT abort!
    g2.heartbeat = orig_hb
    assert g2.query()["bus_err"] == "2" and len(rec.joint) == 0  # stale samples skipped, no abort
    # Next tick succeeds -> recovers cleanly and appends the fresh sample.
    c2.advance_ms(P.CONTROL_PERIOD_MS)
    l2.poll()
    rec.sample_joints()
    assert g2.query()["bus_err"] == "0" and len(rec.joint) == 1

    # Path B: miss at D, good tick at D+10 (unobserved by host), miss at D+20 -> bus_err=1 -> must NOT abort!
    sg2.bus.fail_reads = 1
    c2.advance_ms(P.CONTROL_PERIOD_MS)
    l2.poll()
    rec.sample_joints()  # miss #1 -> bus_err=1
    c2.advance_ms(P.CONTROL_PERIOD_MS)
    l2.poll()  # good tick at D+10 (not sampled by late host) -> firmware resets bus_errors to 0
    sg2.bus.fail_reads = 1
    c2.advance_ms(P.CONTROL_PERIOD_MS)
    l2.poll()  # miss #2 at D+20 -> firmware sets bus_errors to 1 (20 ms after miss #1!)
    rec.sample_joints()  # must NOT abort!
    assert g2.query()["bus_err"] == "1" and len(rec.joint) == 1

    # Exact 3 consecutive misses (bus_err == MAX_CONSECUTIVE_STALE == 3) MUST abort immediately.
    sg2.bus.fail_reads = MAX_CONSECUTIVE_STALE
    for _ in range(MAX_CONSECUTIVE_STALE - 1):
        c2.advance_ms(P.CONTROL_PERIOD_MS)
        l2.poll()
    c2.advance_ms(P.CONTROL_PERIOD_MS)
    l2.poll()
    with pytest.raises(GloveError, match="bus|stale"):
        rec.sample_joints()
    assert len(rec.joint) == 1


def test_r11_tail_recovery_pending_off_bus_err_and_required_bus_err():
    """CARBON-R11-1..3:
    1) Recorder.record() tail check tolerates -0.2 ms OS sleep slack on 2-tick tail glitches (A1),
       Path B separated single-tick tail misses (A2), and short-duration async 1-tick misses (A3),
       while still aborting on 3-tick tail outages and stalled bus_err=0 mocks.
    2) Pending off_[j] torque-off retries increment bus_err to 3 (both boot-hub-off and 1-miss -> X -> dead bus)
       so Recorder.sample_joints() aborts cleanly instead of looping forever.
    3) GloveClient.check()/query() reject Q replies missing bus_err."""
    from app import main as cli
    from app.link import ManualClock, SimLink
    from app.recorder import Recorder
    from app.sim import SimGlove

    # A1: 2-tick glitch at tail of record(0.10) with realistic -0.2 ms OS sleep early wake (9.8 ms).
    c1 = ManualClock(5_000_000_000)
    s1 = SimGlove(cli.demo_operator)
    l1 = SimLink(s1, c1)
    g1 = GloveClient(l1, c1)
    c1.advance_ms(0.1)
    injected = [False]

    def os_sleep_early_wake(s: float) -> None:
        dt_ms = max(0.1, s * 1000.0 - 0.2)
        if not injected[0] and (c1.now_ns / 1e6) + dt_ms >= 5100.0:
            injected[0] = True
            s1.bus.fail_reads = 2  # 5100, 5110 ms fail; 5120 ms recovers
        c1.advance_ms(dt_ms)
        l1.poll()

    rec1 = Recorder(g1, clock=c1, sleep=os_sleep_early_wake)
    rec1.record(0.10)
    assert len(rec1.joint) > 0 and g1.query()["bus"] == "ok"

    # A2: Separated single-tick misses (Path B: bus_err NEVER > 1) at tail with 20 ms host scheduling steps.
    c2 = ManualClock(5_000_000_000)
    s2 = SimGlove(cli.demo_operator)
    l2 = SimLink(s2, c2)
    g2 = GloveClient(l2, c2)
    c2.advance_ms(1.0)
    max_b2 = [0]

    def path_b_tail_sleep(s: float) -> None:
        if c2.now_ns // 1_000_000 >= 5091:
            c2.advance_ms(10)
            l2.poll()
            max_b2[0] = max(max_b2[0], s2.controller.bus_errors)
            s2.bus.fail_reads = 1
            c2.advance_ms(10)
            l2.poll()
            max_b2[0] = max(max_b2[0], s2.controller.bus_errors)
        else:
            c2.advance_ms(s * 1000.0)
            l2.poll()

    rec2 = Recorder(g2, clock=c2, sleep=path_b_tail_sleep)
    rec2.record(0.10)
    assert len(rec2.joint) > 0 and max_b2[0] == 1

    # A3: Short record(0.005) where 1 async tick misses (bus_err=1) right before fallback sample capture.
    c3 = ManualClock(5_000_000_000)
    s3 = SimGlove(cli.demo_operator)
    l3 = SimLink(s3, c3)
    g3 = GloveClient(l3, c3)
    orig_q, q_calls = g3.query, [0]

    def async_q():
        q_calls[0] += 1
        if q_calls[0] == 2:
            res = orig_q()
            s3.bus.fail_reads = 1
            c3.advance_ms(10)
            l3.poll()
            return res
        if q_calls[0] == 4:
            c3.advance_ms(10)
            l3.poll()
            res = orig_q()
            s3.bus.fail_reads = 1
            c3.advance_ms(10)
            l3.poll()
            return res
        return orig_q()

    g3.query = async_q
    rec3 = Recorder(g3, clock=c3, sleep=lambda s: (c3.advance_ms(max(s, 0.001) * 1000), l3.poll()))
    rec3.record(0.005)
    g3.query = orig_q
    assert len(rec3.joint) >= 1 and g3.query()["bus"] == "ok"

    # Tail negative control: sustained 3-tick outage at tail MUST still abort.
    c4 = ManualClock(5_000_000_000)
    s4 = SimGlove(cli.demo_operator)
    l4 = SimLink(s4, c4)
    g4 = GloveClient(l4, c4)
    cut4 = [False]

    def cut_at_tail(s: float) -> None:
        dt_ms = max(0.1, s * 1000.0)
        if not cut4[0] and (c4.now_ns / 1e6) + dt_ms >= 5100.0:
            cut4[0] = True
            s4.bus.fail_reads = 3
        c4.advance_ms(dt_ms)
        l4.poll()

    with pytest.raises(GloveError, match="servo bus went down"):
        Recorder(g4, clock=c4, sleep=cut_at_tail).record(0.10)

    # CARBON-R11-2: Pending off_[j] on dead bus increments bus_err -> 3 so sample_joints() aborts cleanly.
    c5, s5, l5, g5 = _rig(cli.demo_operator)
    g5.enable()
    s5.bus.power = False
    c5.advance_ms(P.CONTROL_PERIOD_MS)
    l5.poll()
    assert g5.query()["bus_err"] == "1"
    g5.stop()  # latches off_[j] on dead bus
    rec5 = Recorder(g5, clock=c5)
    aborted = False
    for _ in range(5):
        c5.advance_ms(P.CONTROL_PERIOD_MS)
        l5.poll()
        try:
            rec5.sample_joints()
        except GloveError:
            aborted = True
            break
    assert aborted and g5.query()["bus_err"] == "3"

    # CARBON-R11-3 / OPUS-R11-2: GloveClient.check() refuses pre-R11 Q reply missing bus_err.
    good_l = "OK " + " ".join(f"{j.name}={j.lo:.2f}:{j.hi:.2f}" for j in P.JOINTS)
    old_q = f"OK en=0 reason=boot mode=worn cap_ma={P.WORN_CURRENT_CAP_MA} age_ms=0 bus=ok read_us=0"
    with pytest.raises(GloveError, match="bus_err"):
        GloveClient(_CannedLink({"L": good_l, "Q": old_q})).check()

    # OPUS-R11-1: Tail check with 0.5 ms per-request USB latency and F,F,ok,F pattern (bus_err never > 2)
    # must NOT abort, whereas a sustained tail outage MUST abort.
    class _LatencyLink:
        def __init__(self, inner, clk):
            self._inner, self._clk = inner, clk

        def request(self, line: str, timeout_s=None) -> str:
            self._clk.advance_ms(0.25)
            reply = self._inner.request(line)
            self._clk.advance_ms(0.25)
            return reply

    def _run_latency_pattern(fail_ticks: set[int]) -> tuple[bool, int]:
        clk = ManualClock(5_000_000_000)
        sg = SimGlove(cli.demo_operator)
        base = SimLink(sg, clk)
        orig_tick = sg.tick

        def hooked_tick(now_ms: int) -> None:
            if now_ms in fail_ticks:
                sg.bus.fail_reads = 1
            orig_tick(now_ms)

        sg.tick = hooked_tick
        gl = GloveClient(_LatencyLink(base, clk), clk)
        clk.advance_ms(7.0)
        base.poll()
        rec = Recorder(gl, clock=clk, sleep=lambda s: (clk.advance_ms(max(0.1, s * 1000.0)), base.poll()))
        try:
            rec.record(0.05)
            return True, len(rec.joint)
        except GloveError:
            return False, len(rec.joint)

    ok_ffokf, n_ffokf = _run_latency_pattern({5050, 5060, 5080})
    assert ok_ffokf and n_ffokf > 0, (ok_ffokf, n_ffokf)
    ok_outage, _ = _run_latency_pattern({5050, 5060, 5070, 5080, 5090, 5100})
    assert not ok_outage


# --- Round 13 (OPUS-1): SimController number parser bit-for-bit parity with controller.cpp ---------------
def test_r13_opus1_sim_number_parser_bit_for_bit_parity(tmp_path):
    """app.sim.numbers() must mirror controller.cpp:52-65 bit for bit: ASCII-only digits, exact IEEE-754
    double accumulation order, v >= 1e6 cutoff before sign, and 2-decimal P half-mA rounding parity."""
    import subprocess

    import numpy as np

    from app.sim import SimBus, SimController, numbers
    from tests.test_firmware import build

    exe = build(tmp_path, "firmware_replay.cpp")

    def run_both(script: list[str]) -> tuple[list[str], list[str]]:
        fw_run = subprocess.run([str(exe)], input="\n".join(script) + "\n", capture_output=True, text=True, timeout=60)
        assert fw_run.returncode == 0 and fw_run.stderr.strip() == "", fw_run.stdout + fw_run.stderr
        cpp_out = fw_run.stdout.splitlines()

        bus = SimBus()
        sim: SimController | None = None
        now = 0
        py_out: list[str] = []
        for line in script:
            if sim is None:
                if line.startswith("# start "):
                    now = int(line[8:]) & 0xFFFFFFFF
                    continue
                sim = SimController(bus, execution_mode=(line == "# execution"))
                py_out.append("BEGIN ok" if sim.begin(now) else "BEGIN fault")
                if line.startswith("#"):
                    continue
            if line.startswith("@"):
                for _ in range(0, int(line[1:]), P.CONTROL_PERIOD_MS):
                    now = (now + P.CONTROL_PERIOD_MS) & 0xFFFFFFFF
                    bus.advance(P.CONTROL_PERIOD_MS)
                    sim.tick(now)
            elif line.startswith("!"):
                j, counts = (int(v) for v in line[1:].split())
                if 0 <= j < N:
                    bus.servo[j].position = counts
            elif line.startswith("~"):
                bus.power = int(line[1:]) != 0
            else:
                py_out.append(sim.handle(line, now)[1])
        return cpp_out, py_out

    # 1. Exact 2-decimal P rounding-boundary cases (KP = 30.0 -> .x5 lands on a half-mA boundary).
    for goal_str, expected_ma in (("2.45", 73), ("-5.15", -154), ("3.35", 100), ("2.40", 72), ("2.50", 75), ("1.15", 35)):
        script = ["E", "P " + " ".join([goal_str] * N), "@ 50", "H", "@ 50", "H"]
        cpp_out, py_out = run_both(script)
        assert py_out == cpp_out, f"P {goal_str} diverged:\ncpp={cpp_out[-1]}\npy ={py_out[-1]}"
        currents = [int(t) for t in py_out[-1].split()[4 + N :]]
        assert currents == [expected_ma] * N, f"P {goal_str}: expected {expected_ma} mA, got {currents}"

    # 2. High-precision fractional accumulation, 1e6 boundary (before sign), overflow, and Unicode rejection.
    edge_tokens = [
        "2.4999999999999999",   # C++ 2 mA vs float() 3 mA
        "77.49999999999999",    # C++ 78 mA vs float() 77 mA
        "999999.99999999999",   # C++ accepts (< 1e6 after accumulation), float() rounds to 1e6
        "-999999.99999999999",  # sign applied after v >= 1e6 check
        "1000000",              # rejected (v >= 1e6)
        "-1000000",             # rejected (v >= 1e6)
        "9" * 350,              # float overflow -> +inf >= 1e6 -> rejected cleanly without OverflowError
        "0." + "0" * 350 + "5", # scale underflow -> 0.0 -> accepted
        ".5",
        "1.",
        "+0.0",
        "-0.0",
        ".",
        "+.",
        "1e2",
        "nan",
        "inf",
        "\u0661",               # Arabic-Indic digit 1 (Unicode \d, not ASCII)
        "\uff11\uff10",         # Fullwidth digits 10 (Unicode \d, not ASCII)
        "\u00b2",               # Superscript 2
    ]
    edge_script = ["E"]
    for tok in edge_tokens:
        # Keep every line under Controller::line_'s 512-byte limit so number() itself is exercised.
        vec = [tok] + ["0"] * (N - 1) if len(tok) > 30 else [tok] * N
        edge_script += ["T " + " ".join(vec), "@ 10", "H", "Q"]
    # Separators: tabs & commas are valid blanks; NBSP (\u00a0) is rejected by both.
    edge_script += [
        "T " + ",".join(["1.25"] * N),
        "@ 10",
        "H",
        "T " + "\u00a0".join(["1.25"] * N),
        "Q",
    ]
    cpp_edge, py_edge = run_both(edge_script)
    assert py_edge == cpp_edge
    assert numbers(" ".join(["\u0661"] * N)) is None
    assert numbers(" ".join(["\uff11\uff10"] * N)) is None
    assert numbers(" ".join(["999999.99999999999"] * N)) is not None

    # 3. Multi-seed randomized 2-decimal P / 1-decimal T fuzz (including uint32 wrap & .x5 boundary values).
    for seed in (0, 1, 7, 42, 99, 248, 399):
        rng = np.random.default_rng(seed)
        fuzz: list[str] = []
        if seed in (7, 248):
            fuzz.append("# start 4294967200")
        if seed % 2 == 1:
            fuzz.append("# execution")
        fuzz += ["V", "Q", "E"]
        for step in range(80):
            choice = int(rng.integers(0, 8))
            if choice in (0, 1, 2):
                # 2-decimal P goals (matching GloveClient.position :.2f), biased toward .x5 half-mA boundaries.
                vals = [
                    f"{int(rng.integers(-60, 61)) + int(rng.integers(0, 10)) * 0.1 + 0.05:.2f}"
                    if rng.random() < 0.5
                    else f"{rng.uniform(-90, 90):.2f}"
                    for _ in range(N)
                ]
                fuzz.append("P " + " ".join(vals))
            elif choice in (3, 4):
                vals = [f"{rng.uniform(-400, 400):.1f}" for _ in range(N)]
                fuzz.append("T " + " ".join(vals))
            elif choice == 5:
                fuzz.append(f"! {int(rng.integers(0, N))} {2048 + int(rng.integers(-500, 500))}")
            elif choice == 6:
                fuzz += ["Q", "H"]
            else:
                fuzz += ["X", "Z", "E"]
            fuzz.append(f"@ {int(rng.choice([10, 10, 20, 40, 120]))}")
            if step % 29 == 28:
                fuzz += ["~ 0", "@ 20", "Q", "~ 1", "@ 20", "E"]
        cpp_f, py_f = run_both(fuzz)
        assert py_f == cpp_f, f"fuzz seed={seed} diverged"


# --- Round 13 (CARBON-R12-1): --home JSON validation, home --arm strict zip, set_home & _finite_vector ---
def test_r13_carbon1_home_json_validation_and_client_vector_guards(tmp_path, monkeypatch):
    """Unvalidated --home JSON (especially null -> bare Z) must never re-zero a curled hand or silently
    truncate arrays; GloveClient.set_home and _finite_vector must reject None, str/bytes/dict/set, bool,
    and non-integer counts."""
    import numpy as np

    from app.link import HOME_COUNTS, ZERO_TRIM_LIMIT_COUNTS
    from cad import kinematics as K

    curled_pose = {"index_mcp": 45.0, "index_pip": 45.0, "middle_mcp": 45.0, "ring_mcp": 45.0, "thumb_opp": 45.0}

    def make_curled_link():
        clk, sim, link, glove = _rig(lambda _t: curled_pose)
        # Ensure servos are curled regardless of SimGlove.begin() behavior.
        held = K.servo_angles(sim.hand, K.full(curled_pose))
        sim.deg = [held[j.name] for j in P.JOINTS]
        sim._place()
        clk.advance_ms(P.CONTROL_PERIOD_MS)
        link.poll()
        return clk, sim, link, glove

    # 1. Corrupt --home files must be rejected BEFORE touching controller home or overwriting the file.
    bad_payloads = [
        ("null.json", "null"),
        ("dict.json", "{}"),
        ("dict13.json", json.dumps({str(i): HOME_COUNTS for i in range(N)})),
        ("str13.json", json.dumps("0" * N)),
        ("short.json", json.dumps([HOME_COUNTS] * (N - 1))),
        ("overlong.json", json.dumps([HOME_COUNTS] * N + [99999])),
        ("float_half.json", json.dumps([HOME_COUNTS + 0.5] * N)),
        ("float_int.json", json.dumps([float(HOME_COUNTS)] * N)),
        ("bools.json", json.dumps([True] * N)),
        ("str_ints.json", json.dumps([str(HOME_COUNTS)] * N)),
        ("out_of_range.json", json.dumps([HOME_COUNTS + ZERO_TRIM_LIMIT_COUNTS + 1] * N)),
        ("broken.json", "{not valid json"),
    ]
    for fname, raw_text in bad_payloads:
        p = tmp_path / fname
        p.write_text(raw_text)

        # 1a. Direct _load_home_counts raises GloveError; teleop (curled, NO --allow-curled!) exits cleanly via ap.error
        #     without touching controller.zero or enabling torque.
        with pytest.raises(GloveError):
            cli._load_home_counts(p)
        _, sim_t, link_t, _ = make_curled_link()
        monkeypatch.setattr(cli, "SimLink", lambda *_a, _l=link_t, **_kw: _l)
        with pytest.raises(SystemExit) as exc_t:
            cli.main(["teleop", "--sim", "--home", str(p), "--seconds", "0.05"])
        assert exc_t.value.code == 2
        assert sim_t.controller.zero == [HOME_COUNTS] * N, f"{fname} mutated controller.zero in teleop!"
        assert sum(1 for s in sim_t.bus.servo if s.torque) == 0

        # 1b. info must refuse bad --home cleanly via ap.error and never mutate controller.zero.
        _, sim_i, link_i, _ = make_curled_link()
        monkeypatch.setattr(cli, "SimLink", lambda *_a, _l=link_i, **_kw: _l)
        with pytest.raises(SystemExit) as exc_i:
            cli.main(["info", "--sim", "--home", str(p)])
        assert exc_i.value.code == 2
        assert sim_i.controller.zero == [HOME_COUNTS] * N, f"{fname} mutated controller.zero in info!"

        # 1c. home --arm must refuse bad --home cleanly via ap.error, leave controller.zero untouched, and NOT overwrite file!
        _, sim_h, link_h, _ = make_curled_link()
        monkeypatch.setattr(cli, "SimLink", lambda *_a, _l=link_h, **_kw: _l)
        with pytest.raises(SystemExit) as exc_h:
            cli.main(["home", "--sim", "--arm", "index", "--home", str(p)])
        assert exc_h.value.code == 2
        assert sim_h.controller.zero == [HOME_COUNTS] * N, f"{fname} mutated controller.zero in home --arm!"
        assert p.read_text() == raw_text, f"{fname} was overwritten by home --arm!"

    # Positive control: valid home.json on a curled hand leaves the curled-hand guard intact.
    valid_home = tmp_path / "valid_home.json"
    valid_home.write_text(json.dumps([HOME_COUNTS] * N))
    _, sim_ok, link_ok, _ = make_curled_link()
    monkeypatch.setattr(cli, "SimLink", lambda *_a, _l=link_ok, **_kw: _l)
    with pytest.raises(RuntimeError, match="open your hand"):
        cli.main(["teleop", "--sim", "--home", str(valid_home), "--seconds", "0.05"])
    assert sim_ok.controller.zero == [HOME_COUNTS] * N and sum(1 for s in sim_ok.bus.servo if s.torque) == 0

    # 2. home and home --arm create missing parent directories before writing
    #    (frozen ManualClock rigs so moving demo_operator cannot flake under CPU load; OPUS-R29-1).
    monkeypatch.undo()
    _, _, link_n1, _ = _rig(cli.demo_operator)
    monkeypatch.setattr(cli, "SimLink", lambda *_a, _l=link_n1, **_kw: _l)
    nested1 = tmp_path / "cal" / "sub1" / "home.json"
    assert cli.main(["home", "--sim", "--home", str(nested1)]) == 0
    assert json.loads(nested1.read_text()) == [HOME_COUNTS] * N
    _, _, link_n2, _ = _rig(cli.demo_operator)
    monkeypatch.setattr(cli, "SimLink", lambda *_a, _l=link_n2, **_kw: _l)
    nested2 = tmp_path / "cal" / "sub2" / "home.json"
    assert cli.main(["home", "--sim", "--arm", "thumb", "--home", str(nested2)]) == 0
    assert json.loads(nested2.read_text()) == [HOME_COUNTS] * N
    monkeypatch.undo()

    # 3. GloveClient.set_home() rejects explicit None, wrong types, bools, floats, bad lengths, out-of-range
    #    without touching controller.zero; zero-arg set_home() still captures present pose.
    _, sim_c, _, glove_c = make_curled_link()
    bad_home_args = [
        None,
        "0123456789012",
        b"0123456789012",
        {i: HOME_COUNTS for i in range(N)},
        set(range(N)),
        [True] * N,
        [False] * N,
        [np.bool_(True)] * N,
        [HOME_COUNTS + 0.5] * N,
        [float(HOME_COUNTS)] * N,
        [str(HOME_COUNTS)] * N,
        [HOME_COUNTS] * (N - 1),
        [HOME_COUNTS] * (N + 1),
        [HOME_COUNTS + ZERO_TRIM_LIMIT_COUNTS + 1] * N,
        123,
    ]
    for bad in bad_home_args:
        with pytest.raises(GloveError):
            glove_c.set_home(bad)
        assert sim_c.controller.zero == [HOME_COUNTS] * N, f"set_home({bad!r}) mutated controller.zero!"

    # Valid integer array (including numpy int64) works, and zero-arg set_home() still captures present pose.
    np_counts = np.full(N, HOME_COUNTS + 5, dtype=np.int64)
    assert glove_c.set_home(np_counts) == [HOME_COUNTS + 5] * N
    captured = glove_c.set_home()
    assert captured != [HOME_COUNTS + 5] * N and captured == [s.position for s in sim_c.bus.servo]

    # 4. GloveClient._finite_vector via torque() and position() rejects str, bytes, dict, set, bool, np.bool_,
    #    string elements, 2D arrays, non-finite, wrong lengths; accepts list/tuple/1D ndarray/generator.
    _, _, _, glove_v = _rig(None)
    glove_v.enable()
    bad_vecs = [
        "0123456789012",
        b"0123456789012",
        bytearray(b"0123456789012"),
        {i: 0.0 for i in range(N)},
        set(range(N)),
        [True] * N,
        [False] * N,
        [np.bool_(True)] * N,
        ["0.0"] * N,
        np.zeros((N, 1)),
        [float("nan")] * N,
        [float("inf")] * N,
        [0.0] * (N - 1),
        [0.0] * (N + 1),
        None,
        42,
    ]
    for bad in bad_vecs:
        with pytest.raises(GloveError):
            glove_v.torque(bad)
        with pytest.raises(GloveError):
            glove_v.position(bad)

    for good in (
        [0.0] * N,
        tuple(0 for _ in range(N)),
        np.zeros(N, dtype=np.float64),
        np.zeros(N, dtype=np.int64),
        (0.0 for _ in range(N)),
    ):
        glove_v.torque(good)
    glove_v.position(np.zeros(N, dtype=np.float64))
    glove_v.stop()


# --- Round 13 (CARBON-R12-2): SimHand1.request() pre-command HAND1_TIMEOUT_MS check ----------------------
def test_r13_carbon2_sim_hand1_pre_command_timeout_between_ticks():
    """SimHand1.request() must enforce HAND1_TIMEOUT_MS before handling Q/P/E even between 10 ms ticks,
    matching hand1/firmware/src/controller.cpp:handle()."""
    from app.mapping import HAND1_NAMES
    from app.teleop import HAND1_TIMEOUT_MS, Hand1, SimHand1

    n = len(HAND1_NAMES)
    zeros = "P " + " ".join(["0"] * n)

    def setup_past_timeout():
        now = [0]
        h = SimHand1(lambda: now[0])
        assert h.request(zeros) == "OK P clamped=0"
        now[0] = 5
        assert h.request("E") == "OK E"
        # Exact boundary (300 ms idle): still enabled.
        now[0] = 5 + HAND1_TIMEOUT_MS
        assert h.request("Q").split()[1:4] == ["1", "none", str(HAND1_TIMEOUT_MS)]
        # 1 ms past timeout (t=306, between 300 ms and 310 ms tick boundaries): must stop pre-command!
        now[0] = 5 + HAND1_TIMEOUT_MS + 1
        return now, h

    # 1. Q past timeout between ticks must report disabled/timeout (not "Q 1 none 301 ...").
    _, h_q = setup_past_timeout()
    assert h_q.request("Q").split()[1:4] == ["0", "timeout", str(HAND1_TIMEOUT_MS + 1)]
    with pytest.raises(RuntimeError, match="timeout"):
        Hand1(h_q).loads()

    # 2. P past timeout between ticks stops with timeout first, updates goal, and leaves hand1 disabled.
    _, h_p = setup_past_timeout()
    assert h_p.request(zeros) == "OK P clamped=0"
    assert h_p.request("Q").split()[1:4] == ["0", "timeout", "0"]
    assert not h_p.enabled and h_p.reason == "timeout"
    assert h_p.request("E") == "OK E"  # fresh P satisfied need_pose

    # 3. E past timeout between ticks stops with timeout (setting need_pose) and refuses without fresh P.
    _, h_e = setup_past_timeout()
    assert h_e.request("E") == "ERR send P first: after a stop E needs a new pose"
    assert not h_e.enabled and h_e.reason == "timeout"


# --- Round 13 (CARBON-R12-3): SimGlove.begin() initializes servo pose from operator(0.0) -----------------
def test_r13_carbon3_sim_glove_begin_initializes_from_operator_t0():
    """SimGlove.begin() must place the linkage at operator(0.0) when an operator callback is given so
    curled starts are curled at t=0 without needing pre-advance ticks."""
    from app.teleop import Bridge, Hand1, SimHand1
    from cad import kinematics as K

    curled = {"index_mcp": 70.0, "index_pip": 60.0, "middle_mcp": 65.0, "ring_mcp": 60.0, "thumb_opp": 70.0}
    clk, sim, _, glove = _rig(lambda _t: curled)
    # Zero ticks elapsed after SimLink/SimGlove.begin(): operator pose is already curled.
    op0 = K.hand_angles(P.HANDS["M"], glove.heartbeat().named())
    assert op0["index_mcp"] == pytest.approx(70.0, abs=1.0)
    assert op0["thumb_opp"] == pytest.approx(70.0, abs=1.0)
    assert sim.speed == [0.0] * N

    # Bridge.start() without allow_curled immediately refuses at t=0 with zero pre-advance ticks.
    hand1 = SimHand1(lambda: clk() // 1_000_000)
    with pytest.raises(RuntimeError, match="open your hand"):
        Bridge(glove, Hand1(hand1)).start()
    assert sum(1 for s in sim.bus.servo if s.torque) == 0 and not hand1.enabled

    # With allow_curled=True, hand1 jumps to the curled 70 deg finger pose immediately at t=0.
    bridge = Bridge(glove, Hand1(hand1), allow_curled=True)
    bridge.start()
    assert hand1.target["index_mcp_flex"] == pytest.approx(70.0, abs=1.0)
    assert hand1.estimate["index_mcp_flex"] == pytest.approx(0.0, abs=0.1)
    bridge.stop()

    # With operator=None, begin() leaves default 0.0 deg pose and resets speed to zero.
    sim_empty = SimGlove(None)
    sim_empty.speed = [12.0] * N
    sim_empty.begin(0)
    assert sim_empty.deg == [0.0] * N and sim_empty.speed == [0.0] * N


# --- Round 14 (OPUS-R13-1): Disable FMA contraction in host C++ parity builds across -O0..-O3 -----------
def test_r14_opus1_host_cpp_disables_fma_contraction_and_matches_sim_across_opt_levels(tmp_path):
    """Host C++ parity builds must disable FMA contraction (-ffp-contract=off + clang pragma backstop in
    controller.cpp) so Opus's FMA-sensitive P goals and high-precision fuzz match SimController bit for bit
    across -O0, -O1, -O2, and -O3 while keeping OpenRB-150 ARM GCC at 0 warnings."""
    import subprocess
    from pathlib import Path

    import numpy as np

    from app.sim import SimBus, SimController
    from tests.test_firmware import CXX, FW, HOST_CXX_FLAGS, build

    assert "-ffp-contract=off" in HOST_CXX_FLAGS

    # Verify controller.cpp guards #pragma STDC FP_CONTRACT OFF strictly under __clang__ (ARM GCC 7.2.1 emits
    # -Wunknown-pragmas on an unguarded pragma).
    ctrl_src = (FW / "src" / "controller.cpp").read_text()
    assert "#if defined(__clang__)\n#pragma STDC FP_CONTRACT OFF\n#endif" in ctrl_src

    def run_sim(script: list[str]) -> list[str]:
        bus = SimBus()
        sim: SimController | None = None
        now = 0
        py_out: list[str] = []
        for line in script:
            if sim is None:
                if line.startswith("# start "):
                    now = int(line[8:]) & 0xFFFFFFFF
                    continue
                sim = SimController(bus, execution_mode=(line == "# execution"))
                py_out.append("BEGIN ok" if sim.begin(now) else "BEGIN fault")
                if line.startswith("#"):
                    continue
            if line.startswith("@"):
                for _ in range(0, int(line[1:]), P.CONTROL_PERIOD_MS):
                    now = (now + P.CONTROL_PERIOD_MS) & 0xFFFFFFFF
                    bus.advance(P.CONTROL_PERIOD_MS)
                    sim.tick(now)
            elif line.startswith("!"):
                j, counts = (int(v) for v in line[1:].split())
                if 0 <= j < N:
                    bus.servo[j].position = counts
            elif line.startswith("~"):
                bus.power = int(line[1:]) != 0
            else:
                py_out.append(sim.handle(line, now)[1])
        return py_out

    def run_cpp(exe: Path, script: list[str]) -> list[str]:
        fw_run = subprocess.run([str(exe)], input="\n".join(script) + "\n", capture_output=True, text=True, timeout=60)
        assert fw_run.returncode == 0 and fw_run.stderr.strip() == "", fw_run.stdout + fw_run.stderr
        return fw_run.stdout.splitlines()

    # 1. Exact 3 FMA-sensitive P goals from OPUS-R13-1 (plus 2.45 control) through build() and -O0..-O3.
    fma_cases = (
        ("1.9833333333333332", 59),
        ("1.916666666666666614", 57),
        ("1.7166666666666665940667", 52),
        ("2.45", 73),
    )

    # Build the sanitized harness via test_firmware.build() and explicit -O0/-O1/-O2/-O3 executables.
    root = Path(__file__).resolve().parents[1]
    san_dir = tmp_path / "san"
    san_dir.mkdir()
    exes: list[tuple[str, Path]] = [("build", build(san_dir, "firmware_replay.cpp"))]
    for opt in ("-O0", "-O1", "-O2", "-O3"):
        exe = tmp_path / f"replay_{opt[1:]}"
        comp = subprocess.run(
            [CXX, *HOST_CXX_FLAGS, opt, "-I", str(FW),
             str(FW / "src" / "controller.cpp"), str(root / "tests" / "firmware_replay.cpp"), "-o", str(exe)],
            capture_output=True, text=True, timeout=120,
        )
        assert comp.returncode == 0, f"{opt}: {comp.stderr}"
        exes.append((opt, exe))

    # On Clang hosts, also verify controller.cpp's #pragma STDC FP_CONTRACT OFF holds even without -ffp-contract=off.
    ver = subprocess.run([CXX, "--version"], capture_output=True, text=True, timeout=30).stdout.lower()
    if "clang" in ver:
        exe_noflag = tmp_path / "replay_clang_pragma_O3"
        comp = subprocess.run(
            [CXX, "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror", "-I", str(FW),
             str(FW / "src" / "controller.cpp"), str(root / "tests" / "firmware_replay.cpp"), "-o", str(exe_noflag)],
            capture_output=True, text=True, timeout=120,
        )
        assert comp.returncode == 0, comp.stderr
        exes.append(("clang-O3-pragma", exe_noflag))

    for goal_str, expected_ma in fma_cases:
        script = ["E", "P " + " ".join([goal_str] * N), "@ 20", "H"]
        py_out = run_sim(script)
        py_currents = [int(t) for t in py_out[-1].split()[4 + N :]]
        assert py_currents == [expected_ma] * N, f"sim P {goal_str}: expected {expected_ma}, got {py_currents}"
        for label, exe in exes:
            cpp_out = run_cpp(exe, script)
            assert cpp_out == py_out, f"{label} P {goal_str} diverged:\ncpp={cpp_out[-1]}\npy ={py_out[-1]}"

    # 2. Seeded high-precision long-decimal P/T + nonzero-rate PD fuzz across all opt levels.
    rng = np.random.default_rng(1401)
    fuzz_script = ["E"]
    for step in range(250):
        # Mix near-half-mA k/60 high-precision goals with random 17-digit decimals and joint motion (nonzero rate).
        if step % 3 == 0:
            k = int(rng.integers(-180, 181))
            base = (2 * k + 1) / 60.0
            vals = [f"{base + float(rng.uniform(-1e-14, 1e-14)):.17f}" for _ in range(N)]
            fuzz_script.append("P " + " ".join(vals))
        elif step % 3 == 1:
            vals = [f"{float(rng.uniform(-10.0, 10.0)):.17f}" for _ in range(N)]
            fuzz_script.append("P " + " ".join(vals))
        else:
            fuzz_script.append(f"! {int(rng.integers(0, N))} {2048 + int(rng.integers(-400, 400))}")
        fuzz_script += ["@ 10", "H"]
    py_fuzz = run_sim(fuzz_script)
    for label, exe in exes:
        assert run_cpp(exe, fuzz_script) == py_fuzz, f"{label} high-precision fuzz diverged"


# --- Round 14 (NEON-R13-1, NEON-R13-2, CARBON-R13-2, OPUS-R13-2): ASCII wire, OverflowError, CLI order, policy, docs ---
def test_r14_ascii_wire_parsing_overflow_cli_ordering_policy_spec_and_docs(tmp_path, monkeypatch, capsys):
    """GloveClient must enforce strict ASCII wire tokens and map OverflowError to GloveError;
    app.main must validate required args, --home, and run policy BEFORE opening any link or sending Z;
    load_policy must raise ValueError on specs lacking ':' or empty module/factory; stale docs/comments fixed."""
    from fractions import Fraction
    from pathlib import Path

    from app.link import HOME_COUNTS
    from app.policy import load_policy
    from app.recorder import Recorder

    # 1. Strict ASCII wire parsing in GloveClient (reject superscript ², Arabic-Indic ١, fullwidth, underscores, signs, huge ints).
    for bad_v in (
        "OK glove1 0.1.0 XL330-M077-T worn cap_ma=\u00b2",
        "OK glove1 0.1.0 XL330-M077-T worn cap_ma=15\u00b2",
        "OK glove1 0.1.0 XL330-M077-T worn cap_ma=\u0661\u0665\u0665",
        "OK glove1 0.1.0 XL330-M077-T worn cap_ma=1_55",
        "OK glove1 0.1.0 XL330-M077-T worn cap_ma=+155",
        "OK glove1 0.1.0 XL330-M077-T worn cap_ma=" + "9" * 5000,
    ):
        with pytest.raises(GloveError):
            GloveClient(_CannedLink({"V": bad_v})).version()

    for bad_q in (
        "OK en=0 reason=boot mode=worn cap_ma=155 age_ms=0 bus=down read_us=0 bus_err=\u00b2",
        "OK en=0 reason=boot mode=worn cap_ma=\u0661\u0665\u0665 age_ms=0 bus=ok read_us=0 bus_err=0",
        "OK en=0 reason=boot mode=worn cap_ma=155 age_ms=1_0 bus=ok read_us=0 bus_err=0",
        "OK en=0 reason=boot mode=worn cap_ma=155 age_ms=0 bus=ok read_us=\uff10 bus_err=0",
        "OK en=0 reason=boot mode=worn cap_ma=155 age_ms=0 bus=ok read_us=0 bus_err=-1",
        "OK en=0 reason=boot mode=worn cap_ma=155 age_ms=0 bus=ok read_us=0 bus_err=" + "9" * 5000,
        "OK en=0 reason=bo\u00b2t mode=worn cap_ma=155 age_ms=0 bus=ok read_us=0 bus_err=0",
    ):
        with pytest.raises(GloveError):
            GloveClient(_CannedLink({"Q": bad_q})).query()

    good_l = "OK " + " ".join(f"{j.name}={j.lo:.2f}:{j.hi:.2f}" for j in P.JOINTS)
    arabic_q = "OK en=0 reason=boot mode=worn cap_ma=\u0661\u0665\u0665 age_ms=0 bus=ok read_us=0 bus_err=0"
    with pytest.raises(GloveError):
        GloveClient(_CannedLink({"L": good_l, "Q": arabic_q})).check()

    # Recorder outage check with superscript bus_err must raise GloveError, never raw ValueError.
    stale_s = "S 10 0 0 " + " ".join(["0.00"] * N) + " " + " ".join(["0"] * N)
    sup_q = "OK en=0 reason=boot mode=worn cap_ma=155 age_ms=0 bus=down read_us=0 bus_err=\u00b2"
    with pytest.raises(GloveError):
        Recorder(GloveClient(_CannedLink({"H": stale_s, "Q": sup_q}))).sample_joints()

    for bad_z in (
        "OK " + " ".join(["204\u00b2"] * N),
        "OK " + " ".join(["\u0662\u0660\u0664\u0668"] * N),
        "OK " + " ".join(["2_048"] * N),
        "OK " + " ".join(["+2048"] * N),
        "OK " + " ".join(["9" * 5000] * N),
    ):
        with pytest.raises(GloveError):
            GloveClient(_CannedLink({"Z": bad_z})).set_home()

    for bad_s in (
        "S \u0661\u0660 0 1 " + " ".join(["0.00"] * N) + " " + " ".join(["0"] * N),
        "S 1_0 0 1 " + " ".join(["0.00"] * N) + " " + " ".join(["0"] * N),
        "S +10 0 1 " + " ".join(["0.00"] * N) + " " + " ".join(["0"] * N),
        "S " + "9" * 5000 + " 0 1 " + " ".join(["0.00"] * N) + " " + " ".join(["0"] * N),
        "S 10 0 1 " + " ".join(["1_0.00"] + ["0.00"] * (N - 1)) + " " + " ".join(["0"] * N),
        "S 10 0 1 " + " ".join(["\u0661.00"] + ["0.00"] * (N - 1)) + " " + " ".join(["0"] * N),
        "S 10 0 1 " + " ".join(["0.00"] * N) + " " + " ".join(["1_0"] + ["0"] * (N - 1)),
    ):
        with pytest.raises(GloveError):
            GloveClient(_CannedLink({"H": bad_s})).heartbeat()

    for bad_l in (
        "OK " + " ".join(f"{j.name}={j.lo:.2f}:{j.hi:.2f}" for j in P.JOINTS).replace("-16.00", "-1_6.00"),
        "OK " + " ".join(f"{j.name}={j.lo:.2f}:{j.hi:.2f}" for j in P.JOINTS).replace("19.00", "\u0661\u0669.00"),
    ):
        with pytest.raises(GloveError):
            GloveClient(_CannedLink({"L": bad_l})).limits()

    # 2. _finite_vector() maps OverflowError (10**400, Fraction(10**400, 1)) to GloveError.
    _, _, _, glove = _rig(None)
    glove.enable()
    for huge in ([10**400] * N, [-10**400] * N, [Fraction(10**400, 1)] * N):
        with pytest.raises(GloveError):
            glove.torque(huge)
        with pytest.raises(GloveError):
            glove.position(huge)
    glove.stop()

    # 3. load_policy() raises clean ValueError when ':' is absent or module/callable is empty.
    for bad_spec in ("app.policy", "", ":factory", "app.policy:", " : ", "a:b:c"):
        with pytest.raises(ValueError, match="policy"):
            load_policy(bad_spec)

    # 4. Pre-link CLI validation: record/run/teleop missing args, invalid policy spec, and missing/dir --home
    #    must fail BEFORE opening any link or sending Z.
    valid_home = tmp_path / "valid_home.json"
    valid_home.write_text(json.dumps([HOME_COUNTS] * N))
    link_opens: list[str] = []

    def fail_if_sim_opened(*_a, **_kw):
        link_opens.append("sim")
        raise AssertionError("SimLink must not be opened before CLI argument validation")

    def fail_if_serial_opened(*_a, **_kw):
        link_opens.append("serial")
        raise AssertionError("SerialLink must not be opened before CLI argument validation")

    monkeypatch.setattr(cli, "SimLink", fail_if_sim_opened)
    monkeypatch.setattr(cli, "SerialLink", fail_if_serial_opened)

    for argv in (
        ["record", "--sim", "--home", str(valid_home)],
        ["run", "--sim", "--home", str(valid_home)],
        ["teleop", "--port", "/dev/fake", "--home", str(valid_home)],
        ["info", "--sim", "--home", str(tmp_path / "does_not_exist.json")],
        ["info", "--sim", "--home", str(tmp_path)],
        ["home", "--sim", "--arm", "index", "--home", str(tmp_path)],
        ["home", "--sim", "--home", str(tmp_path)],
    ):
        with pytest.raises(SystemExit) as exc_info:
            cli.main(argv)
        assert exc_info.value.code == 2, (argv, exc_info.value.code)
    err_out = capsys.readouterr().err
    assert "does_not_exist.json" in err_out
    assert link_opens == []

    # Direct _load_home_counts on missing file or directory raises GloveError, never raw FileNotFoundError/IsADirectoryError.
    with pytest.raises(GloveError):
        cli._load_home_counts(tmp_path / "does_not_exist.json")
    with pytest.raises(GloveError):
        cli._load_home_counts(tmp_path)

    # Invalid policy spec on `run` exits cleanly with code 2 (no raw traceback) BEFORE opening link or sending Z.
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["run", "app.policy", "--sim", "--home", str(valid_home), "--seconds", "0.1"])
    assert exc_info.value.code == 2
    run_err = capsys.readouterr().err
    assert "cannot load policy" in run_err and "Traceback" not in run_err
    assert link_opens == []

    # 5. Stale text & docs cleanup (OPUS-R13-2).
    root = Path(__file__).resolve().parents[1]
    assert "so prefix is 67? Wait:" not in (root / "tests" / "firmware_host_test.cpp").read_text()
    safety_md = (root / "docs" / "safety.md").read_text()
    assert "'bus': 'ok'" in safety_md and "and `bus=ok`" not in safety_md
    assert "--allow-curled" in safety_md
    assert "--allow-curled" in (root / "README.md").read_text()
    for rel in ("app/teleop.py", "app/mapping.py", "tests/test_app.py"):
        assert "0ddae41" not in (root / rel).read_text(), f"stale tkhand pin in {rel}"


# --- Round 14 (CARBON-R13-1): Recorder enabled-torque guard & worn record execution-mode refusal --------
def test_r14_carbon1_recorder_refuses_enabled_torque_and_cli_record_refuses_execution_mode(tmp_path, monkeypatch):
    """Recorder.record() and sample_joints() must refuse an enabled glove (releasing torque via X instead
    of extending active torque indefinitely with 100 Hz H keepalives), and worn CLI `record` must refuse
    an execution-mode controller (safety S1)."""
    from app.recorder import Recorder

    # 1. Carbon's exact repro: execution-mode glove driving 318 mA left active 50 ms before Recorder.record().
    clk, sim, link, glove = _rig(cli.demo_operator, execution_mode=True)
    glove.enable()
    glove.torque([float(P.EXEC_CURRENT_CAP_MA)] * N)
    clk.advance_ms(50)
    link.poll()
    assert sim.controller.enabled and all(s.goal != 0 for s in sim.bus.servo)
    rec = Recorder(glove, clock=clk, sleep=lambda s: (clk.advance_ms(max(0.001, s) * 1000), link.poll()))
    with pytest.raises(GloveError, match="enabled"):
        rec.record(1.0)
    assert not sim.controller.enabled
    assert all(s.torque == 0 and s.goal == 0 for s in sim.bus.servo)
    assert len(rec.joint) == 0

    # 2. Direct sample_joints() on an enabled worn-mode glove refuses, releases via X, and appends 0 samples.
    clk2, sim2, link2, glove2 = _rig(cli.demo_operator, execution_mode=False)
    glove2.enable()
    glove2.torque([float(P.WORN_CURRENT_CAP_MA)] * N)
    clk2.advance_ms(20)
    link2.poll()
    rec2 = Recorder(glove2, clock=clk2, sleep=lambda s: (clk2.advance_ms(max(0.001, s) * 1000), link2.poll()))
    with pytest.raises(GloveError, match="enabled"):
        rec2.sample_joints()
    assert not sim2.controller.enabled
    assert all(s.torque == 0 and s.goal == 0 for s in sim2.bus.servo)
    assert len(rec2.joint) == 0

    # 3. Post-loop tail check seeing en=1 (on Q or on tail H poll) aborts and sends X.
    enabled_s = "S 20 1 1 " + " ".join(["0.00"] * N) + " " + " ".join(["0"] * N)
    enabled_q = f"OK en=1 reason=none mode=worn cap_ma={P.WORN_CURRENT_CAP_MA} age_ms=0 bus=ok read_us=0 bus_err=0 homed=0"
    ok_q = f"OK en=0 reason=boot mode=worn cap_ma={P.WORN_CURRENT_CAP_MA} age_ms=0 bus=ok read_us=0 bus_err=0 homed=0"
    stale_q = f"OK en=0 reason=boot mode=worn cap_ma={P.WORN_CURRENT_CAP_MA} age_ms=0 bus=down read_us=0 bus_err=1 homed=0"
    fresh_s = "S 10 0 1 " + " ".join(["0.00"] * N) + " " + " ".join(["0"] * N)

    class _SeqLink:
        def __init__(self, seq: list[str]) -> None:
            self.seq = list(seq)
            self.sent: list[str] = []

        def request(self, line: str, timeout_s=None) -> str:
            self.sent.append(line)
            if line == "X":
                return "OK"
            return self.seq.pop(0)

    # 3a. Tail Q reports en=1 after clean loop sample.
    good_l = "OK " + " ".join(f"{j.name}={j.lo:.2f}:{j.hi:.2f}" for j in P.JOINTS)
    tclk = ManualClock(1_000_000_000)
    seq_q = _SeqLink([ok_q, good_l, ok_q, fresh_s, enabled_q])
    rec_q = Recorder(GloveClient(seq_q, tclk), clock=tclk, sleep=lambda s: tclk.advance_ms(max(10.0, s * 1000)))
    with pytest.raises(GloveError, match="enabled"):
        rec_q.record(0.005)
    assert "X" in seq_q.sent

    # 3b. Tail Q reports bus=down (bus_err=1) and tail H poll reports enabled=1.
    tclk2 = ManualClock(1_000_000_000)
    seq_h = _SeqLink([ok_q, good_l, ok_q, fresh_s, stale_q, enabled_s])
    rec_h = Recorder(GloveClient(seq_h, tclk2), clock=tclk2, sleep=lambda s: tclk2.advance_ms(max(10.0, s * 1000)))
    with pytest.raises(GloveError, match="enabled"):
        rec_h.record(0.005)
    assert "X" in seq_h.sent

    # 3c. Even if X fails on a broken link, GloveError("enabled") is still raised cleanly.
    with pytest.raises(GloveError, match="enabled"):
        Recorder(GloveClient(_CannedLink({"H": enabled_s}))).sample_joints()

    # 4. Worn CLI `record` must refuse an execution-mode controller (allow_execution=False), while bench `info` allows it.
    closed: list[str] = []

    class _ExecPortLink:
        def __init__(self, port, baud=P.USB_BAUD, timeout_s=0.5):
            self.port = port
            self.inner = SimLink(SimGlove(cli.demo_operator, execution_mode=True), ManualClock(5_000_000_000))

        def request(self, line, timeout_s=None):
            return self.inner.request(line)

        def close(self):
            closed.append(self.port)

    monkeypatch.setattr(cli, "SerialLink", _ExecPortLink)
    out_npz = tmp_path / "exec_record.npz"
    rec_home = tmp_path / "home.json"
    rec_home.write_text(json.dumps([2048] * N))
    with pytest.raises(GloveError, match="execution"):
        cli.main(["record", str(out_npz), "--port", "/dev/fake", "--home", str(rec_home), "--seconds", "0.1"])
    assert not out_npz.exists() and closed == ["/dev/fake"]
    # Positive control: read-only bench `info` still inspects an execution-mode controller.
    assert cli.main(["info", "--port", "/dev/fake"]) == 0
    assert closed == ["/dev/fake", "/dev/fake"]


# --- Round 14 (CARBON-R13-3): SimHand1.request() and SimLink.request() input & rounding parity ----------
def test_r14_carbon3_sim_hand1_and_sim_link_request_parity():
    """SimHand1.request() must reject trailing arguments, non-ASCII/underscored/|v|>=1e6 P floats, CR/LF,
    and format Q/L/E with fixed2 (half-away-from-zero); SimLink.request() must reject CR/LF/NUL/non-ASCII."""
    from app.link import LinkError
    from app.mapping import HAND1_NAMES
    from app.teleop import SimHand1

    n = len(HAND1_NAMES)
    now = [0]
    h = SimHand1(lambda: now[0])

    # 1. SimHand1 rejects trailing arguments on E/X/Q/L and invalid command shapes.
    assert h.request("E junk") == "ERR unknown command or wrong arguments"
    assert not h.enabled
    assert h.request("Q 1") == "ERR unknown command or wrong arguments"
    assert h.request("L foo") == "ERR unknown command or wrong arguments"
    assert h.request("EE") == "ERR unknown command"
    with pytest.raises(LinkError, match="no reply"):
        h.request("")
    assert h.request("   ,\t ") == "ERR empty command"
    assert h.request("P " + " ".join(["0"] * (n + 5))) == "ERR too many fields"
    assert h.request("E\x00") == "ERR bad byte in line" and not h.enabled

    # Valid lowercase / whitespace / comma-separated P and E work as in tkhand controller.cpp.
    assert h.request("  p\t" + ",".join(["10"] * n)) == "OK P clamped=0"
    assert h.request("  e  ") == "OK E" and h.enabled
    assert h.request("X extra") == "ERR unknown command or wrong arguments"
    assert h.enabled  # trailing argument did NOT stop hand1
    assert h.request("  x  ") == "OK X" and not h.enabled

    # 2. SimHand1 P rejects underscored, non-ASCII, hex, nan/inf, and |v| >= 1e6 floats all-or-nothing.
    prev_goal = dict(h.goal)
    for bad_tok in ("1_0", "\uff11\uff10", "\u0661", "0x10", "nan", "inf", "-inf", "1e6", "-1e6", "1000000", "-1000000", "1e500", "."):
        reply = h.request("P " + " ".join([bad_tok] + ["0"] * (n - 1)))
        assert reply == "ERR bad angle for J01", (bad_tok, reply)
        assert h.goal == prev_goal
    # Valid finite ASCII floats with |v| < 1e6 succeed and clamp cleanly.
    assert h.request("P " + " ".join(["999999.0", "-999999.0", "1.5e1", ".5"] + ["0"] * (n - 4))) == "OK P clamped=2"

    # 3. SimHand1 Q, L, and E rail error format numbers with fixed2 (half-away-from-zero, not banker's :.2f).
    h.target["index_mcp_abd"] = 0.005
    h.estimate["index_mcp_abd"] = -0.005
    h.target["index_mcp_flex"] = 0.025
    h.estimate["index_mcp_flex"] = 0.125
    h.target["index_pip_flex"] = -0.0
    q_reply = h.request("Q")
    t_part, e_part = q_reply.split("|")
    t_vals = t_part.split()[4:]
    e_vals = e_part.split()
    assert t_vals[0] == "0.01" and t_vals[1] == "0.03" and t_vals[2] == "0.00"
    assert e_vals[0] == "-0.01" and e_vals[1] == "0.13"

    h.homes["index_mcp_abd"] = 0.005
    l_first = h.request("L")[1:].split(";")[0].split()
    assert l_first[-1] == "0.01", l_first

    h.rail_v = 4.445
    assert "rail 4.45 V, needs 4.50 V" in h.request("E")

    # 4. SimHand1 rejects embedded CR/LF with ValueError (matching SerialLink.request).
    for bad_line in ("E\n", "Q\r", "X\r\n", "\n"):
        with pytest.raises(ValueError, match="CR|LF"):
            h.request(bad_line)

    # 5. SimLink.request() rejects CR, LF, NUL, and non-ASCII with ValueError before polling or running command.
    clk = ManualClock(1_000_000_000)
    link = SimLink(SimGlove(None), clk)
    clk.advance_ms(50)
    last_ms_before = link._last_ms
    for bad_req in ("V\r", "V\n", "H\r\n", "\r", "V\x00", "H\x00bad", "V\u00e9", "T " + " ".join(["\u0661"] * N)):
        with pytest.raises(ValueError):
            link.request(bad_req)
    assert link._last_ms == last_ms_before  # rejected before poll()
    assert link.request("V").startswith("OK glove1 ")


# --- Round 15 (NEON-R14-1, OPUS-R14-2): Strict ASCII printable reply validation in Hand1 & SerialLink ---
def test_r15_hand1_strict_ascii_wire_reply_validation(monkeypatch):
    """Hand1 must reject non-ASCII / U+FFFD / NUL / control bytes, loose OK prefixes, unvalidated Q headers
    (en, known reason, uint32 since_ms), and underscored/Unicode floats in L and Q — including over SerialLink."""
    import serial

    from app.link import ENABLE_TIMEOUT_S, SerialLink
    from app.mapping import HAND1, HAND1_NAMES
    from app.teleop import Hand1

    n = len(HAND1_NAMES)
    zeros = dict.fromkeys(HAND1_NAMES, 0.0)

    class _ReplyLink:
        def __init__(self, reply: str) -> None:
            self.reply = reply

        def request(self, _line: str) -> str:
            return self.reply

    # 1. Exact reply forms and strict printable ASCII for E, X, P.
    for bad_e in ("OK ERROR", "OK E extra", "OK E ", "OK E\x00", "OK E\ufffd", "OK E\x07", "OK E\x0b", "OK E\x7f", "OK\tE"):
        with pytest.raises(RuntimeError, match="hand1 E"):
            Hand1(_ReplyLink(bad_e)).enable()
    Hand1(_ReplyLink("OK E")).enable()

    for bad_x in ("OK XTRA", "OK X extra", "OK X ", "OK X\x00", "OK X\ufffd", "OK X\x07", "OK X\x0b", "OK X\x7f"):
        with pytest.raises(RuntimeError, match="hand1 X"):
            Hand1(_ReplyLink(bad_x)).stop()
    Hand1(_ReplyLink("OK X")).stop()

    for bad_p in (
        "OK P",
        "OK PITCH",
        "OK P\x00",
        "OK P\ufffd",
        "OK P clamped=",
        "OK P clamped=abc",
        "OK P clamped=1_0",
        "OK P clamped=\u0661",
        "OK P clamped=\u00b2",
        "OK P clamped=-1",
        "OK P clamped=19",
        "OK P clamped=0 extra",
        "OK P clamped=0\x07",
        "OK P clamped=0\ufffd",
    ):
        with pytest.raises(RuntimeError, match="hand1 P"):
            Hand1(_ReplyLink(bad_p)).command(zeros)
    Hand1(_ReplyLink("OK P clamped=0")).command(zeros)
    Hand1(_ReplyLink(f"OK P clamped={n}")).command(zeros)

    # 2. High bytes (0x80..0xFF) and control bytes (0x07, 0x0b, 0x1f, extra \r) over SerialLink are rejected
    #    at SerialLink.request() BEFORE clearing _dirty_tx (NEON-R17-1); non-SerialLink GloveClient still raises GloveError.
    from app.link import LinkError

    class _RawPort:
        def __init__(self, *_a, **_kw) -> None:
            self.timeout = 0.05
            self.write_timeout = 0.05
            self.raw_reply = b""
            self._sync: list[bytes] = []

        def reset_input_buffer(self) -> None:
            pass

        def reset_output_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            self._sync.extend(_sync_replies(data, hand1=True))
            return len(data)

        def readline(self) -> bytes:
            if self._sync:
                return self._sync.pop(0)
            return self.raw_reply

        def close(self) -> None:
            pass

    monkeypatch.setattr(serial, "Serial", _RawPort)
    slink = SerialLink("/dev/fake", timeout_s=0.05)
    h = Hand1(slink)
    for raw_e in (b"OK E\x80\r\n", b"OK E\xff\r\n", b"OK E\x07\r\n", b"OK E\x0b\r\n", b"OK E\x1f\r\n", b"OK E\r\r\n"):
        slink._port.raw_reply = raw_e
        with pytest.raises(LinkError):
            h.enable()
        assert slink._dirty_tx is True
    for raw_x in (b"OK X\x80\r\n", b"OK X\x07\r\n", b"OK X\x0b\r\n", b"OK X\r\r\n"):
        slink._port.raw_reply = raw_x
        with pytest.raises(LinkError):
            h.stop()
        assert slink._dirty_tx is True
    for raw_p in (b"OK P\x80\r\n", b"OK P clamped=0\x80\r\n", b"OK P clamped=0\x0b\r\n", b"OK P clamped=0\x07\r\n"):
        slink._port.raw_reply = raw_p
        with pytest.raises(LinkError):
            h.command(zeros)
        assert slink._dirty_tx is True
    # GloveClient over SerialLink rejects with LinkError retaining _dirty_tx; over non-SerialLink raises GloveError.
    g = GloveClient(slink)
    for raw_g in (b"OK\x0b\r\n", b"OK\x07\r\n", b"OK\x80\r\n", b"OK\r\r\n"):
        slink._port.raw_reply = raw_g
        with pytest.raises(LinkError):
            g.stop()
        assert slink._dirty_tx is True
    for bad_g in ("OK\x0b", "OK\x07", "OK\ufffd", "OK\r"):
        with pytest.raises(GloveError):
            GloveClient(_ReplyLink(bad_g)).stop()

    # 3. Hand1.limits() rejects underscored/Unicode floats, control/non-ASCII chars, reversed bounds, and truncated rows.
    good_l = "L" + ";".join(f" {code} {name} {lo:.2f} {hi:.2f} 0.00" for name, (code, lo, hi) in HAND1.items())
    assert Hand1(_ReplyLink(good_l)).limits() == HAND1
    for bad_l in (
        good_l.replace("-15.00", "-1_5.00"),
        good_l.replace("15.00", "\u0661\u0665.00"),
        good_l.replace("0.00", "\u00b2", 1),
        good_l + "\x07",
        good_l + "\ufffd",
        good_l.replace("-15.00 15.00", "15.00 -15.00"),  # lo >= hi
        "L J01 index_mcp_abd -15.00 15.00 0.00",  # truncated (< 18 joints)
    ):
        with pytest.raises(RuntimeError, match="hand1 L"):
            Hand1(_ReplyLink(bad_l)).limits()

    # 4. Hand1.loads() validates Q header (en in 0/1, known reason, uint32 since_ms) and strict ASCII floats.
    vals_ok = " ".join(["0.00"] * n)
    assert Hand1(_ReplyLink(f"Q 1 none 0 {vals_ok} | {vals_ok}")).loads() == zeros
    for reason in ("boot", "host", "timeout", "rail", "board"):
        with pytest.raises(RuntimeError, match=f"hand1 is not enabled: {reason}"):
            Hand1(_ReplyLink(f"Q 0 {reason} 42 {vals_ok} | {vals_ok}")).loads()
    for bad_q in (
        f"Q 2 none 0 {vals_ok} | {vals_ok}",
        f"Q x none 0 {vals_ok} | {vals_ok}",
        f"Q 1 bogus 0 {vals_ok} | {vals_ok}",
        f"Q 0 bogus 0 {vals_ok} | {vals_ok}",
        f"Q 1 none\x00 0 {vals_ok} | {vals_ok}",
        f"Q 1 n\u00f3ne 0 {vals_ok} | {vals_ok}",
        f"Q 1 none\x07 0 {vals_ok} | {vals_ok}",
        f"Q 1 none abc {vals_ok} | {vals_ok}",
        f"Q 1 none -1 {vals_ok} | {vals_ok}",
        f"Q 1 none 1_0 {vals_ok} | {vals_ok}",
        f"Q 1 none \u0660 {vals_ok} | {vals_ok}",
        f"Q 1 none 4294967296 {vals_ok} | {vals_ok}",
        f"Q 1 none 0 1_0 " + " ".join(["0.00"] * (n - 1)) + f" | {vals_ok}",
        f"Q 1 none 0 \u0661.00 " + " ".join(["0.00"] * (n - 1)) + f" | {vals_ok}",
        f"Q 1 none 0 {vals_ok} | 1_0 " + " ".join(["0.00"] * (n - 1)),
        f"Q 1 none 0 {vals_ok} | \u0661.00 " + " ".join(["0.00"] * (n - 1)),
        f"Q 1 none 0 {vals_ok} | {vals_ok}\ufffd",
    ):
        with pytest.raises(RuntimeError, match="hand1 Q"):
            Hand1(_ReplyLink(bad_q)).loads()


# --- Round 15 (NEON-R14-2, OPUS-R14-2): SerialLink/SimLink parity & SimHand1 vs compiled tkhand C++ parity ---
def test_r15_link_validation_parity_and_sim_hand1_vs_tkhand_cpp(tmp_path, monkeypatch):
    """SerialLink.request() and SimLink.request() must share one single-line printable ASCII validator
    (rejecting '', CR, LF, NUL, control bytes, and non-ASCII with ValueError before touching wire/poll);
    SimHand1.request() must match compiled tkhand C++ LineReader + Controller::handle on LINE_MAX_LEN=256,
    empty-line no-reply, overlong>NUL precedence, and IEEE-754 float32 narrowing."""
    import subprocess
    import warnings

    import serial

    from app.link import LinkError, SerialLink
    from app.mapping import HAND1_NAMES
    from app.teleop import HAND1_LINE_MAX_LEN, SimHand1
    from tests.test_firmware import CXX, HOST_CXX_FLAGS, _sanitizer_flags
    from tests.test_mapping import HAND1_REPO

    assert HAND1_LINE_MAX_LEN == 256

    # 1. Identical request-line validation across SerialLink.request() and SimLink.request().
    class _SpyPort:
        def __init__(self, *_a, **_kw) -> None:
            self.timeout = 0.2
            self.write_timeout = 0.2
            self.writes: list[bytes] = []
            self._sync: list[bytes] = []

        def reset_input_buffer(self) -> None:
            pass

        def reset_output_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            self.writes.append(bytes(data))
            self._sync.extend(_sync_replies(data))
            return len(data)

        def readline(self) -> bytes:
            if self._sync:
                return self._sync.pop(0)
            return b"OK glove1 0.1.0 XL330-M077-T worn cap_ma=155\r\n"

        def close(self) -> None:
            pass

    monkeypatch.setattr(serial, "Serial", _SpyPort)
    ser_link = SerialLink("/dev/fake", timeout_s=0.2)
    clk = ManualClock(1_000_000_000)
    sim_link = SimLink(SimGlove(None), clk)
    clk.advance_ms(50)
    last_ms_before = sim_link._last_ms

    bad_requests = (
        "",
        "\r",
        "\n",
        "V\r",
        "V\n",
        "H\r\n",
        "V\x00",
        "H\x00bad",
        "V\x01",
        "V\x07",
        "V\t",
        "V\x0b",
        "V\x1b",
        "V\x1f",
        "V\x7f",
        "V\u00e9",
        "T " + " ".join(["\u0661"] * N),
    )
    for bad in bad_requests:
        with pytest.raises(ValueError):
            ser_link.request(bad)
        with pytest.raises(ValueError):
            sim_link.request(bad)
    assert ser_link._port.writes == [] and ser_link._dirty_tx
    assert sim_link._last_ms == last_ms_before  # rejected before poll()
    assert ser_link.request("V").startswith("OK glove1 ")
    assert len(ser_link._port.writes) == 2 and ser_link._port.writes[0].startswith(b"\x00\nV ") and ser_link._port.writes[1] == b"V\n"
    assert not ser_link._dirty_tx
    assert sim_link.request("V").startswith("OK glove1 ")

    # 2. SimHand1 LINE_MAX_LEN = 256, overlong > NUL precedence, empty line -> LinkError, and float32 narrowing.
    n = len(HAND1_NAMES)
    now = [0]
    h = SimHand1(lambda: now[0])
    with pytest.raises(LinkError, match="no reply"):
        h.request("")
    assert h.request("   ,\t ") == "ERR empty command"
    assert h.request("A" * 256 + "\x00") == "ERR bad byte in line"
    assert h.request("A" * 257) == "ERR line too long"
    assert h.request("A" * 257 + "\x00") == "ERR line too long"
    assert h.request(" " * 255 + "Q").startswith("Q 0 boot 0 ")
    assert h.request(" " * 256 + "Q") == "ERR line too long"
    assert h.request("P " + " ".join(["0.0000000000000"] * n)) == "ERR line too long"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for bad_f32 in ("999999.97", "-999999.97", "999999.96875", "1e40", "1e500"):
            assert h.request("P " + " ".join([bad_f32] + ["0"] * (n - 1))) == "ERR bad angle for J01", bad_f32
    assert caught == [], [str(w.message) for w in caught]
    assert h.request("P " + " ".join(["999999.96", "-999999.96"] + ["0"] * (n - 2))) == "OK P clamped=2"
    assert h.request("P " + " ".join(["15.0000001"] + ["0"] * (n - 1))) == "OK P clamped=0"  # float32 rounds to 15.0f
    assert h.request("P " + " ".join(["0", "-1e-29"] + ["0"] * (n - 2))) == "OK P clamped=1"  # above 1e-30 flush -> < 0.0f
    assert h.request("P " + " ".join(["0", "-1e-35"] + ["0"] * (n - 2))) == "OK P clamped=0"  # flushed |d| < 1e-30 -> 0.0
    assert h.request("P " + " ".join(["0", "-1e-46"] + ["0"] * (n - 2))) == "OK P clamped=0"  # float32 underflows to -0.0f
    assert h.request("\u00e9") == "ERR unknown command"
    assert h.request("\u017f J01 5") == "ERR unknown command"

    # 3. Cross-repo differential replay against real compiled hand1 C++ LineReader + Controller::handle
    # (targets hand1 >= 51eef2a / hand1-firmware-app-r17 with V <seq> echo and |d| < 1e-30 float32 flush).
    tk_src = HAND1_REPO / "firmware" / "src"
    if not (tk_src / "controller.cpp").exists():
        pytest.skip(f"no hand1 checkout at {HAND1_REPO}")
    if not CXX:
        pytest.skip("no host C++ compiler")
    driver_cpp = tmp_path / "tkhand_replay.cpp"
    driver_cpp.write_text(
        r'''#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>

#include "src/controller.h"

class FakeOutput : public hand1::Output {
 public:
  bool set_pulse(uint8_t, uint8_t, uint16_t) override { return true; }
  void all_off() override {}
  void enable_outputs() override {}
  bool save_calibration(const hand1::Calibration &) override { return true; }
  bool board_setup(uint8_t) override { return true; }
  bool board_check(uint8_t) override { return true; }
  float rail_volts() override { return 5.5f; }
};

static int hex_val(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

int main() {
  FakeOutput out;
  hand1::Controller ctrl(out);
  hand1::LineReader reader;
  ctrl.begin(nullptr, 0);
  char reply[REPLY_MAX_LEN];
  std::string hex;
  while (std::getline(std::cin, hex)) {
    std::string raw;
    for (size_t i = 0; i + 1 < hex.size(); i += 2) {
      raw.push_back(static_cast<char>((hex_val(hex[i]) << 4) | hex_val(hex[i + 1])));
    }
    raw.push_back('\n');
    hand1::LineReader::Result res = hand1::LineReader::NONE;
    for (char c : raw) {
      res = reader.feed(c);
      if (res != hand1::LineReader::NONE) break;
    }
    if (res == hand1::LineReader::NONE) {
      std::cout << "<NONE>\n";
    } else if (res == hand1::LineReader::TOO_LONG) {
      std::cout << "ERR line too long\n";
    } else if (res == hand1::LineReader::BAD_BYTE) {
      std::cout << "ERR bad byte in line\n";
    } else {
      ctrl.handle(reader.line(), 0, reply, sizeof reply);
      std::cout << reply << "\n";
    }
  }
  return 0;
}
'''
    )
    exe = tmp_path / "tkhand_replay"
    comp = subprocess.run(
        [
            CXX, *HOST_CXX_FLAGS, *_sanitizer_flags(),
            "-I", str(HAND1_REPO / "firmware"),
            str(tk_src / "controller.cpp"),
            str(tk_src / "kinematics.cpp"),
            str(driver_cpp),
            "-o", str(exe),
        ],
        capture_output=True, text=True, timeout=120,
    )
    assert comp.returncode == 0, comp.stderr

    replay_lines = [
        "",
        "   ,\t ",
        "V\x00",
        "E\x00",
        "A" * 256 + "\x00",
        "A" * 257,
        "A" * 257 + "\x00",
        " " * 255 + "Q",
        " " * 256 + "Q",
        "E junk",
        "Q 1",
        "L foo",
        "EE",
        "\u00e9",
        "\u017f J01 5",
        "V",
        "V 42",
        "V abc9Z",
        "V " + "a" * 64,
        "V " + "a" * 65,
        "V " + "a" * 100,
        "V bad-1",
        "V a b",
        "P " + " ".join(["0"] * (n + 5)),
        "P " + " ".join(["0.0000000000000"] * n),
        "P " + " ".join(["999999.97"] + ["0"] * (n - 1)),
        "P " + " ".join(["-999999.97"] + ["0"] * (n - 1)),
        "P " + " ".join(["999999.96", "-999999.96"] + ["0"] * (n - 2)),
        "P " + " ".join(["15.0000001"] + ["0"] * (n - 1)),
        "P " + " ".join(["0", "-1e-29"] + ["0"] * (n - 2)),
        "P " + " ".join(["0", "-1e-35"] + ["0"] * (n - 2)),
        "P " + " ".join(["0", "-1e-46"] + ["0"] * (n - 2)),
        "P " + " ".join(["1_0"] + ["0"] * (n - 1)),
        "P " + " ".join(["\uff11\uff10"] + ["0"] * (n - 1)),
        "P " + " ".join(["0x10"] + ["0"] * (n - 1)),
        "P " + " ".join(["nan"] + ["0"] * (n - 1)),
        "P " + " ".join(["1e40"] + ["0"] * (n - 1)),
        "  p\t" + ",".join(["10"] * n),
        "  e  ",
        "X extra",
        "Q",
        "L",
        "  x  ",
        "Q",
    ]
    hex_input = "\n".join(line.encode("utf-8").hex() for line in replay_lines) + "\n"
    run = subprocess.run([str(exe)], input=hex_input, capture_output=True, text=True, timeout=60)
    assert run.returncode == 0 and run.stderr == "", run.stdout + run.stderr
    cpp_replies = run.stdout.splitlines()
    assert len(cpp_replies) == len(replay_lines)

    sim_h = SimHand1(lambda: 0)
    sim_replies: list[str] = []
    for line in replay_lines:
        try:
            sim_replies.append(sim_h.request(line))
        except LinkError:
            sim_replies.append("<NONE>")
    assert sim_replies == cpp_replies, (
        f"SimHand1 diverged from compiled hand1 C++ at {HAND1_REPO} "
        "(SimHand1 targets hand1 >= 51eef2a with V <seq> echo and |d| < 1e-30 float32 flush, not legacy ef18ba1)"
    )


# --- Round 15 (NEON-R14-3): Bound glove_ms to uint32 in GloveClient._state() ----------------------------
def test_r15_glove_client_bounds_glove_ms_to_uint32(tmp_path):
    """GloveClient._state() must enforce 0 <= glove_ms <= 0xFFFFFFFF (matching firmware uint32_t now_ms)
    so a corrupted 20-digit timestamp raises GloveError immediately instead of OverflowError in Recorder.save()."""
    import numpy as np

    from app.recorder import Recorder

    ang_cur = " ".join(["0.00"] * N) + " " + " ".join(["0"] * N)

    # Boundary valid uint32 values (0 and 0xFFFFFFFF) succeed and save cleanly without OverflowError.
    worn_q = f"OK en=0 reason=boot mode=worn cap_ma={P.WORN_CURRENT_CAP_MA} age_ms=0 bus=ok read_us=0 bus_err=0 homed=0"
    for valid_ms in (0, 0xFFFFFFFF):
        reply = f"S {valid_ms} 0 1 {ang_cur}"
        g = GloveClient(_CannedLink({"H": reply, "Q": worn_q}))
        st = g.heartbeat()
        assert st.glove_ms == valid_ms
        rec = Recorder(g)
        rec.sample_joints()
        out = rec.save(tmp_path / f"ms_{valid_ms}.npz")
        assert int(np.load(out)["glove_ms"][0]) == valid_ms

    # Values > 0xFFFFFFFF (including Neon R14's 20-digit 10**19 timestamp) raise GloveError immediately.
    for bad_ms in (0x100000000, 2**63, 10**19, 99999999999999999999):
        reply = f"S {bad_ms} 0 1 {ang_cur}"
        with pytest.raises(GloveError):
            GloveClient(_CannedLink({"H": reply})).heartbeat()


# --- Round 15 (OPUS-R14-1): Clean CLI exit 2 (no traceback) for all load_policy() failures -------------
def test_r15_opus1_cli_run_policy_load_errors_exit_2_without_traceback(tmp_path, monkeypatch, capsys):
    """ReplayPolicy must validate required .npz keys and archive integrity into clean ValueError (never raw
    KeyError, BadZipFile, or misleading pickle errors), and CLI `run` must turn all load_policy() failures
    into a clean exit-2 usage error before opening any link, with zero raw traceback."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    import numpy as np

    from app.link import HOME_COUNTS
    from app.policy import ReplayPolicy, load_policy

    # Construct malformed .npz test files.
    no_t_joint = tmp_path / "no_t_joint.npz"
    np.savez(no_t_joint, servo_deg=np.zeros((2, N)), joint_names=np.array(P.JOINT_NAMES))
    no_servo_deg = tmp_path / "no_servo_deg.npz"
    np.savez(no_servo_deg, t_joint=np.array([0, 10_000_000], np.int64), joint_names=np.array(P.JOINT_NAMES))
    no_names = tmp_path / "no_names.npz"
    np.savez(no_names, t_joint=np.array([0, 10_000_000], np.int64), servo_deg=np.zeros((2, N)))
    non_zip = tmp_path / "non_zip.npz"
    non_zip.write_text("not a zip archive")
    corrupt_zip = tmp_path / "corrupt_zip.npz"
    corrupt_zip.write_bytes(b"PK\x03\x04corrupt_zip_payload")
    npy_as_npz = tmp_path / "npy_as_npz.npz"
    with open(npy_as_npz, "wb") as f:
        np.save(f, np.zeros((2, N)))
    bad_dtype = tmp_path / "bad_dtype.npz"
    np.savez(bad_dtype, t_joint=np.array(["a", "b"]), servo_deg=np.zeros((2, N)), joint_names=np.array(P.JOINT_NAMES))
    dir_npz = tmp_path / "dir.npz"
    dir_npz.mkdir()
    missing_npz = tmp_path / "missing.npz"

    # 1. ReplayPolicy raises clean ValueError (never KeyError/BadZipFile/TypeError/pickled message).
    for bad_ep in (no_t_joint, no_servo_deg, no_names, non_zip, corrupt_zip, npy_as_npz, bad_dtype):
        with pytest.raises(ValueError, match="episode") as exc_info:
            ReplayPolicy(bad_ep)
        assert "pickled" not in str(exc_info.value).lower(), (bad_ep, exc_info.value)

    for bad_spec in (".rel:f", "app.policy:CAMERA_HZ"):
        with pytest.raises(ValueError, match="policy"):
            load_policy(bad_spec)

    # 2. cli.main() catches every load_policy() failure pre-link and exits 2 with zero link opens.
    valid_home = tmp_path / "home.json"
    valid_home.write_text(json.dumps([HOME_COUNTS] * N))
    link_opens: list[str] = []
    monkeypatch.setattr(cli, "SimLink", lambda *_a, **_kw: link_opens.append("sim"))
    monkeypatch.setattr(cli, "SerialLink", lambda *_a, **_kw: link_opens.append("serial"))

    opus_seven = (
        "bogus",
        "app.policy:",
        str(missing_npz),
        "nosuch.mod:f",
        "app.policy:nope",
        str(no_t_joint),
        str(non_zip),
    )
    extra_cases = (str(corrupt_zip), str(npy_as_npz), str(dir_npz), ".rel:f", "app.policy:CAMERA_HZ")
    for spec in (*opus_seven, *extra_cases):
        with pytest.raises(SystemExit) as exc_info:
            cli.main(["run", spec, "--sim", "--home", str(valid_home), "--seconds", "0.1"])
        assert exc_info.value.code == 2, (spec, exc_info.value.code)
        err = capsys.readouterr().err
        assert "cannot load policy" in err and "Traceback" not in err, (spec, err)
    assert link_opens == []

    # 3. End-to-end subprocess check on all 7 Opus R14 inputs: exit 2, clean error message, zero Traceback.
    repo_root = str(Path(__file__).resolve().parents[1])
    env = dict(os.environ, PYTHONPATH=repo_root, PYTHONDONTWRITEBYTECODE="1")
    for spec in opus_seven:
        proc = subprocess.run(
            [sys.executable, "-m", "app.main", "run", spec, "--sim", "--seconds", "0.1"],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30,
        )
        assert proc.returncode == 2, (spec, proc.returncode, proc.stderr)
        assert "cannot load policy" in proc.stderr and "Traceback" not in proc.stderr, (spec, proc.stderr)


# --- Round 15 (CARBON-R14-1): Hand1.command(goals) pre-TX validation & full CARBON-R14-1 probes -----------
def test_r15_carbon1_hand1_command_pre_tx_validation_and_probes():
    """Hand1.command(goals) must validate every HAND1_NAMES goal BEFORE calling link.request() (zero serial I/O
    on bad input), rejecting non-mappings, missing keys, bool, non-Real/non-Decimal, OverflowError/TypeError/ValueError
    from float(v), and non-finite values with ValueError, while accepting finite numbers.Real and Decimal.
    Also pins every CARBON-R14-1 adversarial probe on enable/stop/command/limits/loads."""
    import numbers
    from decimal import Decimal
    from fractions import Fraction

    import numpy as np

    from app.mapping import HAND1, HAND1_NAMES
    from app.teleop import Hand1

    class _SpyLink:
        def __init__(self, reply: str = "OK P clamped=0") -> None:
            self.reply = reply
            self.calls: list[str] = []

        def request(self, line: str) -> str:
            self.calls.append(line)
            return self.reply

    class _BadReal(numbers.Real):
        def __init__(self, exc: Exception) -> None:
            self._exc = exc

        def __float__(self) -> float:
            raise self._exc

        def __abs__(self): return self
        def __add__(self, other): return self
        def __ceil__(self): return 0
        def __eq__(self, other): return False
        def __floor__(self): return 0
        def __floordiv__(self, other): return 0
        def __le__(self, other): return False
        def __lt__(self, other): return False
        def __mod__(self, other): return 0
        def __mul__(self, other): return self
        def __neg__(self): return self
        def __pos__(self): return self
        def __pow__(self, exponent): return self
        def __radd__(self, other): return self
        def __rfloordiv__(self, other): return 0
        def __rmod__(self, other): return 0
        def __rmul__(self, other): return self
        def __round__(self, ndigits=None): return 0
        def __rpow__(self, base): return self
        def __rtruediv__(self, other): return self
        def __truediv__(self, other): return self
        def __trunc__(self): return 0

    n = len(HAND1_NAMES)
    base = dict.fromkeys(HAND1_NAMES, 0.0)

    # 1. Invalid inputs to Hand1.command(goals) raise ValueError with ZERO link.request() calls.
    spy = _SpyLink()
    h = Hand1(spy)

    # Non-mapping goals
    for bad_goals in (None, [0.0] * n, "0.0", 42):
        with pytest.raises(ValueError):
            h.command(bad_goals)  # type: ignore[arg-type]

    # Missing keys (empty dict, single missing key at start and end)
    for bad_goals in (
        {},
        {k: 0.0 for k in HAND1_NAMES[1:]},
        {k: 0.0 for k in HAND1_NAMES[:-1]},
    ):
        with pytest.raises(ValueError):
            h.command(bad_goals)

    # Bad per-joint values: bool, np.bool_, non-Real/Decimal, huge ints/Fractions/Decimals, NaN/Inf, failing __float__
    bad_values = (
        True,
        False,
        np.bool_(True),
        "0.0",
        None,
        1 + 0j,
        object(),
        float("nan"),
        float("inf"),
        float("-inf"),
        np.nan,
        np.inf,
        -np.inf,
        10**400,
        -(10**400),
        Fraction(10**400, 1),
        Decimal("NaN"),
        Decimal("sNaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
        Decimal("1e400"),
        Decimal("-1e400"),
        _BadReal(OverflowError("boom")),
        _BadReal(TypeError("boom")),
        _BadReal(ValueError("boom")),
    )
    for target_key in (HAND1_NAMES[0], HAND1_NAMES[-1]):
        for bad_val in bad_values:
            g = dict(base)
            g[target_key] = bad_val  # type: ignore[assignment]
            with pytest.raises(ValueError):
                h.command(g)

    assert spy.calls == [], f"serial I/O occurred on invalid goals: {spy.calls}"

    # 2. Valid finite numbers.Real and Decimal values are accepted and formatted cleanly.
    mixed = dict(base)
    mixed[HAND1_NAMES[0]] = 5
    mixed[HAND1_NAMES[1]] = 1.25
    mixed[HAND1_NAMES[2]] = Decimal("-2.50")
    mixed[HAND1_NAMES[3]] = Fraction(3, 4)
    mixed[HAND1_NAMES[4]] = np.float64(4.5)
    mixed[HAND1_NAMES[5]] = np.int64(-3)
    h.command(mixed)
    assert len(spy.calls) == 1
    assert spy.calls[0].startswith("P 5.00 1.25 -2.50 0.75 4.50 -3.00 ")

    # 3. Exact CARBON-R14-1 adversarial wire reply probes (enable, stop, command, limits, loads).
    with pytest.raises(RuntimeError):
        Hand1(_SpyLink("OK E \ufffd garbage")).enable()
    with pytest.raises(RuntimeError):
        Hand1(_SpyLink("OK X\x00corrupt")).stop()
    with pytest.raises(RuntimeError):
        Hand1(_SpyLink("OK P")).command(base)
    zeros_str = " ".join(["0.00"] * n)
    with pytest.raises(RuntimeError):
        Hand1(_SpyLink(f"Q 1 \ufffd not_an_int {zeros_str} | {zeros_str}")).loads()
    with pytest.raises(RuntimeError):
        Hand1(_SpyLink("Q 1 \ufffd bad_age " + " ".join(["1_0.00"] + ["0.00"] * (n - 1)) + f" | {zeros_str}")).loads()
    with pytest.raises(RuntimeError):
        Hand1(_SpyLink("Q 1 none 0 " + " ".join(["1_0.00"] + ["0.00"] * (n - 1)) + f" | {zeros_str}")).loads()
    good_l = "L" + ";".join(f" {code} {name} {lo:.2f} {hi:.2f} 0.00" for name, (code, lo, hi) in HAND1.items())
    for bad_l in (
        good_l.replace("-15.00", "-1_5.00"),
        good_l.replace("-15.00 15.00", "15.00 -15.00"),
        good_l.replace("-15.00 15.00", "15.00 15.00"),
        good_l + "\ufffd",
    ):
        with pytest.raises(RuntimeError):
            Hand1(_SpyLink(bad_l)).limits()


# --- Round 15 (CARBON-R14-2): Single clock sample in SimLink/SimHand1 + signed raw_read_ms clamp parity ---
def test_r15_carbon2_single_clock_and_read_dt_clamp_parity(tmp_path):
    """SimLink.request() and SimHand1.request() must sample their clocks ONCE per request and run every due
    tick <= now before handling the command; Controller::tick() and SimController.tick() must both clamp
    signed 32-bit (now_ms - last_read_ms_) < 0 to 0 with bit-for-bit C++/Python parity across -O0..-O3."""
    import subprocess
    from pathlib import Path

    from app.link import SimLink
    from app.mapping import HAND1_NAMES
    from app.sim import HOME_COUNTS, SimBus, SimController, SimGlove
    from app.teleop import SimHand1
    from tests.test_firmware import CXX, FW, HOST_CXX_FLAGS, _sanitizer_flags

    def _seq_clock(values: list[int]):
        idx = [0]

        def _read() -> int:
            i = idx[0]
            idx[0] += 1
            return values[min(i, len(values) - 1)]

        return _read, idx

    # 1. SimLink.request() samples clock ONCE and never lets handle("E", 11) overtake poll(9.9) or wrap rate[0].
    clk1, calls1 = _seq_clock([0, 9_900_000, 11_000_000, 12_000_000, 12_000_000])
    sg1 = SimGlove(None)
    sl1 = SimLink(sg1, clock=clk1)
    assert calls1[0] == 1  # __init__ read once
    sl1.request("E")
    assert calls1[0] == 2  # request() read clock ONCE (at 9 ms)
    sg1.deg[0] = 3.515625
    sl1.request("H")
    assert calls1[0] == 3  # request() read clock ONCE (at 11 ms -> poll runs tick(10), dt = 1 ms)
    # rate[0] = 3.515625 / 0.001 = 3515.625 deg/s (never wrapped to ~8.19e-7!)
    assert sg1.controller.rate[0] > 100.0

    # 2. SimLink.request() runs due bus-loss tick (30 ms) BEFORE handling T at 31 ms (exact CARBON-R14-2 probe).
    clk2, calls2 = _seq_clock([0, 0, 10_000_000, 20_000_000, 31_000_000])
    sg2 = SimGlove(None)
    sl2 = SimLink(sg2, clock=clk2)
    sl2.request("E")
    sg2.bus.power = False
    sl2.poll()  # tick(10): bus_errors=1
    sl2.poll()  # tick(20): bus_errors=2
    assert sg2.controller.enabled
    rep_bus = sl2.request("T " + " ".join(["100"] * N))  # samples 31 ms -> runs tick(30) (bus release) BEFORE T!
    assert rep_bus == "ERR disabled: bus" and not sg2.controller.enabled

    # Also test a continuously advancing clock straddling 29.9 ms -> 31.0 ms (old code read 29.9 in poll, 31 in handle).
    clk2b, calls2b = _seq_clock([0, 0, 10_000_000, 20_000_000, 29_900_000, 31_000_000])
    sg2b = SimGlove(None)
    sl2b = SimLink(sg2b, clock=clk2b)
    sl2b.request("E")
    sg2b.bus.power = False
    sl2b.poll()
    sl2b.poll()
    # At 29.9 ms (single sample), T runs at 29 ms (tick 30 not yet due); next request at 31 ms runs tick(30) first.
    assert sl2b.request("T " + " ".join(["100"] * N)).startswith("S 29 1 ")
    assert sl2b.request("T " + " ".join(["100"] * N)) == "ERR disabled: bus"
    assert not sg2b.controller.enabled

    # 3. SimLink.request() runs due 0x80 HW-error alert tick BEFORE handling T at 11 ms.
    clk_hw, _ = _seq_clock([0, 0, 11_000_000])
    sg_hw = SimGlove(None)
    sl_hw = SimLink(sg_hw, clock=clk_hw)
    sl_hw.request("E")
    sg_hw.bus.servo[0].hw_error = 0x20
    rep_hw = sl_hw.request("T " + " ".join(["100"] * N))
    assert rep_hw == "ERR disabled: fault" and not sg_hw.controller.enabled

    # 4. SimHand1.request() samples clock_ms() ONCE and runs due board/rail fault ticks BEFORE handling Q.
    h_clk, h_calls = _seq_clock([0, 0, 0, 11])
    sh = SimHand1(h_clk)
    assert h_calls[0] == 1
    assert sh.request("P " + " ".join(["0"] * len(HAND1_NAMES))) == "OK P clamped=0"
    assert h_calls[0] == 2
    assert sh.request("E") == "OK E"
    assert h_calls[0] == 3
    sh.fail("board")
    q_board = sh.request("Q")
    assert h_calls[0] == 4  # single clock read per request()
    assert q_board.startswith("Q 0 board "), q_board

    # Rail fault (3 periods = 30 ms) must trip BEFORE handling Q at 31 ms.
    r_clk, r_calls = _seq_clock([0, 0, 0, 31])
    sh_rail = SimHand1(r_clk)
    assert sh_rail.request("P " + " ".join(["0"] * len(HAND1_NAMES))) == "OK P clamped=0"
    assert sh_rail.request("E") == "OK E"
    sh_rail.fail("rail")
    q_rail = sh_rail.request("Q")
    assert r_calls[0] == 4
    assert q_rail.startswith("Q 0 rail "), q_rail

    # Also verify CARBON-R14-2's exact ticking sequence [0, 0, 0, 0, 0, 9, 11]: single read never returns
    # timestamp 11 with enabled=1 after fail("board")!
    h_clk2, _ = _seq_clock([0, 0, 0, 9, 11])
    sh2 = SimHand1(h_clk2)
    sh2.request("P " + " ".join(["0"] * len(HAND1_NAMES)))
    sh2.request("E")
    sh2.fail("board")
    q_9 = sh2.request("Q")  # sampled once at 9 ms -> timestamp 9 (10 ms tick not due yet)
    assert q_9.startswith("Q 1 none 9 "), q_9
    q_11 = sh2.request("Q")  # sampled once at 11 ms -> 10 ms board tick runs first -> disabled
    assert q_11.startswith("Q 0 board 11 "), q_11

    # 5. Python SimController direct out-of-order now_ms < last_read_ms_ + wraparound checks.
    def _run_py_read_dt_cases() -> list[str]:
        out: list[str] = []
        # Case A: now_ms = 10 < last_read_ms_ = 11 (-1 ms) then normal forward tick at 20 ms
        bus = SimBus()
        c = SimController(bus, False)
        c.begin(0)
        bus.servo[0].position = HOME_COUNTS + 144
        c.handle("E", 11)
        c.handle("P 10 0 0 0 0 0 0 0 0 0 0 0 0", 11)
        bus.servo[0].position = HOME_COUNTS + 128
        c.tick(10)
        out.append(f"A1 en={int(c.enabled)} goal={bus.servo[0].goal} rate={c.rate[0]:.6f}")
        bus.servo[0].position = HOME_COUNTS + 144
        c.tick(20)
        out.append(f"A2 en={int(c.enabled)} goal={bus.servo[0].goal} rate={c.rate[0]:.6f}")

        # Case B: backward across 0 (last_read_ms = 2, now_ms = 0xFFFFFFFE -> -4 ms)
        bus = SimBus()
        c = SimController(bus, False)
        c.begin(0xFFFFFFF2)
        bus.servo[0].position = HOME_COUNTS + 144
        c.handle("E", 0xFFFFFFF2)
        c.handle("P 10 0 0 0 0 0 0 0 0 0 0 0 0", 0xFFFFFFF2)
        c.tick(0xFFFFFFFC)
        c.tick(2)
        bus.servo[0].position = HOME_COUNTS + 128
        c.tick(0xFFFFFFFE)
        out.append(f"B en={int(c.enabled)} goal={bus.servo[0].goal} rate={c.rate[0]:.6f}")

        # Case C: exact INT32_MIN delta (0x80000000 -> negative -> clamped to 0)
        bus = SimBus()
        c = SimController(bus, False)
        c.begin(0x80000000)
        bus.servo[0].position = HOME_COUNTS + 144
        c.handle("E", 0x80000000)
        c.handle("P 10 0 0 0 0 0 0 0 0 0 0 0 0", 0x80000000)
        c.tick(0x8000000A)
        bus.servo[0].position = HOME_COUNTS + 128
        c.tick(0x0000000A)
        out.append(f"C en={int(c.enabled)} goal={bus.servo[0].goal} rate={c.rate[0]:.6f}")

        # Case D: forward wraparound across UINT32_MAX (0xFFFFFFFC -> 6, +10 ms)
        bus = SimBus()
        c = SimController(bus, False)
        c.begin(0xFFFFFFF2)
        bus.servo[0].position = HOME_COUNTS + 144
        c.handle("E", 0xFFFFFFF2)
        c.handle("P 10 0 0 0 0 0 0 0 0 0 0 0 0", 0xFFFFFFF2)
        c.tick(0xFFFFFFFC)
        bus.servo[0].position = HOME_COUNTS + 128
        c.tick(6)
        out.append(f"D en={int(c.enabled)} goal={bus.servo[0].goal} rate={c.rate[0]:.6f}")
        return out

    py_lines = _run_py_read_dt_cases()
    assert py_lines == [
        "A1 en=1 goal=-38 rate=0.000000",
        f"A2 en=1 goal={-P.WORN_CURRENT_CAP_MA} rate=140.625000",
        "B en=1 goal=-38 rate=0.000000",
        "C en=1 goal=-38 rate=0.000000",
        "D en=1 goal=47 rate=-140.625000",
    ], py_lines

    # 6. C++ vs Python bit-for-bit parity across -O0..-O3 (-ffp-contract=off) and fatal ASan+UBSan.
    if not CXX:
        pytest.skip("no host C++ compiler")
    driver = tmp_path / "read_dt_parity.cpp"
    driver.write_text(
        r'''#include <cstdio>
#include "fake_bus.hpp"

int main() {
  char reply[512];
  // Case A: now_ms = 10 < last_read_ms_ = 11 (-1 ms), then forward tick at 20 ms
  {
    FakeBus bus;
    glove1::Controller c(bus, false);
    c.begin(0);
    bus.servo[0].position = glove1::HOME_COUNTS + 144;
    c.handle("E", 11, reply, sizeof reply);
    c.handle("P 10 0 0 0 0 0 0 0 0 0 0 0 0", 11, reply, sizeof reply);
    bus.servo[0].position = glove1::HOME_COUNTS + 128;
    c.tick(10);
    std::printf("A1 en=%d goal=%d\n", c.enabled() ? 1 : 0, (int)bus.servo[0].goal);
    bus.servo[0].position = glove1::HOME_COUNTS + 144;
    c.tick(20);
    std::printf("A2 en=%d goal=%d\n", c.enabled() ? 1 : 0, (int)bus.servo[0].goal);
  }
  // Case B: backward across 0 (last_read_ms_ = 2, now_ms = 0xFFFFFFFE)
  {
    FakeBus bus;
    glove1::Controller c(bus, false);
    c.begin(0xFFFFFFF2u);
    bus.servo[0].position = glove1::HOME_COUNTS + 144;
    c.handle("E", 0xFFFFFFF2u, reply, sizeof reply);
    c.handle("P 10 0 0 0 0 0 0 0 0 0 0 0 0", 0xFFFFFFF2u, reply, sizeof reply);
    c.tick(0xFFFFFFFCu);
    c.tick(2u);
    bus.servo[0].position = glove1::HOME_COUNTS + 128;
    c.tick(0xFFFFFFFEu);
    std::printf("B en=%d goal=%d\n", c.enabled() ? 1 : 0, (int)bus.servo[0].goal);
  }
  // Case C: exact INT32_MIN delta (0x80000000u)
  {
    FakeBus bus;
    glove1::Controller c(bus, false);
    c.begin(0x80000000u);
    bus.servo[0].position = glove1::HOME_COUNTS + 144;
    c.handle("E", 0x80000000u, reply, sizeof reply);
    c.handle("P 10 0 0 0 0 0 0 0 0 0 0 0 0", 0x80000000u, reply, sizeof reply);
    c.tick(0x8000000Au);
    bus.servo[0].position = glove1::HOME_COUNTS + 128;
    c.tick(0x0000000Au);
    std::printf("C en=%d goal=%d\n", c.enabled() ? 1 : 0, (int)bus.servo[0].goal);
  }
  // Case D: forward wraparound across UINT32_MAX (0xFFFFFFFCu -> 6u)
  {
    FakeBus bus;
    glove1::Controller c(bus, false);
    c.begin(0xFFFFFFF2u);
    bus.servo[0].position = glove1::HOME_COUNTS + 144;
    c.handle("E", 0xFFFFFFF2u, reply, sizeof reply);
    c.handle("P 10 0 0 0 0 0 0 0 0 0 0 0 0", 0xFFFFFFF2u, reply, sizeof reply);
    c.tick(0xFFFFFFFCu);
    bus.servo[0].position = glove1::HOME_COUNTS + 128;
    c.tick(6u);
    std::printf("D en=%d goal=%d\n", c.enabled() ? 1 : 0, (int)bus.servo[0].goal);
  }
  return 0;
}
'''
    )
    root = Path(__file__).resolve().parents[1]
    expected_cpp = [line.rsplit(" rate=", 1)[0] for line in py_lines]

    configs: list[tuple[str, list[str]]] = [
        ("asan+ubsan", [*HOST_CXX_FLAGS, *_sanitizer_flags()]),
        *[(opt, [*HOST_CXX_FLAGS, opt]) for opt in ("-O0", "-O1", "-O2", "-O3")],
    ]
    for label, flags in configs:
        exe = tmp_path / f"read_dt_{label.replace('+', '_')}"
        comp = subprocess.run(
            [CXX, *flags, "-I", str(FW), "-I", str(root / "tests"),
             str(FW / "src" / "controller.cpp"), str(driver), "-o", str(exe)],
            capture_output=True, text=True, timeout=120,
        )
        assert comp.returncode == 0, f"{label}: {comp.stderr}"
        run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
        assert run.returncode == 0 and run.stderr == "", f"{label}: {run.stdout + run.stderr}"
        assert run.stdout.splitlines() == expected_cpp, f"{label}: {run.stdout.splitlines()} != {expected_cpp}"


# --- Round 16 (NEON-R15-1): Recorder.record() enforces GloveClient.check(allow_execution=False) ----------
def test_r16_neon1_recorder_record_enforces_glove_check_and_aborts_enabled_first():
    """Direct Recorder.record() must enforce GloveClient.check(allow_execution=False) so an execution-mode
    controller (318 mA cap), wrong cap_ma, or mismatched flashed joint table is refused even outside CLI,
    while still sending X first if joints are currently enabled."""
    from app.recorder import Recorder

    # 1. Disabled execution-mode controller (318 mA cap) is refused directly by Recorder.record().
    clk, sim, link, glove = _rig(cli.demo_operator, execution_mode=True)
    rec = Recorder(glove, clock=clk, sleep=lambda s: (clk.advance_ms(max(s, 0.001) * 1000), link.poll()))
    with pytest.raises(GloveError, match="execution"):
        rec.record(0.05)
    assert len(rec.joint) == 0 and not sim.controller.enabled

    # 2. Enabled execution-mode controller driving 318 mA STILL releases via X first and raises enabled error.
    glove.enable()
    glove.torque([float(P.EXEC_CURRENT_CAP_MA)] * N)
    clk.advance_ms(20)
    link.poll()
    assert sim.controller.enabled and all(s.goal != 0 for s in sim.bus.servo)
    with pytest.raises(GloveError, match="enabled"):
        rec.record(0.05)
    assert not sim.controller.enabled and all(s.torque == 0 and s.goal == 0 for s in sim.bus.servo)
    assert len(rec.joint) == 0

    # 3. Mismatched L joint table (wrong bounds and wrong order) is refused directly by Recorder.record().
    good_q = f"OK en=0 reason=boot mode=worn cap_ma={P.WORN_CURRENT_CAP_MA} age_ms=0 bus=ok read_us=0 bus_err=0 homed=0"
    bad_bounds_l = "OK index_abd=-99.00:99.00 " + " ".join(f"{j.name}={j.lo:.2f}:{j.hi:.2f}" for j in P.JOINTS[1:])
    reversed_l = "OK " + " ".join(f"{j.name}={j.lo:.2f}:{j.hi:.2f}" for j in reversed(P.JOINTS))
    for bad_l in (bad_bounds_l, reversed_l):
        tclk = ManualClock(1_000_000_000)
        rec_l = Recorder(GloveClient(_CannedLink({"Q": good_q, "L": bad_l}), tclk), clock=tclk)
        with pytest.raises(GloveError, match="limits|order"):
            rec_l.record(0.05)
        assert len(rec_l.joint) == 0

    # 4. Wrong cap_ma in worn mode is refused directly by Recorder.record().
    good_l = "OK " + " ".join(f"{j.name}={j.lo:.2f}:{j.hi:.2f}" for j in P.JOINTS)
    bad_cap_q = f"OK en=0 reason=boot mode=worn cap_ma={P.EXEC_CURRENT_CAP_MA} age_ms=0 bus=ok read_us=0 bus_err=0 homed=0"
    tclk2 = ManualClock(1_000_000_000)
    rec_cap = Recorder(GloveClient(_CannedLink({"Q": bad_cap_q, "L": good_l}), tclk2), clock=tclk2)
    with pytest.raises(GloveError, match="cap"):
        rec_cap.record(0.05)
    assert len(rec_cap.joint) == 0


# --- Round 16 (NEON-R15-3, CARBON-R15-1): ReplayPolicy corrupt deflate, dtypes & overflow ----------------
def test_r16_neon3_carbon1_replay_policy_corrupt_deflate_dtypes_and_overflow(tmp_path):
    """ReplayPolicy must convert zlib.error/OSError on corrupt compressed .npz or directory/missing paths
    into clean ValueError (so CLI `run` exits 2 with zero traceback), reject bool/complex/string/object
    dtypes for t_joint and servo_deg, check overflow-free monotonicity without np.diff wraparound, and
    reject non-finite t - t[0]."""
    import os
    import subprocess
    import sys
    import warnings
    from pathlib import Path

    import numpy as np

    from app.policy import ReplayPolicy

    names = np.array(P.JOINT_NAMES)

    # 1. Bit-flipped np.savez_compressed deflate stream -> clean ValueError and CLI exit 2 (no traceback).
    comp = tmp_path / "comp100.npz"
    np.savez_compressed(
        comp,
        t_joint=np.arange(100, dtype=np.int64) * 10_000_000,
        servo_deg=np.linspace(0.0, 10.0, 100 * N).reshape(100, N),
        joint_names=names,
    )
    raw = bytearray(comp.read_bytes())
    raw[80] ^= 0xFF
    raw[81] ^= 0xFF
    raw[82] ^= 0xFF
    bad_deflate = tmp_path / "bad_deflate.npz"
    bad_deflate.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="episode"):
        ReplayPolicy(bad_deflate)

    repo_root = str(Path(__file__).resolve().parents[1])
    env = dict(os.environ, PYTHONPATH=repo_root, PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run(
        [sys.executable, "-m", "app.main", "run", str(bad_deflate), "--sim", "--seconds", "0.1"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 2, (proc.returncode, proc.stderr)
    assert "cannot load policy" in proc.stderr and "Traceback" not in proc.stderr

    # 2. Directory path and missing path -> clean ValueError (never raw IsADirectoryError/FileNotFoundError).
    dir_ep = tmp_path / "dir_ep.npz"
    dir_ep.mkdir()
    for bad_path in (dir_ep, tmp_path / "missing_ep.npz"):
        with pytest.raises(ValueError, match="episode"):
            ReplayPolicy(bad_path)

    # 3. Overflowing / decreasing timestamps & non-real dtypes rejected with zero RuntimeWarning/ComplexWarning.
    bad_cases = {
        "dec_u64.npz": {"t_joint": np.array([1000, 500], np.uint64), "servo_deg": np.zeros((2, N)), "joint_names": names},
        "dec_i64_wrap.npz": {"t_joint": np.array([2**62 + 1, -(2**62)], np.int64), "servo_deg": np.zeros((2, N)), "joint_names": names},
        "dec_i64_hi_uptime.npz": {"t_joint": np.array([2**53 + 1, 2**53], np.int64), "servo_deg": np.zeros((2, N)), "joint_names": names},
        "inf_f64_span.npz": {"t_joint": np.array([-1e308, 1e308], np.float64), "servo_deg": np.zeros((2, N)), "joint_names": names},
        "complex_servo.npz": {"t_joint": np.array([0, 10_000_000], np.int64), "servo_deg": np.ones((2, N), np.complex128) * (1 + 2j), "joint_names": names},
        "bool_servo.npz": {"t_joint": np.array([0, 10_000_000], np.int64), "servo_deg": np.ones((2, N), bool), "joint_names": names},
        "str_servo.npz": {"t_joint": np.array([0, 10_000_000], np.int64), "servo_deg": np.full((2, N), "1.0"), "joint_names": names},
        "bool_t.npz": {"t_joint": np.array([False, True], bool), "servo_deg": np.zeros((2, N)), "joint_names": names},
        "complex_t.npz": {"t_joint": np.array([0j, 1j], np.complex128), "servo_deg": np.zeros((2, N)), "joint_names": names},
        "names_2d.npz": {"t_joint": np.array([0, 10_000_000], np.int64), "servo_deg": np.zeros((2, N)), "joint_names": names.reshape(1, N)},
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for fname, payload in bad_cases.items():
            p = tmp_path / fname
            np.savez(p, **payload)
            with pytest.raises(ValueError, match="episode"):
                ReplayPolicy(p)
        # Positive control: strictly increasing wide-span int64 [-(2**62)-1, 2**62] (where np.diff overflowed!) succeeds cleanly.
        wide_i64 = tmp_path / "wide_i64.npz"
        np.savez(
            wide_i64,
            t_joint=np.array([-(2**62) - 1, 2**62], np.int64),
            servo_deg=np.vstack([np.zeros(N), np.full(N, 12.5)]),
            joint_names=names,
        )
        rp = ReplayPolicy(wide_i64)
        assert rp.t.shape == (2,) and rp.t[0] == 0.0 and np.all(np.isfinite(rp.t)) and rp.t[1] > 0.0
        assert float(rp.act({"t": rp.t[1]})[0]) == pytest.approx(12.5)
    assert caught == [], [str(w.message) for w in caught]


# --- Round 16 (NEON-R15-2, CARBON-R15-3): Hand1.command() clips large finite floats for wire safety -----
def test_r16_neon2_carbon3_hand1_command_clips_large_finite_goals_for_wire():
    """Hand1.command() must clip validated finite floats to [-9999.0, 9999.0] before wire formatting so large
    finite goals (999999.97, 1e6, 1e20, 1e300, -1e300) stay <= HAND1_LINE_MAX_LEN (256) and < 1e6f."""
    from decimal import Decimal

    from app.mapping import HAND1, HAND1_NAMES
    from app.teleop import HAND1_LINE_MAX_LEN, Hand1, SimHand1

    sent: list[str] = []
    sim = SimHand1(lambda: 0)

    class _SpyLink:
        def request(self, line: str) -> str:
            sent.append(line)
            return sim.request(line)

    h = Hand1(_SpyLink())
    base = dict.fromkeys(HAND1_NAMES, 0.0)

    for val in (999999.97, -999999.97, 1e6, -1e6, 1e20, 1e300, -1e300):
        sent.clear()
        g = dict(base)
        g["index_mcp_flex"] = val
        h.command(g)
        assert len(sent) == 1 and len(sent[0]) <= HAND1_LINE_MAX_LEN, (val, len(sent[0]))
        expected_goal = HAND1["index_mcp_flex"][2] if val > 0 else HAND1["index_mcp_flex"][1]
        assert sim.goal["index_mcp_flex"] == expected_goal

    # All 18 joints simultaneously at extreme finite values still stay well within 256 bytes and clamp all 18.
    for val in (1e300, -1e300):
        sent.clear()
        h.command(dict.fromkeys(HAND1_NAMES, val))
        assert len(sent) == 1 and len(sent[0]) <= 163 <= HAND1_LINE_MAX_LEN
        for name, (_, lo, hi) in HAND1.items():
            assert sim.goal[name] == (hi if val > 0 else lo)

    # Non-finite and overflow-on-float inputs still raise ValueError with zero wire TX.
    sent.clear()
    for bad in (float("inf"), float("-inf"), float("nan"), 10**400, Decimal("1e400"), True):
        g = dict(base)
        g["index_mcp_flex"] = bad  # type: ignore[assignment]
        with pytest.raises(ValueError):
            h.command(g)
    assert sent == []


# --- Round 16 (NEON-R15-4): load_policy() & Runner.__init__() require callable .act pre-link ------------
def test_r16_neon4_load_policy_and_runner_validate_callable_act_pre_link(monkeypatch, capsys, tmp_path):
    """load_policy() and Runner.__init__() must reject policies lacking a callable .act method with ValueError
    BEFORE CLI `run` opens any serial link or energizes servos."""
    import types

    from app.policy import Runner, load_policy

    # 1. load_policy() refuses a factory returning an object without a callable .act method.
    with pytest.raises(ValueError, match="act"):
        load_policy("builtins:dict")

    # 2. Runner.__init__() refuses policies missing .act or with non-callable .act.
    _, sim, _, glove = _rig(None, execution_mode=True)
    for bad_policy in (object(), {}, None, types.SimpleNamespace(act=42)):
        with pytest.raises(ValueError, match="act"):
            Runner(glove, bad_policy, allow_execution=True)
    assert not sim.controller.enabled

    # 3. CLI `run builtins:dict` exits 2 via ap.error BEFORE opening SerialLink/SimLink or calling enable().
    home = tmp_path / "home.json"
    home.write_text(json.dumps([2048] * N))
    opens: list[str] = []
    monkeypatch.setattr(cli, "SimLink", lambda *_a, **_kw: opens.append("sim"))
    monkeypatch.setattr(cli, "SerialLink", lambda *_a, **_kw: opens.append("serial"))
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["run", "builtins:dict", "--port", "/dev/nonexistent", "--home", str(home), "--seconds", "0.1"])
    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert "cannot load policy" in err and "Traceback" not in err
    assert opens == []


# --- Round 16 (CARBON-R15-2): CLI mutual exclusion, stray args, and pre-link record/home path validation -
def test_r16_carbon2_cli_mutual_exclusion_stray_args_and_record_path_validation(tmp_path, monkeypatch, capsys):
    """app/main.py must enforce --sim vs --port/--hand1-port mutual exclusion, reject stray positional args
    and unused subcommand flags, and validate record/home output paths pre-link (exit 2, zero link opens);
    Recorder.save() must reject directories and normalize returned path to .npz."""
    from app.recorder import Recorder

    opens: list[str] = []
    monkeypatch.setattr(cli, "SimLink", lambda *_a, **_kw: opens.append("sim"))
    monkeypatch.setattr(cli, "SerialLink", lambda *_a, **_kw: opens.append("serial"))

    demos_dir = tmp_path / "demos"
    demos_dir.mkdir()
    dir_npz = tmp_path / "out_dir.npz"
    dir_npz.mkdir()
    sibling_dir_npz = tmp_path / "foo.npz"
    sibling_dir_npz.mkdir()
    reg_file = tmp_path / "not_a_dir"
    reg_file.write_text("x")
    broken_link = tmp_path / "broken_dir"
    broken_link.symlink_to(tmp_path / "nonexistent_target")

    bad_argvs = [
        # Mutual exclusion: --sim with --port or --hand1-port
        ["info", "--sim", "--port", "/dev/fake"],
        ["info", "--sim", "--port", ""],
        ["hold", "index_pip=50", "--sim", "--port", "/dev/fake", "--seconds", "0.1"],
        ["teleop", "--sim", "--port", "/dev/fake", "--seconds", "0.1"],
        ["teleop", "--sim", "--hand1-port", "/dev/h1", "--seconds", "0.1"],
        ["record", str(tmp_path / "ok.npz"), "--sim", "--port", "/dev/fake", "--seconds", "0.1"],
        ["home", "--sim", "--port", "/dev/fake", "--home", str(tmp_path / "h.json")],
        # Stray positional target on commands that take none
        ["info", "stray", "--sim"],
        ["home", "stray", "--sim", "--home", str(tmp_path / "h.json")],
        ["teleop", "/dev/ttyACM1", "--sim", "--seconds", "0.1"],
        # Unused flags on wrong subcommands
        ["info", "--sim", "--hand1-port", "/dev/h1"],
        ["record", str(tmp_path / "ok.npz"), "--port", "/dev/fake", "--hand1-port", "/dev/h1"],
        ["info", "--sim", "--allow-curled"],
        ["hold", "index_pip=50", "--sim", "--allow-curled", "--seconds", "0.1"],
        ["info", "--sim", "--gain", "1.0"],
        ["record", str(tmp_path / "ok.npz"), "--sim", "--gain", "0.5", "--seconds", "0.1"],
        ["info", "--sim", "--seconds", "5"],
        ["home", "--sim", "--home", str(tmp_path / "h.json"), "--seconds", "5"],
        # Pre-link record output path validation
        ["record", str(demos_dir), "--sim", "--seconds", "0.1"],
        ["record", str(dir_npz), "--sim", "--seconds", "0.1"],
        ["record", str(tmp_path / "foo"), "--sim", "--seconds", "0.1"],  # foo.npz is an existing dir
        ["record", str(tmp_path / "trailing") + "/", "--sim", "--seconds", "0.1"],
        ["record", str(reg_file / "ep.npz"), "--sim", "--seconds", "0.1"],
        ["record", str(reg_file / "sub" / "ep.npz"), "--sim", "--seconds", "0.1"],
        ["record", str(broken_link / "ep.npz"), "--sim", "--seconds", "0.1"],
        # Pre-link home --home ancestor validation
        ["home", "--sim", "--home", str(reg_file / "home.json")],
        ["home", "--sim", "--home", str(broken_link / "home.json")],
    ]
    for argv in bad_argvs:
        with pytest.raises(SystemExit) as exc_info:
            cli.main(argv)
        assert exc_info.value.code == 2, (argv, exc_info.value.code)
        err = capsys.readouterr().err
        assert "Traceback" not in err, (argv, err)
    assert opens == []
    assert not (tmp_path / "demos.npz").exists()

    # Recorder.save() direct checks: rejects directories / invalid parents, normalizes returned Path to .npz.
    clk, _, _, glove = _rig(cli.demo_operator)
    rec = Recorder(glove, clock=clk)
    for bad_out in (demos_dir, dir_npz, tmp_path / "foo", reg_file / "ep.npz", broken_link / "ep.npz"):
        with pytest.raises(ValueError):
            rec.save(bad_out)
    saved = rec.save(tmp_path / "no_ext")
    assert saved == tmp_path / "no_ext.npz" and saved.exists()


# --- Round 16 (CARBON-R15-4, OPUS-R16-1): SimHand1 32-bit rollover, backward jitter, self.limits, H & V parity -
def test_r16_carbon4_sim_hand1_rollover_jitter_limits_and_h_v_parity(tmp_path):
    """SimHand1 must implement uint32 clock wraparound and backward-jitter clamping (so Q since_ms is never
    negative), validate non-str requests with ValueError before _run, clamp P goals to self.limits, and
    support H (OK H, refreshes _last_cmd) and V / V <seq> matching compiled hand1 C++ (>= 51eef2a)."""
    import subprocess

    from app.mapping import HAND1, HAND1_NAMES
    from app.teleop import Hand1, SimHand1
    from tests.test_firmware import CXX, HOST_CXX_FLAGS, _sanitizer_flags
    from tests.test_mapping import HAND1_REPO

    n = len(HAND1_NAMES)
    p_zero = "P " + " ".join(["0"] * n)

    # 1. 32-bit rollover 0xFFFFFFF0 -> 4 -> 0x20 -> 0x120 (timeout across rollover).
    now = [0xFFFFFFF0]
    sh = SimHand1(lambda: now[0])
    assert sh.request(p_zero) == "OK P clamped=0"
    assert sh.request("E") == "OK E"
    now[0] = 4
    q_roll = sh.request("Q")
    assert q_roll.split()[:4] == ["Q", "1", "none", "20"], q_roll
    assert Hand1(sh).loads() == dict.fromkeys(HAND1_NAMES, 0.0)
    now[0] = 0x00000120  # 304 ms after 0xFFFFFFF0 -> timeout
    q_to = sh.request("Q")
    assert q_to.split()[:4] == ["Q", "0", "timeout", "304"], q_to

    # 2. Backward clock jitter (11 -> 10, and 2 -> 0xFFFFFFFE): never negative since_ms, never hangs.
    now2 = [11]
    sh2 = SimHand1(lambda: now2[0])
    sh2.request(p_zero)
    sh2.request("E")
    now2[0] = 10
    q_back = sh2.request("Q")
    since_back = int(q_back.split()[3])
    assert 0 <= since_back <= 0xFFFFFFFF, q_back

    # Large disabled forward jump completes instantaneously (O(1)).
    now3 = [0]
    sh3 = SimHand1(lambda: now3[0])
    now3[0] = 0x70000000
    assert sh3.request("Q").split()[:4] == ["Q", "0", "boot", str(0x70000000)]

    # 3. Non-str request raises ValueError before reading clock.
    calls = [0]
    sh4 = SimHand1(lambda: (calls.__setitem__(0, calls[0] + 1), 0)[1])
    before = calls[0]
    for bad in (None, 123, b"Q"):
        with pytest.raises(ValueError):
            sh4.request(bad)  # type: ignore[arg-type]
    assert calls[0] == before

    # 4. P uses self.limits for joint order, error code, and clamping bounds.
    sh5 = SimHand1(lambda: 0)
    sh5.limits = dict(HAND1, index_mcp_flex=("X02", 0.0, 45.0))
    assert sh5.request("P 0 60 " + " ".join(["0"] * (n - 2))) == "OK P clamped=1"
    assert sh5.goal["index_mcp_flex"] == 45.0
    assert sh5.request("P 0 nan " + " ".join(["0"] * (n - 2))) == "ERR bad angle for X02"

    # 5. H (OK H, refreshes _last_cmd) and V / V <seq> (does NOT refresh _last_cmd).
    now_hv = [0]
    sh_hv = SimHand1(lambda: now_hv[0])
    assert sh_hv.request(p_zero) == "OK P clamped=0"
    assert sh_hv.request("E") == "OK E"
    now_hv[0] = 200
    assert sh_hv.request("H") == "OK H"
    assert sh_hv.request("h") == "OK H"
    now_hv[0] = 400  # 200 ms since H (400 ms since E): still enabled!
    assert sh_hv.request("Q").split()[:4] == ["Q", "1", "none", "200"]
    assert sh_hv.request("V") == "V hand1 0.1.0"
    assert sh_hv.request("v") == "V hand1 0.1.0"
    assert sh_hv.request("V 42") == "V hand1 0.1.0 42"
    assert sh_hv.request("V abc9Z") == "V hand1 0.1.0 abc9Z"
    for bad_hv in ("H extra", "V bad-1", "V a b", "V \u0661"):
        assert sh_hv.request(bad_hv) == "ERR unknown command or wrong arguments", bad_hv
    now_hv[0] = 510  # 310 ms since H (V did NOT refresh _last_cmd): timed out!
    assert sh_hv.request("Q").split()[:4] == ["Q", "0", "timeout", "310"]

    # 6. Cross-repo differential parity against compiled hand1 C++ (>= 51eef2a) across 0xFFFFFFF0 -> 0x20 -> 0x120 rollover + H/V/V <seq>.
    tk_src = HAND1_REPO / "firmware" / "src"
    if not (tk_src / "controller.cpp").exists():
        pytest.skip(f"no hand1 checkout at {HAND1_REPO}")
    if not CXX:
        pytest.skip("no host C++ compiler")
    driver_cpp = tmp_path / "tkhand_rollover_replay.cpp"
    driver_cpp.write_text(
        r'''#include <cstdint>
#include <iostream>
#include <sstream>
#include <string>

#include "src/controller.h"

class FakeOutput : public hand1::Output {
 public:
  bool set_pulse(uint8_t, uint8_t, uint16_t) override { return true; }
  void all_off() override {}
  void enable_outputs() override {}
  bool save_calibration(const hand1::Calibration &) override { return true; }
  bool board_setup(uint8_t) override { return true; }
  bool board_check(uint8_t) override { return true; }
  float rail_volts() override { return 5.5f; }
};

int main() {
  FakeOutput out;
  hand1::Controller ctrl(out);
  uint32_t last_tick = 0xFFFFFFF0u;
  ctrl.begin(nullptr, last_tick);
  char reply[REPLY_MAX_LEN];
  std::string row;
  while (std::getline(std::cin, row)) {
    std::istringstream iss(row);
    uint32_t now_ms = 0;
    iss >> now_ms;
    std::string cmd;
    std::getline(iss, cmd);
    if (!cmd.empty() && cmd[0] == ' ') cmd.erase(0, 1);
    uint32_t dt = now_ms - last_tick;
    if (dt < 0x80000000u) {
      while (dt >= CONTROL_PERIOD_MS) {
        last_tick += CONTROL_PERIOD_MS;
        dt -= CONTROL_PERIOD_MS;
        ctrl.tick(last_tick);
      }
    }
    ctrl.handle(cmd.c_str(), now_ms, reply, sizeof reply);
    std::cout << reply << "\n";
  }
  return 0;
}
'''
    )
    exe = tmp_path / "tkhand_rollover_replay"
    comp = subprocess.run(
        [
            CXX, *HOST_CXX_FLAGS, *_sanitizer_flags(),
            "-I", str(HAND1_REPO / "firmware"),
            str(tk_src / "controller.cpp"),
            str(tk_src / "kinematics.cpp"),
            str(driver_cpp),
            "-o", str(exe),
        ],
        capture_output=True, text=True, timeout=120,
    )
    assert comp.returncode == 0, comp.stderr

    p_flex = "P 0 30 " + " ".join(["0"] * (n - 2))
    script: list[tuple[int, str]] = [
        (0xFFFFFFF0, "V"),
        (0xFFFFFFF0, "V 42"),
        (0xFFFFFFF0, "V abc9Z"),
        (0xFFFFFFF0, "V bad-1"),
        (0xFFFFFFF0, "V a b"),
        (0xFFFFFFF0, p_flex),
        (0xFFFFFFF0, "E"),
        (0xFFFFFFFA, "Q"),
        (4, "Q"),
        (0x20, "H"),
        (0x20, "Q"),
        (0x100, "V"),
        (0x100, "V 99"),
        (0x100, "Q"),
        (0x14D, "Q"),  # 301 ms after H at 0x20 (V / V <seq> did not refresh last_cmd) -> timeout across wrap
        (0x14E, p_zero),
        (0x14E, "E"),
        (0x14D, "Q"),  # 1 ms backward jitter -> unsigned uint32 since_ms
    ]

    stdin_text = "\n".join(f"{t} {cmd}" for t, cmd in script) + "\n"
    run = subprocess.run([str(exe)], input=stdin_text, capture_output=True, text=True, timeout=60)
    assert run.returncode == 0 and run.stderr == "", run.stdout + run.stderr
    cpp_out = run.stdout.splitlines()

    t_sim = [0xFFFFFFF0]
    sim_h = SimHand1(lambda: t_sim[0])
    sim_out = []
    for t, cmd in script:
        t_sim[0] = t
        sim_out.append(sim_h.request(cmd))
    assert sim_out == cpp_out, (
        f"SimHand1 diverged from compiled hand1 C++ at {HAND1_REPO} "
        "(SimHand1 targets hand1 >= 51eef2a with V <seq> echo, not legacy ef18ba1)"
    )


# --- Round 17 (NEON-R16-1, NEON-R16-2): ReplayPolicy timedelta64 rejection & corrupt LZMA/npy overflow --
def test_r17_neon1_neon2_replay_policy_timedelta64_and_corrupt_lzma_overflow(tmp_path):
    """ReplayPolicy must use strict dtype.kind in ('i', 'u', 'f') so timedelta64/NaT never slips past
    np.issubdtype(..., np.integer), and must wrap lzma.LZMAError, zipfile.LargeZipFile, struct.error,
    and OverflowError into clean ValueError so CLI `run` exits 2 with zero traceback."""
    import io
    import os
    import struct
    import subprocess
    import sys
    import warnings
    import zipfile
    from pathlib import Path

    import numpy as np

    from app.policy import ReplayPolicy

    names = np.array(P.JOINT_NAMES)

    # 1. NEON-R16-1: timedelta64 (with NaT and valid values, ns and s units) rejected cleanly as ValueError.
    td_servo_nat = np.zeros((2, N), dtype="timedelta64[ns]")
    td_servo_nat[0, 0] = np.timedelta64("NaT", "ns")
    td_cases = {
        "td_servo_nat.npz": {"t_joint": np.array([0, 10_000_000], np.int64), "servo_deg": td_servo_nat, "joint_names": names},
        "td_servo_ok.npz": {"t_joint": np.array([0, 10_000_000], np.int64), "servo_deg": np.zeros((2, N), dtype="timedelta64[ns]"), "joint_names": names},
        "td_t_ns.npz": {"t_joint": np.array([0, 10_000_000], dtype="timedelta64[ns]"), "servo_deg": np.zeros((2, N)), "joint_names": names},
        "td_t_nat_single.npz": {"t_joint": np.array([np.timedelta64("NaT", "ns")], dtype="timedelta64[ns]"), "servo_deg": np.zeros((1, N)), "joint_names": names},
        "td_t_sec.npz": {"t_joint": np.array([0, 10], dtype="timedelta64[s]"), "servo_deg": np.zeros((2, N)), "joint_names": names},
        "td_t_ps.npz": {"t_joint": np.array([0, 10**12], dtype="timedelta64[ps]"), "servo_deg": np.zeros((2, N)), "joint_names": names},
        "dt_t_ns.npz": {"t_joint": np.array([0, 10], dtype="datetime64[ns]"), "servo_deg": np.zeros((2, N)), "joint_names": names},
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for fname, payload in td_cases.items():
            p = tmp_path / fname
            np.savez(p, **payload)
            with pytest.raises(ValueError, match="episode"):
                ReplayPolicy(p)
    assert caught == [], [str(w.message) for w in caught]

    # 2. NEON-R16-2: bit-flipped ZIP_LZMA .npz (lzma.LZMAError) and crafted overflowing .npy shape (OverflowError).
    p_lzma = tmp_path / "bad_lzma.npz"
    with zipfile.ZipFile(p_lzma, "w", compression=zipfile.ZIP_LZMA) as zf:
        for k, v in (
            ("joint_names", names),
            ("t_joint", np.array([0, 10_000_000], np.int64)),
            ("servo_deg", np.zeros((2, N))),
        ):
            buf = io.BytesIO()
            np.save(buf, v)
            zf.writestr(f"{k}.npy", buf.getvalue())
    raw_lzma = bytearray(p_lzma.read_bytes())
    raw_lzma[60] ^= 0xFF
    p_lzma.write_bytes(bytes(raw_lzma))

    p_ovf = tmp_path / "ovf_shape.npz"
    with zipfile.ZipFile(p_ovf, "w") as zf:
        hdr = b"{'descr': '|S1', 'fortran_order': False, 'shape': (10000000000000000000000000,), }\n"
        npy = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr)) + hdr
        for k in ("joint_names", "t_joint", "servo_deg"):
            zf.writestr(f"{k}.npy", npy)

    p_trunc_hdr = tmp_path / "trunc_hdr.npz"
    with zipfile.ZipFile(p_trunc_hdr, "w") as zf:
        for k in ("joint_names", "t_joint", "servo_deg"):
            zf.writestr(f"{k}.npy", b"\x93NUMPY\x01\x00\x05")

    repo_root = str(Path(__file__).resolve().parents[1])
    env = dict(os.environ, PYTHONPATH=repo_root, PYTHONDONTWRITEBYTECODE="1")
    for bad_p in (p_lzma, p_ovf, p_trunc_hdr):
        with pytest.raises(ValueError, match="episode"):
            ReplayPolicy(bad_p)
        proc = subprocess.run(
            [sys.executable, "-m", "app.main", "run", str(bad_p), "--sim", "--seconds", "0.1"],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30,
        )
        assert proc.returncode == 2, (bad_p.name, proc.returncode, proc.stderr)
        assert "cannot load policy" in proc.stderr and "Traceback" not in proc.stderr, (bad_p.name, proc.stderr)


# --- Round 17 (NEON-R16-3, CARBON-R16-5, NEON-R16-4): --home str validation & eager Recorder size check -
def test_r17_neon3_carbon5_neon4_home_trailing_slash_dot_and_eager_recorder_size(tmp_path, monkeypatch, capsys):
    """CLI --home must preserve raw str so trailing / or /. is rejected pre-link (exit 2, zero opens, no
    file created), empty --home '' is rejected on read subcommands too, and Recorder.__init__ validates
    size eagerly raising ValueError."""
    from app.link import HOME_COUNTS
    from app.recorder import Recorder

    opens: list[str] = []
    monkeypatch.setattr(cli, "SimLink", lambda *_a, **_kw: opens.append("sim"))
    monkeypatch.setattr(cli, "SerialLink", lambda *_a, **_kw: opens.append("serial"))

    valid_home = tmp_path / "home.json"
    valid_home.write_text(json.dumps([HOME_COUNTS] * N))

    bad_argvs = [
        ["home", "--sim", "--home", str(tmp_path / "newdir") + "/"],
        ["home", "--sim", "--home", str(tmp_path / "newdir_dot") + "/."],
        ["home", "--sim", "--home", str(tmp_path / "newdir_bs") + "\\"],
        ["home", "--sim", "--home", str(tmp_path / "newdir_bsdot") + "\\."],
        ["home", "--sim", "--home", "."],
        ["home", "--sim", "--home", ".."],
        ["home", "--sim", "--home", ""],
        ["info", "--sim", "--home", ""],
        ["info", "--sim", "--home", str(valid_home) + "/"],
        ["info", "--sim", "--home", str(valid_home) + "/."],
        ["record", str(tmp_path / "ep_dot") + "/.", "--sim", "--seconds", "0.1"],
    ]
    for argv in bad_argvs:
        with pytest.raises(SystemExit) as exc_info:
            cli.main(argv)
        assert exc_info.value.code == 2, (argv, exc_info.value.code)
        err = capsys.readouterr().err
        assert "Traceback" not in err, (argv, err)
    assert opens == []
    assert not (tmp_path / "newdir").exists()
    assert not (tmp_path / "newdir_dot").exists()
    assert not (tmp_path / "ep_dot.npz").exists()

    # NEON-R16-4: Recorder.__init__ validates size eagerly with ValueError (even for unhashable types).
    _, _, _, glove = _rig(cli.demo_operator)
    for bad_size in ("XL", "S", "", None, 123, ["M"]):
        with pytest.raises(ValueError, match="size"):
            Recorder(glove, size=bad_size)  # type: ignore[arg-type]
    for good_size in P.SIZES:
        rec = Recorder(glove, size=good_size)
        assert rec.size == good_size and rec.hand is P.HANDS[good_size]


# --- Round 17 (CARBON-R16-1, CARBON-R16-2): SimHand1 non-ASCII, 1e-30 flush, and custom self.limits -----
def test_r17_carbon1_carbon2_sim_hand1_custom_limits_non_ascii_and_subnormal_flush():
    """SimHand1 must flush |d| < 1e-30 -> 0.0, reject non-ASCII 1-codepoint tokens before .upper(), and
    iterate self.limits consistently across _run(), E, P, L, and Q (never KeyError on subset/renamed
    limits and always matching self.limits order on reordered limits)."""
    from app.mapping import HAND1
    from app.teleop import SimHand1

    # 1. Non-ASCII 1-codepoint tokens return 'ERR unknown command' before .upper() (including U+017F 'ſ' -> 'S').
    sh0 = SimHand1(lambda: 0)
    assert sh0.request("\u00e9") == "ERR unknown command"
    assert sh0.request("\u017f") == "ERR unknown command"
    assert sh0.request("\u017f J01 5") == "ERR unknown command"

    # 2. Subsetted/renamed self.limits: direct Q, P -> E -> Q -> +10 ms tick -> +20 ms tick -> Q, and E without P.
    now = [0]
    sh = SimHand1(lambda: now[0])
    sh.limits = {"j1": ("J01", -10.0, 10.0), "j2": ("J02", 0.0, 50.0)}
    assert sh.request("Q") == "Q 0 boot 0 0.00 0.00 | 0.00 0.00"
    assert sh.request("P 5 25") == "OK P clamped=0"
    assert sh.request("E") == "OK E"
    assert sh.request("Q") == "Q 1 none 0 5.00 25.00 | 0.00 0.00"
    now[0] = 10
    assert sh.request("H") == "OK H"
    q10 = sh.request("Q")
    assert q10 == "Q 1 none 0 5.00 25.00 | 3.60 3.60", q10
    now[0] = 20
    q20 = sh.request("Q")
    assert q20 == "Q 1 none 10 5.00 25.00 | 5.00 7.20", q20

    # E directly without P on renamed limits also works cleanly.
    now_e = [0]
    sh_e = SimHand1(lambda: now_e[0])
    sh_e.limits = {"alpha": ("A1", -5.0, 5.0)}
    sh_e.homes = {"alpha": 2.0}
    assert sh_e.request("E") == "OK E"
    now_e[0] = 10
    assert sh_e.request("Q") == "Q 1 none 10 2.00 | 2.00"

    # 3. Reordered self.limits: Q target and estimate order match L and P.
    now_rev = [0]
    sh_rev = SimHand1(lambda: now_rev[0])
    sh_rev.limits = dict(reversed(list(HAND1.items())))
    assert sh_rev.request("P 45 " + " ".join(["0"] * 17)) == "OK P clamped=0"
    assert sh_rev.request("E") == "OK E"
    assert sh_rev.request("L").split(";")[0] == "L J18 forearm_roll -90.00 90.00 0.00"
    q_rev = sh_rev.request("Q")
    head, est = q_rev.split("|")
    t_vals = head.split()[4:]
    e_vals = est.split()
    assert t_vals[0] == "45.00" and all(v == "0.00" for v in t_vals[1:]), t_vals
    assert all(v == "0.00" for v in e_vals), e_vals
    now_rev[0] = 10
    q_rev10 = sh_rev.request("Q")
    e_vals10 = q_rev10.split("|")[1].split()
    assert float(e_vals10[0]) > 3.0 and all(v == "0.00" for v in e_vals10[1:]), e_vals10


# --- Round 17 (CARBON-R16-3): SimGlove.tick() & SimLink.poll() uint32 rollover and backward jitter ------
def test_r17_carbon3_sim_glove_and_sim_link_uint32_rollover_and_backward_jitter():
    """SimGlove.tick() and SimLink.poll() must use 32-bit unsigned modular deltas with signed backward-jitter
    clamping so 0xFFFFFFFA -> 0x00000004 rollover never overflows math.exp or makes Servo.quiet_ms negative."""
    import math

    # 1. Direct SimGlove with operator across 0xFFFFFFFA -> 4 rollover and backward jitter.
    g_op = SimGlove(cli.demo_operator)
    g_op.begin(0xFFFFFFFA)
    g_op.tick(4)  # +10 ms across uint32 wrap (previously raised OverflowError in math.exp!)
    assert g_op.now_ms == 4
    assert all(s.quiet_ms >= 0 for s in g_op.bus.servo)
    assert all(math.isfinite(d) for d in g_op.deg)

    # Backward jitter on SimGlove(operator): no OverflowError, quiet_ms stays non-negative.
    g_back_op = SimGlove(cli.demo_operator)
    g_back_op.begin(100)
    deg_before = list(g_back_op.deg)
    g_back_op.tick(90)
    assert all(s.quiet_ms >= 0 for s in g_back_op.bus.servo)
    assert g_back_op.deg == deg_before

    # 2. Direct SimGlove(None) across rollover and backward jitter: quiet_ms never goes negative and watchdog trips.
    g_free = SimGlove(None)
    g_free.begin(0xFFFFFFFA)
    g_free.handle("E", 0xFFFFFFFA)
    g_free.bus.fail_frames = 100  # silence bus traffic so servo quiet_ms accumulates
    g_free.tick(4)
    assert all(s.quiet_ms == 10 for s in g_free.bus.servo)
    g_free.tick(0xFFFFFFFE)  # -6 ms backward jitter: quiet_ms must NOT decrease or go negative!
    assert all(s.quiet_ms == 10 for s in g_free.bus.servo)
    g_free.tick(0x00000018)  # forward again

    # 3. SimLink.poll() and SimLink.request() across 0xFFFFFFFA -> 0x00000004 rollover and backward jitter.
    t_ms = [0xFFFFFFFA]
    sl = SimLink(SimGlove(cli.demo_operator), clock=lambda: t_ms[0] * 1_000_000)
    assert sl._last_ms == 0xFFFFFFFA
    t_ms[0] = 0xFFFFFFF0  # backward jitter before rollover -> poll must ignore
    sl.poll()
    assert sl._last_ms == 0xFFFFFFFA
    t_ms[0] = 4  # +10 ms across uint32 wrap -> must run tick(4)!
    rep = sl.request("H")
    assert rep.startswith("S 4 0 1 "), rep
    assert sl._last_ms == 4
    t_ms[0] = 14
    rep2 = sl.request("H")
    assert rep2.startswith("S 14 0 1 "), rep2
    assert sl._last_ms == 14


# --- Round 17 (Deep-Audit App Hardening): SerialLink._dirty_tx timing, GloveClient._state bounds, limit() -
def test_r17_deep_audit_serial_dirty_tx_state_angle_bounds_and_sim_limit(monkeypatch):
    """SerialLink.request() must keep _dirty_tx=True throughout _readline_nonempty() and only clear it after
    _readline_nonempty() succeeds; GloveClient._state() must bound state angles to |v| < 2.0e7 so
    present_counts() never raises OverflowError; SimController.limit() must fail safe on OOB j and NaN deg."""
    import serial

    from app.link import HOME_COUNTS, LinkError, SerialLink
    dirty_during_read: list[bool] = []
    link_ref: list[SerialLink] = []

    class _ObservePort:
        def __init__(self, *_a, **_kw) -> None:
            self.timeout = 0.2
            self.write_timeout = 0.2
            self.replies: list[bytes] = []
            self.raise_on_read: BaseException | None = None
            self._sync: list[bytes] = []

        def reset_input_buffer(self) -> None:
            pass

        def reset_output_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            self._sync.extend(_sync_replies(data))
            return len(data)

        def readline(self) -> bytes:
            if self._sync:
                return self._sync.pop(0)
            dirty_during_read.append(link_ref[0]._dirty_tx)
            if self.raise_on_read is not None:
                exc, self.raise_on_read = self.raise_on_read, None
                raise exc
            return self.replies.pop(0) if self.replies else b""

        def close(self) -> None:
            pass

    monkeypatch.setattr(serial, "Serial", _ObservePort)
    slink = SerialLink("/dev/fake", timeout_s=0.2)
    link_ref.append(slink)
    slink._port.replies = [b"OK\r\n"]
    assert slink.request("X") == "OK"
    assert dirty_during_read == [True] and not slink._dirty_tx

    dirty_during_read.clear()
    slink._port.raise_on_read = serial.SerialException("read fault")
    with pytest.raises(LinkError, match="read fault"):
        slink.request("X")
    assert dirty_during_read == [True] and slink._dirty_tx

    # 2. GloveClient._state() bounds angles to |v| < 2.0e7 so present_counts() can never raise OverflowError.
    good_q = f"OK en=0 reason=boot mode=worn cap_ma={P.WORN_CURRENT_CAP_MA} age_ms=0 bus=ok read_us=0 bus_err=0 homed=0"
    good_z = "OK " + " ".join([str(HOME_COUNTS)] * N)
    zeros_ma = " ".join(["0"] * N)
    for bad_ang in ("2.0e7", "-2.0e7", "1e308", "-1e308"):
        bad_s = f"S 0 0 1 {bad_ang} " + " ".join(["0.00"] * (N - 1)) + " " + zeros_ma
        g_bad = GloveClient(_CannedLink({"Q": good_q, "Z": good_z, "H": bad_s}))
        with pytest.raises(GloveError, match="invalid state value"):
            g_bad.heartbeat()
        with pytest.raises(GloveError, match="invalid state value"):
            g_bad.present_counts()
    # Boundary just below 2.0e7 succeeds cleanly (including present_counts() with zero OverflowError).
    ok_s = "S 0 0 1 19999999.99 " + " ".join(["0.00"] * (N - 1)) + " " + zeros_ma
    g_ok = GloveClient(_CannedLink({"Q": good_q, "Z": good_z, "H": ok_s}))
    st_ok = g_ok.heartbeat()
    assert st_ok.angles[0] == pytest.approx(19999999.99)
    assert isinstance(g_ok.present_counts()[0], int)

    # 3. SimController.limit() mirrors C++ Controller::limit(): returns 0.0 on OOB j or NaN deg/want.
    from app.sim import SimBus, SimController

    sc = SimController(SimBus(), False)
    assert sc.limit(-1, 50.0, 0.0) == 0.0
    assert sc.limit(N, 50.0, 0.0) == 0.0
    assert sc.limit(0, 50.0, float("nan")) == 0.0
    assert sc.limit(0, float("nan"), 0.0) == 0.0
    assert sc.limit(0, 50.0, 0.0) == 50.0


# --- Round 17 Fold (OPUS-R16-3): Pre-link output writability & runtime save/home fallbacks ---------------
def test_r17_opus3_pre_link_writability_and_save_fallbacks(tmp_path, monkeypatch, capsys):
    """validate_episode_output_path() and _validate_home_output_path() must reject unwritable directories
    (chmod 0o500 / 0o400) and existing read-only files (chmod 0o400) pre-link with exit 2 and zero link opens,
    while runtime save/write OSErrors must salvage recorded episodes to a fallback temp .npz and print
    captured home counts to stderr."""
    import os
    import re
    from pathlib import Path

    from app.link import HOME_COUNTS
    from app.policy import ReplayPolicy
    from app.recorder import Recorder, validate_episode_output_path

    if os.geteuid() == 0:
        pytest.skip("permission-bit writability checks require non-root euid")

    ro_dir = tmp_path / "ro_dir"
    ro_dir.mkdir()
    no_exec_dir = tmp_path / "no_exec_dir"
    no_exec_dir.mkdir()
    rw_dir = tmp_path / "rw_dir"
    rw_dir.mkdir()

    ro_ep = rw_dir / "ro_ep.npz"
    ro_ep.write_bytes(b"locked")
    ro_home = rw_dir / "ro_home.json"
    ro_home.write_text(json.dumps([HOME_COUNTS] * N))
    fifo_ep = rw_dir / "pipe.npz"
    fifo_home = rw_dir / "pipe.json"
    os.mkfifo(fifo_ep)
    os.mkfifo(fifo_home)

    ro_dir.chmod(0o500)
    no_exec_dir.chmod(0o400)
    ro_ep.chmod(0o400)
    ro_home.chmod(0o400)

    fallback_created: Path | None = None
    try:
        # 1. Direct validator checks: unwritable dirs & existing 0o400 files raise PermissionError; FIFOs raise ValueError.
        for bad_ep in (
            ro_dir / "ep.npz",
            ro_dir / "sub" / "ep.npz",
            ro_dir / "ep",
            ro_ep,
            rw_dir / "ro_ep",  # normalizes to existing 0o400 ro_ep.npz
            no_exec_dir / "ep.npz",
        ):
            with pytest.raises(PermissionError):
                validate_episode_output_path(bad_ep)
        with pytest.raises(ValueError, match="regular file"):
            validate_episode_output_path(fifo_ep)

        for bad_home in (
            ro_dir / "home.json",
            ro_dir / "sub" / "home.json",
            ro_home,
            no_exec_dir / "home.json",
        ):
            with pytest.raises(PermissionError):
                cli._validate_home_output_path(bad_home)
        with pytest.raises(ValueError, match="regular file"):
            cli._validate_home_output_path(fifo_home)

        # 2. Pre-link CLI checks: exit 2, zero Traceback, zero link opens for both record and home.
        opens: list[str] = []
        monkeypatch.setattr(cli, "SimLink", lambda *_a, **_kw: opens.append("sim"))
        monkeypatch.setattr(cli, "SerialLink", lambda *_a, **_kw: opens.append("serial"))

        bad_argvs = [
            ["record", str(ro_dir / "ep.npz"), "--sim", "--seconds", "0.05"],
            ["record", str(ro_dir / "sub" / "ep.npz"), "--sim", "--seconds", "0.05"],
            ["record", str(ro_dir / "ep"), "--sim", "--seconds", "0.05"],
            ["record", str(ro_ep), "--sim", "--seconds", "0.05"],
            ["record", str(rw_dir / "ro_ep"), "--sim", "--seconds", "0.05"],
            ["record", str(no_exec_dir / "ep.npz"), "--sim", "--seconds", "0.05"],
            ["record", str(fifo_ep), "--sim", "--seconds", "0.05"],
            ["home", "--sim", "--home", str(ro_dir / "home.json")],
            ["home", "--sim", "--home", str(ro_dir / "sub" / "home.json")],
            ["home", "--sim", "--home", str(ro_home)],
            ["home", "--sim", "--home", str(ro_home), "--arm", "thumb"],
            ["home", "--sim", "--home", str(no_exec_dir / "home.json")],
            ["home", "--sim", "--home", str(fifo_home)],
        ]
        for argv in bad_argvs:
            with pytest.raises(SystemExit) as exc_info:
                cli.main(argv)
            assert exc_info.value.code == 2, (argv, exc_info.value.code)
            err = capsys.readouterr().err
            assert "Traceback" not in err, (argv, err)
        assert opens == []
        monkeypatch.undo()

        # 3. A read-only 0o400 home file still works on read-only subcommands like `info --home`.
        assert cli.main(["info", "--sim", "--home", str(ro_home)]) == 0
        capsys.readouterr()

        # 4. Runtime save fallback for `record`: if destination becomes unwritable mid-session, episode is salvaged to temp .npz.
        _patch_cli_clock(monkeypatch)
        flaky_dir = tmp_path / "flaky_dir"
        flaky_dir.mkdir()
        target_ep = flaky_dir / "demo.npz"
        real_record = Recorder.record

        def _record_then_lock(self, secs: float) -> None:
            real_record(self, secs)
            flaky_dir.chmod(0o500)

        monkeypatch.setattr(Recorder, "record", _record_then_lock)
        try:
            with pytest.raises(PermissionError):
                cli.main(["record", str(target_ep), "--sim", "--seconds", "0.05"])
        finally:
            flaky_dir.chmod(0o700)
            monkeypatch.undo()
        err_rec = capsys.readouterr().err
        m = re.search(r"saved fallback copy to (\S+\.npz)", err_rec)
        assert m, err_rec
        fallback_created = Path(m.group(1))
        assert fallback_created.exists()
        pol = ReplayPolicy(fallback_created)
        assert len(pol.t) >= 1

        # 5. Runtime write-failure guard for `home`: prints the 13 captured counts as JSON to stderr and leaves no temp file.
        _patch_cli_clock(monkeypatch)
        out_home = rw_dir / "runtime_fail_home.json"
        real_replace = os.replace

        def _fail_home_replace(src, dst, *, src_dir_fd=None, dst_dir_fd=None):
            if Path(dst) == out_home or (
                dst_dir_fd is not None
                and Path(dst).name == out_home.name
                and os.path.samestat(os.fstat(dst_dir_fd), os.stat(out_home.parent))
            ):
                raise PermissionError("simulated read-only mount")
            return real_replace(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

        monkeypatch.setattr(cli.os, "replace", _fail_home_replace)
        with pytest.raises(PermissionError, match="simulated read-only mount"):
            cli.main(["home", "--sim", "--home", str(out_home)])
        err_home = capsys.readouterr().err
        m_counts = re.search(r"captured home counts: (\[[^\]]+\])", err_home)
        assert m_counts, err_home
        captured = json.loads(m_counts.group(1))
        assert len(captured) == N and all(isinstance(c, int) for c in captured)
        assert not out_home.exists()
        assert not any(p.name.startswith((f".{out_home.name}.", ".tmp-")) for p in rw_dir.iterdir())
    finally:
        ro_dir.chmod(0o700)
        no_exec_dir.chmod(0o700)
        ro_ep.chmod(0o600)
        ro_home.chmod(0o600)
        if fallback_created is not None:
            fallback_created.unlink(missing_ok=True)


# --- Round 17 Fold (OPUS-R16-4): CLI `run` catches ANY Exception from load_policy() cleanly with exit 2 --
def test_r17_opus4_cli_run_catches_any_policy_load_exception(tmp_path, monkeypatch, capsys):
    """CLI `run` must turn ANY Exception raised by load_policy() (RuntimeError, NameError, ZeroDivisionError,
    RecursionError, failing @property act, import-time errors) into exit 2 with zero raw traceback and zero
    link opens, while leaving BaseException (KeyboardInterrupt) uncaught."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    (tmp_path / "r17_pol_err.py").write_text(
        "def rt_boom():\n"
        "    raise RuntimeError('CUDA error: no kernel image')\n"
        "def zde_boom():\n"
        "    return 1 / 0\n"
        "def rec_boom():\n"
        "    return rec_boom()\n"
        "class _PropPolicy:\n"
        "    @property\n"
        "    def act(self):\n"
        "        raise RuntimeError('act property boom')\n"
        "def prop_boom():\n"
        "    return _PropPolicy()\n"
        "def kbd_boom():\n"
        "    raise KeyboardInterrupt('operator abort')\n"
    )
    (tmp_path / "r17_imp_rt.py").write_text("raise RuntimeError('import-time boom')\n")
    (tmp_path / "r17_imp_name.py").write_text("x = undefined_r17_symbol\n")

    specs = (
        ("r17_pol_err:rt_boom", "RuntimeError"),
        ("r17_pol_err:zde_boom", "ZeroDivisionError"),
        ("r17_pol_err:rec_boom", "RecursionError"),
        ("r17_pol_err:prop_boom", "RuntimeError"),
        ("r17_imp_rt:f", "RuntimeError"),
        ("r17_imp_name:f", "NameError"),
    )

    # 1. Pre-link in-process CLI check: exit 2, exception class named, zero Traceback, zero link opens.
    opens: list[str] = []
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(cli, "SimLink", lambda *_a, **_kw: opens.append("sim"))
    monkeypatch.setattr(cli, "SerialLink", lambda *_a, **_kw: opens.append("serial"))
    try:
        for spec, exc_name in specs:
            sys.modules.pop(spec.partition(":")[0], None)
            with pytest.raises(SystemExit) as exc_info:
                cli.main(["run", spec, "--sim", "--seconds", "0.05"])
            assert exc_info.value.code == 2, (spec, exc_info.value.code)
            err = capsys.readouterr().err
            assert "cannot load policy" in err and exc_name in err and "Traceback" not in err, (spec, err)

        # BaseException (KeyboardInterrupt) is NOT swallowed by `except Exception`.
        with pytest.raises(KeyboardInterrupt, match="operator abort"):
            cli.main(["run", "r17_pol_err:kbd_boom", "--sim", "--seconds", "0.05"])
        assert opens == []
    finally:
        for mod in ("r17_pol_err", "r17_imp_rt", "r17_imp_name"):
            sys.modules.pop(mod, None)

    # 2. End-to-end subprocess check: exit 2, zero Traceback, empty stdout (no link opened).
    repo_root = str(Path(__file__).resolve().parents[1])
    env = dict(os.environ, PYTHONPATH=f"{repo_root}{os.pathsep}{tmp_path}", PYTHONDONTWRITEBYTECODE="1")
    for spec, exc_name in specs:
        proc = subprocess.run(
            [sys.executable, "-m", "app.main", "run", spec, "--sim", "--seconds", "0.05"],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30,
        )
        assert proc.returncode == 2, (spec, proc.returncode, proc.stderr)
        assert proc.stdout == "", (spec, proc.stdout)
        assert "cannot load policy" in proc.stderr and exc_name in proc.stderr, (spec, proc.stderr)
        assert "Traceback" not in proc.stderr, (spec, proc.stderr)


# --- Round 17 Pre-Council Deep Fold: Carbon W2 (C04, M01, M02, M05) & Opus Formal (DF-1..6, DF-M1, DF-8) ---
def test_r17_deep_c04_replay_policy_wraparound_overflow_and_corrupt_deflate_members(tmp_path):
    """DEEP-G1-C04: ReplayPolicy rejects unsigned wraparound (uint8..uint64), int64 sign-flip reversal,
    and float64 span overflow; handles wide monotonic int64 without int64 subtraction overflow; and wraps
    zlib.error from corrupt compressed t_joint / servo_deg deflate streams into clean ValueError & CLI exit 2."""
    import os
    import struct
    import subprocess
    import sys
    import warnings
    import zipfile
    import zlib
    from pathlib import Path

    import numpy as np

    from app.policy import ReplayPolicy

    names = np.array(P.JOINT_NAMES)

    # 1. Unsigned backwards timestamps across uint8/16/32/64, int64 reversal, float64 span -> inf.
    bad_ts = {
        "u8_dec.npz": np.array([20, 10], dtype=np.uint8),
        "u16_dec.npz": np.array([20, 10], dtype=np.uint16),
        "u32_dec.npz": np.array([20, 10], dtype=np.uint32),
        "u64_dec.npz": np.array([20, 10], dtype=np.uint64),
        "i64_rev_ovf.npz": np.array([5 * 10**18, -5 * 10**18], dtype=np.int64),
        "f64_inf_span.npz": np.array([-1e308, 1e308], dtype=np.float64),
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for fname, t_arr in bad_ts.items():
            p = tmp_path / fname
            np.savez(p, t_joint=t_arr, servo_deg=np.zeros((len(t_arr), N)), joint_names=names)
            with pytest.raises(ValueError, match="episode"):
                ReplayPolicy(p)

        # 2. Monotonic wide int64 timestamps that overflow signed int64 subtraction must stay finite & monotonic.
        for fname, t_arr in (
            ("i64_3pt.npz", np.array([-4 * 10**18, 0, 5 * 10**18], dtype=np.int64)),
            ("i64_3pt_ovf.npz", np.array([-5 * 10**18, 0, 5 * 10**18], dtype=np.int64)),
            ("i64_minmax.npz", np.array([-(2**63), 0, 2**63 - 1], dtype=np.int64)),
        ):
            p = tmp_path / fname
            np.savez(p, t_joint=t_arr, servo_deg=np.zeros((len(t_arr), N)), joint_names=names)
            rp = ReplayPolicy(p)
            assert rp.t.dtype == np.float64 and rp.t[0] == 0.0
            assert np.all(np.isfinite(rp.t)) and np.all(np.diff(rp.t) > 0.0)
    assert caught == [], [str(w.message) for w in caught]

    # 3. Corrupt compressed deflate payload specifically in t_joint.npy and servo_deg.npy -> zlib.error wrapped.
    base_comp = tmp_path / "base_comp.npz"
    np.savez_compressed(
        base_comp,
        joint_names=names,
        t_joint=np.arange(200, dtype=np.int64) * 10_000_000,
        servo_deg=np.linspace(-10.0, 10.0, 200 * N).reshape(200, N),
    )
    repo_root = str(Path(__file__).resolve().parents[1])
    env = dict(os.environ, PYTHONPATH=repo_root, PYTHONDONTWRITEBYTECODE="1")
    for member in ("t_joint.npy", "servo_deg.npy"):
        raw = bytearray(base_comp.read_bytes())
        with zipfile.ZipFile(base_comp, "r") as zf:
            info = zf.getinfo(member)
            fname_len, extra_len = struct.unpack_from("<HH", raw, info.header_offset + 26)
            # Corrupt bytes well past the local file header + extra field inside the deflate bitstream.
            offset = info.header_offset + 30 + fname_len + extra_len + 4
        raw[offset] ^= 0xFF
        raw[offset + 1] ^= 0xAA
        raw[offset + 2] ^= 0x55
        bad_p = tmp_path / f"corrupt_{member}.npz"
        bad_p.write_bytes(bytes(raw))
        # Confirm this exact fixture raises zlib.error (or BadZipFile) when read directly.
        with zipfile.ZipFile(bad_p, "r") as zf:
            with pytest.raises((zlib.error, zipfile.BadZipFile)):
                zf.read(member)
        with pytest.raises(ValueError, match="episode"):
            ReplayPolicy(bad_p)
        proc = subprocess.run(
            [sys.executable, "-m", "app.main", "run", str(bad_p), "--sim", "--seconds", "0.1"],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30,
        )
        assert proc.returncode == 2 and "cannot load policy" in proc.stderr and "Traceback" not in proc.stderr


def test_r17_deep_m01_mapping_nan_inf_guards_and_all_fallback_jacobian_branches(monkeypatch):
    """DEEP-G1-M01: to_hand1() and feedback_torques() reject NaN/Inf (even at gain=0.0 or zero-weight
    wrist/copy keys) without propagating NaN; _fallback_jacobian() one-sided (hi-only, lo-only), zero-column,
    unreachable-base, and servo_currents() non-finite torque branches are all exercised."""
    import math

    import numpy as np

    from app import mapping as M
    from cad import kinematics as K

    # 1. to_hand1() rejects NaN/Inf on any operator joint instead of poisoning wrist / all 18 joints.
    for bad in (float("nan"), float("inf"), float("-inf")):
        for key in ("index_mcp", "ring_abd", "thumb_opp"):
            q_bad = {**K.HAND_HOME, key: bad}
            with pytest.raises(ValueError):
                M.to_hand1(q_bad)

    # 2. feedback_torques() rejects NaN/Inf on any load key (even with gain=0.0 or zero-weight wrist/pinky)
    #    and rejects non-finite gain; finite huge loads with gain=0.0 return exact zeros (no 0.0 * inf = nan).
    for bad in (float("nan"), float("inf"), float("-inf")):
        for gain in (1.0, 0.0):
            for key in ("index_mcp_flex", "pinky_mcp_flex", "wrist_pitch", "thumb_mcp_flex"):
                with pytest.raises(ValueError):
                    M.feedback_torques({key: bad}, gain=gain)
        with pytest.raises(ValueError):
            M.feedback_torques({"index_mcp_flex": 0.1}, gain=bad)
    zero_out = M.feedback_torques({"index_mcp_flex": 1e308, "thumb_mcp_flex": -1e308}, gain=0.0)
    assert all(v == 0.0 and not math.isnan(v) for v in zero_out.values())

    # 3. servo_currents() rejects non-finite torque inputs.
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            M.servo_currents(P.HANDS["M"], K.HAND_HOME, {"index_mcp": bad})

    # 4. Exercise EVERY branch of _fallback_jacobian() and servo_currents() Unreachable-base guard.
    hand = P.HANDS["M"]
    real_servo_angles = K.servo_angles
    step = 0.05
    base_q = K.full(K.HAND_HOME)
    base_s = real_servo_angles(hand, base_q)
    expected_hi = real_servo_angles(hand, {**base_q, "index_mcp": base_q["index_mcp"] + step})
    expected_lo = real_servo_angles(hand, {**base_q, "middle_mcp": base_q["middle_mcp"] - step})

    def selective_servo_angles(h, q):
        # index_mcp: -step unreachable -> hits `elif hi is not None` (forward difference)
        if q["index_mcp"] < base_q["index_mcp"] - 1e-6:
            raise K.Unreachable("lo boundary on index_mcp")
        # middle_mcp: +step unreachable -> hits `elif lo is not None` (backward difference)
        if q["middle_mcp"] > base_q["middle_mcp"] + 1e-6:
            raise K.Unreachable("hi boundary on middle_mcp")
        # ring_mcp: both +/- step unreachable -> hits `else` (zero column)
        if abs(q["ring_mcp"] - base_q["ring_mcp"]) > 1e-6:
            raise K.Unreachable("both sides unreachable on ring_mcp")
        return real_servo_angles(h, q)

    monkeypatch.setattr(K, "servo_angles", selective_servo_angles)
    j_fb = M._fallback_jacobian(hand, base_q, step=step)
    idx_col = K.HAND_NAMES.index("index_mcp")
    mid_col = K.HAND_NAMES.index("middle_mcp")
    rng_col = K.HAND_NAMES.index("ring_mcp")
    assert np.allclose(j_fb[:, idx_col], [(expected_hi[j] - base_s[j]) / step for j in P.JOINT_NAMES])
    assert np.allclose(j_fb[:, mid_col], [(base_s[j] - expected_lo[j]) / step for j in P.JOINT_NAMES])
    assert np.allclose(j_fb[:, rng_col], 0.0)

    # Through servo_currents() when K.jacobian raises Unreachable: healthy forward/backward arms drive,
    # while ring arm (singular zero column) is safely zeroed.
    monkeypatch.setattr(K, "jacobian", lambda *_a, **_kw: (_ for _ in ()).throw(K.Unreachable("boundary")))
    res = M.servo_currents(hand, base_q, {"index_mcp": -0.02, "middle_mcp": -0.02, "ring_mcp": -0.02})
    assert any(abs(v) > 0.0 for v in res[0:3])
    assert any(abs(v) > 0.0 for v in res[3:6])
    assert res[6:9] == [0.0, 0.0, 0.0]

    # Base pose itself unreachable -> servo_currents() returns all zeros cleanly.
    monkeypatch.setattr(K, "servo_angles", lambda *_a, **_kw: (_ for _ in ()).throw(K.Unreachable("base")))
    assert M.servo_currents(hand, base_q, {"index_mcp": -0.02}) == [0.0] * N


def test_r17_deep_m05_sim_and_cpp_z_integer_bounds_and_stale_fresh_parity(tmp_path):
    """DEEP-G1-M05 & DF-M1: Wire Z <13 counts> rejects non-integer floats, enforces 1478/1479 & 2617/2618
    trim bounds, preserves stale angle_ when fresh_ == false, and emits homed=0/1 identically in C++ & Sim."""
    import subprocess

    from app.sim import SimBus, SimController
    from tests.test_firmware import build

    tail = " " + " ".join(["2048"] * (N - 1))
    script = [
        "Q",
        "Z ?",
        "Q",
        "Z 2617.99" + tail,
        "Z 2048.5" + tail,
        "Z 2048.0" + tail,
        "Z 1478.99" + tail,
        "Z 1478" + tail,
        "Z 2618" + tail,
        "Q",
        "Z 1479" + tail,
        "Q",
        "Z 2617" + tail,
        "Z ?",
        "! 2 2148",
        "@ 20",
        "H",
        "~ 0",
        "@ 20",
        "Q",
        "Z 2048 2048 2148 " + " ".join(["2048"] * (N - 3)),
        "H",
        "Q",
        "~ 1",
        "@ 20",
        "H",
        "Q",
    ]
    exe = build(tmp_path, "firmware_replay.cpp")
    fw_run = subprocess.run([str(exe)], input="\n".join(script) + "\n", capture_output=True, text=True, timeout=60)
    assert fw_run.returncode == 0 and fw_run.stderr.strip() == "", fw_run.stdout + fw_run.stderr
    fw_lines = fw_run.stdout.splitlines()

    bus = SimBus()
    sim, now, py_lines = SimController(bus, False), 0, []
    py_lines.append("BEGIN ok" if sim.begin(now) else "BEGIN fault")
    for line in script:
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
            py_lines.append(sim.handle(line, now)[1])

    assert fw_lines == py_lines
    assert "homed=0" in py_lines[1] and "homed=0" in py_lines[3] and "homed=0" in py_lines[10]
    for idx in range(4, 10):
        assert py_lines[idx].startswith("ERR home"), (idx, py_lines[idx])
    assert py_lines[11].startswith("OK 1479 ") and "homed=1" in py_lines[12]
    assert py_lines[13].startswith("OK 2617 ")


def test_r17_deep_df1_df2_df3_df6_serial_link_resync_timeout_and_slow_e_ctrlc_x(monkeypatch):
    """DF-1 / DF-2 / DF-3 / DF-6: ENABLE_TIMEOUT_S == 4.5 (covering both 2.14-2.79 s realistic worst case and
    3.72 s sketch all-deadline upper bound); SerialLink opens dirty (_dirty_tx=True) and
    resyncs stale partial lines & stale reply bytes; timed-out/cut-short/aborted/blank replies keep
    _dirty_tx=True; and Ctrl-C during a slow E still puts X\\n on the wire behind \\x00\\n."""
    import serial

    from app.link import ENABLE_TIMEOUT_S, LinkError, SerialLink

    assert ENABLE_TIMEOUT_S == pytest.approx(4.5)

    # 1. DF-2: fresh SerialLink starts dirty, poisons stale firmware partial line & drains stale reply before V.
    clock, sim_glove, _, _ = _rig(lambda _t: {})

    class StaleDevicePort:
        def __init__(self, *_a, timeout=None, write_timeout=None, **_kw) -> None:
            self.timeout = timeout
            self.write_timeout = write_timeout
            self.rx_line = bytearray(b"T 10 20")  # stale partial line left by killed previous session (DF-2a)
            self.rx_bad = False
            self.tx_queue: list[bytes] = [b"S 999 0 1 stale\r\n"]  # stale unread reply (DF-2b)
            self.writes: list[bytes] = []
            self.slow_e_busy = False
            self.kbint_on_e_read = False
            self.deferred_rx = bytearray()

        def reset_input_buffer(self) -> None:
            # Device-side EP3 IN still holds stale reply; only host OS queue drops, simulate device sending it on read.
            pass

        def reset_output_buffer(self) -> None:
            self.writes.append(b"<RESET_OUT>")
            self.deferred_rx.clear()

        def _process_bytes(self, data: bytes) -> None:
            for b in data:
                if b == ord("\n"):
                    if self.rx_bad:
                        reply = "ERR bad byte in line"
                    else:
                        cmd_str = self.rx_line.decode("ascii", "replace")
                        reply = sim_glove.handle(cmd_str, clock() // 1_000_000)
                    self.rx_line.clear()
                    self.rx_bad = False
                    self.tx_queue.append((reply + "\r\n").encode("ascii"))
                elif b == 0:
                    self.rx_bad = True
                else:
                    self.rx_line.append(b)

        def write(self, data: bytes) -> int:
            self.writes.append(bytes(data))
            if self.slow_e_busy:
                # Firmware is blocked committing EEPROM inside E: bytes buffer in USB RX FIFO until E finishes.
                self.deferred_rx.extend(data)
                return len(data)
            self._process_bytes(data)
            return len(data)

        def readline(self) -> bytes:
            if self.kbint_on_e_read:
                self.kbint_on_e_read = False
                self.slow_e_busy = True
                raise KeyboardInterrupt("Ctrl-C during slow E")
            if self.slow_e_busy:
                return b""  # read timeout while E is still committing EEPROM
            return self.tx_queue.pop(0) if self.tx_queue else b""

        def finish_slow_e(self) -> None:
            self.slow_e_busy = False
            buf = bytes(self.deferred_rx)
            self.deferred_rx.clear()
            self._process_bytes(buf)

        def close(self) -> None:
            pass

    monkeypatch.setattr(serial, "Serial", StaleDevicePort)
    link = SerialLink("/dev/glove", timeout_s=0.5)
    assert link._dirty_tx is True
    glove = GloveClient(link, clock)
    # First request V resyncs with b"\x00\nV <seq>\n", discards stale partial + stale reply, and returns valid V!
    assert glove.version().startswith("glove1 ")
    assert link._port.writes[0].startswith(b"\x00\nV ") and link._port.writes[0].endswith(b"\n") and link._port.writes[1] == b"V\n"
    assert link._dirty_tx is False

    # 2. DF-1: timed-out / cut-short / aborted-mid-line replies keep _dirty_tx = True so next request resyncs.
    class FlakyPort:
        def __init__(self, *_a, timeout=None, write_timeout=None, **_kw) -> None:
            self.timeout = timeout
            self.write_timeout = write_timeout
            self.replies: list[bytes] = []
            self.writes: list[bytes] = []

        def reset_input_buffer(self) -> None:
            pass

        def reset_output_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            self.writes.append(bytes(data))
            sync = _sync_replies(data)
            if sync:
                self.replies = [*sync, *self.replies]
            return len(data)

        def readline(self) -> bytes:
            return self.replies.pop(0) if self.replies else b""

        def close(self) -> None:
            pass

    monkeypatch.setattr(serial, "Serial", FlakyPort)
    flink = SerialLink("/dev/flaky", timeout_s=0.1)
    flink._port.replies = [b"OK\r\n"]
    assert flink.request("X") == "OK" and not flink._dirty_tx

    for bad_reply, pat in (
        (b"", "no reply"),
        (b"   \r\n", "no reply"),
        (b"OK P clam", "cut short"),
        (b"S 10 1 1\x00\r\n", "aborted mid-line"),
    ):
        flink._port.replies = [bad_reply]
        with pytest.raises(LinkError, match=pat):
            flink.request("H")
        assert flink._dirty_tx is True
        # Next request MUST resync via b"\x00\nV <seq>\n" and drop a late reply sitting ahead of the sync reply!
        flink._port.writes.clear()
        orig_write = flink._port.write

        def write_late_then_sync(data: bytes) -> int:
            flink._port.writes.append(bytes(data))
            sync = _sync_replies(data)
            if sync:
                flink._port.replies = [b"S 10 1 1 late_stale_reply\r\n", *sync, b"OK\r\n"]
            return len(data)

        flink._port.write = write_late_then_sync
        assert flink.request("X") == "OK"
        assert len(flink._port.writes) == 2 and flink._port.writes[0].startswith(b"\x00\nV ") and flink._port.writes[1] == b"X\n"
        assert not flink._dirty_tx
        flink._port.write = orig_write

    # 3. DF-6: Ctrl-C during a slow E -> cleanup glove.stop() still writes b"\x00\nV <seq>\n" then b"X\n" to wire
    #    WITHOUT calling reset_output_buffer() in between (OPUS-R28-1: reset_out=(line != "X")), so even with a
    #    partial line in Controller::feed the poison survives and X releases all 13 joints in FIFO order once E finishes!
    link._port.writes.clear()
    link._port.kbint_on_e_read = True
    with pytest.raises(KeyboardInterrupt, match="Ctrl-C during slow E"):
        glove.enable()
    assert sim_glove.controller.enabled  # E ran on firmware before Ctrl-C interrupted host read
    assert link._dirty_tx is True
    link._port.rx_line = bytearray(b"T 10")  # partial line in Controller::feed: X only runs if poison survives!
    with pytest.raises(LinkError, match="dirty-TX flush"):
        glove.stop()
    flush_idx = max(i for i, w in enumerate(link._port.writes) if w.startswith(b"\x00\nV ") and w.endswith(b"\n"))
    x_idx = link._port.writes.index(b"X\n", flush_idx)
    assert flush_idx < x_idx
    assert b"<RESET_OUT>" not in link._port.writes[flush_idx:x_idx], link._port.writes
    assert link._dirty_tx is True
    # Firmware finishes slow E and drains its USB RX FIFO -> poison clears partial line, X releases every joint!
    link._port.finish_slow_e()
    assert not sim_glove.controller.enabled and sim_glove.controller.reason == "stop"
    assert sum(1 for s in sim_glove.bus.servo if s.torque) == 0


def test_r17_deep_df5_hold_sends_x_on_enable_or_torque_error_not_ctrlc(monkeypatch, tmp_path):
    """DF-5: CLI `hold` must send X (glove.stop()) when enable() or torque() raises Exception,
    while Ctrl-C (KeyboardInterrupt) leaves without X to preserve the 'Host silent' bench gate."""
    from app.link import HOME_COUNTS, LinkError

    home = tmp_path / "home.json"
    home.write_text(json.dumps([HOME_COUNTS] * N))

    def run_hold_case(fail_cmd: str, exc_factory):
        sent: list[str] = []
        hold_clock, _, reg_hold = _patch_cli_clock(monkeypatch, patch_sim_link=False)

        class _HoldLink:
            def __init__(self, *_a, **_kw) -> None:
                self.inner = reg_hold(SimLink(SimGlove(cli.demo_operator), hold_clock))

            def request(self, line: str, timeout_s=None) -> str:
                sent.append(line.split()[0])
                if line.split()[0] == fail_cmd:
                    raise exc_factory()
                return self.inner.request(line)

            def close(self) -> None:
                self.inner.close()

        monkeypatch.setattr(cli, "SerialLink", _HoldLink)
        return sent

    # 1. enable() raises LinkError -> hold MUST send X!
    sent1 = run_hold_case("E", lambda: LinkError("no reply to 'E'"))
    with pytest.raises(LinkError, match="no reply to 'E'"):
        cli.main(["hold", "index_pip=100", "--port", "/dev/fake", "--home", str(home), "--seconds", "0.2"])
    assert "E" in sent1 and sent1[-1] == "X"

    # 2. torque() raises GloveError -> hold MUST send X!
    sent2 = run_hold_case("T", lambda: GloveError("T: ERR bus"))
    with pytest.raises(GloveError, match="ERR bus"):
        cli.main(["hold", "index_pip=100", "--port", "/dev/fake", "--home", str(home), "--seconds", "0.2"])
    assert "T" in sent2 and sent2[-1] == "X"

    # 3. Ctrl-C (KeyboardInterrupt) during torque() -> hold MUST NOT send X ("Host silent" bench gate)!
    sent3 = run_hold_case("T", lambda: KeyboardInterrupt("Ctrl-C"))
    with pytest.raises(KeyboardInterrupt):
        cli.main(["hold", "index_pip=100", "--port", "/dev/fake", "--home", str(home), "--seconds", "0.2"])
    assert "T" in sent3 and "X" not in sent3


def test_r17_deep_dfm1_df8_hardware_home_required_homed_field_and_docs_honesty(tmp_path, monkeypatch, capsys):
    """DF-M1 / DF-8 / DF-9: hardware record/teleop/run/hold require --home FILE pre-link (exit 2, zero opens)
    while --sim and info --port work without --home; GloveClient validates homed in Q, check(require_home=True),
    and set_home() echo parity; docs honestly describe USB-pull home loss and hand1's 0-deg thumb boot jump."""
    from pathlib import Path

    from app.link import HOME_COUNTS

    opens: list[str] = []
    monkeypatch.setattr(cli, "SimLink", lambda *_a, **_kw: opens.append("sim"))
    monkeypatch.setattr(cli, "SerialLink", lambda *_a, **_kw: opens.append("serial"))

    # 1. Hardware record/teleop/run/hold without --home exit 2 BEFORE opening any serial link.
    ep = tmp_path / "ep.npz"
    for argv in (
        ["record", str(ep), "--port", "/dev/fake", "--seconds", "0.1"],
        ["teleop", "--port", "/dev/fake", "--hand1-port", "/dev/h1", "--seconds", "0.1"],
        ["run", str(ep), "--port", "/dev/fake", "--seconds", "0.1"],
        ["hold", "index_pip=100", "--port", "/dev/fake", "--seconds", "0.1"],
    ):
        with pytest.raises(SystemExit) as exc_info:
            cli.main(argv)
        assert exc_info.value.code == 2, (argv, exc_info.value.code)
        err = capsys.readouterr().err
        assert "--home" in err and "Traceback" not in err, (argv, err)
    assert opens == []

    # 2. GloveClient.query() validates homed=0|1, check(require_home=True) enforces it, set_home() checks echo.
    _, sim, _, glove = _rig(cli.demo_operator)
    assert glove.query()["homed"] == "0"
    glove.check()  # default allows sim/unhomed
    with pytest.raises(GloveError, match="home"):
        glove.check(require_home=True)
    glove.set_home([HOME_COUNTS] * N)
    assert glove.query()["homed"] == "1"
    glove.check(require_home=True)

    # Missing or invalid homed in Q is rejected by GloveClient.query().
    for bad_q in (
        f"OK en=0 reason=boot mode=worn cap_ma={P.WORN_CURRENT_CAP_MA} age_ms=0 bus=ok read_us=0 bus_err=0",
        f"OK en=0 reason=boot mode=worn cap_ma={P.WORN_CURRENT_CAP_MA} age_ms=0 bus=ok read_us=0 bus_err=0 homed=2",
    ):
        with pytest.raises(GloveError, match="Q:"):
            GloveClient(_CannedLink({"Q": bad_q})).query()

    # DF-9: set_home(counts) refuses a mismatched echo from the controller.
    wrong_echo = "OK " + " ".join([str(HOME_COUNTS + 1)] * N)
    with pytest.raises(GloveError, match="stored"):
        GloveClient(_CannedLink({"Z": wrong_echo})).set_home([HOME_COUNTS] * N)

    # 3. Docs parity for DF-M1 (calibration USB-pull home drop + --home on hold), DF-3/OPUS-R38-1 (4.5 s), DF-8 (thumb jump).
    root = Path(__file__).resolve().parents[1]
    cal = (root / "docs" / "calibration.md").read_text()
    safety = (root / "docs" / "safety.md").read_text()
    readme = (root / "README.md").read_text()
    assert "--home home.json" in cal[cal.index("### On the glove") :]
    assert "homed" in cal.lower() and "reset" in cal[cal.index("USB pulled") :].lower()
    assert "--home home.json" in safety[safety.index("## S5.") :]
    assert "30" in safety[safety.index("## S5.") :] and "thumb" in safety[safety.index("## S5.") :].lower()
    assert "4.5 s" in readme and "thumb" in readme[readme.index("Open-hand teleop start") :].lower()
    assert "matching `hand1`'s resting open pose" not in safety


# --- Round 18 fixes: NEON-R17-1 (tagged V <seq> resync & mark_dirty) & NEON-R17-2 (servo_currents bool/overflow) ---
def test_r18_neon1_v_seq_cpp_sim_and_docs_parity(tmp_path):
    """NEON-R17-1: glove1 C++ Controller and Python SimController must match byte-for-byte on bare V,
    optional alphanumeric V <seq> (1..64 chars), and invalid V tags in both worn and execution modes."""
    import subprocess
    from pathlib import Path

    from app.sim import SimBus, SimController
    from tests.test_firmware import build

    seq64 = "0123456789abcdef" * 4
    seq65 = seq64 + "0"
    script = [
        "V",
        "V 1",
        "V 1099511627777",
        "V abcXYZ09",
        f"V {seq64}",
        "  V   42  ",
        "V,42,",
        "V123",
        "V 1 2",
        "V 1,2",
        "V 12-34",
        "V 12_34",
        "V 12.34",
        f"V {seq65}",
    ]
    exe = build(tmp_path, "firmware_replay.cpp")
    for execution in (False, True):
        full_script = (["# execution"] if execution else []) + script
        fw_run = subprocess.run([str(exe)], input="\n".join(full_script) + "\n", capture_output=True, text=True, timeout=60)
        assert fw_run.returncode == 0 and fw_run.stderr.strip() == "", fw_run.stdout + fw_run.stderr
        fw_lines = fw_run.stdout.splitlines()

        bus = SimBus()
        sim = SimController(bus, execution)
        py_lines = ["BEGIN ok" if sim.begin(0) else "BEGIN fault"]
        for line in script:
            py_lines.append(sim.handle(line, 0)[1])
        assert fw_lines == py_lines
        mode_str = f"execution cap_ma={P.EXEC_CURRENT_CAP_MA}" if execution else f"worn cap_ma={P.WORN_CURRENT_CAP_MA}"
        base = f"OK {P.FIRMWARE_NAME} {P.FIRMWARE_VERSION} {P.SERVO_MODEL} {mode_str}"
        assert py_lines[1] == base
        assert py_lines[2] == f"{base} 1"
        assert py_lines[3] == f"{base} 1099511627777"
        assert py_lines[4] == f"{base} abcXYZ09"
        assert py_lines[5] == f"{base} {seq64}"
        assert py_lines[6] == f"{base} 42"
        assert py_lines[7] == f"{base} 42"
        for bad_idx in range(8, len(py_lines)):
            assert py_lines[bad_idx] == "ERR unknown command", (bad_idx, py_lines[bad_idx])

    root = Path(__file__).resolve().parents[1]
    wiring = (root / "docs" / "wiring.md").read_text()
    hdr = (root / "firmware" / "src" / "controller.h").read_text()
    assert "seq" in next(line for line in wiring.splitlines() if line.startswith("| `V`"))
    assert "seq" in next(line for line in hdr.splitlines() if line.startswith("//   V"))


def test_r18_neon1_serial_link_tagged_sync_closes_df2_df6_and_corrupt_reply_desync(monkeypatch):
    """NEON-R17-1: Tagged V <seq> resync with session-unique non-repeating _sync_seq eliminates
    (1A) DF-6 slow-E Ctrl-C -> stop() -> retry stop()/query() 2-reply desync,
    (1B) DF-2 open-time failure on stale ERR bad byte in line or prior-session V <old_seq> in device EP3 (glove1 & hand1),
    (1C) corrupt non-ASCII/control replies clearing _dirty_tx, and GloveClient/Hand1 failing to call mark_dirty()."""
    import serial

    from app.link import LinkError, SerialLink
    from app.teleop import HAND1, Hand1, SimHand1

    clock, sim_glove, _, _ = _rig(lambda _t: {})
    sim_hand1 = SimHand1(lambda: clock() // 1_000_000)

    class DeviceEP3Port:
        """Models SAMD21/Pico USB CDC EP3/ReplyTx where host reset_input_buffer() cannot clear device TX FIFO."""

        def __init__(self, kind: str, initial_tx: list[bytes] | None = None, initial_rx: bytes = b"") -> None:
            self.kind = kind
            self.timeout = 0.5
            self.write_timeout = 0.5
            self.rx_line = bytearray(initial_rx)
            self.rx_bad = False
            self.tx_queue: list[bytes] = list(initial_tx or [])
            self.writes: list[bytes] = []
            self.slow_e_busy = False
            self.kbint_on_e_read = False
            self.deferred_rx = bytearray()

        def reset_input_buffer(self) -> None:
            pass  # device-side EP3 Bank 1 / ReplyTx survives host tcflush

        def reset_output_buffer(self) -> None:
            pass

        def _process_bytes(self, data: bytes) -> None:
            for b in data:
                if b == ord("\n"):
                    if self.rx_bad:
                        reply = "ERR bad byte in line"
                    else:
                        cmd_str = self.rx_line.decode("ascii", "replace")
                        if self.kind == "glove":
                            reply = sim_glove.handle(cmd_str, clock() // 1_000_000)
                        else:
                            reply = sim_hand1.request(cmd_str)
                    self.rx_line.clear()
                    self.rx_bad = False
                    self.tx_queue.append((reply + "\r\n").encode("ascii"))
                elif b == 0:
                    self.rx_bad = True
                else:
                    self.rx_line.append(b)

        def write(self, data: bytes) -> int:
            self.writes.append(bytes(data))
            if self.slow_e_busy:
                self.deferred_rx.extend(data)
                return len(data)
            self._process_bytes(data)
            return len(data)

        def readline(self) -> bytes:
            if self.kbint_on_e_read:
                self.kbint_on_e_read = False
                self.slow_e_busy = True
                raise KeyboardInterrupt("Ctrl-C during slow E")
            if self.slow_e_busy:
                return b""
            return self.tx_queue.pop(0) if self.tx_queue else b""

        def finish_slow_e(self) -> None:
            self.slow_e_busy = False
            buf = bytes(self.deferred_rx)
            self.deferred_rx.clear()
            self._process_bytes(buf)

        def close(self) -> None:
            pass

    # --- PROBE 1A: DF-6 slow-E Ctrl-C -> stop() -> retry stop() -> query() with zero stranded replies ---
    port_1a = DeviceEP3Port("glove")
    monkeypatch.setattr(serial, "Serial", lambda *_a, **_kw: port_1a)
    link_1a = SerialLink("/dev/glove", timeout_s=0.1)
    glove_1a = GloveClient(link_1a, clock)
    assert glove_1a.version().startswith("glove1 ")
    assert port_1a.tx_queue == []

    port_1a.kbint_on_e_read = True
    with pytest.raises(KeyboardInterrupt):
        glove_1a.enable()
    assert sim_glove.controller.enabled and link_1a._dirty_tx is True
    with pytest.raises(LinkError, match="dirty-TX flush"):
        glove_1a.stop()
    assert link_1a._dirty_tx is True

    # Slow E finishes: device processes deferred \x00\n, V <seq1>\n, X\n -> releases servos, leaves unread replies in EP3.
    port_1a.finish_slow_e()
    assert not sim_glove.controller.enabled and sim_glove.controller.reason == "stop"
    assert len(port_1a.tx_queue) >= 3  # S..., ERR bad byte in line, OK glove1 ... <seq1>, OK

    # Retry stop() on the SAME link while stale replies sit in device EP3: must drain all of them cleanly!
    glove_1a.stop()
    assert link_1a._dirty_tx is False
    assert port_1a.tx_queue == []  # ZERO stranded replies left in EP3!
    status_1a = glove_1a.query()
    assert status_1a["en"] == "0" and status_1a["reason"] == "stop"
    assert port_1a.tx_queue == []

    # --- PROBE 1B: Port open with stale ERR bad byte in line AND prior-session V <old_seq> in EP3 ---
    old_seq = link_1a._sync_seq
    stale_v = f"OK glove1 0.1.0 XL330-M077-T worn cap_ma={P.WORN_CURRENT_CAP_MA} {old_seq}\r\n".encode("ascii")
    port_1b = DeviceEP3Port(
        "glove",
        initial_tx=[b"ERR bad byte in line\r\n", stale_v],
        initial_rx=b"T 10 20",
    )
    monkeypatch.setattr(serial, "Serial", lambda *_a, **_kw: port_1b)
    link_1b = SerialLink("/dev/glove", timeout_s=0.1)
    assert link_1b._sync_seq != old_seq and link_1b._sync_seq > old_seq
    glove_1b = GloveClient(link_1b, clock)
    assert glove_1b.version().startswith("glove1 ")
    assert link_1b._dirty_tx is False and port_1b.tx_queue == []
    assert glove_1b.query()["bus"] == "ok"
    assert port_1b.tx_queue == []

    # Same stale-EP3 check for hand1 over glove1's SerialLink (stale ERR + stale prior-session V hand1 <old_seq>).
    stale_h1_v = f"V hand1 0.1.0 {link_1b._sync_seq}\r\n".encode("ascii")
    port_h1 = DeviceEP3Port(
        "hand1",
        initial_tx=[b"ERR bad byte in line\r\n", stale_h1_v],
        initial_rx=b"P 1 2",
    )
    monkeypatch.setattr(serial, "Serial", lambda *_a, **_kw: port_h1)
    link_h1 = SerialLink("/dev/hand1", timeout_s=0.05)
    assert link_h1._sync_seq != link_1b._sync_seq
    h1 = Hand1(link_h1)
    assert h1.limits() == HAND1
    assert link_h1._dirty_tx is False and port_h1.tx_queue == []

    # --- PROBE 1C: Corrupt non-ASCII/control replies retain _dirty_tx=True; GloveClient & Hand1 mark_dirty() ---
    class CorruptablePort(DeviceEP3Port):
        def __init__(self, kind: str) -> None:
            super().__init__(kind)
            self.inject_next_reply: bytes | None = None

        def write(self, data: bytes) -> int:
            if self.inject_next_reply is not None and not data.startswith(b"\x00\nV "):
                self.writes.append(bytes(data))
                self.tx_queue.append(self.inject_next_reply)
                self.inject_next_reply = None
                return len(data)
            return super().write(data)

    port_1c = CorruptablePort("glove")
    monkeypatch.setattr(serial, "Serial", lambda *_a, **_kw: port_1c)
    link_1c = SerialLink("/dev/glove", timeout_s=0.1)
    glove_1c = GloveClient(link_1c, clock)
    assert glove_1c.version().startswith("glove1 ") and link_1c._dirty_tx is False

    for corrupt in (b"\x01\x80\xff\r\n", b"OK\x07\r\n", b"OK\x7f\r\n", b"OK\r\r\n"):
        port_1c.inject_next_reply = corrupt
        with pytest.raises(LinkError):
            glove_1c.query()
        assert link_1c._dirty_tx is True  # MUST stay dirty before clearing!
        # Next call resyncs via V <seq> automatically and succeeds cleanly.
        assert glove_1c.query()["bus"] == "ok" and link_1c._dirty_tx is False

    # Clean-ASCII wrong-command / malformed replies on GloveClient must arm mark_dirty()!
    for wrong_reply, call in (
        (b"OK glove1 0.1.0 XL330-M077-T worn cap_ma=155\r\n", glove_1c.query),  # V reply to Q
        (b"OK\r\n", glove_1c.version),  # X reply to V
        (b"OK en=0 reason=boot\r\n", glove_1c.stop),  # non-exact X reply
        (b"OK\r\n", glove_1c.heartbeat),  # OK reply to H (expected S)
        (b"OK bad\r\n", glove_1c.limits),  # malformed L
    ):
        port_1c.inject_next_reply = wrong_reply
        with pytest.raises(GloveError):
            call()
        assert link_1c._dirty_tx is True, (wrong_reply, call)
        assert glove_1c.query()["bus"] == "ok" and link_1c._dirty_tx is False
    # Malformed Z reply also arms mark_dirty() BEFORE fail-closed _disarm_if_enabled() runs Q, so Q resyncs via V <seq>!
    n_writes_z = len(port_1c.writes)
    port_1c.inject_next_reply = b"OK 1 2 3\r\n"
    with pytest.raises(GloveError):
        glove_1c.set_home()
    z_writes = port_1c.writes[n_writes_z:]
    assert len(z_writes) == 3 and z_writes[0] == b"Z\n" and z_writes[1].startswith(b"\x00\nV ") and z_writes[2] == b"Q\n", z_writes
    assert glove_1c.query()["bus"] == "ok" and link_1c._dirty_tx is False

    # Clean-ASCII wrong-command / malformed replies on Hand1 must arm mark_dirty()!
    port_h1c = CorruptablePort("hand1")
    monkeypatch.setattr(serial, "Serial", lambda *_a, **_kw: port_h1c)
    link_h1c = SerialLink("/dev/hand1", timeout_s=0.05)
    h1c = Hand1(link_h1c)
    assert h1c.limits() == HAND1 and link_h1c._dirty_tx is False

    zeros_h1 = dict.fromkeys(HAND1, 0.0)
    for wrong_reply, call in (
        (b"OK P clamped=0\r\n", h1c.enable),
        (b"OK P clamped=0\r\n", h1c.stop),
        (b"OK P clamped=999\r\n", lambda: h1c.command(zeros_h1)),
        (b"L J01 bad\r\n", h1c.limits),
        (b"Q 1 none 0 bad\r\n", h1c.loads),
    ):
        port_h1c.inject_next_reply = wrong_reply
        with pytest.raises(RuntimeError):
            call()
        assert link_h1c._dirty_tx is True, (wrong_reply, call)
        assert h1c.limits() == HAND1 and link_h1c._dirty_tx is False


def test_r18_neon2_mapping_servo_currents_bool_overflow_and_bridge_extreme_gain():
    """NEON-R17-2: servo_currents() rejects bool/non-real torques, rejects overflowing huge finite torques
    cleanly with ValueError (never inf or raw OverflowError), supports overflow-free torque-space capping
    via cap_ma, and Bridge.step() stays finite & direction-preserving under extreme finite feedback_gain."""
    import math

    import numpy as np

    from app import mapping as M
    from app.teleop import Bridge, Hand1, SimHand1
    from cad import kinematics as K

    hand = P.HANDS["M"]
    q_home = K.HAND_HOME

    # 1. bool (True and False) and non-real torque inputs must raise ValueError.
    for bad_tau in (True, False, None, "0.1", 1 + 2j, 10**400):
        with pytest.raises(ValueError):
            M.servo_currents(hand, q_home, {"index_mcp": bad_tau})

    # 2. Direct un-capped servo_currents() with huge finite torques that overflow servo_current_ma() or solve()
    #    must raise ValueError (never return inf/NaN, never raise raw OverflowError, never silently zero at 1e308).
    for huge in (1e152, -1e152, 1e153, 1e200, 1e308, -1e308):
        with pytest.raises(ValueError, match="overflow|finite"):
            M.servo_currents(hand, q_home, {"index_mcp": huge})

    # 3. Capped servo_currents(..., cap_ma=cap) scales in torque space before squaring: finite & exact cap even at 1e308!
    cap = float(P.WORN_CURRENT_CAP_MA)
    ref_small = M.servo_currents(hand, q_home, {"index_mcp": -0.5}, cap_ma=cap)
    assert max(abs(v) for v in ref_small[:3]) == pytest.approx(cap)
    for huge in (-1e152, -1e200, -1e308):
        capped = M.servo_currents(hand, q_home, {"index_mcp": huge}, cap_ma=cap)
        assert len(capped) == N and all(math.isfinite(v) for v in capped)
        assert max(abs(v) for v in capped[:3]) == pytest.approx(cap)
        assert capped[3:] == [0.0] * (N - 3)
        assert capped[:3] == pytest.approx(ref_small[:3], rel=1e-9, abs=1e-9)

    # 4. End-to-end Bridge.step() with extreme finite feedback_gain (1e154, 1e250) on a blocked SimHand1:
    #    never produces NaN/inf, never crashes with GloveError, keeps currents capped and direction-preserving!
    for gain in (1e154, 1e250):
        clock, sim, link, glove = _rig(
            lambda t: {"index_mcp": 80.0 * min(t / 1.0, 1.0), "index_pip": 70.0 * min(t / 1.0, 1.0)}
        )
        hand1 = SimHand1(lambda: clock() // 1_000_000, blocked={"index_mcp_flex": 30.0})
        bridge = Bridge(glove, Hand1(hand1), feedback_gain=gain)
        bridge.start()
        for _ in range(80):
            state, _, _ = bridge.step()
            assert all(math.isfinite(c) and abs(c) <= bridge.cap_ma + 1e-9 for c in bridge.currents)
            clock.advance_ms(P.CONTROL_PERIOD_MS)
            link.poll()
        # Index arm hit obstacle and must saturate cleanly at exact worn cap with zero NaN and correct opposing sign.
        assert max(abs(c) for c in bridge.currents[:3]) == pytest.approx(P.WORN_CURRENT_CAP_MA)
        assert max(abs(c) for c in state.currents[:3]) == P.WORN_CURRENT_CAP_MA
        servo_nm = np.array([P.servo_torque_nm(ma) for ma in bridge.currents])
        op = K.hand_angles(hand, state.named())
        felt = dict(zip(K.HAND_NAMES, K.jacobian(hand, op).T @ servo_nm))
        assert felt["index_mcp"] < -0.02
        bridge.stop()


# --- Round 18 pre-council fold: CARBON-R17-2 remainder, CARBON-R17-3, CARBON-R17-4, OPUS-R17-1 ---
def test_r18_carbon2_operator_nan_inf_bool_hand1_loads_bounds_and_bridge_step_guards(monkeypatch):
    """CARBON-R17-2 remainder: servo_currents() validates operator poses against NaN/Inf/bool/non-real
    BEFORE the zero-torque short-circuit or K.jacobian() Unreachable catch; Hand1.loads() bounds
    |v| < 2.0e7 matching hand1 Writer::fixed2(); Bridge.step() & Bridge.start() raise ValueError on
    NaN/Inf/bool operator poses or any non-finite element in currents (never silently zeroing or poisoning)."""
    from app import mapping as M
    from app.teleop import HAND1_NAMES, Bridge, Hand1, SimHand1
    from cad import kinematics as K

    hand = P.HANDS["M"]
    n_h1 = len(HAND1_NAMES)

    # 1. servo_currents() rejects NaN/Inf/bool/non-real operator poses even with non-zero torque,
    #    zero torque, or cap_ma=0.0 (never swallows NaN via K.Unreachable into zeros!).
    for bad_op in (float("nan"), float("inf"), float("-inf"), True, False, None, "10.0", 10**400):
        for tau in ({"index_mcp": 0.05}, {}):
            with pytest.raises(ValueError):
                M.servo_currents(hand, {"index_mcp": bad_op}, tau)
        with pytest.raises(ValueError):
            M.servo_currents(hand, {"index_mcp": bad_op}, {"index_mcp": 0.05}, cap_ma=0.0)
    with pytest.raises(ValueError):
        M.servo_currents(hand, "not-a-mapping", {"index_mcp": 0.05})  # type: ignore[arg-type]

    # to_hand1() and feedback_torques() also reject non-real strings / overflowing big ints cleanly as ValueError.
    for bad_val in (True, False, None, "5", 10**400):
        with pytest.raises(ValueError):
            M.to_hand1({**K.HAND_HOME, "index_mcp": bad_val})  # type: ignore[dict-item]
        with pytest.raises(ValueError):
            M.feedback_torques({"index_mcp_flex": bad_val}, gain=1.0)  # type: ignore[dict-item]
        with pytest.raises(ValueError):
            M.feedback_torques({"index_mcp_flex": 0.1}, gain=bad_val)  # type: ignore[arg-type]

    # 2. Hand1.loads() bounds every target and estimate value to |v| < 2.0e7 (matching Writer::fixed2()).
    zeros = " ".join(["0.00"] * n_h1)
    for bad_num in ("1e155", "-1e155", "20000000.00", "-20000000.00", "2.0e7", "1e308"):
        dirty_calls = 0

        class _ExtremeQLink:
            def __init__(self, reply: str) -> None:
                self._reply = reply

            def mark_dirty(self) -> None:
                nonlocal dirty_calls
                dirty_calls += 1

            def request(self, _line: str) -> str:
                return self._reply

        bad_target = f"Q 1 none 0 {bad_num} " + " ".join(["0.00"] * (n_h1 - 1)) + f" | {zeros}"
        bad_est = f"Q 1 none 0 {zeros} | {bad_num} " + " ".join(["0.00"] * (n_h1 - 1))
        for q_reply in (bad_target, bad_est):
            dirty_calls = 0
            with pytest.raises(RuntimeError, match="hand1 Q: malformed reply"):
                Hand1(_ExtremeQLink(q_reply)).loads()
            assert dirty_calls == 1

    # 3. Bridge.step() raises ValueError (never silently zeros or poisons Bridge.currents) if K.hand_angles()
    #    returns NaN/Inf/bool or if any slot (including non-zero index!) of servo_currents() is NaN/Inf/bool.
    for bad_op in (float("nan"), float("inf"), float("-inf"), True):
        clock, sim, link, glove = _rig(lambda _t: {})
        h1 = SimHand1(lambda: clock() // 1_000_000)
        bridge = Bridge(glove, Hand1(h1))
        bridge.start()
        monkeypatch.setattr(K, "hand_angles", lambda _h, _s, v=bad_op: {**K.HAND_HOME, "index_mcp": v})
        with pytest.raises(ValueError):
            bridge.step()
        assert bridge.currents == [0.0] * N
        bridge.stop()
        monkeypatch.undo()

    # Non-finite / bool element at index 1 of an arm (where Python max(1.0, nan) == 1.0!) MUST still raise ValueError.
    from app import teleop as teleop_mod

    for bad_cur in (float("nan"), float("inf"), float("-inf"), True):
        clock, sim, link, glove = _rig(lambda _t: {})
        h1 = SimHand1(lambda: clock() // 1_000_000)
        bridge = Bridge(glove, Hand1(h1))
        bridge.start()
        monkeypatch.setattr(
            teleop_mod,
            "servo_currents",
            lambda *_a, v=bad_cur, **_kw: [1.0, v, 0.0] + [0.0] * (N - 3),
        )
        with pytest.raises(ValueError, match="finite"):
            bridge.step()
        assert bridge.currents == [0.0] * N
        bridge.stop()
        monkeypatch.undo()


def test_r18_carbon3_controller_and_sim_begin_full_reset_parity(tmp_path):
    """CARBON-R17-3: Controller::begin() and SimController.begin() must match byte-for-byte across
    mid-session resets (clearing zero_[] to 2048, bus_errors_ to 0, PD/torque/measured_ma state, and
    homed=0), both on a live bus and with hub power off; SimLink(sim) reconnect also resets zero/angle."""
    import subprocess

    from app.link import HOME_COUNTS
    from app.sim import SimBus, SimController
    from tests.test_firmware import build

    script = [
        "Z 2617 " + " ".join(["2048"] * (N - 1)),
        "Q",
        "E",
        "P " + " ".join(["10.0"] * N),
        "@ 20",
        "H",
        "# begin",
        "Q",
        "Z ?",
        "H",
        "Z 2617 " + " ".join(["2048"] * (N - 1)),
        "E",
        "T 100 " + " ".join(["0"] * (N - 1)),
        "@ 20",
        "~ 0",
        "@ 50",
        "Q",
        "# begin",
        "Q",
        "Z ?",
        "H",
        "~ 1",
        "@ 20",
        "Q",
    ]
    exe = build(tmp_path, "firmware_replay.cpp")
    fw_run = subprocess.run([str(exe)], input="\n".join(script) + "\n", capture_output=True, text=True, timeout=60)
    assert fw_run.returncode == 0 and fw_run.stderr.strip() == "", fw_run.stdout + fw_run.stderr
    fw_lines = fw_run.stdout.splitlines()

    bus = SimBus()
    sim, now, py_lines = SimController(bus, False), 0, []
    py_lines.append("BEGIN ok" if sim.begin(now) else "BEGIN fault")
    for line in script:
        if line == "# begin":
            py_lines.append("BEGIN ok" if sim.begin(now) else "BEGIN fault")
        elif line.startswith("@"):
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
            py_lines.append(sim.handle(line, now)[1])

    assert fw_lines == py_lines
    expected_z = "OK " + " ".join([str(HOME_COUNTS)] * N)
    # After live-bus # begin (index 6): homed=0, bus_err=0, Z ? == 2048 x 13, angle == 0.00.
    live_idx = py_lines.index("BEGIN ok", 1)
    assert "homed=0" in py_lines[live_idx + 1] and "bus_err=0" in py_lines[live_idx + 1]
    assert py_lines[live_idx + 2] == expected_z
    assert py_lines[live_idx + 3].startswith("S ") and " 0.00 0.00 " in py_lines[live_idx + 3]
    # After hub-off # begin: matches fresh boot (bus_err=1, reason=fault, homed=0, Z ? == 2048 x 13, measured_ma == 0).
    fault_idx = py_lines.index("BEGIN fault")
    assert (
        "reason=fault" in py_lines[fault_idx + 1]
        and "bus=down" in py_lines[fault_idx + 1]
        and "bus_err=1" in py_lines[fault_idx + 1]
        and "homed=0" in py_lines[fault_idx + 1]
    )
    assert py_lines[fault_idx + 2] == expected_z
    assert " 0.00 0.00 " in py_lines[fault_idx + 3] and py_lines[fault_idx + 3].endswith(" 0" * N)

    # SimLink(sim) USB-reconnect parity: reconnecting resets zero to [2048]*13 and angle[0] to 0.0.
    clock = ManualClock(1_000_000_000)
    sg = SimGlove(None)
    link1 = SimLink(sg, clock)
    glove1 = GloveClient(link1, clock)
    glove1.set_home([2617] + [HOME_COUNTS] * (N - 1))
    assert glove1.query()["homed"] == "1"
    assert abs(glove1.heartbeat().angles[0]) > 40.0
    link1.close()

    link2 = SimLink(sg, clock)
    glove2 = GloveClient(link2, clock)
    assert glove2.query()["homed"] == "0"
    assert link2.request("Z ?") == expected_z
    assert glove2.heartbeat().angles[0] == 0.0


def test_r18_carbon4_require_home_on_hardware_serial_link_and_mid_startup_reset(monkeypatch, tmp_path):
    """CARBON-R17-4: Hardware SerialLink paths enforce homed==1 via GloveClient.check(require_home=True)
    in GloveClient.check(), Recorder.record(), Bridge.start(), Runner.run(), and CLI hold/record/teleop/run,
    catching mid-startup controller resets during camera/tracker/hand1 init while keeping --sim / SimLink
    callers unaffected unless require_home=True is explicitly passed."""
    import serial

    from app.link import HOME_COUNTS, SerialLink
    from app.policy import Runner
    from app.recorder import Recorder
    from app.teleop import Bridge, Hand1, SimHand1

    clock = ManualClock(5_000_000_000)

    def make_serial_glove(execution_mode: bool = False):
        sg = SimGlove(lambda _t: {}, execution_mode=execution_mode)
        sg.begin(clock() // 1_000_000)

        class _SimSerialPort:
            def __init__(self, *_a, timeout=None, write_timeout=None, **_kw) -> None:
                self.timeout = timeout
                self.write_timeout = write_timeout
                self.rx = bytearray()
                self.rx_bad = False
                self.tx: list[bytes] = []

            def reset_input_buffer(self) -> None:
                pass

            def reset_output_buffer(self) -> None:
                pass

            def write(self, data: bytes) -> int:
                for b in data:
                    if b == ord("\n"):
                        if self.rx_bad:
                            rep = "ERR bad byte in line"
                        else:
                            rep = sg.handle(self.rx.decode("ascii", "replace"), clock() // 1_000_000)
                        self.rx.clear()
                        self.rx_bad = False
                        self.tx.append((rep + "\r\n").encode("ascii"))
                    elif b == 0:
                        self.rx_bad = True
                    else:
                        self.rx.append(b)
                return len(data)

            def readline(self) -> bytes:
                return self.tx.pop(0) if self.tx else b""

            def close(self) -> None:
                pass

        monkeypatch.setattr(serial, "Serial", _SimSerialPort)
        slink = SerialLink("/dev/glove", timeout_s=0.5)
        return sg, slink, GloveClient(slink, clock)

    class _ZeroPolicy:
        def act(self, _obs):
            return [0.0] * N

    # 1. Direct SerialLink callers refuse homed=0 by default and succeed after set_home().
    sg, slink, glove = make_serial_glove()
    assert glove.query()["homed"] == "0"
    with pytest.raises(GloveError, match="no home set"):
        glove.check()
    glove.check(require_home=False)  # explicit opt-out (used pre-set_home by CLI info/home)

    rec = Recorder(glove, clock=clock, sleep=lambda s: clock.advance_ms(max(s, 0.001) * 1000))
    with pytest.raises(GloveError, match="no home set"):
        rec.record(0.05)
    assert len(rec.joint) == 0

    h1 = SimHand1(lambda: clock() // 1_000_000)
    bridge = Bridge(glove, Hand1(h1))
    with pytest.raises(GloveError, match="no home set"):
        bridge.start()
    assert not sg.controller.enabled and not h1.enabled

    runner = Runner(glove, _ZeroPolicy(), clock=clock, sleep=lambda s: clock.advance_ms(max(s, 0.001) * 1000))
    with pytest.raises(GloveError, match="no home set"):
        runner.run(0.05)
    assert not sg.controller.enabled

    # Once homed via set_home(), all three SerialLink workflows succeed!
    glove.set_home([HOME_COUNTS] * N)
    glove.check()
    rec.record(0.03)
    assert len(rec.joint) >= 1
    bridge.start()
    bridge.stop()
    states = runner.run(0.03)
    assert len(states) >= 1 and not sg.controller.enabled

    # 2. SimLink callers stay unaffected when unhomed unless require_home=True is explicitly passed.
    sim_clk, _, sim_link, sim_glove = _rig(lambda _t: {})
    assert sim_glove.query()["homed"] == "0"
    sim_glove.check()
    with pytest.raises(GloveError, match="no home set"):
        sim_glove.check(require_home=True)
    Recorder(sim_glove, clock=sim_clk, sleep=lambda s: sim_clk.advance_ms(max(s, 0.001) * 1000)).record(0.03)
    with pytest.raises(GloveError, match="no home set"):
        Recorder(sim_glove, clock=sim_clk, sleep=lambda s: sim_clk.advance_ms(max(s, 0.001) * 1000), require_home=True).record(0.03)
    b_sim = Bridge(sim_glove, Hand1(SimHand1(lambda: sim_clk() // 1_000_000)))
    b_sim.start()
    b_sim.stop()
    with pytest.raises(GloveError, match="no home set"):
        Bridge(sim_glove, Hand1(SimHand1(lambda: sim_clk() // 1_000_000)), require_home=True).start()
    Runner(sim_glove, _ZeroPolicy(), clock=sim_clk, sleep=lambda s: sim_clk.advance_ms(max(s, 0.001) * 1000)).run(0.03)
    with pytest.raises(GloveError, match="no home set"):
        Runner(sim_glove, _ZeroPolicy(), clock=sim_clk, sleep=lambda s: sim_clk.advance_ms(max(s, 0.001) * 1000), require_home=True).run(0.03)

    # 3. CLI hardware paths: info --port & home --port succeed with homed=0, while mid-startup controller
    #    resets during RealSenseCamera / ViveTracker / hand1_link init (or before hold enable) are caught!
    home_file = tmp_path / "home.json"
    home_file.write_text(json.dumps([HOME_COUNTS] * N))

    sg_info, slink_info, _ = make_serial_glove()
    monkeypatch.setattr(cli, "SerialLink", lambda *_a, **_kw: slink_info)
    assert cli.main(["info", "--port", "/dev/glove"]) == 0
    out_home = tmp_path / "captured.json"
    sg_home, slink_home, _ = make_serial_glove()
    monkeypatch.setattr(cli, "SerialLink", lambda *_a, **_kw: slink_home)
    assert cli.main(["home", "--port", "/dev/glove", "--home", str(out_home)]) == 0
    assert json.loads(out_home.read_text()) == [HOME_COUNTS] * N

    # 3a. record --port --camera: OpenRB-150 resets during RealSenseCamera() warmup -> refused before recording!
    sg_rec, slink_rec, _ = make_serial_glove()

    class _ResettingCamera:
        blocking = False

        def __init__(self) -> None:
            assert sg_rec.controller.homed is True  # set_home() already ran
            sg_rec.controller.begin(clock() // 1_000_000)  # simulated mid-startup OpenRB-150 reset!

        def read(self):
            return None

        def close(self) -> None:
            pass

    monkeypatch.setattr(cli, "SerialLink", lambda *_a, **_kw: slink_rec)
    monkeypatch.setattr(cli, "RealSenseCamera", _ResettingCamera)
    ep_out = tmp_path / "reset_rec.npz"
    with pytest.raises(GloveError, match="no home set"):
        cli.main(["record", str(ep_out), "--port", "/dev/glove", "--home", str(home_file), "--camera", "--seconds", "0.05"])
    assert not ep_out.exists()

    # 3b. teleop --port --hand1-port: OpenRB-150 resets while opening hand1_link -> refused before enabling!
    sg_tel, slink_tel, _ = make_serial_glove()
    h1_tel = SimHand1(lambda: clock() // 1_000_000)

    def _serial_factory(port: str, *_a, **_kw):
        if port == "/dev/glove":
            return slink_tel
        assert sg_tel.controller.homed is True
        sg_tel.controller.begin(clock() // 1_000_000)  # reset during hand1 port open!
        return h1_tel

    monkeypatch.setattr(cli, "SerialLink", _serial_factory)
    with pytest.raises(GloveError, match="no home set"):
        cli.main(["teleop", "--port", "/dev/glove", "--hand1-port", "/dev/h1", "--home", str(home_file), "--seconds", "0.05"])
    assert not sg_tel.controller.enabled and not h1_tel.enabled

    # 3c. run --port --camera: OpenRB-150 resets during RealSenseCamera() init -> refused before enabling!
    sg_run, slink_run, _ = make_serial_glove()

    class _ResettingRunCamera:
        blocking = False

        def __init__(self) -> None:
            assert sg_run.controller.homed is True
            sg_run.controller.begin(clock() // 1_000_000)

        def read(self):
            return None

        def close(self) -> None:
            pass

    monkeypatch.setattr(cli, "SerialLink", lambda *_a, **_kw: slink_run)
    monkeypatch.setattr(cli, "RealSenseCamera", _ResettingRunCamera)
    monkeypatch.setattr(cli, "load_policy", lambda _s: _ZeroPolicy())
    with pytest.raises(GloveError, match="no home set"):
        cli.main(["run", "fake:policy", "--port", "/dev/glove", "--home", str(home_file), "--camera", "--seconds", "0.05"])
    assert not sg_run.controller.enabled

    # 3d. hold --port: OpenRB-150 resets right after set_home() -> caught before glove.enable()!
    sg_hold, slink_hold, _ = make_serial_glove()
    orig_req = slink_hold.request

    def _reset_after_z(line: str, timeout_s=None) -> str:
        res = orig_req(line, timeout_s=timeout_s)
        if line.startswith("Z "):
            sg_hold.controller.begin(clock() // 1_000_000)  # simulated reboot right after Z
        return res

    slink_hold.request = _reset_after_z  # type: ignore[method-assign]
    monkeypatch.setattr(cli, "SerialLink", lambda *_a, **_kw: slink_hold)
    with pytest.raises(GloveError, match="no home set"):
        cli.main(["hold", "index_pip=50", "--port", "/dev/glove", "--home", str(home_file), "--seconds", "0.05"])
    assert not sg_hold.controller.enabled


def test_r18_opus1_df6_timing_faithful_immediate_heartbeat_and_enable_followup(monkeypatch):
    """OPUS-R17-1: Timing-faithful regression test (P6b model: slow blocking E, 5 ms per-tick reply spacing,
    arrival-aware reset_input_buffer() that drops only lines already delivered to host, readline() honouring
    port.timeout). Immediately after a DF-6 flush-timeout stop() raises LinkError, both a follow-up
    heartbeat() AND a follow-up enable() on the SAME link must get their own replies with zero
    'GloveError: H: OK' or 'GloveError: E: OK' mis-pairing."""
    import time

    import serial

    from app.link import LinkError, SerialLink

    def run_p6b_case(followup: str) -> None:
        clock = ManualClock(1_000_000_000)
        sim_glove = SimGlove(lambda _t: {})
        sim_glove.begin(clock() // 1_000_000)

        class TimedFifoPort:
            """Faithful timing model of OpenRB-150 USB CDC: lines process in FIFO order, E blocks for
            `e_busy_s`, subsequent queued lines release one reply every `tick_spacing_s`,
            reset_input_buffer() drops ONLY already-arrived lines, and readline() honours self.timeout."""

            def __init__(self, *_a, timeout=None, write_timeout=None, **_kw) -> None:
                self.timeout = 0.10 if timeout is None else timeout
                self.write_timeout = write_timeout
                self.e_busy_s = 0.14  # > timeout_s (0.10 s) so DF-6 stop() times out while E is still busy
                self.tick_spacing_s = 0.005  # 5 ms spacing between queued replies (Opus P6b)
                self.rx = bytearray()
                self.rx_bad = False
                self.device_busy_until = 0.0
                self.tx: list[tuple[float, bytes]] = []  # (arrival_monotonic_s, line_bytes)
                self.kbint_on_e_read = False
                self.fifo_log: list[tuple[str, str]] = []

            def reset_input_buffer(self) -> None:
                now = time.monotonic()
                self.tx = [(ts, line) for ts, line in self.tx if ts > now]

            def reset_output_buffer(self) -> None:
                pass

            def write(self, data: bytes) -> int:
                now = time.monotonic()
                for b in data:
                    if b == ord("\n"):
                        start = max(now, self.device_busy_until)
                        if self.rx_bad:
                            cmd_label = "<NUL>"
                            finish = start + self.tick_spacing_s
                            reply = "ERR bad byte in line"
                        else:
                            cmd_str = self.rx.decode("ascii", "replace")
                            cmd_label = cmd_str.split()[0] if cmd_str.split() else ""
                            duration = self.e_busy_s if cmd_label == "E" else self.tick_spacing_s
                            finish = start + duration
                            clock.advance_ms(max(1.0, duration * 1000.0))
                            reply = sim_glove.handle(cmd_str, clock() // 1_000_000)
                        self.rx.clear()
                        self.rx_bad = False
                        self.device_busy_until = finish
                        self.tx.append((finish, (reply + "\r\n").encode("ascii")))
                        self.fifo_log.append((cmd_label, reply))
                    elif b == 0:
                        self.rx_bad = True
                    else:
                        self.rx.append(b)
                return len(data)

            def readline(self) -> bytes:
                if self.kbint_on_e_read:
                    self.kbint_on_e_read = False
                    raise KeyboardInterrupt("Ctrl-C during slow E")
                deadline = time.monotonic() + (self.timeout or 0.0)
                while True:
                    now = time.monotonic()
                    if self.tx and self.tx[0][0] <= now:
                        return self.tx.pop(0)[1]
                    if now >= deadline:
                        return b""
                    if self.tx:
                        wait = min(self.tx[0][0] - now, deadline - now, 0.005)
                    else:
                        wait = min(deadline - now, 0.005)
                    if wait > 0.0:
                        time.sleep(wait)

            def close(self) -> None:
                pass

        port_ref: list[TimedFifoPort] = []

        def _make_port(*a, **kw):
            p = TimedFifoPort(*a, **kw)
            port_ref.append(p)
            return p

        monkeypatch.setattr(serial, "Serial", _make_port)
        link = SerialLink("/dev/glove", timeout_s=0.10)
        glove = GloveClient(link, clock)
        assert glove.version().startswith("glove1 ")

        # Ctrl-C during slow E -> immediate stop() hits DF-6 flush timeout and queues X\n behind \x00\nV <seq1>\n.
        port_ref[0].kbint_on_e_read = True
        with pytest.raises(KeyboardInterrupt, match="Ctrl-C during slow E"):
            glove.enable()
        with pytest.raises(LinkError, match="dirty-TX flush"):
            glove.stop()
        assert link._dirty_tx is True

        # Immediately issue follow-up BEFORE slow E finishes (exact P6b race window!):
        # must NEVER raise 'GloveError: H: OK' or 'GloveError: E: OK'.
        if followup == "heartbeat":
            state = glove.heartbeat()
            assert state.enabled is False and state.fresh is True
            assert not sim_glove.controller.enabled and sim_glove.controller.reason == "stop"
        else:
            state = glove.enable()
            assert state.enabled is True and state.fresh is True
            assert sim_glove.controller.enabled is True
            glove.stop()
            assert not sim_glove.controller.enabled and sim_glove.controller.reason == "stop"
        assert link._dirty_tx is False
        assert port_ref[0].tx == []

    run_p6b_case("heartbeat")
    run_p6b_case("enable")


# --- Round 19 (Blind Neon R18-1..2 & Blind Carbon R18-1..3) ---
def test_r19_neon1_carbon1_runner_rejects_coerced_policy_actions_and_releases():
    """NEON-R18-1 + CARBON-R18-1: Runner.run() must validate raw policy.act() output BEFORE float coercion,
    rejecting bool, np.bool_, str, timedelta64/datetime64 (including NaT), complex, mappings, sets,
    wrong-shaped arrays, masked arrays, infinite iterators, and overflowing ints cleanly with ValueError,
    sending zero P commands and releasing all 13 servos."""
    import itertools
    from decimal import Decimal

    import numpy as np

    from app.policy import Runner

    bad_payloads = [
        ("list_bool_true", [True] * N),
        ("list_bool_mixed", [True, False] * 6 + [True]),
        ("ndarray_bool", np.ones(N, dtype=bool)),
        ("list_np_bool", [np.bool_(True)] * N),
        ("list_str", ["15.0"] * N),
        ("ndarray_str", np.array(["15.0"] * N)),
        ("timedelta64_nat", np.full(N, np.timedelta64("NaT", "ns"))),
        ("datetime64_nat", np.full(N, np.datetime64("NaT", "ns"))),
        ("timedelta64_val", np.array([10] * N, dtype="timedelta64[ns]")),
        ("datetime64_val", np.array([10] * N, dtype="datetime64[ns]")),
        ("list_timedelta64", [np.timedelta64(10, "ns")] * N),
        ("list_datetime64", [np.datetime64(10, "ns")] * N),
        ("ndarray_obj_bool", np.array([True] * N, dtype=object)),
        ("ndarray_obj_str", np.array(["15.0"] * N, dtype=object)),
        ("dict_pose", {n: 0.0 for n in P.JOINT_NAMES}),
        ("ndarray_2d_col", np.zeros((N, 1))),
        ("ndarray_2d_row", np.zeros((1, N))),
        ("list_complex", [1 + 0j] * N),
        ("ndarray_complex", np.zeros(N, dtype=np.complex128)),
        ("big_int_10_400", [10**400] * N),
        ("big_int_10_5000", [10**5000] * N),
        ("nan_list", [float("nan")] * N),
        ("inf_list", [float("inf")] * N),
        ("decimal_nan", [Decimal("NaN")] * N),
        ("decimal_snan", [Decimal("sNaN")] * N),
        ("decimal_overflow", [Decimal("1e500")] * N),
        ("masked_array", np.ma.array([0.0] * N, mask=[True] + [False] * (N - 1))),
        ("infinite_iter", itertools.repeat(0.0)),
        ("str_13", "0" * N),
        ("bytes_13", b"\x00" * N),
        ("set_13", set(range(N))),
        ("none", None),
    ]

    for label, payload in bad_payloads:
        clk = ManualClock(1_000_000_000)
        sg = SimGlove(None, execution_mode=True)
        sl = SimLink(sg, clk)
        sent_p: list[str] = []
        orig_req = sl.request

        def _spy(line: str, timeout_s=None, _o=orig_req, _p=sent_p):
            if line.startswith("P "):
                _p.append(line)
            return _o(line, timeout_s=timeout_s)

        sl.request = _spy  # type: ignore[method-assign]
        gc = GloveClient(sl, clk)
        pol = type("BadPol", (), {"act": lambda _self, _obs, v=payload: v})()
        runner = Runner(
            gc,
            pol,
            clock=clk,
            sleep=lambda s, c=clk, l=sl: (c.advance_ms(max(s, 0.001) * 1000), l.poll()),
            allow_execution=True,
        )
        with pytest.raises(ValueError, match="13 finite servo angles"):
            runner.run(0.03)
        assert sent_p == [], f"{label} sent live P command: {sent_p}"
        assert sum(1 for s in sg.bus.servo if s.torque) == 0, f"{label} left torque on"
        assert sg.controller.reason == "stop", f"{label} did not release cleanly"

    # Positive controls: valid int, float, Decimal, NumPy int/float arrays, object Decimal array, generator all succeed.
    good_payloads = [
        [0.0] * N,
        [1] * N,
        np.zeros(N, dtype=np.int64),
        np.full(N, 0.5, dtype=np.float32),
        [Decimal("0.5")] * N,
        np.array([Decimal("0.5")] * N, dtype=object),
    ]
    for payload in good_payloads:
        clk = ManualClock(1_000_000_000)
        sg = SimGlove(None, execution_mode=True)
        sl = SimLink(sg, clk)
        gc = GloveClient(sl, clk)
        pol = type("GoodPol", (), {"act": lambda _self, _obs, v=payload: v})()
        states = Runner(
            gc,
            pol,
            clock=clk,
            sleep=lambda s, c=clk, l=sl: (c.advance_ms(max(s, 0.001) * 1000), l.poll()),
            allow_execution=True,
        ).run(0.03)
        assert len(states) >= 1 and sum(1 for s in sg.bus.servo if s.torque) == 0


def test_r19_neon2_carbon3_uniform_scalar_size_and_link_validation(monkeypatch):
    """NEON-R18-2 + CARBON-R18-3: Uniform finite non-bool real validation (rejecting bool, np.bool_,
    np.timedelta64, np.datetime64, str, complex, NaN, inf, 10**400/10**5000 with ValueError; accepting
    int/float/Decimal/np.integer/np.floating), uniform ValueError on invalid hand size across
    Recorder/Runner/Bridge/SimGlove, and eager port/baud/timeout_s validation in SerialLink and SimLink."""
    import os
    from decimal import Decimal

    import numpy as np
    import serial

    from app import mapping as M
    from app import teleop as teleop_mod
    from app.link import HOME_COUNTS, SerialLink
    from app.policy import Runner
    from app.recorder import Recorder
    from app.teleop import Bridge, Hand1, SimHand1
    from cad import kinematics as K

    bad_reals = (
        True,
        False,
        np.bool_(True),
        np.bool_(False),
        "1.0",
        b"1.0",
        None,
        1 + 0j,
        np.complex128(1 + 0j),
        np.timedelta64(10, "ns"),
        np.timedelta64("NaT", "ns"),
        np.datetime64(10, "ns"),
        np.datetime64("NaT", "ns"),
        float("nan"),
        float("inf"),
        float("-inf"),
        Decimal("NaN"),
        Decimal("sNaN"),
        Decimal("Infinity"),
        Decimal("1e500"),
        10**400,
        10**5000,
    )

    # 1. Shared scalar validator in app/mapping.py + Hand1.command + GloveClient._finite_vector / set_home.
    for bad in bad_reals:
        with pytest.raises(ValueError):
            M._finite_real(bad, "x")
        with pytest.raises(ValueError):
            M.to_hand1({**K.HAND_HOME, "index_mcp": bad})  # type: ignore[dict-item]
        with pytest.raises(ValueError):
            M.feedback_torques({"index_mcp_flex": bad}, gain=1.0)  # type: ignore[dict-item]
        with pytest.raises(ValueError):
            M.servo_currents(P.HANDS["M"], K.HAND_HOME, {"index_mcp": bad})  # type: ignore[dict-item]

    clk, sg, sl, gc = _rig(lambda _t: {})
    h1 = SimHand1(lambda: clk() // 1_000_000)
    hand1 = Hand1(h1)
    for bad in (np.bool_(True), np.timedelta64(10, "ns"), np.datetime64("NaT", "ns"), "1.0", 10**400):
        with pytest.raises(ValueError):
            hand1.command({**dict.fromkeys(M.HAND1_NAMES, 0.0), "index_mcp_flex": bad})  # type: ignore[dict-item]
        with pytest.raises(GloveError):
            gc.position([bad] * N)
        with pytest.raises(GloveError):
            gc.torque([bad] * N)
        with pytest.raises(GloveError):
            gc.set_home([bad] * N)
    # Valid Decimal / NumPy scalars accepted by GloveClient and Hand1.
    assert gc.set_home([np.int64(HOME_COUNTS)] * N) == [HOME_COUNTS] * N
    assert gc.set_home(np.full(N, HOME_COUNTS, dtype=np.int64)) == [HOME_COUNTS] * N
    gc.enable()
    gc.position([Decimal("0.0")] * N)
    gc.torque([np.float32(0.0)] * N)
    gc.stop()
    hand1.command(dict.fromkeys(M.HAND1_NAMES, Decimal("0.0")))

    # 2. Bridge.__init__, Bridge.step, Runner.__init__, Runner.run, Recorder.record: uniform ValueError on bad reals
    #    and acceptance of np.int64 / np.float32 / Decimal!
    zero_pol = type("ZeroPol", (), {"act": lambda _self, _obs: [0.0] * N})()
    for bad in bad_reals:
        with pytest.raises(ValueError):
            Bridge(gc, hand1, feedback_gain=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            Bridge(gc, hand1, start_tol_deg=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="hz"):
            Runner(gc, zero_pol, hz=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            Runner(gc, zero_pol, clock=clk, sleep=lambda _s: None).run(bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            Recorder(gc, clock=clk, sleep=lambda _s: None).record(bad)  # type: ignore[arg-type]

    # Negative / non-positive rejections on seconds, feedback_gain, start_tol_deg, hz.
    for nonpos in (0, 0.0, -1.0, Decimal("0"), Decimal("1e-500")):
        with pytest.raises(ValueError):
            Recorder(gc, clock=clk, sleep=lambda _s: None).record(nonpos)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            Runner(gc, zero_pol, clock=clk, sleep=lambda _s: None).run(nonpos)  # type: ignore[arg-type]
    for neg in (-0.1, np.float32(-1.0), Decimal("-0.01")):
        with pytest.raises(ValueError):
            Bridge(gc, hand1, feedback_gain=neg)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            Bridge(gc, hand1, start_tol_deg=neg)  # type: ignore[arg-type]

    # Bridge.step() rejects np.bool_, np.timedelta64, str, None, 10**400 immediately without mutating self.currents!
    for bad_cur in (np.bool_(True), np.bool_(False), np.timedelta64(10, "ns"), "1.0", None, 10**400):
        c2, _, _, g2 = _rig(lambda _t: {})
        b2 = Bridge(g2, Hand1(SimHand1(lambda: c2() // 1_000_000)))
        b2.start()
        monkeypatch.setattr(teleop_mod, "servo_currents", lambda *_a, v=bad_cur, **_kw: [v] + [0.0] * (N - 1))
        with pytest.raises(ValueError, match="finite"):
            b2.step()
        assert b2.currents == [0.0] * N
        b2.stop()
        monkeypatch.undo()

    # Valid np.int64 / np.float32 / Decimal accepted end-to-end by Recorder.record, Runner, and Bridge!
    for dur in (np.int64(1), np.float32(0.03), Decimal("0.03")):
        c3, _, l3, g3 = _rig(lambda _t: {})
        rec = Recorder(g3, clock=c3, sleep=lambda s, c=c3, l=l3: (c.advance_ms(max(s, 0.001) * 1000), l.poll()))
        rec.record(dur)
        assert len(rec.joint) >= 1
        r3 = Runner(
            g3,
            zero_pol,
            hz=np.float32(50.0),
            clock=c3,
            sleep=lambda s, c=c3, l=l3: (c.advance_ms(max(s, 0.001) * 1000), l.poll()),
        )
        states = r3.run(dur)
        assert len(states) >= 1
    b_ok = Bridge(gc, hand1, feedback_gain=Decimal("0.5"), start_tol_deg=np.float32(15.0))
    assert b_ok.gain == pytest.approx(0.5) and b_ok.start_tol_deg == pytest.approx(15.0)

    # 3. Invalid hand size raises ValueError (never KeyError/TypeError) across Recorder, Runner, Bridge, SimGlove.
    for bad_size in ("XL", "", "m", None, 123, ["M"]):
        with pytest.raises(ValueError, match="hand size"):
            Recorder(gc, size=bad_size)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="hand size"):
            Runner(gc, zero_pol, size=bad_size)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="hand size"):
            Bridge(gc, hand1, size=bad_size)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="hand size"):
            SimGlove(None, size=bad_size)  # type: ignore[arg-type]

    # 4. Eager port / baud / timeout_s validation in SerialLink.__init__, SerialLink.request, and SimLink.request!
    open_calls: list[tuple] = []

    class _CountingPort:
        def __init__(self, port, baud, timeout=None, write_timeout=None) -> None:
            open_calls.append((port, baud, timeout, write_timeout))
            self.timeout = timeout
            self.write_timeout = write_timeout
            self.writes: list[bytes] = []

        def reset_input_buffer(self) -> None:
            pass

        def reset_output_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            self.writes.append(data)
            return len(data)

        def readline(self) -> bytes:
            return b"OK\r\n"

        def close(self) -> None:
            pass

    monkeypatch.setattr(serial, "Serial", _CountingPort)
    for bad_port in ("", "   ", None, 123, "/dev/tty\x00", "/dev/tty\n", "/dev/tty\r", "/dev/tty\x7f"):
        with pytest.raises(ValueError, match="port"):
            SerialLink(bad_port)  # type: ignore[arg-type]
    for bad_baud in (0, -1, 0x80000000, 10**400, True, False, np.bool_(True), 115200.0, "115200", None):
        with pytest.raises(ValueError, match="baud"):
            SerialLink("/dev/glove", baud=bad_baud)  # type: ignore[arg-type]
    bad_timeouts = (
        0.0,
        -0.1,
        3600.1,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        np.bool_(True),
        np.timedelta64(1, "s"),
        np.datetime64(1, "s"),
        "0.5",
        None,
        10**400,
        Decimal("0"),
        Decimal("1e-500"),
    )
    for bad_t in bad_timeouts:
        with pytest.raises(ValueError, match="timeout_s"):
            SerialLink("/dev/glove", timeout_s=bad_t)  # type: ignore[arg-type]
    assert open_calls == [], "invalid SerialLink args must fail BEFORE opening serial.Serial"

    # Valid Decimal / np.float32 / np.int64 timeout_s and boundary bauds (1, 0x7FFFFFFF) open with float timeout.
    slink = SerialLink("/dev/glove", baud=0x7FFFFFFF, timeout_s=Decimal("0.25"))
    assert open_calls[-1] == ("/dev/glove", 0x7FFFFFFF, 0.25, 0.25) and isinstance(slink._timeout_s, float)
    slink._dirty_tx = False
    for bad_t in bad_timeouts:
        if bad_t is None:
            continue  # None means use default self._timeout_s
        with pytest.raises(ValueError, match="timeout_s"):
            slink.request("Q", timeout_s=bad_t)  # type: ignore[arg-type]
        assert slink._dirty_tx is False and slink._port.writes == []
        with pytest.raises(ValueError, match="timeout_s"):
            sl.request("Q", timeout_s=bad_t)  # type: ignore[arg-type]
    # Valid non-float real timeout_s accepted in both SerialLink.request and SimLink.request.
    assert slink.request("Q", timeout_s=np.float32(0.5)) == "OK"
    assert sl.request("Q", timeout_s=Decimal("0.5")).startswith("OK ")
    assert sl.request("Q", timeout_s=np.int64(1)).startswith("OK ")

    # Real POSIX pty sanity check: bad timeout_s / baud fail before touching the pty; valid Decimal timeout opens cleanly.
    monkeypatch.undo()
    master_fd, slave_fd = os.openpty()
    try:
        slave_path = os.ttyname(slave_fd)
        with pytest.raises(ValueError, match="timeout_s"):
            SerialLink(slave_path, timeout_s=float("nan"))
        with pytest.raises(ValueError, match="timeout_s"):
            SerialLink(slave_path, timeout_s=float("inf"))
        with pytest.raises(ValueError, match="baud"):
            SerialLink(slave_path, baud=0)
        real_link = SerialLink(slave_path, baud=115200, timeout_s=Decimal("0.1"))
        try:
            assert real_link._timeout_s == pytest.approx(0.1)
            with pytest.raises(ValueError, match="timeout_s"):
                real_link.request("Q", timeout_s=float("nan"))
        finally:
            real_link.close()
    finally:
        os.close(master_fd)
        os.close(slave_fd)


@pytest.mark.parametrize("execution", [False, True])
def test_r19_carbon2_handle_512_byte_line_cap_cpp_python_parity(tmp_path, execution):
    """CARBON-R18-2: Direct C++ Controller::handle() (via firmware_replay) and Python SimController.handle()
    must agree byte-for-byte on 511-byte (accepted, refreshes link timeout) and >=512-byte (rejected with
    'ERR line too long' without executing or refreshing last_cmd_ms_) lines."""
    import subprocess

    from app.sim import SimBus, SimController
    from tests.test_firmware import build

    line511_h = " " * 510 + "H"
    line512_h = " " * 511 + "H"
    line513_h = " " * 512 + "H"
    line512_e = " " * 511 + "E"
    assert len(line511_h) == 511 and len(line512_h) == 512 and len(line513_h) == 513 and len(line512_e) == 512

    script = [
        *(["# execution"] if execution else []),
        line512_e,  # rejected while disabled -> stays disabled
        "Q",
        "E",
        "@ 90",
        line511_h,  # exact 511 bytes -> accepted, refreshes last_cmd_ms_
        "@ 20",
        "Q",  # en=1 age_ms=20 (Q is an accepted command and resets last_cmd_ms_)
        "@ 90",  # age_ms=90 since Q
        line512_h,  # exact 512 bytes -> ERR line too long, does NOT refresh last_cmd_ms_
        "@ 20",  # age_ms=110 -> released with reason=link
        "Q",
        "E",
        "@ 90",
        line513_h,  # 513 bytes -> ERR line too long, does NOT refresh last_cmd_ms_
        "@ 20",
        "Q",
        "E",
        "@ 110",
        line512_h,  # arrives after timeout -> releases first AND returns ERR line too long
        "Q",
    ]

    exe = build(tmp_path, "firmware_replay.cpp")
    fw_run = subprocess.run([str(exe)], input="\n".join(script) + "\n", capture_output=True, text=True, timeout=60)
    assert fw_run.returncode == 0 and fw_run.stderr.strip() == "", fw_run.stdout + fw_run.stderr
    fw_lines = fw_run.stdout.splitlines()

    bus = SimBus()
    sim, now, py_lines = SimController(bus, execution), 0, []
    py_lines.append("BEGIN ok" if sim.begin(now) else "BEGIN fault")
    for line in script:
        if line.startswith("#"):
            continue
        if line.startswith("@"):
            for _ in range(0, int(line[1:]), P.CONTROL_PERIOD_MS):
                now += P.CONTROL_PERIOD_MS
                bus.advance(P.CONTROL_PERIOD_MS)
                sim.tick(now)
        else:
            py_lines.append(sim.handle(line, now)[1])

    assert fw_lines == py_lines
    assert py_lines[1] == "ERR line too long" and "en=0 reason=boot" in py_lines[2]
    assert py_lines[4].startswith("S 90 1 1 ")
    assert "en=1 reason=none" in py_lines[5] and "age_ms=20" in py_lines[5]
    assert py_lines[6] == "ERR line too long"
    assert "en=0 reason=link" in py_lines[7] and "age_ms=110" in py_lines[7]
    assert py_lines[9] == "ERR line too long"
    assert "en=0 reason=link" in py_lines[10] and "age_ms=110" in py_lines[10]
    assert py_lines[12] == "ERR line too long"
    assert "en=0 reason=link" in py_lines[13]


def test_r19_opus_r18_1_first_flush_boot_budget_glove1_only(monkeypatch):
    """OPUS-R18-1: Pin the one-shot first-flush boot/EEPROM budget on glove1 (0.5 s link -> ENABLE_TIMEOUT_S 4.5 s
    on first resync only, subsequent resyncs stay at 0.5 s; hand1 0.05 s link never stretches to 4.5 s)."""
    import sys

    import app.link as link_mod
    from app.link import ENABLE_TIMEOUT_S, LinkError, SerialLink

    now = [0.0]
    monkeypatch.setattr(link_mod.time, "monotonic", lambda: now[0])

    class _FakeSerialException(Exception):
        pass

    class _FakeBootBusyPort:
        def __init__(self, timeout: float, busy_until: float):
            self._timeout = timeout
            self.busy_until = busy_until
            self.timeout_writes: list[float] = []
            self._pending_seq: bytes | None = None
            self._pending_cmd: bytes | None = None

        @property
        def timeout(self) -> float:
            return self._timeout

        @timeout.setter
        def timeout(self, value: float) -> None:
            self.timeout_writes.append(float(value))
            self._timeout = float(value)

        def write(self, data: bytes) -> int:
            raw = bytes(data)
            for chunk in raw.split(b"\n"):
                if chunk.startswith(b"V "):
                    self._pending_seq = chunk[2:]
                elif chunk == b"L":
                    self._pending_cmd = b"L"
            return len(raw)

        def flush(self) -> None:
            pass

        def reset_input_buffer(self) -> None:
            pass

        def reset_output_buffer(self) -> None:
            pass

        def close(self) -> None:
            pass

        def readline(self) -> bytes:
            if self._pending_seq is not None:
                if now[0] + self._timeout >= self.busy_until:
                    now[0] = max(now[0], self.busy_until)
                    seq = self._pending_seq
                    self._pending_seq = None
                    return b"OK glove1 1.0.0 b1 worn cap_ma=155 " + seq + b"\r\n"
                now[0] += self._timeout
                return b""
            if self._pending_cmd == b"L":
                self._pending_cmd = None
                return b"OK L\r\n"
            return b""

    ports: list[_FakeBootBusyPort] = []

    class _FakeSerialModule:
        SerialException = _FakeSerialException

        @staticmethod
        def Serial(port: str, baud: int, timeout: float, write_timeout: float):
            p = _FakeBootBusyPort(timeout=timeout, busy_until=now[0] + 2.79)
            ports.append(p)
            return p

    monkeypatch.setitem(sys.modules, "serial", _FakeSerialModule)

    # A) First flush on glove1 (default 0.5 s timeout) gets ENABLE_TIMEOUT_S (4.5 s) and succeeds at 2.79 s.
    link = SerialLink("/dev/fake-glove1", timeout_s=0.5)
    port = ports[-1]
    assert link.request("L") == "OK L"
    assert port.timeout_writes == [pytest.approx(ENABLE_TIMEOUT_S), pytest.approx(0.5)]
    assert now[0] == pytest.approx(2.79)

    # B) Subsequent dirty flush on the same glove1 link stays capped at 0.5 s (no 4.5 s stretch).
    port.timeout_writes.clear()
    t0 = now[0]
    port.busy_until = t0 + 2.79
    link.mark_dirty()
    with pytest.raises(LinkError, match="no reply to dirty-TX flush"):
        link.request("L")
    assert port.timeout_writes == []
    assert now[0] - t0 == pytest.approx(0.5)

    # C) hand1-style 0.05 s link never receives the glove1 4.5 s first-flush boot budget.
    t1 = now[0]
    hand1_link = SerialLink("/dev/fake-hand1", timeout_s=0.05)
    hand1_port = ports[-1]
    with pytest.raises(LinkError, match="no reply to dirty-TX flush"):
        hand1_link.request("L")
    assert hand1_port.timeout_writes == []
    assert now[0] - t1 == pytest.approx(0.05)


def test_r19_opus_r18_2_hand1_limits_magnitude_bound_and_feedback_torques_overflow():
    """OPUS-R18-2: Pin Hand1.limits() 2e7 magnitude rejection (lo, hi, home) with mark_dirty()
    and feedback_torques() float64 overflow rejection."""
    from app.mapping import HAND1, HAND1_NAMES, feedback_torques
    from app.teleop import Hand1

    class _ReplySpyLink:
        def __init__(self, reply: str):
            self.reply = reply
            self.dirty_calls = 0

        def request(self, line: str, timeout_s: float | None = None) -> str:
            assert line == "L"
            return self.reply

        def mark_dirty(self) -> None:
            self.dirty_calls += 1

    def _build_l_reply(override_joint: str, lo: float, hi: float, home: float) -> str:
        rows = []
        for idx, name in enumerate(HAND1_NAMES):
            code = f"J{idx:02d}"
            _, d_lo, d_hi = HAND1[name]
            if name == override_joint:
                rows.append(f"{code} {name} {lo} {hi} {home}")
            else:
                rows.append(f"{code} {name} {d_lo} {d_hi} 0.0")
        return "L " + ";".join(rows)

    first = HAND1_NAMES[0]
    for bad_lo, bad_hi, bad_home in (
        (-3.0e7, 90.0, 0.0),
        (0.0, 3.0e7, 0.0),
        (0.0, 90.0, 3.0e7),
    ):
        spy = _ReplySpyLink(_build_l_reply(first, bad_lo, bad_hi, bad_home))
        with pytest.raises(RuntimeError, match="hand1 L: malformed reply"):
            Hand1(spy).limits()
        assert spy.dirty_calls == 1

    with pytest.raises(ValueError, match="overflowed"):
        feedback_torques({h: 1.0e7 for h in HAND1_NAMES}, 1.0e305)


# --- Round 20: Blind Neon R19 (NEON-R19-1..3) & Blind Carbon R19 (CARBON-R19-1..5) ---
def test_r20_carbon_r19_1_serial_link_close_wrapping_idempotency_and_cli_teardown(monkeypatch, tmp_path):
    """CARBON-R19-1: SerialLink.close() must wrap serial/OS/termios errors in LinkError, be idempotent,
    reject subsequent request() calls with LinkError, and app/main.py teardown must never mask primary
    exceptions (GloveError, LinkError, ValueError, KeyboardInterrupt) while still raising LinkError on
    close() failure after an otherwise clean run."""
    import json
    import serial
    import termios

    from app import main as cli
    from app.link import GloveError, LinkError, SerialLink, SimLink
    from app.sim import SimGlove
    from app.teleop import SimHand1

    # 1. SerialLink.close() wrapping (OSError, termios.error, SerialException), idempotency, and closed request().
    for exc_factory in (
        lambda: OSError(5, "Input/output error on close"),
        lambda: termios.error(9, "Bad file descriptor"),
        lambda: serial.SerialException("port vanished on close"),
    ):
        close_calls = [0]

        class _CloseFailPort:
            def __init__(self, port, baud, timeout=None, write_timeout=None):
                self.timeout = timeout
                self.write_timeout = write_timeout

            def reset_input_buffer(self):
                pass

            def reset_output_buffer(self):
                pass

            def write(self, data):
                return len(data)

            def readline(self):
                return b"OK\r\n"

            def close(self):
                close_calls[0] += 1
                raise exc_factory()

        monkeypatch.setattr(serial, "Serial", _CloseFailPort)
        link = SerialLink("/dev/fake")
        with pytest.raises(LinkError, match="cannot close port"):
            link.close()
        assert close_calls[0] == 1
        # Idempotent: second close() is a no-op and does not invoke underlying close() again.
        link.close()
        assert close_calls[0] == 1
        # Request after close() fails with LinkError (while invalid line still raises ValueError).
        with pytest.raises(LinkError, match="closed"):
            link.request("Q")
        with pytest.raises(ValueError):
            link.request("")

    # Clean close() is also idempotent and marks link closed for request().
    clean_close_calls = [0]

    class _CleanClosePort:
        def __init__(self, port, baud, timeout=None, write_timeout=None):
            self.timeout = timeout
            self.write_timeout = write_timeout

        def close(self):
            clean_close_calls[0] += 1

    monkeypatch.setattr(serial, "Serial", _CleanClosePort)
    clean_link = SerialLink("/dev/fake")
    clean_link.close()
    clean_link.close()
    assert clean_close_calls[0] == 1
    with pytest.raises(LinkError, match="closed"):
        clean_link.request("V")

    # 2. app/main.py outer link.close(): never masks GloveError / KeyboardInterrupt, raises LinkError on clean run.
    class _UnpluggedInfoPort:
        mode = "glove_error"
        close_calls = 0

        def __init__(self, port, baud, timeout=None, write_timeout=None):
            self.timeout = timeout
            self.write_timeout = write_timeout
            self._sync: list[bytes] = []
            self._sim = SimLink(SimGlove(cli.demo_operator), ManualClock(5_000_000_000))

        def reset_input_buffer(self):
            pass

        def reset_output_buffer(self):
            pass

        def write(self, data):
            if data.startswith(b"\x00\nV ") and data.endswith(b"\n"):
                seq = data[len(b"\x00\nV ") : -1]
                self._sync.append(
                    f"OK glove1 0.1.0 XL330-M077-T worn cap_ma={P.WORN_CURRENT_CAP_MA} ".encode("ascii") + seq + b"\r\n"
                )
            else:
                self._cmd = data[:-1].decode("ascii")
            return len(data)

        def readline(self):
            if self._sync:
                return self._sync.pop(0)
            if self.mode == "glove_error":
                return b"ERR disabled: fault\r\n"
            if self.mode == "kbint":
                raise KeyboardInterrupt("user Ctrl-C")
            return (self._sim.request(self._cmd) + "\r\n").encode("ascii")

        def close(self):
            _UnpluggedInfoPort.close_calls += 1
            raise OSError(5, "Input/output error on close")

    monkeypatch.setattr(serial, "Serial", _UnpluggedInfoPort)
    _UnpluggedInfoPort.mode = "glove_error"
    _UnpluggedInfoPort.close_calls = 0
    with pytest.raises(GloveError):
        cli.main(["info", "--port", "/dev/fake"])
    assert _UnpluggedInfoPort.close_calls == 1

    _UnpluggedInfoPort.mode = "kbint"
    _UnpluggedInfoPort.close_calls = 0
    with pytest.raises(KeyboardInterrupt):
        cli.main(["info", "--port", "/dev/fake"])
    assert _UnpluggedInfoPort.close_calls == 1

    _UnpluggedInfoPort.mode = "clean"
    _UnpluggedInfoPort.close_calls = 0
    with pytest.raises(LinkError, match="cannot close port"):
        cli.main(["info", "--port", "/dev/fake"])
    assert _UnpluggedInfoPort.close_calls == 1

    # 3. app/main.py teleop teardown: hand1_link.close() and link.close() preserve primary errors and propagate
    #    LinkError on clean-run close failure.
    home = tmp_path / "home.json"
    home.write_text(json.dumps([2048] * N))

    def _run_teleop_case(*, fail_step: BaseException | None, fail_hand1_close: bool, fail_glove_close: bool):
        closed: list[str] = []
        tel_clock, _, reg_tel = _patch_cli_clock(monkeypatch, patch_sim_link=False)

        class _TeleopFakeSerial:
            def __init__(self, port, baud=P.USB_BAUD, timeout_s=0.5):
                self.port = port
                self.inner = (
                    reg_tel(SimLink(SimGlove(cli.demo_operator), tel_clock))
                    if port == "/dev/glove"
                    else SimHand1(lambda: tel_clock() // 1_000_000)
                )
                self._step_seen = 0

            def request(self, line, timeout_s=None):
                if self.port == "/dev/glove" and line.startswith("T "):
                    self._step_seen += 1
                    if fail_step is not None and self._step_seen == 1:
                        raise fail_step
                return self.inner.request(line)

            def mark_dirty(self):
                pass

            def close(self):
                closed.append(self.port)
                if isinstance(self.inner, SimLink):
                    self.inner.close()
                if self.port == "/dev/hand1" and fail_hand1_close:
                    raise LinkError("cannot close port: hand1 EIO")
                if self.port == "/dev/glove" and fail_glove_close:
                    raise LinkError("cannot close port: glove EIO")

        monkeypatch.setattr(cli, "SerialLink", _TeleopFakeSerial)
        return closed

    closed = _run_teleop_case(fail_step=GloveError("primary glove fault"), fail_hand1_close=True, fail_glove_close=True)
    with pytest.raises(GloveError, match="primary glove fault"):
        cli.main(["teleop", "--port", "/dev/glove", "--hand1-port", "/dev/hand1", "--home", str(home), "--seconds", "0.05"])
    assert closed == ["/dev/hand1", "/dev/glove"]

    closed = _run_teleop_case(fail_step=KeyboardInterrupt("teleop Ctrl-C"), fail_hand1_close=True, fail_glove_close=True)
    with pytest.raises(KeyboardInterrupt, match="teleop Ctrl-C"):
        cli.main(["teleop", "--port", "/dev/glove", "--hand1-port", "/dev/hand1", "--home", str(home), "--seconds", "0.05"])
    assert closed == ["/dev/hand1", "/dev/glove"]

    closed = _run_teleop_case(fail_step=None, fail_hand1_close=True, fail_glove_close=True)
    with pytest.raises(LinkError, match="hand1 EIO"):
        cli.main(["teleop", "--port", "/dev/glove", "--hand1-port", "/dev/hand1", "--home", str(home), "--seconds", "0.02"])
    assert closed == ["/dev/hand1", "/dev/glove"]

    closed = _run_teleop_case(fail_step=None, fail_hand1_close=False, fail_glove_close=True)
    with pytest.raises(LinkError, match="glove EIO"):
        cli.main(["teleop", "--port", "/dev/glove", "--hand1-port", "/dev/hand1", "--home", str(home), "--seconds", "0.02"])
    assert closed == ["/dev/hand1", "/dev/glove"]


def test_r20_carbon_r19_2_cli_pre_link_port_validation(monkeypatch, tmp_path, capsys):
    """CARBON-R19-2: app/main.py must validate --port and --hand1-port via _validate_port before opening
    any SerialLink or sending Z home, exiting cleanly with SystemExit(2)."""
    import json

    from app import main as cli

    home = tmp_path / "home.json"
    home.write_text(json.dumps([2048] * N))
    opened: list[str] = []
    sent: list[str] = []

    class _SpySerialLink:
        def __init__(self, port, baud=P.USB_BAUD, timeout_s=0.5):
            opened.append(port)

        def request(self, line, timeout_s=None):
            sent.append(line)
            return "OK"

        def close(self):
            pass

    monkeypatch.setattr(cli, "SerialLink", _SpySerialLink)

    for bad_port in ("   ", "\t\t", "/dev/tty\x00", "/dev/tty\n", "/dev/tty\r", "/dev/tty\x7f"):
        for argv in (
            ["info", "--port", bad_port],
            ["teleop", "--port", "/dev/glove", "--hand1-port", bad_port, "--home", str(home)],
            ["teleop", "--port", bad_port, "--hand1-port", "/dev/hand1", "--home", str(home)],
        ):
            with pytest.raises(SystemExit) as excinfo:
                cli.main(argv)
            assert excinfo.value.code == 2
            err = capsys.readouterr().err
            assert "Traceback" not in err and "port" in err
    assert opened == [] and sent == []


def test_r20_carbon_r19_3_replay_policy_act_validates_observation_t(tmp_path):
    """CARBON-R19-3: ReplayPolicy.act() must validate observation mapping, presence of 't', and finite real
    observation['t'] via finite_real (rejecting bool, np.bool_, timedelta64, datetime64, NaN, +-inf, etc.)."""
    from decimal import Decimal

    import numpy as np

    from app.policy import ReplayPolicy

    ep = tmp_path / "ep.npz"
    np.savez(
        ep,
        t_joint=np.array([0, 1_000_000_000], dtype=np.int64),
        servo_deg=np.vstack([np.zeros(N), np.full(N, 12.5)]),
        joint_names=np.array(P.JOINT_NAMES),
    )
    pol = ReplayPolicy(ep)

    for bad_obs in (None, [0.0], "0.5", {}, {"servo_deg": np.zeros(N)}):
        with pytest.raises(ValueError):
            pol.act(bad_obs)  # type: ignore[arg-type]

    for bad_t in (
        True,
        False,
        np.bool_(True),
        np.bool_(False),
        float("nan"),
        float("inf"),
        float("-inf"),
        np.timedelta64(1, "s"),
        np.datetime64("NaT", "ns"),
        "0.5",
        [0.0, 1.0],
        None,
        10**400,
        Decimal("NaN"),
        Decimal("Infinity"),
    ):
        with pytest.raises(ValueError, match="observation time t"):
            pol.act({"t": bad_t})

    for good_t, expected in (
        (0, 0.0),
        (0.5, 6.25),
        (np.int64(1), 12.5),
        (np.float32(0.5), 6.25),
        (Decimal("0.5"), 6.25),
    ):
        out = pol.act({"t": good_t})
        assert out.shape == (N,) and np.allclose(out, expected)


def test_r20_neon_r19_1_carbon_r19_4_sim_hand1_sync_tag_max_len():
    """NEON-R19-1 / CARBON-R19-4: SimHand1 must bound V <seq> to 1..64 ASCII alphanumeric characters
    (HAND1_SYNC_TAG_MAX_LEN = 64), matching compiled hand1 C++ firmware."""
    from app.teleop import HAND1_SYNC_TAG_MAX_LEN, SimHand1

    assert HAND1_SYNC_TAG_MAX_LEN == 64
    sh = SimHand1(lambda: 0)
    tag1 = "a"
    tag64 = "a" * 64
    tag65 = "a" * 65
    tag100 = "Z9" * 50
    assert sh.request(f"V {tag1}") == f"V hand1 0.1.0 {tag1}"
    assert sh.request(f"V {tag64}") == f"V hand1 0.1.0 {tag64}"
    assert sh.request(f"V {tag65}") == "ERR unknown command or wrong arguments"
    assert sh.request(f"V {tag100}") == "ERR unknown command or wrong arguments"


def test_r20_neon_r19_2_glove_client_limits_magnitude_bound_and_mark_dirty():
    """NEON-R19-2: GloveClient.limits() must enforce abs(v) < 2.0e7 and call mark_dirty() via
    _protocol_error() on out-of-range bounds (matching Hand1.limits(), Hand1.loads(), and GloveClient._state())."""
    from app.link import GloveClient, GloveError

    good_q = f"OK en=0 reason=boot mode=worn cap_ma={P.WORN_CURRENT_CAP_MA} age_ms=0 bus=ok read_us=0 bus_err=0 homed=0"

    class _ReplySpyLink:
        def __init__(self, reply: str):
            self.reply = reply
            self.dirty_calls = 0

        def request(self, line: str, timeout_s: float | None = None) -> str:
            if line == "Q":
                return good_q
            assert line == "L"
            return self.reply

        def mark_dirty(self) -> None:
            self.dirty_calls += 1

    def _build_glove_l(override_name: str, lo: float, hi: float) -> str:
        items = []
        for j in P.JOINTS:
            if j.name == override_name:
                items.append(f"{j.name}={lo}:{hi}")
            else:
                items.append(f"{j.name}={j.lo:.2f}:{j.hi:.2f}")
        return "OK " + " ".join(items)

    first = P.JOINTS[0].name
    ok_spy = _ReplySpyLink(_build_glove_l(first, -19999999.99, 19999999.99))
    lim = GloveClient(ok_spy).limits()
    assert lim[first] == (-19999999.99, 19999999.99) and ok_spy.dirty_calls == 0

    for bad_lo, bad_hi in (
        (-2.0e7, 90.0),
        (0.0, 2.0e7),
        (-2.0e7, 2.0e7),
        (-3.0e7, 90.0),
        (0.0, 3.0e7),
        (-1.0e300, 1.0e300),
    ):
        spy = _ReplySpyLink(_build_glove_l(first, bad_lo, bad_hi))
        with pytest.raises(GloveError, match="L: invalid limit bounds"):
            GloveClient(spy).limits()
        assert spy.dirty_calls == 1

        spy_check = _ReplySpyLink(_build_glove_l(first, bad_lo, bad_hi))
        with pytest.raises(GloveError, match="L: invalid limit bounds"):
            GloveClient(spy_check).check()
        assert spy_check.dirty_calls == 1


def test_r20_carbon_r19_5_reject_contradictory_en_reason_pairs():
    """CARBON-R19-5: Hand1.loads() and GloveClient.query() must enforce firmware en/reason invariants
    (en==1 iff reason=='none'; en==0 requires a known stop reason) and arm mark_dirty() on violation."""
    from app.link import GloveClient, GloveError
    from app.mapping import HAND1_NAMES
    from app.teleop import Hand1

    class _CannedDirtyLink:
        def __init__(self, reply: str):
            self.reply = reply
            self.dirty_calls = 0

        def request(self, line: str, timeout_s: float | None = None) -> str:
            return self.reply

        def mark_dirty(self) -> None:
            self.dirty_calls += 1

    # 1. Hand1.loads()
    zeros = " ".join(["0.00"] * len(HAND1_NAMES))
    c_en = _CannedDirtyLink(f"Q 1 none 0 {zeros} | {zeros}")
    assert Hand1(c_en).loads() == dict.fromkeys(HAND1_NAMES, 0.0) and c_en.dirty_calls == 0

    for stop_reason in ("boot", "host", "timeout", "rail", "board"):
        c_dis = _CannedDirtyLink(f"Q 0 {stop_reason} 0 {zeros} | {zeros}")
        with pytest.raises(RuntimeError, match=f"hand1 is not enabled: {stop_reason}"):
            Hand1(c_dis).loads()
        assert c_dis.dirty_calls == 0  # legitimate disabled state must NOT mark link dirty

    for bad_en, bad_reason in (
        ("1", "boot"),
        ("1", "host"),
        ("1", "timeout"),
        ("1", "rail"),
        ("1", "board"),
        ("1", "bogus"),
        ("0", "none"),
        ("0", "bogus"),
    ):
        c_bad = _CannedDirtyLink(f"Q {bad_en} {bad_reason} 0 {zeros} | {zeros}")
        with pytest.raises(RuntimeError, match="hand1 Q: malformed reply"):
            Hand1(c_bad).loads()
        assert c_bad.dirty_calls == 1

    # 2. GloveClient.query()
    def _gq(en: str, reason: str) -> str:
        return (
            f"OK en={en} reason={reason} mode=worn cap_ma={P.WORN_CURRENT_CAP_MA} "
            "age_ms=0 bus=ok read_us=0 bus_err=0 homed=1"
        )

    c_g_en = _CannedDirtyLink(_gq("1", "none"))
    assert GloveClient(c_g_en).query()["reason"] == "none" and c_g_en.dirty_calls == 0

    for stop_reason in ("boot", "stop", "link", "bus", "fault"):
        c_g_dis = _CannedDirtyLink(_gq("0", stop_reason))
        q = GloveClient(c_g_dis).query()
        assert q["en"] == "0" and q["reason"] == stop_reason and c_g_dis.dirty_calls == 0

    for bad_en, bad_reason in (
        ("1", "boot"),
        ("1", "stop"),
        ("1", "link"),
        ("1", "bus"),
        ("1", "fault"),
        ("1", "bogus"),
        ("0", "none"),
        ("0", "bogus"),
        ("0", "host"),
    ):
        c_g_bad = _CannedDirtyLink(_gq(bad_en, bad_reason))
        with pytest.raises(GloveError, match="Q: malformed status fields"):
            GloveClient(c_g_bad).query()
        assert c_g_bad.dirty_calls == 1


def test_r20_neon_r19_3_reject_embedded_nul_in_output_and_home_paths(tmp_path, capsys):
    """NEON-R19-3: validate_episode_output_path, _validate_home_output_path, and --home read path
    must reject paths containing embedded NUL bytes upfront with ValueError / SystemExit(2)."""
    from pathlib import Path

    from app import main as cli
    from app.recorder import validate_episode_output_path

    bad_ep_str = str(tmp_path / "a\x00b.npz")
    bad_ep_nosuf = str(tmp_path / "a\x00b")
    bad_home_str = str(tmp_path / "a\x00b.json")

    for bad_ep in (bad_ep_str, Path(bad_ep_str), bad_ep_nosuf, Path(bad_ep_nosuf)):
        with pytest.raises(ValueError, match="NUL"):
            validate_episode_output_path(bad_ep)

    for bad_home in (bad_home_str, Path(bad_home_str)):
        with pytest.raises(ValueError, match="NUL"):
            cli._validate_home_output_path(bad_home)

    for argv in (
        ["home", "--sim", "--home", bad_home_str],
        ["info", "--sim", "--home", bad_home_str],
        ["record", bad_ep_str, "--sim", "--seconds", "0.1"],
    ):
        with pytest.raises(SystemExit) as excinfo:
            cli.main(argv)
        assert excinfo.value.code == 2
        err = capsys.readouterr().err
        assert "Traceback" not in err and "NUL" in err


def test_r20_opus_r19_1_array_like_tensors_and_0d_ndarrays_in_finite_validators_and_runner(tmp_path):
    """OPUS-R19-1: finite_real(), finite_vector(), finite_int_vector(), and Runner.run() must accept
    clean 1-D numeric __array__ / __array_interface__ tensors (duck-typed torch/JAX) and 0-d numeric
    ndarrays (including lists of 0-d arrays), while rejecting hostile __array__ tensors (bool, str,
    bytes, timedelta64, datetime64, complex, NaN, +-Inf, wrong shape, MaskedArray, invalid object dtype,
    raising/malformed __array__/__array_interface__, and Mapping/str/bytes/set subclasses with __array__)
    with zero live P commands sent and torque cleanly released."""
    import numpy as np

    from app.link import HOME_COUNTS
    from app.mapping import finite_int_vector, finite_real, finite_vector
    from app.policy import ReplayPolicy, Runner

    class _TorchLike0D:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def __array__(self, dtype=None):
            return self._arr if dtype is None else self._arr.astype(dtype)

    class _TorchLike1D:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def __array__(self, dtype=None):
            return self._arr if dtype is None else self._arr.astype(dtype)

        def __iter__(self):
            for x in self._arr:
                yield _TorchLike0D(np.asarray(x))

    class _JaxLike1D:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def __array__(self, dtype=None, copy=None):
            return np.array(self._arr, dtype=dtype, copy=copy)

        @property
        def __array_interface__(self):
            return self._arr.__array_interface__

    class _ArrayOnly1D:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def __array__(self):
            return self._arr

    class _ArrayInterfaceOnly1D:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        @property
        def __array_interface__(self):
            return self._arr.__array_interface__

    class _RaisingArray:
        def __init__(self, exc: Exception, *, fallback_iter: bool = False) -> None:
            self._exc = exc
            self._fallback_iter = fallback_iter

        def __array__(self, dtype=None):
            raise self._exc

        def __iter__(self):
            if not self._fallback_iter:
                raise TypeError("not iterable")
            return iter([0.0] * N)

    class _RaisingAttrArray:
        @property
        def __array__(self):
            raise RuntimeError("broken __array__ property")

    class _BadReturnArray:
        def __init__(self, ret: object) -> None:
            self._ret = ret

        def __array__(self, dtype=None):
            return self if self._ret == "self" else self._ret

    class _NonCallableArray:
        def __init__(self, val: object) -> None:
            self.__array__ = val

    class _BadArrayInterface:
        def __init__(self, val: object) -> None:
            self.__array_interface__ = val

    class _DictWithArray(dict):
        def __init__(self, data: dict, arr: np.ndarray) -> None:
            super().__init__(data)
            self._arr = arr

        def __array__(self, dtype=None):
            return self._arr

    class _StrWithArray(str):
        def __new__(cls, text: str, arr: np.ndarray):
            obj = super().__new__(cls, text)
            obj._arr = arr
            return obj

        def __array__(self, dtype=None):
            return self._arr

    class _BytesWithArray(bytes):
        def __new__(cls, raw: bytes, arr: np.ndarray):
            obj = super().__new__(cls, raw)
            obj._arr = arr
            return obj

        def __array__(self, dtype=None):
            return self._arr

    class _SetWithArray(set):
        def __init__(self, items, arr: np.ndarray) -> None:
            super().__init__(items)
            self._arr = arr

        def __array__(self, dtype=None):
            return self._arr

    # 1. finite_real(): accepts 0-d numeric ndarrays (all numeric dtypes + read-only) and 0-d tensors.
    ro_0d = np.array(1.5, dtype=np.float32)
    ro_0d.flags.writeable = False
    for good_scalar, expected in (
        (np.array(1.5, dtype=np.float64), 1.5),
        (np.array(-0.5, dtype=np.float32), -0.5),
        (np.array(0.25, dtype=np.float16), 0.25),
        (np.array(7, dtype=np.int32), 7.0),
        (np.array(-3, dtype=np.int64), -3.0),
        (np.array(4, dtype=np.uint64), 4.0),
        (ro_0d, 1.5),
        (_TorchLike0D(np.array(1.25, dtype=np.float32)), 1.25),
        (_TorchLike0D(np.array(3, dtype=np.int64)), 3.0),
    ):
        val = finite_real(good_scalar, "x")
        assert type(val) is float and val == pytest.approx(expected)

    # ReplayPolicy.act() accepts 0-d numeric ndarray / 0-d tensor for observation['t'].
    ep = tmp_path / "ep_0d.npz"
    np.savez(
        ep,
        t_joint=np.array([0, 1_000_000_000], dtype=np.int64),
        servo_deg=np.vstack([np.zeros(N), np.full(N, 10.0)]),
        joint_names=np.array(P.JOINT_NAMES),
    )
    replay = ReplayPolicy(ep)
    assert np.allclose(replay.act({"t": np.array(0.5, dtype=np.float32)}), 5.0)
    assert np.allclose(replay.act({"t": _TorchLike0D(np.array(0.5, dtype=np.float64))}), 5.0)

    # 2. finite_real(): rejects non-numeric, non-finite, masked, wrong-ndim, object, or hostile 0-d arrays.
    bad_scalars = [
        np.array(True),
        np.array(False),
        np.array("1.5"),
        np.array(b"1.5"),
        np.array(1 + 0j),
        np.array(np.timedelta64(1, "ns")),
        np.array(np.timedelta64("NaT", "ns")),
        np.array(np.datetime64(1, "ns")),
        np.array(np.datetime64("NaT", "ns")),
        np.array(float("nan")),
        np.array(float("inf")),
        np.array(float("-inf")),
        np.array(1.5, dtype=object),
        np.array(True, dtype=object),
        np.array([1.5]),
        np.zeros((1, 1)),
        np.ma.array(1.5, mask=True),
        np.ma.array(1.5, mask=False),
        np.ma.masked,
        _TorchLike0D(np.array(True)),
        _TorchLike0D(np.array("1.5")),
        _TorchLike0D(np.array(float("nan"))),
        _TorchLike0D(np.array(float("inf"))),
        _TorchLike0D(np.ma.array(1.5, mask=True)),
        _TorchLike0D(np.ma.array(1.5, mask=False)),
        _TorchLike0D(np.array([1.5])),
        _RaisingArray(RuntimeError("grad")),
        _RaisingAttrArray(),
        _BadReturnArray(1.5),
        _BadReturnArray("self"),
        _DictWithArray({"a": 1.0}, np.array(1.0)),
        _StrWithArray("1.0", np.array(1.0)),
        _BytesWithArray(b"1.0", np.array(1.0)),
        _SetWithArray({1.0}, np.array(1.0)),
    ]
    for bad_s in bad_scalars:
        with pytest.raises(ValueError):
            finite_real(bad_s, "x")

    # 3. Positive Runner.run() controls: torch/JAX __array__ tensors, __array_interface__, and 0-d element lists.
    good_runner_payloads = [
        ("torch_float32", _TorchLike1D(np.full(N, 5.0, dtype=np.float32)), 5.0),
        ("torch_float64", _TorchLike1D(np.full(N, 4.5, dtype=np.float64)), 4.5),
        ("torch_int32", _TorchLike1D(np.full(N, 3, dtype=np.int32)), 3.0),
        ("torch_int64", _TorchLike1D(np.full(N, 2, dtype=np.int64)), 2.0),
        ("jax_float32", _JaxLike1D(np.full(N, 3.5, dtype=np.float32)), 3.5),
        ("array_only_no_iter", _ArrayOnly1D(np.full(N, 4.0, dtype=np.float32)), 4.0),
        ("array_interface_only", _ArrayInterfaceOnly1D(np.full(N, 2.5, dtype=np.float64)), 2.5),
        ("list_0d_float32", [np.array(1.5, dtype=np.float32)] * N, 1.5),
        ("list_0d_int64", [np.array(2, dtype=np.int64)] * N, 2.0),
        ("list_0d_torch", [_TorchLike0D(np.array(1.25, dtype=np.float32))] * N, 1.25),
        ("obj_array_0d", np.array([np.array(0.5)] * N, dtype=object), 0.5),
    ]
    for label, payload, expected_deg in good_runner_payloads:
        assert finite_vector(payload, N, "action") == pytest.approx([expected_deg] * N), label
        clk = ManualClock(1_000_000_000)
        sg = SimGlove(None, execution_mode=True)
        sl = SimLink(sg, clk)
        sent_p: list[str] = []
        orig_req = sl.request

        def _spy_good(line: str, timeout_s=None, _o=orig_req, _p=sent_p):
            if line.startswith("P "):
                _p.append(line)
            return _o(line, timeout_s=timeout_s)

        sl.request = _spy_good  # type: ignore[method-assign]
        gc = GloveClient(sl, clk)
        pol = type("TensorPol", (), {"act": lambda _self, _obs, v=payload: v})()
        states = Runner(
            gc,
            pol,
            clock=clk,
            sleep=lambda s, c=clk, l=sl: (c.advance_ms(max(s, 0.001) * 1000), l.poll()),
            allow_execution=True,
        ).run(0.03)
        assert len(states) >= 1, label
        assert len(sent_p) >= 1 and f"{expected_deg:.2f}" in sent_p[0], f"{label}: {sent_p}"
        assert sum(1 for s in sg.bus.servo if s.torque) == 0, label
        assert sg.controller.reason == "stop", label

    # GloveClient.position(), torque(), and set_home() accept valid array-likes and 0-d arrays.
    _, _, _, gc_ok = _rig(None)
    assert gc_ok.set_home(_TorchLike1D(np.full(N, HOME_COUNTS, dtype=np.int64))) == [HOME_COUNTS] * N
    assert gc_ok.set_home([np.array(HOME_COUNTS, dtype=np.int32)] * N) == [HOME_COUNTS] * N
    with pytest.raises(GloveError):
        gc_ok.set_home(_TorchLike1D(np.full(N, float(HOME_COUNTS), dtype=np.float64)))
    with pytest.raises(GloveError):
        gc_ok.set_home(_TorchLike1D(np.ma.array([HOME_COUNTS] * N, mask=False)))
    assert finite_int_vector(_ArrayOnly1D(np.full(N, 10, dtype=np.int32)), N, "counts") == [10] * N
    gc_ok.enable()
    gc_ok.position(_TorchLike1D(np.zeros(N, dtype=np.float32)))
    gc_ok.torque([np.array(0.0, dtype=np.float32)] * N)
    gc_ok.stop()

    # 4. Negative / hostile Runner.run() controls: rejected cleanly with zero P commands and torque released.
    hostile_payloads = [
        ("tensor_bool", _TorchLike1D(np.ones(N, dtype=bool))),
        ("tensor_str", _TorchLike1D(np.array(["5.0"] * N))),
        ("tensor_bytes", _TorchLike1D(np.array([b"5.0"] * N))),
        ("tensor_timedelta", _TorchLike1D(np.array([10] * N, dtype="timedelta64[ns]"))),
        ("tensor_timedelta_nat", _TorchLike1D(np.full(N, np.timedelta64("NaT", "ns")))),
        ("tensor_datetime", _TorchLike1D(np.array([10] * N, dtype="datetime64[ns]"))),
        ("tensor_complex", _TorchLike1D(np.zeros(N, dtype=np.complex128))),
        ("tensor_nan", _TorchLike1D(np.full(N, np.nan))),
        ("tensor_pos_inf", _TorchLike1D(np.full(N, np.inf))),
        ("tensor_neg_inf", _TorchLike1D(np.full(N, -np.inf))),
        ("tensor_2d_col", _TorchLike1D(np.zeros((N, 1)))),
        ("tensor_2d_row", _TorchLike1D(np.zeros((1, N)))),
        ("tensor_0d", _TorchLike1D(np.array(0.0))),
        ("tensor_short", _TorchLike1D(np.zeros(N - 1))),
        ("tensor_long", _TorchLike1D(np.zeros(N + 1))),
        ("tensor_masked_true", _TorchLike1D(np.ma.array([0.0] * N, mask=[True] + [False] * (N - 1)))),
        ("tensor_masked_false", _TorchLike1D(np.ma.array([0.0] * N, mask=False))),
        ("direct_masked_false", np.ma.array([0.0] * N, mask=False)),
        ("tensor_obj_bool", _TorchLike1D(np.array([True] * N, dtype=object))),
        ("tensor_obj_str", _TorchLike1D(np.array(["1.0"] * N, dtype=object))),
        ("tensor_obj_masked", _TorchLike1D(np.array([np.ma.masked] * N, dtype=object))),
        ("tensor_structured_void", _TorchLike1D(np.array([(0.0,)] * N, dtype=[("x", "f8")]))),
        ("raising_array_with_iter_trap", _RaisingArray(RuntimeError("requires grad"), fallback_iter=True)),
        ("raising_array_cuda", _RaisingArray(TypeError("cuda tensor"), fallback_iter=False)),
        ("raising_array_property", _RaisingAttrArray()),
        ("bad_array_returns_list", _BadReturnArray([0.0] * N)),
        ("bad_array_returns_none", _BadReturnArray(None)),
        ("bad_array_returns_self", _BadReturnArray("self")),
        ("non_callable_array_none", _NonCallableArray(None)),
        ("non_callable_array_int", _NonCallableArray(42)),
        ("bad_array_interface_none", _BadArrayInterface(None)),
        ("bad_array_interface_empty", _BadArrayInterface({})),
        ("dict_with_array", _DictWithArray({n: 0.0 for n in P.JOINT_NAMES}, np.zeros(N))),
        ("str_with_array", _StrWithArray("0" * N, np.zeros(N))),
        ("bytes_with_array", _BytesWithArray(b"0" * N, np.zeros(N))),
        ("set_with_array", _SetWithArray(set(range(N)), np.zeros(N))),
        ("list_0d_bool", [np.array(True)] * N),
        ("list_0d_str", [np.array("1.0")] * N),
        ("list_0d_nan", [np.array(float("nan"))] * N),
        ("list_0d_1d_elem", [np.array([0.0])] * N),
        ("list_0d_masked_true", [np.ma.array(0.0, mask=True)] * N),
        ("list_0d_masked_false", [np.ma.array(0.0, mask=False)] * N),
        ("list_0d_masked_const", [np.ma.masked] * N),
        ("list_0d_object", [np.array(1.0, dtype=object)] * N),
    ]
    for label, payload in hostile_payloads:
        clk = ManualClock(1_000_000_000)
        sg = SimGlove(None, execution_mode=True)
        sl = SimLink(sg, clk)
        sent_p: list[str] = []
        orig_req = sl.request

        def _spy_bad(line: str, timeout_s=None, _o=orig_req, _p=sent_p):
            if line.startswith("P "):
                _p.append(line)
            return _o(line, timeout_s=timeout_s)

        sl.request = _spy_bad  # type: ignore[method-assign]
        gc = GloveClient(sl, clk)
        pol = type("HostileTensorPol", (), {"act": lambda _self, _obs, v=payload: v})()
        runner = Runner(
            gc,
            pol,
            clock=clk,
            sleep=lambda s, c=clk, l=sl: (c.advance_ms(max(s, 0.001) * 1000), l.poll()),
            allow_execution=True,
        )
        with pytest.raises(ValueError, match="13 finite servo angles"):
            runner.run(0.03)
        assert sent_p == [], f"{label} sent live P command: {sent_p}"
        assert sum(1 for s in sg.bus.servo if s.torque) == 0, f"{label} left torque on"
        assert sg.controller.reason == "stop", f"{label} did not release cleanly"


# --- Round 21 fixes: NEON-R20-1 (Recorder tail settle wrap/reset guard) & NEON-R20-2 (ReplayPolicy overflow) ---
def test_r21_neon_r20_1_recorder_tail_settle_guards_reset_and_backward_wraparound():
    """NEON-R20-1: Recorder.record() tail settle loop must guard ((s.glove_ms - first_stale_ms) & 0xFFFFFFFF)
    with < 0x80000000 and detect controller reset (backward glove_ms jump / reason=fault / homed=0 loss) so a
    reboot onto a dead bus NEVER wraps to ~4.29e9 ms and falsely returns success, while genuine forward 32-bit
    rollover across 0xFFFFFFF0 -> 0x00000020 on separated transient misses still succeeds."""
    from app.link import GloveClient, ManualClock, SimLink
    from app.recorder import Recorder
    from app.sim import SimGlove

    # 1. Exact Neon R20 repro on real SimGlove/SimController (homed before record, resets onto dead bus at tail).
    for call_set_home in (True, False):
        clock = ManualClock(10_000_000_000)
        sim = SimGlove(None)
        link = SimLink(sim, clock)
        glove = GloveClient(link, clock)
        if call_set_home:
            glove.set_home()
        step = [0]

        def sleep_reboot_dead(s: float, _step=step, _sim=sim, _clock=clock, _link=link) -> None:
            _step[0] += 1
            if _step[0] == 2:
                _sim.bus.fail_reads = 1
                _clock.advance_ms(10)
                _link.poll()
            elif _step[0] == 3:
                _sim.bus.power = False
                _clock.now_ns = 50_000_000
                _link._last_ms = 50
                _sim.begin(50)
            else:
                _clock.advance_ms(max(s * 1000.0, 10.0))
                _link.poll()

        rec = Recorder(glove, clock=clock, sleep=sleep_reboot_dead)
        with pytest.raises(GloveError):
            rec.record(0.02)
        q_after = glove.query()
        assert q_after["bus"] == "down" and q_after["reason"] == "fault" and q_after["homed"] == "0"

    # 2. Tiny backward glove_ms jump (-1 ms -> 0xFFFFFFFF) on a dead-bus controller must NOT falsely break.
    clock_b = ManualClock(10_000_000_000)
    sim_b = SimGlove(None)
    link_b = SimLink(sim_b, clock_b)
    glove_b = GloveClient(link_b, clock_b)
    step_b = [0]

    def sleep_tiny_back(s: float) -> None:
        step_b[0] += 1
        if step_b[0] == 2:
            sim_b.bus.fail_reads = 1
            clock_b.advance_ms(10)
            link_b.poll()
        elif step_b[0] == 3:
            sim_b.bus.power = False
            clock_b.now_ns -= 1_000_000  # -1 ms -> unsigned delta 0xFFFFFFFF
        else:
            clock_b.advance_ms(max(s * 1000.0, 10.0))
            link_b.poll()

    with pytest.raises(GloveError):
        Recorder(glove_b, clock=clock_b, sleep=sleep_tiny_back).record(0.02)

    # 3. Forward jump onto a dead-bus faulted controller (uptime 10 ms -> reboot at 80 ms, elapsed=50 ms >= 40 ms,
    #    reason=fault, bus=down, bus_err=1) must NOT falsely break even when unhomed.
    clock_f = ManualClock(10_000_000)
    sim_f = SimGlove(None)
    link_f = SimLink(sim_f, clock_f)
    glove_f = GloveClient(link_f, clock_f)
    step_f = [0]

    def sleep_fwd_fault(s: float) -> None:
        step_f[0] += 1
        if step_f[0] == 2:
            sim_f.bus.fail_reads = 1
            clock_f.advance_ms(10)
            link_f.poll()
        elif step_f[0] == 3:
            sim_f.bus.power = False
            clock_f.now_ns = 80_000_000
            link_f._last_ms = 80
            sim_f.begin(80)
        else:
            clock_f.advance_ms(max(s * 1000.0, 10.0))
            link_f.poll()

    with pytest.raises(GloveError):
        Recorder(glove_f, clock=clock_f, sleep=sleep_fwd_fault).record(0.02)

    # 4. Homed controller rebooting onto a LIVE bus (homed drops 1 -> 0) during recording or tail settle MUST abort.
    for reboot_at_step in (2, 3):
        clock_l = ManualClock(10_000_000_000)
        sim_l = SimGlove(None)
        link_l = SimLink(sim_l, clock_l)
        glove_l = GloveClient(link_l, clock_l)
        glove_l.set_home()
        step_l = [0]

        def sleep_reboot_live(s: float, _step=step_l, _sim=sim_l, _clock=clock_l, _link=link_l, _at=reboot_at_step) -> None:
            _step[0] += 1
            if _at == 3 and _step[0] == 2:
                _sim.bus.fail_reads = 1
                _clock.advance_ms(10)
                _link.poll()
            elif _step[0] == _at:
                _clock.now_ns = 50_000_000
                _link._last_ms = 50
                _sim.begin(50)  # live bus reboot: bus=ok, homed=0
            else:
                _clock.advance_ms(max(s * 1000.0, 10.0))
                _link.poll()

        with pytest.raises(GloveError, match="home|reset"):
            Recorder(glove_l, clock=clock_l, sleep=sleep_reboot_live).record(0.02)

    # 5. Positive control: genuine 32-bit unsigned rollover forward across 0xFFFFFFF0 -> 0x00000020 (48 ms)
    #    with separated single-tick transient misses (bus_err=1, reason=boot, homed=1) still succeeds cleanly.
    roll_start_ms = 0xFFFFFFDC  # 20 ms before 0xFFFFFFF0
    clock_r = ManualClock(roll_start_ms * 1_000_000)
    sim_r = SimGlove(None)
    link_r = SimLink(sim_r, clock_r)
    glove_r = GloveClient(link_r, clock_r)
    glove_r.set_home()
    step_r = [0]

    def sleep_rollover(s: float) -> None:
        step_r[0] += 1
        if step_r[0] == 2:
            # First stale miss lands right at 0xFFFFFFF0 (20 ms past start).
            sim_r.bus.fail_reads = 1
            clock_r.advance_ms(10)
            link_r.poll()
            assert (clock_r() // 1_000_000) & 0xFFFFFFFF == 0xFFFFFFF0
        elif step_r[0] == 3:
            # 3 good ticks across wraparound (0xFFFFFFFA, 0x00000004, 0x0000000E), then an isolated 1-tick miss
            # at 0x00000018 and host query at 0x00000020 (48 ms forward across 32-bit rollover).
            for _ in range(3):
                clock_r.advance_ms(10)
                link_r.poll()
            sim_r.bus.fail_reads = 1
            clock_r.advance_ms(10)
            link_r.poll()
            clock_r.advance_ms(8)
            assert (clock_r() // 1_000_000) & 0xFFFFFFFF == 0x00000020
            assert sim_r.controller.bus_errors == 1
        else:
            clock_r.advance_ms(max(s * 1000.0, 10.0))
            link_r.poll()

    rec_r = Recorder(glove_r, clock=clock_r, sleep=sleep_rollover)
    rec_r.record(0.02)
    assert len(rec_r.joint) >= 2 and glove_r.query()["homed"] == "1"


def test_r21_neon_r20_2_replay_policy_overflow_safe_interpolation_and_servo_deg_bounds(tmp_path):
    """NEON-R20-2: ReplayPolicy.__init__() rejects extreme servo_deg (>= 2e7 deg, including +-1e308), and
    ReplayPolicy.act() uses overflow-safe convex interpolation so subnormal/tiny dt (e.g. t_joint=[0.0, 1e-305]
    with normal [0.0, 10.0] angles) and wide values never overflow to inf and match np.interp on duplicates."""
    import os
    import subprocess
    import sys
    import warnings
    from pathlib import Path

    import numpy as np

    from app.policy import ReplayPolicy

    names = np.array(P.JOINT_NAMES)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        # 1. Tiny float dt = 1e-305 (t_s = [0.0, 1e-314]) with ordinary [0.0, 10.0] angles -> exact finite 5.0.
        p_tiny = tmp_path / "tiny_float_dt.npz"
        np.savez(
            p_tiny,
            t_joint=np.array([0.0, 1e-305], np.float64),
            servo_deg=np.array([[0.0] * N, [10.0] * N], np.float64),
            joint_names=names,
        )
        rp_tiny = ReplayPolicy(p_tiny)
        out_mid = rp_tiny.act({"t": 5e-315})
        assert out_mid.shape == (N,) and out_mid.dtype == np.float64 and np.all(np.isfinite(out_mid))
        assert np.allclose(out_mid, 5.0)
        assert np.allclose(rp_tiny.act({"t": -1.0}), 0.0)
        assert np.allclose(rp_tiny.act({"t": 0.0}), 0.0)
        assert np.allclose(rp_tiny.act({"t": 1e-314}), 10.0)
        assert np.allclose(rp_tiny.act({"t": 1.0}), 10.0)

        # Subnormal smallest positive step: t_joint = [0.0, 1e-310] -> t_s = [0.0, 1e-319].
        p_sub = tmp_path / "subnormal_dt.npz"
        np.savez(
            p_sub,
            t_joint=np.array([0.0, 1e-310], np.float64),
            servo_deg=np.array([[-15.0] * N, [25.0] * N], np.float64),
            joint_names=names,
        )
        rp_sub = ReplayPolicy(p_sub)
        out_sub = rp_sub.act({"t": 5e-320})
        assert np.all(np.isfinite(out_sub)) and np.allclose(out_sub, 5.0)

        # 2. Extreme servo_deg (+-1e308 and exact controller bound +-2e7) rejected pre-link in ReplayPolicy.__init__().
        for fname, vals in (
            ("huge_deg.npz", [[-1e308] * N, [1e308] * N]),
            ("pos_bound.npz", [[0.0] * N, [2.0e7] * N]),
            ("neg_bound.npz", [[-2.0e7] * N, [0.0] * N]),
        ):
            p_bad = tmp_path / fname
            np.savez(
                p_bad,
                t_joint=np.array([0, 10_000_000], np.int64),
                servo_deg=np.array(vals, np.float64),
                joint_names=names,
            )
            with pytest.raises(ValueError, match="episode"):
                ReplayPolicy(p_bad)

        # CLI `run` exits 2 pre-link on huge_deg.npz with no traceback.
        repo_root = str(Path(__file__).resolve().parents[1])
        env = dict(os.environ, PYTHONPATH=repo_root, PYTHONDONTWRITEBYTECODE="1")
        proc = subprocess.run(
            [sys.executable, "-m", "app.main", "run", str(tmp_path / "huge_deg.npz"), "--sim", "--seconds", "0.1"],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30,
        )
        assert proc.returncode == 2 and "cannot load policy" in proc.stderr and "Traceback" not in proc.stderr

        # Just below bound (+-19_999_999.99) is accepted and interpolates cleanly without overflow.
        p_near = tmp_path / "near_bound.npz"
        np.savez(
            p_near,
            t_joint=np.array([0, 10_000_000], np.int64),
            servo_deg=np.array([[-19_999_999.99] * N, [19_999_999.99] * N], np.float64),
            joint_names=names,
        )
        rp_near = ReplayPolicy(p_near)
        out_near = rp_near.act({"t": 0.005})
        assert np.all(np.isfinite(out_near)) and np.allclose(out_near, 0.0, atol=1e-6)

        # Defense-in-depth: convex interpolation in act() itself stays finite even if servo_deg were +-1e308.
        rp_near.servo_deg = np.array([[-1e308] * N, [1e308] * N], np.float64)
        out_ext = rp_near.act({"t": 0.005})
        assert np.all(np.isfinite(out_ext)) and np.allclose(out_ext, 0.0)

        # 3. Exact np.interp parity across duplicate timestamps (start, middle, end, all-equal, single-sample).
        dup_cases = [
            ([0, 0, 1_000_000_000], [10.0, 20.0, 30.0], [-0.5, 0.0, 0.25, 0.5, 1.0, 2.0]),
            ([0, 1_000_000_000, 1_000_000_000, 2_000_000_000], [10.0, 20.0, 30.0, 40.0], [-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0]),
            ([0, 1_000_000_000, 1_000_000_000], [10.0, 20.0, 30.0], [-0.5, 0.0, 0.5, 1.0, 2.0]),
            ([0, 0], [10.0, 20.0], [-0.5, 0.0, 0.5]),
            ([0], [15.0], [-0.5, 0.0, 0.5]),
        ]
        for idx_c, (ts_ns, ys, queries) in enumerate(dup_cases):
            p_dup = tmp_path / f"dup_{idx_c}.npz"
            servo_arr = np.array([[y + 0.1 * j for j in range(N)] for y in ys], np.float64)
            np.savez(p_dup, t_joint=np.array(ts_ns, np.int64), servo_deg=servo_arr, joint_names=names)
            rp_dup = ReplayPolicy(p_dup)
            xp = np.array(ts_ns, np.float64) / 1e9
            for q_t in queries:
                got = rp_dup.act({"t": q_t})
                want = np.array([np.interp(q_t, xp, servo_arr[:, j]) for j in range(N)])
                assert got.shape == (N,) and np.allclose(got, want, rtol=1e-15, atol=1e-15), (idx_c, q_t, got, want)
                got[0] = 9999.0  # returned array must be a fresh copy, never aliasing self.servo_deg
                assert np.allclose(rp_dup.act({"t": q_t}), want, rtol=1e-15, atol=1e-15)

    assert caught == [], [str(w.message) for w in caught]


def test_r22_carbon_r21_1_recorder_live_bus_reset_and_direct_require_home():
    """CARBON-R21-1: Recorder.sample_joints() and record() must detect live-bus controller resets (s.fresh==True)
    with realistic calibrated non-2048 homes without crashing in K.hand_angles() or polluting rec.joint, and direct
    sample_joints() calls must enforce require_home (and SerialLink default)."""
    from app.link import GloveClient, GloveError, ManualClock, SerialLink, SimLink
    from app.recorder import Recorder
    from app.sim import SimGlove
    from cad import parameters as P

    N = len(P.JOINTS)

    def _make_calibrated_sim(home_counts: list[int], start_ns: int = 10_000_000_000):
        host_clock = ManualClock(start_ns)
        ctrl_clock = ManualClock(start_ns)
        sim = SimGlove(None)
        link = SimLink(sim, ctrl_clock)
        sim._place = lambda: [
            setattr(s, "position", c + round(j.sign * d / (360.0 / 4096)))
            for s, j, d, c in zip(sim.bus.servo, P.JOINTS, sim.deg, home_counts)
        ]
        sim._place()
        sim.controller.tick(ctrl_clock() // 1_000_000)
        glove = GloveClient(link, host_clock)
        glove.set_home(home_counts)
        return host_clock, ctrl_clock, sim, link, glove

    # 1a. Legal calibrated home within [1479, 2617] whose 2048-referenced fallback fails linkage closure:
    # must raise GloveError("controller reset during recording (home lost)"), NOT cad.kinematics.Unreachable.
    trimmed_home = [2500, 1650, 2480, 2048, 1650, 2480, 2048, 1650, 2480, 2400, 1700, 2400, 1700]
    host_clk, ctrl_clk, sim, link, glove = _make_calibrated_sim(trimmed_home)
    step = [0]

    def sleep_a(sec: float) -> None:
        step[0] += 1
        dt_ms = max(sec * 1000.0, 10.0)
        host_clk.advance_ms(dt_ms)
        if step[0] == 2:
            ctrl_clk.now_ns = 50_000_000
            link._last_ms = 50
            sim.controller.begin(50)
        else:
            ctrl_clk.advance_ms(dt_ms)
            link.poll()

    rec_a = Recorder(glove, clock=host_clk, sleep=sleep_a, require_home=True)
    with pytest.raises(GloveError, match="controller reset during recording"):
        rec_a.record(0.05)
    assert step[0] == 2

    # 1a-fwd. Same unreachable-on-2048 calibrated home under a *forward* glove_ms jump across reboot:
    # exercises the K.Unreachable -> query() guard inside _append_joint() directly.
    host_f, ctrl_f, sim_f, link_f, glove_f = _make_calibrated_sim(trimmed_home, start_ns=10_000_000)
    step_f = [0]

    def sleep_a_fwd(sec: float) -> None:
        step_f[0] += 1
        dt_ms = max(sec * 1000.0, 10.0)
        host_f.advance_ms(dt_ms)
        if step_f[0] == 2:
            ctrl_f.now_ns = 40_000_000
            link_f._last_ms = 40
            sim_f.controller.begin(40)
        else:
            ctrl_f.advance_ms(dt_ms)
            link_f.poll()

    rec_af = Recorder(glove_f, clock=host_f, sleep=sleep_a_fwd, require_home=True)
    with pytest.raises(GloveError, match="controller reset during recording"):
        rec_af.record(0.05)
    assert step_f[0] == 2

    # 1b. Smaller realistic offset (+100 counts = +8.79 deg, kinematically reachable when unhomed):
    # backward glove_ms jump (controller millis resets to 50 ms while host clock advances monotonically)
    # must abort on the very first post-reset tick with ZERO unhomed rows appended.
    trimmed_small = [2148] + [2048] * (N - 1)
    host2, ctrl2, sim2, link2, glove2 = _make_calibrated_sim(trimmed_small)
    step2 = [0]

    def sleep_b(sec: float) -> None:
        step2[0] += 1
        dt_ms = max(sec * 1000.0, 10.0)
        host2.advance_ms(dt_ms)
        if step2[0] == 2:
            ctrl2.now_ns = 50_000_000
            link2._last_ms = 50
            sim2.controller.begin(50)
        else:
            ctrl2.advance_ms(dt_ms)
            link2.poll()

    rec_b = Recorder(glove2, clock=host2, sleep=sleep_b, require_home=True)
    with pytest.raises(GloveError, match="controller reset during recording"):
        rec_b.record(0.10)
    assert step2[0] == 2, f"expected immediate abort on post-reset tick, ran {step2[0]} steps"
    assert len(rec_b.joint) == 0, f"expected atomic rollback on reset, got {len(rec_b.joint)} rows"

    # 1c. Forward-clock boot-window live-bus reset (glove_ms jumps forward, 2048 fallback stays reachable):
    # q_tail catches homed=0 and rolls back rec.joint to joint_start so zero unhomed rows remain.
    host3, ctrl3, sim3, link3, glove3 = _make_calibrated_sim(trimmed_small, start_ns=10_000_000)
    rec_c = Recorder(glove3, clock=host3, require_home=True)
    rec_c.sample_joints()  # pre-existing good sample before record()
    assert len(rec_c.joint) == 1
    step3 = [0]

    def sleep_c(sec: float) -> None:
        step3[0] += 1
        dt_ms = max(sec * 1000.0, 10.0)
        host3.advance_ms(dt_ms)
        if step3[0] == 1:
            ctrl3.now_ns = 30_000_000  # forward jump (10 ms -> 30 ms) across a reboot!
            link3._last_ms = 30
            sim3.controller.begin(30)
        else:
            ctrl3.advance_ms(dt_ms)
            link3.poll()

    rec_c.sleep = sleep_c
    with pytest.raises(GloveError, match="controller reset during recording"):
        rec_c.record(0.05)
    assert len(rec_c.joint) == 1 and abs(rec_c.joint[0][2][0]) < 1e-6

    # 1d. Forward 32-bit rollover (0xFFFFFFF0 -> 0x00000020) without reset must NOT false-trigger.
    host4, ctrl4, sim4, link4, glove4 = _make_calibrated_sim(trimmed_small, start_ns=0xFFFFFFF0 * 1_000_000)
    rec_d = Recorder(glove4, clock=host4, require_home=True)
    rec_d.sample_joints()
    host4.advance_ms(48)
    ctrl4.advance_ms(48)
    link4.poll()
    rec_d.sample_joints()
    assert len(rec_d.joint) == 2 and all(abs(row[2][0]) < 1e-6 for row in rec_d.joint)

    # 1e. Direct sample_joints() with require_home=True catches backward-clock live-bus reset, forward-clock
    # live-bus reset, and keeps rejecting on retries (never appending unhomed rows until re-homed) (NEON-R22-1, OPUS-R22-1).
    host5, ctrl5, sim5, link5, glove5 = _make_calibrated_sim(trimmed_small)
    rec_e = Recorder(glove5, clock=host5, require_home=True)
    rec_e.sample_joints()  # homed -> succeeds
    assert len(rec_e.joint) == 1
    host5.advance_ms(10)
    ctrl5.now_ns = 50_000_000
    link5._last_ms = 50
    sim5.controller.begin(50)  # live-bus backward reset drops homed -> 0
    with pytest.raises(GloveError, match="controller reset during recording"):
        rec_e.sample_joints()
    assert len(rec_e.joint) == 1
    # Retry after caught backward-clock reset must STILL raise and never append unhomed data (Opus E7 / NEON-R22-1).
    host5.advance_ms(10)
    ctrl5.advance_ms(10)
    link5.poll()
    with pytest.raises(GloveError, match="home"):
        rec_e.sample_joints()
    assert len(rec_e.joint) == 1
    # Re-homing restores normal direct sampling.
    glove5.set_home(trimmed_small)
    host5.advance_ms(10)
    ctrl5.advance_ms(10)
    link5.poll()
    rec_e.sample_joints()
    assert len(rec_e.joint) == 2 and abs(rec_e.joint[-1][2][0]) < 1e-6

    # Direct forward-clock reset (uptime ahead of last sample) must also be caught immediately (Opus E1/E8).
    host5.advance_ms(60_000)
    ctrl5.now_ns = 60_005_000_000
    link5._last_ms = 60_005
    sim5.controller.begin(60_005)
    with pytest.raises(GloveError, match="controller reset during recording"):
        rec_e.sample_joints()
    assert len(rec_e.joint) == 2
    # Retry after stale-tick reset must also still raise.
    sim5.bus.fail_reads = 1
    host5.advance_ms(10)
    ctrl5.advance_ms(10)
    link5.poll()
    with pytest.raises(GloveError, match="controller reset during recording"):
        rec_e.sample_joints()
    sim5.bus.fail_reads = 0
    host5.advance_ms(10)
    ctrl5.advance_ms(10)
    link5.poll()
    with pytest.raises(GloveError, match="home"):
        rec_e.sample_joints()
    assert len(rec_e.joint) == 2

    # 1f. Forward-clock reset mid-loop caught via (a) transient stale tick and (b) K.Unreachable must roll back
    # all post-reset unhomed rows atomically to joint_start (NEON-R22-2).
    for mode in ("stale", "unreachable"):
        host_m, ctrl_m, sim_m, link_m, glove_m = _make_calibrated_sim(trimmed_small, start_ns=10_000_000)
        rec_m = Recorder(glove_m, clock=host_m, require_home=True)
        rec_m.sample_joints()
        assert len(rec_m.joint) == 1
        step_m = [0]

        def _sleep_m(sec: float, _m=mode, _h=host_m, _c=ctrl_m, _s=sim_m, _l=link_m, _st=step_m) -> None:
            _st[0] += 1
            dt_ms = max(sec * 1000.0, 10.0)
            _h.advance_ms(dt_ms)
            if _st[0] == 1:
                _c.now_ns = 30_000_000  # forward reset: next tick appends 1 unhomed row (+8.79 deg)
                _l._last_ms = 30
                _s.controller.begin(30)
            elif _st[0] == 2:
                _c.advance_ms(dt_ms)
                if _m == "stale":
                    _s.bus.fail_reads = 1
                else:
                    for sv, val in zip(_s.bus.servo, trimmed_home):
                        sv.position = val
                _l.poll()
            else:
                _c.advance_ms(dt_ms)
                _l.poll()

        rec_m.sleep = _sleep_m
        with pytest.raises(GloveError, match="controller reset during recording"):
            rec_m.record(0.06)
        assert len(rec_m.joint) == 1 and abs(rec_m.joint[0][2][0]) < 1e-6, (mode, rec_m.joint)

    # 1g. Homed record() on SimLink with default require_home=None pins _record_require_homed = was_homed (Opus R08).
    host_d, ctrl_d, sim_d, link_d, glove_d = _make_calibrated_sim(trimmed_home)
    step_d = [0]

    def sleep_default_homed(sec: float) -> None:
        step_d[0] += 1
        dt_ms = max(sec * 1000.0, 10.0)
        host_d.advance_ms(dt_ms)
        if step_d[0] == 2:
            ctrl_d.now_ns = 50_000_000
            link_d._last_ms = 50
            sim_d.controller.begin(50)
        else:
            ctrl_d.advance_ms(dt_ms)
            link_d.poll()

    rec_dh = Recorder(glove_d, clock=host_d, sleep=sleep_default_homed, require_home=None)
    with pytest.raises(GloveError, match="controller reset during recording"):
        rec_dh.record(0.05)
    assert len(rec_dh.joint) == 0

    # Fresh direct Recorder on an already-unhomed controller with require_home=True: both fresh and stale reject.
    rec_f = Recorder(glove5, clock=host5, require_home=True)
    with pytest.raises(GloveError, match="no home|home lost"):
        rec_f.sample_joints()
    sim5.bus.fail_reads = 1
    host5.advance_ms(10)
    ctrl5.advance_ms(10)
    link5.poll()
    with pytest.raises(GloveError, match="home"):
        rec_f.sample_joints()
    assert len(rec_f.joint) == 0

    # SerialLink default (require_home=None) also enforces home on direct sample_joints().
    class _FakeSerial(SerialLink):
        def __init__(self, inner):
            self._inner = inner

        def request(self, line: str, timeout_s: float | None = None) -> str:
            return self._inner.request(line)

    rec_ser = Recorder(GloveClient(_FakeSerial(link5), host5), clock=host5, require_home=None)
    with pytest.raises(GloveError, match="home"):
        rec_ser.sample_joints()


# --- Round 24 (NEON-R23-1, CARBON-R23-1, OPUS-R23-3, CARBON-R22-1 residual): Recorder atomicity & diagnostics ---
def test_r24_recorder_atomic_multistream_rollback_session_home_stale_diag_and_24d_wrap(monkeypatch):
    """NEON-R23-1 / CARBON-R23-1 / OPUS-R23-3 / CARBON-R22-1:
    1. Recorder.record() rolls back ALL three streams (joint, frames, poses) and never appends async cam_frames
       on ANY exception (home loss, en!=0, LinkError, sync/async camera errors, hung camera).
    2. Homed record() latches session-homed state (cleared in reset()) so subsequent direct sample_joints() and
       record() on default require_home=None reject post-reset unhomed rows.
    3. Stale first direct sample_joints() on a never-homed controller raises 'no home set' (matching the fresh path),
       not 'controller reset during recording (home lost)'.
    4. Tail-settle elapsed_ms is guarded by monotonic host_ns so a >=24.85 d uptime reboot wraparound cannot
       falsely satisfy recovery_span_ms."""
    import threading
    import time

    import numpy as np

    import app.recorder as rec_mod
    from app.link import LinkError, ManualClock, SimLink
    from app.recorder import Recorder, SimCamera, SimTracker
    from app.sim import SimGlove

    trimmed = [2148] + [2048] * (N - 1)

    def make_rig(start_ns: int = 10_000_000, real_clock: bool = False, homed: bool = True):
        h_clk = time.monotonic_ns if real_clock else ManualClock(start_ns)
        c_clk = ManualClock(start_ns)
        sim = SimGlove(None)
        link = SimLink(sim, c_clk)

        def _place():
            for s, j, d, c in zip(sim.bus.servo, P.JOINTS, sim.deg, trimmed):
                s.position = c + round(j.sign * d / (360.0 / 4096))

        sim._place = _place
        sim._place()
        sim.controller.tick(c_clk() // 1_000_000)
        glove = GloveClient(link, h_clk)
        if homed:
            glove.set_home(trimmed)
        return h_clk, c_clk, sim, link, glove

    # 1A. Sync SimCamera + SimTracker rollback on backward AND forward reset (empty & pre-existing + re-homed retry).
    for jump_kind in ("backward", "forward"):
        start_ns = 1_000_000_000 if jump_kind == "backward" else 10_000_000
        h1, c1, s1, l1, g1 = make_rig(start_ns=start_ns)
        rec1 = Recorder(g1, camera=SimCamera(lambda: (0.0,) * N), tracker=SimTracker(h1), clock=h1, require_home=True)
        # Seed pre-existing good sample on all 3 streams; rollback must preserve exactly these 1/1/1 rows.
        rec1.sample_joints()
        rec1.frames.append((h1(), rec1.camera.read()))
        rec1.poses.append((h1(), rec1.tracker.read()))
        assert (len(rec1.joint), len(rec1.frames), len(rec1.poses)) == (1, 1, 1)

        st1 = [0]

        def sleep1(sec: float, _st=st1, _h=h1, _c=c1, _l=l1, _s=s1, _jk=jump_kind) -> None:
            _st[0] += 1
            dt = max(sec * 1000.0, 10.0)
            _h.advance_ms(dt)
            if _st[0] == 1:
                reset_ms = 50 if _jk == "backward" else 30
                _c.now_ns = reset_ms * 1_000_000
                _l._last_ms = reset_ms
                _s.controller.begin(reset_ms)
            else:
                _c.advance_ms(dt)
                _l.poll()

        rec1.sleep = sleep1
        with pytest.raises(GloveError, match="controller reset during recording"):
            rec1.record(0.06)
        assert (len(rec1.joint), len(rec1.frames), len(rec1.poses)) == (1, 1, 1), (
            jump_kind,
            len(rec1.joint),
            len(rec1.frames),
            len(rec1.poses),
        )

        # Re-home and retry on the SAME Recorder: no stale pre-reset frames/poses leak in.
        h1.advance_ms(1000)
        c1.advance_ms(1000)
        l1.poll()
        g1.set_home(trimmed)
        retry_t0 = h1()
        rec1.sleep = lambda sec, _h=h1, _c=c1, _l=l1: (
            _h.advance_ms(max(sec * 1000.0, 10.0)),
            _c.advance_ms(max(sec * 1000.0, 10.0)),
            _l.poll(),
        )
        rec1.record(0.05)
        assert len(rec1.joint) > 1 and len(rec1.frames) > 1 and len(rec1.poses) > 1
        assert all(f[0] >= retry_t0 for f in rec1.frames[1:])
        assert all(p[0] >= retry_t0 for p in rec1.poses[1:])
        assert all(abs(r[2][0]) < 1e-6 for r in rec1.joint)

    # 1B. Async blocking camera (RealSenseCamera pattern) + SimTracker: cam_frames must NOT be extended on abort.
    cam_got_frame = threading.Event()
    cam_calls2 = [0]

    class BlockingCam:
        blocking = True

        def read(self):
            time.sleep(0.004)
            cam_calls2[0] += 1
            if cam_calls2[0] >= 2:
                cam_got_frame.set()
            return np.zeros((4, 4, 3), np.uint8)

    h2, c2, s2, l2, g2 = make_rig(real_clock=True)
    rec2 = Recorder(g2, camera=BlockingCam(), tracker=SimTracker(h2), require_home=True)
    rec2.sample_joints()
    rec2.frames.append((h2(), np.ones((4, 4, 3), np.uint8)))
    rec2.poses.append((h2(), rec2.tracker.read()))
    st2 = [0]

    def sleep2(sec: float) -> None:
        st2[0] += 1
        time.sleep(min(sec, 0.01))
        if st2[0] == 1:
            assert cam_got_frame.wait(timeout=2.0), "async camera never produced frame before reset"
            c2.now_ns = 30_000_000
            l2._last_ms = 30
            s2.controller.begin(30)
        else:
            c2.advance_ms(10)
            l2.poll()

    rec2.sleep = sleep2
    with pytest.raises(GloveError, match="controller reset during recording"):
        rec2.record(1.0)
    assert cam_got_frame.is_set()
    assert (len(rec2.joint), len(rec2.frames), len(rec2.poses)) == (1, 1, 1)
    assert int(rec2.frames[0][1][0, 0, 0]) == 1

    # 1C. Compound post-reset aborts (en!=0 at q_tail, LinkError, sync cam error, async cam error, hung cam)
    #     must ALL roll back joint, frames, and poses atomically with zero unhomed rows surviving.
    for mode in ("enable_qtail", "link_err", "sync_cam_err"):
        h3, c3, s3, l3, g3 = make_rig()
        st3 = [0]

        class FaultSyncCam:
            blocking = False

            def read(self, _m=mode, _st=st3):
                if _m == "sync_cam_err" and _st[0] >= 2:
                    raise RuntimeError("camera timeout")
                return np.zeros((4, 4, 3), np.uint8)

        rec3 = Recorder(g3, camera=FaultSyncCam(), tracker=SimTracker(h3), clock=h3, require_home=True)
        rec3.sample_joints()
        rec3.frames.append((h3(), np.zeros((4, 4, 3), np.uint8)))
        rec3.poses.append((h3(), rec3.tracker.read()))

        def sleep3(sec: float, _m=mode, _st=st3, _h=h3, _c=c3, _l=l3, _s=s3) -> None:
            _st[0] += 1
            dt = max(sec * 1000.0, 10.0)
            _h.advance_ms(dt)
            if _st[0] == 1:
                _c.now_ns = 30_000_000
                _l._last_ms = 30
                _s.controller.begin(30)
            elif _st[0] == 2 and _m == "link_err":
                _l.connected = False
            else:
                _c.advance_ms(dt)
                _l.poll()
                if _m == "enable_qtail" and _h() >= 60_000_000:
                    _s.controller.handle("E", _c() // 1_000_000)

        rec3.sleep = sleep3
        expected_exc = {"enable_qtail": GloveError, "link_err": LinkError, "sync_cam_err": RuntimeError}[mode]
        with pytest.raises(expected_exc):
            rec3.record(0.05)
        assert (len(rec3.joint), len(rec3.frames), len(rec3.poses)) == (1, 1, 1), mode
        assert abs(rec3.joint[0][2][0]) < 1e-6, mode

    # Async blocking camera raising an error after producing a frame (and on hung thread) rolls back all 3 streams.
    async_fail_raised = threading.Event()

    class AsyncFailCam:
        blocking = True

        def __init__(self) -> None:
            self.n = 0

        def read(self):
            self.n += 1
            if self.n == 1:
                return np.zeros((4, 4, 3), np.uint8)
            async_fail_raised.set()
            raise RuntimeError("async camera fault")

    h3a, c3a, s3a, l3a, g3a = make_rig(real_clock=True)
    rec3a = Recorder(g3a, camera=AsyncFailCam(), tracker=SimTracker(h3a), require_home=True)
    waited3a = [False]

    def _sleep3a(sec: float) -> None:
        if not waited3a[0]:
            waited3a[0] = True
            assert async_fail_raised.wait(timeout=2.0), "async camera never reached fault on 2nd read"
        time.sleep(min(sec, 0.01))
        c3a.advance_ms(10)
        l3a.poll()

    rec3a.sleep = _sleep3a
    with pytest.raises(RuntimeError, match="async camera fault"):
        rec3a.record(1.0)
    assert (len(rec3a.joint), len(rec3a.frames), len(rec3a.poses)) == (0, 0, 0)

    # Hung async camera thread rolls back all 3 streams cleanly too.
    release_hung = threading.Event()
    hung_entered = threading.Event()

    class HungAsyncCam:
        blocking = True

        def read(self):
            hung_entered.set()
            release_hung.wait(timeout=2.0)
            return np.zeros((4, 4, 3), np.uint8)

    monkeypatch.setattr(rec_mod, "CAMERA_JOIN_TIMEOUT_S", 0.03)
    h3h, c3h, s3h, l3h, g3h = make_rig(real_clock=True)
    rec3h = Recorder(g3h, camera=HungAsyncCam(), tracker=SimTracker(h3h), require_home=True)
    waited3h = [False]

    def _sleep3h(sec: float) -> None:
        if not waited3h[0]:
            waited3h[0] = True
            assert hung_entered.wait(timeout=2.0), "hung async camera never entered read()"
        time.sleep(min(sec, 0.01))
        c3h.advance_ms(10)
        l3h.poll()

    rec3h.sleep = _sleep3h
    try:
        with pytest.raises(RuntimeError, match="did not stop cleanly"):
            rec3h.record(0.35)
        assert hung_entered.is_set()
        assert (len(rec3h.joint), len(rec3h.frames), len(rec3h.poses)) == (0, 0, 0)
    finally:
        release_hung.set()
        if rec3h._cam_thread is not None:
            rec3h._cam_thread.join(timeout=1.0)

    # 1D. Homed record() on default require_home=None latches _saw_homed so subsequent sample_joints() and record()
    #     reject post-reset unhomed rows until re-homed or reset() is called (CARBON-R23-1).
    h4, c4, s4, l4, g4 = make_rig(start_ns=1_000_000_000)
    rec4 = Recorder(
        g4,
        clock=h4,
        sleep=lambda _s: (h4.advance_ms(10), c4.advance_ms(10), l4.poll()),
        require_home=None,
    )
    rec4.record(0.02)
    n_homed = len(rec4.joint)
    assert n_homed >= 2 and all(abs(r[2][0]) < 1e-6 for r in rec4.joint)
    # Controller resets (drops home); direct sample_joints() and subsequent record() MUST refuse.
    h4.advance_ms(10)
    c4.now_ns = 50_000_000
    l4._last_ms = 50
    s4.controller.begin(50)
    with pytest.raises(GloveError, match="controller reset during recording"):
        rec4.sample_joints()
    assert len(rec4.joint) == n_homed
    with pytest.raises(GloveError, match="no home set"):
        rec4.record(0.02)
    assert len(rec4.joint) == n_homed
    # Re-homing restores both sample_joints() and record().
    g4.set_home(trimmed)
    h4.advance_ms(10)
    c4.advance_ms(10)
    l4.poll()
    rec4.sample_joints()
    assert len(rec4.joint) == n_homed + 1 and abs(rec4.joint[-1][2][0]) < 1e-6
    # reset() clears _saw_homed so an explicit fresh unhomed session works on SimLink.
    rec4.reset()
    c4.now_ns = 80_000_000
    l4._last_ms = 80
    s4.controller.begin(80)
    rec4.sample_joints()
    assert len(rec4.joint) == 1

    # 2. OPUS-R23-3: Stale first direct sample_joints() on a never-homed controller must raise 'no home set'
    #    (identical to fresh first sample), NOT 'controller reset during recording (home lost)'.
    h5, c5, s5, l5, g5 = make_rig(start_ns=100_000_000, homed=False)
    s5.bus.fail_reads = 1
    h5.advance_ms(10)
    c5.advance_ms(10)
    l5.poll()
    rec5 = Recorder(g5, clock=h5, require_home=True)
    with pytest.raises(GloveError) as stale_exc:
        rec5.sample_joints()
    assert "no home set" in str(stale_exc.value)
    assert "home lost" not in str(stale_exc.value)
    assert len(rec5.joint) == 0

    # Positive contrast: once a stale first sample DID observe homed=1, a subsequent reset DOES raise 'home lost'.
    g5.set_home(trimmed)
    s5.bus.fail_reads = 1
    h5.advance_ms(10)
    c5.advance_ms(10)
    l5.poll()
    rec5.sample_joints()  # observes homed=1 on stale tick (tolerated)
    h5.advance_ms(10)
    c5.now_ns = 200_000_000
    l5._last_ms = 200
    s5.controller.begin(200)  # resets -> homed=0
    s5.bus.fail_reads = 1
    h5.advance_ms(10)
    c5.advance_ms(10)
    l5.poll()
    with pytest.raises(GloveError, match="controller reset during recording"):
        rec5.sample_joints()

    # 3. CARBON-R22-1 residual: >=24.85 d (>=0x80000000 ms) uptime reboot during tail settle cannot satisfy
    #    recovery_span_ms via 32-bit unsigned wraparound (elapsed_ms < 0x80000000 while host_elapsed_ms == 10 ms).
    for start_ms in (0x80000050, 0x90000000):
        h6 = ManualClock(start_ms * 1_000_000)
        c6 = ManualClock(start_ms * 1_000_000)
        s6 = SimGlove(None)
        l6 = SimLink(s6, c6)
        g6 = GloveClient(l6, h6)
        st6 = [0]

        def sleep6(sec: float, _st=st6, _h=h6, _c=c6, _l=l6, _s=s6) -> None:
            _st[0] += 1
            dt = max(sec * 1000.0, 10.0)
            _h.advance_ms(dt)
            if _st[0] == 2:
                # End of loop: 1 transient stale tick at >=24.85 d uptime -> enters tail settle.
                _s.bus.fail_reads = 1
                _c.advance_ms(dt)
                _l.poll()
            elif _st[0] == 3:
                # Reboot to 50 ms on a briefly live bus, then immediate bus outage (reason='boot', bus_err=1):
                # unsigned delta (50 - 0x80000050) & 0xFFFFFFFF = 0x7FFFFFE2 (< 0x80000000!), host delta = 10 ms!
                _c.now_ns = 50_000_000
                _l._last_ms = 50
                _s.controller.begin(50)
                _s.bus.power = False
                _c.advance_ms(10)
                _l.poll()
            else:
                _c.advance_ms(dt)
                _l.poll()

        rec6 = Recorder(g6, clock=h6, sleep=sleep6, require_home=False)
        with pytest.raises(GloveError, match="servo bus went down"):
            rec6.record(0.02)
        assert len(rec6.joint) == 0, start_ms


# --- Round 25 (CARBON-R24-1/2/3, OPUS-R24-1/2, NEON-R24-1/2): Bridge TOCTOU, Recorder state & mutants ---
def test_r25_carbon1_bridge_start_and_runner_catch_mid_handshake_resets():
    """CARBON-R24-1: Bridge.start() must re-verify homed, mode=worn, cap_ma, and en==0 after hand1.limits(),
    after hand1.command(), and after glove.enable() (before hand1.enable()), and Runner.run() must re-verify
    after glove.enable(), so any mid-handshake controller reset onto unhomed/bench/enabled state fails cleanly
    without leaving either device energized."""
    from app.link import HOME_COUNTS, GloveClient, ManualClock, SerialLink
    from app.policy import Runner
    from app.sim import SimGlove
    from app.teleop import Bridge, Hand1, SimHand1

    trimmed = [HOME_COUNTS + 114] + [HOME_COUNTS] * (N - 1)

    def make_serial_rig(homed: bool = True):
        clock = ManualClock(5_000_000_000)
        sg = SimGlove(None)

        def _place():
            for s, c in zip(sg.bus.servo, trimmed):
                s.position = c

        sg._place = _place
        sg.begin(clock() // 1_000_000)
        sent_glove: list[str] = []

        class FakeSer(SerialLink):
            def __init__(self) -> None:
                self._before_e_reset = False

            def request(self, line: str, timeout_s=None) -> str:
                sent_glove.append(line.split()[0])
                if line == "E" and self._before_e_reset:
                    self._before_e_reset = False
                    sg.controller.begin(clock() // 1_000_000)
                return sg.handle(line, clock() // 1_000_000)

        fser = FakeSer()
        glove = GloveClient(fser, clock)
        if homed:
            glove.set_home(trimmed)
        return clock, sg, fser, glove, sent_glove

    # 1. Reset during hand1.limits() (Carbon's exact repro with +114-count horn trim): refused before P or E!
    clock1, sg1, _, glove1, sent1 = make_serial_rig()
    h1_1 = SimHand1(lambda: clock1() // 1_000_000)
    h1_1_cmds: list[str] = []
    orig1 = h1_1.request

    def _req1(line: str) -> str:
        h1_1_cmds.append(line.split()[0])
        if line == "L":
            sg1.controller.begin(clock1() // 1_000_000)
        return orig1(line)

    h1_1.request = _req1
    with pytest.raises(GloveError, match="no home set"):
        Bridge(glove1, Hand1(h1_1)).start()
    assert not sg1.controller.enabled and sum(s.torque for s in sg1.bus.servo) == 0
    assert not h1_1.enabled and h1_1_cmds == ["Q", "L"] and "E" not in sent1

    # 2. Reset onto execution mode (cap_ma=318) during hand1.limits(): refused before reading pose, P, or E!
    clock2, sg2, _, glove2, sent2 = make_serial_rig()
    h1_2 = SimHand1(lambda: clock2() // 1_000_000)
    h1_2_cmds: list[str] = []
    orig2 = h1_2.request

    def _flip_exec(line: str) -> str:
        h1_2_cmds.append(line.split()[0])
        if line == "L":
            sg2.controller.execution = True
            sg2.controller.cap_ma = P.EXEC_CURRENT_CAP_MA
        return orig2(line)

    h1_2.request = _flip_exec
    bridge2 = Bridge(glove2, Hand1(h1_2))
    with pytest.raises(GloveError, match="execution"):
        bridge2.start()
    assert not sg2.controller.enabled and sum(s.torque for s in sg2.bus.servo) == 0
    assert not h1_2.enabled and h1_2_cmds == ["Q", "L"] and "E" not in sent2
    assert bridge2.cap_ma == float(P.WORN_CURRENT_CAP_MA)

    # 3. Glove becomes enabled (en=1) during hand1.limits(): refused and stopped via X before P or E!
    clock3, sg3, _, glove3, _ = make_serial_rig()
    h1_3 = SimHand1(lambda: clock3() // 1_000_000)
    h1_3_cmds: list[str] = []
    orig3 = h1_3.request

    def _req3(line: str) -> str:
        h1_3_cmds.append(line.split()[0])
        if line == "L":
            sg3.handle("E", clock3() // 1_000_000)
        return orig3(line)

    h1_3.request = _req3
    with pytest.raises(GloveError, match="enabled"):
        Bridge(glove3, Hand1(h1_3)).start()
    assert not sg3.controller.enabled and sum(s.torque for s in sg3.bus.servo) == 0
    assert not h1_3.enabled and h1_3_cmds == ["Q", "L"]

    # 3b. OPUS-R27-2 (T10): hand1.limits() BOTH resets the glove (homed=0) AND injects outside E ->
    #     post-hand1.limits() en!=0 check MUST disarm via X immediately (before _validate_status raises no home set)!
    clock3b, sg3b, _, glove3b, sent3b = make_serial_rig()
    h1_3b = SimHand1(lambda: clock3b() // 1_000_000)
    h1_3b_cmds: list[str] = []
    orig3b = h1_3b.request

    def _req3b(line: str) -> str:
        h1_3b_cmds.append(line.split()[0])
        if line == "L":
            sg3b.controller.begin(clock3b() // 1_000_000)
            sg3b.handle("E", clock3b() // 1_000_000)
        return orig3b(line)

    h1_3b.request = _req3b
    with pytest.raises(GloveError, match="enabled"):
        Bridge(glove3b, Hand1(h1_3b), require_home=True).start()
    assert "X" in sent3b and not sg3b.controller.enabled and sg3b.controller.reason == "stop"
    assert sum(s.torque for s in sg3b.bus.servo) == 0 and not h1_3b.enabled and h1_3b_cmds == ["Q", "L"]

    # 4. Reset during hand1.command() (P command): caught by pre_en BEFORE glove.enable() or hand1.enable()!
    clock4, sg4, _, glove4, sent4 = make_serial_rig()
    h1_4 = SimHand1(lambda: clock4() // 1_000_000)
    orig4 = h1_4.request
    h1_4.request = lambda line: (sg4.controller.begin(clock4() // 1_000_000) if line.startswith("P ") else None, orig4(line))[1]
    with pytest.raises(GloveError, match="no home set"):
        Bridge(glove4, Hand1(h1_4)).start()
    assert not sg4.controller.enabled and sum(s.torque for s in sg4.bus.servo) == 0
    assert not h1_4.enabled and "E" not in sent4

    # 5. Reset immediately before glove.enable() executes (E enables unhomed controller): caught by post-E q_en,
    #    rolls back glove via X and NEVER enables hand1!
    clock5, sg5, fser5, glove5, _ = make_serial_rig()
    fser5._before_e_reset = True
    h1_5 = SimHand1(lambda: clock5() // 1_000_000)
    h1_5_cmds: list[str] = []
    orig5 = h1_5.request

    def _spy5(line: str) -> str:
        h1_5_cmds.append(line.split()[0])
        return orig5(line)

    h1_5.request = _spy5
    with pytest.raises(GloveError, match="no home set"):
        Bridge(glove5, Hand1(h1_5)).start()
    assert not sg5.controller.enabled and sum(s.torque for s in sg5.bus.servo) == 0
    assert not h1_5.enabled and "E" not in h1_5_cmds

    # 6. Runner.run() also catches a reset right before glove.enable(), releases via X, and runs 0 policy steps!
    clock6, sg6, fser6, glove6, _ = make_serial_rig()
    fser6._before_e_reset = True
    policy_calls = [0]
    pol = type("Pol", (), {"act": lambda _s, _o: (policy_calls.__setitem__(0, policy_calls[0] + 1), [0.0] * N)[1]})()
    runner = Runner(glove6, pol, clock=clock6, sleep=lambda s: clock6.advance_ms(max(s, 0.001) * 1000))
    with pytest.raises(GloveError, match="no home set"):
        runner.run(0.05)
    assert not sg6.controller.enabled and sum(s.torque for s in sg6.bus.servo) == 0
    assert policy_calls[0] == 0


def test_r25_carbon2_and_opus_r24_recorder_state_mutants_and_guards(monkeypatch):
    """CARBON-R24-2 + OPUS-R24-1(g,h) + OPUS-R24-2 (recorder.py:472, :478, :481, :496, :509):
    1. Direct sample_joints() on default require_home=None latches _saw_homed after set_home().
    2. Direct sample_joints() refuses execution-mode controllers on both SerialLink and SimLink (fresh & stale).
    3. Failed record() rolls back _saw_homed atomically alongside joint/frames/poses (and preserves prior True).
    4. Post-loop async camera fault during cam_thread.join() rolls back all 3 streams and _saw_homed (kills rec_extend_noerr).
    5. >=24.85 d uptime reboot during tail settle with 45 ms (>= recovery_span_ms) host poll delay raises GloveError
       (kills rec_skew_off & rec_hostns_off at recorder.py:471-472).
    6. Tail settle requires controller elapsed_ms >= recovery_span_ms (kills rec_glovespan_off at :481) and
       len(self.joint) > joint_start (kills rec_len_joint_gt at :478).
    7. record() finally resets _record_require_homed and _in_record (kills rec_rrh_finally_keep at :496)."""
    import threading
    import time

    import numpy as np

    import app.recorder as rec_mod
    from app.link import HOME_COUNTS, GloveClient, ManualClock, SerialLink, SimLink
    from app.recorder import Recorder, SimTracker
    from app.sim import SimGlove

    trimmed = [HOME_COUNTS + 100] + [HOME_COUNTS] * (N - 1)

    def make_rig(start_ns: int = 1_000_000_000, real_clock: bool = False, homed: bool = True, execution_mode: bool = False):
        h_clk = time.monotonic_ns if real_clock else ManualClock(start_ns)
        c_clk = ManualClock(start_ns)
        sim = SimGlove(None, execution_mode=execution_mode)
        link = SimLink(sim, c_clk)

        def _place():
            for s, j, d, c in zip(sim.bus.servo, P.JOINTS, sim.deg, trimmed):
                s.position = c + round(j.sign * d / (360.0 / 4096))

        sim._place = _place
        sim._place()
        sim.controller.tick(c_clk() // 1_000_000)
        glove = GloveClient(link, h_clk)
        if homed:
            glove.set_home(trimmed)
        return h_clk, c_clk, sim, link, glove

    # 1. CARBON-R24-2 probe #1: Direct sample_joints() on default require_home=None latches _saw_homed.
    h1, c1, s1, l1, g1 = make_rig()
    rec1 = Recorder(g1, clock=h1, sleep=lambda _s: (h1.advance_ms(10), c1.advance_ms(10), l1.poll()))
    rec1.sample_joints()
    assert len(rec1.joint) == 1 and abs(rec1.joint[0][2][0]) < 1e-6
    h1.advance_ms(10)
    c1.now_ns = 50_000_000
    l1._last_ms = 50
    s1.controller.begin(50)  # reset drops home
    with pytest.raises(GloveError, match="controller reset during recording"):
        rec1.sample_joints()
    assert len(rec1.joint) == 1
    with pytest.raises(GloveError, match="no home set"):
        rec1.record(0.02)
    assert len(rec1.joint) == 1

    # 2. CARBON-R24-2 probe #2: Direct sample_joints() refuses execution mode (cap_ma=318) on SerialLink & SimLink (fresh & stale).
    for use_serial in (False, True):
        for stale in (False, True):
            h2, c2, s2, l2, g2 = make_rig(homed=True, execution_mode=True)
            if use_serial:
                class _FakeExecSer(SerialLink):
                    def __init__(self, inner) -> None:
                        self._inner = inner

                    def request(self, line: str, timeout_s=None) -> str:
                        return self._inner.request(line)

                g2 = GloveClient(_FakeExecSer(l2), h2)
            if stale:
                s2.bus.fail_reads = 1
                h2.advance_ms(10)
                c2.advance_ms(10)
                l2.poll()
            rec2 = Recorder(g2, clock=h2)
            with pytest.raises(GloveError, match="execution"):
                rec2.sample_joints()
            assert len(rec2.joint) == 0, (use_serial, stale)

    # 3. CARBON-R24-2 probe #3: Failed record() restores _saw_homed to pre-call value (both False -> False and True -> True).
    h3, c3, s3, l3, g3 = make_rig(homed=True)
    BadCam = type("BadCam", (), {"blocking": False, "read": lambda _self: (_ for _ in ()).throw(RuntimeError("cam"))})
    rec3 = Recorder(g3, camera=BadCam(), clock=h3, sleep=lambda _s: (h3.advance_ms(10), c3.advance_ms(10), l3.poll()), require_home=False)
    with pytest.raises(RuntimeError, match="cam"):
        rec3.record(0.02)
    assert len(rec3.joint) == 0 and rec3._saw_homed is False
    # After reset, retry with camera=None succeeds cleanly because _saw_homed was rolled back!
    c3.now_ns = 50_000_000
    l3._last_ms = 50
    s3.controller.begin(50)
    rec3.camera = None
    rec3.record(0.02)
    assert len(rec3.joint) >= 2

    # Contrast: when _saw_homed was ALREADY True from a succeeded call, a subsequent failed record() preserves _saw_homed=True.
    rec3.reset()
    g3.set_home(trimmed)
    rec3.record(0.02)
    n_ok = len(rec3.joint)
    assert n_ok >= 2 and rec3._saw_homed is True
    rec3.camera = BadCam()
    with pytest.raises(RuntimeError, match="cam"):
        rec3.record(0.02)
    assert len(rec3.joint) == n_ok and rec3._saw_homed is True

    # 4. OPUS-R24-1(g) (recorder.py:509, kills rec_extend_noerr):
    #    Post-loop async camera fault raised during cam_thread.join() (AFTER loop & q_tail succeeded!)
    #    must roll back joint, frames, poses, and _saw_homed atomically with 0 leaked items.
    monkeypatch.setattr(rec_mod, "CAMERA_HZ", 200)
    in_second_read = threading.Event()
    release_second_read = threading.Event()

    class LateFailAsyncCam:
        blocking = True

        def __init__(self) -> None:
            self.calls = 0

        def read(self):
            self.calls += 1
            if self.calls == 1:
                return np.zeros((4, 4, 3), np.uint8)
            in_second_read.set()
            release_second_read.wait(timeout=2.0)
            raise RuntimeError("late async camera fault")

    h4, c4, s4, l4, g4 = make_rig(real_clock=True, homed=True)
    orig_query4 = g4.query
    q_count4 = [0]

    def _query4():
        q_count4[0] += 1
        res = orig_query4()
        # 1st/2nd Q = glove.check() (pre/post-L), 3rd Q = post-loop q_tail (while loop has exited!)
        if q_count4[0] == 3:
            release_second_read.set()
        return res

    g4.query = _query4
    rec4 = Recorder(g4, camera=LateFailAsyncCam(), tracker=SimTracker(h4), require_home=False)
    slept4 = [0]

    def _sleep4(sec: float) -> None:
        slept4[0] += 1
        if slept4[0] == 1:
            assert in_second_read.wait(timeout=2.0), "async camera never entered 2nd read"
        time.sleep(min(sec, 0.01))
        c4.advance_ms(10)
        l4.poll()

    rec4.sleep = _sleep4
    with pytest.raises(RuntimeError, match="late async camera fault"):
        rec4.record(0.40)
    assert (len(rec4.joint), len(rec4.frames), len(rec4.poses)) == (0, 0, 0)
    assert rec4._saw_homed is False
    monkeypatch.undo()

    # 5. OPUS-R24-1(h) (recorder.py:472, kills rec_skew_off & rec_hostns_off):
    #    >=24.85 d uptime reboot during tail settle with 45 ms (>= recovery_span_ms = 40 ms) late host poll!
    for start_ms in (0x80000050, 0x90000000):
        h5 = ManualClock(start_ms * 1_000_000)
        c5 = ManualClock(start_ms * 1_000_000)
        s5 = SimGlove(None)
        l5 = SimLink(s5, c5)
        g5 = GloveClient(l5, h5)
        st5 = [0]

        def _sleep5(sec: float, _st=st5, _h=h5, _c=c5, _l=l5, _s=s5) -> None:
            _st[0] += 1
            if _st[0] == 2:
                _h.advance_ms(10)
                _s.bus.fail_reads = 1
                _c.advance_ms(10)
                _l.poll()
            elif _st[0] == 3:
                # Host poll arrives 45 ms late (>= recovery_span_ms = 40 ms!) across >=24.85 d reboot!
                _h.advance_ms(45)
                _c.now_ns = 50_000_000
                _l._last_ms = 50
                _s.controller.begin(50)
                _s.bus.power = False
                _c.advance_ms(10)
                _l.poll()
            else:
                dt = max(sec * 1000.0, 10.0)
                _h.advance_ms(dt)
                _c.advance_ms(dt)
                _l.poll()

        rec5 = Recorder(g5, clock=h5, sleep=_sleep5, require_home=False)
        with pytest.raises(GloveError, match="servo bus went down"):
            rec5.record(0.02)
        assert len(rec5.joint) == 0, start_ms

    # 6A. OPUS-R24-2 RP3-A (recorder.py:481, kills rec_glovespan_off):
    #     Host poll 45 ms late (>= 40 ms) while controller only ticked 10 ms (bus_err=2, elapsed_ms=10 < 40),
    #     followed by bus_err=3 -> MUST abort (never treat host delay alone as recovery_span_ms).
    h6 = ManualClock(1_000_000_000)
    c6 = ManualClock(1_000_000_000)
    s6 = SimGlove(None)
    l6 = SimLink(s6, c6)
    g6 = GloveClient(l6, h6)
    st6 = [0]

    def _sleep6(sec: float) -> None:
        st6[0] += 1
        if st6[0] == 2:
            h6.advance_ms(10)
            s6.bus.power = False
            c6.advance_ms(10)
            l6.poll()  # bus_err=1 -> enters tail settle
        elif st6[0] == 3:
            h6.advance_ms(45)  # host_elapsed_ms = 45 >= 40, while controller only ticks 10 ms (bus_err=2)
            c6.advance_ms(10)
            l6.poll()
        else:
            dt = max(sec * 1000.0, 10.0)
            h6.advance_ms(dt)
            c6.advance_ms(dt)
            l6.poll()

    rec6 = Recorder(g6, clock=h6, sleep=_sleep6, require_home=False)
    with pytest.raises(GloveError, match="servo bus went down"):
        rec6.record(0.02)
    assert len(rec6.joint) == 0

    # 6B. OPUS-R24-2 (recorder.py:478, kills rec_len_joint_gt):
    #     Short recording where EVERY sample is stale (len(self.joint) == joint_start == 0) with separated
    #     single-tick misses keeping bus_err=1 across elapsed_ms >= 40 and host_elapsed_ms >= 40 -> MUST refuse empty!
    h7 = ManualClock(1_000_000_000)
    c7 = ManualClock(1_000_000_000)
    s7 = SimGlove(None)
    l7 = SimLink(s7, c7)
    g7 = GloveClient(l7, h7)
    orig_req7 = l7.request
    saw_loop_h7 = [False]

    def _req7(line: str, timeout_s=None) -> str:
        if line == "H" and not saw_loop_h7[0]:
            # Inject 1 missed tick right before the very first H inside the loop so 0 loop rows are captured.
            saw_loop_h7[0] = True
            s7.bus.fail_reads = 1
            c7.advance_ms(10)
            l7.poll()
        return orig_req7(line, timeout_s=timeout_s)

    l7.request = _req7  # type: ignore[method-assign]

    def _sleep7(sec: float) -> None:
        # Advance 20 ms per poll: 1 good tick (resets bus_err -> 0) + 1 missed tick (bus_err -> 1, fresh=False)
        # so elapsed_ms & host_elapsed_ms both exceed 40 ms while bus_err stays 1 and 0 fresh rows ever arrive.
        h7.advance_ms(20)
        c7.advance_ms(10)
        l7.poll()
        s7.bus.fail_reads = 1
        c7.advance_ms(10)
        l7.poll()

    rec7 = Recorder(g7, clock=h7, sleep=_sleep7, require_home=False)
    with pytest.raises(GloveError, match="no fresh joint samples"):
        rec7.record(0.015)
    assert len(rec7.joint) == 0

    # 7. OPUS-R24-2 RP3-B (recorder.py:496, kills rec_rrh_finally_keep & leaked _in_record):
    #    Homed record() -> controller reboot -> reset() -> direct sample_joints() with require_home=True must
    #    report 'no home set' (NOT 'home lost' and NOT appending a row), and with require_home=None on SimLink
    #    must accept a fresh unhomed session cleanly.
    h8, c8, s8, l8, g8 = make_rig(homed=True)
    rec8 = Recorder(g8, clock=h8, sleep=lambda _s: (h8.advance_ms(10), c8.advance_ms(10), l8.poll()), require_home=True)
    rec8.record(0.02)
    assert len(rec8.joint) >= 2
    c8.now_ns = 50_000_000
    l8._last_ms = 50
    s8.controller.begin(50)  # homed -> 0
    rec8.reset()
    with pytest.raises(GloveError) as exc8:
        rec8.sample_joints()
    assert "no home set" in str(exc8.value) and "home lost" not in str(exc8.value)
    assert len(rec8.joint) == 0

    h9, c9, s9, l9, g9 = make_rig(homed=True)
    rec9 = Recorder(g9, clock=h9, sleep=lambda _s: (h9.advance_ms(10), c9.advance_ms(10), l9.poll()), require_home=None)
    rec9.record(0.02)
    assert len(rec9.joint) >= 2
    c9.now_ns = 50_000_000
    l9._last_ms = 50
    s9.controller.begin(50)
    rec9.reset()
    rec9.sample_joints()
    assert len(rec9.joint) == 1


# --- Round 26 (CARBON-R25-1..4, NEON-R25-1..4, OPUS-R25-1..3): en=1 disarm, mid-handshake latches, hold, recorder & mutants ---
def test_r26_carbon1_enabled_glove_at_entry_disarmed_across_all_workflows(monkeypatch, tmp_path):
    """CARBON-R25-1 & NEON-R25-4:
    1. Unexpected en=1 at entry to Bridge.start(), Runner.run(), GloveClient.set_home(), and CLI
       home/record/teleop/run/hold/info --home ALWAYS sends X (disarms torque immediately) before raising,
       even when mode=execution or hand1.limits() mismatches, and Runner.run() explicitly refuses en=1 in worn mode too.
    2. GloveClient.check() returns the validated Q status dict, and refuse_enabled=True disarms en=1 even on exec mode.
    3. CLI info without --home stays non-destructive on an enabled glove."""
    from app import main as cli
    from app.link import HOME_COUNTS, GloveClient, ManualClock, SerialLink, SimLink
    from app.policy import Runner
    from app.sim import SimGlove
    from app.teleop import Bridge, Hand1, SimHand1

    def make_enabled_rig(*, execution_mode: bool = False, age_ms: int = 10):
        clock = ManualClock(5_000_000_000)
        sg = SimGlove(None, execution_mode=execution_mode)
        link = SimLink(sg, clock)
        glove = GloveClient(link, clock)
        glove.set_home([HOME_COUNTS] * N)
        sg.handle("E", clock() // 1_000_000)
        sg.handle("T " + " ".join(["155.0"] * N), clock() // 1_000_000)
        clock.advance_ms(age_ms)
        link.poll()
        assert sum(s.torque for s in sg.bus.servo) == N
        return clock, sg, link, glove

    # 0. GloveClient.check() returns validated status dict, and refuse_enabled=True disarms en=1 even when mode=execution.
    c0, sg0, l0, g0 = make_enabled_rig(execution_mode=False)
    st0 = g0.check(require_home=True)
    assert isinstance(st0, dict) and st0["en"] == "1" and st0["homed"] == "1"
    g0.stop()
    st0_off = g0.check(require_home=True, refuse_enabled=True)
    assert st0_off["en"] == "0" and st0_off["homed"] == "1"

    c0e, sg0e, l0e, g0e = make_enabled_rig(execution_mode=True)
    with pytest.raises(GloveError, match="already enabled"):
        g0e.check(allow_execution=False, require_home=True, refuse_enabled=True)
    assert sum(s.torque for s in sg0e.bus.servo) == 0 and not sg0e.controller.enabled and sg0e.controller.reason == "stop"

    # 1. Bridge.start() when exec+en=1 and when bad-hand1-limits+en=1 -> disarms immediately via X!
    c1, sg1, l1, g1 = make_enabled_rig(execution_mode=True)
    with pytest.raises(GloveError, match="already enabled"):
        Bridge(g1, Hand1(SimHand1(lambda: c1() // 1_000_000))).start()
    assert sum(s.torque for s in sg1.bus.servo) == 0 and not sg1.controller.enabled and sg1.controller.reason == "stop"

    c2, sg2, l2, g2 = make_enabled_rig(execution_mode=False)
    h1_2 = SimHand1(lambda: c2() // 1_000_000)
    h1_2.limits = dict(reversed(list(h1_2.limits.items())))
    h1_2_cmds: list[str] = []
    orig_h1_2 = h1_2.request
    h1_2.request = lambda ln: (h1_2_cmds.append(ln), orig_h1_2(ln))[1]
    with pytest.raises(GloveError, match="already enabled"):
        Bridge(g2, Hand1(h1_2)).start()
    assert sum(s.torque for s in sg2.bus.servo) == 0 and not sg2.controller.enabled and sg2.controller.reason == "stop" and h1_2_cmds == []

    # 2. Runner.run() when exec+en=1 AND when worn+en=1 -> explicitly refuses, disarms via X, 0 policy calls!
    for exec_mode in (True, False):
        cr, sgr, lr, gr = make_enabled_rig(execution_mode=exec_mode)
        calls = [0]
        pol = type("Pol", (), {"act": lambda _s, _o: (calls.__setitem__(0, calls[0] + 1), [0.0] * N)[1]})()
        with pytest.raises(GloveError, match="already enabled"):
            Runner(gr, pol, clock=cr, sleep=lambda _s: (cr.advance_ms(20), lr.poll())).run(0.04)
        assert sum(s.torque for s in sgr.bus.servo) == 0 and not sgr.controller.enabled and sgr.controller.reason == "stop" and calls[0] == 0

    # 3. Direct GloveClient.set_home() (both bare Z and Z <counts>) on enabled glove disarms immediately via X (no clock advance)!
    for age_ms in (10, 90):
        for counts in (None, [HOME_COUNTS] * N):
            cz, sgz, lz, gz = make_enabled_rig(execution_mode=False, age_ms=age_ms)
            with pytest.raises(GloveError, match="release the joints first"):
                gz.set_home() if counts is None else gz.set_home(counts)
            assert sum(s.torque for s in sgz.bus.servo) == 0 and not sgz.controller.enabled and sgz.controller.reason == "stop"

    # 4. CLI home, record, teleop, run, hold, and info --home on hardware with en=1 (worn & exec) all send X and refuse!
    home_file = tmp_path / "home.json"
    home_file.write_text(json.dumps([HOME_COUNTS] * N))
    monkeypatch.setattr(cli, "load_policy", lambda _s: type("Pol", (), {"act": lambda _s, _o: [0.0] * N})())

    cli_cases = [
        (["home", "--port", "/dev/fake", "--home", str(tmp_path / "out_home.json")], False),
        (["record", str(tmp_path / "out.npz"), "--port", "/dev/fake", "--home", str(home_file), "--seconds", "0.05"], False),
        (["record", str(tmp_path / "out_e.npz"), "--port", "/dev/fake", "--home", str(home_file), "--seconds", "0.05"], True),
        (["teleop", "--port", "/dev/fake", "--hand1-port", "/dev/h1", "--home", str(home_file), "--seconds", "0.05"], False),
        (["run", "fake:pol", "--port", "/dev/fake", "--home", str(home_file), "--seconds", "0.05"], False),
        (["run", "fake:pol", "--port", "/dev/fake", "--home", str(home_file), "--seconds", "0.05"], True),
        (["hold", "index_pip=50", "--port", "/dev/fake", "--home", str(home_file), "--seconds", "0.05"], False),
        (["info", "--port", "/dev/fake", "--home", str(home_file)], False),
    ]
    for argv, exec_mode in cli_cases:
        cc, sgc, lc, _ = make_enabled_rig(execution_mode=exec_mode)

        class _EnSer(SerialLink):
            def __init__(self, *_a, **_kw) -> None:
                pass

            def request(self, line: str, timeout_s=None) -> str:
                return lc.request(line, timeout_s=timeout_s)

            def close(self) -> None:
                pass

        monkeypatch.setattr(cli, "SerialLink", _EnSer)
        with pytest.raises(GloveError, match="already enabled"):
            cli.main(argv)
        assert sum(s.torque for s in sgc.bus.servo) == 0 and not sgc.controller.enabled and sgc.controller.reason == "stop", (argv, exec_mode)

    # 5. Contrast: CLI info WITHOUT --home stays non-destructive on an enabled controller!
    ci, sgi, li, _ = make_enabled_rig(execution_mode=False)

    class _InfoSer(SerialLink):
        def __init__(self, *_a, **_kw) -> None:
            pass

        def request(self, line: str, timeout_s=None) -> str:
            return li.request(line, timeout_s=timeout_s)

        def close(self) -> None:
            pass

    monkeypatch.setattr(cli, "SerialLink", _InfoSer)
    assert cli.main(["info", "--port", "/dev/fake"]) == 0
    assert sgi.controller.enabled and sum(s.torque for s in sgi.bus.servo) == N


def test_r26_carbon2_opus2_neon2_and_opus3_mid_handshake_resets_cli_hold_and_start_refusals(monkeypatch, tmp_path):
    """CARBON-R25-2 + OPUS-R25-2 + NEON-R25-2 + OPUS-R25-3:
    1. Homed SimLink with require_home=None latches req_home before hand1.limits() (Bridge, kills T05) and before E
       (Runner), while explicit require_home=False honors the opt-out (kills T04).
    2. CLI hold re-verifies en, mode, cap_ma, and homed after glove.enable() (inside try..except Exception: stop())
       while preserving Ctrl-C KeyboardInterrupt leaving without X (DF-5 bench gate).
    3. All five OPUS-R25-3 start-time refusals (T14, Q03, T07, T10, Q01) fail closed with hand1 off and 0 policy calls."""
    import time

    from app import main as cli
    from app.link import HOME_COUNTS, GloveClient, ManualClock, SerialLink, SimLink
    from app.policy import Runner
    from app.sim import SimGlove
    from app.teleop import Bridge, Hand1, SimHand1

    trimmed = [HOME_COUNTS + 114] + [HOME_COUNTS] * (N - 1)

    def make_sim_rig(*, homed: bool = True, execution_mode: bool = False):
        clock = ManualClock(5_000_000_000)
        sg = SimGlove(None, execution_mode=execution_mode)

        def _place():
            for s, c in zip(sg.bus.servo, trimmed):
                s.position = c

        sg._place = _place
        sg.begin(clock() // 1_000_000)
        link = SimLink(sg, clock)
        glove = GloveClient(link, clock)
        if homed:
            glove.set_home(trimmed)
        return clock, sg, link, glove

    # --- 1. OPUS-R25-2 / CARBON-R25-2: Bridge & Runner homed SimLink latches (kills T04 and T05) ---
    # 1A. Bridge require_home=None: reset during hand1.limits() -> REFUSED (kills T05)!
    c_b1, sg_b1, _, g_b1 = make_sim_rig(homed=True)
    h1_b1 = SimHand1(lambda: c_b1() // 1_000_000)
    orig_h1_b1 = h1_b1.request
    h1_b1.request = lambda ln: (sg_b1.controller.begin(c_b1() // 1_000_000) if ln == "L" else None, orig_h1_b1(ln))[1]
    with pytest.raises(GloveError, match="no home set"):
        Bridge(g_b1, Hand1(h1_b1), require_home=None).start()
    assert not sg_b1.controller.enabled and sum(s.torque for s in sg_b1.bus.servo) == 0 and not h1_b1.enabled

    # 1B. Bridge require_home=False: explicit opt-out allows unhomed start even if reset during hand1.limits() (kills T04)!
    c_b2, sg_b2, _, g_b2 = make_sim_rig(homed=True)
    h1_b2 = SimHand1(lambda: c_b2() // 1_000_000)
    orig_h1_b2 = h1_b2.request
    h1_b2.request = lambda ln: (sg_b2.controller.begin(c_b2() // 1_000_000) if ln == "L" else None, orig_h1_b2(ln))[1]
    br_b2 = Bridge(g_b2, Hand1(h1_b2), allow_curled=True, require_home=False)
    br_b2.start()
    assert sg_b2.controller.enabled and not sg_b2.controller.homed and h1_b2.enabled
    br_b2.stop()

    # 1C. Runner require_home=None (both worn & allow_execution=True): reset right before E -> REFUSED, 0 policy calls!
    for allow_exec in (False, True):
        c_r1, sg_r1, l_r1, g_r1 = make_sim_rig(homed=True, execution_mode=allow_exec)
        orig_l_r1 = l_r1.request
        armed_r1 = [True]

        def _req_r1(ln: str, timeout_s=None, _orig=orig_l_r1, _sg=sg_r1, _c=c_r1, _armed=armed_r1) -> str:
            if ln == "E" and _armed[0]:
                _armed[0] = False
                _sg.controller.begin(_c() // 1_000_000)
            return _orig(ln, timeout_s=timeout_s)

        l_r1.request = _req_r1  # type: ignore[method-assign]
        calls_r1 = [0]
        pol_r1 = type("Pol", (), {"act": lambda _s, _o, _c=calls_r1: (_c.__setitem__(0, _c[0] + 1), [0.0] * N)[1]})()
        with pytest.raises(GloveError, match="no home set"):
            Runner(g_r1, pol_r1, clock=c_r1, sleep=lambda _s: c_r1.advance_ms(20), allow_execution=allow_exec, require_home=None).run(0.05)
        assert not sg_r1.controller.enabled and sum(s.torque for s in sg_r1.bus.servo) == 0 and calls_r1[0] == 0

    # 1D. Runner require_home=False: explicit opt-out allows unhomed run even if reset before E!
    c_r2, sg_r2, l_r2, g_r2 = make_sim_rig(homed=True)
    orig_l_r2 = l_r2.request
    armed_r2 = [True]
    l_r2.request = lambda ln, timeout_s=None: (  # type: ignore[method-assign]
        (armed_r2.__setitem__(0, False), sg_r2.controller.begin(c_r2() // 1_000_000)) if ln == "E" and armed_r2[0] else None,
        orig_l_r2(ln, timeout_s=timeout_s),
    )[1]
    pol_r2 = type("Pol", (), {"act": lambda _s, _o: [0.0] * N})()
    st_r2 = Runner(g_r2, pol_r2, clock=c_r2, sleep=lambda _s: c_r2.advance_ms(20), require_home=False).run(0.05)
    assert len(st_r2) >= 2 and not sg_r2.controller.homed and not sg_r2.controller.enabled

    # --- 2. NEON-R25-2 / CARBON-R25-2: CLI hold post-enable() status re-verification + DF-5 Ctrl-C check ---
    home_file = tmp_path / "home.json"
    home_file.write_text(json.dumps(trimmed))

    for fault_kind, match_re in (
        ("reset_exec", "execution"),
        ("reset_worn", "no home set"),
        ("drop_after_e", "did not stay enabled"),
    ):
        hold_clock, _, reg_h = _patch_cli_clock(monkeypatch, patch_sim_link=False)
        sg_h = SimGlove(None, execution_mode=False)

        def _place_h(_sg=sg_h):
            for s, c in zip(_sg.bus.servo, trimmed):
                s.position = c

        sg_h._place = _place_h
        inner_h = reg_h(SimLink(sg_h, hold_clock))
        sent_h: list[str] = []

        class _HoldSer(SerialLink):
            def __init__(self, *_a, **_kw) -> None:
                self._armed = True
                self._after_e = False

            def request(self, line: str, timeout_s=None) -> str:
                sent_h.append(line.split()[0])
                if line == "E" and self._armed:
                    self._armed = False
                    if fault_kind == "reset_exec":
                        sg_h.controller.execution = True
                        sg_h.controller.cap_ma = P.EXEC_CURRENT_CAP_MA
                        sg_h.controller.begin(hold_clock() // 1_000_000)
                    elif fault_kind == "reset_worn":
                        sg_h.controller.begin(hold_clock() // 1_000_000)
                    elif fault_kind == "drop_after_e":
                        self._after_e = True
                res = inner_h.request(line, timeout_s=timeout_s)
                if line == "E" and self._after_e:
                    self._after_e = False
                    sg_h.bus.power = False
                    base_ms = hold_clock() // 1_000_000
                    sg_h.controller.tick(base_ms + 10)
                    sg_h.controller.tick(base_ms + 20)
                    sg_h.controller.tick(base_ms + 30)
                return res

            def close(self) -> None:
                inner_h.close()

        monkeypatch.setattr(cli, "SerialLink", _HoldSer)
        with pytest.raises(GloveError, match=match_re):
            cli.main(["hold", "index_pip=5000", "--port", "/dev/fake", "--home", str(home_file), "--seconds", "0.04"])
        assert not sg_h.controller.enabled and "X" in sent_h
        if fault_kind != "drop_after_e":
            assert sum(s.torque for s in sg_h.bus.servo) == 0
        assert sg_h.bus.max_goal == 0 and "T" not in sent_h, (fault_kind, sent_h)

    # CLI hold --sim --home also catches a reset right before E!
    sh_clock, _, reg_sh = _patch_cli_clock(monkeypatch, patch_sim_link=False)
    sg_sh = SimGlove(None)
    orig_simlink = cli.SimLink

    class _ResetSimLink(orig_simlink):
        def __init__(self, sim, clock=None) -> None:
            super().__init__(sg_sh, sh_clock)
            reg_sh(self)
            self._armed = True

        def request(self, line: str, timeout_s=None) -> str:
            if line == "E" and self._armed:
                self._armed = False
                sg_sh.controller.begin(self.clock() // 1_000_000)
            return super().request(line, timeout_s=timeout_s)

    monkeypatch.setattr(cli, "SimLink", _ResetSimLink)
    with pytest.raises(GloveError, match="no home set"):
        cli.main(["hold", "index_pip=5000", "--sim", "--home", str(home_file), "--seconds", "0.04"])
    monkeypatch.setattr(cli, "SimLink", orig_simlink)
    assert not sg_sh.controller.enabled and sg_sh.bus.max_goal == 0

    # Contrast: CLI hold Ctrl-C (KeyboardInterrupt) during torque loop STILL leaves without sending X (DF-5)!
    ki_clock, _, reg_ki = _patch_cli_clock(monkeypatch, patch_sim_link=False)
    sg_ki = SimGlove(None)
    inner_ki = reg_ki(SimLink(sg_ki, ki_clock))
    sent_ki: list[str] = []

    class _KiSer(SerialLink):
        def __init__(self, *_a, **_kw) -> None:
            pass

        def request(self, line: str, timeout_s=None) -> str:
            sent_ki.append(line.split()[0])
            if line.startswith("T "):
                res = inner_ki.request(line, timeout_s=timeout_s)
                raise KeyboardInterrupt()
            return inner_ki.request(line, timeout_s=timeout_s)

        def close(self) -> None:
            inner_ki.close()

    monkeypatch.setattr(cli, "SerialLink", _KiSer)
    with pytest.raises(KeyboardInterrupt):
        cli.main(["hold", "index_pip=5000", "--port", "/dev/fake", "--home", str(home_file), "--seconds", "0.5"])
    assert "X" not in sent_ki and sg_ki.controller.enabled

    # --- 3. OPUS-R25-3: Five start-time refusals (killing T14, Q03, T07, T10, Q01) ---
    # G1 (T14) & G2 (Q03): glove joint table 1 deg off on Bridge.start() and Runner.run().
    def _tweak_l(reply: str) -> str:
        toks = reply.split()
        name, span = toks[1].split("=", 1)
        lo, hi = span.split(":", 1)
        toks[1] = f"{name}={float(lo) - 1.0:.2f}:{hi}"
        return " ".join(toks)

    c_g1, sg_g1, l_g1, g_g1 = make_sim_rig(homed=True)
    orig_g1 = l_g1.request
    l_g1.request = lambda ln, timeout_s=None: _tweak_l(orig_g1(ln, timeout_s=timeout_s)) if ln == "L" else orig_g1(ln, timeout_s=timeout_s)  # type: ignore[method-assign]
    h1_g1 = SimHand1(lambda: c_g1() // 1_000_000)
    with pytest.raises(GloveError, match="joint limits or joint order differ"):
        Bridge(g_g1, Hand1(h1_g1)).start()
    assert not sg_g1.controller.enabled and not h1_g1.enabled

    c_g2, sg_g2, l_g2, g_g2 = make_sim_rig(homed=True)
    orig_g2 = l_g2.request
    l_g2.request = lambda ln, timeout_s=None: _tweak_l(orig_g2(ln, timeout_s=timeout_s)) if ln == "L" else orig_g2(ln, timeout_s=timeout_s)  # type: ignore[method-assign]
    calls_g2 = [0]
    pol_g2 = type("Pol", (), {"act": lambda _s, _o: (calls_g2.__setitem__(0, calls_g2[0] + 1), [0.0] * N)[1]})()
    with pytest.raises(GloveError, match="joint limits or joint order differ"):
        Runner(g_g2, pol_g2, clock=c_g2, sleep=lambda _s: c_g2.advance_ms(20)).run(0.05)
    assert not sg_g2.controller.enabled and calls_g2[0] == 0

    # G3 (T07): outside E arrives during hand1.command() -> pre_en refuses, stops glove, hand1 stays off!
    c_g3, sg_g3, _, g_g3 = make_sim_rig(homed=True)
    h1_g3 = SimHand1(lambda: c_g3() // 1_000_000)
    orig_h1_g3 = h1_g3.request
    h1_g3.request = lambda ln: (sg_g3.handle("E", c_g3() // 1_000_000) if ln.startswith("P ") else None, orig_h1_g3(ln))[1]
    with pytest.raises(GloveError, match="already enabled"):
        Bridge(g_g3, Hand1(h1_g3)).start()
    assert not sg_g3.controller.enabled and sum(s.torque for s in sg_g3.bus.servo) == 0 and not h1_g3.enabled

    # G4 (T10): glove releases (bus fault) between E and post-E Q in Bridge.start() -> refused, hand1 stays off!
    c_g4, sg_g4, l_g4, g_g4 = make_sim_rig(homed=True)
    orig_l_g4 = l_g4.request

    def _req_g4(ln: str, timeout_s=None) -> str:
        res = orig_l_g4(ln, timeout_s=timeout_s)
        if ln == "E":
            sg_g4.bus.power = False
            for _ in range(3):
                c_g4.advance_ms(10)
                l_g4.poll()
        return res

    l_g4.request = _req_g4  # type: ignore[method-assign]
    h1_g4 = SimHand1(lambda: c_g4() // 1_000_000)
    with pytest.raises(GloveError, match="did not stay enabled"):
        Bridge(g_g4, Hand1(h1_g4)).start()
    assert not sg_g4.controller.enabled and not h1_g4.enabled

    # G5 (Q01): glove releases (bus fault) between E and post-E Q in Runner.run() -> refused, 0 policy calls!
    c_g5, sg_g5, l_g5, g_g5 = make_sim_rig(homed=True)
    orig_l_g5 = l_g5.request

    def _req_g5(ln: str, timeout_s=None) -> str:
        res = orig_l_g5(ln, timeout_s=timeout_s)
        if ln == "E":
            sg_g5.bus.power = False
            for _ in range(3):
                c_g5.advance_ms(10)
                l_g5.poll()
        return res

    l_g5.request = _req_g5  # type: ignore[method-assign]
    calls_g5 = [0]
    pol_g5 = type("Pol", (), {"act": lambda _s, _o: (calls_g5.__setitem__(0, calls_g5[0] + 1), [0.0] * N)[1]})()
    with pytest.raises(GloveError, match="did not stay enabled"):
        Runner(g_g5, pol_g5, clock=c_g5, sleep=lambda _s: c_g5.advance_ms(20)).run(0.05)
    assert not sg_g5.controller.enabled and calls_g5[0] == 0


def test_r26_carbon3_neon1_neon3_opus1_recorder_tail_settle_latch_and_24d_reset():
    """CARBON-R25-3 + NEON-R25-1 + NEON-R25-3 + OPUS-R25-1:
    1. Recorder.sample_joints() under require_home=False latches _saw_homed identically on stale-first AND fresh-first
       ticks (kills OPUS-R25-1 mutants P01 and P02).
    2. Recorder.record() tail-settle s.fresh ALWAYS validates worn mode/cap even when was_homed=False and updates
       _last_glove_ms and _last_host_ns on tail-captured samples (and rolls them back on error).
    3. Recorder.sample_joints() catches >=24.85 d uptime live-bus resets immediately mid-record() (at step 2 of a
       100-step recording, not waiting until q_tail), while genuine forward 32-bit rollover still runs cleanly."""
    from app.link import HOME_COUNTS, GloveClient, ManualClock, SimLink
    from app.recorder import Recorder
    from app.sim import SimGlove

    trimmed = [HOME_COUNTS + 100] + [HOME_COUNTS] * (N - 1)

    # 1. OPUS-R25-1 / NEON-R25-3 / CARBON-R25-3: stale-first vs fresh-first _saw_homed parity under require_home=False!
    for stale_first in (False, True):
        c1 = ManualClock(100_000_000)
        sg1 = SimGlove(None)

        def _place1(_sg=sg1):
            for s, v in zip(_sg.bus.servo, trimmed):
                s.position = v

        sg1._place = _place1
        sg1.begin(100)
        l1 = SimLink(sg1, c1)
        g1 = GloveClient(l1, c1)
        g1.set_home(trimmed)
        if stale_first:
            sg1.bus.fail_reads = 1
        c1.advance_ms(10)
        l1.poll()
        r1 = Recorder(g1, clock=c1, require_home=False)
        r1.sample_joints()
        assert r1._saw_homed is True, stale_first
        expected_rows = 0 if stale_first else 1
        assert len(r1.joint) == expected_rows
        # Reset controller (drops home); next fresh sample MUST raise 'home lost' and append nothing!
        c1.now_ns = 150_000_000
        l1._last_ms = 150
        sg1.controller.begin(150)
        with pytest.raises(GloveError, match="controller reset during recording"):
            r1.sample_joints()
        assert len(r1.joint) == expected_rows

    # 2A. NEON-R25-1 / CARBON-R25-3: unhomed tail-settle flip to execution mode (and cap drift) MUST abort & roll back!
    for flip_mode in ("execution", "cap_drift"):
        c2 = ManualClock(1_000_000_000)
        sg2 = SimGlove(None)
        l2 = SimLink(sg2, c2)
        g2 = GloveClient(l2, c2)
        orig_l2 = l2.request
        h_n = [0]

        def _req2(ln: str, timeout_s=None, _orig=orig_l2, _sg=sg2, _c=c2, _l=l2, _hn=h_n, _fm=flip_mode) -> str:
            if ln == "H":
                _hn[0] += 1
                if _hn[0] == 1:
                    _sg.bus.fail_reads = 1
                    _c.advance_ms(10)
                    _l.poll()
                elif _hn[0] == 2:
                    if _fm == "execution":
                        _sg.controller.execution = True
                        _sg.controller.cap_ma = P.EXEC_CURRENT_CAP_MA
                    else:
                        _sg.controller.cap_ma = 999
                    _sg.controller.begin(50)
            return _orig(ln, timeout_s=timeout_s)

        l2.request = _req2  # type: ignore[method-assign]
        rec2 = Recorder(g2, clock=c2, sleep=lambda _s: c2.advance_ms(20), require_home=False)
        with pytest.raises(GloveError, match="execution" if flip_mode == "execution" else "cap"):
            rec2.record(0.01)
        assert len(rec2.joint) == 0 and rec2._last_glove_ms is None and rec2._last_host_ns is None

    # 2B. NEON-R25-1 / CARBON-R25-3: tail-only captured sample updates BOTH _last_glove_ms and _last_host_ns!
    c3 = ManualClock(1_000_000_000)
    sg3 = SimGlove(None)
    l3 = SimLink(sg3, c3)
    g3 = GloveClient(l3, c3)
    orig_l3 = l3.request
    h_n3 = [0]

    def _req3(ln: str, timeout_s=None) -> str:
        if ln == "H":
            h_n3[0] += 1
            if h_n3[0] == 1:
                sg3.bus.fail_reads = 1
                c3.advance_ms(10)
                l3.poll()
        return orig_l3(ln, timeout_s=timeout_s)

    l3.request = _req3  # type: ignore[method-assign]
    rec3 = Recorder(g3, clock=c3, sleep=lambda _s: (c3.advance_ms(10), l3.poll()), require_home=False)
    rec3.record(0.01)
    assert len(rec3.joint) == 1
    assert rec3._last_glove_ms == rec3.joint[0][1]
    assert rec3._last_host_ns == rec3.joint[0][0]

    # 3A. NEON-R25-3: >=24.85 d (0x90000000 ms) live-bus reboot mid-record() aborts IMMEDIATELY at step 2!
    for reboot_mode in ("home_lost", "exec_unhomed"):
        start_ms = 0x90000000
        h4 = ManualClock(start_ms * 1_000_000)
        c4 = ManualClock(start_ms * 1_000_000)
        sg4 = SimGlove(None)
        l4 = SimLink(sg4, c4)
        g4 = GloveClient(l4, h4)
        if reboot_mode == "home_lost":
            g4.set_home([HOME_COUNTS] * N)
        h_calls = [0]
        orig_l4 = l4.request

        def _spy4(ln: str, timeout_s=None, _orig=orig_l4, _hc=h_calls) -> str:
            if ln == "H":
                _hc[0] += 1
            return _orig(ln, timeout_s=timeout_s)

        l4.request = _spy4  # type: ignore[method-assign]
        step4 = [0]

        def _sleep4(sec: float, _st=step4, _h=h4, _c=c4, _l=l4, _sg=sg4, _rm=reboot_mode) -> None:
            _st[0] += 1
            dt = max(sec * 1000.0, 10.0)
            _h.advance_ms(dt)
            if _st[0] == 2:
                _c.now_ns = 50_000_000
                _l._last_ms = 50
                if _rm == "exec_unhomed":
                    _sg.controller.execution = True
                    _sg.controller.cap_ma = P.EXEC_CURRENT_CAP_MA
                _sg.controller.begin(50)
            else:
                _c.advance_ms(dt)
                _l.poll()

        rec4 = Recorder(g4, clock=h4, sleep=_sleep4, require_home=(reboot_mode == "home_lost"))
        expected_re = "controller reset during recording" if reboot_mode == "home_lost" else "execution"
        with pytest.raises(GloveError, match=expected_re):
            rec4.record(1.0)  # 100-step recording must abort at step 2, NOT run all 100 steps!
        assert h_calls[0] <= 4, (reboot_mode, h_calls[0])
        assert len(rec4.joint) == 0 and rec4._last_glove_ms is None and rec4._last_host_ns is None

    # 3B. Positive contrast: genuine forward 32-bit rollover across 0xFFFFFFF0 -> 0x00000020 runs with 0 extra in-loop Q!
    roll_start_ms = 0xFFFFFFE0
    h5 = ManualClock(roll_start_ms * 1_000_000)
    c5 = ManualClock(roll_start_ms * 1_000_000)
    sg5 = SimGlove(None)
    l5 = SimLink(sg5, c5)
    g5 = GloveClient(l5, h5)
    g5.set_home([HOME_COUNTS] * N)
    q_calls5 = [0]
    orig_l5 = l5.request
    l5.request = lambda ln, timeout_s=None: (q_calls5.__setitem__(0, q_calls5[0] + 1) if ln == "Q" else None, orig_l5(ln, timeout_s=timeout_s))[1]  # type: ignore[method-assign]
    rec5 = Recorder(g5, clock=h5, sleep=lambda s: (h5.advance_ms(max(s * 1000.0, 10.0)), c5.advance_ms(max(s * 1000.0, 10.0)), l5.poll()), require_home=True)
    rec5.record(0.06)
    assert len(rec5.joint) >= 5 and q_calls5[0] == 3  # only check() (pre/post-L) and q_tail (0 extra in-loop Q)
    assert rec5.joint[0][1] >= 0xFFFFFFE0 and rec5.joint[-1][1] < 0x100


# --- Round 27 (NEON-R26-1..5, CARBON-R26-1..3, OPUS-R26-1..2): Q-before-L, _state require_enabled,
#     recorder bus/skew/tail timestamps, Hand1.check_disabled, present_counts reboot guard ---
def test_r27_check_q_before_l_disarms_en1_on_tampered_and_malformed_l(monkeypatch, tmp_path):
    """NEON-R26-1 / CARBON-R26-1 / OPUS-R26-2:
    1. GloveClient.check(refuse_enabled=True) queries Q and disarms via X BEFORE sending L, so tampered or
       malformed L replies on an en=1 rig (at both age_ms=10 and 90 ms) never refresh the 100 ms link timer
       and always disarm immediately (enabled=False, reason='stop', torque=0, NO clock advance).
    2. Covers GloveClient.check(), Bridge.start(), Runner.run(), Recorder.record(), and CLI record, hold, home, teleop, run, and info --home.
    3. Even when an outside E arrives mid-handshake between Q and L, limits() mismatch or error still disarms via X."""
    from app import main as cli
    from app.link import HOME_COUNTS, GloveClient, ManualClock, SerialLink, SimLink
    from app.policy import Runner
    from app.recorder import Recorder
    from app.sim import SimGlove
    from app.teleop import Bridge, Hand1, SimHand1

    def _tweak_l(reply: str) -> str:
        toks = reply.split()
        name, span = toks[1].split("=", 1)
        lo, hi = span.split(":", 1)
        toks[1] = f"{name}={float(lo) - 1.0:.2f}:{hi}"
        return " ".join(toks)

    def _corrupt_l(mode: str, reply: str) -> str:
        if mode == "tampered":
            return _tweak_l(reply)
        if mode == "err_unknown":
            return "ERR unknown command"
        if mode == "short_l":
            return "OK index_abd=-17.00:19.00"
        raise AssertionError(mode)

    def _make_en1_l_rig(*, l_mode: str, age_ms: int, execution_mode: bool = False):
        clock = ManualClock(5_000_000_000)
        sg = SimGlove(None, execution_mode=execution_mode)
        link = SimLink(sg, clock)
        glove = GloveClient(link, clock)
        glove.set_home([HOME_COUNTS] * N)
        sg.handle("E", clock() // 1_000_000)
        sg.handle("T " + " ".join(["155.0"] * N), clock() // 1_000_000)
        clock.advance_ms(age_ms)
        link.poll()
        assert sum(s.torque for s in sg.bus.servo) == N
        cmds: list[str] = []
        orig_req = link.request

        def _req(line: str, timeout_s=None) -> str:
            cmds.append(line.split()[0])
            res = orig_req(line, timeout_s=timeout_s)
            if line == "L":
                return _corrupt_l(l_mode, res)
            return res

        link.request = _req  # type: ignore[method-assign]
        return clock, sg, link, glove, cmds

    # 1. Direct GloveClient.check(refuse_enabled=True) across age_ms=(10, 90) and all L fault kinds.
    for age_ms in (10, 90):
        for l_mode in ("tampered", "err_unknown", "short_l"):
            _, sg, _, glove, cmds = _make_en1_l_rig(l_mode=l_mode, age_ms=age_ms)
            with pytest.raises(GloveError, match="already enabled"):
                glove.check(require_home=True, refuse_enabled=True)
            assert cmds == ["Q", "X"], (age_ms, l_mode, cmds)
            assert not sg.controller.enabled and sg.controller.reason == "stop" and sum(s.torque for s in sg.bus.servo) == 0

    # 2. Bridge.start(), Runner.run(), Recorder.record(), and CLI record, hold, home, teleop, run, and info --home with tampered & malformed L.
    home_file = tmp_path / "home_r27.json"
    home_file.write_text(json.dumps([HOME_COUNTS] * N))
    monkeypatch.setattr(cli, "load_policy", lambda _s: type("Pol", (), {"act": lambda _s, _o: [0.0] * N})())

    for age_ms in (10, 90):
        for l_mode in ("tampered", "err_unknown"):
            # Bridge.start()
            cb, sgb, _, gb, cmdsb = _make_en1_l_rig(l_mode=l_mode, age_ms=age_ms)
            h1b = SimHand1(lambda: cb() // 1_000_000)
            with pytest.raises(GloveError, match="already enabled"):
                Bridge(gb, Hand1(h1b)).start()
            assert cmdsb == ["Q", "X"] and not sgb.controller.enabled and sgb.controller.reason == "stop"
            assert sum(s.torque for s in sgb.bus.servo) == 0 and not h1b.enabled

            # Runner.run()
            cr, sgr, lr, gr, cmdsr = _make_en1_l_rig(l_mode=l_mode, age_ms=age_ms)
            calls_r = [0]
            pol_r = type("Pol", (), {"act": lambda _s, _o: (calls_r.__setitem__(0, calls_r[0] + 1), [0.0] * N)[1]})()
            with pytest.raises(GloveError, match="already enabled"):
                Runner(gr, pol_r, clock=cr, sleep=lambda _s: (cr.advance_ms(20), lr.poll())).run(0.04)
            assert cmdsr == ["Q", "X"] and not sgr.controller.enabled and sgr.controller.reason == "stop"
            assert sum(s.torque for s in sgr.bus.servo) == 0 and calls_r[0] == 0

            # Recorder.record()
            crec, sgrec, lrec, grec, cmdsrec = _make_en1_l_rig(l_mode=l_mode, age_ms=age_ms)
            rec = Recorder(grec, clock=crec, sleep=lambda _s: (crec.advance_ms(10), lrec.poll()))
            with pytest.raises(GloveError, match="already enabled"):
                rec.record(0.05)
            assert cmdsrec == ["Q", "X"] and not sgrec.controller.enabled and sgrec.controller.reason == "stop"
            assert sum(s.torque for s in sgrec.bus.servo) == 0 and len(rec.joint) == 0

            # CLI record / hold / home / teleop / run / info --home
            for argv in (
                ["record", str(tmp_path / "r27_rec.npz"), "--port", "/dev/fake", "--home", str(home_file), "--seconds", "0.05"],
                ["hold", "index_pip=50", "--port", "/dev/fake", "--home", str(home_file), "--seconds", "0.05"],
                ["home", "--port", "/dev/fake", "--home", str(tmp_path / "r27_home.json")],
                ["teleop", "--port", "/dev/fake", "--hand1-port", "/dev/h1", "--home", str(home_file), "--seconds", "0.05"],
                ["run", "fake:pol", "--port", "/dev/fake", "--home", str(home_file), "--seconds", "0.05"],
                ["info", "--port", "/dev/fake", "--home", str(home_file)],
            ):
                _, sgc, lc, _, cmdsc = _make_en1_l_rig(l_mode=l_mode, age_ms=age_ms)

                class _LSer(SerialLink):
                    def __init__(self, *_a, **_kw) -> None:
                        pass

                    def request(self, line: str, timeout_s=None) -> str:
                        return lc.request(line, timeout_s=timeout_s)

                    def close(self) -> None:
                        pass

                monkeypatch.setattr(cli, "SerialLink", _LSer)
                with pytest.raises(GloveError, match="already enabled"):
                    cli.main(argv)
                assert cmdsc == ["Q", "X"], (argv, age_ms, l_mode, cmdsc)
                assert not sgc.controller.enabled and sgc.controller.reason == "stop" and sum(s.torque for s in sgc.bus.servo) == 0

    # 3. Mid-handshake outside E arriving between Q and L inside check(refuse_enabled=True):
    #    both tampered L and malformed L still disarm immediately via _disarm_if_enabled().
    for l_mode, match_re in (("tampered", "joint limits or joint order differ"), ("err_unknown", "L: ERR unknown command")):
        clock_m = ManualClock(5_000_000_000)
        sg_m = SimGlove(None)
        link_m = SimLink(sg_m, clock_m)
        glove_m = GloveClient(link_m, clock_m)
        glove_m.set_home([HOME_COUNTS] * N)
        orig_m = link_m.request
        cmds_m: list[str] = []

        def _mid_e_req(line: str, timeout_s=None, _orig=orig_m, _sg=sg_m, _c=clock_m, _lm=l_mode, _cmds=cmds_m) -> str:
            _cmds.append(line.split()[0])
            if line == "L":
                _sg.handle("E", _c() // 1_000_000)
                _sg.handle("T " + " ".join(["155.0"] * N), _c() // 1_000_000)
                _c.advance_ms(10)
                link_m.poll()
                return _corrupt_l(_lm, _orig(line, timeout_s=timeout_s))
            return _orig(line, timeout_s=timeout_s)

        link_m.request = _mid_e_req  # type: ignore[method-assign]
        with pytest.raises(GloveError, match=match_re):
            glove_m.check(require_home=True, refuse_enabled=True)
        assert cmds_m == ["Q", "L", "Q", "X"], (l_mode, cmds_m)
        assert not sg_m.controller.enabled and sg_m.controller.reason == "stop" and sum(s.torque for s in sg_m.bus.servo) == 0

    # 4. Outside E arriving right after set_home() in CLI hold -> hold's q_pre disarms immediately via X (kills M15)!
    clock_h = ManualClock(5_000_000_000)
    sg_h = SimGlove(None)
    link_h = SimLink(sg_h, clock_h)
    cmds_h: list[str] = []

    class _PostZEnSer(SerialLink):
        def __init__(self, *_a, **_kw) -> None:
            pass

        def request(self, line: str, timeout_s=None) -> str:
            cmds_h.append(line.split()[0])
            res = link_h.request(line, timeout_s=timeout_s)
            if line.startswith("Z "):
                sg_h.handle("E", clock_h() // 1_000_000)
                sg_h.handle("T " + " ".join(["155.0"] * N), clock_h() // 1_000_000)
                clock_h.advance_ms(10)
                link_h.poll()
            return res

        def close(self) -> None:
            pass

    monkeypatch.setattr(cli, "SerialLink", _PostZEnSer)
    with pytest.raises(GloveError, match="already enabled"):
        cli.main(["hold", "index_pip=50", "--port", "/dev/fake", "--home", str(home_file), "--seconds", "0.05"])
    assert "E" not in cmds_h and cmds_h[-1] == "X"
    assert not sg_h.controller.enabled and sg_h.controller.reason == "stop" and sum(s.torque for s in sg_h.bus.servo) == 0


def test_r27_carbon2_state_require_enabled_rejects_disabled_s_replies(monkeypatch, tmp_path):
    """CARBON-R26-2: GloveClient.enable(), torque(), and position() must reject disabled 'S <ms> 0 1 ...'
    replies with GloveError + mark_dirty(), propagating cleanly into Bridge.step(), Runner.run(), and CLI hold,
    while heartbeat() continues to accept disabled state lines without marking dirty."""
    from app import main as cli
    from app.link import HOME_COUNTS, GloveClient, ManualClock, SerialLink, SimLink
    from app.policy import Runner
    from app.sim import SimGlove
    from app.teleop import Bridge, Hand1, SimHand1

    disabled_s = "S 100 0 1 " + " ".join(["0.00"] * N) + " " + " ".join(["0"] * N)

    class _DirtyCannedLink:
        def __init__(self, reply: str) -> None:
            self.reply = reply
            self.dirty_calls = 0

        def request(self, line: str, timeout_s=None) -> str:
            return self.reply

        def mark_dirty(self) -> None:
            self.dirty_calls += 1

    # 1. heartbeat() accepts S <ms> 0 1 ... cleanly with dirty_calls == 0.
    hb_link = _DirtyCannedLink(disabled_s)
    st_hb = GloveClient(hb_link).heartbeat()
    assert st_hb.enabled is False and st_hb.fresh is True and hb_link.dirty_calls == 0

    # 2. enable(), torque(), and position() all reject S <ms> 0 1 ... and call mark_dirty().
    for name, fn in (
        ("enable", lambda g: g.enable()),
        ("torque", lambda g: g.torque([0.0] * N)),
        ("position", lambda g: g.position([0.0] * N)),
    ):
        link = _DirtyCannedLink(disabled_s)
        with pytest.raises(GloveError, match="unexpected disabled state reply"):
            fn(GloveClient(link))
        assert link.dirty_calls == 1, name

    # 3. Bridge.step(): disabled S reply to T raises GloveError, marks dirty, sends no P to hand1, and stop() disarms both.
    cb = ManualClock(5_000_000_000)
    sgb = SimGlove(None)
    lb = SimLink(sgb, cb)
    dirty_b = [0]
    orig_lb = lb.request

    def _req_b(line: str, timeout_s=None) -> str:
        if line.startswith("T "):
            orig_lb(line, timeout_s=timeout_s)
            return disabled_s
        return orig_lb(line, timeout_s=timeout_s)

    lb.request = _req_b  # type: ignore[method-assign]
    lb.mark_dirty = lambda: dirty_b.__setitem__(0, dirty_b[0] + 1)  # type: ignore[method-assign]
    gb = GloveClient(lb, cb)
    h1b = SimHand1(lambda: cb() // 1_000_000)
    h1b_cmds: list[str] = []
    orig_h1b = h1b.request
    h1b.request = lambda ln: (h1b_cmds.append(ln.split()[0]), orig_h1b(ln))[1]
    bridge = Bridge(gb, Hand1(h1b))
    bridge.start()
    h1b_cmds.clear()
    with pytest.raises(GloveError, match="unexpected disabled state reply"):
        bridge.step()
    assert dirty_b[0] == 1 and h1b_cmds == []
    bridge.stop()
    assert not sgb.controller.enabled and sum(s.torque for s in sgb.bus.servo) == 0 and not h1b.enabled

    # 4. Runner.run(): disabled S reply to E AND to P both raise GloveError, mark dirty, and roll back via X!
    for bad_cmd in ("E", "P"):
        cr = ManualClock(5_000_000_000)
        sgr = SimGlove(None)
        lr = SimLink(sgr, cr)
        dirty_r = [0]
        sent_r: list[str] = []
        orig_lr = lr.request

        def _req_r(line: str, timeout_s=None, _orig=orig_lr, _bc=bad_cmd, _sr=sent_r) -> str:
            _sr.append(line.split()[0])
            res = _orig(line, timeout_s=timeout_s)
            if line.split()[0] == _bc:
                return disabled_s
            return res

        lr.request = _req_r  # type: ignore[method-assign]
        lr.mark_dirty = lambda _d=dirty_r: _d.__setitem__(0, _d[0] + 1)  # type: ignore[method-assign]
        gr = GloveClient(lr, cr)
        pol_r = type("Pol", (), {"act": lambda _s, _o: [0.0] * N})()
        with pytest.raises(GloveError, match="unexpected disabled state reply"):
            Runner(gr, pol_r, clock=cr, sleep=lambda _s: (cr.advance_ms(20), lr.poll())).run(0.06)
        assert dirty_r[0] == 1 and sent_r[-1] == "X", (bad_cmd, dirty_r, sent_r)
        assert not sgr.controller.enabled and sgr.controller.reason == "stop" and sum(s.torque for s in sgr.bus.servo) == 0

    # 5. CLI hold: disabled S reply to T raises GloveError, marks dirty, and sends X rollback (ManualClock)!
    home_file = tmp_path / "home_c2.json"
    home_file.write_text(json.dumps([HOME_COUNTS] * N))
    hold_clock, _, reg_h = _patch_cli_clock(monkeypatch, patch_sim_link=False)
    sg_h = SimGlove(None)
    inner_h = reg_h(SimLink(sg_h, hold_clock))
    sent_h: list[str] = []
    dirty_h = [0]

    class _BadTSer(SerialLink):
        def __init__(self, *_a, **_kw) -> None:
            pass

        def request(self, line: str, timeout_s=None) -> str:
            sent_h.append(line.split()[0])
            res = inner_h.request(line, timeout_s=timeout_s)
            if line.startswith("T "):
                return disabled_s
            return res

        def mark_dirty(self) -> None:
            dirty_h[0] += 1

        def close(self) -> None:
            pass

    monkeypatch.setattr(cli, "SerialLink", _BadTSer)
    with pytest.raises(GloveError, match="unexpected disabled state reply"):
        cli.main(["hold", "index_pip=50", "--port", "/dev/fake", "--home", str(home_file), "--seconds", "0.05"])
    assert dirty_h[0] == 1 and sent_h[-1] == "X"
    assert not sg_h.controller.enabled and sg_h.controller.reason == "stop" and sum(s.torque for s in sg_h.bus.servo) == 0


def test_r27_carbon3_remaining_survivors_bridge_hb_and_recorder_tail_timestamps():
    """CARBON-R26-3: Kill all 4 remaining R26 mutant survivors:
    1. app/teleop.py:401 (if state.enabled in Bridge.start() when E arrives between status and heartbeat()).
    2. app/recorder.py:365 (q_chk.get('homed') == '1' latch in Recorder.record()).
    3. app/recorder.py:481-482 (tail-settle recovered _last_glove_ms/_last_host_ns update).
    4. app/recorder.py:508-509 (tail-settle recovery_span_ms _last_glove_ms/_last_host_ns update).
    5. app/recorder.py:451/468/477 (consistent _effective_require_homed() when _saw_homed latches mid-record)."""
    from app.link import HOME_COUNTS, GloveClient, ManualClock, SimLink
    from app.recorder import Recorder
    from app.sim import SimGlove
    from app.teleop import Bridge, Hand1, SimHand1

    # 1. app/teleop.py:401: outside E arrives between status Q and heartbeat() H (both open & curled hand).
    for curled in (False, True):
        op = (lambda _t: {"index_mcp": 70.0, "index_pip": 60.0}) if curled else None
        c1 = ManualClock(5_000_000_000)
        sg1 = SimGlove(op)
        l1 = SimLink(sg1, c1)
        g1 = GloveClient(l1, c1)
        g1.set_home([HOME_COUNTS] * N)
        c1.advance_ms(10)
        l1.poll()
        orig_l1 = l1.request

        def _inject_e_before_h(line: str, timeout_s=None, _orig=orig_l1, _sg=sg1, _c=c1, _l=l1) -> str:
            if line == "H":
                _sg.handle("E", _c() // 1_000_000)
                _sg.handle("T " + " ".join(["155.0"] * N), _c() // 1_000_000)
                _c.advance_ms(10)
                _l.poll()
            return _orig(line, timeout_s=timeout_s)

        l1.request = _inject_e_before_h  # type: ignore[method-assign]
        h1_1 = SimHand1(lambda: c1() // 1_000_000)
        h1_cmds: list[str] = []
        orig_h1 = h1_1.request
        h1_1.request = lambda ln, _o=orig_h1, _hc=h1_cmds: (_hc.append(ln.split()[0]), _o(ln))[1]
        with pytest.raises(GloveError, match="already enabled"):
            Bridge(g1, Hand1(h1_1), allow_curled=False).start()
        assert not sg1.controller.enabled and sg1.controller.reason == "stop" and sum(s.torque for s in sg1.bus.servo) == 0
        assert h1_cmds == ["Q", "L"] and not h1_1.enabled, (curled, h1_cmds)

    # 2. app/recorder.py:365: q_chk['homed'] == '1' latches homed under require_home=False so mid-record reset fails closed!
    c2 = ManualClock(1_000_000_000)
    sg2 = SimGlove(None)
    l2 = SimLink(sg2, c2)
    g2 = GloveClient(l2, c2)
    g2.set_home([HOME_COUNTS] * N)
    step2 = [0]

    def _sleep2(sec: float) -> None:
        step2[0] += 1
        c2.advance_ms(max(sec * 1000.0, 10.0))
        if step2[0] == 2:
            sg2.controller.begin(c2() // 1_000_000)  # reset drops home right before q_tail
        else:
            l2.poll()

    rec2 = Recorder(g2, clock=c2, sleep=_sleep2, require_home=False)
    with pytest.raises(GloveError, match="controller reset during recording"):
        rec2.record(0.02)
    assert len(rec2.joint) == 0 and rec2._saw_homed is False

    # 3. app/recorder.py:481-482: tail-settle `recovered` branch updates BOTH _last_glove_ms and _last_host_ns!
    h3 = ManualClock(1_000_000_000)
    c3 = ManualClock(1_000_000_000)
    sg3 = SimGlove(None)
    l3 = SimLink(sg3, c3)
    g3 = GloveClient(l3, h3)
    h_count3 = [0]
    tail_h_ts: list[tuple[int, int]] = []
    orig_l3 = l3.request

    def _req3(line: str, timeout_s=None) -> str:
        if line == "H":
            h_count3[0] += 1
            if h_count3[0] == 2:
                # Poll 0 in tail settle: stale H at a distinct later (glove_ms, host_ns), then recover before Q!
                t0 = h3()
                h3.advance_ms(10)
                c3.advance_ms(10)
                sg3.bus.fail_reads = 1
                l3.poll()
                rep = orig_l3(line, timeout_s=timeout_s)
                tail_h_ts.append((int(rep.split()[1]), (t0 + h3()) // 2))
                c3.advance_ms(10)
                l3.poll()  # recovers bus to ok before _check_stale_or_abort's Q!
                return rep
        return orig_l3(line, timeout_s=timeout_s)

    l3.request = _req3  # type: ignore[method-assign]

    def _sleep3(_sec: float) -> None:
        h3.advance_ms(10)
        c3.advance_ms(10)
        sg3.bus.fail_reads = 1  # enters q_tail with bus=down, bus_err=1
        l3.poll()

    rec3 = Recorder(g3, clock=h3, sleep=_sleep3, require_home=False)
    rec3.record(0.01)
    assert len(rec3.joint) == 1 and len(tail_h_ts) == 1
    assert rec3._last_glove_ms == tail_h_ts[0][0] and rec3._last_glove_ms != rec3.joint[-1][1]
    assert rec3._last_host_ns == tail_h_ts[0][1] and rec3._last_host_ns != rec3.joint[-1][0]

    # 4. app/recorder.py:508-509: tail-settle `recovery_span_ms` branch updates BOTH _last_glove_ms and _last_host_ns!
    h4 = ManualClock(1_000_000_000)
    c4 = ManualClock(1_000_000_000)
    sg4 = SimGlove(None)
    l4 = SimLink(sg4, c4)
    g4 = GloveClient(l4, h4)
    last_h4: list[tuple[int, int]] = []
    orig_l4 = l4.request

    def _spy_l4(line: str, timeout_s=None) -> str:
        rep = orig_l4(line, timeout_s=timeout_s)
        if line == "H":
            last_h4.append((int(rep.split()[1]), h4()))
        return rep

    l4.request = _spy_l4  # type: ignore[method-assign]
    sleep4_n = [0]

    def _sleep4(_sec: float) -> None:
        sleep4_n[0] += 1
        if sleep4_n[0] == 1:
            # End the 0.01 s loop with a 1-tick miss -> q_tail sees bus=down, bus_err=1.
            h4.advance_ms(10)
            c4.advance_ms(10)
            sg4.bus.fail_reads = 1
            l4.poll()
        else:
            # Separated 1-tick misses (1 good tick + 1 bad tick every 20 ms): bus_err stays 1, never fresh on H!
            h4.advance_ms(20)
            c4.advance_ms(10)
            l4.poll()  # good tick resets bus_err -> 0
            sg4.bus.fail_reads = 1
            c4.advance_ms(10)
            l4.poll()  # bad tick -> bus_err=1, s.fresh=False

    rec4 = Recorder(g4, clock=h4, sleep=_sleep4, require_home=False)
    rec4.record(0.01)
    assert len(rec4.joint) == 1 and len(last_h4) >= 4
    assert rec4._last_glove_ms == last_h4[-1][0] and rec4._last_glove_ms != rec4.joint[-1][1]
    assert rec4._last_host_ns == last_h4[-1][1] and rec4._last_host_ns != rec4.joint[-1][0]

    # 5. app/recorder.py:451/468/477: consistent _effective_require_homed() catches home loss even if _saw_homed
    #    latched mid-record (after starting unhomed under require_home=False)!
    for tail_branch in ("q_tail", "q_fresh", "q_poll"):
        h5 = ManualClock(1_000_000_000)
        c5 = ManualClock(1_000_000_000)
        sg5 = SimGlove(None)
        l5 = SimLink(sg5, c5)
        g5 = GloveClient(l5, h5)
        h_n5 = [0]
        s_n5 = [0]
        orig_l5 = l5.request

        def _req5(line: str, timeout_s=None, _orig=orig_l5, _sg=sg5, _c=c5, _l=l5, _hn=h_n5, _tb=tail_branch) -> str:
            if line == "H":
                _hn[0] += 1
                if _hn[0] == 1:
                    # Mid-loop: external Z homes controller, plus 1-tick stale forces _check_stale_or_abort -> _saw_homed=True!
                    _sg.handle("Z " + " ".join([str(HOME_COUNTS)] * N), _c() // 1_000_000)
                    _sg.bus.fail_reads = 1
                    _c.advance_ms(10)
                    _l.poll()
                elif _hn[0] == 2 and _tb in ("q_fresh", "q_poll"):
                    # Right at tail settle poll 0: controller resets (drops home)!
                    _sg.controller.begin(_c() // 1_000_000)
                    if _tb == "q_poll":
                        _sg.bus.fail_reads = 1
                        _c.advance_ms(10)
                        _l.poll()
            return _orig(line, timeout_s=timeout_s)

        l5.request = _req5  # type: ignore[method-assign]

        def _sleep5(_sec: float, _h=h5, _c=c5, _l=l5, _sg=sg5, _tb=tail_branch, _sn=s_n5) -> None:
            _sn[0] += 1
            _h.advance_ms(10)
            _c.advance_ms(10)
            if _tb == "q_tail":
                if _sn[0] == 1:
                    _l.poll()  # recover bus so step 2 captures a fresh joint sample (len(joint) == 1 > 0)
                else:
                    _sg.controller.begin(_c() // 1_000_000)  # drop home right before q_tail (bus=ok, len(joint)==1!)
            else:
                _sg.bus.fail_reads = 1  # enters tail settle loop with bus_err=1
                _l.poll()

        rec5 = Recorder(g5, clock=h5, sleep=_sleep5, require_home=False)
        with pytest.raises(GloveError, match="controller reset during recording"):
            rec5.record(0.02 if tail_branch == "q_tail" else 0.01)
        assert len(rec5.joint) == 0 and rec5._saw_homed is False, tail_branch


def test_r27_neon3_and_neon4_recorder_bus_down_entry_and_two_sided_clock_skew():
    """NEON-R26-3 & NEON-R26-4:
    1. Recorder.record() refuses up front when q_chk shows bus='down' (BOTH bus_err=1 and bus_err=3),
       before starting camera capture or sending any H / logging any joint samples.
    2. Recorder.sample_joints() two-sided clock-skew check catches low-uptime reboots (e.g. glove_ms 80->120
       across 250 ms host elapsed) immediately on step 2 (not waiting for q_tail), and tail-settle also
       re-anchors on two-sided skew; healthy streams (including matching 250 ms pauses and 32-bit rollovers)
       incur zero extra Q calls."""
    from app.link import HOME_COUNTS, GloveClient, ManualClock, SimLink
    from app.recorder import Recorder
    from app.sim import SimGlove

    # 1. NEON-R26-3: bus='down' at q_chk with BOTH bus_err=1 and bus_err=3 refuses up front (0 cam reads, 0 H).
    for fail_ticks in (1, 3):
        c1 = ManualClock(1_000_000_000)
        sg1 = SimGlove(None)
        l1 = SimLink(sg1, c1)
        g1 = GloveClient(l1, c1)
        sg1.bus.fail_reads = fail_ticks
        for _ in range(fail_ticks):
            c1.advance_ms(10)
            l1.poll()
        assert g1.query()["bus"] == "down" and int(g1.query()["bus_err"]) == fail_ticks
        h_calls1 = [0]
        orig_l1 = l1.request
        l1.request = lambda ln, timeout_s=None, _o=orig_l1, _hc=h_calls1: (_hc.__setitem__(0, _hc[0] + 1) if ln == "H" else None, _o(ln, timeout_s=timeout_s))[1]  # type: ignore[method-assign]
        cam_reads = [0]
        spy_cam = type("SpyCam", (), {"blocking": False, "read": lambda _s, _cr=cam_reads: (_cr.__setitem__(0, _cr[0] + 1), None)[1]})()
        rec1 = Recorder(g1, camera=spy_cam, clock=c1, sleep=lambda _s: (c1.advance_ms(10), l1.poll()))
        with pytest.raises(GloveError, match="refusing to record empty joint samples"):
            rec1.record(0.05)
        assert cam_reads[0] == 0 and h_calls1[0] == 0 and len(rec1.joint) == 0, fail_ticks

    # 2. NEON-R26-4 (Probe 3): low-uptime reboot (glove_ms 80 -> 120 across 250 ms host elapsed) aborts IMMEDIATELY on step 2!
    for reboot_kind in ("home_lost", "exec_unhomed"):
        h2 = ManualClock(80_000_000)
        c2 = ManualClock(80_000_000)
        sg2 = SimGlove(None)
        l2 = SimLink(sg2, c2)
        g2 = GloveClient(l2, h2)
        if reboot_kind == "home_lost":
            g2.set_home([HOME_COUNTS] * N)
        h_calls2 = [0]
        orig_l2 = l2.request
        l2.request = lambda ln, timeout_s=None, _o=orig_l2, _hc=h_calls2: (_hc.__setitem__(0, _hc[0] + 1) if ln == "H" else None, _o(ln, timeout_s=timeout_s))[1]  # type: ignore[method-assign]
        step2 = [0]

        def _sleep2(sec: float, _st=step2, _h=h2, _c=c2, _l=l2, _sg=sg2, _rk=reboot_kind) -> None:
            _st[0] += 1
            if _st[0] == 1:
                _h.advance_ms(250)  # host elapsed 250 ms while controller reboots and resumes at glove_ms=120 ms!
                _c.now_ns = 120_000_000
                _l._last_ms = 120
                if _rk == "exec_unhomed":
                    _sg.controller.execution = True
                    _sg.controller.cap_ma = P.EXEC_CURRENT_CAP_MA
                _sg.controller.begin(120)
            else:
                dt = max(sec * 1000.0, 10.0)
                _h.advance_ms(dt)
                _c.advance_ms(dt)
                _l.poll()

        rec2 = Recorder(g2, clock=h2, sleep=_sleep2, require_home=(reboot_kind == "home_lost"))
        with pytest.raises(GloveError, match="controller reset during recording" if reboot_kind == "home_lost" else "execution"):
            rec2.record(1.0)
        assert h_calls2[0] == 2, (reboot_kind, h_calls2[0])
        assert len(rec2.joint) == 0 and rec2._last_glove_ms is None and rec2._last_host_ns is None

    # 3. Tail-settle two-sided skew (app/recorder.py:494): low-uptime reboot (glove_ms 80->120, host +250 ms)
    #    must re-anchor first_stale rather than falsely satisfying recovery_span_ms!
    h3 = ManualClock(80_000_000)
    c3 = ManualClock(80_000_000)
    sg3 = SimGlove(None)
    l3 = SimLink(sg3, c3)
    g3 = GloveClient(l3, h3)
    step3 = [0]

    def _sleep3(sec: float) -> None:
        step3[0] += 1
        if step3[0] == 1:
            h3.advance_ms(10)
            c3.advance_ms(10)
            sg3.bus.fail_reads = 1
            l3.poll()  # enters tail settle at glove_ms=90 ms, bus_err=1
        elif step3[0] == 2:
            # Reboot during tail settle: host +250 ms, controller resumes at 130 ms (elapsed_ms=40 == recovery_span_ms!)
            h3.advance_ms(250)
            c3.now_ns = 130_000_000
            l3._last_ms = 130
            sg3.controller.begin(130)
            sg3.bus.power = False
            c3.advance_ms(10)
            l3.poll()  # bus_err=1, elapsed_ms=50 >= 40, host_elapsed_ms=250 >= 40, |50-250|=200 > 100!
        else:
            dt = max(sec * 1000.0, 10.0)
            h3.advance_ms(dt)
            c3.advance_ms(dt)
            l3.poll()

    rec3 = Recorder(g3, clock=h3, sleep=_sleep3, require_home=False)
    with pytest.raises(GloveError, match="servo bus went down"):
        rec3.record(0.01)
    assert len(rec3.joint) == 0

    # 4. Positive contrast: healthy stream with matching 250 ms pause AND 32-bit rollover incurs 0 extra Q calls!
    h4 = ManualClock(0xFFFFFFA0 * 1_000_000)
    c4 = ManualClock(0xFFFFFFA0 * 1_000_000)
    sg4 = SimGlove(None)
    l4 = SimLink(sg4, c4)
    g4 = GloveClient(l4, h4)
    g4.set_home([HOME_COUNTS] * N)
    q_calls4 = [0]
    orig_l4 = l4.request
    l4.request = lambda ln, timeout_s=None: (q_calls4.__setitem__(0, q_calls4[0] + 1) if ln == "Q" else None, orig_l4(ln, timeout_s=timeout_s))[1]  # type: ignore[method-assign]
    step4 = [0]

    def _sleep4(sec: float) -> None:
        step4[0] += 1
        dt = 250.0 if step4[0] == 2 else max(sec * 1000.0, 10.0)
        h4.advance_ms(dt)
        c4.advance_ms(dt)
        l4.poll()

    rec4 = Recorder(g4, clock=h4, sleep=_sleep4, require_home=True)
    rec4.record(0.30)
    assert len(rec4.joint) >= 5 and q_calls4[0] == 3  # only check() (pre/post-L) and q_tail
    assert rec4.joint[0][1] >= 0xFFFFFFA0 and rec4.joint[-1][1] < 0x200


def test_r27_neon5_hand1_check_disabled_and_present_counts_mid_read_reboot():
    """NEON-R26-5:
    1. Hand1.check_disabled() is read-only (Q does not refresh hand1's 300 ms timer), rejects malformed Q
       with mark_dirty(), and sends X + raises GloveError when hand1 is already enabled.
    2. Bridge.start() calls Hand1.check_disabled() BEFORE Hand1.command(goals), so an already-enabled hand1
       is disarmed immediately via X without ever receiving P or moving to a new goal.
    3. GloveClient.present_counts() re-reads Z ? after H and raises GloveError if a controller reboot
       changed the stored home counts mid-read (instead of silently corrupting counts)."""
    from app.link import HOME_COUNTS, GloveClient, ManualClock, SimLink
    from app.mapping import HAND1_NAMES
    from app.sim import SimGlove
    from app.teleop import Bridge, Hand1, SimHand1

    # 1. Direct Hand1.check_disabled(): disabled ok (no timer refresh), enabled -> X + GloveError, malformed -> dirty.
    now_ms = [100]
    sh1 = SimHand1(lambda: now_ms[0])
    sh1_cmds: list[str] = []
    orig_sh1 = sh1.request
    sh1.request = lambda ln: (sh1_cmds.append(ln.split()[0]), orig_sh1(ln))[1]
    Hand1(sh1).check_disabled()
    assert sh1_cmds == ["Q"] and not sh1.enabled

    # Enable hand1, advance 50 ms, verify check_disabled() sends Q then X and raises GloveError immediately.
    sh1.request("P " + " ".join(["0.00"] * len(HAND1_NAMES)))
    sh1.request("E")
    now_ms[0] += 50
    assert sh1.enabled
    sh1_cmds.clear()
    with pytest.raises(GloveError, match="hand1 is already enabled"):
        Hand1(sh1).check_disabled()
    assert sh1_cmds == ["Q", "X"] and not sh1.enabled and sh1.reason == "host"

    # Malformed Q marks link dirty, sends fail-closed X, and raises RuntimeError.
    dirty_h1 = [0]
    bad_h1_cmds: list[str] = []

    class _BadHand1Q:
        def request(self, line: str) -> str:
            bad_h1_cmds.append(line.split()[0])
            if line == "X":
                return "OK X"
            return "Q 1 none 0 bad"

        def mark_dirty(self) -> None:
            dirty_h1[0] += 1

    with pytest.raises(RuntimeError, match="hand1 Q"):
        Hand1(_BadHand1Q()).check_disabled()
    assert dirty_h1[0] == 1 and bad_h1_cmds == ["Q", "X"]

    # 2. Bridge.start() when hand1 is ALREADY enabled (including non-zero operator pose): disarms hand1 via X, NEVER sends P!
    c2 = ManualClock(5_000_000_000)
    sg2 = SimGlove(lambda _t: {"index_mcp": 10.0})
    l2 = SimLink(sg2, c2)
    g2 = GloveClient(l2, c2)
    g2.set_home([HOME_COUNTS] * N)
    c2.advance_ms(20)
    l2.poll()
    h1_2 = SimHand1(lambda: c2() // 1_000_000)
    h1_2.request("P " + " ".join(["0.00"] * len(HAND1_NAMES)))
    h1_2.request("E")
    assert h1_2.enabled and h1_2.goal["index_mcp_flex"] == 0.0
    h1_cmds2: list[str] = []
    orig_h1_2 = h1_2.request
    h1_2.request = lambda ln: (h1_cmds2.append(ln.split()[0]), orig_h1_2(ln))[1]
    with pytest.raises(GloveError, match="hand1 is already enabled"):
        Bridge(g2, Hand1(h1_2)).start()
    assert h1_cmds2 == ["Q", "X"] and not h1_2.enabled and h1_2.reason == "host"
    assert h1_2.goal["index_mcp_flex"] == 0.0
    assert not sg2.controller.enabled and sum(s.torque for s in sg2.bus.servo) == 0

    # 3. GloveClient.present_counts() mid-read reboot between Z ? and H raises GloveError (Neon Probe 5)!
    c3 = ManualClock(5_000_000_000)
    sg3 = SimGlove(None)
    target_counts = [2300] + [HOME_COUNTS] * (N - 1)

    def _place3() -> None:
        for s, pos in zip(sg3.bus.servo, target_counts):
            s.position = pos

    sg3._place = _place3
    sg3.begin(c3() // 1_000_000)
    l3 = SimLink(sg3, c3)
    g3 = GloveClient(l3, c3)
    g3.set_home(target_counts)
    # Positive control: stable controller returns exact [2300, 2048, ...].
    assert g3.present_counts() == target_counts
    # Inject reboot right after first "Z ?" before "H": zero resets to [2048]*13, angles shift +22.15 deg!
    orig_l3 = l3.request
    armed3 = [True]

    def _reboot_after_z_query(line: str, timeout_s=None) -> str:
        res = orig_l3(line, timeout_s=timeout_s)
        if line == "Z ?" and armed3[0]:
            armed3[0] = False
            sg3.controller.begin(c3() // 1_000_000)
        return res

    l3.request = _reboot_after_z_query  # type: ignore[method-assign]
    with pytest.raises(GloveError, match="home counts changed mid-read"):
        g3.present_counts()


# --- Round 28 (CARBON-R27-1..4, NEON-R27-1..2, OPUS-R27-1..2): fail-closed check/Q/disarm, Hand1 entry disarm,
#     Recorder never-homed clock_jump & post-loop _saw_homed latch, M11/T10 & read-only info guards ---
def test_r28_check_fail_closed_q_pre_l_validation_post_l_recheck_and_readonly_info(monkeypatch, tmp_path):
    """OPUS-R27-1 + CARBON-R27-1 (Probes 1A/1B/1C/2A/2B/4A/4B) + NEON-R27-2 + CARBON-R27-4 + OPUS-R27-2 (M11):
    1. OPUS-R27-1: en=1 glove whose pre-L or post-L Q raises LinkError or returns unparseable reply immediately sends X
       and disarms without clock advance across check(), Bridge, Runner, Recorder, and CLI record/hold/info --home.
    2. NEON-R27-2 / Probe 1B: check(refuse_enabled=True) validates mode, cap_ma, and homed BEFORE L (cmds == ['Q']).
    3. CARBON-R27-1 Probes 1A & 1C: outside E arriving between pre-L Q and valid L is caught by post-L Q and disarmed via X
       on check(), Runner.run(), and CLI hold.
    4. CARBON-R27-1 Probes 2A & 2B: bus drop or reboot during L is caught up front by fresh post-L status (h_calls == 0),
       while explicit require_home=False honors the opt-out.
    5. CARBON-R27-1 Probes 4A & 4B: fail-closed _disarm_if_enabled() sends X when Q errors/malforms AND engages SerialLink
       DF-6 b'X\\n' FIFO write behind a slow E, while preserving reason on an already-disabled (en=0) controller.
    6. CARBON-R27-4: check(refuse_enabled=False) and CLI info (without --home) on en=1 with tampered/malformed L or failing Q
       do NOT send X or drop torque.
    7. OPUS-R27-2 (M11): CLI hold controller reset between set_home() Z and pre-E check refuses with 'no home set',
       'E' not in sent, and 0/13 torque ever enabled."""
    import serial

    from app import main as cli
    from app.link import HOME_COUNTS, GloveClient, LinkError, ManualClock, SerialLink, SimLink
    from app.policy import Runner
    from app.recorder import Recorder
    from app.sim import SimGlove
    from app.teleop import Bridge, Hand1, SimHand1

    def _tweak_l(reply: str) -> str:
        toks = reply.split()
        name, span = toks[1].split("=", 1)
        lo, hi = span.split(":", 1)
        toks[1] = f"{name}={float(lo) - 1.0:.2f}:{hi}"
        return " ".join(toks)

    def _make_rig(*, enabled: bool = False, homed: bool = True, execution_mode: bool = False, age_ms: int = 10):
        clock = ManualClock(5_000_000_000)
        sg = SimGlove(None, execution_mode=execution_mode)
        link = SimLink(sg, clock)
        glove = GloveClient(link, clock)
        if homed:
            glove.set_home([HOME_COUNTS] * N)
        if enabled:
            sg.handle("E", clock() // 1_000_000)
            sg.handle("T " + " ".join(["155.0"] * N), clock() // 1_000_000)
            clock.advance_ms(age_ms)
            link.poll()
            assert sum(s.torque for s in sg.bus.servo) == N
        return clock, sg, link, glove

    home_file = tmp_path / "home_r28.json"
    home_file.write_text(json.dumps([HOME_COUNTS] * N))
    monkeypatch.setattr(cli, "load_policy", lambda _s: type("Pol", (), {"act": lambda _s, _o: [0.0] * N})())

    # --- 1. OPUS-R27-1: en=1 glove whose pre-L Q raises LinkError or returns unparseable reply sends X immediately ---
    for q_fault in ("parse", "linkerr"):
        exc_cls = GloveError if q_fault == "parse" else LinkError

        def _wrap_bad_first_q(link, _fault=q_fault):
            cmds: list[str] = []
            orig = link.request
            armed = [True]

            def _req(line: str, timeout_s=None) -> str:
                cmds.append(line.split()[0])
                res = orig(line, timeout_s=timeout_s)
                if line == "Q" and armed[0]:
                    armed[0] = False
                    if _fault == "parse":
                        return " ".join(tok for tok in res.split() if not tok.startswith("homed="))
                    raise LinkError("reply to 'Q' aborted mid-line")
                return res

            link.request = _req  # type: ignore[method-assign]
            return cmds

        # Direct check()
        _, sg1, l1, g1 = _make_rig(enabled=True, age_ms=90)
        cmds1 = _wrap_bad_first_q(l1)
        with pytest.raises(exc_cls):
            g1.check(require_home=True, refuse_enabled=True)
        assert cmds1 == ["Q", "X"], (q_fault, cmds1)
        assert not sg1.controller.enabled and sg1.controller.reason == "stop" and sum(s.torque for s in sg1.bus.servo) == 0

        # Bridge.start()
        cb, sgb, lb, gb = _make_rig(enabled=True, age_ms=90)
        cmdsb = _wrap_bad_first_q(lb)
        h1b = SimHand1(lambda: cb() // 1_000_000)
        with pytest.raises(exc_cls):
            Bridge(gb, Hand1(h1b)).start()
        assert cmdsb == ["Q", "X"] and not sgb.controller.enabled and sum(s.torque for s in sgb.bus.servo) == 0 and not h1b.enabled

        # Runner.run()
        cr, sgr, lr, gr = _make_rig(enabled=True, age_ms=90)
        cmdsr = _wrap_bad_first_q(lr)
        pol_r = type("Pol", (), {"act": lambda _s, _o: [0.0] * N})()
        with pytest.raises(exc_cls):
            Runner(gr, pol_r, clock=cr, sleep=lambda _s: (cr.advance_ms(20), lr.poll())).run(0.04)
        assert cmdsr == ["Q", "X"] and not sgr.controller.enabled and sum(s.torque for s in sgr.bus.servo) == 0

        # Recorder.record()
        crec, sgrec, lrec, grec = _make_rig(enabled=True, age_ms=90)
        cmdsrec = _wrap_bad_first_q(lrec)
        with pytest.raises(exc_cls):
            Recorder(grec, clock=crec, sleep=lambda _s: (crec.advance_ms(10), lrec.poll())).record(0.04)
        assert cmdsrec == ["Q", "X"] and not sgrec.controller.enabled and sum(s.torque for s in sgrec.bus.servo) == 0

        # CLI record / hold / info --home
        for argv in (
            ["record", str(tmp_path / "r28_op1.npz"), "--port", "/dev/fake", "--home", str(home_file), "--seconds", "0.05"],
            ["hold", "index_pip=50", "--port", "/dev/fake", "--home", str(home_file), "--seconds", "0.05"],
            ["info", "--port", "/dev/fake", "--home", str(home_file)],
        ):
            _, sgc, lc, _ = _make_rig(enabled=True, age_ms=90)
            cmdsc = _wrap_bad_first_q(lc)

            class _BadQSer(SerialLink):
                def __init__(self, *_a, **_kw) -> None:
                    pass

                def request(self, line: str, timeout_s=None) -> str:
                    return lc.request(line, timeout_s=timeout_s)

                def close(self) -> None:
                    pass

            monkeypatch.setattr(cli, "SerialLink", _BadQSer)
            with pytest.raises(exc_cls):
                cli.main(argv)
            assert cmdsc == ["Q", "X"], (argv, q_fault, cmdsc)
            assert not sgc.controller.enabled and sgc.controller.reason == "stop" and sum(s.torque for s in sgc.bus.servo) == 0

        # Post-L Q failing after outside E arrived during valid L also disarms via X!
        cp, sgp, lp, gp = _make_rig(enabled=False, homed=True)
        cmdsp: list[str] = []
        orig_p = lp.request
        q_seen = [0]

        def _bad_post_q(line: str, timeout_s=None, _o=orig_p, _sg=sgp, _c=cp, _l=lp, _qs=q_seen, _cmds=cmdsp, _f=q_fault) -> str:
            _cmds.append(line.split()[0])
            if line == "L":
                _sg.handle("E", _c() // 1_000_000)
                _sg.handle("T " + " ".join(["155.0"] * N), _c() // 1_000_000)
                _c.advance_ms(10)
                _l.poll()
            res = _o(line, timeout_s=timeout_s)
            if line == "Q":
                _qs[0] += 1
                if _qs[0] == 2:
                    if _f == "parse":
                        return "OK en=1 reason=none"
                    raise LinkError("reply to 'Q' aborted mid-line")
            return res

        lp.request = _bad_post_q  # type: ignore[method-assign]
        with pytest.raises(exc_cls):
            gp.check(require_home=True, refuse_enabled=True)
        assert cmdsp == ["Q", "L", "Q", "X"], (q_fault, cmdsp)
        assert not sgp.controller.enabled and sgp.controller.reason == "stop" and sum(s.torque for s in sgp.bus.servo) == 0

    # --- 2. NEON-R27-2 & Probe 1B: check(refuse_enabled=True) validates status BEFORE L (cmds == ['Q']) ---
    for case_kind, match_re in (
        ("exec_mode", "execution"),
        ("bad_cap", "cap"),
        ("unhomed", "no home set"),
    ):
        c2, sg2, l2, g2 = _make_rig(
            enabled=False,
            homed=(case_kind != "unhomed"),
            execution_mode=(case_kind == "exec_mode"),
        )
        if case_kind == "bad_cap":
            sg2.controller.cap_ma = 999
        cmds2: list[str] = []
        orig2 = l2.request

        def _spy2(line: str, timeout_s=None, _o=orig2, _sg=sg2, _c=c2, _cmds=cmds2) -> str:
            _cmds.append(line.split()[0])
            if line == "L":
                _sg.handle("E", _c() // 1_000_000)
            return _o(line, timeout_s=timeout_s)

        l2.request = _spy2  # type: ignore[method-assign]
        with pytest.raises(GloveError, match=match_re):
            g2.check(allow_execution=False, require_home=(case_kind == "unhomed"), refuse_enabled=True)
        assert cmds2 == ["Q"] and not sg2.controller.enabled and sum(s.torque for s in sg2.bus.servo) == 0, (case_kind, cmds2)

    # --- 3. CARBON-R27-1 Probes 1A & 1C: outside E arriving between pre-L Q and valid L ---
    # 3A (Probe 1A): direct GloveClient.check(refuse_enabled=True)
    c3a, sg3a, l3a, g3a = _make_rig(enabled=False, homed=True)
    cmds3a: list[str] = []
    orig3a = l3a.request

    def _req3a(line: str, timeout_s=None) -> str:
        cmds3a.append(line.split()[0])
        if line == "L":
            sg3a.handle("E", c3a() // 1_000_000)
            sg3a.handle("T " + " ".join(["155.0"] * N), c3a() // 1_000_000)
            c3a.advance_ms(10)
            l3a.poll()
        return orig3a(line, timeout_s=timeout_s)

    l3a.request = _req3a  # type: ignore[method-assign]
    with pytest.raises(GloveError, match="already enabled"):
        g3a.check(require_home=True, refuse_enabled=True)
    assert cmds3a == ["Q", "L", "Q", "X"]
    assert not sg3a.controller.enabled and sg3a.controller.reason == "stop" and sum(s.torque for s in sg3a.bus.servo) == 0

    # 3B (Probe 1C - Runner.run): outside E between pre-L Q and valid L refuses and runs 0 policy steps!
    c3b, sg3b, l3b, g3b = _make_rig(enabled=False, homed=True)
    orig3b = l3b.request

    def _req3b(line: str, timeout_s=None) -> str:
        if line == "L":
            sg3b.handle("E", c3b() // 1_000_000)
            sg3b.handle("T " + " ".join(["155.0"] * N), c3b() // 1_000_000)
            c3b.advance_ms(10)
            l3b.poll()
        return orig3b(line, timeout_s=timeout_s)

    l3b.request = _req3b  # type: ignore[method-assign]
    pol_calls = [0]
    pol3b = type("Pol", (), {"act": lambda _s, _o: (pol_calls.__setitem__(0, pol_calls[0] + 1), [0.0] * N)[1]})()
    with pytest.raises(GloveError, match="already enabled"):
        Runner(g3b, pol3b, clock=c3b, sleep=lambda _s: (c3b.advance_ms(20), l3b.poll())).run(0.06)
    assert pol_calls[0] == 0 and not sg3b.controller.enabled and sum(s.torque for s in sg3b.bus.servo) == 0

    # 3C (Probe 1C - CLI hold): outside E arrives during hold's pre-E check()'s valid L!
    c3c, sg3c, l3c, _ = _make_rig(enabled=False, homed=False)
    cmds3c: list[str] = []
    l_seen3c = [0]

    class _HoldMidLSer(SerialLink):
        def __init__(self, *_a, **_kw) -> None:
            pass

        def request(self, line: str, timeout_s=None) -> str:
            cmds3c.append(line.split()[0])
            if line == "L":
                l_seen3c[0] += 1
                if l_seen3c[0] == 2:  # hold's second check(), after set_home()
                    sg3c.handle("E", c3c() // 1_000_000)
                    sg3c.handle("T " + " ".join(["155.0"] * N), c3c() // 1_000_000)
                    c3c.advance_ms(10)
                    l3c.poll()
            return l3c.request(line, timeout_s=timeout_s)

        def close(self) -> None:
            pass

    monkeypatch.setattr(cli, "SerialLink", _HoldMidLSer)
    with pytest.raises(GloveError, match="already enabled"):
        cli.main(["hold", "index_pip=50", "--port", "/dev/fake", "--home", str(home_file), "--seconds", "0.05"])
    assert "E" not in cmds3c and cmds3c[-1] == "X"
    assert not sg3c.controller.enabled and sg3c.controller.reason == "stop" and sum(s.torque for s in sg3c.bus.servo) == 0

    # --- 4. CARBON-R27-1 Probes 2A & 2B: bus drop and low-uptime reboot during L caught up front ---
    # 4A (Probe 2A): bus drop during L -> Recorder.record() refuses upfront with h_calls == 0!
    for fail_ticks in (1, 3):
        c4a, sg4a, l4a, g4a = _make_rig(enabled=False, homed=True)
        h_calls4a = [0]
        orig4a = l4a.request

        def _req4a(line: str, timeout_s=None, _o=orig4a, _sg=sg4a, _c=c4a, _l=l4a, _ft=fail_ticks, _hc=h_calls4a) -> str:
            if line == "H":
                _hc[0] += 1
            res = _o(line, timeout_s=timeout_s)
            if line == "L":
                _sg.bus.fail_reads = _ft
                for _ in range(_ft):
                    _c.advance_ms(10)
                    _l.poll()
            return res

        l4a.request = _req4a  # type: ignore[method-assign]
        rec4a = Recorder(g4a, clock=c4a, sleep=lambda _s: (c4a.advance_ms(10), l4a.poll()))
        with pytest.raises(GloveError, match="refusing to record empty joint samples"):
            rec4a.record(0.20)
        assert h_calls4a[0] == 0 and len(rec4a.joint) == 0, fail_ticks

    # 4B (Probe 2B): low-uptime reboot during L (both flip_exec=False and flip_exec=True, both require_home=True and None)
    #    refuses UP FRONT with h_calls == 0 (never runs 100 steps!).
    for flip_exec in (False, True):
        for rec_req_home in (True, None):
            c4b, sg4b, l4b, g4b = _make_rig(enabled=False, homed=True)
            h_calls4b = [0]
            orig4b = l4b.request

            def _req4b(line: str, timeout_s=None, _o=orig4b, _sg=sg4b, _c=c4b, _l=l4b, _fe=flip_exec, _hc=h_calls4b) -> str:
                if line == "H":
                    _hc[0] += 1
                res = _o(line, timeout_s=timeout_s)
                if line == "L":
                    if _fe:
                        _sg.controller.execution = True
                        _sg.controller.cap_ma = P.EXEC_CURRENT_CAP_MA
                    _c.now_ns = 50_000_000
                    _l._last_ms = 50
                    _sg.controller.begin(50)
                return res

            l4b.request = _req4b  # type: ignore[method-assign]
            rec4b = Recorder(g4b, clock=c4b, sleep=lambda _s: (c4b.advance_ms(10), l4b.poll()), require_home=rec_req_home)
            with pytest.raises(GloveError, match="execution" if flip_exec else "no home set"):
                rec4b.record(1.0)
            assert h_calls4b[0] == 0 and len(rec4b.joint) == 0, (flip_exec, rec_req_home)

    # Also verify Bridge(require_home=None) and Runner(require_home=None) catch mid-L reboot on homed SimLink,
    # while explicit check(require_home=False, refuse_enabled=True) honors the opt-out (kills explicit_no_home mutant)!
    for caller in ("bridge", "runner", "check_opt_out"):
        c4c, sg4c, l4c, g4c = _make_rig(enabled=False, homed=True)
        orig4c = l4c.request
        armed4c = [True]

        def _req4c(line: str, timeout_s=None, _o=orig4c, _sg=sg4c, _c=c4c, _l=l4c, _a=armed4c) -> str:
            res = _o(line, timeout_s=timeout_s)
            if line == "L" and _a[0]:
                _a[0] = False
                _sg.controller.begin(_c() // 1_000_000)
            return res

        l4c.request = _req4c  # type: ignore[method-assign]
        if caller == "bridge":
            with pytest.raises(GloveError, match="no home set"):
                Bridge(g4c, Hand1(SimHand1(lambda: c4c() // 1_000_000)), require_home=None).start()
        elif caller == "runner":
            pol4c = type("Pol", (), {"act": lambda _s, _o: [0.0] * N})()
            with pytest.raises(GloveError, match="no home set"):
                Runner(g4c, pol4c, clock=c4c, sleep=lambda _s: c4c.advance_ms(20), require_home=None).run(0.04)
        else:
            st_opt = g4c.check(require_home=False, refuse_enabled=True)
            assert st_opt["homed"] == "0"

    # --- 5. CARBON-R27-1 Probes 4A & 4B: fail-closed _disarm_if_enabled() + DF-6 b"X\n" + en=0 preservation ---
    # 5A (Probe 4A): mid-L outside E + malformed/mismatched L + failing Q inside _disarm_if_enabled() STILL sends X!
    for l_bad, q2_bad, match_re in (
        ("err_unknown", "malformed", "L: ERR unknown command"),
        ("tampered", "linkerr", "joint limits or joint order differ"),
    ):
        c5a, sg5a, l5a, g5a = _make_rig(enabled=False, homed=True)
        cmds5a: list[str] = []
        q_n5a = [0]
        orig5a = l5a.request

        def _req5a(line: str, timeout_s=None, _o=orig5a, _sg=sg5a, _c=c5a, _l=l5a, _cm=cmds5a, _qn=q_n5a, _lb=l_bad, _qb=q2_bad) -> str:
            _cm.append(line.split()[0])
            if line == "L":
                _sg.handle("E", _c() // 1_000_000)
                _sg.handle("T " + " ".join(["155.0"] * N), _c() // 1_000_000)
                _c.advance_ms(10)
                _l.poll()
                res = _o(line, timeout_s=timeout_s)
                return "ERR unknown command" if _lb == "err_unknown" else _tweak_l(res)
            if line == "Q":
                _qn[0] += 1
                if _qn[0] == 2:
                    if _qb == "malformed":
                        return "OK en=1 broken"
                    raise LinkError("no reply to 'Q'")
            return _o(line, timeout_s=timeout_s)

        l5a.request = _req5a  # type: ignore[method-assign]
        with pytest.raises(GloveError, match=match_re):
            g5a.check(require_home=True, refuse_enabled=True)
        assert cmds5a == ["Q", "L", "Q", "X"], (l_bad, q2_bad, cmds5a)
        assert not sg5a.controller.enabled and sg5a.controller.reason == "stop" and sum(s.torque for s in sg5a.bus.servo) == 0

    # 5B (Probe 4B): real SerialLink where L times out behind a slow E -> _disarm_if_enabled() calls stop()
    #    engaging DF-6 so b"X\n" IS written to the raw port even though dirty-TX flush times out!
    raw_writes: list[bytes] = []

    class _SlowEPort:
        def __init__(self, port, baud, timeout=None, write_timeout=None):
            self.timeout = timeout
            self.write_timeout = write_timeout
            self._busy = False
            self._queue: list[bytes] = []

        def reset_input_buffer(self) -> None:
            pass

        def reset_output_buffer(self) -> None:
            raw_writes.append(b"<RESET_OUT>")

        def write(self, data: bytes) -> int:
            raw_writes.append(data)
            if data.startswith(b"\x00\nV ") and not self._busy:
                seq = data[len(b"\x00\nV ") : -1]
                self._queue.append(
                    f"OK glove1 0.1.0 XL330-M077-T worn cap_ma={P.WORN_CURRENT_CAP_MA} ".encode("ascii") + seq + b"\r\n"
                )
            elif data == b"Q\n" and not self._busy:
                self._queue.append(
                    f"OK en=0 reason=boot mode=worn cap_ma={P.WORN_CURRENT_CAP_MA} age_ms=0 bus=ok read_us=0 bus_err=0 homed=1\r\n".encode(
                        "ascii"
                    )
                )
            elif data == b"L\n":
                self._busy = True  # simulate slow outside E blocking device replies from here on
            return len(data)

        def readline(self) -> bytes:
            return self._queue.pop(0) if self._queue else b""

        def close(self) -> None:
            pass

    monkeypatch.setattr(serial, "Serial", _SlowEPort)
    slink = SerialLink("/dev/fake", timeout_s=0.02)
    with pytest.raises(LinkError, match="no reply to 'L'"):
        GloveClient(slink).check(require_home=True, refuse_enabled=True)
    poisons = [i for i, w in enumerate(raw_writes) if w.startswith(b"\x00\nV ")]
    assert len(poisons) >= 3, raw_writes
    # Failed non-X (Q) flush resets output buffer, while final X flush keeps poison queued ahead of X\n (OPUS-R28-1).
    assert b"<RESET_OUT>" in raw_writes[poisons[-2] : poisons[-1]], raw_writes
    p_idx = poisons[-1]
    x_idx = raw_writes.index(b"X\n", p_idx)
    assert b"<RESET_OUT>" not in raw_writes[p_idx:x_idx], raw_writes
    slink.close()

    # 5C: Already-disabled (en=0) controller whose L mismatches with refuse_enabled=True does NOT receive X
    #     (preserves diagnostic reason == 'boot' and pins _disarm_if_enabled's Q check).
    c5c, sg5c, l5c, g5c = _make_rig(enabled=False, homed=True)
    cmds5c: list[str] = []
    orig5c = l5c.request
    l5c.request = lambda ln, timeout_s=None: (  # type: ignore[method-assign]
        cmds5c.append(ln.split()[0]),
        _tweak_l(orig5c(ln, timeout_s=timeout_s)) if ln == "L" else orig5c(ln, timeout_s=timeout_s),
    )[1]
    with pytest.raises(GloveError, match="joint limits or joint order differ"):
        g5c.check(require_home=True, refuse_enabled=True)
    assert cmds5c == ["Q", "L", "Q"] and sg5c.controller.reason == "boot"

    # --- 6. CARBON-R27-4: check(refuse_enabled=False) and CLI info without --home NEVER send X on en=1 ---
    for fault_kind in ("tampered_l", "malformed_l", "malformed_q", "linkerr_q"):
        exc_cls = LinkError if fault_kind == "linkerr_q" else GloveError
        # 6A: Direct glove.check(refuse_enabled=False)
        _, sg6, l6, g6 = _make_rig(enabled=True, homed=True)
        cmds6: list[str] = []
        orig6 = l6.request

        def _req6(line: str, timeout_s=None, _o=orig6, _cm=cmds6, _fk=fault_kind) -> str:
            _cm.append(line.split()[0])
            res = _o(line, timeout_s=timeout_s)
            if line == "L" and _fk == "tampered_l":
                return _tweak_l(res)
            if line == "L" and _fk == "malformed_l":
                return "ERR unknown command"
            if line == "Q" and _fk == "malformed_q":
                return "OK en=1 bad"
            if line == "Q" and _fk == "linkerr_q":
                raise LinkError("no reply to 'Q'")
            return res

        l6.request = _req6  # type: ignore[method-assign]
        with pytest.raises(exc_cls):
            g6.check(refuse_enabled=False)
        assert "X" not in cmds6 and sg6.controller.enabled and sum(s.torque for s in sg6.bus.servo) == N, (fault_kind, cmds6)

        # 6B: CLI info --port /dev/fake (WITHOUT --home)
        _, sg6c, l6c, _ = _make_rig(enabled=True, homed=True)
        cmds6c: list[str] = []
        orig6c = l6c.request

        class _InfoROSer(SerialLink):
            def __init__(self, *_a, **_kw) -> None:
                pass

            def request(self, line: str, timeout_s=None) -> str:
                cmds6c.append(line.split()[0])
                res = orig6c(line, timeout_s=timeout_s)
                if line == "L" and fault_kind == "tampered_l":
                    return _tweak_l(res)
                if line == "L" and fault_kind == "malformed_l":
                    return "ERR unknown command"
                if line == "Q" and fault_kind == "malformed_q":
                    return "OK en=1 bad"
                if line == "Q" and fault_kind == "linkerr_q":
                    raise LinkError("no reply to 'Q'")
                return res

            def close(self) -> None:
                pass

        monkeypatch.setattr(cli, "SerialLink", _InfoROSer)
        with pytest.raises(exc_cls):
            cli.main(["info", "--port", "/dev/fake"])
        assert "X" not in cmds6c and sg6c.controller.enabled and sum(s.torque for s in sg6c.bus.servo) == N, (fault_kind, cmds6c)

    # --- 7. OPUS-R27-2 (M11): CLI hold controller reset between set_home() Z and pre-E check ---
    c7, sg7, l7, _ = _make_rig(enabled=False, homed=False)
    sent7: list[str] = []
    peak_torque7 = [0]

    class _M11Ser(SerialLink):
        def __init__(self, *_a, **_kw) -> None:
            pass

        def request(self, line: str, timeout_s=None) -> str:
            sent7.append(line.split()[0])
            res = l7.request(line, timeout_s=timeout_s)
            peak_torque7[0] = max(peak_torque7[0], sum(s.torque for s in sg7.bus.servo))
            if line.startswith("Z "):
                sg7.controller.begin(c7() // 1_000_000)  # reset right after set_home() drops home before hold's check()!
            return res

        def close(self) -> None:
            pass

    monkeypatch.setattr(cli, "SerialLink", _M11Ser)
    with pytest.raises(GloveError, match="no home set"):
        cli.main(["hold", "index_pip=50", "--home", str(home_file), "--port", "/dev/fake", "--seconds", "0.05"])
    assert "E" not in sent7 and peak_torque7[0] == 0 and not sg7.controller.enabled, (sent7, peak_torque7[0])


def test_r28_carbon2_hand1_entry_and_malformed_q_disarm(monkeypatch):
    """CARBON-R27-2:
    1. Bridge.start() disarms an already-enabled hand1 via X at entry BEFORE hand1.limits(), glove bus checks,
       or curled-hand checks can fail and leave hand1 energized.
    2. Hand1.check_disabled() and Hand1._disarm_if_enabled() fail closed by sending X (including SerialLink DF-6
       b'X\\n' FIFO write) when Q is malformed, has != 18 joints, or raises LinkError.
    3. Mid-handshake outside E on hand1 during hand1.limits() is disarmed on both limits() exception and limits()
       mismatch (including when _disarm_if_enabled()'s Q fails), and outside E during glove pose read is caught
       by the retained pre-P hand1.check_disabled() before P is sent."""
    import serial

    from app.link import HOME_COUNTS, GloveClient, LinkError, ManualClock, SerialLink, SimLink
    from app.mapping import HAND1, HAND1_NAMES
    from app.sim import SimGlove
    from app.teleop import Bridge, Hand1, SimHand1

    def _make_bridge_rig(*, operator=None, bus_down: bool = False, hand1_enabled: bool = True):
        clock = ManualClock(5_000_000_000)
        sg = SimGlove(operator)
        link = SimLink(sg, clock)
        glove = GloveClient(link, clock)
        glove.set_home([HOME_COUNTS] * N)
        clock.advance_ms(20)
        link.poll()
        if bus_down:
            sg.bus.power = False
            for _ in range(3):
                clock.advance_ms(10)
                link.poll()
        h1 = SimHand1(lambda: clock() // 1_000_000)
        if hand1_enabled:
            h1.request("P " + " ".join(["0.00"] * len(HAND1_NAMES)))
            h1.request("E")
            assert h1.enabled
        h1_cmds: list[str] = []
        orig_h1 = h1.request

        def _spy_h1(line: str) -> str:
            h1_cmds.append(line.split()[0])
            return orig_h1(line)

        h1.request = _spy_h1
        return clock, sg, link, glove, h1, h1_cmds, orig_h1

    # 1. en=1 hand1 disarmed via X on curled hand, mismatched hand1.limits(), and glove bus down!
    for case in ("curled_hand", "bad_hand1_limits", "glove_bus_down"):
        op = (lambda _t: {"index_mcp": 70.0, "index_pip": 60.0}) if case == "curled_hand" else None
        _, sg, _, glove, h1, h1_cmds, _ = _make_bridge_rig(operator=op, bus_down=(case == "glove_bus_down"), hand1_enabled=True)
        if case == "bad_hand1_limits":
            h1.limits = dict(HAND1, index_mcp_flex=("J02", 0.0, 80.0))
        with pytest.raises(GloveError, match="hand1 is already enabled"):
            Bridge(glove, Hand1(h1), allow_curled=False).start()
        assert h1_cmds == ["Q", "X"] and not h1.enabled and h1.reason == "host", (case, h1_cmds)
        assert not sg.controller.enabled and sum(s.torque for s in sg.bus.servo) == 0

    # 2A. en=1 hand1 with non-18-joint table (17 joints) -> Q fails parsing, fail-closed X STILL disarms hand1!
    _, sg2a, _, g2a, h1_2a, h1_cmds2a, orig_2a = _make_bridge_rig(hand1_enabled=True)
    seventeen = dict(list(HAND1.items())[:-1])
    h1_2a.limits = seventeen  # SimHand1 Q now emits 17 targets | 17 estimates while enabled!
    dirty2a = [0]
    h1_2a.mark_dirty = lambda: dirty2a.__setitem__(0, dirty2a[0] + 1)  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="hand1 Q: malformed reply"):
        Bridge(g2a, Hand1(h1_2a)).start()
    assert h1_cmds2a == ["Q", "X"] and not h1_2a.enabled and h1_2a.reason == "host" and dirty2a[0] == 1
    assert not sg2a.controller.enabled

    # 2B. Direct Hand1.check_disabled() with LinkError on Q over SerialLink engages DF-6 b"X\n" write!
    raw_h1_writes: list[bytes] = []

    class _StalledHand1Port:
        def __init__(self, port, baud, timeout=None, write_timeout=None):
            self.timeout = timeout
            self.write_timeout = write_timeout
            self._queue: list[bytes] = []
            self._stalled = False

        def reset_input_buffer(self) -> None:
            pass

        def reset_output_buffer(self) -> None:
            raw_h1_writes.append(b"<RESET_OUT>")

        def write(self, data: bytes) -> int:
            raw_h1_writes.append(data)
            if data.startswith(b"\x00\nV ") and not self._stalled:
                seq = data[len(b"\x00\nV ") : -1]
                self._queue.append(b"V hand1 0.1.0 " + seq + b"\r\n")
            elif data == b"Q\n":
                self._stalled = True  # Q gets no reply -> LinkError -> check_disabled() calls stop() -> DF-6 b"X\n"
            return len(data)

        def readline(self) -> bytes:
            return self._queue.pop(0) if self._queue else b""

        def close(self) -> None:
            pass

    monkeypatch.setattr(serial, "Serial", _StalledHand1Port)
    h1_ser = SerialLink("/dev/fake_h1", 115200, timeout_s=0.02)
    with pytest.raises(LinkError, match="no reply to 'Q'"):
        Hand1(h1_ser).check_disabled()
    p_h1 = max(i for i, w in enumerate(raw_h1_writes) if w.startswith(b"\x00\nV "))
    x_h1 = raw_h1_writes.index(b"X\n", p_h1)
    assert b"<RESET_OUT>" not in raw_h1_writes[p_h1:x_h1], raw_h1_writes
    h1_ser.close()

    # 3. Mid-handshake outside E on hand1 during hand1.limits() (limits exception, limits mismatch, and failing disarm Q)!
    for l_fault in ("exc", "mismatch", "exc_and_bad_q"):
        _, sg3, _, g3, h1_3, h1_cmds3, orig_3 = _make_bridge_rig(hand1_enabled=False)
        if l_fault == "mismatch":
            h1_3.limits = dict(HAND1, index_mcp_flex=("J02", 0.0, 80.0))
        q_count3 = [0]

        def _req3(line: str, _orig=orig_3, _h1=h1_3, _cmds=h1_cmds3, _lf=l_fault, _qc=q_count3) -> str:
            _cmds.append(line.split()[0])
            if line == "L":
                _orig("P " + " ".join(["0.00"] * len(HAND1_NAMES)))
                _orig("E")
                assert _h1.enabled
                if _lf in ("exc", "exc_and_bad_q"):
                    return "ERR bad L"
                return _orig(line)
            if line == "Q":
                _qc[0] += 1
                if _lf == "exc_and_bad_q" and _qc[0] == 2:
                    return "Q 1 none 0 truncated"
            return _orig(line)

        h1_3.request = _req3
        with pytest.raises(RuntimeError):
            Bridge(g3, Hand1(h1_3)).start()
        assert h1_cmds3 == ["Q", "L", "Q", "X"], (l_fault, h1_cmds3)
        assert not h1_3.enabled and h1_3.reason == "host" and not sg3.controller.enabled

    # 4. Retained pre-P hand1.check_disabled(): outside E arrives on hand1 during glove.heartbeat() ->
    #    refused & disarmed via X BEFORE P is ever sent!
    _, sg4, l4, g4, h1_4, h1_cmds4, orig_4 = _make_bridge_rig(operator=lambda _t: {"index_mcp": 10.0}, hand1_enabled=False)
    orig_l4 = l4.request

    def _enable_h1_during_hb(line: str, timeout_s=None) -> str:
        res = orig_l4(line, timeout_s=timeout_s)
        if line == "H":
            orig_4("P " + " ".join(["0.00"] * len(HAND1_NAMES)))
            orig_4("E")
            assert h1_4.enabled
        return res

    l4.request = _enable_h1_during_hb  # type: ignore[method-assign]
    with pytest.raises(GloveError, match="hand1 is already enabled"):
        Bridge(g4, Hand1(h1_4)).start()
    assert h1_cmds4 == ["Q", "L", "Q", "X"] and "P" not in h1_cmds4
    assert not h1_4.enabled and h1_4.reason == "host" and h1_4.goal["index_mcp_flex"] == 0.0
    assert not sg4.controller.enabled


def test_r28_carbon3_recorder_never_homed_clock_jump_and_post_loop_saw_homed_latch():
    """CARBON-R27-3:
    1. clock_jump on a never-homed Recorder (_saw_homed=False, _record_require_homed=False) raises 'no home set'
       (NOT 'home lost') on both fresh and stale sample_joints().
    2. Post-loop q_tail, q_fresh, and q_poll all latch _saw_homed = True when homed == '1' is observed."""
    from app.link import HOME_COUNTS, GloveClient, ManualClock, SimLink
    from app.recorder import Recorder
    from app.sim import SimGlove

    # 1. clock_jump on a never-homed Recorder raises 'no home set' (NOT 'home lost') on fresh AND stale ticks!
    for stale_second in (False, True):
        h1 = ManualClock(1_000_000_000)
        c1 = ManualClock(1_000_000_000)
        sg1 = SimGlove(None)
        l1 = SimLink(sg1, c1)
        g1 = GloveClient(l1, h1)
        rec1 = Recorder(g1, clock=h1, require_home=False)
        rec1.sample_joints()  # unhomed baseline sample: _saw_homed stays False
        assert rec1._saw_homed is False and len(rec1.joint) == 1
        # Host clock skews +250 ms while controller advances 10 ms -> clock_jump == True on never-homed controller.
        h1.advance_ms(250)
        if stale_second:
            sg1.bus.fail_reads = 1
        c1.advance_ms(10)
        l1.poll()
        rec1.require_home = True
        with pytest.raises(GloveError) as exc_info:
            rec1.sample_joints()
        assert "no home set" in str(exc_info.value) and "home lost" not in str(exc_info.value), (stale_second, exc_info.value)
        assert len(rec1.joint) == 1

    # 2A. q_tail _saw_homed latch: (i) bus=ok latches _saw_homed=True for subsequent calls;
    #     (ii) bus=down at q_tail latches _saw_homed=True so a reset during tail settle raises 'home lost'!
    # (i) bus=ok at q_tail
    h2a = ManualClock(1_000_000_000)
    c2a = ManualClock(1_000_000_000)
    sg2a = SimGlove(None)
    l2a = SimLink(sg2a, c2a)
    g2a = GloveClient(l2a, h2a)
    orig2a = l2a.request
    q2a = [0]

    def _req2a(line: str, timeout_s=None) -> str:
        if line == "Q":
            q2a[0] += 1
            if q2a[0] == 3:  # q_tail (after check()'s 2 Q calls)
                sg2a.handle("Z " + " ".join([str(HOME_COUNTS)] * N), c2a() // 1_000_000)
        return orig2a(line, timeout_s=timeout_s)

    l2a.request = _req2a  # type: ignore[method-assign]
    rec2a = Recorder(g2a, clock=h2a, sleep=lambda _s: (h2a.advance_ms(10), c2a.advance_ms(10), l2a.poll()), require_home=False)
    rec2a.record(0.01)
    assert rec2a._saw_homed is True and len(rec2a.joint) == 1
    l2a.request = orig2a  # type: ignore[method-assign]
    c2a.now_ns = 50_000_000
    l2a._last_ms = 50
    sg2a.controller.begin(50)
    h2a.advance_ms(10)
    with pytest.raises(GloveError, match="home lost"):
        rec2a.sample_joints()

    # (ii) bus=down at q_tail latches _saw_homed -> reset before poll 0 raises 'home lost' & rolls back _saw_homed=False
    h2b = ManualClock(1_000_000_000)
    c2b = ManualClock(1_000_000_000)
    sg2b = SimGlove(None)
    l2b = SimLink(sg2b, c2b)
    g2b = GloveClient(l2b, h2b)
    orig2b = l2b.request
    q2b = [0]

    def _req2b(line: str, timeout_s=None) -> str:
        if line == "Q":
            q2b[0] += 1
            if q2b[0] == 3:  # q_tail sees homed=1 & bus_err=1
                sg2b.handle("Z " + " ".join([str(HOME_COUNTS)] * N), c2b() // 1_000_000)
                sg2b.bus.fail_reads = 1
                c2b.advance_ms(10)
                l2b.poll()
            elif q2b[0] == 4:  # tail poll 0 resets controller -> must catch home lost!
                sg2b.controller.begin(c2b() // 1_000_000)
        return orig2b(line, timeout_s=timeout_s)

    l2b.request = _req2b  # type: ignore[method-assign]
    rec2b = Recorder(g2b, clock=h2b, sleep=lambda _s: (h2b.advance_ms(10), c2b.advance_ms(10), l2b.poll()), require_home=False)
    with pytest.raises(GloveError, match="controller reset during recording"):
        rec2b.record(0.01)
    assert len(rec2b.joint) == 0 and rec2b._saw_homed is False

    # 2B. q_fresh _saw_homed latch: unhomed through q_tail (bus_err=1), bus recovers before poll 0 H (no q_poll!),
    #     then homed right before q_fresh -> ONLY q_fresh can latch _saw_homed=True!
    h3 = ManualClock(1_000_000_000)
    c3 = ManualClock(1_000_000_000)
    sg3 = SimGlove(None)
    l3 = SimLink(sg3, c3)
    g3 = GloveClient(l3, h3)
    orig3 = l3.request
    h_n3 = [0]
    q3 = [0]

    def _req3(line: str, timeout_s=None) -> str:
        if line == "H":
            h_n3[0] += 1
            if h_n3[0] == 2:  # poll 0 H: recover bus before H so s.fresh is True (skips q_poll, enters q_fresh!)
                c3.advance_ms(10)
                l3.poll()
        elif line == "Q":
            q3[0] += 1
            if q3[0] == 4:  # q_fresh (Q #1/#2 = check, Q #3 = q_tail, Q #4 = q_fresh)
                sg3.handle("Z " + " ".join([str(HOME_COUNTS)] * N), c3() // 1_000_000)
        return orig3(line, timeout_s=timeout_s)

    l3.request = _req3  # type: ignore[method-assign]
    sl3 = [0]

    def _sleep3(_sec: float) -> None:
        sl3[0] += 1
        h3.advance_ms(10)
        c3.advance_ms(10)
        if sl3[0] == 1:
            sg3.bus.fail_reads = 1  # q_tail sees bus_err=1 (still unhomed!)
        l3.poll()

    rec3 = Recorder(g3, clock=h3, sleep=_sleep3, require_home=False)
    rec3.record(0.01)
    assert rec3._saw_homed is True and len(rec3.joint) == 1 and q3[0] == 4

    # 2C. q_poll _saw_homed latch: unhomed through q_tail (bus_err=1), homed before poll 0's stale q_poll ->
    #     (i) recovers -> latches _saw_homed=True; (ii) stays stale then resets before poll 1 -> raises 'home lost'!
    for reset_before_poll1 in (False, True):
        h4 = ManualClock(1_000_000_000)
        c4 = ManualClock(1_000_000_000)
        sg4 = SimGlove(None)
        l4 = SimLink(sg4, c4)
        g4 = GloveClient(l4, h4)
        orig4 = l4.request
        h_n4 = [0]
        q_n4 = [0]

        def _req4(
            line: str,
            timeout_s=None,
            _o=orig4,
            _sg=sg4,
            _c=c4,
            _l=l4,
            _hn=h_n4,
            _qn=q_n4,
            _rbp1=reset_before_poll1,
        ) -> str:
            if line == "H":
                _hn[0] += 1
                if _hn[0] == 2:  # poll 0 H: stale (bus_err=1)
                    _sg.bus.fail_reads = 1
                    _c.advance_ms(10)
                    _l.poll()
                    res = _o(line, timeout_s=timeout_s)
                    # Externally home right before q_poll!
                    _sg.handle("Z " + " ".join([str(HOME_COUNTS)] * N), _c() // 1_000_000)
                    if not _rbp1:
                        _c.advance_ms(10)
                        _l.poll()  # recover bus so q_poll sees bus=ok & homed=1
                    return res
                if _hn[0] == 3 and _rbp1:  # poll 1 H: controller resets before poll 1 -> q_fresh must catch home lost!
                    _sg.controller.begin(_c() // 1_000_000)
                    _c.advance_ms(10)
                    _l.poll()
            if line == "Q":
                _qn[0] += 1
            return _o(line, timeout_s=timeout_s)

        l4.request = _req4  # type: ignore[method-assign]
        sl4 = [0]

        def _sleep4(_sec: float, _h=h4, _c=c4, _l=l4, _sg=sg4, _sl=sl4) -> None:
            _sl[0] += 1
            _h.advance_ms(10)
            _c.advance_ms(10)
            if _sl[0] == 1:
                _sg.bus.fail_reads = 1  # q_tail sees bus_err=1 while still unhomed!
            _l.poll()

        rec4 = Recorder(g4, clock=h4, sleep=_sleep4, require_home=False)
        if reset_before_poll1:
            with pytest.raises(GloveError, match="controller reset during recording"):
                rec4.record(0.01)
            assert len(rec4.joint) == 0 and rec4._saw_homed is False
        else:
            rec4.record(0.01)
            assert rec4._saw_homed is True and len(rec4.joint) == 1


# --- Round 29 (NEON-R28-1, NEON-R28-2, OPUS-R28-1): Bridge mid-handshake fail-closed & homed latch,
#     GloveClient.check_disabled / set_home fail-closed disarm, DF-6 poison preservation ---
def test_r29_neon1_bridge_start_mid_handshake_fail_closed_and_homed_latch(monkeypatch):
    """NEON-R28-1:
    1. Bridge.start() fails closed (sending X immediately) when post-limits Q, heartbeat H, hand1.command P,
       or post-P pre_en Q raises LinkError or returns a malformed reply while the device is enabled.
    2. Over real SerialLink behind a slow outside E, all 4 stages engage DF-6 (poison precedes b'X\\n' with
       no b'<RESET_OUT>' in between).
    3. Mid-handshake homed=='1' observed at post-limits Q or post-P pre_en Q latches into req_home unless
       require_home is explicitly False."""
    import serial

    from app.link import HOME_COUNTS, GloveClient, LinkError, ManualClock, SerialLink, SimLink
    from app.mapping import HAND1, HAND1_NAMES
    from app.sim import SimGlove
    from app.teleop import Bridge, Hand1, SimHand1

    def _make_rig(*, homed: bool = True):
        clock = ManualClock(5_000_000_000)
        sg = SimGlove(None)
        link = SimLink(sg, clock)
        glove = GloveClient(link, clock)
        if homed:
            glove.set_home([HOME_COUNTS] * N)
        clock.advance_ms(20)
        link.poll()
        h1 = SimHand1(lambda: clock() // 1_000_000)
        return clock, sg, link, glove, h1

    # 1A. Glove mid-handshake Q (post-limits), H (heartbeat), and Q (pre_en) fail closed on LinkError & malformed reply.
    for stage in ("post_limits_q", "heartbeat_h", "pre_en_q"):
        for fault in ("linkerr", "malformed"):
            clock, sg, link, glove, h1 = _make_rig(homed=True)
            g_cmds: list[str] = []
            q_seen = [0]
            orig_g = link.request

            def _g_req(
                line: str,
                timeout_s=None,
                _o=orig_g,
                _sg=sg,
                _c=clock,
                _l=link,
                _gc=g_cmds,
                _qs=q_seen,
                _st=stage,
                _ft=fault,
            ) -> str:
                cmd = line.split()[0]
                _gc.append(cmd)
                if cmd == "Q":
                    _qs[0] += 1
                    trigger = (_st == "post_limits_q" and _qs[0] == 3) or (_st == "pre_en_q" and _qs[0] == 4)
                    if trigger:
                        _sg.handle("E", _c() // 1_000_000)
                        _sg.handle("T " + " ".join(["155.0"] * N), _c() // 1_000_000)
                        _c.advance_ms(10)
                        _l.poll()
                        if _ft == "linkerr":
                            raise LinkError("reply to 'Q' aborted mid-line")
                        return "OK en=1 broken"
                if cmd == "H" and _st == "heartbeat_h":
                    _sg.handle("E", _c() // 1_000_000)
                    _sg.handle("T " + " ".join(["155.0"] * N), _c() // 1_000_000)
                    _c.advance_ms(10)
                    _l.poll()
                    _o(line, timeout_s=timeout_s)  # firmware accepted H (refreshed 100 ms timer) before reply broke
                    if _ft == "linkerr":
                        raise LinkError("reply to 'H' aborted mid-line")
                    return "S 10 1 1 malformed"
                return _o(line, timeout_s=timeout_s)

            link.request = _g_req  # type: ignore[method-assign]
            exc_cls = LinkError if fault == "linkerr" else GloveError
            with pytest.raises(exc_cls):
                Bridge(glove, Hand1(h1)).start()
            assert g_cmds[-1] == "X", (stage, fault, g_cmds)
            assert not sg.controller.enabled and sg.controller.reason == "stop"
            assert sum(s.torque for s in sg.bus.servo) == 0 and not h1.enabled

    # 1A-bis. Valid S reply with enabled=True on heartbeat H (even with a curled hand) disarms immediately via X!
    clock_he, sg_he, link_he, glove_he, h1_he = _make_rig(homed=True)
    sg_he.operator = lambda _t: {"index_mcp": 70.0, "index_pip": 60.0}
    he_cmds: list[str] = []
    orig_he = link_he.request

    def _he_req(line: str, timeout_s=None) -> str:
        he_cmds.append(line.split()[0])
        if line == "H":
            sg_he.handle("E", clock_he() // 1_000_000)
            sg_he.handle("T " + " ".join(["155.0"] * N), clock_he() // 1_000_000)
            clock_he.advance_ms(10)
            link_he.poll()
        return orig_he(line, timeout_s=timeout_s)

    link_he.request = _he_req  # type: ignore[method-assign]
    with pytest.raises(GloveError, match="already enabled"):
        Bridge(glove_he, Hand1(h1_he), allow_curled=False).start()
    assert he_cmds[-2:] == ["H", "X"] and not sg_he.controller.enabled and sg_he.controller.reason == "stop"
    assert sum(s.torque for s in sg_he.bus.servo) == 0 and not h1_he.enabled

    # 1B. hand1.command(goals) fail-closed disarm via _disarm_if_enabled() on LinkError, malformed P, and failing Q;
    #     plus disabled contrast preserving hand1.reason == 'boot'.
    for p_case in ("en1_linkerr", "en1_malformed", "en1_and_bad_q", "en0_malformed"):
        clock, sg, _, glove, h1 = _make_rig(homed=True)
        h1_cmds: list[str] = []
        h1_q = [0]
        orig_h1 = h1.request

        def _h1_req(line: str, _o=orig_h1, _hc=h1_cmds, _hq=h1_q, _pc=p_case) -> str:
            cmd = line.split()[0]
            _hc.append(cmd)
            if cmd == "P":
                if _pc.startswith("en1"):
                    _o("P " + " ".join(["0.00"] * len(HAND1_NAMES)))
                    _o("E")
                    _o(line)  # P refreshes hand1's 300 ms timer before reply fails
                if _pc == "en1_linkerr":
                    raise LinkError("reply to 'P' aborted mid-line")
                return "OK P clamped=bad"
            if cmd == "Q":
                _hq[0] += 1
                if _pc == "en1_and_bad_q" and _hq[0] == 3:
                    raise LinkError("no reply to 'Q'")
            return _o(line)

        h1.request = _h1_req
        exc_cls = LinkError if p_case == "en1_linkerr" else RuntimeError
        with pytest.raises(exc_cls):
            Bridge(glove, Hand1(h1)).start()
        if p_case.startswith("en1"):
            assert h1_cmds == ["Q", "L", "Q", "P", "Q", "X"], (p_case, h1_cmds)
            assert not h1.enabled and h1.reason == "host"
        else:
            assert h1_cmds == ["Q", "L", "Q", "P", "Q"], (p_case, h1_cmds)
            assert not h1.enabled and h1.reason == "boot"
        assert not sg.controller.enabled

    # 2. Real SerialLink DF-6 behind a slow E on all 4 stages (poison precedes b"X\n" with no b"<RESET_OUT>" between).
    good_g_l = ("OK " + " ".join(f"{j.name}={j.lo:.2f}:{j.hi:.2f}" for j in P.JOINTS) + "\r\n").encode("ascii")
    good_g_q = (
        f"OK en=0 reason=boot mode=worn cap_ma={P.WORN_CURRENT_CAP_MA} age_ms=0 bus=ok read_us=0 bus_err=0 homed=1\r\n"
    ).encode("ascii")
    good_g_h = ("S 10 0 1 " + " ".join(["0.00"] * N) + " " + " ".join(["0"] * N) + "\r\n").encode("ascii")
    good_h1_l = (
        "L" + ";".join(f" {code} {name} {lo:.2f} {hi:.2f} 0.00" for name, (code, lo, hi) in HAND1.items()) + "\r\n"
    ).encode("ascii")
    good_h1_q = ("Q 0 boot 0 " + " ".join(["0.00"] * len(HAND1_NAMES)) + " | " + " ".join(["0.00"] * len(HAND1_NAMES)) + "\r\n").encode("ascii")

    for stage in ("post_limits_q", "heartbeat_h", "hand1_command_p", "pre_en_q"):
        raw_writes: list[bytes] = []

        class _SlowStagePort:
            def __init__(self, port, baud, timeout=None, write_timeout=None, _st=stage, _rw=raw_writes):
                self.timeout = timeout
                self.write_timeout = write_timeout
                self._is_h1 = port == "/dev/h1"
                self._st = _st
                self._rw = _rw
                self._busy = False
                self._q_n = 0
                self._queue: list[bytes] = []

            def reset_input_buffer(self) -> None:
                pass

            def reset_output_buffer(self) -> None:
                if (self._is_h1 and self._st == "hand1_command_p") or (not self._is_h1 and self._st != "hand1_command_p"):
                    self._rw.append(b"<RESET_OUT>")

            def write(self, data: bytes) -> int:
                track = (self._is_h1 and self._st == "hand1_command_p") or (not self._is_h1 and self._st != "hand1_command_p")
                if track:
                    self._rw.append(data)
                if self._busy:
                    return len(data)
                if data.startswith(b"\x00\nV "):
                    seq = data[len(b"\x00\nV ") : -1]
                    if self._is_h1:
                        self._queue.append(b"V hand1 0.1.0 " + seq + b"\r\n")
                    else:
                        self._queue.append(
                            f"OK glove1 0.1.0 XL330-M077-T worn cap_ma={P.WORN_CURRENT_CAP_MA} ".encode("ascii") + seq + b"\r\n"
                        )
                elif self._is_h1:
                    if data == b"Q\n":
                        self._queue.append(good_h1_q)
                    elif data == b"L\n":
                        self._queue.append(good_h1_l)
                    elif data.startswith(b"P "):
                        if self._st == "hand1_command_p":
                            self._busy = True
                        else:
                            self._queue.append(b"OK P clamped=0\r\n")
                else:
                    if data == b"L\n":
                        self._queue.append(good_g_l)
                    elif data == b"Q\n":
                        self._q_n += 1
                        if (self._st == "post_limits_q" and self._q_n == 3) or (self._st == "pre_en_q" and self._q_n == 4):
                            self._busy = True
                        else:
                            self._queue.append(good_g_q)
                    elif data == b"H\n":
                        if self._st == "heartbeat_h":
                            self._busy = True
                        else:
                            self._queue.append(good_g_h)
                return len(data)

            def readline(self) -> bytes:
                return self._queue.pop(0) if self._queue else b""

            def close(self) -> None:
                pass

        monkeypatch.setattr(serial, "Serial", _SlowStagePort)
        g_ser = SerialLink("/dev/glove", timeout_s=0.02)
        h1_ser = SerialLink("/dev/h1", 115200, timeout_s=0.02)
        try:
            with pytest.raises(LinkError):
                Bridge(GloveClient(g_ser), Hand1(h1_ser)).start()
        finally:
            g_ser.close()
            h1_ser.close()
        p_idx = max(i for i, w in enumerate(raw_writes) if w.startswith(b"\x00\nV "))
        x_idx = raw_writes.index(b"X\n", p_idx)
        assert b"<RESET_OUT>" not in raw_writes[p_idx:x_idx], (stage, raw_writes)

    # 3. Mid-handshake homed=='1' latching at post-limits Q (status) and post-P Q (pre_en), plus require_home=False contrast.
    for latch_site in ("status", "pre_en"):
        for req_home_opt in (None, False):
            clock, sg, link, glove, h1 = _make_rig(homed=False)
            g_cmds3: list[str] = []
            orig_g3 = link.request
            orig_h1_3 = h1.request

            def _h1_hook(line: str, _o=orig_h1_3, _sg=sg, _c=clock, _ls=latch_site) -> str:
                res = _o(line)
                if _ls == "status":
                    if line == "L":
                        _sg.handle("Z " + " ".join([str(HOME_COUNTS)] * N), _c() // 1_000_000)
                    elif line.startswith("P "):
                        _sg.controller.begin(_c() // 1_000_000)
                elif _ls == "pre_en" and line.startswith("P "):
                    _sg.handle("Z " + " ".join([str(HOME_COUNTS)] * N), _c() // 1_000_000)
                return res

            def _g_hook(line: str, timeout_s=None, _o=orig_g3, _sg=sg, _c=clock, _gc=g_cmds3, _ls=latch_site) -> str:
                _gc.append(line.split()[0])
                if _ls == "pre_en" and line == "E":
                    _sg.controller.begin(_c() // 1_000_000)
                return _o(line, timeout_s=timeout_s)

            h1.request = _h1_hook
            link.request = _g_hook  # type: ignore[method-assign]
            bridge = Bridge(glove, Hand1(h1), require_home=req_home_opt)
            if req_home_opt is None:
                with pytest.raises(GloveError, match="no home set"):
                    bridge.start()
                assert not sg.controller.enabled and sum(s.torque for s in sg.bus.servo) == 0 and not h1.enabled
                if latch_site == "status":
                    assert "E" not in g_cmds3
                else:
                    assert g_cmds3[-1] == "X"
            else:
                bridge.start()
                assert sg.controller.enabled and h1.enabled
                bridge.stop()


def test_r29_neon2_set_home_fail_closed_disarm_and_err_home_readonly(monkeypatch):
    """NEON-R28-2:
    1. set_home() on an en=1 glove disarms directly via ['Z', 'X'] on 'ERR release the joints first (X)'.
    2. LinkError, truncated/corrupt ERR, truncated/corrupt OK counts, and echo mismatch (marking dirty before
       disarm!) on an en=1 glove all disarm fail-closed via _disarm_if_enabled() (including when Q also fails
       and over real SerialLink DF-6 behind a slow E).
    3. Disabled-state 'ERR home...' replies stay strictly read-only (cmds == ['Z'], preserving reason), and
       corrupt replies on an en=0 glove preserve reason via _disarm_if_enabled() seeing en=='0'."""
    import serial

    from app.link import HOME_COUNTS, GloveClient, LinkError, ManualClock, SerialLink, SimLink
    from app.sim import SimGlove

    def _make_rig(*, enabled: bool):
        clock = ManualClock(5_000_000_000)
        sg = SimGlove(None)
        link = SimLink(sg, clock)
        glove = GloveClient(link, clock)
        if enabled:
            sg.handle("E", clock() // 1_000_000)
            sg.handle("T " + " ".join(["155.0"] * N), clock() // 1_000_000)
            clock.advance_ms(10)
            link.poll()
            assert sg.controller.enabled and sum(s.torque for s in sg.bus.servo) == N
        return clock, sg, link, glove

    # 1. Exact 'ERR release the joints first (X)' disarms directly with ['Z', 'X'] (no extra Q round-trip).
    for counts in (None, [HOME_COUNTS] * N):
        _, sg1, l1, g1 = _make_rig(enabled=True)
        cmds1: list[str] = []
        orig1 = l1.request
        l1.request = lambda ln, timeout_s=None, _o=orig1, _c=cmds1: (_c.append(ln.split()[0]), _o(ln, timeout_s=timeout_s))[1]  # type: ignore[method-assign]
        with pytest.raises(GloveError, match="release the joints first"):
            g1.set_home() if counts is None else g1.set_home(counts)
        assert cmds1 == ["Z", "X"], (counts, cmds1)
        assert not sg1.controller.enabled and sg1.controller.reason == "stop" and sum(s.torque for s in sg1.bus.servo) == 0

    # 2. LinkError, truncated ERR, unexpected ERR, truncated OK counts, and echo mismatch on en=1 all disarm!
    for case in (
        "linkerr",
        "linkerr_bad_q",
        "trunc_err",
        "unknown_err",
        "trunc_ok",
        "echo_mismatch",
    ):
        _, sg2, l2, g2 = _make_rig(enabled=True)
        events2: list[str] = []
        orig2 = l2.request
        orig_dirty = l2.mark_dirty

        def _mark_dirty(_e=events2, _od=orig_dirty) -> None:
            _e.append("DIRTY")
            _od()

        def _req2(line: str, timeout_s=None, _o=orig2, _e=events2, _cs=case) -> str:
            cmd = line.split()[0]
            _e.append(cmd)
            if cmd == "Z":
                if _cs in ("linkerr", "linkerr_bad_q"):
                    raise LinkError("reply to 'Z' aborted mid-line")
                if _cs == "trunc_err":
                    return "ERR release the"
                if _cs == "unknown_err":
                    return "ERR unknown command"
                if _cs == "trunc_ok":
                    return "OK 2048 2048"
                if _cs == "echo_mismatch":
                    return "OK " + " ".join([str(HOME_COUNTS + 1)] * N)
            if cmd == "Q" and _cs == "linkerr_bad_q":
                raise LinkError("no reply to 'Q'")
            return _o(line, timeout_s=timeout_s)

        l2.mark_dirty = _mark_dirty  # type: ignore[method-assign]
        l2.request = _req2  # type: ignore[method-assign]
        exc_cls = LinkError if case.startswith("linkerr") else GloveError
        with pytest.raises(exc_cls):
            g2.set_home([HOME_COUNTS] * N) if case == "echo_mismatch" else g2.set_home()
        assert not sg2.controller.enabled and sg2.controller.reason == "stop", (case, events2)
        assert sum(s.torque for s in sg2.bus.servo) == 0 and events2[-1] == "X", (case, events2)
        if case == "echo_mismatch":
            assert events2 == ["Z", "DIRTY", "Q", "X"], events2

    # 3. Real SerialLink set_home() timing out behind a slow outside E -> DF-6 b"X\n" with no <RESET_OUT> after poison!
    raw_z: list[bytes] = []

    class _SlowEZPort:
        def __init__(self, port, baud, timeout=None, write_timeout=None):
            self.timeout = timeout
            self.write_timeout = write_timeout
            self._busy = False
            self._queue: list[bytes] = []

        def reset_input_buffer(self) -> None:
            pass

        def reset_output_buffer(self) -> None:
            raw_z.append(b"<RESET_OUT>")

        def write(self, data: bytes) -> int:
            raw_z.append(data)
            if data.startswith(b"\x00\nV ") and not self._busy:
                seq = data[len(b"\x00\nV ") : -1]
                self._queue.append(
                    f"OK glove1 0.1.0 XL330-M077-T worn cap_ma={P.WORN_CURRENT_CAP_MA} ".encode("ascii") + seq + b"\r\n"
                )
            elif data == b"Z\n":
                self._busy = True
            return len(data)

        def readline(self) -> bytes:
            return self._queue.pop(0) if self._queue else b""

        def close(self) -> None:
            pass

    monkeypatch.setattr(serial, "Serial", _SlowEZPort)
    z_ser = SerialLink("/dev/fake", timeout_s=0.02)
    try:
        with pytest.raises(LinkError, match="no reply to 'Z'"):
            GloveClient(z_ser).set_home()
    finally:
        z_ser.close()
    p_z = max(i for i, w in enumerate(raw_z) if w.startswith(b"\x00\nV "))
    x_z = raw_z.index(b"X\n", p_z)
    assert b"<RESET_OUT>" not in raw_z[p_z:x_z], raw_z

    # 4. Disabled-state 'ERR home...' replies stay strictly read-only (cmds == ['Z'], reason preserved, no Q/X);
    #    corrupt reply on en=0 checks Q and preserves reason without sending X.
    for en0_case in ("bus_down", "trim_err", "corrupt_en0"):
        c4, sg4, l4, g4 = _make_rig(enabled=False)
        cmds4: list[str] = []
        orig4 = l4.request
        if en0_case == "bus_down":
            sg4.bus.power = False
        elif en0_case == "trim_err":
            sg4.bus.servo[0].position = HOME_COUNTS + 1000  # outside trim limit

        def _req4(line: str, timeout_s=None, _o=orig4, _cm=cmds4, _ec=en0_case) -> str:
            _cm.append(line.split()[0])
            if line == "Z" and _ec == "corrupt_en0":
                return "ERR unknown command"
            return _o(line, timeout_s=timeout_s)

        l4.request = _req4  # type: ignore[method-assign]
        with pytest.raises(GloveError):
            g4.set_home()
        if en0_case in ("bus_down", "trim_err"):
            assert cmds4 == ["Z"], (en0_case, cmds4)
        else:
            assert cmds4 == ["Z", "Q"], (en0_case, cmds4)
        assert not sg4.controller.enabled and sg4.controller.reason == "boot"


def test_r30_opus_r29_2_bridge_start_refuses_fresh0_starting_pose_after_q_bus_ok():
    """OPUS-R29-2: Bridge.start() must refuse a fresh=0 starting pose even when Q just reported
    bus=ok and only a single servo read failed before H (below BUS_ERROR_LIMIT=3), both with zero
    hand1 latency and with realistic 1-period hand1 serial latency."""
    from app.teleop import Bridge, Hand1, SimHand1
    from cad import kinematics as K

    for latency in (False, True):
        clock, sim, link, glove = _rig(lambda _t: K.HAND_HOME)
        clock.advance_ms(P.CONTROL_PERIOD_MS)
        link.poll()
        h1 = SimHand1(lambda _c=clock: _c() // 1_000_000)
        hand1 = Hand1(h1)
        orig_hb, calls = glove.heartbeat, [0]

        def glitchy_hb(_orig=orig_hb, _calls=calls, _sim=sim, _clock=clock, _link=link):
            if _calls[0] == 0:  # one dropped status frame right after Q reported bus=ok
                _sim.bus.fail_reads = 1
                _clock.advance_ms(P.CONTROL_PERIOD_MS)
                _link.poll()
            _calls[0] += 1
            return _orig()

        glove.heartbeat = glitchy_hb  # type: ignore[method-assign]
        if latency:  # realistic serial latency lets the later pre-enable Q see bus=ok again if H guard is deleted
            for name in ("check_disabled", "command"):
                orig_fn = getattr(hand1, name)

                def _delayed(*a, _f=orig_fn, _clock=clock, _link=link, **k):
                    _clock.advance_ms(P.CONTROL_PERIOD_MS)
                    _link.poll()
                    return _f(*a, **k)

                setattr(hand1, name, _delayed)

        with pytest.raises(GloveError, match="cannot read starting pose"):
            Bridge(glove, hand1).start()
        assert sum(1 for s in sim.bus.servo if s.torque) == 0, latency
        assert not sim.controller.enabled and not h1.enabled, latency


def test_r31_carbon_r30_2_present_counts_and_info_refuse_fresh0_after_q_bus_ok(tmp_path, monkeypatch, capsys):
    """CARBON-R30-2 (M15, M26): pin `if not state.fresh:` in GloveClient.present_counts() (app/link.py:632)
    and cli.main(['info', ...]) (app/main.py:245) when Q just reported bus=ok and a single servo read fails
    right before H (below BUS_ERROR_LIMIT=3)."""
    from app.link import HOME_COUNTS, SerialLink
    from cad import kinematics as K

    # (a) M15 direct: GloveClient.present_counts() refuses fresh=0 after Q saw bus=ok and Z ? succeeded.
    clock, sim, link, glove = _rig(lambda _t: K.HAND_HOME)
    clock.advance_ms(P.CONTROL_PERIOD_MS)
    link.poll()
    orig_req = link.request
    injected = [False]

    def _drop_before_h(line: str, timeout_s=None) -> str:
        if line == "H" and not injected[0]:
            injected[0] = True
            sim.bus.fail_reads = 1
            clock.advance_ms(P.CONTROL_PERIOD_MS)
            link.poll()
        return orig_req(line, timeout_s=timeout_s)

    link.request = _drop_before_h  # type: ignore[method-assign]
    with pytest.raises(GloveError, match="cannot read present servo counts"):
        glove.present_counts()
    assert injected[0]

    # (a) M15 CLI end-to-end: `home --arm thumb` refuses fresh=0 without touching an existing home.json.
    home_file = tmp_path / "home.json"
    saved = [HOME_COUNTS + 10] * N
    home_file.write_text(json.dumps(saved))
    c_cli, s_cli, l_cli, _ = _rig(lambda _t: K.HAND_HOME)
    c_cli.advance_ms(P.CONTROL_PERIOD_MS)
    l_cli.poll()
    cli_injected = [False]

    class _GlitchHomeSer(SerialLink):
        def __init__(self, *_a, **_kw) -> None:
            pass

        def request(self, line: str, timeout_s=None) -> str:
            if line == "H" and not cli_injected[0]:
                cli_injected[0] = True
                s_cli.bus.fail_reads = 1
                c_cli.advance_ms(P.CONTROL_PERIOD_MS)
                l_cli.poll()
            return l_cli.request(line, timeout_s=timeout_s)

        def close(self) -> None:
            l_cli.close()

    monkeypatch.setattr(cli, "SerialLink", _GlitchHomeSer)
    with pytest.raises(GloveError, match="cannot read present servo counts"):
        cli.main(["home", "--arm", "thumb", "--port", "/dev/fake", "--home", str(home_file)])
    assert cli_injected[0]
    assert json.loads(home_file.read_text()) == saved

    # (b) M26: `cli.main(["info", ...])` prints the bus-down message and omits servo/operator angles on fresh=0 after Q bus=ok.
    c_info, s_info, l_info, _ = _rig(lambda _t: K.HAND_HOME)
    c_info.advance_ms(P.CONTROL_PERIOD_MS)
    l_info.poll()
    info_injected = [False]

    class _GlitchInfoSer(SerialLink):
        def __init__(self, *_a, **_kw) -> None:
            pass

        def request(self, line: str, timeout_s=None) -> str:
            if line == "H" and not info_injected[0]:
                info_injected[0] = True
                s_info.bus.fail_reads = 1
                c_info.advance_ms(P.CONTROL_PERIOD_MS)
                l_info.poll()
            return l_info.request(line, timeout_s=timeout_s)

        def close(self) -> None:
            l_info.close()

    monkeypatch.setattr(cli, "SerialLink", _GlitchInfoSer)
    capsys.readouterr()
    assert cli.main(["info", "--port", "/dev/fake"]) == 0
    out = capsys.readouterr().out
    assert info_injected[0]
    assert "the servo bus does not answer" in out, out
    assert "servo joints" not in out and "operator joints" not in out, out


def test_r31_carbon_r30_2_pre_h_q_bus_down_short_circuit_guards(monkeypatch, capsys):
    """CARBON-R30-2 (M02, M28, M27): pin the pre-H Q `bus != 'ok'` short-circuit guards in Bridge.start()
    (app/teleop.py:419), GloveClient.present_counts() (app/link.py:628), and cli.main(['info', ...])
    (app/main.py:241). Assert H (and Z in present_counts) is never sent when Q already reported bus=down,
    under both static bus-down and transient bus-down at Q recovering before H."""
    from app.link import ENABLE_TIMEOUT_S, SerialLink
    from app.teleop import Bridge, Hand1, SimHand1
    from cad import kinematics as K

    # (c) M02: Bridge.start() pre-H Q bus != "ok" short-circuit (static + transient recovery before H).
    for recover_after_q in (False, True):
        clock, sim, link, glove = _rig(lambda _t: K.HAND_HOME)
        sim.bus.power = False
        for _ in range(3):
            clock.advance_ms(P.CONTROL_PERIOD_MS)
            link.poll()
        h1 = SimHand1(lambda _c=clock: _c() // 1_000_000)
        cmds: list[str] = []
        orig_req = link.request
        q_count = [0]

        def _spy_bridge(line: str, timeout_s=None, _o=orig_req, _c=cmds, _qc=q_count, _rec=recover_after_q, _s=sim, _clk=clock, _l=link) -> str:
            cmd = line.split()[0]
            _c.append(cmd)
            res = _o(line, timeout_s=timeout_s)
            if cmd == "Q":
                _qc[0] += 1
                # Bridge.start() sends Q (check pre-L), Q (check post-L), then Q (post-hand1.limits check_disabled).
                if _rec and _qc[0] == 3:
                    _s.bus.power = True
                    _clk.advance_ms(P.CONTROL_PERIOD_MS)
                    _l.poll()
            return res

        link.request = _spy_bridge  # type: ignore[method-assign]
        with pytest.raises(GloveError, match="cannot read starting pose"):
            Bridge(glove, Hand1(h1)).start()
        assert "H" not in cmds and "E" not in cmds, (recover_after_q, cmds)
        assert not sim.controller.enabled and not h1.enabled, recover_after_q
        assert sum(1 for s in sim.bus.servo if s.torque) == 0, recover_after_q

    # (d) M28: GloveClient.present_counts() pre-H Q bus != "ok" short-circuit (static + transient recovery).
    for recover_after_q in (False, True):
        clock, sim, link, glove = _rig(lambda _t: K.HAND_HOME)
        sim.bus.power = False
        for _ in range(3):
            clock.advance_ms(P.CONTROL_PERIOD_MS)
            link.poll()
        cmds = []
        orig_req = link.request

        def _spy_pc(line: str, timeout_s=None, _o=orig_req, _c=cmds, _rec=recover_after_q, _s=sim, _clk=clock, _l=link) -> str:
            cmd = line.split()[0]
            _c.append(cmd)
            res = _o(line, timeout_s=timeout_s)
            if _rec and cmd == "Q":
                _s.bus.power = True
                _clk.advance_ms(P.CONTROL_PERIOD_MS)
                _l.poll()
            return res

        link.request = _spy_pc  # type: ignore[method-assign]
        with pytest.raises(GloveError, match="cannot read present servo counts"):
            glove.present_counts()
        assert cmds == ["Q"], (recover_after_q, cmds)

    # (e) M27: cli.main(["info", ...]) pre-H Q bus != "ok" short-circuit (static + transient recovery).
    for recover_after_q in (False, True):
        clock, sim, link, _ = _rig(lambda _t: K.HAND_HOME)
        sim.bus.power = False
        for _ in range(3):
            clock.advance_ms(P.CONTROL_PERIOD_MS)
            link.poll()
        cmds = []
        saw_v = [False]

        class _SpyInfoSer(SerialLink):
            def __init__(self, *_a, **_kw) -> None:
                pass

            def request(self, line: str, timeout_s=None) -> str:
                cmd = line.split()[0]
                cmds.append(cmd)
                res = link.request(line, timeout_s=timeout_s)
                if cmd == "V":
                    saw_v[0] = True
                elif recover_after_q and cmd == "Q" and saw_v[0]:
                    sim.bus.power = True
                    clock.advance_ms(P.CONTROL_PERIOD_MS)
                    link.poll()
                return res

            def close(self) -> None:
                link.close()

        monkeypatch.setattr(cli, "SerialLink", _SpyInfoSer)
        capsys.readouterr()
        assert cli.main(["info", "--port", "/dev/fake"]) == 0
        out = capsys.readouterr().out
        assert "H" not in cmds, (recover_after_q, cmds)
        assert "the servo bus does not answer" in out, (recover_after_q, out)
        assert "servo joints" not in out and "operator joints" not in out, (recover_after_q, out)


def test_r31_carbon_r30_2_servo_currents_ulp_cap_clamp():
    """CARBON-R30-2 (M21): pin the post-conversion 1-2 ULP IEEE-754 cap clamp in app/mapping.py:348-353
    (`if arm_peak > cap_ma_f:`), where `peak_nm <= cap_nm` takes the non-saturated branch yet
    `P.servo_current_ma(abs(P.servo_torque_nm(cap))) > cap` by 1-2 ULPs."""
    import numpy as np

    from app import mapping as M
    from cad import kinematics as K

    # 1. Exact single-servo witnesses at peak_nm == cap_nm (both signs) for 5 ULP-overshooting caps.
    j_arm = K.jacobian(P.HANDS["M"], K.HAND_HOME)[:3, :3]
    for cap in (3.0, 5.0, 6.0, 7.0, 11.0):
        cap_nm = abs(P.servo_torque_nm(cap))
        assert P.servo_current_ma(cap_nm) > cap, f"expected ULP overshoot witness for cap={cap}"
        for sign in (1.0, -1.0):
            tau_arm = j_arm.T @ np.array([sign * cap_nm, 0.0, 0.0], dtype=float)
            tau_dict = {K.HAND_NAMES[i]: float(tau_arm[i]) for i in range(3)}
            out = M.servo_currents(P.HANDS["M"], K.HAND_HOME, tau_dict, cap_ma=cap)
            assert max(abs(v) for v in out) <= cap, (cap, sign, out)
            assert out[0] == sign * cap, (cap, sign, out)

    # 2. Multi-joint index-arm witnesses at exact peak_nm == cap_nm: clamp scales all arm joints proportionally <= cap.
    for cap in (5.0, 7.0):
        cap_nm = abs(P.servo_torque_nm(cap))
        tau_arm = j_arm.T @ np.array([0.0, cap_nm, 0.5 * cap_nm], dtype=float)
        tau_dict = {K.HAND_NAMES[i]: float(tau_arm[i]) for i in range(3)}
        out = M.servo_currents(P.HANDS["M"], K.HAND_HOME, tau_dict, cap_ma=cap)
        assert max(abs(v) for v in out) <= cap, (cap, out)
        assert out[1] == cap and out[2] == pytest.approx(cap * 0.25, rel=1e-12)


# --- Round 32 (NEON-R31-1, CARBON-R31-2, OPUS-R31-1/2/3): pin all 8 remaining safety/teardown/scheduling branches ---
def test_r32_pin_bridge_pre_enable_bus_down_and_fault_isolated_stop():
    """NEON-R31-1 / CARBON-R31-2 / OPUS-R31-1 / OPUS-R33-4:
    1. P08: Bridge.start() pre-E `pre_en.get('bus') != 'ok'` guard aborts before sending E when servo bus drops
       during hand1.command() (`P `), under both persistent and transient-recovering bus drops.
    2. teleop_stop: Bridge.stop() still stops hand1 (`X`) and clears enable flags even when glove.stop() raises
       LinkError, GloveError, or KeyboardInterrupt (including when hand1.stop() also raises Exception or
       KeyboardInterrupt), and re-raises the glove error unmasked."""
    from app.link import LinkError
    from app.teleop import Bridge, Hand1, SimHand1
    from cad import kinematics as K

    # 1. P08 (app/teleop.py:455-456): bus drops inside hand1.request on `P `, before pre-E Q (`pre_en`).
    for recover_after_q in (False, True):
        clock, sim, link, glove = _rig(lambda _t: K.HAND_HOME)
        h1 = SimHand1(lambda _c=clock: _c() // 1_000_000)
        orig_h1_req = h1.request

        def _h1_drop_bus_on_p(line: str, _orig=orig_h1_req, _sim=sim, _clk=clock, _lnk=link) -> str:
            res = _orig(line)
            if line.startswith("P "):
                _sim.bus.power = False
                for _ in range(3):
                    _clk.advance_ms(P.CONTROL_PERIOD_MS)
                    _lnk.poll()
            return res

        h1.request = _h1_drop_bus_on_p  # type: ignore[method-assign]
        cmds: list[str] = []
        q_count = [0]
        orig_req = link.request

        def _spy_glove(
            line: str,
            timeout_s=None,
            _o=orig_req,
            _c=cmds,
            _qc=q_count,
            _rec=recover_after_q,
            _s=sim,
            _clk=clock,
            _l=link,
        ) -> str:
            cmd = line.split()[0]
            _c.append(cmd)
            res = _o(line, timeout_s=timeout_s)
            if cmd == "Q":
                _qc[0] += 1
                # 1st/2nd Q = check() pre/post-L, 3rd Q = post-hand1.limits(), 4th Q = pre_en post-hand1.command().
                if _rec and _qc[0] == 4:
                    _s.bus.power = True
                    _clk.advance_ms(P.CONTROL_PERIOD_MS)
                    _l.poll()
            return res

        link.request = _spy_glove  # type: ignore[method-assign]
        with pytest.raises(GloveError, match="cannot start teleop"):
            Bridge(glove, Hand1(h1), require_home=False).start()
        assert cmds == ["Q", "L", "Q", "Q", "H", "Q"], (recover_after_q, cmds)
        assert "E" not in cmds and "X" not in cmds, (recover_after_q, cmds)
        assert not sim.controller.enabled and sim.controller.reason == "boot", recover_after_q
        assert not h1.enabled, recover_after_q
        assert sum(1 for s in sim.bus.servo if s.torque) == 0, recover_after_q

    # 2. teleop_stop (Bridge.stop): glove.stop() raising MUST still stop hand1 and re-raise glove_err
    # (even when hand1.stop() also raises Exception or BaseException/KeyboardInterrupt; OPUS-R33-4).
    for case_name, glove_exc, hand1_exc in (
        ("glove_link_err", LinkError("glove USB unplugged"), None),
        ("glove_and_hand1_err", GloveError("X: ERR fault"), RuntimeError("hand1 serial timeout")),
        ("glove_kbint", KeyboardInterrupt("Ctrl-C during glove X"), None),
        ("glove_err_hand1_kbint", LinkError("glove X lost"), KeyboardInterrupt("Ctrl-C during hand1 X")),
        ("hand1_only_err", None, LinkError("hand1 dead on X")),
        ("hand1_only_kbint", None, KeyboardInterrupt("Ctrl-C during hand1 X only")),
    ):
        clock, sim, link, glove = _rig(lambda _t: K.HAND_HOME)
        h1 = SimHand1(lambda _c=clock: _c() // 1_000_000)
        h1_cmds: list[str] = []
        orig_h1 = h1.request

        def _spy_h1(line: str, _orig=orig_h1, _log=h1_cmds, _hexc=hand1_exc) -> str:
            cmd = line.split()[0]
            _log.append(cmd)
            if cmd == "X" and _hexc is not None:
                raise _hexc
            return _orig(line)

        h1.request = _spy_h1  # type: ignore[method-assign]
        bridge = Bridge(glove, Hand1(h1), require_home=False)
        bridge.start()
        bridge.step()
        assert sim.controller.enabled and h1.enabled and sum(1 for s in sim.bus.servo if s.torque) == N

        if glove_exc is not None:
            orig_g_stop = glove.stop

            def _fail_g_stop(_exc=glove_exc, _o=orig_g_stop) -> None:
                raise _exc

            glove.stop = _fail_g_stop  # type: ignore[method-assign]

        expected_exc = glove_exc if glove_exc is not None else hand1_exc
        assert expected_exc is not None
        with pytest.raises(type(expected_exc), match=str(expected_exc)):
            bridge.stop()

        assert h1_cmds[-1] == "X", (case_name, h1_cmds)
        assert bridge._glove_enabled is False and bridge._hand1_enabled is False, case_name
        if hand1_exc is None:
            assert not h1.enabled and h1.reason == "host", case_name
        if glove_exc is None:
            assert not sim.controller.enabled and sim.controller.reason == "stop", case_name
            assert sum(1 for s in sim.bus.servo if s.torque) == 0, case_name


def test_r32_pin_cli_teleop_and_hold_release_paths(monkeypatch, tmp_path):
    """OPUS-R31-2 (M07, M06):
    1. M07 (app/main.py:345-351): cli.main(['teleop', ...]) sends X to BOTH glove (first) and hand1 when the loop
       exits via KeyboardInterrupt OR RuntimeError after started=True, leaving both disabled with zero torque.
    2. M06 (app/main.py:393): cli.main(['hold', ...]) on a NORMAL finish (rc == 0) sends final X and releases torque."""
    from app.link import HOME_COUNTS
    from app.teleop import SimHand1

    # 1. M07 (app/main.py:345-351): teleop loop raises KeyboardInterrupt and RuntimeError after started=True.
    for exc_cls, exc_msg in (
        (KeyboardInterrupt, "Ctrl-C in teleop loop"),
        (RuntimeError, "teleop runtime failure"),
    ):
        orig_sim_link = cli.SimLink
        orig_sim_hand1 = cli.SimHand1
        clock, base_sleep, reg = _patch_cli_clock(monkeypatch, patch_sim_link=False)
        ordered_cmds: list[tuple[str, str]] = []
        glove_cmds: list[str] = []
        hand1_cmds: list[str] = []
        glove_sim_ref: list[SimGlove] = []
        hand1_ref: list[SimHand1] = []

        def _make_glove_link(
            sim=None,
            _clk=None,
            _orig=orig_sim_link,
            _reg=reg,
            _c=clock,
            _ord=ordered_cmds,
            _gc=glove_cmds,
            _gref=glove_sim_ref,
        ):
            lnk = _reg(_orig(sim, _c))
            _gref.append(lnk.sim)
            orig_req = lnk.request

            def _req(line: str, timeout_s=None, _o=orig_req) -> str:
                cmd = line.split()[0]
                _gc.append(cmd)
                _ord.append(("glove", cmd))
                return _o(line, timeout_s=timeout_s)

            lnk.request = _req  # type: ignore[method-assign]
            return lnk

        def _make_hand1(
            clock_ms=None,
            _orig=orig_sim_hand1,
            _ord=ordered_cmds,
            _hc=hand1_cmds,
            _href=hand1_ref,
        ):
            h1 = _orig(clock_ms)
            _href.append(h1)
            orig_req = h1.request

            def _req(line: str, _o=orig_req) -> str:
                cmd = line.split()[0]
                _hc.append(cmd)
                _ord.append(("hand1", cmd))
                return _o(line)

            h1.request = _req  # type: ignore[method-assign]
            return h1

        sleep_calls = [0]

        def _failing_sleep(s: float, _base=base_sleep, _sc=sleep_calls, _cls=exc_cls, _msg=exc_msg) -> None:
            _sc[0] += 1
            if _sc[0] == 5:
                raise _cls(_msg)
            _base(s)

        monkeypatch.setattr(cli, "SimLink", _make_glove_link)
        monkeypatch.setattr(cli, "SimHand1", _make_hand1)
        monkeypatch.setattr(cli.time, "sleep", _failing_sleep)

        with pytest.raises(exc_cls, match=exc_msg):
            cli.main(["teleop", "--sim", "--seconds", "5"])

        assert sleep_calls[0] == 5
        assert "T" in glove_cmds and "P" in hand1_cmds
        assert glove_cmds[-1] == "X" and hand1_cmds[-1] == "X", (exc_cls, glove_cmds[-4:], hand1_cmds[-4:])
        assert ordered_cmds[-2:] == [("glove", "X"), ("hand1", "X")], ordered_cmds[-4:]
        sg = glove_sim_ref[0]
        h1 = hand1_ref[0]
        assert not sg.controller.enabled and sg.controller.reason == "stop"
        assert sum(1 for s in sg.bus.servo if s.torque) == 0
        assert not h1.enabled and h1.reason == "host"
        monkeypatch.undo()

    # 2. M06 (app/main.py:393): hold normal exit (rc == 0) sends final X and releases torque (both --sim & --port).
    orig_sim_link = cli.SimLink
    clock_sim, _, reg_sim = _patch_cli_clock(monkeypatch, patch_sim_link=False)
    sim_hold_cmds: list[str] = []
    sim_hold_ref: list[SimGlove] = []

    def _spy_hold_sim_link(sim=None, _clk=None):
        lnk = reg_sim(orig_sim_link(sim, clock_sim))
        sim_hold_ref.append(lnk.sim)
        orig_req = lnk.request

        def _req(line: str, timeout_s=None) -> str:
            sim_hold_cmds.append(line.split()[0])
            return orig_req(line, timeout_s=timeout_s)

        lnk.request = _req  # type: ignore[method-assign]
        return lnk

    monkeypatch.setattr(cli, "SimLink", _spy_hold_sim_link)
    assert cli.main(["hold", "index_pip=100", "--sim", "--seconds", "0.05"]) == 0
    assert "T" in sim_hold_cmds and sim_hold_cmds[-1] == "X", sim_hold_cmds
    assert not sim_hold_ref[0].controller.enabled and sim_hold_ref[0].controller.reason == "stop"
    assert sum(1 for s in sim_hold_ref[0].bus.servo if s.torque) == 0
    monkeypatch.undo()

    # Hardware --port --home normal hold finish under ManualClock.
    home = tmp_path / "home_m06.json"
    home.write_text(json.dumps([HOME_COUNTS] * N))
    clock_hw, _, reg_hw = _patch_cli_clock(monkeypatch, patch_sim_link=False)
    hw_sim = SimGlove(cli.demo_operator)
    hw_link = reg_hw(SimLink(hw_sim, clock_hw))
    hw_cmds: list[str] = []

    class _SpyHoldSerial:
        def __init__(self, *_a, **_kw) -> None:
            pass

        def request(self, line: str, timeout_s=None) -> str:
            hw_cmds.append(line.split()[0])
            return hw_link.request(line, timeout_s=timeout_s)

        def close(self) -> None:
            hw_link.close()

    monkeypatch.setattr(cli, "SerialLink", _SpyHoldSerial)
    assert cli.main(["hold", "index_pip=100", "--port", "/dev/fake", "--home", str(home), "--seconds", "0.05"]) == 0
    assert "T" in hw_cmds and hw_cmds[-1] == "X", hw_cmds
    assert not hw_sim.controller.enabled and hw_sim.controller.reason == "stop"
    assert sum(1 for s in hw_sim.bus.servo if s.torque) == 0


def test_r32_pin_recorder_unreachable_no_burst_and_tail_outage():
    """CARBON-R31-2 / OPUS-R31-3:
    1. app/recorder.py:275: Recorder._append_joint() re-raises K.Unreachable when homed is True (and when unhomed)
       instead of silently dropping unreachable samples or misclassifying them as home-lost.
    2. R17 (app/recorder.py:436): Recorder.record() never emits a catch-up burst after a >=5-period sleep stall.
    3. R02 (app/recorder.py:451-452): Recorder.record() aborts immediately at q_tail with zero post-q_tail H traffic
       when a tail outage reaches bus_err >= 3, even if the bus heals one tick after q_tail is answered."""
    import numpy as np

    from app.link import HOME_COUNTS
    from app.recorder import Recorder
    from cad import kinematics as K
    from tests.helpers import firmware_box_samples

    # Find an unreachable servo vector that remains unreachable after integer servo-count quantization.
    bad_servo = None
    for cand in firmware_box_samples(500, 3):
        c_probe, s_probe, l_probe, g_probe = _rig(None)
        s_probe.deg = [cand[n] for n in P.JOINT_NAMES]
        c_probe.advance_ms(P.CONTROL_PERIOD_MS)
        l_probe.poll()
        try:
            K.hand_angles(P.HANDS["M"], g_probe.heartbeat().named())
        except K.Unreachable:
            bad_servo = cand
            break
    assert bad_servo is not None

    # 1. app/recorder.py:275: K.Unreachable re-raised when homed=True (after Q confirms homed=1) and homed=False.
    for homed in (True, False):
        clock, sim, link, glove = _rig(None)
        if homed:
            glove.set_home([HOME_COUNTS] * N)
        sim.deg = [bad_servo[n] for n in P.JOINT_NAMES]
        clock.advance_ms(P.CONTROL_PERIOD_MS)
        link.poll()
        cmds: list[str] = []
        orig_req = link.request

        def _spy_unreach(line: str, timeout_s=None, _o=orig_req, _c=cmds) -> str:
            _c.append(line.split()[0])
            return _o(line, timeout_s=timeout_s)

        link.request = _spy_unreach  # type: ignore[method-assign]
        rec = Recorder(glove, clock=clock, require_home=homed)
        with pytest.raises(K.Unreachable):
            rec.sample_joints()
        assert len(rec.joint) == 0
        if homed:
            # sample_joints(): H -> pre-append Q (not _in_record) -> K.Unreachable -> Q confirms homed=1 -> re-raise!
            assert cmds.count("Q") == 2, cmds

    # Also inside record() while homed: sample 1 succeeds, sample 2 hits K.Unreachable -> re-raises & rolls back!
    clock_u, sim_u, link_u, glove_u = _rig(None)
    glove_u.set_home([HOME_COUNTS] * N)
    step_u = [0]

    def _sleep_to_unreach(s: float) -> None:
        step_u[0] += 1
        if step_u[0] == 1:
            sim_u.deg = [bad_servo[n] for n in P.JOINT_NAMES]
        clock_u.advance_ms(max(s * 1000.0, P.CONTROL_PERIOD_MS))
        link_u.poll()

    rec_u = Recorder(glove_u, clock=clock_u, sleep=_sleep_to_unreach, require_home=True)
    with pytest.raises(K.Unreachable):
        rec_u.record(0.05)
    assert len(rec_u.joint) == 0

    # 2. R17 (app/recorder.py:436): 200 ms sleep stall (>= 5 periods) must NOT trigger a catch-up burst.
    clock_b, sim_b, link_b, glove_b = _rig(cli.demo_operator)
    sleep_n = [0]

    def _stall_once_sleep(s: float) -> None:
        sleep_n[0] += 1
        if sleep_n[0] == 5:
            clock_b.advance_ms(200.0)
        else:
            clock_b.advance_ms(max(s * 1000.0, 0.5))
        link_b.poll()

    rec_b = Recorder(glove_b, clock=clock_b, sleep=_stall_once_sleep)
    rec_b.record(0.4)
    ts_ms = np.array([r[0] for r in rec_b.joint], dtype=np.int64) / 1e6
    dt_ms = np.diff(ts_ms)
    stall_idx = int(np.argmax(dt_ms))
    assert float(dt_ms[stall_idx]) >= 190.0, dt_ms
    post_stall = dt_ms[stall_idx + 1 :]
    # HEAD takes at most 1 immediate post-stall sample (0.5 ms), then returns to the 10 ms cadence (9.5 ms + 10.0 ms...);
    # without max(..., now) (R17 mutant), ~20 consecutive 0.5 ms catch-up burst samples fire (~40 total vs ~22).
    burst_gaps = int(np.count_nonzero(post_stall < P.CONTROL_PERIOD_MS - 1.0))
    assert burst_gaps <= 1, f"expected <=1 post-stall burst gap (<9 ms), got {burst_gaps}: {post_stall}"
    assert len(rec_b.joint) <= 25, f"expected <=25 samples (no catch-up burst), got {len(rec_b.joint)}"

    # 3. R02 (app/recorder.py:451-452): final sleep drops bus & stalls >=3 periods past end_ns; even if bus heals
    #    1 tick after tail Q is answered (before settle H), record() MUST abort at q_tail with zero post-q_tail H.
    for stall_ms, heal_after_q_tail in ((35.0, False), (35.0, True), (200.0, True)):
        clock_t, sim_t, link_t, glove_t = _rig(cli.demo_operator)
        glove_t.set_home([HOME_COUNTS] * N)
        in_tail = [False]
        tail_cmds: list[str] = []
        healed = [False]
        orig_req_t = link_t.request

        def _spy_tail(
            line: str,
            timeout_s=None,
            _o=orig_req_t,
            _it=in_tail,
            _tc=tail_cmds,
            _hl=healed,
            _heal=heal_after_q_tail,
            _s=sim_t,
            _c=clock_t,
            _l=link_t,
        ) -> str:
            cmd = line.split()[0]
            if _it[0]:
                _tc.append(cmd)
            res = _o(line, timeout_s=timeout_s)
            if _it[0] and cmd == "Q" and not _hl[0]:
                assert "bus=down" in res and "bus_err=3" in res, res
                if _heal:
                    _hl[0] = True
                    _s.bus.power = True
                    _c.advance_ms(P.CONTROL_PERIOD_MS)
                    _l.poll()
            return res

        link_t.request = _spy_tail  # type: ignore[method-assign]
        t_sleeps = [0]

        def _tail_outage_sleep(
            s: float,
            _ts=t_sleeps,
            _it=in_tail,
            _sm=stall_ms,
            _s=sim_t,
            _c=clock_t,
            _l=link_t,
        ) -> None:
            _ts[0] += 1
            if _ts[0] == 5:
                _it[0] = True
                _s.bus.power = False
                _c.advance_ms(_sm)
                _l.poll()
            else:
                _c.advance_ms(max(s * 1000.0, 1.0))
                _l.poll()

        rec_t = Recorder(glove_t, clock=clock_t, sleep=_tail_outage_sleep, require_home=True)
        with pytest.raises(GloveError, match="servo bus went down during recording"):
            rec_t.record(0.05)
        assert tail_cmds == ["Q"], (stall_ms, heal_after_q_tail, tail_cmds)
        assert len(rec_t.joint) == 0, (stall_ms, heal_after_q_tail)


def test_r32_pin_policy_runner_post_loop_camera_error():
    """CARBON-R31-2 (app/policy.py:307-308): a background camera exception raised AFTER the Runner while-loop exits
    and glove.stop() runs (so run_err is None) MUST still propagate cleanly from post-loop `if err is not None:`."""
    import threading
    import time

    from app.policy import Runner

    sim_clock = ManualClock(5_000_000_000)
    sim = SimGlove(operator=None, execution_mode=True)
    link = SimLink(sim, sim_clock)
    orig_req = link.request

    def _paced_req(line: str, timeout_s=None) -> str:
        if line.startswith("P "):
            sim_clock.advance_ms(20.0)
        return orig_req(line, timeout_s=timeout_s)

    link.request = _paced_req  # type: ignore[method-assign]
    glove = GloveClient(link)  # default real time.monotonic_ns so Runner uses async_cam=True

    in_read = threading.Event()
    release_fail = threading.Event()
    stop_called = [False]

    orig_stop = glove.stop

    def _stop_then_fail() -> None:
        orig_stop()
        stop_called[0] = True
        # Release the camera error ONLY inside else: glove.stop() (after the while-loop has already exited!).
        release_fail.set()

    glove.stop = _stop_then_fail  # type: ignore[method-assign]

    class LateFailPolicyCam:
        blocking = True

        def read(self):
            in_read.set()
            release_fail.wait(timeout=5.0)
            raise RuntimeError("post-loop policy camera fault")

    waited = [False]

    def _sync_sleep(dt: float) -> None:
        if not waited[0]:
            waited[0] = True
            assert in_read.wait(timeout=2.0), "async policy camera thread never entered read()"
        time.sleep(min(dt, 0.01))

    runner = Runner(
        glove,
        type("ZeroPolicy", (), {"act": lambda _, _obs: [0.0] * N})(),
        camera=LateFailPolicyCam(),
        hz=50.0,
        sleep=_sync_sleep,
        allow_execution=True,
    )
    try:
        with pytest.raises(RuntimeError, match="post-loop policy camera fault"):
            runner.run(0.35)
    finally:
        release_fail.set()
        if runner._cam_thread is not None:
            runner._cam_thread.join(timeout=1.0)

    assert in_read.is_set() and release_fail.is_set() and stop_called[0] is True
    assert not sim.controller.enabled and sim.controller.reason == "stop"
    assert sum(1 for s in sim.bus.servo if s.torque) == 0
    assert not runner.camera_thread_alive


# --- Round 33 (OPUS-R32-1, NEON-R32-1..3, CARBON-R32-1..2): pin open-hand boundary, teardown/rollback & Vive/fallback ---
def test_r33_pin_start_home_tol_deg_boundary(monkeypatch):
    """OPUS-R32-1: pin the exact START_HOME_TOL_DEG = 15.0 deg open-hand boundary in Bridge.start()
    for both finger (0 deg home) and thumb (non-zero 30 deg home), inside/at/just-outside ±15 deg."""
    from app import teleop as teleop_mod
    from app.teleop import START_HOME_TOL_DEG, Bridge, Hand1, SimHand1
    from cad import kinematics as K

    assert START_HOME_TOL_DEG == 15.0

    # 1. Exact boundary sweep via monkeypatched K.hand_angles: inclusive at ±15.0 deg, refused at ±15.01 / ±15.5 deg.
    for joint in ("index_mcp", "thumb_opp"):
        home_val = K.HAND_HOME[joint]
        for delta in (-START_HOME_TOL_DEG, -(START_HOME_TOL_DEG - 0.5), 0.0, START_HOME_TOL_DEG - 0.5, START_HOME_TOL_DEG):
            pose = {**K.HAND_HOME, joint: home_val + delta}
            monkeypatch.setattr(teleop_mod.K, "hand_angles", lambda _h, _s, _p=pose: dict(_p))
            clock, sim, _link, glove = _rig(lambda _t: K.HAND_HOME)
            h1 = SimHand1(lambda _c=clock: _c() // 1_000_000)
            bridge = Bridge(glove, Hand1(h1), require_home=False)
            bridge.start()
            assert sim.controller.enabled and sum(1 for s in sim.bus.servo if s.torque) == N, (joint, delta)
            assert h1.enabled, (joint, delta)
            bridge.stop()
            assert not sim.controller.enabled and not h1.enabled, (joint, delta)

        for delta in (
            -(START_HOME_TOL_DEG + 0.5),
            -(START_HOME_TOL_DEG + 0.01),
            START_HOME_TOL_DEG + 0.01,
            START_HOME_TOL_DEG + 0.5,
        ):
            pose = {**K.HAND_HOME, joint: home_val + delta}
            monkeypatch.setattr(teleop_mod.K, "hand_angles", lambda _h, _s, _p=pose: dict(_p))
            clock, sim, _link, glove = _rig(lambda _t: K.HAND_HOME)
            h1 = SimHand1(lambda _c=clock: _c() // 1_000_000)
            bridge = Bridge(glove, Hand1(h1), require_home=False)
            with pytest.raises(RuntimeError, match=rf"open your hand.*{joint}"):
                bridge.start()
            assert not sim.controller.enabled and sum(1 for s in sim.bus.servo if s.torque) == 0, (joint, delta)
            assert not h1.enabled, (joint, delta)
    monkeypatch.undo()

    # 2. End-to-end unpatched SimGlove / K.hand_angles boundary check (14 deg accepted vs 16 deg refused).
    for joint, inside_deg, outside_deg in (
        ("index_mcp", 14.0, 16.0),
        ("thumb_opp", K.HAND_HOME["thumb_opp"] + 14.0, K.HAND_HOME["thumb_opp"] + 16.0),
    ):
        clock_ok, sim_ok, link_ok, glove_ok = _rig(lambda _t, _j=joint, _v=inside_deg: {**K.HAND_HOME, _j: _v})
        clock_ok.advance_ms(P.CONTROL_PERIOD_MS)
        link_ok.poll()
        h1_ok = SimHand1(lambda _c=clock_ok: _c() // 1_000_000)
        b_ok = Bridge(glove_ok, Hand1(h1_ok), require_home=False)
        b_ok.start()
        assert sim_ok.controller.enabled and h1_ok.enabled
        b_ok.stop()

        clock_bad, sim_bad, link_bad, glove_bad = _rig(lambda _t, _j=joint, _v=outside_deg: {**K.HAND_HOME, _j: _v})
        clock_bad.advance_ms(P.CONTROL_PERIOD_MS)
        link_bad.poll()
        h1_bad = SimHand1(lambda _c=clock_bad: _c() // 1_000_000)
        with pytest.raises(RuntimeError, match=rf"open your hand.*{joint}"):
            Bridge(glove_bad, Hand1(h1_bad), require_home=False).start()
        assert not sim_bad.controller.enabled and sum(1 for s in sim_bad.bus.servo if s.torque) == 0
        assert not h1_bad.enabled


def test_r33_pin_teleop_hold_teardown_and_bridge_rollback(monkeypatch, tmp_path):
    """NEON-R32-1 (& NEON-R32-3 overrun clamps):
    1. Bridge._rollback() still stops hand1 (X) and clears flags when glove.stop() raises LinkError or KeyboardInterrupt,
       and preserves the primary startup exception even if hand1.stop() also raises.
    2. Normal-exit cli.main(['teleop', ...]) runs `else: bridge.stop()` (sending glove X then hand1 X, both --sim and --port)
       and propagates a clean-exit bridge.stop() failure.
    3. Exception-exit cli.main(['teleop', ...]) preserves primary loop errors when bridge.stop() raises, and never calls
       bridge.stop() when bridge.start() fails before `started = True`.
    4. Exception-exit cli.main(['hold', ...]) preserves primary loop errors when glove.stop() raises.
    5. CLI teleop & hold overrun clamps (`if next_t < now: next_t = now`) prevent catch-up bursts after a slow step."""
    from app.link import HOME_COUNTS, LinkError
    from app.teleop import Bridge, Hand1, SimHand1
    from cad import kinematics as K

    # 1. Bridge._rollback() fault isolation when hand1.enable() fails after glove.enable().
    for case_name, glove_stop_exc, hand1_stop_exc in (
        ("glove_link_err", LinkError("glove X failed in rollback"), None),
        ("glove_kbint", KeyboardInterrupt("second Ctrl-C in rollback"), None),
        ("hand1_link_err", None, LinkError("hand1 X failed in rollback")),
        ("hand1_kbint", None, KeyboardInterrupt("second Ctrl-C during hand1 rollback")),
        ("both_fail", LinkError("glove X failed"), LinkError("hand1 X failed")),
    ):
        clock, sim, _link, glove = _rig(lambda _t: K.HAND_HOME)
        h1 = SimHand1(lambda _c=clock: _c() // 1_000_000)
        rollback_order: list[str] = []
        orig_h1_req = h1.request

        def _spy_h1(line: str, _o=orig_h1_req, _ord=rollback_order, _hexc=hand1_stop_exc) -> str:
            cmd = line.split()[0]
            if cmd == "E":
                raise RuntimeError("hand1 E failed mid-start")
            if cmd == "X":
                _ord.append("hand1_X")
                if _hexc is not None:
                    raise _hexc
            return _o(line)

        h1.request = _spy_h1  # type: ignore[method-assign]
        orig_g_stop = glove.stop

        def _spy_g_stop(_o=orig_g_stop, _ord=rollback_order, _gexc=glove_stop_exc) -> None:
            _ord.append("glove_X")
            if _gexc is not None:
                raise _gexc
            _o()

        glove.stop = _spy_g_stop  # type: ignore[method-assign]
        bridge = Bridge(glove, Hand1(h1), require_home=False)
        with pytest.raises(RuntimeError, match="hand1 E failed mid-start"):
            bridge.start()

        assert rollback_order == ["glove_X", "hand1_X"], (case_name, rollback_order)
        assert bridge._glove_enabled is False and bridge._hand1_enabled is False, case_name
        if glove_stop_exc is None:
            assert not sim.controller.enabled and sim.controller.reason == "stop", case_name
            assert sum(1 for s in sim.bus.servo if s.torque) == 0, case_name
        if hand1_stop_exc is None:
            assert not h1.enabled and h1.reason == "host", case_name

    # 2a. Normal-exit cli.main(['teleop', '--sim', ...]) sends glove X then hand1 X and disables both.
    orig_sim_link = cli.SimLink
    orig_sim_hand1 = cli.SimHand1
    clock_s, _, reg_s = _patch_cli_clock(monkeypatch, patch_sim_link=False)
    ord_s: list[tuple[str, str]] = []
    g_cmds_s: list[str] = []
    h_cmds_s: list[str] = []
    g_sim_s: list[SimGlove] = []
    h_sim_s: list[SimHand1] = []

    def _mk_g_sim(sim=None, _clk=None):
        lnk = reg_s(orig_sim_link(sim, clock_s))
        g_sim_s.append(lnk.sim)
        orig_req = lnk.request

        def _req(line: str, timeout_s=None) -> str:
            cmd = line.split()[0]
            g_cmds_s.append(cmd)
            ord_s.append(("glove", cmd))
            return orig_req(line, timeout_s=timeout_s)

        lnk.request = _req  # type: ignore[method-assign]
        return lnk

    def _mk_h_sim(clock_ms=None):
        h1 = orig_sim_hand1(clock_ms)
        h_sim_s.append(h1)
        orig_req = h1.request

        def _req(line: str) -> str:
            cmd = line.split()[0]
            h_cmds_s.append(cmd)
            ord_s.append(("hand1", cmd))
            return orig_req(line)

        h1.request = _req  # type: ignore[method-assign]
        return h1

    monkeypatch.setattr(cli, "SimLink", _mk_g_sim)
    monkeypatch.setattr(cli, "SimHand1", _mk_h_sim)
    assert cli.main(["teleop", "--sim", "--seconds", "0.05"]) == 0
    assert "T" in g_cmds_s and "P" in h_cmds_s
    assert ord_s[-2:] == [("glove", "X"), ("hand1", "X")], ord_s[-4:]
    assert not g_sim_s[0].controller.enabled and g_sim_s[0].controller.reason == "stop"
    assert sum(1 for s in g_sim_s[0].bus.servo if s.torque) == 0
    assert not h_sim_s[0].enabled and h_sim_s[0].reason == "host"
    monkeypatch.undo()

    # 2b. Normal-exit hardware --port --hand1-port --home teleop also sends glove X then hand1 X and closes both links.
    home_file = tmp_path / "home_r33.json"
    home_file.write_text(json.dumps([HOME_COUNTS] * N))
    clock_hw, _, reg_hw = _patch_cli_clock(monkeypatch, patch_sim_link=False)
    hw_g_sim = SimGlove(cli.demo_operator)
    hw_g_lnk = reg_hw(SimLink(hw_g_sim, clock_hw))
    hw_h1 = SimHand1(lambda: clock_hw() // 1_000_000)
    hw_ord: list[tuple[str, str]] = []
    hw_closed: list[str] = []

    class _FakeTeleopSerial:
        def __init__(self, port: str, *_a, **_kw) -> None:
            self.port = port

        def request(self, line: str, timeout_s=None) -> str:
            cmd = line.split()[0]
            if self.port == "/dev/glove":
                hw_ord.append(("glove", cmd))
                return hw_g_lnk.request(line, timeout_s=timeout_s)
            hw_ord.append(("hand1", cmd))
            return hw_h1.request(line)

        def close(self) -> None:
            hw_closed.append(self.port)
            if self.port == "/dev/glove":
                hw_g_lnk.close()
            else:
                hw_h1.close()

    monkeypatch.setattr(cli, "SerialLink", _FakeTeleopSerial)
    assert (
        cli.main(
            [
                "teleop",
                "--port",
                "/dev/glove",
                "--hand1-port",
                "/dev/hand1",
                "--home",
                str(home_file),
                "--seconds",
                "0.05",
            ]
        )
        == 0
    )
    assert ("glove", "T") in hw_ord and ("hand1", "P") in hw_ord
    assert hw_ord[-2:] == [("glove", "X"), ("hand1", "X")], hw_ord[-4:]
    assert hw_closed == ["/dev/hand1", "/dev/glove"]
    assert not hw_g_sim.controller.enabled and hw_g_sim.controller.reason == "stop"
    assert sum(1 for s in hw_g_sim.bus.servo if s.torque) == 0
    assert not hw_h1.enabled and hw_h1.reason == "host"
    monkeypatch.undo()

    # 2c. Clean-finish teleop propagates bridge.stop() error while still stopping hand1 and closing both links.
    clock_ce, _, reg_ce = _patch_cli_clock(monkeypatch, patch_sim_link=False)
    ce_closed: list[str] = []
    ce_h1_ref: list[SimHand1] = []

    def _mk_g_fail_x(sim=None, _clk=None):
        lnk = reg_ce(orig_sim_link(sim, clock_ce))
        orig_req = lnk.request
        orig_close = lnk.close

        def _req(line: str, timeout_s=None) -> str:
            if line == "X":
                raise LinkError("glove X failed on clean finish")
            return orig_req(line, timeout_s=timeout_s)

        def _close() -> None:
            ce_closed.append("glove")
            orig_close()

        lnk.request = _req  # type: ignore[method-assign]
        lnk.close = _close  # type: ignore[method-assign]
        return lnk

    def _mk_h_track(clock_ms=None):
        h1 = orig_sim_hand1(clock_ms)
        ce_h1_ref.append(h1)
        orig_close = h1.close

        def _close() -> None:
            ce_closed.append("hand1")
            orig_close()

        h1.close = _close  # type: ignore[method-assign]
        return h1

    monkeypatch.setattr(cli, "SimLink", _mk_g_fail_x)
    monkeypatch.setattr(cli, "SimHand1", _mk_h_track)
    with pytest.raises(LinkError, match="glove X failed on clean finish"):
        cli.main(["teleop", "--sim", "--seconds", "0.05"])
    assert not ce_h1_ref[0].enabled and ce_h1_ref[0].reason == "host"
    assert ce_closed == ["hand1", "glove"]
    monkeypatch.undo()

    # 3a. Teleop loop exception + failing bridge.stop() preserves primary loop error and still stops hand1.
    clock_te, base_sleep_te, reg_te = _patch_cli_clock(monkeypatch, patch_sim_link=False)
    te_h1_ref: list[SimHand1] = []
    te_x_attempts = [0]

    def _mk_g_fail_x_exc(sim=None, _clk=None):
        lnk = reg_te(orig_sim_link(sim, clock_te))
        orig_req = lnk.request

        def _req(line: str, timeout_s=None) -> str:
            if line == "X":
                te_x_attempts[0] += 1
                raise LinkError("glove X failed during exc teardown")
            return orig_req(line, timeout_s=timeout_s)

        lnk.request = _req  # type: ignore[method-assign]
        return lnk

    def _mk_h_te(clock_ms=None):
        h1 = orig_sim_hand1(clock_ms)
        te_h1_ref.append(h1)
        return h1

    te_sleeps = [0]

    def _fail_sleep_te(s: float) -> None:
        te_sleeps[0] += 1
        if te_sleeps[0] == 3:
            raise RuntimeError("teleop loop boom")
        base_sleep_te(s)

    monkeypatch.setattr(cli, "SimLink", _mk_g_fail_x_exc)
    monkeypatch.setattr(cli, "SimHand1", _mk_h_te)
    monkeypatch.setattr(cli.time, "sleep", _fail_sleep_te)
    with pytest.raises(RuntimeError, match="teleop loop boom"):
        cli.main(["teleop", "--sim", "--seconds", "1.0"])
    assert te_x_attempts[0] == 1
    assert not te_h1_ref[0].enabled and te_h1_ref[0].reason == "host"
    monkeypatch.undo()

    # 3b. Teleop bridge.start() failure before `started = True` must NOT invoke bridge.stop() or send X.
    clock_ns, _, reg_ns = _patch_cli_clock(monkeypatch, patch_sim_link=False)
    ns_stop_calls = [0]
    ns_g_cmds: list[str] = []
    ns_h_cmds: list[str] = []
    orig_bridge_stop = Bridge.stop

    def _spy_bridge_stop(self) -> None:
        ns_stop_calls[0] += 1
        orig_bridge_stop(self)

    def _mk_g_curled(sim=None, _clk=None):
        curled_sim = SimGlove(lambda _t: {"index_mcp": 50.0})
        lnk = reg_ns(orig_sim_link(curled_sim, clock_ns))
        orig_req = lnk.request

        def _req(line: str, timeout_s=None) -> str:
            ns_g_cmds.append(line.split()[0])
            return orig_req(line, timeout_s=timeout_s)

        lnk.request = _req  # type: ignore[method-assign]
        return lnk

    def _mk_h_ns(clock_ms=None):
        h1 = orig_sim_hand1(clock_ms)
        orig_req = h1.request

        def _req(line: str) -> str:
            ns_h_cmds.append(line.split()[0])
            return orig_req(line)

        h1.request = _req  # type: ignore[method-assign]
        return h1

    monkeypatch.setattr(cli, "SimLink", _mk_g_curled)
    monkeypatch.setattr(cli, "SimHand1", _mk_h_ns)
    monkeypatch.setattr(Bridge, "stop", _spy_bridge_stop)
    with pytest.raises(RuntimeError, match="open your hand"):
        cli.main(["teleop", "--sim", "--seconds", "0.5"])
    assert ns_stop_calls[0] == 0
    assert "X" not in ns_g_cmds and "X" not in ns_h_cmds
    monkeypatch.undo()

    # 4. Hold loop Exception + failing glove.stop() preserves primary loop error.
    clock_he, base_sleep_he, reg_he = _patch_cli_clock(monkeypatch, patch_sim_link=False)
    he_x_attempts = [0]

    def _mk_g_hold_fail_x(sim=None, _clk=None):
        lnk = reg_he(orig_sim_link(sim, clock_he))
        orig_req = lnk.request

        def _req(line: str, timeout_s=None) -> str:
            if line == "X":
                he_x_attempts[0] += 1
                raise LinkError("hold X failed during exc teardown")
            return orig_req(line, timeout_s=timeout_s)

        lnk.request = _req  # type: ignore[method-assign]
        return lnk

    he_sleeps = [0]

    def _fail_sleep_he(s: float) -> None:
        he_sleeps[0] += 1
        if he_sleeps[0] == 3:
            raise RuntimeError("hold loop boom")
        base_sleep_he(s)

    monkeypatch.setattr(cli, "SimLink", _mk_g_hold_fail_x)
    monkeypatch.setattr(cli.time, "sleep", _fail_sleep_he)
    with pytest.raises(RuntimeError, match="hold loop boom"):
        cli.main(["hold", "index_pip=100", "--sim", "--seconds", "1.0"])
    assert he_x_attempts[0] == 1
    monkeypatch.undo()

    # 5. CLI teleop & hold overrun clamps (`if next_t < now: next_t = now`) prevent catch-up bursts after a 60 ms stall.
    for cmd_argv in (
        ["teleop", "--sim", "--seconds", "0.20"],
        ["hold", "index_pip=100", "--sim", "--seconds", "0.20"],
    ):
        clock_ov, base_sleep_ov, reg_ov = _patch_cli_clock(monkeypatch, patch_sim_link=False)
        t_calls = [0]
        sleep_args: list[float] = []

        def _mk_g_stall(sim=None, _clk=None, _c=clock_ov, _r=reg_ov, _tc=t_calls):
            lnk = _r(orig_sim_link(sim, _c))
            orig_req = lnk.request

            def _req(line: str, timeout_s=None) -> str:
                res = orig_req(line, timeout_s=timeout_s)
                if line.startswith("T "):
                    _tc[0] += 1
                    if _tc[0] == 2:
                        # 60 ms stall (< 100 ms link timeout, 6 control periods) forces next_t < now.
                        _c.advance_ms(60.0)
                        lnk.poll()
                return res

            lnk.request = _req  # type: ignore[method-assign]
            return lnk

        def _rec_sleep(s: float, _base=base_sleep_ov, _sa=sleep_args) -> None:
            _sa.append(s)
            _base(s)

        monkeypatch.setattr(cli, "SimLink", _mk_g_stall)
        monkeypatch.setattr(cli.time, "sleep", _rec_sleep)
        assert cli.main(cmd_argv) == 0
        zero_sleeps = sum(1 for s in sleep_args if s == 0.0)
        assert zero_sleeps == 1, (cmd_argv, zero_sleeps, sleep_args)
        monkeypatch.undo()


def test_r33_pin_cli_run_finally_teardown_isolation(monkeypatch, tmp_path):
    """NEON-R32-2: pin all 3 error-isolation branches in cli.main(['run', ...])'s finally block (app/main.py:419-433):
    camera.close() error runs tracker.close() & link.close() and propagates; tracker.close() error propagates;
    and primary Runner.run() errors are never masked when camera.close() and tracker.close() both raise."""
    import numpy as np

    home_file = tmp_path / "home_run_r33.json"
    home_file.write_text(json.dumps([2048] * N))
    events: list[str] = []

    def _run_with_events(
        *,
        cam_close_exc: BaseException | None = None,
        trk_close_exc: BaseException | None = None,
        bus_down: bool = False,
        policy_exc: BaseException | None = None,
    ) -> None:
        events.clear()
        clock, _, reg = _patch_cli_clock(monkeypatch, patch_sim_link=False)
        sim = SimGlove(None, execution_mode=True)
        inner = reg(SimLink(sim, clock))
        if bus_down:
            sim.bus.power = False
            clock.advance_ms(P.CONTROL_PERIOD_MS)
            inner.poll()

        class _FakePort:
            def __init__(self, *_a, **_kw) -> None:
                pass

            def request(self, line: str, timeout_s=None) -> str:
                return inner.request(line, timeout_s=timeout_s)

            def close(self) -> None:
                events.append("link")
                inner.close()

        class _FakeCam:
            blocking = False

            def read(self):
                return np.zeros((2, 2, 3), np.uint8)

            def close(self) -> None:
                events.append("camera")
                if cam_close_exc is not None:
                    raise cam_close_exc

        class _FakeTrk:
            def read(self):
                return (0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0)

            def close(self) -> None:
                events.append("tracker")
                if trk_close_exc is not None:
                    raise trk_close_exc

        class _Policy:
            def act(self, _obs):
                if policy_exc is not None:
                    raise policy_exc
                return [0.0] * N

        monkeypatch.setattr(cli, "SerialLink", _FakePort)
        monkeypatch.setattr(cli, "RealSenseCamera", _FakeCam)
        monkeypatch.setattr(cli, "ViveTracker", _FakeTrk)
        monkeypatch.setattr(cli, "load_policy", lambda _spec: _Policy())
        try:
            cli.main(
                [
                    "run",
                    "fake:policy",
                    "--port",
                    "/dev/fake",
                    "--home",
                    str(home_file),
                    "--execution",
                    "--camera",
                    "--tracker",
                    "--seconds",
                    "0.05",
                ]
            )
        finally:
            monkeypatch.undo()

    # Case A1: clean run, camera.close() raises -> tracker.close() and link.close() still run, error propagates.
    with pytest.raises(RuntimeError, match="run camera close failed"):
        _run_with_events(cam_close_exc=RuntimeError("run camera close failed"))
    assert events == ["camera", "tracker", "link"], events

    # Case A2: clean run, both camera.close() and tracker.close() raise -> first close_err (camera) wins, all close.
    with pytest.raises(RuntimeError, match="run camera close first"):
        _run_with_events(
            cam_close_exc=RuntimeError("run camera close first"),
            trk_close_exc=RuntimeError("run tracker close second"),
        )
    assert events == ["camera", "tracker", "link"], events

    # Case B: clean run, tracker.close() raises -> link.close() still runs, tracker close error propagates.
    with pytest.raises(RuntimeError, match="run tracker close failed"):
        _run_with_events(trk_close_exc=RuntimeError("run tracker close failed"))
    assert events == ["camera", "tracker", "link"], events

    # Case C1: failing Runner.run() (bus down -> GloveError) + both closes raise -> primary GloveError unmasked!
    with pytest.raises(GloveError, match="ERR fault"):
        _run_with_events(
            cam_close_exc=RuntimeError("secondary camera close"),
            trk_close_exc=RuntimeError("secondary tracker close"),
            bus_down=True,
        )
    assert events == ["camera", "tracker", "link"], events

    # Case C2: failing policy.act() (RuntimeError) + both closes raise -> primary policy error unmasked!
    with pytest.raises(RuntimeError, match="primary policy act boom"):
        _run_with_events(
            cam_close_exc=RuntimeError("secondary camera close"),
            trk_close_exc=RuntimeError("secondary tracker close"),
            policy_exc=RuntimeError("primary policy act boom"),
        )
    assert events == ["camera", "tracker", "link"], events


def test_r33_pin_vivetracker_nonfinite_and_record_fallback_unlink(monkeypatch, tmp_path):
    """CARBON-R32-2:
    1. ViveTracker.read() (app/recorder.py:169-170) filters non-finite (NaN / +Inf / -Inf) rotation and translation
       pose matrices cleanly without emitting warnings or returning non-finite tuples.
    2. CLI record failed-fallback save (app/main.py:276-289) unlinks the temporary fallback .npz file under both
       Exception (preserving primary save_exc) and BaseException (KeyboardInterrupt)."""
    import errno
    import sys
    import tempfile
    import types
    import warnings
    from pathlib import Path

    from app.recorder import Recorder, ViveTracker

    # 1. ViveTracker.read() rejects NaN/Inf in rotation and translation with zero warnings, accepts finite matrices.
    current_mat = [
        [1.0, 0.0, 0.0, 0.1],
        [0.0, 1.0, 0.0, 0.2],
        [0.0, 0.0, 1.0, 0.3],
    ]

    class _FakePose:
        bDeviceIsConnected = True
        bPoseIsValid = True

        @property
        def mDeviceToAbsoluteTracking(self):
            return types.SimpleNamespace(m=current_mat)

    class _FakeVR:
        def getTrackedDeviceClass(self, idx: int) -> int:
            return 3 if idx == 0 else 0

        def getDeviceToAbsoluteTrackingPose(self, *_a):
            return [_FakePose()]

    shutdowns: list[int] = []
    ov = types.SimpleNamespace(
        VRApplication_Other=0,
        TrackingUniverseStanding=1,
        k_unMaxTrackedDeviceCount=4,
        TrackedDeviceClass_GenericTracker=3,
        init=lambda _mode: _FakeVR(),
        shutdown=lambda: shutdowns.append(1),
    )
    monkeypatch.setitem(sys.modules, "openvr", ov)
    tracker = ViveTracker()
    try:
        with warnings.catch_warnings(record=True) as w_ok:
            warnings.simplefilter("always")
            good = tracker.read()
        assert good is not None and len(good) == 7
        assert good[:3] == pytest.approx((0.1, 0.2, 0.3))
        assert good[3:] == pytest.approx((0.0, 0.0, 0.0, 1.0))
        assert w_ok == [], [str(w.message) for w in w_ok]

        for row, col, bad_val in (
            (0, 0, float("nan")),
            (1, 2, float("inf")),
            (2, 1, float("-inf")),
            (0, 3, float("nan")),
            (1, 3, float("inf")),
            (2, 3, float("-inf")),
        ):
            current_mat = [
                [1.0, 0.0, 0.0, 0.1],
                [0.0, 1.0, 0.0, 0.2],
                [0.0, 0.0, 1.0, 0.3],
            ]
            current_mat[row][col] = bad_val
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res = tracker.read()
            assert res is None, (row, col, bad_val, res)
            assert caught == [], (row, col, bad_val, [str(w.message) for w in caught])
    finally:
        tracker.close()
    assert shutdowns == [1]
    monkeypatch.undo()

    # 2. CLI record failed-fallback temp-file unlink under both Exception (ENOSPC) and BaseException (KeyboardInterrupt).
    real_mkstemp = tempfile.mkstemp
    for case_name, fallback_exc, expected_cls, expected_msg in (
        ("exception_enospc", OSError(errno.ENOSPC, "fallback disk full"), OSError, "primary save failed"),
        ("base_exception_kbint", KeyboardInterrupt("Ctrl-C during fallback save"), KeyboardInterrupt, "Ctrl-C during fallback save"),
    ):
        _patch_cli_clock(monkeypatch)
        created_fallbacks: list[Path] = []
        save_calls = [0]
        target_out = tmp_path / f"primary_{case_name}.npz"

        def _spy_mkstemp(*args, _real=real_mkstemp, _dir=tmp_path, _created=created_fallbacks, **kwargs):
            kwargs = {**kwargs, "dir": str(_dir)}
            fd, raw = _real(*args, **kwargs)
            _created.append(Path(raw))
            return fd, raw

        def _failing_save(self, path, _calls=save_calls, _fexc=fallback_exc, _created=created_fallbacks):
            _calls[0] += 1
            if _calls[0] == 1:
                raise OSError(errno.EACCES, "primary save failed")
            # Second call targets the temp fallback file created by mkstemp: confirm it exists before failing.
            assert len(_created) == 1 and Path(path) == _created[0] and _created[0].exists()
            raise _fexc

        monkeypatch.setattr(cli.tempfile, "mkstemp", _spy_mkstemp)
        monkeypatch.setattr(Recorder, "save", _failing_save)
        try:
            with pytest.raises(expected_cls, match=expected_msg):
                cli.main(["record", str(target_out), "--sim", "--seconds", "0.05"])
        finally:
            monkeypatch.undo()

        assert save_calls[0] == 2, case_name
        assert len(created_fallbacks) == 1, case_name
        assert not created_fallbacks[0].exists(), f"{case_name}: leaked fallback file {created_fallbacks[0]}"


# --- Round 34 (OPUS-R33-1): atomic Recorder.save() and home.json writes under ENOSPC & KeyboardInterrupt ---
def test_r34_pin_atomic_episode_and_home_saves(tmp_path, monkeypatch, capsys):
    """OPUS-R33-1:
    1. Recorder.save() writes via a sibling temp file, flushes + os.fsync()s, and commits via os.replace(),
       cleaning up the temp file on any BaseException so ENOSPC or KeyboardInterrupt mid-write/fsync/replace
       leaves any pre-existing episode byte-for-byte intact with zero stray temp files.
    2. CLI `record` integrates cleanly with atomic Recorder.save(): on ENOSPC during overwrite, the pre-existing
       episode stays intact while the new recording is salvaged to a valid fallback .npz in TMPDIR with zero stray
       temp files in either directory; on KeyboardInterrupt, the pre-existing episode stays intact with zero
       stray temp or fallback files.
    3. CLI `home` writes home.json atomically (sibling temp file + fsync + os.replace) so ENOSPC or
       KeyboardInterrupt leaves any pre-existing home.json byte-for-byte intact with zero stray temp files, while
       still echoing captured counts to stderr on OSError.
    4. Pre-link output validators reject an existing writable file inside a read-only parent directory."""
    import errno
    import hashlib
    import os
    import re
    import zipfile
    from pathlib import Path

    import numpy as np

    from app.link import HOME_COUNTS
    from app.policy import ReplayPolicy
    from app.recorder import Recorder, validate_episode_output_path

    def _sha256(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    # 1. Establish a valid initial episode and verify os.fsync() runs on successful Recorder.save().
    ep_dir = tmp_path / "episodes"
    ep_dir.mkdir()
    ep_path = ep_dir / "ep.npz"
    fallback_tmp = tmp_path / "tmpdir"
    fallback_tmp.mkdir()

    fsync_calls: list[int] = []
    real_fsync = os.fsync

    def _spy_fsync(fd: int) -> None:
        fsync_calls.append(fd)
        real_fsync(fd)

    _patch_cli_clock(monkeypatch)
    monkeypatch.setattr(os, "fsync", _spy_fsync)
    assert cli.main(["record", str(ep_path), "--sim", "--seconds", "0.05"]) == 0
    monkeypatch.undo()
    capsys.readouterr()

    assert len(fsync_calls) >= 1, "Recorder.save() must fsync before os.replace"
    orig_sha = _sha256(ep_path)
    with zipfile.ZipFile(ep_path) as zf:
        orig_members = sorted(zf.namelist())
    assert len(orig_members) == 13, orig_members
    assert [p.name for p in ep_dir.iterdir()] == ["ep.npz"]

    # 2. CLI `record` overwrite failing mid-zip (3rd write_array call) under ENOSPC and KeyboardInterrupt.
    real_write_array = np.lib.format.write_array
    real_mkstemp = cli.tempfile.mkstemp

    for case_name, exc_to_raise, expect_fallback in (
        ("enospc_mid_zip", OSError(errno.ENOSPC, "No space left on device (injected)"), True),
        ("kbint_mid_zip", KeyboardInterrupt("Ctrl-C mid-zip"), False),
    ):
        _patch_cli_clock(monkeypatch)
        monkeypatch.setenv("TMPDIR", str(fallback_tmp))
        # Direct cli.tempfile.mkstemp (without dir=) to our isolated fallback_tmp so fallback files stay hermetic.
        def _isolated_mkstemp(*args, _real=real_mkstemp, _dir=fallback_tmp, **kwargs):
            if "dir" not in kwargs or kwargs["dir"] is None:
                kwargs = {**kwargs, "dir": str(_dir)}
            return _real(*args, **kwargs)

        write_calls = [0]
        failed_once = [False]

        def _fail_3rd_write(fp, array, *args, _real=real_write_array, _cnt=write_calls, _done=failed_once, _exc=exc_to_raise, **kwargs):
            _cnt[0] += 1
            if not _done[0] and _cnt[0] == 3:
                _done[0] = True
                raise _exc
            return _real(fp, array, *args, **kwargs)

        monkeypatch.setattr(cli.tempfile, "mkstemp", _isolated_mkstemp)
        monkeypatch.setattr(np.lib.format, "write_array", _fail_3rd_write)
        try:
            with pytest.raises(type(exc_to_raise)):
                cli.main(["record", str(ep_path), "--sim", "--seconds", "0.05"])
        finally:
            monkeypatch.undo()

        # Pre-existing episode must be 100% intact with zero stray temp files in ep_dir.
        assert _sha256(ep_path) == orig_sha, case_name
        with zipfile.ZipFile(ep_path) as zf:
            assert sorted(zf.namelist()) == orig_members, case_name
        assert [p.name for p in ep_dir.iterdir()] == ["ep.npz"], (case_name, list(ep_dir.iterdir()))

        err_text = capsys.readouterr().err
        tmp_entries = sorted(fallback_tmp.iterdir())
        assert not any(p.name.endswith(".tmp.npz") for p in tmp_entries), (case_name, tmp_entries)
        if expect_fallback:
            m = re.search(r"saved fallback copy to (\S+\.npz)", err_text)
            assert m, (case_name, err_text)
            fb_path = Path(m.group(1))
            assert fb_path.exists() and fb_path.parent == fallback_tmp
            pol = ReplayPolicy(fb_path)
            assert len(pol.t) >= 1
            with zipfile.ZipFile(fb_path) as zf:
                assert sorted(zf.namelist()) == orig_members
            fb_path.unlink()
            assert list(fallback_tmp.iterdir()) == []
        else:
            assert tmp_entries == [], (case_name, tmp_entries)

    # 3. Direct Recorder.save() failure during os.fsync() and os.replace() (ENOSPC + KeyboardInterrupt).
    clock, sim, link, glove = _rig()
    rec = Recorder(glove, clock=clock, sleep=lambda s: (clock.advance_ms(s * 1000), link.poll()), require_home=False)
    rec.record(0.03)
    for fail_hook, exc in (
        ("fsync", OSError(errno.ENOSPC, "fsync ENOSPC")),
        ("fsync", KeyboardInterrupt("Ctrl-C during fsync")),
        ("replace", OSError(errno.ENOSPC, "replace ENOSPC")),
        ("replace", KeyboardInterrupt("Ctrl-C during replace")),
    ):
        if fail_hook == "fsync":
            monkeypatch.setattr(os, "fsync", lambda _fd, _e=exc: (_ for _ in ()).throw(_e))
        else:
            monkeypatch.setattr(os, "replace", lambda _s, _d, *_a, _e=exc, **_kw: (_ for _ in ()).throw(_e))
        try:
            with pytest.raises(type(exc)):
                rec.save(ep_path)
        finally:
            monkeypatch.undo()
        assert _sha256(ep_path) == orig_sha, (fail_hook, exc)
        assert [p.name for p in ep_dir.iterdir()] == ["ep.npz"], (fail_hook, list(ep_dir.iterdir()))

    # 4. Atomic home.json writes: fsync on success, and pre-existing home.json survives ENOSPC & KeyboardInterrupt
    # whether failure strikes mid-write, during fsync, or during os.replace.
    home_dir = tmp_path / "homes"
    home_dir.mkdir()
    home_path = home_dir / "home.json"
    initial_counts = [HOME_COUNTS + (i - 6) * 5 for i in range(N)]
    home_path.write_text(json.dumps(initial_counts), encoding="utf-8")
    orig_home_sha = _sha256(home_path)
    real_fdopen = os.fdopen

    for fail_hook, exc in (
        ("write", OSError(errno.ENOSPC, "home write ENOSPC")),
        ("write", KeyboardInterrupt("Ctrl-C during home write")),
        ("fsync", OSError(errno.ENOSPC, "home fsync ENOSPC")),
        ("fsync", KeyboardInterrupt("Ctrl-C during home fsync")),
        ("replace", OSError(errno.ENOSPC, "home replace ENOSPC")),
        ("replace", KeyboardInterrupt("Ctrl-C during home replace")),
    ):
        _patch_cli_clock(monkeypatch)
        if fail_hook == "write":
            def _partial_fail_fdopen(fd, *args, _real=real_fdopen, _e=exc, **kwargs):
                fh = _real(fd, *args, **kwargs)

                class _PartialFailWriter:
                    def __enter__(self):
                        fh.__enter__()
                        return self

                    def __exit__(self, *exc_info):
                        return fh.__exit__(*exc_info)

                    def write(self, s: str) -> int:
                        fh.write(s[:4])
                        fh.flush()
                        raise _e

                    def close(self) -> None:
                        fh.close()

                return _PartialFailWriter()

            monkeypatch.setattr(os, "fdopen", _partial_fail_fdopen)
        elif fail_hook == "fsync":
            monkeypatch.setattr(os, "fsync", lambda _fd, _e=exc: (_ for _ in ()).throw(_e))
        else:
            monkeypatch.setattr(os, "replace", lambda _s, _d, *_a, _e=exc, **_kw: (_ for _ in ()).throw(_e))
        try:
            with pytest.raises(type(exc)):
                cli.main(["home", "--sim", "--home", str(home_path)])
        finally:
            monkeypatch.undo()
        assert _sha256(home_path) == orig_home_sha, (fail_hook, exc)
        assert json.loads(home_path.read_text(encoding="utf-8")) == initial_counts
        assert [p.name for p in home_dir.iterdir()] == ["home.json"], (fail_hook, list(home_dir.iterdir()))
        err_home = capsys.readouterr().err
        if isinstance(exc, OSError):
            m_counts = re.search(r"captured home counts: (\[[^\]]+\])", err_home)
            assert m_counts, (fail_hook, err_home)
            captured = json.loads(m_counts.group(1))
            assert len(captured) == N and all(isinstance(c, int) for c in captured)

    # Successful home overwrite invokes os.fsync(), updates home.json, and leaves zero stray temp files.
    home_fsyncs: list[int] = []
    _patch_cli_clock(monkeypatch)
    monkeypatch.setattr(os, "fsync", lambda fd: (home_fsyncs.append(fd), real_fsync(fd)))
    assert cli.main(["home", "--sim", "--home", str(home_path)]) == 0
    monkeypatch.undo()
    capsys.readouterr()
    assert len(home_fsyncs) >= 1, "home.json atomic write must fsync before os.replace"
    assert [p.name for p in home_dir.iterdir()] == ["home.json"]
    updated_counts = json.loads(home_path.read_text(encoding="utf-8"))
    assert len(updated_counts) == N and updated_counts != initial_counts

    # 5. Pre-link validators reject existing writable files inside a read-only parent directory (sibling temp cannot be created).
    if os.geteuid() != 0:
        locked_parent = tmp_path / "locked_parent"
        locked_parent.mkdir()
        existing_ep = locked_parent / "existing.npz"
        existing_ep.write_bytes(b"ok")
        existing_home = locked_parent / "existing_home.json"
        existing_home.write_text(json.dumps([HOME_COUNTS] * N), encoding="utf-8")
        locked_parent.chmod(0o500)
        try:
            with pytest.raises(PermissionError, match="not writable"):
                validate_episode_output_path(existing_ep)
            with pytest.raises(PermissionError, match="not writable"):
                cli._validate_home_output_path(existing_home)
        finally:
            locked_parent.chmod(0o700)


# --- Round 36 (OPUS-R35-1, OPUS-R35-2): umask/mode preservation & atomic writes through live symlinks ---
def test_r36_opus_r35_1_atomic_writes_respect_umask_and_preserve_existing_mode(tmp_path, monkeypatch, capsys):
    """OPUS-R35-1: Shared atomic writer for both home.json and Recorder.save() must give new files
    (0o666 & ~umask) without momentarily widening umask to 0, and must preserve existing file modes."""
    import os
    import stat

    from app.link import HOME_COUNTS
    from app.recorder import Recorder

    def _mode(p) -> int:
        return stat.S_IMODE(os.stat(p).st_mode)

    clock, _, link, glove = _rig(cli.demo_operator)
    rec = Recorder(glove, clock=clock, sleep=lambda s: (clock.advance_ms(s * 1000), link.poll()), require_home=False)
    rec.record(0.03)

    # 1. Under umask 0o022: new files get 0o644; existing 0o664 and 0o600 files keep their modes.
    orig_umask = os.umask(0o022)
    try:
        new_home_direct = tmp_path / "new_home_direct.json"
        cli._atomic_write_text(new_home_direct, json.dumps([HOME_COUNTS] * N))
        assert _mode(new_home_direct) == 0o644

        _patch_cli_clock(monkeypatch)
        new_home_cli = tmp_path / "new_home_cli.json"
        assert cli.main(["home", "--sim", "--home", str(new_home_cli)]) == 0
        monkeypatch.undo()
        capsys.readouterr()
        assert _mode(new_home_cli) == 0o644

        new_ep_direct = rec.save(tmp_path / "new_ep_direct.npz")
        assert _mode(new_ep_direct) == 0o644

        _patch_cli_clock(monkeypatch)
        new_ep_cli = tmp_path / "new_ep_cli.npz"
        assert cli.main(["record", str(new_ep_cli), "--sim", "--seconds", "0.05"]) == 0
        monkeypatch.undo()
        capsys.readouterr()
        assert _mode(new_ep_cli) == 0o644

        # Existing 0o664 files keep 0o664 across both direct atomic writes and CLI runs.
        for existing_mode in (0o664, 0o600):
            ex_home = tmp_path / f"existing_{oct(existing_mode)}_home.json"
            ex_home.write_text(json.dumps([HOME_COUNTS] * N), encoding="utf-8")
            ex_home.chmod(existing_mode)
            cli._atomic_write_text(ex_home, json.dumps([HOME_COUNTS + 1] * N))
            assert _mode(ex_home) == existing_mode

            _patch_cli_clock(monkeypatch)
            assert cli.main(["home", "--sim", "--home", str(ex_home)]) == 0
            monkeypatch.undo()
            capsys.readouterr()
            assert _mode(ex_home) == existing_mode

            ex_ep = tmp_path / f"existing_{oct(existing_mode)}_ep.npz"
            ex_ep.write_bytes(b"placeholder")
            ex_ep.chmod(existing_mode)
            rec.save(ex_ep)
            assert _mode(ex_ep) == existing_mode

        # 2. Under umask 0o002: new files get 0o664.
        os.umask(0o002)
        u002_home = tmp_path / "u002_home.json"
        cli._atomic_write_text(u002_home, json.dumps([HOME_COUNTS] * N))
        assert _mode(u002_home) == 0o664

        _patch_cli_clock(monkeypatch)
        u002_home_cli = tmp_path / "u002_home_cli.json"
        assert cli.main(["home", "--sim", "--home", str(u002_home_cli)]) == 0
        monkeypatch.undo()
        capsys.readouterr()
        assert _mode(u002_home_cli) == 0o664

        u002_ep = rec.save(tmp_path / "u002_ep.npz")
        assert _mode(u002_ep) == 0o664

        # 3. Kernel applies active umask inside os.open(..., 0o666) with zero os.umask() calls.
        umask_calls: list[int] = []
        real_umask = os.umask

        def _spy_umask(mask: int) -> int:
            umask_calls.append(mask)
            return real_umask(mask)

        monkeypatch.setattr(os, "umask", _spy_umask)
        try:
            probe_home = tmp_path / "probe_home.json"
            cli._atomic_write_text(probe_home, json.dumps([HOME_COUNTS] * N))
            assert _mode(probe_home) == 0o664
        finally:
            monkeypatch.undo()
        assert umask_calls == [], umask_calls

        # 4. Failure in os.fchmod cleans up fd and temp file without corrupting destination.
        fchmod_target = tmp_path / "fchmod_target.json"
        orig_text = json.dumps([HOME_COUNTS] * N)
        fchmod_target.write_text(orig_text, encoding="utf-8")
        monkeypatch.setattr(os, "fchmod", lambda _fd, _m: (_ for _ in ()).throw(PermissionError("fchmod denied")))
        try:
            with pytest.raises(PermissionError, match="fchmod denied"):
                cli._atomic_write_text(fchmod_target, json.dumps([HOME_COUNTS + 5] * N))
        finally:
            monkeypatch.undo()
        assert fchmod_target.read_text(encoding="utf-8") == orig_text
        assert not any(p.name.startswith((".tmp-", f".{fchmod_target.name}.")) for p in tmp_path.iterdir())
    finally:
        os.umask(orig_umask)


def test_r36_opus_r35_2_atomic_writes_through_live_symlinks_and_refuses_bad_symlinks(tmp_path, monkeypatch, capsys):
    """OPUS-R35-2 (Option a): Both home and Recorder.save() must write atomically through live symlinks
    to regular files (preserving symlink identity and canonical target mode), while refusing broken
    symlinks, symlink loops, symlinks to directories/FIFOs, and symlinks into read-only parent directories
    before opening any serial link."""
    import errno
    import hashlib
    import os
    import stat
    import zipfile

    from app.link import HOME_COUNTS
    from app.policy import ReplayPolicy
    from app.recorder import Recorder, validate_episode_output_path

    def _mode(p) -> int:
        return stat.S_IMODE(os.stat(p).st_mode)

    target_dir = tmp_path / "canonical"
    target_dir.mkdir()
    link_dir = tmp_path / "links"
    link_dir.mkdir()

    # 1. Live symlink for `home --home link` (direct, CLI, --arm, and chained symlink).
    target_home = target_dir / "real_home.json"
    old_counts = [HOME_COUNTS + (i - 6) * 3 for i in range(N)]
    target_home.write_text(json.dumps(old_counts), encoding="utf-8")
    target_home.chmod(0o664)

    link_home = link_dir / "home_link.json"
    link_home.symlink_to(target_home)
    chain_home = link_dir / "home_chain.json"
    chain_home.symlink_to("home_link.json")  # relative chained symlink

    assert cli._validate_home_output_path(link_home) == link_home
    assert cli._validate_home_output_path(chain_home) == chain_home

    _patch_cli_clock(monkeypatch)
    assert cli.main(["home", "--sim", "--home", str(link_home)]) == 0
    monkeypatch.undo()
    capsys.readouterr()

    assert link_home.is_symlink(), "home must not replace live symlink with regular file"
    assert os.path.realpath(link_home) == os.path.realpath(target_home)
    updated_home = json.loads(target_home.read_text(encoding="utf-8"))
    assert len(updated_home) == N and updated_home != old_counts
    assert _mode(target_home) == 0o664
    assert [p.name for p in target_dir.iterdir()] == ["real_home.json"]
    assert sorted(p.name for p in link_dir.iterdir()) == ["home_chain.json", "home_link.json"]

    # Chained symlink + --arm preserves both symlinks and target mode.
    _patch_cli_clock(monkeypatch)
    assert cli.main(["home", "--sim", "--home", str(chain_home), "--arm", "thumb"]) == 0
    monkeypatch.undo()
    capsys.readouterr()
    assert chain_home.is_symlink() and link_home.is_symlink()
    assert _mode(target_home) == 0o664

    # 2. Live symlink for `validate_episode_output_path` + `Recorder.save` + CLI `record`.
    target_ep = target_dir / "real_ep.npz"
    target_ep.write_bytes(b"old-episode-placeholder")
    target_ep.chmod(0o664)

    link_ep = link_dir / "ep_link.npz"
    link_ep.symlink_to(target_ep)
    chain_ep = link_dir / "ep_chain.npz"
    chain_ep.symlink_to("ep_link.npz")

    assert validate_episode_output_path(link_ep) == link_ep
    assert validate_episode_output_path(link_dir / "ep_link") == link_ep
    assert validate_episode_output_path(chain_ep) == chain_ep

    clock, _, link, glove = _rig(cli.demo_operator)
    rec = Recorder(glove, clock=clock, sleep=lambda s: (clock.advance_ms(s * 1000), link.poll()), require_home=False)
    rec.record(0.03)
    saved = rec.save(link_ep)
    assert saved == link_ep
    assert link_ep.is_symlink(), "Recorder.save must not replace live symlink"
    assert os.path.realpath(link_ep) == os.path.realpath(target_ep)
    assert _mode(target_ep) == 0o664
    with zipfile.ZipFile(target_ep) as zf:
        assert len(zf.namelist()) == 13
    assert len(ReplayPolicy(target_ep).t) >= 1

    _patch_cli_clock(monkeypatch)
    assert cli.main(["record", str(chain_ep), "--sim", "--seconds", "0.05"]) == 0
    monkeypatch.undo()
    capsys.readouterr()
    assert chain_ep.is_symlink() and link_ep.is_symlink()
    assert _mode(target_ep) == 0o664
    assert len(ReplayPolicy(target_ep).t) >= 1
    assert sorted(p.name for p in target_dir.iterdir()) == ["real_ep.npz", "real_home.json"]
    assert not any(".tmp" in p.name for p in link_dir.iterdir())

    # 3. Atomic failure through live symlink leaves symlink and canonical target intact with zero temp files.
    orig_ep_sha = hashlib.sha256(target_ep.read_bytes()).hexdigest()
    orig_home_sha = hashlib.sha256(target_home.read_bytes()).hexdigest()
    for exc in (OSError(errno.ENOSPC, "disk full"), KeyboardInterrupt("interrupted")):
        monkeypatch.setattr(os, "replace", lambda _s, _d, *_a, _e=exc, **_kw: (_ for _ in ()).throw(_e))
        try:
            with pytest.raises(type(exc)):
                rec.save(link_ep)
            with pytest.raises(type(exc)):
                cli._atomic_write_text(link_home, json.dumps([HOME_COUNTS] * N))
        finally:
            monkeypatch.undo()
        assert link_ep.is_symlink() and hashlib.sha256(target_ep.read_bytes()).hexdigest() == orig_ep_sha
        assert link_home.is_symlink() and hashlib.sha256(target_home.read_bytes()).hexdigest() == orig_home_sha
        assert sorted(p.name for p in target_dir.iterdir()) == ["real_ep.npz", "real_home.json"]

    # 4. Symlink living in a read-only dir pointing to a writable canonical target STILL succeeds
    # because temp file and os.replace operate in target_dir, not the symlink's dir.
    ro_link_dir = tmp_path / "ro_link_dir"
    ro_link_dir.mkdir()
    ro_link_home = ro_link_dir / "home.json"
    ro_link_home.symlink_to(target_home)
    ro_link_ep = ro_link_dir / "ep.npz"
    ro_link_ep.symlink_to(target_ep)
    if os.geteuid() != 0:
        ro_link_dir.chmod(0o500)
        try:
            assert cli._validate_home_output_path(ro_link_home) == ro_link_home
            assert validate_episode_output_path(ro_link_ep) == ro_link_ep
            _patch_cli_clock(monkeypatch)
            assert cli.main(["home", "--sim", "--home", str(ro_link_home)]) == 0
            monkeypatch.undo()
            capsys.readouterr()
            assert ro_link_home.is_symlink() and _mode(target_home) == 0o664
            rec.save(ro_link_ep)
            assert ro_link_ep.is_symlink() and _mode(target_ep) == 0o664
        finally:
            ro_link_dir.chmod(0o700)

    # 5. Bad symlinks: broken, symlink loop, symlink -> directory, symlink -> FIFO,
    # symlink -> writable file in read-only parent dir, and symlink -> read-only file.
    broken_home = link_dir / "broken_home.json"
    broken_home.symlink_to(target_dir / "missing_home.json")
    broken_ep = link_dir / "broken_ep.npz"
    broken_ep.symlink_to(target_dir / "missing_ep.npz")

    loop_a_home = link_dir / "loop_a.json"
    loop_b_home = link_dir / "loop_b.json"
    loop_a_home.symlink_to(loop_b_home)
    loop_b_home.symlink_to(loop_a_home)

    loop_a_ep = link_dir / "loop_a.npz"
    loop_b_ep = link_dir / "loop_b.npz"
    loop_a_ep.symlink_to(loop_b_ep)
    loop_b_ep.symlink_to(loop_a_ep)

    some_dir = target_dir / "subdir"
    some_dir.mkdir()
    dir_link_home = link_dir / "dir_home.json"
    dir_link_home.symlink_to(some_dir)
    dir_link_ep = link_dir / "dir_ep.npz"
    dir_link_ep.symlink_to(some_dir)
    dir_link_ep_noext = link_dir / "dir_ep_noext"
    dir_link_ep_noext.symlink_to(some_dir)

    fifo_target = target_dir / "pipe_target"
    os.mkfifo(fifo_target)
    fifo_link_home = link_dir / "fifo_home.json"
    fifo_link_home.symlink_to(fifo_target)
    fifo_link_ep = link_dir / "fifo_ep.npz"
    fifo_link_ep.symlink_to(fifo_target)

    for bad_h in (broken_home, loop_a_home, dir_link_home, fifo_link_home):
        with pytest.raises(ValueError):
            cli._validate_home_output_path(bad_h)
        with pytest.raises(ValueError):
            cli._atomic_write_text(bad_h, "[]")
    for bad_e in (broken_ep, loop_a_ep, dir_link_ep, dir_link_ep_noext, fifo_link_ep):
        with pytest.raises(ValueError):
            validate_episode_output_path(bad_e)

    ro_target_dir = tmp_path / "ro_target_dir"
    ro_target_dir.mkdir()
    writable_in_ro_home = ro_target_dir / "home_in_ro.json"
    writable_in_ro_home.write_text(json.dumps(old_counts), encoding="utf-8")
    writable_in_ro_home.chmod(0o644)
    writable_in_ro_ep = ro_target_dir / "ep_in_ro.npz"
    writable_in_ro_ep.write_bytes(b"locked-parent-ep")
    writable_in_ro_ep.chmod(0o644)

    link_to_ro_parent_home = link_dir / "link_to_ro_parent.json"
    link_to_ro_parent_home.symlink_to(writable_in_ro_home)
    link_to_ro_parent_ep = link_dir / "link_to_ro_parent.npz"
    link_to_ro_parent_ep.symlink_to(writable_in_ro_ep)

    ro_file_home = target_dir / "ro_file_home.json"
    ro_file_home.write_text(json.dumps(old_counts), encoding="utf-8")
    ro_file_ep = target_dir / "ro_file_ep.npz"
    ro_file_ep.write_bytes(b"ro-file-ep")
    link_to_ro_file_home = link_dir / "link_to_ro_file.json"
    link_to_ro_file_home.symlink_to(ro_file_home)
    link_to_ro_file_ep = link_dir / "link_to_ro_file.npz"
    link_to_ro_file_ep.symlink_to(ro_file_ep)

    bad_argvs = [
        ["home", "--sim", "--home", str(broken_home)],
        ["home", "--sim", "--home", str(loop_a_home)],
        ["home", "--sim", "--home", str(dir_link_home)],
        ["home", "--sim", "--home", str(fifo_link_home)],
        ["record", str(broken_ep), "--sim", "--seconds", "0.05"],
        ["record", str(loop_a_ep), "--sim", "--seconds", "0.05"],
        ["record", str(dir_link_ep), "--sim", "--seconds", "0.05"],
        ["record", str(dir_link_ep_noext), "--sim", "--seconds", "0.05"],
        ["record", str(fifo_link_ep), "--sim", "--seconds", "0.05"],
    ]

    if os.geteuid() != 0:
        ro_target_dir.chmod(0o500)
        ro_file_home.chmod(0o400)
        ro_file_ep.chmod(0o400)
        try:
            for bad_h in (link_to_ro_parent_home, link_to_ro_file_home):
                with pytest.raises(PermissionError):
                    cli._validate_home_output_path(bad_h)
            for bad_e in (link_to_ro_parent_ep, link_to_ro_file_ep):
                with pytest.raises(PermissionError):
                    validate_episode_output_path(bad_e)

            bad_argvs.extend([
                ["home", "--sim", "--home", str(link_to_ro_parent_home)],
                ["home", "--sim", "--home", str(link_to_ro_file_home)],
                ["record", str(link_to_ro_parent_ep), "--sim", "--seconds", "0.05"],
                ["record", str(link_to_ro_file_ep), "--sim", "--seconds", "0.05"],
            ])

            opens: list[str] = []
            monkeypatch.setattr(cli, "SimLink", lambda *_a, **_kw: opens.append("sim"))
            monkeypatch.setattr(cli, "SerialLink", lambda *_a, **_kw: opens.append("serial"))
            try:
                for argv in bad_argvs:
                    with pytest.raises(SystemExit) as exc_info:
                        cli.main(argv)
                    assert exc_info.value.code == 2, (argv, exc_info.value.code)
                    err = capsys.readouterr().err
                    assert "Traceback" not in err, (argv, err)
                assert opens == [], opens
            finally:
                monkeypatch.undo()

            assert json.loads(writable_in_ro_home.read_text(encoding="utf-8")) == old_counts
            assert writable_in_ro_ep.read_bytes() == b"locked-parent-ep"
            assert link_to_ro_parent_home.is_symlink() and link_to_ro_parent_ep.is_symlink()
        finally:
            ro_target_dir.chmod(0o700)
            ro_file_home.chmod(0o600)
            ro_file_ep.chmod(0o600)
    else:
        opens = []
        monkeypatch.setattr(cli, "SimLink", lambda *_a, **_kw: opens.append("sim"))
        monkeypatch.setattr(cli, "SerialLink", lambda *_a, **_kw: opens.append("serial"))
        try:
            for argv in bad_argvs:
                with pytest.raises(SystemExit) as exc_info:
                    cli.main(argv)
                assert exc_info.value.code == 2, (argv, exc_info.value.code)
            assert opens == [], opens
        finally:
            monkeypatch.undo()


# --- Round 37 (NEON-R36-1..2, CARBON-R36-1..4, OPUS-R36-1..2): POSIX traversal, zero-umask atomic IO,
#     direct atomic_write guards, ValueError save-salvage, and 255-byte NAME_MAX filenames ---
def test_r37_reject_nonexistent_parent_dotdot_traversal_and_allow_valid_dotdot(tmp_path, monkeypatch, capsys):
    """NEON-R36-1 / CARBON-R36-1: Paths with '..' after a non-existent ancestor (e.g. rw/ghost/../target)
    must be rejected with ValueError before mkdir or opening any hardware link, leaving zero ghost dirs
    and preserving live symlinks, FIFOs, 0o444/0o600 files, and existing home --arm counts. Valid '..'
    traversals across existing directories and directory symlinks must continue to work with POSIX semantics."""
    import os
    import stat
    from pathlib import Path

    from app.io_utils import atomic_write, validate_output_path
    from app.link import HOME_COUNTS
    from app.recorder import validate_episode_output_path

    rw = tmp_path / "rw"
    sub = rw / "sub"
    other = tmp_path / "other"
    other_sub = other / "deep"
    ro_dir = tmp_path / "ro_dir"
    for d in (rw, sub, other, other_sub, ro_dir):
        d.mkdir(parents=True)

    # Fixtures under rw/sub: live symlink (0o600 target), FIFO, 0o444 file, calibrated home.json, subdir.
    real_home = sub / "real_home.json"
    orig_counts = [HOME_COUNTS + (i - 6) * 4 for i in range(N)]
    real_home.write_text(json.dumps(orig_counts), encoding="utf-8")
    real_home.chmod(0o600)
    live_link = sub / "live_link.json"
    live_link.symlink_to(real_home)

    fifo = sub / "pipe.npz"
    os.mkfifo(fifo)

    ro_file = sub / "ro.json"
    ro_file.write_text("keep-me", encoding="utf-8")

    cal_home = sub / "cal.json"
    cal_counts = [HOME_COUNTS + 12] * N
    cal_home.write_text(json.dumps(cal_counts), encoding="utf-8")

    existing_dir = sub / "dir_target"
    existing_dir.mkdir()

    # Valid existing directory symlink: rw/dir_link -> other/deep, so rw/dir_link/../target resolves to other/target.
    dir_link = rw / "dir_link"
    dir_link.symlink_to(other_sub)
    other_real = other / "real_other.json"
    other_real.write_text(json.dumps(orig_counts), encoding="utf-8")
    other_real.chmod(0o660)
    other_link = other / "link_other.json"
    other_link.symlink_to(other_real)

    try:
        if os.geteuid() != 0:
            ro_file.chmod(0o444)
            ro_dir.chmod(0o555)

        ghost_cases = [
            (rw / "ghost_sym" / ".." / "sub" / "live_link.json", rw / "ghost_sym"),
            (rw / "ghost_fifo" / ".." / "sub" / "pipe.npz", rw / "ghost_fifo"),
            (rw / "ghost_ro" / ".." / "sub" / "ro.json", rw / "ghost_ro"),
            (rw / "ghost_cal" / ".." / "sub" / "cal.json", rw / "ghost_cal"),
            (rw / "ghost_dir" / ".." / "sub" / "dir_target", rw / "ghost_dir"),
            (rw / "ghost_rodir" / ".." / ".." / "ro_dir" / "out.json", rw / "ghost_rodir"),
            (rw / "ghost_nested" / "inner" / ".." / "sub" / "live_link.json", rw / "ghost_nested"),
        ]
        for bad_path, ghost_dir in ghost_cases:
            with pytest.raises(ValueError, match=r"\.\."):
                validate_output_path(bad_path, label="home path")
            with pytest.raises(ValueError, match=r"\.\."):
                validate_episode_output_path(bad_path)
            with pytest.raises(ValueError, match=r"\.\."):
                atomic_write(bad_path, lambda fh: fh.write(b"nope"), label="home path")
            assert not ghost_dir.exists(), f"ghost directory materialized: {ghost_dir}"

        # Pre-link CLI rejection with zero link opens, zero ghost dirs, and intact targets.
        opens: list[str] = []
        monkeypatch.setattr(cli, "SimLink", lambda *_a, **_kw: opens.append("sim"))
        monkeypatch.setattr(cli, "SerialLink", lambda *_a, **_kw: opens.append("serial"))
        cli_bad_argvs = [
            ["home", "--sim", "--home", str(rw / "g_cli1" / ".." / "sub" / "live_link.json")],
            ["home", "--sim", "--arm", "thumb", "--home", str(rw / "g_cli2" / ".." / "sub" / "cal.json")],
            ["record", str(rw / "g_cli3" / ".." / "sub" / "pipe.npz"), "--sim", "--seconds", "0.05"],
            ["home", "--sim", "--home", str(rw / "g_cli4" / ".." / ".." / "ro_dir" / "h.json")],
        ]
        try:
            for argv in cli_bad_argvs:
                with pytest.raises(SystemExit) as exc_info:
                    cli.main(argv)
                assert exc_info.value.code == 2, (argv, exc_info.value.code)
                assert "Traceback" not in capsys.readouterr().err
            assert opens == [], opens
        finally:
            monkeypatch.undo()

        # Verify every target and filesystem invariant remained 100% untouched.
        for gname in ("g_cli1", "g_cli2", "g_cli3", "g_cli4"):
            assert not (rw / gname).exists()
        assert live_link.is_symlink()
        assert json.loads(real_home.read_text(encoding="utf-8")) == orig_counts
        assert stat.S_IMODE(os.stat(real_home).st_mode) == 0o600
        assert stat.S_ISFIFO(os.lstat(fifo).st_mode)
        assert ro_file.read_text(encoding="utf-8") == "keep-me"
        if os.geteuid() != 0:
            assert stat.S_IMODE(os.stat(ro_file).st_mode) == 0o444
        assert json.loads(cal_home.read_text(encoding="utf-8")) == cal_counts
        assert existing_dir.is_dir()

        # Positive cases: valid '..' across existing directory and across existing directory symlink.
        existing_sub = rw / "existing_sub"
        existing_sub.mkdir()
        valid_dotdot_cal = existing_sub / ".." / "sub" / "cal.json"
        _patch_cli_clock(monkeypatch)
        assert cli.main(["home", "--sim", "--arm", "thumb", "--home", str(valid_dotdot_cal)]) == 0
        monkeypatch.undo()
        capsys.readouterr()
        updated_cal = json.loads(cal_home.read_text(encoding="utf-8"))
        # Non-thumb finger joints must keep their prior calibration counts (not reset to 2048).
        for idx, name in enumerate(P.JOINT_NAMES):
            if not name.startswith("thumb"):
                assert updated_cal[idx] == HOME_COUNTS + 12, (name, updated_cal[idx])

        # Symlink-before-'..' POSIX semantics: rw/dir_link/../link_other.json writes through other/link_other.json
        # to other/real_other.json, preserving symlink identity and 0o660 mode.
        via_dir_link = dir_link / ".." / "link_other.json"
        _patch_cli_clock(monkeypatch)
        assert cli.main(["home", "--sim", "--home", str(via_dir_link)]) == 0
        monkeypatch.undo()
        capsys.readouterr()
        assert other_link.is_symlink()
        assert stat.S_IMODE(os.stat(other_real).st_mode) == 0o660
        assert json.loads(other_real.read_text(encoding="utf-8")) != orig_counts

        # Relative '../out.json' from an existing working directory also works.
        prev_cwd = os.getcwd()
        os.chdir(existing_sub)
        try:
            rel_out = Path("..") / "rel_ok.json"
            assert validate_output_path(rel_out, label="home path") == rel_out
            atomic_write(rel_out, lambda fh: fh.write("ok"), mode="w", encoding="utf-8", label="home path")
            assert (rw / "rel_ok.json").read_text(encoding="utf-8") == "ok"
        finally:
            os.chdir(prev_cwd)
    finally:
        ro_file.chmod(0o600)
        ro_dir.chmod(0o700)


def test_r37_zero_umask_calls_and_concurrent_mkdir_thread_safety(tmp_path, monkeypatch, capsys):
    """CARBON-R36-2: app/io_utils.py must never call os.umask(), keeping concurrent atomic_write + mkdir
    threads completely race-free under umask(0o002) (100% 0o775 dirs and 0o664 files), while opening
    existing-target sibling temps with private mode 0o600 before fchmod."""
    import ast
    import os
    import stat
    import threading
    from pathlib import Path

    from app import io_utils
    from app.link import HOME_COUNTS
    from app.recorder import Recorder

    # 1. Static check: app/io_utils.py has zero os.umask references and no _current_umask / _UMASK_LOCK.
    io_src = Path(io_utils.__file__).read_text(encoding="utf-8")
    tree = ast.parse(io_src)
    umask_refs = [
        node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute) and node.attr == "umask"
    ]
    assert umask_refs == [], f"app/io_utils.py must not reference os.umask: {umask_refs}"
    assert not hasattr(io_utils, "_current_umask")
    assert not hasattr(io_utils, "_UMASK_LOCK")

    # 2. Runtime spy: zero os.umask() calls across atomic_write, CLI home, and Recorder.save.
    orig_umask = os.umask(0o002)
    try:
        umask_calls: list[int] = []
        real_umask = os.umask

        def _spy_umask(mask: int) -> int:
            umask_calls.append(mask)
            return real_umask(mask)

        monkeypatch.setattr(os, "umask", _spy_umask)
        try:
            io_utils.atomic_write(tmp_path / "direct.json", lambda fh: fh.write("[]"), mode="w", encoding="utf-8")
            _patch_cli_clock(monkeypatch)
            assert cli.main(["home", "--sim", "--home", str(tmp_path / "cli_home.json")]) == 0
            capsys.readouterr()
            clock, _, link, glove = _rig(cli.demo_operator)
            rec = Recorder(glove, clock=clock, sleep=lambda s: (clock.advance_ms(s * 1000), link.poll()), require_home=False)
            rec.record(0.03)
            rec.save(tmp_path / "ep.npz")
        finally:
            monkeypatch.undo()
        assert umask_calls == [], f"unexpected os.umask() calls: {umask_calls}"
        for p in (tmp_path / "direct.json", tmp_path / "cli_home.json", tmp_path / "ep.npz"):
            assert stat.S_IMODE(os.stat(p).st_mode) == 0o664, (p, oct(stat.S_IMODE(os.stat(p).st_mode)))

        # 3. Existing 0o600 target opens sibling temp with mode 0o600 (never momentarily 0o644/0o664).
        secret = tmp_path / "secret.json"
        secret.write_text(json.dumps([HOME_COUNTS] * N), encoding="utf-8")
        secret.chmod(0o600)
        open_modes: list[int] = []
        real_open = os.open

        def _spy_open(path, flags, mode=0o777, *args, **kwargs):
            if Path(path).name.startswith(".tmp-"):
                open_modes.append(mode)
            return real_open(path, flags, mode, *args, **kwargs)

        monkeypatch.setattr(os, "open", _spy_open)
        try:
            cli._atomic_write_text(secret, json.dumps([HOME_COUNTS + 1] * N))
            cli._atomic_write_text(tmp_path / "brand_new.json", json.dumps([HOME_COUNTS] * N))
        finally:
            monkeypatch.undo()
        assert open_modes == [0o600, 0o666], open_modes
        assert stat.S_IMODE(os.stat(secret).st_mode) == 0o600
        assert stat.S_IMODE(os.stat(tmp_path / "brand_new.json").st_mode) == 0o664

        # 4. Concurrent atomic_write + mkdir stress under umask(0o002): zero 0o700 dir or 0o600 file races.
        race_root = tmp_path / "concurrent"
        race_root.mkdir()
        bad_dirs: list[tuple[str, str]] = []
        bad_files: list[tuple[str, str]] = []
        errors: list[BaseException] = []
        lock = threading.Lock()
        barrier = threading.Barrier(8)

        def _worker(tid: int) -> None:
            try:
                barrier.wait()
                for i in range(60):
                    d = race_root / f"t{tid}_{i}"
                    if tid % 2 == 0:
                        f = d / "out.json"
                        io_utils.atomic_write(f, lambda fh: fh.write(b"ok"))
                        dm = stat.S_IMODE(os.stat(d).st_mode)
                        fm = stat.S_IMODE(os.stat(f).st_mode)
                        if dm != 0o775:
                            with lock:
                                bad_dirs.append((str(d), oct(dm)))
                        if fm != 0o664:
                            with lock:
                                bad_files.append((str(f), oct(fm)))
                    else:
                        d.mkdir()
                        dm = stat.S_IMODE(os.stat(d).st_mode)
                        if dm != 0o775:
                            with lock:
                                bad_dirs.append((str(d), oct(dm)))
            except BaseException as exc:
                with lock:
                    errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(tid,)) for tid in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == [], errors
        assert bad_dirs == [], f"concurrent mkdir mode races: {bad_dirs[:5]}"
        assert bad_files == [], f"concurrent file mode races: {bad_files[:5]}"
    finally:
        os.umask(orig_umask)


def test_r37_direct_atomic_write_enforces_validation_guards(tmp_path):
    """NEON-R36-2 / CARBON-R36-3: Direct calls to atomic_write() and _atomic_write_text() must enforce
    the same guards as validate_output_path(): reject 0o444/0o400 files & symlinks to them, trailing
    directory slashes, embedded NUL bytes, symlink-loop ancestors, and non-regular files."""
    import os
    import stat

    from app.io_utils import atomic_write

    # 1. Trailing slashes and directory-only strings.
    trailing_base = tmp_path / "trailing_dir"
    for bad_str in (
        str(trailing_base) + "/",
        str(trailing_base) + "\\",
        str(tmp_path / "sub") + "/.",
        str(tmp_path / "sub") + "/..",
        "",
        ".",
        "..",
        str(tmp_path / "bad\x00name.json"),
    ):
        with pytest.raises(ValueError):
            atomic_write(bad_str, lambda fh: fh.write(b"x"))
        with pytest.raises(ValueError):
            cli._atomic_write_text(bad_str, "x")
    assert not trailing_base.exists()

    # 2. Symlink-loop ancestor raises ValueError (not raw OSError ELOOP).
    loop_self = tmp_path / "loop_self"
    loop_self.symlink_to(loop_self)
    loop_a = tmp_path / "loop_a"
    loop_b = tmp_path / "loop_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    for bad_loop in (loop_self / "a.json", loop_a / "sub" / "b.json"):
        with pytest.raises(ValueError, match="symlink loop"):
            atomic_write(bad_loop, lambda fh: fh.write(b"x"))
        with pytest.raises(ValueError, match="symlink loop"):
            cli._atomic_write_text(bad_loop, "x")

    # 3. Direct 0o444 / 0o400 regular files and live symlinks to 0o444 files are refused with PermissionError.
    if os.geteuid() != 0:
        ro_444 = tmp_path / "ro444.json"
        ro_444.write_text("stay-444", encoding="utf-8")
        ro_400 = tmp_path / "ro400.json"
        ro_400.write_text("stay-400", encoding="utf-8")
        ro_link = tmp_path / "ro_link.json"
        ro_link.symlink_to(ro_444)
        ro_444.chmod(0o444)
        ro_400.chmod(0o400)
        try:
            for target in (ro_444, ro_400, ro_link):
                with pytest.raises(PermissionError, match="not writable"):
                    atomic_write(target, lambda fh: fh.write(b"clobbered"))
                with pytest.raises(PermissionError, match="not writable"):
                    cli._atomic_write_text(target, "clobbered")
            assert ro_444.read_text(encoding="utf-8") == "stay-444"
            assert stat.S_IMODE(os.stat(ro_444).st_mode) == 0o444
            assert ro_400.read_text(encoding="utf-8") == "stay-400"
            assert ro_link.is_symlink()
            assert not any(p.name.startswith(".tmp-") for p in tmp_path.iterdir())
        finally:
            ro_444.chmod(0o600)
            ro_400.chmod(0o600)


def test_r37_save_salvage_catches_mid_run_value_errors_for_record_and_home(tmp_path, monkeypatch, capsys):
    """CARBON-R36-4 / OPUS-R36-1: Mid-run destination mutations that raise ValueError (broken symlink,
    target replaced by directory or FIFO, parent replaced by regular file) or PermissionError (target
    chmod 0o444) must trigger the fallback .npz copy for `record` and stderr captured-count dump for `home`."""
    import os
    import re
    import shutil
    from pathlib import Path

    from app.link import HOME_COUNTS, GloveClient
    from app.policy import ReplayPolicy
    from app.recorder import Recorder

    fallback_tmp = tmp_path / "fallback_tmp"
    fallback_tmp.mkdir()
    real_mkstemp = cli.tempfile.mkstemp

    def _isolated_mkstemp(*args, **kwargs):
        if "dir" not in kwargs or kwargs["dir"] is None:
            kwargs = {**kwargs, "dir": str(fallback_tmp)}
        return real_mkstemp(*args, **kwargs)

    # 1. `record` mid-run mutations: broken symlink, replaced by dir, parent replaced by file, replaced by FIFO.
    real_record = Recorder.record
    for case in ("broken_symlink", "target_to_dir", "parent_to_file", "target_to_fifo"):
        case_dir = tmp_path / f"rec_{case}"
        sub = case_dir / "sub"
        sub.mkdir(parents=True)
        if case == "broken_symlink":
            real_ep = sub / "real.npz"
            real_ep.write_bytes(b"placeholder")
            ep_out = sub / "latest.npz"
            ep_out.symlink_to(real_ep)

            def _mutate(_real=real_ep) -> None:
                _real.unlink()
        elif case == "target_to_dir":
            ep_out = sub / "demo.npz"

            def _mutate(_p=ep_out) -> None:
                _p.mkdir()
        elif case == "parent_to_file":
            ep_out = sub / "demo.npz"

            def _mutate(_sub=sub) -> None:
                shutil.rmtree(_sub)
                _sub.write_text("not-a-dir", encoding="utf-8")
        else:
            ep_out = sub / "demo.npz"

            def _mutate(_p=ep_out) -> None:
                os.mkfifo(_p)

        recorded_n = [0]

        def _record_then_mutate(self, secs: float, _m=_mutate, _n=recorded_n) -> None:
            real_record(self, secs)
            _n[0] = len(self.joint)
            _m()

        _patch_cli_clock(monkeypatch)
        monkeypatch.setattr(cli.tempfile, "mkstemp", _isolated_mkstemp)
        monkeypatch.setattr(Recorder, "record", _record_then_mutate)
        try:
            with pytest.raises(ValueError):
                cli.main(["record", str(ep_out), "--sim", "--seconds", "0.05"])
        finally:
            monkeypatch.undo()

        err = capsys.readouterr().err
        m = re.search(r"saved fallback copy to (\S+\.npz)", err)
        assert m, (case, err)
        fb = Path(m.group(1))
        assert fb.exists() and fb.parent == fallback_tmp
        pol = ReplayPolicy(fb)
        assert len(pol.t) == recorded_n[0] >= 1
        fb.unlink()
        assert list(fallback_tmp.iterdir()) == [], (case, list(fallback_tmp.iterdir()))

    # 2. `home` mid-run mutations after Z: broken symlink, replaced by dir, parent replaced by file, 0o444 target.
    real_set_home = GloveClient.set_home
    home_cases = ["broken_symlink", "target_to_dir", "parent_to_file"]
    if os.geteuid() != 0:
        home_cases.append("target_to_0444")

    for case in home_cases:
        case_dir = tmp_path / f"home_{case}"
        sub = case_dir / "sub"
        sub.mkdir(parents=True)
        expected_exc = PermissionError if case == "target_to_0444" else ValueError
        cleanup_ro: Path | None = None
        if case == "broken_symlink":
            real_h = sub / "real.json"
            real_h.write_text(json.dumps([HOME_COUNTS] * N), encoding="utf-8")
            h_out = sub / "home.json"
            h_out.symlink_to(real_h)

            def _h_mutate(_real=real_h) -> None:
                _real.unlink()
        elif case == "target_to_dir":
            h_out = sub / "home.json"

            def _h_mutate(_p=h_out) -> None:
                _p.mkdir()
        elif case == "parent_to_file":
            h_out = sub / "home.json"

            def _h_mutate(_sub=sub) -> None:
                shutil.rmtree(_sub)
                _sub.write_text("not-a-dir", encoding="utf-8")
        else:
            h_out = sub / "home.json"
            h_out.write_text(json.dumps([HOME_COUNTS] * N), encoding="utf-8")
            cleanup_ro = h_out

            def _h_mutate(_p=h_out) -> None:
                _p.chmod(0o444)

        def _set_home_then_mutate(self, *args, _m=_h_mutate, **kwargs):
            res = real_set_home(self, *args, **kwargs)
            _m()
            return res

        _patch_cli_clock(monkeypatch)
        monkeypatch.setattr(GloveClient, "set_home", _set_home_then_mutate)
        try:
            with pytest.raises(expected_exc):
                cli.main(["home", "--sim", "--home", str(h_out)])
        finally:
            monkeypatch.undo()
            if cleanup_ro is not None:
                cleanup_ro.chmod(0o600)

        err = capsys.readouterr().err
        m_counts = re.search(r"captured home counts: (\[[^\]]+\])", err)
        assert m_counts, (case, err)
        captured = json.loads(m_counts.group(1))
        assert len(captured) == N and all(isinstance(c, int) for c in captured)


def test_r37_name_max_255_byte_filenames_succeed_and_overlong_rejected_pre_link(tmp_path, monkeypatch, capsys):
    """OPUS-R36-2: Short fixed-length temp filenames allow full 255-byte home.json and .npz names (including
    short symlinks targeting 255-byte files) to validate and save cleanly without ENAMETOOLONG, while >255-byte
    names (including normalized .npz suffix and multibyte UTF-8) are rejected pre-link with exit 2."""
    import os

    from app.policy import ReplayPolicy
    from app.recorder import validate_episode_output_path

    try:
        name_max = os.pathconf(tmp_path, "PC_NAME_MAX")
    except (AttributeError, OSError, ValueError):
        name_max = 255
    assert name_max >= 255

    # 1. Exact 255-byte home.json, 255-byte .npz (explicit & stem-normalized), and short link -> 255-byte target.
    home_255 = tmp_path / ("h" * (name_max - len(".json")) + ".json")
    assert len(os.fsencode(home_255.name)) == name_max
    ep_255_explicit = tmp_path / ("e" * (name_max - len(".npz")) + ".npz")
    assert len(os.fsencode(ep_255_explicit.name)) == name_max
    ep_255_stem = tmp_path / ("s" * (name_max - len(".npz")))
    assert len(os.fsencode(ep_255_stem.name + ".npz")) == name_max

    assert cli._validate_home_output_path(home_255) == home_255
    assert validate_episode_output_path(ep_255_explicit) == ep_255_explicit
    assert validate_episode_output_path(ep_255_stem) == ep_255_stem.with_name(ep_255_stem.name + ".npz")

    _patch_cli_clock(monkeypatch)
    assert cli.main(["home", "--sim", "--home", str(home_255)]) == 0
    assert cli.main(["record", str(ep_255_explicit), "--sim", "--seconds", "0.05"]) == 0
    assert cli.main(["record", str(ep_255_stem), "--sim", "--seconds", "0.05"]) == 0
    monkeypatch.undo()
    capsys.readouterr()

    assert len(json.loads(home_255.read_text(encoding="utf-8"))) == N
    assert len(ReplayPolicy(ep_255_explicit).t) >= 1
    assert len(ReplayPolicy(ep_255_stem.with_name(ep_255_stem.name + ".npz")).t) >= 1

    # Short symlink pointing to a 255-byte canonical target saves cleanly without ENAMETOOLONG.
    short_link = tmp_path / "short.json"
    short_link.symlink_to(home_255)
    home_255.chmod(0o660)
    _patch_cli_clock(monkeypatch)
    assert cli.main(["home", "--sim", "--home", str(short_link)]) == 0
    monkeypatch.undo()
    capsys.readouterr()
    assert short_link.is_symlink()
    assert len(json.loads(home_255.read_text(encoding="utf-8"))) == N
    assert not any(p.name.startswith(".tmp-") for p in tmp_path.iterdir())

    # 2. >NAME_MAX filenames (ASCII 256 bytes, normalized .npz 256 bytes, multibyte UTF-8 > 255 bytes, and
    #    overlong missing directory component) are rejected pre-link with ValueError / exit 2 and zero link opens.
    over_home = tmp_path / ("x" * (name_max - len(".json") + 1) + ".json")
    over_ep_stem = tmp_path / ("y" * (name_max - len(".npz") + 1))  # + ".npz" == name_max + 1
    over_utf8 = tmp_path / ("é" * ((name_max // 2) + 1) + ".json")  # > name_max UTF-8 bytes
    over_dir = tmp_path / "new_parent" / ("d" * (name_max + 1)) / "home.json"

    for bad_h in (over_home, over_utf8, over_dir):
        with pytest.raises(ValueError, match="name limit"):
            cli._validate_home_output_path(bad_h)
    with pytest.raises(ValueError, match="name limit"):
        validate_episode_output_path(over_ep_stem)

    opens: list[str] = []
    monkeypatch.setattr(cli, "SimLink", lambda *_a, **_kw: opens.append("sim"))
    monkeypatch.setattr(cli, "SerialLink", lambda *_a, **_kw: opens.append("serial"))
    try:
        for argv in (
            ["home", "--sim", "--home", str(over_home)],
            ["home", "--sim", "--home", str(over_utf8)],
            ["home", "--sim", "--home", str(over_dir)],
            ["record", str(over_ep_stem), "--sim", "--seconds", "0.05"],
        ):
            with pytest.raises(SystemExit) as exc_info:
                cli.main(argv)
            assert exc_info.value.code == 2, (argv, exc_info.value.code)
            assert "Traceback" not in capsys.readouterr().err
        assert opens == [], opens
    finally:
        monkeypatch.undo()
    assert not (tmp_path / "new_parent").exists()


# --- R38 (OPUS-R37-1): PC_PATH_MAX preflight for destination and sibling atomic temp paths ---


def _make_dir_of_byte_len(base: Path, target_len: int, tag: str, *, pad_char: str = "p") -> Path:
    """Create a nested directory under `base / tag` with exact encoded byte length `target_len`.

    Uses `divmod(need - 2, 50)` so the final component length `rem` is always in `[1, 50]` for every
    starting path length mod 50 (never hitting `rem == 0`; OPUS-R47-2).
    """
    import os

    cur = base / tag
    cur.mkdir(parents=True, exist_ok=True)
    start_len = len(os.fsencode(str(cur)))
    need = target_len - start_len
    assert need >= 2, (start_len, target_len)
    k, r0 = divmod(need - 2, 50)
    rem = r0 + 1
    assert 1 <= rem <= 50, (start_len, target_len, k, rem)
    for _ in range(k):
        cur = cur / ("d" * 49)
        cur.mkdir()
    cur = cur / (pad_char * rem)
    cur.mkdir()
    assert len(os.fsencode(str(cur))) == target_len
    return cur


def test_r38_path_max_preflight_validates_destination_and_sibling_temp(tmp_path, monkeypatch, capsys):
    """OPUS-R37-1: Output path preflight must enforce PC_PATH_MAX (with safe OS fallback) for BOTH the resolved
    destination path AND the sibling atomic temp path (including missing ancestor tails, normalized .npz suffix,
    and symlink expansion), rejecting overlong paths pre-link with exit 2 and zero hardware link opens."""
    import os
    from pathlib import Path

    from app import io_utils
    from app.link import HOME_COUNTS
    from app.policy import ReplayPolicy
    from app.recorder import validate_episode_output_path

    real_root = Path(os.path.realpath(tmp_path))
    path_max = io_utils._dir_path_max(real_root)
    assert path_max >= 256

    tmp_home_len = len(os.fsencode(io_utils._sample_temp_name(".tmp")))  # 25 B
    tmp_ep_len = len(os.fsencode(io_utils._sample_temp_name(".tmp.npz")))  # 29 B
    assert (tmp_home_len, tmp_ep_len) == (25, 29)

    # 1. Positive boundary: sibling temp at exact path_max - 1 succeeds end-to-end for both `record` and `home`,
    #    and a long leaf destination at exact path_max - 1 (with shorter temp) also succeeds end-to-end.
    ep_fit_dir = _make_dir_of_byte_len(real_root, path_max - 1 - 1 - tmp_ep_len, "ep_fit")
    ep_fit = ep_fit_dir / "e.npz"
    assert len(os.fsencode(str(ep_fit_dir / io_utils._sample_temp_name(".tmp.npz")))) == path_max - 1

    home_fit_dir = _make_dir_of_byte_len(real_root, path_max - 1 - 1 - tmp_home_len, "hm_fit")
    home_fit = home_fit_dir / "h.json"
    assert len(os.fsencode(str(home_fit_dir / io_utils._sample_temp_name(".tmp")))) == path_max - 1

    long_leaf_dir = _make_dir_of_byte_len(real_root, path_max - 1 - 1 - 80, "ll_fit")
    long_leaf_home = long_leaf_dir / ("a" * 75 + ".json")  # 80 B leaf -> dest == path_max - 1, tmp << path_max
    assert len(os.fsencode(str(long_leaf_home))) == path_max - 1

    assert validate_episode_output_path(ep_fit) == ep_fit
    assert cli._validate_home_output_path(home_fit) == home_fit
    assert cli._validate_home_output_path(long_leaf_home) == long_leaf_home

    _patch_cli_clock(monkeypatch)
    try:
        assert cli.main(["record", str(ep_fit), "--sim", "--seconds", "0.05"]) == 0
        assert cli.main(["home", "--sim", "--home", str(home_fit)]) == 0
        assert cli.main(["home", "--sim", "--home", str(long_leaf_home)]) == 0
    finally:
        monkeypatch.undo()
    capsys.readouterr()
    assert len(ReplayPolicy(ep_fit).t) >= 1
    assert len(json.loads(home_fit.read_text(encoding="utf-8"))) == N
    assert len(json.loads(long_leaf_home.read_text(encoding="utf-8"))) == N

    # 2. Negative: destination fits (< path_max) but sibling atomic temp hits path_max (existing & non-existing).
    ep_tmp_over_dir = _make_dir_of_byte_len(real_root, path_max - 1 - tmp_ep_len, "ep_ovr")
    ep_tmp_over = ep_tmp_over_dir / "e.npz"
    assert len(os.fsencode(str(ep_tmp_over))) < path_max
    assert len(os.fsencode(str(ep_tmp_over_dir / io_utils._sample_temp_name(".tmp.npz")))) == path_max

    home_tmp_over_dir = _make_dir_of_byte_len(real_root, path_max - 1 - tmp_home_len, "hm_ovr")
    home_tmp_over_new = home_tmp_over_dir / "h.json"
    home_tmp_over_existing = home_tmp_over_dir / "ex.json"
    home_tmp_over_existing.write_text(json.dumps([HOME_COUNTS] * N), encoding="utf-8")
    assert len(os.fsencode(str(home_tmp_over_new))) < path_max
    assert len(os.fsencode(str(home_tmp_over_dir / io_utils._sample_temp_name(".tmp")))) == path_max

    # 3. Negative: destination itself >= path_max while sibling temp < path_max (both existing and missing parents,
    #    plus stem normalization adding ".npz"). Must report "path limit", NOT misleading "name limit".
    dest_over_exist_dir = _make_dir_of_byte_len(real_root, path_max - 1 - 80, "de_ovr")
    dest_over_exist_home = dest_over_exist_dir / ("b" * 75 + ".json")  # 80 B <= NAME_MAX, dest == path_max
    assert len(os.fsencode(str(dest_over_exist_home))) == path_max
    assert len(os.fsencode(str(dest_over_exist_dir / io_utils._sample_temp_name(".tmp")))) < path_max

    # Multibyte UTF-8 filename: character count < path_max, UTF-8 byte length >= path_max (kills len(str) mutant).
    utf8_dir = _make_dir_of_byte_len(real_root, path_max - 1 - 50, "u8_ovr")
    utf8_name = "é" * 23 + ".json"  # 28 chars, 51 UTF-8 bytes -> chars < path_max, bytes == path_max + 1
    utf8_dest_over = utf8_dir / utf8_name
    assert len(str(utf8_dest_over)) < path_max and len(os.fsencode(str(utf8_dest_over))) == path_max + 1

    # Missing parent component <= NAME_MAX whose lstat(cur/part) hits ENAMETOOLONG via PATH_MAX.
    lstat_parent_over = dest_over_exist_dir / ("q" * 80) / "h.json"
    assert len(os.fsencode("q" * 80)) <= 255 and len(os.fsencode(str(dest_over_exist_dir / ("q" * 80)))) == path_max

    ep_stem_over_dir = _make_dir_of_byte_len(real_root, path_max - 1 - 79, "st_ovr")
    ep_stem_over = ep_stem_over_dir / ("s" * 76)  # raw < path_max, + ".npz" == path_max + 1
    assert len(os.fsencode(str(ep_stem_over))) < path_max
    assert len(os.fsencode(str(ep_stem_over) + ".npz")) == path_max + 1

    missing_base = _make_dir_of_byte_len(real_root, path_max - 60, "ms_ovr")
    missing_tail_dest_over = missing_base / "miss_a" / "miss_b" / ("m" * 75 + ".json")
    missing_tail_ep_over = missing_base / "miss_c" / "miss_d" / ("m" * 50) / "ep.npz"
    missing_tail_tmp_over_dir = _make_dir_of_byte_len(real_root, path_max - 1 - tmp_home_len - 5, "mt_ovr")
    missing_tail_tmp_over = missing_tail_tmp_over_dir / "abcd" / "h.json"  # dest < path_max, tmp == path_max
    assert len(os.fsencode(str(missing_tail_tmp_over))) < path_max
    assert len(os.fsencode(str(missing_tail_tmp_over.parent / io_utils._sample_temp_name(".tmp")))) == path_max

    # 4. Symlinks:
    #    (a) Short live leaf symlink -> deep regular file whose sibling temp == path_max: rejected pre-link.
    short_link_to_deep_file = real_root / "short_to_deep.json"
    short_link_to_deep_file.symlink_to(home_tmp_over_existing)
    #    (b) Short directory symlink -> deep existing dir whose sibling temp == path_max: rejected pre-link.
    short_link_to_deep_dir = real_root / "short_dir_lnk"
    short_link_to_deep_dir.symlink_to(ep_tmp_over_dir)
    ep_via_dir_symlink = short_link_to_deep_dir / "e.npz"
    assert len(os.fsencode(str(ep_via_dir_symlink))) < path_max
    #    (c) Deep live leaf symlink (< path_max) -> short regular file: allowed and saves cleanly!
    short_real_home = real_root / "short_real.json"
    short_real_home.write_text(json.dumps([HOME_COUNTS] * N), encoding="utf-8")
    deep_link_to_short_file = home_tmp_over_dir / "ok.json"
    deep_link_to_short_file.symlink_to(short_real_home)
    assert cli._validate_home_output_path(deep_link_to_short_file) == deep_link_to_short_file
    _patch_cli_clock(monkeypatch)
    try:
        assert cli.main(["home", "--sim", "--home", str(deep_link_to_short_file)]) == 0
    finally:
        monkeypatch.undo()
    capsys.readouterr()
    assert deep_link_to_short_file.is_symlink()

    # Verify dir_fd atomic writes succeed end-to-end even when a legacy full-string sibling temp would hit path_max
    # (R51 POSIX dir_fd architectural reset: openat/renameat operate on short <= 255 B leaf/temp names inside parent_fd).
    _patch_cli_clock(monkeypatch)
    try:
        for ok_home in (home_tmp_over_new, home_tmp_over_existing, missing_tail_tmp_over, short_link_to_deep_file):
            assert cli._validate_home_output_path(ok_home) == ok_home
            assert cli.main(["home", "--sim", "--home", str(ok_home)]) == 0
            capsys.readouterr()
            assert len(json.loads(ok_home.read_text(encoding="utf-8"))) == N
        assert short_link_to_deep_file.is_symlink()
        for ok_ep in (ep_tmp_over, ep_via_dir_symlink):
            assert validate_episode_output_path(ok_ep) == ok_ep
            assert cli.main(["record", str(ok_ep), "--sim", "--seconds", "0.05"]) == 0
            capsys.readouterr()
            assert len(ReplayPolicy(ok_ep).t) >= 1
        assert short_link_to_deep_dir.is_symlink()
    finally:
        monkeypatch.undo()

    # Verify direct validator and direct atomic_write STILL reject every caller path >= PATH_MAX with "path limit".
    for bad_home in (
        dest_over_exist_home,
        utf8_dest_over,
        lstat_parent_over,
        missing_tail_dest_over,
    ):
        with pytest.raises(ValueError, match="path limit"):
            cli._validate_home_output_path(bad_home)
        with pytest.raises(ValueError, match="path limit"):
            cli._atomic_write_text(bad_home, "[]")

    for bad_ep in (ep_stem_over, missing_tail_ep_over):
        with pytest.raises(ValueError, match="path limit"):
            validate_episode_output_path(bad_ep)
    with pytest.raises(ValueError, match="path limit"):
        io_utils.atomic_write(dest_over_exist_home, lambda fh: fh.write(b"x"), suffix=".tmp", label="home path")

    # Verify CLI rejects EVERY over-PATH_MAX case pre-link with exit 2 and ZERO hardware link opens.
    opens: list[str] = []
    monkeypatch.setattr(cli, "SimLink", lambda *_a, **_kw: opens.append("sim"))
    monkeypatch.setattr(cli, "SerialLink", lambda *_a, **_kw: opens.append("serial"))
    try:
        for argv in (
            ["home", "--sim", "--home", str(dest_over_exist_home)],
            ["home", "--sim", "--home", str(utf8_dest_over)],
            ["home", "--sim", "--home", str(lstat_parent_over)],
            ["home", "--sim", "--home", str(missing_tail_dest_over)],
            ["record", str(ep_stem_over), "--sim", "--seconds", "0.05"],
            ["record", str(missing_tail_ep_over), "--sim", "--seconds", "0.05"],
        ):
            with pytest.raises(SystemExit) as exc_info:
                cli.main(argv)
            assert exc_info.value.code == 2, (argv, exc_info.value.code)
            err_text = capsys.readouterr().err
            assert "Traceback" not in err_text
            assert "path limit" in err_text, (argv, err_text)
        assert opens == [], opens
    finally:
        monkeypatch.undo()

    # Zero missing directories were created for rejected paths.
    assert not (missing_base / "miss_a").exists()
    assert not (missing_base / "miss_c").exists()

    # 5. Safe OS fallback when os.pathconf raises OSError, plus custom queried PC_PATH_MAX limit.
    real_pathconf = os.pathconf

    def _failing_pathconf(path, name):
        if name == "PC_PATH_MAX":
            raise OSError("pathconf unavailable")
        return real_pathconf(path, name)

    monkeypatch.setattr(os, "pathconf", _failing_pathconf)
    try:
        assert io_utils._dir_path_max(real_root) == io_utils._DEFAULT_PATH_MAX
    finally:
        monkeypatch.undo()

    tight_limit = len(os.fsencode(str(real_root / "episode_long.npz")))  # h.json fits (<), episode_long.npz hits ==!

    def _tight_pathconf(path, name):
        if name == "PC_PATH_MAX":
            return tight_limit
        return real_pathconf(path, name)

    monkeypatch.setattr(os, "pathconf", _tight_pathconf)
    try:
        assert cli._validate_home_output_path(real_root / "h.json") == real_root / "h.json"
        with pytest.raises(ValueError, match=rf"path limit \({tight_limit} bytes\)"):
            validate_episode_output_path(real_root / "episode_long.npz")
    finally:
        monkeypatch.undo()


# --- R39 (OPUS-R38-3, NEON-R38-1/2, CARBON-R38-1/2): kernel-exact preflight & deep-cwd home --arm ---


def test_r39_io_utils_kernel_exact_preflight_relative_long_symlink_and_error_type(tmp_path, monkeypatch, capsys):
    """OPUS-R38-3 + NEON-R38-1 + CARBON-R38-2:
    (a) Relative paths enforce both destination and sibling-temp PC_PATH_MAX (killing the relative temp deletion mutant);
    (b) Long-link-text ('./'-padded) ancestor symlinks match kernel ENAMETOOLONG exactly with 0 stray directories;
    (c) Writable live leaf symlinks whose canonical realpath (or dest.parent) >= PATH_MAX raise ValueError('path limit'),
        never PermissionError('is not writable'), and fall back to cur's real PC_PATH_MAX when dest.parent >= PATH_MAX."""
    import errno
    import os
    from pathlib import Path

    from app import io_utils
    from app.link import HOME_COUNTS
    from app.recorder import validate_episode_output_path

    real_root = Path(os.path.realpath(tmp_path))
    path_max = io_utils._dir_path_max(real_root)
    tmp_home_name = io_utils._sample_temp_name(".tmp")
    tmp_ep_name = io_utils._sample_temp_name(".tmp.npz")
    tmp_home_len = len(os.fsencode(tmp_home_name))  # 25 B
    tmp_ep_len = len(os.fsencode(tmp_ep_name))  # 29 B

    def _rel_dir_of_byte_len(target_len: int) -> Path:
        parts: list[str] = []
        total = 0
        while total + 50 < target_len:
            parts.append("r" * 49)
            total += 50
        rem = target_len - total
        assert 1 <= rem <= 200
        parts.append("q" * rem)
        rel = Path(*parts)
        assert len(os.fsencode(str(rel))) == target_len
        return rel

    # --- (a) Relative paths: both destination AND sibling temp checks (real path_max + tight monkeypatched PC_PATH_MAX) ---
    import shutil

    rel_base = real_root / "rel_case"
    rel_base.mkdir()
    rel_exist_dir = _rel_dir_of_byte_len(path_max - 1 - tmp_ep_len)
    rel_exist_ep = rel_exist_dir / "e.npz"  # len(dest) < path_max, len(tmp_dest) == path_max
    assert len(os.fsencode(str(rel_exist_ep))) < path_max
    assert len(os.fsencode(str(rel_exist_dir / tmp_ep_name))) == path_max

    rel_miss_top = Path("miss_top")
    rel_miss_dir = rel_miss_top / _rel_dir_of_byte_len(path_max - 1 - tmp_ep_len - len("miss_top/"))
    rel_miss_ep = rel_miss_dir / "e.npz"  # missing dirs, len(dest) < path_max, len(tmp_dest) == path_max
    assert len(os.fsencode(str(rel_miss_ep))) < path_max
    assert len(os.fsencode(str(rel_miss_dir / tmp_ep_name))) == path_max

    rel_dest_over_dir = _rel_dir_of_byte_len(path_max - 1 - 60)
    rel_dest_over = rel_dest_over_dir / ("f" * 55 + ".json")  # len(dest) == path_max, len(tmp_dest) < path_max
    assert len(os.fsencode(str(rel_dest_over))) == path_max
    assert len(os.fsencode(str(rel_dest_over_dir / tmp_home_name))) < path_max

    opens: list[str] = []
    monkeypatch.chdir(rel_base)
    monkeypatch.setattr(cli, "SimLink", lambda *_a, **_kw: opens.append("sim"))
    monkeypatch.setattr(cli, "SerialLink", lambda *_a, **_kw: opens.append("serial"))
    try:
        rel_exist_dir.mkdir(parents=True)
        rel_dest_over_dir.mkdir(parents=True, exist_ok=True)
        # Under POSIX dir_fd (R51), valid < path_max relative paths succeed cleanly even when legacy full-path temp == path_max!
        for rel_ep in (rel_exist_ep, rel_miss_ep):
            assert validate_episode_output_path(rel_ep) == rel_ep
            io_utils.atomic_write(rel_ep, lambda fh: fh.write(b"ok"), suffix=".tmp.npz", label="episode output path")
            assert rel_ep.read_bytes() == b"ok"
        shutil.rmtree(rel_miss_top, ignore_errors=True)
        with pytest.raises(ValueError, match="path limit"):
            cli._validate_home_output_path(rel_dest_over)
        with pytest.raises(SystemExit) as exc_info:
            cli.main(["home", "--sim", "--home", str(rel_dest_over)])
        assert exc_info.value.code == 2
        assert "path limit" in capsys.readouterr().err
        assert opens == []

        # Tight monkeypatched PC_PATH_MAX (< kernel MAXPATHLEN): rejects relative caller paths >= tight_rel_limit!
        real_pathconf = os.pathconf
        tight_rel_limit = len(os.fsencode("sub/episode_long.npz"))
        assert tight_rel_limit < path_max
        monkeypatch.setattr(
            os,
            "pathconf",
            lambda p, name: tight_rel_limit if name == "PC_PATH_MAX" else real_pathconf(p, name),
        )
        assert cli._validate_home_output_path(Path("sub/h.json")) == Path("sub/h.json")
        with pytest.raises(ValueError, match=rf"path limit \({tight_rel_limit} bytes\)"):
            validate_episode_output_path(Path("sub/episode_long.npz"))
        with pytest.raises(ValueError, match=rf"path limit \({tight_rel_limit} bytes\)"):
            io_utils.atomic_write(Path("sub/episode_long.npz"), lambda fh: fh.write(b"x"), suffix=".tmp.npz", label="episode output path")
        assert not Path("sub").exists()
    finally:
        shutil.rmtree(rel_exist_dir.parts[0], ignore_errors=True)
        shutil.rmtree(rel_dest_over_dir.parts[0], ignore_errors=True)
        shutil.rmtree(rel_miss_top, ignore_errors=True)
        monkeypatch.undo()

    # --- (b) Long-link-text ('./'-padded) ancestor symlinks: 0 mismatches vs kernel os.lstat(out) across ALL byte lengths ---
    sw_root = real_root / "sw"
    sw_real_even = sw_root / "real"
    sw_real_odd = sw_root / "real1"
    sw_real_even.mkdir(parents=True)
    sw_real_odd.mkdir(parents=True)
    # Sweep every single byte length L in [path_max - 72, path_max - 1] (covering both even & odd L).
    long_ep_name = "n" * 48 + ".npz"  # 52 B filename: isolates kernel ENAMETOOLONG on out itself
    assert len(os.fsencode(long_ep_name)) > tmp_ep_len
    kernel_rejected_existing = 0
    kernel_rejected_missing = 0
    kernel_rejected_long_dest_only = 0
    max_accepted_existing_L = 0
    max_accepted_missing_L = 0
    max_accepted_long_missing_L = 0

    def _lstat_fits(cand: Path) -> bool:
        try:
            os.lstat(cand)
            return True
        except FileNotFoundError:
            return True
        except OSError as exc:
            assert exc.errno == errno.ENAMETOOLONG
            return False

    for L in range(max(6, path_max - 72), path_max):
        target_dir_name = "real" if L % 2 == 0 else "real1"
        target_dir = sw_real_even if L % 2 == 0 else sw_real_odd
        k = (L - len(target_dir_name)) // 2
        link_text = "./" * k + target_dir_name
        assert len(os.fsencode(link_text)) == L
        lnk = sw_root / f"lnk_{L}"
        lnk.symlink_to(link_text)

        # (b1) Existing directory: matches kernel os.lstat(ep_exist_dir_path) 1-to-1!
        ep_exist_dir_path = lnk / "e.npz"
        if _lstat_fits(ep_exist_dir_path):
            assert validate_episode_output_path(ep_exist_dir_path) == ep_exist_dir_path
            max_accepted_existing_L = L
        else:
            kernel_rejected_existing += 1
            with pytest.raises(ValueError, match="path limit"):
                validate_episode_output_path(ep_exist_dir_path)
            with pytest.raises(ValueError, match="path limit"):
                io_utils.atomic_write(ep_exist_dir_path, lambda fh: fh.write(b"x"), suffix=".tmp.npz", label="episode output path")

        # (b2) Missing tail directory: lnk / "m" / "e.npz" matches kernel os.lstat(ep_miss_tail_path) 1-to-1!
        miss_dir = lnk / "m"
        ep_miss_tail_path = miss_dir / "e.npz"
        if _lstat_fits(ep_miss_tail_path):
            assert validate_episode_output_path(ep_miss_tail_path) == ep_miss_tail_path
            max_accepted_missing_L = L
        else:
            kernel_rejected_missing += 1
            with pytest.raises(ValueError, match="path limit"):
                validate_episode_output_path(ep_miss_tail_path)
            with pytest.raises(ValueError, match="path limit"):
                io_utils.atomic_write(ep_miss_tail_path, lambda fh: fh.write(b"x"), suffix=".tmp.npz", label="episode output path")
            assert not (target_dir / "m").exists()  # zero stray directories created!

        # (b3) Missing tail directory with long destination name (52 B): matches kernel os.lstat(long_miss_path) 1-to-1!
        miss_dir_long = lnk / "m2"
        long_miss_path = miss_dir_long / long_ep_name
        if _lstat_fits(long_miss_path):
            assert validate_episode_output_path(long_miss_path) == long_miss_path
            max_accepted_long_missing_L = L
        else:
            kernel_rejected_long_dest_only += 1
            with pytest.raises(ValueError, match="path limit"):
                validate_episode_output_path(long_miss_path)
            with pytest.raises(ValueError, match="path limit"):
                io_utils.atomic_write(long_miss_path, lambda fh: fh.write(b"x"), suffix=".tmp.npz", label="episode output path")
            assert not (target_dir / "m2").exists()  # zero stray directories created!

    # On macOS/XNU (where link text + remaining path is bounded by MAXPATHLEN), verify we exercised the exact
    # rejection window AND that CLI rejects pre-link with zero opens AND that max accepted L actually writes cleanly.
    if kernel_rejected_existing > 0:
        assert kernel_rejected_missing > 0
        assert kernel_rejected_long_dest_only > 0
        ok_path = sw_root / f"lnk_{max_accepted_existing_L}" / "e.npz"
        ok_target_dir = sw_real_even if max_accepted_existing_L % 2 == 0 else sw_real_odd
        io_utils.atomic_write(ok_path, lambda fh: fh.write(b"ok"), suffix=".tmp.npz", label="episode output path")
        assert (ok_target_dir / "e.npz").read_bytes() == b"ok"
        ok_long_miss = sw_root / f"lnk_{max_accepted_long_missing_L}" / "m2" / long_ep_name
        ok_long_target_dir = sw_real_even if max_accepted_long_missing_L % 2 == 0 else sw_real_odd
        io_utils.atomic_write(ok_long_miss, lambda fh: fh.write(b"ok-long"), suffix=".tmp.npz", label="episode output path")
        assert (ok_long_target_dir / "m2" / long_ep_name).read_bytes() == b"ok-long"
        shutil.rmtree(ok_long_target_dir / "m2")
        (sw_real_even / "e.npz").write_bytes(b"ok")
        (sw_real_odd / "e.npz").write_bytes(b"ok")
        bad_exist_path = sw_root / f"lnk_{max_accepted_existing_L + 1}" / "e.npz"
        opens.clear()
        monkeypatch.setattr(cli, "SimLink", lambda *_a, **_kw: opens.append("sim"))
        monkeypatch.setattr(cli, "SerialLink", lambda *_a, **_kw: opens.append("serial"))
        try:
            with pytest.raises(ValueError, match="path limit"):
                validate_episode_output_path(bad_exist_path)
            with pytest.raises(SystemExit) as exc_info:
                cli.main(["record", str(bad_exist_path), "--sim", "--seconds", "0.05"])
            assert exc_info.value.code == 2
            assert "path limit" in capsys.readouterr().err

            bad_miss_path = sw_root / f"lnk_{max_accepted_missing_L + 1}" / "m" / "e.npz"
            with pytest.raises(SystemExit) as exc_info:
                cli.main(["record", str(bad_miss_path), "--sim", "--seconds", "0.05"])
            assert exc_info.value.code == 2
            assert "path limit" in capsys.readouterr().err

            bad_long_miss_path = sw_root / f"lnk_{max_accepted_long_missing_L + 1}" / "m2" / long_ep_name
            with pytest.raises(SystemExit) as exc_info:
                cli.main(["record", str(bad_long_miss_path), "--sim", "--seconds", "0.05"])
            assert exc_info.value.code == 2
            assert "path limit" in capsys.readouterr().err
            assert opens == []
            assert not (sw_real_even / "m").exists() and not (sw_real_odd / "m").exists()
            assert not (sw_real_even / "m2").exists() and not (sw_real_odd / "m2").exists()
        finally:
            monkeypatch.undo()

    # --- (c) Deep live leaf symlinks: kernel-stat-able chains SUCCEED via dir_fd, while kernel-ENAMETOOLONG
    #     targets still raise ValueError (NEVER PermissionError) and honor custom PC_PATH_MAX fallback ---
    c1_base = real_root / "c1_leaf_over"
    c1_base.mkdir()
    rdir_c1 = _rel_dir_of_byte_len(path_max - 10)  # len(rdir_c1 / "h2.json") == path_max - 2 < path_max
    monkeypatch.chdir(c1_base)
    try:
        rdir_c1.mkdir(parents=True)
        target_name = "newfile12.json"  # len(rdir_c1 / target_name) == path_max + 5 >= path_max
        old_cwd_c1 = Path.cwd()
        os.chdir(rdir_c1)
        try:
            Path(target_name).write_text(json.dumps([HOME_COUNTS] * N), encoding="utf-8")
            Path(target_name).chmod(0o644)
            Path("h2.json").symlink_to(target_name)
        finally:
            os.chdir(old_cwd_c1)
        Path("lnk.json").symlink_to(rdir_c1 / "h2.json")
        assert len(os.fsencode(str(rdir_c1 / "h2.json"))) < path_max
        assert len(os.fsencode(str(rdir_c1 / target_name))) >= path_max
        assert os.stat("lnk.json").st_size > 0
        # Kernel os.stat("lnk.json") succeeds -> dir_fd resolves & atomically updates target_name preserving lnk.json!
        assert cli._validate_home_output_path("lnk.json") == Path("lnk.json")
        cli._atomic_write_text("lnk.json", json.dumps([HOME_COUNTS + 1] * N))
        assert Path("lnk.json").is_symlink() and json.loads(Path("lnk.json").read_text(encoding="utf-8"))[0] == HOME_COUNTS + 1
    finally:
        shutil.rmtree(rdir_c1.parts[0], ignore_errors=True)
        monkeypatch.undo()

    c2_base = real_root / "c2_base"
    c2_base.mkdir()
    rdir_c2 = _rel_dir_of_byte_len(path_max - 30)
    z_sub = "z" * 60
    monkeypatch.chdir(c2_base)
    try:
        rdir_c2.mkdir(parents=True)
        old_cwd = Path.cwd()
        os.chdir(rdir_c2)
        try:
            Path(z_sub).mkdir()
            (Path(z_sub) / "target.json").write_text(json.dumps([HOME_COUNTS] * N), encoding="utf-8")
            (Path(z_sub) / "target.json").chmod(0o644)
            Path("hop2.json").symlink_to(Path(z_sub) / "target.json")
        finally:
            os.chdir(old_cwd)
        Path("short_sym.json").symlink_to(rdir_c2 / "hop2.json")
        assert os.stat("short_sym.json").st_size > 0
        # Kernel-valid chained leaf symlink succeeds cleanly via dir_fd!
        assert cli._validate_home_output_path("short_sym.json") == Path("short_sym.json")
        cli._atomic_write_text("short_sym.json", json.dumps([HOME_COUNTS + 2] * N))
        assert Path("short_sym.json").is_symlink() and json.loads(Path("short_sym.json").read_text(encoding="utf-8"))[0] == HOME_COUNTS + 2

        # Verify custom PC_PATH_MAX fallback when os.pathconf(dest.parent, "PC_PATH_MAX") fails with ENAMETOOLONG.
        real_pathconf = os.pathconf
        custom_cur_limit = 10  # strictly smaller than len("short_sym.json") == 14

        def _cur_only_pathconf(path, name):
            if name == "PC_PATH_MAX":
                if len(os.fsencode(str(path))) >= path_max:
                    raise OSError(errno.ENAMETOOLONG, "File name too long")
                return custom_cur_limit
            return real_pathconf(path, name)

        monkeypatch.setattr(os, "pathconf", _cur_only_pathconf)
        with pytest.raises(ValueError, match=rf"path limit \({custom_cur_limit} bytes\)"):
            cli._validate_home_output_path("short_sym.json")
    finally:
        shutil.rmtree(rdir_c2.parts[0], ignore_errors=True)
        monkeypatch.undo()


def test_r39_home_arm_relative_path_in_deep_cwd(tmp_path, monkeypatch, capsys):
    """NEON-R38-2 + CARBON-R38-1: `home --arm` must use `_validate_and_resolve`'s validated `dest` directly
    (never `os.path.realpath(home_path)`) so valid relative `--home` paths in deep working directories
    (len(cwd) == path_max - 15 < path_max) succeed identically across `home`, `home --arm` (brand-new and
    existing), `info --home`, `record`, and `atomic_write`, while still following live symlinks and `..`."""
    import os
    from pathlib import Path

    from app import io_utils
    from app.link import HOME_COUNTS
    from app.policy import ReplayPolicy

    real_root = Path(os.path.realpath(tmp_path))
    path_max = io_utils._dir_path_max(real_root)

    target_len = path_max - 15  # e.g. 1009 B on macOS (< 1024)
    deep_dir = _make_dir_of_byte_len(real_root, target_len, "deep_cwd", pad_char="c")

    rel_home = "my_calibrated_home.json"  # 23 B -> len(realpath) == path_max + 9 >= path_max
    assert len(os.fsencode(str(deep_dir / rel_home))) >= path_max

    monkeypatch.chdir(deep_dir)
    _patch_cli_clock(monkeypatch)
    try:
        # 1. Brand-new `home --arm index` in deep cwd succeeds (no ENAMETOOLONG from os.path.realpath).
        assert cli.main(["home", "--sim", "--arm", "index", "--home", rel_home]) == 0
        capsys.readouterr()
        counts_1 = json.loads(Path(rel_home).read_text(encoding="utf-8"))
        assert len(counts_1) == N

        # 2. Full `home` overwrites cleanly, then seed distinct non-thumb counts and update only `--arm thumb`.
        assert cli.main(["home", "--sim", "--home", rel_home]) == 0
        capsys.readouterr()
        seeded = [HOME_COUNTS + 17 if not name.startswith("thumb") else HOME_COUNTS - 23 for name in P.JOINT_NAMES]
        Path(rel_home).write_text(json.dumps(seeded), encoding="utf-8")

        assert cli.main(["home", "--sim", "--arm", "thumb", "--home", rel_home]) == 0
        capsys.readouterr()
        merged = json.loads(Path(rel_home).read_text(encoding="utf-8"))
        assert len(merged) == N
        for idx, name in enumerate(P.JOINT_NAMES):
            if not name.startswith("thumb"):
                assert merged[idx] == HOME_COUNTS + 17, (name, merged[idx])

        # 3. `info --home`, `record` (with nested relative path), and direct `atomic_write` all succeed identically.
        assert cli.main(["info", "--sim", "--home", rel_home]) == 0
        capsys.readouterr()
        assert cli.main(["record", "sub/ep.npz", "--sim", "--seconds", "0.05"]) == 0
        capsys.readouterr()
        assert len(ReplayPolicy(Path("sub/ep.npz")).t) >= 1
        io_utils.atomic_write("direct_rel.json", lambda fh: fh.write(b"[]"), label="home path")
        assert Path("direct_rel.json").read_bytes() == b"[]"
    finally:
        monkeypatch.undo()

    # 4. Live symlink and `..` traversal still load and preserve existing counts under `home --arm`.
    short_dir = real_root / "arm_sym_test"
    sub_dir = short_dir / "sub"
    sub_dir.mkdir(parents=True)
    real_home = short_dir / "real_home.json"
    seeded_sym = [HOME_COUNTS + 19 if not name.startswith("index") else HOME_COUNTS - 11 for name in P.JOINT_NAMES]
    real_home.write_text(json.dumps(seeded_sym), encoding="utf-8")
    sym_home = short_dir / "sym_home.json"
    sym_home.symlink_to(real_home)

    _patch_cli_clock(monkeypatch)
    try:
        assert cli.main(["home", "--sim", "--arm", "index", "--home", str(sym_home)]) == 0
        capsys.readouterr()
        assert sym_home.is_symlink()
        after_sym = json.loads(real_home.read_text(encoding="utf-8"))
        for idx, name in enumerate(P.JOINT_NAMES):
            if not name.startswith("index"):
                assert after_sym[idx] == HOME_COUNTS + 19, (name, after_sym[idx])

        # Re-seed and update via `..` traversal (`sub/../real_home.json`).
        real_home.write_text(json.dumps(seeded_sym), encoding="utf-8")
        assert cli.main(["home", "--sim", "--arm", "index", "--home", str(sub_dir / ".." / "real_home.json")]) == 0
        capsys.readouterr()
        after_dotdot = json.loads(real_home.read_text(encoding="utf-8"))
        for idx, name in enumerate(P.JOINT_NAMES):
            if not name.startswith("index"):
                assert after_dotdot[idx] == HOME_COUNTS + 19, (name, after_dotdot[idx])
    finally:
        monkeypatch.undo()


# --- R40 (CARBON-R39-1 / OPUS-R39-1): deep-cwd relative `..` and ancestor directory symlinks ---


def test_r40_deep_cwd_relative_dotdot_and_ancestor_symlink_paths(tmp_path, monkeypatch, capsys):
    """CARBON-R39-1 / OPUS-R39-1: In a deep working directory (len(cwd) == path_max - 15 < path_max),
    relative paths traversing `..` or relative ancestor directory symlinks (`../h.json`, `../out.npz`,
    `sub/../h2.json`, `lnk/ep.npz`, `lnk/m/ep.npz`, `ss2/../via_sym_up.json`) must not be falsely rejected
    via os.path.realpath() prepending os.getcwd(), and must succeed identically across `home`, `home --arm`
    (new and existing), `info --home`, `record`, and `atomic_write`, while symlinks whose expanded kernel
    target hits ENAMETOOLONG are still rejected pre-link."""
    import errno
    import os
    from pathlib import Path

    from app import io_utils
    from app.link import HOME_COUNTS
    from app.policy import ReplayPolicy
    from app.recorder import validate_episode_output_path

    real_root = Path(os.path.realpath(tmp_path))
    path_max = io_utils._dir_path_max(real_root)

    target_len = path_max - 15
    deep_dir = _make_dir_of_byte_len(real_root, target_len, "deep_r40", pad_char="c")

    sub_dir = deep_dir / "sub"
    sub_dir.mkdir()
    real_dir = deep_dir / "real"
    real_dir.mkdir()
    (deep_dir / "lnk").symlink_to("real")
    (deep_dir / "nested" / "rs2").mkdir(parents=True)
    (deep_dir / "ss2").symlink_to("nested/rs2")

    # 1. From deep_dir/sub (len == path_max - 11 < path_max): `../h.json`, `../out.npz`, `../new_up/out2.npz`.
    monkeypatch.chdir(sub_dir)
    _patch_cli_clock(monkeypatch)
    try:
        assert io_utils.resolve_output_path("../h.json", label="home path", temp_suffix=".tmp") == (
            Path("../h.json"),
            Path("../h.json"),
        )
        assert validate_episode_output_path("../out.npz") == Path("../out.npz")

        # Brand-new + existing `home`, `home --arm thumb`, `info --home`.
        assert cli.main(["home", "--sim", "--home", "../h.json"]) == 0
        capsys.readouterr()
        seeded = [HOME_COUNTS + 13 if not name.startswith("thumb") else HOME_COUNTS - 19 for name in P.JOINT_NAMES]
        Path("../h.json").write_text(json.dumps(seeded), encoding="utf-8")
        assert cli.main(["home", "--sim", "--arm", "thumb", "--home", "../h.json"]) == 0
        capsys.readouterr()
        merged = json.loads(Path("../h.json").read_text(encoding="utf-8"))
        for idx, name in enumerate(P.JOINT_NAMES):
            if not name.startswith("thumb"):
                assert merged[idx] == HOME_COUNTS + 13, (name, merged[idx])
        assert cli.main(["info", "--sim", "--home", "../h.json"]) == 0
        capsys.readouterr()

        # `record` (existing parent and missing-tail parent) + direct `atomic_write`.
        assert cli.main(["record", "../out.npz", "--sim", "--home", "../h.json", "--seconds", "0.05"]) == 0
        capsys.readouterr()
        assert len(ReplayPolicy(Path("../out.npz")).t) >= 1
        assert cli.main(["record", "../new_up/out2.npz", "--sim", "--seconds", "0.05"]) == 0
        capsys.readouterr()
        assert len(ReplayPolicy(Path("../new_up/out2.npz")).t) >= 1
        io_utils.atomic_write("../direct_up.json", lambda fh: fh.write(b"[]"), label="home path")
        assert Path("../direct_up.json").read_bytes() == b"[]"
    finally:
        monkeypatch.undo()

    # 2. From deep_dir (len == path_max - 15): `sub/../h2.json`, `lnk/h3.json`, `lnk/ep.npz`, `lnk/m/ep.npz`, `ss2/../via_sym_up.json`.
    monkeypatch.chdir(deep_dir)
    _patch_cli_clock(monkeypatch)
    try:
        for rel_home, arm_name, expected_dest, expected_rel in (
            ("sub/../h2.json", "index", Path("h2.json"), Path("h2.json")),
            ("lnk/h3.json", "middle", Path("real/h3.json"), Path("real/h3.json")),
            ("ss2/../via_sym_up.json", "ring", Path("nested/via_sym_up.json"), Path("nested/via_sym_up.json")),
        ):
            assert io_utils.resolve_output_path(rel_home, label="home path", temp_suffix=".tmp") == (
                Path(rel_home),
                expected_dest,
            )
            assert cli.main(["home", "--sim", "--home", rel_home]) == 0
            capsys.readouterr()
            seeded = [HOME_COUNTS + 21 if not name.startswith(arm_name) else HOME_COUNTS - 9 for name in P.JOINT_NAMES]
            Path(rel_home).write_text(json.dumps(seeded), encoding="utf-8")
            assert cli.main(["home", "--sim", "--arm", arm_name, "--home", rel_home]) == 0
            capsys.readouterr()
            assert expected_rel.exists()
            merged = json.loads(expected_rel.read_text(encoding="utf-8"))
            for idx, name in enumerate(P.JOINT_NAMES):
                if not name.startswith(arm_name):
                    assert merged[idx] == HOME_COUNTS + 21, (rel_home, name, merged[idx])
            assert cli.main(["info", "--sim", "--home", rel_home]) == 0
            capsys.readouterr()

        assert not Path("via_sym_up.json").exists()  # POSIX: ss2/.. resolves to nested/, not deep_dir!
        assert Path("lnk").is_symlink() and Path("ss2").is_symlink()

        for rel_ep, expected_ep in (
            ("lnk/ep.npz", Path("real/ep.npz")),
            ("lnk/m/ep.npz", Path("real/m/ep.npz")),
            ("sub/../ep2.npz", Path("ep2.npz")),
        ):
            assert validate_episode_output_path(rel_ep) == Path(rel_ep)
            assert cli.main(["record", rel_ep, "--sim", "--seconds", "0.05"]) == 0
            capsys.readouterr()
            assert expected_ep.exists() and len(ReplayPolicy(expected_ep).t) >= 1

        io_utils.atomic_write("lnk/direct_lnk.json", lambda fh: fh.write(b"{}"), label="home path")
        assert Path("real/direct_lnk.json").read_bytes() == b"{}"
        io_utils.atomic_write("sub/../direct_dd.json", lambda fh: fh.write(b"{}"), label="home path")
        assert Path("direct_dd.json").read_bytes() == b"{}"

        # CARBON-R46-3: live relative leaf symlinks (direct, chained, via ancestor symlink, and via ..) in deep cwd.
        Path("h_sym.json").symlink_to("real/h3.json")
        Path("h_sym2.json").symlink_to("h_sym.json")
        Path("ep_sym.npz").symlink_to("real/ep.npz")
        assert io_utils.resolve_output_path("h_sym.json", label="home path", temp_suffix=".tmp") == (
            Path("h_sym.json"),
            Path("real/h3.json"),
        )
        assert io_utils.resolve_output_path("h_sym2.json", label="home path", temp_suffix=".tmp") == (
            Path("h_sym2.json"),
            Path("real/h3.json"),
        )
        assert validate_episode_output_path("ep_sym.npz") == Path("ep_sym.npz")
        assert cli.main(["home", "--sim", "--home", "h_sym.json"]) == 0
        capsys.readouterr()
        assert Path("h_sym.json").is_symlink() and Path("h_sym2.json").is_symlink()
        seeded_sym = [HOME_COUNTS + 17 if not name.startswith("index") else HOME_COUNTS - 5 for name in P.JOINT_NAMES]
        Path("real/h3.json").write_text(json.dumps(seeded_sym), encoding="utf-8")
        assert cli.main(["home", "--sim", "--arm", "index", "--home", "h_sym2.json"]) == 0
        capsys.readouterr()
        assert Path("h_sym.json").is_symlink() and Path("h_sym2.json").is_symlink()
        merged_sym = json.loads(Path("real/h3.json").read_text(encoding="utf-8"))
        for idx, name in enumerate(P.JOINT_NAMES):
            if not name.startswith("index"):
                assert merged_sym[idx] == HOME_COUNTS + 17, (name, merged_sym[idx])
        assert cli.main(["record", "ep_sym.npz", "--sim", "--seconds", "0.05"]) == 0
        capsys.readouterr()
        assert Path("ep_sym.npz").is_symlink() and len(ReplayPolicy(Path("real/ep.npz")).t) >= 1
        io_utils.atomic_write("h_sym.json", lambda fh: fh.write(b"[1]"), label="home path")
        assert Path("h_sym.json").is_symlink() and Path("real/h3.json").read_bytes() == b"[1]"
    finally:
        monkeypatch.undo()

    # 3. Relative symlink in a short directory pointing to an overlong absolute directory (`abs_sym -> deep_dir`):
    #    where kernel os.lstat(out) succeeds (short leaf `h.json`), dir_fd writes cleanly; wherever the kernel
    #    rejects out itself with ENAMETOOLONG (long leaf `overlong_leaf_...`), preflight & CLI reject pre-link
    #    with exit 2, zero link opens, and zero stray directories.
    short_dir = real_root / "short_r40"
    short_dir.mkdir()
    (short_dir / "abs_sym").symlink_to(deep_dir)
    (short_dir / "abs_sym_sub").symlink_to(sub_dir)
    monkeypatch.chdir(short_dir)
    try:
        overlong_leaf = "abs_sym/overlong_leaf_exceeding_path_max.json"
        overlong_miss = "abs_sym/new_sub/overlong_episode_exceeding_path_max.npz"
        try:
            os.lstat(overlong_leaf)
            kernel_rejects_abs_sym = False
        except FileNotFoundError:
            kernel_rejects_abs_sym = False
        except OSError as exc:
            assert exc.errno == errno.ENAMETOOLONG
            kernel_rejects_abs_sym = True

        # Kernel-valid short leaf through abs_sym now succeeds cleanly via dir_fd!
        io_utils.atomic_write("abs_sym/h_dirfd.json", lambda fh: fh.write(b"[40]"), label="home path")
        assert (deep_dir / "h_dirfd.json").read_bytes() == b"[40]"

        if kernel_rejects_abs_sym:
            opens: list[str] = []
            monkeypatch.setattr(cli, "SimLink", lambda *_a, **_kw: opens.append("sim"))
            monkeypatch.setattr(cli, "SerialLink", lambda *_a, **_kw: opens.append("serial"))
            for bad_home in (overlong_leaf, "abs_sym_sub/../overlong_leaf_exceeding_path_max.json"):
                with pytest.raises(ValueError, match="path limit"):
                    cli._validate_home_output_path(bad_home)
                with pytest.raises(SystemExit) as exc_info:
                    cli.main(["home", "--sim", "--home", bad_home])
                assert exc_info.value.code == 2
                assert "path limit" in capsys.readouterr().err
            with pytest.raises(ValueError, match="path limit"):
                validate_episode_output_path(overlong_miss)
            with pytest.raises(SystemExit) as exc_info:
                cli.main(["record", overlong_miss, "--sim", "--seconds", "0.05"])
            assert exc_info.value.code == 2
            assert "path limit" in capsys.readouterr().err
            assert opens == []
            assert not (deep_dir / "new_sub").exists()
    finally:
        monkeypatch.undo()


# --- Round 43 (OPUS-R42-2, OPUS-R42-3): between-sizes fist overshoot & policy cam thread start teardown ---
def test_r43_between_sizes_fist_overshoot_record_info_and_genuine_unreachable(tmp_path, monkeypatch, capsys):
    """OPUS-R42-2 (d1_probe.py reproduction):
    1. hand_angles_with_overshoot tolerates 1-3 mm proximal-phalanx distal finger-PIP reach overshoot
       (45 mm index in M, 48 mm middle in M, 48-49 mm index in L, halfway M/L hand in M) while still
       raising K.Unreachable on thumb corners, behind-MCP, ball too close, >3 mm bench/unclipped
       overshoots, hyperextended box corners, out-of-box or non-finite servo angles, and pushrod failures.
    2. Recorder.record(3.0) for a 45 mm wearer in size M (and 48 mm wearer in size L) completes without
       discarding the take, stores NaN only for the out-of-model finger PIP (valid MCP/abd, intact finite
       servo_deg/current_ma playable by ReplayPolicy), tracks model_overshoot_samples, and prints a post-take
       summary naming hand size.
    3. Genuine K.Unreachable still aborts Recorder (rolling back joint and model_overshoot_samples),
       exits app.main record cleanly with exit code 1 (no raw traceback) naming hand size, and updates
       app.main info for both small overshoot (over-model + hint) and genuine unreachable (names --size)."""
    import dataclasses
    import math
    import numpy as np

    from app.link import HOME_COUNTS
    from app.mapping import MAX_PHALANX_OVERSHOOT_MM, hand_angles_with_overshoot
    from app.policy import ReplayPolicy
    from app.recorder import Recorder
    from cad import kinematics as K
    from tests.helpers import firmware_box_samples

    M, L = P.HANDS["M"], P.HANDS["L"]

    def _with_prox(base: P.Hand, finger: str, prox: float) -> P.Hand:
        lengths = dict(base.lengths)
        lengths[finger] = (prox,) + tuple(base.lengths[finger][1:])
        return dataclasses.replace(base, lengths=lengths)

    # 1. Unit checks: valid between-sizes wearers succeed with NaN PIP only on overshooting finger.
    for model, finger, prox, pip in (
        (M, "index", 45.0, 92.0),
        (M, "index", 45.0, 95.0),
        (M, "index", 45.0, 100.0),
        (M, "middle", 48.0, 100.0),
        (L, "index", 48.0, 100.0),
        (L, "index", 49.0, 92.0),
        (L, "index", 49.0, 100.0),
    ):
        wearer = _with_prox(model, finger, prox)
        s = K.servo_angles(wearer, K.full({f"{finger}_mcp": 90.0, f"{finger}_pip": pip}))
        with pytest.raises(K.Unreachable):
            K.hand_angles(model, s)
        q, ov = hand_angles_with_overshoot(model, s)
        assert ov == (finger,), (model.name, finger, prox, pip, ov)
        assert math.isnan(q[f"{finger}_pip"])
        assert math.isfinite(q[f"{finger}_mcp"]) and abs(q[f"{finger}_mcp"] - 90.0) <= 11.0 and q[f"{finger}_mcp"] <= 90.0
        assert math.isfinite(q[f"{finger}_abd"]) and abs(q[f"{finger}_abd"]) < 1.0
        for name, val in q.items():
            if name != f"{finger}_pip":
                assert math.isfinite(val), (name, val)

    # Halfway M/L hand read in size M: all three fingers overshoot by ~1.8-2.3 mm <= 3.0 mm.
    mid_hand = P.Hand(
        "mid",
        0.5 * (M.breadth + L.breadth),
        0.5 * (M.thickness + L.thickness),
        0.5 * (M.wrist_z + L.wrist_z),
        {k: tuple(0.5 * (a + b) for a, b in zip(M.mcp[k], L.mcp[k])) for k in M.mcp},
        {k: tuple(0.5 * (a + b) for a, b in zip(M.lengths[k], L.lengths[k])) for k in M.lengths},
        {k: tuple(0.5 * (a + b) for a, b in zip(M.radii[k], L.radii[k])) for k in M.radii},
        tuple(0.5 * (a + b) for a, b in zip(M.cmc, L.cmc)),
    )
    s_mid = K.servo_angles(mid_hand, K.full({f"{f}_mcp": 90.0 for f in P.FINGERS} | {f"{f}_pip": 100.0 for f in P.FINGERS}))
    q_mid, ov_mid = hand_angles_with_overshoot(M, s_mid)
    assert ov_mid == P.FINGERS
    assert all(math.isnan(q_mid[f"{f}_pip"]) for f in P.FINGERS)
    assert all(math.isfinite(q_mid[n]) for n in K.HAND_NAMES if not n.endswith("_pip"))

    # Genuine impossible poses MUST still raise K.Unreachable!
    box = list(firmware_box_samples(500, 3))
    # (a) thumb corner
    thumb_bad = next(s for s in box if _is_thumb_unreachable(M, s))
    with pytest.raises(K.Unreachable):
        hand_angles_with_overshoot(M, thumb_bad)
    # (b) behind-MCP
    behind_bad = box[0]
    with pytest.raises(K.Unreachable):
        hand_angles_with_overshoot(M, behind_bad)
    # (c) hyperextended backward box corner (mcp < -30 deg despite small distal d overshoot, e.g. sample #96)
    hyper_bad = box[96]
    with pytest.raises(K.Unreachable):
        hand_angles_with_overshoot(M, hyper_bad)
    # (d) large overshoot (> MAX_PHALANX_OVERSHOOT_MM): empty-glove bench pose (index_pip=hi, +23 mm) and +5 mm phalanx
    bench_s = {j.name: (j.hi if j.name == "index_pip" else 0.0) for j in P.JOINTS}
    with pytest.raises(K.Unreachable):
        hand_angles_with_overshoot(M, bench_s)
    far_wearer = _with_prox(M, "index", M.lengths["index"][0] + MAX_PHALANX_OVERSHOOT_MM + 2.0)
    s_far = K.servo_angles(far_wearer, K.full({"index_mcp": 90.0, "index_pip": 100.0}))
    with pytest.raises(K.Unreachable):
        hand_angles_with_overshoot(M, s_far)
    # (e) ball too close to MCP (in-box, p[2] > 0, d < |l1 - rho|, c < -1.0): never mistaken for distal overshoot
    home_s = {j.name: 0.0 for j in P.JOINTS}
    s_close = {**home_s, **{f"index_{ax}": box[102][f"index_{ax}"] for ax in ("abd", "mcp", "pip")}}
    with pytest.raises(K.Unreachable, match="outside 19.0 to 67.0"):
        K.hand_angles(M, s_close)
    with pytest.raises(K.Unreachable):
        hand_angles_with_overshoot(M, s_close)
    # (f) out-of-box servo angle and non-finite servo angle even if finger would otherwise be small overshoot
    s_45 = K.servo_angles(_with_prox(M, "index", 45.0), K.full({"index_mcp": 90.0, "index_pip": 95.0}))
    j0 = P.JOINTS[0]
    with pytest.raises(K.Unreachable):
        hand_angles_with_overshoot(M, {**s_45, j0.name: j0.hi + 1.0})
    with pytest.raises(K.Unreachable):
        hand_angles_with_overshoot(M, {**s_45, "index_pip": float("nan")})

    # 2. End-to-end Recorder.record(3.0) reproducing Opus d1_probe.py: 45 mm wearer in size M, and 48 mm wearer in size L.
    for size, prox, target_pip, expect_hint in (
        ("M", 45.0, 95.0, "try --size L"),
        ("L", 48.0, 100.0, "largest hand model"),
    ):
        clock = ManualClock(5_000_000_000)
        sim = SimGlove(lambda t, _p=target_pip: {"index_mcp": 90.0 * min(t / 1.5, 1.0), "index_pip": _p * min(t / 1.5, 1.0)}, size)
        sim.hand = _with_prox(P.HANDS[size], "index", prox)
        link = SimLink(sim, clock)
        glove = GloveClient(link, clock)

        def _sleep(s: float, _clk=clock, _lnk=link) -> None:
            _clk.advance_ms(max(s, 0.001) * 1000.0)
            _lnk.poll()

        rec = Recorder(glove, size=size, clock=clock, sleep=_sleep, require_home=False)
        capsys.readouterr()
        rec.record(3.0)
        err_text = capsys.readouterr().err
        assert len(rec.joint) >= 290, (size, len(rec.joint))
        assert rec.model_overshoot_samples > 0, (size, rec.model_overshoot_samples)
        assert f"size-{size}" in err_text and expect_hint in err_text, err_text
        ep_path = tmp_path / f"overshoot_{size}.npz"
        rec.save(ep_path)
        with np.load(ep_path) as data:
            servo_arr = data["servo_deg"]
            hand_arr = data["hand_deg"]
            assert np.all(np.isfinite(servo_arr))
            pip_idx = K.HAND_NAMES.index("index_pip")
            mcp_idx = K.HAND_NAMES.index("index_mcp")
            assert int(np.count_nonzero(np.isnan(hand_arr[:, pip_idx]))) == rec.model_overshoot_samples
            assert np.all(np.isfinite(hand_arr[:, mcp_idx]))
            for col in range(len(K.HAND_NAMES)):
                if col != pip_idx:
                    assert np.all(np.isfinite(hand_arr[:, col])), (size, K.HAND_NAMES[col])
        # ReplayPolicy uses only servo_deg and replays the recorded episode cleanly.
        rp = ReplayPolicy(ep_path)
        act = rp.act({"t": 2.5})
        assert act.shape == (N,) and np.all(np.isfinite(act))

    # 3. Genuine K.Unreachable during record() rolls back both joint rows and model_overshoot_samples.
    clock_rb = ManualClock(5_000_000_000)
    sim_rb = SimGlove(None, "M")
    sim_rb.deg = [s_45[n] for n in P.JOINT_NAMES]
    clock_rb.advance_ms(P.CONTROL_PERIOD_MS)
    link_rb = SimLink(sim_rb, clock_rb)
    link_rb.poll()
    glove_rb = GloveClient(link_rb, clock_rb)
    step_rb = [0]

    def _sleep_rb(s: float) -> None:
        step_rb[0] += 1
        if step_rb[0] == 2:
            sim_rb.deg = [thumb_bad[n] for n in P.JOINT_NAMES]
        clock_rb.advance_ms(max(s * 1000.0, P.CONTROL_PERIOD_MS))
        link_rb.poll()

    rec_rb = Recorder(glove_rb, size="M", clock=clock_rb, sleep=_sleep_rb, require_home=False)
    with pytest.raises(K.Unreachable):
        rec_rb.record(0.05)
    assert len(rec_rb.joint) == 0 and rec_rb.model_overshoot_samples == 0

    # 4. app.main info & record CLI behavior for small overshoot vs genuine K.Unreachable.
    sim_info = SimGlove(None, "M")
    sim_info.deg = [s_45[n] for n in P.JOINT_NAMES]
    clk_info = ManualClock(1_000_000_000)
    lnk_info = SimLink(sim_info, clk_info)
    clk_info.advance_ms(P.CONTROL_PERIOD_MS)
    lnk_info.poll()

    class _KeepLink:
        def __init__(self, inner):
            self._inner = inner

        def request(self, line: str, timeout_s=None) -> str:
            return self._inner.request(line, timeout_s=timeout_s)

        def close(self) -> None:
            pass

    monkeypatch.setattr(cli, "SerialLink", lambda _port, *_a, **_kw: _KeepLink(lnk_info))
    assert cli.main(["info", "--port", "fake", "--size", "M"]) == 0
    out_ov = capsys.readouterr().out
    assert "'index_pip': 'over-model'" in out_ov and "try --size L" in out_ov, out_ov

    # Genuine bench unreachable in `info` mentions hand size (--size).
    sim_info.deg = [bench_s[n] for n in P.JOINT_NAMES]
    clk_info.advance_ms(P.CONTROL_PERIOD_MS)
    lnk_info.poll()
    assert cli.main(["info", "--port", "fake", "--size", "M"]) == 0
    out_un = capsys.readouterr().out
    assert "unreachable" in out_un.lower() and "--size" in out_un, out_un

    # Genuine K.Unreachable in `app.main record` prints a clean operator error naming hand size and returns 1 (no traceback).
    home_file = tmp_path / "home.json"
    home_file.write_text(json.dumps([HOME_COUNTS] * N))
    assert cli.main(["record", str(tmp_path / "fail.npz"), "--port", "fake", "--home", str(home_file), "--size", "M", "--seconds", "0.05"]) == 1
    err_cli = capsys.readouterr().err
    assert "unreachable" in err_cli.lower() and "--size" in err_cli and not (tmp_path / "fail.npz").exists(), err_cli


def _is_thumb_unreachable(hand: P.Hand, s: dict[str, float]) -> bool:
    from cad import kinematics as K

    try:
        K.hand_angles(hand, s)
    except K.Unreachable as exc:
        return "thumb" in str(exc)
    return False


def test_r43_between_sizes_fist_overshoot_teleop_holds_goal_and_zeroes_finger_feedback(tmp_path, monkeypatch, capsys):
    """OPUS-R42-2 (d1_teleop_probe.py reproduction):
    1. 45 mm index wearer in size M stepping Bridge.step() for 300 steps (3.0 s) while closing to a fist
       runs cleanly without raising K.Unreachable or releasing hand1 / glove.
    2. Overshooting finger holds its previous hand1 PIP goal while other joints keep updating live, and
       receives strictly 0 mA feedback current even when hand1 is blocked on that finger while non-overshooting
       blocked fingers still receive normal non-zero feedback.
    3. Ring finger overshoot holds both ring_pip_flex and pinky_pip_flex with zero ring feedback.
    4. Genuine K.Unreachable (thumb corner, large overshoot) still raises K.Unreachable in Bridge.step(),
       and app.main teleop stops both devices (glove first) and returns exit code 1 with a clean stderr error."""
    import dataclasses
    import math

    from app.link import HOME_COUNTS
    from app.teleop import Bridge, Hand1, SimHand1
    from cad import kinematics as K
    from tests.helpers import firmware_box_samples

    M = P.HANDS["M"]

    def _with_prox(base: P.Hand, finger: str, prox: float) -> P.Hand:
        lengths = dict(base.lengths)
        lengths[finger] = (prox,) + tuple(base.lengths[finger][1:])
        return dataclasses.replace(base, lengths=lengths)

    # 1. Exact reproduction of Opus d1_teleop_probe.py: 45 mm index wearer, size M, 300 steps (3.0 s), closing fist
    #    while middle finger also moves and both index & middle encounter a SimHand1 obstacle.
    clock = ManualClock(5_000_000_000)

    def _wearer_pose(t: float) -> dict[str, float]:
        k = min(t / 1.5, 1.0)
        return {
            "index_mcp": 90.0 * k,
            "index_pip": 95.0 * k,
            "middle_mcp": 70.0 * k,
            "middle_pip": 60.0 * k,
        }

    sim = SimGlove(_wearer_pose, "M")
    sim.hand = _with_prox(M, "index", 45.0)
    link = SimLink(sim, clock)
    glove = GloveClient(link, clock)
    hand1 = SimHand1(lambda: clock() // 1_000_000, blocked={"index_pip_flex": 40.0, "middle_mcp_flex": 30.0})
    bridge = Bridge(glove, Hand1(hand1), "M", require_home=False)
    bridge.start()

    last_pre_ov_pip: float | None = None
    middle_goals_during_ov: list[float] = []
    saw_nonzero_middle_fb_during_ov = False
    for _ in range(300):
        prev_ov = bridge.model_overshoot_steps
        _state, goals, torque = bridge.step()
        if bridge.model_overshoot_steps == prev_ov:
            last_pre_ov_pip = goals["index_pip_flex"]
        else:
            assert last_pre_ov_pip is not None
            assert goals["index_pip_flex"] == last_pre_ov_pip == pytest.approx(100.0)
            assert all(torque[f"index_{ax}"] == 0.0 for ax in ("abd", "mcp", "pip"))
            assert all(bridge.currents[P.JOINT_NAMES.index(f"index_{ax}")] == 0.0 for ax in ("abd", "mcp", "pip"))
            middle_goals_during_ov.append(goals["middle_mcp_flex"])
            if any(abs(bridge.currents[P.JOINT_NAMES.index(f"middle_{ax}")]) > 0.0 for ax in ("abd", "mcp", "pip")):
                saw_nonzero_middle_fb_during_ov = True
        assert all(math.isfinite(v) for v in goals.values())
        assert hand1.enabled and sim.controller.enabled
        clock.advance_ms(P.CONTROL_PERIOD_MS)
        link.poll()

    assert bridge.model_overshoot_steps > 100
    assert saw_nonzero_middle_fb_during_ov, "non-overshooting blocked middle finger must still receive feedback"
    assert len(middle_goals_during_ov) > 50
    bridge.stop()
    assert not hand1.enabled and not sim.controller.enabled and sum(1 for s in sim.bus.servo if s.torque) == 0

    # 2. Ring finger overshoot holds both ring_pip_flex and copied pinky_pip_flex with zero ring feedback.
    clock_r = ManualClock(5_000_000_000)
    sim_r = SimGlove(lambda t: {"ring_mcp": 90.0 * min(t / 1.0, 1.0), "ring_pip": 98.0 * min(t / 1.0, 1.0)}, "M")
    sim_r.hand = _with_prox(M, "ring", 45.0)
    link_r = SimLink(sim_r, clock_r)
    glove_r = GloveClient(link_r, clock_r)
    hand1_r = SimHand1(lambda: clock_r() // 1_000_000, blocked={"ring_pip_flex": 40.0})
    bridge_r = Bridge(glove_r, Hand1(hand1_r), "M", require_home=False)
    bridge_r.start()
    for _ in range(150):
        prev_ov = bridge_r.model_overshoot_steps
        _, g_r, t_r = bridge_r.step()
        if bridge_r.model_overshoot_steps > prev_ov:
            assert g_r["ring_pip_flex"] == pytest.approx(100.0)
            assert g_r["pinky_pip_flex"] == pytest.approx(100.0)
            assert all(t_r[f"ring_{ax}"] == 0.0 for ax in ("abd", "mcp", "pip"))
            assert all(bridge_r.currents[P.JOINT_NAMES.index(f"ring_{ax}")] == 0.0 for ax in ("abd", "mcp", "pip"))
        clock_r.advance_ms(P.CONTROL_PERIOD_MS)
        link_r.poll()
    assert bridge_r.model_overshoot_steps > 20
    bridge_r.stop()
    assert not hand1_r.enabled and not sim_r.controller.enabled

    # 3. Genuine impossible pose (thumb corner) in Bridge.step() still raises K.Unreachable & stops cleanly via CLI.
    thumb_bad = next(s for s in firmware_box_samples(500, 3) if _is_thumb_unreachable(M, s))
    clock_b = ManualClock(5_000_000_000)
    sim_b = SimGlove(None, "M")
    link_b = SimLink(sim_b, clock_b)
    hand1_b = SimHand1(lambda: clock_b() // 1_000_000)
    home_file = tmp_path / "home.json"
    home_file.write_text(json.dumps([HOME_COUNTS] * N))
    steps_b = [0]

    class _FaultGloveSerial:
        def request(self, line: str, timeout_s=None) -> str:
            if line.startswith("T "):
                steps_b[0] += 1
                if steps_b[0] >= 2:
                    sim_b.deg = [thumb_bad[n] for n in P.JOINT_NAMES]
                    clock_b.advance_ms(P.CONTROL_PERIOD_MS)
                    link_b.poll()
            return link_b.request(line, timeout_s=timeout_s)

        def close(self) -> None:
            link_b.close()

    class _Hand1Serial:
        def request(self, line: str, timeout_s=None) -> str:
            return hand1_b.request(line)

        def close(self) -> None:
            hand1_b.close()

    monkeypatch.setattr(cli, "SerialLink", lambda port, *_a, **_kw: _FaultGloveSerial() if port == "g" else _Hand1Serial())
    monkeypatch.setattr(cli.time, "sleep", lambda _s: (clock_b.advance_ms(P.CONTROL_PERIOD_MS), link_b.poll()))
    assert cli.main(["teleop", "--port", "g", "--hand1-port", "h1", "--home", str(home_file), "--size", "M", "--seconds", "0.5"]) == 1
    err_t = capsys.readouterr().err
    assert "unreachable" in err_t.lower() and "--size" in err_t, err_t
    assert not sim_b.controller.enabled and sum(1 for s in sim_b.bus.servo if s.torque) == 0
    assert not hand1_b.enabled


def test_r43_policy_and_recorder_cam_thread_start_failure_surfaces_unmasked(monkeypatch):
    """OPUS-R42-3 (d2_probe.py reproduction):
    When threading.Thread.start raises RuntimeError("can't start new thread") for _cam_worker,
    Runner.run() must surface the original RuntimeError unmasked (never "cannot join thread before it is started"),
    send X to release the glove, and leave _async_cam=False, _cam_thread=None, _latest_frame=None.
    Recorder.record() must likewise surface the original error unmasked with _cam_thread=None."""
    import threading
    import time
    import numpy as np

    from app.policy import Runner
    from app.recorder import Recorder

    class _BlockingCam:
        blocking = True

        def read(self):
            return np.zeros((4, 4, 3), np.uint8)

    class _ZeroPolicy:
        def act(self, _obs):
            return [0.0] * N

    real_start = threading.Thread.start

    def _failing_start(self):
        if getattr(getattr(self, "_target", None), "__name__", "") == "_cam_worker":
            raise RuntimeError("can't start new thread")
        return real_start(self)

    monkeypatch.setattr(threading.Thread, "start", _failing_start)

    # 1. Policy Runner (exact d2_probe.py scenario).
    clock = ManualClock(1_000_000_000)
    sim = SimGlove(None, "M", execution_mode=True)
    inner = SimLink(sim, clock)
    cmds: list[str] = []

    class _SpyLink:
        def request(self, line: str, timeout_s=None) -> str:
            cmds.append(line.split()[0])
            return inner.request(line, timeout_s=timeout_s)

        def close(self) -> None:
            inner.close()

    glove = GloveClient(_SpyLink(), clock)
    runner = Runner(
        glove,
        _ZeroPolicy(),
        camera=_BlockingCam(),
        hz=50.0,
        clock=time.monotonic_ns,
        allow_execution=True,
        require_home=False,
    )
    with pytest.raises(RuntimeError, match="can't start new thread"):
        runner.run(0.2)
    assert "X" in cmds and cmds[-1] == "X", cmds
    assert not sim.controller.enabled and sum(1 for s in sim.bus.servo if s.torque) == 0
    assert runner._async_cam is False
    assert runner._cam_thread is None
    assert runner._latest_frame is None
    assert not runner.camera_thread_alive

    # 2. Recorder.record() with the same Thread.start failure also surfaces unmasked with _cam_thread=None.
    clock_r = ManualClock(1_000_000_000)
    sim_r = SimGlove(None, "M")
    link_r = SimLink(sim_r, clock_r)
    glove_r = GloveClient(link_r, clock_r)
    rec = Recorder(glove_r, camera=_BlockingCam(), clock=time.monotonic_ns, require_home=False)
    with pytest.raises(RuntimeError, match="can't start new thread"):
        rec.record(0.2)
    assert rec._cam_thread is None and not rec.camera_thread_alive
    assert rec._in_record is False and rec._record_require_homed is False


# --- Round 44 (NEON-R43-1/2, CARBON-R43-1/3, OPUS-R43-1/4): Runner parity, cam interrupt join, Recorder Q order, M07 pin ---
def test_r44_runner_observe_overshoot_parity_with_recorder():
    """NEON-R43-1 / OPUS-R43-1: Runner.observe() must use hand_angles_with_overshoot() so live hand_deg
    matches Recorder's stored (13,) array (NaN only at overshooting finger PIP, 12 valid finite joints)
    on between-sizes tight-fist poses, while still returning hand_deg=None on genuine K.Unreachable corners."""
    import dataclasses
    import math
    import numpy as np

    from app.link import State
    from app.policy import Runner
    from app.recorder import Recorder
    from cad import kinematics as K
    from tests.helpers import firmware_box_samples

    M, L = P.HANDS["M"], P.HANDS["L"]
    wearer_45 = dataclasses.replace(M, lengths={**M.lengths, "index": (45.0, *M.lengths["index"][1:])})

    class _ZeroPolicy:
        def act(self, _obs):
            return [0.0] * N

    clock = ManualClock(1_000_000_000)
    glove = GloveClient(SimLink(SimGlove(None, "M"), clock), clock)
    runner = Runner(glove, _ZeroPolicy(), size="M", clock=clock, require_home=False)
    rec = Recorder(glove, size="M", clock=clock, require_home=False)

    # 1. 45 mm M tight-fist poses (PIP 95 and 100): exact NaN-aware parity between Runner.observe() and Recorder.
    pip_idx = K.HAND_NAMES.index("index_pip")
    for pip in (95.0, 100.0):
        s = K.servo_angles(wearer_45, K.full({"index_mcp": 90.0, "index_pip": pip}))
        st = State(
            host_ns=1_000,
            glove_ms=10,
            enabled=False,
            angles=tuple(s[n] for n in P.JOINT_NAMES),
            currents=(0.0,) * N,
            fresh=True,
        )
        obs = runner.observe(st, 0.25)
        rec._append_joint(st)
        rec_hand = np.array(rec.joint[-1][3], dtype=float)
        assert obs["hand_deg"] is not None, pip
        assert obs["hand_deg"].shape == (len(K.HAND_NAMES),)
        assert np.array_equal(obs["hand_deg"], rec_hand, equal_nan=True)
        assert math.isnan(obs["hand_deg"][pip_idx])
        assert int(np.count_nonzero(np.isfinite(obs["hand_deg"]))) == len(K.HAND_NAMES) - 1

    # 2. Halfway M/L hand in size M: all 3 finger PIPs NaN, other 10 joints finite, exact parity with Recorder.
    mid_hand = P.Hand(
        "mid",
        0.5 * (M.breadth + L.breadth),
        0.5 * (M.thickness + L.thickness),
        0.5 * (M.wrist_z + L.wrist_z),
        {k: tuple(0.5 * (a + b) for a, b in zip(M.mcp[k], L.mcp[k])) for k in M.mcp},
        {k: tuple(0.5 * (a + b) for a, b in zip(M.lengths[k], L.lengths[k])) for k in M.lengths},
        {k: tuple(0.5 * (a + b) for a, b in zip(M.radii[k], L.radii[k])) for k in M.radii},
        tuple(0.5 * (a + b) for a, b in zip(M.cmc, L.cmc)),
    )
    s_mid = K.servo_angles(mid_hand, K.full({f"{f}_mcp": 90.0 for f in P.FINGERS} | {f"{f}_pip": 100.0 for f in P.FINGERS}))
    st_mid = State(2_000, 20, False, tuple(s_mid[n] for n in P.JOINT_NAMES), (0.0,) * N, True)
    obs_mid = runner.observe(st_mid, 0.5)
    rec._append_joint(st_mid)
    assert obs_mid["hand_deg"] is not None
    assert np.array_equal(obs_mid["hand_deg"], np.array(rec.joint[-1][3], dtype=float), equal_nan=True)
    assert int(np.count_nonzero(np.isnan(obs_mid["hand_deg"]))) == len(P.FINGERS)

    # 3. Genuine K.Unreachable corners MUST still yield hand_deg=None (GLOVE1-FWA-13).
    box = list(firmware_box_samples(500, 3))
    thumb_bad = next(s for s in box if _is_thumb_unreachable(M, s))
    bench_bad = {j.name: (j.hi if j.name == "index_pip" else 0.0) for j in P.JOINTS}
    s_45 = K.servo_angles(wearer_45, K.full({"index_mcp": 90.0, "index_pip": 95.0}))
    out_of_box = {**s_45, P.JOINTS[0].name: P.JOINTS[0].hi + 1.0}
    for bad in (thumb_bad, box[0], bench_bad, out_of_box):
        st_bad = State(3_000, 30, False, tuple(bad[n] for n in P.JOINT_NAMES), (0.0,) * N, True)
        assert runner.observe(st_bad, 0.75)["hand_deg"] is None


def test_r44_cam_thread_interrupt_during_start_stops_and_joins_before_close(monkeypatch):
    """NEON-R43-2 / CARBON-R43-1: Both Recorder.record() and Runner.run() must publish _cam_thread BEFORE
    t.start() and call t.start() strictly INSIDE try/finally so a BaseException (KeyboardInterrupt) inside
    Thread.start() AFTER the OS thread launched still signals cam_stop and joins the worker BEFORE returning
    to camera.close(), and never races camera.close() against an active camera.read()."""
    import threading
    import time
    import numpy as np

    from app.policy import Runner
    from app.recorder import Recorder

    class _RaceDetectCam:
        blocking = True

        def __init__(self) -> None:
            self.entered_read = threading.Event()
            self.release_read = threading.Event()
            self.in_read = False
            self.concurrent_close = False
            self.read_after_close = False
            self.close_called = False
            self.read_calls = 0
            self._lock = threading.Lock()

        def read(self):
            with self._lock:
                self.read_calls += 1
                self.in_read = True
                if self.close_called:
                    self.read_after_close = True
            self.entered_read.set()
            try:
                self.release_read.wait(timeout=1.0)
                return np.zeros((4, 4, 3), np.uint8)
            finally:
                with self._lock:
                    self.in_read = False

        def close(self) -> None:
            with self._lock:
                if self.in_read:
                    self.concurrent_close = True
                self.close_called = True

    class _ZeroPolicy:
        def act(self, _obs):
            return [0.0] * N

    real_start = threading.Thread.start

    # 1. KeyboardInterrupt arrives inside Thread.start() AFTER the real OS thread is running inside camera.read().
    for mode in ("recorder", "runner"):
        cam = _RaceDetectCam()
        spawned: list[threading.Thread] = []

        def _interrupt_after_launch(self, _cam=cam, _spawned=spawned):
            if getattr(getattr(self, "_target", None), "__name__", "") == "_cam_worker":
                real_start(self)
                _spawned.append(self)
                assert _cam.entered_read.wait(timeout=2.0), "worker thread did not enter camera.read()"
                assert self.is_alive()
                # Release the blocking read shortly after KeyboardInterrupt enters finally/join.
                threading.Timer(0.05, _cam.release_read.set).start()
                raise KeyboardInterrupt("simulated Ctrl-C inside Thread.start()")
            return real_start(self)

        monkeypatch.setattr(threading.Thread, "start", _interrupt_after_launch)

        clock = ManualClock(1_000_000_000)
        sim = SimGlove(None, "M", execution_mode=(mode == "runner"))
        inner = SimLink(sim, clock)
        cmds: list[str] = []

        class _SpyLink:
            def request(self, line: str, timeout_s=None) -> str:
                cmds.append(line.split()[0])
                return inner.request(line, timeout_s=timeout_s)

            def close(self) -> None:
                inner.close()

        glove = GloveClient(_SpyLink(), clock)
        if mode == "recorder":
            obj = Recorder(glove, camera=cam, clock=time.monotonic_ns, require_home=False)
            with pytest.raises(KeyboardInterrupt, match="simulated Ctrl-C"):
                obj.record(0.5)
            assert obj._in_record is False and obj._record_require_homed is False
        else:
            obj = Runner(
                glove,
                _ZeroPolicy(),
                camera=cam,
                hz=50.0,
                clock=time.monotonic_ns,
                allow_execution=True,
                require_home=False,
            )
            with pytest.raises(KeyboardInterrupt, match="simulated Ctrl-C"):
                obj.run(0.5)
            assert obj._async_cam is False and obj._latest_frame is None
            assert "X" in cmds and cmds[-1] == "X", cmds
            assert not sim.controller.enabled

        assert len(spawned) == 1
        assert not spawned[0].is_alive(), f"{mode}: worker thread was leaked unjoined after KeyboardInterrupt in start()"
        assert obj._cam_thread is None and not obj.camera_thread_alive
        # Mirror app/main.py:289,415 teardown: close only when camera_thread_alive is False.
        if not obj.camera_thread_alive:
            cam.close()
        assert cam.close_called is True
        assert cam.concurrent_close is False, f"{mode}: camera.close() raced with active camera.read()!"

    # 2. Narrow CPython window (OPUS-R44-2): real OS thread spawned via _thread.start_new_thread() and held
    #    on a gate BEFORE _bootstrap() runs (so ident is None and _started is clear when KeyboardInterrupt
    #    unwinds Thread.start()). Unconditional cam_stop.set() must run before returning so the main.py close
    #    guard closes the camera and the worker exits on release with 0 reads and 0 reads-after-close.
    import _thread

    for mode in ("recorder", "runner"):
        cam2 = _RaceDetectCam()
        cam2.release_read.set()  # do not stall if a broken mutant enters cam2.read()
        gate = threading.Event()
        boot_done = threading.Event()
        spawned2: list[threading.Thread] = []

        def _interrupt_real_os_thread_before_bootstrap(
            self,
            _gate=gate,
            _done=boot_done,
            _spawned=spawned2,
        ):
            if getattr(getattr(self, "_target", None), "__name__", "") == "_cam_worker":
                with threading._active_limbo_lock:
                    threading._limbo[self] = self
                _spawned.append(self)

                def _gated_bootstrap(thr=self, g=_gate, done=_done) -> None:
                    try:
                        g.wait(timeout=5.0)
                        thr._bootstrap()
                    finally:
                        done.set()

                try:
                    _thread.start_new_thread(_gated_bootstrap, ())
                except Exception:
                    with threading._active_limbo_lock:
                        threading._limbo.pop(self, None)
                    raise
                raise KeyboardInterrupt("interrupted right after _start_new_thread before _bootstrap")
            return real_start(self)

        monkeypatch.setattr(threading.Thread, "start", _interrupt_real_os_thread_before_bootstrap)
        clk2 = ManualClock(1_000_000_000)
        sim2 = SimGlove(None, "M", execution_mode=(mode == "runner"))
        glove2 = GloveClient(SimLink(sim2, clk2), clk2)
        try:
            if mode == "recorder":
                obj2 = Recorder(glove2, camera=cam2, clock=time.monotonic_ns, require_home=False)
                with pytest.raises(KeyboardInterrupt, match="before _bootstrap"):
                    obj2.record(0.1)
                assert obj2._in_record is False and obj2._record_require_homed is False
            else:
                obj2 = Runner(
                    glove2,
                    _ZeroPolicy(),
                    camera=cam2,
                    hz=50.0,
                    clock=time.monotonic_ns,
                    allow_execution=True,
                    require_home=False,
                )
                with pytest.raises(KeyboardInterrupt, match="before _bootstrap"):
                    obj2.run(0.1)
                assert obj2._async_cam is False and obj2._latest_frame is None
                assert not sim2.controller.enabled

            assert len(spawned2) == 1
            assert spawned2[0].ident is None and not spawned2[0]._started.is_set() and not spawned2[0].is_alive()
            assert obj2._cam_thread is None and not obj2.camera_thread_alive
            # Mirror app/main.py:289,415 teardown before releasing the held OS thread.
            if not obj2.camera_thread_alive:
                cam2.close()
            assert cam2.close_called is True
        finally:
            gate.set()
            if spawned2:
                assert boot_done.wait(timeout=5.0), f"{mode}: gated OS thread did not finish _bootstrap()"
                if spawned2[0]._started.is_set():
                    spawned2[0].join(timeout=5.0)

        assert not spawned2[0].is_alive()
        assert cam2.read_calls == 0, f"{mode}: worker called camera.read() {cam2.read_calls}x after startup interrupt!"
        assert cam2.read_after_close is False, f"{mode}: worker read camera AFTER camera.close()!"
        assert cam2.concurrent_close is False


def test_r45_stop_camera_thread_unstarted_and_race_thread_never_hung_without_join():
    """CARBON-R44-1 & OPUS-R44-2: direct unit tests for _stop_camera_thread():
    (a) unstarted threading.Thread (ident is None) unconditionally sets cam_stop and returns False;
    (b) thread doubles whose is_alive() transitions False -> True or False -> False -> True (Carbon's
        RaceThread) join cleanly or return False — NEVER returning True ('hung') with joins == 0;
    (c) RuntimeError on initial join retries when is_alive() becomes True; genuinely hung thread returns True."""
    import threading

    from app.recorder import _stop_camera_thread

    # (a0) None thread: sets cam_stop and returns False cleanly.
    ev_none = threading.Event()
    assert _stop_camera_thread(None, ev_none, 1.0) is False
    assert ev_none.is_set() is True

    # (a) Unstarted real threading.Thread (ident is None, _started clear): sets cam_stop and returns False.
    ev_unstarted = threading.Event()
    t_unstarted = threading.Thread(target=lambda: None, daemon=True)
    assert t_unstarted.ident is None and not t_unstarted.is_alive()
    assert _stop_camera_thread(t_unstarted, ev_unstarted, 1.0) is False
    assert ev_unstarted.is_set() is True

    class _FakeEvent:
        def __init__(self, initial: bool = False) -> None:
            self.val = initial

        def is_set(self) -> bool:
            return self.val

        def set(self) -> None:
            self.val = True

    class _RaceThread:
        def __init__(self, flip_at: int, *, stay_alive_after_join: bool = False, fail_first_join: bool = False, started_init: bool = False) -> None:
            self._started = _FakeEvent(started_init)
            self.ident = None
            self.flip_at = flip_at
            self.stay_alive_after_join = stay_alive_after_join
            self.fail_first_join = fail_first_join
            self.n = 0
            self.joins = 0
            self.joined_stopped = False

        def is_alive(self) -> bool:
            self.n += 1
            if self.joined_stopped and not self.stay_alive_after_join:
                return False
            if self.n >= self.flip_at:
                self._started.set()
                return True
            return False

        def join(self, timeout=None) -> None:
            self.joins += 1
            if self.fail_first_join and self.joins == 1:
                raise RuntimeError("cannot join thread before it is started")
            if not self.stay_alive_after_join:
                self.joined_stopped = True
                self._started.val = False

    # (b1) False -> True: second is_alive() check catches thread, calls join() (joins == 1), returns False.
    ev_r2 = threading.Event()
    rt2 = _RaceThread(flip_at=2)
    assert _stop_camera_thread(rt2, ev_r2, 1.0) is False
    assert ev_r2.is_set() and rt2.joins == 1

    # (b2) Carbon's exact RaceThread (False -> False -> True): NEVER returns True with joins == 0.
    ev_r3 = threading.Event()
    rt3 = _RaceThread(flip_at=3)
    res3 = _stop_camera_thread(rt3, ev_r3, 1.0)
    assert ev_r3.is_set() and res3 is False
    assert not (res3 and rt3.joins == 0)

    # (b3) Initial join raises RuntimeError (not yet started), then is_alive() becomes True -> retries join().
    ev_re = threading.Event()
    rt_re = _RaceThread(flip_at=2, fail_first_join=True, started_init=True)
    assert _stop_camera_thread(rt_re, ev_re, 1.0) is False
    assert ev_re.is_set() and rt_re.joins == 2

    # (b3b) Initial join raises RuntimeError and thread is not alive afterward -> returns False cleanly.
    ev_re2 = threading.Event()
    rt_re2 = _RaceThread(flip_at=99, fail_first_join=True, started_init=True)
    assert _stop_camera_thread(rt_re2, ev_re2, 1.0) is False
    assert ev_re2.is_set() and rt_re2.joins == 1

    # (b4) Genuinely hung thread (still alive after join timeout): calls join() once and returns True.
    ev_hung = threading.Event()
    rt_hung = _RaceThread(flip_at=1, stay_alive_after_join=True)
    assert _stop_camera_thread(rt_hung, ev_hung, 1.0) is True
    assert ev_hung.is_set() and rt_hung.joins == 1


def test_r44_recorder_overshoot_avoids_per_sample_q_and_still_detects_home_loss():
    """CARBON-R43-3: Recorder._append_joint() must try hand_angles_with_overshoot() BEFORE issuing USB Q,
    so a 1.0 s require_home=True tight-fist recording emits zero per-sample Q round-trips (and direct
    sample_joints() emits ['H', 'Q'], not ['H', 'Q', 'Q']), while genuine home-lost K.Unreachable still
    queries Q and raises GloveError('controller reset during recording (home lost)')."""
    import dataclasses
    import math

    from app.link import HOME_COUNTS
    from app.recorder import Recorder
    from cad import kinematics as K

    M = P.HANDS["M"]
    wearer_45 = dataclasses.replace(M, lengths={**M.lengths, "index": (45.0, *M.lengths["index"][1:])})
    s_45 = K.servo_angles(wearer_45, K.full({"index_mcp": 90.0, "index_pip": 95.0}))
    pip_idx = K.HAND_NAMES.index("index_pip")

    clock = ManualClock(5_000_000_000)
    sim = SimGlove(None, "M")
    sim.deg = [s_45[n] for n in P.JOINT_NAMES]
    inner = SimLink(sim, clock)
    clock.advance_ms(P.CONTROL_PERIOD_MS)
    inner.poll()
    cmds: list[str] = []

    class _SpyLink:
        def request(self, line: str, timeout_s=None) -> str:
            cmds.append(line.split()[0])
            return inner.request(line, timeout_s=timeout_s)

        def close(self) -> None:
            inner.close()

    glove = GloveClient(_SpyLink(), clock)
    glove.set_home([HOME_COUNTS] * N)

    def _sleep(s: float) -> None:
        clock.advance_ms(max(s, 0.001) * 1000.0)
        inner.poll()

    rec = Recorder(glove, size="M", clock=clock, sleep=_sleep, require_home=True)

    # 1. Direct sample_joints() on a benign tight-fist overshoot emits ['H', 'Q'] (no duplicate Q).
    cmds.clear()
    rec.sample_joints()
    assert cmds == ["H", "Q"], f"expected single ['H', 'Q'] on direct sample_joints(), got {cmds}"
    assert rec.model_overshoot_samples == 1 and math.isnan(rec.joint[-1][3][pip_idx])

    # 2. Full 1.0 s require_home=True recording in continuous 45 mm tight fist emits zero per-sample Q traffic.
    rec.reset()
    cmds.clear()
    rec.record(1.0)
    assert len(rec.joint) >= 95
    assert rec.model_overshoot_samples == len(rec.joint)
    assert cmds.count("H") == len(rec.joint)
    assert cmds.count("Q") <= 4, f"expected <= 4 Q commands (check + q_tail only), got {cmds.count('Q')} in {cmds[:20]}"

    # 3. Genuine home-lost K.Unreachable mid-take STILL queries Q and raises GloveError('home lost'), rolling back.
    bench_bad = {j.name: (j.hi if j.name == "index_pip" else 0.0) for j in P.JOINTS}
    rec.reset()
    cmds.clear()
    step = [0]

    def _sleep_drop_home(s: float) -> None:
        step[0] += 1
        if step[0] == 3:
            # Drop home without jumping glove_ms so _append_joint()'s K.Unreachable -> Q path is exercised directly.
            sim.controller.homed = False
            sim.deg = [bench_bad[n] for n in P.JOINT_NAMES]
        clock.advance_ms(max(s, 0.001) * 1000.0)
        inner.poll()

    rec_hl = Recorder(glove, size="M", clock=clock, sleep=_sleep_drop_home, require_home=True)
    with pytest.raises(GloveError, match="home lost"):
        rec_hl.record(0.1)
    assert len(rec_hl.joint) == 0 and rec_hl.model_overshoot_samples == 0
    # Startup check() issues Q + L, then genuine K.Unreachable on step 3 issues an extra Q to classify home loss.
    assert cmds.count("Q") >= 2, cmds


def test_r44_teleop_start_in_over_model_tight_fist_pins_pip_ceiling_seed():
    """OPUS-R43-4 (pins app/teleop.py:434-436 mutant M07): starting Bridge while the wearer already holds an
    over-model tight fist (no prior _last_goals) must:
    - refuse cleanly with 'open your hand' RuntimeError (not ValueError on NaN) when allow_curled=False,
      leaving both glove and hand1 disabled;
    - seed the overshooting finger's PIP goal at P.FINGER_PIP[1] (100 deg; and pinky_pip_flex=100 for ring)
      on Step 0 when allow_curled=True, keep all goals finite and zero that finger's feedback while closing
      hand1 to full fist, and disable both devices on stop()."""
    import dataclasses
    import math

    from app.teleop import Bridge, Hand1, SimHand1
    from cad import kinematics as K

    M = P.HANDS["M"]

    def _with_prox(base: P.Hand, finger: str, prox: float) -> P.Hand:
        return dataclasses.replace(base, lengths={**base.lengths, finger: (prox, *base.lengths[finger][1:])})

    # 1. Index finger already in 45 mm M over-model tight fist at start.
    s_index_fist = K.servo_angles(_with_prox(M, "index", 45.0), K.full({"index_mcp": 90.0, "index_pip": 95.0}))
    # 1a. allow_curled=False -> RuntimeError("open your hand"), NOT ValueError, both devices stay disabled.
    clk_ref = ManualClock(5_000_000_000)
    sim_ref = SimGlove(None, "M")
    sim_ref.deg = [s_index_fist[n] for n in P.JOINT_NAMES]
    lnk_ref = SimLink(sim_ref, clk_ref)
    clk_ref.advance_ms(P.CONTROL_PERIOD_MS)
    lnk_ref.poll()
    h1_ref = SimHand1(lambda: clk_ref() // 1_000_000)
    b_ref = Bridge(GloveClient(lnk_ref, clk_ref), Hand1(h1_ref), "M", allow_curled=False, require_home=False)
    with pytest.raises(RuntimeError, match="open your hand"):
        b_ref.start()
    assert not sim_ref.controller.enabled and not h1_ref.enabled

    # 1b. allow_curled=True -> seeds index_pip_flex at 100 deg ceiling before Step 0, holds through steps, stops cleanly.
    clk_ok = ManualClock(5_000_000_000)
    sim_ok = SimGlove(None, "M")
    sim_ok.deg = [s_index_fist[n] for n in P.JOINT_NAMES]
    lnk_ok = SimLink(sim_ok, clk_ok)
    clk_ok.advance_ms(P.CONTROL_PERIOD_MS)
    lnk_ok.poll()
    h1_ok = SimHand1(lambda: clk_ok() // 1_000_000, blocked={"index_pip_flex": 40.0})
    b_ok = Bridge(GloveClient(lnk_ok, clk_ok), Hand1(h1_ok), "M", allow_curled=True, require_home=False)
    b_ok.start()
    assert b_ok._last_goals is not None
    assert b_ok._last_goals["index_pip_flex"] == pytest.approx(P.FINGER_PIP[1]) == pytest.approx(100.0)
    assert h1_ok.goal["index_pip_flex"] == pytest.approx(100.0)
    for _ in range(20):
        _, goals, torque = b_ok.step()
        assert goals["index_pip_flex"] == pytest.approx(100.0)
        assert all(math.isfinite(v) for v in goals.values())
        assert all(torque[f"index_{ax}"] == 0.0 for ax in ("abd", "mcp", "pip"))
        assert all(b_ok.currents[P.JOINT_NAMES.index(f"index_{ax}")] == 0.0 for ax in ("abd", "mcp", "pip"))
        clk_ok.advance_ms(P.CONTROL_PERIOD_MS)
        lnk_ok.poll()
    assert b_ok.model_overshoot_steps == 20
    b_ok.stop()
    assert not sim_ok.controller.enabled and sum(1 for s in sim_ok.bus.servo if s.torque) == 0
    assert not h1_ok.enabled

    # 2. Ring finger already in 45 mm M over-model tight fist at start -> seeds both ring_pip_flex and pinky_pip_flex.
    s_ring_fist = K.servo_angles(_with_prox(M, "ring", 45.0), K.full({"ring_mcp": 90.0, "ring_pip": 98.0}))
    clk_r = ManualClock(5_000_000_000)
    sim_r = SimGlove(None, "M")
    sim_r.deg = [s_ring_fist[n] for n in P.JOINT_NAMES]
    lnk_r = SimLink(sim_r, clk_r)
    clk_r.advance_ms(P.CONTROL_PERIOD_MS)
    lnk_r.poll()
    h1_r = SimHand1(lambda: clk_r() // 1_000_000)
    b_r = Bridge(GloveClient(lnk_r, clk_r), Hand1(h1_r), "M", allow_curled=True, require_home=False)
    b_r.start()
    assert b_r._last_goals is not None
    assert b_r._last_goals["ring_pip_flex"] == pytest.approx(100.0)
    assert b_r._last_goals["pinky_pip_flex"] == pytest.approx(100.0)
    assert h1_r.goal["ring_pip_flex"] == pytest.approx(100.0)
    assert h1_r.goal["pinky_pip_flex"] == pytest.approx(100.0)
    _, goals_r0, _ = b_r.step()
    assert goals_r0["ring_pip_flex"] == pytest.approx(100.0) and goals_r0["pinky_pip_flex"] == pytest.approx(100.0)
    b_r.stop()
    assert not sim_r.controller.enabled and not h1_r.enabled


def test_r47_deep_cwd_relative_leaf_symlinks_succeed_and_kill_realpath_mutant(tmp_path, monkeypatch, capsys):
    """CARBON-R46-3: In a deep working directory (len(cwd) == PATH_MAX - 15), live relative leaf symlinks
    (single, chained, same-dir, via ancestor directory symlink, and via `..`) must resolve relative to their
    parent without prepending os.getcwd() (never falsely raising 'path limit'), preserve symlink identity and
    target file permissions, still reject broken/loop/overlong/read-only leaf symlinks pre-link, and kill the
    old `Path(os.path.realpath(leaf))` regression."""
    import os
    import stat
    from pathlib import Path

    from app import io_utils
    from app.link import HOME_COUNTS
    from app.policy import ReplayPolicy
    from app.recorder import validate_episode_output_path

    real_root = Path(os.path.realpath(tmp_path))
    path_max = io_utils._dir_path_max(real_root)

    target_len = path_max - 15
    deep_dir = _make_dir_of_byte_len(real_root, target_len, "deep_r47_leaf", pad_char="c")

    (deep_dir / "real").mkdir()
    (deep_dir / "sub").mkdir()
    (deep_dir / "lnk_dir").symlink_to("real")

    monkeypatch.chdir(deep_dir)
    _patch_cli_clock(monkeypatch)
    try:
        # Targets whose absolute realpath >= path_max while relative paths are tiny.
        real_h = Path("real/h.json")
        real_h.write_text(json.dumps([HOME_COUNTS] * N), encoding="utf-8")
        real_h.chmod(0o640)
        real_ep = Path("real/ep.npz")
        real_ep.write_bytes(b"placeholder")
        real_ep.chmod(0o640)
        same_dir = Path("newfile12.json")
        same_dir.write_text(json.dumps([HOME_COUNTS] * N), encoding="utf-8")

        Path("h_sym.json").symlink_to("real/h.json")
        Path("h_sym2.json").symlink_to("h_sym.json")
        Path("via_dir.json").symlink_to("lnk_dir/h.json")
        Path("via_up.json").symlink_to("sub/../real/h.json")
        Path("same_sym.json").symlink_to("newfile12.json")
        Path("ep_sym.npz").symlink_to("real/ep.npz")
        Path("broken_sym.json").symlink_to("real/missing.json")
        Path("loop_a.json").symlink_to("loop_b.json")
        Path("loop_b.json").symlink_to("loop_a.json")

        # Sanity: the old `os.path.realpath(leaf)` behavior WOULD exceed path_max here (mutant kill proof):
        # realpath("same_sym.json") itself is >= path_max and is rejected if passed directly.
        old_same_real = Path(os.path.realpath("same_sym.json"))
        assert len(os.fsencode(str(old_same_real))) >= path_max
        with pytest.raises(ValueError, match="path limit"):
            io_utils.resolve_output_path(old_same_real, label="home path", temp_suffix=".tmp")

        # Positive resolution across all relative leaf symlink topologies.
        assert io_utils.resolve_output_path("h_sym.json", label="home path", temp_suffix=".tmp") == (
            Path("h_sym.json"),
            Path("real/h.json"),
        )
        assert io_utils.resolve_output_path("h_sym2.json", label="home path", temp_suffix=".tmp") == (
            Path("h_sym2.json"),
            Path("real/h.json"),
        )
        assert io_utils.resolve_output_path("via_dir.json", label="home path", temp_suffix=".tmp") == (
            Path("via_dir.json"),
            Path("real/h.json"),
        )
        assert io_utils.resolve_output_path("via_up.json", label="home path", temp_suffix=".tmp") == (
            Path("via_up.json"),
            Path("real/h.json"),
        )
        assert io_utils.resolve_output_path("same_sym.json", label="home path", temp_suffix=".tmp") == (
            Path("same_sym.json"),
            Path("newfile12.json"),
        )
        assert validate_episode_output_path("ep_sym") == Path("ep_sym.npz")

        # End-to-end CLI home, home --arm, info, record, and direct atomic_write preserve symlinks & file mode.
        for sym in ("h_sym.json", "h_sym2.json", "via_dir.json", "via_up.json", "same_sym.json"):
            assert cli.main(["home", "--sim", "--home", sym]) == 0
            capsys.readouterr()
            assert Path(sym).is_symlink()
        assert stat.S_IMODE(os.stat(real_h).st_mode) == 0o640

        seeded = [HOME_COUNTS + 11 if not name.startswith("thumb") else HOME_COUNTS - 7 for name in P.JOINT_NAMES]
        real_h.write_text(json.dumps(seeded), encoding="utf-8")
        assert cli.main(["home", "--sim", "--arm", "thumb", "--home", "h_sym2.json"]) == 0
        capsys.readouterr()
        assert Path("h_sym.json").is_symlink() and Path("h_sym2.json").is_symlink()
        merged = json.loads(real_h.read_text(encoding="utf-8"))
        for idx, name in enumerate(P.JOINT_NAMES):
            if not name.startswith("thumb"):
                assert merged[idx] == HOME_COUNTS + 11
        assert cli.main(["info", "--sim", "--home", "h_sym.json"]) == 0
        capsys.readouterr()

        assert cli.main(["record", "ep_sym", "--sim", "--seconds", "0.05"]) == 0
        capsys.readouterr()
        assert Path("ep_sym.npz").is_symlink()
        assert stat.S_IMODE(os.stat(real_ep).st_mode) == 0o640
        assert len(ReplayPolicy(real_ep).t) >= 1

        io_utils.atomic_write("via_up.json", lambda fh: fh.write(b"[42]"), label="home path")
        assert Path("via_up.json").is_symlink() and real_h.read_bytes() == b"[42]"
        assert not any(p.name.startswith(".tmp-") for p in Path("real").iterdir())

        # Negative guards still hold in deep cwd: broken symlink, loop, directory symlink, read-only target.
        with pytest.raises(ValueError, match="broken symlink"):
            io_utils.resolve_output_path("broken_sym.json", label="home path")
        with pytest.raises(ValueError, match="symlink loop"):
            io_utils.resolve_output_path("loop_a.json", label="home path")
        with pytest.raises(ValueError, match="directory"):
            io_utils.resolve_output_path("lnk_dir", label="home path")
        if os.geteuid() != 0:
            ro_file = Path("real/ro.json")
            ro_file.write_text("[]", encoding="utf-8")
            ro_file.chmod(0o444)
            Path("ro_sym.json").symlink_to("real/ro.json")
            try:
                with pytest.raises(PermissionError, match="not writable"):
                    io_utils.resolve_output_path("ro_sym.json", label="home path")
            finally:
                ro_file.chmod(0o644)
    finally:
        monkeypatch.undo()


# --- R48 (CARBON-R47-3, OPUS-R47-2): multi-hop relative leaf symlink dotdot collapse & 50-length basetemp helper ---


def test_r48_leaf_symlink_multihop_dotdot_collapse_and_guards(tmp_path, monkeypatch, capsys):
    """CARBON-R47-3: `_resolve_leaf_symlink()` must collapse verified non-symlink `dir/..` segments so valid
    multi-hop relative leaf symlink chains across sibling directories (both absolute and relative, including
    in a deep cwd) succeed cleanly without false `PATH_MAX` failures, while still preserving POSIX
    `symlink_dir/..` resolution and rejecting real `PATH_MAX` violations, symlink loops, broken `dir/..`,
    and unsearchable directories."""
    import os
    import shutil
    import stat
    from pathlib import Path

    from app import io_utils
    from app.link import HOME_COUNTS

    real_root = Path(os.path.realpath(tmp_path))
    path_max = io_utils._dir_path_max(real_root)

    # 1. Exact CARBON-R47-3 repro: 22-hop relative leaf symlink chain across two 45-byte sibling directories
    #    (realpath ~111 B, relative input 57 B; uncollapsed raw concatenation would exceed 1024 B PATH_MAX!).
    def _build_22hop_chain(parent: Path) -> tuple[Path, Path, Path]:
        dir_a = parent / ("dir_alpha_" + "a" * 35)
        dir_b = parent / ("dir_bravo_" + "b" * 35)
        dir_a.mkdir()
        dir_b.mkdir()
        target = dir_a / "target.json"
        target.write_text(json.dumps([HOME_COUNTS] * N), encoding="utf-8")
        target.chmod(0o640)
        # Build chain backwards from hop_21 -> target.json up to hop_00.
        next_dir, next_name = dir_a, "target.json"
        for idx in range(21, -1, -1):
            cur_dir = dir_a if idx % 2 == 0 else dir_b
            hop = cur_dir / f"hop_{idx:02d}.json"
            if cur_dir == next_dir:
                hop.symlink_to(next_name)
            else:
                hop.symlink_to(f"../{next_dir.name}/{next_name}")
            next_dir, next_name = cur_dir, hop.name
        return dir_a, dir_a / "hop_00.json", target

    shallow = real_root / "chain_shallow"
    shallow.mkdir()
    dir_a, entry_abs, target_abs = _build_22hop_chain(shallow)
    assert os.stat(entry_abs).st_size > 0
    assert len(os.fsencode(os.path.realpath(entry_abs))) < path_max

    # Absolute 22-hop chain resolves cleanly to the collapsed target without false PATH_MAX rejection.
    assert io_utils.resolve_output_path(entry_abs, label="home path", temp_suffix=".tmp") == (
        entry_abs,
        target_abs,
    )
    _patch_cli_clock(monkeypatch)
    try:
        assert cli.main(["home", "--sim", "--home", str(entry_abs)]) == 0
        capsys.readouterr()
    finally:
        monkeypatch.undo()
    assert entry_abs.is_symlink()
    assert stat.S_IMODE(os.stat(target_abs).st_mode) == 0o640

    # Relative 22-hop chain from shallow cwd resolves cleanly to `dir_alpha_.../target.json`.
    rel_entry = Path(dir_a.name) / "hop_00.json"
    rel_target = Path(dir_a.name) / "target.json"
    monkeypatch.chdir(shallow)
    _patch_cli_clock(monkeypatch)
    try:
        assert io_utils.resolve_output_path(rel_entry, label="home path", temp_suffix=".tmp") == (
            rel_entry,
            rel_target,
        )
        assert cli.main(["home", "--sim", "--home", str(rel_entry)]) == 0
        capsys.readouterr()
        assert rel_entry.is_symlink()
        assert len(json.loads(rel_target.read_text(encoding="utf-8"))) == N
    finally:
        monkeypatch.undo()

    # 2. Same 22-hop relative leaf symlink chain inside a deep cwd (len(cwd) == path_max - 15).
    deep_cwd = _make_dir_of_byte_len(real_root, path_max - 15, "r48_deep_chain", pad_char="c")
    monkeypatch.chdir(deep_cwd)
    _patch_cli_clock(monkeypatch)
    try:
        deep_dir_a, _, _ = _build_22hop_chain(Path("."))
        deep_rel_entry = Path(deep_dir_a.name) / "hop_00.json"
        deep_rel_target = Path(deep_dir_a.name) / "target.json"
        assert len(os.fsencode(os.path.realpath(deep_rel_entry))) >= path_max
        assert io_utils.resolve_output_path(deep_rel_entry, label="home path", temp_suffix=".tmp") == (
            deep_rel_entry,
            deep_rel_target,
        )
        io_utils.atomic_write(deep_rel_entry, lambda fh: fh.write(b"[99]"), label="home path")
        assert deep_rel_entry.is_symlink()
        assert deep_rel_target.read_bytes() == b"[99]"
        assert stat.S_IMODE(os.stat(deep_rel_target).st_mode) == 0o640
    finally:
        monkeypatch.undo()

    # 3. Directory-symlink `..` MUST follow POSIX symlink-parent semantics (expand `dir_sym -> nested/rs2`
    #    before applying `..`, resolving to `nested/target.json`, NEVER lexically collapsing to `target.json`).
    sym_case = real_root / "sym_dotdot_case"
    (sym_case / "nested" / "rs2").mkdir(parents=True)
    wrong_target = sym_case / "target.json"
    right_target = sym_case / "nested" / "target.json"
    wrong_target.write_text("WRONG", encoding="utf-8")
    right_target.write_text("RIGHT", encoding="utf-8")
    (sym_case / "dir_sym").symlink_to("nested/rs2")
    (sym_case / "via_dir_sym_up.json").symlink_to("dir_sym/../target.json")

    monkeypatch.chdir(sym_case)
    try:
        out_p, dest_p = io_utils.resolve_output_path("via_dir_sym_up.json", label="home path", temp_suffix=".tmp")
        assert out_p == Path("via_dir_sym_up.json")
        assert dest_p == Path("nested/target.json")
        io_utils.atomic_write("via_dir_sym_up.json", lambda fh: fh.write(b"UPDATED"), label="home path")
        assert Path("via_dir_sym_up.json").is_symlink()
        assert right_target.read_bytes() == b"UPDATED"
        assert wrong_target.read_bytes() == b"WRONG"

        # 4. Broken `missing/../`, regular-file `reg/../`, unsearchable `locked/../`, and cross-dir symlink loop.
        (sym_case / "reg.txt").write_text("x", encoding="utf-8")
        (sym_case / "bad_missing.json").symlink_to("no_such_dir/../target.json")
        (sym_case / "bad_notdir.json").symlink_to("reg.txt/../target.json")
        with pytest.raises(ValueError, match="broken symlink"):
            io_utils.resolve_output_path("bad_missing.json", label="home path")
        with pytest.raises(ValueError, match="broken symlink"):
            io_utils.resolve_output_path("bad_notdir.json", label="home path")

        (sym_case / "loop_d1").mkdir()
        (sym_case / "loop_d2").mkdir()
        (sym_case / "loop_d1" / "a.json").symlink_to("../loop_d2/b.json")
        (sym_case / "loop_d2" / "b.json").symlink_to("../loop_d1/a.json")
        with pytest.raises(ValueError, match="symlink loop"):
            io_utils.resolve_output_path("loop_d1/a.json", label="home path")

        if os.geteuid() != 0:
            locked = sym_case / "locked_dir"
            locked.mkdir()
            (sym_case / "bad_locked.json").symlink_to("locked_dir/../target.json")
            locked.chmod(0o000)
            try:
                with pytest.raises(PermissionError, match="not accessible"):
                    io_utils.resolve_output_path("bad_locked.json", label="home path")
            finally:
                locked.chmod(0o755)
    finally:
        monkeypatch.undo()

    # 5. Real PATH_MAX violation at the end of a `../` relative chain is still rejected pre-link with `path limit`.
    over_base = real_root / "over_chain_base"
    (over_base / "hop_dir").mkdir(parents=True)
    # Build a relative directory whose symlink target (`../<dir>/h.json`) fits < path_max (1024),
    # while the collapsed final target (`<dir>/over_target_long_24.json`) >= path_max.
    rel_parts: list[str] = []
    tot = 0
    over_dir_len = path_max - 20
    while tot + 50 < over_dir_len:
        rel_parts.append("z" * 49)
        tot += 50
    rel_parts.append("w" * (over_dir_len - tot))
    long_rel_dir = Path(*rel_parts)
    assert len(os.fsencode(str(long_rel_dir))) == over_dir_len
    monkeypatch.chdir(over_base)
    try:
        long_rel_dir.mkdir(parents=True)
        old_cwd = Path.cwd()
        os.chdir(long_rel_dir)
        try:
            Path("over_target_long_24.json").write_text("[]", encoding="utf-8")
            Path("h.json").symlink_to("over_target_long_24.json")
        finally:
            os.chdir(old_cwd)
        Path("hop_dir/start.json").symlink_to(Path("..") / long_rel_dir / "h.json")
        assert len(os.fsencode(str(long_rel_dir / "over_target_long_24.json"))) >= path_max
        assert os.stat("hop_dir/start.json").st_size > 0
        # Under POSIX dir_fd (R51), kernel-stat-able `hop_dir/start.json` succeeds & updates target preserving symlinks!
        out_s, dest_s = io_utils.resolve_output_path("hop_dir/start.json", label="home path")
        assert out_s == Path("hop_dir/start.json") and os.path.samefile(dest_s, "hop_dir/start.json")
        io_utils.atomic_write("hop_dir/start.json", lambda fh: fh.write(b"[48]"), label="home path")
        assert Path("hop_dir/start.json").is_symlink() and Path("hop_dir/start.json").read_bytes() == b"[48]"
        # Whereas a caller path itself >= path_max is still rejected pre-link with `path limit`.
        with pytest.raises(ValueError, match="path limit"):
            io_utils.resolve_output_path(long_rel_dir / "over_target_long_24.json", label="home path")
    finally:
        shutil.rmtree(long_rel_dir.parts[0], ignore_errors=True)
        monkeypatch.undo()


def test_r48_make_dir_of_byte_len_handles_all_50_remainders(tmp_path):
    """OPUS-R47-2: `_make_dir_of_byte_len` must succeed deterministically for all 50 start-length remainders mod 50."""
    import os
    from pathlib import Path

    from app import io_utils

    real_root = Path(os.path.realpath(tmp_path))
    path_max = io_utils._dir_path_max(real_root)
    target_len = path_max - 15
    for k in range(1, 51):
        prefix = real_root / ("x" * k)
        prefix.mkdir()
        built = _make_dir_of_byte_len(prefix, target_len, "t", pad_char="c")
        assert len(os.fsencode(str(built))) == target_len
        assert built.is_dir()


# --- R49 (CARBON-R48-3): directory-symlink dotdot expansion in shallow/deep cwd, guards, and fuzzing ---


def test_r49_dir_symlink_dotdot_multihop_shallow_deep_guards_and_fuzz(tmp_path, monkeypatch, capsys):
    """CARBON-R48-3: `_join_collapsing_dotdot()` must expand live searchable directory symlinks under a
    shared hop budget before collapsing `..`, so valid multi-hop relative leaf symlink chains traversing
    a directory symlink succeed cleanly in both shallow and `PATH_MAX - 15` deep working directories,
    while preserving POSIX `symlink_dir/..` semantics and rejecting loops, dangling/non-dir/locked links,
    and real `PATH_MAX` violations."""
    import os
    import random
    import stat
    from pathlib import Path

    from app import io_utils
    from app.link import HOME_COUNTS

    real_root = Path(os.path.realpath(tmp_path))
    path_max = io_utils._dir_path_max(real_root)

    def _build_14hop_dirsym_chain(parent: Path) -> tuple[str, Path, Path]:
        (parent / "rdir").mkdir()
        dsym = "dsym_" + "d" * 60
        (parent / dsym).symlink_to("rdir")
        tgt = parent / "rdir" / "tgt.json"
        tgt.write_text(json.dumps([HOME_COUNTS] * N), encoding="utf-8")
        tgt.chmod(0o640)
        for i in range(14):
            cn = f"h{i:02d}_" + "x" * 20 + ".json"
            nn = f"h{i + 1:02d}_" + "x" * 20 + ".json" if i + 1 < 14 else "tgt.json"
            (parent / "rdir" / cn).symlink_to(f"../{dsym}/{nn}")
        return dsym, Path(dsym) / ("h00_" + "x" * 20 + ".json"), tgt

    # 1. Exact CARBON-R48-3 reproducer in shallow cwd (14 leaf hops + 14 dir-symlink expansions = 28 <= 32).
    shallow = real_root / "r49_shallow"
    shallow.mkdir()
    dsym_s, rel_entry_s, tgt_s = _build_14hop_dirsym_chain(shallow)
    monkeypatch.chdir(shallow)
    _patch_cli_clock(monkeypatch)
    try:
        assert os.stat(rel_entry_s).st_size > 0
        out_p, dest_p = io_utils.resolve_output_path(rel_entry_s, label="home path", temp_suffix=".tmp")
        assert out_p == rel_entry_s
        assert dest_p == Path("rdir/tgt.json")
        assert len(os.fsencode(str(dest_p))) < 100
        assert cli.main(["home", "--sim", "--home", str(rel_entry_s)]) == 0
        capsys.readouterr()
        assert rel_entry_s.is_symlink() and Path(dsym_s).is_symlink()
        assert stat.S_IMODE(os.stat(tgt_s).st_mode) == 0o640
    finally:
        monkeypatch.undo()

    # 2. Exact CARBON-R48-3 reproducer in deep cwd (`len(cwd) == path_max - 14` so realpath(tgt) == path_max).
    deep_cwd = _make_dir_of_byte_len(real_root, path_max - 14, "r49_deep_dsym", pad_char="k")
    monkeypatch.chdir(deep_cwd)
    try:
        dsym_d, rel_entry_d, _ = _build_14hop_dirsym_chain(Path("."))
        assert len(os.fsencode(os.path.realpath(rel_entry_d))) >= path_max
        out_p, dest_p = io_utils.resolve_output_path(rel_entry_d, label="home path", temp_suffix=".tmp")
        assert out_p == rel_entry_d
        assert dest_p == Path("rdir/tgt.json")
        io_utils.atomic_write(rel_entry_d, lambda fh: fh.write(b"[49]"), label="home path")
        assert rel_entry_d.is_symlink() and Path(dsym_d).is_symlink()
        assert (Path("rdir") / "tgt.json").read_bytes() == b"[49]"
        assert stat.S_IMODE(os.stat(Path("rdir") / "tgt.json").st_mode) == 0o640
    finally:
        monkeypatch.undo()

    # 2b. Deep-cwd absolute directory symlink: kernel `os.stat("via_abs.json")` succeeds (`1004 + 10 = 1014 < 1024`),
    #     while `deep_abs / <sibling_temp>` (`1002 + 1 + 25 = 1028 >= 1024`) would overflow PATH_MAX if expanded
    #     naively to an absolute path; collapsing `expanded/.. == cur.parent` keeps `dest == Path("a.json")` (6 B).
    deep_abs = _make_dir_of_byte_len(real_root, path_max - 22, "r49_deep_abs", pad_char="m")
    monkeypatch.chdir(deep_abs)
    try:
        (Path(".") / "r").mkdir()
        (Path(".") / "a.json").write_text("OLD", encoding="utf-8")
        (Path(".") / "abs_dsym").symlink_to(str(deep_abs / "r"))
        (Path(".") / "via_abs.json").symlink_to("abs_dsym/../a.json")
        assert os.stat("via_abs.json").st_size > 0
        assert len(os.fsencode(str(deep_abs / io_utils._sample_temp_name(".tmp")))) >= path_max
        out_a, dest_a = io_utils.resolve_output_path("via_abs.json", label="home path", temp_suffix=".tmp")
        assert out_a == Path("via_abs.json")
        assert dest_a == Path("a.json")
        io_utils.atomic_write("via_abs.json", lambda fh: fh.write(b"NEW_ABS"), label="home path")
        assert Path("via_abs.json").is_symlink()
        assert Path("a.json").read_bytes() == b"NEW_ABS"
    finally:
        monkeypatch.undo()

    # 3. Chained dir symlinks, nested symlink-inside-symlink, "."/".." dir-symlink targets, and error guards.
    edge = real_root / "r49_edge"
    (edge / "nested" / "rs2").mkdir(parents=True)
    (edge / "p" / "q").mkdir(parents=True)
    (edge / "p" / "r" / "s").mkdir(parents=True)
    (edge / "a" / "b").mkdir(parents=True)
    (edge / "wrong.json").write_text("WRONG", encoding="utf-8")
    (edge / "nested" / "target.json").write_text("RIGHT", encoding="utf-8")
    (edge / "p" / "r" / "target.json").write_text("NESTED", encoding="utf-8")
    (edge / "target.json").write_text("ROOT", encoding="utf-8")
    (edge / "reg.txt").write_text("FILE", encoding="utf-8")

    (edge / "dsym1").symlink_to("nested/rs2")
    (edge / "dsym2").symlink_to("dsym1")
    (edge / "via_chained.json").symlink_to("dsym2/../target.json")

    (edge / "sym_a").symlink_to("p/q")
    (edge / "p" / "q" / "sym_b").symlink_to("../r/s")
    (edge / "via_nested.json").symlink_to("sym_a/sym_b/../target.json")

    (edge / "a" / "sym_dot").symlink_to(".")
    (edge / "a" / "via_dot.json").symlink_to("sym_dot/../target.json")
    (edge / "a" / "b" / "sym_up").symlink_to("..")
    (edge / "via_up.json").symlink_to("a/b/sym_up/../target.json")

    # Dangling, non-dir, looping, and unsearchable directory symlinks before `..`.
    (edge / "dangling_dsym").symlink_to("missing_dir")
    (edge / "via_dangling.json").symlink_to("dangling_dsym/../target.json")
    (edge / "file_dsym").symlink_to("reg.txt")
    (edge / "via_file_dsym.json").symlink_to("file_dsym/../target.json")
    (edge / "dloop1").symlink_to("dloop2")
    (edge / "dloop2").symlink_to("dloop1")
    (edge / "via_dloop.json").symlink_to("dloop1/../target.json")

    # Shared hop-budget exhaustion across dir-symlink expansions (direct _join_collapsing_dotdot check).
    monkeypatch.chdir(edge)
    try:
        assert io_utils.resolve_output_path("via_chained.json", label="home path")[1] == Path("nested/target.json")
        assert io_utils.resolve_output_path("via_nested.json", label="home path")[1] == Path("p/r/target.json")
        assert io_utils.resolve_output_path("a/via_dot.json", label="home path")[1] == Path("target.json")
        assert io_utils.resolve_output_path("via_up.json", label="home path")[1] == Path("target.json")

        with pytest.raises(ValueError, match="broken symlink"):
            io_utils.resolve_output_path("via_dangling.json", label="home path")
        with pytest.raises(ValueError, match="broken symlink"):
            io_utils.resolve_output_path("via_file_dsym.json", label="home path")
        with pytest.raises(ValueError, match="symlink loop"):
            io_utils.resolve_output_path("via_dloop.json", label="home path")
        with pytest.raises(ValueError, match="symlink loop"):
            io_utils._walk_path_fd("via_chained.json", label="home path", max_hops=1)

        if os.geteuid() != 0:
            locked = edge / "locked_behind_sym"
            locked.mkdir()
            (edge / "sym_locked").symlink_to("locked_behind_sym")
            (edge / "via_sym_locked.json").symlink_to("sym_locked/../target.json")
            locked.chmod(0o000)
            try:
                with pytest.raises(PermissionError, match="not accessible"):
                    io_utils.resolve_output_path("via_sym_locked.json", label="home path")
            finally:
                locked.chmod(0o755)
    finally:
        monkeypatch.undo()

    # 4. Deterministic randomized fuzzing: 200 multi-hop chains mixing real dirs, relative/chained/absolute
    #    directory symlinks, and `..` traversals (checked with both absolute and relative arguments).
    fuzz_root = real_root / "r49_fuzz"
    fuzz_root.mkdir()
    real_dirs = [fuzz_root / "d0", fuzz_root / "d1" / "sub", fuzz_root / "d2" / "x" / "y"]
    for d in real_dirs:
        d.mkdir(parents=True)
    # Mix of relative, chained, and absolute directory symlinks.
    (fuzz_root / "ds_rel0").symlink_to("d0")
    (fuzz_root / "ds_rel1").symlink_to("d1/sub")
    (fuzz_root / "ds_chain").symlink_to("ds_rel1")
    (fuzz_root / "ds_abs2").symlink_to(str(fuzz_root / "d2" / "x" / "y"))
    (fuzz_root / "d1" / "ds_local").symlink_to("sub")
    (fuzz_root / "d2" / "x" / "ds_up").symlink_to("../../d1/sub")

    rng = random.Random(49)
    entry_dirs = [
        ("d0", fuzz_root / "d0", 1),
        ("d1/sub", fuzz_root / "d1" / "sub", 2),
        ("d2/x/y", fuzz_root / "d2" / "x" / "y", 3),
        ("ds_rel0", fuzz_root / "d0", 1),
        ("ds_rel1", fuzz_root / "d1" / "sub", 2),
        ("ds_chain", fuzz_root / "d1" / "sub", 2),
        ("ds_abs2", fuzz_root / "d2" / "x" / "y", 3),
        ("d1/ds_local", fuzz_root / "d1" / "sub", 2),
        ("d2/x/ds_up", fuzz_root / "d1" / "sub", 2),
    ]
    monkeypatch.chdir(fuzz_root)
    try:
        for case_idx in range(200):
            tgt_dir = rng.choice(real_dirs)
            tgt_file = tgt_dir / f"tgt_{case_idx}.json"
            tgt_file.write_text("INIT", encoding="utf-8")
            n_hops = rng.randint(1, 7)
            next_real_dir = tgt_dir
            next_name = tgt_file.name
            first_link: Path | None = None
            for hop_idx in range(n_hops - 1, -1, -1):
                # Pick a hosting real directory and an entry prefix reaching `next_real_dir`.
                host_real = rng.choice(real_dirs)
                link_path = host_real / f"c{case_idx}_h{hop_idx}.json"
                # Choose either a direct relative path, absolute path, or directory-symlink-with-dotdot detour!
                mode = rng.randrange(4)
                if mode == 0:
                    # Traverse through a directory symlink + `..` detour.
                    ds_prefix, ds_real, ds_depth = rng.choice(entry_dirs)
                    # Build path from host_real to fuzz_root, then ds_prefix, then ".." * ds_depth, then rel(next_real_dir).
                    host_depth = len(host_real.relative_to(fuzz_root).parts)
                    to_root = "/".join([".."] * host_depth)
                    back_to_root = "/".join([".."] * ds_depth)
                    rel_next = next_real_dir.relative_to(fuzz_root).as_posix()
                    target_str = f"{to_root}/{ds_prefix}/{back_to_root}/{rel_next}/{next_name}"
                elif mode == 1:
                    # Reach next_real_dir via a matching directory symlink if available.
                    cands = [p for p, rd, _ in entry_dirs if rd == next_real_dir]
                    host_depth = len(host_real.relative_to(fuzz_root).parts)
                    to_root = "/".join([".."] * host_depth)
                    target_str = f"{to_root}/{rng.choice(cands)}/{next_name}"
                elif mode == 2:
                    target_str = str(next_real_dir / next_name)
                else:
                    target_str = os.path.relpath(next_real_dir / next_name, host_real)
                link_path.symlink_to(target_str)
                next_real_dir = host_real
                next_name = link_path.name
                first_link = link_path

            assert first_link is not None
            # Access via both relative (optionally through a matching dir symlink) and absolute arguments.
            rel_cands = [p for p, rd, _ in entry_dirs if rd == first_link.parent]
            rel_arg = Path(rng.choice(rel_cands)) / first_link.name
            for arg in (rel_arg, first_link):
                _, dest = io_utils.resolve_output_path(arg, label="home path", temp_suffix=".tmp")
                assert os.path.realpath(dest) == os.path.realpath(tgt_file), (case_idx, arg, dest, tgt_file)
                payload = f"ok_{case_idx}_{arg.is_absolute()}".encode()
                io_utils.atomic_write(arg, lambda fh, b=payload: fh.write(b), label="home path")
                assert first_link.is_symlink()
                assert tgt_file.read_bytes() == payload
    finally:
        monkeypatch.undo()


# --- R50 (NEON-R49-1, CARBON-R49-1, OPUS-R49-1): unified re-anchor, shortest-rep dir-symlink, parent detours, deep fuzz ---


def test_r50_dir_symlink_reanchor_shortest_rep_parent_detours_and_deep_fuzz(tmp_path, monkeypatch):
    """Pin all three R49 io_utils findings (NEON-R49-1, CARBON-R49-1, OPUS-R49-1):
    - Ancestor-to-`.` `samefile` re-anchoring without `os.getcwd()` or magic `path_max - 64` threshold across
      1-level, 2-level, and 14-hop chains at `cwd_len` in {816, 910, 939, 965, 995, path_max - 20}.
    - Parent-component `dir/..` and `dir_symlink/..` collapse in `_validate_and_resolve()` for direct caller
      paths (shallow 1013-B `sub/..` detour and 910-B CWD direct `abs_dsym/../real.npz`).
    - Shortest kernel-valid representation for long relative dir-symlink targets (`OPUS-R49-1`: 858-B relative
      target `p/dsym -> A.../B.../C.../D.../real`) for BOTH relative and absolute callers, plus external
      absolute dir-symlink targets in deep CWDs.
    - Differential fuzzing across BOTH shallow and `path_max - 20` deep working directories."""
    import os
    import random
    from pathlib import Path

    from app import io_utils

    real_root = Path(os.path.realpath(tmp_path))
    path_max = io_utils._dir_path_max(real_root)

    # 1. NEON-R49-1(a): 1-hop `dlink/leaf.json` at `cwd_len = path_max - 208` (816 B on macOS, < 960 B) with 235-B leaf.
    d816 = _make_dir_of_byte_len(real_root, path_max - 208, "r50_n816", pad_char="a")
    monkeypatch.chdir(d816)
    try:
        (Path(".") / "sub").mkdir()
        big235 = "f" * 230 + ".json"
        assert len(os.fsencode(big235)) == 235
        Path(big235).write_text("OLD816", encoding="utf-8")
        (Path(".") / "dlink").symlink_to(str(d816 / "sub"))
        (Path("sub") / "leaf.json").symlink_to(f"../{big235}")
        assert os.stat("dlink/leaf.json").st_size == 6
        out_p, dest_p = io_utils.resolve_output_path("dlink/leaf.json", label="home path", temp_suffix=".tmp")
        assert out_p == Path("dlink/leaf.json")
        assert dest_p == Path(big235)
        io_utils.atomic_write("dlink/leaf.json", lambda fh: fh.write(b"NEW816"), label="home path")
        assert (Path("sub") / "leaf.json").is_symlink() and Path("dlink").is_symlink()
        assert Path(big235).read_bytes() == b"NEW816"
    finally:
        monkeypatch.undo()

    # 2. NEON-R49-1(b): 1-hop, 2-hop, 2-level `d_sub2`, and short-name `d -> <cwd>/sub1_long_name/sub2` at 939 B CWD.
    d939 = _make_dir_of_byte_len(real_root, path_max - 85, "r50_n939", pad_char="b")
    monkeypatch.chdir(d939)
    try:
        (Path(".") / "sub").mkdir()
        (Path(".") / "sub1" / "sub2").mkdir(parents=True)
        (Path(".") / "sub1_long_name" / "sub2").mkdir(parents=True)
        f105 = "g" * 100 + ".json"
        assert len(os.fsencode(f105)) == 105
        Path(f105).write_text("ROOT105", encoding="utf-8")
        (Path("sub1") / f105).write_text("SUB1_105", encoding="utf-8")
        (Path("sub1_long_name") / f105).write_text("LONG_105", encoding="utf-8")
        (Path(".") / "dlink").symlink_to(str(d939 / "sub"))
        (Path(".") / "d_sub2").symlink_to(str(d939 / "sub1" / "sub2"))
        (Path(".") / "d").symlink_to(str(d939 / "sub1_long_name" / "sub2"))

        (Path("sub") / "leaf_back.json").symlink_to(f"../{f105}")
        (Path(".") / "mid.json").symlink_to(f105)
        (Path(".") / "leaf.json").symlink_to("dlink/../mid.json")
        (Path("sub1") / "sub2" / "leaf.json").symlink_to(f"../{f105}")
        (Path("sub1_long_name") / "sub2" / "leaf.json").symlink_to(f"../{f105}")

        for entry, expected_dest in (
            ("dlink/leaf_back.json", Path(f105)),
            ("leaf.json", Path(f105)),
            ("d_sub2/leaf.json", Path("sub1") / f105),
            ("d/leaf.json", Path("sub1_long_name") / f105),
        ):
            assert os.stat(entry).st_size > 0
            _, got_dest = io_utils.resolve_output_path(entry, label="home path", temp_suffix=".tmp")
            assert got_dest == expected_dest, (entry, got_dest, expected_dest)
            payload = f"OK_{entry}".encode()
            io_utils.atomic_write(entry, lambda fh, b=payload: fh.write(b), label="home path")
            assert expected_dest.read_bytes() == payload
    finally:
        monkeypatch.undo()

    # 3. NEON-R49-1(c): 1-hop AND 14-hop `dsym/../../a.json` through `<cwd>/r1/r2` at `cwd_len = path_max - 29` (995 B).
    d995 = _make_dir_of_byte_len(real_root, path_max - 29, "r50_n995", pad_char="c")
    monkeypatch.chdir(d995)
    try:
        (Path(".") / "r1" / "r2").mkdir(parents=True)
        Path("a.json").write_text("OLD995", encoding="utf-8")
        Path("dsym").symlink_to(str(d995 / "r1" / "r2"))
        Path("via_abs2.json").symlink_to("dsym/../../a.json")
        assert os.stat("via_abs2.json").st_size == 6
        _, dest_1 = io_utils.resolve_output_path("via_abs2.json", label="home path", temp_suffix=".tmp")
        assert dest_1 == Path("a.json")
        io_utils.atomic_write("via_abs2.json", lambda fh: fh.write(b"NEW995_1"), label="home path")
        assert Path("via_abs2.json").is_symlink() and Path("a.json").read_bytes() == b"NEW995_1"

        dsym_long = "dsym_" + "q" * 65  # 70 B name; 14 leaf hops + 14 dir-symlink expansions = 28 <= 32
        Path(dsym_long).symlink_to(str(d995 / "r1" / "r2"))
        for i in range(14):
            nxt_name = f"h{i + 1:02d}.json" if i + 1 < 14 else "a.json"
            Path(f"h{i:02d}.json").symlink_to(f"{dsym_long}/../../{nxt_name}")
        assert os.stat("h00.json").st_size > 0
        _, dest_14 = io_utils.resolve_output_path("h00.json", label="home path", temp_suffix=".tmp")
        assert dest_14 == Path("a.json")
        io_utils.atomic_write("h00.json", lambda fh: fh.write(b"NEW995_14"), label="home path")
        assert Path("h00.json").is_symlink() and Path("a.json").read_bytes() == b"NEW995_14"
    finally:
        monkeypatch.undo()

    # 4. CARBON-R49-1(a): 910-B CWD `"link.npz"` AND direct `"abs_dsym/../real.npz"`.
    d910 = _make_dir_of_byte_len(real_root, path_max - 114, "r50_c910", pad_char="d")
    monkeypatch.chdir(d910)
    try:
        sub84 = "sub_" + "s" * 80
        (Path(".") / "r1" / sub84).mkdir(parents=True)
        (Path("r1") / "real.npz").write_bytes(b"ok")
        Path("abs_dsym").symlink_to(str(d910 / "r1" / sub84))
        Path("link.npz").symlink_to("abs_dsym/../real.npz")
        for p in ("link.npz", "abs_dsym/../real.npz"):
            assert os.stat(p).st_size > 0
            assert io_utils.validate_output_path(p, label="recording", suffix=".npz") == Path(p)
            _, dest_c = io_utils.resolve_output_path(p, label="recording", suffix=".npz")
            assert dest_c == Path("r1/real.npz")
            payload = f"WROTE_{p}".encode()
            io_utils.atomic_write(p, lambda fh, b=payload: fh.write(b), suffix=".tmp.npz", label="recording")
            assert (Path("r1") / "real.npz").read_bytes() == payload
        assert Path("link.npz").is_symlink() and Path("abs_dsym").is_symlink()
    finally:
        monkeypatch.undo()

    # 5. CARBON-R49-1(b): 965-B CWD 10-hop `dsym/../../h01.json` chain.
    d965 = _make_dir_of_byte_len(real_root, path_max - 59, "r50_c965", pad_char="e")
    monkeypatch.chdir(d965)
    try:
        (Path(".") / "r1" / "r2").mkdir(parents=True)
        Path("target.json").write_text("{}", encoding="utf-8")
        dsym120 = "d" * 120
        Path(dsym120).symlink_to(str(d965 / "r1" / "r2"))
        for i in range(10):
            nxt_name = f"h{i + 1:02d}.json" if i < 9 else "target.json"
            Path(f"h{i:02d}.json").symlink_to(f"{dsym120}/../../{nxt_name}")
        assert os.stat("h00.json").st_size == 2
        assert io_utils.validate_output_path("h00.json", label="calibration") == Path("h00.json")
        _, dest_965 = io_utils.resolve_output_path("h00.json", label="calibration")
        assert dest_965 == Path("target.json")
        io_utils.atomic_write("h00.json", lambda fh: fh.write(b"[965]"), label="calibration")
        assert Path("h00.json").is_symlink() and Path("target.json").read_bytes() == b"[965]"
    finally:
        monkeypatch.undo()

    # 6. CARBON-R49-1(c): shallow-CWD 1013-B `sub/..` detour caller path (+ reject >= PATH_MAX raw detour).
    sdir = real_root / "r50_shallow_detour"
    (sdir / ("x" * 80)).mkdir(parents=True)
    (sdir / "a.npz").write_bytes(b"ok")
    monkeypatch.chdir(sdir)
    try:
        detour = "/".join([f"{'x' * 80}/.."] * 12) + "/a.npz"
        assert len(os.fsencode(detour)) == 1013 < path_max
        assert os.stat(detour).st_size == 2
        assert io_utils.validate_output_path(detour, label="recording", suffix=".npz") == Path(detour)
        _, dest_detour = io_utils.resolve_output_path(detour, label="recording", suffix=".npz")
        assert dest_detour == Path("a.npz")
        io_utils.atomic_write(detour, lambda fh: fh.write(b"DETOUR_OK"), suffix=".tmp.npz", label="recording")
        assert Path("a.npz").read_bytes() == b"DETOUR_OK"

        # A raw caller path >= path_max (un-stat-able by the kernel) must still be rejected pre-link.
        over_reps = (path_max // 84) + 2
        over_detour = "/".join([f"{'x' * 80}/.."] * over_reps) + "/a.npz"
        assert len(os.fsencode(over_detour)) >= path_max
        with pytest.raises(ValueError, match="path limit"):
            io_utils.validate_output_path(over_detour, label="recording", suffix=".npz")
    finally:
        monkeypatch.undo()

    # 7. OPUS-R49-1: 858-B relative dir-symlink target (`p/dsym -> A.../B.../C.../D.../real`, `real/lnk.json -> ../f.json`)
    #    for BOTH relative and absolute callers; dest must stay short `.../dsym/../f.json` and atomic_write succeeds!
    opus_root = real_root / "r50_opus"
    opus_root.mkdir()
    a_dir, b_dir, c_dir, d_dir = "A" * 250, "B" * 250, "C" * 250, "D" * 100
    rel_long_target = f"{a_dir}/{b_dir}/{c_dir}/{d_dir}/real"
    assert len(os.fsencode(rel_long_target)) == 858
    p_parts: list[str] = ["p" * 200]
    while len(os.fsencode("/".join(p_parts) + "/" + rel_long_target)) < path_max:
        p_parts.append("p" * 200)
    p_rel = Path(*p_parts)
    monkeypatch.chdir(opus_root)
    try:
        p_rel.mkdir(parents=True)
        monkeypatch.chdir(p_rel)
        (Path(a_dir) / b_dir / c_dir / d_dir / "real").mkdir(parents=True)
        (Path(a_dir) / b_dir / c_dir / d_dir / "f.json").write_text("OLD_OPUS", encoding="utf-8")
        (Path(a_dir) / b_dir / c_dir / d_dir / "real" / "lnk.json").symlink_to("../f.json")
        Path("dsym").symlink_to(rel_long_target)
        monkeypatch.chdir(opus_root)

        rel_entry = p_rel / "dsym" / "lnk.json"
        abs_entry = opus_root / rel_entry
        assert len(os.fsencode(str(p_rel / rel_long_target))) >= path_max
        assert os.stat(rel_entry).st_size == 8
        assert os.stat(abs_entry).st_size == 8

        for caller_arg, expected_dest in (
            (rel_entry, p_rel / "dsym" / ".." / "f.json"),
            (abs_entry, opus_root / p_rel / "dsym" / ".." / "f.json"),
        ):
            out_o, dest_o = io_utils.resolve_output_path(caller_arg, label="home path", temp_suffix=".tmp")
            assert out_o == caller_arg
            assert dest_o == expected_dest
            assert len(os.fsencode(str(dest_o))) < path_max
            payload = f"NEW_OPUS_{caller_arg.is_absolute()}".encode()
            io_utils.atomic_write(caller_arg, lambda fh, b=payload: fh.write(b), label="home path")
            assert os.lstat(caller_arg).st_mode & 0o170000 == 0o120000  # leaf symlink preserved
            assert (p_rel / "dsym").is_symlink()
            assert (p_rel / "dsym" / ".." / "f.json").read_bytes() == payload
    finally:
        monkeypatch.undo()

    # 8. External absolute dir-symlink target from a deep CWD (`cwd_len = path_max - 20`).
    ext_dir = real_root / "r50_ext"
    (ext_dir / "sub").mkdir(parents=True)
    (ext_dir / "f.json").write_text("EXT_OLD", encoding="utf-8")
    d_ext = _make_dir_of_byte_len(real_root, path_max - 20, "r50_dext", pad_char="x")
    monkeypatch.chdir(d_ext)
    try:
        Path("ext_dsym").symlink_to(str(ext_dir / "sub"))
        Path("via_ext.json").symlink_to("ext_dsym/../f.json")
        assert os.stat("via_ext.json").st_size == 7
        _, dest_ext = io_utils.resolve_output_path("via_ext.json", label="home path", temp_suffix=".tmp")
        assert dest_ext == ext_dir / "f.json"
        io_utils.atomic_write("via_ext.json", lambda fh: fh.write(b"EXT_NEW"), label="home path")
        assert Path("via_ext.json").is_symlink() and (ext_dir / "f.json").read_bytes() == b"EXT_NEW"
    finally:
        monkeypatch.undo()

    # 9. Kernel-guided differential fuzz in BOTH shallow AND `path_max - 20` deep CWDs (CARBON-R49-1).
    import errno as _errno

    for mode_label, fuzz_root, test_abs_caller in (
        ("shallow", real_root / "r50_fuzz_shallow", True),
        ("deep", _make_dir_of_byte_len(real_root, path_max - 20, "r50_fuzz_deep", pad_char="z"), False),
    ):
        fuzz_root.mkdir(parents=True, exist_ok=True)
        monkeypatch.chdir(fuzz_root)
        try:
            rel_real_dirs = [Path("d0"), Path("d1/sub"), Path("d2/x/y")]
            for rd in rel_real_dirs:
                rd.mkdir(parents=True)
            Path("ds_rel0").symlink_to("d0")
            Path("ds_rel1").symlink_to("d1/sub")
            Path("ds_chain").symlink_to("ds_rel1")
            Path("ds_abs2").symlink_to(str(fuzz_root / "d2/x/y"))
            Path("d1/ds_local").symlink_to("sub")
            Path("d2/x/ds_up").symlink_to("../../d1/sub")

            entry_dirs = [
                ("d0", Path("d0"), 1),
                ("d1/sub", Path("d1/sub"), 2),
                ("d2/x/y", Path("d2/x/y"), 3),
                ("ds_rel0", Path("d0"), 1),
                ("ds_rel1", Path("d1/sub"), 2),
                ("ds_chain", Path("d1/sub"), 2),
                ("ds_abs2", Path("d2/x/y"), 3),
                ("d1/ds_local", Path("d1/sub"), 2),
                ("d2/x/ds_up", Path("d1/sub"), 2),
            ]
            rng = random.Random(50 if mode_label == "deep" else 51)
            kernel_ok_count = 0
            for case_idx in range(200):
                tgt_dir = rng.choice(rel_real_dirs)
                tgt_file = tgt_dir / f"t{case_idx}"
                tgt_file.write_text("INIT", encoding="utf-8")
                n_hops = rng.randint(1, 7)
                next_real_dir = tgt_dir
                next_name = tgt_file.name
                first_link: Path | None = None
                for hop_idx in range(n_hops - 1, -1, -1):
                    host_real = rng.choice(rel_real_dirs)
                    link_path = host_real / f"c{case_idx}_{hop_idx}"
                    hop_mode = rng.randrange(4)
                    if hop_mode == 0:
                        ds_prefix, _ds_real, ds_depth = rng.choice(entry_dirs)
                        host_depth = len(host_real.parts)
                        to_root = "/".join([".."] * host_depth)
                        back_to_root = "/".join([".."] * ds_depth)
                        target_str = f"{to_root}/{ds_prefix}/{back_to_root}/{next_real_dir.as_posix()}/{next_name}"
                    elif hop_mode == 1:
                        cands = [p for p, rd, _ in entry_dirs if rd == next_real_dir]
                        host_depth = len(host_real.parts)
                        to_root = "/".join([".."] * host_depth)
                        target_str = f"{to_root}/{rng.choice(cands)}/{next_name}"
                    elif hop_mode == 2:
                        target_str = str(fuzz_root / next_real_dir / next_name)
                    else:
                        target_str = os.path.relpath(next_real_dir / next_name, host_real)
                    link_path.symlink_to(target_str)
                    next_real_dir = host_real
                    next_name = link_path.name
                    first_link = link_path

                assert first_link is not None
                rel_cands = [p for p, rd, _ in entry_dirs if rd == first_link.parent]
                rel_arg = Path(rng.choice(rel_cands)) / first_link.name
                args_to_check = (rel_arg, fuzz_root / first_link) if test_abs_caller else (rel_arg,)
                for arg in args_to_check:
                    try:
                        st_k = os.stat(arg)
                    except OSError as exc:
                        assert exc.errno == _errno.ENAMETOOLONG, (mode_label, case_idx, arg, exc)
                        with pytest.raises(ValueError, match="path limit|symlink target exceeds"):
                            io_utils.resolve_output_path(arg, label="home path", temp_suffix=".tmp")
                        continue
                    assert st_k.st_size > 0
                    kernel_ok_count += 1
                    _, dest = io_utils.resolve_output_path(arg, label="home path", temp_suffix=".tmp")
                    assert os.path.samefile(dest, tgt_file), (mode_label, case_idx, arg, dest, tgt_file)
                    payload = f"ok_{mode_label}_{case_idx}_{arg.is_absolute()}".encode()
                    io_utils.atomic_write(arg, lambda fh, b=payload: fh.write(b), label="home path")
                    assert first_link.is_symlink()
                    assert tgt_file.read_bytes() == payload
            assert kernel_ok_count >= (400 if test_abs_caller else 140), (mode_label, kernel_ok_count)
        finally:
            monkeypatch.undo()


# --- R51 (NEON-R50-1/2/3, CARBON-R50-1/2, OPUS-R50-1/2/3/5): POSIX dir_fd io_utils architectural reset ---


def test_r51_dir_fd_io_utils_closes_all_r50_reproducers_and_fd_hygiene(tmp_path, monkeypatch):
    """Pin ALL Round 50 io_utils findings under the POSIX `dir_fd` architectural reset:
    - NEON-R50-1 / CARBON-R50-2 / OPUS-R50-5: deep-CWD brand-new files, missing subdirs, `rel->abs`, `abs->rel`,
      intermediate-symlink, `..`-bearing absolute dir symlinks, and shallow 1000-B `dir/..` detour targets;
    - NEON-R50-2: outside-CWD leaf symlink bounces (`hop1 -> /outside/hop2 -> <cwd>/tgt.json`, `hop_dsym`);
    - NEON-R50-3: absolute `base5/dsym/../../../sub2/f.json` and `base5/lnk` with 602-B relative `dsym`;
    - CARBON-R50-1: nested `psym/dsym/lnk.npz` & `psym/dsym/../f.npz` + 1-symlink 41-`..` path (no false loop);
    - OPUS-R50-1: K external abs dir symlinks + L leaf hops (`(9,1),(8,5),(7,13),(5,27),(12,1)`) + `D12` detour;
    - OPUS-R50-2: 3-symlink cycle layout `s6/s4/d1/fsym`;
    - OPUS-R50-3: nested short-abs -> long-rel link `<W>/s1/l7.json` (1016 B canonical);
    - Execute-only (`0o111`) ancestor directory traversal + zero leaked file descriptors across success & errors."""
    import os
    from pathlib import Path

    from app import io_utils

    real_root = Path(os.path.realpath(tmp_path))
    path_max = io_utils._dir_path_max(real_root)
    fd_dir = Path("/dev/fd") if Path("/dev/fd").is_dir() else Path("/proc/self/fd")
    fds_before = len(list(fd_dir.iterdir())) if fd_dir.is_dir() else None

    # 1. NEON-R50-1 / CARBON-R50-2 / OPUS-R50-5: deep CWD new files, missing subdirs, rel->abs, abs->rel, dotdot, inner sym.
    d1000 = _make_dir_of_byte_len(real_root, path_max - 24, "r51_n1", pad_char="a")
    ext_o5 = real_root / "r51_o5_ext"
    ext_o5.mkdir()
    monkeypatch.chdir(d1000)
    try:
        (Path(".") / "sub").mkdir()
        (Path(".") / "real").mkdir()
        (Path(".") / "a" / "b").mkdir(parents=True)
        (Path(".") / "a" / "r").mkdir(parents=True)
        Path("real/old.json").write_text("OLD", encoding="utf-8")
        Path("a/r/f.json").write_text("OLD_DOT", encoding="utf-8")
        Path("ds_abs").symlink_to(str(d1000 / "sub"))
        Path("ds_rel").symlink_to("ds_abs")
        Path("sym_b").symlink_to("sub")
        Path("sym_a").symlink_to(str(d1000 / "sym_b"))
        Path("abs_dotdot").symlink_to(str(d1000 / "a" / "b" / ".." / "r"))
        (ext_o5 / "abs").symlink_to(str(d1000 / "real"))
        Path("rel").symlink_to(os.path.relpath(str(ext_o5 / "abs"), str(d1000)))

        for case, exp_dest in (
            ("ds_rel/f.json", Path("sub/f.json")),
            ("ds_rel/ns/f.json", Path("sub/ns/f.json")),
            ("sym_a/new2.json", Path("sub/new2.json")),
            ("abs_dotdot/f.json", Path("a/r/f.json")),
            ("rel/old.json", Path("real/old.json")),
            ("rel/new.json", Path("real/new.json")),
            ("rel/newdir/new.json", Path("real/newdir/new.json")),
        ):
            out, dest = io_utils.resolve_output_path(case, label="home path", temp_suffix=".tmp")
            assert out == Path(case) and dest == exp_dest, (case, out, dest, exp_dest)
            payload = f"R51_{case}".encode()
            io_utils.atomic_write(case, lambda fh, b=payload: fh.write(b), label="home path")
            assert exp_dest.read_bytes() == payload
            assert not any(p.name.startswith(".tmp-") for p in exp_dest.parent.iterdir())
        assert Path("ds_rel").is_symlink() and Path("sym_a").is_symlink() and Path("rel").is_symlink()
    finally:
        monkeypatch.undo()

    # Intermediate symlink in absolute target (`abs_to_sub_sym -> <cwd>/sub_sym/inner`, len == path_max - 11).
    d999 = _make_dir_of_byte_len(real_root, path_max - 25, "r51_n1b", pad_char="a")
    monkeypatch.chdir(d999)
    try:
        (Path(".") / "sub" / "inner").mkdir(parents=True)
        Path("sub/inner/f.json").write_text("OLD", encoding="utf-8")
        Path("sub_sym").symlink_to("sub")
        Path("abs_to_sub_sym").symlink_to(str(d999 / "sub_sym" / "inner"))
        assert os.stat("abs_to_sub_sym/f.json").st_size == 3
        _, dest_isym = io_utils.resolve_output_path("abs_to_sub_sym/f.json", label="home path", temp_suffix=".tmp")
        assert dest_isym == Path("sub/inner/f.json")
        io_utils.atomic_write("abs_to_sub_sym/f.json", lambda fh: fh.write(b"ISYM_OK"), label="home path")
        assert Path("sub/inner/f.json").read_bytes() == b"ISYM_OK"
    finally:
        monkeypatch.undo()

    # 2. NEON-R50-2: outside-CWD leaf symlink bounces in `path_max - 20` deep CWD.
    d1004 = _make_dir_of_byte_len(real_root, path_max - 20, "r51_n2", pad_char="a")
    ext_n2 = real_root / "r51_outside_n2"
    ext_n2.mkdir()
    monkeypatch.chdir(d1004)
    try:
        Path("tgt.json").write_text("OLD_T", encoding="utf-8")
        (ext_n2 / "hop2").symlink_to(str(d1004 / "tgt.json"))
        Path("hop1").symlink_to(str(ext_n2 / "hop2"))
        (ext_n2 / "dsym").symlink_to(str(d1004))
        Path("hop_dsym").symlink_to(str(ext_n2 / "dsym" / "tgt.json"))
        for case in ("hop1", "hop_dsym"):
            _, dest = io_utils.resolve_output_path(case, label="home path", temp_suffix=".tmp")
            assert dest == Path("tgt.json") and os.path.samefile(dest, "tgt.json")
            payload = f"BOUNCE_{case}".encode()
            io_utils.atomic_write(case, lambda fh, b=payload: fh.write(b), label="home path")
            assert Path(case).is_symlink() and Path("tgt.json").read_bytes() == payload
    finally:
        monkeypatch.undo()

    # 3. NEON-R50-3: absolute `base5` (>= 745 B, adapting smoothly to deep --basetemp up to 700 B)
    #    + 602-B relative `dsym` (> PATH_MAX expanded) + `../../../sub2/f.json` (< PATH_MAX final target).
    n3_min_len = len(os.fsencode(str(real_root / "r51_n3"))) + 2
    base5_len = max(min(745, path_max - 279), n3_min_len)
    sub2_len = min(240, path_max - base5_len - 30)
    assert sub2_len >= 16, (path_max, base5_len, sub2_len)
    base5 = _make_dir_of_byte_len(real_root, base5_len, "r51_n3", pad_char="b")
    monkeypatch.chdir(base5)
    try:
        p200 = Path("p" * 200) / ("q" * 200) / ("r" * 200)
        p200.mkdir(parents=True)
        sub2 = Path("s" * sub2_len)
        sub2.mkdir()
        (sub2 / "f.json").write_text("OLD_N3", encoding="utf-8")
        Path("dsym").symlink_to(str(p200))
        Path("lnk").symlink_to(f"dsym/../../../{sub2}/f.json")
    finally:
        monkeypatch.undo()
    for case in (base5 / "lnk", base5 / "dsym" / ".." / ".." / ".." / sub2 / "f.json"):
        assert os.stat(case).st_size > 0
        _, dest = io_utils.resolve_output_path(case, label="home path", temp_suffix=".tmp")
        assert os.path.samefile(dest, base5 / sub2 / "f.json")
        payload = f"N3_{case.name}".encode()
        io_utils.atomic_write(case, lambda fh, b=payload: fh.write(b), label="home path")
        assert (base5 / sub2 / "f.json").read_bytes() == payload
    assert (base5 / "lnk").is_symlink() and (base5 / "dsym").is_symlink()

    # 4. CARBON-R50-1 Case A (`psym/dsym/lnk.npz` & `psym/dsym/../f.npz`) and Case B (1 symlink + 41 `..`).
    #    Use relative `chdir(p620)` so `--basetemp >= 355 B` never overflows PATH_MAX on `c1 / p620` (NEON-R53-4).
    c1 = real_root / "r51_c1"
    c1.mkdir()
    monkeypatch.chdir(c1)
    try:
        p620 = Path("a" * 200) / ("b" * 200) / ("c" * 218)
        p620.mkdir(parents=True)
        monkeypatch.chdir(p620)
        d386 = Path("x" * 190) / ("y" * 195)
        (d386 / "real").mkdir(parents=True)
        (d386 / "f.npz").write_bytes(b"OLD")
        (d386 / "real" / "lnk.npz").symlink_to("../f.npz")
        Path("dsym").symlink_to(str(d386 / "real"))
        monkeypatch.chdir(c1)
        Path("psym").symlink_to(str(p620))
        for case in ("psym/dsym/lnk.npz", "psym/dsym/../f.npz"):
            _, dest = io_utils.resolve_output_path(case, label="episode output path", suffix=".npz", temp_suffix=".tmp.npz")
            assert os.path.samefile(dest, case)
            payload = f"C1A_{case}".encode()
            io_utils.atomic_write(case, lambda fh, b=payload: fh.write(b), suffix=".tmp.npz", label="episode output path")
            assert Path("psym/dsym/../f.npz").read_bytes() == payload
    finally:
        monkeypatch.undo()

    c1b = real_root / "r51_c1b"
    c1b.mkdir()
    monkeypatch.chdir(c1b)
    try:
        pfx = Path(*(["p" * 150] * 3))
        deep41 = pfx / Path(*(["a"] * 41))
        deep41.mkdir(parents=True)
        (pfx / "f.json").write_text("OLD_C1B_12345678", encoding="utf-8")
        Path("ds").symlink_to(str(deep41))
        caller_41 = "ds/" + "../" * 41 + "f.json"
        assert os.stat(caller_41).st_size == 16
        _, dest_41 = io_utils.resolve_output_path(caller_41, label="home path", temp_suffix=".tmp")
        assert os.path.samefile(dest_41, pfx / "f.json")
        io_utils.atomic_write(caller_41, lambda fh: fh.write(b"NEW_C1B"), label="home path")
        assert (pfx / "f.json").read_bytes() == b"NEW_C1B" and Path("ds").is_symlink()
    finally:
        monkeypatch.undo()

    # 5. CARBON-R50-2: shallow CWD ~1000-B `dir/..` detour dir symlink target.
    c2 = real_root / "r51_c2"
    (c2 / "real").mkdir(parents=True)
    (c2 / ("z" * 40)).mkdir()
    (c2 / "real" / "f.json").write_text("OLD", encoding="utf-8")
    monkeypatch.chdir(c2)
    try:
        det_t = "/".join([f"{'z' * 40}/.."] * 23) + "/real"
        Path("dsym_detour").symlink_to(det_t)
        assert os.stat("dsym_detour/f.json").st_size == 3
        _, dest_c2 = io_utils.resolve_output_path("dsym_detour/f.json", label="home path", temp_suffix=".tmp")
        assert dest_c2 == Path("real/f.json")
        io_utils.atomic_write("dsym_detour/f.json", lambda fh: fh.write(b"NEW_C2"), label="home path")
        assert Path("real/f.json").read_bytes() == b"NEW_C2" and Path("dsym_detour").is_symlink()
    finally:
        monkeypatch.undo()

    # 6. OPUS-R50-1: K external abs dir symlinks + L relative leaf hops AND `s1/.../s9/../x.json` detour.
    o1 = real_root / "r51_o1"
    w1, e1 = o1 / "W", o1 / "E"
    w1.mkdir(parents=True)
    e1.mkdir(parents=True)
    for k_cnt, l_cnt in ((9, 1), (8, 5), (7, 13), (5, 27), (12, 1)):
        sub = e1 / f"k{k_cnt}_l{l_cnt}"
        for i in range(1, k_cnt + 1):
            (sub / f"a{i}").mkdir(parents=True)
        wk = w1 / f"k{k_cnt}_l{l_cnt}"
        wk.mkdir()
        (wk / "s1").symlink_to(str(sub / "a1"))
        for i in range(2, k_cnt + 1):
            (sub / f"a{i - 1}" / f"s{i}").symlink_to(str(sub / f"a{i}"))
        tgt = sub / f"a{k_cnt}" / "target.json"
        tgt.write_text("OLD", encoding="utf-8")
        nxt = "target.json"
        for i in range(l_cnt - 1, -1, -1):
            (sub / f"a{k_cnt}" / f"l{i}").symlink_to(nxt)
            nxt = f"l{i}"
        monkeypatch.chdir(wk)
        try:
            caller = "/".join(f"s{i}" for i in range(1, k_cnt + 1)) + "/l0"
            assert os.stat(caller).st_size == 3
            _, dest = io_utils.resolve_output_path(caller, label="home path", temp_suffix=".tmp")
            assert os.path.samefile(dest, tgt)
            payload = f"O1_{k_cnt}_{l_cnt}".encode()
            io_utils.atomic_write(caller, lambda fh, b=payload: fh.write(b), label="home path")
            assert tgt.read_bytes() == payload and (sub / f"a{k_cnt}" / "l0").is_symlink()
            assert not any(p.name.startswith(".tmp-") for p in tgt.parent.iterdir())
        finally:
            monkeypatch.undo()
    # D9 detour (`s1/../s9/../x.json`):
    d9_sub = e1 / "d9_detour"
    d9_sub.mkdir()
    d9_w = w1 / "d9_detour"
    d9_w.mkdir()
    (d9_sub / "x.json").write_text("OLD_D9", encoding="utf-8")
    for i in range(1, 10):
        (d9_sub / f"a{i}").mkdir(parents=True)
        if i == 1:
            (d9_w / "s1").symlink_to(str(d9_sub / "a1"))
        else:
            (d9_sub / f"s{i}").symlink_to(str(d9_sub / f"a{i}"))
    monkeypatch.chdir(d9_w)
    try:
        d9_caller = "/".join(f"s{i}/.." for i in range(1, 10)) + "/x.json"
        assert os.stat(d9_caller).st_size == 6
        _, dest_d9 = io_utils.resolve_output_path(d9_caller, label="home path", temp_suffix=".tmp")
        assert os.path.samefile(dest_d9, d9_sub / "x.json")
        io_utils.atomic_write(d9_caller, lambda fh: fh.write(b"NEW_D9"), label="home path")
        assert (d9_sub / "x.json").read_bytes() == b"NEW_D9"
    finally:
        monkeypatch.undo()

    # 7. OPUS-R50-2: 3-symlink cycle layout `s6/s4/d1/fsym`.
    o2 = real_root / "r51_o2"
    w2, x2 = o2 / "W", o2 / "X"
    w2.mkdir(parents=True)
    (x2 / "d0" / "d1" / "d2").mkdir(parents=True)
    (x2 / "f1.json").write_text("OLD", encoding="utf-8")
    (w2 / "s6").symlink_to(str(x2 / "d0" / "d1" / "d2"))
    (x2 / "d0" / "d1" / "d2" / "s4").symlink_to("../..")
    (x2 / "d0" / "d1" / "fsym").symlink_to("../../f1.json")
    monkeypatch.chdir(w2)
    try:
        _, dest_o2 = io_utils.resolve_output_path("s6/s4/d1/fsym", label="home path", temp_suffix=".tmp")
        assert os.path.samefile(dest_o2, x2 / "f1.json")
        io_utils.atomic_write("s6/s4/d1/fsym", lambda fh: fh.write(b"NEW_O2"), label="home path")
        assert (x2 / "f1.json").read_bytes() == b"NEW_O2"
        assert os.readlink(w2 / "s6") == str(x2 / "d0" / "d1" / "d2")
        assert os.readlink(x2 / "d0" / "d1" / "d2" / "s4") == "../.."
        assert os.readlink(x2 / "d0" / "d1" / "fsym") == "../../f1.json"
        assert not any(p.name.startswith(".tmp-") for p in x2.iterdir())
    finally:
        monkeypatch.undo()

    # 8. OPUS-R50-3: nested short-abs -> long-rel symlink `<W>/s1/l7.json` (1016 B canonical).
    w3 = _make_dir_of_byte_len(real_root, path_max - 82, "r51_o3w", pad_char="w")
    x3 = real_root / "r51_o3x"
    (x3 / "d2").mkdir(parents=True)
    f5_name = "f5_" + "z" * 55 + ".json"
    monkeypatch.chdir(w3)
    try:
        (Path("d0_yyyyyy") / ("d9_" + "y" * 60)).mkdir(parents=True)
        (Path("d0_yyyyyy") / f5_name).write_text("OLD_O3", encoding="utf-8")
        (Path("d0_yyyyyy") / ("d9_" + "y" * 60) / "l7.json").symlink_to(f"./../{f5_name}")
        rel_s0 = os.path.relpath(str(w3 / "d0_yyyyyy" / ("d9_" + "y" * 60)), str(x3 / "d2"))
        (x3 / "d2" / "s0").symlink_to(rel_s0)
        Path("s1").symlink_to(str(x3 / "d2" / "s0"))
    finally:
        monkeypatch.undo()
    caller_o3 = w3 / "s1" / "l7.json"
    f5_abs = w3 / "d0_yyyyyy" / f5_name
    assert os.stat(caller_o3).st_size == 6
    _, dest_o3 = io_utils.resolve_output_path(caller_o3, label="home path", temp_suffix=".tmp")
    assert dest_o3 == f5_abs and os.path.samefile(dest_o3, f5_abs)
    io_utils.atomic_write(caller_o3, lambda fh: fh.write(b"NEW_O3"), label="home path")
    assert f5_abs.read_bytes() == b"NEW_O3"

    # 9. Execute-only (`0o111`) ancestor directory traversal + write-only-searchable (`0o311`) leaf dir via O_SEARCH.
    if os.geteuid() != 0 and hasattr(os, "O_SEARCH"):
        x_anc = real_root / "r51_exec_only"
        x_leaf_dir = x_anc / "leaf_wx"
        x_leaf_dir.mkdir(parents=True)
        x_anc.chmod(0o111)
        x_leaf_dir.chmod(0o311)
        try:
            target_x = x_leaf_dir / "ok.json"
            io_utils.atomic_write(target_x, lambda fh: fh.write(b"EXEC_ONLY_OK"), label="home path")
            assert target_x.read_bytes() == b"EXEC_ONLY_OK"
        finally:
            x_anc.chmod(0o755)
            x_leaf_dir.chmod(0o755)

    # 10. File-descriptor hygiene: zero leaked open FDs across both successful and failing paths.
    with pytest.raises(ValueError, match="embedded NUL"):
        io_utils.resolve_output_path("bad\x00.json", label="home path")
    with pytest.raises(ValueError, match="directory"):
        io_utils.resolve_output_path("dir/", label="home path")
    if fds_before is not None:
        fds_after = len(list(fd_dir.iterdir()))
        assert fds_after == fds_before, f"leaked file descriptors: before={fds_before}, after={fds_after}"


# --- R52 (CARBON-R51-1/3, NEON-R51-3/4, OPUS-R51-2/3): kernel MAXSYMLINKS/ELOOP parity, 0o000 CWD, suffix lstat ---


def test_r52_io_utils_eloop_parity_unsearchable_cwd_and_suffix_symlink(tmp_path, monkeypatch, capsys):
    """Pin ALL Round 51 io_utils & main.py findings:
    - CARBON-R51-1 / NEON-R51-3 / OPUS-R51-2: match host kernel MAXSYMLINKS (32 on Darwin, 40 on Linux),
      never swallow errno.ELOOP in os.lstat/os.stat preflight, and fail closed in `home --arm` instead of
      wiping other arms' calibration counts;
    - NEON-R51-4 / OPUS-R51-3: never call os.stat('.') for absolute output paths, succeed cleanly under
      0o000/0o600 CWD, and query os.fpathconf(cur_fd) before any '.' fallback;
    - CARBON-R51-3: suffix normalization uses lstat so an unrelated symlink at `sub/foo -> ../locked/bar`
      does not falsely report accessible `sub/` as inaccessible, while still rejecting dir/sym-to-dir."""
    import errno
    import json
    import os
    import sys
    from pathlib import Path

    import app.main as cli
    from app import io_utils
    from app.recorder import validate_episode_output_path

    real_root = Path(os.path.realpath(tmp_path))
    max_hops = io_utils._MAX_SYMLINK_HOPS
    if sys.platform == "darwin":
        assert max_hops == 32
    fd_dir = Path("/dev/fd") if Path("/dev/fd").is_dir() else Path("/proc/self/fd")
    fds_before = len(list(fd_dir.iterdir())) if fd_dir.is_dir() else None

    # 1. Exact kernel MAXSYMLINKS boundary: `max_hops` succeeds, `max_hops + 1` fails with ValueError for
    #    leaf chains, ancestor chains, combined chains, AND when preflight os.lstat/os.stat sees ELOOP directly.
    leaf_dir = real_root / "r52_leaf"
    leaf_dir.mkdir()
    leaf_tgt = leaf_dir / "target.json"
    leaf_tgt.write_text(json.dumps([2048] * 13), encoding="utf-8")
    prev = leaf_tgt.name
    for i in range(max_hops + 1):
        name = f"l{i:02d}.json"
        (leaf_dir / name).symlink_to(prev)
        prev = name
    ok_leaf = leaf_dir / f"l{max_hops - 1:02d}.json"
    over_leaf = leaf_dir / f"l{max_hops:02d}.json"

    assert os.stat(ok_leaf).st_size > 0
    _, dest_ok = io_utils.resolve_output_path(ok_leaf, label="home path", temp_suffix=".tmp")
    assert os.path.samefile(dest_ok, leaf_tgt)
    io_utils.atomic_write(ok_leaf, lambda fh: fh.write(b"[2048]"), label="home path")
    assert leaf_tgt.read_bytes() == b"[2048]"

    with pytest.raises(OSError) as kernel_exc:
        os.stat(over_leaf)
    assert kernel_exc.value.errno == errno.ELOOP
    with pytest.raises(ValueError, match="symlink loop|too many levels of symbolic links"):
        io_utils.resolve_output_path(over_leaf, label="home path", temp_suffix=".tmp")
    with pytest.raises(ValueError, match="symlink loop|too many levels of symbolic links"):
        io_utils.atomic_write(over_leaf, lambda fh: fh.write(b"[9999]"), label="home path")
    assert leaf_tgt.read_bytes() == b"[2048]"  # untouched
    # Even with artificially raised max_hops, kernel-parity os.stat(out) ELOOP preflight must NOT swallow ELOOP.
    with pytest.raises(ValueError, match="symlink loop|too many levels of symbolic links"):
        io_utils._walk_path_fd(over_leaf, label="home path", max_hops=max_hops + 10)

    # Ancestor chain of length max_hops vs max_hops + 1:
    anc_dir = real_root / "r52_anc"
    (anc_dir / "real").mkdir(parents=True)
    prev_d = "real"
    for i in range(max_hops + 1):
        name = f"d{i:02d}"
        (anc_dir / name).symlink_to(prev_d)
        prev_d = name
    anc_ok = anc_dir / f"d{max_hops - 1:02d}" / "demo.npz"
    anc_over = anc_dir / f"d{max_hops:02d}" / "demo.npz"
    assert validate_episode_output_path(anc_ok) == anc_ok
    with pytest.raises(ValueError, match="symlink loop|too many levels of symbolic links"):
        validate_episode_output_path(anc_over)
    # Even with raised max_hops, os.lstat(out) ELOOP preflight must reject ancestor ELOOP.
    with pytest.raises(ValueError, match="symlink loop|too many levels of symbolic links"):
        io_utils._walk_path_fd(anc_over, label="episode output path", suffix=".npz", max_hops=max_hops + 10)
    with pytest.raises(SystemExit) as rc_rec:
        cli.main(["record", str(anc_over), "--sim", "--seconds", "0.05"])
    assert rc_rec.value.code == 2
    assert "symlink" in capsys.readouterr().err.lower()

    # Combined ancestor + leaf = max_hops + 1:
    half = max_hops // 2
    comb_dir = real_root / "r52_comb"
    (comb_dir / "real").mkdir(parents=True)
    prev_c = "real"
    for i in range(half):
        (comb_dir / f"a{i:02d}").symlink_to(prev_c)
        prev_c = f"a{i:02d}"
    (comb_dir / "real" / "tgt.json").write_text("[]", encoding="utf-8")
    prev_l = "tgt.json"
    for i in range(max_hops - half + 1):
        (comb_dir / "real" / f"f{i:02d}.json").symlink_to(prev_l)
        prev_l = f"f{i:02d}.json"
    with pytest.raises(ValueError, match="symlink loop|too many levels of symbolic links"):
        io_utils.resolve_output_path(comb_dir / prev_c / prev_l, label="home path", temp_suffix=".tmp")

    # Carbon R51-1 scenario #2: (max_hops + 1)-hop chain with outside-CWD >PATH_MAX canonical path must fail closed
    # in `home --arm thumb` and NEVER wipe existing calibrated counts on other arms!
    path_max = io_utils._dir_path_max(real_root)
    ext1 = real_root / "x1"
    while len(str(ext1)) + 55 < path_max // 2:
        ext1 /= "a" * 50
    ext1.mkdir(parents=True)
    ext2 = ext1
    target_ext2_len = path_max - 10
    while len(str(ext2)) + 51 < target_ext2_len:
        ext2 /= "b" * 50
    rem = target_ext2_len - len(str(ext2)) - 1
    if rem > 0:
        ext2 /= "b" * rem
    ext2.mkdir(parents=True)
    os.symlink(os.path.relpath(ext2, ext1), ext1 / "s2")
    short_ext2 = ext1 / "s2"
    real_home_name = "real_home_file_25chr.json"
    assert len(str(ext2 / real_home_name)) > path_max
    real_home_short = short_ext2 / real_home_name
    orig_counts = [2123] * 13
    real_home_short.write_text(json.dumps(orig_counts), encoding="utf-8")
    prev_m = real_home_name
    for i in range(max_hops - 1):  # s1 (1) + s2 (1) + (max_hops - 1) = max_hops + 1 hops
        (short_ext2 / f"m{i:02d}.json").symlink_to(prev_m)
        prev_m = f"m{i:02d}.json"
    work_arm = real_root / "work_arm"
    work_arm.mkdir()
    (work_arm / "s1").symlink_to(str(ext1))
    monkeypatch.chdir(work_arm)
    try:
        caller_over = Path(f"s1/s2/{prev_m}")
        with pytest.raises(SystemExit) as rc_arm:
            cli.main(["home", "--sim", "--arm", "thumb", "--home", str(caller_over)])
        assert rc_arm.value.code == 2
        capsys.readouterr()
        assert json.loads(real_home_short.read_text(encoding="utf-8")) == orig_counts
    finally:
        monkeypatch.undo()

    # Defense-in-depth in app/main.py: if os.stat(home_dest) raises non-ENOENT OSError, `home --arm` fails closed.
    arm_guard_file = real_root / "arm_guard.json"
    arm_guard_file.write_text(json.dumps(orig_counts), encoding="utf-8")
    real_stat = os.stat
    monkeypatch.setattr(
        cli.os,
        "stat",
        lambda p, *a, **kw: (_ for _ in ()).throw(OSError(errno.ELOOP, "Too many levels of symbolic links"))
        if Path(p) == arm_guard_file
        else real_stat(p, *a, **kw),
    )
    try:
        with pytest.raises(SystemExit) as rc_stat:
            cli.main(["home", "--sim", "--arm", "thumb", "--home", str(arm_guard_file)])
        assert rc_stat.value.code == 2
        capsys.readouterr()
        assert json.loads(arm_guard_file.read_text(encoding="utf-8")) == orig_counts
    finally:
        monkeypatch.undo()

    # 2. NEON-R51-4 / OPUS-R51-3: absolute paths must NOT call os.stat('.') and must succeed under 0o000/0o600 CWD.
    stat_calls: list[object] = []

    def _spy_stat(path_arg, *a, **kw):
        stat_calls.append(path_arg)
        return real_stat(path_arg, *a, **kw)

    monkeypatch.setattr(io_utils.os, "stat", _spy_stat)
    try:
        abs_spy = real_root / "abs_spy.json"
        out_s, dest_s = io_utils.resolve_output_path(abs_spy, label="home path", temp_suffix=".tmp")
        assert out_s == abs_spy and dest_s == abs_spy
        assert "." not in [str(c) for c in stat_calls], f"unexpected os.stat('.') on absolute path: {stat_calls}"
    finally:
        monkeypatch.undo()

    # _dir_pathconf must prefer os.fpathconf(fd) over fallback Path('.') when os.pathconf(directory) fails.
    fd_pc = io_utils._open_dir_fd(str(real_root))
    try:
        real_pathconf = os.pathconf
        pc_probes: list[str] = []

        def _fail_dir_and_dot_pathconf(probe, name):
            pc_probes.append(str(probe))
            raise OSError(errno.ENAMETOOLONG, "too long")

        monkeypatch.setattr(io_utils.os, "pathconf", _fail_dir_and_dot_pathconf)
        try:
            got_nm = io_utils._dir_pathconf(real_root / ("x" * 2000), "PC_NAME_MAX", 99, fallback=Path("."), fd=fd_pc)
            assert got_nm == real_pathconf(real_root, "PC_NAME_MAX")
            assert "." not in pc_probes, f"_dir_pathconf probed fallback '.' before fpathconf(fd): {pc_probes}"
        finally:
            monkeypatch.undo()
    finally:
        os.close(fd_pc)

    if os.geteuid() != 0:
        for cwd_mode in (0o000, 0o600):
            locked_cwd = real_root / f"cwd_{cwd_mode:o}"
            locked_cwd.mkdir()
            abs_out = real_root / f"ok_from_{cwd_mode:o}.json"
            monkeypatch.chdir(locked_cwd)
            locked_cwd.chmod(cwd_mode)
            try:
                out_a, dest_a = io_utils.resolve_output_path(abs_out, label="home path", temp_suffix=".tmp")
                assert out_a == abs_out and dest_a == abs_out
                io_utils.atomic_write(abs_out, lambda fh: fh.write(b"ABS_OK"), label="home path")
                assert abs_out.read_bytes() == b"ABS_OK"
            finally:
                locked_cwd.chmod(0o755)
                monkeypatch.undo()

    # 3. CARBON-R51-3: suffix normalization must not follow unrelated non-suffixed symlinks into inaccessible dirs.
    sfx_sub = real_root / "sfx_sub"
    sfx_locked = real_root / "sfx_locked"
    sfx_realdir = real_root / "sfx_realdir"
    sfx_sub.mkdir()
    (sfx_locked / "bar").mkdir(parents=True)
    sfx_realdir.mkdir()
    (sfx_sub / "foo").symlink_to(sfx_locked / "bar")
    (sfx_sub / "dangling").symlink_to(real_root / "does_not_exist")
    (sfx_sub / "dir_lnk").symlink_to(sfx_realdir)
    (sfx_sub / "real_dir").mkdir()
    if os.geteuid() != 0:
        sfx_locked.chmod(0o000)
    try:
        assert validate_episode_output_path(sfx_sub / "foo") == sfx_sub / "foo.npz"
        io_utils.atomic_write(sfx_sub / "foo.npz", lambda fh: fh.write(b"NPZ_OK"), suffix=".tmp.npz", label="episode output path")
        assert (sfx_sub / "foo.npz").read_bytes() == b"NPZ_OK"
        assert validate_episode_output_path(sfx_sub / "dangling") == sfx_sub / "dangling.npz"
        with pytest.raises(ValueError, match="is a directory"):
            validate_episode_output_path(sfx_sub / "dir_lnk")
        with pytest.raises(ValueError, match="is a directory"):
            validate_episode_output_path(sfx_sub / "real_dir")
    finally:
        if os.geteuid() != 0:
            sfx_locked.chmod(0o755)

    if fds_before is not None:
        fds_after = len(list(fd_dir.iterdir()))
        assert fds_after == fds_before, f"leaked file descriptors: before={fds_before}, after={fds_after}"


# --- R53 (CARBON-R52-2): unlinked-CWD preflight fail-closed before touching hardware ---


def test_r53_io_utils_unlinked_cwd_fails_closed_before_hardware(tmp_path, monkeypatch, capsys):
    """CARBON-R52-2: An unlinked (rmdir'ed) CWD must fail closed during output-path preflight on relative
    paths (both direct and missing-tail) BEFORE opening SerialLink/SimLink or touching hardware, while
    absolute output paths continue to succeed from an unlinked CWD and zero FDs leak."""
    import os
    from pathlib import Path
    from types import SimpleNamespace

    import app.main as cli
    from app import io_utils
    from app.recorder import validate_episode_output_path

    real_root = Path(os.path.realpath(tmp_path))
    fd_dir = Path("/dev/fd") if Path("/dev/fd").is_dir() else Path("/proc/self/fd")
    fds_before = len(list(fd_dir.iterdir())) if fd_dir.is_dir() else None

    gone = real_root / "gone_cwd"
    gone.mkdir()
    abs_home = real_root / "abs_home.json"
    abs_ep = real_root / "abs_ep"

    link_opens: list[object] = []

    def _forbid_serial_link(*args, **kwargs):
        link_opens.append((args, kwargs))
        raise AssertionError("SerialLink must not be opened when output-path preflight fails")

    def _forbid_sim_link(*args, **kwargs):
        link_opens.append(("sim", args, kwargs))
        raise AssertionError("SimLink must not be opened when output-path preflight fails")

    orig_cwd = os.getcwd()
    try:
        os.chdir(gone)
        os.rmdir(gone)

        # 1. Relative paths fail closed in preflight (both leaf and missing-tail).
        for rel in ("home.json", "sub/home.json"):
            with pytest.raises(ValueError, match="current working directory does not exist"):
                io_utils.resolve_output_path(rel, label="home path", temp_suffix=".tmp")
            with pytest.raises(ValueError, match="current working directory does not exist"):
                io_utils.atomic_write(rel, lambda fh: fh.write(b"[]"), label="home path")
        with pytest.raises(ValueError, match="current working directory does not exist"):
            validate_episode_output_path("ep")
        with pytest.raises(ValueError, match="current working directory does not exist"):
            validate_episode_output_path("sub/ep")

        # 2. CLI `home` and `record` exit with code 2 BEFORE opening SerialLink or SimLink.
        monkeypatch.setattr(cli, "SerialLink", _forbid_serial_link)
        monkeypatch.setattr(cli, "SimLink", _forbid_sim_link)
        monkeypatch.setattr(cli, "_validate_port", lambda _p: None)
        for argv in (
            ["home", "--sim", "--home", "home.json"],
            ["home", "--port", "/dev/fake", "--home", "home.json"],
            ["record", "ep", "--sim", "--seconds", "0.05"],
            ["record", "sub/ep", "--sim", "--seconds", "0.05"],
        ):
            with pytest.raises(SystemExit) as exc_info:
                cli.main(argv)
            assert exc_info.value.code == 2
            assert "current working directory does not exist" in capsys.readouterr().err.lower()
        assert not link_opens, f"link opened despite unlinked CWD: {link_opens}"
        monkeypatch.undo()

        # 3. Absolute paths continue to succeed cleanly from an unlinked CWD.
        out_h, dest_h = io_utils.resolve_output_path(abs_home, label="home path", temp_suffix=".tmp")
        assert out_h == abs_home and dest_h == abs_home
        assert validate_episode_output_path(abs_ep) == abs_ep.with_name(abs_ep.name + ".npz")
        io_utils.atomic_write(abs_home, lambda fh: fh.write(b"[2048]"), label="home path")
        assert abs_home.read_bytes() == b"[2048]"
        cli.main(["home", "--sim", "--home", str(abs_home)])
        capsys.readouterr()
        assert abs_home.is_file()
    finally:
        os.chdir(orig_cwd)

    # 4. Linux/POSIX st_nlink == 0 guard (both start dir and target dir with missing_tail / leaf).
    real_fstat = os.fstat
    live_dir = real_root / "nlink_zero_test"
    live_dir.mkdir()
    monkeypatch.chdir(live_dir)
    call_n = 0

    def _fstat_zero_first(fd):
        nonlocal call_n
        st = real_fstat(fd)
        call_n += 1
        if call_n == 1:
            return SimpleNamespace(st_dev=st.st_dev, st_ino=st.st_ino, st_nlink=0)
        return st

    monkeypatch.setattr(io_utils.os, "fstat", _fstat_zero_first)
    with pytest.raises(ValueError, match="current working directory does not exist"):
        io_utils.resolve_output_path("rel.json", label="home path", temp_suffix=".tmp")
    monkeypatch.undo()

    # Target cur_fd unlinked before final access check (both missing_tail and leaf).
    monkeypatch.chdir(live_dir)
    for probe_path in ("missing_sub/leaf.json", "leaf.json"):
        fstat_calls = 0

        def _fstat_zero_target(fd):
            nonlocal fstat_calls
            st = real_fstat(fd)
            fstat_calls += 1
            if fstat_calls >= 2:
                return SimpleNamespace(st_dev=st.st_dev, st_ino=st.st_ino, st_nlink=0)
            return st

        monkeypatch.setattr(io_utils.os, "fstat", _fstat_zero_target)
        with pytest.raises(ValueError, match="does not exist"):
            io_utils.resolve_output_path(probe_path, label="home path", temp_suffix=".tmp")
        monkeypatch.setattr(io_utils.os, "fstat", real_fstat)
    monkeypatch.undo()

    # 5. Execute/write-only CWD (0o300) and >PATH_MAX deep CWD still work on relative paths.
    if os.geteuid() != 0:
        wx_cwd = real_root / "wx_cwd"
        wx_cwd.mkdir()
        monkeypatch.chdir(wx_cwd)
        wx_cwd.chmod(0o300)
        try:
            io_utils.atomic_write("ok.json", lambda fh: fh.write(b"WX_OK"), label="home path")
            assert (wx_cwd / "ok.json").read_bytes() == b"WX_OK"
        finally:
            wx_cwd.chmod(0o755)
            monkeypatch.undo()

    if fds_before is not None:
        fds_after = len(list(fd_dir.iterdir()))
        assert fds_after == fds_before, f"leaked file descriptors: before={fds_before}, after={fds_after}"


# --- R54 (NEON-R53-3, CARBON-R53-2, CARBON-R53-4, NEON-R53-IMP-2): APFS 0o111/0o000 unlinked CWD,
#     O_EXCL temp collision, O_NOFOLLOW missing_tail TOCTOU, and early execution-mode record rejection ---


def test_r54_apfs_unlinked_cwd_under_restricted_ancestors_fails_closed(tmp_path, monkeypatch, capsys):
    """NEON-R53-3 / CARBON-R53-2: Unlinked CWD under 0o755, 0o111, and 0o000 ancestors (as well as
    unlinked-then-recreated CWD at the same path under 0o111) must fail closed in output-path preflight
    BEFORE opening SerialLink/SimLink or touching hardware, while live CWD under 0o111 (including 0o300
    unreadable CWD) and live readable CWD under 0o000 continue to succeed cleanly with zero FD leaks."""
    import os
    from pathlib import Path

    import app.main as cli
    from app import io_utils
    from app.recorder import validate_episode_output_path

    real_root = Path(os.path.realpath(tmp_path))
    fd_dir = Path("/dev/fd") if Path("/dev/fd").is_dir() else Path("/proc/self/fd")
    fds_before = len(list(fd_dir.iterdir())) if fd_dir.is_dir() else None
    orig_cwd = os.getcwd()

    link_opens: list[object] = []

    def _forbid_serial_link(*args, **kwargs):
        link_opens.append(("serial", args, kwargs))
        raise AssertionError("SerialLink must not be opened when output-path preflight fails")

    def _forbid_sim_link(*args, **kwargs):
        link_opens.append(("sim", args, kwargs))
        raise AssertionError("SimLink must not be opened when output-path preflight fails")

    # 1. Unlinked CWD under 0o755, 0o111, and 0o000 parent ancestors: must fail closed pre-link.
    ancestor_modes = (0o755,) if os.geteuid() == 0 else (0o755, 0o111, 0o000)
    for anc_mode in ancestor_modes:
        anc = real_root / f"r54_unlinked_anc_{anc_mode:o}"
        gone = anc / "work"
        gone.mkdir(parents=True)
        abs_out = real_root / f"r54_abs_from_unlinked_{anc_mode:o}.json"
        try:
            os.chdir(gone)
            os.rmdir(gone)
            if anc_mode != 0o755:
                anc.chmod(anc_mode)

            for rel in ("home.json", "sub/home.json"):
                with pytest.raises(ValueError, match="current working directory does not exist"):
                    io_utils.resolve_output_path(rel, label="home path", temp_suffix=".tmp")
                with pytest.raises(ValueError, match="current working directory does not exist"):
                    io_utils.atomic_write(rel, lambda fh: fh.write(b"[]"), label="home path")
            with pytest.raises(ValueError, match="current working directory does not exist"):
                validate_episode_output_path("ep")
            with pytest.raises(ValueError, match="current working directory does not exist"):
                validate_episode_output_path("sub/ep")

            monkeypatch.setattr(cli, "SerialLink", _forbid_serial_link)
            monkeypatch.setattr(cli, "SimLink", _forbid_sim_link)
            monkeypatch.setattr(cli, "_validate_port", lambda _p: None)
            for argv in (
                ["home", "--sim", "--home", "home.json"],
                ["home", "--port", "/dev/fake", "--home", "home.json"],
                ["record", "ep", "--sim", "--seconds", "0.05"],
                ["record", "sub/ep", "--sim", "--seconds", "0.05"],
            ):
                with pytest.raises(SystemExit) as rc:
                    cli.main(argv)
                assert rc.value.code == 2
                assert "current working directory does not exist" in capsys.readouterr().err.lower()
            assert not link_opens, f"link opened under anc_mode={anc_mode:o}: {link_opens}"
            monkeypatch.undo()

            # Absolute output paths outside the unlinked tree still succeed.
            io_utils.atomic_write(abs_out, lambda fh: fh.write(b"[2048]"), label="home path")
            assert abs_out.read_bytes() == b"[2048]"
        finally:
            if anc_mode != 0o755:
                anc.chmod(0o755)
            os.chdir(orig_cwd)

    if os.geteuid() != 0:
        # 2. Unlinked-then-recreated directory at the same path under 0o111 ancestor: (st_dev, st_ino) mismatch
        #    must STILL fail closed before touching hardware.
        anc_rec = real_root / "r54_recreated_111"
        gone_rec = anc_rec / "work"
        gone_rec.mkdir(parents=True)
        try:
            os.chdir(gone_rec)
            os.rmdir(gone_rec)
            gone_rec.mkdir()  # new inode at identical path
            anc_rec.chmod(0o111)

            with pytest.raises(ValueError, match="current working directory does not exist"):
                io_utils.resolve_output_path("home.json", label="home path", temp_suffix=".tmp")
            monkeypatch.setattr(cli, "SimLink", _forbid_sim_link)
            with pytest.raises(SystemExit) as rc_rec:
                cli.main(["home", "--sim", "--home", "home.json"])
            assert rc_rec.value.code == 2
            capsys.readouterr()
            assert not link_opens
            monkeypatch.undo()
        finally:
            anc_rec.chmod(0o755)
            os.chdir(orig_cwd)

        # 3. Live CWD under 0o111 ancestor (both 0o755 and 0o300 unreadable CWD) must STILL succeed cleanly!
        for cwd_mode in (0o755, 0o300):
            anc_live = real_root / f"r54_live_111_{cwd_mode:o}"
            work_live = anc_live / "work"
            work_live.mkdir(parents=True)
            try:
                os.chdir(work_live)
                if cwd_mode != 0o755:
                    work_live.chmod(cwd_mode)
                anc_live.chmod(0o111)

                out_l, dest_l = io_utils.resolve_output_path("home.json", label="home path", temp_suffix=".tmp")
                assert out_l == Path("home.json") and dest_l.name == "home.json"
                io_utils.atomic_write("home.json", lambda fh: fh.write(b"LIVE_111_OK"), label="home path")
                assert Path("home.json").read_bytes() == b"LIVE_111_OK"
                io_utils.atomic_write("sub/nested.json", lambda fh: fh.write(b"NESTED_OK"), label="home path")
                assert Path("sub/nested.json").read_bytes() == b"NESTED_OK"
                assert cli.main(["home", "--sim", "--home", "cli_home.json"]) == 0
                capsys.readouterr()
                assert Path("cli_home.json").is_file()
            finally:
                anc_live.chmod(0o755)
                work_live.chmod(0o755)
                os.chdir(orig_cwd)

        # 4. Live readable CWD under 0o000 ancestor must still succeed via dot-entry verification, while
        #    unverifiable 0o300 CWD under 0o000 ancestor fails closed safely before touching hardware.
        anc_zero = real_root / "r54_live_000"
        work_zero = anc_zero / "work"
        work_zero.mkdir(parents=True)
        try:
            os.chdir(work_zero)
            anc_zero.chmod(0o000)
            io_utils.atomic_write("live_zero.json", lambda fh: fh.write(b"ZERO_ANC_OK"), label="home path")
            assert Path("live_zero.json").read_bytes() == b"ZERO_ANC_OK"
            os.chmod(".", 0o300)
            with pytest.raises(ValueError, match="current working directory does not exist"):
                io_utils.resolve_output_path("unverifiable.json", label="home path", temp_suffix=".tmp")
            monkeypatch.setattr(cli, "SimLink", _forbid_sim_link)
            with pytest.raises(SystemExit) as rc_unv:
                cli.main(["home", "--sim", "--home", "unverifiable.json"])
            assert rc_unv.value.code == 2
            capsys.readouterr()
            assert not link_opens
            monkeypatch.undo()
        finally:
            os.chmod(".", 0o755)
            anc_zero.chmod(0o755)
            os.chdir(orig_cwd)

    if fds_before is not None:
        fds_after = len(list(fd_dir.iterdir()))
        assert fds_after == fds_before, f"leaked file descriptors: before={fds_before}, after={fds_after}"


def test_r54_io_utils_o_excl_collision_o_nofollow_missing_tail_and_early_record_exec_reject(tmp_path, monkeypatch):
    """Pin remaining R53 Python mutants:
    - CARBON-R53-4: os.O_EXCL in _open_sibling_temp_fd prevents clobbering a colliding regular file;
    - NEON-R53-IMP-2 (IO_21): O_NOFOLLOW in atomic_write missing_tail dir creation defeats symlink TOCTOU;
    - NEON-R53-IMP-2 (MAIN_07): app/main.py rejects execution-mode controller on `record` (and `teleop`)
      at the initial glove.check(allow_execution=False) BEFORE sending `Z` (set_home) or constructing Recorder."""
    import errno
    import json
    import os
    from pathlib import Path

    import app.main as cli
    from app import io_utils
    from app.link import GloveError, SimLink
    from app.sim import SimGlove

    real_root = Path(os.path.realpath(tmp_path))
    fd_dir = Path("/dev/fd") if Path("/dev/fd").is_dir() else Path("/proc/self/fd")
    fds_before = len(list(fd_dir.iterdir())) if fd_dir.is_dir() else None

    # 1. CARBON-R53-4: O_EXCL prevents _open_sibling_temp_fd from opening/overwriting an existing colliding regular file.
    excl_dir = real_root / "o_excl_dir"
    excl_dir.mkdir()
    collide_tok = "00" * io_utils._TEMP_TOKEN_BYTES
    fresh_tok = "11" * io_utils._TEMP_TOKEN_BYTES
    preexisting_tmp = excl_dir / f"{io_utils._TEMP_PREFIX}{collide_tok}.tmp"
    preexisting_tmp.write_bytes(b"SENTINEL_UNTOUCHED")
    tokens = iter([collide_tok, fresh_tok])
    monkeypatch.setattr(io_utils.secrets, "token_hex", lambda _n: next(tokens))
    out_excl = excl_dir / "target.json"
    io_utils.atomic_write(out_excl, lambda fh: fh.write(b"NEW_TARGET"), label="home path")
    monkeypatch.undo()
    assert out_excl.read_bytes() == b"NEW_TARGET"
    assert preexisting_tmp.is_file() and preexisting_tmp.read_bytes() == b"SENTINEL_UNTOUCHED", (
        "O_EXCL missing: colliding regular temp file was clobbered or renamed away"
    )
    # Exhausting all _TEMP_CREATE_ATTEMPTS on colliding regular files must raise FileExistsError, leaving sentinel intact.
    monkeypatch.setattr(io_utils.secrets, "token_hex", lambda _n: collide_tok)
    with pytest.raises(FileExistsError):
        io_utils.atomic_write(excl_dir / "target2.json", lambda fh: fh.write(b"FAIL"), label="home path")
    monkeypatch.undo()
    assert preexisting_tmp.read_bytes() == b"SENTINEL_UNTOUCHED"

    # 2. NEON-R53-IMP-2 (IO_21): O_NOFOLLOW on atomic_write missing_tail dir creation defeats symlink TOCTOU.
    toctou_dir = real_root / "toctou_work"
    victim_dir = real_root / "toctou_victim"
    toctou_dir.mkdir()
    victim_dir.mkdir()
    real_mkdir = os.mkdir
    raced = False

    def _race_symlink_before_mkdir(path_arg, mode=0o777, *, dir_fd=None):
        nonlocal raced
        if str(path_arg) == "race_sub" and not raced:
            raced = True
            os.symlink(str(victim_dir), "race_sub", dir_fd=dir_fd)
        return real_mkdir(path_arg, mode, dir_fd=dir_fd)

    monkeypatch.setattr(io_utils.os, "mkdir", _race_symlink_before_mkdir)
    with pytest.raises(OSError) as exc_toctou:
        io_utils.atomic_write(toctou_dir / "race_sub" / "payload.json", lambda fh: fh.write(b"PWNED"), label="home path")
    monkeypatch.undo()
    assert raced
    assert exc_toctou.value.errno in (errno.ELOOP, errno.ENOTDIR, errno.EMLINK)
    assert list(victim_dir.iterdir()) == [], f"TOCTOU symlink followed into victim_dir: {list(victim_dir.iterdir())}"

    # 3. NEON-R53-IMP-2 (MAIN_07): app/main.py must reject execution-mode controller on `record` and `teleop`
    #    at the initial glove.check(allow_execution=allow_execution) BEFORE sending `Z` (set_home) or constructing Recorder.
    home_file = real_root / "saved_home.json"
    home_file.write_text(json.dumps([2048] * len(P.JOINTS)), encoding="utf-8")

    for subcmd, extra_argv in (
        ("record", [str(real_root / "never_recorded.npz"), "--camera", "--tracker", "--seconds", "0.05"]),
        ("teleop", ["--hand1-port", "/dev/fake_hand1", "--seconds", "0.05"]),
    ):
        sent_cmds: list[str] = []
        closed_ports: list[str] = []

        class _SpyExecSerialLink:
            def __init__(self, port, baud=P.USB_BAUD, timeout_s=0.5):
                self.port = port
                self.inner = SimLink(SimGlove(cli.demo_operator, execution_mode=True), ManualClock(5_000_000_000))

            def request(self, line, timeout_s=None):
                sent_cmds.append(line)
                return self.inner.request(line)

            def close(self):
                closed_ports.append(self.port)

        def _forbid_recorder(*_a, **_kw):
            raise AssertionError("Recorder must not be constructed when initial glove.check() rejects execution mode")

        def _forbid_camera(*_a, **_kw):
            raise AssertionError("RealSenseCamera must not be constructed when initial glove.check() rejects execution mode")

        def _forbid_tracker(*_a, **_kw):
            raise AssertionError("ViveTracker must not be constructed when initial glove.check() rejects execution mode")

        def _forbid_bridge(*_a, **_kw):
            raise AssertionError("Bridge must not be constructed when initial glove.check() rejects execution mode")

        monkeypatch.setattr(cli, "SerialLink", _SpyExecSerialLink)
        monkeypatch.setattr(cli, "_validate_port", lambda _p: None)
        monkeypatch.setattr(cli, "Recorder", _forbid_recorder)
        monkeypatch.setattr(cli, "RealSenseCamera", _forbid_camera)
        monkeypatch.setattr(cli, "ViveTracker", _forbid_tracker)
        monkeypatch.setattr(cli, "Bridge", _forbid_bridge)
        with pytest.raises(GloveError, match="execution"):
            cli.main([subcmd, *extra_argv, "--port", "/dev/fake", "--home", str(home_file)])
        monkeypatch.undo()
        assert closed_ports == ["/dev/fake"]
        assert not any(c.startswith("Z") for c in sent_cmds), (
            f"{subcmd} sent Z (set_home) to an execution-mode controller before rejecting it: {sent_cmds}"
        )

    if fds_before is not None:
        fds_after = len(list(fd_dir.iterdir()))
        assert fds_after == fds_before, f"leaked file descriptors: before={fds_before}, after={fds_after}"


def test_r55_neon5_io_utils_dir_fsync_o_cloexec_and_unlinked_overlong_has_dot(tmp_path, monkeypatch):
    """NEON-R54-5: Pin all three surviving single-guard mutations in app/io_utils.py:
    1. Post-os.replace() parent directory fsync (`_fsync_dir_fd(parent_fd)` at line 679);
    2. Explicit `os.O_CLOEXEC` flag passed to `os.open` in `_open_sibling_temp_fd` (line 593);
    3. `if has_dot is False: raise ValueError(msg)` in `_assert_dir_fd_linked` (lines 156-157)
       under `is_cwd=False` when `F_GETPATH` fails (`raw_p == b""`, e.g. unlinked `> PATH_MAX` dir on APFS)."""
    import errno
    import os
    import stat
    from pathlib import Path
    from types import SimpleNamespace

    from app import io_utils

    real_root = Path(os.path.realpath(tmp_path))
    fd_dir = Path("/dev/fd") if Path("/dev/fd").is_dir() else Path("/proc/self/fd")
    fds_before = len(list(fd_dir.iterdir())) if fd_dir.is_dir() else None

    # 1. Verify atomic_write calls os.fsync() on the file BEFORE os.replace() and on parent_fd AFTER os.replace().
    fsync_dir = real_root / "r55_fsync_dir"
    fsync_dir.mkdir()
    parent_st = os.stat(fsync_dir)
    events: list[tuple[object, ...]] = []
    real_fsync = os.fsync
    real_replace = os.replace

    def _spy_fsync(fd: int) -> None:
        st_f = os.fstat(fd)
        events.append(("fsync", stat.S_ISDIR(st_f.st_mode), (st_f.st_dev, st_f.st_ino)))
        real_fsync(fd)

    def _spy_replace(src, dst, *, src_dir_fd=None, dst_dir_fd=None) -> None:
        events.append(("replace", str(src), str(dst)))
        real_replace(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

    monkeypatch.setattr(io_utils.os, "fsync", _spy_fsync)
    monkeypatch.setattr(io_utils.os, "replace", _spy_replace)
    out_fsync = fsync_dir / "durable.json"
    io_utils.atomic_write(out_fsync, lambda fh: fh.write(b"DURABLE_R55"), label="home path")
    monkeypatch.undo()
    assert out_fsync.read_bytes() == b"DURABLE_R55"
    replace_indices = [idx for idx, ev in enumerate(events) if ev[0] == "replace"]
    assert len(replace_indices) == 1, f"expected 1 replace event, got {events}"
    rep_i = replace_indices[0]
    pre_file_fsyncs = [ev for ev in events[:rep_i] if ev[0] == "fsync" and ev[1] is False]
    post_dir_fsyncs = [
        ev for ev in events[rep_i + 1 :] if ev[0] == "fsync" and ev[1] is True and ev[2] == (parent_st.st_dev, parent_st.st_ino)
    ]
    assert pre_file_fsyncs, f"expected regular-file fsync before os.replace(), events={events}"
    assert post_dir_fsyncs, f"missing post-os.replace() parent directory fsync (_fsync_dir_fd), events={events}"

    # Also pin _fsync_dir_fd error filtering: benign EINVAL/EBADF/EROFS suppressed, unexpected EIO propagates.
    for benign in (errno.EINVAL, errno.EBADF, errno.EROFS):
        monkeypatch.setattr(io_utils.os, "fsync", lambda _fd, e=benign: (_ for _ in ()).throw(OSError(e, "benign")))
        io_utils._fsync_dir_fd(0)
    monkeypatch.setattr(io_utils.os, "fsync", lambda _fd: (_ for _ in ()).throw(OSError(errno.EIO, "io error")))
    with pytest.raises(OSError) as exc_eio:
        io_utils._fsync_dir_fd(0)
    assert exc_eio.value.errno == errno.EIO
    monkeypatch.undo()

    # 2. Verify _open_sibling_temp_fd explicitly passes os.O_CLOEXEC to os.open() and produces a non-inheritable FD.
    cloexec_dir = real_root / "r55_cloexec_dir"
    cloexec_dir.mkdir()
    observed_temp_flags: list[int] = []
    real_open = os.open

    def _spy_open(path_arg, flags, mode=0o777, *, dir_fd=None):
        if str(path_arg).startswith(io_utils._TEMP_PREFIX):
            observed_temp_flags.append(flags)
        return real_open(path_arg, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(io_utils.os, "open", _spy_open)
    pfd = os.open(cloexec_dir, os.O_RDONLY | os.O_DIRECTORY)
    tfd: int | None = None
    tname: str | None = None
    try:
        tfd, tname = io_utils._open_sibling_temp_fd(pfd, suffix=".tmp", mode=0o600)
        assert not os.get_inheritable(tfd), "sibling temp FD must have FD_CLOEXEC set"
        if io_utils.fcntl is not None and hasattr(io_utils.fcntl, "F_GETFD") and hasattr(io_utils.fcntl, "FD_CLOEXEC"):
            assert io_utils.fcntl.fcntl(tfd, io_utils.fcntl.F_GETFD) & io_utils.fcntl.FD_CLOEXEC
    finally:
        if tfd is not None:
            os.close(tfd)
        if tname is not None:
            os.unlink(tname, dir_fd=pfd)
        os.close(pfd)
    io_utils.atomic_write(cloexec_dir / "atom.json", lambda fh: fh.write(b"OK"), label="home path")
    monkeypatch.undo()
    assert len(observed_temp_flags) == 2, f"expected 2 sibling temp opens, got {observed_temp_flags}"
    if hasattr(os, "O_CLOEXEC"):
        for fl in observed_temp_flags:
            assert fl & os.O_CLOEXEC, f"_open_sibling_temp_fd omitted os.O_CLOEXEC in flags=0x{fl:x}"

    # 3. Verify `if has_dot is False: raise ValueError(msg)` under `is_cwd=False` when `F_GETPATH` fails (`raw_p == b""`).
    #    3a. Live kernel test on macOS APFS (or any platform with F_GETPATH) using a real > _DEFAULT_PATH_MAX directory.
    f_getpath = getattr(io_utils.fcntl, "F_GETPATH", None) if io_utils.fcntl is not None else None
    if f_getpath is not None:
        deep_root = real_root / "r55_overlong_has_dot"
        deep_root.mkdir()
        chain_fds: list[int] = [os.open(deep_root, os.O_RDONLY | os.O_DIRECTORY)]
        chain_segs: list[str] = []
        leaf_unlinked = False
        try:
            cur_len = len(os.fsencode(str(deep_root)))
            depth = 0
            while cur_len <= io_utils._DEFAULT_PATH_MAX + 64:
                seg = f"d{depth:02d}_" + "a" * 180
                os.mkdir(seg, dir_fd=chain_fds[-1])
                nxt = os.open(seg, os.O_RDONLY | os.O_DIRECTORY, dir_fd=chain_fds[-1])
                chain_segs.append(seg)
                chain_fds.append(nxt)
                cur_len += 1 + len(seg)
                depth += 1
            leaf_fd = chain_fds[-1]
            parent_of_leaf = chain_fds[-2]
            leaf_seg = chain_segs[-1]

            # Confirm F_GETPATH genuinely fails (so raw_p == b"") on this > PATH_MAX directory.
            with pytest.raises(OSError):
                io_utils.fcntl.fcntl(leaf_fd, f_getpath, b"\x00" * io_utils._DEFAULT_PATH_MAX)
            # Positive control: live overlong directory has `.` / `..` and passes is_cwd=False check.
            assert io_utils._dir_has_dot_entry(leaf_fd) is True
            io_utils._assert_dir_fd_linked(
                leaf_fd,
                os.fstat(leaf_fd),
                label="output path",
                out=Path("overlong.json"),
                is_cwd=False,
                dir_desc=Path("overlong"),
            )
            # Unlink the leaf directory while keeping leaf_fd open.
            os.rmdir(leaf_seg, dir_fd=parent_of_leaf)
            leaf_unlinked = True
            st_unlinked = os.fstat(leaf_fd)
            # On APFS st_nlink remains 2 and F_GETPATH still fails -> lines 156-157 (`has_dot is False`) are the ONLY guard.
            assert io_utils._dir_has_dot_entry(leaf_fd) is False
            with pytest.raises(ValueError, match="directory overlong does not exist"):
                io_utils._assert_dir_fd_linked(
                    leaf_fd,
                    st_unlinked,
                    label="output path",
                    out=Path("overlong.json"),
                    is_cwd=False,
                    dir_desc=Path("overlong"),
                )
        finally:
            # Tear down the > PATH_MAX tree bottom-up via dir_fd so tmp_path cleanup never hits ENAMETOOLONG.
            for i in range(len(chain_segs) - 1, -1, -1):
                os.close(chain_fds[i + 1])
                if not (leaf_unlinked and i == len(chain_segs) - 1):
                    os.rmdir(chain_segs[i], dir_fd=chain_fds[i])
            os.close(chain_fds[0])

        # 3b. Deterministic cross-FS guard check with synthetic st_nlink=2 + F_GETPATH ENOSPC + has_dot=False.
        dummy_dir = real_root / "r55_has_dot_dummy"
        dummy_dir.mkdir()
        dfd = os.open(dummy_dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            monkeypatch.setattr(
                io_utils.fcntl,
                "fcntl",
                lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.ENOSPC, "path too long")),
            )
            monkeypatch.setattr(io_utils, "_dir_has_dot_entry", lambda _fd: False)
            fake_st = SimpleNamespace(st_nlink=2, st_dev=1, st_ino=1)
            with pytest.raises(ValueError, match="directory vanished does not exist"):
                io_utils._assert_dir_fd_linked(
                    dfd,
                    fake_st,  # type: ignore[arg-type]
                    label="output path",
                    out=Path("out.json"),
                    is_cwd=False,
                    dir_desc=Path("vanished"),
                )
            monkeypatch.undo()
        finally:
            os.close(dfd)

    if fds_before is not None:
        fds_after = len(list(fd_dir.iterdir()))
        assert fds_after == fds_before, f"leaked file descriptors: before={fds_before}, after={fds_after}"


def test_r56_io_utils_fail_closed_getpath_enoent_deep0300_gp000_inode_and_open_flags(tmp_path, monkeypatch):
    """Pin all Round 55 app/io_utils.py fixes & mutations:
    - NEON-R55-5: `_assert_dir_fd_linked` fails closed immediately on `F_GETPATH` `ENOENT` (without falling
      through to `_dir_has_dot_entry`) and fails closed when `has_dot is None` on `is_cwd=False` (e.g. APFS
      unlinked `0o300` `> PATH_MAX` non-CWD directory);
    - NEON-R55-7 (`IO_M12`): `except PermissionError:` `st_b` `(st_dev, st_ino)` mismatch check under
      `gp(0o000) / parent(0o111) / recreated_work` (both live kernel and deterministic mock);
    - NEON-R55-IMP-1 (`IO_M02`, `IO_M13`, `IO_M14`): explicit `O_NOFOLLOW` in `_open_sibling_temp_fd` and
      explicit `O_CLOEXEC` in `_DIR_OPEN_FLAGS` / `_open_dir_fd` / `_dir_has_dot_entry`."""
    import contextlib
    import errno
    import os
    from pathlib import Path
    from types import SimpleNamespace

    from app import io_utils

    real_root = Path(os.path.realpath(tmp_path))
    fd_dir = Path("/dev/fd") if Path("/dev/fd").is_dir() else Path("/proc/self/fd")
    fds_before = len(list(fd_dir.iterdir())) if fd_dir.is_dir() else None
    orig_cwd = os.getcwd()

    f_getpath = getattr(io_utils.fcntl, "F_GETPATH", None) if io_utils.fcntl is not None else None
    if f_getpath is not None:
        # 1. NEON-R55-5a: F_GETPATH FileNotFoundError (ENOENT) must fail closed IMMEDIATELY without calling _dir_has_dot_entry.
        live_dir = real_root / "r56_enoent_dir"
        live_dir.mkdir()
        lfd = os.open(live_dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            dot_called = False

            def _forbid_dot(_fd: int) -> bool:
                nonlocal dot_called
                dot_called = True
                return True

            monkeypatch.setattr(
                io_utils.fcntl,
                "fcntl",
                lambda *_a, **_kw: (_ for _ in ()).throw(FileNotFoundError(errno.ENOENT, "unlinked vnode")),
            )
            monkeypatch.setattr(io_utils, "_dir_has_dot_entry", _forbid_dot)
            fake_st = SimpleNamespace(st_nlink=2, st_dev=1, st_ino=1)
            with pytest.raises(ValueError, match="directory enoent_dir does not exist"):
                io_utils._assert_dir_fd_linked(
                    lfd,
                    fake_st,  # type: ignore[arg-type]
                    label="output path",
                    out=Path("x.json"),
                    is_cwd=False,
                    dir_desc=Path("enoent_dir"),
                )
            assert not dot_called, "_assert_dir_fd_linked fell through to _dir_has_dot_entry after F_GETPATH ENOENT"
            monkeypatch.undo()

            # 1b. Deterministic cross-FS check: F_GETPATH ENOSPC + has_dot is None with is_cwd=False must fail closed.
            monkeypatch.setattr(
                io_utils.fcntl,
                "fcntl",
                lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.ENOSPC, "path too long")),
            )
            monkeypatch.setattr(io_utils, "_dir_has_dot_entry", lambda _fd: None)
            with pytest.raises(ValueError, match="directory unverif_dir does not exist"):
                io_utils._assert_dir_fd_linked(
                    lfd,
                    fake_st,  # type: ignore[arg-type]
                    label="output path",
                    out=Path("x.json"),
                    is_cwd=False,
                    dir_desc=Path("unverif_dir"),
                )
            monkeypatch.undo()
        finally:
            os.close(lfd)

        # 2. NEON-R55-5b: Live APFS test — unlinked 0o300 deep (> PATH_MAX) non-CWD directory must fail closed.
        if os.geteuid() != 0:
            deep_root = real_root / "r56_deep_0300"
            deep_root.mkdir()
            chain_fds: list[int] = [os.open(deep_root, os.O_RDONLY | os.O_DIRECTORY)]
            chain_segs: list[str] = []
            leaf_unlinked = False
            try:
                cur_len = len(os.fsencode(str(deep_root)))
                depth = 0
                while cur_len <= io_utils._DEFAULT_PATH_MAX + 64:
                    seg = f"d{depth:02d}_" + "b" * 180
                    os.mkdir(seg, dir_fd=chain_fds[-1])
                    nxt = os.open(seg, os.O_RDONLY | os.O_DIRECTORY, dir_fd=chain_fds[-1])
                    chain_segs.append(seg)
                    chain_fds.append(nxt)
                    cur_len += 1 + len(seg)
                    depth += 1
                leaf_fd = chain_fds[-1]
                parent_of_leaf = chain_fds[-2]
                leaf_seg = chain_segs[-1]
                os.fchmod(leaf_fd, 0o300)
                os.rmdir(leaf_seg, dir_fd=parent_of_leaf)
                leaf_unlinked = True
                assert io_utils._dir_has_dot_entry(leaf_fd) is None
                with pytest.raises(ValueError, match="directory deep300 does not exist"):
                    io_utils._assert_dir_fd_linked(
                        leaf_fd,
                        os.fstat(leaf_fd),
                        label="output path",
                        out=Path("x.json"),
                        is_cwd=False,
                        dir_desc=Path("deep300"),
                    )
            finally:
                for i in range(len(chain_segs) - 1, -1, -1):
                    if i == len(chain_segs) - 1:
                        with contextlib.suppress(OSError):
                            os.fchmod(chain_fds[i + 1], 0o755)
                    os.close(chain_fds[i + 1])
                    if not (leaf_unlinked and i == len(chain_segs) - 1):
                        os.rmdir(chain_segs[i], dir_fd=chain_fds[i])
                os.close(chain_fds[0])

        # 3. NEON-R55-7 (IO_M12): gp(0o000) / parent(0o111) / work forces `os.lstat(raw_p)` -> PermissionError
        #    and exercises `st_b = os.stat(bn, dir_fd=pfd)` + `(st_b.st_dev, st_b.st_ino) != (st.st_dev, st.st_ino)`.
        if os.geteuid() != 0:
            gp = real_root / "r56_gp000"
            par = gp / "p111"
            wrk = par / "work"
            wrk.mkdir(parents=True)
            try:
                # 3a. Live (non-recreated) dir under gp(0o000)/parent(0o111) succeeds via matching st_b inode.
                os.chdir(wrk)
                par.chmod(0o111)
                gp.chmod(0o000)
                io_utils.atomic_write("live_gp000.json", lambda fh: fh.write(b"LIVE_GP000_OK"), label="home path")
                assert Path("live_gp000.json").read_bytes() == b"LIVE_GP000_OK"
            finally:
                gp.chmod(0o755)
                par.chmod(0o755)
                os.chdir(orig_cwd)

            # 3b. Unlinked-then-recreated dir at identical path under gp(0o000)/parent(0o111) MUST fail closed at st_b check!
            gp2 = real_root / "r56_gp000_rec"
            par2 = gp2 / "p111"
            wrk2 = par2 / "work"
            wrk2.mkdir(parents=True)
            old_fd: int | None = None
            try:
                os.chdir(wrk2)
                old_fd = os.open(".", os.O_RDONLY | os.O_DIRECTORY)
                os.rmdir(wrk2)
                wrk2.mkdir()  # new inode at identical path
                par2.chmod(0o111)
                gp2.chmod(0o000)
                # Confirm os.lstat(raw_p) raises PermissionError (forcing entry into the IO_M12 fallback branch).
                raw_p = io_utils.fcntl.fcntl(old_fd, f_getpath, b"\x00" * io_utils._DEFAULT_PATH_MAX).split(b"\x00", 1)[0]
                assert raw_p
                with pytest.raises(PermissionError):
                    os.lstat(raw_p)
                with pytest.raises(ValueError, match="current working directory does not exist"):
                    io_utils.resolve_output_path("home.json", label="home path", temp_suffix=".tmp")
                with pytest.raises(ValueError, match="directory recreated_gp000 does not exist"):
                    io_utils._assert_dir_fd_linked(
                        old_fd,
                        os.fstat(old_fd),
                        label="output path",
                        out=Path("home.json"),
                        is_cwd=False,
                        dir_desc=Path("recreated_gp000"),
                    )
            finally:
                if old_fd is not None:
                    os.close(old_fd)
                gp2.chmod(0o755)
                par2.chmod(0o755)
                os.chdir(orig_cwd)

        # 3c. Deterministic cross-FS mock for IO_M12 (kills IO_M12 even when running as root).
        mock_dir = real_root / "r56_io_m12_mock"
        mock_dir.mkdir()
        mfd = os.open(mock_dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            real_st = os.fstat(mfd)
            wrong_st = SimpleNamespace(st_nlink=2, st_dev=real_st.st_dev, st_ino=real_st.st_ino ^ 0x12345)
            monkeypatch.setattr(
                io_utils.os,
                "lstat",
                lambda *_a, **_kw: (_ for _ in ()).throw(PermissionError(errno.EACCES, "blocked ancestor")),
            )
            with pytest.raises(ValueError, match="directory mock_recreated does not exist"):
                io_utils._assert_dir_fd_linked(
                    mfd,
                    wrong_st,  # type: ignore[arg-type]
                    label="output path",
                    out=Path("home.json"),
                    is_cwd=False,
                    dir_desc=Path("mock_recreated"),
                )
            monkeypatch.undo()
        finally:
            os.close(mfd)

    # 4. NEON-R55-IMP-1 (IO_M02, IO_M13, IO_M14): Flag-spy checks pinning explicit O_NOFOLLOW and O_CLOEXEC.
    if hasattr(os, "O_CLOEXEC"):
        assert io_utils._DIR_OPEN_FLAGS & os.O_CLOEXEC, "_DIR_OPEN_FLAGS missing explicit os.O_CLOEXEC (IO_M13)"
        assert io_utils._DIR_NOFOLLOW_FLAGS & os.O_CLOEXEC, "_DIR_NOFOLLOW_FLAGS missing explicit os.O_CLOEXEC (IO_M13)"

    flag_dir = real_root / "r56_flag_spy"
    flag_dir.mkdir()
    temp_flags: list[int] = []
    dir_flags: list[int] = []
    dot_flags: list[int] = []
    real_open = os.open

    def _spy_all_opens(path_arg, flags, mode=0o777, *, dir_fd=None):
        ps = str(path_arg)
        if ps.startswith(io_utils._TEMP_PREFIX):
            temp_flags.append(flags)
        elif flags & os.O_DIRECTORY:
            if ps == "." and dir_fd is not None:
                dot_flags.append(flags)
            else:
                dir_flags.append(flags)
        return real_open(path_arg, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(io_utils.os, "open", _spy_all_opens)
    io_utils.atomic_write(flag_dir / "flags.json", lambda fh: fh.write(b"FLAGS_OK"), label="home path")
    dfd_dot = real_open(flag_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        assert io_utils._dir_has_dot_entry(dfd_dot) is True
    finally:
        os.close(dfd_dot)
    monkeypatch.undo()

    assert temp_flags, "expected _open_sibling_temp_fd os.open call"
    assert dir_flags, "expected _open_dir_fd os.open call"
    assert dot_flags, "expected _dir_has_dot_entry os.open call"
    if hasattr(os, "O_NOFOLLOW"):
        for fl in temp_flags:
            assert fl & os.O_NOFOLLOW, f"_open_sibling_temp_fd missing explicit os.O_NOFOLLOW (IO_M02): 0x{fl:x}"
    if hasattr(os, "O_CLOEXEC"):
        for fl in temp_flags:
            assert fl & os.O_CLOEXEC, f"_open_sibling_temp_fd missing explicit os.O_CLOEXEC: 0x{fl:x}"
        for fl in dir_flags:
            assert fl & os.O_CLOEXEC, f"_open_dir_fd missing explicit os.O_CLOEXEC (IO_M13): 0x{fl:x}"
        for fl in dot_flags:
            assert fl & os.O_CLOEXEC, f"_dir_has_dot_entry missing explicit os.O_CLOEXEC (IO_M14): 0x{fl:x}"

    if fds_before is not None:
        fds_after = len(list(fd_dir.iterdir()))
        assert fds_after == fds_before, f"leaked file descriptors: before={fds_before}, after={fds_after}"

