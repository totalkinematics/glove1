"""The documents say what the code does (docs/spec.md deliverables): every guide exists, every decision the
code cites is recorded, and the numbers a builder or wearer acts on match cad/parameters.py and the BOM."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from bom import total as T
from cad import kinematics as K
from cad import parameters as P
from tests.helpers import worst_force_per_torque  # noqa: F401  (fixture)

ROOT = Path(__file__).resolve().parents[1]
DOCS = {name: (ROOT / "docs" / f"{name}.md").read_text() for name in ("spec", "decisions", "assembly", "wiring", "calibration", "safety")}
README = (ROOT / "README.md").read_text()
SOURCES = [p for d in ("cad", "app", "bom", "firmware", "tests") for p in (ROOT / d).rglob("*") if p.suffix in
           (".py", ".csv", ".h", ".cpp", ".hpp", ".ino")]  # fmt: skip


def cited(kind: str) -> set[str]:
    """Codes cited as 'decisions M5', 'decisions F1-F6', 'safety S1, S2' anywhere in the sources."""
    out = set()
    for path in SOURCES:
        for run in re.findall(rf"{kind}(?:\.md)? ((?:[A-Z]\d+(?:-[A-Z]?\d+)?(?:, | and )?)+)", path.read_text(), re.I):
            for item in re.findall(r"[A-Z]\d+(?:-[A-Z]?\d+)?", run):
                letter, first, last = item[0], *([int(n) for n in re.findall(r"\d+", item)] * 2)[:2]
                out |= {f"{letter}{n}" for n in range(first, last + 1)}
    return out


def test_every_guide_exists_and_is_not_a_stub():
    for name, text in DOCS.items():
        assert len(text) > 1500, name


def test_every_decision_and_safety_rule_the_code_cites_is_written_down():
    decisions = set(re.findall(r"^\| ([A-Z]\d+) \|", DOCS["decisions"], re.M))
    assert {"O1", "O2", "O3", "O4"} <= decisions  # the brief's four open questions
    assert cited("decisions") - decisions == set() and len(cited("decisions")) > 20
    rules = set(re.findall(r"^## (S\d)\.", DOCS["safety"], re.M))
    assert cited("safety") <= rules and {"S1", "S2", "S3"} <= rules


def test_safety_numbers_match_the_parameters(worst_force_per_torque):  # noqa: F811
    s = DOCS["safety"]
    assert f"**{P.WORN_CURRENT_CAP_MA} mA, which is {P.WORN_TORQUE_CAP_NM} N·m**" in s
    assert f"{P.EXEC_TORQUE_CAP_NM:.2f} N·m ({P.EXEC_CURRENT_CAP_MA} mA)" in s
    assert f"**{P.LINK_TIMEOUT_MS} ms**" in s and f"**within {P.RELEASE_TIME_MS} ms**" in s
    assert f"**{P.PINCH_CLEARANCE} mm**" in s and f"{P.ISO_FINGER_FORCE_N:.0f} N" in s
    for torque in (P.WORN_TORQUE_CAP_NM, P.EXEC_TORQUE_CAP_NM, P.SERVO_STALL_TORQUE_NM):
        force = worst_force_per_torque * torque
        assert f"| {force:.1f} N | {100 * force / P.ISO_FINGER_FORCE_N:.0f} % |" in s
    for text in (README, DOCS["decisions"]):
        assert f"{worst_force_per_torque * P.WORN_TORQUE_CAP_NM:.1f} N" in text
    assert f"{P.FUSE_A:g} A" in s and f"{P.FUSE_A:g} A fuse" in DOCS["wiring"]
    # the bench gate of calibration section 4: a PIP-row crank on a kitchen scale at each cap current
    for ma, nm in ((P.WORN_CURRENT_CAP_MA, P.WORN_TORQUE_CAP_NM), (P.EXEC_CURRENT_CAP_MA, P.EXEC_TORQUE_CAP_NM)):
        grams = int(nm / (P.CRANK_C / 1000) / 9.81 * 1000)
        assert f"at most **{grams} g at {ma} mA**" in DOCS["calibration"]


def test_bom_total_and_servo_price_match_the_documents():
    total = f"USD {T.total(T.load())}"
    assert total in README and total in DOCS["decisions"]
    servo = next(line for line in T.load() if P.SERVO_MODEL in line.part)
    assert f"USD {servo.unit_price} each" in DOCS["decisions"]
    assert f"USD {servo.unit_price * len(P.JOINTS)}" in DOCS["decisions"]


def test_wiring_lists_every_joint_with_its_id_and_every_command():
    w = DOCS["wiring"]
    for j in P.JOINTS:
        assert re.search(rf"\| {j.code} {j.name} \| {j.dxl_id} \|", w), j.name
    assert f"{P.DXL_BAUD:,}".replace(",", " ") in w
    for command in "VEXHTPQLZ":
        assert f"| `{command}`" in w
    assert f"index_abd={P.JOINTS[0].lo:.2f}:{P.JOINTS[0].hi:.2f}" in w


def test_each_hub_socket_carries_less_than_its_contact_rating():
    """Decisions E2: the hub's TTL sockets take the controller and the servo chains of docs/wiring.md, and no
    chain draws more than a JST EH contact carries at the execution cap."""
    chains: list[int] = []
    for head in re.findall(r"^\|\s*([^|]*?)\s*\|\s*\d+\s*\|\s*G\d\d ", DOCS["wiring"], re.M):
        chains += [0] if head else []
        chains[-1] += 1
    assert sum(chains) == len(P.JOINTS) and len(chains) + 1 <= P.HUB_TTL_SOCKETS
    assert max(chains) * (P.EXEC_CURRENT_CAP_MA + P.SERVO_STANDBY_MA) / 1000 <= P.JST_EH_A
    assert f"{max(chains) * (P.EXEC_CURRENT_CAP_MA + P.SERVO_STANDBY_MA) / 1000:.2f} A at the execution cap" in DOCS["wiring"]


def test_servo_ids_are_set_through_the_controller_before_its_sketch():
    """The hub has no USB interface; Wizard reaches a factory servo only through the OpenRB-150's own bridge."""
    assert "usb_to_dynamixel" in DOCS["wiring"] and "57 600 baud" in DOCS["wiring"]
    assert "It has no USB interface: the OpenRB-150 is DYNAMIXEL Wizard's bridge" in (ROOT / "bom" / "bom.csv").read_text()


def test_horn_screws_stop_inside_the_horn():
    """The servo's M2x6 horn screws pass through the part into the horn; washers make up a part thinner than
    6 mm less the horn, or the screw reaches the case. A crank is as thick as 6 mm less the horn, so a bare screw
    would end on the case (Neon review 2026-12-02, C25): it gets one washer."""
    for thickness, washers in ((P.CARRIAGE_T, 2), (P.PLATE_LINK_T, 2), (P.CRANK_T, 1), (P.THUMB_BED_T, 1)):
        into_horn = 6.0 - thickness - washers * 0.3
        assert 2.5 <= into_horn <= P.XL330.horn_t - 0.1, thickness
    assert "two M2 flat washers (0.3 mm each) under each head" in DOCS["assembly"]
    assert DOCS["assembly"].count("one M2 flat washer (0.3 mm) under each head") >= 1 and "washer as in step 4" in DOCS["assembly"]
    assert f"one washer under each head as in step 4: its bed is {P.THUMB_BED_T:g} mm thick" in DOCS["assembly"]


def test_assembly_and_calibration_dimensions_match_the_kinematics():
    a = DOCS["assembly"]
    for f in P.FINGERS:
        b, c = K.RODS[f, "B"].length, K.RODS[f, "C"].length
        assert f"| {f.capitalize()} | {b:.1f} mm | {c:.1f} mm |" in a
        ball = K.hand_balls(P.HANDS["M"], K.HAND_HOME)[f]
        assert f"| {f.capitalize()} | {ball[1] - P.SERVO_Y:.1f} mm | {ball[2] - P.PLATE_Z[1]:.1f} mm |" in a
    thumb = K.hand_balls(P.HANDS["M"], K.HAND_HOME)["thumb"]
    c = DOCS["calibration"]
    assert f"{thumb[0]:.1f} mm radial" in c and f"{P.SERVO_Y - thumb[1]:.1f} mm below" in c and f"{P.PLATE_Z[1] - thumb[2]:.1f} mm behind" in c
    for size, hand in P.HANDS.items():  # the fit check names the model's proximal phalanges
        assert f"{size}: " + ", ".join(f"{f} {hand.lengths[f][0]:.0f}" for f in P.FINGERS) + " mm" in c
    assert f"{P.ZERO_TRIM_LIMIT_DEG:.0f} deg" in c and f"{P.ZERO_TRIM_LIMIT_DEG:.0f} deg" in a
    for f in ("index", "middle"):  # how far each crank leans off upright at home, so it can be fitted there
        assert f"{K.RODS[f, 'B'].home - 90:.1f} deg" in a and f"{90 - K.RODS[f, 'C'].home:.1f} deg" in a
    for nominal in ("shaft_from_end", "horn_pcd", "BALL_LINK_D"):
        assert nominal in a


def test_the_readme_states_the_mass_on_the_hand():
    """The servos and the medium hand's hand-borne prints from the manifest, plus about 80 g of cables, rods,
    screws, foam and straps (an estimate until weighed)."""
    rows = [line.split(",") for line in (ROOT / "stl" / "manifest.csv").read_text().splitlines()[1:]]
    prints = sum(int(r[2]) * float(r[9]) for r in rows if r[4] == "both" and not r[0].endswith("_L"))
    grams = len(P.JOINTS) * P.XL330.mass_g + prints + 80
    assert f"About {round(grams, -1):.0f} g sits on the back of the hand" in README and f"prints {prints:.0f} g" in README


def test_decisions_and_bom_match_manifest_printed_masses():
    """Audit 2026-12-07 (GLOVE1-CAD-13): printed arm, cap, and total PETG masses stay in sync with stl/manifest.csv."""
    rows = [line.split(",") for line in (ROOT / "stl" / "manifest.csv").read_text().splitlines()[1:]]
    mass = {r[0]: float(r[9]) for r in rows}
    arm = sum(mass[p] for p in ("link1", "idler", "coupler", "link2"))
    petg = sum(int(r[2]) * float(r[9]) for r in rows if r[3] == "PETG")
    assert f"{mass['saddle_M']:.1f} g cap" in README and f"{mass['saddle_M']:.1f} g cap" in DOCS["decisions"]
    assert f"{arm:.1f} g printed ({arm + mass['carriage']:.1f} g including its carriage)" in DOCS["decisions"]
    assert f"about {round(petg / 5) * 5:.0f} g solid" in (ROOT / "bom" / "bom.csv").read_text()


def test_decisions_state_the_design_numbers():
    d = DOCS["decisions"]
    for value in (f"{P.LINK1:.0f} mm", f"{P.LINK2:.0f} mm", f"{P.THUMB_LINK1:.0f} mm", f"{P.THUMB_LINK2:.0f} mm",
                  f"{P.SADDLE_RHO:.0f} mm", f"{P.SADDLE_ETA_DEG:.0f} deg", f"{P.COUPLER_PHASE_DEG} deg",
                  f"{P.WORN_CURRENT_CAP_MA} mA", f"{P.EXEC_CURRENT_CAP_MA} mA", f"{P.SERVO_STALL_TORQUE_NM} N·m",
                  f"{P.THUMB_OPP[0]:.0f} to {P.THUMB_OPP[1]:.0f} deg", f"{P.POSITION_KP_MA_PER_DEG:.0f} mA/deg"):  # fmt: skip
        assert value in d, value
    assert "trimi-hand.github.io" in README and "original" in README


def test_tk1_is_written_in_lower_case():
    """The robot is tk1 in anything a person reads; only names a program matches on keep the capitals."""
    allowed = ("TK1Face",)  # the phone app's target, ios/TK1Face in the robot's repo
    for path in [ROOT / "README.md", *(ROOT / "docs").glob("*.md"), *(ROOT / "bom").glob("*.csv")]:
        text = path.read_text()
        for name in allowed:
            text = text.replace(name, "")
        assert "TK1" not in text, path.name


@pytest.mark.parametrize("command", re.findall(r"^uv run python (\S+\.py)", README, re.M))
def test_readme_commands_point_at_real_files(command):
    assert (ROOT / command).exists()


def test_state_line_fields_match_between_controller_wiring_and_decisions_f6():  # Council R8, NEON-R8-1, OPUS-R8-2
    """firmware/src/controller.h, docs/wiring.md, and docs/decisions.md F6 must name the same S state-line fields in order."""
    hdr = (ROOT / "firmware" / "src" / "controller.h").read_text()
    m = re.search(r"S\s+<ms>\s+<enabled>\s+<fresh>\s+<13 x deg>\s+<13 x mA measured>", hdr)
    assert m is not None, "controller.h missing canonical S state-line format comment"
    wiring = DOCS["wiring"]
    assert "S <controller ms> <enabled> <fresh> <13 angles, deg from home> <13 measured currents, mA>" in wiring
    f6_line = next(line for line in DOCS["decisions"].splitlines() if line.startswith("| F6 |"))
    for cmd in ("`E`", "`H`", "`T`", "`P`"):
        assert cmd in f6_line, f"F6 missing command {cmd}"
    ordered_terms = ["controller time", "enabled", "fresh", "13 angles", "13 measured currents"]
    positions = [f6_line.index(term) for term in ordered_terms]
    assert positions == sorted(positions), f"F6 state-line field order mismatch: {positions}"


def test_carbon_r8_3_usb_to_dynamixel_dependency_and_cli_synopsis_parity():  # Council R8, CARBON-R8-3
    """README.md and docs/wiring.md must distinguish firmware.ino's zero third-party deps from usb_to_dynamixel's
    Dynamixel2Arduino dependency, and app/main.py's module synopsis must document every CLI flag including --allow-curled."""
    import app.main as cli

    readme_l = README.lower()
    wiring_l = DOCS["wiring"].lower()
    assert "usb_to_dynamixel" in readme_l and "dynamixel2arduino" in readme_l
    assert "zero third-party" in readme_l or "no third-party" in readme_l
    assert "usb_to_dynamixel" in wiring_l and "dynamixel2arduino" in wiring_l
    assert "src/dxl2.h" in wiring_l

    main_src = (ROOT / "app" / "main.py").read_text()
    doc = cli.__doc__ or ""
    cli_flags = set(re.findall(r'add_argument\(\s*"(--[a-z0-9-]+)"', main_src))
    assert cli_flags, "failed to parse CLI flags from app/main.py"
    missing = sorted(flag for flag in cli_flags if flag not in doc)
    assert not missing, f"app/main.py docstring missing CLI flags: {missing}"
    teleop_line = next(line for line in doc.splitlines() if "app.main teleop" in line)
    assert "[--allow-curled]" in teleop_line


def test_query_fields_match_between_controller_wiring_and_link():  # Council R14, CARBON-R14-4
    """firmware/src/controller.h, firmware/src/controller.cpp, docs/wiring.md, and app/link.py:_QUERY_REQUIRED_KEYS
    must name the exact same Q status fields (including bus_err) in order."""
    from app.link import _QUERY_REQUIRED_KEYS

    # 1. docs/wiring.md Q table row example reply.
    wiring_q = next(line for line in DOCS["wiring"].splitlines() if line.startswith("| `Q` |"))
    m_reply = re.search(r"`(OK [^`]+)`", wiring_q)
    assert m_reply is not None, f"docs/wiring.md Q row missing OK reply example: {wiring_q!r}"
    wiring_keys = [tok.split("=", 1)[0] for tok in m_reply.group(1).split()[1:]]
    assert len(wiring_keys) == len(set(wiring_keys)), f"duplicate Q fields in docs/wiring.md: {wiring_keys}"
    assert set(wiring_keys) == set(_QUERY_REQUIRED_KEYS), (
        f"docs/wiring.md Q fields {wiring_keys} != app/link.py _QUERY_REQUIRED_KEYS {sorted(_QUERY_REQUIRED_KEYS)}"
    )
    assert "bus_err" in wiring_keys

    # 2. firmware/src/controller.h Q protocol comment block (between `//   Q` and `//   L`).
    hdr = (ROOT / "firmware" / "src" / "controller.h").read_text()
    m_hdr = re.search(r"^//\s+Q\b(.*?)(?=^//\s+L\b)", hdr, re.M | re.S)
    assert m_hdr is not None, "firmware/src/controller.h missing Q protocol comment block"
    q_comment = m_hdr.group(1)
    hdr_keys = re.findall(r"\(([a-z_]+)\)", q_comment)
    assert hdr_keys == wiring_keys, (
        f"firmware/src/controller.h Q comment fields {hdr_keys} != docs/wiring.md {wiring_keys}"
    )

    # 3. firmware/src/controller.cpp Q handler emits the exact same fields in the same order.
    cpp = (ROOT / "firmware" / "src" / "controller.cpp").read_text()
    m_cpp = re.search(r"cmd == 'Q'.*?(?=else if \(cmd == 'L')", cpp, re.S)
    assert m_cpp is not None, "firmware/src/controller.cpp missing Q handler"
    cpp_keys = list(dict.fromkeys(re.findall(r"\b([a-z_]+)=", m_cpp.group(0))))
    assert cpp_keys == wiring_keys, (
        f"firmware/src/controller.cpp Q fields {cpp_keys} != docs/wiring.md {wiring_keys}"
    )


def test_command_line_limit_matches_between_controller_sim_and_wiring():  # Council R19, OPUS-R19-2
    """firmware/src/controller.h, firmware/src/controller.cpp, app/sim.py, and docs/wiring.md must all
    agree on the < 512 byte (511 non-NUL bytes before '\\n') command-line cap, the 'ERR line too long'
    reply, and that an overlong line does not refresh the 100 ms link timer."""
    from app.sim import LINE_MAX_BYTES

    hdr = (ROOT / "firmware" / "src" / "controller.h").read_text()
    m_buf = re.search(r"\bchar\s+line_\[(\d+)\]\s*;", hdr)
    assert m_buf is not None, "firmware/src/controller.h missing char line_[N] buffer declaration"
    buf_bytes = int(m_buf.group(1))
    assert buf_bytes == LINE_MAX_BYTES, f"controller.h line_[{buf_bytes}] != app/sim.py LINE_MAX_BYTES={LINE_MAX_BYTES}"

    cpp = (ROOT / "firmware" / "src" / "controller.cpp").read_text()
    sim_src = (ROOT / "app" / "sim.py").read_text()
    assert '"ERR line too long"' in cpp and '"ERR line too long"' in sim_src

    commands_section = DOCS["wiring"].split("## Commands", 1)[1]
    assert f"< {LINE_MAX_BYTES}" in commands_section, "docs/wiring.md Commands missing '< 512' byte cap"
    assert f"{LINE_MAX_BYTES - 1}" in commands_section, "docs/wiring.md Commands missing '511' max byte count"
    assert "`ERR line too long`" in commands_section, "docs/wiring.md Commands missing 'ERR line too long'"
    assert f"does not refresh the {P.LINK_TIMEOUT_MS} ms link timer" in commands_section, (
        "docs/wiring.md Commands must state that an overlong line does not refresh the 100 ms link timer"
    )


def test_usb_pulled_bench_gate_and_info_homed_cli_parity(tmp_path, capsys):  # Council R20, OPUS-R20-1
    """docs/calibration.md's USB-pulled bench gate expects 'homed': '0', so it must explicitly tell the
    operator to run `info` without `--home` (and qualify section 1's standing `--home` instruction), matching
    actual `app.main info --sim` ('homed': '0') vs `info --sim --home FILE` ('homed': '1') and docs/safety.md S5."""
    import json

    import app.main as cli
    from app.link import HOME_COUNTS

    cal = DOCS["calibration"]
    safety_s5 = DOCS["safety"].split("## S5.", 1)[1]
    usb_row = next(line for line in cal.splitlines() if line.startswith("| USB pulled"))
    assert "'reason': 'boot'" in usb_row and "'homed': '0'" in usb_row
    assert "without `--home`" in usb_row, f"USB-pulled gate must specify without `--home`: {usb_row!r}"
    assert "except where a check below says otherwise" in cal
    assert "info --home home.json" in safety_s5 and "'homed': '1'" in safety_s5

    # Verify CLI behavior matches both docs/calibration.md:54 (without --home -> homed=0) and docs/safety.md:67 (with --home -> homed=1).
    assert cli.main(["info", "--sim"]) == 0
    out_no_home = capsys.readouterr().out
    assert "'reason': 'boot'" in out_no_home and "'homed': '0'" in out_no_home, out_no_home

    home_file = tmp_path / "home.json"
    home_file.write_text(json.dumps([HOME_COUNTS] * len(P.JOINTS)))
    assert cli.main(["info", "--sim", "--home", str(home_file)]) == 0
    out_with_home = capsys.readouterr().out
    assert "'reason': 'boot'" in out_with_home and "'homed': '1'" in out_with_home, out_with_home


def test_carbon_r25_4_hardware_hold_examples_require_home_and_w4_order(tmp_path, monkeypatch, capsys):
    """CARBON-R25-4: Every hardware `hold JOINT=mA` command in README.md and docs/*.md must include `--home` and
    `--port`, and docs/wiring.md step W4 must state the bench sequence (Servo bus -> firmware -> calibration section 1
    -> hold thumb_ip=5000 --seconds 30 --home home.json --port PORT, near home below +73 deg, ~155 mA)."""
    import functools
    import json
    import types

    import app.main as cli
    from app.link import HOME_COUNTS, ManualClock, SerialLink, SimLink
    from app.sim import SimGlove

    hold_examples: list[tuple[str, str]] = []
    for name, text in [("README.md", README), *((f"docs/{k}.md", v) for k, v in DOCS.items())]:
        for cmd in re.findall(r"`([^`]*\bhold\s+[a-z_]+=[+-]?\d+(?:\.\d+)?[^`]*)`", text):
            if "--sim" not in cmd:
                hold_examples.append((name, cmd))
                assert "--home" in cmd, f"{name} hardware hold example missing --home: {cmd!r}"
                assert "--port" in cmd, f"{name} hardware hold example missing --port: {cmd!r}"
    assert len(hold_examples) >= 3, f"expected >= 3 hardware hold examples across docs, got {hold_examples!r}"

    w4_row = next(line for line in DOCS["wiring"].splitlines() if line.startswith("| W4 |"))
    assert "## Servo bus" in w4_row
    assert "docs/calibration.md" in w4_row and "section 1" in w4_row
    assert "uv run python -m app.main hold thumb_ip=5000 --seconds 30 --home home.json --port PORT" in w4_row
    thumb_ip = next(j for j in P.JOINTS if j.name == "thumb_ip")
    assert f"+{thumb_ip.hi:.0f} deg" in w4_row
    assert f"{P.WORN_CURRENT_CAP_MA} mA" in w4_row

    # Verify CLI rejects bare hardware hold without --home (exit 2) and runs W4's exact command shape with --home.
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["hold", "thumb_ip=5000", "--port", "/dev/fake"])
    assert exc_info.value.code == 2

    # CARBON-R30-1: drive `hold --seconds 0.03` on a deterministic ManualClock (zero OS sleep-wakeup flake).
    home_file = tmp_path / "home.json"
    home_file.write_text(json.dumps([HOME_COUNTS] * len(P.JOINTS)))
    clock = ManualClock(5_000_000_000)
    sg = SimGlove(None)
    inner = SimLink(sg, clock)
    sleeps = [0]

    def _fake_sleep(s: float) -> None:
        sleeps[0] += 1
        clock.advance_ms(max(s, 0.001) * 1000)
        inner.poll()

    class _FakeSer(SerialLink):
        def __init__(self, *_a, **_kw) -> None:
            pass

        def request(self, line: str, timeout_s=None) -> str:
            return inner.request(line, timeout_s=timeout_s)

        def close(self) -> None:
            inner.close()

    monkeypatch.setattr(cli, "SerialLink", _FakeSer)
    monkeypatch.setattr(cli, "GloveClient", functools.partial(cli.GloveClient, clock=clock))
    monkeypatch.setattr(
        cli,
        "time",
        types.SimpleNamespace(monotonic=lambda: clock() / 1e9, monotonic_ns=clock, sleep=_fake_sleep),
    )
    assert cli.main(["hold", "thumb_ip=5000", "--seconds", "0.03", "--home", str(home_file), "--port", "/dev/fake"]) == 0
    assert sleeps[0] == 3
    out = capsys.readouterr().out
    assert f"thumb_ip: {P.WORN_CURRENT_CAP_MA} mA measured at the end" in out, out


def test_teleop_start_home_tolerance_matches_docs():  # Council R33/R34/R35, OPUS-R32-1, OPUS-R33-2, NEON-R34-1, OPUS-R34-2
    """app/teleop.py START_HOME_TOL_DEG (15 deg), app/mapping.py MATRIX commanded-pose bounds, and
    HAND1_EST_DEG_PER_S joint speed ranges must match docs/safety.md S5 and README.md, and both docs
    must warn to keep clear of all hand1 joints (no false snap bound)."""
    import numpy as np

    from app.link import ENABLE_TIMEOUT_S
    from app.mapping import HAND1_NAMES, MAP, MATRIX
    from app.teleop import HAND1_EST_DEG_PER_S, START_HOME_TOL_DEG

    assert START_HOME_TOL_DEG == 15.0
    row_bounds = {h: float(np.sum(np.abs(row)) * START_HOME_TOL_DEG) for h, row in zip(HAND1_NAMES, MATRIX)}
    pinky_abd_bound = row_bounds["pinky_mcp_abd"]
    thumb_mcp_bound = row_bounds["thumb_mcp_flex"]
    assert pinky_abd_bound == pytest.approx(20.0)
    assert max(row_bounds.values()) == pytest.approx(pinky_abd_bound)
    assert thumb_mcp_bound == pytest.approx(16.0)

    all_speed_lo, all_speed_hi = round(min(HAND1_EST_DEG_PER_S.values())), round(max(HAND1_EST_DEG_PER_S.values()))
    driven_speeds = [HAND1_EST_DEG_PER_S[h] for h, src in MAP.items() if src]
    wrist_speeds = [HAND1_EST_DEG_PER_S[h] for h, src in MAP.items() if not src]
    driven_lo, driven_hi = round(min(driven_speeds)), round(max(driven_speeds))
    wrist_lo, wrist_hi = round(min(wrist_speeds)), round(max(wrist_speeds))
    assert (all_speed_lo, all_speed_hi) == (114, 1285)
    assert (driven_lo, driven_hi) == (458, 1285)
    assert (wrist_lo, wrist_hi) == (114, 365)
    all_range = f"{all_speed_lo}–{all_speed_hi} deg/s"
    driven_range = f"{driven_lo}–{driven_hi} deg/s"
    wrist_range = f"{wrist_lo}–{wrist_hi} deg/s"

    safety_s5 = DOCS["safety"].split("## S5.", 1)[1]
    s5_pm = re.search(r"`K\.HAND_HOME`\s*±\s*(\d+(?:\.\d+)?)\s*deg", safety_s5)
    s5_pinky = re.search(r"up to\s*(\d+(?:\.\d+)?)\s*deg on pinky abduction", safety_s5)
    s5_thumb = re.search(r"up to\s*(\d+(?:\.\d+)?)\s*deg on thumb MCP", safety_s5)
    assert s5_pm is not None and float(s5_pm.group(1)) == START_HOME_TOL_DEG, safety_s5
    assert s5_pinky is not None and float(s5_pinky.group(1)) == pytest.approx(pinky_abd_bound), safety_s5
    assert s5_thumb is not None and float(s5_thumb.group(1)) == pytest.approx(thumb_mcp_bound), safety_s5
    assert not re.search(r"bounds finger snaps to", safety_s5, re.I), safety_s5
    assert "clear of `hand1`'s thumb" not in safety_s5.lower(), safety_s5
    s5_l = safety_s5.lower()
    assert "cannot know where unpowered or limp joints" in s5_l, safety_s5
    for part in ("every finger", "the thumb", "the wrist", "forearm roll"):
        assert part in s5_l, (part, safety_s5)
    for speed_str in (all_range, driven_range, wrist_range):
        assert speed_str in safety_s5, (speed_str, safety_s5)

    rm_more = re.search(r"more than\s*(\d+(?:\.\d+)?)\s*deg from\s*`K\.HAND_HOME`", README)
    rm_pinky = re.search(r"up to\s*(\d+(?:\.\d+)?)\s*deg on pinky abduction", README)
    rm_thumb = re.search(r"up to\s*(\d+(?:\.\d+)?)\s*deg on thumb MCP", README)
    assert rm_more is not None and float(rm_more.group(1)) == START_HOME_TOL_DEG, README
    assert rm_pinky is not None and float(rm_pinky.group(1)) == pytest.approx(pinky_abd_bound), README
    assert rm_thumb is not None and float(rm_thumb.group(1)) == pytest.approx(thumb_mcp_bound), README
    assert not re.search(r"bounds finger snaps to", README, re.I), README
    rm_teleop = next(line for line in README.splitlines() if "Open-hand teleop start:" in line)
    rm_teleop_l = rm_teleop.lower()
    assert "cannot know where unpowered or limp joints" in rm_teleop_l, rm_teleop
    for part in ("every finger", "the thumb", "the wrist", "forearm roll"):
        assert part in rm_teleop_l, (part, rm_teleop)
    for speed_str in (all_range, driven_range, wrist_range):
        assert speed_str in rm_teleop, (speed_str, rm_teleop)

    # OPUS-R34-1 / OPUS-R38-1: docs/calibration.md and README.md must state app.link.ENABLE_TIMEOUT_S (4.5 s), never stale 2.0 s or 3.5 s.
    enable_s = f"{ENABLE_TIMEOUT_S:g} s `ENABLE_TIMEOUT_S`"
    assert enable_s in DOCS["calibration"], DOCS["calibration"]
    assert enable_s in README, README
    assert "2.0 s `ENABLE_TIMEOUT_S`" not in DOCS["calibration"]
    assert "3.5 s `ENABLE_TIMEOUT_S`" not in DOCS["calibration"]
    assert "3.5 s `ENABLE_TIMEOUT_S`" not in README

    # NEON-R38-3: README Layout table must list app/io_utils.py alongside the other app/ modules.
    app_row = next(line for line in README.splitlines() if line.startswith("| `app/` |"))
    assert "`io_utils.py`" in app_row, app_row


def test_decisions_a3_arm_servo_counts_match_mapping():  # Council R34, OPUS-R33-3
    """docs/decisions.md A3 must match app/mapping.py _ARM_BLOCKS (3 currents per finger arm, 4 on the thumb)
    and cite app/mapping.servo_currents."""
    from app.mapping import _ARM_BLOCKS

    finger_counts = [blk.stop - blk.start for blk in _ARM_BLOCKS[:-1]]
    thumb_count = _ARM_BLOCKS[-1].stop - _ARM_BLOCKS[-1].start
    assert len(finger_counts) == len(P.FINGERS) == 3 and set(finger_counts) == {3}
    assert thumb_count == 4

    a3_line = next(line for line in DOCS["decisions"].splitlines() if line.startswith("| A3 |"))
    assert "each arm's three currents" not in a3_line.lower(), a3_line
    assert "three per finger arm, four on the thumb" in a3_line.lower(), a3_line
    assert "`app/mapping.servo_currents`" in a3_line, a3_line


def test_between_sizes_fist_overshoot_docs_match_code():  # Council R43-R44, OPUS-R42-2, OPUS-R43-2
    """README.md, docs/calibration.md, and docs/decisions.md A5 must match app/mapping.py MAX_PHALANX_OVERSHOOT_MM
    and accurately report the computed MCP error bands (~4-8 deg low on closing between-sizes rows, ~6.5-11 deg low
    on over-model tight-fist rows) and Runner.observe/record/teleop/info overshoot behavior."""
    import dataclasses

    from app.mapping import MAX_PHALANX_OVERSHOOT_MM, hand_angles_with_overshoot

    mm_tag = f"{MAX_PHALANX_OVERSHOOT_MM:.1f} mm"
    assert mm_tag in README and "decisions A5" in README
    assert "reads PIP about 20 deg wrong in a fist with either" not in README
    assert "MCP and abduction stay within a few degrees" not in README
    assert "~4–8 deg low" in README and "~6.5–11 deg low" in README and "`Runner.observe`" in README
    assert mm_tag in DOCS["calibration"] and "decisions A5" in DOCS["calibration"]
    assert "~4–8 deg low" in DOCS["calibration"] and "~6.5–11 deg low" in DOCS["calibration"]
    a5_line = next(line for line in DOCS["decisions"].splitlines() if line.startswith("| A5 |"))
    assert f"MAX_PHALANX_OVERSHOOT_MM = {MAX_PHALANX_OVERSHOOT_MM:.1f}" in a5_line
    assert "hand_angles_with_overshoot" in a5_line
    assert "valid MCP/abduction" not in a5_line
    assert "~4–8 deg low" in a5_line and "~6.5–11 deg low" in a5_line and "`Runner.observe`" in a5_line

    # Pin the documented MCP error bands against computed kinematics for a 45 mm index wearer in size M.
    M = P.HANDS["M"]
    wearer_45 = dataclasses.replace(M, lengths={**M.lengths, "index": (45.0, *M.lengths["index"][1:])})
    valid_errs = []
    ov_errs = []
    for pip in (80.0, 90.0, 95.0, 100.0):
        s = K.servo_angles(wearer_45, K.full({"index_mcp": 90.0, "index_pip": pip}))
        q, ov = hand_angles_with_overshoot(M, s)
        err = 90.0 - q["index_mcp"]  # positive = reads low
        if ov:
            ov_errs.append(err)
        else:
            valid_errs.append(err)
    assert valid_errs and all(3.5 <= e <= 8.5 for e in valid_errs), valid_errs
    assert ov_errs and all(6.5 <= e <= 11.0 for e in ov_errs), ov_errs
