"""The documents say what the code does (docs/spec.md deliverables): every guide exists, every decision the
code cites is recorded, and the numbers a builder or wearer acts on match cad/parameters.py and the BOM."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from bom import total as T
from cad import check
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
    """The servo horn screws pass through the part into the horn; washers (and finger carriage's open 1.2 mm
    recessed seat + BOM-purchased M2x4 pan-head self-tapping plastic screws + ISO 7092 Ø4.5 mm narrow washers,
    OPUS-R12-5, OPUS-R13-1, NEON-R13-2, CARBON-R13-1) keep every screw safely inside the 3.0 mm horn without touching
    the servo case or cross-threading metric machine screws into coarse plastic horn threads."""
    for screw_len, thickness, washers in (
        (P.CARRIAGE_HORN_SCREW_LEN, P.CARRIAGE_SCREW_SEAT_T, 1),
        (6.0, P.PLATE_LINK_T, 2),
        (6.0, P.CRANK_T, 1),
        (6.0, P.THUMB_BED_T, 1),
    ):
        into_horn = screw_len - thickness - washers * 0.3
        assert 2.5 <= into_horn <= P.XL330.horn_t - 0.1, (screw_len, thickness, washers, into_horn)
    a = DOCS["assembly"]
    step0 = a.split("## 0. Measure the bought parts", 1)[1].split("## 1.", 1)[0]
    assert "CARRIAGE_HORN_SCREW_LEN" in step0 and "CARRIAGE_WASHER_OD" in step0
    assert "M2x4" in step0 and "self-tapping" in step0.lower() and "ISO 7092" in step0
    assert "pre-form horn threads" not in a.lower() and "pre-form the plastic horn threads" not in a.lower()
    assert "M2x4 socket-head" not in a and "M2x4 SHCS" not in a
    assert "two M2 flat washers (0.3 mm each) under each head" in a
    assert a.count("one M2 flat washer (0.3 mm) under each head") >= 1 and "washer as in step 4" in a
    assert "1.2 mm recessed seat" in a and "M2x4" in a and "pan-head self-tapping" in a and "ISO 7092" in a
    assert f"one washer under each head as in step 4: its bed is {P.THUMB_BED_T:g} mm thick" in a
    # OPUS-R14-3: cad/check.py docstrings must not pair finger carriages with DIN 125 washers
    from cad import check
    hs_doc = check.Scene.horn_screw_barrel_gaps.__doc__ or ""
    assert "horn screw heads + DIN 125 washers" not in hs_doc
    assert "ISO 7092" in hs_doc and "DIN 433" in hs_doc and "4.5 mm" in hs_doc


def test_k4_and_s3_document_horn_only_exemption_and_own_servo_case_sweep():
    """OPUS-R15-2 / OPUS-R16-1: docs/decisions.md K4 and docs/safety.md S3 accurately state that ONLY the servo
    horn is exempt for a horn-bolted part, while its own XL330 plastic case body is swept across full P.JOINTS
    with a 0.50 mm floor, and pin the quoted live worst-case clearance, worst carriages, and worst angle directly
    against Scene.own_servo_case_gaps()."""
    k4_line = next(line for line in DOCS["decisions"].splitlines() if line.startswith("| K4 |"))
    s3_clash = next(line for line in DOCS["safety"].splitlines() if line.startswith("- Clash:"))
    floor_str = f"{check.OWN_SERVO_CASE_MIN_CLEARANCE:.2f} mm"
    gaps_by_size = {size: check.Scene(size).own_servo_case_gaps() for size in P.SIZES}
    live_min = min(g for gaps in gaps_by_size.values() for g, _ in gaps.values())
    live_min_str = f"{live_min:.3f}"
    worst_entries = [
        (part, ang)
        for gaps in gaps_by_size.values()
        for (part, _), (g, ang) in gaps.items()
        if g <= live_min + 1e-4
    ]
    worst_parts = {part for part, _ in worst_entries}
    worst_abs_angles = {round(abs(ang)) for _, ang in worst_entries}
    assert len(worst_abs_angles) == 1, worst_entries
    worst_deg = next(iter(worst_abs_angles))
    assert any(ang > 0 for _, ang in worst_entries) and any(ang < 0 for _, ang in worst_entries), worst_entries
    for label, text in (("decisions.md K4", k4_line), ("safety.md S3", s3_clash)):
        assert "ONLY the servo horn is exempt" in text, label
        assert "own XL330 plastic case body" in text, label
        assert "own_servo_case_gaps" in text, label
        assert "P.JOINTS" in text, label
        m_floor = re.search(
            r"with a `(\d+\.\d{2}) mm` minimum clearance floor \(`OWN_SERVO_CASE_MIN_CLEARANCE`;",
            text,
        )
        assert m_floor is not None and m_floor.group(1) == f"{check.OWN_SERVO_CASE_MIN_CLEARANCE:.2f}", (label, floor_str, text)
        assert f"{live_min_str} mm" in text, (label, live_min_str, text)
        m = re.search(
            r"live worst case `(\d+\.\d{3}) mm` on `([a-z]+)`/`([a-z]+)` carriage at `±(\d+) deg`",
            text,
        )
        assert m is not None, (label, text)
        assert m.group(1) == live_min_str, (label, m.group(1), live_min_str, live_min)
        assert {f"{m.group(2)}_carriage", f"{m.group(3)}_carriage"} == worst_parts, (label, m.groups(), worst_parts)
        assert int(m.group(4)) == worst_deg, (label, m.group(4), worst_deg)
        assert "unless a part bolts directly to a servo horn or seats on a ball stud" not in text, label
        assert "except where a part bolts directly to a servo horn or seats on a ball stud" not in text, label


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
        lb = abs(K.RODS[f, "B"].home - 90.0)
        lc = abs(90.0 - K.RODS[f, "C"].home)
        assert f"{lb:.1f} deg" in a and f"{lc:.1f} deg" in a
    lean_dir_b = "forward" if K.RODS["index", "B"].home < 90.0 else "back"
    assert f"front-row cranks lean {abs(K.RODS['index', 'B'].home - 90.0):.1f} deg (middle {abs(K.RODS['middle', 'B'].home - 90.0):.1f} deg) {lean_dir_b}" in a
    all_leans = [abs(r.home - 90.0) for r in K.RODS.values()]
    assert f"cranks lean {min(all_leans):.1f} to {max(all_leans):.1f} deg off upright" in DOCS["decisions"]
    elbows = [K.point(K.arm_frames(K.ARMS[f], *K.HOME_ARM[f])["link1"], 0, 0, P.LINK1) for f in P.FINGERS]
    el_y = [float(p[1] - P.SERVO_Y) for p in elbows]
    el_z = [float(p[2] - P.PLATE_Z[1]) for p in elbows]
    assert f"The elbows then stand {round(min(el_y))} to {round(max(el_y))} mm above the plate and {round(min(el_z))} to {round(max(el_z))} mm ahead of its edge." in a
    for nominal in ("shaft_from_end", "horn_pcd", "BALL_LINK_D"):
        assert nominal in a
    # CARBON-R17-3 / OPUS-R17-1: pin deck PLATE_Z length, THUMB_ELBOW_TIE_Z, and Step-0 verified sfe window in docs
    plate_w = P.PLATE_X[1] - P.PLATE_X[0]
    plate_len = P.PLATE_Z[1] - P.PLATE_Z[0]
    m_plate_asm = re.search(r"Front middle-abd rim sits flush on plate \(`(\d+(?:\.\d+)?) mm`\)", a)
    assert m_plate_asm is not None and float(m_plate_asm.group(1)) == pytest.approx(plate_len, abs=1e-9), (m_plate_asm, plate_len)
    m_plate_dec = re.search(r"A (\d+(?:\.\d+)?) x (\d+(?:\.\d+)?) x (\d+(?:\.\d+)?) mm plate", DOCS["decisions"])
    assert m_plate_dec is not None, "decisions.md M4 missing deck plate dimensions"
    assert float(m_plate_dec.group(1)) == pytest.approx(plate_w, abs=1e-9)
    assert float(m_plate_dec.group(2)) == pytest.approx(plate_len, abs=1e-9)
    assert float(m_plate_dec.group(3)) == pytest.approx(P.PLATE_T, abs=1e-9)
    m_ties = re.search(r"inside the servo's body span \(`Z = (\d+\.\d+)` and `(\d+\.\d+) mm`, clear of the horn", a)
    assert m_ties is not None, "assembly.md missing THUMB_ELBOW_TIE_Z coordinates"
    assert (float(m_ties.group(1)), float(m_ties.group(2))) == pytest.approx(P.THUMB_ELBOW_TIE_Z, abs=1e-9), (m_ties.groups(), P.THUMB_ELBOW_TIE_Z)
    step0 = a.split("## 0. Measure the bought parts", 1)[1].split("## 1.", 1)[0]
    # OPUS-R18-1 / OPUS-R18-2 / NEON-R18-1 / CARBON-R18-1: pin BOTH Step-0 verified windows and EVERY caveat threshold
    # directly from cad/parameters.py constants (zero hardcoded duplicate literals; kills D7/D8/D9/D16 doc mutants).
    sfe_lo, sfe_hi = P.SFE_VERIFIED_WINDOW
    sfe_nom = P.SFE_NOMINAL
    pm, pl = P.PINCH_MIN_CLEARANCE_MM["M"], P.PINCH_MIN_CLEARANCE_MM["L"]
    rb = P.RING_ROD_B_BARREL_MIN_CLEARANCE_MM
    m_sfe_row = re.search(
        r"\|\s*`XL330\.shaft_from_end`\s*\|\s*(\d+\.\d+) mm \(verified window `\[(\d+\.\d+), (\d+\.\d+)\] mm`\)\s*\|([^\n]+)\|",
        step0,
    )
    assert m_sfe_row is not None, step0
    assert float(m_sfe_row.group(1)) == pytest.approx(sfe_nom, abs=1e-9)
    assert (float(m_sfe_row.group(2)), float(m_sfe_row.group(3))) == pytest.approx((sfe_lo, sfe_hi), abs=1e-9)
    sfe_desc = m_sfe_row.group(4)
    assert f"adapt automatically across `[{sfe_lo:.1f}, {sfe_hi:.1f}] mm` with fixed `RACK_SHAFT_Y = {P.RACK_SHAFT_Y:.1f} mm`" in sfe_desc
    assert f"dividing wall `>= MIN_WALL = {P.MIN_WALL:.1f} mm`" in sfe_desc
    assert f"`ring_rod_B` barrel `>= {rb:.2f} mm` and crank ball `>= {P.ROD_CLEARANCE:.2f} mm` `>= ROD_CLEARANCE`" in sfe_desc
    assert f"`servo_thumb_ip` wearer pinch `>= {pm:.2f} mm` M / `>= {pl:.2f} mm` L with `> {P.PINCH_CLEARANCE:.1f} mm` raw-lip clearance" in sfe_desc
    assert f"printed exact baseline clearances in the docs are at nominal `{sfe_nom:.1f} mm`" in sfe_desc
    assert f"`< {sfe_lo:.1f} mm` thins `deck`'s `index_B`/`thumb_yaw` wall below `MIN_WALL = {P.MIN_WALL:.1f} mm`" in sfe_desc
    assert (
        f"`> {sfe_hi:.1f} mm` pushes `ring_rod_B` below `ROD_CLEARANCE = {P.ROD_CLEARANCE:.1f} mm` "
        f"and shrinks opposing-fingertip `servo_thumb_ip` pinch below the `{pm:.2f}`/`{pl:.2f} mm` baseline"
    ) in sfe_desc
    # Pin Step-0 BALL_STANDOFF global & local thumb_swivel/thumb_saddle verified windows from cad/parameters.py
    bs_nom = P.BALL_STANDOFF_NOMINAL
    bs_lo, bs_hi = P.BALL_STANDOFF_VERIFIED_WINDOW
    sw_lo, sw_hi = P.THUMB_SWIVEL_BALL_STANDOFF_WINDOW
    m_bs_row = re.search(
        r"\|\s*`BALL_LINK_D`, `BALL_LINK_STEM_LEN`, `BALL_STANDOFF`\s*\|\s*7 mm, 12\.5 mm, (\d+\.\d+) mm \(verified window `\[(\d+\.\d+), (\d+\.\d+)\] mm`\)\s*\|([^\n]+)\|",
        step0,
    )
    assert m_bs_row is not None, step0
    assert float(m_bs_row.group(1)) == pytest.approx(bs_nom, abs=1e-9)
    assert (float(m_bs_row.group(2)), float(m_bs_row.group(3))) == pytest.approx((bs_lo, bs_hi), abs=1e-9)
    bs_desc = m_bs_row.group(4)
    assert f"verified across `[{bs_lo:.2f}, {bs_hi:.1f}] mm` on the current rack and finger saddles" in bs_desc
    assert f"`< {bs_lo:.2f} mm` blocks straight `+Z` Axis-1 Ø5.0 mm washer insertion on `thumb_swivel`" in bs_desc
    assert f"`> {bs_hi:.1f} mm` causes opposing rack crank-ball overlap until `RACK` X spacing is widened (`GLOVE1-CAD-4`) and pushes `saddle_M`'s fin past `r_ring - 1.5`" in bs_desc
    assert (
        f"locally `thumb_swivel` + `thumb_saddle`'s parametric relief notch clears Axis-1 washer insertion, "
        f"`>= 0.15 mm` 360° B-Rep swivel gap, `>= MIN_WALL` tie-slot wall, and `>= {P.PINCH_CLEARANCE:.1f} mm` hand pinch across `[{sw_lo:.2f}, {sw_hi:.1f}] mm`"
    ) in bs_desc
    assert "below `2.85 mm` re-check `P.JOINTS` / `firmware/config.h`" in bs_desc


def test_docs_match_live_joint_torques_box_limits_stresses_and_envelopes():
    """NEON-R4-4 / CARBON-R4-3: pin all six previously drifted numerical families dynamically to live CAD/kinematics
    so future geometry edits can never silently desync docs/safety.md, docs/decisions.md, docs/calibration.md, or README.md."""
    import itertools
    import math
    import numpy as np
    from cad import parts
    from tests.test_cad import all_poses, finger_poses, force_matrix, thumb_poses

    # 1. Wearer joint torque upper bounds at worn cap (rounded UP to 0.01 N.m so safety.md never understates)
    mx = {"abd": 0.0, "mcp": 0.0, "pip": 0.0, "thumb": 0.0}
    for h in P.HANDS.values():
        for q in all_poses():
            r = np.sum(np.abs(K.jacobian(h, q)), axis=0) * P.WORN_TORQUE_CAP_NM
            for i, n in enumerate(K.HAND_NAMES):
                k = "thumb" if n.startswith("thumb_") else n.rsplit("_", 1)[1]
                mx[k] = max(mx[k], float(r[i]))
    c_abd = math.ceil(mx["abd"] * 100) / 100
    c_mp = math.ceil(max(mx["mcp"], mx["pip"]) * 100) / 100
    c_th = math.ceil(mx["thumb"] * 100) / 100
    assert (
        f"at most {c_abd:.2f} N·m (abduction), {c_mp:.2f} N·m (MCP and PIP) and {c_th:.2f} N·m (thumb)"
        in DOCS["safety"]
    ), (mx, c_abd, c_mp, c_th)

    # 2. Per-servo box-limit coupled excursions (BOTH min and max: hyperextension, hyperflexion, hyper-abduction)
    #    on the physical elbow = +1 (fold > 0) branch (OPUS-R5-2, OPUS-R6-3, Deep CAD Math CRIT-1, OPUS-R9-1):
    #    compute exact analytic floors/ceilings + dense+refined (Nelder-Mead) extremes for abd, mcp, and pip on M & L
    #    inside P.JOINTS, then assert safety.md and decisions.md state BOTH ends accurately.
    from scipy.optimize import least_squares, minimize

    pip_floor = P.SADDLE_ETA_DEG - 180.0
    pip_ceil = P.SADDLE_ETA_DEG
    min_pip, max_pip = 0.0, 0.0
    min_abd, max_abd = 0.0, 0.0
    min_mcp_by_size: dict[str, float] = {}
    max_mcp_by_size: dict[str, float] = {}
    mcp_ceil_by_size: dict[str, float] = {}
    home = {j.name: 0.0 for j in P.JOINTS}
    for sz, h in P.HANDS.items():
        min_mcp_sz, max_mcp_sz = 0.0, 0.0
        min_l1 = min(h.lengths[f][0] for f in P.FINGERS)
        mcp_ceil_by_size[sz] = 90.0 + math.degrees(math.asin(P.SADDLE_RHO / min_l1))
        for f in P.FINGERS:
            ja = next(j for j in P.JOINTS if j.name == f"{f}_abd")
            jm = next(j for j in P.JOINTS if j.name == f"{f}_mcp")
            jp = next(j for j in P.JOINTS if j.name == f"{f}_pip")
            bnds = ((ja.lo, ja.hi), (jm.lo, jm.hi), (jp.lo, jp.hi))
            abds, pips, mcps = [], [], []
            for sa in np.linspace(ja.lo, ja.hi, 11):
                for sm in np.linspace(jm.lo, jm.hi, 49):
                    for sp in np.linspace(jp.lo, jp.hi, 49):
                        try:
                            q = K.hand_angles(h, {**home, ja.name: float(sa), jm.name: float(sm), jp.name: float(sp)})
                        except K.Unreachable:
                            continue
                        pt = (float(sa), float(sm), float(sp))
                        abds.append((q[f"{f}_abd"], pt))
                        pips.append((q[f"{f}_pip"], pt))
                        mcps.append((q[f"{f}_mcp"], pt))
            # NEON-R10-2: direct 1D scan & 36-step boundary bisection along the (sm=jm.hi, sp=jp.hi) fold -> 0+ ridge
            # where Nelder-Mead stalls on the discontinuous 1e6 cliff (captures -49.105 deg M / -48.445 deg L on index)
            sas_ridge = np.linspace(ja.lo, ja.hi, 351)
            reach_ridge = []
            for sa in sas_ridge:
                try:
                    q_r = K.hand_angles(h, {**home, ja.name: float(sa), jm.name: jm.hi, jp.name: jp.hi})
                    reach_ridge.append((True, float(sa), q_r[f"{f}_mcp"]))
                    mcps.append((q_r[f"{f}_mcp"], (float(sa), jm.hi, jp.hi)))
                except K.Unreachable:
                    reach_ridge.append((False, float(sa), 999.0))
            for i in range(len(reach_ridge) - 1):
                if reach_ridge[i][0] != reach_ridge[i + 1][0]:
                    r_ok = reach_ridge[i][1] if reach_ridge[i][0] else reach_ridge[i + 1][1]
                    r_bad = reach_ridge[i + 1][1] if reach_ridge[i][0] else reach_ridge[i][1]
                    for _ in range(36):
                        mid = 0.5 * (r_ok + r_bad)
                        try:
                            q_r = K.hand_angles(h, {**home, ja.name: mid, jm.name: jm.hi, jp.name: jp.hi})
                            r_ok = mid
                            mcps.append((q_r[f"{f}_mcp"], (r_ok, jm.hi, jp.hi)))
                        except K.Unreachable:
                            r_bad = mid
            abds.sort(key=lambda t: t[0])
            pips.sort(key=lambda t: t[0])
            mcps.sort(key=lambda t: t[0])
            for seeds, key, sign in (
                (abds[:6], "abd", 1), (abds[-6:], "abd", -1),
                (pips[:6], "pip", 1), (pips[-6:], "pip", -1),
                (mcps[:6], "mcp", 1), (mcps[-6:], "mcp", -1),
            ):
                def _obj(x, _key=key, _sign=sign, _h=h, _f=f, _ja=ja, _jm=jm, _jp=jp, _bnds=bnds):
                    xc = [min(max(float(x[i]), _bnds[i][0]), _bnds[i][1]) for i in range(3)]
                    try:
                        return _sign * K.hand_angles(_h, {**home, _ja.name: xc[0], _jm.name: xc[1], _jp.name: xc[2]})[f"{_f}_{_key}"]
                    except K.Unreachable:
                        return 1e6

                for v0, x0 in seeds:
                    res = minimize(_obj, x0, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 1500})
                    v = sign * min(sign * v0, _obj(res.x))
                    if key == "abd":
                        min_abd = min(min_abd, v) if sign == 1 else min_abd
                        max_abd = max(max_abd, v) if sign == -1 else max_abd
                    elif key == "pip":
                        min_pip = min(min_pip, v) if sign == 1 else min_pip
                        max_pip = max(max_pip, v) if sign == -1 else max_pip
                    else:
                        min_mcp_sz = min(min_mcp_sz, v) if sign == 1 else min_mcp_sz
                        max_mcp_sz = max(max_mcp_sz, v) if sign == -1 else max_mcp_sz
        min_mcp_by_size[sz] = min_mcp_sz
        max_mcp_by_size[sz] = max_mcp_sz
    assert min_abd <= -89.95 and max_abd >= 89.95, (min_abd, max_abd)
    assert min_pip <= pip_floor + 0.05 and max_pip >= pip_ceil - 0.05, (min_pip, max_pip, pip_floor, pip_ceil)
    assert all(-55.0 <= v <= -45.0 for v in min_mcp_by_size.values()), min_mcp_by_size
    for sz in P.SIZES:
        assert max_mcp_by_size[sz] >= mcp_ceil_by_size[sz] - 0.05, (sz, max_mcp_by_size[sz], mcp_ceil_by_size[sz])
    true_pip_lo, true_pip_hi = min(min_pip, pip_floor), max(max_pip, pip_ceil)
    assert "corners of the servo box" not in DOCS["safety"], "extremes lie inside the servo box, not at its corners"
    assert "self-clash corners" not in DOCS["decisions"], "extremes lie inside the servo box, not at its corners"
    assert "-89.9 deg" not in DOCS["safety"] and "-89.99 deg" not in DOCS["safety"]
    assert "-89.9 deg" not in DOCS["decisions"] and "-89.99 deg" not in DOCS["decisions"]
    pat_finger_box = re.compile(
        r"`abd\s+±(\d+\.\d+)\s+deg`[^`]*`p\[2\] -> 0\+`[^`]*"
        r"`PIP\s+(-?\d+\.\d+)\s+to\s+\+?(\d+\.\d+)\s+deg`[^`]*`SADDLE_ETA_DEG - 180 deg`[^`]*`SADDLE_ETA_DEG`[^`]*"
        r"`MCP\s+(-?\d+\.\d+)\s+to\s+\+?(\d+\.\d+)\s+deg`\s+M\s*/\s*`(-?\d+\.\d+)\s+to\s+\+?(\d+\.\d+)\s+deg`\s+L"
    )
    for label, text in (("safety.md", DOCS["safety"]), ("decisions.md", DOCS["decisions"])):
        mf = pat_finger_box.search(text)
        assert mf, f"{label} must state BOTH min and max coupled finger abd, PIP, and MCP box bounds (OPUS-R9-1)"
        doc_abd, doc_pip_lo, doc_pip_hi, doc_mcp_m_lo, doc_mcp_m_hi, doc_mcp_l_lo, doc_mcp_l_hi = (
            float(mf.group(i)) for i in range(1, 8)
        )
        assert 89.95 <= doc_abd <= 90.05, (label, "abd", doc_abd)
        assert true_pip_lo - 0.1 <= doc_pip_lo <= true_pip_lo + 0.05, (label, "PIP lo", doc_pip_lo, true_pip_lo)
        assert true_pip_hi - 0.05 <= doc_pip_hi <= true_pip_hi + 0.1, (label, "PIP hi", doc_pip_hi, true_pip_hi)
        assert min_mcp_by_size["M"] - 0.15 <= doc_mcp_m_lo <= min_mcp_by_size["M"], (label, "MCP M lo", doc_mcp_m_lo, min_mcp_by_size["M"])
        assert mcp_ceil_by_size["M"] - 0.05 <= doc_mcp_m_hi <= mcp_ceil_by_size["M"] + 0.15, (label, "MCP M hi", doc_mcp_m_hi, mcp_ceil_by_size["M"])
        assert min_mcp_by_size["L"] - 0.15 <= doc_mcp_l_lo <= min_mcp_by_size["L"], (label, "MCP L lo", doc_mcp_l_lo, min_mcp_by_size["L"])
        assert mcp_ceil_by_size["L"] - 0.05 <= doc_mcp_l_hi <= mcp_ceil_by_size["L"] + 0.15, (label, "MCP L hi", doc_mcp_l_hi, mcp_ceil_by_size["L"])

    # 2b. Coupled thumb servo-box excursions inside P.JOINTS (CARBON-R7-3, NEON-R7-4, OPUS-R9-1): compute exact
    #     analytic floors AND ceilings + continuous grid + Nelder-Mead + direct least_squares boundary witnesses on M & L!
    jy = next(j for j in P.JOINTS if j.name == "thumb_yaw")
    js = next(j for j in P.JOINTS if j.name == "thumb_shoulder")
    je = next(j for j in P.JOINTS if j.name == "thumb_elbow")
    tbnds = ((jy.lo, jy.hi), (js.lo, js.hi), (je.lo, je.hi))
    thumb_mcp_floor = P.THUMB_ETA_DEG - 180.0
    thumb_mcp_ceil = P.THUMB_ETA_DEG
    thumb_abd_ceil = 180.0 - P.THUMB_SPLAY0
    thumb_min_mcp: dict[str, float] = {}
    thumb_max_mcp: dict[str, float] = {}
    thumb_min_abd: dict[str, float] = {}
    thumb_max_abd: dict[str, float] = {}
    thumb_min_opp: dict[str, float] = {}
    thumb_max_opp: dict[str, float] = {}
    thumb_abd_floor: dict[str, float] = {}
    for sz, h in P.HANDS.items():
        l1_t = h.lengths["thumb"][0]
        bx_t = K.thumb_ball_x(h)
        cmc_pt = np.array(h.cmc)
        thumb_abd_floor[sz] = -(math.degrees(math.asin(P.THUMB_RHO / l1_t)) + P.THUMB_SPLAY0)
        mcps_t, abds_t, opps_t = [], [], []
        for sy in np.linspace(jy.lo, jy.hi, 17):
            for ss in np.linspace(js.lo, js.hi, 17):
                for se in np.linspace(je.lo, je.hi, 17):
                    try:
                        q = K.hand_angles(h, {**home, "thumb_yaw": float(sy), "thumb_shoulder": float(ss), "thumb_elbow": float(se)})
                    except K.Unreachable:
                        continue
                    pt = (float(sy), float(ss), float(se))
                    mcps_t.append((q["thumb_mcp"], pt))
                    abds_t.append((q["thumb_abd"], pt))
                    opps_t.append((q["thumb_opp"], pt))
        mcps_t.sort(key=lambda t: t[0])
        abds_t.sort(key=lambda t: t[0])
        opps_t.sort(key=lambda t: t[0])
        for key, sign, seeds, dst in (
            ("thumb_mcp", 1, mcps_t[:6], thumb_min_mcp),
            ("thumb_mcp", -1, mcps_t[-6:], thumb_max_mcp),
            ("thumb_abd", 1, abds_t[:6], thumb_min_abd),
            ("thumb_abd", -1, abds_t[-6:], thumb_max_abd),
            ("thumb_opp", 1, opps_t[:6], thumb_min_opp),
            ("thumb_opp", -1, opps_t[-6:], thumb_max_opp),
        ):
            def _tobj(x, _k=key, _s=sign, _h=h):
                xc = [min(max(float(x[i]), tbnds[i][0]), tbnds[i][1]) for i in range(3)]
                try:
                    return _s * K.hand_angles(_h, {**home, "thumb_yaw": xc[0], "thumb_shoulder": xc[1], "thumb_elbow": xc[2]})[_k]
                except K.Unreachable:
                    return 1e6

            best_v = seeds[0][0] if sign == 1 else seeds[-1][0]
            for v0, x0 in seeds:
                res = minimize(_tobj, x0, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 2500})
                v = sign * min(sign * v0, _tobj(res.x))
                best_v = min(best_v, v) if sign == 1 else max(best_v, v)
            dst[sz] = best_v
        # Direct boundary solves on radial -> 0+:
        # (a) thumb_abd floor at pz = +sqrt(l1^2 - rho^2); (b) thumb_abd ceiling at pz = -(l1 - rho);
        # (c) thumb_opp max at thumb_shoulder = js.lo, radial -> 0+, |pz| = l1 - rho.
        pz_opt = math.sqrt(l1_t * l1_t - P.THUMB_RHO * P.THUMB_RHO)
        y0_t, a0_t, b0_t = K.HOME_ARM["thumb"]

        def _abd_edge(x, _cmc=cmc_pt, _bx=bx_t, _pz=pz_opt):
            alpha = float(x[1]) + a0_t
            ball = K.arm_frames(K.ARMS["thumb"], float(x[0]) + y0_t, alpha, alpha + float(x[2]) + (b0_t - a0_t))["ball"]
            p = ball - _cmc
            return [math.hypot(p[0], p[1]) - (abs(_bx) + 1e-7), p[2] - _pz, 0.0]

        for _, seed_x in abds_t[:3]:
            ls_t = least_squares(_abd_edge, seed_x, bounds=([jy.lo, js.lo, je.lo], [jy.hi, js.hi, je.hi]))
            try:
                q_te = K.hand_angles(h, {**home, "thumb_yaw": float(ls_t.x[0]), "thumb_shoulder": float(ls_t.x[1]), "thumb_elbow": float(ls_t.x[2])})
                thumb_min_abd[sz] = min(thumb_min_abd[sz], q_te["thumb_abd"])
            except K.Unreachable:
                pass

        for pz_sign, seed_2 in ((-1.0, [12.06, 51.5]), (1.0, [-11.88, 22.7])):
            pz_tgt = pz_sign * (l1_t - P.THUMB_RHO + 1e-6)

            def _opp_edge(x, _cmc=cmc_pt, _bx=bx_t, _pz=pz_tgt):
                alpha = js.lo + a0_t
                ball = K.arm_frames(K.ARMS["thumb"], float(x[0]) + y0_t, alpha, alpha + float(x[1]) + (b0_t - a0_t))["ball"]
                p = ball - _cmc
                return [math.hypot(p[0], p[1]) - (abs(_bx) + 1e-8), p[2] - _pz]

            ls_o = least_squares(_opp_edge, seed_2, bounds=([jy.lo, je.lo], [jy.hi, je.hi]), xtol=1e-12, ftol=1e-12)
            try:
                q_oe = K.hand_angles(h, {**home, "thumb_yaw": float(ls_o.x[0]), "thumb_shoulder": js.lo, "thumb_elbow": float(ls_o.x[1])})
                thumb_max_opp[sz] = max(thumb_max_opp[sz], q_oe["thumb_opp"])
            except K.Unreachable:
                pass

        assert thumb_min_mcp[sz] <= thumb_mcp_floor + 0.05, (sz, thumb_min_mcp[sz], thumb_mcp_floor)
        assert thumb_max_mcp[sz] >= thumb_mcp_ceil - 0.05, (sz, thumb_max_mcp[sz], thumb_mcp_ceil)
        assert thumb_min_abd[sz] <= thumb_abd_floor[sz] + 0.05, (sz, thumb_min_abd[sz], thumb_abd_floor[sz])
        assert thumb_max_abd[sz] >= thumb_abd_ceil - 0.05, (sz, thumb_max_abd[sz], thumb_abd_ceil)

    pat_thumb_box = re.compile(
        r"coupled thumb excursions \(`thumb_mcp`\s+`(-?\d+\.\d+)\s+to\s+\+?(\d+\.\d+)\s+deg`[^`]*`THUMB_ETA_DEG - 180 deg`[^`]*`THUMB_ETA_DEG`[^`]*"
        r"`thumb_abd`\s+`(-?\d+\.\d+)\s+to\s+\+?(\d+\.\d+)\s+deg`\s+M\s*/\s*`(-?\d+\.\d+)\s+to\s+\+?(\d+\.\d+)\s+deg`\s+L[^`]*"
        r"(?:`[^`]*`[^`]*)*`thumb_opp`\s+`(-?\d+\.\d+)\s+to\s+\+?(\d+\.\d+)\s+deg`\s+M\s*/\s*`(-?\d+\.\d+)\s+to\s+\+?(\d+\.\d+)\s+deg`\s+L"
    )
    for label, text in (("safety.md", DOCS["safety"]), ("decisions.md", DOCS["decisions"])):
        mt = pat_thumb_box.search(text)
        assert mt, f"{label} missing two-sided (min and max) coupled thumb servo-box excursions (OPUS-R9-1)"
        (
            doc_tmcp_lo, doc_tmcp_hi,
            doc_tabd_m_lo, doc_tabd_m_hi, doc_tabd_l_lo, doc_tabd_l_hi,
            doc_topp_m_lo, doc_topp_m_hi, doc_topp_l_lo, doc_topp_l_hi,
        ) = (float(mt.group(i)) for i in range(1, 11))
        assert thumb_mcp_floor - 0.1 <= doc_tmcp_lo <= thumb_mcp_floor + 0.05, (label, "thumb_mcp lo", doc_tmcp_lo, thumb_mcp_floor)
        assert thumb_mcp_ceil - 0.05 <= doc_tmcp_hi <= thumb_mcp_ceil + 0.1, (label, "thumb_mcp hi", doc_tmcp_hi, thumb_mcp_ceil)
        assert thumb_abd_floor["M"] - 0.1 <= doc_tabd_m_lo <= thumb_min_abd["M"] + 0.05, (label, "thumb_abd M lo", doc_tabd_m_lo, thumb_min_abd["M"])
        assert thumb_abd_ceil - 0.05 <= doc_tabd_m_hi <= thumb_abd_ceil + 0.1, (label, "thumb_abd M hi", doc_tabd_m_hi, thumb_abd_ceil)
        assert thumb_abd_floor["L"] - 0.1 <= doc_tabd_l_lo <= thumb_min_abd["L"] + 0.05, (label, "thumb_abd L lo", doc_tabd_l_lo, thumb_min_abd["L"])
        assert thumb_abd_ceil - 0.05 <= doc_tabd_l_hi <= thumb_abd_ceil + 0.1, (label, "thumb_abd L hi", doc_tabd_l_hi, thumb_abd_ceil)
        assert thumb_min_opp["M"] - 0.1 <= doc_topp_m_lo <= thumb_min_opp["M"] + 0.05, (label, "thumb_opp M lo", doc_topp_m_lo, thumb_min_opp["M"])
        assert thumb_max_opp["M"] - 0.05 <= doc_topp_m_hi <= thumb_max_opp["M"] + 0.1, (label, "thumb_opp M hi", doc_topp_m_hi, thumb_max_opp["M"])
        assert thumb_min_opp["L"] - 0.1 <= doc_topp_l_lo <= thumb_min_opp["L"] + 0.05, (label, "thumb_opp L lo", doc_topp_l_lo, thumb_min_opp["L"])
        assert thumb_max_opp["L"] - 0.05 <= doc_topp_l_hi <= thumb_max_opp["L"] + 0.1, (label, "thumb_opp L hi", doc_topp_l_hi, thumb_max_opp["L"])
        assert "protection against every coupled excursion" in text.lower(), f"{label} must cover every coupled excursion, not only hyperextension"

    # 3. Thumb IP servo +Y outer bulk and -X back linkage standoff (M & L) in decisions.md M8
    y_outer_m = parts.thumb_ip("M")["y"] + P.XL330.w / 2 - P.HANDS["M"].radii["thumb"][1]
    x_back_m = abs(parts.thumb_ip("M")["coupler_x"]) - P.HANDS["M"].radii["thumb"][1]
    x_back_l = abs(parts.thumb_ip("L")["coupler_x"]) - P.HANDS["L"].radii["thumb"][1]
    assert f"adds {y_outer_m:.1f} mm off the skin (`+Y`" in DOCS["decisions"]
    assert f"within {x_back_m:.1f} mm of the skin on M ({x_back_l:.1f} mm on L)" in DOCS["decisions"]

    # 4. Finger arm plate stack width (proximal shoulder plates, stepped elbow plates, and shoulder stud bosses) in decisions.md M5
    prox_w = abs(P.IDLER_X - P.PLATE_LINK_T / 2) + (P.LINK1_X + P.PLATE_LINK_T / 2)
    l1_el_bb = parts.link1().intersect(parts.box(-20, 20, -20, 20, P.LINK1 - 1.0, P.LINK1 + 1.0)).val().BoundingBox()
    l2_el_bb = parts.link2().intersect(parts.box(-20, 20, -20, 20, -1.0, 1.0)).val().BoundingBox()
    elbow_w = l1_el_bb.xmax - l2_el_bb.xmin
    boss_w = abs(P.IDLER_X - P.PLATE_LINK_T / 2 - P.STUD_BOSS_T) + (P.LINK1_X + P.PLATE_LINK_T / 2 + P.STUD_BOSS_T)
    assert f"{prox_w:.1f} mm overall across the proximal shoulder plates, stepped to {elbow_w:.1f} mm at the elbow" in DOCS["decisions"]
    assert f"and {boss_w:.1f} mm across `link1` and `idler`'s shoulder drive-arm stud bosses" in DOCS["decisions"]

    # 5. Live carriage neck VM, abduction horn roll, link1 bending, and link2 bending in README, safety, calibration
    z_n = (P.CARRIAGE_PLATE_Z[1] + P.MAST_DEEP_Z) / 2
    ns = parts.carriage().intersect(parts.box(-20, 20, -20, 80, z_n - 0.05, z_n + 0.05)).val().BoundingBox()
    a_s, b_s, ny = max(ns.xlen, ns.ylen), min(ns.xlen, ns.ylen), (ns.ymin + ns.ymax) / 2
    rat = a_s / b_s
    c1 = (1 / 3 - 64 / (math.pi**5 * rat) * sum(math.tanh((2 * n + 1) * math.pi * rat / 2) / (2 * n + 1) ** 5 for n in range(20))) / (
        1 - 8 / (math.pi**2) * sum(1 / ((2 * n + 1) ** 2 * math.cosh((2 * n + 1) * math.pi * rat / 2)) for n in range(20))
    )
    l1s = parts.link1().intersect(parts.box(-20, 20, -30, 30, P.LINK1 / 2 - 0.05, P.LINK1 / 2 + 0.05)).val().BoundingBox()
    l1_sec = l1s.ylen * l1s.xlen**2 / 6.0
    hL = P.HANDS["L"]
    qf = K.full({"middle_mcp": 90.0, "middle_pip": 100.0})
    mf = force_matrix(hL, qf, "middle")
    ball = K.hand_balls(hL, qf)["middle"]

    def _neck_metrics(vec):
        F = mf @ (np.array(vec) * P.WORN_TORQUE_CAP_NM)
        mom = np.cross(ball - np.array([0.0, ny, P.LANE_Z["middle"] + z_n]), F)
        vm = math.hypot(abs(mom[1]) / (a_s * b_s**2 / 6.0), math.sqrt(3.0) * abs(mom[2]) / (c1 * a_s * b_s**2))
        hm = abs(float(np.cross(ball - np.array([0.0, P.HORN_TOP_Y, P.LANE_Z["middle"]]), F)[2])) / 1000.0
        sig1 = abs(float(F[0])) * (P.LINK1 - P.HUB_R) / l1_sec
        return vm, hm, sig1

    vm_abd, _, sig1_abd = _neck_metrics([1.0, 0.0, 0.0])
    vm_all3, hm_all3, sig1_all3 = _neck_metrics([-1.0, -1.0, 1.0])
    face = 0.0
    for h in P.HANDS.values():
        for arm, poses in [*((f, finger_poses(f, 7)) for f in P.FINGERS), ("thumb", thumb_poses(4))]:
            for q in poses:
                m_arm = force_matrix(h, q, arm)
                l2 = K.arm_frames(K.ARMS[arm], *K.arm_angles(h, K.full(q))[arm])["link2"]
                tip = l2 @ check.finger_link2_barrel_local(arm) if arm != "thumb" else l2
                for c in itertools.product((-1, 1), repeat=3):
                    face = max(face, abs(float((m_arm @ np.array(c)) @ tip[:3, 0])))
    sig2_all3 = face * P.WORN_TORQUE_CAP_NM * (P.LINK2 - P.HUB_R) / (P.LINK_W * P.PLATE_LINK_T**2 / 6.0)
    for text, label in ((README, "README"), (DOCS["safety"], "safety"), (DOCS["calibration"], "calibration")):
        assert f"{round(vm_abd)}–{round(vm_all3)} MPa" in text or (f"**{round(vm_abd)} MPa**" in text and f"**{round(vm_all3)} MPa**" in text), label
        assert f"{hm_all3:.2f} N·m" in text, label
        assert f"{round(sig1_abd)}–{round(sig1_all3)} MPa" in text, label
        assert f"up to {round(sig2_all3)} MPa" in text, label

    # 6. README print count matches live manifest.csv
    n_parts = len(parts.all_parts())
    assert f"{n_parts} watertight prints" in README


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


def test_documented_pinch_rack_clearances_and_runtime_match_single_constants():
    """OPUS-R8-2, OPUS-R8-3, OPUS-R8-5, NEON-R9-1/2 & OPUS-R9-2: single-constant pins for documented pinch clearance,
    bed guard lips, adjacent driven-ball clearance, ring_rod_B barrel clearance, honest HAND_RANGE scope qualification,
    and README test-suite runtime."""
    params_text = (ROOT / "cad" / "parameters.py").read_text()
    parts_text = (ROOT / "cad" / "parts.py").read_text()

    # 1. OPUS-R8-2 / NEON-R9-1 / NEON-R9-2: Pinch clearances & bed guard lips tied to P.PINCH_MIN_CLEARANCE_MM / THUMB_IP_BED_GUARD_{X,Z}
    pm, pl = P.PINCH_MIN_CLEARANCE_MM["M"], P.PINCH_MIN_CLEARANCE_MM["L"]
    gx, gz = P.THUMB_IP_BED_GUARD_X, P.THUMB_IP_BED_GUARD_Z
    inset = abs(P.THUMB_IP_SERVO_X_SHIFT) - gx
    assert f"opposing fingertips stay >= {pm:.2f} mm M / >= {pl:.2f} mm L" in params_text
    assert f"THUMB_IP_BED_GUARD_X = {gx:.1f} mm" in params_text
    assert f"THUMB_IP_BED_GUARD_Z = {gz:.1f} mm" in params_text
    assert f"r - {inset:.1f} mm" in params_text and f"r - {inset:.1f} mm" in parts_text
    for name in ("assembly", "decisions"):
        assert f"opposing fingertips stay `>= {pm:.2f} mm` M / `>= {pl:.2f} mm` L" in DOCS[name], name
        assert f"r - {inset:.1f} mm" in DOCS[name], name
        assert f"{gx:.1f} mm `+X`" in DOCS[name] and f"{gz:.1f} mm `+Z`" in DOCS[name], name
        for stale in ("2.59 mm", "3.3 mm", "2.47 mm", "2.44 mm", "2.64 mm", "2.46 mm", "2.66 mm", "r - 3.0 mm", "1150-1159"):
            assert stale not in DOCS[name], (name, stale)
    for stale in ("2.59 mm", "3.3 mm", "2.47 mm", "2.44 mm", "2.64 mm", "2.46 mm", "2.66 mm", "r - 3.0 mm"):
        assert stale not in params_text, stale
    assert "r - 3.0 mm" not in parts_text and "+1.5 mm" not in parts_text

    # 2. OPUS-R8-3: Adjacent driven-ball clearances tied to P.ADJ_DRIVEN_BALL_MIN_CLEARANCE_MM
    am, al = P.ADJ_DRIVEN_BALL_MIN_CLEARANCE_MM["M"], P.ADJ_DRIVEN_BALL_MIN_CLEARANCE_MM["L"]
    assert f">= {al:.2f} mm (L) / >= {am:.2f} mm (M)" in params_text
    assert f">= {al:.2f} mm L / >= {am:.2f} mm M" in params_text
    assert f"`>= {al:.2f} mm` (L) / `>= {am:.2f} mm` (M)" in DOCS["decisions"]
    assert "1.85 mm" not in params_text and "1.85 mm" not in DOCS["decisions"]

    # 3. OPUS-R8-3 / W3-MAJ1: ring_rod_B barrel clearance tied to P.RING_ROD_B_BARREL_MIN_CLEARANCE_MM
    rb = P.RING_ROD_B_BARREL_MIN_CLEARANCE_MM
    assert f"servo_middle_mcp (>= {rb:.2f} mm)" in params_text
    assert f"clears `servo_middle_mcp` by `>= {rb:.2f} mm`" in DOCS["decisions"]
    assert f"clears `servo_middle_mcp`'s rear case by `>= {rb:.2f} mm`" in README
    assert f"clears `servo_middle_mcp`'s rear case by `>= {rb:.2f} mm`" in DOCS["assembly"]
    for label, text in (("parameters.py", params_text), ("decisions.md", DOCS["decisions"]), ("README.md", README), ("assembly.md", DOCS["assembly"])):
        assert "1.08 mm" not in text and "1.06 mm" not in text, label

    # 3b. Deep W3 W3-MIN13 / W3-MIN14 / W3-MIN15: stale comment/doc parity guards
    assert "+X stud bosses on link1/idler" not in params_text
    assert "Nothing neighbours the thumb" not in DOCS["decisions"]
    assert "non-parent servo" not in (ROOT / "cad" / "check.py").read_text()
    assert "non-parent servo" not in (ROOT / "tests" / "test_clash.py").read_text()

    # 4. OPUS-R9-2: Clearance floors are honestly scoped to HAND_RANGE (and uncoupled thumb_ip firmware [-3, +83] deg)
    assert "entire continuous feasible domain" not in params_text
    assert "all feasible pinch poses" not in parts_text
    assert "HAND_RANGE" in params_text and "HAND_RANGE" in parts_text
    assert "HAND_RANGE" in DOCS["decisions"] and "HAND_RANGE" in DOCS["assembly"] and "HAND_RANGE" in README
    for label, text in (("decisions.md", DOCS["decisions"]), ("assembly.md", DOCS["assembly"]), ("README.md", README)):
        assert "across all feasible poses" not in text, label
        assert "across all feasible M and L poses" not in text, label
        assert "across all feasible solo and fanned" not in text, label
        assert "across all feasible fanned" not in text, label

    # 5. OPUS-R8-5: README does not claim the entire suite takes "about a minute"
    assert "about a minute" not in README
    assert "several minutes" in README

    # 6. CARBON-R11-1 / OPUS-R11-2 / OPUS-R11-5 / NEON-R12-2 / NEON-R12-3 / OPUS-R12-2 / OPUS-R12-5:
    #    single-constant doc pins for neighbor-finger clearances, ring_link2_barrel, carriage horn screws & truthful rounding
    nl_m, nl_l = P.NEIGHBOR_LINK_MIN_CLEARANCE_MM["M"], P.NEIGHBOR_LINK_MIN_CLEARANCE_MM["L"]
    na_m, na_l = P.NEIGHBOR_ARM_MIN_CLEARANCE_MM["M"], P.NEIGHBOR_ARM_MIN_CLEARANCE_MM["L"]
    rbar = P.RING_LINK2_BARREL_MIN_CLEARANCE_MM
    cscr = P.CARRIAGE_SCREW_ROD_MIN_CLEARANCE_MM
    assert f"`>= {nl_m:.2f} mm` M / `>= {nl_l:.2f} mm` L" in DOCS["assembly"]
    assert f"`>= {nl_m:.2f} mm` (M) / `>= {nl_l:.2f} mm` (L)" in DOCS["decisions"]
    assert f"`>= {na_m:.2f} mm` (M) / `>= {na_l:.2f} mm` (L)" in DOCS["decisions"]
    assert f"`>= {nl_m:.2f} mm` M / `>= {nl_l:.2f} mm` L" in DOCS["safety"]
    assert f"`>= {na_m:.2f} mm` M / `>= {na_l:.2f} mm` L" in DOCS["safety"]
    assert f"({rbar:.2f} mm)" in params_text and f"ring_link2_barrel >= {rbar:.2f} mm" in parts_text
    assert f"clears `middle_middle` by `>= {rbar:.2f} mm`" in DOCS["assembly"]
    assert f"`ring_link2_barrel >= {rbar:.2f} mm`" in DOCS["decisions"]
    cscr_str = f"{cscr:.2f}"
    for label, pat, src in (
        ("assembly.md:carriage_table", r"`>= (\d+\.\d{2}) mm` clear of `rod_B` at full fist on M and L", DOCS["assembly"]),
        ("assembly.md:fastener_table", r"clears `rod_B` by `>= (\d+\.\d{2}) mm` \(`> ROD_CLEARANCE`\)", DOCS["assembly"]),
        ("assembly.md:step3_carriage", r"`>= (\d+\.\d{2}) mm` > `ROD_CLEARANCE` below `rod_B` at full fist", DOCS["assembly"]),
        ("parameters.py:seat_comment", r">= (\d+\.\d{2}) mm > ROD_CLEARANCE below rod_B at full fist", params_text),
        ("parameters.py:head_comment", r"2\.0 mm envelope gives y=50\.50 mm, 1\.281 mm >= (\d+\.\d{2}) mm\)", params_text),
        ("parts.py:carriage_doc", r"CARRIAGE_SCREW_ROD_MIN_CLEARANCE_MM\s*=\s*(\d+\.\d{2})\s*mm > ROD_CLEARANCE clear of rod_B", parts_text),
    ):
        m_cscr = re.search(pat, src)
        assert m_cscr is not None and m_cscr.group(1) == cscr_str, (label, cscr_str, m_cscr)
    for label, text in (("parameters.py", params_text), ("parts.py", parts_text), ("assembly.md", DOCS["assembly"]), ("decisions.md", DOCS["decisions"])):
        for stale in ("3.24 mm", "0.94 mm", "<= 11.8 deg", "h <= 2.75 mm", "r <= 20.5 mm", "r <= 28.0 mm"):
            assert stale not in text, (label, stale)
    assert "zero X-overlap between step bridges" not in parts_text
    assert "1.86–1.87 mm" not in DOCS["safety"]

    # 7. CARBON-R13-2: closed-side middle/ring link1 <-> coupler self-clash boundary documented in safety.md & assembly.md
    assert hasattr(P, "STEPPED_COUPLER_MAX_ALPHA_BETA_DEG") and 165.0 <= P.STEPPED_COUPLER_MAX_ALPHA_BETA_DEG <= 165.65
    safety_s3 = DOCS["safety"].split("## S3.", 1)[1].split("## S4.", 1)[0]
    assert safety_s3.count("165.7 deg") >= 2 and safety_s3.count("14.3 deg") >= 2
    assert "`ring_mcp <= -17.5 deg` (M) / `-20.5 deg` (L)" in safety_s3
    assert "`middle_mcp <= -19.3 deg` (M) / `-22.9 deg` (L)" in safety_s3
    assert "165.7 deg" in DOCS["assembly"] and "14.3 deg" in DOCS["assembly"]

    # 8. OPUS-R17-3: GLOVE1-CAD-4 home inter-finger ball-link clearance pinned to live L & M Scene.inter_finger_rod_gaps(None)
    home_if_l = check.Scene("L").inter_finger_rod_gaps(None)[("index_rod_B_crank", "middle_rod_B_crank")]
    home_if_m = check.Scene("M").inter_finger_rod_gaps(None)[("index_rod_B_crank", "middle_rod_B_crank")]
    for label, text in (("README.md", README), ("decisions.md", DOCS["decisions"])):
        m_if = re.search(r"(\d+\.\d{2}) mm \(L\) / (\d+\.\d{2}) mm \(M\) at home", text)
        assert m_if is not None, (label, "missing L/M home inter-finger ball-link clearance")
        assert m_if.group(1) == f"{home_if_l:.2f}", (label, m_if.group(1), home_if_l)
        assert m_if.group(2) == f"{home_if_m:.2f}", (label, m_if.group(2), home_if_m)
        assert "0.18 mm at home" not in text, label

    # 9. OPUS-R18-1 / OPUS-R18-2: every nominal-baseline clearance claim in docs & parameters.py is honestly scoped
    #    to nominal XL330.shaft_from_end and Step-0 P.SFE_VERIFIED_WINDOW, with zero stale [9.0, 10.5] or 13.07 literals.
    sfe_lo, sfe_hi = P.SFE_VERIFIED_WINDOW
    sfe_nom = P.SFE_NOMINAL
    sfe_win_str = f"[{sfe_lo:.1f}, {sfe_hi:.1f}] mm"
    for label, text in (
        ("README.md", README),
        ("docs/assembly.md", DOCS["assembly"]),
        ("docs/decisions.md", DOCS["decisions"]),
        ("docs/safety.md", DOCS["safety"]),
        ("cad/parameters.py", params_text),
        ("cad/parts.py", parts_text),
    ):
        assert "[9.0, 10.5]" not in text, f"stale unverified [9.0, 10.5] window in {label}"
    assert "13.07" not in parts_text, "stale frozen literal 13.07 in cad/parts.py (OPUS-R18-2)"
    assert "Z=[-4.5, +29.5]" not in parts_text, "stale hardcoded servo_thumb_ip Z span comment in cad/parts.py (OPUS-R18-2)"
    assert f"at nominal `XL330.shaft_from_end = {sfe_nom:.1f} mm` and across Step-0 verified window `{sfe_win_str}`" in README
    assert DOCS["assembly"].count(f"at nominal `XL330.shaft_from_end = {sfe_nom:.1f} mm` and across Step-0 verified window `{sfe_win_str}`") == 2
    assert DOCS["decisions"].count(f"at nominal `XL330.shaft_from_end = {sfe_nom:.1f} mm` and across Step-0 verified window `{sfe_win_str}`") == 2
    assert (
        f"across the Step-0 verified `XL330.shaft_from_end` window `{sfe_win_str}` "
        f"(exact out-of-`HAND_RANGE` thresholds below are measured at the nominal `{sfe_nom:.1f} mm` baseline; "
        f"smaller values in `{sfe_win_str}` are strictly more conservative)"
    ) in DOCS["safety"]
    assert params_text.count(f"Step-0 verified window {sfe_win_str}") == 4
    assert params_text.count(f"nominal XL330.shaft_from_end = {sfe_nom:.1f} mm") == 4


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
