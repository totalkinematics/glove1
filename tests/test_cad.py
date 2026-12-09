"""CAD acceptance (docs/spec.md): parameters, kinematics, the exported prints, and the safety numbers
that follow from the geometry (docs/safety.md S1, S3)."""

from __future__ import annotations

import csv
import itertools
import math
import random
from pathlib import Path

import numpy as np
import pytest
import trimesh

from cad import assembly as A
from cad import build_all
from cad import check
from cad import kinematics as K
from cad import parameters as P
from cad import parts

ROOT = Path(__file__).resolve().parents[1]
STL_DIR = ROOT / "stl"
MANIFEST = list(csv.DictReader(open(STL_DIR / "manifest.csv", newline="")))


def grid(lo: float, hi: float, n: int) -> list[float]:
    return [float(v) for v in np.linspace(lo, hi, n)]


def finger_poses(f: str, n: int = 9):
    for mcp in grid(*P.FINGER_MCP, n):
        for abd in sorted({*K.abd_range(f, mcp), 0.0}):
            for pip in grid(*P.FINGER_PIP, n):
                yield {f"{f}_abd": abd, f"{f}_mcp": mcp, f"{f}_pip": pip}


def thumb_poses(n: int = 5):
    for opp, abd, mcp in itertools.product(grid(*P.THUMB_OPP, n + 2), grid(*P.THUMB_ABD, n + 1), grid(*P.THUMB_MCP, n)):
        for ip in P.THUMB_IP:
            yield {"thumb_opp": opp, "thumb_abd": abd, "thumb_mcp": mcp, "thumb_ip": ip}


def all_poses():
    for f in P.FINGERS:
        yield from finger_poses(f)
    yield from thumb_poses()


def random_pose(rng: random.Random) -> dict[str, float]:
    q = {k: rng.uniform(*K.HAND_RANGE[k]) for k in K.HAND_NAMES}
    for f in P.FINGERS:
        q[f"{f}_abd"] = rng.uniform(*K.abd_range(f, q[f"{f}_mcp"]))
    return q


# --- Parameters -----------------------------------------------------------------------------
def test_thirteen_joints_four_in_the_thumb_three_in_each_finger():
    names = [j.name for j in P.JOINTS]
    assert len(names) == len(set(names)) == 13
    assert sum(n.startswith("thumb_") for n in names) == 4
    for f in P.FINGERS:
        assert sum(n.startswith(f"{f}_") for n in names) == 3
    assert [j.dxl_id for j in P.JOINTS] == list(range(1, 14))
    assert [j.code for j in P.JOINTS] == [f"G{i:02d}" for i in range(1, 14)]


def test_two_hand_sizes_medium_and_large():
    assert set(P.SIZES) == {"M", "L"}
    m, l = P.HANDS["M"], P.HANDS["L"]
    assert l.breadth > m.breadth and l.thickness > m.thickness
    for digit in (*P.FINGERS, "thumb"):
        assert all(a > b for a, b in zip(l.lengths[digit], m.lengths[digit])), digit


# --- Kinematics -------------------------------------------------------------------------------
@pytest.mark.parametrize("size", P.SIZES)
def test_servo_angles_and_hand_angles_are_inverses(size):
    hand, rng = P.HANDS[size], random.Random(7)
    for _ in range(300):
        q = random_pose(rng)
        back = K.hand_angles(hand, K.servo_angles(hand, q))
        assert max(abs(back[k] - q[k]) for k in q) < 1e-6


def firmware_box_samples(n: int, seed: int):
    """Servo vectors drawn uniformly inside the firmware's limits (parameters.JOINTS), corners included."""
    rng = random.Random(seed)
    for i in range(n):
        if i < 2 ** 6:  # the corners of the box the reviewer's sweep reached, a few joints at a time
            yield {j.name: (j.hi if (i >> (k % 6)) & 1 else j.lo) for k, j in enumerate(P.JOINTS)}
        else:
            yield {j.name: rng.uniform(j.lo, j.hi) for j in P.JOINTS}


@pytest.mark.parametrize("size", P.SIZES)
def test_hand_angles_inside_the_firmware_limits_answer_or_raise_unreachable(size):
    """Neon review 2026-12-02, M23: a servo vector the firmware allows but no hand can make (a corner of the limit
    box) raised a bare math domain error. It now raises K.Unreachable, which the teleop bridge and the policy
    runner end on and release; a vector it answers gives finite angles."""
    raised, why = 0, set()
    for s in firmware_box_samples(500, 3):
        try:
            q = K.hand_angles(P.HANDS[size], s)
        except K.Unreachable as e:
            raised += 1
            why.add("thumb" if str(e).startswith("thumb") else "behind" if "behind the MCP" in str(e)
                    else "saddle" if "saddle ball is" in str(e) else "pushrod")
            continue
        assert all(math.isfinite(v) for v in q.values()), s
        # Neon re-check 2026-12-02, glove1-code-7 F2: no finger answered as turned backwards
        assert all(abs(q[f"{f}_abd"]) < 90.0 for f in P.FINGERS), (s, q)
    assert raised > 0  # the box does reach poses the linkage cannot turn into a hand
    # glove1-code-7 F1: each guard is reached, so reverting one to a silent clamp fails here
    assert {"thumb", "saddle"} <= why, why
    home = {j.name: 0.0 for j in P.JOINTS}
    for name in home:  # F3 / M-07: NaN, +inf, and -inf anywhere are unreachable, never non-finite angles
        for bad in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(K.Unreachable):
                K.hand_angles(P.HANDS[size], {**home, name: bad})


@pytest.mark.parametrize("size", P.SIZES)
def test_arm_from_servos_rejects_inverted_elbow_branch_and_roundtrips_exactly(size):
    """Deep CAD Math CRIT-1: _arm_from_servos() must reject inverted-elbow (fold <= 0) servo vectors inside
    P.JOINTS so hand_angles() stays on the physical elbow = +1 assembly mode and never produces inverted-sign
    Jacobians (det < 0)."""
    hand = P.HANDS[size]
    home = {j.name: 0.0 for j in P.JOINTS}
    # Witness strictly inside P.JOINTS that previously returned an inverted-elbow (fold < 0) pose
    s_inv = {**home, "middle_abd": -13.0, "middle_mcp": -6.0, "middle_pip": -15.0}
    with pytest.raises(K.Unreachable, match="elbow inverted"):
        K.hand_angles(hand, s_inv)

    # Every accepted servo vector in a dense grid inside P.JOINTS must round-trip cleanly on the physical branch
    accepted, rejected_inv = 0, 0
    for f in P.FINGERS:
        ja = next(j for j in P.JOINTS if j.name == f"{f}_abd")
        jm = next(j for j in P.JOINTS if j.name == f"{f}_mcp")
        jp = next(j for j in P.JOINTS if j.name == f"{f}_pip")
        for sa in (ja.lo, 0.0, ja.hi):
            for sm in np.linspace(jm.lo, jm.hi, 11):
                for sp in np.linspace(jp.lo, jp.hi, 11):
                    s = {**home, ja.name: float(sa), jm.name: float(sm), jp.name: float(sp)}
                    try:
                        q = K.hand_angles(hand, s)
                    except K.Unreachable as exc:
                        if "elbow inverted" in str(exc):
                            rejected_inv += 1
                        continue
                    accepted += 1
                    s_rt = K.servo_angles(hand, q)
                    assert abs(s_rt[jm.name] - s[jm.name]) < 1e-5 and abs(s_rt[jp.name] - s[jp.name]) < 1e-5, (size, f, s, s_rt)
    assert accepted > 300 and rejected_inv > 20, (size, accepted, rejected_inv)


def test_home_pose_is_every_servo_at_zero_on_the_medium_hand():
    assert max(abs(v) for v in K.servo_angles(P.HANDS["M"]).values()) < 1e-9


def test_joint_limits_cover_both_hands_with_the_margin_and_no_more():
    """Decisions F5: the firmware's limits are the operator's ranges seen through the linkage."""
    lo = {j: math.inf for j in P.JOINT_NAMES}
    hi = {j: -math.inf for j in P.JOINT_NAMES}
    for hand in P.HANDS.values():
        for q in all_poses():
            for j, v in K.servo_angles(hand, q).items():  # every pose must close: no Unreachable
                lo[j], hi[j] = min(lo[j], v), max(hi[j], v)
    for j in P.JOINTS:
        assert j.lo <= lo[j.name] - P.LIMIT_MARGIN_DEG and j.hi >= hi[j.name] + P.LIMIT_MARGIN_DEG, j.name
        assert j.lo >= lo[j.name] - P.LIMIT_MARGIN_DEG - 1.5 and j.hi <= hi[j.name] + P.LIMIT_MARGIN_DEG + 1.5, j.name


@pytest.mark.parametrize("size", P.SIZES)
def test_linkages_stay_clear_of_their_dead_points(size):
    hand = P.HANDS[size]
    lead_min, lead_max = math.inf, -math.inf
    for q in all_poses():
        angles = K.arm_angles(hand, q)
        cranks = K.crank_angles(angles)
        for name, (_, alpha, beta) in angles.items():
            fold = 180.0 - abs(alpha - beta)  # angle between the two links at the elbow
            assert P.SCISSOR_MIN_DEG <= fold <= 165.0, (name, q, fold)
            if name != "thumb":
                lead = (beta + P.COUPLER_PHASE_DEG - alpha) % 360.0  # coupler arm against link 1
                assert 33.0 <= lead <= 145.0, (name, q, lead)  # matches the P.COUPLER_PHASE_DEG comment (33..145 deg; OPUS-R11-4, OPUS-R12-4)
                lead_min, lead_max = min(lead_min, lead), max(lead_max, lead)
        for (f, row), crank in cranks.items():
            assert abs(crank - 90.0) <= 65.0, (f, row, q, crank)  # rack cranks stay near upright
        g = parts.thumb_ip(size)  # the thumb's IP parallelogram: crank against coupler (Neon review 2026-12-02, M23)
        fold = (g["crank0"] - K.full(q)["thumb_ip"] - g["line"]) % 360.0
        assert 30.0 <= fold <= 150.0, ("thumb_ip", q, fold)
    # OPUS-R11-4: pin explicit analytic in-plane link1 <-> coupler clearance across shared stepped X band
    coupler_half_w = (P.LINK_W - 2.5) / 2.0
    gap_lo = P.COUPLER_ARM * math.sin(math.radians(lead_min)) - (P.HUB_R + coupler_half_w)
    gap_hi = P.COUPLER_ARM * math.sin(math.radians(lead_max)) - (P.LINK_W / 2.0 + 3.5)
    assert min(gap_lo, gap_hi) >= 0.75, (size, lead_min, lead_max, gap_lo, gap_hi)


# --- Safety numbers that come from the geometry ---------------------------------------------------
def force_matrix(hand: P.Hand, q: dict, arm: str) -> np.ndarray:
    """Force (N, deck frame) on the arm's saddle ball per N.m from each of its three servos (the columns)."""
    hand_joints = [f"{arm}_{j}" for j in ("abd", "mcp", "pip")] if arm != "thumb" else ["thumb_opp", "thumb_abd", "thumb_mcp"]
    servos = [f"{arm}_{j}" for j in ("abd", "mcp", "pip")] if arm != "thumb" else ["thumb_yaw", "thumb_shoulder", "thumb_elbow"]
    q, h = K.full(q), 0.05
    jb, js = [], []
    for n in hand_joints:
        up, down = {**q, n: q[n] + h}, {**q, n: q[n] - h}
        jb.append((K.hand_balls(hand, up)[arm] - K.hand_balls(hand, down)[arm]) / (2 * math.radians(h)) / 1000.0)
        su, sd = K.servo_angles(hand, up), K.servo_angles(hand, down)
        js.append([(su[s] - sd[s]) / (2 * h) for s in servos])
    return np.linalg.solve(np.array(jb), np.array(js))  # virtual work: Jb^T F = Js^T tau


def saddle_force_per_torque(hand: P.Hand, q: dict, arm: str) -> float:
    """Largest force (N) on a saddle ball when each of the arm's three servos gives 1 N.m, any signs."""
    m = force_matrix(hand, q, arm)
    return max(float(np.linalg.norm(m @ np.array(c))) for c in itertools.product((-1, 1), repeat=3))


def test_the_stud_proof_pull_covers_what_reaches_a_link_tip():
    """Neon review 2026-12-02, C24 & CARBON-R12-2: assembly step 3.3 proof-pulls each link 2 tip along its true
    tapped M2 stud bore axis (including link2_ring's +8.0 deg tilted tip frame) at twice what a stalled arm can
    put along the link, and at the most the worn cap can put across its face, where the stud's thin walls are."""
    along = face = 0.0
    for hand in P.HANDS.values():
        for arm, poses in [*((f, finger_poses(f, 7)) for f in P.FINGERS), ("thumb", thumb_poses(4))]:
            for q in poses:
                m = force_matrix(hand, q, arm)
                link2 = K.arm_frames(K.ARMS[arm], *K.arm_angles(hand, K.full(q))[arm])["link2"]
                tip = link2 @ check.finger_link2_barrel_local(arm) if arm != "thumb" else link2
                for c in itertools.product((-1, 1), repeat=3):
                    force = m @ np.array(c)
                    along, face = max(along, abs(force @ tip[:3, 2])), max(face, abs(force @ tip[:3, 0]))
    # CARBON-R12-2: ring's +8 deg tilted stud couples lateral abduction force into axial pullout (30.85 N on n=7, 31.48 N on n=25 -> 35 N)
    assert 2 * along * P.SERVO_STALL_TORQUE_NM > 30.0
    pull, push = math.ceil(2 * along * P.SERVO_STALL_TORQUE_NM / 5) * 5, math.ceil(face * P.WORN_TORQUE_CAP_NM)
    assert pull == 35
    assembly = (ROOT / "docs" / "assembly.md").read_text()
    assert f"pull {pull} N along the link and push {push} N across its face" in assembly
    # OPUS-R3-3: pin worn-cap, execution-cap, and stall face forces in step 3.3 and README to the same `face` value
    assert (
        f"the worn cap puts up to {face * P.WORN_TORQUE_CAP_NM:.1f} N across a link 2, "
        f"an execution cap {face * P.EXEC_TORQUE_CAP_NM:.1f} N and a stall {face * P.SERVO_STALL_TORQUE_NM:.0f} N"
        in assembly
    )
    assert f"and {face * P.WORN_TORQUE_CAP_NM:.1f} N with all three servos" in (ROOT / "README.md").read_text()


@pytest.fixture(scope="module")
def worst_force_per_torque() -> float:
    worst = 0.0
    for hand in P.HANDS.values():
        for f in P.FINGERS:
            worst = max(worst, max(saddle_force_per_torque(hand, q, f) for q in finger_poses(f, 7)))
        worst = max(worst, max(saddle_force_per_torque(hand, q, "thumb") for q in thumb_poses(4)))
    return worst


def test_worn_torque_cap_keeps_saddle_force_far_below_the_iso_limit(worst_force_per_torque):
    """Safety S1: the cap, through the worst pose of the linkage, against ISO/TS 15066 table A.2."""
    worn = worst_force_per_torque * P.WORN_TORQUE_CAP_NM
    assert worn <= P.SADDLE_FORCE_LIMIT_N <= 0.10 * P.ISO_FINGER_FORCE_N
    assert worn / P.SADDLE_PAD_AREA_CM2 <= 0.10 * P.ISO_BACK_OF_HAND_PRESSURE_N_CM2
    # with the firmware bypassed and every servo stalled the force still stays under the limit
    assert worst_force_per_torque * P.SERVO_STALL_TORQUE_NM < 0.30 * P.ISO_FINGER_FORCE_N


# The servo behind each joint and the body it turns (cad/assembly.py names).
DRIVES = {
    **{f"{f}_abd": (f"servo_{f}_abd", f"{f}_carriage") for f in P.FINGERS},
    **{f"{f}_{k}": (f"servo_{f}_{k}", f"{f}_crank_{row}") for f in P.FINGERS for k, row in (("mcp", "B"), ("pip", "C"))},
    "thumb_yaw": ("servo_thumb_yaw", "thumb_carriage"), "thumb_shoulder": ("servo_thumb_shoulder", "thumb_link1"),
    "thumb_elbow": ("servo_thumb_elbow", "thumb_link2"), "thumb_ip": ("servo_thumb_ip", "thumb_ip_crank"),
}  # fmt: skip


def test_joint_signs_follow_from_how_each_servo_is_mounted():
    """Decisions F5: an XL330 counts up anticlockwise seen facing its horn, which is about +Z of its frame in
    cad/assembly.py. Turn each servo alone a little, through the hand, and see which way its body turns."""
    servos = {i.name: i for i in A.instances("M")}
    jac = K.jacobian(P.HANDS["M"], K.HAND_HOME)
    for n, joint in enumerate(P.JOINTS):
        dq = np.linalg.solve(jac, np.eye(len(P.JOINTS))[n])  # the hand motion that turns this servo alone by 1 deg
        q = {name: K.HAND_HOME[name] + 0.5 * dq[k] for k, name in enumerate(K.HAND_NAMES)}
        servo, body = DRIVES[joint.name]
        turned = []
        for pose in (K.HAND_HOME, q):
            frames = A.link_frames("M", pose)
            mount = frames[servos[servo].link] @ servos[servo].local
            turned.append((np.linalg.inv(mount) @ frames[body])[:3, :3])
        r = turned[1] @ turned[0].T  # the body's turn, in the servo's frame
        about_horn = r[1, 0] - r[0, 1]  # 2 sin(angle) about the servo's +Z
        assert abs(about_horn) > 1e-3 and np.sign(about_horn) == joint.sign, joint.name


def test_current_caps_follow_from_the_torque_caps():
    """Safety S1: the XL330's current registers read supply current, so torque goes as its square root."""
    assert P.servo_torque_nm(P.WORN_CURRENT_CAP_MA) <= P.WORN_TORQUE_CAP_NM < P.servo_torque_nm(P.WORN_CURRENT_CAP_MA + 1)
    assert P.servo_torque_nm(P.EXEC_CURRENT_CAP_MA) <= P.EXEC_TORQUE_CAP_NM < P.servo_torque_nm(P.EXEC_CURRENT_CAP_MA + 1)
    line = P.SERVO_STALL_TORQUE_NM / P.SERVO_STALL_CURRENT_A / 1000  # N.m per mA, the stall line through zero
    assert all(P.servo_torque_nm(ma) >= ma * line for ma in range(1, 1470))  # the model never reads lower
    assert P.servo_torque_nm(478) > 1.7 * P.WORN_TORQUE_CAP_NM  # the first design's cap, from the line
    assert P.WORN_TORQUE_CAP_NM < P.EXEC_TORQUE_CAP_NM < P.SERVO_STALL_TORQUE_NM
    # Decisions E3 (Neon review 2026-12-02, M21): the one fuse protects the thinnest conductor it feeds, a hub
    # socket's JST EH contact (3 A) and the servo cables, and the worn glove at its cap with every servo's standby
    # runs it at no more than 75 % of its rating
    worn = len(P.JOINTS) * (P.WORN_CURRENT_CAP_MA + P.SERVO_STANDBY_MA) / 1000
    assert P.FUSE_A <= P.JST_EH_A and worn <= 0.75 * P.FUSE_A and P.FUSE_A <= P.SUPPLY_A
    assert len(P.JOINTS) * P.EXEC_CURRENT_CAP_MA / 1000 < P.SUPPLY_A
    assert P.RELEASE_TIME_MS == P.LINK_TIMEOUT_MS + 2 * P.CONTROL_PERIOD_MS <= 150


# --- Prints ------------------------------------------------------------------------------------
def test_manifest_lists_every_part():
    table = parts.all_parts()
    assert [r["part"] for r in MANIFEST] == list(table)
    for row in MANIFEST:
        _, qty, material, use = table[row["part"]]
        assert (int(row["qty"]), row["material"], row["use"]) == (qty, material, use), row["part"]
    for size in P.SIZES:  # the parts that touch the hand come in both sizes
        assert {f"saddle_{size}", f"thumb_saddle_{size}", f"thumb_ip_link_{size}"} <= set(table)


@pytest.mark.parametrize("row", MANIFEST, ids=lambda r: r["part"])
def test_stl_is_one_watertight_body_that_fits_the_bed(row):
    mesh = trimesh.load(STL_DIR / row["file"], force="mesh")
    assert mesh.is_watertight and mesh.body_count == 1
    assert build_all.fits_bed(tuple(mesh.extents))
    assert mesh.volume == pytest.approx(float(row["volume_mm3"]), rel=0.02)


def test_stls_are_what_the_source_builds(tmp_path):
    fresh = {r["part"]: r for r in build_all.export_all(tmp_path)}
    for row in MANIFEST:
        assert fresh[row["part"]] == row, row["part"]


HEAD_D, WASHER_OD, HEAD_H = P.HORN_HEAD_D, P.HORN_WASHER_OD, P.HORN_HEAD_H + 2 * P.HORN_WASHER_T  # ISO 7045 M2 pan head + 2 x 0.3 mm DIN 125 washers


def horn_screws(part: str):
    """(solid, axis, seat face, head direction, hole centres) of every part screwed to a servo horn, in its own frame."""
    S = P.XL330
    phase = P.CRANK_B_HORN_PHASE_DEG if part == "crank_b" else 45.0
    holes = [parts.polar(S.horn_pcd / 2, phase + 90 * k) for k in range(4)]  # (y, z) or, on a Y-axis part, (z, x)
    if part == "carriage":
        y0 = P.HORN_TOP_Y
        return parts.carriage(), "y", (y0, y0 + P.CARRIAGE_SCREW_SEAT_T), 1, [(x, z) for z, x in holes if abs(x) > P.PLATE_LINK_T / 2 + 1.5]
    if part == "thumb_carriage":
        return parts.thumb_carriage(), "y", (0.0, P.THUMB_BED_T), 1, [(x, z) for z, x in holes]
    is_crank = part in ("crank_b", "crank_c", "crank_ip")
    x0 = 0.0 if is_crank else {"thumb_link1": P.THUMB_LINK1_X - P.PLATE_LINK_T / 2, "thumb_link2": -P.PLATE_LINK_T / 2}[part]
    t = P.CRANK_T if is_crank else P.PLATE_LINK_T
    if part == "crank_b":
        solid = parts.crank(P.CRANK_B, horn_phase_deg=P.CRANK_B_HORN_PHASE_DEG)
    elif part == "crank_c":
        solid = parts.crank(P.CRANK_C)
    elif part == "crank_ip":
        solid = parts.crank(P.THUMB_IP_CRANK, tip_d=P.PIN_BORE)
    else:
        solid = getattr(parts, part)()
    head = 1 if is_crank else -1  # a crank's screws go in from its outer face; the thumb links' from -X
    return solid, "x", (x0, x0 + t), head, holes


@pytest.mark.parametrize("part", ["carriage", "thumb_carriage", "thumb_link1", "thumb_link2", "crank_b", "crank_c", "crank_ip"])
def test_every_horn_screw_has_a_full_seat_and_room_for_its_head(part):
    """Neon review 2026-12-02, C25: under each horn screw's head the part is solid, and nothing of the part stands
    in the way of its washers and head above it (a tie slot ran through one seat of thumb_carriage)."""
    solid, axis, (a0, a1), head, centres = horn_screws(part)
    cyl = parts.cyl_y if axis == "y" else parts.cyl_x
    face = a1 if head > 0 else a0
    washer_od = P.CARRIAGE_WASHER_OD if part == "carriage" else WASHER_OD
    seat_r = max(washer_od / 2, P.M2_CLEAR / 2 + P.MIN_WALL)  # full washer seat & >= MIN_WALL edge ligament (CARBON-R3-5)
    head_h = (P.CARRIAGE_HORN_HEAD_H + P.HORN_WASHER_T) if part == "carriage" else HEAD_H
    room_r = (washer_od / 2 + 0.30) if part == "carriage" else (washer_od / 2)  # OPUS-R13-1: >= 0.30 mm (> SERVO_POCKET_CLEAR) carriage washer-rib radial clearance
    for u, v in centres:
        seat = cyl(seat_r, a0, a1, u, v).cut(cyl(P.M2_CLEAR / 2, a0 - 1, a1 + 1, u, v))
        lo, hi = sorted((face, face + head * head_h))
        room = cyl(room_r, lo + (0.01 if head > 0 else 0.0), hi - (0.01 if head < 0 else 0.0), u, v)  # off the seat face
        assert solid.intersect(seat).val().Volume() == pytest.approx(seat.val().Volume(), rel=1e-3), (part, u, v)
        assert solid.intersect(room).val().Volume() < 1e-6, (part, u, v)


def test_strap_slots_and_clamp_inserts_leave_printable_walls():
    """Neon review 2026-12-02, M23: the ulnar strap slots left a 1.0 mm bar to the deck's edge, and the clamp's M2
    inserts 0.7 mm of PETG in its 5 mm legs."""
    half = P.STRAP_SLOT[1] / 2
    for x, _ in (*P.WRIST_SLOTS, *P.PALM_SLOTS):
        assert min(x - half - P.PLATE_X[0], P.PLATE_X[1] - (x + half)) >= P.STRAP_BAR, x
    xi, xo = P.CLAMP_LEG_X
    assert min(xo - xi, P.CLAMP_Z[1] - P.CLAMP_Z[0]) - P.M2_INSERT_OD >= 2 * P.MIN_WALL
    c = P.SERVO_POCKET_CLEAR + P.RIM_T  # the clamp's legs stand between the deck's rims, clear of them
    assert parts.a_body("index")[1] + c < xi and xo < parts.t1_body()[0] - c
    assert -xi < parts.a_body("ring")[0] - c


def test_the_build_guide_covers_what_waits_on_the_owner():
    """Neon review 2026-12-02 (C24, M23, glove1 minor ring saddle): printed upside down, the cover's roof stands on
    its camera tab; the thin walls the owner has yet to decide on get a careful press and a proof pull; the caps are
    made for the index and middle fingers; the camera stays off its tab."""
    a = (ROOT / "docs" / "assembly.md").read_text()
    tab = trimesh.load(ROOT / "stl" / "rack_cover.stl", force="mesh").bounds[1][1] - (P.COVER_Y + P.COVER_T)
    assert f"Print `rack_cover` upside down, posts up, on supports from the bed: its camera tab stands {tab:.0f} mm" in a
    assert f"A cover post leaves {(P.COVER_POST - P.M3_INSERT_OD) / 2:.1f} mm of plastic round its insert" in a
    assert f"along the {P.PLATE_LINK_T:g} mm plate and leaves {(P.PLATE_LINK_T - P.M2_TAP) / 2:.1f} mm" in a
    for hand in P.HANDS.values():
        r = hand.radii
        assert r["index"][1] == r["middle"][1] and math.isclose(r["index"][1] - r["ring"][1], 0.5), hand.name
    assert f"the ring finger's cap with foam split to {P.SADDLE_PAD + 0.5:g} mm" in a
    assert "Do not bolt the camera to the tab" in a
    decisions = (ROOT / "docs" / "decisions.md").read_text()  # the deck widened for its ulnar strap bar
    assert f"A {P.PLATE_X[1] - P.PLATE_X[0]:g} x {P.PLATE_Z[1] - P.PLATE_Z[0]:g} x 3 mm plate" in decisions


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="owner's decision (Neon review 2026-12-02, M23): the cover posts sit 0.25 mm "
                   "from the rack pockets' rims, so a wider post means moving its screw, which the deck and the arm "
                   "adapter share")
def test_cover_post_inserts_leave_printable_walls():
    assert P.COVER_POST - P.M3_INSERT_OD >= 2 * P.MIN_WALL


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="owner's decision (Neon review 2026-12-02, C24): finger link2 is a "
                   "2.5 mm plate and its M2 stud is tapped along the plate, leaving 0.4 mm each side; a boss or a "
                   "stud across the plate changes the part")
def test_stud_holes_leave_printable_walls():
    assert min(P.PLATE_LINK_T, P.LINK_W) - P.M2_TAP >= 2 * P.MIN_WALL, "link2"


def _thumb_link2_collar_walls(tl2) -> tuple[dict[str, float], float]:
    """Measure the four directional walls (+X, -X, +Y, -Y) around the Axis-3 PIN_BORE strictly above the 2.5 mm
    bridge (z in [z_col0 + 2.6, z_col1 - 0.1]) plus full-collar 360-deg MIN_WALL solid annulus coverage (OPUS-R6-4)."""
    z_col1 = P.THUMB_LINK2 - P.BALL_LINK_STEM_LEN - 0.4
    z_col0 = z_col1 - P.THUMB_COLLAR_LEN
    bb = tl2.intersect(parts.box(-5.0, 5.0, -5.0, 5.0, z_col0 + 2.6, z_col1 - 0.1)).val().BoundingBox()
    r_bore = P.PIN_BORE / 2.0
    walls = {
        "+x": bb.xmax - r_bore,
        "-x": -bb.xmin - r_bore,
        "+y": bb.ymax - r_bore,
        "-y": -bb.ymin - r_bore,
    }
    ann = parts.cyl_z(r_bore + P.MIN_WALL, z_col0 + 0.1, z_col1 - 0.1, 0.0, 0.0).cut(
        parts.cyl_z(r_bore + 0.02, z_col0, z_col1, 0.0, 0.0)
    )
    ann_ratio = tl2.intersect(ann).val().Volume() / ann.val().Volume()
    return walls, ann_ratio


def test_thumb_link2_collar_leaves_printable_walls():
    """NEON-R5-5 / CARBON-R5-4 / OPUS-R6-4: thumb_link2's 6.0 x 7.2 mm Axis 3 thrust collar leaves >= MIN_WALL
    in BOTH +X/-X and +Y/-Y around PIN_BORE (measured above the 2.5 mm bridge so the 10 mm bridge/rails never mask
    thin Y walls or off-centre X thinning), verified with synthetic thin-Y and thin-+X collar mutants."""
    tl2 = parts.thumb_link2()
    walls, ann_ratio = _thumb_link2_collar_walls(tl2)
    assert min(walls.values()) >= P.MIN_WALL - 1e-3, walls
    assert ann_ratio >= 0.999, f"360-deg MIN_WALL collar annulus incomplete ({ann_ratio:.4f})"

    # Mutation self-check (OPUS-R6-4): synthetic thin-Y (0.425 mm) and off-centre thin-+X (1.025 mm) collars MUST fail
    z_col1 = P.THUMB_LINK2 - P.BALL_LINK_STEM_LEN - 0.4
    z_col0 = z_col1 - P.THUMB_COLLAR_LEN
    thin_y = tl2.cut(parts.box(-5.0, 5.0, 2.0, 5.0, z_col0 + 2.5, z_col1 + 0.5)).cut(
        parts.box(-5.0, 5.0, -5.0, -2.0, z_col0 + 2.5, z_col1 + 0.5)
    )
    thin_px = tl2.cut(parts.box(2.6, 5.0, -5.0, 5.0, z_col0 - 0.5, z_col1 + 0.5))
    for label, mutant in (("thin_y_0.425mm", thin_y), ("thin_+x_1.025mm", thin_px)):
        mwalls, mratio = _thumb_link2_collar_walls(mutant)
        assert min(mwalls.values()) < P.MIN_WALL - 0.05 and mratio < 0.995, (
            f"collar wall check failed to reject {label}: walls={mwalls}, ann_ratio={mratio:.4f}"
        )


def test_almost_no_mass_rides_on_the_fingers():
    """Decisions O2: the servos stay on the back of the hand; a finger carries its cap only."""
    mass = {r["part"]: float(r["mass_g"]) for r in MANIFEST}
    for size in P.SIZES:
        assert mass[f"saddle_{size}"] < 3.0
    arm = sum(mass[p] for p in ("link1", "idler", "coupler", "link2"))
    assert arm < 12.0  # the whole moving arm of one finger, against 36 g for two servos on the finger
