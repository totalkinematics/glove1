"""Clash and pinch acceptance (docs/spec.md; docs/safety.md S3; decisions K4).

The committed STLs, the servos and the pushrods are posed by cad/assembly.py for a hand size and a hand
pose; FCL finds contacts on the real meshes. A pose the hand cannot make (two digits, or something strapped
to a digit, passing through each other) is skipped, never passed: each sweep says how many it kept.
"""

from __future__ import annotations

import csv
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import trimesh

from cad import assembly as A
from cad import check
from cad import kinematics as K
from cad import parameters as P
from tests.test_cad import random_pose

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = 9  # per joint, endpoints included
FLEX = lambda mcp, pip: {f"{f}_{j}": v for f in P.FINGERS for j, v in (("mcp", mcp), ("pip", pip))}  # noqa: E731
GRASPS = {
    "fist": FLEX(90, 100), "half_fist": FLEX(45, 50), "hook": FLEX(0, 100), "flat_90": FLEX(90, 0),
    "hyperextended": FLEX(-10, 0), "spread": {"index_abd": 15, "ring_abd": -15},
    "all_radial": {"index_abd": 15, "middle_abd": 10, "ring_abd": 10},
    "all_ulnar": {"index_abd": -10, "middle_abd": -10, "ring_abd": -15},
    "index_alone": {"index_mcp": 90, "index_pip": 100}, "middle_alone": {"middle_mcp": 90, "middle_pip": 100},
    "ring_alone": {"ring_mcp": 90, "ring_pip": 100},
    "thumb_out": {"thumb_opp": P.THUMB_OPP[0], "thumb_abd": 50, "thumb_mcp": 0, "thumb_ip": 0},
    "thumb_in": {"thumb_opp": P.THUMB_OPP[0], "thumb_abd": 0, "thumb_mcp": 0, "thumb_ip": 0},
    "thumb_opposed_open": {"thumb_opp": 80, "thumb_abd": 50, "thumb_mcp": 0, "thumb_ip": 0},
    "thumb_opposed_flexed": {"thumb_opp": 80, "thumb_abd": 50, "thumb_mcp": 60, "thumb_ip": 80},
    "fist_thumb_out": {**FLEX(90, 100), "thumb_opp": P.THUMB_OPP[0], "thumb_abd": 50},
}  # fmt: skip


@pytest.fixture(scope="module", params=P.SIZES)
def scene(request) -> check.Scene:
    return check.Scene(request.param)


def clean(scene: check.Scene, q) -> list:
    return [*scene.clashes(q), *scene.pinch(q)]


def test_every_print_is_placed_at_its_manifest_quantity():
    with open(ROOT / "stl" / "manifest.csv", newline="") as fh:
        rows = {r["part"]: r for r in csv.DictReader(fh)}
    worn_only = {p for p, r in rows.items() if r["use"] != "execution"}
    sized = {p for p in worn_only if p.rsplit("_", 1)[-1] in P.SIZES}
    for size in P.SIZES:
        used = Counter(i.shape for i in A.instances(size) if i.shape != "servo")
        expected = (worn_only - sized) | {p for p in sized if p.endswith(f"_{size}")}
        assert set(used) == expected
        for part in expected:
            assert used[part] == int(rows[part]["qty"]), part
        assert sum(i.shape == "servo" for i in A.instances(size)) == len(P.JOINTS)
    assert {p for p, r in rows.items() if r["use"] == "execution"} == {"arm_adapter", "standin_hand_M"}


def test_only_the_parts_strapped_to_the_skin_are_left_out_of_the_pinch_check(scene):
    """Neon review 2026-12-02, M23: pinch() left out every part riding on a digit, the thumb's IP servo, crank and
    coupler too, which move against the thumb and the fingers and are strapped to no skin."""
    strapped = {i.name for i in scene.instances if i.name.endswith("_saddle") or i.name == "thumb_ip_link"}
    assert set(scene.fixed._objs) == {i.name for i in scene.instances} - strapped
    assert {"servo_thumb_ip", "thumb_ip_crank", "thumb_ip_coupler"} <= set(scene.fixed_no_deck._objs)


def test_home_pose_is_clear(scene):
    assert scene.feasible() and clean(scene, None) == []
    assert scene.bore_intrusions() == []
    assert scene.self_digit_clashes() == []


def test_strapped_parts_clear_their_own_bore_and_adjacent_phalanges(scene):
    """Audit 2026-12-07 (GLOVE1-CAD-2): strapped parts must not intrude inside their phalanx's foam bore
    or hit an adjacent phalanx of the same digit across flexion sweeps."""
    assert scene.bore_intrusions() == []
    for f in P.FINGERS:
        for pip in np.linspace(*P.FINGER_PIP, SAMPLES):
            assert scene.self_digit_clashes({f"{f}_pip": float(pip)}) == [], (scene.size, f, pip)
    for mcp in np.linspace(*P.THUMB_MCP, 5):
        for ip in np.linspace(*P.THUMB_IP, 5):
            assert scene.self_digit_clashes({"thumb_mcp": float(mcp), "thumb_ip": float(ip)}) == [], (scene.size, mcp, ip)


def sweep_pose(joint: str, value: float) -> dict[str, float]:
    """One joint at a value. A finger cannot abduct alone through its neighbour, so the fingers fan together:
    each takes the same angle within its own range, and none overtakes the finger ahead of it."""
    q = {joint: value}
    if joint.removesuffix("_abd") in P.FINGERS and value:
        ahead = None
        for f in P.FINGERS if value > 0 else reversed(P.FINGERS):  # from the leading finger back
            angle = min(max(value, P.FINGER_ABD[f][0]), P.FINGER_ABD[f][1])
            ahead = angle if ahead is None else (min(angle, ahead) if value > 0 else max(angle, ahead))
            q[f"{f}_abd"] = ahead
    return q


@pytest.mark.parametrize("joint", K.HAND_NAMES)
def test_each_hand_joint_sweeps_its_range_without_clash_or_pinch(scene, joint):
    lo, hi = K.HAND_RANGE[joint]
    kept, bad = 0, {}
    for v in np.linspace(lo, hi, SAMPLES):
        q = sweep_pose(joint, float(v))
        if not scene.feasible(q):
            continue  # fingers pressed through each other: the hand cannot go there
        kept += 1
        if hits := clean(scene, q):
            bad[round(float(v), 1)] = hits
    assert kept >= SAMPLES - 2 and not bad, (kept, bad)


@pytest.mark.parametrize("grasp", GRASPS)
def test_grasps_are_clear(scene, grasp):
    assert scene.feasible(GRASPS[grasp]), "the hand model cannot make this grasp"
    assert clean(scene, GRASPS[grasp]) == []


def test_random_poses_are_clear(scene):
    rng, kept, bad = random.Random(11), 0, {}
    for i in range(220):
        q = random_pose(rng)
        if not scene.feasible(q):
            continue
        kept += 1
        if hits := clean(scene, q):
            bad[i] = hits
    assert kept >= 50 and not bad, (kept, bad)


def in_firmware_limits(size: str, q) -> bool:
    """True if every servo angle of the pose lies inside the independent per-servo box (parameters.JOINTS).
    Checks ONLY the servo box — NOT HAND_RANGE or abd_range; use Scene.admissible(q) for the full domain."""
    return check.in_firmware_limits(size, q)


def corner_poses(finger: str):
    """One finger at the corners of its range, hyperextension with full spread included; its neighbours fan
    with it as in sweep_pose (plus max feasible radial-ring / ulnar-index spread past middle's ±10 deg cap so
    radial-ring and ulnar-index corners are never silently skipped, CARBON-R7-1)."""
    for mcp in (P.FINGER_MCP[0], -5.0, 0.0, P.ABD_FREE_MCP, P.FINGER_MCP[1]):
        lo, hi = K.abd_range(finger, mcp)
        abds = sorted({lo, 0.0, hi} | ({-12.0} if lo < -12.0 else set()) | ({12.0} if hi > 12.0 else set()))
        for abd in abds:
            for pip in (P.FINGER_PIP[0], 20.0, 50.0, P.FINGER_PIP[1]):
                q = sweep_pose(f"{finger}_abd", abd) if abd else {}
                q.update({f"{finger}_mcp": mcp, f"{finger}_pip": pip})
                yield q
                if abd and q.get(f"{finger}_abd", 0.0) != abd:
                    qf = {**q, f"{finger}_abd": abd}
                    yield qf


@pytest.mark.parametrize("finger", P.FINGERS)
def test_finger_range_corners_inside_the_firmware_limits_are_clear(scene, finger):
    """Neon review 2026-12-02, C23: every corner the hand can make and the firmware allows is clear."""
    kept, bad = 0, {}
    for q in corner_poses(finger):
        if not scene.admissible(q):
            continue
        kept += 1
        if hits := clean(scene, q):
            bad[tuple(round(q.get(f"{finger}_{j}", 0.0), 1) for j in ("abd", "mcp", "pip"))] = hits
    assert kept >= 30 and not bad, (kept, bad)


def test_multi_finger_antagonistic_corners_are_clear(scene):
    """Audit 2026-12-07 (GLOVE1-CAD-14): simultaneous opposing multi-finger + thumb corners (not just single-finger)."""
    poses = [
        {"index_mcp": 90, "index_pip": 100, "middle_mcp": -10, "middle_pip": 0, "ring_mcp": 90, "ring_pip": 100},
        {"index_mcp": -10, "index_pip": 0, "middle_mcp": 90, "middle_pip": 100, "ring_mcp": -10, "ring_pip": 0},
        {"index_abd": 15, "index_mcp": 0, "index_pip": 100, "middle_mcp": 90, "middle_pip": 0, "ring_abd": -15, "ring_mcp": 0, "ring_pip": 100},
        {"index_mcp": 90, "index_pip": 100, "middle_mcp": 45, "middle_pip": 50, "ring_mcp": -10, "ring_pip": 0, "thumb_opp": 80, "thumb_abd": 50, "thumb_mcp": 60, "thumb_ip": 80},
        {"index_abd": 15, "index_mcp": -10, "index_pip": 0, "middle_abd": 0, "middle_mcp": 90, "middle_pip": 100, "ring_abd": -15, "ring_mcp": -10, "ring_pip": 0, "thumb_opp": 15, "thumb_abd": 50, "thumb_mcp": 0, "thumb_ip": 0},
        {"index_mcp": 0, "index_pip": 100, "middle_mcp": 0, "middle_pip": 0, "ring_mcp": 90, "ring_pip": 100, "thumb_opp": 60, "thumb_abd": 30, "thumb_mcp": 40, "thumb_ip": 60},
    ]
    kept, bad = 0, {}
    for i, q in enumerate(poses):
        if not scene.admissible(q):
            continue
        kept += 1
        if hits := clean(scene, q):
            bad[i] = hits
    assert kept >= 4 and not bad, (kept, bad)


def test_adjacent_finger_driven_balls_and_rods_clear_each_other(scene):
    """Audit 2026-12-07 (NEON-R3-1, CARBON-R4-1): adjacent fingers' shoulder-axle driven ball links
    (index_rod_C_arm <-> middle_rod_B_arm and middle_rod_C_arm <-> ring_rod_B_arm) must have
    zero hard collisions and keep >= ROD_CLEARANCE across ALL feasible fanned & pairwise poses on M and L."""
    # Exact NEON-R3-1, CARBON-R4-1, and OPUS-R8-3 counterexample & witness poses
    explicit = [
        ("middle_hook_ring_flex_mcp>=0", {"middle_abd": 0.0, "middle_mcp": 10.0, "middle_pip": 100.0, "ring_abd": 6.0, "ring_mcp": 50.0, "ring_pip": 30.0}),
        ("middle_hook_ext_ring_flex", {"middle_abd": 0.0, "middle_mcp": -10.0, "middle_pip": 100.0, "ring_abd": 5.25, "ring_mcp": 35.0, "ring_pip": 30.0}),
        ("index_ext_middle_curl", {"index_abd": 0.0, "index_mcp": -10.0, "index_pip": 0.0, "middle_abd": 5.0, "middle_mcp": 45.0, "middle_pip": 100.0}),
        ("carbon_r4_1_fanned_mcp20", {"index_abd": 15.0, "middle_abd": 10.0, "middle_mcp": -10.0, "middle_pip": 100.0, "ring_abd": 15.0, "ring_mcp": 20.0, "ring_pip": 100.0}),
        ("carbon_r4_1_fanned_mcp15", {"index_abd": 15.0, "middle_abd": 10.0, "middle_mcp": -10.0, "middle_pip": 100.0, "ring_abd": 15.0, "ring_mcp": 15.3, "ring_pip": 100.0}),
        ("carbon_r4_1_fanned_no_hyper", {"index_abd": 15.0, "middle_abd": 10.0, "middle_mcp": 0.0, "middle_pip": 100.0, "ring_abd": 15.0, "ring_mcp": 20.0, "ring_pip": 100.0}),
        ("opus_r8_adj_m", {"middle_abd": 10.0, "middle_mcp": -10.0, "middle_pip": 99.755, "ring_abd": 15.0, "index_abd": 14.96, "ring_mcp": 2.675, "ring_pip": 99.824}),
        ("opus_r8_adj_m_grid", {"middle_abd": 10.0, "middle_mcp": -10.0, "middle_pip": 100.0, "ring_abd": 15.0, "index_abd": 15.0, "ring_mcp": 2.5, "ring_pip": 100.0}),
        ("opus_r8_adj_l", {"middle_abd": 10.0, "middle_mcp": -10.0, "middle_pip": 98.572, "ring_abd": 14.946, "index_abd": 14.96, "ring_mcp": 2.34, "ring_pip": 82.077}),
        ("w3_min12_adj_m", {"index_abd": 15.0, "middle_abd": 10.0, "middle_mcp": -10.0, "middle_pip": 100.0, "ring_abd": 15.0, "ring_mcp": 1.634, "ring_pip": 100.0}),
        ("w3_min12_adj_l", {"middle_abd": 10.0, "middle_mcp": -10.0, "middle_pip": 98.542, "ring_abd": 14.975, "index_abd": 14.96, "ring_mcp": 2.410, "ring_pip": 81.973}),
    ]
    adj_floor = P.ADJ_DRIVEN_BALL_MIN_CLEARANCE_MM[scene.size]
    assert adj_floor >= P.ROD_CLEARANCE, (scene.size, adj_floor)
    for label, q in explicit:
        must_be_feasible = (
            scene.size == "M"
            or label.startswith("carbon_r4_1_")
            or (scene.size == "L" and label in ("opus_r8_adj_l", "w3_min12_adj_l"))
        )
        if must_be_feasible:
            assert scene.admissible(q), (scene.size, label)
        elif not scene.admissible(q):
            continue
        assert scene.clashes(q) == [], (scene.size, label, scene.clashes(q))
        gaps = scene.inter_finger_rod_gaps(q)
        for pair in (("index_rod_C_arm", "middle_rod_B_arm"), ("middle_rod_C_arm", "ring_rod_B_arm")):
            assert gaps[pair] >= P.ROD_CLEARANCE, (scene.size, label, pair, gaps[pair])
            assert gaps[pair] >= adj_floor, (scene.size, label, pair, gaps[pair], adj_floor)

    # Pairwise sweep across adjacent finger corners with the third finger fanned out so full radial/ulnar spread is feasible
    kept = 0
    tightest: list[tuple[float, tuple[str, str], dict[str, float]]] = []
    hand = P.HANDS[scene.size]
    for fa, fb, fan_others in (
        ("index", "middle", ({"ring_abd": 0.0}, {"ring_abd": -15.0})),
        ("middle", "ring", ({"index_abd": 0.0}, {"index_abd": 15.0})),
    ):
        pair_key = (f"{fa}_rod_C_arm", f"{fb}_rod_B_arm")
        # Precompute single-finger arm angles & driven balls so pairwise sweep is O(N) fast
        states_a, states_b = [], []
        for mcp in (-10.0, 0.0, 10.0, 20.0, 50.0, 90.0):
            lo, hi = K.abd_range(fa, mcp)
            for abd in sorted({lo, 0.0, hi}):
                for pip in (0.0, 50.0, 100.0):
                    ang = K.arm_ik(K.ARMS[fa], K.saddle_ball(K.finger_frames(hand, fa, abd, mcp, pip)["middle"], P.SADDLE_RHO, P.SADDLE_ETA_DEG))
                    states_a.append((abd, mcp, pip, K.driven_ball(K.ARMS[fa], K.RODS[fa, "C"], *ang)))
        for mcp in (-10.0, 0.0, 2.5, 5.0, 10.0, 15.0, 20.0, 35.0, 50.0, 90.0):
            lo, hi = K.abd_range(fb, mcp)
            for abd in sorted({lo, 0.0, hi}):
                for pip in (0.0, 30.0, 50.0, 82.0, 100.0):
                    ang = K.arm_ik(K.ARMS[fb], K.saddle_ball(K.finger_frames(hand, fb, abd, mcp, pip)["middle"], P.SADDLE_RHO, P.SADDLE_ETA_DEG))
                    states_b.append((abd, mcp, pip, K.driven_ball(K.ARMS[fb], K.RODS[fb, "B"], *ang)))
        for abda, mcpa, pipa, arm_c in states_a:
            for abdb, mcpb, pipb, arm_b in states_b:
                gap = float(np.linalg.norm(arm_c - arm_b)) - P.BALL_LINK_D
                for fan in fan_others:
                    q = {
                        **fan,
                        f"{fa}_abd": abda, f"{fa}_mcp": mcpa, f"{fa}_pip": pipa,
                        f"{fb}_abd": abdb, f"{fb}_mcp": mcpb, f"{fb}_pip": pipb,
                    }
                    if check.hand_gap(scene.size, q) < 0:
                        continue
                    kept += 1
                    if gap < P.ROD_CLEARANCE and scene.admissible(q):
                        pytest.fail(f"({scene.size}, {pair_key}, gap={gap:.3f} mm < {P.ROD_CLEARANCE}, {q})")
                    tightest.append((gap, pair_key, q))
                    break
    assert kept >= 500, (scene.size, kept)
    # Run full 3D Scene.clashes() on the 8 tightest admissible pairwise poses
    tightest.sort(key=lambda t: t[0])
    checked_3d = 0
    for gap, pair_key, q in tightest:
        if scene.admissible(q):
            assert gap >= adj_floor, (scene.size, pair_key, round(gap, 4), adj_floor, q)
            assert scene.clashes(q) == [], (scene.size, pair_key, q, scene.clashes(q))
            checked_3d += 1
            if checked_3d >= 8:
                break
    assert checked_3d >= 8, (scene.size, checked_3d)


def test_no_intra_link_mesh_overlaps(scene):
    """Audit 2026-12-07 (GLOVE1-CAD-14): parts mounted on the same rigid link must not overlap in volume."""
    assert scene.intra_link_overlaps() == []


@pytest.mark.parametrize("finger", P.FINGERS)
def test_pushrods_ball_links_and_cranks_keep_their_clearance_over_the_whole_range(scene, finger):
    """Neon review 2026-12-02, C23 & NEON-R5-3: the back row's rod flies over the front row's crank and its ball link.
    Over a dense grid of the finger's range (MCP every 5 deg, PIP every 10, five abductions; its rods depend on nothing
    else) the two rods, their four ball links and the other row's crank stay ROD_CLEARANCE apart. A pose is kept if
    EITHER the solo finger pose OR the fanned sweep_pose is feasible, so valid ulnar-ring / radial-index corners such
    as Size L ring (-15, -10, 100) are never masked by sweep_pose()."""
    worst = {}
    for mcp in np.arange(P.FINGER_MCP[0], P.FINGER_MCP[1] + 0.01, 5.0):
        lo, hi = K.abd_range(finger, mcp)
        for abd in np.linspace(lo, hi, 5):
            for pip in np.arange(P.FINGER_PIP[0], P.FINGER_PIP[1] + 0.01, 10.0):
                q_solo = {f"{finger}_abd": float(abd), f"{finger}_mcp": float(mcp), f"{finger}_pip": float(pip)}
                q_sweep = None
                if abd:
                    q_sweep = sweep_pose(f"{finger}_abd", float(abd))
                    q_sweep.update({f"{finger}_mcp": float(mcp), f"{finger}_pip": float(pip)})
                gaps = scene.rod_gaps(finger, q_solo)
                for name, gap in gaps.items():
                    if gap >= worst.get(name, (math.inf,))[0]:
                        continue
                    if gap >= P.ROD_CLEARANCE:
                        if check.hand_gap(scene.size, q_solo) >= 0 or (q_sweep is not None and check.hand_gap(scene.size, q_sweep) >= 0):
                            worst[name] = (round(gap, 3), (round(float(abd), 1), float(mcp), float(pip)))
                    elif scene.feasible(q_solo) or (q_sweep is not None and scene.feasible(q_sweep)):
                        worst[name] = (round(gap, 3), (round(float(abd), 1), float(mcp), float(pip)))
    assert len(worst) == 4 and all(gap >= P.ROD_CLEARANCE for gap, _ in worst.values()), worst
    # Explicit NEON-R5-3 regression pin: solo Size L ring (-15, -10, 100) is feasible and in firmware limits
    if finger == "ring":
        q_r5 = {"ring_abd": -15.0, "ring_mcp": -10.0, "ring_pip": 100.0}
        assert scene.feasible(q_r5) and in_firmware_limits(scene.size, q_r5), (scene.size, q_r5)
        gaps_r5 = scene.rod_gaps("ring", q_r5)
        assert all(g >= P.ROD_CLEARANCE for g in gaps_r5.values()), (scene.size, q_r5, gaps_r5)


D405, TRACKER = (42.0, 42.0, 23.0), (70.9, 79.0, 44.1)  # bom/excluded.csv, x y z as mounted


def accessories() -> dict:
    """The camera on the cover's front tab (its bolts at the tab's holes, looking forward) and the tracker on the
    tracker boss, as boxes in the deck frame (cad/parts.py rack_cover)."""
    y1, cz = P.COVER_Y + P.COVER_T, sum(P.COVER_Z) / 2
    w, h, d = D405
    tw, tl, th = TRACKER
    return {"camera": check._box(((-w / 2, w / 2), (y1 + 10 - h / 2, y1 + 10 + h / 2), (P.COVER_Z[1], P.COVER_Z[1] + d))),
            "tracker": check._box(((-tw / 2, tw / 2), (y1 + 3.5, y1 + 3.5 + th), (cz - tl / 2, cz + tl / 2)))}  # fmt: skip


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="owner's decision (Neon review 2026-12-02, M23): on the cover's "
                   "tab, with its threads at mid-height (assumed), the D405 hangs 8.5 mm below the cover, through the "
                   "index and middle back-row pushrods; a taller tab, a bracket or another place changes the cover")
def test_the_camera_on_its_tab_clears_the_pushrods(scene):
    camera = trimesh.collision.CollisionManager()
    camera.add_object("camera", accessories()["camera"])
    for q in (None, *GRASPS.values()):
        for name, (p0, p1) in A.rods(scene.size, q).items():
            assert not camera.in_collision_single(check._capsule(*check.rod_capsule(p0, p1))), (name, q)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="owner's decision (Neon review 2026-12-02, M23): as a box "
                   "on its boss, the tracker reaches 10 to 14 mm past the cover's front edge, over the camera tab and "
                   "the camera; its real underside may clear the tab, which assembly step 7.5 checks")
def test_the_tracker_on_its_boss_clears_the_camera_tab_and_the_camera():
    boxes = accessories()
    y1 = P.COVER_Y + P.COVER_T
    tab = check._box(((-16.0, 16.0), (y1, y1 + 16.0), (P.COVER_Z[1] - 3.0, P.COVER_Z[1])))  # cad/parts.py rack_cover
    tracker = trimesh.collision.CollisionManager()
    tracker.add_object("tracker", boxes["tracker"])
    assert not tracker.in_collision_single(tab) and not tracker.in_collision_single(boxes["camera"])


@pytest.mark.parametrize("mover,toward", [("index", -1), ("middle", 1), ("middle", -1), ("ring", 1)])
def test_fingers_close_together_until_they_touch(scene, mover, toward):
    """The glove is no wider than the fingers: a finger can be brought against its neighbour."""
    lo, hi = 0.0, 15.0
    for _ in range(12):  # bisect to the abduction at which the two fingers just touch
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if check.hand_gap(scene.size, {f"{mover}_abd": toward * mid}) > 0 else (lo, mid)
    q = {f"{mover}_abd": toward * lo}
    assert 0 <= check.hand_gap(scene.size, q) < 0.2
    assert scene.feasible(q) and clean(scene, q) == []


def test_neighbor_finger_abduction_toward_flexed_finger_clears_pinch_clearance(scene):
    """Council R10 OPUS-R10-1 & R11 CARBON-R11-1 / NEON-R11-1 / OPUS-R11-5: across all four ordered
    neighbor-finger abduction families — sweeping f_flex_mcp across (-10..90 deg) WITH f_flex_abd at BOTH
    0.0 and its inward K.abd_range limit, bisecting f_nb_abd from its away-limit toward f_flex, and running
    multi-start (1+1)-ES from BOTH mcp < 70 (abducted-flexed) and mcp >= 70 (folded) regimes across ALL arm
    bodies (carriage, idler, link1, coupler, link2, link2_barrel, saddle_ball, and pushrod arm balls/barrels) —
    every pose inside Scene.admissible(q) must clear >= NEIGHBOR_ARM_MIN_CLEARANCE_MM (all unstrapped bodies)
    and >= NEIGHBOR_LINK_MIN_CLEARANCE_MM (all printed links & barrels) on BOTH Size M and Size L."""
    link_floor = P.NEIGHBOR_LINK_MIN_CLEARANCE_MM[scene.size]
    arm_floor = P.NEIGHBOR_ARM_MIN_CLEARANCE_MM[scene.size]
    assert arm_floor > P.PINCH_CLEARANCE and link_floor >= arm_floor

    # 1. Exact OPUS-R10-1 & CARBON-R11-1 regression witnesses (including all 4 Carbon abducted-flexed witnesses + M_F4_barrel)
    explicit = [
        ("opus_r10_f4_simple", "M", {"middle_abd": -4.0, "middle_mcp": 10.0, "middle_pip": 0.0, "ring_abd": 0.0, "ring_mcp": 90.0, "ring_pip": 100.0}),
        ("opus_r10_f4_es", "M", {
            "index_abd": 1.4056, "index_mcp": 3.1631, "index_pip": 1.2289,
            "middle_abd": -4.339, "middle_mcp": 10.1778, "middle_pip": 10.8334,
            "ring_abd": 0.0, "ring_mcp": 90.0, "ring_pip": 100.0,
        }),
        ("r11_f4_flat90", "M", {"ring_mcp": 90.0, "ring_pip": 0.0, "middle_mcp": -10.0, "middle_pip": 20.0, "middle_abd": -4.27}),
        ("opus_r10_f1_simple", "M", {"index_abd": 0.0, "index_mcp": 90.0, "index_pip": 100.0, "middle_abd": 3.6}),
        ("opus_r10_f1_es", "M", {
            "index_abd": 0.0, "index_mcp": 90.0, "index_pip": 100.0,
            "middle_abd": 3.6608, "middle_mcp": 1.4350, "middle_pip": 6.8847,
            "ring_abd": 3.2323, "ring_mcp": 0.1600, "ring_pip": 1.4754,
        }),
        ("r11_f1_deep", "M", {"index_mcp": 90.0, "index_pip": 100.0, "middle_mcp": -10.0, "middle_pip": 50.0, "middle_abd": 3.71}),
        # CARBON-R11-1 explicit abducted-flexed outer-finger witnesses (previously 1.24 / 0.56 / 0.65 / 1.99 mm!)
        ("carbon_r11_M_F4_simple", "M", {"middle_abd": -0.5, "middle_mcp": -10.0, "middle_pip": 0.0, "ring_abd": 6.0, "ring_mcp": 50.0, "ring_pip": 100.0}),
        ("carbon_r11_M_F4_min", "M", {"ring_abd": 7.35, "ring_mcp": 45.5, "ring_pip": 100.0, "middle_abd": 0.44033, "middle_mcp": -10.0, "middle_pip": 0.0, "index_abd": 15.0}),
        ("carbon_r11_M_F1_min", "M", {"index_abd": -7.05, "index_mcp": 46.5, "index_pip": 100.0, "middle_abd": -0.7835, "middle_mcp": -10.0, "middle_pip": 0.0, "ring_abd": -15.0}),
        ("carbon_r11_L_F1_min", "L", {"index_abd": -8.1, "index_mcp": 43.0, "index_pip": 100.0, "middle_abd": -2.0628, "middle_mcp": -10.0, "middle_pip": 0.0, "ring_abd": -15.0}),
        # R12/R13 explicit witnesses covering OPUS-R12-3 (M F3 middle_link2, L F1 index_link2_barrel, L F3 middle_link2, L F4 ring_saddle_ball)
        # and NEON-R12-2 (M F4 ring_link2_barrel at middle_pip ~ 26-30 deg)
        ("r12_M_F4_barrel", "M", {"ring_abd": 15.0, "ring_mcp": 20.0, "ring_pip": 100.0, "middle_mcp": 0.0, "middle_pip": 20.0, "index_abd": 15.0, "middle_abd": 8.515625}),
        ("neon_r12_M_F4_barrel", "M", {"index_abd": 15.0, "middle_abd": 8.517, "middle_mcp": 0.165, "middle_pip": 30.012, "ring_abd": 15.0, "ring_mcp": 19.995, "ring_pip": 99.976}),
        ("r13_M_F4_barrel_es", "M", {"index_abd": 14.5689, "index_mcp": -2.0009, "index_pip": 0.594, "middle_abd": 8.2999, "middle_mcp": 2.7476, "middle_pip": 26.4642, "ring_abd": 14.798, "ring_mcp": 20.6701, "ring_pip": 99.9679}),
        ("opus_r12_M_F3_links", "M", {"index_abd": 0.0, "index_mcp": 70.1357, "index_pip": 55.9421, "middle_abd": -3.3552, "middle_mcp": 53.2240, "middle_pip": 84.1151, "ring_abd": 2.5079, "ring_mcp": -9.9687, "ring_pip": 5.7879}),
        ("opus_r12_L_F1_links", "L", {"index_abd": -14.991, "index_mcp": 20.029, "index_pip": 100.0, "middle_abd": -9.327, "middle_mcp": -0.172, "middle_pip": 19.726, "ring_abd": -13.912, "ring_mcp": -0.371, "ring_pip": 0.231}),
        ("r13_L_F3_links", "L", {"index_abd": 11.9904, "index_mcp": -0.6282, "index_pip": 1.0369, "middle_abd": -3.174, "middle_mcp": 54.1272, "middle_pip": 62.8213, "ring_abd": 2.1973, "ring_mcp": -10.0, "ring_pip": 0.0005}),
        ("r13_L_F4_ball", "L", {"index_abd": 14.9265, "index_mcp": -9.9484, "index_pip": 5.7563, "middle_abd": 9.3604, "middle_mcp": 1.4398, "middle_pip": 52.1645, "ring_abd": 14.7213, "ring_mcp": 20.8003, "ring_pip": 57.8669}),
    ]
    for label, req_sz, q in explicit:
        if scene.size == req_sz:
            assert scene.admissible(q), (scene.size, label, check.hand_gap(scene.size, q))
        elif not scene.admissible(q):
            continue
        assert clean(scene, q) == [], (scene.size, label, clean(scene, q))

    # Build one 3-segment CollisionManager per neighbor finger so each FCL query checks proximal/middle/distal together
    nb_mgrs: dict[str, trimesh.collision.CollisionManager] = {}
    for ff in P.FINGERS:
        mgr = trimesh.collision.CollisionManager()
        for seg in ("proximal", "middle", "distal"):
            hname = f"{ff}_{seg}"
            mgr.add_object(hname, scene._hand_caps[hname])
        nb_mgrs[ff] = mgr

    def _min_arm_pinch(q: dict[str, float], f_flex: str, f_nb: str) -> tuple[float, float]:
        """Return (min_all_unstrapped, min_links_and_barrels) over carriage, idler, link1, coupler, link2,
        link2_barrel, pushrod arm balls & barrels, and saddle_ball against all 3 segments of f_nb."""
        poses = scene.pose(q)
        caps = A.hand_capsules(scene.size, q)
        frames = scene._last_frames
        sballs = scene.saddle_balls(q)
        rods = A.rods(scene.size, q)
        hmgr = nb_mgrs[f_nb]
        for seg in ("proximal", "middle", "distal"):
            hname = f"{f_nb}_{seg}"
            hmgr.set_transform(hname, check._capsule_xform(*caps[hname][:2]))
        link_items = [
            (scene.meshes[f"{f_flex}_carriage"], poses[f"{f_flex}_carriage"]),
            (scene.meshes[f"{f_flex}_idler"], poses[f"{f_flex}_idler"]),
            (scene.meshes[f"{f_flex}_link1"], poses[f"{f_flex}_link1"]),
            (scene.meshes[f"{f_flex}_coupler"], poses[f"{f_flex}_coupler"]),
            (scene.meshes[f"{f_flex}_link2"], poses[f"{f_flex}_link2"]),
            (scene._finger_link2_barrel, frames[f"{f_flex}_link2"] @ check.finger_link2_barrel_local(f_flex)),
        ]
        for row in "BC":
            p0, p1 = rods[f"{f_flex}_rod_{row}"]
            link_items.append((scene.ball, K.trans(*p1)))
            link_items.append((scene._rod_barrel_unit, check._rod_barrel_xform(p1, p0)))
        d_links = min(float(hmgr.min_distance_single(pmesh, pxf)) for pmesh, pxf in link_items)
        d_ball = float(hmgr.min_distance_single(scene.ball, K.trans(*sballs[f_flex])))
        return min(d_links, d_ball), d_links

    def _project_nb_abd(base: dict[str, float], f_nb: str, nb_sign: float) -> dict[str, float] | None:
        nb_lo, nb_hi = K.abd_range(f_nb, base[f"{f_nb}_mcp"])
        away_a = nb_lo if nb_sign > 0 else nb_hi
        toward_a = nb_hi if nb_sign > 0 else nb_lo
        if check.hand_gap(scene.size, {**base, f"{f_nb}_abd": away_a}) < 0:
            return None
        q_tow = {**base, f"{f_nb}_abd": toward_a}
        if check.hand_gap(scene.size, q_tow) >= 0 and scene.feasible(q_tow):
            a_ok = toward_a
        else:
            a_ok, a_bad = away_a, toward_a
            for _ in range(8):
                mid = 0.5 * (a_ok + a_bad)
                qm = {**base, f"{f_nb}_abd": mid}
                if check.hand_gap(scene.size, qm) >= 0 and scene.feasible(qm):
                    a_ok = mid
                else:
                    a_bad = mid
        qt = {**base, f"{f_nb}_abd": a_ok}
        return qt if scene.admissible(qt) else None

    # Verify explicit OPUS-R12-3 & NEON-R12-2 witnesses directly against link_floor, arm_floor & RING_LINK2_BARREL_MIN_CLEARANCE_MM
    witness_pairs = {
        "r12_M_F4_barrel": ("ring", "middle"),
        "neon_r12_M_F4_barrel": ("ring", "middle"),
        "r13_M_F4_barrel_es": ("ring", "middle"),
        "opus_r12_M_F3_links": ("middle", "ring"),
        "opus_r12_L_F1_links": ("index", "middle"),
        "r13_L_F3_links": ("middle", "ring"),
        "r13_L_F4_ball": ("ring", "middle"),
    }
    for label, req_sz, q in explicit:
        if scene.size != req_sz or label not in witness_pairs:
            continue
        ff, fn = witness_pairs[label]
        w_all, w_links = _min_arm_pinch(q, ff, fn)
        assert w_all >= arm_floor, (scene.size, label, w_all, arm_floor)
        assert w_links >= link_floor, (scene.size, label, w_links, link_floor)
        if "barrel" in label:
            assert w_links >= P.RING_LINK2_BARREL_MIN_CLEARANCE_MM, (scene.size, label, w_links)

    # 2. All 4 ordered finger-pair abduction families sweeping BOTH f_flex_abd=0 and inward K.abd_range limit
    #    across f_flex_mcp in (-10, 0, 20, 35, 45, 50, 65, 90) and intermediate f_pip/n_pip, projecting f_nb_abd
    #    onto the admissible hand_gap >= 0 boundary (OPUS-R12-3).
    families = (
        ("F1_index_mid", "index", "middle", +1.0, -1.0),
        ("F2_mid_index", "middle", "index", -1.0, +1.0),
        ("F3_mid_ring", "middle", "ring", +1.0, -1.0),
        ("F4_ring_mid", "ring", "middle", -1.0, +1.0),
    )
    rng = random.Random(20261208)
    f_keys = [f"{ff}_{j}" for ff in P.FINGERS for j in ("abd", "mcp", "pip")]
    total_kept = 0
    overall_min_all = math.inf
    overall_min_links = math.inf
    for fname, f_flex, f_nb, nb_sign, fl_sign in families:
        best_lt70 = (math.inf, None)
        best_ge70 = (math.inf, None)
        best_lt70_links = (math.inf, None)
        best_ge70_links = (math.inf, None)
        fam_kept = 0
        other = (set(P.FINGERS) - {f_flex, f_nb}).pop()
        other_abd = 15.0 if other == "index" else (-15.0 if other == "ring" else 0.0)
        for f_mcp in (-10.0, 0.0, 20.0, 35.0, 45.0, 50.0, 65.0, 90.0):
            fl_lo, fl_hi = K.abd_range(f_flex, f_mcp)
            fl_abds = sorted({0.0, fl_lo if fl_sign < 0 else fl_hi})
            for f_abd in fl_abds:
                for f_pip in (0.0, 60.0, 85.0, 100.0):
                    for n_mcp in (-10.0, 0.0, 20.0):
                        for n_pip in (0.0, 20.0, 30.0, 50.0, 100.0):
                            base = {
                                f"{f_flex}_abd": f_abd, f"{f_flex}_mcp": f_mcp, f"{f_flex}_pip": f_pip,
                                f"{f_nb}_mcp": n_mcp, f"{f_nb}_pip": n_pip,
                                f"{other}_abd": other_abd,
                            }
                            qt = _project_nb_abd(base, f_nb, nb_sign)
                            if qt is None:
                                continue
                            fam_kept += 1
                            total_kept += 1
                            d_all, d_links = _min_arm_pinch(qt, f_flex, f_nb)
                            overall_min_all = min(overall_min_all, d_all)
                            overall_min_links = min(overall_min_links, d_links)
                            assert d_all >= arm_floor, (scene.size, fname, "all", round(d_all, 4), arm_floor, qt)
                            assert d_links >= link_floor, (scene.size, fname, "links", round(d_links, 4), link_floor, qt)
                            if f_mcp < 70.0:
                                if d_all < best_lt70[0]:
                                    best_lt70 = (d_all, qt)
                                if d_links < best_lt70_links[0]:
                                    best_lt70_links = (d_links, qt)
                            else:
                                if d_all < best_ge70[0]:
                                    best_ge70 = (d_all, qt)
                                if d_links < best_ge70_links[0]:
                                    best_ge70_links = (d_links, qt)
        assert fam_kept >= 80 and best_lt70[1] is not None and best_ge70[1] is not None, (scene.size, fname, fam_kept)
        assert clean(scene, best_lt70[1]) == [] and clean(scene, best_ge70[1]) == [], (scene.size, fname)

        # 3. Deterministic multi-start boundary-projected (1+1)-ES from BOTH mcp < 70 and mcp >= 70 seeds (OPUS-R12-3)
        for reg_name, seed_q, opt_links in (
            ("lt70_all", best_lt70[1], False),
            ("lt70_links", best_lt70_links[1], True),
            ("ge70_links", best_ge70_links[1], True),
        ):
            cur_q = K.full(seed_q)
            cur_all, cur_links = _min_arm_pinch(cur_q, f_flex, f_nb)
            cur_obj = cur_links if opt_links else cur_all
            sig = 2.5
            for step in range(90):
                prop = dict(cur_q)
                for k in f_keys:
                    lo_k, hi_k = K.HAND_RANGE[k]
                    prop[k] = min(max(prop[k] + rng.gauss(0.0, sig), lo_k), hi_k)
                for ff in P.FINGERS:
                    la, ha = K.abd_range(ff, prop[f"{ff}_mcp"])
                    prop[f"{ff}_abd"] = min(max(prop[f"{ff}_abd"], la), ha)
                if step % 3 != 0:
                    prop = _project_nb_abd(prop, f_nb, nb_sign)
                    if prop is None:
                        sig = max(0.05, sig * 0.97)
                        continue
                elif not scene.admissible(prop):
                    sig = max(0.05, sig * 0.97)
                    continue
                d_all, d_links = _min_arm_pinch(prop, f_flex, f_nb)
                overall_min_all = min(overall_min_all, d_all)
                overall_min_links = min(overall_min_links, d_links)
                obj = d_links if opt_links else d_all
                if obj < cur_obj:
                    cur_obj, cur_all, cur_links, cur_q = obj, d_all, d_links, prop
                    sig = min(4.0, sig * 1.15)
                else:
                    sig = max(0.05, sig * 0.985)
            assert cur_all >= arm_floor, (scene.size, fname, reg_name, "ES-all", round(cur_all, 4), arm_floor, cur_q)
            assert cur_links >= link_floor, (scene.size, fname, reg_name, "ES-links", round(cur_links, 4), link_floor, cur_q)
            assert clean(scene, cur_q) == [], (scene.size, fname, reg_name, clean(scene, cur_q))
    assert total_kept >= 500, (scene.size, total_kept)
    # OPUS-R12-3: ensure the search itself genuinely reaches the documented link/arm basins so comments cannot drift
    doc_link_ub = 2.558 if scene.size == "M" else 3.610
    assert link_floor <= overall_min_links <= doc_link_ub + 0.08, (scene.size, overall_min_links, doc_link_ub)

    # 4. Revert-killers (NEON-R11-1 & CARBON-R11-1):
    #    (a) R10 unstepped link1 (+X = +4.25) and un-trimmed link2 coupler-arm boss (radius=3.5 mm, NOT diameter 7.0!)
    #        fail PINCH_CLEARANCE at OPUS-R10-1 witnesses while live link2 passes right beside it;
    #    (b) R11 symmetric link1/link2 (middle_link1 on ring / middle_link2 on index) fail at Carbon R11 witnesses
    #        M_F4_min (0.56 mm), M_F1_min (0.65 mm), L_F1_min (1.99 mm);
    #    (c) untilted ring_link2_barrel (theta=0 deg) fails at r12_M_F4_barrel (1.81 mm) while live tilted barrel passes!
    if scene.size == "M":
        q_f4 = explicit[1][2]
        q_f1 = explicit[4][2]
        poses_f4 = scene.pose(q_f4)
        caps_f4 = A.hand_capsules("M", q_f4)
        hm_p = scene._hand_part_mgrs["middle_proximal"]
        hm_p.set_transform("middle_proximal", check._capsule_xform(*caps_f4["middle_proximal"][:2]))
        old_l1_box = check._box(((P.LINK1_X - P.PLATE_LINK_T / 2, P.LINK1_X + P.PLATE_LINK_T / 2), (-P.LINK_W / 2, P.LINK_W / 2), (0.0, P.LINK1)))
        assert float(hm_p.min_distance_single(old_l1_box, poses_f4["ring_link1"])) < P.PINCH_CLEARANCE
        poses_f1 = scene.pose(q_f1)
        caps_f1 = A.hand_capsules("M", q_f1)
        hm_m = scene._hand_part_mgrs["middle_middle"]
        hm_m.set_transform("middle_middle", check._capsule_xform(*caps_f1["middle_middle"][:2]))
        arm_tip = K.polar(P.COUPLER_ARM, P.COUPLER_PHASE_DEG)
        # NEON-R11-1: pass exact radius=3.5 mm (Ø7.0 mm pre-fix boss), NOT diameter 7.0!
        old_l2_tip = check._circumscribed_cylinder(radius=3.5, height=P.PLATE_LINK_T)
        old_l2_tip.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [0, 1, 0]))
        old_l2_tip.apply_translation((P.IDLER_X, arm_tip[0], arm_tip[1]))
        assert float(hm_m.min_distance_single(old_l2_tip, poses_f1["index_link2"])) < P.PINCH_CLEARANCE
        assert float(hm_m.min_distance_single(scene.meshes["middle_link2"], poses_f1["index_link2"])) >= P.PINCH_CLEARANCE
        assert float(hm_m.min_distance_single(scene.meshes["index_link2"], poses_f1["index_link2"])) >= link_floor

        # CARBON-R11-1 revert-killers on Size M: R11 symmetric link1/link2 & untilted ring_link2_barrel fail < 2.0 mm
        q_c_f4 = explicit[7][2]  # M_F4_min
        p_cf4 = scene.pose(q_c_f4)
        c_cf4 = A.hand_capsules("M", q_c_f4)
        hm_m.set_transform("middle_middle", check._capsule_xform(*c_cf4["middle_middle"][:2]))
        assert float(hm_m.min_distance_single(scene.meshes["middle_link1"], p_cf4["ring_link1"])) < P.PINCH_CLEARANCE
        assert float(hm_m.min_distance_single(scene.meshes["ring_link1"], p_cf4["ring_link1"])) >= link_floor

        q_c_f1 = explicit[8][2]  # M_F1_min
        p_cf1 = scene.pose(q_c_f1)
        c_cf1 = A.hand_capsules("M", q_c_f1)
        hm_m.set_transform("middle_middle", check._capsule_xform(*c_cf1["middle_middle"][:2]))
        assert float(hm_m.min_distance_single(scene.meshes["middle_link2"], p_cf1["index_link2"])) < P.PINCH_CLEARANCE
        assert float(hm_m.min_distance_single(scene.meshes["index_link2"], p_cf1["index_link2"])) >= link_floor

        q_c_bar = explicit[10][2]  # r12_M_F4_barrel
        scene.pose(q_c_bar)
        c_cbar = A.hand_capsules("M", q_c_bar)
        hm_m.set_transform("middle_middle", check._capsule_xform(*c_cbar["middle_middle"][:2]))
        assert float(hm_m.min_distance_single(scene._finger_link2_barrel, scene._last_frames["ring_link2"])) < P.PINCH_CLEARANCE
        assert float(hm_m.min_distance_single(scene._finger_link2_barrel, scene._last_frames["ring_link2"] @ check.finger_link2_barrel_local("ring"))) >= link_floor
    else:
        # CARBON-R11-1 revert-killer on Size L: R11 symmetric link2 placed on index fails L_F1_min (1.99 mm < 2.0 mm)
        q_l_f1 = explicit[9][2]  # L_F1_min
        p_lf1 = scene.pose(q_l_f1)
        c_lf1 = A.hand_capsules("L", q_l_f1)
        hm_m = scene._hand_part_mgrs["middle_middle"]
        hm_m.set_transform("middle_middle", check._capsule_xform(*c_lf1["middle_middle"][:2]))
        assert float(hm_m.min_distance_single(scene.meshes["middle_link2"], p_lf1["index_link2"])) < P.PINCH_CLEARANCE
        assert float(hm_m.min_distance_single(scene.meshes["index_link2"], p_lf1["index_link2"])) >= link_floor


@pytest.mark.parametrize("size", P.SIZES)
def test_the_thumb_ip_coupler_rides_beside_its_crank(size):
    """The coupler's +X pin bosses lie 0.5 mm outboard of the IP crank and tip link, while its main bar stands
    2.5 mm outboard (clearing crank_ip's M2x6 horn screw heads + DIN 125 washers by 0.60 mm, NEON-R6-1), on the
    crank's pin, in every IP angle.

    It was posed with the horn face's x counted twice and checked for clash and pinch 18 mm outboard of the
    thumb (Neon re-check 2026-12-02, glove1-hardware-3 F2)."""
    from cad.parts import T, thumb_ip

    g = thumb_ip(size)
    for ip in np.linspace(*P.THUMB_IP, 5):
        fr = A.link_frames(size, {"thumb_ip": float(ip)})
        local = np.linalg.inv(fr["thumb_proximal"]) @ fr["thumb_ip_coupler"]
        assert np.allclose(local[:3, 0], (1, 0, 0)), "the coupler turns about the phalanx's x"
        bar_inner = local[0, 3] + g["coupler_x"] + T  # main bar inboard face (clears crank_ip horn screws)
        boss_inner = bar_inner + P.THUMB_IP_COUPLER_BOSS_H  # pin-hub boss inboard face (0.5 mm running gap)
        assert bar_inner == pytest.approx(g["face"] - P.CRANK_T - 0.5 - P.THUMB_IP_COUPLER_BOSS_H, abs=1e-6)
        assert boss_inner == pytest.approx(g["face"] - P.CRANK_T - 0.5, abs=1e-6)
        pin = np.linalg.inv(fr["thumb_proximal"]) @ np.append(K.point(fr["thumb_ip_crank"], 0, 0, P.THUMB_IP_CRANK), 1)
        assert np.allclose(local[1:3, 3], pin[1:3])


def test_only_what_is_strapped_rides_with_the_thumb():
    """The IP servo, crank and coupler ride the thumb but move against it: counted as the thumb, a pose where one met a
    digit was skipped as one the hand cannot make (Neon re-check 2026-12-02, glove1-hardware-3 F2)."""
    scene = check.Scene("M")
    thumb = {name for name, on in scene.rider_of.items() if on == "thumb"}
    assert thumb == {"thumb_saddle", "thumb_ip_link"}


def test_pushrod_barrels_clear_all_rack_crank_horn_screw_heads(scene):
    """Council R6 NEON-R6-2 & R12 OPUS-R12-5: nominal Ø5.0 mm ball-link stem barrels ([BALL_LINK_D/2, BALL_LINK_STEM_LEN])
    and bare Ø2.0 mm shafts on all six rack pushrods must clear BOTH every rack crank's M2x6 horn screw heads + 0.3 mm
    DIN 125 washers AND every finger carriage's recessed M2x4 pan-head self-tapping + ISO 7092 Ø4.5 mm narrow washer
    horn screws by >= +0.20 mm (barrels) and >= ROD_CLEARANCE (bare rods, >= CARRIAGE_SCREW_ROD_MIN_CLEARANCE_MM on
    finger carriages) across all admissible M & L poses, and Scene.clashes() must catch barrel-to-horn-screw collisions."""
    assert hasattr(check, "rod_barrel"), "cad/check.py must model pushrod Ø5.0 mm ball-link stem barrels"
    assert hasattr(scene, "horn_screws"), "Scene must model all 13 servos' horn screw heads + washers"
    assert hasattr(scene, "horn_screw_barrel_gaps"), "Scene must expose horn_screw_barrel_gaps()"

    # Exact NEON-R6-2 & OPUS-R12-5 (full-fist corner) counterexample poses across M and L
    explicit = [
        ("index_ext_pip40", {"index_abd": 15.0, "index_mcp": -10.0, "index_pip": 40.0}),
        ("index_ext_pip60", {"index_abd": 15.0, "index_mcp": -10.0, "index_pip": 60.0}),
        ("index_ext_pip70", {"index_abd": 15.0, "index_mcp": -10.0, "index_pip": 70.0}),
        ("index_mcp0_pip50", {"index_abd": 15.0, "index_mcp": 0.0, "index_pip": 50.0}),
        ("middle_ext_pip60", {"index_abd": 10.0, "middle_abd": 10.0, "middle_mcp": -10.0, "middle_pip": 60.0}),
        ("middle_ext_pip70", {"index_abd": 10.0, "middle_abd": 10.0, "middle_mcp": -10.0, "middle_pip": 70.0}),
        ("middle_mcp0_pip50", {"index_abd": 10.0, "middle_abd": 10.0, "middle_mcp": 0.0, "middle_pip": 50.0}),
        ("index_full_fist", {"index_abd": 0.0, "index_mcp": 90.0, "index_pip": 100.0}),
        ("middle_full_fist", {"middle_abd": 0.0, "middle_mcp": 90.0, "middle_pip": 100.0}),
        ("ring_full_fist", {"ring_abd": 0.0, "ring_mcp": 90.0, "ring_pip": 100.0}),
    ]
    for label, q in explicit:
        assert scene.admissible(q), (scene.size, label)
        assert scene.clashes(q) == [], (scene.size, label, scene.clashes(q))
        gaps = scene.horn_screw_barrel_gaps(q)
        assert len(gaps) == 12, (scene.size, label, sorted(gaps))  # 6 rack cranks + 6 carriage-vs-rod pairs
        for key, (bar_gap, rod_gap) in gaps.items():
            assert bar_gap >= 0.20, (scene.size, label, key, bar_gap)
            assert rod_gap >= P.ROD_CLEARANCE, (scene.size, label, key, rod_gap)
            if "_carriage_rod_" in key:
                assert rod_gap >= P.CARRIAGE_SCREW_ROD_MIN_CLEARANCE_MM, (scene.size, label, key, rod_gap)

    # Corner sweep across all three fingers on both M and L
    worst_bar = (math.inf, None)
    worst_rod = (math.inf, None)
    worst_car_rod = (math.inf, None)
    for f in P.FINGERS:
        for q in corner_poses(f):
            if not scene.admissible(q):
                continue
            for key, (bar_gap, rod_gap) in scene.horn_screw_barrel_gaps(q).items():
                if bar_gap < worst_bar[0]:
                    worst_bar = (bar_gap, (f, key, q))
                if rod_gap < worst_rod[0]:
                    worst_rod = (rod_gap, (f, key, q))
                if "_carriage_rod_" in key and rod_gap < worst_car_rod[0]:
                    worst_car_rod = (rod_gap, (f, key, q))
    assert worst_bar[0] >= 0.20, (scene.size, worst_bar)
    assert worst_rod[0] >= P.ROD_CLEARANCE, (scene.size, worst_rod)
    assert worst_car_rod[0] >= P.CARRIAGE_SCREW_ROD_MIN_CLEARANCE_MM, (scene.size, worst_car_rod)

    # Revert-killers:
    # 1) 0-deg crank_b horn holes must strictly beat 45-deg holes by >= 0.60 mm on the Ø5.0 mm barrel;
    # 2) OPUS-R12-5 / OPUS-R13-1: old unrecessed M2x6 + 2 washers carriage screws at y=HORN_TOP_Y+CARRIAGE_T drop below
    #    0.10 mm (0.082 mm) on Size L ring_rod_B at full fist, while live recessed M2x4 self-tapping + 1 ISO 7092 washer
    #    clears >= 1.25 mm (1.281 mm at 2.0 mm head envelope, 1.681 mm at 1.6 mm pan head);
    # 3) Scene.clashes() must flag a synthetic horn-screw-to-barrel overlap (zero exemptions).
    q_hit = {"index_abd": 15.0, "index_mcp": -10.0, "index_pip": 60.0}
    old_screws = check._horn_screws_x(P.CRANK_T, n_washers=1, sign=1, phase_deg=45.0)
    new_screws = check._horn_screws_x(P.CRANK_T, n_washers=1, sign=1, phase_deg=P.CRANK_B_HORN_PHASE_DEG)
    frames = A.link_frames(scene.size, q_hit)
    _, sb = K.rack_slot("index", "B")
    m_cb = frames["index_crank_B"] @ A._crank_local(sb)
    p0, p1 = A.rods(scene.size, q_hit)["index_rod_B"]
    bar = check.rod_barrel(p0, p1)
    mgr_old = trimesh.collision.CollisionManager()
    mgr_old.add_object("old_screws", old_screws, m_cb)
    mgr_new = trimesh.collision.CollisionManager()
    mgr_new.add_object("new_screws", new_screws, m_cb)
    gap_old = float(mgr_old.min_distance_single(bar))
    gap_new = float(mgr_new.min_distance_single(bar))
    assert gap_new >= gap_old + 0.60, (scene.size, gap_new, gap_old)

    q_fist = {"ring_abd": 0.0, "ring_mcp": 90.0, "ring_pip": 100.0}
    old_car_scr = check._horn_screws_y(P.HORN_TOP_Y + P.CARRIAGE_T, n_washers=2, sign=1, skip_rib=True)
    fr_fist = A.link_frames(scene.size, q_fist)
    rp0, rp1 = A.rods(scene.size, q_fist)["ring_rod_B"]
    ra, rb, _ = check.rod_capsule(rp0, rp1)
    rod_mgr = scene._rod_cap_mgrs["ring_rod_B"]
    rod_mgr.set_transform("ring_rod_B", check._capsule_xform(ra, rb))
    old_car_mgr = trimesh.collision.CollisionManager()
    old_car_mgr.add_object("old_car", old_car_scr, fr_fist["ring_carriage"])
    old_car_gap = float(old_car_mgr.min_distance_other(rod_mgr))
    new_car_gap = scene.horn_screw_barrel_gaps(q_fist)["ring_carriage_rod_b"][1]
    assert old_car_gap < P.ROD_CLEARANCE, (scene.size, old_car_gap)
    if scene.size == "L":
        assert old_car_gap < 0.10, old_car_gap
    assert new_car_gap >= P.CARRIAGE_SCREW_ROD_MIN_CLEARANCE_MM and new_car_gap >= old_car_gap + 1.15, (
        scene.size, new_car_gap, old_car_gap
    )

    # Synthetic oversized screw head colliding with index_rod_B_crank_barrel must be caught by Scene.clashes()
    orig_bar = scene._rod_barrel_unit
    try:
        scene._rod_barrel_unit = check._rod_barrel_mesh(diameter=16.0)
        cl = scene.clashes(q_hit)
        assert any("index_crank_b_screws" in pair and "index_rod_B_crank_barrel" in pair for pair in cl), cl
    finally:
        scene._rod_barrel_unit = orig_bar


def test_ring_rod_b_barrel_clears_servo_middle_mcp_across_dense_grid(scene):
    """Council R7 OPUS-R7-1 & CARBON-R7-1, Deep W3 W3-MAJ1 & W3-MIN15: ring_rod_B's circumscribed Ø5.0 mm crank-end
    and arm-end barrels (and Ø7.0 mm crank ball) must clear servo_middle_mcp (and every servo, own-parent included)
    by >= ROD_CLEARANCE across the ENTIRE dense admissible (abd, mcp, pip) ring grid on both M and L — solo,
    fanned, AND flexed-middle (middle_mcp in (0, 20, 40), middle_pip in (0, 20, 40)), including ring_radial_hyper,
    ring_abd=+15 deg, and ring_mcp=0 deg; sweep_pose() must not force finger crossovers; and inter_finger_rod_gaps()
    must measure all 12 Ø5.0 mm rod barrels and bare rods against all servo bodies + 3 mm horns (own-parent included)."""
    # 1. sweep_pose() never forces an infeasible finger crossover on radial ring or ulnar index
    for j, v in (("ring_abd", 15.0), ("index_abd", -15.0)):
        qs = sweep_pose(j, v)
        assert scene.feasible(qs), (scene.size, j, v, qs)

    # 2. Explicit OPUS-R7-1, CARBON-R7-1, OPUS-R8-3 & Deep W3 W3-MAJ1 flexed-middle counterexample/witness poses
    explicit = [
        ("ring_radial_hyper", {"index_abd": 12.0, "middle_abd": 10.0, "ring_abd": 12.0, "ring_mcp": -10.0, "ring_pip": 50.0}),
        ("ring_radial_pip60", {"index_abd": 12.0, "middle_abd": 10.0, "ring_abd": 11.25, "ring_mcp": -10.0, "ring_pip": 60.0}),
        ("flat_mcp0_pip55", {"index_abd": 15.0, "middle_abd": 10.0, "ring_abd": 12.0, "ring_mcp": 0.0, "ring_pip": 55.0}),
        ("mcp15_abd15_pip80", {"index_abd": 15.0, "middle_abd": 10.0, "ring_abd": 15.0, "ring_mcp": 15.0, "ring_pip": 80.0}),
        ("worst_ring_bar", {"index_abd": 15.0, "middle_abd": 10.0, "ring_abd": 13.0 if scene.size == "M" else 12.5, "ring_mcp": -10.0, "ring_pip": 55.0}),
        ("opus_r8_ring_bar_refined", {
            "index_abd": 15.0, "middle_abd": 10.0,
            "ring_abd": 13.08 if scene.size == "M" else 13.17,
            "ring_mcp": -10.0,
            "ring_pip": 57.91 if scene.size == "M" else 52.39,
        }),
        ("w3_maj1_flexed_min", {
            "index_abd": 15.0, "middle_abd": 10.0,
            "middle_mcp": 20.0, "middle_pip": 30.0 if scene.size == "M" else 40.0,
            "ring_abd": 15.0 if scene.size == "M" else 14.511,
            "ring_mcp": -10.0,
            "ring_pip": 58.75 if scene.size == "M" else 60.0,
        }),
        ("w3_maj1_robust", {
            "index_abd": 15.0, "middle_abd": 10.0,
            "middle_mcp": 20.0, "middle_pip": 30.0 if scene.size == "M" else 40.0,
            "ring_abd": 14.75 if scene.size == "M" else 14.261,
            "ring_mcp": -10.0,
            "ring_pip": 58.75 if scene.size == "M" else 60.0,
        }),
        ("w3_maj1_interior", {
            "index_abd": 15.0, "middle_abd": 10.0,
            "middle_mcp": 20.0, "middle_pip": 40.0,
            "ring_abd": 14.261, "ring_mcp": -10.0, "ring_pip": 60.0,
        }),
    ]
    bar_floor = P.RING_ROD_B_BARREL_MIN_CLEARANCE_MM
    assert bar_floor >= P.ROD_CLEARANCE, bar_floor
    for label, q in explicit:
        assert scene.admissible(q), (scene.size, label)
        assert scene.clashes(q) == [], (scene.size, label, scene.clashes(q))
        gaps = scene.inter_finger_rod_gaps(q)
        assert ("ring_rod_B_crank_barrel", "servo_middle_mcp") in gaps, "inter_finger_rod_gaps() omits rod barrels"
        assert ("ring_rod_B", "servo_middle_mcp") in gaps, "inter_finger_rod_gaps() omits bare pushrod segments"
        assert gaps[("ring_rod_B_crank_barrel", "servo_middle_mcp")] >= bar_floor, (
            scene.size, label, gaps[("ring_rod_B_crank_barrel", "servo_middle_mcp")], bar_floor
        )
    # Full-flexion ring_rod_B Ø7.0 mm crank ball vs servo_middle_mcp must also stay >= ROD_CLEARANCE (W3-MAJ1.6)
    q_ball_flex = {"ring_abd": 0.0, "ring_mcp": 90.0, "ring_pip": 100.0}
    assert scene.admissible(q_ball_flex)
    ball_gap = scene.inter_finger_rod_gaps(q_ball_flex)[("ring_rod_B_crank", "servo_middle_mcp")]
    assert ball_gap >= P.ROD_CLEARANCE, (scene.size, ball_gap)

    # 3. Full dense ring grid: mcp every 5 deg x abd linspace(lo, hi, 9) x pip every 10 deg (solo + fanned + flexed middle)
    srv_mid_mgr = trimesh.collision.CollisionManager()
    srv_mid_mgr.add_object("servo_middle_mcp", scene.meshes["servo_middle_mcp"], scene.pose(None)["servo_middle_mcp"])
    kept = 0
    min_bar_gap = math.inf
    worst_q = None
    for mcp in np.arange(P.FINGER_MCP[0], P.FINGER_MCP[1] + 0.01, 5.0):
        lo, hi = K.abd_range("ring", float(mcp))
        for abd in sorted({float(a) for a in np.linspace(lo, hi, 9)}):
            for pip in np.arange(P.FINGER_PIP[0], P.FINGER_PIP[1] + 0.01, 10.0):
                cands = [{"ring_abd": abd, "ring_mcp": float(mcp), "ring_pip": float(pip)}]
                if abd > 0:
                    cands.append({
                        "index_abd": min(15.0, max(abd, 12.0)),
                        "middle_abd": min(10.0, abd),
                        "ring_abd": abd,
                        "ring_mcp": float(mcp),
                        "ring_pip": float(pip),
                    })
                    if abd > 10.0:
                        for m_mcp in (0.0, 20.0, 40.0):
                            m_hi = K.abd_range("middle", m_mcp)[1]
                            for m_pip in (0.0, 20.0, 40.0):
                                if m_mcp == 0.0 and m_pip == 0.0:
                                    continue
                                cands.append({
                                    "index_abd": 15.0,
                                    "middle_abd": min(m_hi, abd),
                                    "middle_mcp": m_mcp,
                                    "middle_pip": m_pip,
                                    "ring_abd": abd,
                                    "ring_mcp": float(mcp),
                                    "ring_pip": float(pip),
                                })
                elif abd < 0:
                    cands.append({
                        "index_abd": max(-15.0, abd),
                        "middle_abd": max(-10.0, abd),
                        "ring_abd": abd,
                        "ring_mcp": float(mcp),
                        "ring_pip": float(pip),
                    })
                for q in cands:
                    if not scene.admissible(q):
                        continue
                    kept += 1
                    p0, p1 = A.rods(scene.size, q)["ring_rod_B"]
                    for xf in (check._rod_barrel_xform(p0, p1), check._rod_barrel_xform(p1, p0)):
                        scene._rod_barrel_mgr.set_transform("barrel", xf)
                        d = float(srv_mid_mgr.min_distance_other(scene._rod_barrel_mgr))
                        if d < min_bar_gap:
                            min_bar_gap = d
                            worst_q = q
    assert kept >= 2200, (scene.size, kept)
    assert min_bar_gap >= bar_floor, (scene.size, round(min_bar_gap, 4), bar_floor, worst_q)
    assert scene.clashes(worst_q) == [], (scene.size, worst_q, scene.clashes(worst_q))


def test_all_four_saddle_end_barrels_clear_saddles_and_are_checked_in_clashes_and_pinch(scene):
    """Council R7 OPUS-R7-2 & CARBON-R7-2: Scene.clashes() and Scene.pinch() must model all 4 saddle-end
    Ø5.0 mm ball-link stem barrels (3 finger link2 tips on z in [53.5, 62.5] + thumb_link2 tip on [51.2, 60.5])
    plus all 12 pushrod barrels in pinch(), exempting ONLY their own link2 (never their own saddle), and all 3
    finger link2 barrels must clear their own saddle by >= 0.20 mm across all feasible M & L poses (with 0.000 mm^3
    exact smooth B-Rep overlap)."""
    import cadquery as cq
    from cad import parts

    # 1. Exact CARBON-R7-2 & OPUS-R7-2 counterexample poses (M ring ulnar hyperextension & L index ulnar hyperextension)
    explicit = [
        ("ulnar_ring_hyper", {"ring_abd": -15.0, "middle_abd": -10.0, "index_abd": -10.0, "ring_mcp": -10.0, "ring_pip": 0.0}),
        ("ulnar_index_hyper", {"ring_abd": -15.0, "middle_abd": -10.0, "index_abd": -10.0, "index_mcp": -10.0, "index_pip": 0.0}),
        ("corner_ring_0", {"ring_abd": -15.0, "ring_mcp": -10.0, "ring_pip": 0.0}),
    ]
    z0, z1 = P.LINK2 - P.BALL_LINK_STEM_LEN, P.LINK2 - P.BALL_LINK_D / 2.0
    sad_solid = parts.saddle(scene.size)
    for label, q in explicit:
        assert scene.admissible(q), (scene.size, label)
        assert scene.clashes(q) == [], (scene.size, label, scene.clashes(q))
        assert scene.pinch(q) == [], (scene.size, label, scene.pinch(q))
        fr = A.link_frames(scene.size, q)
        for f in P.FINGERS:
            rel = np.linalg.inv(fr[f"{f}_middle"]) @ fr[f"{f}_link2"] @ check.finger_link2_barrel_local(f)
            mat = cq.Matrix([list(rel[0]), list(rel[1]), list(rel[2])])
            cyl = cq.Workplane(obj=parts.cyl_z(P.BALL_LINK_BARREL_D / 2.0, z0, z1, 0.0, 0.0).val().transformGeometry(mat))
            vol = sad_solid.intersect(cyl).val().Volume()
            assert vol < 1e-6, (scene.size, label, f, f"exact B-Rep overlap {vol:.4f} mm^3")

    # 2. Dense per-finger grid checking own-saddle minimum clearance >= 0.20 mm
    assert hasattr(scene, "_finger_link2_barrel"), "Scene must build circumscribed finger link2 Ø5.0 mm stem barrel"
    bar_mgr = trimesh.collision.CollisionManager()
    bar_mgr.add_object("bar", scene._finger_link2_barrel)
    sad_mgr = trimesh.collision.CollisionManager()
    sad_mgr.add_object("sad", scene.meshes["index_saddle"])
    min_own_gap = math.inf
    worst_own = None
    for f in P.FINGERS:
        bar_loc = check.finger_link2_barrel_local(f)
        for mcp in (-10.0, -5.0, 0.0, 10.0, 20.0, 50.0, 90.0):
            lo, hi = K.abd_range(f, mcp)
            for abd in sorted({float(a) for a in np.linspace(lo, hi, 7)}):
                for pip in (0.0, 20.0, 50.0, 100.0):
                    q = {f"{f}_abd": abd, f"{f}_mcp": mcp, f"{f}_pip": pip}
                    fr = A.link_frames(scene.size, q)
                    bar_mgr.set_transform("bar", np.linalg.inv(fr[f"{f}_middle"]) @ fr[f"{f}_link2"] @ bar_loc)
                    d = float(sad_mgr.min_distance_other(bar_mgr))
                    if d < min_own_gap:
                        qf = sweep_pose(f"{f}_abd", abd) if abd else {}
                        qf.update({f"{f}_mcp": mcp, f"{f}_pip": pip})
                        if scene.feasible(q) or scene.feasible(qf):
                            min_own_gap = d
                            worst_own = (f, round(abd, 2), mcp, pip)
    assert min_own_gap >= 0.20, (scene.size, round(min_own_gap, 4), worst_own)

    # 3. Revert-killer: temporarily inflating the saddle-end OR pushrod barrel MUST be caught by BOTH clashes() AND pinch()
    orig_fbar = scene._finger_link2_barrel
    orig_tbar = scene._thumb_barrel
    orig_rbar = scene._rod_barrel_unit
    try:
        scene._finger_link2_barrel = check._circumscribed_cylinder(15.0, z1 - z0)
        scene._finger_link2_barrel.apply_translation((0.0, 0.0, (z0 + z1) / 2.0))
        cl_f = scene.clashes()
        pi_f = scene.pinch()
        assert any("ring_link2_barrel" in pair and "ring_saddle" in pair for pair in cl_f), cl_f
        assert any(part.endswith("_link2_barrel") for part, _, _ in pi_f), pi_f
        scene._finger_link2_barrel = orig_fbar
        t_big = scene._make_thumb_barrel(20.0)
        t_big.apply_translation((0.0, 0.0, 15.0))
        scene._thumb_barrel = t_big
        cl_t = scene.clashes()
        pi_t = scene.pinch()
        assert any("thumb_link2_barrel" in pair for pair in cl_t), cl_t
        assert any(part == "thumb_link2_barrel" for part, _, _ in pi_t), pi_t
        scene._thumb_barrel = orig_tbar
        # DEEP-G1-M08: pushrod-barrel pinch revert-killer & simultaneous multi-part pinch unmasked reporting
        scene._rod_barrel_unit = check._rod_barrel_mesh(diameter=90.0)
        pi_r = scene.pinch()
        assert any(part.endswith("_barrel") and "_rod_" in part for part, _, _ in pi_r), pi_r
        palm_parts = {part for part, hpart, _ in pi_r if hpart == "palm"}
        assert len(palm_parts) >= 2, f"Scene.pinch() masked simultaneous violators on palm: {pi_r}"
    finally:
        scene._finger_link2_barrel = orig_fbar
        scene._thumb_barrel = orig_tbar
        scene._rod_barrel_unit = orig_rbar


def test_opposed_thumb_pinch_grasps_clear_servo_thumb_ip_and_all_unstrapped_parts(scene):
    """Council R7 NEON-R7-1, R8 NEON-R8-3 / CARBON-R8-3, R9 CARBON-R9-1 & Deep W3 W3-MIN10: admissible
    opposed-thumb + flexed-finger pinch poses must never violate S3 PINCH_CLEARANCE (2.0 mm) in Scene.clashes() /
    Scene.pinch() (which check servo_thumb_ip and all unstrapped parts; cable ties/locking heads are not modelled
    in Scene.clashes() or Scene.pinch()). This test additionally checks test-local +Y cable-tie locking-head proxy
    boxes against opposing fingertips (>= PINCH_CLEARANCE), while full 3D tie bands are checked in B-Rep CAD unit
    tests, and pins documented opposing-fingertip clearances in parameters.py, assembly.md, and decisions.md."""
    import re
    from pathlib import Path
    from cad import parts

    S = P.XL330
    r_t = P.HANDS[scene.size].radii["thumb"][1]
    g_ip = parts.thumb_ip(scene.size)
    bed_y_ip = g_ip["y"] - S.w / 2
    bx0_ip, bx1_ip = r_t + P.THUMB_IP_SERVO_X_SHIFT - S.d, r_t + P.THUMB_IP_SERVO_X_SHIFT
    body_ip = (g_ip["z"] - (S.h - S.shaft_from_end), g_ip["z"] + S.shaft_from_end)
    z_mid_ip = (body_ip[0] + body_ip[1]) / 2
    tie_heads = [
        check._box((((x_lo + x_hi) / 2 - 2.5, (x_lo + x_hi) / 2 + 2.5),
                    (bed_y_ip + S.w, bed_y_ip + S.w + 4.5),
                    (z_mid_ip - 3.0, z_mid_ip + 3.0)))
        for x_lo, x_hi in ((bx0_ip + P.THUMB_IP_TIE_NEG_OFFSET, bx0_ip + P.THUMB_IP_TIE_NEG_OFFSET + 4.0), (bx1_ip - 5.2, bx1_ip - 1.2))
    ]

    def _ip_and_head_clearances(q: dict[str, float]) -> tuple[float, float]:
        poses = scene.pose(q)
        caps = A.hand_capsules(scene.size, q)
        d_srv, d_hd = math.inf, math.inf
        for hname, (p0, p1, _) in caps.items():
            if check.digit(hname) == "thumb":
                continue
            hmgr = scene._hand_part_mgrs[hname]
            hmgr.set_transform(hname, check._capsule_xform(p0, p1))
            d_srv = min(d_srv, float(hmgr.min_distance_single(scene.meshes["servo_thumb_ip"], poses["servo_thumb_ip"])))
            for hd in tie_heads:
                d_hd = min(d_hd, float(hmgr.min_distance_single(hd, poses["thumb_saddle"])))
        return d_srv, d_hd

    # 1. Exact NEON-R7-1, NEON-R8-3 / CARBON-R8-3, OPUS-R8-2 & R9 continuous-opt witness poses (both M and L)
    cont_witness_by_size = {
        "M": {"thumb_opp": 80.0, "thumb_abd": 35.761, "thumb_mcp": 53.246, "thumb_ip": 0.0, "middle_abd": 0.0, "middle_mcp": 90.0, "middle_pip": 21.840},
        "L": {"thumb_opp": 80.0, "thumb_abd": 37.535, "thumb_mcp": 53.931, "thumb_ip": 0.0, "middle_abd": 0.0, "middle_mcp": 90.0, "middle_pip": 26.768},
    }
    opus_r8_witness_by_size = {
        "M": {
            "thumb_opp": 60.08, "thumb_abd": 4.91, "thumb_mcp": 22.67, "thumb_ip": 0.0,
            "index_abd": -7.5, "middle_abd": -7.5, "ring_abd": -7.5,
            "index_mcp": 45.0, "index_pip": 78.69,
        },
        "L": {
            "thumb_opp": 80.0, "thumb_abd": 39.98, "thumb_mcp": 58.74, "thumb_ip": 0.51,
            "middle_mcp": 90.0, "middle_pip": 26.87,
        },
    }
    # R9 ulnar-index abd_range ridge witnesses (M: -7.95 deg witness that failed at 1.917 mm on x_shift=-3.0; L: -8.44 deg)
    ulnar_ridge_by_size = {
        "M": {
            "thumb_opp": 60.562, "thumb_abd": 0.0, "thumb_mcp": 14.2865, "thumb_ip": 0.0001,
            "index_abd": -7.95, "middle_abd": -7.95, "ring_abd": -7.95,
            "index_mcp": 43.5, "index_pip": 81.7723,
        },
        "L": {
            "thumb_opp": 60.5847, "thumb_abd": 0.001, "thumb_mcp": 14.1214, "thumb_ip": 0.0,
            "index_abd": -8.443, "middle_abd": -8.443, "ring_abd": -8.443,
            "index_mcp": 41.85, "index_pip": 85.9049,
        },
    }
    # Global continuous curled-thumb (thumb_ip=80 deg) index-over-thumb minima within HAND_RANGE (M: 2.9148 mm, L: 3.0877 mm)
    global_cont_by_size = {
        "M": {
            "thumb_opp": 63.8604, "thumb_abd": 36.2254, "thumb_mcp": 60.0, "thumb_ip": 80.0,
            "index_abd": -0.5431, "middle_abd": -0.5431, "ring_abd": -0.5431,
            "index_mcp": 68.1665, "index_pip": 55.5742,
        },
        "L": {
            "thumb_opp": 63.2005, "thumb_abd": 35.3031, "thumb_mcp": 60.0, "thumb_ip": 80.0,
            "index_abd": -0.8553, "middle_abd": -0.8553, "ring_abd": -0.8553,
            "index_mcp": 67.1489, "index_pip": 59.5159,
        },
    }
    # NEON-R9-1 / NEON-R9-2 / CARBON-R10-1 / NEON-R10-1: global continuous curled-thumb witnesses at uncoupled G13
    # thumb_ip firmware limit (83.0 deg), including the interior ulnar abd_range taper ridge (M: 2.4200 mm, L: 2.6228 mm)
    # and the Size L +Z distal guard lip basin (2.6405 mm) — all strictly > PINCH_CLEARANCE and >= PINCH_MIN_CLEARANCE_MM
    fw_tip83_by_size = {
        "M": {
            "thumb_opp": 63.7381, "thumb_abd": 35.0053, "thumb_mcp": 60.0, "thumb_ip": 83.0,
            "index_abd": -0.3951, "middle_abd": -0.3951, "ring_abd": -0.3951,
            "index_mcp": 68.098, "index_pip": 55.9999,
        },
        "L": {
            "thumb_opp": 72.2425, "thumb_abd": 33.7153, "thumb_mcp": 60.0, "thumb_ip": 83.0,
            "index_abd": -1.784, "middle_abd": -1.784, "ring_abd": -1.784,
            "index_mcp": 64.0144, "index_pip": 50.1276,
        },
    }
    fw_tip83_ridge_by_size = {
        "M": {
            "thumb_opp": 63.3964, "thumb_abd": 33.1384, "thumb_mcp": 60.0, "thumb_ip": 83.0,
            "index_abd": -1.5414, "middle_abd": -1.5414, "ring_abd": -1.5414,
            "index_mcp": 64.8620, "index_pip": 59.2125,
        },
        "L": {
            "thumb_opp": 62.9151, "thumb_abd": 33.231, "thumb_mcp": 60.0, "thumb_ip": 83.0,
            "index_abd": -1.4525, "middle_abd": -1.4525, "ring_abd": -1.4525,
            "index_mcp": 65.1565, "index_pip": 61.9343,
        },
    }
    fw_tip83_zlip_l = {
        "thumb_opp": 72.628, "thumb_abd": 33.364, "thumb_mcp": 60.0, "thumb_ip": 83.0,
        "index_abd": -1.3807, "middle_abd": -1.3807, "ring_abd": -1.3807,
        "index_mcp": 63.2001, "index_pip": 51.1477,
    }
    head_witness_by_size = {
        "M": {"thumb_opp": 80.0, "thumb_abd": 31.2061, "thumb_mcp": 60.0, "thumb_ip": 0.0, "middle_abd": 0.0, "middle_mcp": 90.0, "middle_pip": 25.2036},
        "L": {"thumb_opp": 80.0, "thumb_abd": 32.8019, "thumb_mcp": 60.0, "thumb_ip": 0.0, "middle_abd": 0.0, "middle_mcp": 90.0, "middle_pip": 29.7921},
    }
    witnesses = [
        ("idx_pinch", {"thumb_opp": 80.0, "thumb_abd": 30.0, "thumb_mcp": 60.0, "thumb_ip": 0.0, "index_mcp": 50.0, "index_pip": 50.0}),
        ("mid_pinch_1", {"thumb_opp": 80.0, "thumb_abd": 35.0, "thumb_mcp": 45.0, "thumb_ip": 0.0, "middle_mcp": 90.0, "middle_pip": 10.0}),
        ("mid_pinch_2", {"thumb_opp": 80.0, "thumb_abd": 45.0, "thumb_mcp": 60.0, "thumb_ip": 80.0, "middle_mcp": 90.0, "middle_pip": 20.0}),
        ("mid_pinch_3", {"thumb_opp": 80.0, "thumb_abd": 30.0, "thumb_mcp": 30.0, "thumb_ip": 0.0, "middle_mcp": 85.0, "middle_pip": 30.0}),
        ("cont_min_srv", cont_witness_by_size[scene.size]),
        ("opus_r8_pinch", opus_r8_witness_by_size[scene.size]),
        ("ulnar_ridge", ulnar_ridge_by_size[scene.size]),
        ("global_cont_min", global_cont_by_size[scene.size]),
        ("fw_tip83_min", fw_tip83_by_size[scene.size]),
        ("fw_tip83_ridge", fw_tip83_ridge_by_size[scene.size]),
        *( [("fw_tip83_zlip_l", fw_tip83_zlip_l)] if scene.size == "L" else [] ),
        ("cont_min_head", head_witness_by_size[scene.size]),
    ]
    assert P.THUMB_IP_BED_GUARD_X == pytest.approx(2.0, abs=1e-9)
    assert P.THUMB_IP_BED_GUARD_Z == pytest.approx(10.0, abs=1e-9)
    pinch_floor = P.PINCH_MIN_CLEARANCE_MM[scene.size]
    assert pinch_floor > P.PINCH_CLEARANCE, (scene.size, pinch_floor)
    kept_w = 0
    min_srv_gap, min_head_gap = math.inf, math.inf
    for label, q in witnesses:
        allow_fw_ip = label.startswith("fw_tip83")
        if not scene.admissible(q, include_thumb_ip_fw=allow_fw_ip):
            assert label not in (
                "cont_min_srv", "opus_r8_pinch", "ulnar_ridge", "global_cont_min",
                "fw_tip83_min", "fw_tip83_ridge", "fw_tip83_zlip_l", "cont_min_head",
            ), (scene.size, label)
            continue
        kept_w += 1
        assert clean(scene, q) == [], (scene.size, label, clean(scene, q))
        ds, dh = _ip_and_head_clearances(q)
        min_srv_gap = min(min_srv_gap, ds)
        min_head_gap = min(min_head_gap, dh)
        assert ds >= pinch_floor and dh >= P.PINCH_CLEARANCE, (scene.size, label, ds, dh, pinch_floor)
    assert kept_w >= 10, (scene.size, kept_w)

    # Exact NEON-R9-1 and distal-edge thumb_ip=83.0 counterexamples must NEVER produce a feasible pinch violation
    for q_r9 in (
        {"thumb_opp": 64.08, "thumb_abd": 33.4531, "thumb_mcp": 60.0, "thumb_ip": 83.0,
         "index_abd": -1.38, "middle_abd": -1.38, "ring_abd": -1.38, "index_mcp": 65.3, "index_pip": 58.3931},
        {"thumb_opp": 73.1115, "thumb_abd": 32.3313, "thumb_mcp": 60.0, "thumb_ip": 83.0,
         "index_abd": -0.0042, "middle_abd": -0.0042, "ring_abd": -0.0042, "index_mcp": 60.7042, "index_pip": 53.5899},
    ):
        if scene.admissible(q_r9, include_thumb_ip_fw=True):
            assert clean(scene, q_r9) == [], (scene.size, q_r9, clean(scene, q_r9))
            ds_r9, _ = _ip_and_head_clearances(q_r9)
            assert ds_r9 >= pinch_floor, (scene.size, q_r9, ds_r9, pinch_floor)

    # 2. Dense opposed-thumb (opp in [50, 80]) x flexed index/middle/ring sweep across full G13 thumb_ip firmware range [-3, +83] deg
    kept = 0
    for opp in (50.0, 65.0, 80.0):
        for tabd in (10.0, 30.0, 45.0):
            for tmcp in (0.0, 30.0, 60.0):
                for tip in (-3.0, 0.0, 80.0, 83.0):
                    for f in P.FINGERS:
                        for fmcp in (45.0, 90.0):
                            for fpip in (10.0, 50.0, 100.0):
                                q = {
                                    "thumb_opp": opp, "thumb_abd": tabd, "thumb_mcp": tmcp, "thumb_ip": tip,
                                    f"{f}_mcp": fmcp, f"{f}_pip": fpip,
                                }
                                if not scene.admissible(q, include_thumb_ip_fw=True):
                                    continue
                                kept += 1
                                assert scene.clashes(q) == [] and scene.pinch(q) == [], (
                                    scene.size, q, scene.clashes(q), scene.pinch(q)
                                )
                                ds, dh = _ip_and_head_clearances(q)
                                min_srv_gap = min(min_srv_gap, ds)
                                min_head_gap = min(min_head_gap, dh)
                                assert ds >= pinch_floor and dh >= P.PINCH_CLEARANCE, (scene.size, q, ds, dh, pinch_floor)
    assert kept >= 220, (scene.size, kept)
    assert min_srv_gap >= P.PINCH_CLEARANCE and min_head_gap >= 3.3, (scene.size, min_srv_gap, min_head_gap)

    # 2b. Regex-pin conservative live opposing-fingertip clearances in parameters.py, assembly.md, and decisions.md
    root = Path(__file__).resolve().parents[1]
    idx = 1 if scene.size == "M" else 2
    for rel, pat in (
        ("cad/parameters.py", r"opposing fingertips stay >= (\d+\.\d+) mm M / >= (\d+\.\d+) mm L"),
        ("docs/assembly.md", r"opposing fingertips stay `>= (\d+\.\d+) mm` M / `>= (\d+\.\d+) mm` L"),
        ("docs/decisions.md", r"opposing fingertips stay `>= (\d+\.\d+) mm` M / `>= (\d+\.\d+) mm` L"),
    ):
        text = (root / rel).read_text()
        assert "stay >= 3.3 mm" not in text and "stay `>= 3.3 mm`" not in text, f"stale 3.3 mm claim in {rel}"
        assert "stay >= 2.59 mm" not in text and "stay `>= 2.59 mm`" not in text, f"stale 2.59 mm claim in {rel}"
        assert "2.44 mm" not in text and "2.64 mm" not in text, f"stale R9 2.44/2.64 mm claim in {rel}"
        assert "2.46 mm" not in text and "2.66 mm" not in text, f"stale R10 2.46/2.66 mm claim in {rel}"
        m = re.search(pat, text)
        assert m, f"{rel} missing conservative M/L servo_thumb_ip pinch clearance"
        doc_val = float(m.group(idx))
        assert doc_val == pytest.approx(pinch_floor, abs=1e-9), (rel, scene.size, doc_val, pinch_floor)
        assert doc_val <= min_srv_gap - 0.005, (rel, scene.size, doc_val, min_srv_gap)
        if math.isclose(P.XL330.shaft_from_end, P.SFE_NOMINAL, abs_tol=1e-9):
            assert min_srv_gap - 0.03 <= doc_val, (rel, scene.size, doc_val, min_srv_gap)

    # 3. Revert-killers: (a) old distal flush (+X=r, short_end=-Z) pose fails pinch();
    #    (b) x_shift=-3.0 fails PINCH_CLEARANCE on ulnar ridge and curled-thumb witnesses;
    #    (c) R9 bed guard (1.5 mm +X / 4.5 mm +Z) fails PINCH_CLEARANCE on Size M at thumb_ip=83.0 deg (NEON-R9-1).
    q_rev = {"thumb_opp": 80.0, "thumb_abd": 35.0, "thumb_mcp": 45.0, "thumb_ip": 0.0, "middle_mcp": 90.0, "middle_pip": 10.0}
    assert scene.admissible(q_rev)
    old_face = r_t - P.XL330.d - P.XL330.horn_t
    old_loc = A.servo_frame((old_face, g_ip["y"], g_ip["z"]), (-1, 0, 0), (0, 0, -1))
    fr = A.link_frames(scene.size, q_rev)
    caps = A.hand_capsules(scene.size, q_rev)
    hmgr = scene._hand_part_mgrs["middle_distal"]
    hmgr.set_transform("middle_distal", check._capsule_xform(*caps["middle_distal"][:2]))
    old_gap = float(hmgr.min_distance_single(scene.meshes["servo_thumb_ip"], fr["thumb_proximal"] @ old_loc))
    assert old_gap < P.PINCH_CLEARANCE, (scene.size, old_gap)

    r8_face = r_t - 3.0 - P.XL330.d - P.XL330.horn_t
    r8_loc = A.servo_frame((r8_face, g_ip["y"], g_ip["z"]), (-1, 0, 0), (0, 0, 1))
    q_glob = global_cont_by_size[scene.size]
    fr_g = A.link_frames(scene.size, q_glob)
    caps_g = A.hand_capsules(scene.size, q_glob)
    hmgr_i = scene._hand_part_mgrs["index_distal"]
    hmgr_i.set_transform("index_distal", check._capsule_xform(*caps_g["index_distal"][:2]))
    r8_glob_gap = float(hmgr_i.min_distance_single(scene.meshes["servo_thumb_ip"], fr_g["thumb_proximal"] @ r8_loc))
    assert r8_glob_gap < P.PINCH_CLEARANCE, (scene.size, r8_glob_gap)
    if scene.size == "M":
        q_u = ulnar_ridge_by_size["M"]
        fr_u = A.link_frames("M", q_u)
        caps_u = A.hand_capsules("M", q_u)
        hmgr_i.set_transform("index_distal", check._capsule_xform(*caps_u["index_distal"][:2]))
        r8_u_gap = float(hmgr_i.min_distance_single(scene.meshes["servo_thumb_ip"], fr_u["thumb_proximal"] @ r8_loc))
        assert r8_u_gap < P.PINCH_CLEARANCE, r8_u_gap
        # R9 NEON-R9-1 revert-killer: at the 83 deg poses, servo_thumb_ip is < 2.0 mm from index_distal
        # (blocked only because THUMB_IP_BED_GUARD_X=2.0 and THUMB_IP_BED_GUARD_Z=10.0 make them infeasible)
        for q_r9_bad in (
            {"thumb_opp": 64.08, "thumb_abd": 33.4531, "thumb_mcp": 60.0, "thumb_ip": 83.0,
             "index_abd": -1.38, "middle_abd": -1.38, "ring_abd": -1.38, "index_mcp": 65.3, "index_pip": 58.3931},
            {"thumb_opp": 73.1115, "thumb_abd": 32.3313, "thumb_mcp": 60.0, "thumb_ip": 83.0,
             "index_abd": -0.0042, "middle_abd": -0.0042, "ring_abd": -0.0042, "index_mcp": 60.7042, "index_pip": 53.5899},
        ):
            assert not scene.feasible(q_r9_bad), f"widened bed guard must block R9 83-deg pinch pose: {q_r9_bad}"
            ds_bad, _ = _ip_and_head_clearances(q_r9_bad)
            assert ds_bad < P.PINCH_CLEARANCE, (q_r9_bad, ds_bad)
    # CARBON-R9-1 over-the-lip witnesses (which beat R9's 1.5 mm +X / 4.5 mm +Z guard to 2.3222 mm M / 2.1233 mm L):
    # the rebuilt 2.0 mm +X / 10.0 mm +Z thumb_saddle guard lips block both poses (infeasible/inadmissible), while
    # raw servo_thumb_ip and +Y locking-head clearances remain strictly > PINCH_CLEARANCE.
    carbon_r9_lip = {
        "M": {
            "thumb_opp": 72.8367, "thumb_abd": 34.4278, "thumb_mcp": 60.0, "thumb_ip": 80.0,
            "index_mcp": 63.2197, "index_pip": 50.5649,
            "index_abd": -0.0021, "middle_abd": -0.0021, "ring_abd": -0.0021,
        },
        "L": {
            "thumb_opp": 72.6744, "thumb_abd": 34.94, "thumb_mcp": 60.0, "thumb_ip": 80.0,
            "index_mcp": 64.6016, "index_pip": 52.2298, "index_abd": 0.0,
        },
    }[scene.size]
    assert not scene.feasible(carbon_r9_lip), (scene.size, "rebuilt thumb_saddle guard must block CARBON-R9-1 over-the-lip pose")
    assert not scene.admissible(carbon_r9_lip), (scene.size, "CARBON-R9-1 over-the-lip pose must not be admissible")
    ds_c9, dh_c9 = _ip_and_head_clearances(carbon_r9_lip)
    assert ds_c9 > P.PINCH_CLEARANCE and dh_c9 > P.PINCH_CLEARANCE, (scene.size, ds_c9, dh_c9)


def test_scene_admissible_enforces_hand_range_and_pins_out_of_range_boundary_sensitivities(scene):
    """Council R9 OPUS-R9-2: Scene.admissible(q) unifies HAND_RANGE + abd_range + Scene.feasible + P.JOINTS so
    'feasible' cannot mean two domains; out-of-HAND_RANGE boundary crossings (thumb_mcp > 60 deg past PINCH_CLEARANCE
    and ring_mcp < -10 deg past ROD_CLEARANCE) are dynamically bisected and regex-pinned in docs/safety.md, and
    docs/calibration.md section 3 checks both poses on the bench."""
    import re

    # 1. Scene.admissible() rejects out-of-HAND_RANGE and abd_range poses even when feasible() and in_firmware_limits() pass
    assert scene.admissible(None)
    q_oob_tmcp = {
        "thumb_opp": 63.8604, "thumb_abd": 36.2254, "thumb_mcp": 80.0, "thumb_ip": 80.0,
        "index_abd": -0.5431, "middle_abd": -0.5431, "ring_abd": -0.5431, "index_mcp": 68.1665, "index_pip": 55.5742,
    }
    assert not check.in_hand_range(q_oob_tmcp)
    assert not scene.admissible(q_oob_tmcp)
    assert scene.feasible(q_oob_tmcp) and check.in_firmware_limits(scene.size, q_oob_tmcp)

    q_oob_rmcp = {
        "index_abd": 15.0, "middle_abd": 10.0,
        "ring_abd": 12.67 if scene.size == "M" else 12.87,
        "ring_mcp": -11.3 if scene.size == "M" else -12.2,
        "ring_pip": 57.91 if scene.size == "M" else 52.39,
    }
    assert not check.in_hand_range(q_oob_rmcp)
    assert not scene.admissible(q_oob_rmcp)
    assert scene.feasible(q_oob_rmcp) and check.in_firmware_limits(scene.size, q_oob_rmcp)

    q_oob_abd = {"index_mcp": 70.0, "index_abd": 5.0}  # abd_range("index", 70.0) == (0.0, 0.0)
    assert not check.in_hand_range(q_oob_abd)
    assert not scene.admissible(q_oob_abd)

    q_fw83 = (
        {"thumb_opp": 63.7381, "thumb_abd": 35.0053, "thumb_mcp": 60.0, "thumb_ip": 83.0,
         "index_abd": -0.3951, "middle_abd": -0.3951, "ring_abd": -0.3951, "index_mcp": 68.098, "index_pip": 55.9999}
        if scene.size == "M" else
        {"thumb_opp": 72.2425, "thumb_abd": 33.7153, "thumb_mcp": 60.0, "thumb_ip": 83.0,
         "index_abd": -1.784, "middle_abd": -1.784, "ring_abd": -1.784, "index_mcp": 64.0144, "index_pip": 50.1276}
    )
    assert not scene.admissible(q_fw83, include_thumb_ip_fw=False)
    assert scene.admissible(q_fw83, include_thumb_ip_fw=True)

    # 2. Honest multi-joint FEASIBLE & IN-FIRMWARE-LIMITS out-of-HAND_RANGE boundary crossings (CARBON-R11-2, OPUS-R11-1):
    #    All other 12 joints stay strictly inside HAND_RANGE + abd_range while thumb_mcp > 60 deg.
    def _d_srv_idx(q: dict[str, float]) -> tuple[float, bool]:
        poses = scene.pose(q)
        caps = A.hand_capsules(scene.size, q)
        hmgr = scene._hand_part_mgrs["index_distal"]
        hmgr.set_transform("index_distal", check._capsule_xform(*caps["index_distal"][:2]))
        d = float(hmgr.min_distance_single(scene.meshes["servo_thumb_ip"], poses["servo_thumb_ip"]))
        hit = bool(hmgr.in_collision_single(scene.meshes["servo_thumb_ip"], poses["servo_thumb_ip"]))
        return d, hit

    def _first_feasible_crossing(q0: dict[str, float], joint: str, start: float, end: float, pred, n_scan: int = 401) -> float | None:
        vals = np.linspace(start, end, n_scan)
        step = abs(end - start) / (n_scan - 1)
        direction = 1.0 if end >= start else -1.0
        for v in vals:
            qt = {**q0, joint: float(v)}
            if scene.feasible(qt) and check.in_firmware_limits(scene.size, qt) and pred(qt):
                lo = float(v) - direction * step
                if (direction > 0 and lo < start) or (direction < 0 and lo > start):
                    lo = start
                hi = float(v)
                for _ in range(20):
                    mid = 0.5 * (lo + hi)
                    qm = {**q0, joint: mid}
                    if scene.feasible(qm) and check.in_firmware_limits(scene.size, qm) and pred(qm):
                        hi = mid
                    else:
                        lo = mid
                return hi
        return None

    # Exact multi-joint witnesses (all other 12 joints inside HAND_RANGE + abd_range, feasible & in_firmware_limits)
    # proving earliest < 2.0 mm pinch crossing and <= 0.0 mm hard-contact onset at BOTH thumb_ip = 80 and 83 deg on BOTH M & L!
    oob_witnesses = {
        "M": {
            "hr80_pinch": {"thumb_opp": 73.046, "thumb_abd": 32.436, "thumb_mcp": 63.5, "thumb_ip": 80.0,
                           "index_abd": 2.06, "index_mcp": 58.95, "index_pip": 54.238, "middle_abd": -10.0, "middle_mcp": -10.0, "ring_abd": -15.0, "ring_mcp": -10.0},
            "hr80_contact": {"thumb_opp": 73.262, "thumb_abd": 32.372, "thumb_mcp": 65.0, "thumb_ip": 80.0,
                             "index_abd": 2.231, "index_mcp": 59.082, "index_pip": 55.536, "middle_abd": -10.0, "middle_mcp": -10.0, "ring_abd": -15.0, "ring_mcp": -10.0},
            "fw83_pinch": {"thumb_opp": 72.494, "thumb_abd": 31.775, "thumb_mcp": 61.5, "thumb_ip": 83.0,
                           "index_abd": -2.319, "index_mcp": 59.71, "index_pip": 52.691, "middle_abd": -10.0, "middle_mcp": -10.0, "ring_abd": -15.0, "ring_mcp": -10.0},
            "fw83_contact": {"thumb_opp": 71.742, "thumb_abd": 31.835, "thumb_mcp": 63.0, "thumb_ip": 83.0,
                             "index_abd": 2.53, "index_mcp": 60.615, "index_pip": 52.951, "middle_abd": -10.0, "middle_mcp": -10.0, "ring_abd": -15.0, "ring_mcp": -10.0},
        },
        "L": {
            "hr80_pinch": {"thumb_opp": 73.072, "thumb_abd": 34.241, "thumb_mcp": 62.5, "thumb_ip": 80.0,
                           "index_abd": -2.013, "index_mcp": 63.287, "index_pip": 52.041, "middle_abd": -10.0, "middle_mcp": -10.0, "ring_abd": -15.0, "ring_mcp": -10.0},
            "hr80_contact": {"thumb_opp": 74.258, "thumb_abd": 35.214, "thumb_mcp": 64.5, "thumb_ip": 80.0,
                             "index_abd": 1.312, "index_mcp": 65.625, "index_pip": 50.72, "middle_abd": -10.0, "middle_mcp": -10.0, "ring_abd": -15.0, "ring_mcp": -10.0},
            "fw83_pinch": {"thumb_opp": 72.414, "thumb_abd": 33.396, "thumb_mcp": 61.0, "thumb_ip": 83.0,
                           "index_abd": -0.971, "index_mcp": 63.462, "index_pip": 51.481, "middle_abd": -10.0, "middle_mcp": -10.0, "ring_abd": -15.0, "ring_mcp": -10.0},
            "fw83_contact": {"thumb_opp": 72.239, "thumb_abd": 33.335, "thumb_mcp": 63.0, "thumb_ip": 83.0,
                             "index_abd": 0.047, "index_mcp": 63.897, "index_pip": 52.511, "middle_abd": -10.0, "middle_mcp": -10.0, "ring_abd": -15.0, "ring_mcp": -10.0},
        },
    }[scene.size]
    is_nom_sfe = math.isclose(P.XL330.shaft_from_end, P.SFE_NOMINAL, abs_tol=1e-9)
    for label, qw in oob_witnesses.items():
        allow_fw = label.startswith("fw83")
        assert not scene.admissible(qw, include_thumb_ip_fw=allow_fw), (scene.size, label)
        assert check.in_hand_range({**qw, "thumb_mcp": 60.0}, include_thumb_ip_fw=allow_fw), (scene.size, label)
        if is_nom_sfe:
            assert scene.feasible(qw) and check.in_firmware_limits(scene.size, qw), (scene.size, label)
            dw, hitw = _d_srv_idx(qw)
            if label.endswith("_pinch"):
                assert dw < P.PINCH_CLEARANCE, (scene.size, label, dw)
            else:
                assert hitw and dw <= 0.0, (scene.size, label, dw, hitw)
                assert any(p == "servo_thumb_ip" and h == "index_distal" and g <= 0.0 for p, h, g in scene.pinch(qw)), (
                    scene.size, label, scene.pinch(qw),
                )

    # Seeded multi-joint local search perturbing (thumb_opp, thumb_abd, index_abd, index_mcp, index_pip) inside HAND_RANGE
    # confirms no earlier onset slips > 1.0 deg below the documented multi-joint thresholds (CARBON-R11-2, OPUS-R11-1).
    def _multi_joint_min_d(tip: float, tmcp: float, seed_list: list[dict[str, float]], seed_id: int) -> float:
        rng_o = random.Random(20261212 + seed_id)
        jkeys = ("thumb_opp", "thumb_abd", "index_abd", "index_mcp", "index_pip")
        best_d = math.inf
        for q_seed in seed_list:
            cur = K.full(q_seed)
            cur.update({"thumb_mcp": tmcp, "thumb_ip": tip, "middle_abd": -10.0, "middle_mcp": -10.0, "ring_abd": -15.0, "ring_mcp": -10.0})
            if not (check.in_hand_range({**cur, "thumb_mcp": 60.0}, include_thumb_ip_fw=(tip > 80.0)) and scene.feasible(cur) and check.in_firmware_limits(scene.size, cur)):
                for dm, dp in ((0.0, -2.0), (-2.0, 0.0), (-2.0, -2.0), (-4.0, -4.0)):
                    p = dict(cur)
                    p["index_mcp"] = min(max(p["index_mcp"] + dm, -10.0), 90.0)
                    p["index_pip"] = min(max(p["index_pip"] + dp, 0.0), 100.0)
                    la, ha = K.abd_range("index", p["index_mcp"])
                    p["index_abd"] = min(max(p["index_abd"], la), ha)
                    if check.in_hand_range({**p, "thumb_mcp": 60.0}, include_thumb_ip_fw=(tip > 80.0)) and scene.feasible(p) and check.in_firmware_limits(scene.size, p):
                        cur = p
                        break
                else:
                    continue
            cur_d, _ = _d_srv_idx(cur)
            best_d = min(best_d, cur_d)
            sig = 1.5
            for _ in range(60):
                p = dict(cur)
                for k in jkeys:
                    lo_k, hi_k = K.HAND_RANGE[k]
                    p[k] = min(max(p[k] + rng_o.gauss(0.0, sig), lo_k), hi_k)
                la, ha = K.abd_range("index", p["index_mcp"])
                p["index_abd"] = min(max(p["index_abd"], la), ha)
                if not (check.in_hand_range({**p, "thumb_mcp": 60.0}, include_thumb_ip_fw=(tip > 80.0)) and scene.feasible(p) and check.in_firmware_limits(scene.size, p)):
                    sig = max(0.05, sig * 0.95)
                    continue
                d_p, _ = _d_srv_idx(p)
                if d_p < cur_d:
                    cur_d, cur = d_p, p
                    best_d = min(best_d, cur_d)
                    sig = min(2.5, sig * 1.15)
                else:
                    sig = max(0.05, sig * 0.98)
        return best_d

    q_ridge83 = (
        {"thumb_opp": 63.3964, "thumb_abd": 33.1384, "thumb_mcp": 60.0, "thumb_ip": 83.0,
         "index_abd": -1.5414, "middle_abd": -1.5414, "ring_abd": -1.5414, "index_mcp": 64.8620, "index_pip": 59.2125}
        if scene.size == "M" else
        {"thumb_opp": 62.9151, "thumb_abd": 33.231, "thumb_mcp": 60.0, "thumb_ip": 83.0,
         "index_abd": -1.4525, "middle_abd": -1.4525, "ring_abd": -1.4525, "index_mcp": 65.1565, "index_pip": 61.9343}
    )
    # 1.0 deg below each disclosed onset stays above its threshold under seeded multi-joint local search
    tmcp_hr80_pinch_doc = oob_witnesses["hr80_pinch"]["thumb_mcp"]
    tmcp_hr80_cont_doc = oob_witnesses["hr80_contact"]["thumb_mcp"]
    tmcp_fw83_pinch_doc = oob_witnesses["fw83_pinch"]["thumb_mcp"]
    tmcp_fw83_cont_doc = oob_witnesses["fw83_contact"]["thumb_mcp"]
    assert _multi_joint_min_d(80.0, tmcp_hr80_pinch_doc - 1.0, [oob_witnesses["hr80_pinch"], q_oob_tmcp], 1) >= P.PINCH_CLEARANCE
    assert _multi_joint_min_d(80.0, tmcp_hr80_cont_doc - 1.0, [oob_witnesses["hr80_contact"], q_oob_tmcp], 2) > 0.0
    assert _multi_joint_min_d(83.0, tmcp_fw83_pinch_doc - 1.0, [oob_witnesses["fw83_pinch"], q_fw83, q_ridge83], 3) >= P.PINCH_CLEARANCE
    assert _multi_joint_min_d(83.0, tmcp_fw83_cont_doc - 1.0, [oob_witnesses["fw83_contact"], q_fw83, q_ridge83], 4) > 0.0

    srv_mid = trimesh.collision.CollisionManager()
    srv_mid.add_object("servo_middle_mcp", scene.meshes["servo_middle_mcp"], scene.pose(None)["servo_middle_mcp"])
    q_ring = {
        "index_abd": 15.0, "middle_abd": 10.0,
        "middle_mcp": 20.0, "middle_pip": 30.0 if scene.size == "M" else 40.0,
        "ring_abd": 15.0 if scene.size == "M" else 14.511,
        "ring_mcp": -10.0,
        "ring_pip": 58.75 if scene.size == "M" else 60.0,
    }
    assert scene.admissible(q_ring), (scene.size, "q_ring starting witness must be admissible")

    def _d_ring_bar(qt: dict[str, float]) -> float:
        p0, p1 = A.rods(scene.size, qt)["ring_rod_B"]
        scene._rod_barrel_mgr.set_transform("barrel", check._rod_barrel_xform(p0, p1))
        return float(srv_mid.min_distance_other(scene._rod_barrel_mgr))

    rmcp_cross = _first_feasible_crossing(q_ring, "ring_mcp", -10.0, -20.0, lambda qt: _d_ring_bar(qt) < P.ROD_CLEARANCE, n_scan=501)
    if is_nom_sfe:
        assert rmcp_cross is not None
    assert _d_ring_bar(q_ring) >= P.RING_ROD_B_BARREL_MIN_CLEARANCE_MM, (scene.size, _d_ring_bar(q_ring))
    last_ok_rm = None
    for rm in np.linspace(-10.0, -20.0, 501):
        qt = {**q_ring, "ring_mcp": float(rm)}
        if scene.feasible(qt) and check.in_firmware_limits(scene.size, qt):
            last_ok_rm = float(rm)
    assert last_ok_rm is not None
    ok_rm, bad_rm = last_ok_rm, last_ok_rm - 0.04
    for _ in range(20):
        mid = 0.5 * (ok_rm + bad_rm)
        qm = {**q_ring, "ring_mcp": mid}
        if scene.feasible(qm) and check.in_firmware_limits(scene.size, qm):
            ok_rm = mid
        else:
            bad_rm = mid
    d_ring_edge = _d_ring_bar({**q_ring, "ring_mcp": ok_rm})
    assert d_ring_edge > 0.0, (scene.size, ok_rm, d_ring_edge)

    # 3. Regex-pin ALL documented multi-joint out-of-HAND_RANGE boundary crossings, hard-contact onsets (BOTH M & L!),
    #    and feasible firmware-edge clearances in docs/safety.md S3
    safety = (ROOT / "docs" / "safety.md").read_text()
    calib = (ROOT / "docs" / "calibration.md").read_text()
    idx = 1 if scene.size == "M" else 2
    assert "Scene.admissible" in safety
    assert "thumb_mcp >= 68 deg" not in safety, "stale 68 deg Size L contact onset in docs/safety.md"
    assert "1.86–1.87 mm" not in safety, "misleading single-witness 1.86-1.87 mm at 80 deg claim in docs/safety.md (OPUS-R11-1)"
    assert "0.93 mm L" not in safety, "stale upward-rounded 0.93 mm L q_ring firmware-edge clearance in docs/safety.md"
    m_hr = re.search(
        r"crosses below `PINCH_CLEARANCE` \(2\.0 mm\) at feasible poses inside `P\.JOINTS` by `thumb_mcp` <= `(\d+\.\d+) deg` \(M\) / `(\d+\.\d+) deg` \(L\) "
        r"and reaches hard contact \(`<= 0 mm`\) by `thumb_mcp` <= `(\d+\.\d+) deg` \(M\) / `(\d+\.\d+) deg` \(L\) at `thumb_ip = 80 deg`",
        safety,
    )
    m_fw = re.search(
        r"at the `thumb_ip = 83 deg` firmware limit crosses below `2\.0 mm` by `thumb_mcp` <= `(\d+\.\d+) deg` \(M\) / `(\d+\.\d+) deg` \(L\) "
        r"and reaches hard contact \(`<= 0 mm`\) by `thumb_mcp` <= `(\d+\.\d+) deg` \(M\) / `(\d+\.\d+) deg` \(L\)",
        safety,
    )
    m_rg = re.search(r"`ring_rod_B`[^\n]*?`ring_mcp` = `(-?\d+\.\d+) deg` \(M\) / `(-?\d+\.\d+) deg` \(L\)", safety)
    m_rg_e = re.search(r"keeping positive clearance down to `(\d+\.\d+) mm` M / `(\d+\.\d+) mm` L at the feasible firmware edge", safety)
    assert all((m_hr, m_fw, m_rg, m_rg_e)), "docs/safety.md S3 missing regex-pinned multi-joint out-of-HAND_RANGE disclosures"
    assert abs(float(m_hr.group(idx)) - tmcp_hr80_pinch_doc) <= 0.1, (scene.size, "HR_80 pinch", m_hr.group(idx), tmcp_hr80_pinch_doc)
    assert abs(float(m_hr.group(idx + 2)) - tmcp_hr80_cont_doc) <= 0.1, (scene.size, "HR_80 contact", m_hr.group(idx + 2), tmcp_hr80_cont_doc)
    assert abs(float(m_fw.group(idx)) - tmcp_fw83_pinch_doc) <= 0.1, (scene.size, "FW_83 pinch", m_fw.group(idx), tmcp_fw83_pinch_doc)
    assert abs(float(m_fw.group(idx + 2)) - tmcp_fw83_cont_doc) <= 0.1, (scene.size, "FW_83 contact", m_fw.group(idx + 2), tmcp_fw83_cont_doc)
    doc_edge = float(m_rg_e.group(idx))
    if is_nom_sfe:
        assert abs(float(m_rg.group(idx)) - rmcp_cross) <= 0.15, (scene.size, "ring_mcp", m_rg.group(idx), rmcp_cross)
        assert d_ring_edge - 0.015 <= doc_edge <= d_ring_edge + 0.005, (scene.size, "ring edge", doc_edge, d_ring_edge)
    else:
        # Inside Step-0 SFE_VERIFIED_WINDOW below nominal 9.5 mm, ring_rod_B clearance is strictly more conservative
        assert rmcp_cross is None or rmcp_cross <= float(m_rg.group(idx)) + 0.15, (scene.size, rmcp_cross, m_rg.group(idx))
        assert d_ring_edge >= doc_edge - 0.015, (scene.size, d_ring_edge, doc_edge)
    assert "index-tip pinch" in calib.lower() and "servo_thumb_ip" in calib
    assert "mcp hyperextension" in calib.lower() and "rack" in calib.lower()


def test_pushrod_barrels_clear_own_parent_plates_without_exemption(scene):
    """DEEP-G1-C01: rod_joined() must NEVER exempt pushrod Ø5.0 mm stem barrels (only Ø7.0 mm eye spheres),
    all 12 pushrod barrels must keep >= 0.20 mm clearance to their own crank_b/crank_c/link1/idler across
    all feasible corner poses, and an unstepped r=3.5 mm boss mutant must be caught directly by Scene.clashes()."""
    for f in P.FINGERS:
        for row, cname, aname in (("B", f"{f}_crank_b", f"{f}_link1"), ("C", f"{f}_crank_c", f"{f}_idler")):
            assert check.rod_joined(cname, f"{f}_rod_{row}_crank")
            assert check.rod_joined(aname, f"{f}_rod_{row}_arm")
            assert not check.rod_joined(cname, f"{f}_rod_{row}_crank_barrel")
            assert not check.rod_joined(aname, f"{f}_rod_{row}_arm_barrel")

    worst = (math.inf, None)
    for f in P.FINGERS:
        for q in corner_poses(f):
            if not scene.feasible(q) or not in_firmware_limits(scene.size, q):
                continue
            poses = scene.pose(q)
            re = A.rods(scene.size, q)
            for row, cname, aname in (("B", f"{f}_crank_b", f"{f}_link1"), ("C", f"{f}_crank_c", f"{f}_idler")):
                p0, p1 = re[f"{f}_rod_{row}"]
                for parent, xf in ((cname, check._rod_barrel_xform(p0, p1)), (aname, check._rod_barrel_xform(p1, p0))):
                    pm = trimesh.collision.CollisionManager()
                    pm.add_object(parent, scene.meshes[parent], poses[parent])
                    scene._rod_barrel_mgr.set_transform("barrel", xf)
                    d = float(pm.min_distance_other(scene._rod_barrel_mgr))
                    if d < worst[0]:
                        worst = (d, (f, row, parent, q))
    assert worst[0] >= 0.20, (scene.size, worst)

    # Revert-killer: unstepped r=3.5 mm stud boss on ring_link1 collides with nominal Ø5.0 mm ring_rod_B_arm_barrel in Scene.clashes()
    q_hit = {"ring_abd": -15.0, "ring_mcp": -10.0, "ring_pip": 80.0}
    assert scene.feasible(q_hit) and scene.clashes(q_hit) == []
    from cad import parts
    y_b, z_b = parts.polar(P.ARM_B, P.ARM_PHASE_B_DEG)
    orig_l1 = scene.meshes["ring_link1"]
    old_boss = trimesh.creation.cylinder(radius=3.5, height=P.STUD_BOSS_T, sections=32)
    old_boss.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [0, 1, 0]))
    old_boss.apply_translation([P.ARM_X_B - P.BALL_STANDOFF - P.STUD_BOSS_T / 2, y_b, z_b])
    try:
        scene.meshes["ring_link1"] = trimesh.util.concatenate([orig_l1, old_boss])
        scene.manager.remove_object("ring_link1")
        scene.manager.add_object("ring_link1", scene.meshes["ring_link1"])
        cl = scene.clashes(q_hit)
        assert any("ring_link1" in pair and "ring_rod_B_arm_barrel" in pair for pair in cl), cl
    finally:
        scene.meshes["ring_link1"] = orig_l1
        scene.manager.remove_object("ring_link1")
        scene.manager.add_object("ring_link1", orig_l1)


def test_inter_rod_barrel_to_shaft_and_ball_collisions_caught_and_clear(scene):
    """Council R7 NEON-R7-3 & DEEP-G1-C02: Scene.clashes() and Scene.rod_gaps() must check ALL inter-rod
    solid pairs (barrel-barrel, barrel-shaft, barrel-ball, shaft-shaft, ball-shaft, ball-ball) across
    distinct pushrods; index (15, -10, 0) must stay >= ROD_CLEARANCE clear on M & L; and inflating a barrel
    must trigger both barrel-vs-ball and barrel-vs-shaft hits."""
    q_r73 = {"index_abd": 15.0, "index_mcp": -10.0, "index_pip": 0.0}
    assert scene.feasible(q_r73) and in_firmware_limits(scene.size, q_r73)
    assert scene.clashes(q_r73) == [], (scene.size, scene.clashes(q_r73))
    gaps = scene.rod_gaps("index", q_r73)
    assert all(v >= P.ROD_CLEARANCE for v in gaps.values()), (scene.size, gaps)

    # Revert-killer: inflating pushrod barrel diameter must be caught in BOTH Scene.clashes() AND Scene.rod_gaps()
    orig_bar = scene._rod_barrel_unit
    try:
        scene._rod_barrel_unit = check._rod_barrel_mesh(diameter=16.0)
        cl = scene.clashes(q_r73)
        assert any(
            ("index_rod_C_crank_barrel" in pair and "index_rod_B_crank" in pair)
            or ("index_rod_B_crank_barrel" in pair and "index_rod_C" in pair)
            for pair in cl
        ), cl
        gaps_hit = scene.rod_gaps("index", q_r73)
        assert min(gaps_hit["rod-rod"], gaps_hit["rod-link"]) <= 1e-6, gaps_hit
    finally:
        scene._rod_barrel_unit = orig_bar


def test_exact_segment_cylinder_box_and_horn_gap_helpers():
    """DEEP-G1-M06: direct analytical ground-truth unit tests for segment_gap, point_gap (zero-length safe),
    exact continuous _segment_box_gap, solid flat-ended _cylinder_box_gap (including end-cap disks), and
    3 mm servo horn + own-parent servo inclusion in Scene.inter_finger_rod_gaps()."""
    # 1. Zero-length capsules never raise ZeroDivisionError
    p = np.array([1.0, 2.0, 3.0])
    q = np.array([4.0, 2.0, 3.0])
    assert check.segment_gap((p, p, 0.5), (q, q, 0.5)) == pytest.approx(2.0, abs=1e-12)
    assert check.segment_gap((p, p, 0.5), (q, q + np.array([0.0, 5.0, 0.0]), 0.5)) == pytest.approx(2.0, abs=1e-12)
    assert check.point_gap(q, (p, p, 0.5)) == pytest.approx(2.5, abs=1e-12)

    # 2. Exact continuous _segment_box_gap catches 95 mm rod midpoint-edge hard collision (formerly +0.485 mm with n=33)
    box_edge = ((0.0, 10.0), (0.0, 10.0), (1.484375 - 0.1, 1.484375 + 0.1))
    assert check._segment_box_gap(np.array([0.0, 0.0, -47.5]), np.array([0.0, 0.0, 47.5]), 1.0, box_edge) == pytest.approx(-1.0, abs=1e-12)
    assert check._segment_box_gap(np.array([4.0, 0.0, 5.0]), np.array([0.0, 4.0, 5.0]), 0.5, ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0))) == pytest.approx(math.sqrt(18.0) - 0.5, abs=1e-12)

    # 3. Solid flat-ended _cylinder_box_gap includes both flat end-cap disks (exact -1.0 and -0.5 mm end-cap penetration)
    assert check._cylinder_box_gap(np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 9.0]), 2.5, ((-0.5, 0.5), (-0.5, 0.5), (-5.0, 1.0))) == pytest.approx(-1.0, abs=1e-5)
    assert check._cylinder_box_gap(np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 9.0]), 2.5, ((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5))) == pytest.approx(-0.5, abs=1e-5)
    assert check._cylinder_box_gap(np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 9.0]), 2.5, ((-0.5, 0.5), (-0.5, 0.5), (-3.0, -1.0))) == pytest.approx(1.0, abs=1e-9)
    assert check._cylinder_box_gap(np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 9.0]), 2.5, ((4.0, 6.0), (-1.0, 1.0), (2.0, 7.0))) == pytest.approx(1.5, abs=1e-9)

    # 4. 3 mm servo horn cylinder helper & inter_finger_rod_gaps() includes own-parent servo + 3 mm horn
    assert check._cylinder_z_cyl_gap(np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 10.0]), 2.5, -3.0, 0.0, 8.0) == pytest.approx(1.0, abs=1e-9)
    assert check._cylinder_z_cyl_gap(np.array([0.0, 0.0, -0.5]), np.array([0.0, 0.0, 8.5]), 2.5, -3.0, 0.0, 8.0) == pytest.approx(-0.5, abs=1e-5)

    # 5. NEON-R8-2 & CARBON-R8-2: exact interior Z-slab depth in _segment_z_cyl_gap() (cap-to-cap core chords)
    assert check._segment_z_cyl_gap(np.array([0.0, 0.0, -3.0]), np.array([9.0, 0.0, 0.0]), 0.0, -3.0, 0.0, 8.0) == pytest.approx(-1.5, abs=1e-12)
    assert check._segment_z_cyl_gap(np.array([0.0, 0.0, -3.0]), np.array([9.0, 0.0, 0.0]), 1.0, -3.0, 0.0, 8.0) == pytest.approx(-2.5, abs=1e-12)
    assert check._segment_z_cyl_gap(np.array([0.0, 0.0, -3.0]), np.array([0.0, 0.0, 0.0]), 0.0, -3.0, 0.0, 8.0) == pytest.approx(-1.5, abs=1e-12)
    assert check._segment_z_cyl_gap(np.array([0.0, 0.0, -3.01]), np.array([4.0, 0.0, 0.01]), 0.1, -3.0, 0.0, 8.0) == pytest.approx(-1.6, abs=1e-12)

    # 6. NEON-R8-2, CARBON-R8-2 & OPUS-R8-4: shallow-angle overlapping tilted cylinders, Opus exact reproducers,
    #    box L-BFGS-B stall reproducer, and seeded 200-case grazing brute-force SDF property tests for BOTH helpers
    for ang_deg, ctr in ((2.0, [10.6, 0.0, 1.5]), (5.0, [10.7, 0.0, 2.0])):
        u = np.array([math.sin(math.radians(ang_deg)), 0.0, math.cos(math.radians(ang_deg))])
        c = np.array(ctr)
        got = check._cylinder_z_cyl_gap(c - 4.5 * u, c + 4.5 * u, 2.5, -3.0, 0.0, 8.0)
        assert got < -0.05, (ang_deg, ctr, got)

    # Exact OPUS-R8-4 overlapping _cylinder_z_cyl_gap reproducers (both must return <= 0)
    opus_z1 = check._cylinder_z_cyl_gap(
        np.array([-4.816892605976359, 5.92775504285978, 4.132264881230924]),
        np.array([-4.539826075058609, 5.914701705038351, 0.06025788422813916]),
        2.5, -3.0, 0.0, 8.0,
    )
    opus_z2 = check._cylinder_z_cyl_gap(
        np.array([5.332619702203946, 7.666020528658521, -6.319537795728089]),
        np.array([10.319222202906257, 7.673047241155512, 3.2267606990708684]),
        2.5, -3.0, 0.0, 8.0,
    )
    assert opus_z1 <= 0.0 and opus_z2 <= 0.0, (opus_z1, opus_z2)

    # Exact grazing _cylinder_box_gap L-BFGS-B ABNORMAL-termination reproducer (true gap ~0.021243 mm)
    got_box_stall = check._cylinder_box_gap(
        np.array([-0.8312109996230159, 12.079200443505865, -22.449088088705118]),
        np.array([1.4603386686352318, 12.021177192144929, -14.81126423663069]),
        2.5, A.SERVO_BOX,
    )
    assert got_box_stall == pytest.approx(0.021243372, abs=1e-6), got_box_stall

    # Seeded 200-case grazing property tests for BOTH _cylinder_box_gap and _cylinder_z_cyl_gap vs brute-force SDF
    # (every sample point lies on the solid cylinder, so brute_force_sdf >= true_dist; helper <= brute_force_sdf + 1e-6)
    def _sample_cyl(p0: np.ndarray, p1: np.ndarray, r: float) -> np.ndarray:
        ax = p1 - p0
        L = float(np.linalg.norm(ax))
        u = ax / L if L > 1e-12 else np.array([0.0, 0.0, 1.0])
        ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        t1 = np.cross(u, ref)
        t1 /= float(np.linalg.norm(t1))
        t2 = np.cross(u, t1)
        th = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
        ring = np.cos(th)[:, None] * t1 + np.sin(th)[:, None] * t2
        zs = np.linspace(0.0, L, 33)
        pts = [p0 + z * u + r * ring for z in zs]
        for z in (0.0, L):
            pts.append((p0 + z * u)[None, :])
            for rr in np.linspace(0.0, r, 6)[1:]:
                pts.append(p0 + z * u + rr * ring)
        return np.vstack(pts)

    rng_g = np.random.default_rng(20261208)
    b_lo = np.array([A.SERVO_BOX[0][0], A.SERVO_BOX[1][0], A.SERVO_BOX[2][0]])
    b_hi = np.array([A.SERVO_BOX[0][1], A.SERVO_BOX[1][1], A.SERVO_BOX[2][1]])
    b_mid = 0.5 * (b_lo + b_hi)
    for idx in range(200):
        face = int(rng_g.integers(0, 3))
        sign = -1.0 if rng_g.random() < 0.5 else 1.0
        r = 2.5
        L = float(rng_g.uniform(4.0, 12.0))
        u = rng_g.normal(size=3)
        u[face] *= float(rng_g.uniform(0.0, 0.15))
        u /= float(np.linalg.norm(u))
        c = b_mid.copy()
        for ax in range(3):
            if ax == face:
                c[ax] = (b_hi[ax] if sign > 0 else b_lo[ax]) + sign * (r + float(rng_g.uniform(-0.3, 0.3)))
            else:
                c[ax] = float(rng_g.uniform(b_lo[ax] - 3.0, b_hi[ax] + 3.0))
        p0, p1 = c - 0.5 * L * u, c + 0.5 * L * u
        got = check._cylinder_box_gap(p0, p1, r, A.SERVO_BOX)
        pts = _sample_cyl(p0, p1, r)
        d_out = np.linalg.norm(np.maximum(0.0, np.maximum(b_lo - pts, pts - b_hi)), axis=1)
        inside = np.all((pts >= b_lo) & (pts <= b_hi), axis=1)
        d_in = -np.min(np.minimum(pts - b_lo, b_hi - pts), axis=1)
        brute_sdf = float(np.min(np.where(inside, d_in, d_out)))
        assert got <= brute_sdf + 1e-6, f"box grazing trial {idx}: got={got:.6f} > brute_sdf={brute_sdf:.6f}"
        if brute_sdf < -1e-6:
            assert got <= 0.0, f"box grazing trial {idx}: FALSE SAFE got={got:.6f} with brute_sdf={brute_sdf:.6f}"

    for idx in range(200):
        ang = float(rng_g.uniform(0.1, 15.0))
        az = float(rng_g.uniform(0.0, 2.0 * math.pi))
        u = np.array([math.sin(math.radians(ang)) * math.cos(az), math.sin(math.radians(ang)) * math.sin(az), math.cos(math.radians(ang))])
        r = 2.5
        L = float(rng_g.uniform(4.0, 12.0))
        rad = 8.0 + r + float(rng_g.uniform(-0.4, 0.4))
        c = np.array([rad * math.cos(az), rad * math.sin(az), float(rng_g.uniform(-4.0, 4.0))])
        p0, p1 = c - 0.5 * L * u, c + 0.5 * L * u
        got = check._cylinder_z_cyl_gap(p0, p1, r, -3.0, 0.0, 8.0)
        pts = _sample_cyl(p0, p1, r)
        dr = np.hypot(pts[:, 0], pts[:, 1]) - 8.0
        dz = np.maximum(0.0, np.maximum(-3.0 - pts[:, 2], pts[:, 2] - 0.0))
        out = (dr > 0.0) | (dz > 0.0)
        brute_sdf = float(np.min(np.where(out, np.hypot(np.maximum(dr, 0.0), dz), np.maximum(dr, np.maximum(-3.0 - pts[:, 2], pts[:, 2] - 0.0)))))
        assert got <= brute_sdf + 1e-6, f"zcyl grazing trial {idx}: got={got:.6f} > brute_sdf={brute_sdf:.6f}"
        if brute_sdf < -1e-6:
            assert got <= 0.0, f"zcyl grazing trial {idx}: FALSE SAFE got={got:.6f} with brute_sdf={brute_sdf:.6f}"

    # Deterministic 100-trial grazing/oblique fuzz against dense S^2 dual + 128-gon FCL (0 false-safe, 0 overestimates)
    rng = np.random.default_rng(20261208)
    s2 = []
    for i in range(1200):
        z = (i + 0.5) / 1200.0
        rr = math.sqrt(max(0.0, 1.0 - z * z))
        phi = 2.0 * math.pi * i / ((1.0 + math.sqrt(5.0)) / 2.0)
        s2.append([rr * math.cos(phi), rr * math.sin(phi), z])
    s2_arr = np.array(s2)
    c_horn = trimesh.creation.cylinder(radius=8.0, height=3.0, sections=128)
    c_horn.apply_translation([0.0, 0.0, -1.5])
    hmgr = trimesh.collision.CollisionManager()
    hmgr.add_object("horn", c_horn)
    for idx in range(100):
        if idx < 60:
            ang = float(rng.uniform(0.3, 10.0))
            az = float(rng.uniform(0.0, 2.0 * math.pi))
            u = np.array([math.sin(math.radians(ang)) * math.cos(az), math.sin(math.radians(ang)) * math.sin(az), math.cos(math.radians(ang))])
            r = float(rng.uniform(1.0, 3.0))
            L = float(rng.uniform(4.0, 12.0))
            rad = 8.0 + r + float(rng.uniform(-1.5, 1.5))
            c = np.array([rad * math.cos(az), rad * math.sin(az), float(rng.uniform(-4.0, 5.0))])
        else:
            u = rng.normal(size=3)
            u /= float(np.linalg.norm(u))
            r = float(rng.uniform(0.5, 3.5))
            L = float(rng.uniform(2.0, 14.0))
            c = rng.uniform(-13.0, 13.0, 3)
        p0, p1 = c - 0.5 * L * u, c + 0.5 * L * u
        got = check._cylinder_z_cyl_gap(p0, p1, r, -3.0, 0.0, 8.0)
        u1 = s2_arr @ u
        u2 = s2_arr[:, 2]
        e1 = 0.5 * L * np.abs(u1) + r * np.sqrt(np.maximum(0.0, 1.0 - u1 * u1))
        e2 = 1.5 * np.abs(u2) + 8.0 * np.sqrt(np.maximum(0.0, 1.0 - u2 * u2))
        dual_lb = float(np.max(np.abs(s2_arr @ (c - np.array([0.0, 0.0, -1.5]))) - (e1 + e2)))
        c1 = trimesh.creation.cylinder(radius=r, height=L, sections=128)
        c1.apply_translation([0.0, 0.0, 0.5 * L])
        c1.apply_transform(check._capsule_xform(p0, p1))
        hit = bool(hmgr.in_collision_single(c1))
        if hit:
            assert got <= 1e-4, f"trial {idx}: FALSE SAFE got={got:.6f} on overlapping cylinders"
            assert got >= dual_lb - 1e-4, f"trial {idx}: penetration over-depth got={got:.6f} < dual={dual_lb:.6f}"
        else:
            fd = float(hmgr.min_distance_single(c1))
            assert got <= fd + 1e-4, f"trial {idx}: overestimated clearance got={got:.6f} > fcl={fd:.6f}"
            assert got >= dual_lb - 1e-4, f"trial {idx}: below dual lower bound got={got:.6f} < dual={dual_lb:.6f}"

    sc = check.Scene("M")
    gaps = sc.inter_finger_rod_gaps()
    assert ("index_rod_B", "servo_index_mcp") in gaps and gaps[("index_rod_B", "servo_index_mcp")] > 5.0
    assert ("index_rod_B_crank_barrel", "servo_index_mcp") in gaps and gaps[("index_rod_B_crank_barrel", "servo_index_mcp")] > 5.0
