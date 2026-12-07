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
        q[joint] = value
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
    """True if every servo angle of the pose lies inside the limits the firmware allows (parameters.JOINTS)."""
    try:
        s = K.servo_angles(P.HANDS[size], q)
    except K.Unreachable:
        return False
    return all(j.lo <= s[j.name] <= j.hi for j in P.JOINTS)


def corner_poses(finger: str):
    """One finger at the corners of its range, hyperextension with full spread included; its neighbours fan
    with it as in sweep_pose. 1D sweeps hold the other joints at home, so they never combine these."""
    for mcp in (P.FINGER_MCP[0], -5.0, 0.0, P.ABD_FREE_MCP, P.FINGER_MCP[1]):
        lo, hi = K.abd_range(finger, mcp)
        for abd in sorted({lo, 0.0, hi}):
            for pip in (P.FINGER_PIP[0], 20.0, 50.0, P.FINGER_PIP[1]):
                q = sweep_pose(f"{finger}_abd", abd) if abd else {}
                q.update({f"{finger}_mcp": mcp, f"{finger}_pip": pip})
                yield q


@pytest.mark.parametrize("finger", P.FINGERS)
def test_finger_range_corners_inside_the_firmware_limits_are_clear(scene, finger):
    """Neon review 2026-12-02, C23: every corner the hand can make and the firmware allows is clear."""
    kept, bad = 0, {}
    for q in corner_poses(finger):
        if not scene.feasible(q) or not in_firmware_limits(scene.size, q):
            continue
        kept += 1
        if hits := clean(scene, q):
            bad[tuple(round(q[f"{finger}_{j}"], 1) for j in ("abd", "mcp", "pip"))] = hits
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
        if not scene.feasible(q) or not in_firmware_limits(scene.size, q):
            continue
        kept += 1
        if hits := clean(scene, q):
            bad[i] = hits
    assert kept >= 4 and not bad, (kept, bad)


def test_no_intra_link_mesh_overlaps(scene):
    """Audit 2026-12-07 (GLOVE1-CAD-14): parts mounted on the same rigid link must not overlap in volume."""
    assert scene.intra_link_overlaps() == []


@pytest.mark.parametrize("finger", P.FINGERS)
def test_pushrods_ball_links_and_cranks_keep_their_clearance_over_the_whole_range(scene, finger):
    """Neon review 2026-12-02, C23: the back row's rod flies over the front row's crank and its ball link. Over a
    dense grid of the finger's range (MCP every 5 deg, PIP every 10, five abductions; its rods depend on nothing
    else) the two rods, their four ball links and the other row's crank stay ROD_CLEARANCE apart. A pose the hand
    cannot make is skipped."""
    worst = {}
    for mcp in np.arange(P.FINGER_MCP[0], P.FINGER_MCP[1] + 0.01, 5.0):
        lo, hi = K.abd_range(finger, mcp)
        for abd in np.linspace(lo, hi, 5):
            for pip in np.arange(P.FINGER_PIP[0], P.FINGER_PIP[1] + 0.01, 10.0):
                q = sweep_pose(f"{finger}_abd", float(abd)) if abd else {}
                q.update({f"{finger}_mcp": float(mcp), f"{finger}_pip": float(pip)})
                for name, gap in scene.rod_gaps(finger, q).items():
                    if gap < worst.get(name, (math.inf,))[0] and (gap >= P.ROD_CLEARANCE or scene.feasible(q)):
                        worst[name] = (round(gap, 2), (round(float(abd), 1), float(mcp), float(pip)))
    assert len(worst) == 4 and all(gap >= P.ROD_CLEARANCE for gap, _ in worst.values()), worst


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


@pytest.mark.parametrize("size", P.SIZES)
def test_the_thumb_ip_coupler_rides_beside_its_crank(size):
    """The coupler's plate lies 0.5 mm outboard of the IP crank (further from the thumb), on the crank's pin, in every IP angle.

    It was posed with the horn face's x counted twice and checked for clash and pinch 18 mm outboard of the
    thumb (Neon re-check 2026-12-02, glove1-hardware-3 F2)."""
    from cad.parts import T, thumb_ip

    g = thumb_ip(size)
    for ip in np.linspace(*P.THUMB_IP, 5):
        fr = A.link_frames(size, {"thumb_ip": float(ip)})
        local = np.linalg.inv(fr["thumb_proximal"]) @ fr["thumb_ip_coupler"]
        assert np.allclose(local[:3, 0], (1, 0, 0)), "the coupler turns about the phalanx's x"
        top = local[0, 3] + g["coupler_x"] + T  # the coupler plate's face towards the crank
        assert top == pytest.approx(g["face"] - P.CRANK_T - 0.5, abs=1e-6)
        pin = np.linalg.inv(fr["thumb_proximal"]) @ np.append(K.point(fr["thumb_ip_crank"], 0, 0, P.THUMB_IP_CRANK), 1)
        assert np.allclose(local[1:3, 3], pin[1:3])


def test_only_what_is_strapped_rides_with_the_thumb():
    """The IP servo, crank and coupler ride the thumb but move against it: counted as the thumb, a pose where one met a
    digit was skipped as one the hand cannot make (Neon re-check 2026-12-02, glove1-hardware-3 F2)."""
    scene = check.Scene("M")
    thumb = {name for name, on in scene.rider_of.items() if on == "thumb"}
    assert thumb == {"thumb_saddle", "thumb_ip_link"}


def test_the_crank_near_test_covers_the_horn_boss():
    """pinch()'s pushrod check asks the crank's mesh only when a rod comes near the capsule round the crank's arm; the
    crank reaches past that capsule by its horn boss, so the near test must allow for it (Neon re-check 2026-12-02,
    glove1-hardware-3 F4)."""
    scene = check.Scene("M")
    q = K.full({})
    cranks = K.crank_angles(K.arm_angles(P.HANDS["M"], q))
    worst = 0.0
    for finger in P.FINGERS:
        for row in "BC":
            x_h, s = K.rack_slot(finger, row)
            m = K.trans(x_h, P.RACK_SHAFT_Y, P.ROW_Z[row]) @ K.plane(cranks[finger, row])
            axis = (K.point(m, s * P.CRANK_T / 2), K.point(m, s * P.CRANK_T / 2, 0, K.RODS[finger, row].radius), P.LINK_W / 2)
            mesh = scene.meshes[f"{finger}_crank_{row.lower()}"].copy()
            mesh.apply_transform(m @ A._crank_local(s))
            worst = max(worst, max(check.point_gap(v, axis) for v in mesh.vertices))
    assert worst <= check.CRANK_BOSS_MM + 1e-6, worst
