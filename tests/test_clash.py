"""Clash and pinch acceptance (docs/spec.md; docs/safety.md S3; decisions K4).

The committed STLs, the servos and the pushrods are posed by cad/assembly.py for a hand size and a hand
pose; FCL finds contacts on the real meshes. A pose the hand cannot make (two digits, or something strapped
to a digit, passing through each other) is skipped, never passed: each sweep says how many it kept.
"""

from __future__ import annotations

import csv
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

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


def test_home_pose_is_clear(scene):
    assert scene.feasible() and clean(scene, None) == []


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
