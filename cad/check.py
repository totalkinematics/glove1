"""Clash and pinch checks on the posed glove (docs/safety.md S3, decisions K4).

Usage: uv run python cad/check.py

`Scene` loads the STLs once and answers, for a hand size and pose:
  clashes(q)  - pairs of glove parts on different links that touch (servos and pushrods included)
  pinch(q)    - glove parts closer than PINCH_CLEARANCE to a part of the hand they are not strapped to
tests/test_clash.py sweeps both over every joint range for both hand sizes.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import trimesh  # noqa: E402

from cad import assembly as A  # noqa: E402
from cad import kinematics as K  # noqa: E402
from cad import parameters as P  # noqa: E402

STL_DIR = ROOT / "stl"
# Parts strapped to a hand segment, or joined to another link by a pin, a horn or a ball: contact is the design.
JOINED = {
    ("carriage", "link1"), ("carriage", "idler"), ("idler", "coupler"), ("coupler", "link2"), ("link1", "link2"),
    ("link1", "idler"), ("link2", "saddle"), ("carriage", "servo_abd"), ("crank_b", "servo_mcp"), ("crank_c", "servo_pip"),
}  # fmt: skip
THUMB_JOINED = {
    ("thumb_carriage", "servo_thumb_yaw"), ("thumb_link1", "servo_thumb_shoulder"), ("thumb_link2", "servo_thumb_elbow"),
    ("thumb_link2", "thumb_saddle"), ("thumb_ip_crank", "servo_thumb_ip"), ("thumb_ip_crank", "thumb_ip_coupler"),
    ("thumb_ip_coupler", "thumb_ip_link"),
}  # fmt: skip
# Glove parts that ride on a digit (docs/safety.md S3): they count as part of that digit. A pose in which one
# of them would pass through another digit cannot be made; where they merely touch one, they touch as a ring
# would, with the operator's own force or at most the capped saddle force.
FINGER_RIDERS = ("saddle",)
THUMB_RIDERS = ("thumb_saddle", "servo_thumb_ip", "thumb_ip_crank", "thumb_ip_coupler", "thumb_ip_link")


def segment_gap(a: tuple, b: tuple) -> float:
    """Gap between two capsules (end, end, radius); negative when they overlap."""
    (p1, q1, r1), (p2, q2, r2) = a, b
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    aa, ee, f = float(d1 @ d1), float(d2 @ d2), float(d2 @ r)
    c, bb = float(d1 @ r), float(d1 @ d2)
    denom = aa * ee - bb * bb
    s = min(max((bb * f - c * ee) / denom, 0.0), 1.0) if denom > 1e-9 else 0.0
    t = min(max((bb * s + f) / ee, 0.0), 1.0)
    s = min(max((bb * t - c) / aa, 0.0), 1.0)
    return float(np.linalg.norm(p1 + d1 * s - (p2 + d2 * t))) - r1 - r2


def digit(name: str) -> str:
    return name.split("_")[0]


def hand_gap(size: str, q: Mapping[str, float] | None = None) -> float:
    """Smallest gap between two different digits of the hand model; a pose with a negative gap cannot be made.

    Neighbouring fingers also keep their side-by-side order: a finger does not cross under or over the next
    (the MCP's collateral ligaments stop it), so a pose that overlaps two fingers seen from the back is out.
    """
    caps = A.hand_capsules(size, q)
    names = list(caps)
    gap = min(segment_gap(caps[a], caps[b]) for i, a in enumerate(names) for b in names[i + 1:] if digit(a) != digit(b))
    order = ("index", "middle", "ring", "pinky")
    for a, b in zip(order, order[1:]):
        for seg in ("proximal", "middle", "distal"):
            (_, qa, ra), (_, qb, rb) = caps[f"{a}_{seg}"], caps[f"{b}_{seg}"]
            gap = min(gap, float(qa[0] - qb[0]) - ra - rb)
    return gap


def _box(extents) -> trimesh.Trimesh:
    (x0, x1), (y0, y1), (z0, z1) = extents
    m = trimesh.creation.box((x1 - x0, y1 - y0, z1 - z0))
    m.apply_translation(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
    return m


def _servo() -> trimesh.Trimesh:
    horn = trimesh.creation.cylinder(P.XL330.horn_d / 2, P.XL330.horn_t, sections=24)
    horn.apply_translation((0, 0, -P.XL330.horn_t / 2))
    return trimesh.util.concatenate([_box(A.SERVO_BOX), horn])


def _capsule(p0: np.ndarray, p1: np.ndarray, r: float) -> trimesh.Trimesh:
    axis = p1 - p0
    length = float(np.linalg.norm(axis))
    m = trimesh.creation.capsule(height=length, radius=r, count=[12, 12])
    m.apply_translation((0, 0, length / 2))
    m.apply_transform(trimesh.geometry.align_vectors((0, 0, 1), axis / length))
    m.apply_translation(p0)
    return m


def joined(a: str, b: str) -> bool:
    """True if the two instances share a pin, horn or ball (same finger), so touching is intended."""
    fa, _, pa = a.partition("_")
    fb, _, pb = b.partition("_")
    if a.startswith("servo_") and b.startswith("servo_"):
        return False
    for x, y in ((a, b), (b, a)):
        if (x, y) in THUMB_JOINED:
            return True
        if y.startswith("servo_"):  # servo_<finger>_<joint>
            _, f, joint = y.split("_", 2)
            if x.startswith(f + "_") and (x[len(f) + 1:], f"servo_{joint}") in JOINED:
                return True
    return fa == fb and ((pa, pb) in JOINED or (pb, pa) in JOINED)


class Scene:
    def __init__(self, size: str) -> None:
        self.size = size
        self.instances = A.instances(size)
        self.meshes = {i.name: (_servo() if i.shape == "servo" else trimesh.load(STL_DIR / f"{i.shape}.stl", force="mesh"))
                       for i in self.instances}  # fmt: skip
        self.link = {i.name: i.link for i in self.instances}
        self.manager = trimesh.collision.CollisionManager()
        for i in self.instances:
            self.manager.add_object(i.name, self.meshes[i.name])
        self.palm = _box(A.palm_box(size))
        self.rider_of = {}  # glove part -> the digit it rides on
        for i in self.instances:
            if i.name in THUMB_RIDERS:
                self.rider_of[i.name] = "thumb"
            elif i.name.split("_", 1)[-1] in FINGER_RIDERS:
                self.rider_of[i.name] = digit(i.name)
        self.fixed = trimesh.collision.CollisionManager()  # everything that is not strapped to a digit
        for i in self.instances:
            if i.name not in self.rider_of:
                self.fixed.add_object(i.name, self.meshes[i.name])
        self.fixed_no_deck = trimesh.collision.CollisionManager()  # the deck rests on the back of the hand
        for i in self.instances:
            if i.name not in self.rider_of and i.name != "deck":
                self.fixed_no_deck.add_object(i.name, self.meshes[i.name])
        self.riders = {}
        for name in self.rider_of:
            self.riders[name] = trimesh.collision.CollisionManager()
            self.riders[name].add_object(name, self.meshes[name])

    def pose(self, q: Mapping[str, float] | None) -> dict[str, np.ndarray]:
        frames = A.link_frames(self.size, q)
        out = {i.name: frames[i.link] @ i.local for i in self.instances}
        for name, m in out.items():
            self.manager.set_transform(name, m)
        return out

    def clashes(self, q: Mapping[str, float] | None = None) -> list[tuple[str, str]]:
        self.pose(q)
        _, names = self.manager.in_collision_internal(return_names=True)
        hits = {tuple(sorted(p)) for p in names if self.link[p[0]] != self.link[p[1]] and not joined(*p)}
        rods = trimesh.collision.CollisionManager()
        for name, (p0, p1) in A.rods(self.size, q).items():
            # the rod between its two ball links; the links themselves sit on the crank and the arm
            d = (p1 - p0) / np.linalg.norm(p1 - p0)
            rods.add_object(name, _capsule(p0 + d * P.BALL_LINK_D, p1 - d * P.BALL_LINK_D, P.ROD_D / 2))
        _, names = self.manager.in_collision_other(rods, return_names=True)
        hits |= {tuple(sorted(p)) for p in names}
        _, names = rods.in_collision_internal(return_names=True)
        return sorted(hits | {tuple(sorted(p)) for p in names})

    def feasible(self, q: Mapping[str, float] | None = None) -> bool:
        """True if the hand can make the pose with the glove on: no digit, and nothing strapped to a digit,
        passes through another digit."""
        if hand_gap(self.size, q) < 0:
            return False
        poses = self.pose(q)
        caps = A.hand_capsules(self.size, q)
        for rider, on in self.rider_of.items():
            self.riders[rider].set_transform(rider, poses[rider])
            for name, c in caps.items():
                if digit(name) != on and self.riders[rider].in_collision_single(_capsule(*c)):
                    return False
        return True

    def pinch(self, q: Mapping[str, float] | None = None) -> list[tuple[str, str, float]]:
        """(glove part, hand part, gap in mm) wherever a part that is not strapped to the hand comes within
        PINCH_CLEARANCE of it (the deck rests on the back of the hand, on its pad). Pushrods are left out:
        they run above the servo tops, more than 30 mm over the hand."""
        poses = self.pose(q)
        for manager in (self.fixed, self.fixed_no_deck):
            for name in manager._objs:
                manager.set_transform(name, poses[name])
        body = {"palm": self.palm, **{n: _capsule(*c) for n, c in A.hand_capsules(self.size, q).items()}}
        out = []
        for hand_part, mesh in body.items():
            manager = self.fixed_no_deck if hand_part == "palm" else self.fixed
            gap, name = manager.min_distance_single(mesh, return_name=True)
            if gap < P.PINCH_CLEARANCE:
                out.append((name, hand_part, round(float(gap), 2)))
        return out


def main() -> int:
    bad = 0
    for size in P.SIZES:
        scene = Scene(size)
        hits, pinches = scene.clashes(), scene.pinch()
        print(f"size {size} home: {len(hits)} clashes, {len(pinches)} pinch gaps under {P.PINCH_CLEARANCE} mm")
        for h in (*hits, *pinches):
            print("  ", h)
        bad += len(hits) + len(pinches)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
