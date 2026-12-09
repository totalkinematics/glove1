"""Lightweight kinematics and force-bound helpers shared across tests without importing CAD/mesh libraries."""

from __future__ import annotations

import itertools
import math
import random

import numpy as np
import pytest

from cad import kinematics as K
from cad import parameters as P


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


def firmware_box_samples(n: int, seed: int):
    """Servo vectors drawn uniformly inside the firmware's limits (parameters.JOINTS), corners included."""
    rng = random.Random(seed)
    for i in range(n):
        if i < 2 ** 6:  # the corners of the box the reviewer's sweep reached, a few joints at a time
            yield {j.name: (j.hi if (i >> (k % 6)) & 1 else j.lo) for k, j in enumerate(P.JOINTS)}
        else:
            yield {j.name: rng.uniform(j.lo, j.hi) for j in P.JOINTS}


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


@pytest.fixture(scope="module")
def worst_force_per_torque() -> float:
    worst = 0.0
    for hand in P.HANDS.values():
        for f in P.FINGERS:
            worst = max(worst, max(saddle_force_per_torque(hand, q, f) for q in finger_poses(f, 7)))
        worst = max(worst, max(saddle_force_per_torque(hand, q, "thumb") for q in thumb_poses(4)))
    return worst
