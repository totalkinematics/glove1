"""Clash and pinch checks on the posed glove (docs/safety.md S3, decisions K4).

Usage: uv run python cad/check.py

`Scene` loads the STLs once and answers, for a hand size and pose:
  clashes(q)  - pairs of glove parts on different links that touch (servos and pushrods included)
  pinch(q)    - glove parts closer than PINCH_CLEARANCE to a part of the hand they are not strapped to
tests/test_clash.py sweeps both over every joint range for both hand sizes.
"""

from __future__ import annotations

import functools
import math
import sys
from collections.abc import Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from scipy.optimize import minimize, minimize_scalar  # noqa: E402
import trimesh  # noqa: E402

from cad import assembly as A  # noqa: E402
from cad import kinematics as K  # noqa: E402
from cad import parameters as P  # noqa: E402

STL_DIR = ROOT / "stl"
# Parts bolted directly onto a servo horn face: horn contact is the design, so JOINED/THUMB_JOINED exempts
# ONLY the horn cylinder (Scene.clashes() and Scene.own_servo_case_gaps() still check every horn-bolted part
# against its own XL330 plastic case body, OPUS-R14-2). Non-touching pin-jointed arm plates (0.50 mm running
# gaps) are NOT exempted here so Scene.clashes() catches stepped-elbow fold clashes directly (NEON-R11-2).
JOINED = {
    ("carriage", "servo_abd"), ("crank_b", "servo_mcp"), ("crank_c", "servo_pip"),
}  # fmt: skip
THUMB_JOINED = {
    ("thumb_carriage", "servo_thumb_yaw"), ("thumb_link1", "servo_thumb_shoulder"), ("thumb_link2", "servo_thumb_elbow"),
    ("thumb_ip_crank", "servo_thumb_ip"),
}  # fmt: skip
# Minimum clearance (mm) between any horn-bolted part and its own XL330 plastic case body across full P.JOINTS
# firmware limits (>= 2 * SERVO_POCKET_CLEAR; at nominal shaft_from_end = 9.5 mm: 0.613 mm on index/ring
# carriage, 0.937 mm on middle carriage, 3.000 mm on all 10 other horn-bolted parts; OPUS-R14-2).
OWN_SERVO_CASE_MIN_CLEARANCE = 0.50
# Glove parts that ride on a digit (docs/safety.md S3). Those strapped to it (STRAPPED below) count as part of
# that digit: a pose in which one would pass through another digit cannot be made; where they merely touch one, they touch as a ring
# would, with the operator's own force or at most the capped saddle force.
FINGER_RIDERS = ("saddle",)
THUMB_RIDERS = ("thumb_saddle", "servo_thumb_ip", "thumb_ip_crank", "thumb_ip_coupler", "thumb_ip_link")
# Of the riders only the caps, the thumb saddle and the tip link are strapped to skin. The IP servo, its crank and
# its coupler ride the thumb but move against it and against the fingers, so pinch() holds them off the hand as it
# does the deck's parts (Neon review 2026-12-02, M23).
STRAPPED = ("saddle", "thumb_saddle", "thumb_ip_link")


def strapped(name: str) -> bool:
    """True for a glove part strapped to the skin of a digit."""
    return name in STRAPPED or name.split("_", 1)[-1] in STRAPPED


def segment_gap(a: tuple, b: tuple) -> float:
    """Gap between two capsules (end, end, radius); negative when they overlap."""
    (p1, q1, r1), (p2, q2, r2) = a, b
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    aa, ee = float(d1 @ d1), float(d2 @ d2)
    if aa <= 1e-18 and ee <= 1e-18:
        return float(np.linalg.norm(r)) - r1 - r2
    if aa <= 1e-18:
        return point_gap(p1, b) - r1
    if ee <= 1e-18:
        return point_gap(p2, a) - r2
    f, c, bb = float(d2 @ r), float(d1 @ r), float(d1 @ d2)
    denom = aa * ee - bb * bb
    s = min(max((bb * f - c * ee) / denom, 0.0), 1.0) if denom > 1e-12 * aa * ee else 0.0
    t = (bb * s + f) / ee
    if t < 0.0:
        t = 0.0
        s = min(max(-c / aa, 0.0), 1.0)
    elif t > 1.0:
        t = 1.0
        s = min(max((bb - c) / aa, 0.0), 1.0)
    return float(np.linalg.norm(p1 + d1 * s - (p2 + d2 * t))) - r1 - r2


def point_gap(p: np.ndarray, capsule: tuple) -> float:
    """Gap between a point and a capsule (end, end, radius); negative inside it."""
    a, b, r = capsule
    d = b - a
    dd = float(d @ d)
    t = min(max(float((p - a) @ d) / dd, 0.0), 1.0) if dd > 1e-18 else 0.0
    return float(np.linalg.norm(p - (a + t * d))) - r


def rod_capsule(p0: np.ndarray, p1: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """A pushrod between its two ball links: the ball-centre segment less the ball's radius at each end, so the
    ball link's shank is in it (Neon re-check 2026-12-02, glove1-hardware-4 F2: a whole ball-link body was left out)."""
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    return p0 + d * P.BALL_LINK_D / 2, p1 - d * P.BALL_LINK_D / 2, P.ROD_D / 2


_CAPSULE_COUNT = (32, 48)  # (lat, lon): circumscribed overshoot <= 0.335% (<= 0.040 mm at L thumb r=12 mm)
_CYLINDER_SECTIONS = 64  # regular 64-gon: circumscribed overshoot <= 0.121% (<= 0.003 mm at Ø5 mm barrel)


def _circumscribed_cylinder(radius: float, height: float, sections: int = _CYLINDER_SECTIONS) -> trimesh.Trimesh:
    """Regular n-gon prism scaled radially by 1/cos(pi/n) so every side face sits at distance >= radius from Z
    (strictly contains the smooth cylinder so clearance queries never overestimate, OPUS-R6-1)."""
    return trimesh.creation.cylinder(radius=radius / math.cos(math.pi / sections), height=height, sections=sections)


@functools.lru_cache(maxsize=16)
def _capsule_inradius(count: tuple[int, int] = _CAPSULE_COUNT) -> float:
    """Minimum face-plane support margin n.v - (L/2)|n_z| of a unit-radius trimesh capsule across both its
    cylindrical barrel and hemispherical end caps; scaling radius by 1/inradius strictly circumscribes the smooth capsule."""
    m = trimesh.creation.capsule(height=1.0, radius=1.0, count=list(count))
    d = np.einsum("ij,ij->i", m.triangles_center, m.face_normals) - 0.5 * np.abs(m.face_normals[:, 2])
    return float(np.min(d))


def _circumscribed_capsule_local(length: float, radius: float, count: tuple[int, int] = _CAPSULE_COUNT) -> trimesh.Trimesh:
    """Circumscribed capsule along +Z on [0, length] strictly containing the smooth capsule of radius `radius`
    over both its barrel and both hemispherical end caps (OPUS-R6-1)."""
    m = trimesh.creation.capsule(height=length, radius=radius / _capsule_inradius(count), count=list(count))
    m.apply_translation((0.0, 0.0, length / 2.0))
    return m


def _capsule_xform(p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    """Rigid transform placing +Z along (p1 - p0) with origin at p0."""
    axis = p1 - p0
    u = axis / float(np.linalg.norm(axis))
    m = trimesh.geometry.align_vectors((0, 0, 1), u)
    m[:3, 3] = p0
    return m


def _rod_barrel_mesh(diameter: float = P.BALL_LINK_BARREL_D) -> trimesh.Trimesh:
    """Canonical circumscribed Ødiameter ball-link stem barrel along +Z on [BALL_LINK_D/2, BALL_LINK_STEM_LEN]."""
    t0, t1 = P.BALL_LINK_D / 2.0, P.BALL_LINK_STEM_LEN
    m = _circumscribed_cylinder(radius=diameter / 2.0, height=t1 - t0)
    m.apply_translation((0.0, 0.0, (t0 + t1) / 2.0))
    return m


def _rod_barrel_xform(p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    """Rigid transform placing +Z along (p1 - p0) with origin at p0."""
    return _capsule_xform(p0, p1)


def rod_barrel(p0: np.ndarray, p1: np.ndarray, diameter: float = P.BALL_LINK_BARREL_D) -> trimesh.Trimesh:
    """Nominal Ø5.0 mm RC M2 ball-link stem barrel along [BALL_LINK_D/2, BALL_LINK_STEM_LEN] from p0 toward p1 (NEON-R6-2)."""
    m = _rod_barrel_mesh(diameter)
    m.apply_transform(_rod_barrel_xform(p0, p1))
    return m


def finger_link2_barrel_local(finger: str) -> np.ndarray:
    """Local rigid transform placing a finger's saddle-end Ø5.0 mm ball-link stem barrel in `<finger>_link2`'s frame.
    For `ring`, rotates the stem axis by +RING_LINK2_TIP_TILT_DEG about +Y through the kinematic ball center (0, 0, LINK2)
    matching link2_ring()'s angled distal tip (CARBON-R11-1)."""
    if finger == "ring":
        return K.trans(0.0, 0.0, P.LINK2) @ K.rot("y", P.RING_LINK2_TIP_TILT_DEG) @ K.trans(0.0, 0.0, -P.LINK2)
    return np.eye(4)


def _point_box_signed_dist(p: np.ndarray, box_extents) -> float:
    """Exact signed Euclidean distance from point `p` to an axis-aligned box (negative inside)."""
    (bx0, bx1), (by0, by1), (bz0, bz1) = box_extents
    dx = max(bx0 - float(p[0]), 0.0, float(p[0]) - bx1)
    dy = max(by0 - float(p[1]), 0.0, float(p[1]) - by1)
    dz = max(bz0 - float(p[2]), 0.0, float(p[2]) - bz1)
    if dx > 0.0 or dy > 0.0 or dz > 0.0:
        return math.sqrt(dx * dx + dy * dy + dz * dz)
    return -min(
        float(p[0]) - bx0, bx1 - float(p[0]),
        float(p[1]) - by0, by1 - float(p[1]),
        float(p[2]) - bz0, bz1 - float(p[2]),
    )


def _segment_box_gap(p0: np.ndarray, p1: np.ndarray, radius: float, box_extents) -> float:
    """Exact analytical signed clearance (mm; negative on overlap) between a radius-`radius` capsule on [p0, p1]
    and an axis-aligned box — exact continuous piecewise-quadratic minimization with zero discretization error (DEEP-G1-M06)."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    d = p1 - p0
    if float(d @ d) <= 1e-18:
        return _point_box_signed_dist(p0, box_extents) - radius
    b_lo = np.array([box_extents[0][0], box_extents[1][0], box_extents[2][0]], dtype=float)
    b_hi = np.array([box_extents[0][1], box_extents[1][1], box_extents[2][1]], dtype=float)
    # 1. Exact slab test for segment intersection with AABB
    t_enter, t_exit = 0.0, 1.0
    for i in range(3):
        if abs(d[i]) <= 1e-15:
            if p0[i] < b_lo[i] or p0[i] > b_hi[i]:
                t_enter, t_exit = 1.0, 0.0
                break
        else:
            u0 = (b_lo[i] - p0[i]) / d[i]
            u1 = (b_hi[i] - p0[i]) / d[i]
            if u0 > u1:
                u0, u1 = u1, u0
            t_enter = max(t_enter, u0)
            t_exit = min(t_exit, u1)
    if t_enter <= t_exit:
        # Segment enters AABB: maximize concave piecewise-linear depth(t) = min_k (a_k t + c_k) over [t_enter, t_exit]
        lines = []
        for i in range(3):
            lines.append((float(d[i]), float(p0[i] - b_lo[i])))
            lines.append((-float(d[i]), float(b_hi[i] - p0[i])))
        cands = [t_enter, t_exit]
        for i in range(len(lines)):
            ai, ci = lines[i]
            for j in range(i + 1, len(lines)):
                aj, cj = lines[j]
                if abs(ai - aj) > 1e-15:
                    t_x = (cj - ci) / (ai - aj)
                    if t_enter < t_x < t_exit:
                        cands.append(t_x)
        max_depth = max(min(a * t + c for a, c in lines) for t in cands)
        return -max_depth - radius
    # 2. Disjoint from AABB: D^2(t) is convex piecewise-quadratic across <= 8 axis-crossing breakpoints
    breaks = [0.0, 1.0]
    for i in range(3):
        if abs(d[i]) > 1e-15:
            for bound in (b_lo[i], b_hi[i]):
                t_b = (bound - p0[i]) / d[i]
                if 0.0 < t_b < 1.0:
                    breaks.append(float(t_b))
    breaks.sort()
    best_sq = math.inf
    for k in range(len(breaks) - 1):
        ta, tb = breaks[k], breaks[k + 1]
        if tb - ta <= 1e-15:
            continue
        tm = 0.5 * (ta + tb)
        pm = p0 + tm * d
        A_q = 0.0
        B_q = 0.0
        for i in range(3):
            if pm[i] < b_lo[i]:
                A_q += d[i] * d[i]
                B_q += d[i] * (p0[i] - b_lo[i])
            elif pm[i] > b_hi[i]:
                A_q += d[i] * d[i]
                B_q += d[i] * (p0[i] - b_hi[i])
        t_star = min(max(-B_q / A_q, ta), tb) if A_q > 1e-18 else ta
        for t_ev in (ta, t_star, tb):
            pt = p0 + t_ev * d
            diff = np.maximum(0.0, np.maximum(b_lo - pt, pt - b_hi))
            sq = float(diff @ diff)
            if sq < best_sq:
                best_sq = sq
    return math.sqrt(best_sq) - radius


def _project_solid_cylinder(x: np.ndarray, p0: np.ndarray, u: np.ndarray, length: float, radius: float) -> np.ndarray:
    """Exact Euclidean projection of `x` onto the solid flat-ended circular cylinder [p0, p0 + length*u] of radius `radius`."""
    rel = x - p0
    z = float(rel @ u)
    z_cl = min(max(z, 0.0), length)
    w = rel - z * u
    nw = float(np.linalg.norm(w))
    if nw > radius and nw > 1e-18:
        w = w * (radius / nw)
    return p0 + z_cl * u + w


_FIB_S2_HEMI = tuple(
    np.array([
        math.sqrt(max(0.0, 1.0 - ((_i + 0.5) / 32.0) ** 2)) * math.cos(2.0 * math.pi * _i / ((1.0 + math.sqrt(5.0)) / 2.0)),
        math.sqrt(max(0.0, 1.0 - ((_i + 0.5) / 32.0) ** 2)) * math.sin(2.0 * math.pi * _i / ((1.0 + math.sqrt(5.0)) / 2.0)),
        (_i + 0.5) / 32.0,
    ])
    for _i in range(32)
)


def _cylinder_box_gap(p0: np.ndarray, p1: np.ndarray, radius: float, box_extents) -> float:
    """Exact signed clearance (mm; negative on penetration) between a SOLID flat-ended circular cylinder on [p0, p1]
    of radius `radius` (including both flat end-cap disks and interior) and an axis-aligned box
    (DEEP-G1-M06, OPUS-R8-4: certified primal-dual AP + res.success-checked L-BFGS-B + adaptive-restart FISTA + S^2 dual)."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    axis = p1 - p0
    length = float(np.linalg.norm(axis))
    if length <= 1e-12:
        u = np.array([0.0, 0.0, 1.0])
        length = 0.0
    else:
        u = axis / length
    b_lo = np.array([box_extents[0][0], box_extents[1][0], box_extents[2][0]], dtype=float)
    b_hi = np.array([box_extents[0][1], box_extents[1][1], box_extents[2][1]], dtype=float)
    b_mid = 0.5 * (b_lo + b_hi)
    b_half = 0.5 * (b_hi - b_lo)
    c_mid = 0.5 * (p0 + p1)

    def _axis_gap(n: np.ndarray) -> float:
        nn = float(np.linalg.norm(n))
        if nn <= 1e-12:
            return -math.inf
        nh = n / nn
        un = float(u @ nh)
        e_c = 0.5 * length * abs(un) + radius * math.sqrt(max(0.0, 1.0 - un * un))
        e_b = float(b_half @ np.abs(nh))
        return abs(float((c_mid - b_mid) @ nh)) - (e_c + e_b)

    # 1. Fast certified primal-dual alternating projections: returns ONLY when dual lb <= dist <= ub certifies gap <= 1e-9
    x = np.clip(c_mid, b_lo, b_hi)
    best_ub = math.inf
    best_lb = -math.inf
    best_x = x
    for _ in range(16):
        y = _project_solid_cylinder(x, p0, u, length, radius)
        diff = x - y
        ub = float(np.linalg.norm(diff))
        if ub < best_ub:
            best_ub, best_x = ub, x
        if ub <= 1e-9:
            break
        lb = _axis_gap(diff)
        if lb > best_lb:
            best_lb = lb
        if best_ub - best_lb <= 1e-9:
            return best_lb
        x = np.clip(y, b_lo, b_hi)

    # 2. Multi-start convex L-BFGS-B checking res.success AND primal-dual certificate (never trusts uncertified res.fun)
    def _obj_and_grad(xv: np.ndarray) -> tuple[float, np.ndarray]:
        diff = xv - _project_solid_cylinder(xv, p0, u, length, radius)
        return float(diff @ diff), 2.0 * diff

    if best_ub > 1e-9:
        bounds = [(float(b_lo[0]), float(b_hi[0])), (float(b_lo[1]), float(b_hi[1])), (float(b_lo[2]), float(b_hi[2]))]
        for seed in (best_x, np.clip(p0, b_lo, b_hi), np.clip(p1, b_lo, b_hi)):
            res = minimize(_obj_and_grad, seed, method="L-BFGS-B", jac=True, bounds=bounds,
                           options={"ftol": 1e-22, "gtol": 1e-14})
            xv = np.clip(np.asarray(res.x, dtype=float), b_lo, b_hi)
            yv = _project_solid_cylinder(xv, p0, u, length, radius)
            diff = xv - yv
            ub = float(np.linalg.norm(diff))
            if ub < best_ub:
                best_ub, best_x = ub, xv
            if ub <= 1e-9:
                break
            lb = _axis_gap(diff)
            if lb > best_lb:
                best_lb = lb
            if res.success and best_ub - best_lb <= 1e-9:
                return best_lb

    # 3. Adaptive-restart FISTA on 1-Lipschitz C^1 objective 0.5*||x - proj_C(x)||^2 over B (zero line-search stalls)
    if best_ub > 1e-9 and best_ub - best_lb > 1e-9:
        xk = best_x.copy()
        zk = xk.copy()
        tk = 1.0
        for _ in range(400):
            yk = _project_solid_cylinder(zk, p0, u, length, radius)
            x_next = np.clip(yk, b_lo, b_hi)
            yn = _project_solid_cylinder(x_next, p0, u, length, radius)
            diff = x_next - yn
            ub = float(np.linalg.norm(diff))
            if ub < best_ub:
                best_ub, best_x = ub, x_next
            if ub <= 1e-9:
                break
            lb = _axis_gap(diff)
            if lb > best_lb:
                best_lb = lb
            if best_ub - best_lb <= 1e-9:
                return best_lb
            if float((zk - x_next) @ (x_next - xk)) > 0.0:
                tk = 1.0
                zk = x_next
            else:
                t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * tk * tk))
                zk = x_next + ((tk - 1.0) / t_next) * (x_next - xk)
                tk = t_next
            xk = x_next

    if best_ub > 1e-9 and best_lb > 0.0 and best_ub - best_lb <= 1e-6:
        return best_lb

    # 4. Exact separating-axis / penetration-depth maximization on S^2 (never overestimates: every axis_gap(n) <= dist)
    axes = [
        np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), u,
        best_x - _project_solid_cylinder(best_x, p0, u, length, radius),
        *_FIB_S2_HEMI,
    ]
    for e in axes[:3]:
        axes.append(np.cross(u, e))
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                corner = b_mid + np.array([sx * b_half[0], sy * b_half[1], sz * b_half[2]])
                v = corner - p0
                axes.append(v - float(v @ u) * u)
    scored: list[tuple[float, np.ndarray]] = []
    for ax in axes:
        nn = float(np.linalg.norm(ax))
        if nn > 1e-12:
            nh = ax / nn
            scored.append((_axis_gap(nh), nh))
    scored.sort(key=lambda t: t[0], reverse=True)
    best_g = max(scored[0][0], best_lb)
    chosen: list[np.ndarray] = []
    for _, nh in scored:
        if all(abs(float(nh @ ch)) < 0.95 for ch in chosen):
            chosen.append(nh)
            if len(chosen) == 3:
                break
    for n0 in chosen:
        ref = np.array([1.0, 0.0, 0.0]) if abs(n0[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        t1 = np.cross(n0, ref)
        t1 /= float(np.linalg.norm(t1))
        t2 = np.cross(n0, t1)
        res_s = minimize(lambda uv: -_axis_gap(n0 + uv[0] * t1 + uv[1] * t2), np.zeros(2), method="Nelder-Mead",
                         options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 300})
        best_g = max(best_g, -float(res_s.fun))
    if best_ub <= 1e-9:
        return min(best_g, 0.0)
    return min(best_g, best_ub) if best_g > 0.0 else min(best_g, 0.0)


def _point_z_cyl_signed_dist(p: np.ndarray, z0: float, z1: float, radius: float) -> float:
    """Exact signed distance from point `p` to a solid Z-axis cylinder on [z0, z1] of radius `radius`."""
    dr = math.hypot(float(p[0]), float(p[1])) - radius
    dz = max(z0 - float(p[2]), 0.0, float(p[2]) - z1)
    if dr > 0.0 or dz > 0.0:
        return math.hypot(max(dr, 0.0), dz)
    return max(dr, z0 - float(p[2]), float(p[2]) - z1)


def _segment_z_cyl_gap(p0: np.ndarray, p1: np.ndarray, radius: float, z0: float, z1: float, cyl_r: float) -> float:
    """Exact signed clearance between a radius-`radius` capsule on [p0, p1] and a solid Z-cylinder [z0, z1], R=`cyl_r`."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    d = p1 - p0
    if float(d @ d) <= 1e-18:
        return _point_z_cyl_signed_dist(p0, z0, z1, cyl_r) - radius
    # Distance from segment to convex Z-cylinder is convex on each sub-interval split at z = z0 and z = z1
    breaks = [0.0, 1.0]
    if abs(d[2]) > 1e-15:
        for zb in (z0, z1):
            tb = (zb - p0[2]) / d[2]
            if 0.0 < tb < 1.0:
                breaks.append(float(tb))
    breaks.sort()
    dxy_sq = float(d[0] * d[0] + d[1] * d[1])
    px_dx = float(p0[0] * d[0] + p0[1] * d[1])
    pxy_sq = float(p0[0] * p0[0] + p0[1] * p0[1])
    best = math.inf
    for k in range(len(breaks) - 1):
        ta, tb = breaks[k], breaks[k + 1]
        if tb - ta <= 1e-15:
            continue
        z_mid = float(p0[2] + 0.5 * (ta + tb) * d[2])
        if z0 <= z_mid <= z1:
            # Inside Z-slab: f(t) = max(r_xy(t) - cyl_r, z0 - z(t), z(t) - z1) is convex (NEON-R8-2, CARBON-R8-2).
            # Its exact minimum lies among {ta, tb, argmin r_xy, z=(z0+z1)/2, and kink roots r_xy(t)-cyl_r == z0-z(t) or z(t)-z1}.
            cands = [ta, tb]
            if dxy_sq > 1e-18:
                cands.append(min(max(-px_dx / dxy_sq, ta), tb))
            if abs(d[2]) > 1e-15:
                tmz = (0.5 * (z0 + z1) - p0[2]) / d[2]
                if ta < tmz < tb:
                    cands.append(float(tmz))
            for a_l, b_l in ((cyl_r + z0 - p0[2], -d[2]), (cyl_r + p0[2] - z1, d[2])):
                A_q = dxy_sq - b_l * b_l
                B_q = 2.0 * (px_dx - a_l * b_l)
                C_q = pxy_sq - a_l * a_l
                if abs(A_q) > 1e-15:
                    disc = B_q * B_q - 4.0 * A_q * C_q
                    if disc >= 0.0:
                        sq = math.sqrt(max(0.0, disc))
                        for root in ((-B_q - sq) / (2.0 * A_q), (-B_q + sq) / (2.0 * A_q)):
                            if ta < root < tb:
                                cands.append(float(root))
                elif abs(B_q) > 1e-15:
                    root = -C_q / B_q
                    if ta < root < tb:
                        cands.append(float(root))
            for tc in cands:
                best = min(best, _point_z_cyl_signed_dist(p0 + tc * d, z0, z1, cyl_r))
            continue
        # Outside Z-slab: exact convex 1D golden-section minimization on [ta, tb]
        lo, hi = ta, tb
        invphi = 0.6180339887498949
        invphi2 = 0.3819660112501051
        h = hi - lo
        c = lo + invphi2 * h
        e = lo + invphi * h
        fc = _point_z_cyl_signed_dist(p0 + c * d, z0, z1, cyl_r)
        fe = _point_z_cyl_signed_dist(p0 + e * d, z0, z1, cyl_r)
        for _ in range(56):
            h *= invphi
            if fc < fe:
                hi, e, fe = e, c, fc
                c = lo + invphi2 * h
                fc = _point_z_cyl_signed_dist(p0 + c * d, z0, z1, cyl_r)
            else:
                lo, c, fc = c, e, fe
                e = lo + invphi * h
                fe = _point_z_cyl_signed_dist(p0 + e * d, z0, z1, cyl_r)
        best = min(best, fc, fe,
                   _point_z_cyl_signed_dist(p0 + ta * d, z0, z1, cyl_r),
                   _point_z_cyl_signed_dist(p0 + tb * d, z0, z1, cyl_r))
    return best - radius


def _cylinder_z_cyl_gap(p0: np.ndarray, p1: np.ndarray, radius: float, z0: float, z1: float, cyl_r: float) -> float:
    """Exact signed clearance between a solid flat-ended cylinder on [p0, p1] (R=`radius`) and a solid Z-cylinder
    [z0, z1], R=`cyl_r` (NEON-R8-2, CARBON-R8-2: certified primal-dual AP + multi-start convex L-BFGS-B + S^2 overlap)."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    axis = p1 - p0
    length = float(np.linalg.norm(axis))
    u = np.array([0.0, 0.0, 1.0]) if length <= 1e-12 else axis / length
    length = 0.0 if length <= 1e-12 else length
    ez = np.array([0.0, 0.0, 1.0])
    zc_mid = np.array([0.0, 0.0, 0.5 * (z0 + z1)])
    zc_half = 0.5 * (z1 - z0)
    c_mid = 0.5 * (p0 + p1)

    def _proj_z_cyl(x: np.ndarray) -> np.ndarray:
        zc = min(max(float(x[2]), z0), z1)
        rxy = math.hypot(float(x[0]), float(x[1]))
        if rxy > cyl_r and rxy > 1e-18:
            s = cyl_r / rxy
            return np.array([x[0] * s, x[1] * s, zc])
        return np.array([x[0], x[1], zc])

    def _axis_gap(n: np.ndarray) -> float:
        nn = float(np.linalg.norm(n))
        if nn <= 1e-12:
            return -math.inf
        nh = n / nn
        u1 = float(u @ nh)
        u2 = float(ez @ nh)
        e1 = 0.5 * length * abs(u1) + radius * math.sqrt(max(0.0, 1.0 - u1 * u1))
        e2 = zc_half * abs(u2) + cyl_r * math.sqrt(max(0.0, 1.0 - u2 * u2))
        return abs(float((c_mid - zc_mid) @ nh)) - (e1 + e2)

    # 1. Fast primal-dual alternating projections: returns ONLY when mathematically certified (ub - lb <= 1e-9)
    x = _proj_z_cyl(c_mid)
    y = _project_solid_cylinder(x, p0, u, length, radius)
    best_ub = math.inf
    best_lb = -math.inf
    best_p = x
    for _ in range(20):
        diff = x - y
        ub = float(np.linalg.norm(diff))
        if ub < best_ub:
            best_ub, best_p = ub, x
        if ub <= 1e-9:
            break
        lb = _axis_gap(diff)
        if lb > best_lb:
            best_lb = lb
        if best_ub - best_lb <= 1e-9:
            return best_lb
        x_new = _proj_z_cyl(y)
        y_new = _project_solid_cylinder(x_new, p0, u, length, radius)
        if float(np.linalg.norm(x_new - x)) + float(np.linalg.norm(y_new - y)) < 1e-12:
            x, y = x_new, y_new
            break
        x, y = x_new, y_new

    # 2. Exact multi-start convex L-BFGS-B checking res.success + dual certificate
    def _obj_and_grad(v: np.ndarray) -> tuple[float, np.ndarray]:
        rho, th, z = float(v[0]), float(v[1]), float(v[2])
        ct, st = math.cos(th), math.sin(th)
        p = np.array([rho * ct, rho * st, z])
        q = _project_solid_cylinder(p, p0, u, length, radius)
        diff = p - q
        f = float(diff @ diff)
        g_rho = 2.0 * (diff[0] * ct + diff[1] * st)
        g_th = 2.0 * (-diff[0] * rho * st + diff[1] * rho * ct)
        g_z = 2.0 * diff[2]
        return f, np.array([g_rho, g_th, g_z])

    def _to_cyl(pt: np.ndarray) -> np.ndarray:
        rho = min(math.hypot(float(pt[0]), float(pt[1])), cyl_r)
        z = min(max(float(pt[2]), z0), z1)
        if rho < 1e-6:
            q = _project_solid_cylinder(np.array([0.0, 0.0, z]), p0, u, length, radius)
            th = math.atan2(float(q[1]), float(q[0])) if math.hypot(float(q[0]), float(q[1])) > 1e-12 else 0.0
        else:
            th = math.atan2(float(pt[1]), float(pt[0]))
        return np.array([rho, th, z])

    if best_ub > 1e-9:
        bounds = [(0.0, float(cyl_r)), (None, None), (float(z0), float(z1))]
        for seed_pt in (best_p, _proj_z_cyl(p0), _proj_z_cyl(p1), _proj_z_cyl(c_mid)):
            res = minimize(_obj_and_grad, _to_cyl(seed_pt), method="L-BFGS-B", jac=True, bounds=bounds,
                           options={"ftol": 1e-24, "gtol": 1e-14, "maxiter": 200})
            rho = min(max(float(res.x[0]), 0.0), float(cyl_r))
            th = float(res.x[1])
            z = min(max(float(res.x[2]), float(z0)), float(z1))
            pv = np.array([rho * math.cos(th), rho * math.sin(th), z])
            qv = _project_solid_cylinder(pv, p0, u, length, radius)
            diff = pv - qv
            ub = float(np.linalg.norm(diff))
            if ub < best_ub:
                best_ub, best_p = ub, pv
            if ub <= 1e-9:
                break
            lb = _axis_gap(diff)
            if lb > best_lb:
                best_lb = lb
            if res.success and best_ub - best_lb <= 1e-9:
                return best_lb

    # 3. Adaptive-restart Cartesian FISTA fallback (zero polar singularity or line-search stalls)
    if best_ub > 1e-9 and best_ub - best_lb > 1e-9:
        xk = best_p.copy()
        zk = xk.copy()
        tk = 1.0
        for _ in range(400):
            yk = _project_solid_cylinder(zk, p0, u, length, radius)
            x_next = _proj_z_cyl(yk)
            yn = _project_solid_cylinder(x_next, p0, u, length, radius)
            diff = x_next - yn
            ub = float(np.linalg.norm(diff))
            if ub < best_ub:
                best_ub, best_p = ub, x_next
            if ub <= 1e-9:
                break
            lb = _axis_gap(diff)
            if lb > best_lb:
                best_lb = lb
            if best_ub - best_lb <= 1e-9:
                return best_lb
            if float((zk - x_next) @ (x_next - xk)) > 0.0:
                tk = 1.0
                zk = x_next
            else:
                t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * tk * tk))
                zk = x_next + ((tk - 1.0) / t_next) * (x_next - xk)
                tk = t_next
            xk = x_next

    if best_ub > 1e-9 and best_lb > 0.0 and best_ub - best_lb <= 1e-6:
        return best_lb

    # 4. Overlapping (or uncertified grazing): exact dual maximization on S^2 via analytical + Fibonacci + Nelder-Mead
    axes = [
        ez, u, np.cross(u, ez),
        best_p - _project_solid_cylinder(best_p, p0, u, length, radius),
        np.array([c_mid[0], c_mid[1], 0.0]), c_mid - zc_mid,
        np.array([p0[0], p0[1], 0.0]), np.array([p1[0], p1[1], 0.0]),
        p0 - np.array([0.0, 0.0, z0]), p0 - np.array([0.0, 0.0, z1]),
        p1 - np.array([0.0, 0.0, z0]), p1 - np.array([0.0, 0.0, z1]),
        *_FIB_S2_HEMI,
    ]
    scored: list[tuple[float, np.ndarray]] = []
    for ax in axes:
        nn = float(np.linalg.norm(ax))
        if nn > 1e-12:
            nh = ax / nn
            scored.append((_axis_gap(nh), nh))
    scored.sort(key=lambda t: t[0], reverse=True)
    best_g = max(scored[0][0], best_lb)
    chosen: list[np.ndarray] = []
    for _, nh in scored:
        if all(abs(float(nh @ ch)) < 0.95 for ch in chosen):
            chosen.append(nh)
            if len(chosen) == 3:
                break
    for n0 in chosen:
        ref = np.array([1.0, 0.0, 0.0]) if abs(n0[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        t1 = np.cross(n0, ref)
        t1 /= float(np.linalg.norm(t1))
        t2 = np.cross(n0, t1)
        res_s = minimize(lambda uv: -_axis_gap(n0 + uv[0] * t1 + uv[1] * t2), np.zeros(2), method="Nelder-Mead",
                         options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 300})
        best_g = max(best_g, -float(res_s.fun))
    if best_ub <= 1e-9:
        return min(best_g, 0.0)
    return min(best_g, best_ub) if best_g > 0.0 else min(best_g, 0.0)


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


def in_hand_range(q: Mapping[str, float] | None = None, *, include_thumb_ip_fw: bool = False) -> bool:
    """True if every joint lies within the hand model's anatomical HAND_RANGE and finger abd_range taper.
    When include_thumb_ip_fw is True, the uncoupled 1:1 G13 thumb_ip joint is allowed across its full firmware
    limit box [-3.0, +83.0] deg while the other 12 joints remain strictly inside HAND_RANGE and abd_range."""
    qf = K.full(q)
    tol = 1e-9
    j_ip = next(j for j in P.JOINTS if j.name == "thumb_ip")
    ip_fw_lo = K.HAND_HOME["thumb_ip"] + j_ip.lo
    ip_fw_hi = K.HAND_HOME["thumb_ip"] + j_ip.hi
    for name, (lo, hi) in K.HAND_RANGE.items():
        if include_thumb_ip_fw and name == "thumb_ip":
            lo, hi = ip_fw_lo, ip_fw_hi
        if not (lo - tol <= float(qf[name]) <= hi + tol):
            return False
    for f in P.FINGERS:
        lo, hi = K.abd_range(f, float(qf[f"{f}_mcp"]))
        if not (lo - tol <= float(qf[f"{f}_abd"]) <= hi + tol):
            return False
    return True


def in_firmware_limits(size: str, q: Mapping[str, float] | None = None) -> bool:
    """True if every servo angle of the pose lies inside the independent per-servo box (parameters.JOINTS).
    Checks ONLY P.JOINTS (NOT HAND_RANGE or abd_range); use Scene.admissible(q) for the complete domain."""
    try:
        s = K.servo_angles(P.HANDS[size], q)
    except K.Unreachable:
        return False
    return all(j.lo <= s[j.name] <= j.hi for j in P.JOINTS)


def _box(extents) -> trimesh.Trimesh:
    (x0, x1), (y0, y1), (z0, z1) = extents
    m = trimesh.creation.box((x1 - x0, y1 - y0, z1 - z0))
    m.apply_translation(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
    return m


def _servo_case(
    servo_box: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None,
) -> trimesh.Trimesh:
    """XL330 plastic case body alone (horn excluded), in the servo frame (OPUS-R14-2)."""
    return _box(A.SERVO_BOX if servo_box is None else servo_box)


def _servo_horn() -> trimesh.Trimesh:
    """XL330 circular horn alone (Øhorn_d x horn_t on z in [-horn_t, 0]), in the servo frame."""
    horn = _circumscribed_cylinder(P.XL330.horn_d / 2, P.XL330.horn_t)
    horn.apply_translation((0, 0, -P.XL330.horn_t / 2))
    return horn


def _servo() -> trimesh.Trimesh:
    return trimesh.util.concatenate([_servo_case(), _servo_horn()])


def _horn_screws_x(
    plate_face: float,
    n_washers: int = 1,
    sign: int = 1,
    phase_deg: float = 45.0,
    head_h: float = P.HORN_HEAD_H,
    head_d: float = P.HORN_HEAD_D,
    washer_d: float = P.HORN_WASHER_OD,
    washer_t: float = P.HORN_WASHER_T,
) -> trimesh.Trimesh:
    """Four ISO 7045 M2x6 pan-head horn screws + DIN 125 M2 washers on an X-normal horn plate (NEON-R6-1, NEON-R6-2)."""
    wt = n_washers * washer_t
    ms: list[trimesh.Trimesh] = []
    for k in range(4):
        sy, sz = K.polar(P.XL330.horn_pcd / 2.0, phase_deg + 90.0 * k)
        if wt > 0.0:
            w = _circumscribed_cylinder(washer_d / 2.0, wt)
            w.apply_transform(K.rot("y", 90.0))
            w.apply_translation((plate_face + sign * wt / 2.0, sy, sz))
            ms.append(w)
        h = _circumscribed_cylinder(head_d / 2.0, head_h)
        h.apply_transform(K.rot("y", 90.0))
        h.apply_translation((plate_face + sign * (wt + head_h / 2.0), sy, sz))
        ms.append(h)
    return trimesh.util.concatenate(ms)


def _horn_screws_y(
    plate_face: float,
    n_washers: int = 1,
    sign: int = 1,
    phase_deg: float = 45.0,
    skip_rib: bool = False,
    head_h: float = P.HORN_HEAD_H,
    head_d: float = P.HORN_HEAD_D,
    washer_d: float = P.HORN_WASHER_OD,
    washer_t: float = P.HORN_WASHER_T,
) -> trimesh.Trimesh:
    """M2 pan-head horn screws + flat washers on a Y-normal horn plate (carriage: M2x4 self-tapping + ISO 7092 Ø4.5 mm; thumb_carriage: M2x6 + DIN 125 Ø5.0 mm)."""
    wt = n_washers * washer_t
    ms: list[trimesh.Trimesh] = []
    for k in range(4):
        sz, sx = K.polar(P.XL330.horn_pcd / 2.0, phase_deg + 90.0 * k)
        if skip_rib and abs(sx) <= P.PLATE_LINK_T / 2.0 + 1.5:
            continue
        if wt > 0.0:
            w = _circumscribed_cylinder(washer_d / 2.0, wt)
            w.apply_transform(K.rot("x", 90.0))
            w.apply_translation((sx, plate_face + sign * wt / 2.0, sz))
            ms.append(w)
        h = _circumscribed_cylinder(head_d / 2.0, head_h)
        h.apply_transform(K.rot("x", 90.0))
        h.apply_translation((sx, plate_face + sign * (wt + head_h / 2.0), sz))
        ms.append(h)
    return trimesh.util.concatenate(ms)


def _circumscribed_ball(radius: float, subdivisions: int = 2) -> trimesh.Trimesh:
    """Icosphere scaled so its inscribed sphere has `radius` (faces never under-report a sphere collision)."""
    ball = trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.0)
    inradius = float(np.min(np.abs(np.einsum("ij,ij->i", ball.triangles_center, ball.face_normals))))
    ball.apply_scale(radius / inradius)
    return ball


def _min_xy_distance_to_origin(mesh: trimesh.Trimesh) -> float:
    """Exact minimum 2D distance from any triangle of `mesh` (projected onto XY) to the Z axis (0, 0)."""
    tris = mesh.triangles[:, :, :2]  # (N, 3, 2)
    a, b, c = tris[:, 0, :], tris[:, 1, :], tris[:, 2, :]
    # 1. Check if (0, 0) lies inside any projected triangle via 2D signed cross products
    c0 = (b[:, 0] - a[:, 0]) * (-a[:, 1]) - (b[:, 1] - a[:, 1]) * (-a[:, 0])
    c1 = (c[:, 0] - b[:, 0]) * (-b[:, 1]) - (c[:, 1] - b[:, 1]) * (-b[:, 0])
    c2 = (a[:, 0] - c[:, 0]) * (-c[:, 1]) - (a[:, 1] - c[:, 1]) * (-c[:, 0])
    area = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    inside = (area > 1e-12) & (((c0 >= 0.0) & (c1 >= 0.0) & (c2 >= 0.0)) | ((c0 <= 0.0) & (c1 <= 0.0) & (c2 <= 0.0)))
    if np.any(inside):
        return 0.0
    # 2. Otherwise closest point lies on one of the three edges
    best_sq = math.inf
    for p, q in ((a, b), (b, c), (c, a)):
        d = q - p
        dd = np.einsum("ij,ij->i", d, d)
        t = np.where(dd > 1e-12, np.clip(-np.einsum("ij,ij->i", p, d) / np.where(dd > 1e-12, dd, 1.0), 0.0, 1.0), 0.0)
        closest = p + t[:, None] * d
        best_sq = min(best_sq, float(np.min(np.einsum("ij,ij->i", closest, closest))))
    return math.sqrt(best_sq)


def _capsule(p0: np.ndarray, p1: np.ndarray, r: float) -> trimesh.Trimesh:
    length = float(np.linalg.norm(p1 - p0))
    m = _circumscribed_capsule_local(length, r)
    m.apply_transform(_capsule_xform(p0, p1))
    return m


def _rod_base(body: str) -> str:
    """Base pushrod name `<finger>_rod_<row>` for any pushrod shaft, ball eye, or stem barrel."""
    f, _, rest = body.partition("_rod_")
    row, _, _ = rest.partition("_")
    return f"{f}_rod_{row}"


def rod_joined(part: str, body: str) -> bool:
    """True only if a pushrod's Ø7 mm ball eye sits on its parent crank or arm stud (NEVER exempts Ø5 mm stem barrels; DEEP-G1-C01)."""
    f, _, rest = body.partition("_rod_")
    row, _, end = rest.partition("_")
    return (
        (end == "crank" and part == f"{f}_crank_{row.lower()}")
        or (end == "arm" and part == f"{f}_{'link1' if row == 'B' else 'idler'}")
    )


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
        # All 13 horn-bolted (part, own_servo) pairs: exempt horn contact only, NEVER the XL330 case body (OPUS-R14-2)
        self._horn_bolted_pairs: tuple[tuple[str, str], ...] = tuple(
            (p.name, s.name)
            for s in self.instances if s.shape == "servo"
            for p in self.instances if p.shape != "servo" and joined(p.name, s.name)
        )
        self._horn_bolted_set: set[tuple[str, str]] = set(self._horn_bolted_pairs)
        self._own_case_mesh = _servo_case()
        self._own_case_mgr = trimesh.collision.CollisionManager()
        self._horn_part_mgr = trimesh.collision.CollisionManager()
        self._horn_part_single_mgrs: dict[str, trimesh.collision.CollisionManager] = {}
        for part_name, servo_name in self._horn_bolted_pairs:
            self._own_case_mgr.add_object(servo_name, self._own_case_mesh)
            self._horn_part_mgr.add_object(part_name, self.meshes[part_name])
            pmgr = trimesh.collision.CollisionManager()
            pmgr.add_object(part_name, self.meshes[part_name])
            self._horn_part_single_mgrs[part_name] = pmgr
        self.palm = _box(A.palm_box(size))
        self.ball = _circumscribed_ball(P.BALL_LINK_D / 2)
        self._ball_mgr = trimesh.collision.CollisionManager()
        self._ball_mgr.add_object("ball", self.ball)
        self._rod_barrel_unit = _rod_barrel_mesh(P.BALL_LINK_BARREL_D)
        self._rod_barrel_mgr = trimesh.collision.CollisionManager()
        self._rod_barrel_mgr.add_object("barrel", self._rod_barrel_unit)
        self._rod_cap_meshes: dict[str, trimesh.Trimesh] = {}
        self._rod_cap_mgrs: dict[str, trimesh.collision.CollisionManager] = {}
        for f in P.FINGERS:
            for row in "BC":
                rname = f"{f}_rod_{row}"
                rm = _circumscribed_capsule_local(K.RODS[f, row].length - P.BALL_LINK_D, P.ROD_D / 2)
                self._rod_cap_meshes[rname] = rm
                rmgr = trimesh.collision.CollisionManager()
                rmgr.add_object(rname, rm)
                self._rod_cap_mgrs[rname] = rmgr
        self.rider_of = {}  # glove part -> the digit it rides on
        for i in self.instances:
            if i.name in THUMB_RIDERS and strapped(i.name):
                # only what is strapped to the thumb counts as the thumb; the IP servo, crank and coupler are held
                # off the hand by pinch(), so a pose where one meets a digit fails there instead of being skipped
                # (Neon re-check 2026-12-02, glove1-hardware-3 F2)
                self.rider_of[i.name] = "thumb"
            elif i.name.split("_", 1)[-1] in FINGER_RIDERS:
                self.rider_of[i.name] = digit(i.name)
        self.fixed = trimesh.collision.CollisionManager()  # everything that is not strapped to a digit
        for i in self.instances:
            if not strapped(i.name):
                self.fixed.add_object(i.name, self.meshes[i.name])
        self.fixed_no_deck = trimesh.collision.CollisionManager()  # the deck rests on the back of the hand
        for i in self.instances:
            if not strapped(i.name) and i.name != "deck":
                self.fixed_no_deck.add_object(i.name, self.meshes[i.name])
        self.riders = {}
        for name in self.rider_of:
            self.riders[name] = trimesh.collision.CollisionManager()
            self.riders[name].add_object(name, self.meshes[name])
        self.crank_mgrs: dict[tuple[str, str], trimesh.collision.CollisionManager] = {}
        self.crank_screw_mgrs: dict[tuple[str, str], trimesh.collision.CollisionManager] = {}
        self.carriage_screw_mgrs: dict[str, trimesh.collision.CollisionManager] = {}
        # Physical horn screws + flat 0.3 mm washers on all 13 servos (ISO 7092 Ø4.5 mm on finger carriages, DIN 125 Ø5.0 mm elsewhere; NEON-R6-1, NEON-R6-2, OPUS-R12-5, OPUS-R13-1)
        eye = np.eye(4)
        cr_b_scr = _horn_screws_x(P.CRANK_T, n_washers=1, sign=1, phase_deg=P.CRANK_B_HORN_PHASE_DEG)
        cr_c_scr = _horn_screws_x(P.CRANK_T, n_washers=1, sign=1, phase_deg=45.0)
        cr_ip_scr = _horn_screws_x(P.CRANK_T, n_washers=1, sign=1, phase_deg=45.0)
        car_scr = _horn_screws_y(
            P.HORN_TOP_Y + P.CARRIAGE_SCREW_SEAT_T,
            n_washers=1,
            sign=1,
            skip_rib=True,
            head_h=P.CARRIAGE_HORN_HEAD_H,
            head_d=P.HORN_HEAD_D,
            washer_d=P.CARRIAGE_WASHER_OD,
        )
        tc_scr = _horn_screws_y(P.THUMB_BED_T, n_washers=1, sign=1)
        tl1_scr = _horn_screws_x(P.THUMB_LINK1_X - P.PLATE_LINK_T / 2.0, n_washers=2, sign=-1, phase_deg=45.0)
        tl2_scr = _horn_screws_x(-P.PLATE_LINK_T / 2.0, n_washers=2, sign=-1, phase_deg=45.0)
        self.horn_screws: dict[str, tuple[trimesh.Trimesh, str, np.ndarray, str]] = {}
        for f in P.FINGERS:
            car_sname = f"{f}_carriage_screws"
            self.horn_screws[car_sname] = (car_scr, f"{f}_carriage", eye, f"{f}_carriage")
            cmgr = trimesh.collision.CollisionManager()
            cmgr.add_object(car_sname, car_scr)
            self.carriage_screw_mgrs[f] = cmgr
            for row, scr_mesh in (("B", cr_b_scr), ("C", cr_c_scr)):
                cname = f"{f}_crank_{row.lower()}"
                _, s = K.rack_slot(f, row)
                loc = A._crank_local(s)
                mgr = trimesh.collision.CollisionManager()
                mgr.add_object(cname, self.meshes[cname])
                self.crank_mgrs[f, row] = mgr
                sname = f"{cname}_screws"
                self.horn_screws[sname] = (scr_mesh, f"{f}_crank_{row}", loc, cname)
                smgr = trimesh.collision.CollisionManager()
                smgr.add_object(sname, scr_mesh)
                self.crank_screw_mgrs[f, row] = smgr
        self.horn_screws["thumb_carriage_screws"] = (tc_scr, "thumb_carriage", eye, "thumb_carriage")
        self.horn_screws["thumb_link1_screws"] = (tl1_scr, "thumb_link1", eye, "thumb_link1")
        self.horn_screws["thumb_link2_screws"] = (tl2_scr, "thumb_link2", eye, "thumb_link2")
        self.horn_screws["thumb_ip_crank_screws"] = (cr_ip_scr, "thumb_ip_crank", A._crank_local(-1), "thumb_ip_crank")
        self._screw_mgr = trimesh.collision.CollisionManager()
        for sname, (smesh, _, _, _) in self.horn_screws.items():
            self._screw_mgr.add_object(sname, smesh)
        # Pre-built collision managers for thumb_swivel free-DoF φ-band sweep (OPUS-R5-3) and all 4 saddle-end Ø5.0 mm barrels (OPUS-R7-2, CARBON-R7-2)
        self._finger_barrel_z = (P.LINK2 - P.BALL_LINK_STEM_LEN, P.LINK2 - P.BALL_LINK_D / 2.0)
        self._finger_link2_barrel = _circumscribed_cylinder(
            radius=P.BALL_LINK_BARREL_D / 2.0,
            height=self._finger_barrel_z[1] - self._finger_barrel_z[0],
        )
        self._finger_link2_barrel.apply_translation((0.0, 0.0, sum(self._finger_barrel_z) / 2.0))
        self._thumb_barrel_z = (P.THUMB_LINK2 - P.BALL_LINK_STEM_LEN - 0.3, P.THUMB_LINK2 - P.BALL_LINK_D / 2)
        self._thumb_barrel = self._make_thumb_barrel(P.BALL_LINK_BARREL_D)
        self._thumb_bar_mgr = trimesh.collision.CollisionManager()
        self._thumb_bar_mgr.add_object("thumb_ball_barrel", self._thumb_barrel)
        self._thumb_sw_mgr = trimesh.collision.CollisionManager()
        self._thumb_sw_mgr.add_object("thumb_swivel", self.meshes["thumb_swivel"])
        self._thumb_tl2_mgr = trimesh.collision.CollisionManager()
        self._thumb_tl2_mgr.add_object("thumb_link2", self.meshes["thumb_link2"])
        self._thumb_saddle_mgr = trimesh.collision.CollisionManager()
        self._thumb_saddle_mgr.add_object("thumb_saddle", self.meshes["thumb_saddle"])
        self._thumb_other_mgr = trimesh.collision.CollisionManager()
        for i in self.instances:
            if i.name not in ("thumb_swivel", "thumb_link2", "thumb_saddle"):
                self._thumb_other_mgr.add_object(i.name, self.meshes[i.name])
        self._last_frames: dict[str, np.ndarray] = {}
        # Cached circumscribed hand-segment capsules (fixed per hand size) shared across pinch(), feasible(),
        # self_digit_clashes(), stud_shank_clashes(), and thumb_swivel_band() so BVHs are built once (OPUS-R6-1).
        self._hand_caps: dict[str, trimesh.Trimesh] = {}
        self._hand_part_mgrs: dict[str, trimesh.collision.CollisionManager] = {}
        palm_mgr = trimesh.collision.CollisionManager()
        palm_mgr.add_object("palm", self.palm)
        self._hand_part_mgrs["palm"] = palm_mgr
        self._hand_mgr = trimesh.collision.CollisionManager()
        self._hand_mgr.add_object("palm", self.palm)
        for hname, (p0, p1, r) in A.hand_capsules(size).items():
            length = float(np.linalg.norm(p1 - p0))
            cm = _circumscribed_capsule_local(length, r)
            self._hand_caps[hname] = cm
            self._hand_mgr.add_object(hname, cm)
            pmgr = trimesh.collision.CollisionManager()
            pmgr.add_object(hname, cm)
            self._hand_part_mgrs[hname] = pmgr

    def _make_thumb_barrel(self, diameter: float) -> trimesh.Trimesh:
        """Modeled circumscribed cylindrical ball-link stem barrel along thumb_link2 +Z from front washer to ØBALL_LINK_D eye."""
        z0, z1 = self._thumb_barrel_z
        cyl = _circumscribed_cylinder(radius=diameter / 2.0, height=z1 - z0)
        cyl.apply_translation((0.0, 0.0, (z0 + z1) / 2.0))
        return cyl

    def saddle_balls(self, q: Mapping[str, float] | None = None) -> dict[str, np.ndarray]:
        """Centres of the four ØBALL_LINK_D saddle ball links (link2 / thumb_link2 tips)."""
        return K.hand_balls(P.HANDS[self.size], K.full(q))

    def pose(self, q: Mapping[str, float] | None) -> dict[str, np.ndarray]:
        frames = A.link_frames(self.size, q)
        self._last_frames = frames
        out = {i.name: frames[i.link] @ i.local for i in self.instances}
        for name, m in out.items():
            self.manager.set_transform(name, m)
        for sname, (_, lnk, loc, _) in self.horn_screws.items():
            self._screw_mgr.set_transform(sname, frames[lnk] @ loc)
        return out

    def clashes(self, q: Mapping[str, float] | None = None) -> list[tuple[str, str]]:
        poses = self.pose(q)
        _, names = self.manager.in_collision_internal(return_names=True)
        hits = {tuple(sorted(p)) for p in names if self.link[p[0]] != self.link[p[1]] and not joined(*p)}
        # Narrow JOINED/THUMB_JOINED exemption to horn contact only: check every horn-bolted part against
        # its own XL330 plastic case body (horn excluded; OPUS-R14-2).
        for part_name, servo_name in self._horn_bolted_pairs:
            self._horn_part_mgr.set_transform(part_name, poses[part_name])
            self._own_case_mgr.set_transform(servo_name, poses[servo_name])
        _, own_case_hits = self._horn_part_mgr.in_collision_other(self._own_case_mgr, return_names=True)
        for part_name, servo_name in own_case_hits:
            if (part_name, servo_name) in self._horn_bolted_set:
                hits.add(tuple(sorted((part_name, f"{servo_name}_case"))))
        # Horn screw heads + washers on all 13 servos vs all non-parent glove parts & vs each other (NEON-R6-1)
        _, sc_parts = self.manager.in_collision_other(self._screw_mgr, return_names=True)
        for part, sname in sc_parts:
            if part != self.horn_screws[sname][3]:
                hits.add(tuple(sorted((part, sname))))
        _, sc_self = self._screw_mgr.in_collision_internal(return_names=True)
        hits |= {tuple(sorted(p)) for p in sc_self}
        rods = trimesh.collision.CollisionManager()
        barrels = trimesh.collision.CollisionManager()
        shafts_and_balls = trimesh.collision.CollisionManager()
        rod_ends = A.rods(self.size, q)
        rod_caps = {}
        for name, (p0, p1) in rod_ends.items():
            # the rod between its two ball links, each ball link's ØBALL_LINK_D eye sphere, and each end's
            # nominal ØBALL_LINK_BARREL_D stem barrel along [BALL_LINK_D/2, BALL_LINK_STEM_LEN] (NEON-R6-2)
            rod_caps[name] = rod_capsule(p0, p1)
            ra, rb, _ = rod_caps[name]
            xf_cap = _capsule_xform(ra, rb)
            rods.add_object(name, self._rod_cap_meshes[name], xf_cap)
            shafts_and_balls.add_object(name, self._rod_cap_meshes[name], xf_cap)
            xf_cr = _rod_barrel_xform(p0, p1)
            xf_ar = _rod_barrel_xform(p1, p0)
            rods.add_object(f"{name}_crank_barrel", self._rod_barrel_unit, xf_cr)
            rods.add_object(f"{name}_arm_barrel", self._rod_barrel_unit, xf_ar)
            barrels.add_object(f"{name}_crank_barrel", self._rod_barrel_unit, xf_cr)
            barrels.add_object(f"{name}_arm_barrel", self._rod_barrel_unit, xf_ar)
            for end, p in (("crank", p0), ("arm", p1)):
                xf_b = K.trans(*p)
                rods.add_object(f"{name}_{end}", self.ball, xf_b)
                shafts_and_balls.add_object(f"{name}_{end}", self.ball, xf_b)
        _, names = self.manager.in_collision_other(rods, return_names=True)
        hits |= {tuple(sorted(p)) for p in names if not rod_joined(*p)}
        # Every horn screw set vs every pushrod, Ø5.0 mm stem barrel, and ball link (zero exemptions, NEON-R6-2)
        _, sc_rods = self._screw_mgr.in_collision_other(rods, return_names=True)
        hits |= {tuple(sorted(p)) for p in sc_rods}
        # Distinct-pushrod barrel-to-barrel, barrel-to-shaft, and barrel-to-ball collisions (NEON-R7-3, DEEP-G1-C02)
        _, bar_self = barrels.in_collision_internal(return_names=True)
        for a, b in bar_self:
            if _rod_base(a) != _rod_base(b):
                hits.add(tuple(sorted((a, b))))
        _, bar_other = barrels.in_collision_other(shafts_and_balls, return_names=True)
        for a, b in bar_other:
            if _rod_base(a) != _rod_base(b):
                hits.add(tuple(sorted((a, b))))
        # Exact analytical rod-rod, rod-ball, and ball-ball checks between distinct pushrods (zero polygon error:
        # catches any true < 0 penetration without inscribed blind spots or circumscribed vertex overshoot on tangent balls).
        r_ball = P.BALL_LINK_D / 2
        rnames = sorted(rod_ends)
        for i, a in enumerate(rnames):
            pa0, pa1 = rod_ends[a]
            for b in rnames[i + 1:]:
                pb0, pb1 = rod_ends[b]
                if segment_gap(rod_caps[a], rod_caps[b]) < -1e-9:
                    hits.add(tuple(sorted((a, b))))
                for ea, pa in (("crank", pa0), ("arm", pa1)):
                    if point_gap(pa, rod_caps[b]) - r_ball < -1e-9:
                        hits.add(tuple(sorted((f"{a}_{ea}", b))))
                for eb, pb in (("crank", pb0), ("arm", pb1)):
                    if point_gap(pb, rod_caps[a]) - r_ball < -1e-9:
                        hits.add(tuple(sorted((a, f"{b}_{eb}"))))
                for ea, pa in (("crank", pa0), ("arm", pa1)):
                    for eb, pb in (("crank", pb0), ("arm", pb1)):
                        if float(np.linalg.norm(pa - pb)) - 2 * r_ball < -1e-9:
                            hits.add(tuple(sorted((f"{a}_{ea}", f"{b}_{eb}"))))
        sballs = trimesh.collision.CollisionManager()
        for arm, pos in self.saddle_balls(q).items():
            sballs.add_object(f"{arm}_saddle_ball", self.ball, K.trans(*pos))
        _, names = self.manager.in_collision_other(sballs, return_names=True)
        for part, ball_name in names:
            arm = ball_name.removesuffix("_saddle_ball")
            allowed = ("thumb_link2", "thumb_swivel") if arm == "thumb" else (f"{arm}_link2", f"{arm}_saddle")
            if part not in allowed:
                hits.add(tuple(sorted((part, ball_name))))
        _, names = rods.in_collision_other(sballs, return_names=True)
        hits |= {tuple(sorted(p)) for p in names}
        _, names = self._screw_mgr.in_collision_other(sballs, return_names=True)
        hits |= {tuple(sorted(p)) for p in names}
        _, names = sballs.in_collision_internal(return_names=True)
        hits |= {tuple(sorted(p)) for p in names}
        # All 4 saddle-end Ø5.0 mm ball-link stem barrels (3 finger link2 tips + thumb_link2 tip; OPUS-R7-2, CARBON-R7-2).
        # Exempt ONLY each barrel's own link2 (and its own tangent saddle ball) — NEVER its own saddle or thumb_swivel!
        frames = self._last_frames
        sbarrels = trimesh.collision.CollisionManager()
        for f in P.FINGERS:
            sbarrels.add_object(f"{f}_link2_barrel", self._finger_link2_barrel, frames[f"{f}_link2"] @ finger_link2_barrel_local(f))
        sbarrels.add_object("thumb_link2_barrel", self._thumb_barrel, frames["thumb_link2"])
        _, names = self.manager.in_collision_other(sbarrels, return_names=True)
        for part, bar_name in names:
            if part != bar_name.removesuffix("_barrel"):
                hits.add(tuple(sorted((part, bar_name))))
        _, names = rods.in_collision_other(sbarrels, return_names=True)
        hits |= {tuple(sorted(p)) for p in names}
        _, names = self._screw_mgr.in_collision_other(sbarrels, return_names=True)
        hits |= {tuple(sorted(p)) for p in names}
        _, names = sballs.in_collision_other(sbarrels, return_names=True)
        for ball_name, bar_name in names:
            if ball_name.removesuffix("_saddle_ball") != bar_name.removesuffix("_link2_barrel"):
                hits.add(tuple(sorted((ball_name, bar_name))))
        _, names = sbarrels.in_collision_internal(return_names=True)
        hits |= {tuple(sorted(p)) for p in names}
        return sorted(hits)

    def rod_gaps(self, finger: str, q: Mapping[str, float] | None = None) -> dict[str, float]:
        """Clearances (mm) between one finger's two pushrods, their four ball links/stem barrels and the crank
        (mesh + M2x6 horn screws) of the other row. Always queries real meshes so the reported gap matches FCL."""
        q = K.full(q)
        angles = K.arm_angles(P.HANDS[self.size], q)
        cranks = K.crank_angles(angles)
        yaw, alpha, beta = angles[finger]
        ends, caps, bar_xfs = {}, {}, {}
        for row in "BC":
            rod = K.RODS[finger, row]
            ends[row] = (K.crank_ball(rod, cranks[finger, row]), K.driven_ball(K.ARMS[finger], rod, yaw, alpha, beta))
            caps[row] = rod_capsule(*ends[row])
            bar_xfs[row] = (_rod_barrel_xform(*ends[row]), _rod_barrel_xform(ends[row][1], ends[row][0]))
        r = P.BALL_LINK_D / 2
        rod_rod_gap = segment_gap(caps["B"], caps["C"])
        rod_link_gap = min(point_gap(p, caps[a]) - r for a, b in (("B", "C"), ("C", "B")) for p in ends[b])
        # Include all intra-finger Ø5.0 mm stem barrel pairs: barrel-barrel, barrel-shaft, and barrel-ball (NEON-R7-3, DEEP-G1-C02)
        bar_b_mgr = trimesh.collision.CollisionManager()
        for k, xf in enumerate(bar_xfs["B"]):
            bar_b_mgr.add_object(f"b{k}", self._rod_barrel_unit, xf)
        bar_c_mgr = trimesh.collision.CollisionManager()
        for k, xf in enumerate(bar_xfs["C"]):
            bar_c_mgr.add_object(f"c{k}", self._rod_barrel_unit, xf)
        rod_rod_gap = min(rod_rod_gap, float(bar_b_mgr.min_distance_other(bar_c_mgr)))
        for row, other, bmgr in (("B", "C", bar_b_mgr), ("C", "B", bar_c_mgr)):
            other_rname = f"{finger}_rod_{other}"
            other_rod_mgr = self._rod_cap_mgrs[other_rname]
            other_rod_mgr.set_transform(other_rname, _capsule_xform(caps[other][0], caps[other][1]))
            rod_rod_gap = min(rod_rod_gap, float(bmgr.min_distance_other(other_rod_mgr)))
            for p in ends[other]:
                self._ball_mgr.set_transform("ball", K.trans(*p))
                rod_link_gap = min(rod_link_gap, float(bmgr.min_distance_other(self._ball_mgr)))
        out = {"rod-rod": rod_rod_gap,
               "rod-link": rod_link_gap,
               "link-link": min(float(np.linalg.norm(p - s)) for p in ends["B"] for s in ends["C"]) - 2 * r}
        crank_gap = math.inf
        for row, other in (("B", "C"), ("C", "B")):
            x_h, s = K.rack_slot(finger, row)
            m = K.trans(x_h, P.RACK_SHAFT_Y, P.ROW_Z[row]) @ K.plane(cranks[finger, row]) @ A._crank_local(s)
            cname = f"{finger}_crank_{row.lower()}"
            crank = self.crank_mgrs[finger, row]
            crank.set_transform(cname, m)
            scr = self.crank_screw_mgrs[finger, row]
            scr.set_transform(f"{cname}_screws", m)
            other_rname = f"{finger}_rod_{other}"
            other_rod_mgr = self._rod_cap_mgrs[other_rname]
            other_rod_mgr.set_transform(other_rname, _capsule_xform(caps[other][0], caps[other][1]))
            for mgr in (crank, scr):
                near = [float(mgr.min_distance_other(other_rod_mgr))]
                for xf in bar_xfs[other]:
                    self._rod_barrel_mgr.set_transform("barrel", xf)
                    near.append(float(mgr.min_distance_other(self._rod_barrel_mgr)))
                for p in ends[other]:
                    self._ball_mgr.set_transform("ball", K.trans(*p))
                    near.append(float(mgr.min_distance_other(self._ball_mgr)))
                crank_gap = min(crank_gap, *near)
        out["crank-rod or link"] = crank_gap
        return out

    def own_servo_case_gaps(
        self,
        *,
        n_steps: int = 71,
        servo_box: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None,
        shaft_from_end: float | None = None,
        part_meshes: Mapping[str, trimesh.Trimesh] | None = None,
    ) -> dict[tuple[str, str], tuple[float, float]]:
        """Minimum 3D clearance (mm) and worst firmware servo angle (deg) between each of the 13 horn-bolted
        parts and its own XL330 plastic case body (horn excluded) across each servo's full P.JOINTS firmware
        range [j.lo, j.hi] (OPUS-R14-2).

        Uses exact servo-frame kinematics derived from A.link_frames(self.size, None) and K.servo_angles().
        Optional `shaft_from_end` (mm) or `servo_box` overrides the nominal XL330 case box for Step-0 sensitivity
        checks; `part_meshes` optionally overrides individual part meshes."""
        if servo_box is None and shaft_from_end is not None:
            s = P.XL330
            servo_box = (
                (-s.w / 2.0, s.w / 2.0),
                (-(s.h - shaft_from_end), shaft_from_end),
                (-s.horn_t - s.d, -s.horn_t),
            )
        case_mgr = trimesh.collision.CollisionManager()
        case_mgr.add_object("servo_case", _servo_case(servo_box))
        poses_ref = self.pose(None)
        s_ref = K.servo_angles(P.HANDS[self.size], None)
        joints = {j.name: j for j in P.JOINTS}
        out: dict[tuple[str, str], tuple[float, float]] = {}
        for part_name, servo_name in self._horn_bolted_pairs:
            jname = servo_name.removeprefix("servo_")
            j = joints[jname]
            rel_ref = np.linalg.inv(poses_ref[servo_name]) @ poses_ref[part_name]
            s0 = float(s_ref[jname])
            if part_meshes is not None and part_name in part_meshes:
                pmgr = trimesh.collision.CollisionManager()
                pmgr.add_object(part_name, part_meshes[part_name])
            else:
                pmgr = self._horn_part_single_mgrs[part_name]

            def _gap_at(s_deg: float, _j=j, _s0=s0, _rel=rel_ref, _pmgr=pmgr, _pname=part_name) -> float:
                _pmgr.set_transform(_pname, K.rot("z", _j.sign * (float(s_deg) - _s0)) @ _rel)
                if case_mgr.in_collision_other(_pmgr):
                    return 0.0
                return float(case_mgr.min_distance_other(_pmgr))

            grid = [float(v) for v in np.linspace(j.lo, j.hi, n_steps)]
            vals = [_gap_at(v) for v in grid]
            best_i = int(np.argmin(vals))
            min_gap, worst_s = vals[best_i], grid[best_i]
            if min_gap > 0.0 and len(grid) >= 2:
                step = (j.hi - j.lo) / (len(grid) - 1)
                lo = max(j.lo, worst_s - step)
                hi = min(j.hi, worst_s + step)
                res = minimize_scalar(_gap_at, bounds=(lo, hi), method="bounded", options={"xatol": 1e-3})
                cand = _gap_at(float(res.x))
                if cand < min_gap:
                    min_gap, worst_s = cand, float(res.x)
            out[(part_name, f"{servo_name}_case")] = (min_gap, worst_s)
        return out

    def horn_screw_barrel_gaps(self, q: Mapping[str, float] | None = None) -> dict[str, tuple[float, float]]:
        """For each of the 6 rack cranks AND each of the 3 finger carriages (against both pushrods B & C), return
        (barrel_gap_mm, bare_rod_gap_mm) between the horn screw heads + flat washers (DIN 125 Ø5.0 mm on rack cranks;
        ISO 7092 (DIN 433) Ø4.5 mm narrow washers with a 2.0 mm head envelope on finger carriages) and the pushrod's
        nominal Ø5.0 mm stem barrels and bare Ø2.0 mm shaft (NEON-R6-2, OPUS-R12-5, OPUS-R14-3)."""
        q = K.full(q)
        angles = K.arm_angles(P.HANDS[self.size], q)
        cranks = K.crank_angles(angles)
        out: dict[str, tuple[float, float]] = {}
        for f in P.FINGERS:
            yaw, alpha, beta = angles[f]
            car_xf = K.arm_frames(K.ARMS[f], yaw, alpha, beta)["carriage"]
            cmgr = self.carriage_screw_mgrs[f]
            cmgr.set_transform(f"{f}_carriage_screws", car_xf)
            for row in "BC":
                rod = K.RODS[f, row]
                p0 = K.crank_ball(rod, cranks[f, row])
                p1 = K.driven_ball(K.ARMS[f], rod, yaw, alpha, beta)
                x_h, s = K.rack_slot(f, row)
                m = K.trans(x_h, P.RACK_SHAFT_Y, P.ROW_Z[row]) @ K.plane(cranks[f, row]) @ A._crank_local(s)
                cname = f"{f}_crank_{row.lower()}"
                smgr = self.crank_screw_mgrs[f, row]
                smgr.set_transform(f"{cname}_screws", m)
                xf_bar_cr = _rod_barrel_xform(p0, p1)
                xf_bar_ar = _rod_barrel_xform(p1, p0)
                self._rod_barrel_mgr.set_transform("barrel", xf_bar_cr)
                bar_gap = float(smgr.min_distance_other(self._rod_barrel_mgr))
                car_bar_gap = float(cmgr.min_distance_other(self._rod_barrel_mgr))
                self._rod_barrel_mgr.set_transform("barrel", xf_bar_ar)
                car_bar_gap = min(car_bar_gap, float(cmgr.min_distance_other(self._rod_barrel_mgr)))
                rname = f"{f}_rod_{row}"
                ra, rb, _ = rod_capsule(p0, p1)
                rmgr = self._rod_cap_mgrs[rname]
                rmgr.set_transform(rname, _capsule_xform(ra, rb))
                rod_gap = float(smgr.min_distance_other(rmgr))
                car_rod_gap = float(cmgr.min_distance_other(rmgr))
                out[cname] = (bar_gap, rod_gap)
                out[f"{f}_carriage_rod_{row.lower()}"] = (car_bar_gap, car_rod_gap)
        return out

    def inter_finger_rod_gaps(self, q: Mapping[str, float] | None = None) -> dict[tuple[str, str], float]:
        """Exact analytical clearances (mm) across DIFFERENT fingers: pushrods, ØBALL_LINK_D ball links,
        all 12 ØBALL_LINK_BARREL_D stem barrels, and all pushrod bodies (balls, barrels, and Ø2.0 mm rods)
        against every servo body + 3 mm horn, own-parent servo included (Audit 2026-12-07, GLOVE1-CAD-4,
        OPUS-R7-1, CARBON-R7-1, DEEP-G1-M06, W3-MIN15)."""
        r = P.BALL_LINK_D / 2.0
        r_bar = P.BALL_LINK_BARREL_D / 2.0
        rod_ends = A.rods(self.size, q)
        rod_caps = {name: rod_capsule(p0, p1) for name, (p0, p1) in rod_ends.items()}
        balls = {f"{name}_{end}": p for name, (p0, p1) in rod_ends.items() for end, p in (("crank", p0), ("arm", p1))}
        barrel_segs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        barrel_caps: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        for name, (p0, p1) in rod_ends.items():
            u = (p1 - p0) / float(np.linalg.norm(p1 - p0))
            for end, orig, dir_u in (("crank", p0, u), ("arm", p1, -u)):
                b0, b1 = orig + dir_u * r, orig + dir_u * P.BALL_LINK_STEM_LEN
                bkey = f"{name}_{end}_barrel"
                barrel_segs[bkey] = (b0, b1)
                barrel_caps[bkey] = (b0, b1, r_bar)
        out: dict[tuple[str, str], float] = {}
        rnames = sorted(rod_ends)
        for i, a in enumerate(rnames):
            fa = digit(a)
            for b in rnames[i + 1:]:
                if digit(b) == fa:
                    continue
                out[(a, b)] = round(segment_gap(rod_caps[a], rod_caps[b]), 4)
                for ea, pa in (("crank", rod_ends[a][0]), ("arm", rod_ends[a][1])):
                    out[(f"{a}_{ea}", b)] = round(point_gap(pa, rod_caps[b]) - r, 4)
                    out[(f"{a}_{ea}_barrel", b)] = round(segment_gap(barrel_caps[f"{a}_{ea}_barrel"], rod_caps[b]), 4)
                for eb, pb in (("crank", rod_ends[b][0]), ("arm", rod_ends[b][1])):
                    out[(a, f"{b}_{eb}")] = round(point_gap(pb, rod_caps[a]) - r, 4)
                    out[(a, f"{b}_{eb}_barrel")] = round(segment_gap(rod_caps[a], barrel_caps[f"{b}_{eb}_barrel"]), 4)
                for ea, pa in (("crank", rod_ends[a][0]), ("arm", rod_ends[a][1])):
                    for eb, pb in (("crank", rod_ends[b][0]), ("arm", rod_ends[b][1])):
                        out[(f"{a}_{ea}", f"{b}_{eb}")] = round(float(np.linalg.norm(pa - pb)) - 2 * r, 4)
                        out[(f"{a}_{ea}_barrel", f"{b}_{eb}_barrel")] = round(
                            segment_gap(barrel_caps[f"{a}_{ea}_barrel"], barrel_caps[f"{b}_{eb}_barrel"]), 4
                        )
                        out[(f"{a}_{ea}_barrel", f"{b}_{eb}")] = round(
                            point_gap(pb, barrel_caps[f"{a}_{ea}_barrel"]) - r, 4
                        )
                        out[(f"{a}_{ea}", f"{b}_{eb}_barrel")] = round(
                            point_gap(pa, barrel_caps[f"{b}_{eb}_barrel"]) - r, 4
                        )
        # Pushrod balls, Ø5.0 mm stem barrels, and bare Ø2.0 mm rods against ALL servo bodies + 3 mm horns (DEEP-G1-M06)
        poses = self.pose(q)
        horn_z0, horn_z1, horn_r = -P.XL330.horn_t, 0.0, P.XL330.horn_d / 2.0
        for inst in self.instances:
            if inst.shape != "servo" or not inst.name.startswith("servo_"):
                continue
            inv_m = np.linalg.inv(poses[inst.name])
            for bname, p in balls.items():
                lp = (inv_m @ np.append(p, 1.0))[:3]
                d_box = _point_box_signed_dist(lp, A.SERVO_BOX) - r
                d_horn = _point_z_cyl_signed_dist(lp, horn_z0, horn_z1, horn_r) - r
                out[(bname, inst.name)] = round(min(d_box, d_horn), 4)
            for bkey, (b0, b1) in barrel_segs.items():
                lb0 = (inv_m @ np.append(b0, 1.0))[:3]
                lb1 = (inv_m @ np.append(b1, 1.0))[:3]
                d_box = _cylinder_box_gap(lb0, lb1, r_bar, A.SERVO_BOX)
                d_horn = _cylinder_z_cyl_gap(lb0, lb1, r_bar, horn_z0, horn_z1, horn_r)
                out[(bkey, inst.name)] = round(min(d_box, d_horn), 4)
            for rname, (ra, rb, rr) in rod_caps.items():
                lra = (inv_m @ np.append(ra, 1.0))[:3]
                lrb = (inv_m @ np.append(rb, 1.0))[:3]
                d_box = _segment_box_gap(lra, lrb, rr, A.SERVO_BOX)
                d_horn = _segment_z_cyl_gap(lra, lrb, rr, horn_z0, horn_z1, horn_r)
                out[(rname, inst.name)] = round(min(d_box, d_horn), 4)
        return out

    def intra_link_overlaps(self, q: Mapping[str, float] | None = None, tol_mm3: float = 0.05) -> list[tuple[str, str, float]]:
        """(part_a, part_b, overlap_mm3) wherever two bodies mounted on the same rigid link intersect in volume."""
        poses = self.pose(q)
        by_link: dict[str, list[str]] = {}
        for inst in self.instances:
            by_link.setdefault(inst.link, []).append(inst.name)
        bad = []
        for names in by_link.values():
            for i, a in enumerate(names):
                ma = self.meshes[a].copy()
                ma.apply_transform(poses[a])
                for b in names[i + 1:]:
                    mb = self.meshes[b].copy()
                    mb.apply_transform(poses[b])
                    mgr = trimesh.collision.CollisionManager()
                    mgr.add_object(a, ma)
                    if mgr.in_collision_single(mb):
                        inter = trimesh.boolean.intersection([ma, mb], engine="manifold")
                        with np.errstate(divide="ignore", invalid="ignore"):
                            vol = float(inter.volume) if (inter is not None and not inter.is_empty) else 0.0
                        if vol > tol_mm3:
                            bad.append((a, b, round(vol, 3)))
        return bad

    def feasible(self, q: Mapping[str, float] | None = None) -> bool:
        """True if the hand can make the pose geometrically with the glove on: no digit, and nothing strapped
        to a digit, passes through another digit. Does NOT enforce HAND_RANGE, abd_range, or P.JOINTS firmware
        limits — use Scene.admissible(q) for the complete anatomical + firmware domain (OPUS-R9-2)."""
        if hand_gap(self.size, q) < 0:
            return False
        poses = self.pose(q)
        caps = A.hand_capsules(self.size, q)
        xforms = {name: _capsule_xform(p0, p1) for name, (p0, p1, _) in caps.items()}
        for name, xf in xforms.items():
            self._hand_part_mgrs[name].set_transform(name, xf)
        for rider, on in self.rider_of.items():
            self.riders[rider].set_transform(rider, poses[rider])
            for name in caps:
                if digit(name) != on and self.riders[rider].in_collision_other(self._hand_part_mgrs[name]):
                    return False
        return True

    def admissible(self, q: Mapping[str, float] | None = None, *, include_thumb_ip_fw: bool = False) -> bool:
        """Single admissibility predicate unifying HAND_RANGE + abd_range + geometric feasibility + P.JOINTS
        firmware box limits (OPUS-R9-2). Set include_thumb_ip_fw=True to include the uncoupled 1:1 G13 thumb_ip
        firmware range [-3, +83] deg while holding the other 12 joints within HAND_RANGE and abd_range."""
        return (
            in_hand_range(q, include_thumb_ip_fw=include_thumb_ip_fw)
            and in_firmware_limits(self.size, q)
            and self.feasible(q)
        )

    def pinch(self, q: Mapping[str, float] | None = None) -> list[tuple[str, str, float]]:
        """(glove part, hand part, gap in mm) wherever ANY part that is not strapped to the hand (including all
        horn screws, all 4 saddle balls, all 4 saddle-end Ø5.0 mm barrels, and all 6 pushrods with their 12 Ø7.0 mm
        balls and 12 Ø5.0 mm stem barrels) comes within PINCH_CLEARANCE of it (the deck rests on the back of the
        hand, on its pad). Reports every violating unstrapped part on each hand part without single-part masking (DEEP-G1-M08)."""
        poses = self.pose(q)
        for manager in (self.fixed, self.fixed_no_deck):
            for name in manager._objs:
                manager.set_transform(name, poses[name])
        caps = A.hand_capsules(self.size, q)
        for hname, (p0, p1, _) in caps.items():
            self._hand_part_mgrs[hname].set_transform(hname, _capsule_xform(p0, p1))
        sballs = trimesh.collision.CollisionManager()
        sball_items: list[tuple[str, trimesh.Trimesh, np.ndarray]] = []
        for arm, pos in self.saddle_balls(q).items():
            xf = K.trans(*pos)
            sballs.add_object(f"{arm}_saddle_ball", self.ball, xf)
            sball_items.append((f"{arm}_saddle_ball", self.ball, xf))
        # All 4 saddle-end Ø5.0 mm barrels + all 6 pushrods (shafts, 12 Ø7 mm balls, 12 Ø5 mm barrels)
        frames = self._last_frames
        for f in P.FINGERS:
            xf_bar = frames[f"{f}_link2"] @ finger_link2_barrel_local(f)
            sballs.add_object(f"{f}_link2_barrel", self._finger_link2_barrel, xf_bar)
            sball_items.append((f"{f}_link2_barrel", self._finger_link2_barrel, xf_bar))
        sballs.add_object("thumb_link2_barrel", self._thumb_barrel, frames["thumb_link2"])
        sball_items.append(("thumb_link2_barrel", self._thumb_barrel, frames["thumb_link2"]))
        for rname, (p0, p1) in A.rods(self.size, q).items():
            ra, rb, _ = rod_capsule(p0, p1)
            xf_cap = _capsule_xform(ra, rb)
            xf_cr, xf_ar = _rod_barrel_xform(p0, p1), _rod_barrel_xform(p1, p0)
            for oname, omesh, oxf in (
                (rname, self._rod_cap_meshes[rname], xf_cap),
                (f"{rname}_crank", self.ball, K.trans(*p0)),
                (f"{rname}_arm", self.ball, K.trans(*p1)),
                (f"{rname}_crank_barrel", self._rod_barrel_unit, xf_cr),
                (f"{rname}_arm_barrel", self._rod_barrel_unit, xf_ar),
            ):
                sballs.add_object(oname, omesh, oxf)
                sball_items.append((oname, omesh, oxf))
        out: list[tuple[str, str, float]] = []
        for hand_part in ("palm", *caps):
            hmgr = self._hand_part_mgrs[hand_part]
            manager = self.fixed_no_deck if hand_part == "palm" else self.fixed
            if float(manager.min_distance_other(hmgr)) < P.PINCH_CLEARANCE:
                for name in sorted(manager._objs):
                    d = float(hmgr.min_distance_single(self.meshes[name], poses[name]))
                    if d < P.PINCH_CLEARANCE:
                        out.append((name, hand_part, round(d, 2)))
            if float(sballs.min_distance_other(hmgr)) < P.PINCH_CLEARANCE:
                for oname, omesh, oxf in sball_items:
                    d = float(hmgr.min_distance_single(omesh, oxf))
                    if d < P.PINCH_CLEARANCE:
                        out.append((oname, hand_part, round(d, 2)))
            if float(self._screw_mgr.min_distance_other(hmgr)) < P.PINCH_CLEARANCE:
                for sname, (smesh, lnk, loc, _) in sorted(self.horn_screws.items()):
                    d = float(hmgr.min_distance_single(smesh, frames[lnk] @ loc))
                    if d < P.PINCH_CLEARANCE:
                        out.append((sname, hand_part, round(d, 2)))
        return out

    def bore_intrusions(self, tol: float = 0.05) -> list[tuple[str, float]]:
        """(part, intrusion in mm) wherever a strapped part protrudes inside its phalanx's foam-lined bore
        over its full Z extent, measured by exact 2D triangle-to-Z-axis distance (Audit 2026-12-07, CARBON-2)."""
        hand = P.HANDS[self.size]
        bores = {
            **{f"{f}_saddle": hand.radii["index"][1] + P.SADDLE_PAD for f in P.FINGERS},
            "thumb_saddle": hand.radii["thumb"][1] + P.SADDLE_PAD,
            "thumb_ip_link": hand.radii["thumb"][2] + P.SADDLE_PAD,
        }
        out = []
        for name, r_in in bores.items():
            min_r = _min_xy_distance_to_origin(self.meshes[name])
            if min_r < r_in - tol:
                out.append((name, round(r_in - min_r, 2)))
        return out

    def self_digit_clashes(self, q: Mapping[str, float] | None = None) -> list[tuple[str, str, float]]:
        """(rider, own-digit phalanx, gap in mm) wherever a strapped part hits an adjacent phalanx of its own digit."""
        poses = self.pose(q)
        caps = A.hand_capsules(self.size, q)
        for seg, (p0, p1, _) in caps.items():
            self._hand_part_mgrs[seg].set_transform(seg, _capsule_xform(p0, p1))
        out = []
        for rider, on in self.rider_of.items():
            self.riders[rider].set_transform(rider, poses[rider])
            own = self.link[rider]
            for seg in caps:
                if digit(seg) == on and seg != own:
                    gap = float(self.riders[rider].min_distance_other(self._hand_part_mgrs[seg]))
                    if gap <= 0.0:
                        out.append((rider, seg, round(gap, 2)))
        return out

    def ball_link_tilts(self, q: Mapping[str, float] | None = None) -> tuple[dict[str, float], float]:
        """Swivel-plane misalignment angle (deg) for all 15 fixed-stud RC M2 radial ball links (12 pushrod ends +
        3 finger saddles; 0 deg = link axis lies strictly in the ball stud's perpendicular swivel plane) plus
        thumb_swivel's gimbal-lock margin (deg) between Axis 1 (+Z_prox) and Axis 3 (+Z_link2) (NEON-R4-1, OPUS-R5-3).
        The 16th joint (thumb 3-DoF spherical swivel) has a free Axis-1 DoF φ checked physically by thumb_swivel_band()."""
        frames = A.link_frames(self.size, q)
        rod_ends = A.rods(self.size, q)
        tilts: dict[str, float] = {}
        for f in P.FINGERS:
            for row in ("B", "C"):
                p0, p1 = rod_ends[f"{f}_rod_{row}"]
                u = (p1 - p0) / float(np.linalg.norm(p1 - p0))
                tilts[f"{f}_rod_{row}_crank"] = math.degrees(math.asin(min(1.0, abs(float(u[0])))))
                arm_axis = frames[f"{f}_link1" if row == "B" else f"{f}_idler"][:3, 0]
                tilts[f"{f}_rod_{row}_arm"] = math.degrees(math.asin(min(1.0, abs(float(u @ arm_axis)))))
            link2_z = (frames[f"{f}_link2"] @ finger_link2_barrel_local(f))[:3, 2]
            sad_x = frames[f"{f}_middle"][:3, 0]
            tilts[f"{f}_saddle"] = math.degrees(math.asin(min(1.0, abs(float(link2_z @ sad_x)))))
        z_p = frames["thumb_proximal"][:3, 2]
        z_l2 = frames["thumb_link2"][:3, 2]
        ang_13 = math.degrees(math.acos(min(1.0, max(-1.0, float(z_p @ z_l2)))))
        gimbal_margin = min(ang_13, 180.0 - ang_13)
        return tilts, gimbal_margin

    def thumb_swivel_band(
        self,
        q: Mapping[str, float] | None = None,
        *,
        n_phi: int = 61,
        cone_deg: float = 22.0,
        barrel_d: float = P.BALL_LINK_BARREL_D,
        check_hand: bool = True,
        swivel_mesh: trimesh.Trimesh | None = None,
        saddle_mesh: trimesh.Trimesh | None = None,
    ) -> dict[str, object]:
        """Sweep thumb_swivel's uncentred free Axis-1 DoF φ across the full ±cone_deg ball-link cone
        [-φ_max(a), +φ_max(a)] (sin φ_max = sin(cone_deg) / sin a, or 180 deg when sin a <= sin(cone_deg)) and check
        real 3D clashes against thumb_link2, a modeled Øbarrel_d ball-link stem barrel along thumb_link2, thumb_saddle
        (tracked and refined independently so an unrelated part hit can never mask a narrow thumb_saddle collision),
        all other glove parts, and pinch clearance (>= PINCH_CLEARANCE) to all hand capsules (OPUS-R5-3, NEON-R6-6,
        CARBON-R6-2, CARBON-R18-2)."""
        frames = A.link_frames(self.size, q)
        z_p = frames["thumb_proximal"][:3, 2]
        z_l2 = frames["thumb_link2"][:3, 2]
        a_rad = math.acos(min(1.0, max(-1.0, float(z_p @ z_l2))))
        a_deg = math.degrees(a_rad)
        gimbal_margin = min(a_deg, 180.0 - a_deg)
        sin_a = math.sin(a_rad)
        sin_cone = math.sin(math.radians(cone_deg))
        phi_max = 180.0 if sin_a <= sin_cone else math.degrees(math.asin(sin_cone / sin_a))

        if swivel_mesh is None:
            sw_mgr = self._thumb_sw_mgr
        else:
            sw_mgr = trimesh.collision.CollisionManager()
            sw_mgr.add_object("thumb_swivel", swivel_mesh)
        t_sw0 = frames["thumb_swivel"]
        t_tl2 = frames["thumb_link2"]

        self._thumb_tl2_mgr.set_transform("thumb_link2", t_tl2)
        if barrel_d == P.BALL_LINK_BARREL_D:
            bar_mgr = self._thumb_bar_mgr
            bar_mgr.set_transform("thumb_ball_barrel", t_tl2)
        else:
            bar_mgr = trimesh.collision.CollisionManager()
            bar_mgr.add_object("thumb_ball_barrel", self._make_thumb_barrel(barrel_d), t_tl2)
        if saddle_mesh is None:
            sad_mgr = self._thumb_saddle_mgr
        else:
            sad_mgr = trimesh.collision.CollisionManager()
            sad_mgr.add_object("thumb_saddle", saddle_mesh)
        for inst in self.instances:
            if inst.name == "thumb_saddle":
                sad_mgr.set_transform("thumb_saddle", frames[inst.link] @ inst.local)
            elif inst.name not in ("thumb_swivel", "thumb_link2"):
                self._thumb_other_mgr.set_transform(inst.name, frames[inst.link] @ inst.local)

        hand_mgr = None
        if check_hand:
            hand_mgr = self._hand_mgr
            for hname, (p0, p1, _) in A.hand_capsules(self.size, q).items():
                hand_mgr.set_transform(hname, _capsule_xform(p0, p1))

        clashes: list[tuple[str, str, float]] = []
        pinches: list[tuple[str, str, float, float]] = []
        min_link2 = (math.inf, 0.0)
        min_barrel = (math.inf, 0.0)
        min_saddle = (math.inf, 0.0)
        min_other = (math.inf, "", 0.0)
        min_hand = (math.inf, "", 0.0)
        max_tilt = 0.0

        # Scale angular sampling with phi_max so the grid step never exceeds 1.0 deg even at collinear phi_max = 180 deg
        # (CARBON-R18-2: 361 samples at 180 deg instead of coarse 6.0 deg steps, unchanged 61 samples for phi_max <= 30 deg).
        n_steps = max(n_phi, int(math.ceil(2.0 * phi_max)) + 1)
        phis = [float(p) for p in np.linspace(-phi_max, phi_max, n_steps)]
        l2_vals: list[float] = []
        bar_vals: list[float] = []
        sad_vals: list[float] = []
        oth_vals: list[float] = []
        hand_vals: list[float] = []

        for phi_f in phis:
            t_sw = t_sw0 @ K.rot("z", phi_f)
            sw_mgr.set_transform("thumb_swivel", t_sw)
            tilt = math.degrees(math.asin(min(1.0, abs(float(z_l2 @ t_sw[:3, 0])))))
            max_tilt = max(max_tilt, tilt)

            d_tl2 = float(self._thumb_tl2_mgr.min_distance_other(sw_mgr))
            l2_vals.append(d_tl2)
            if d_tl2 < min_link2[0]:
                min_link2 = (d_tl2, phi_f)
            if d_tl2 <= 1e-6:
                clashes.append(("thumb_swivel", "thumb_link2", round(phi_f, 2)))

            d_bar = float(bar_mgr.min_distance_other(sw_mgr))
            bar_vals.append(d_bar)
            if d_bar < min_barrel[0]:
                min_barrel = (d_bar, phi_f)
            if d_bar <= 1e-6:
                clashes.append(("thumb_swivel", "thumb_ball_barrel", round(phi_f, 2)))

            d_sad = float(sad_mgr.min_distance_other(sw_mgr))
            sad_vals.append(d_sad)
            if d_sad < min_saddle[0]:
                min_saddle = (d_sad, phi_f)
            if d_sad < min_other[0]:
                min_other = (d_sad, "thumb_saddle", phi_f)
            if d_sad <= 1e-6:
                clashes.append(("thumb_swivel", "thumb_saddle", round(phi_f, 2)))

            d_oth, opair = self._thumb_other_mgr.min_distance_other(sw_mgr, return_names=True)
            d_oth = float(d_oth)
            oname = str(opair[0])
            oth_vals.append(d_oth)
            if d_oth < min_other[0]:
                min_other = (d_oth, oname, phi_f)
            if d_oth <= 1e-6:
                _, hit_pairs = self._thumb_other_mgr.in_collision_other(sw_mgr, return_names=True)
                for hn in sorted({str(p[0]) for p in hit_pairs}) or [oname]:
                    clashes.append(("thumb_swivel", hn, round(phi_f, 2)))

            if hand_mgr is not None:
                d_h, hpair = hand_mgr.min_distance_other(sw_mgr, return_names=True)
                d_h = float(d_h)
                hname = str(hpair[0])
                hand_vals.append(d_h)
                if d_h < min_hand[0]:
                    min_hand = (d_h, hname, phi_f)
                if d_h < P.PINCH_CLEARANCE:
                    pinches.append(("thumb_swivel", hname, round(d_h, 2), round(phi_f, 2)))

        # Continuous bounded scalar refinement around every near-minimum grid basin (OPUS-R6-2, CARBON-R18-2)
        if len(phis) >= 2 and phi_max > 0.0:
            step = 2.0 * phi_max / (len(phis) - 1)

            def _candidate_indices(vals: list[float]) -> list[int]:
                best_v = min(vals)
                idx = [i for i, v in enumerate(vals) if v <= best_v + 0.15 and (
                    (i == 0 and v < vals[1] - 1e-7)
                    or (i == len(vals) - 1 and v < vals[-2] - 1e-7)
                    or (0 < i < len(vals) - 1 and v <= vals[i - 1] + 1e-9 and v < vals[i + 1] - 1e-7)
                )]
                best_i = int(np.argmin(vals))
                if best_i not in idx:
                    idx.append(best_i)
                idx.sort(key=lambda k: vals[k])
                return idx[:3]

            def _refine(mgr: trimesh.collision.CollisionManager, vals: list[float], with_name: bool = False):
                best = (math.inf, "", 0.0)
                for i in _candidate_indices(vals):
                    lo = max(-phi_max, phis[i] - step)
                    hi = min(phi_max, phis[i] + step)

                    def _f(p: float, _mgr=mgr) -> float:
                        sw_mgr.set_transform("thumb_swivel", t_sw0 @ K.rot("z", float(p)))
                        return float(_mgr.min_distance_other(sw_mgr))

                    res = minimize_scalar(_f, bounds=(lo, hi), method="bounded", options={"xatol": 1e-2})
                    p_opt = float(res.x)
                    sw_mgr.set_transform("thumb_swivel", t_sw0 @ K.rot("z", p_opt))
                    if with_name:
                        d_opt, pair = mgr.min_distance_other(sw_mgr, return_names=True)
                        cand = (float(d_opt), str(pair[0]), p_opt)
                    else:
                        d_opt = float(mgr.min_distance_other(sw_mgr))
                        cand = (d_opt, "", p_opt)
                    if cand[0] < best[0]:
                        best = cand
                return best

            r_l2, _, r_l2_phi = _refine(self._thumb_tl2_mgr, l2_vals)
            if r_l2 < min_link2[0]:
                min_link2 = (r_l2, r_l2_phi)
                if r_l2 <= 1e-6:
                    clashes.append(("thumb_swivel", "thumb_link2", round(r_l2_phi, 2)))

            r_bar, _, r_bar_phi = _refine(bar_mgr, bar_vals)
            if r_bar < min_barrel[0]:
                min_barrel = (r_bar, r_bar_phi)
                if r_bar <= 1e-6:
                    clashes.append(("thumb_swivel", "thumb_ball_barrel", round(r_bar_phi, 2)))

            # Refine thumb_saddle independently of self._thumb_other_mgr so an unrelated part hit (e.g. thumb_carriage
            # at d_oth == 0.0) can NEVER mask a narrow thumb_saddle collision (CARBON-R18-2).
            r_sad, _, r_sad_phi = _refine(sad_mgr, sad_vals)
            if r_sad < min_saddle[0]:
                min_saddle = (r_sad, r_sad_phi)
                if r_sad <= 1e-6:
                    clashes.append(("thumb_swivel", "thumb_saddle", round(r_sad_phi, 2)))
            if r_sad < min_other[0]:
                min_other = (r_sad, "thumb_saddle", r_sad_phi)

            r_oth, r_oth_name, r_oth_phi = _refine(self._thumb_other_mgr, oth_vals, with_name=True)
            if r_oth < min_other[0]:
                min_other = (r_oth, r_oth_name, r_oth_phi)
            if r_oth <= 1e-6:
                sw_mgr.set_transform("thumb_swivel", t_sw0 @ K.rot("z", r_oth_phi))
                _, hit_pairs = self._thumb_other_mgr.in_collision_other(sw_mgr, return_names=True)
                existing_oth = {(c[1], c[2]) for c in clashes}
                for hn in sorted({str(p[0]) for p in hit_pairs}) or [r_oth_name]:
                    entry = (hn, round(r_oth_phi, 2))
                    if entry not in existing_oth:
                        clashes.append(("thumb_swivel", hn, entry[1]))
                        existing_oth.add(entry)

            if hand_mgr is not None:
                r_h, r_h_name, r_h_phi = _refine(hand_mgr, hand_vals, with_name=True)
                if r_h < min_hand[0]:
                    min_hand = (r_h, r_h_name, r_h_phi)
                    if r_h < P.PINCH_CLEARANCE:
                        pinches.append(("thumb_swivel", r_h_name, round(r_h, 2), round(r_h_phi, 2)))

        return {
            "gimbal_margin_deg": gimbal_margin,
            "phi_max_deg": phi_max,
            "n_phi_steps": len(phis),
            "max_tilt_deg": max_tilt,
            "clashes": clashes,
            "pinches": pinches,
            "min_link2_gap": min_link2[0],
            "worst_link2_phi_deg": min_link2[1],
            "min_barrel_gap": min_barrel[0],
            "worst_barrel_phi_deg": min_barrel[1],
            "min_saddle_gap": min_saddle[0],
            "worst_saddle_phi_deg": min_saddle[1],
            "min_other_gap": min_other[0],
            "worst_other_part": min_other[1],
            "worst_other_phi_deg": min_other[2],
            "min_hand_gap": min_hand[0],
            "worst_hand_part": min_hand[1],
            "worst_hand_phi_deg": min_hand[2],
        }

    def stud_shank_clashes(self, q: Mapping[str, float] | None = None, shank_len: float | None = None) -> list[tuple[str, str]]:
        """Model all 16 M2 ball-stud shanks (Ø2.0 mm x BALL_STUD_SHANK_MAX) at their mounting faces and return
        any collision against non-parent glove parts, servos, or hand capsules (NEON-R4-2, CARBON-R4-2)."""
        L = P.BALL_STUD_SHANK_MAX if shank_len is None else float(shank_len)
        poses = self.pose(q)
        frames = A.link_frames(self.size, q)
        caps = A.hand_capsules(self.size, q)
        for hname, (p0, p1, _) in caps.items():
            self._hand_part_mgrs[hname].set_transform(hname, _capsule_xform(p0, p1))

        def cyl_x_mesh(x0: float, x1: float, y: float, z: float) -> trimesh.Trimesh:
            m = _circumscribed_cylinder(1.0, abs(x1 - x0))
            m.apply_transform(K.rot("y", 90.0))
            m.apply_translation(((x0 + x1) / 2.0, y, z))
            return m

        tip_b = K.polar(P.ARM_B, P.ARM_PHASE_B_DEG)
        tip_c = K.polar(P.ARM_C, P.ARM_PHASE_C_DEG)
        s_by, s_bz = K.polar(P.SADDLE_RHO, P.SADDLE_ETA_DEG)
        l1_face = P.ARM_X_B - P.BALL_STANDOFF
        id_face = P.ARM_X_C + P.BALL_STANDOFF
        shanks: list[tuple[str, str, trimesh.Trimesh, np.ndarray]] = []
        for f in P.FINGERS:
            shanks.append((f"{f}_link1_stud", f"{f}_link1", cyl_x_mesh(l1_face - L, l1_face, *tip_b), frames[f"{f}_link1"]))
            shanks.append((f"{f}_idler_stud", f"{f}_idler", cyl_x_mesh(id_face, id_face + L, *tip_c), frames[f"{f}_idler"]))
            shanks.append((f"{f}_saddle_stud", f"{f}_saddle", cyl_x_mesh(P.BALL_STANDOFF, P.BALL_STANDOFF + L, s_by, s_bz), frames[f"{f}_middle"]))
            for row, rad in (("b", P.CRANK_B), ("c", P.CRANK_C)):
                cname = f"{f}_crank_{row}"
                shanks.append((f"{cname}_stud", cname, cyl_x_mesh(P.CRANK_T - L, P.CRANK_T, 0.0, rad), poses[cname]))
        shanks.append(("thumb_swivel_stud", "thumb_swivel", cyl_x_mesh(-P.BALL_STANDOFF - L, -P.BALL_STANDOFF, 0.0, 0.0), frames["thumb_swivel"]))

        hits: set[tuple[str, str]] = set()
        for sname, parent, mesh, xform in shanks:
            _, collided = self.manager.in_collision_single(mesh, xform, return_names=True)
            for other in collided:
                if other != parent:
                    hits.add((sname, other))
            for hname in caps:
                if self._hand_part_mgrs[hname].in_collision_single(mesh, xform):
                    hits.add((sname, hname))
        return sorted(hits)


def main() -> int:
    bad = 0
    for size in P.SIZES:
        scene = Scene(size)
        hits, pinches, bores, self_hits = scene.clashes(), scene.pinch(), scene.bore_intrusions(), scene.self_digit_clashes()
        intra_overlaps = scene.intra_link_overlaps()
        max_intra_vol = max((vol for _, _, vol in intra_overlaps), default=0.0)
        stud_hits = scene.stud_shank_clashes()
        own_case_gaps = scene.own_servo_case_gaps()
        min_own_case = min(g for g, _ in own_case_gaps.values())
        bad_own_case = [
            (part, case_name, round(g, 3), round(ang, 2))
            for (part, case_name), (g, ang) in own_case_gaps.items()
            if g < OWN_SERVO_CASE_MIN_CLEARANCE
        ]
        hs_gaps = scene.horn_screw_barrel_gaps()
        min_hs_bar = min(bg for bg, _ in hs_gaps.values())
        min_hs_rod = min(rg for _, rg in hs_gaps.values())
        bad_hs = [
            (k, round(bg, 3), round(rg, 3))
            for k, (bg, rg) in hs_gaps.items()
            if bg < 0.2 or rg < P.ROD_CLEARANCE
        ]
        tilts, margin = scene.ball_link_tilts()
        band = scene.thumb_swivel_band()
        bad_tilts = [(k, round(v, 2)) for k, v in tilts.items() if v > 22.0]
        if margin < 30.0:
            bad_tilts.append(("thumb_swivel_gimbal_margin", round(margin, 2)))
        swivel_bad = [*band["clashes"], *band["pinches"]]
        print(
            f"size {size} home: {len(hits)} clashes, {len(pinches)} pinch gaps under {P.PINCH_CLEARANCE} mm, "
            f"{len(bores)} bore intrusions, {len(self_hits)} own-digit clashes, "
            f"{len(intra_overlaps)} intra-link overlaps (max {max_intra_vol:.3f} mm^3), "
            f"{len(stud_hits)} stud-shank clashes, "
            f"{len(bad_own_case)} own-servo-case violations across P.JOINTS (min {min_own_case:.3f} mm, floor {OWN_SERVO_CASE_MIN_CLEARANCE:.2f} mm), "
            f"{len(bad_hs)} crank/carriage horn-screw rod/barrel violations (min barrel {min_hs_bar:.2f} mm, rod {min_hs_rod:.2f} mm), "
            f"{len(bad_tilts)} ball-link tilt violations (max {max(tilts.values()):.1f} deg, thumb gimbal margin {margin:.1f} deg), "
            f"{len(swivel_bad)} thumb-swivel φ-band violations (±{band['phi_max_deg']:.1f} deg: "
            f"link2 {band['min_link2_gap']:.2f} mm, barrel {band['min_barrel_gap']:.2f} mm, hand {band['min_hand_gap']:.2f} mm)"
        )
        for h in (*hits, *pinches, *bores, *self_hits, *intra_overlaps, *stud_hits, *bad_own_case, *bad_hs, *bad_tilts, *swivel_bad):
            print("  ", h)
        bad += (
            len(hits) + len(pinches) + len(bores) + len(self_hits) + len(intra_overlaps) + len(stud_hits)
            + len(bad_own_case) + len(bad_hs) + len(bad_tilts) + len(swivel_bad)
        )
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
