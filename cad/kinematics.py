"""glove1 kinematics: the operator's hand, the four arms, and the map between them.

One source of truth shared by the CAD checks, the firmware limit table and the app
(docs/decisions.md K1-K4). numpy only.

The glove is a closed chain with the hand in it. Each finger arm is: an abduction servo on
the deck turning a carriage about +Y; link 1 on the carriage's shoulder axle; link 2 at the
elbow; a ball joint on a saddle strapped to the middle phalanx. Two rack servos drive link 1
and (through an idler on the shoulder axle and a coupler along link 1) link 2, each through
a pushrod with a ball link at both ends. The thumb arm is the same chain with a servo on
every axis, plus a servo on the saddle for the IP joint.

Hand angles (degrees): finger (abd, mcp, pip), thumb (opp, abd, mcp, ip). Positive finger
abduction is radial (+X); positive flexion curls towards -Y.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from cad import parameters as P

HAND_HOME = {
    **{f"{f}_{j}": 0.0 for f in P.FINGERS for j in ("abd", "mcp", "pip")},
    "thumb_opp": 30.0, "thumb_abd": 20.0, "thumb_mcp": 10.0, "thumb_ip": 10.0,
}  # fmt: skip
HAND_NAMES = tuple(HAND_HOME)
HAND_RANGE = {
    **{f"{f}_abd": P.FINGER_ABD[f] for f in P.FINGERS},
    **{f"{f}_mcp": P.FINGER_MCP for f in P.FINGERS},
    **{f"{f}_pip": P.FINGER_PIP for f in P.FINGERS},
    "thumb_opp": P.THUMB_OPP, "thumb_abd": P.THUMB_ABD, "thumb_mcp": P.THUMB_MCP, "thumb_ip": P.THUMB_IP,
}  # fmt: skip


class Unreachable(ValueError):
    """The pose asks an arm or a pushrod for a length it does not have."""


# --- Transforms ------------------------------------------------------------------------
def rot(axis: str, deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    i, j = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    m = np.eye(4)
    m[i, i], m[i, j], m[j, i], m[j, j] = c, -s, s, c
    return m


def trans(x: float, y: float, z: float) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def point(m: np.ndarray, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> np.ndarray:
    return (m @ np.array([x, y, z, 1.0]))[:3]


def plane(alpha_deg: float) -> np.ndarray:
    """Frame whose +Z points at angle alpha above +Z in the YZ plane (a link's own frame)."""
    return rot("x", -alpha_deg)


def _two_link(dz: float, dy: float, a: float, b: float, elbow: int) -> tuple[float, float]:
    """Angles (deg, from +Z towards +Y) of two links reaching (dz, dy). elbow = +1 bends anticlockwise."""
    d = math.hypot(dz, dy)
    if not abs(a - b) < d < a + b:
        raise Unreachable(f"reach {d:.1f} mm outside ({abs(a - b):.1f}, {a + b:.1f})")
    alpha = math.atan2(dy, dz) + elbow * math.acos((a * a + d * d - b * b) / (2 * a * d))
    beta = math.atan2(dy - a * math.sin(alpha), dz - a * math.cos(alpha))
    return math.degrees(alpha), math.degrees(beta)


def _on_circle(centre: np.ndarray, e1: np.ndarray, e2: np.ndarray, r: float, q: np.ndarray, length: float,
               near_deg: float) -> float:
    """Angle (deg) on the circle centre + r (e1 cos + e2 sin) whose point is `length` from q, nearest near_deg."""
    w = centre - q
    a, b = 2 * r * float(w @ e1), 2 * r * float(w @ e2)
    k = length * length - float(w @ w) - r * r
    h = math.hypot(a, b)
    if not (h >= 1e-9 and abs(k) <= h):  # written so a NaN fails too (Neon re-check 2026-12-02, glove1-code-7 F3)
        raise Unreachable("pushrod cannot close")
    base, half = math.atan2(b, a), math.acos(k / h)
    near = math.radians(near_deg)
    turn = min((math.remainder(g - near, math.tau) for g in (base + half, base - half)), key=abs)
    return near_deg + math.degrees(turn)


def _unit(deg: float) -> np.ndarray:
    return np.array([0.0, math.sin(math.radians(deg)), math.cos(math.radians(deg))])


# --- The hand ----------------------------------------------------------------------------
def finger_frames(hand: P.Hand, finger: str, abd: float, mcp: float, pip: float) -> dict[str, np.ndarray]:
    """Frames of the three phalanges: origin on the proximal joint, +Z along the bone, +Y dorsal."""
    lp, lm, _ = hand.lengths[finger]
    prox = trans(*hand.mcp[finger]) @ rot("y", abd) @ rot("x", mcp)
    mid = prox @ trans(0, 0, lp) @ rot("x", pip)
    dist = mid @ trans(0, 0, lm) @ rot("x", P.DIP_PER_PIP * pip)
    return {"proximal": prox, "middle": mid, "distal": dist}


def thumb_frames(hand: P.Hand, opp: float, abd: float, mcp: float, ip: float) -> dict[str, np.ndarray]:
    """Thumb segments: +Z along the bone, +Y the outer side (away from the fingers), +X = Y x Z.

    The thumb moves in a plane holding the +Z line through the CMC; opposition turns the plane
    about that line (towards the palm), splay opens the metacarpal from +Z, flexion closes it.
    """
    lm, lp, _ = hand.lengths["thumb"]
    heading = math.radians(P.THUMB_PLANE0_DEG - opp)
    r = np.array([math.cos(heading), math.sin(heading), 0.0])
    z = np.array([0.0, 0.0, 1.0])

    def seg(origin: np.ndarray, s_deg: float) -> np.ndarray:
        s = math.radians(s_deg)
        u, n = math.sin(s) * r + math.cos(s) * z, math.cos(s) * r - math.sin(s) * z
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = np.cross(n, u), n, u, origin
        return m

    s0 = P.THUMB_SPLAY0 + abd
    meta = seg(np.array(hand.cmc), s0)
    prox = seg(point(meta, 0, 0, lm), s0 - mcp)
    dist = seg(point(prox, 0, 0, lp), s0 - mcp - ip)
    return {"metacarpal": meta, "proximal": prox, "distal": dist}


def saddle_ball(frame: np.ndarray, rho: float, eta_deg: float, x: float = 0.0) -> np.ndarray:
    """Ball centre fixed to a phalanx: rho from its proximal joint axis, eta above its long axis, x to the side."""
    return point(frame, x, rho * math.sin(math.radians(eta_deg)), rho * math.cos(math.radians(eta_deg)))


def thumb_ball_x(hand: P.Hand) -> float:
    """The thumb saddle's ball stands off the back of the thumb (-X of the proximal frame)."""
    return -(hand.radii["thumb"][0] + P.THUMB_BALL_BACK)


def abd_range(finger: str, mcp: float) -> tuple[float, float]:
    """Abduction range at an MCP flexion: full when the finger is out straight, none when it is folded."""
    k = min(max((P.ABD_ZERO_MCP - mcp) / (P.ABD_ZERO_MCP - P.ABD_FREE_MCP), 0.0), 1.0)
    lo, hi = P.FINGER_ABD[finger]
    return lo * k, hi * k


# --- Arms ----------------------------------------------------------------------------------
@dataclass(frozen=True)
class Arm:
    name: str
    base: np.ndarray  # arm frame at zero yaw: +Y the yaw axis, +Z forward, the links move in YZ
    shoulder: tuple[float, float]  # (y, z) of the shoulder axle in the yawed frame
    a: float
    b: float
    elbow: int


def finger_arm(finger: str) -> Arm:
    return Arm(finger, trans(P.LANE_X[finger], 0.0, P.LANE_Z[finger]), (P.SHOULDER_Y, P.SHOULDER_Z), P.LINK1, P.LINK2, +1)


def thumb_arm() -> Arm:
    m = np.eye(4)
    m[:3, 1], m[:3, 2] = (1.0, 0.0, 0.0), _unit(P.THUMB_FORWARD_DEG)  # swings about +X
    m[:3, 0] = np.cross(m[:3, 1], m[:3, 2])
    m[:3, 3] = P.THUMB_HORN
    return Arm("thumb", m, (P.THUMB_SHOULDER[1], P.THUMB_SHOULDER[0]), P.THUMB_LINK1, P.THUMB_LINK2, P.THUMB_ELBOW)


ARMS = {**{f: finger_arm(f) for f in P.FINGERS}, "thumb": thumb_arm()}


def arm_ik(arm: Arm, ball: np.ndarray) -> tuple[float, float, float]:
    """(yaw, alpha, beta) in degrees that put the arm's ball joint on `ball` (deck frame)."""
    p = np.linalg.inv(arm.base) @ np.append(ball, 1.0)
    yaw = math.atan2(p[0], p[2])
    alpha, beta = _two_link(math.hypot(p[0], p[2]) - arm.shoulder[1], p[1] - arm.shoulder[0], arm.a, arm.b, arm.elbow)
    return math.degrees(yaw), alpha, beta


def arm_frames(arm: Arm, yaw: float, alpha: float, beta: float) -> dict[str, np.ndarray]:
    carriage = arm.base @ rot("y", yaw)
    shoulder = carriage @ trans(0.0, *arm.shoulder)
    link1 = shoulder @ plane(alpha)
    elbow = link1 @ trans(0, 0, arm.a) @ plane(-alpha)  # back to carriage orientation, at the elbow
    return {"carriage": carriage, "link1": link1, "idler": shoulder @ plane(beta), "link2": elbow @ plane(beta),
            "ball": point(elbow @ plane(beta), 0, 0, arm.b)}  # fmt: skip


# --- Pushrods (finger arms) -----------------------------------------------------------------
@dataclass(frozen=True)
class Rod:
    finger: str
    row: str  # "B" drives link 1, "C" drives the idler
    shaft: np.ndarray  # a point on the rack servo's output axis, in the crank ball's plane
    radius: float  # rack crank
    arm: float  # driven arm on the shoulder axle
    arm_x: float  # lateral place of the driven arm's ball on the shoulder axle
    home: float  # crank angle at the home pose (deg, from +Z towards +Y)
    length: float


def rack_slot(finger: str, row: str) -> tuple[float, int]:
    """(horn face x, direction the horn faces) of a rack servo."""
    return P.RACK.get(f"{finger}_{row}") or P.RACK[finger]


def _arm_angle(row: str, alpha: float, beta: float) -> float:
    return alpha + P.ARM_PHASE_B_DEG if row == "B" else beta + P.ARM_PHASE_C_DEG


def _driven_ball(arm: Arm, row: str, radius: float, arm_x: float, yaw: float, angle: float) -> np.ndarray:
    return point(arm.base @ rot("y", yaw) @ trans(arm_x, *arm.shoulder), *(radius * _unit(angle)))


def _rod(finger: str, row: str, home_angles: tuple[float, float, float]) -> Rod:
    x_h, s = rack_slot(finger, row)
    radius, arm_r = (P.CRANK_B, P.ARM_B) if row == "B" else (P.CRANK_C, P.ARM_C)
    arm_x = P.ARM_X_B if row == "B" else P.ARM_X_C
    shaft = np.array([x_h + s * (P.CRANK_T + P.BALL_STANDOFF), P.RACK_SHAFT_Y, P.ROW_Z[row]])
    yaw, alpha, beta = home_angles
    home = _arm_angle(row, alpha, beta)
    far = _driven_ball(ARMS[finger], row, arm_r, arm_x, yaw, home)
    return Rod(finger, row, shaft, radius, arm_r, arm_x, home, float(np.linalg.norm(far - (shaft + radius * _unit(home)))))


def polar(radius: float, deg: float) -> tuple[float, float]:
    """(y, z) at `deg` from +Z towards +Y."""
    return radius * math.sin(math.radians(deg)), radius * math.cos(math.radians(deg))


def driven_ball(arm: Arm, rod: Rod, yaw: float, alpha: float, beta: float) -> np.ndarray:
    """Centre of the ball on the shoulder-axle arm that a pushrod drives."""
    return _driven_ball(arm, rod.row, rod.arm, rod.arm_x, yaw, _arm_angle(rod.row, alpha, beta))


def crank_ball(rod: Rod, crank_deg: float) -> np.ndarray:
    return rod.shaft + rod.radius * _unit(crank_deg)


# --- Hand pose <-> glove pose -------------------------------------------------------------------
def hand_balls(hand: P.Hand, q: Mapping[str, float]) -> dict[str, np.ndarray]:
    """The four saddle ball centres for a hand pose."""
    out = {}
    for f in P.FINGERS:
        mid = finger_frames(hand, f, q[f"{f}_abd"], q[f"{f}_mcp"], q[f"{f}_pip"])["middle"]
        out[f] = saddle_ball(mid, P.SADDLE_RHO, P.SADDLE_ETA_DEG)
    prox = thumb_frames(hand, q["thumb_opp"], q["thumb_abd"], q["thumb_mcp"], q["thumb_ip"])["proximal"]
    out["thumb"] = saddle_ball(prox, P.THUMB_RHO, P.THUMB_ETA_DEG, thumb_ball_x(hand))
    return out


def _home_angles(arm_name: str) -> tuple[float, float, float]:
    return arm_ik(ARMS[arm_name], hand_balls(P.HANDS["M"], HAND_HOME)[arm_name])


HOME_ARM = {name: _home_angles(name) for name in ARMS}  # the zero of every servo: medium hand, HAND_HOME
RODS = {(f, row): _rod(f, row, HOME_ARM[f]) for f in P.FINGERS for row in ("B", "C")}


def full(q: Mapping[str, float] | None) -> dict[str, float]:
    return {**HAND_HOME, **(q or {})}


def arm_angles(hand: P.Hand, q: Mapping[str, float] | None = None) -> dict[str, tuple[float, float, float]]:
    balls = hand_balls(hand, full(q))
    return {name: arm_ik(arm, balls[name]) for name, arm in ARMS.items()}


def crank_angles(angles: Mapping[str, tuple[float, float, float]]) -> dict[tuple[str, str], float]:
    """Rack crank angle for each pushrod, given the arm angles."""
    out = {}
    for (f, row), rod in RODS.items():
        yaw, alpha, beta = angles[f]
        far = driven_ball(ARMS[f], rod, yaw, alpha, beta)
        out[f, row] = _on_circle(rod.shaft, _unit(0), _unit(90), rod.radius, far, rod.length, _arm_angle(row, alpha, beta))
    return out


def servo_angles(hand: P.Hand, q: Mapping[str, float] | None = None) -> dict[str, float]:
    """Hand pose -> the 13 servo angles (degrees from home), keyed by joint name."""
    q = full(q)
    angles = arm_angles(hand, q)
    cranks = crank_angles(angles)
    out = {}
    for f in P.FINGERS:
        out[f"{f}_abd"] = angles[f][0] - HOME_ARM[f][0]
        out[f"{f}_mcp"] = cranks[f, "B"] - RODS[f, "B"].home
        out[f"{f}_pip"] = cranks[f, "C"] - RODS[f, "C"].home
    yaw, alpha, beta = angles["thumb"]
    y0, a0, b0 = HOME_ARM["thumb"]
    out["thumb_yaw"] = yaw - y0
    out["thumb_shoulder"] = alpha - a0
    out["thumb_elbow"] = (beta - alpha) - (b0 - a0)
    out["thumb_ip"] = q["thumb_ip"] - HAND_HOME["thumb_ip"]
    return out


def _arm_from_servos(f: str, s: Mapping[str, float]) -> tuple[float, float, float]:
    """Finger arm angles from its three servo angles: each pushrod is solved for its driven arm."""
    arm, yaw = ARMS[f], s[f"{f}_abd"] + HOME_ARM[f][0]
    out = []
    for row, key in (("B", "mcp"), ("C", "pip")):
        rod = RODS[f, row]
        near = rod.home + s[f"{f}_{key}"]
        frame = arm.base @ rot("y", yaw)
        centre = point(frame @ trans(rod.arm_x, *arm.shoulder))
        e1, e2 = frame[:3, :3] @ _unit(0), frame[:3, :3] @ _unit(90)
        driven = _on_circle(centre, e1, e2, rod.arm, crank_ball(rod, near), rod.length, near)
        out.append(driven - (P.ARM_PHASE_B_DEG if row == "B" else P.ARM_PHASE_C_DEG))
    alpha, beta = out[0], out[1]
    if not (0.0 < (alpha - beta) % 360.0 < 180.0):
        raise Unreachable(f"{f}: elbow inverted (fold <= 0)")
    if not (arm.shoulder[1] + arm.a * math.cos(math.radians(alpha)) + arm.b * math.cos(math.radians(beta)) > 0.0):
        raise Unreachable(f"{f}: ball behind yaw axis")
    return yaw, alpha, beta


def _inverse_two_link(y: float, z: float, l1: float, rho: float, eta_deg: float) -> tuple[float, float]:
    """Joint angles (deg) of a bone of length l1 and the bone after it, from the saddle ball (y, z) in the
    first joint's zero frame. A positive angle turns +Z towards -Y; the ball sits rho from the second
    joint, eta above the second bone. Needs eta - t2 > 0 over the range, which the saddles are built for."""
    eta = math.radians(eta_deg)
    c = (y * y + z * z - l1 * l1 - rho * rho) / (2 * l1 * rho)
    if not abs(c) <= 1.0:  # no bend of the two bones puts the ball there (or a NaN): a reading no hand can make
        raise Unreachable(f"the saddle ball is {math.hypot(y, z):.1f} mm from the joint, outside {abs(l1 - rho):.1f} to {l1 + rho:.1f}")
    lead = math.acos(c)  # eta - t2
    t1 = math.atan2(rho * math.sin(lead), l1 + rho * math.cos(lead)) - math.atan2(y, z)
    return math.degrees(t1), math.degrees(eta - lead)


def hand_angles(hand: P.Hand, s: Mapping[str, float]) -> dict[str, float]:
    """The 13 servo angles (degrees from home) -> the operator's 13 joint angles.

    Raises Unreachable, and nothing else, for servo angles the linkage cannot turn into a hand pose: the firmware's
    limit box reaches such corners. Teleop and the policy runner end on it and release the glove (Neon review
    2026-12-02, M23)."""
    if not all(math.isfinite(float(v)) for v in s.values()):
        raise Unreachable("a servo angle is not a number")  # glove1-code-7 F3
    out = {}
    for f in P.FINGERS:
        ball = arm_frames(ARMS[f], *_arm_from_servos(f, s))["ball"]
        p = ball - np.array(hand.mcp[f])
        if not p[2] > 0.0:
            # the ball behind the MCP: atan2 would give an abduction near 180 deg, a finger turned backwards
            # (Neon re-check 2026-12-02, glove1-code-7 F2)
            raise Unreachable(f"{f}: the saddle ball is behind the MCP")
        abd = math.atan2(p[0], p[2])
        local = (rot("y", -math.degrees(abd)) @ np.append(p, 1.0))[:3]
        mcp, pip = _inverse_two_link(local[1], local[2], hand.lengths[f][0], P.SADDLE_RHO, P.SADDLE_ETA_DEG)
        out[f"{f}_abd"], out[f"{f}_mcp"], out[f"{f}_pip"] = math.degrees(abd), mcp, pip
    y0, a0, b0 = HOME_ARM["thumb"]
    alpha = s["thumb_shoulder"] + a0
    ball = arm_frames(ARMS["thumb"], s["thumb_yaw"] + y0, alpha, alpha + s["thumb_elbow"] + (b0 - a0))["ball"]
    p = ball - np.array(hand.cmc)
    # The ball is off the thumb plane by a fixed amount along -m (m = Z x radial), so the plane's heading
    # is the ball's heading less the angle that offset subtends.
    bx = thumb_ball_x(hand)
    if not p[0] ** 2 + p[1] ** 2 > bx * bx:
        raise Unreachable(f"thumb: the ball is nearer the CMC's axis than the {abs(bx):.1f} mm it stands off the thumb")
    radial = math.sqrt(p[0] ** 2 + p[1] ** 2 - bx * bx)
    heading = math.atan2(p[1], p[0]) - math.atan2(-bx, radial)
    out["thumb_opp"] = P.THUMB_PLANE0_DEG - math.degrees(heading)
    # In the thumb plane the splay opens from +Z towards +radial: the finger form with t1 = -splay.
    t1, mcp = _inverse_two_link(radial, p[2], hand.lengths["thumb"][0], P.THUMB_RHO, P.THUMB_ETA_DEG)
    out["thumb_abd"], out["thumb_mcp"] = -t1 - P.THUMB_SPLAY0, mcp
    out["thumb_ip"] = s["thumb_ip"] + HAND_HOME["thumb_ip"]
    return out


def jacobian(hand: P.Hand, q: Mapping[str, float] | None = None, step: float = 0.05) -> np.ndarray:
    """d(servo angle) / d(hand angle), 13 x 13, by central differences. Torque maps by its transpose."""
    q = full(q)
    cols = []
    for name in HAND_NAMES:
        hi, lo = servo_angles(hand, {**q, name: q[name] + step}), servo_angles(hand, {**q, name: q[name] - step})
        cols.append([(hi[j] - lo[j]) / (2 * step) for j in P.JOINT_NAMES])
    return np.array(cols).T
