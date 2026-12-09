"""Where every glove1 part sits for a hand size and a hand pose.

Used by the clash and pinch tests and by anything that draws the glove. Printed parts come
from stl/ (cad/build_all.py); servos, pushrods and the operator's hand are reference shapes
built here from cad/parameters.py, so the checks see the real obstacles (decisions K4).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from cad import kinematics as K
from cad import parameters as P
from cad.parts import thumb_ip

S = P.XL330
SERVO_BOX = ((-S.w / 2, S.w / 2), (-(S.h - S.shaft_from_end), S.shaft_from_end), (-S.horn_t - S.d, -S.horn_t))


@dataclass(frozen=True)
class Instance:
    name: str
    link: str  # the rigid body it belongs to
    shape: str  # an STL part name, or "servo"
    local: np.ndarray  # pose in the link frame


def frame(x_axis, y_axis, z_axis, origin) -> np.ndarray:
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x_axis, y_axis, z_axis, origin
    return m


def servo_frame(horn_face, out, short_end) -> np.ndarray:
    """Servo frame: origin on the horn face, +Z out of the horn, +Y towards the body's short end."""
    out, short_end = np.asarray(out, float), np.asarray(short_end, float)
    return frame(np.cross(short_end, out), short_end, out, horn_face)


def thumb_swivel_frame(z_p: np.ndarray, z_l2: np.ndarray, fallback_x: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """Exact SO(3) frame for thumb_swivel (+Z along z_p, +X along z_p x z_l2 with orthonormal fallback at collinearity,
    CARBON-R6-2)."""
    zp = np.asarray(z_p, float)
    zp = zp / float(np.linalg.norm(zp))
    u2 = np.cross(zp, z_l2)
    u2 = u2 - float(u2 @ zp) * zp
    n_u2 = float(np.linalg.norm(u2))
    if n_u2 < 1e-9:
        u2 = np.asarray(fallback_x, float)
        u2 = u2 - float(u2 @ zp) * zp
        n_fb = float(np.linalg.norm(u2))
        if n_fb < 1e-9:
            alt = np.array([1.0, 0.0, 0.0]) if abs(zp[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            u2 = alt - float(alt @ zp) * zp
            n_fb = float(np.linalg.norm(u2))
        u2 = u2 / n_fb
    else:
        u2 = u2 / n_u2
    v2 = np.cross(zp, u2)
    v2 = v2 / float(np.linalg.norm(v2))
    return frame(u2, v2, zp, origin)


def _crank_local(s: int) -> np.ndarray:
    """Crank part (plate grows along +X) on a horn facing s along X: flipped about its arm for s = -1."""
    return np.eye(4) if s > 0 else K.rot("z", 180.0)


def instances(size: str) -> list[Instance]:
    eye = np.eye(4)
    out = [Instance("deck", "deck", "deck", eye), Instance("a_clamp", "deck", "a_clamp", eye),
           Instance("rack_cover", "deck", "rack_cover", eye),
           Instance("cuff", "forearm", "cuff", K.trans(0.0, 22.0, P.HANDS[size].wrist_z - 60.0))]  # fmt: skip
    for f in P.FINGERS:
        out.append(Instance(f"servo_{f}_abd", "deck", "servo",
                            servo_frame((P.LANE_X[f], P.HORN_TOP_Y, P.LANE_Z[f]), (0, 1, 0), (0, 0, 1))))  # fmt: skip
        for row, key, part in (("B", "mcp", "crank_b"), ("C", "pip", "crank_c")):
            x_h, s = K.rack_slot(f, row)
            out.append(Instance(f"servo_{f}_{key}", "deck", "servo",
                                servo_frame((x_h, P.RACK_SHAFT_Y, P.ROW_Z[row]), (s, 0, 0), (0, 1, 0))))  # fmt: skip
            out.append(Instance(f"{f}_{part}", f"{f}_crank_{row}", part, _crank_local(s)))
        for part in ("carriage", "link1", "idler", "coupler", "link2"):
            shape = f"{part}_{f}" if (part in ("link1", "link2") and f != "middle") else part
            out.append(Instance(f"{f}_{part}", f"{f}_{part}", shape, eye))
        out.append(Instance(f"{f}_saddle", f"{f}_middle", f"saddle_{size}", eye))
    out.append(Instance("servo_thumb_yaw", "deck", "servo", servo_frame(P.THUMB_HORN, (1, 0, 0), (0, 0, 1))))
    sy, sz = P.THUMB_SHOULDER[1], P.THUMB_SHOULDER[0]
    g = thumb_ip(size)
    out += [
        Instance("thumb_carriage", "thumb_carriage", "thumb_carriage", eye),
        Instance("servo_thumb_shoulder", "thumb_carriage", "servo", servo_frame((P.THUMB_T2_FACE_X, sy, sz), (-1, 0, 0), (0, 0, 1))),
        Instance("thumb_link1", "thumb_link1", "thumb_link1", eye),
        Instance("servo_thumb_elbow", "thumb_link1", "servo",
                 servo_frame((P.THUMB_T3_FACE_X, 0, P.THUMB_LINK1), (-1, 0, 0), (0, 0, 1))),
        Instance("thumb_link2", "thumb_link2", "thumb_link2", eye),
        Instance("thumb_swivel", "thumb_swivel", "thumb_swivel", eye),
        Instance("thumb_saddle", "thumb_proximal", f"thumb_saddle_{size}", eye),
        Instance("servo_thumb_ip", "thumb_proximal", "servo", servo_frame((g["face"], g["y"], g["z"]), (-1, 0, 0), (0, 0, 1))),
        Instance("thumb_ip_crank", "thumb_ip_crank", "crank_ip", _crank_local(-1)),
        Instance("thumb_ip_coupler", "thumb_ip_coupler", f"thumb_ip_coupler_{size}", eye),
        Instance("thumb_ip_link", "thumb_distal", f"thumb_ip_link_{size}", eye),
    ]  # fmt: skip
    return out


def link_frames(size: str, q: Mapping[str, float] | None = None) -> dict[str, np.ndarray]:
    """Deck-frame pose of every link for a hand pose. The glove follows the hand through the saddles."""
    hand, q = P.HANDS[size], K.full(q)
    angles = K.arm_angles(hand, q)
    cranks = K.crank_angles(angles)
    out = {"deck": np.eye(4), "forearm": np.eye(4)}
    for f in P.FINGERS:
        arm, (yaw, alpha, beta) = K.ARMS[f], angles[f]
        fr = K.arm_frames(arm, yaw, alpha, beta)
        out[f"{f}_carriage"], out[f"{f}_link1"] = fr["carriage"], fr["link1"]
        out[f"{f}_idler"], out[f"{f}_link2"] = fr["idler"], fr["link2"]
        tip = K.point(fr["idler"], 0.0, *K.polar(P.COUPLER_ARM, P.COUPLER_PHASE_DEG))
        out[f"{f}_coupler"] = fr["link1"].copy()
        out[f"{f}_coupler"][:3, 3] = tip
        for row in ("B", "C"):
            x_h, _ = K.rack_slot(f, row)
            out[f"{f}_crank_{row}"] = K.trans(x_h, P.RACK_SHAFT_Y, P.ROW_Z[row]) @ K.plane(cranks[f, row])
        for name, m in K.finger_frames(hand, f, q[f"{f}_abd"], q[f"{f}_mcp"], q[f"{f}_pip"]).items():
            out[f"{f}_{name}"] = m
    fr = K.arm_frames(K.ARMS["thumb"], *angles["thumb"])
    out["thumb_carriage"], out["thumb_link1"], out["thumb_link2"] = fr["carriage"], fr["link1"], fr["link2"]
    for name, m in K.thumb_frames(hand, q["thumb_opp"], q["thumb_abd"], q["thumb_mcp"], q["thumb_ip"]).items():
        out[f"thumb_{name}"] = m
    # NEON-R4-1 / CARBON-R6-2: thumb_swivel frame sits at P_ball, +Z along thumb_proximal +Z (Axis 1),
    # +X along orthonormalized (Z_prox x Z_l2) with clean fallback to thumb_proximal +X when collinear
    z_p, z_l2 = out["thumb_proximal"][:3, 2], out["thumb_link2"][:3, 2]
    p_ball = K.saddle_ball(out["thumb_proximal"], P.THUMB_RHO, P.THUMB_ETA_DEG, K.thumb_ball_x(hand))
    out["thumb_swivel"] = thumb_swivel_frame(z_p, z_l2, out["thumb_proximal"][:3, 0], p_ball)
    g = thumb_ip(size)  # the IP parallelogram rides on the proximal phalanx
    crank = out["thumb_proximal"] @ K.trans(g["face"], g["y"], g["z"]) @ K.plane(g["crank0"] - q["thumb_ip"])
    out["thumb_ip_crank"] = crank
    out["thumb_ip_coupler"] = out["thumb_proximal"] @ K.plane(g["line"])
    # the coupler is built at its own x (coupler_x) in the phalanx's frame; the crank's pin already sits at the crank's
    # face, so take that x back out (Neon re-check 2026-12-02, glove1-hardware-3 F2: it was checked 18 mm outboard)
    out["thumb_ip_coupler"][:3, 3] = K.point(crank, 0, 0, P.THUMB_IP_CRANK) - out["thumb_proximal"][:3, 0] * g["face"]
    return out


def rods(size: str, q: Mapping[str, float] | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Ball-centre to ball-centre segment of each of the six pushrods."""
    angles = K.arm_angles(P.HANDS[size], K.full(q))
    cranks = K.crank_angles(angles)
    out = {}
    for (f, row), rod in K.RODS.items():
        yaw, alpha, beta = angles[f]
        far = K.driven_ball(K.ARMS[f], rod, yaw, alpha, beta)
        out[f"{f}_rod_{row}"] = (K.crank_ball(rod, cranks[f, row]), far)
    return out


def hand_capsules(size: str, q: Mapping[str, float] | None = None) -> dict[str, tuple[np.ndarray, np.ndarray, float]]:
    """The operator's hand as capsules: name -> (end, end, radius). The pinky follows the ring finger."""
    hand, q = P.HANDS[size], K.full(q)
    out = {}
    poses = {f: (q[f"{f}_abd"], q[f"{f}_mcp"], q[f"{f}_pip"]) for f in P.FINGERS}
    ring = q["ring_abd"]  # the pinky rests 2 deg out, fans wider than the ring going out and lags it coming in
    poses["pinky"] = ((1.3 if ring < 0 else 0.8) * ring - 2.0, q["ring_mcp"], q["ring_pip"])
    for f, pose in poses.items():
        frames = K.finger_frames(hand, f, *pose)
        for seg, length, r in zip(("proximal", "middle", "distal"), hand.lengths[f], hand.radii[f]):
            out[f"{f}_{seg}"] = (K.point(frames[seg]), K.point(frames[seg], 0, 0, length - (r if seg == "distal" else 0)), r)
    frames = K.thumb_frames(hand, q["thumb_opp"], q["thumb_abd"], q["thumb_mcp"], q["thumb_ip"])
    for seg, length, r in zip(("metacarpal", "proximal", "distal"), hand.lengths["thumb"], hand.radii["thumb"]):
        out[f"thumb_{seg}"] = (K.point(frames[seg]), K.point(frames[seg], 0, 0, length - (r if seg == "distal" else 0)), r)
    return out


def palm_box(size: str) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """The back of the hand and palm under the deck, as a box in the deck frame."""
    hand = P.HANDS[size]
    top = P.PLATE_Y - P.PAD_T
    return ((hand.mcp["pinky"][0] - hand.radii["pinky"][0], hand.mcp["index"][0] + hand.radii["index"][0]),
            (top - hand.thickness, top), (hand.wrist_z, -4.0))  # fmt: skip
