"""The glove1-to-hand1 joint mapping, written out (docs/decisions.md A1).

hand1 (totalkinematics/hand1) has 18 joints; the glove reads 13 of the operator's. HAND1 repeats hand1's
joint table (its cad/parameters.py at 16d6330); tests/test_mapping.py checks it against a hand1 checkout
when one is beside this repo. MAP gives, for each hand1 joint, the operator joints that drive it.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from cad import kinematics as K
from cad import parameters as P

# hand1 joint: (code, lower limit, upper limit), degrees
HAND1 = {
    "index_mcp_abd": ("J01", -15.0, 15.0), "index_mcp_flex": ("J02", 0.0, 90.0), "index_pip_flex": ("J03", 0.0, 100.0),
    "middle_mcp_abd": ("J04", -10.0, 10.0), "middle_mcp_flex": ("J05", 0.0, 90.0), "middle_pip_flex": ("J06", 0.0, 100.0),
    "ring_mcp_abd": ("J07", -15.0, 15.0), "ring_mcp_flex": ("J08", 0.0, 90.0), "ring_pip_flex": ("J09", 0.0, 100.0),
    "pinky_mcp_abd": ("J10", -20.0, 20.0), "pinky_mcp_flex": ("J11", 0.0, 90.0), "pinky_pip_flex": ("J12", 0.0, 100.0),
    "thumb_cmc_rot": ("J13", 0.0, 90.0), "thumb_cmc_abd": ("J14", 0.0, 60.0), "thumb_mcp_flex": ("J15", 0.0, 80.0),
    "wrist_pitch": ("J16", -45.0, 45.0), "wrist_yaw": ("J17", -25.0, 25.0), "forearm_roll": ("J18", -90.0, 90.0),
}  # fmt: skip
HAND1_NAMES = tuple(HAND1)
HAND1_THUMB_IP_PER_MCP = 70.0 / 80.0  # hand1 couples its thumb IP to its MCP

# hand1 joint -> {operator joint: gain}. Both hands share sign conventions (abduction + is radial).
_THUMB_FLEX = 1.0 / (1.0 + HAND1_THUMB_IP_PER_MCP)  # the operator's MCP + IP flexion, shared out as hand1 will
MAP: dict[str, dict[str, float]] = {
    **{f"{f}_mcp_abd": {f"{f}_abd": 1.0} for f in P.FINGERS},
    **{f"{f}_mcp_flex": {f"{f}_mcp": 1.0} for f in P.FINGERS},
    **{f"{f}_pip_flex": {f"{f}_pip": 1.0} for f in P.FINGERS},
    # hand1's pinky has no glove finger: it copies the ring finger, abduction scaled to its own range
    "pinky_mcp_abd": {"ring_abd": 20.0 / 15.0}, "pinky_mcp_flex": {"ring_mcp": 1.0}, "pinky_pip_flex": {"ring_pip": 1.0},
    "thumb_cmc_rot": {"thumb_opp": 1.0}, "thumb_cmc_abd": {"thumb_abd": 1.0},
    "thumb_mcp_flex": {"thumb_mcp": _THUMB_FLEX, "thumb_ip": _THUMB_FLEX},
    # the glove does not read the wrist: these hold hand1's home until the wrist tracker drives them
    "wrist_pitch": {}, "wrist_yaw": {}, "forearm_roll": {},
}  # fmt: skip
COPIES = ("pinky_mcp_abd", "pinky_mcp_flex", "pinky_pip_flex")  # no operator joint of their own: no force feedback
MATRIX = np.array([[MAP[h].get(o, 0.0) for o in K.HAND_NAMES] for h in HAND1_NAMES])  # 18 x 13
FEEDBACK = np.array([[0.0 if h in COPIES else MAP[h].get(o, 0.0) for o in K.HAND_NAMES] for h in HAND1_NAMES])


def to_hand1(operator: Mapping[str, float]) -> dict[str, float]:
    """Operator joint angles (cad.kinematics names) -> hand1's 18 joint goals, inside hand1's limits."""
    raw = MATRIX @ np.array([operator[o] for o in K.HAND_NAMES])
    return {h: float(min(max(v, HAND1[h][1]), HAND1[h][2])) for h, v in zip(HAND1_NAMES, raw)}


def feedback_torques(hand1_load: Mapping[str, float], gain: float) -> dict[str, float]:
    """hand1 joint loads (N.m, + when the joint is held back from where it was sent) -> torque to put on the
    operator's joints (N.m, opposing the motion that loaded hand1). A load comes back on the joint that
    commanded it, weighted as the command was."""
    load = np.array([hand1_load.get(h, 0.0) for h in HAND1_NAMES])
    return dict(zip(K.HAND_NAMES, (-gain * (FEEDBACK.T @ load)).tolist()))


def servo_currents(hand: P.Hand, operator: Mapping[str, float], torque: Mapping[str, float]) -> list[float]:
    """Operator joint torques (N.m) -> the 13 servo currents (mA, joint order) that produce them at this pose.

    Virtual work through the linkage: torque on the hand = J^T (servo torque), J = d servo / d hand.
    """
    j = K.jacobian(hand, operator)
    servo_nm = np.linalg.solve(j.T, np.array([torque[o] for o in K.HAND_NAMES]))
    return [P.servo_current_ma(float(nm)) for nm in servo_nm]
