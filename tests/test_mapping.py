"""The glove1-to-hand1 mapping (docs/spec.md, decisions A1): explicit, complete, inside hand1's limits, and
checked against hand1's own joint table when a hand1 checkout sits beside this repo."""

from __future__ import annotations

import importlib.util
import os
import random
from pathlib import Path

import numpy as np
import pytest

from app import mapping as M
from cad import kinematics as K
from cad import parameters as P
from tests.test_cad import random_pose

def find_hand1_repo(env, parent: Path) -> Path:
    """totalkinematics/hand1's checkout: $HAND1_REPO, else a sibling folder named hand1 or (the old name) tkhand."""
    if env.get("HAND1_REPO"):
        return Path(env["HAND1_REPO"])
    for name in ("hand1", "tkhand"):
        if (parent / name / "cad" / "parameters.py").exists():
            return parent / name
    return parent / "hand1"


HAND1_REPO = find_hand1_repo(os.environ, Path(__file__).resolve().parents[2])


def test_the_hand1_checkout_is_found_under_its_own_name_or_the_old_one(tmp_path):  # Neon review 2026-12-02, minor
    """The cross-repo tests below skipped whenever hand1 was cloned under its canonical name."""
    assert find_hand1_repo({}, tmp_path) == tmp_path / "hand1"  # nothing there: the skip names the canonical folder
    for name in ("tkhand", "hand1"):
        (tmp_path / name / "cad").mkdir(parents=True)
        (tmp_path / name / "cad" / "parameters.py").write_text("")
        assert find_hand1_repo({}, tmp_path) == tmp_path / name  # tkhand alone, then hand1 preferred
    assert find_hand1_repo({"HAND1_REPO": str(tmp_path / "elsewhere")}, tmp_path) == tmp_path / "elsewhere"


def test_every_hand1_joint_has_a_stated_source():
    assert len(M.HAND1) == 18 and [code for code, _, _ in M.HAND1.values()] == [f"J{i:02d}" for i in range(1, 19)]
    assert set(M.MAP) == set(M.HAND1)
    for sources in M.MAP.values():
        assert set(sources) <= set(K.HAND_NAMES)
    used = {o for sources in M.MAP.values() for o in sources}
    assert used == set(K.HAND_NAMES)  # all thirteen operator joints drive something
    assert {h for h, sources in M.MAP.items() if not sources} == {"wrist_pitch", "wrist_yaw", "forearm_roll"}


def test_fingers_map_joint_to_joint():
    q = K.full({"index_abd": 7.0, "index_mcp": 45.0, "index_pip": 60.0, "ring_abd": -9.0, "ring_mcp": 30.0, "ring_pip": 20.0})
    out = M.to_hand1(q)
    assert (out["index_mcp_abd"], out["index_mcp_flex"], out["index_pip_flex"]) == (7.0, 45.0, 60.0)
    assert (out["ring_mcp_abd"], out["ring_mcp_flex"], out["ring_pip_flex"]) == (-9.0, 30.0, 20.0)
    assert (out["middle_mcp_abd"], out["middle_mcp_flex"], out["middle_pip_flex"]) == (0.0, 0.0, 0.0)
    # hand1's pinky copies the ring finger; its abduction is scaled to the pinky's wider range
    assert (out["pinky_mcp_abd"], out["pinky_mcp_flex"], out["pinky_pip_flex"]) == (pytest.approx(-12.0), 30.0, 20.0)
    assert (out["wrist_pitch"], out["wrist_yaw"], out["forearm_roll"]) == (0.0, 0.0, 0.0)


def test_thumb_maps_four_joints_onto_hand1s_three():
    out = M.to_hand1(K.full({"thumb_opp": 50.0, "thumb_abd": 25.0, "thumb_mcp": 60.0, "thumb_ip": 80.0}))
    assert (out["thumb_cmc_rot"], out["thumb_cmc_abd"]) == (50.0, 25.0)
    # hand1 bends its IP 70/80 of its MCP: the operator's 140 deg of flexion becomes MCP 74.7 + IP 65.3
    assert out["thumb_mcp_flex"] * (1 + M.HAND1_THUMB_IP_PER_MCP) == pytest.approx(140.0)
    assert out["thumb_mcp_flex"] <= M.HAND1["thumb_mcp_flex"][2]


def test_goals_stay_inside_hand1s_limits_over_the_whole_operator_range():
    rng = random.Random(3)
    corners = [{k: rng.choice(K.HAND_RANGE[k]) for k in K.HAND_NAMES} for _ in range(200)]
    for q in [*corners, *(random_pose(rng) for _ in range(200))]:
        for name, value in M.to_hand1(q).items():
            assert M.HAND1[name][1] <= value <= M.HAND1[name][2], (name, value)
    assert M.to_hand1(K.full({"index_mcp": -10.0}))["index_mcp_flex"] == 0.0  # hyperextension is clamped: hand1 has none


def test_force_feedback_returns_to_the_joint_that_commanded_it():
    torque = M.feedback_torques({"index_mcp_flex": 0.2, "pinky_mcp_flex": 0.5, "wrist_pitch": 0.3}, gain=1.0)
    assert torque["index_mcp"] == pytest.approx(-0.2)  # opposes the flexion that met the load
    assert all(v == 0.0 for name, v in torque.items() if name != "index_mcp")  # copies and the wrist feed nothing back
    thumb = M.feedback_torques({"thumb_mcp_flex": 0.3}, gain=0.5)
    assert thumb["thumb_mcp"] == thumb["thumb_ip"] == pytest.approx(-0.5 * 0.3 / 1.875)


@pytest.mark.parametrize("size", P.SIZES)
def test_servo_currents_produce_the_asked_joint_torque(size):
    """Through the linkage and back: the servo torques the bridge computes, seen from the hand, are the request."""
    hand, rng = P.HANDS[size], random.Random(5)
    for _ in range(20):
        q = random_pose(rng)
        want = {name: rng.uniform(-0.05, 0.05) for name in K.HAND_NAMES}
        servo_nm = np.array([P.servo_torque_nm(ma) for ma in M.servo_currents(hand, q, want)])
        got = K.jacobian(hand, q).T @ servo_nm
        assert got == pytest.approx([want[n] for n in K.HAND_NAMES], abs=1e-6)


def hand1_parameters():
    params = HAND1_REPO / "cad" / "parameters.py"
    if not params.exists():
        pytest.skip(f"no hand1 checkout at {HAND1_REPO}")
    spec = importlib.util.spec_from_file_location("hand1_parameters", params)
    hand1 = importlib.util.module_from_spec(spec)
    import sys

    sys.modules["hand1_parameters"] = hand1  # dataclasses look the module up while it loads
    spec.loader.exec_module(hand1)
    return hand1


def test_hand1_as_built_gives_no_force_feedback_and_the_documents_say_so():
    """hand1's Q estimate chases its slewed target faster than the target moves on every joint the glove
    drives, so the two halves of Q are equal there and Hand1.loads() is zero (decisions A3)."""
    hand1 = hand1_parameters()
    driven = {h for h, gains in M.MAP.items() if gains}
    assert len(driven) == 15 and all(hand1.SERVO_SPEED_DEG_PER_S[j.servo] / j.ratio >= hand1.SLEW_DEG_PER_S for j in hand1.JOINTS if j.name in driven)
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    assert "no force feedback from hand1" in readme


def test_hand1_table_matches_the_hand1_checkout():
    hand1 = hand1_parameters()
    # Order-sensitive check: P's angles are positional in hand1's joint order (CROSS-07).
    assert [(j.name, (j.code, j.lo, j.hi)) for j in hand1.JOINTS] == list(M.HAND1.items())
    assert all(j.home == 0.0 for j in hand1.JOINTS)
    assert hand1.THUMB_IP_RATIO == M.HAND1_THUMB_IP_PER_MCP
    from app.teleop import (
        HAND1_EST_DEG_PER_S,
        HAND1_LINE_MAX_LEN,
        HAND1_PERIOD_MS,
        HAND1_RAIL_LOW_PERIODS,
        HAND1_RAIL_MIN_V,
        HAND1_SERIAL_BAUD,
        HAND1_SLEW_DEG_PER_S,
        HAND1_SYNC_TAG_MAX_LEN,
        HAND1_TIMEOUT_MS,
    )

    assert HAND1_EST_DEG_PER_S == {j.name: round(hand1.SERVO_SPEED_DEG_PER_S[j.servo] / j.ratio, 1) for j in hand1.JOINTS}
    assert hand1.SLEW_DEG_PER_S == HAND1_SLEW_DEG_PER_S
    assert hand1.COMMAND_TIMEOUT_MS == HAND1_TIMEOUT_MS
    assert hand1.CONTROL_PERIOD_MS == HAND1_PERIOD_MS
    assert hand1.SERIAL_BAUD == HAND1_SERIAL_BAUD
    assert hand1.RAIL_MIN_V == HAND1_RAIL_MIN_V
    assert hand1.RAIL_LOW_PERIODS == HAND1_RAIL_LOW_PERIODS
    assert hand1.LINE_MAX_LEN == HAND1_LINE_MAX_LEN
    import re

    controller_h = (HAND1_REPO / "firmware" / "src" / "controller.h").read_text()
    m = re.search(r"SYNC_TAG_MAX_LEN\s*=\s*(\d+)\s*;", controller_h)
    assert m is not None, "SYNC_TAG_MAX_LEN missing from hand1 controller.h"
    assert int(m.group(1)) == HAND1_SYNC_TAG_MAX_LEN
