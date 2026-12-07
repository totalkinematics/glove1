"""Regression tests for the 2026-12-07 glove1 CAD/BOM/docs audit (GLOVE1-CAD-1..14, GLOVE1-FWA-14)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from cad import assembly as A
from cad import check
from cad import kinematics as K
from cad import parameters as P
from cad import parts

ROOT = Path(__file__).resolve().parents[1]


# --- GLOVE1-CAD-2: Strapped parts bore intrusion & own-digit adjacent phalanx clearance ---
@pytest.mark.parametrize("size", P.SIZES)
def test_strapped_parts_do_not_intrude_into_foam_bore(size):
    """GLOVE1-CAD-2: No strapped part may protrude inside its phalanx's foam-lined bore (r + SADDLE_PAD)."""
    hand = P.HANDS[size]

    r_finger = hand.radii["index"][1]
    bore_finger = parts.cyl_z(r_finger + P.SADDLE_PAD, -20.0, P.SADDLE_START + P.SADDLE_LEN + 5.0)
    assert parts.saddle(size).intersect(bore_finger).val().Volume() < 1e-6, f"saddle_{size} intrudes into foam bore"

    r_thumb = hand.radii["thumb"][0]
    bore_thumb = parts.cyl_z(r_thumb + P.SADDLE_PAD, -20.0, P.THUMB_SADDLE_START + P.THUMB_SADDLE_LEN + 20.0)
    assert parts.thumb_saddle(size).intersect(bore_thumb).val().Volume() < 1e-6, (
        f"thumb_saddle_{size} intrudes into foam bore"
    )

    r_distal = hand.radii["thumb"][2]
    bore_distal = parts.cyl_z(r_distal + P.SADDLE_PAD, -20.0, P.THUMB_TIP_TAB_Z[1] + 5.0)
    assert parts.thumb_ip_link(size).intersect(bore_distal).val().Volume() < 1e-6, (
        f"thumb_ip_link_{size} intrudes into foam bore"
    )


@pytest.mark.parametrize("size", P.SIZES)
def test_scene_bore_and_own_digit_adjacent_phalanx_clear(size):
    """GLOVE1-CAD-2: Scene catches bore intrusions and strapped parts clear adjacent phalanges of their own digit."""
    scene = check.Scene(size)
    assert scene.bore_intrusions() == []
    for f in P.FINGERS:
        for pip in (0.0, 25.0, 50.0, 75.0, 100.0):
            assert scene.self_digit_clashes({f"{f}_pip": pip}) == [], (size, f, pip)
    for mcp in (0.0, 30.0, 60.0):
        for ip in (0.0, 40.0, 80.0):
            assert scene.self_digit_clashes({"thumb_mcp": mcp, "thumb_ip": ip}) == [], (size, mcp, ip)


# --- GLOVE1-CAD-3: crank_ip 3.15 mm dowel bore & thumb_ip_link coupler gap ---
def test_crank_ip_and_all_running_dowel_joints_clear_pin():
    """GLOVE1-CAD-3: crank_ip and every running dowel pivot clear a PIN_D (3.0 mm) dowel with PIN_BORE (3.15 mm)."""
    all_p = parts.all_parts()
    crank_ip = all_p["crank_ip"][0]
    dowel = parts.cyl_x(P.PIN_D / 2, -10.0, 10.0, 0.0, P.THUMB_IP_CRANK)
    assert crank_ip.intersect(dowel).val().Volume() < 1e-6, "crank_ip interferes with 3.0 mm dowel"
    bore_probe = parts.cyl_x((P.PIN_BORE - 0.04) / 2, -10.0, 10.0, 0.0, P.THUMB_IP_CRANK)
    assert crank_ip.intersect(bore_probe).val().Volume() < 1e-6, "crank_ip bore smaller than PIN_BORE"
    oversize_probe = parts.cyl_x((P.PIN_BORE + 0.2) / 2, -10.0, 10.0, 0.0, P.THUMB_IP_CRANK)
    assert crank_ip.intersect(oversize_probe).val().Volume() > 0.1, "crank_ip boss missing around dowel bore"

    # Also verify finger arm running dowel bores
    coupler_tip = parts.polar(P.COUPLER_ARM, P.COUPLER_PHASE_DEG)
    running_pivots = [
        ("link1", all_p["link1"][0], [(0.0, 0.0), (0.0, P.LINK1)]),
        ("idler", all_p["idler"][0], [(0.0, 0.0), coupler_tip]),
        ("coupler", all_p["coupler"][0], [(0.0, 0.0), (0.0, P.LINK1)]),
        ("link2", all_p["link2"][0], [(0.0, 0.0), coupler_tip]),
    ]
    for size in P.SIZES:
        g = parts.thumb_ip(size)
        k = parts.polar(P.THUMB_IP_CRANK, g["crank0"])
        running_pivots.append((f"thumb_ip_coupler_{size}", all_p[f"thumb_ip_coupler_{size}"][0], [(0.0, 0.0), (0.0, g["length"])]))
        running_pivots.append((f"thumb_ip_link_{size}", all_p[f"thumb_ip_link_{size}"][0], [k]))
    for name, solid, centres in running_pivots:
        for y, z in centres:
            probe = parts.cyl_x(P.PIN_D / 2, -60.0, 60.0, y, z)
            assert solid.intersect(probe).val().Volume() < 1e-6, (name, y, z)


@pytest.mark.parametrize("size", P.SIZES)
def test_thumb_ip_link_matches_crank_outer_face_with_half_mm_coupler_gap(size):
    """GLOVE1-CAD-3: thumb_ip_link leaves a 0.50 mm gap to thumb_ip_coupler (matching crank_ip), not 1.00 mm."""
    g = parts.thumb_ip(size)
    coupler_inner_x = g["coupler_x"] + P.PLATE_LINK_T
    crank_outer_x = g["face"] - P.CRANK_T
    link_outer_x = g["crank_x"]
    assert crank_outer_x - coupler_inner_x == pytest.approx(0.5, abs=1e-6)
    assert link_outer_x - coupler_inner_x == pytest.approx(0.5, abs=1e-6)
    # Total span across coupler + gap + tip link fits a 6 mm dowel
    assert (link_outer_x + P.PLATE_LINK_T) - g["coupler_x"] <= 6.0 + 1e-6


# --- GLOVE1-CAD-6: arm_adapter gussets clear M6 flange bores & ISO 4762 socket heads ---
def test_arm_adapter_flange_bolts_and_socket_heads_are_clear():
    """GLOVE1-CAD-6: all four ISO 9409-1-50-4-M6 bores and Ø10 mm socket heads (plus entry) are 100% clear."""
    solid = parts.arm_adapter()
    zf = P.PLATE_Z[0] - 25.0
    cy = P.PLATE_Y + 2.0
    for k in range(4):
        fy, fx = parts.polar(P.ARM_FLANGE_PCD / 2, 45.0 + 90.0 * k)
        bore = parts.cyl_z(P.ARM_FLANGE_BOLT_D / 2, zf - 6.0, zf, fx, cy + fy)
        # ISO 4762 M6 socket head is Ø10.0 mm x 6 mm tall; require Ø10.5 mm clearance over full bolt insertion path
        head_entry = parts.cyl_z(5.25, zf + 0.01, zf + 24.0, fx, cy + fy)
        assert solid.intersect(bore).val().Volume() < 1e-6, f"M6 bore {k} blocked at ({fx:.2f}, {cy + fy:.2f})"
        assert solid.intersect(head_entry).val().Volume() < 1e-6, (
            f"M6 socket head/entry {k} blocked at ({fx:.2f}, {cy + fy:.2f})"
        )


def test_assembly_doc_resolves_execution_foam_and_m3x10_screw_stack():
    """GLOVE1-CAD-6: assembly.md must make deck foam removable and specify M3x10 screws for arm_adapter."""
    text = (ROOT / "docs" / "assembly.md").read_text()
    assert "removable hook-and-loop" in text
    assert "Remove the deck's 3 mm foam pad" in text
    assert "M3x10" in text

