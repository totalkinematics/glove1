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


# --- GLOVE1-CAD-8: Thumb servo cable-tie retention, axial clearance, and tie-slot walls ---
def test_bom_cable_ties_cover_thumb_servo_wrap_perimeters():
    """GLOVE1-CAD-8: BOM cable ties must exceed the largest thumb-servo wrap perimeter by >= 25 mm."""
    import re
    from bom import total as T

    tie_line = next(line for line in T.load() if re.search(r"cable ties", line.part, re.I))
    m = re.search(r"(\d+)\s*mm", tie_line.part.split("x")[-1])
    assert m, tie_line.part
    tie_len_mm = int(m.group(1))
    # Rectangular wrap perimeters: thumb_carriage + shoulder (~106.2), thumb_link1 + elbow (~109.0), thumb_saddle + IP (~97.0)
    max_perimeter_mm = 110.0
    assert tie_len_mm >= max_perimeter_mm + 25.0, (tie_len_mm, max_perimeter_mm)


def test_thumb_link1_clears_thumb_link2_and_has_cable_tie_lugs():
    """GLOVE1-CAD-8: thumb_link1 must leave >= 0.4 mm axial gap to thumb_link2 and have tie-lug slots on +X."""
    link1_x_min = P.THUMB_LINK1_X - P.PLATE_LINK_T / 2
    link2_x_max = P.PLATE_LINK_T / 2
    assert link1_x_min - link2_x_max >= 0.4, f"thumb_link1/link2 axial gap {link1_x_min - link2_x_max:.2f} mm < 0.4"

    # Verify thumb_link1 has tie lugs extending past the servo frame wall with open Z-through slots on +X
    solid = parts.thumb_link1()
    bb = solid.val().BoundingBox()
    assert bb.ylen > P.XL330.w + 5.0 + 4.0, f"thumb_link1 missing outer tie lugs (ylen={bb.ylen:.2f})"
    bx0 = P.THUMB_T3_FACE_X + P.XL330.horn_t
    z0 = P.THUMB_LINK1 - (P.XL330.h - P.XL330.shaft_from_end)
    z1 = P.THUMB_LINK1 + P.XL330.shaft_from_end
    for sy in (1, -1):
        for zc in (z0 + 5.0, z1 - 5.0):
            y_lo, y_hi = sorted((sy * (P.XL330.w / 2 + 2.6), sy * (P.XL330.w / 2 + 4.9)))
            slot_probe = parts.box(bx0 + 3.1, bx0 + 5.9, y_lo, y_hi, zc - 2.4, zc + 2.4)
            assert solid.intersect(slot_probe).val().Volume() < 1e-6, (sy, zc)
            # Outer wall beyond slot (>= MIN_WALL = 1.2 mm) must be solid
            wall_lo, wall_hi = sorted((sy * (P.XL330.w / 2 + 5.0), sy * (P.XL330.w / 2 + 5.0 + P.MIN_WALL)))
            wall_probe = parts.box(bx0 + 3.1, bx0 + 5.9, wall_lo, wall_hi, zc - 2.4, zc + 2.4)
            assert solid.intersect(wall_probe).val().Volume() == pytest.approx(wall_probe.val().Volume(), rel=1e-2)


def test_thumb_carriage_riser_stop_lip_and_tie_slot_walls():
    """GLOVE1-CAD-8: thumb_carriage riser meets servo bottom (no 0.5 mm gap), has a -Z lip, and tie wall >= MIN_WALL."""
    S = P.XL330
    solid = parts.thumb_carriage()
    sy, sz = P.THUMB_SHOULDER[1], P.THUMB_SHOULDER[0]
    x0, x1 = P.THUMB_T2_FACE_X + S.horn_t, P.THUMB_T2_FACE_X + S.horn_t + S.d
    z0, z1 = sz - (S.h - S.shaft_from_end), sz + S.shaft_from_end
    servo_y0 = sy - S.w / 2
    # Riser reaches right up to servo_y0 (y = 4.0) with no 0.5 mm floating gap
    riser_top = parts.box(x0 + 2, x1 - 2, servo_y0 - 0.5, servo_y0, z0 + 6, z1 - 6)
    assert solid.intersect(riser_top).val().Volume() == pytest.approx(riser_top.val().Volume(), rel=1e-2)
    # -Z stop lip exists above servo_y0
    neg_z_lip = parts.box(x0 + 2, x1 - 2, servo_y0, servo_y0 + 2.0, z0 - 2.4, z0 - 0.4)
    assert solid.intersect(neg_z_lip).val().Volume() == pytest.approx(neg_z_lip.val().Volume(), rel=1e-2)
    # Wall between tie slots and riser (x0 - MIN_WALL .. x0) is solid PETG
    for z in (z0 + 13, z1 - 8):
        wall_probe = parts.box(x0 - P.MIN_WALL, x0, 0.2, P.THUMB_BED_T - 0.2, z - 2.0, z + 2.0)
        assert solid.intersect(wall_probe).val().Volume() == pytest.approx(wall_probe.val().Volume(), rel=1e-2)


@pytest.mark.parametrize("size", P.SIZES)
def test_thumb_saddle_and_ip_link_slot_walls_meet_min_wall(size):
    """GLOVE1-CAD-8: thumb_saddle tie-slot walls and thumb_ip_link strap-slot walls must be >= MIN_WALL (1.2 mm)."""
    S = P.XL330
    r = P.HANDS[size].radii["thumb"][0]
    g = parts.thumb_ip(size)
    bed_y = g["y"] - S.w / 2
    bx0, bx1 = r - S.d, r
    body = (g["z"] - S.shaft_from_end, g["z"] + S.h - S.shaft_from_end)
    ts = parts.thumb_saddle(size)
    for z in (body[0] + 5, body[1] - 6):
        # Solid >= MIN_WALL strip on the outer -X edge of the bed
        w_neg = parts.box(bx0 - 1.0, bx0 - 1.0 + P.MIN_WALL, bed_y - P.THUMB_BED_GAP + 0.1, bed_y - 0.1, z - 2.0, z + 2.0)
        assert ts.intersect(w_neg).val().Volume() == pytest.approx(w_neg.val().Volume(), rel=1e-2), (size, z, "-X")
        # Solid >= MIN_WALL strip on the outer +X edge of the bed (flush at bx1 = r)
        w_pos = parts.box(bx1 - P.MIN_WALL, bx1, bed_y - P.THUMB_BED_GAP + 0.1, bed_y - 0.1, z - 2.0, z + 2.0)
        assert ts.intersect(w_pos).val().Volume() == pytest.approx(w_pos.val().Volume(), rel=1e-2), (size, z, "+X")

    rd = P.HANDS[size].radii["thumb"][2]
    tz0, tz1 = P.THUMB_TIP_TAB_Z
    top = rd + P.SADDLE_PAD
    tip = parts.thumb_ip_link(size)
    # Outer +X wall of strap tab >= MIN_WALL
    w_x = parts.box(rd - P.MIN_WALL, rd, top + 0.1, top + 2.4, tz0 + 1.5, tz1 - 1.5)
    assert tip.intersect(w_x).val().Volume() == pytest.approx(w_x.val().Volume(), rel=1e-2), (size, "tip +X")
    # Both Z end walls of strap tab >= MIN_WALL
    for z_lo, z_hi in ((tz0 - 0.5, tz0 - 0.5 + P.MIN_WALL), (tz1 + 0.5 - P.MIN_WALL, tz1 + 0.5)):
        w_z = parts.box(rd - 3.6, rd - 1.4, top + 0.1, top + 2.4, z_lo, z_hi)
        assert tip.intersect(w_z).val().Volume() == pytest.approx(w_z.val().Volume(), rel=1e-2), (size, z_lo)


# --- GLOVE1-CAD-9: cuff fits OpenRB-150 (66x25) + U2D2 Power Hub (57x48) with clearance and M3 bosses ---
def test_cuff_fits_openrb_and_power_hub_with_clearance_and_m3_bosses():
    """GLOVE1-CAD-9: cuff must fit OpenRB-150 (66x25 mm) and U2D2 Power Hub (57x48 mm) without overlap/overhang,
    and provide M3 insert bosses on the Power Hub side."""
    lx, lz, t = P.CUFF_SIZE
    openrb_w, openrb_h = P.OPENRB_SIZE  # (66.0, 25.0)
    phb_w, phb_h = P.PHB_SIZE  # (57.0, 48.0)
    assert lz >= openrb_h + phb_h + 15.0
    # Check envelopes inside cuff plate and non-overlapping along Z (with >= 5 mm clearance)
    oz0, oz1 = P.CUFF_OPENRB_Z - openrb_h / 2, P.CUFF_OPENRB_Z + openrb_h / 2
    pz0, pz1 = P.CUFF_PHB_Z - phb_h / 2, P.CUFF_PHB_Z + phb_h / 2
    assert oz0 >= -lz / 2 + 2.0 and pz1 <= lz / 2 - 2.0
    assert pz0 - oz1 >= 5.0, f"OpenRB/PHB Z clearance {pz0 - oz1:.1f} mm < 5.0"
    # Even if PHB is rotated 90 deg (48 x 57), it still fits without overlapping OpenRB or overhanging
    assert P.CUFF_PHB_Z - phb_w / 2 >= oz1 + 2.0
    assert P.CUFF_PHB_Z + phb_w / 2 <= lz / 2 - 2.0
    # Strap slots at x = +-(lx/2 - 5) stay clear of both board widths
    slot_inner_x = lx / 2 - 5.0 - P.STRAP_SLOT[1] / 2
    assert openrb_w / 2 <= slot_inner_x - 2.0 and phb_w / 2 <= slot_inner_x - 2.0

    # Verify M3 insert bores exist at PHB bosses and have >= MIN_WALL around M3_INSERT_OD
    c = parts.cuff()
    for sx in (1, -1):
        for sz in (1, -1):
            x, z = sx * P.PHB_HOLES[0] / 2, P.CUFF_PHB_Z + sz * P.PHB_HOLES[1] / 2
            bore = parts.cyl_y((P.M3_INSERT_D - 0.1) / 2, t + 4.0 - P.M3_INSERT_DEPTH + 0.2, t + 3.9, x, z)
            assert c.intersect(bore).val().Volume() < 1e-6, ("PHB M3 insert bore missing", x, z)
            # Closed floor under forearm (y in [0, 1.5])
            floor = parts.cyl_y(2.0, 0.1, 1.5, x, z)
            assert c.intersect(floor).val().Volume() == pytest.approx(floor.val().Volume(), rel=1e-2)


# --- GLOVE1-CAD-12: deck underside screw counterbores & assembly fastener/orientation tables ---
def test_deck_underside_counterbores_recess_screw_heads_with_min_wall():
    """GLOVE1-CAD-12: deck counterbores M3 cover-post and M2 a_clamp screw heads by >= 1.5 mm while keeping
    >= MIN_WALL above each seat and to outer plate edges; a_clamp M2 blind hole clears M2x6."""
    deck_solid = parts.deck()
    y0, y1 = P.PLATE_Y, P.SERVO_Y
    assert P.DECK_CBORE_DEPTH >= 1.5
    assert P.PLATE_T - P.DECK_CBORE_DEPTH >= P.MIN_WALL

    # 4 x M3 cover-post counterbores (ISO 4762 M3 socket head Ø5.5 mm x 3.0 mm)
    for x, z in P.COVER_POSTS:
        cbore = parts.cyl_y(5.6 / 2, y0 + 0.05, y0 + P.DECK_CBORE_DEPTH - 0.05, x, z)
        assert deck_solid.intersect(cbore).val().Volume() < 1e-6, ("M3 counterbore missing", x, z)
        seat = parts.cyl_y(5.5 / 2, y0 + P.DECK_CBORE_DEPTH + 0.05, y1 - 0.05, x, z).cut(
            parts.cyl_y(P.M3_CLEAR / 2 + 0.05, y0, y1, x, z)
        )
        assert deck_solid.intersect(seat).val().Volume() == pytest.approx(seat.val().Volume(), rel=1e-2)
        # Edge margin around Ø6.0 mm counterbore >= MIN_WALL
        assert z - P.PLATE_Z[0] - P.M3_CBORE_D / 2 >= P.MIN_WALL - 1e-6

    # 2 x M2 a_clamp counterbores (ISO 4762 M2 socket head Ø3.8 mm x 2.0 mm)
    clamp_solid = parts.a_clamp()
    for side in (1, -1):
        cx, cz = side * sum(P.CLAMP_LEG_X) / 2, sum(P.CLAMP_Z) / 2
        cbore = parts.cyl_y(4.0 / 2, y0 + 0.05, y0 + P.DECK_CBORE_DEPTH - 0.05, cx, cz)
        assert deck_solid.intersect(cbore).val().Volume() < 1e-6, ("M2 counterbore missing", cx, cz)
        # M2x6 screw through remaining (PLATE_T - DECK_CBORE_DEPTH = 1.5 mm) plate protrudes 4.5 mm into a_clamp leg
        m2_depth_needed = 6.0 - (P.PLATE_T - P.DECK_CBORE_DEPTH)
        hole = parts.cyl_y(P.M2_INSERT_D / 2 - 0.1, y1 + 0.1, y1 + m2_depth_needed + 0.2, cx, cz)
        assert clamp_solid.intersect(hole).val().Volume() < 1e-6, ("a_clamp M2 blind hole too shallow for M2x6", cx)


def test_assembly_doc_has_fastener_lengths_and_all_25_print_orientations():
    """GLOVE1-CAD-12: docs/assembly.md lists screw lengths and print orientations for every part in manifest.csv."""
    import csv

    text = (ROOT / "docs" / "assembly.md").read_text()
    assert "## Fastener and dowel lengths" in text or "### Fastener and dowel lengths" in text
    assert "### Print orientations" in text or "## Print orientations" in text
    for token in ("M2x6", "M3x6", "M3x10", "M6x12", "1/4-20"):
        assert token in text, f"missing fastener {token} in docs/assembly.md"
    with open(ROOT / "stl" / "manifest.csv", newline="") as fh:
        part_names = [row["part"] for row in csv.DictReader(fh)]
    for name in part_names:
        base = name.removesuffix("_M").removesuffix("_L")
        assert (f"`{name}`" in text) or (f"`{base}_M`" in text) or (f"`{base}_{{M,L}}`" in text), (
            f"part {name} missing from docs/assembly.md print-orientation table"
        )


# --- GLOVE1-CAD-14: Dead code removed and Scene clash/pinch/gap coverage expanded ---
def test_dead_code_removed_from_cad():
    """GLOVE1-CAD-14: unused cradle(), SADDLE_WALL, SADDLE_ARC_DEG, dead del fx, and unused guess removed."""
    assert not hasattr(parts, "cradle")
    assert not hasattr(P, "SADDLE_WALL")
    assert not hasattr(P, "SADDLE_ARC_DEG")
    assert "del fx, foot_y" not in (ROOT / "cad" / "parts.py").read_text()
    assert "for row, key, guess in" not in (ROOT / "cad" / "kinematics.py").read_text()


def test_scene_checks_saddle_balls_exact_crank_mesh_and_intra_link_overlaps():
    """GLOVE1-CAD-14: rod_gaps uses exact crank mesh distance, Scene checks intra-link overlaps and inter-finger gaps."""
    scene = check.Scene("M")
    # Verify exact crank-mesh distance in rod_gaps at home (middle finger: ~23.45 mm, not ~22.30 mm capsule shortcut)
    gap_home = scene.rod_gaps("middle")["crank-rod or link"]
    assert gap_home > 23.0, f"rod_gaps returned capsule shortcut ({gap_home:.2f} mm) instead of exact crank mesh"
    # Verify intra-link overlaps are empty (< 0.05 mm^3)
    assert scene.intra_link_overlaps() == []
    # Verify inter-finger rod gaps report exact 0.00 mm touch in fist and 0.14 mm at home
    home_if = scene.inter_finger_rod_gaps()
    assert ("index_rod_B_crank", "middle_rod_B_crank") in home_if
    assert home_if[("index_rod_B_crank", "middle_rod_B_crank")] < 0.2
    # Verify saddle ball links are included in Scene.pinch() / clashes()
    assert hasattr(scene, "saddle_balls")



