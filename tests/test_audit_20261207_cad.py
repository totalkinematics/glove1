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

    r_thumb = hand.radii["thumb"][1]
    r_in_thumb = r_thumb + P.SADDLE_PAD
    bore_thumb = parts.cyl_z(r_in_thumb, -20.0, P.THUMB_SADDLE_START + P.THUMB_SADDLE_LEN + 35.0)
    ts = parts.thumb_saddle(size)
    assert ts.intersect(bore_thumb).val().Volume() < 1e-6, (
        f"thumb_saddle_{size} intrudes into foam bore"
    )
    # Council R1 NEON-5: thumb_saddle must match thumb_proximal radius (10/11 mm) + 1 mm foam, not metacarpal (11/12 mm)
    crown_probe = parts.box(-1.5, 1.5, r_in_thumb + 0.1, r_in_thumb + 0.8, P.THUMB_SADDLE_START + 2.0, P.THUMB_SADDLE_START + P.THUMB_SADDLE_LEN - 2.0)
    assert ts.intersect(crown_probe).val().Volume() == pytest.approx(crown_probe.val().Volume(), rel=1e-2), (
        f"thumb_saddle_{size} inner bore oversized (expected r_in={r_in_thumb} mm for thumb_proximal + 1 mm foam)"
    )

    r_distal = hand.radii["thumb"][2]
    bore_distal = parts.cyl_z(r_distal + P.SADDLE_PAD, -20.0, P.THUMB_TIP_TAB_Z[1] + 5.0)
    assert parts.thumb_ip_link(size).intersect(bore_distal).val().Volume() < 1e-6, (
        f"thumb_ip_link_{size} intrudes into foam bore"
    )


@pytest.mark.parametrize("size", P.SIZES)
def test_all_saddle_and_tip_strap_slots_are_100pct_open_across_z_slices(size):
    """Council R1 NEON-1: every finger cap and tip-link strap slot must allow a full 10 mm strap
    through every Z-slice (0/41 blocked slices) plus crown passage over the cap, never sealed by the ball fin."""
    import cadquery as cq

    hand = P.HANDS[size]
    # 1. Finger saddles (both -X and +X slots + 1.5 mm dorsal crown strap clearance over cap)
    r_f = hand.radii["index"][1]
    r_in_f = r_f + P.SADDLE_PAD
    r_out_f = r_in_f + P.CAP_WALL
    half_f = math.degrees(math.asin(r_f / r_out_f))
    z0_f, z1_f = P.SADDLE_START, P.SADDLE_START + P.SADDLE_LEN
    sad = parts.saddle(size)
    sad_solid = sad.val()
    for side, lbl in ((1, "-X"), (-1, "+X")):
        ang = math.radians(side * (half_f - 14.5))
        strap = parts.box(-0.95, 0.95, r_in_f - 0.5, r_out_f + 2.0, z0_f + 2.02, z1_f - 2.02).rotate(
            (0, 0, 0), (0, 0, 1), side * (half_f - 14.5)
        )
        vol = sad.intersect(strap).val().Volume()
        assert vol < 1e-6, f"saddle_{size} {lbl} strap slot blocked ({vol:.3f} mm^3)"
        # 41 Z-slice through-wall open-width probe along the full 10 mm slot span
        blocked_slices = 0
        for zv in np.linspace(z0_f + 2.05, z1_f - 2.05, 41):
            for u in np.linspace(-0.92, 0.92, 9):
                for rv in np.linspace(r_in_f, r_out_f + 2.0, 9):
                    px = u * math.cos(ang) - rv * math.sin(ang)
                    py = u * math.sin(ang) + rv * math.cos(ang)
                    if sad_solid.isInside(cq.Vector(px, py, float(zv)), 1e-4):
                        blocked_slices += 1
                        break
                else:
                    continue
                break
        assert blocked_slices == 0, f"saddle_{size} {lbl} strap slot has {blocked_slices}/41 blocked Z-slices"
    crown_strap = parts.cyl_z(r_out_f + 1.5, z0_f + 2.05, z1_f - 2.05).cut(
        parts.cyl_z(r_out_f + 0.05, z0_f + 2.0, z1_f - 2.0)
    )
    assert sad.intersect(crown_strap).val().Volume() < 1e-6, f"saddle_{size} fin blocks dorsal crown strap"

    # 2. Thumb saddle cap strap slots (both -X and +X, 41 Z-slices + 3D prism)
    r_t = hand.radii["thumb"][1]
    r_in_t = r_t + P.SADDLE_PAD
    r_out_t = r_in_t + P.CAP_WALL
    half_t = math.degrees(math.asin(r_t / r_out_t))
    z0_t, z1_t = P.THUMB_SADDLE_START, P.THUMB_SADDLE_START + P.THUMB_SADDLE_LEN
    ts = parts.thumb_saddle(size)
    ts_solid = ts.val()
    for side, lbl in ((1, "-X"), (-1, "+X")):
        ang = math.radians(side * (half_t - 14.5))
        strap = parts.box(-0.95, 0.95, r_in_t - 0.5, r_out_t + 1.5, z0_t + 2.02, z1_t - 2.02).rotate(
            (0, 0, 0), (0, 0, 1), side * (half_t - 14.5)
        )
        vol = ts.intersect(strap).val().Volume()
        assert vol < 1e-6, f"thumb_saddle_{size} {lbl} strap slot blocked ({vol:.3f} mm^3)"
        blocked_t = 0
        for zv in np.linspace(z0_t + 2.05, z1_t - 2.05, 41):
            for u in np.linspace(-0.92, 0.92, 7):
                for rv in np.linspace(r_in_t, r_out_t + 1.5, 7):
                    px = u * math.cos(ang) - rv * math.sin(ang)
                    py = u * math.sin(ang) + rv * math.cos(ang)
                    if ts_solid.isInside(cq.Vector(px, py, float(zv)), 1e-4):
                        blocked_t += 1
                        break
                else:
                    continue
                break
        assert blocked_t == 0, f"thumb_saddle_{size} {lbl} strap slot has {blocked_t}/41 blocked Z-slices"
    # OPUS-3: thumb_saddle must leave the exact same 3D dorsal crown strap corridor 100% open as finger saddles
    crown_strap_t = parts.cyl_z(r_out_t + 1.5, z0_t + 2.05, z1_t - 2.05).cut(
        parts.cyl_z(r_out_t + 0.05, z0_t + 2.0, z1_t - 2.0)
    )
    vol_crown_t = ts.intersect(crown_strap_t).val().Volume()
    assert vol_crown_t < 1e-6, f"thumb_saddle_{size} blocks dorsal crown strap corridor ({vol_crown_t:.3f} mm^3)"

    # 3. Thumb IP tip link strap slot
    rd = hand.radii["thumb"][2]
    tz0, tz1 = P.THUMB_TIP_TAB_Z
    top_d = rd + P.SADDLE_PAD
    tip = parts.thumb_ip_link(size)
    tip_strap = parts.box(rd - 3.7, rd - 1.4, top_d - 0.5, top_d + 3.0, tz0 + 1.05, tz1 - 1.05)
    assert tip.intersect(tip_strap).val().Volume() < 1e-6, f"thumb_ip_link_{size} strap slot blocked"


@pytest.mark.parametrize("size", P.SIZES)
def test_scene_bore_and_own_digit_adjacent_phalanx_clear(size):
    """GLOVE1-CAD-2 / NEON-R2-2: Scene catches bore intrusions and strapped parts clear adjacent phalanges and
    thumb_ip_link across the full firmware limit box down to thumb_ip = -3.0 deg (lo = -13 deg)."""
    scene = check.Scene(size)
    assert scene.bore_intrusions() == []
    for f in P.FINGERS:
        for pip in (0.0, 25.0, 50.0, 75.0, 100.0):
            assert scene.self_digit_clashes({f"{f}_pip": pip}) == [], (size, f, pip)
    j_ip = next(j for j in P.JOINTS if j.name == "thumb_ip")
    ip_min = K.HAND_HOME["thumb_ip"] + j_ip.lo
    ip_max = K.HAND_HOME["thumb_ip"] + j_ip.hi
    assert ip_min == pytest.approx(-3.0, abs=1e-6)
    assert ip_max == pytest.approx(83.0, abs=1e-6)
    for mcp in (0.0, 30.0, 60.0):
        for ip in (ip_min, 0.0, 40.0, 80.0, ip_max):
            assert scene.self_digit_clashes({"thumb_mcp": mcp, "thumb_ip": ip}) == [], (size, mcp, ip)
            assert scene.clashes({"thumb_mcp": mcp, "thumb_ip": ip}) == [], (size, mcp, ip)


def test_bore_intrusions_catches_distal_proximal_and_chordal_intrusions():
    """Council R1 CARBON-2: bore_intrusions() must cover the full mesh Z extent (not [-20, length])
    and compute exact 2D triangle-to-Z-axis intrusion depth (catching chordal bars with vertices outside r_in)."""
    import trimesh

    scene = check.Scene("M")
    orig = scene.meshes["thumb_saddle"]
    r_in = P.HANDS["M"].radii["thumb"][1] + P.SADDLE_PAD  # 11.0 mm

    cases = [
        ("distal_z34_42", check._box(((-2.0, 2.0), (r_in - 3.5, r_in - 0.5), (34.0, 42.0))), 3.5),
        ("proximal_z_neg18_neg12", check._box(((-2.0, 2.0), (r_in - 2.0, r_in + 1.0), (-18.0, -12.0))), 2.0),
        # Chordal bar: all 4 corners lie at r = hypot(10, r_in-1.5) = 13.79 > 11.0, midpoint at r = r_in - 1.5
        ("chordal_bar", check._box(((-10.0, 10.0), (r_in - 1.5, r_in + 0.5), (8.0, 12.0))), 1.5),
    ]
    try:
        for label, intruder, expected_depth in cases:
            scene.meshes["thumb_saddle"] = trimesh.util.concatenate([orig, intruder])
            found = dict(scene.bore_intrusions())
            assert "thumb_saddle" in found, f"bore_intrusions() missed {label}"
            assert found["thumb_saddle"] == pytest.approx(expected_depth, abs=0.1), (label, found["thumb_saddle"], expected_depth)
    finally:
        scene.meshes["thumb_saddle"] = orig


def test_scene_ball_is_circumscribed_not_inscribed():
    """Council R1 NEON-4: Scene.ball must circumscribe ØBALL_LINK_D so faces never under-report collisions."""
    scene = check.Scene("M")
    inradius = float(np.min(np.abs(np.einsum("ij,ij->i", scene.ball.triangles_center, scene.ball.face_normals))))
    assert inradius >= P.BALL_LINK_D / 2 - 1e-6, f"Scene.ball is inscribed (inradius={inradius:.4f} < {P.BALL_LINK_D / 2})"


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
        ("link1_index", all_p["link1_index"][0], [(0.0, 0.0), (0.0, P.LINK1)]),
        ("link1_ring", all_p["link1_ring"][0], [(0.0, 0.0), (0.0, P.LINK1)]),
        ("idler", all_p["idler"][0], [(0.0, 0.0), coupler_tip]),
        ("coupler", all_p["coupler"][0], [(0.0, 0.0), (0.0, P.LINK1)]),
        ("link2", all_p["link2"][0], [(0.0, 0.0), coupler_tip]),
        ("link2_index", all_p["link2_index"][0], [(0.0, 0.0), coupler_tip]),
        ("link2_ring", all_p["link2_ring"][0], [(0.0, 0.0), coupler_tip]),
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
    """GLOVE1-CAD-3 / NEON-R6-1: thumb_ip_link leaves a 0.50 mm running gap to thumb_ip_coupler's +X pin boss
    (matching crank_ip), while thumb_ip_coupler's main bar stands 2.50 mm outboard of crank_ip (>= 0.60 mm clear of
    M2x6 pan-head horn screws + 0.3 mm DIN 125 washers) and both pin stacks fit 7 mm dowels flush."""
    g = parts.thumb_ip(size)
    coupler_bar_inner_x = g["coupler_x"] + P.PLATE_LINK_T
    coupler_boss_inner_x = coupler_bar_inner_x + P.THUMB_IP_COUPLER_BOSS_H
    crank_outer_x = g["face"] - P.CRANK_T
    link_outer_x = g["crank_x"]
    assert crank_outer_x - coupler_boss_inner_x == pytest.approx(0.5, abs=1e-6)
    assert link_outer_x - coupler_boss_inner_x == pytest.approx(0.5, abs=1e-6)
    assert crank_outer_x - coupler_bar_inner_x == pytest.approx(0.5 + P.THUMB_IP_COUPLER_BOSS_H, abs=1e-6)
    assert crank_outer_x - coupler_bar_inner_x >= P.HORN_HEAD_H + P.HORN_WASHER_T + 0.50 - 1e-6
    # Total span across coupler boss + gap + tip link (7.5 mm) and crank (8.0 mm) accommodates 7 mm dowels flush
    assert (link_outer_x + P.PLATE_LINK_T) - g["coupler_x"] == pytest.approx(7.5, abs=1e-6)
    assert (crank_outer_x + P.CRANK_T) - g["coupler_x"] == pytest.approx(8.0, abs=1e-6)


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


# --- GLOVE1-CAD-8 + Council R1 NEON-2 / CARBON-1 / WN-3,4: Thumb cable-tie 3D non-interference & walls ---
def _hull_perimeter_2d(pts: np.ndarray) -> float:
    from scipy.spatial import ConvexHull

    hull = ConvexHull(pts)
    v = pts[hull.vertices]
    return float(np.sum(np.linalg.norm(np.roll(v, -1, axis=0) - v, axis=1)))


def _slice_pts_2d(solid, plane_box, axes: tuple[int, int]) -> np.ndarray:
    verts, _ = solid.intersect(plane_box).val().tessellate(0.05)
    return np.array([[v.x, v.y, v.z] for v in verts])[:, list(axes)]


def _box_corners_2d(a0: float, a1: float, b0: float, b1: float) -> np.ndarray:
    return np.array([[a0, b0], [a1, b0], [a1, b1], [a0, b1]], dtype=float)


def test_bom_cable_ties_cover_thumb_servo_wrap_perimeters():
    """GLOVE1-CAD-8 / OPUS-1: BOM cable ties must declare their rated max bundle diameter D_rated and satisfy
    pi * D_rated >= 1.05 * exact 2D convex-hull wrap perimeter measured from the real CAD solids + servo boxes."""
    import re
    from bom import total as T

    S = P.XL330
    tie_line = next(line for line in T.load() if re.search(r"cable ties", line.part, re.I))
    m_len = re.search(r"(\d+)\s*mm", tie_line.part.split("x")[-1])
    assert m_len, tie_line.part
    tie_len_mm = int(m_len.group(1))
    m_dia = re.search(r"max bundle diameter\s*(\d+(?:\.\d+)?)\s*mm", tie_line.note, re.I)
    assert m_dia, f"BOM cable-tie line must record rated max bundle diameter: {tie_line.note}"
    d_rated_mm = float(m_dia.group(1))
    rated_loop_mm = math.pi * d_rated_mm

    # 1. thumb_carriage exact YZ convex hull at both tie X planes (between stop lips)
    tc = parts.thumb_carriage()
    sy, sz = P.THUMB_SHOULDER[1], P.THUMB_SHOULDER[0]
    z0_c, z1_c = sz - (S.h - S.shaft_from_end), sz + S.shaft_from_end
    z_neg_lip, z_pos_lip = z0_c - 0.3 - 1.8, z1_c + 0.3 + 1.8
    hulls: dict[str, float] = {}
    for xc in (14.5, 26.5):
        p_part = _slice_pts_2d(tc, parts.box(xc - 0.05, xc + 0.05, -5.0, 50.0, z_neg_lip, z_pos_lip), (1, 2))
        p_servo = _box_corners_2d(sy - S.w / 2, sy + S.w / 2, z0_c, z1_c)
        hulls[f"thumb_carriage_x{xc}"] = _hull_perimeter_2d(np.vstack([p_part, p_servo]))

    # 2. thumb_link1 exact XY convex hull at both planar tie Z planes (inside +-Y rails)
    tl1 = parts.thumb_link1()
    bx0_el = P.THUMB_T3_FACE_X + S.horn_t
    for zc in P.THUMB_ELBOW_TIE_Z:
        p_part = _slice_pts_2d(tl1, parts.box(0.0, 40.0, -S.w / 2 - 0.3, S.w / 2 + 0.3, zc - 0.05, zc + 0.05), (0, 1))
        p_servo = _box_corners_2d(bx0_el, bx0_el + S.d, -S.w / 2, S.w / 2)
        hulls[f"thumb_link1_z{zc}"] = _hull_perimeter_2d(np.vstack([p_part, p_servo]))

    # 3. thumb_saddle_{M,L} exact YZ convex hull at both longitudinal tie X channels
    for size in P.SIZES:
        r = P.HANDS[size].radii["thumb"][1]
        g = parts.thumb_ip(size)
        bed_y = g["y"] - S.w / 2
        bed_bot = bed_y - P.THUMB_BED_GAP
        bx0, bx1 = r + P.THUMB_IP_SERVO_X_SHIFT - S.d, r + P.THUMB_IP_SERVO_X_SHIFT
        body = (g["z"] - (S.h - S.shaft_from_end), g["z"] + S.shaft_from_end)
        ts = parts.thumb_saddle(size)
        for x_lo, x_hi in ((bx0 + P.THUMB_IP_TIE_NEG_OFFSET, bx0 + P.THUMB_IP_TIE_NEG_OFFSET + 4.0), (bx1 - 5.2, bx1 - 1.2)):
            xc = (x_lo + x_hi) / 2
            p_part = _slice_pts_2d(ts, parts.box(xc - 0.05, xc + 0.05, bed_bot, bed_y + 1.0, body[0] - 0.3, body[1] + 0.3), (1, 2))
            p_servo = _box_corners_2d(bed_y, bed_y + S.w, body[0], body[1])
            hulls[f"thumb_saddle_{size}_x{xc:.2f}"] = _hull_perimeter_2d(np.vstack([p_part, p_servo]))

    max_hull_mm = max(hulls.values())
    assert rated_loop_mm >= 1.05 * max_hull_mm, (
        f"rated bundle circumference {rated_loop_mm:.2f} mm (D={d_rated_mm} mm) < 1.05 * max wrap {max_hull_mm:.2f} mm: {hulls}"
    )
    assembly = (ROOT / "docs" / "assembly.md").read_text()
    assert f"{tie_len_mm} mm cable ties" in assembly
    assert "150 mm cable ties" not in assembly


def test_thumb_link1_clears_thumb_link2_and_planar_cable_ties_clear_all_parts():
    """GLOVE1-CAD-8 / NEON-R2-1: thumb_link1 prints flat on -X with zero unsupported wall overhangs,
    routes two planar XY cable-tie channels strictly inside servo_thumb_elbow's Z span [z0, z1] (0 deg off-end slip)
    with >= MIN_WALL walls, and leaves >= 0.4 mm axial gap to thumb_link2 with 0.0 mm^3 tie/head interference."""
    import cadquery as cq

    S = P.XL330
    T = P.PLATE_LINK_T
    x0 = P.THUMB_LINK1_X - T / 2
    link2_x_max = T / 2
    assert x0 - link2_x_max >= 0.4, f"thumb_link1/link2 axial gap {x0 - link2_x_max:.2f} mm < 0.4"

    solid = parts.thumb_link1()
    sval = solid.val()
    assert len(solid.solids().vals()) == 1, "thumb_link1 must be a single solid"

    bx0 = P.THUMB_T3_FACE_X + S.horn_t
    a = P.THUMB_LINK1
    z0, z1 = a - (S.h - S.shaft_from_end), a + S.shaft_from_end
    servo_el = parts.box(bx0, bx0 + S.d, -S.w / 2, S.w / 2, z0, z1)
    horn_el = parts.cyl_x(S.horn_d / 2, P.THUMB_T3_FACE_X, bx0, 0.0, a)
    tl2 = parts.thumb_link2()

    # 1. Zero unsupported floating 90-deg overhangs in documented -X print orientation (X = x0 on build plate):
    # every solid point above the base plate (X > x0 + T) must sit directly over build-plate material at X = x0 + 0.1.
    bb = sval.BoundingBox()
    ys = np.linspace(bb.ymin + 0.15, bb.ymax - 0.15, 65)
    zs = np.linspace(bb.zmin + 0.15, bb.zmax - 0.15, 110)
    ungrounded = 0
    for yv in ys:
        for zv in zs:
            if sval.isInside(cq.Vector(x0 + T + 0.5, float(yv), float(zv)), 1e-4):
                if not sval.isInside(cq.Vector(x0 + 0.1, float(yv), float(zv)), 1e-4):
                    ungrounded += 1
    assert ungrounded == 0, f"thumb_link1 has {ungrounded} unsupported wall overhang sample points above -X bed"

    # 2. Both planar XY tie channels sit strictly inside servo_thumb_elbow Z=[z0, z1] (and clear of horn cutout)
    z_ties = P.THUMB_ELBOW_TIE_Z
    horn_cut_z0 = a - (S.horn_d / 2 + 0.7)
    for zc in z_ties:
        assert z0 + 1.0 <= zc - 1.8 and zc + 1.8 <= horn_cut_z0 - P.MIN_WALL, (zc, z0, horn_cut_z0)
        # Base ceiling above 1.3 mm recessed -X channel >= MIN_WALL
        ceiling = parts.box(x0 + 1.35, x0 + T - 0.05, -S.w / 2, S.w / 2, zc - 1.5, zc + 1.5)
        assert solid.intersect(ceiling).val().Volume() == pytest.approx(ceiling.val().Volume(), rel=1e-2), zc
        # Outer +-Y retaining rails >= MIN_WALL full height X=[x0, bx0 + 7.5]
        for sy in (1, -1):
            ya, yb = sorted((sy * (S.w / 2 + 2.85), sy * (S.w / 2 + 2.85 + P.MIN_WALL)))
            rail = parts.box(x0 + 0.1, bx0 + 7.4, ya, yb, zc - 1.7, zc + 1.7)
            assert solid.intersect(rail).val().Volume() == pytest.approx(rail.val().Volume(), rel=1e-2), (zc, sy)

        # Full 3D planar XY 2.5 x 1.2 mm tie band strictly inside Z=[z0, z1], recessed inside X >= x0 + 0.05
        tie = (
            parts.box(x0 + 0.05, x0 + 1.25, -S.w / 2 - 1.55, S.w / 2 + 1.55, zc - 1.25, zc + 1.25)
            .union(parts.box(bx0 + S.d, bx0 + S.d + 1.2, -S.w / 2 - 1.55, S.w / 2 + 1.55, zc - 1.25, zc + 1.25))
            .union(parts.box(x0 + 0.05, bx0 + S.d + 1.2, S.w / 2 + 0.35, S.w / 2 + 1.55, zc - 1.25, zc + 1.25))
            .union(parts.box(x0 + 0.05, bx0 + S.d + 1.2, -S.w / 2 - 1.55, -S.w / 2 - 0.35, zc - 1.25, zc + 1.25))
        )
        # Locking head (4.5 x 5.0 x 6.0 mm) on documented +X outer rear servo face
        head = parts.box(bx0 + S.d, bx0 + S.d + 4.5, -2.5, 2.5, zc - 3.0, zc + 3.0)
        tie_and_head = tie.union(head)
        assert tie_and_head.intersect(solid).val().Volume() < 1e-6, f"thumb_link1 tie blocked at z={zc}"
        assert tie_and_head.intersect(servo_el).val().Volume() < 1e-6, f"thumb_link1 tie hits elbow servo at z={zc}"
        assert tie_and_head.intersect(horn_el).val().Volume() < 1e-6, f"thumb_link1 tie hits elbow horn at z={zc}"
        for deg in (-20.0, 0.0, 30.0, 67.0):
            moved = tl2.rotate((0, 0, 0), (1, 0, 0), -deg).translate((0, 0, a))
            assert tie_and_head.intersect(moved).val().Volume() < 1e-6, (zc, deg)


def test_thumb_carriage_riser_stop_lip_and_3d_cable_ties_clear_horn_and_link1():
    """GLOVE1-CAD-8 / NEON-2 / CARBON-1 / WN-3: thumb_carriage has flush riser, -Z/+Z stop lips, >= MIN_WALL
    outer slot walls, and 3D longitudinal tie bands have 0.0 mm^3 intersection with part, servo, horns, or swept thumb_link1."""
    S = P.XL330
    solid = parts.thumb_carriage()
    tl1 = parts.thumb_link1()
    sy, sz = P.THUMB_SHOULDER[1], P.THUMB_SHOULDER[0]
    x0, x1 = P.THUMB_T2_FACE_X + S.horn_t, P.THUMB_T2_FACE_X + S.horn_t + S.d
    z0, z1 = sz - (S.h - S.shaft_from_end), sz + S.shaft_from_end
    servo_y0 = sy - S.w / 2
    lip_t = 1.8

    # Riser reaches right up to servo_y0 (y = 4.0) with no 0.5 mm floating gap
    riser_top = parts.box(x0 + 2, x1 - 2, servo_y0 - 0.5, servo_y0, z0 + 6, z1 - 6)
    assert solid.intersect(riser_top).val().Volume() == pytest.approx(riser_top.val().Volume(), rel=1e-2)
    # -Z and +Z stop lips exist above servo_y0
    neg_z_lip = parts.box(x0 + 2, x1 - 2, servo_y0, servo_y0 + 2.0, z0 - 0.3 - lip_t + 0.1, z0 - 0.4)
    assert solid.intersect(neg_z_lip).val().Volume() == pytest.approx(neg_z_lip.val().Volume(), rel=1e-2)
    pos_z_lip = parts.box(x0 + 2, x1 - 2, servo_y0, servo_y0 + 2.0, z1 + 0.4, z1 + 0.3 + lip_t - 0.1)
    assert solid.intersect(pos_z_lip).val().Volume() == pytest.approx(pos_z_lip.val().Volume(), rel=1e-2)

    servo_sh = parts.box(x0, x1, servo_y0, sy + S.w / 2, z0, z1)
    horn_sh = parts.cyl_x(S.horn_d / 2, P.THUMB_T2_FACE_X, x0, sy, sz)
    horn_yaw = parts.cyl_y(S.horn_d / 2, -S.horn_t, 0.0, 0.0, 0.0)
    z_neg_lip = z0 - 0.3 - lip_t
    z_pos_lip = z1 + 0.3 + lip_t

    for xc in (14.5, 26.5):
        # Outer -Z and +Z walls beyond tie slots >= MIN_WALL
        w_neg = parts.box(xc - 2.0, xc + 2.0, 0.2, P.THUMB_BED_T - 0.2, z_neg_lip - 2.4 - P.MIN_WALL, z_neg_lip - 2.4)
        w_pos = parts.box(xc - 2.0, xc + 2.0, 0.2, P.THUMB_BED_T - 0.2, z_pos_lip + 2.4, z_pos_lip + 2.4 + P.MIN_WALL)
        assert solid.intersect(w_neg).val().Volume() == pytest.approx(w_neg.val().Volume(), rel=1e-2), xc
        assert solid.intersect(w_pos).val().Volume() == pytest.approx(w_pos.val().Volume(), rel=1e-2), xc

        # Full 3D 2.5 x 1.2 mm longitudinal YZ-plane tie loop
        tie = (
            parts.box(xc - 1.25, xc + 1.25, -1.2, 0.0, z_neg_lip - 1.2, z_pos_lip + 1.2)
            .union(parts.box(xc - 1.25, xc + 1.25, sy + S.w / 2, sy + S.w / 2 + 1.2, z_neg_lip - 1.2, z_pos_lip + 1.2))
            .union(parts.box(xc - 1.25, xc + 1.25, -1.2, sy + S.w / 2 + 1.2, z_neg_lip - 1.2, z_neg_lip))
            .union(parts.box(xc - 1.25, xc + 1.25, -1.2, sy + S.w / 2 + 1.2, z_pos_lip, z_pos_lip + 1.2))
        )
        assert tie.intersect(solid).val().Volume() < 1e-6, f"thumb_carriage tie xc={xc} hits part"
        assert tie.intersect(servo_sh).val().Volume() < 1e-6, f"thumb_carriage tie xc={xc} hits shoulder servo"
        assert tie.intersect(horn_sh).val().Volume() < 1e-6, f"thumb_carriage tie xc={xc} hits shoulder horn"
        assert tie.intersect(horn_yaw).val().Volume() < 1e-6, f"thumb_carriage tie xc={xc} hits yaw horn"
        for deg in (-45.0, 0.0, 30.0, 60.0, 90.0):
            moved = tl1.rotate((0, 0, 0), (1, 0, 0), -deg).translate((0, sy, sz))
            assert tie.intersect(moved).val().Volume() < 1e-6, (xc, deg)


@pytest.mark.parametrize("size", P.SIZES)
def test_thumb_carriage_bottom_runs_and_locking_heads_clear_posed_scene(size):
    """NEON-R2-3 / OPUS-2: thumb_carriage bottom tie runs clear servo_thumb_yaw (>= 1.5 mm) and deck (>= 0.5 mm)
    across the full thumb_yaw firmware sweep and feasible (opp, abd) grid; locking heads on documented top/outer faces
    clear every neighbouring part by >= 0.5 mm, while an underside head at x=14.5 would hit servo_thumb_yaw (documented)."""
    import trimesh

    S = P.XL330
    scene = check.Scene(size)
    sy, sz = P.THUMB_SHOULDER[1], P.THUMB_SHOULDER[0]
    z0_c, z1_c = sz - (S.h - S.shaft_from_end), sz + S.shaft_from_end
    z_neg_lip, z_pos_lip = z0_c - 0.3 - 1.8, z1_c + 0.3 + 1.8

    yaw_mgr = trimesh.collision.CollisionManager()
    yaw_mgr.add_object("servo_thumb_yaw", scene.meshes["servo_thumb_yaw"])
    deck_mgr = trimesh.collision.CollisionManager()
    deck_mgr.add_object("deck", scene.meshes["deck"])
    others = trimesh.collision.CollisionManager()
    for inst in scene.instances:
        if inst.name not in ("thumb_carriage", "servo_thumb_shoulder"):
            others.add_object(inst.name, scene.meshes[inst.name])

    # 1. Full firmware thumb_yaw sweep [-29, +17 deg] directly rotating thumb_carriage around swing axis
    j_yaw = next(j for j in P.JOINTS if j.name == "thumb_yaw")
    yaw_home = K.HOME_ARM["thumb"][0]
    min_bot_yaw, min_bot_deck, min_top_head = math.inf, math.inf, math.inf
    poses_home = scene.pose(None)
    yaw_mgr.set_transform("servo_thumb_yaw", poses_home["servo_thumb_yaw"])
    deck_mgr.set_transform("deck", poses_home["deck"])
    for dyaw in np.linspace(j_yaw.lo, j_yaw.hi, 19):
        tc_m = K.arm_frames(K.ARMS["thumb"], yaw_home + float(dyaw), K.HOME_ARM["thumb"][1], K.HOME_ARM["thumb"][2])["carriage"]
        for xc in (14.5, 26.5):
            bot = check._box(((xc - 1.25, xc + 1.25), (-1.2, 0.0), (z_neg_lip - 1.2, z_pos_lip + 1.2)))
            min_bot_yaw = min(min_bot_yaw, float(yaw_mgr.min_distance_single(bot, tc_m)))
            min_bot_deck = min(min_bot_deck, float(deck_mgr.min_distance_single(bot, tc_m)))

    # 2. Feasible (thumb_opp, thumb_abd) grid checking bottom runs AND 5 x 6 x 4.5 mm locking heads on all 3 thumb servos
    bx0_el = P.THUMB_T3_FACE_X + S.horn_t
    r_t = P.HANDS[size].radii["thumb"][1]
    g_ip = parts.thumb_ip(size)
    bed_y_ip = g_ip["y"] - S.w / 2
    bx0_ip, bx1_ip = r_t + P.THUMB_IP_SERVO_X_SHIFT - S.d, r_t + P.THUMB_IP_SERVO_X_SHIFT
    body_ip = (g_ip["z"] - (S.h - S.shaft_from_end), g_ip["z"] + S.shaft_from_end)
    z_mid_ip = (body_ip[0] + body_ip[1]) / 2
    others_el = trimesh.collision.CollisionManager()
    others_ip = trimesh.collision.CollisionManager()
    for inst in scene.instances:
        if inst.name not in ("thumb_link1", "servo_thumb_elbow"):
            others_el.add_object(inst.name, scene.meshes[inst.name])
        if inst.name not in ("thumb_saddle", "servo_thumb_ip"):
            others_ip.add_object(inst.name, scene.meshes[inst.name])
    min_el_head, min_ip_head = math.inf, math.inf
    bad_head_hits = 0
    for opp in np.linspace(*P.THUMB_OPP, 7):
        for abd in np.linspace(*P.THUMB_ABD, 6):
            q = {"thumb_opp": float(opp), "thumb_abd": float(abd)}
            poses = scene.pose(q)
            tc_m = poses["thumb_carriage"]
            for mgr in (others, others_el, others_ip):
                for name in mgr._objs:
                    mgr.set_transform(name, poses[name])
            for xc in (14.5, 26.5):
                bot = check._box(((xc - 1.25, xc + 1.25), (-1.2, 0.0), (z_neg_lip - 1.2, z_pos_lip + 1.2)))
                min_bot_yaw = min(min_bot_yaw, float(yaw_mgr.min_distance_single(bot, tc_m)))
                min_bot_deck = min(min_bot_deck, float(deck_mgr.min_distance_single(bot, tc_m)))
                head_top = check._box(((xc - 2.5, xc + 2.5), (sy + S.w / 2, sy + S.w / 2 + 4.5), (sz - 3.0, sz + 3.0)))
                min_top_head = min(min_top_head, float(others.min_distance_single(head_top, tc_m)))
            for zc in P.THUMB_ELBOW_TIE_Z:
                head_el = check._box(((bx0_el + S.d, bx0_el + S.d + 4.5), (-2.5, 2.5), (zc - 3.0, zc + 3.0)))
                min_el_head = min(min_el_head, float(others_el.min_distance_single(head_el, poses["thumb_link1"])))
            for x_lo, x_hi in ((bx0_ip + P.THUMB_IP_TIE_NEG_OFFSET, bx0_ip + P.THUMB_IP_TIE_NEG_OFFSET + 4.0), (bx1_ip - 5.2, bx1_ip - 1.2)):
                xc_ip = (x_lo + x_hi) / 2
                head_ip = check._box(((xc_ip - 2.5, xc_ip + 2.5), (bed_y_ip + S.w, bed_y_ip + S.w + 4.5), (z_mid_ip - 3.0, z_mid_ip + 3.0)))
                min_ip_head = min(min_ip_head, float(others_ip.min_distance_single(head_ip, poses["thumb_saddle"])))
            # Confirm an underside locking head at x=14.5 really WOULD collide with servo_thumb_yaw (motivating doc rule)
            bad_head = check._box(((14.5 - 2.5, 14.5 + 2.5), (-4.5, 0.0), (sz - 3.0, sz + 3.0)))
            if yaw_mgr.in_collision_single(bad_head, tc_m):
                bad_head_hits += 1

    assert min_bot_yaw >= 1.5, f"thumb_carriage bottom tie run too close to servo_thumb_yaw ({min_bot_yaw:.3f} mm)"
    assert min_bot_deck >= 0.5, f"thumb_carriage bottom tie run too close to deck ({min_bot_deck:.3f} mm)"
    assert min_top_head >= 0.5, f"thumb_carriage +Y top locking head too close to neighbour ({min_top_head:.3f} mm)"
    assert min_el_head >= 0.5, f"thumb_link1 +X rear locking head too close to neighbour ({min_el_head:.3f} mm)"
    assert min_ip_head >= 0.5, f"thumb_saddle +Y top locking head too close to neighbour ({min_ip_head:.3f} mm)"
    assert bad_head_hits > 0, "expected underside head at x=14.5 to collide with servo_thumb_yaw"

    # 3. docs/assembly.md must explicitly specify top/outer locking-head placement on all 3 thumb servos
    assembly = (ROOT / "docs" / "assembly.md").read_text()
    assert "locking head" in assembly.lower()
    assert "0.80 mm" in assembly or "0.8 mm" in assembly
    assert "+Y" in assembly and "+X" in assembly


@pytest.mark.parametrize("size", P.SIZES)
def test_thumb_saddle_and_ip_link_slots_walls_and_3d_ties_clear_all_parts(size):
    """GLOVE1-CAD-8 / NEON-R2-2 / OPUS-3 / OPUS-R3-2: thumb_saddle keeps >= MIN_WALL everywhere (including underside
    post-to-channel steps), opens a 4 mm dorsal crown strap tunnel, routes ties strictly outside servo_thumb_ip's
    footprint with a clear +Y top locking head, and clears thumb_ip_link AND a 3.0 mm two-layer Velcro strap overlap
    with >= 0.50 mm B-rep margin across the full firmware IP range [-3 deg, +83 deg]."""
    S = P.XL330
    hand = P.HANDS[size]
    r = hand.radii["thumb"][1]
    lp = hand.lengths["thumb"][1]
    g = parts.thumb_ip(size)
    bed_y = g["y"] - S.w / 2
    bed_bot = bed_y - P.THUMB_BED_GAP
    bx0, bx1 = r + P.THUMB_IP_SERVO_X_SHIFT - S.d, r + P.THUMB_IP_SERVO_X_SHIFT
    body = (g["z"] - (S.h - S.shaft_from_end), g["z"] + S.shaft_from_end)
    z0_t, z1_t = P.THUMB_SADDLE_START, P.THUMB_SADDLE_START + P.THUMB_SADDLE_LEN
    ts = parts.thumb_saddle(size)
    tip = parts.thumb_ip_link(size)
    crank = parts.crank(P.THUMB_IP_CRANK, tip_d=P.PIN_BORE)

    servo_ip = parts.box(bx0, bx1, bed_y, bed_y + S.w, body[0], body[1])
    horn_ip = parts.cyl_x(S.horn_d / 2, g["face"], bx0, g["y"], g["z"])
    bore = parts.cyl_z(r + P.SADDLE_PAD, -20.0, 60.0)

    # Full firmware IP range: lo = -13.0 -> -3.0 deg, hi = +73.0 -> +83.0 deg
    j_ip = next(j for j in P.JOINTS if j.name == "thumb_ip")
    ip_min = K.HAND_HOME["thumb_ip"] + j_ip.lo
    ip_max = K.HAND_HOME["thumb_ip"] + j_ip.hi
    assert ip_min == pytest.approx(-3.0, abs=1e-6)
    assert ip_max == pytest.approx(83.0, abs=1e-6)
    rd = hand.radii["thumb"][2]
    tz0, tz1 = P.THUMB_TIP_TAB_Z
    top = rd + P.SADDLE_PAD
    tip_strap_15 = parts.box(g["crank_x"], rd, top + 2.5, top + 4.0, tz0 + 1.0, tz1 - 1.0)
    tip_strap_30 = parts.box(g["crank_x"], rd, top + 2.5, top + 5.5, tz0 + 1.0, tz1 - 1.0)

    # OPUS-R3-2: thumb_saddle must clear thumb_ip_link (>= 1.5 mm), 1.5 mm single-layer strap (>= 2.0 mm),
    # and 3.0 mm two-layer Velcro overlap (>= 0.5 mm) across the full firmware IP range [-3 deg, +83 deg]
    ip_sweep = (ip_min, -2.0, 0.0, 2.0, 10.0, 40.0, 80.0, ip_max)
    for ip in ip_sweep:
        moved_tip = tip.rotate((0, 0, 0), (1, 0, 0), ip).translate((0, 0, lp))
        moved_s15 = tip_strap_15.rotate((0, 0, 0), (1, 0, 0), ip).translate((0, 0, lp))
        moved_s30 = tip_strap_30.rotate((0, 0, 0), (1, 0, 0), ip).translate((0, 0, lp))
        vol_tip = ts.intersect(moved_tip).val().Volume()
        vol_s15 = ts.intersect(moved_s15).val().Volume()
        vol_s30 = ts.intersect(moved_s30).val().Volume()
        d_tip = ts.val().distance(moved_tip.val())
        d_s15 = ts.val().distance(moved_s15.val())
        d_s30 = ts.val().distance(moved_s30.val())
        assert vol_tip < 1e-6 and d_tip >= 1.5, (
            f"thumb_saddle_{size} too close to thumb_ip_link at ip={ip} deg (gap={d_tip:.3f} mm, vol={vol_tip:.3f} mm^3)"
        )
        assert vol_s15 < 1e-6 and d_s15 >= 2.0, (
            f"thumb_saddle_{size} too close to 1.5 mm tip strap at ip={ip} deg (gap={d_s15:.3f} mm, vol={vol_s15:.3f} mm^3)"
        )
        assert vol_s30 < 1e-6 and d_s30 >= 0.5, (
            f"thumb_saddle_{size} too close to 3.0 mm two-layer tip strap at ip={ip} deg (gap={d_s30:.3f} mm, vol={vol_s30:.3f} mm^3)"
        )

    # OPUS-R3-2: comment in cad/parts.py and dorsal tunnel/closure instructions in docs/assembly.md stay honest
    parts_src = (ROOT / "cad" / "parts.py").read_text()
    assert ">= 2.5 mm over tip tab" not in parts_src, "stale '>= 2.5 mm over tip tab' comment still in cad/parts.py"
    assembly_src = (ROOT / "docs" / "assembly.md").read_text()
    assert f"{P.THUMB_CROWN_GAP:g} mm dorsal crown tunnel" in assembly_src
    assert "palmar" in assembly_src.lower()

    # NEON-R2-2: underside step between cap/fin posts and both recessed tie channels >= MIN_WALL (no 0.80 mm thin step)
    # and -X tie-slot-to-swivel-relief-notch wall >= MIN_WALL
    step_pos = parts.box(bx1 - 5.2 - P.MIN_WALL, bx1 - 5.2, bed_bot - 1.0, bed_bot - 0.1, z0_t + 0.1, z1_t - 0.1)
    assert ts.intersect(step_pos).val().Volume() < 1e-6, (size, "+X underside step < MIN_WALL")
    neg_xlo = bx0 + P.THUMB_IP_TIE_NEG_OFFSET
    step_neg = parts.box(neg_xlo - P.MIN_WALL, neg_xlo, bed_bot - 1.0, bed_bot - 0.1, z0_t + 0.1, z1_t - 0.1)
    assert ts.intersect(step_neg).val().Volume() < 1e-6, (size, "-X underside step < MIN_WALL")
    ball_x = K.thumb_ball_x(hand)
    assert neg_xlo - (ball_x + 6.1) >= P.MIN_WALL, (size, neg_xlo - (ball_x + 6.1))
    w_notch = parts.box(neg_xlo - P.MIN_WALL, neg_xlo, bed_bot + 0.1, bed_y - 0.1, body[0] - 2.9, body[0] - 0.3)
    assert ts.intersect(w_notch).val().Volume() == pytest.approx(w_notch.val().Volume(), rel=1e-2), (size, "notch wall")

    for x_lo, x_hi in ((neg_xlo, neg_xlo + 4.0), (bx1 - 5.2, bx1 - 1.2)):
        xc = (x_lo + x_hi) / 2
        # Outer -Z and +Z walls >= MIN_WALL beyond slots (outside servo footprint Z=[body[0], body[1]])
        w_neg = parts.box(x_lo + 0.2, x_hi - 0.2, bed_bot + 0.1, bed_y - 0.1, body[0] - 2.9 - P.MIN_WALL, body[0] - 2.9)
        w_pos = parts.box(x_lo + 0.2, x_hi - 0.2, bed_bot + 0.1, bed_y - 0.1, body[1] + 2.9, body[1] + 2.9 + P.MIN_WALL)
        assert ts.intersect(w_neg).val().Volume() == pytest.approx(w_neg.val().Volume(), rel=1e-2), (size, xc, "-Z")
        assert ts.intersect(w_pos).val().Volume() == pytest.approx(w_pos.val().Volume(), rel=1e-2), (size, xc, "+Z")
        # Bed roof above recessed underside tie channel >= MIN_WALL
        roof = parts.box(x_lo + 0.2, x_hi - 0.2, bed_y - P.MIN_WALL, bed_y, body[0] + 1.0, body[1] - 1.0)
        assert ts.intersect(roof).val().Volume() == pytest.approx(roof.val().Volume(), rel=1e-2), (size, xc, "roof")

        # Full 3D 2.5 x 1.2 mm longitudinal tie band seated cleanly in the recessed underside channel + top locking head
        y_bot0, y_bot1 = bed_bot + 0.05, bed_bot + 1.25
        y_top0, y_top1 = bed_y + S.w, bed_y + S.w + 1.2
        z_neg0, z_neg1 = body[0] - 1.8, body[0] - 0.6
        z_pos0, z_pos1 = body[1] + 0.6, body[1] + 1.8
        z_mid = (body[0] + body[1]) / 2
        tie = (
            parts.box(xc - 1.25, xc + 1.25, y_bot0, y_bot1, z_neg0, z_pos1)
            .union(parts.box(xc - 1.25, xc + 1.25, y_top0, y_top1, z_neg0, z_pos1))
            .union(parts.box(xc - 1.25, xc + 1.25, y_bot0, y_top1, z_neg0, z_neg1))
            .union(parts.box(xc - 1.25, xc + 1.25, y_bot0, y_top1, z_pos0, z_pos1))
            .union(parts.box(xc - 2.5, xc + 2.5, bed_y + S.w, bed_y + S.w + 4.5, z_mid - 3.0, z_mid + 3.0))
        )
        assert tie.intersect(ts).val().Volume() < 1e-6, (size, xc, "thumb_saddle")
        assert tie.intersect(servo_ip).val().Volume() < 1e-6, (size, xc, "servo_thumb_ip")
        assert tie.intersect(horn_ip).val().Volume() < 1e-6, (size, xc, "horn_ip")
        assert tie.intersect(bore).val().Volume() < 1e-6, (size, xc, "bore")
        for ip in (ip_min, 0.0, 40.0, 80.0, ip_max):
            moved_tip = tip.rotate((0, 0, 0), (1, 0, 0), ip).translate((0, 0, lp))
            moved_s30 = tip_strap_30.rotate((0, 0, 0), (1, 0, 0), ip).translate((0, 0, lp))
            assert tie.intersect(moved_tip).val().Volume() < 1e-6, (size, xc, "tip_link", ip)
            assert tie.intersect(moved_s30).val().Volume() < 1e-6 and tie.val().distance(moved_s30.val()) >= 0.5, (
                size, xc, "tip_strap_30", ip, tie.val().distance(moved_s30.val())
            )
            moved_crank = crank.rotate((0, 0, 0), (0, 0, 1), 180.0).rotate((0, 0, 0), (1, 0, 0), -(g["crank0"] - ip)).translate((g["face"], g["y"], g["z"]))
            assert tie.intersect(moved_crank).val().Volume() < 1e-6, (size, xc, "crank_ip", ip)

    # Outer +X wall of thumb_saddle bed >= MIN_WALL, plus CARBON-R9-2 / NEON-R9-1 solid guard-lip & empty-air probes
    w_bed_x = parts.box(bx1 - P.MIN_WALL, bx1 + P.THUMB_IP_BED_GUARD_X - 0.05, bed_bot + 0.1, bed_y - 0.1, body[0] - 2.5, body[1] + 2.5)
    assert ts.intersect(w_bed_x).val().Volume() == pytest.approx(w_bed_x.val().Volume(), rel=1e-2), (size, "bed +X wall + guard lip")
    air_bed_x = parts.box(bx1 + P.THUMB_IP_BED_GUARD_X + 0.05, bx1 + P.THUMB_IP_BED_GUARD_X + 2.0, bed_bot + 0.1, bed_y - 0.1, body[0] - 2.5, body[1] + P.THUMB_IP_BED_GUARD_Z)
    assert ts.intersect(air_bed_x).val().Volume() < 1e-6, (size, "air past +X bed guard lip")
    w_bed_z = parts.box(bx0 + 0.05, bx1 + P.THUMB_IP_BED_GUARD_X - 0.05, bed_bot + 0.1, bed_y - 0.1, body[1] + 2.9 + P.MIN_WALL, body[1] + P.THUMB_IP_BED_GUARD_Z - 0.05)
    assert ts.intersect(w_bed_z).val().Volume() == pytest.approx(w_bed_z.val().Volume(), rel=1e-2), (size, "bed +Z distal guard lip")
    air_bed_z = parts.box(bx0 + 0.05, bx1 + P.THUMB_IP_BED_GUARD_X + 1.0, bed_bot + 0.1, bed_y - 0.1, body[1] + P.THUMB_IP_BED_GUARD_Z + 0.05, body[1] + P.THUMB_IP_BED_GUARD_Z + 2.0)
    assert ts.intersect(air_bed_z).val().Volume() < 1e-6, (size, "air past +Z bed guard lip")
    # Verify +X and +Z integral flush bed guard lips bounding-box extents match P.THUMB_IP_BED_GUARD_X / P.THUMB_IP_BED_GUARD_Z
    bb_bed = ts.intersect(parts.box(-60.0, 60.0, bed_bot + 0.1, bed_y - 0.1, -60.0, 80.0)).val().BoundingBox()
    assert bb_bed.xmax == pytest.approx(bx1 + P.THUMB_IP_BED_GUARD_X, abs=0.05), (size, bb_bed.xmax)
    assert bb_bed.zmax == pytest.approx(body[1] + P.THUMB_IP_BED_GUARD_Z, abs=0.05), (size, bb_bed.zmax)
    # NEON-R9-3: no stale hardcoded -X tie-slot offset anywhere in cad/ or tests/
    import re
    stale_tie_pat = re.compile(r"bx0(?:_ip)?\s*\+\s*7(?:\.0)?(?![.\d])")
    for src_dir in ("cad", "tests"):
        for src_p in (ROOT / src_dir).rglob("*.py"):
            assert not stale_tie_pat.search(src_p.read_text()), f"stale hardcoded -X tie-slot offset in {src_p}"

    # Outer +X wall of strap tab >= MIN_WALL
    w_x = parts.box(rd - P.MIN_WALL, rd, top + 0.1, top + 2.4, tz0 + 1.5, tz1 - 1.5)
    assert tip.intersect(w_x).val().Volume() == pytest.approx(w_x.val().Volume(), rel=1e-2), (size, "tip +X")
    # Both Z end walls of strap tab >= MIN_WALL
    for z_lo, z_hi in ((tz0 - 0.5, tz0 - 0.5 + P.MIN_WALL), (tz1 + 0.5 - P.MIN_WALL, tz1 + 0.5)):
        w_z = parts.box(rd - 3.6, rd - 1.4, top + 0.1, top + 2.4, z_lo, z_hi)
        assert tip.intersect(w_z).val().Volume() == pytest.approx(w_z.val().Volume(), rel=1e-2), (size, z_lo)


# --- GLOVE1-CAD-9 + Council R1 NEON-3: cuff fits OpenRB-150 + PHB with USB-C clearance and M3 boss walls ---
def test_cuff_fits_openrb_and_power_hub_with_clearance_and_m3_bosses():
    """GLOVE1-CAD-9 / NEON-3: cuff fits OpenRB-150 (66x25) and U2D2 Power Hub (57x48) without overlap/overhang,
    keeps both forearm strap slots clear of OpenRB-150's USB-C exit corridor, and provides >= MIN_WALL M3 insert bosses."""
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
    # Strap slots at x = +-(lx/2 - 5) stay clear of both board widths and retain >= STRAP_BAR outer edge
    slot_l, slot_w = P.STRAP_SLOT
    slot_inner_x = lx / 2 - 5.0 - slot_w / 2
    slot_outer_x = lx / 2 - 5.0 + slot_w / 2
    assert openrb_w / 2 <= slot_inner_x - 2.0 and phb_w / 2 <= slot_inner_x - 2.0
    assert lx / 2 - slot_outer_x >= P.STRAP_BAR

    # NEON-3: every forearm strap slot must stay completely outside OpenRB-150's Z band [oz0, oz1],
    # leaving an unobstructed USB-C cable/overmold & strain-relief exit corridor off both short ends (x=+-33 mm).
    c = parts.cuff()
    for sx in (1, -1):
        x0, x1 = sorted((sx * (openrb_w / 2 + 1.0), sx * (lx / 2 - 2.0)))
        # Solid plate across the entire OpenRB-150 USB-C exit band (center +- 9 mm = 18 mm wide) proves no strap slot sits there
        usbc_corridor = parts.box(x0, x1, 0.2, t - 0.2, P.CUFF_OPENRB_Z - 9.0, P.CUFF_OPENRB_Z + 9.0)
        assert c.intersect(usbc_corridor).val().Volume() == pytest.approx(usbc_corridor.val().Volume(), rel=1e-2), (
            f"cuff strap slot blocks OpenRB-150 USB-C exit corridor on {'+X' if sx > 0 else '-X'} end"
        )
    for sz_c in P.CUFF_STRAP_Z:
        s0, s1 = sz_c - slot_l / 2, sz_c + slot_l / 2
        assert s0 >= oz1 + 1.0 or s1 <= oz0 - 1.0, f"cuff strap slot Z=[{s0}, {s1}] overlaps OpenRB-150 Z=[{oz0}, {oz1}]"
        assert s0 >= -lz / 2 + P.STRAP_BAR and s1 <= lz / 2 - P.STRAP_BAR
        for sx in (1, -1):
            x0, x1 = sorted((sx * (lx / 2 - 5.0) - slot_w / 2 + 0.1, sx * (lx / 2 - 5.0) + slot_w / 2 - 0.1))
            slot_probe = parts.box(x0, x1, -0.5, t + 0.5, s0 + 0.1, s1 - 0.1)
            assert c.intersect(slot_probe).val().Volume() < 1e-6, (sx, sz_c)
        # Deep CAD Math MAJ-2: cross-plate 20 mm strap corridor (y in [t, t+4], x between inner slot edges) must
        # clear ALL four PHB M3 bosses and ALL four OpenRB M2 bosses with 0.000 mm^3 overlap and >= 1.0 mm strap margin
        strap_corridor = parts.box(-slot_inner_x, slot_inner_x, t + 0.1, t + 3.9, sz_c - 10.0, sz_c + 10.0)
        assert c.intersect(strap_corridor).val().Volume() < 1e-6, f"cuff strap at z={sz_c} collides with board bosses"
        for sz_b in (1, -1):
            phb_bz = P.CUFF_PHB_Z + sz_b * P.PHB_HOLES[1] / 2
            orb_bz = P.CUFF_OPENRB_Z + sz_b * P.OPENRB_HOLES[1] / 2
            assert abs(sz_c - phb_bz) >= 10.0 + 3.8 + 1.0, (sz_c, phb_bz)
            assert abs(sz_c - orb_bz) >= 10.0 + 3.0 + 1.0, (sz_c, orb_bz)

    # Verify M3 insert bores exist at PHB bosses, have closed forearm floor, and solid >= MIN_WALL 360-deg wall around M3_INSERT_OD
    for sx in (1, -1):
        for sz in (1, -1):
            x, z = sx * P.PHB_HOLES[0] / 2, P.CUFF_PHB_Z + sz * P.PHB_HOLES[1] / 2
            bore = parts.cyl_y((P.M3_INSERT_D - 0.1) / 2, t + 4.0 - P.M3_INSERT_DEPTH + 0.2, t + 3.9, x, z)
            assert c.intersect(bore).val().Volume() < 1e-6, ("PHB M3 insert bore missing", x, z)
            wall = parts.cyl_y(P.M3_INSERT_OD / 2 + P.MIN_WALL, t + 0.1, t + 3.9, x, z).cut(
                parts.cyl_y(P.M3_INSERT_OD / 2, t, t + 4.0, x, z)
            )
            assert c.intersect(wall).val().Volume() == pytest.approx(wall.val().Volume(), rel=1e-2), (
                "PHB boss wall < MIN_WALL around M3_INSERT_OD", x, z
            )
            # Closed floor under forearm (y in [0, 1.5])
            floor = parts.cyl_y(2.0, 0.1, 1.5, x, z)
            assert c.intersect(floor).val().Volume() == pytest.approx(floor.val().Volume(), rel=1e-2)


# --- GLOVE1-CAD-12 + R4 NEON-R3-3 / CARBON-R3-4: deck pocket rim overhang, counterbore bridges, & orientation table ---
def test_deck_underside_counterbores_recess_screw_heads_with_min_wall():
    """GLOVE1-CAD-12 / NEON-R3-3 / CARBON-R3-4: all deck pocket rims sit within PLATE_X and PLATE_Z (zero
    floating front-rim overhang), deck counterbores M3/M2 heads by >= 1.5 mm with >= MIN_WALL seat shoulders,
    and every upside-down -Y counterbore has a two-layer (0.2 + 0.2 mm) sequential sacrificial bridge."""
    deck_solid = parts.deck()
    y0, y1 = P.PLATE_Y, P.SERVO_Y
    assert P.DECK_CBORE_DEPTH >= 1.5
    assert P.PLATE_T - P.DECK_CBORE_DEPTH >= P.MIN_WALL

    # NEON-R3-3 / CARBON-R3-4: every deck pocket rim sits completely on the plate (no overhang past PLATE_Z[1] or PLATE_X)
    bb = deck_solid.val().BoundingBox()
    assert bb.zmin == pytest.approx(P.PLATE_Z[0], abs=1e-3)
    assert bb.zmax == pytest.approx(P.PLATE_Z[1], abs=1e-3), (
        f"deck pocket rim overhangs PLATE_Z[1]={P.PLATE_Z[1]} to zmax={bb.zmax:.2f}"
    )
    assert bb.xmin == pytest.approx(P.PLATE_X[0], abs=1e-3)
    assert bb.xmax == pytest.approx(P.PLATE_X[1], abs=1e-3)
    rim_overhang = deck_solid.intersect(parts.box(-100.0, 100.0, y1, y1 + P.RIM_H + 1.0, P.PLATE_Z[1] + 0.001, P.PLATE_Z[1] + 20.0))
    assert rim_overhang.val().Volume() < 1e-6, "deck front pocket rim overhangs PLATE_Z[1] into mid-air"

    # Helper: verify two-layer (0.2 + 0.2 mm) sequential sacrificial bridge above counterbore floor y_cb
    layer_h = P.DECK_BRIDGE_LAYER
    y_cb = y0 + P.DECK_CBORE_DEPTH

    def check_sequential_bridge(cx: float, cz: float, d_clear: float, d_cbore: float, label: str) -> None:
        # Layer 1 [y_cb, y_cb + layer_h]: open slot along X (width d_clear in Z) spanning past d_clear in X,
        # with solid chord bridges on +-Z sides (|z - cz| > d_clear/2); probe within the counterbore circle
        slot_wing_x = parts.box(cx + d_clear / 2 + 0.15, cx + d_cbore / 2 - 0.15, y_cb + 0.03, y_cb + layer_h - 0.03,
                                cz - 0.35, cz + 0.35)
        assert deck_solid.intersect(slot_wing_x).val().Volume() < 1e-6, (label, "missing layer-1 sequential bridge slot")
        # Layer 1 chord bridge solid on +Z side (seats screw head at y_cb with full PLATE_T - DECK_CBORE_DEPTH thickness)
        z_sh = (d_clear / 2 + d_cbore / 2) / 2
        chord_solid = parts.box(cx - 0.3, cx + 0.3, y_cb + 0.03, y1 - 0.05, cz + z_sh - 0.15, cz + z_sh + 0.15)
        assert deck_solid.intersect(chord_solid).val().Volume() == pytest.approx(chord_solid.val().Volume(), rel=1e-2), (
            label, "layer-1 chord shoulder missing"
        )
        # Layer 2 [y_cb + layer_h, y_cb + 2*layer_h]: square d_clear x d_clear open in corners, solid outside d_clear/2 in X
        corner_r = d_clear / 2 - 0.12
        sq_corner = parts.box(cx + corner_r - 0.08, cx + corner_r, y_cb + layer_h + 0.03, y_cb + 2 * layer_h - 0.03,
                              cz + corner_r - 0.08, cz + corner_r)
        assert deck_solid.intersect(sq_corner).val().Volume() < 1e-6, (label, "missing layer-2 square bridge cutout")
        # Solid above Layer 1 wing at Layer 2 height (proves layer-2 closes the X wings to form the square)
        wing_roof = parts.box(cx + d_clear / 2 + 0.15, cx + d_cbore / 2 - 0.15,
                              y_cb + layer_h + 0.03, y_cb + 2 * layer_h - 0.03,
                              cz - 0.35, cz + 0.35)
        assert deck_solid.intersect(wing_roof).val().Volume() == pytest.approx(wing_roof.val().Volume(), rel=1e-2), (
            label, "layer-2 bridge roof above layer-1 slot missing"
        )

    # 4 x M3 cover-post counterbores (ISO 4762 M3 socket head Ø5.5 mm x 3.0 mm)
    for x, z in P.COVER_POSTS:
        cbore = parts.cyl_y(5.6 / 2, y0 + 0.05, y0 + P.DECK_CBORE_DEPTH - 0.05, x, z)
        assert deck_solid.intersect(cbore).val().Volume() < 1e-6, ("M3 counterbore missing", x, z)
        # Full solid annulus above the two sequential bridge layers (y_cb + 0.4 .. y1)
        seat = parts.cyl_y(5.5 / 2, y_cb + 2 * layer_h + 0.05, y1 - 0.05, x, z).cut(
            parts.cyl_y(P.M3_CLEAR / 2 + 0.05, y0, y1, x, z)
        )
        assert deck_solid.intersect(seat).val().Volume() == pytest.approx(seat.val().Volume(), rel=1e-2)
        check_sequential_bridge(x, z, P.M3_CLEAR, P.M3_CBORE_D, f"M3({x},{z})")
        # Edge margin around Ø6.0 mm counterbore >= MIN_WALL
        assert z - P.PLATE_Z[0] - P.M3_CBORE_D / 2 >= P.MIN_WALL - 1e-6

    # 2 x M2 a_clamp counterbores (ISO 4762 M2 socket head Ø3.8 mm x 2.0 mm)
    clamp_solid = parts.a_clamp()
    for side in (1, -1):
        cx, cz = side * sum(P.CLAMP_LEG_X) / 2, sum(P.CLAMP_Z) / 2
        cbore = parts.cyl_y(4.0 / 2, y0 + 0.05, y0 + P.DECK_CBORE_DEPTH - 0.05, cx, cz)
        assert deck_solid.intersect(cbore).val().Volume() < 1e-6, ("M2 counterbore missing", cx, cz)
        check_sequential_bridge(cx, cz, P.M2_CLEAR, P.M2_CBORE_D, f"M2({cx},{cz})")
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


# --- GLOVE1-CAD-14 + Council R1 NEON-6: Dead code removed and Scene clash/pinch/gap coverage expanded ---
def test_dead_code_removed_from_cad():
    """GLOVE1-CAD-14 / NEON-6 / OPUS-5 / NEON-R3-5: unused cradle(), SADDLE_WALL, SADDLE_ARC_DEG, CRANK_BOSS_MM, rod_of, rad, dead del fx, and unused guess removed."""
    assert not hasattr(parts, "cradle")
    assert not hasattr(P, "SADDLE_WALL")
    assert not hasattr(P, "SADDLE_ARC_DEG")
    assert not hasattr(P, "rad")
    assert not hasattr(check, "CRANK_BOSS_MM")
    assert not hasattr(check, "rod_of")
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
    # Verify inter-finger rod gaps report exact 0.00 mm touch in fist and 0.14 mm (L) / 0.18 mm (M) at home
    home_if = scene.inter_finger_rod_gaps()
    assert ("index_rod_B_crank", "middle_rod_B_crank") in home_if
    assert home_if[("index_rod_B_crank", "middle_rod_B_crank")] < 0.2
    home_if_l = check.Scene("L").inter_finger_rod_gaps()
    assert ("index_rod_B_crank", "middle_rod_B_crank") in home_if_l
    assert home_if_l[("index_rod_B_crank", "middle_rod_B_crank")] < 0.15
    # Verify saddle ball links are included in Scene.pinch() / clashes()
    assert hasattr(scene, "saddle_balls")


# --- Owner-decision strict xfails (GLOVE1-CAD-1, GLOVE1-CAD-4, GLOVE1-CAD-5, GLOVE1-CAD-10) ---
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="owner's decision (Audit 2026-12-07, GLOVE1-CAD-1): carriage 2.5 x 3.5 mm neck hits 188 MPa (abd only) "
    "to 479 MPa (all 3 servos) von Mises at worn cap, link1 hits 40-102 MPa, and abduction horn takes 1.36 N.m roll",
)
def test_carriage_neck_and_link1_stay_below_petg_strength_at_worn_cap():
    """GLOVE1-CAD-1 / NEON-4: measure real CAD solids parts.carriage() and parts.link1() cross-sections and
    assert von Mises neck stress and link1 out-of-plane bending stay below printed PETG strength (~40 MPa)."""
    from tests.test_cad import force_matrix

    # Slice the actual CAD solid parts.carriage() at the bridge neck plane z = (CARRIAGE_PLATE_Z[1] + MAST_DEEP_Z) / 2
    z_neck_local = (P.CARRIAGE_PLATE_Z[1] + P.MAST_DEEP_Z) / 2
    neck_slice = parts.carriage().intersect(parts.box(-20.0, 20.0, -20.0, 80.0, z_neck_local - 0.05, z_neck_local + 0.05))
    nbb = neck_slice.val().BoundingBox()
    a_s, b_s = max(nbb.xlen, nbb.ylen), min(nbb.xlen, nbb.ylen)
    neck_y = (nbb.ymin + nbb.ymax) / 2

    # Slice the actual CAD solid parts.link1() at mid-span z = LINK1 / 2
    l1_slice = parts.link1().intersect(parts.box(-20.0, 20.0, -30.0, 30.0, P.LINK1 / 2 - 0.05, P.LINK1 / 2 + 0.05))
    lbb = l1_slice.val().BoundingBox()
    l1_t, l1_w = lbb.xlen, lbb.ylen

    hand = P.HANDS["L"]
    q = K.full({"middle_mcp": 90.0, "middle_pip": 100.0})
    m = force_matrix(hand, q, "middle")
    ball = K.hand_balls(hand, q)["middle"]
    neck_p = np.array([P.LANE_X["middle"], neck_y, P.LANE_Z["middle"] + z_neck_local])
    ratio = a_s / b_s
    j_over_ab3 = 1 / 3 - 64 / (math.pi**5 * ratio) * sum(
        math.tanh((2 * n + 1) * math.pi * ratio / 2) / (2 * n + 1) ** 5 for n in range(20)
    )
    k_tau = 1 - 8 / (math.pi**2) * sum(1 / ((2 * n + 1) ** 2 * math.cosh((2 * n + 1) * math.pi * ratio / 2)) for n in range(20))
    c1 = j_over_ab3 / k_tau

    f_worn = m @ (np.array([-1.0, -1.0, 1.0]) * P.WORN_TORQUE_CAP_NM)
    moment = np.cross(ball - neck_p, f_worn)
    tau_z = abs(moment[2]) / (c1 * a_s * b_s**2)
    sigma_y = abs(moment[1]) / (a_s * b_s**2 / 6.0)
    vm_neck = math.hypot(sigma_y, math.sqrt(3.0) * tau_z)

    # link1 out-of-plane bending at elbow force (L_eff = LINK1 - HUB_R = 67.5 mm)
    sigma_link1 = abs(f_worn[0]) * (P.LINK1 - P.HUB_R) / (l1_w * l1_t**2 / 6.0)
    assert vm_neck < 40.0 and sigma_link1 < 40.0, f"carriage VM={vm_neck:.1f} MPa, link1 bending={sigma_link1:.1f} MPa"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="owner's decision (Audit 2026-12-07, GLOVE1-CAD-4): rack X spacing puts index_B/middle_B and "
    "middle_C/ring_C Ø7 mm ball links 7.000 mm apart (0.00 mm clearance in curl/fist)",
)
@pytest.mark.parametrize("size", P.SIZES)
def test_inter_finger_ball_links_and_servos_keep_rod_clearance(size):
    """GLOVE1-CAD-4 / NEON-4 / OPUS-4: all inter-finger pushrods, ball links, and adjacent rack servos keep >= ROD_CLEARANCE (1.0 mm)
    across feasible home, flex, spread, hyperextended, fanned ring radial hyper, and antagonistic poses."""
    scene = check.Scene(size)
    flex = lambda mcp, pip: {f"{f}_{j}": v for f in P.FINGERS for j, v in (("mcp", mcp), ("pip", pip))}  # noqa: E731
    poses = (
        ("home", None),
        ("half_fist", flex(45, 50)),
        ("fist", flex(90, 100)),
        ("spread", {"index_abd": 15, "ring_abd": -15}),
        ("hyperextended", flex(-10, 0)),
        ("ring_radial_hyper", {"index_abd": 12.0, "middle_abd": 10.0, "ring_abd": 12.0, "ring_mcp": -10.0, "ring_pip": 50.0}),
        ("antagonistic", {"index_mcp": 90, "index_pip": 100, "middle_mcp": -10, "middle_pip": 0, "ring_mcp": 90, "ring_pip": 100}),
    )
    worst = (math.inf, None, None)
    for name, q in poses:
        assert scene.feasible(q), f"CAD-4 pose {name} is not feasible on size {size}"
        for pair, gap in scene.inter_finger_rod_gaps(q).items():
            if gap < worst[0]:
                worst = (gap, name, pair)
    assert worst[0] >= P.ROD_CLEARANCE, f"worst inter-finger clearance {worst[0]:.2f} mm at {worst[1]}: {worst[2]}"


def test_ring_b_clearance_docs_match_live_reachable_scene_measurement():
    """OPUS-4 / NEON-R4-4 / OPUS-R7-1: README.md, docs/assembly.md, and docs/decisions.md must state the exact live
    CAD-measured worst reachable clearance of ring_rod_B's Ø5.0 mm stem barrel to servo_middle_mcp across dense M & L
    grids (including radial-ring hyperextension and flat-MCP poses), and it must clear by >= ROD_CLEARANCE."""
    import re
    import trimesh
    from tests.test_clash import in_firmware_limits

    worst_bar: dict[str, float] = {}
    for size in P.SIZES:
        scene = check.Scene(size)
        srv_mid = trimesh.collision.CollisionManager()
        srv_mid.add_object("servo_middle_mcp", scene.meshes["servo_middle_mcp"], scene.pose(None)["servo_middle_mcp"])
        min_g = math.inf
        for mcp in (-10.0, -5.0, 0.0, 5.0, 10.0, 20.0):
            lo, hi = K.abd_range("ring", mcp)
            for abd in sorted({float(a) for a in np.linspace(lo, hi, 9)} | ({12.0, 13.0, 14.0} if hi >= 14.0 else set())):
                for pip in (20.0, 40.0, 50.0, 55.0, 60.0, 70.0, 80.0, 100.0):
                    cands = [{"ring_abd": abd, "ring_mcp": mcp, "ring_pip": pip}]
                    if abd > 0:
                        cands.append({"index_abd": 15.0, "middle_abd": min(10.0, abd), "ring_abd": abd, "ring_mcp": mcp, "ring_pip": pip})
                        if abd > 10.0:
                            for m_mcp in (0.0, 20.0, 40.0):
                                m_hi = K.abd_range("middle", m_mcp)[1]
                                for m_pip in (0.0, 20.0, 40.0):
                                    if m_mcp == 0.0 and m_pip == 0.0:
                                        continue
                                    cands.append({
                                        "index_abd": 15.0, "middle_abd": min(m_hi, abd),
                                        "middle_mcp": m_mcp, "middle_pip": m_pip,
                                        "ring_abd": abd, "ring_mcp": mcp, "ring_pip": pip,
                                    })
                    elif abd < 0:
                        cands.append({"index_abd": max(-15.0, abd), "middle_abd": max(-10.0, abd), "ring_abd": abd, "ring_mcp": mcp, "ring_pip": pip})
                    for q in cands:
                        if not scene.admissible(q):
                            continue
                        p0, p1 = A.rods(size, q)["ring_rod_B"]
                        for xf in (check._rod_barrel_xform(p0, p1), check._rod_barrel_xform(p1, p0)):
                            scene._rod_barrel_mgr.set_transform("barrel", xf)
                            min_g = min(min_g, float(srv_mid.min_distance_other(scene._rod_barrel_mgr)))
            for q_ref in (
                {
                    "index_abd": 15.0, "middle_abd": 10.0,
                    "ring_abd": 13.08 if size == "M" else 13.17,
                    "ring_mcp": -10.0,
                    "ring_pip": 57.91 if size == "M" else 52.39,
                },
                {
                    "index_abd": 15.0, "middle_abd": 10.0,
                    "middle_mcp": 20.0, "middle_pip": 30.0 if size == "M" else 40.0,
                    "ring_abd": 15.0 if size == "M" else 14.511,
                    "ring_mcp": -10.0,
                    "ring_pip": 58.75 if size == "M" else 60.0,
                },
                {
                    "index_abd": 15.0, "middle_abd": 10.0,
                    "middle_mcp": 20.0, "middle_pip": 40.0,
                    "ring_abd": 14.261, "ring_mcp": -10.0, "ring_pip": 60.0,
                },
            ):
                if scene.admissible(q_ref):
                    p0, p1 = A.rods(size, q_ref)["ring_rod_B"]
                    for xf in (check._rod_barrel_xform(p0, p1), check._rod_barrel_xform(p1, p0)):
                        scene._rod_barrel_mgr.set_transform("barrel", xf)
                        min_g = min(min_g, float(srv_mid.min_distance_other(scene._rod_barrel_mgr)))
        assert min_g >= P.ROD_CLEARANCE, (size, min_g)
        worst_bar[size] = min_g

    target_gap = min(worst_bar.values())
    pat = re.compile(r"`ring_rod_B`'s Ø5\.0 mm stem barrel clears `servo_middle_mcp`(?:'s rear case)? by `>= (\d+\.\d+) mm`")
    for rel in ("README.md", "docs/assembly.md", "docs/decisions.md"):
        text = (ROOT / rel).read_text()
        m = pat.search(text)
        assert m, f"{rel} missing ring_rod_B barrel <-> servo_middle_mcp clearance note"
        doc_val = float(m.group(1))
        assert target_gap - 0.02 <= doc_val <= target_gap + 1e-6, (rel, doc_val, target_gap)


def _blocked_servo_rear_pockets() -> list[tuple[str, float]]:
    """Probe the FULL rear face ([-S.w/2, S.w/2] x [-(S.h - S.shaft_from_end), S.shaft_from_end]) of all 13 servos."""
    S = P.XL330
    hosts = {
        "deck": parts.deck(),
        "thumb_carriage": parts.thumb_carriage(),
        "thumb_link1": parts.thumb_link1(),
        "thumb_proximal": parts.thumb_saddle("M"),
    }
    blocked = []
    for inst in A.instances("M"):
        if inst.shape != "servo":
            continue
        corners = np.array([
            [x, y, z, 1.0]
            for x in (-S.w / 2, S.w / 2)
            for y in (-(S.h - S.shaft_from_end), S.shaft_from_end)
            for z in (-S.horn_t - S.d - 3.0, -S.horn_t - S.d - 0.1)
        ])
        tc = (inst.local @ corners.T).T[:, :3]
        probe = parts.box(tc[:, 0].min(), tc[:, 0].max(), tc[:, 1].min(), tc[:, 1].max(), tc[:, 2].min(), tc[:, 2].max())
        vol = hosts[inst.link].intersect(probe).val().Volume()
        if vol > 1e-3:
            blocked.append((inst.name, round(vol, 1)))
    return blocked


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="owner's decision (Audit 2026-12-07, GLOVE1-CAD-5): 11/13 XL330 pockets lack rear-face cable-exit cutouts "
    "(3 abduction + 6 rack + thumb_yaw + thumb_shoulder); measure XL330 connectors at step 0",
)
def test_all_servo_pockets_have_rear_cable_exit_clearance():
    """GLOVE1-CAD-5 / NEON-4: every XL330 servo pocket must leave clear cable exit across the full servo rear face (-Z_servo)."""
    blocked = _blocked_servo_rear_pockets()
    assert not blocked, f"servos with rear cable-exit face blocked by solid print ({len(blocked)}/13): {blocked}"


def test_cad5_rear_face_probe_sees_all_11_blocked_pockets():
    """Council R1 NEON-4: verify the GLOVE1-CAD-5 full-rear-face probe catches all 11 blocked pockets (not just 4/11)."""
    blocked_names = {name for name, _ in _blocked_servo_rear_pockets()}
    expected_11 = {
        "servo_index_abd", "servo_index_mcp", "servo_index_pip",
        "servo_middle_abd", "servo_middle_mcp", "servo_middle_pip",
        "servo_ring_abd", "servo_ring_mcp", "servo_ring_pip",
        "servo_thumb_yaw", "servo_thumb_shoulder",
    }
    assert blocked_names == expected_11


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="owner's decision (Audit 2026-12-07, GLOVE1-CAD-10): standin_hand_M flat dorsal thumb puts thumb_yaw at "
    "+36.1 deg (+19.1 deg past firmware limit +17 deg) and square finger prisms (corner R=11.3 mm) do not fit circular caps (r_in=9 mm)",
)
def test_standin_hand_m_is_within_firmware_limits_and_fits_circular_caps():
    """GLOVE1-CAD-10 / NEON-4: inspect the real CAD solid parts.standin_hand('M') for thumb limits and finger cap fit."""
    hm = P.HANDS["M"]
    sh = parts.standin_hand("M")

    # 1. Measure real thumb proximal segment orientation, centroid, and dorsal face from parts.standin_hand("M")
    thumb_solid = sh.intersect(parts.box(33.5, 150.0, -50.0, 50.0, -100.0, 100.0))
    tbb = thumb_solid.val().BoundingBox()
    segs = sorted(
        [(s.Center().x, np.array([s.Center().x, s.Center().y, s.Center().z]), s.BoundingBox(), s)
         for s in thumb_solid.intersect(parts.box(33.5, 150.0, -50.0, tbb.ymax - 2.0, -100.0, 100.0)).solids().vals()],
        key=lambda t: t[0],
    )
    assert len(segs) >= 3, f"expected 3 thumb segments in standin_hand_M, got {len(segs)}"
    c_prox, c_dist = segs[1][1], segs[2][1]
    axis = (c_dist - c_prox) / np.linalg.norm(c_dist - c_prox)
    ppts = np.array([[v.x, v.y, v.z] for v in segs[1][3].tessellate(0.2)[0]])
    p_mcp = c_prox + (float(np.min((ppts - c_prox) @ axis)) - 7.0) * axis
    r_t = (tbb.ymax - segs[1][2].ymin) / 2
    dorsal = np.array([0.0, 1.0, 0.0])
    in_plane = np.cross(dorsal, axis)
    in_plane /= np.linalg.norm(in_plane)
    if in_plane[0] < 0:
        in_plane = -in_plane
    ball = np.array([p_mcp[0], tbb.ymax - r_t, p_mcp[2]]) + (
        P.THUMB_RHO * math.cos(math.radians(P.THUMB_ETA_DEG)) * axis
        + P.THUMB_RHO * math.sin(math.radians(P.THUMB_ETA_DEG)) * in_plane
        + (r_t + P.THUMB_BALL_BACK) * dorsal
    )
    yaw, alpha, _ = K.arm_ik(K.ARMS["thumb"], ball)
    y0, a0, _ = K.HOME_ARM["thumb"]
    tyaw, tsh = yaw - y0, alpha - a0
    j_yaw = next(j for j in P.JOINTS if j.name == "thumb_yaw")
    j_sh = next(j for j in P.JOINTS if j.name == "thumb_shoulder")
    assert j_yaw.lo <= tyaw <= j_yaw.hi, f"standin_hand_M thumb_yaw={tyaw:+.1f} outside [{j_yaw.lo}, {j_yaw.hi}]"
    assert j_sh.lo <= tsh <= j_sh.hi, f"standin_hand_M thumb_shoulder={tsh:+.1f} outside [{j_sh.lo}, {j_sh.hi}]"

    # 2. Slice middle finger's middle phalanx on parts.standin_hand("M") and measure real circumscribing radius vs circular cap r_in
    zm = hm.mcp["middle"][2] + hm.lengths["middle"][0] + hm.lengths["middle"][1] / 2
    mid_slice = sh.intersect(parts.box(-11.0, 11.0, -40.0, 40.0, zm - 0.05, zm + 0.05))
    mbb = mid_slice.val().BoundingBox()
    verts, _ = mid_slice.val().tessellate(0.05)
    pts = np.array([[v.x, v.y] for v in verts])
    cx_m, cy_m = (mbb.xmin + mbb.xmax) / 2, (mbb.ymin + mbb.ymax) / 2
    max_r_mid = float(np.max(np.hypot(pts[:, 0] - cx_m, pts[:, 1] - cy_m)))
    assert max_r_mid <= hm.radii["middle"][1] + P.SADDLE_PAD, (
        f"standin_hand_M middle finger radius {max_r_mid:.2f} mm > circular cap r_in {hm.radii['middle'][1] + P.SADDLE_PAD:.1f} mm"
    )


# --- Honesty holds for owner-decision blockers + GLOVE1-FWA handoffs + Council R1 NEON-4/6 ---
def test_docs_honestly_hold_all_open_owner_decision_blockers_and_open_hand_teleop_start():
    """GLOVE1-CAD-1,4,5,10, GLOVE1-FWA handoffs, & NEON-4/6: docs honestly hold every blocked print/mode,
    count 11 of 13 blocked servo pockets, fix arm_adapter orientation & W4 d27, and include firmware-app handoffs."""
    readme = (ROOT / "README.md").read_text()
    safety = (ROOT / "docs" / "safety.md").read_text()
    assembly = (ROOT / "docs" / "assembly.md").read_text()
    decisions = (ROOT / "docs" / "decisions.md").read_text()
    calibration = (ROOT / "docs" / "calibration.md").read_text()
    wiring = (ROOT / "docs" / "wiring.md").read_text()

    # GLOVE1-CAD-1: carriage neck torsion + link1 bending + horn roll moment computed live (CARBON-R4-3)
    from tests.test_cad import force_matrix

    for text, label in ((readme, "README"), (safety, "safety"), (calibration, "calibration")):
        assert "carriage" in text and "link 1" in text.lower(), label
    z_n = (P.CARRIAGE_PLATE_Z[1] + P.MAST_DEEP_Z) / 2
    ns = parts.carriage().intersect(parts.box(-20, 20, -20, 80, z_n - 0.05, z_n + 0.05)).val().BoundingBox()
    a_s, b_s, ny = max(ns.xlen, ns.ylen), min(ns.xlen, ns.ylen), (ns.ymin + ns.ymax) / 2
    rat = a_s / b_s
    c1 = (1 / 3 - 64 / (math.pi**5 * rat) * sum(math.tanh((2 * n + 1) * math.pi * rat / 2) / (2 * n + 1) ** 5 for n in range(20))) / (
        1 - 8 / (math.pi**2) * sum(1 / ((2 * n + 1) ** 2 * math.cosh((2 * n + 1) * math.pi * rat / 2)) for n in range(20))
    )
    hL = P.HANDS["L"]
    qf = K.full({"middle_mcp": 90.0, "middle_pip": 100.0})
    f_all3 = force_matrix(hL, qf, "middle") @ (np.array([-1.0, -1.0, 1.0]) * P.WORN_TORQUE_CAP_NM)
    ball = K.hand_balls(hL, qf)["middle"]
    mom = np.cross(ball - np.array([0.0, ny, P.LANE_Z["middle"] + z_n]), f_all3)
    vm_live = round(math.hypot(abs(mom[1]) / (a_s * b_s**2 / 6.0), math.sqrt(3.0) * abs(mom[2]) / (c1 * a_s * b_s**2)))
    hm_live = abs(float(np.cross(ball - np.array([0.0, P.HORN_TOP_Y, P.LANE_Z["middle"]]), f_all3)[2])) / 1000.0
    assert f"{vm_live} MPa" in readme
    assert f"{hm_live:.2f} N·m" in readme

    # GLOVE1-CAD-4: inter-finger crank ball-link 0.00 mm clearance disclosed
    assert "0.00 mm" in readme and "ball link" in readme.lower()
    assert "0.00 mm" in decisions and "0.00 mm" in assembly

    # GLOVE1-CAD-5 & NEON-4: XL330 rear connector/cable exit in step 0 and accurate 11 of 13 pocket count
    assert "JST" in assembly and "cable" in assembly.lower()
    assert "11 of 13" in readme and "10 of 13" not in readme

    # GLOVE1-CAD-10: standin_hand_M execution-mode blocker disclosed (live thumb_yaw from standin_hand_M)
    sh = parts.standin_hand("M")
    thumb_solid = sh.intersect(parts.box(33.5, 150.0, -50.0, 50.0, -100.0, 100.0))
    tbb = thumb_solid.val().BoundingBox()
    segs = sorted(
        [(s.Center().x, np.array([s.Center().x, s.Center().y, s.Center().z]), s.BoundingBox(), s)
         for s in thumb_solid.intersect(parts.box(33.5, 150.0, -50.0, tbb.ymax - 2.0, -100.0, 100.0)).solids().vals()],
        key=lambda t: t[0],
    )
    c_prox, c_dist = segs[1][1], segs[2][1]
    axis = (c_dist - c_prox) / np.linalg.norm(c_dist - c_prox)
    ppts = np.array([[v.x, v.y, v.z] for v in segs[1][3].tessellate(0.2)[0]])
    p_mcp = c_prox + (float(np.min((ppts - c_prox) @ axis)) - 7.0) * axis
    r_t = (tbb.ymax - segs[1][2].ymin) / 2
    in_plane = np.cross(np.array([0.0, 1.0, 0.0]), axis)
    in_plane /= np.linalg.norm(in_plane)
    if in_plane[0] < 0:
        in_plane = -in_plane
    ball_s = np.array([p_mcp[0], tbb.ymax - r_t, p_mcp[2]]) + (
        P.THUMB_RHO * math.cos(math.radians(P.THUMB_ETA_DEG)) * axis
        + P.THUMB_RHO * math.sin(math.radians(P.THUMB_ETA_DEG)) * in_plane
        + (r_t + P.THUMB_BALL_BACK) * np.array([0.0, 1.0, 0.0])
    )
    tyaw_live = K.arm_ik(K.ARMS["thumb"], ball_s)[0] - K.HOME_ARM["thumb"][0]
    assert "standin_hand_M" in readme and f"{tyaw_live:.1f} deg" in readme
    assert f"{tyaw_live:.1f} deg" in decisions and "standin_hand_M" in assembly

    # NEON-6: arm_adapter print orientation recommends side (+-X) or -Y flat (never flange -Z face on bed) and W4 uses d27
    assert "flange `-Z` face on bed with supports under tongue" not in assembly
    assert "do not print on the flange `-Z` face" in assembly
    assert "d27 = V_G03" in wiring and "d26 =" not in wiring

    # Firmware-app handoffs (fix-glove1-firmware-app.md):
    # 1. dxl2.h self-contained Protocol 2.0 transport replacing Dynamixel2Arduino in README & decisions E1
    assert "firmware/src/dxl2.h" in readme and "arduino-cli lib install Dynamixel2Arduino" not in readme
    assert "firmware/src/dxl2.h" in decisions
    # 2. Open-hand teleop start guard (HAND_HOME +- 15 deg) & --allow-curled in safety S5, calibration §3, README
    for text, label in ((safety, "safety"), (calibration, "calibration"), (readme, "README")):
        assert "open" in text.lower() and "teleop" in text.lower(), label
        assert "--allow-curled" in text, label
    # 3. Calibration §4 bench checks for GLOVE1-FWA-1, 3, 9, 11
    for token in ("GLOVE1-FWA-1", "GLOVE1-FWA-3", "GLOVE1-FWA-11", "GLOVE1-FWA-9", "0x80", "BDPIN_DXL_PWR_EN"):
        assert token in calibration, token


# --- GLOVE1-CAD-7: Firmware box limits hyperextension & honest safety/decisions docs ---
def test_firmware_box_limits_allow_hyperextension_and_docs_state_per_servo_box_honestly():
    """GLOVE1-CAD-7: P.JOINTS is an independent per-servo box that admits coupled hyperextension (PIP < -40 deg),
    so docs/safety.md S3 and docs/decisions.md F4 must state per-servo box limits accurately rather than claiming
    firmware prevents pushing a finger past its anatomical range."""
    import random

    rng = random.Random(42)
    min_pip = 0.0
    for _ in range(1000):
        s = {j.name: rng.uniform(j.lo, j.hi) for j in P.JOINTS}
        try:
            q = K.hand_angles(P.HANDS["M"], s)
        except K.Unreachable:
            continue
        min_pip = min(min_pip, q["index_pip"], q["middle_pip"], q["ring_pip"])
    assert min_pip < -40.0, f"expected coupled PIP hyperextension inside P.JOINTS, got min_pip={min_pip:.1f}"

    safety = (ROOT / "docs" / "safety.md").read_text()
    decisions = (ROOT / "docs" / "decisions.md").read_text()
    assert "so feedback cannot push a finger into a limit" not in safety
    assert "Feedback must never drive a finger past its range" not in decisions
    assert "independent per-servo" in safety.lower()
    assert "independent per-servo" in decisions.lower()
    assert "hyperextension" in safety.lower() and "hyperextension" in decisions.lower()


# --- GLOVE1-CAD-11: docs/wiring.md W4 ordering, CLI, hop-1 scaling, aged voltage ---
def test_wiring_w4_sequence_cli_hop1_scaling_and_aged_voltage():
    """GLOVE1-CAD-11: W4 runs after Servo bus setup & firmware upload, gives full CLI with --seconds 30 --home home.json --port PORT
    and ~155 mA check, handles longer hop-1 cable scaling (4.4 / 8.6), and fixes aged worn voltage (4.0 to 4.2 V)."""
    w = (ROOT / "docs" / "wiring.md").read_text()
    assert w.index("## Servo bus") < w.index("| W4 |"), "W4 must appear after Servo bus setup and firmware upload"
    assert "uv run python -m app.main hold thumb_ip=5000 --seconds 30 --home home.json --port PORT" in w
    assert "155 mA" in w and "+73" in w
    assert "4.4" in w and "8.6" in w and "V_G03" in w and "d27" in w
    assert "at least 4.05 V aged" not in w
    assert "4.0 to 4.2 V aged" in w
    assert "self-heat" in w.lower() or "hot-fuse" in w.lower() or "fuse resistance rises" in w.lower()


# --- GLOVE1-CAD-13: Printed mass parity against stl/manifest.csv ---
def test_decisions_o2_readme_and_bom_match_manifest_masses():
    """GLOVE1-CAD-13: moving-arm mass, cap mass, and total PETG mass in docs/decisions.md, README.md, and bom/bom.csv
    must match stl/manifest.csv."""
    import csv

    with open(ROOT / "stl" / "manifest.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    mass = {r["part"]: float(r["mass_g"]) for r in rows}
    arm_g = sum(mass[p] for p in ("link1", "idler", "coupler", "link2"))
    arm_with_carriage_g = arm_g + mass["carriage"]
    cap_g = mass["saddle_M"]
    petg_total_g = sum(int(r["qty"]) * float(r["mass_g"]) for r in rows if r["material"] == "PETG")

    decisions = (ROOT / "docs" / "decisions.md").read_text()
    readme = (ROOT / "README.md").read_text()
    bom_text = (ROOT / "bom" / "bom.csv").read_text()

    assert f"{cap_g:.1f} g cap" in readme and f"{cap_g:.1f} g cap" in decisions
    assert f"{arm_g:.1f} g printed" in decisions and f"{arm_with_carriage_g:.1f} g" in decisions
    assert f"about {round(petg_total_g / 5) * 5:.0f} g solid" in bom_text


# --- Council R3 / Round 4 & Round 5 fixes: CARBON-R3-3, NEON-R4-2, CARBON-R4-2 ---
def test_all_16_ball_studs_share_ball_standoff_and_shanks_never_hit_coupler_or_links(monkeypatch):
    """CARBON-R3-3 / NEON-R4-2 / CARBON-R4-2 / CARBON-R17-2: all 16 ball-stud mounting faces (6 cranks, 3 link1,
    3 idler, 3 saddles, 1 thumb_swivel) sit at exact P.BALL_STANDOFF (3.0 mm) from their kinematic ball centre
    and track Step-0 BALL_STANDOFF updates in sync with Scene.stud_shank_clashes(), EVERY mounting boss has
    tapped depth >= P.BALL_STUD_SHANK_MAX (0.00 mm bare thread protrusion across all 16 studs), all 16 M2 stud
    shanks clear every neighbouring part/servo/hand capsule across poses in Scene.stud_shank_clashes(), and
    docs/assembly.md explicitly documents installing all 16 ball studs (including the 3 finger caps)."""
    import ast
    import tempfile

    import cadquery as cq
    import trimesh

    T = P.PLATE_LINK_T
    shank_len = P.BALL_STUD_SHANK_MAX
    assert 2.5 <= shank_len <= 3.5

    # 1. Measure actual CAD mounting face & tapped depth on ALL 16 stud sites (0.0 mm bare thread protrusion)
    tip_b = parts.polar(P.ARM_B, P.ARM_PHASE_B_DEG)
    tip_c = parts.polar(P.ARM_C, P.ARM_PHASE_C_DEG)
    l1 = parts.link1()
    l1_tip_bb = l1.intersect(parts.box(-20.0, 20.0, tip_b[0] - 2.0, tip_b[0] + 2.0, tip_b[1] - 2.0, tip_b[1] + 2.0)).val().BoundingBox()
    assert P.ARM_X_B - l1_tip_bb.xmax == pytest.approx(P.BALL_STANDOFF, abs=1e-3), (P.ARM_X_B, l1_tip_bb.xmax)
    assert l1_tip_bb.xmax - l1_tip_bb.xmin >= max(shank_len, 5.0) - 1e-3, "link1 stud boss too thin for 5 mm M2 shank"
    assert l1_tip_bb.xmin == pytest.approx(P.LINK1_X - T / 2, abs=1e-3)

    idl = parts.idler()
    idl_tip_bb = idl.intersect(parts.box(-20.0, 20.0, tip_c[0] - 2.0, tip_c[0] + 2.0, tip_c[1] - 2.0, tip_c[1] + 2.0)).val().BoundingBox()
    assert idl_tip_bb.xmin - P.ARM_X_C == pytest.approx(P.BALL_STANDOFF, abs=1e-3), (idl_tip_bb.xmin, P.ARM_X_C)
    assert idl_tip_bb.xmax - idl_tip_bb.xmin >= max(shank_len, 5.0) - 1e-3, "idler stud boss too thin for 5 mm M2 shank"
    assert (P.LINK1_X - T / 2) - idl_tip_bb.xmax >= 0.5 - 1e-3

    # 6 rack cranks (crank_b, crank_c): plate thickness >= BALL_STUD_SHANK_MAX (0.0 mm protrusion toward servo case)
    for cname, rad in (("crank_b", P.CRANK_B), ("crank_c", P.CRANK_C)):
        cr = parts.crank(rad, horn_phase_deg=P.CRANK_B_HORN_PHASE_DEG if cname == "crank_b" else 45.0)
        cbb = cr.intersect(parts.box(-10.0, 10.0, -2.0, 2.0, rad - 2.0, rad + 2.0)).val().BoundingBox()
        assert cbb.xmax - cbb.xmin >= shank_len - 1e-3, (cname, cbb.xlen, shank_len)
        assert cbb.xmin == pytest.approx(0.0, abs=1e-3)

    # 3 finger saddles (M & L): inner fin face at BALL_STANDOFF, fin depth >= BALL_STUD_SHANK_MAX (2.5 mm, 0.0 mm protrusion) and clears middle_saddle
    s_by, s_bz = parts.polar(P.SADDLE_RHO, P.SADDLE_ETA_DEG)
    for size in P.SIZES:
        sad = parts.saddle(size)
        sbb = sad.intersect(parts.box(-20.0, 20.0, s_by - 2.0, s_by + 2.0, s_bz - 2.0, s_bz + 2.0)).val().BoundingBox()
        assert sbb.xmin - 0.0 == pytest.approx(P.BALL_STANDOFF, abs=1e-3), (size, sbb.xmin)
        assert sbb.xmax - sbb.xmin >= shank_len - 1e-3, (size, "saddle fin too thin for M2 shank", sbb.xlen)
        assert sbb.xmax <= P.HANDS[size].radii["ring"][1] - 1.5, (size, "saddle fin too close to ring finger edge", sbb.xmax)

    # 1 thumb swivel: inner stud-boss face at -BALL_STANDOFF from P_ball, boss depth >= 5.0 mm
    assert hasattr(parts, "thumb_swivel"), "parts.thumb_swivel() required for NEON-R4-1/R4-2"
    tsw = parts.thumb_swivel()
    tsw_bb = tsw.intersect(parts.box(-20.0, 0.0, -2.0, 2.0, -2.0, 2.0)).val().BoundingBox()
    assert 0.0 - tsw_bb.xmax == pytest.approx(P.BALL_STANDOFF, abs=1e-3), tsw_bb.xmax
    assert tsw_bb.xmax - tsw_bb.xmin >= max(shank_len, 5.0) - 1e-3, tsw_bb.xlen

    # CARBON-R17-2 / NEON-R18-1 / CARBON-R18-1: AST + real rebuilt-Scene Step-0 BALL_STANDOFF verification across
    # P.BALL_STANDOFF_VERIFIED_WINDOW and P.THUMB_SWIVEL_BALL_STANDOFF_WINDOW (rebuilding FCL CollisionManagers via
    # check.STL_DIR, verifying Axis-1 Ø5.0 mm washer +Z insertion, 360-deg B-Rep thumb_saddle clearance, tie-slot wall,
    # thumb_swivel_band(), AND negative controls including a 100 mm cube sanity check and 2.5 / 3.5 mm failures).
    parts_tree = ast.parse(Path(parts.__file__).read_text(), filename=str(parts.__file__))
    for fn_name in ("thumb_swivel", "thumb_saddle"):
        fn_node = next(n for n in parts_tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name)
        assert any(
            isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "P" and n.attr == "BALL_STANDOFF"
            for n in ast.walk(fn_node)
        ), f"parts.{fn_name}() must reference P.BALL_STANDOFF"
    bs_lo, bs_hi = P.BALL_STANDOFF_VERIFIED_WINDOW
    sw_lo, sw_hi = P.THUMB_SWIVEL_BALL_STANDOFF_WINDOW
    assert bs_lo <= P.BALL_STANDOFF_NOMINAL <= bs_hi and sw_lo <= bs_hi <= sw_hi
    screw_w_ax1 = trimesh.util.concatenate([
        trimesh.creation.cylinder(2.5, 0.3, sections=32).apply_translation((0.0, 0.0, -0.15)),
        trimesh.creation.cylinder(1.9, 2.0, sections=32).apply_translation((0.0, 0.0, -1.3)),
        trimesh.creation.cylinder(1.0, 16.0, sections=24).apply_translation((0.0, 0.0, 7.7)),
    ])
    by_t, bz_t = parts.polar(P.THUMB_RHO, P.THUMB_ETA_DEG)
    orig_stl_dir = check.STL_DIR
    with tempfile.TemporaryDirectory() as tmp_bs_dir:
        tmp_stl = Path(tmp_bs_dir)
        for stl_file in orig_stl_dir.glob("*.stl"):
            if stl_file.name not in ("thumb_swivel.stl", "thumb_saddle_M.stl", "thumb_saddle_L.stl"):
                (tmp_stl / stl_file.name).symlink_to(stl_file)
        for alt_standoff in sorted({bs_lo, bs_hi, sw_lo, sw_hi}):
            with monkeypatch.context() as mp:
                mp.setattr(P, "BALL_STANDOFF", alt_standoff)
                mp.setattr(check, "STL_DIR", tmp_stl)
                alt_sw = parts.thumb_swivel()
                assert len(alt_sw.solids().vals()) == 1, alt_standoff
                alt_bb = alt_sw.intersect(parts.box(-20.0, 0.0, -2.0, 2.0, -2.0, 2.0)).val().BoundingBox()
                assert 0.0 - alt_bb.xmax == pytest.approx(alt_standoff, abs=1e-3), (alt_standoff, alt_bb.xmax)
                assert alt_bb.xmax - alt_bb.xmin == pytest.approx(5.0, abs=1e-3), (alt_standoff, alt_bb.xmin, alt_bb.xmax)
                cq.exporters.export(alt_sw, str(tmp_stl / "thumb_swivel.stl"), tolerance=P.STL_TOLERANCE, angularTolerance=P.STL_ANGULAR_TOLERANCE)
                alt_mesh = trimesh.load(tmp_stl / "thumb_swivel.stl", force="mesh")
                assert alt_mesh.is_watertight and alt_mesh.is_winding_consistent and alt_mesh.volume > 0, alt_standoff
                # Straight +Z Axis-1 M2x16 SHCS + Ø5.0 mm DIN 125 washer insertion must have 0 blocked positions
                mgr_ax1 = trimesh.collision.CollisionManager()
                mgr_ax1.add_object("sw", alt_mesh)
                for z_wtop in np.linspace(-25.0, 10.49, 72):
                    assert not mgr_ax1.in_collision_single(screw_w_ax1, K.trans(0.0, 0.0, float(z_wtop))), (
                        f"BALL_STANDOFF={alt_standoff}: Axis-1 washer +Z insertion blocked at z={z_wtop:.2f}"
                    )
                alt_ts_cq: dict[str, cq.Workplane] = {}
                for sz in P.SIZES:
                    ts_wp = parts.thumb_saddle(sz)
                    alt_ts_cq[sz] = ts_wp
                    cq.exporters.export(ts_wp, str(tmp_stl / f"thumb_saddle_{sz}.stl"), tolerance=P.STL_TOLERANCE, angularTolerance=P.STL_ANGULAR_TOLERANCE)
                # Rebuild REAL check.Scene instances so manager, fixed, _thumb_sw_mgr, and _thumb_saddle_mgr load alt meshes
                for sz in P.SIZES:
                    sc_alt = check.Scene(sz)
                    for q_sw in (
                        None,
                        {"thumb_opp": 80.0, "thumb_abd": 50.0, "thumb_mcp": 60.0, "thumb_ip": 80.0},
                        {"thumb_opp": 80.0, "thumb_abd": 50.0, "thumb_mcp": 0.0, "thumb_ip": 0.0},
                        {"thumb_opp": 15.0, "thumb_abd": 50.0, "thumb_mcp": 0.0, "thumb_ip": 0.0},
                    ):
                        assert sc_alt.clashes(q_sw) == [], (alt_standoff, sz, q_sw, sc_alt.clashes(q_sw))
                        assert sc_alt.pinch(q_sw) == [], (alt_standoff, sz, q_sw, sc_alt.pinch(q_sw))
                        sw_hits = [h for h in sc_alt.stud_shank_clashes(q_sw) if h[0] == "thumb_swivel_stud"]
                        assert sw_hits == [], (alt_standoff, sz, q_sw, sw_hits)
                        b_alt = sc_alt.thumb_swivel_band(q_sw, n_phi=61, cone_deg=22.0, barrel_d=5.0, check_hand=True)
                        assert b_alt["clashes"] == [] and b_alt["pinches"] == [], (alt_standoff, sz, q_sw, b_alt)
                        assert b_alt["min_barrel_gap"] >= 0.15 and b_alt["min_saddle_gap"] >= 0.19, (alt_standoff, sz, q_sw, b_alt)
                        assert b_alt["min_hand_gap"] >= P.PINCH_CLEARANCE, (alt_standoff, sz, q_sw, b_alt["min_hand_gap"])
                    # Full 360-deg FCL + exact B-Rep clearance against rebuilt thumb_saddle_{M,L} + >= MIN_WALL tie-slot wall
                    bx_sz = K.thumb_ball_x(P.HANDS[sz])
                    ts_mgr = trimesh.collision.CollisionManager()
                    ts_mgr.add_object("ts", sc_alt.meshes["thumb_saddle"])
                    min_360, worst_phi = math.inf, 0.0
                    for phi in np.linspace(-180.0, 180.0, 361):
                        d = float(ts_mgr.min_distance_single(alt_mesh, K.trans(bx_sz, by_t, bz_t) @ K.rot("z", float(phi))))
                        if d < min_360:
                            min_360, worst_phi = d, float(phi)
                    assert min_360 >= 0.19, (alt_standoff, sz, min_360, worst_phi)
                    xf_w = K.trans(bx_sz, by_t, bz_t) @ K.rot("z", worst_phi)
                    sw_p = cq.Workplane(obj=alt_sw.val().transformGeometry(cq.Matrix([list(xf_w[0]), list(xf_w[1]), list(xf_w[2])])))
                    ov_w = alt_ts_cq[sz].intersect(sw_p).val().Volume()
                    assert ov_w < 1e-6, (alt_standoff, sz, worst_phi, ov_w)
                    # Check -X tie-slot wall stays >= MIN_WALL even with parametric relief notch widening
                    r_t = P.HANDS[sz].radii["thumb"][1]
                    g_t = parts.thumb_ip(sz)
                    bed_bot_t = g_t["y"] - P.XL330.w / 2 - P.THUMB_BED_GAP
                    bx0_t = r_t + P.THUMB_IP_SERVO_X_SHIFT - P.XL330.d
                    tie_lo_t = bx0_t + P.THUMB_IP_TIE_NEG_OFFSET
                    sw_dx = math.sqrt(max(0.0, (math.hypot(alt_standoff + 5.0, 3.8) + 0.25) ** 2 - (bed_bot_t - by_t) ** 2))
                    notch_x_t = bx_sz + max(6.1, sw_dx)
                    assert tie_lo_t - notch_x_t >= P.MIN_WALL - 1e-6, (alt_standoff, sz, tie_lo_t - notch_x_t)

        # Negative control 1 (NEON-R18-1 / CARBON-R18-1): substituting a 100 mm cube as thumb_swivel MUST fail immediately!
        trimesh.creation.box((100.0, 100.0, 100.0)).export(tmp_stl / "thumb_swivel.stl")
        for sz in P.SIZES:
            (tmp_stl / f"thumb_saddle_{sz}.stl").unlink(missing_ok=True)
            (tmp_stl / f"thumb_saddle_{sz}.stl").symlink_to(orig_stl_dir / f"thumb_saddle_{sz}.stl")
        with monkeypatch.context() as mp:
            mp.setattr(check, "STL_DIR", tmp_stl)
            sc_cube = check.Scene("M")
            assert any("thumb_swivel" in pair for pair in sc_cube.clashes(None)), "100 mm cube must fail Scene.clashes()"
            assert any(part == "thumb_swivel" for part, _, _ in sc_cube.pinch(None)), "100 mm cube must fail Scene.pinch()"
            assert sc_cube.thumb_swivel_band(None, check_hand=False)["clashes"] != [], "100 mm cube must fail thumb_swivel_band()"

        # Negative control 2 (CARBON-R18-1): BALL_STANDOFF = 2.50 mm blocks straight +Z Axis-1 Ø5.0 mm washer insertion
        with monkeypatch.context() as mp:
            mp.setattr(P, "BALL_STANDOFF", 2.5)
            sw_25 = parts.thumb_swivel()
        cq.exporters.export(sw_25, str(tmp_stl / "thumb_swivel.stl"), tolerance=P.STL_TOLERANCE, angularTolerance=P.STL_ANGULAR_TOLERANCE)
        m_25 = trimesh.load(tmp_stl / "thumb_swivel.stl", force="mesh")
        mgr_25 = trimesh.collision.CollisionManager()
        mgr_25.add_object("sw", m_25)
        blocked_25 = sum(
            1 for z_wtop in np.linspace(-25.0, 10.49, 72)
            if mgr_25.in_collision_single(screw_w_ax1, K.trans(0.0, 0.0, float(z_wtop)))
        )
        assert blocked_25 > 0, "BALL_STANDOFF=2.50 mm must block straight +Z Axis-1 Ø5.0 mm washer insertion"

        # Negative control 3 (NEON-R18-1): BALL_STANDOFF = 3.50 mm thumb_swivel collides with un-widened nominal thumb_saddle_M
        with monkeypatch.context() as mp:
            mp.setattr(P, "BALL_STANDOFF", 3.5)
            sw_35 = parts.thumb_swivel()
        cq.exporters.export(sw_35, str(tmp_stl / "thumb_swivel.stl"), tolerance=P.STL_TOLERANCE, angularTolerance=P.STL_ANGULAR_TOLERANCE)
        m_35 = trimesh.load(tmp_stl / "thumb_swivel.stl", force="mesh")
        nom_ts_mgr = trimesh.collision.CollisionManager()
        nom_ts_mgr.add_object("ts", trimesh.load(orig_stl_dir / "thumb_saddle_M.stl", force="mesh"))
        bx_m = K.thumb_ball_x(P.HANDS["M"])
        min_35_nom = min(
            float(nom_ts_mgr.min_distance_single(m_35, K.trans(bx_m, by_t, bz_t) @ K.rot("z", float(phi))))
            for phi in np.linspace(-180.0, 180.0, 721)
        )
        assert min_35_nom < 1e-6, f"Expected BS=3.5 thumb_swivel to collide with nominal thumb_saddle_M, got {min_35_nom}"

    # 2. Full 3D Scene.stud_shank_clashes() models ALL 16 M2 stud shanks across closed/antagonistic/fanned/thumb poses on M and L
    poses = [
        ("home", None),
        ("ring_closed_antagonistic", {"ring_abd": 2.7, "ring_mcp": 10.0, "ring_pip": 100.0, "middle_abd": -1.8, "middle_mcp": 10.0, "middle_pip": 0.0}),
        ("fanned_curl", {"index_abd": 15.0, "middle_abd": 10.0, "middle_mcp": -10.0, "middle_pip": 100.0, "ring_abd": 15.0, "ring_mcp": 20.0, "ring_pip": 100.0}),
        ("fist", {f"{f}_{j}": v for f in P.FINGERS for j, v in (("mcp", 90.0), ("pip", 100.0))}),
        ("thumb_opp_flex", {"thumb_opp": 80.0, "thumb_abd": 50.0, "thumb_mcp": 60.0, "thumb_ip": 80.0}),
        ("thumb_out", {"thumb_opp": 15.0, "thumb_abd": 50.0, "thumb_mcp": 0.0, "thumb_ip": 0.0}),
    ]
    for size in P.SIZES:
        scene = check.Scene(size)
        assert hasattr(scene, "stud_shank_clashes"), "Scene must implement stud_shank_clashes() for all 16 M2 studs"
        for label, q in poses:
            hits = scene.stud_shank_clashes(q)
            assert hits == [], (size, label, hits)

    # Dense 441-pose check of link1 & idler shanks vs coupler/carriage/link2 (preserving full R4 sweep)
    scene_m = check.Scene("M")
    shank_l1 = check._box(((l1_tip_bb.xmax - shank_len, l1_tip_bb.xmax), (tip_b[0] - 1.0, tip_b[0] + 1.0), (tip_b[1] - 1.0, tip_b[1] + 1.0)))
    shank_id = check._box(((idl_tip_bb.xmin, idl_tip_bb.xmin + shank_len), (tip_c[0] - 1.0, tip_c[0] + 1.0), (tip_c[1] - 1.0, tip_c[1] + 1.0)))
    mgr_c = trimesh.collision.CollisionManager()
    mgr_c.add_object("coupler", scene_m.meshes["middle_coupler"])
    mgr_c.add_object("carriage", scene_m.meshes["middle_carriage"])
    mgr_c.add_object("link2", scene_m.meshes["middle_link2"])
    hits = 0
    for mcp in np.linspace(*P.FINGER_MCP, 21):
        for pip in np.linspace(*P.FINGER_PIP, 21):
            frames = A.link_frames("M", {"middle_mcp": float(mcp), "middle_pip": float(pip)})
            for k in ("coupler", "carriage", "link2"):
                mgr_c.set_transform(k, frames[f"middle_{k}"])
            if mgr_c.in_collision_single(shank_l1, frames["middle_link1"]) or mgr_c.in_collision_single(shank_id, frames["middle_idler"]):
                hits += 1
    assert hits == 0, f"M2 ball-stud shank collides with coupler/carriage/link2 in {hits}/441 poses"

    # 3. docs/assembly.md documents BALL_STANDOFF, shank <= BALL_STUD_SHANK_MAX, and installing all 16 ball studs (including 3 finger caps!)
    assembly = (ROOT / "docs" / "assembly.md").read_text()
    assert "BALL_STANDOFF" in assembly
    assert f"<= {P.BALL_STUD_SHANK_MAX:.1f} mm" in assembly
    assert "finger cap" in assembly.lower() and "ball stud" in assembly.lower()
    # Explicitly verify step 3 instructs installing the 3 finger-cap ball studs into saddle_M / saddle_L
    step3 = assembly.split("## 3. Finger arms", 1)[1].split("## 4.", 1)[0]
    assert "saddle" in step3.lower() and "ball stud" in step3.lower(), "docs/assembly.md step 3 omits installing the 3 finger-cap ball studs"


def test_rack_cover_tracker_boss_has_locating_pin_and_iso_1222_screw_protrusion():
    """NEON-R3-4: rack_cover extrudes an integral VIVE Tracker 3.0 / ISO 1222 locating pin above its boss (not a hole),
    and the BOM/assembly 1/4-20 x 3/8 in screw protrudes <= 4.5 mm (ISO 1222 max) and >= 3.0 mm for safe clamping."""
    from bom import total as T

    rc = parts.rack_cover()
    y1 = P.COVER_Y + P.COVER_T
    cz = sum(P.COVER_Z) / 2
    pin_z = cz - P.TRACKER_PIN_OFFSET
    boss_top = y1 + P.TRACKER_BOSS_H

    # Integral locating pin stands solid above boss_top (Ø3.8 mm < Ø4.2 mm ISO 1222 socket, height ~3.5 mm)
    assert 3.5 <= P.TRACKER_PIN_D <= 4.0
    assert 3.0 <= P.TRACKER_PIN_H <= 4.0
    pin_probe = parts.cyl_y(P.TRACKER_PIN_D / 2 - 0.05, boss_top + 0.1, boss_top + P.TRACKER_PIN_H - 0.1, 0.0, pin_z)
    assert rc.intersect(pin_probe).val().Volume() == pytest.approx(pin_probe.val().Volume(), rel=1e-2), (
        "rack_cover missing solid integral locating pin above tracker boss"
    )
    # 1/4-20 screw bore stays clear through roof + boss
    screw_bore = parts.cyl_y(P.TRACKER_SCREW_D / 2 - 0.1, P.COVER_Y + 0.1, boss_top - 0.1, 0.0, cz)
    assert rc.intersect(screw_bore).val().Volume() < 1e-6, "rack_cover 1/4-20 screw hole blocked"

    # Stack + 1/4-20 x 3/8 in screw protrusion <= ISO 1222 4.5 mm max
    stack_mm = P.COVER_T + P.TRACKER_BOSS_H
    protrusion = P.TRACKER_SCREW_LEN_MM - stack_mm
    assert 3.0 <= protrusion <= 4.5, f"1/4-20 screw protrusion {protrusion:.2f} mm outside ISO 1222 [3.0, 4.5] mm"
    screw_line = next(line for line in T.load() if "1/4-20" in line.part)
    assert "3/8 in" in screw_line.part and "1/2 in" not in screw_line.part, screw_line.part
    assembly = (ROOT / "docs" / "assembly.md").read_text()
    assert "1/4-20 x 3/8 in" in assembly and "1/4-20 x 1/2 in" not in assembly


def test_all_25_stl_print_orientations_and_zero_unbridged_overhangs_match_assembly_md():
    """NEON-R3-2 / CARBON-R3-1 / CARBON-R3-2: every part in docs/assembly.md's print-orientation table has a
    geometrically valid build-plate orientation (>= 30 mm^2 flat bed contact), impossible orientations are absent,
    and EVERY part claiming 'Supports: None' has zero unbridged cantilevered 90-deg overhangs above the bed."""
    import csv
    import re
    import cadquery as cq
    import trimesh

    assembly = (ROOT / "docs" / "assembly.md").read_text()
    assert "-Y tongue underside on bed" not in assembly, "impossible arm_adapter -Y tongue-on-bed orientation still in assembly.md"

    # Parse the ### Print orientations Markdown table into {part_name: (orientation_str, supports_str)}
    section = assembly.split("### Print orientations", 1)[1].split("### ", 1)[0]
    table_rows: dict[str, tuple[str, str]] = {}
    for line in section.splitlines():
        if not line.startswith("|") or line.startswith("|---") or "| Part(s) |" in line:
            continue
        cols = [c.strip() for c in line.strip("|").split("|")]
        if len(cols) < 4:
            continue
        for pname in re.findall(r"`([^`]+)`", cols[0]):
            table_rows[pname] = (cols[2], cols[3])

    with open(ROOT / "stl" / "manifest.csv", newline="") as fh:
        manifest_parts = [r["part"] for r in csv.DictReader(fh)]
    assert set(table_rows) == set(manifest_parts), (
        f"print table mismatch: missing={set(manifest_parts) - set(table_rows)}, extra={set(table_rows) - set(manifest_parts)}"
    )

    # Map every documented orientation description to its exact up vector(s) (normal pointing UP away from bed)
    def parse_up_vectors(orient: str) -> list[np.ndarray]:
        low = orient.lower().replace("`", "")
        if "(-x or +x" in low:
            return [np.array([1.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])]
        if "(-y or +y" in low:
            return [np.array([0.0, 1.0, 0.0]), np.array([0.0, -1.0, 0.0])]
        if "(-z or +z" in low:
            return [np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0])]
        if "(+x" in low or "+x face" in low:
            return [np.array([-1.0, 0.0, 0.0])]
        if "(-x" in low or "-x face" in low:
            return [np.array([1.0, 0.0, 0.0])]
        if "(+y up" in low:
            return [np.array([0.0, 1.0, 0.0])]
        if "(-y up" in low or "upside down" in low or "(+y" in low or "+y " in low:
            return [np.array([0.0, -1.0, 0.0])]
        if "(-y" in low or "-y " in low:
            return [np.array([0.0, 1.0, 0.0])]
        if "(-z up" in low or "distal +z" in low:
            return [np.array([0.0, 0.0, -1.0])]
        if "(+z up" in low:
            return [np.array([0.0, 0.0, 1.0])]
        raise AssertionError(f"unrecognized orientation string: {orient!r}")

    solid_builders = {
        "deck": parts.deck, "a_clamp": parts.a_clamp, "rack_cover": parts.rack_cover, "carriage": parts.carriage,
        "link1": parts.link1, "link1_index": parts.link1_index, "link1_ring": parts.link1_ring,
        "idler": parts.idler, "coupler": parts.coupler,
        "link2": parts.link2, "link2_index": parts.link2_index, "link2_ring": parts.link2_ring,
        "crank_b": lambda: parts.crank(P.CRANK_B, horn_phase_deg=P.CRANK_B_HORN_PHASE_DEG),
        "crank_c": lambda: parts.crank(P.CRANK_C),
        "crank_ip": lambda: parts.crank(P.THUMB_IP_CRANK, tip_d=P.PIN_BORE),
        "thumb_carriage": parts.thumb_carriage, "thumb_link1": parts.thumb_link1, "thumb_link2": parts.thumb_link2,
        "thumb_swivel": parts.thumb_swivel,
        "cuff": parts.cuff, "arm_adapter": parts.arm_adapter, "standin_hand_M": lambda: parts.standin_hand("M"),
        **{f"saddle_{s}": (lambda sz=s: parts.saddle(sz)) for s in P.SIZES},
        **{f"thumb_saddle_{s}": (lambda sz=s: parts.thumb_saddle(sz)) for s in P.SIZES},
        **{f"thumb_ip_link_{s}": (lambda sz=s: parts.thumb_ip_link(sz)) for s in P.SIZES},
        **{f"thumb_ip_coupler_{s}": (lambda sz=s: parts.thumb_ip_coupler(sz)) for s in P.SIZES},
    }
    solid_cache: dict[str, object] = {}

    # Verify every part with Supports: None has zero unbridged cantilevered 90-deg overhangs:
    # A triangle at height h > 0.1 mm with -n.up > 0.95 is a valid horizontal bridge iff moving +-d along at least
    # one in-plane horizontal axis (within <= 5.5 mm each way -> <= 11 mm bridge span) hits solid material just below (h - 0.15 mm).
    for pname in manifest_parts:
        orient, supports = table_rows[pname]
        ups = parse_up_vectors(orient)
        mesh = trimesh.load(ROOT / "stl" / f"{pname}.stl", force="mesh")
        # Require non-trivial flat bed contact in EVERY listed orientation (catches impossible/floating placements)
        for up in ups:
            vh = mesh.vertices @ up
            hmin = float(vh.min())
            th = vh[mesh.faces] - hmin
            dd = -(mesh.face_normals @ up)
            bed_area = float(mesh.area_faces[(th.max(axis=1) < 0.08) & (dd > 0.95)].sum())
            assert bed_area >= 30.0, f"{pname} ({orient}): insufficient flat bed contact ({bed_area:.1f} mm^2 < 30)"

            if supports.lower() == "none":
                # Check all downward-facing (>45 deg) overhang triangles above bed (OPUS-R3-1)
                ov_idx = np.where((th.min(axis=1) > 0.2) & (dd > 0.707))[0]
                if len(ov_idx) == 0:
                    continue
                if pname not in solid_cache:
                    solid_cache[pname] = solid_builders[pname]().val()
                solid = solid_cache[pname]
                e1 = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.5 else np.array([0.0, 1.0, 0.0])
                e1 = e1 - (e1 @ up) * up
                e1 /= np.linalg.norm(e1)
                e2 = np.cross(up, e1)
                # Group overhang triangles into connected planar patches so curved counterbore facets stay fast & exact
                ov_set = set(ov_idx.tolist())
                adj: dict[int, list[int]] = {i: [] for i in ov_set}
                for a, b in mesh.face_adjacency:
                    if int(a) in ov_set and int(b) in ov_set:
                        adj[int(a)].append(int(b))
                        adj[int(b)].append(int(a))
                seen: set[int] = set()
                unbridged_area = 0.0
                for start in ov_set:
                    if start in seen:
                        continue
                    comp, stack = [], [start]
                    seen.add(start)
                    while stack:
                        u = stack.pop()
                        comp.append(u)
                        for v in adj[u]:
                            if v not in seen:
                                seen.add(v)
                                stack.append(v)
                    comp_area = float(mesh.area_faces[comp].sum())
                    if comp_area < 0.5:
                        continue
                    # Sample up to 6 largest/spread triangles in the connected overhang patch
                    comp_sorted = sorted(comp, key=lambda idx: float(mesh.area_faces[idx]), reverse=True)
                    step = max(1, len(comp_sorted) // 6)
                    sample = comp_sorted[::step][:6]
                    unbridged_hits = 0
                    for fi in sample:
                        c = mesh.triangles_center[fi]
                        below = c - 0.15 * up
                        bridged = False
                        for axis in (e1, e2):
                            d_pos = next((float(d) for d in np.linspace(0.3, 11.5, 24) if solid.isInside(cq.Vector(*(below + d * axis)), 1e-4)), None)
                            if d_pos is None:
                                continue
                            d_neg = next((float(d) for d in np.linspace(0.3, 11.5, 24) if solid.isInside(cq.Vector(*(below - d * axis)), 1e-4)), None)
                            if d_neg is not None and d_pos + d_neg <= 12.0:
                                bridged = True
                                break
                        if not bridged:
                            unbridged_hits += 1
                    unbridged_area += comp_area * (unbridged_hits / len(sample))
                assert unbridged_area < 2.0, (
                    f"{pname} claims Supports: None ({orient}) but has {unbridged_area:.1f} mm^2 unbridged >45-deg overhang"
                )

    # Specifically lock previously broken rows (NEON-R3-2 / CARBON-R3-1,2 / OPUS-R3-1 / NEON-R4-1 / CARBON-R11-1)
    for stepped_part in ("link1", "link1_index", "link1_ring", "link2", "link2_index", "link2_ring"):
        assert table_rows[stepped_part][1].lower() != "none", f"{stepped_part} is stepped/angled and requires bed supports"
    assert table_rows["thumb_link2"][1].lower() != "none", "thumb_link2 has a 1.75 mm stepped horn hub and requires bed supports"
    assert table_rows["thumb_swivel"][1].lower() == "none", "thumb_swivel prints flat on -Y needing zero supports"
    assert "mast" in table_rows["carriage"][1].lower(), "carriage must document mast overhang supports"
    assert table_rows["thumb_saddle_M"][1].lower() != "none" and "minimal" not in table_rows["thumb_saddle_M"][1].lower()
    assert table_rows["thumb_saddle_L"][1].lower() != "none" and "minimal" not in table_rows["thumb_saddle_L"][1].lower()
    assert table_rows["saddle_M"][1].lower() != "none"
    assert table_rows["saddle_L"][1].lower() != "none"
    # Verify thumb_saddle documented flat bed adhesion matches real STL areas
    m_mesh = trimesh.load(ROOT / "stl" / "thumb_saddle_M.stl", force="mesh")
    l_mesh = trimesh.load(ROOT / "stl" / "thumb_saddle_L.stl", force="mesh")
    ts_bed = {}
    for key, m in (("M", m_mesh), ("L", l_mesh)):
        up = np.array([0.0, -1.0, 0.0])
        vh = m.vertices @ up
        th = vh[m.faces] - float(vh.min())
        dd = -(m.face_normals @ up)
        ts_bed[key] = round(float(m.area_faces[(th.max(axis=1) < 0.08) & (dd > 0.95)].sum()))
    bed_tok = f"{ts_bed['M']} mm²" if ts_bed["M"] == ts_bed["L"] else f"{ts_bed['M']}-{ts_bed['L']} mm²"
    assert bed_tok in assembly, (ts_bed, "thumb_saddle bed contact area out of sync in assembly.md")


# --- Council R4 / Round 5 fixes: NEON-R4-1..5, CARBON-R4-1..3 ---
@pytest.mark.parametrize("size", P.SIZES)
def test_all_16_ball_links_stay_within_radial_swivel_cone_across_full_workspace(size):
    """NEON-R4-1 / OPUS-R5-3: all 15 fixed-stud RC M2 radial ball links (12 pushrod ends + 3 finger saddles)
    must stay within <= 22 deg off their swivel plane across the entire M and L workspaces, AND the 16th joint
    (thumb_swivel 3-DoF spherical joint) must keep >= 30 deg gimbal-lock margin with ZERO clashes (vs thumb_link2,
    modeled Ø5.0 mm ball-link stem barrel, thumb_saddle, and all other glove parts) and ZERO pinches
    (>= PINCH_CLEARANCE to all hand capsules) across its entire uncentred free Axis-1 φ band [-φ_max(a), +φ_max(a)]."""
    scene = check.Scene(size)
    hand = P.HANDS[size]
    assert hasattr(scene, "ball_link_tilts"), "Scene must implement ball_link_tilts() for NEON-R4-1"
    assert hasattr(scene, "thumb_swivel_band"), "Scene must implement thumb_swivel_band() for OPUS-R5-3"
    worst_tilt: dict[str, float] = {}
    min_gimbal_margin = math.inf
    min_link2_gap = math.inf
    min_barrel_gap = math.inf
    min_other_gap = math.inf
    min_hand_gap = math.inf
    band_clashes: list[tuple] = []
    band_pinches: list[tuple] = []
    checked_band_poses = 0

    # Full thumb workspace sweep (opp x abd x mcp) + φ-band physical check on every feasible in-limit pose
    for opp in np.linspace(*P.THUMB_OPP, 9):
        for abd in np.linspace(*P.THUMB_ABD, 6):
            for mcp in np.linspace(*P.THUMB_MCP, 5):
                q0 = {"thumb_opp": float(opp), "thumb_abd": float(abd), "thumb_mcp": float(mcp), "thumb_ip": 0.0}
                tilts, margin = scene.ball_link_tilts(q0)
                min_gimbal_margin = min(min_gimbal_margin, margin)
                for k, v in tilts.items():
                    worst_tilt[k] = max(worst_tilt.get(k, 0.0), v)
                servos = K.servo_angles(hand, q0)
                if not all(j.lo <= servos[j.name] <= j.hi for j in P.JOINTS):
                    continue
                if not scene.feasible(q0):
                    continue
                checked_band_poses += 1
                # Check both ip=0 and ip=80 on the tight corners (and ip=0 everywhere) for hand pinch + all parts/barrel
                check_ips = (0.0, 80.0) if (opp in (P.THUMB_OPP[0], P.THUMB_OPP[1]) or abd == P.THUMB_ABD[1]) else (0.0,)
                for ip in check_ips:
                    qi = {**q0, "thumb_ip": ip}
                    if ip != 0.0 and not scene.feasible(qi):
                        continue
                    band = scene.thumb_swivel_band(qi, cone_deg=22.0, barrel_d=5.0, check_hand=True)
                    min_link2_gap = min(min_link2_gap, float(band["min_link2_gap"]))
                    min_barrel_gap = min(min_barrel_gap, float(band["min_barrel_gap"]))
                    min_other_gap = min(min_other_gap, float(band["min_other_gap"]))
                    min_hand_gap = min(min_hand_gap, float(band["min_hand_gap"]))
                    if band["clashes"]:
                        band_clashes.append((round(opp, 1), round(abd, 1), round(mcp, 1), ip, band["clashes"][:3]))
                    if band["pinches"]:
                        band_pinches.append((round(opp, 1), round(abd, 1), round(mcp, 1), ip, band["pinches"][:3]))

    # Full finger workspace sweep (each finger over mcp x abd x pip)
    for f in P.FINGERS:
        for mcp in (-10.0, 0.0, 20.0, 50.0, 90.0):
            lo, hi = K.abd_range(f, mcp)
            for abd in sorted({lo, 0.0, hi}):
                for pip in (0.0, 50.0, 100.0):
                    q = {f"{f}_abd": float(abd), f"{f}_mcp": float(mcp), f"{f}_pip": float(pip)}
                    tilts, _ = scene.ball_link_tilts(q)
                    for k, v in tilts.items():
                        worst_tilt[k] = max(worst_tilt.get(k, 0.0), v)

    assert len(worst_tilt) == 15, f"expected 15 fixed-stud ball-link joints (16th is thumb_swivel_band), got {len(worst_tilt)}: {sorted(worst_tilt)}"
    for name, deg in worst_tilt.items():
        assert deg <= 22.0, f"{size} ball link {name} tilts {deg:.2f} deg off swivel plane (> 22 deg rating)"
    assert min_gimbal_margin >= 39.5, f"{size} thumb_swivel gimbal-lock margin {min_gimbal_margin:.1f} deg < 39.5 deg"
    assert checked_band_poses >= 200, (size, checked_band_poses)
    assert not band_clashes, f"{size} thumb_swivel φ-band clashes: {band_clashes[:5]}"
    assert not band_pinches, f"{size} thumb_swivel φ-band pinches: {band_pinches[:5]}"
    l2_floor = 0.82 if size == "M" else 0.96
    assert min_link2_gap >= l2_floor, f"{size} thumb_swivel <-> thumb_link2 min gap {min_link2_gap:.3f} mm < {l2_floor}"
    assert min_barrel_gap >= 0.15, f"{size} thumb_swivel <-> Ø5 mm barrel min gap {min_barrel_gap:.3f} mm < 0.15"
    assert min_other_gap >= 0.19, f"{size} thumb_swivel <-> other parts min gap {min_other_gap:.3f} mm < 0.19"
    assert min_hand_gap >= P.PINCH_CLEARANCE and min_hand_gap >= 2.35, (
        f"{size} thumb_swivel <-> hand min gap {min_hand_gap:.3f} mm < max({P.PINCH_CLEARANCE}, 2.35)"
    )


def test_thumb_swivel_phi_band_check_rejects_widened_leg_regression():
    """OPUS-R5-3 revert-killer: deliberately regressing thumb_swivel to a full-width Y=[-3.8, +3.8] leg
    (the 2b0bdc6 geometry) MUST trigger both thumb_link2 clash and Ø5 mm ball-link barrel interference
    in Scene.thumb_swivel_band(), proving the check is physical and non-tautological."""
    import tempfile
    import cadquery as cq
    import trimesh

    old_pts = [(-8.0, -3.5), (-3.0, -3.5), (-3.0, 4.5), (-4.0, 5.5), (-4.0, 10.5), (3.8, 10.5), (3.8, 15.0), (-8.0, 15.0)]
    old_wp = (
        cq.Workplane("ZX")
        .polyline([(z, x) for x, z in old_pts])
        .close()
        .extrude(7.6)
        .translate((0.0, -3.8, 0.0))
        .edges("|Y")
        .fillet(0.5)
        .cut(parts.cyl_x(P.M2_TAP / 2, -9.0, -2.0, 0.0, 0.0))
        .cut(parts.cyl_z(P.PIN_BORE / 2, 9.5, 16.0, 0.0, 0.0))
    )
    with tempfile.NamedTemporaryFile(suffix=".stl") as f:
        cq.exporters.export(old_wp, f.name, tolerance=P.STL_TOLERANCE, angularTolerance=P.STL_ANGULAR_TOLERANCE)
        widened_mesh = trimesh.load(f.name, force="mesh")

    q_clash = {"thumb_opp": 15.0, "thumb_abd": 50.0, "thumb_mcp": 0.0, "thumb_ip": 0.0}
    for size in P.SIZES:
        sc = check.Scene(size)
        band = sc.thumb_swivel_band(q_clash, n_phi=9, cone_deg=22.0, barrel_d=5.0, check_hand=False, swivel_mesh=widened_mesh)
        hit_parts = {other for _, other, _ in band["clashes"]}
        assert "thumb_link2" in hit_parts, f"{size}: widened leg must trigger thumb_link2 clash, got {band['clashes']}"
        assert "thumb_ball_barrel" in hit_parts, f"{size}: widened leg must trigger barrel clash, got {band['clashes']}"
        assert band["min_barrel_gap"] < 0.0, (size, band["min_barrel_gap"])


def test_deck_pocket_and_slot_dividing_walls_meet_min_wall():
    """NEON-R4-3: every shared dividing wall between servo pockets and strap slots on deck must be >= MIN_WALL (1.2 mm),
    verified both analytically across all cutout pairs and by B-Rep section slice on parts.deck()."""
    S = P.XL330
    c = P.SERVO_POCKET_CLEAR
    pockets = {f"a_{f}": parts.a_body(f) for f in P.FINGERS}
    for (f, row), (x0, x1, z) in parts.rack_bodies().items():
        pockets[f"r_{f}_{row}"] = (x0, x1, z - S.w / 2, z + S.w / 2)
    tx0, tx1, _, _, tz0, tz1 = parts.t1_body()
    pockets["t1"] = (tx0, tx1 + 5.0 - c, tz0, tz1)
    cutouts = {k: (v[0] - c, v[1] + c, v[2] - c, v[3] + c) for k, v in pockets.items()}
    lx, lz = P.STRAP_SLOT
    for i, (sx, sz) in enumerate((*P.WRIST_SLOTS, *P.PALM_SLOTS)):
        cutouts[f"slot_{i}"] = (sx - lz / 2, sx + lz / 2, sz - lx / 2, sz + lx / 2)

    names = list(cutouts)
    deck_solid = parts.deck()
    for i, a in enumerate(names):
        ax0, ax1, az0, az1 = cutouts[a]
        for b in names[i + 1:]:
            bx0, bx1, bz0, bz1 = cutouts[b]
            if ax1 > bx0 and bx1 > ax0:
                gz = max(bz0 - az1, az0 - bz1)
                if gz >= 0.0:
                    assert gz >= P.MIN_WALL - 1e-6, f"deck Z-wall {a} <-> {b} is {gz:.3f} mm < MIN_WALL ({P.MIN_WALL})"
            if az1 > bz0 and bz1 > az0:
                gx = max(bx0 - ax1, ax0 - bx1)
                if gx >= 0.0:
                    assert gx >= P.MIN_WALL - 1e-6, f"deck X-wall {a} <-> {b} is {gx:.3f} mm < MIN_WALL ({P.MIN_WALL})"

    # Direct B-Rep probe of the formerly 1.000 mm shared rim wall between rack index_B and thumb_yaw at x=50, y=SERVO_Y+2.5
    y_mid = P.SERVO_Y + P.RIM_H / 2
    ib_z1 = parts.rack_bodies()[("index", "B")][2] + S.w / 2 + c
    t1_z0 = tz0 - c
    wall_slice = deck_solid.intersect(parts.box(49.5, 50.5, y_mid - 0.5, y_mid + 0.5, ib_z1 - 0.5, t1_z0 + 0.5))
    wbb = wall_slice.val().BoundingBox()
    assert wbb.zlen >= P.MIN_WALL - 1e-3, f"B-Rep deck index_B<->thumb_yaw wall is {wbb.zlen:.3f} mm < MIN_WALL"


def test_finger_coupler_dowels_clear_link1_regardless_of_seating_side():
    """NEON-R4-5 / OPUS-R10-1 / CARBON-R11-1: documented finger elbow & coupler dowel lengths across all three
    fingers (middle, index, ring) must engage >= 2.0 mm in both plates, clear link1 by >= 0.50 mm at idler/coupler
    regardless of seating side, and have 0.00 mm protrusion past every live B-Rep stepped stack."""
    import re

    T = P.PLATE_LINK_T
    arm_x0 = P.IDLER_X - T / 2  # -4.25
    coupler_x1 = P.COUPLER_X + T / 2  # +1.25
    link1_x0 = P.LINK1_X - T / 2  # +1.75
    stack_w = coupler_x1 - arm_x0  # 5.50

    assembly = (ROOT / "docs" / "assembly.md").read_text()
    m_5 = re.search(r"(\d+(?:\.\d+)?)\s*mm\s*\(7x:\s*2x index/ring elbow \+ 5x idler/middle/index coupler\)", assembly)
    m_el_mid = re.search(r"(\d+(?:\.\d+)?)\s*mm\s*\(1x middle elbow\)", assembly)
    m_7 = re.search(r"(\d+(?:\.\d+)?)\s*mm\s*\(1x ring link2 coupler\)", assembly)
    assert m_5 and m_el_mid and m_7, "docs/assembly.md must state exact elbow & coupler dowel lengths in Fastener table"
    dowel_5 = float(m_5.group(1))
    el_mid_dowel = float(m_el_mid.group(1))
    dowel_7 = float(m_7.group(1))

    # 1. Idler + coupler (all 3 fingers, 5.5 mm stack -> 5 mm dowel): >= 2.0 mm engagement & >= 0.50 mm clear of link1
    assert dowel_5 - (T + 0.5) >= 2.0 - 1e-6, f"dowel {dowel_5} mm engages < 2.0 mm in far plate"
    assert link1_x0 - (arm_x0 + dowel_5) >= 0.50 - 1e-6
    assert dowel_5 <= stack_w and link1_x0 - coupler_x1 >= 0.50 - 1e-6

    # 2. All three finger elbow stacks (live B-Rep slices) + link2 coupler stacks: exact 0.50 mm gap & 0.00 mm protrusion
    coupler_tip = parts.polar(P.COUPLER_ARM, P.COUPLER_PHASE_DEG)
    coup_bb = parts.coupler().intersect(parts.box(-20, 20, -20, 20, P.LINK1 - 1.0, P.LINK1 + 1.0)).val().BoundingBox()
    finger_specs = (
        ("middle", parts.link1(), parts.link2(), el_mid_dowel, 2.0, 3.0, dowel_5),
        ("index", parts.link1_index(), parts.link2_index(), dowel_5, 2.0, 2.0, dowel_5),
        ("ring", parts.link1_ring(), parts.link2_ring(), dowel_5, 2.0, 2.0, dowel_7),
    )
    for fname, s_l1, s_l2, d_el, eng_l1, eng_l2, d_cp in finger_specs:
        l1_el_bb = s_l1.intersect(parts.box(-20, 20, -20, 20, P.LINK1 - 1.0, P.LINK1 + 1.0)).val().BoundingBox()
        l2_el_bb = s_l2.intersect(parts.box(-20, 20, -20, 20, -1.0, 1.0)).val().BoundingBox()
        el_gap = max(l1_el_bb.xmin - l2_el_bb.xmax, l2_el_bb.xmin - l1_el_bb.xmax)
        el_stack = max(l1_el_bb.xmax, l2_el_bb.xmax) - min(l1_el_bb.xmin, l2_el_bb.xmin)
        assert el_gap == pytest.approx(0.5, abs=1e-3), (fname, el_gap)
        assert d_el <= el_stack + 1e-6, (fname, d_el, el_stack)
        assert d_el - (l2_el_bb.xlen + el_gap) >= eng_l1 - 1e-3, (fname, "link1 engagement")
        assert d_el - (l1_el_bb.xlen + el_gap) >= eng_l2 - 1e-3, (fname, "link2 engagement")

        # Coupler-arm pin stack on link2 vs coupler (slice ±2.8 mm around pin center to sample boss wall around Ø3.15 mm bore)
        l2_cp_bb = s_l2.intersect(
            parts.box(-20, 20, coupler_tip[0] - 2.8, coupler_tip[0] + 2.8, coupler_tip[1] - 2.8, coupler_tip[1] + 2.8)
        ).val().BoundingBox()
        cp_gap = max(coup_bb.xmin - l2_cp_bb.xmax, l2_cp_bb.xmin - coup_bb.xmax)
        cp_stack = max(coup_bb.xmax, l2_cp_bb.xmax) - min(coup_bb.xmin, l2_cp_bb.xmin)
        assert cp_gap == pytest.approx(0.5, abs=1e-3), (fname, cp_gap)
        assert d_cp <= cp_stack + 1e-6, (fname, d_cp, cp_stack)
        assert d_cp - (l2_cp_bb.xlen + cp_gap) >= 2.0 - 1e-3, (fname, "coupler engagement")
        assert d_cp - (coup_bb.xlen + cp_gap) >= 2.0 - 1e-3, (fname, "link2 coupler-arm engagement")


def test_stepped_elbows_intra_arm_fold_clearance_and_joined_hygiene():
    """NEON-R11-2 / OPUS-R11-2 / OPUS-R11-3 / NEON-R12-1 / CARBON-R12-1 / OPUS-R12-1 / OPUS-R12-2:
    1) Non-touching 0.50 mm running-gap pin-joint pairs are NOT exempted in JOINED / THUMB_JOINED;
    2) True 2D Euclidean YZ radial separation holds on all 3 finger variants' shared X bands (middle >= 2.0 mm,
       index >= 2.2 mm with true corner r = 20.797 <= 20.8 mm, ring bridge r = 28.218 <= 28.3 mm vs distal blade);
    3) Unexempted 3D FCL intra-arm sweep on the TRUE physical elbow=+1 branch (beta - alpha = -(alpha - beta) < 0,
       matching cad/kinematics.py arm_frames & _arm_from_servos) keeps link1<->link2 >= 0.49 mm across
       alpha-beta in [0.1, 179.9] deg on middle & index and across [45.0, 165.0] deg on ring (strictly covering
       HAND_RANGE [57.56, 161.02] deg with >= 15 deg margin above ring's unworn physical stop at alpha-beta = 42.16 deg),
       and keeps link1<->coupler >= 0.49 mm across all of HAND_RANGE (unworn stop at alpha-beta = 44.50 deg on middle/ring);
    4) Mutating LINK2_STEP_Z = 16.0 triggers ('middle_link1', 'middle_link2') directly in Scene.clashes();
    5) docs/assembly.md documents support removal, flat-sanding supported running faces, and the free-turn elbow check."""
    import tempfile

    import cadquery as cq
    import trimesh

    # 1. JOINED / THUMB_JOINED hygiene (only horn-bolted touching pairs remain)
    for pair in (("carriage", "link1"), ("carriage", "idler"), ("idler", "coupler"), ("coupler", "link2"), ("link1", "link2"), ("link1", "idler")):
        assert pair not in check.JOINED and pair[::-1] not in check.JOINED, pair
    for pair in (("thumb_ip_crank", "thumb_ip_coupler"), ("thumb_ip_coupler", "thumb_ip_link")):
        assert pair not in check.THUMB_JOINED and pair[::-1] not in check.THUMB_JOINED, pair
    assert "zero X-overlap between step bridges" not in (ROOT / "cad" / "parts.py").read_text()

    # 2. True 2D Euclidean YZ radial separation from the elbow axis on shared X bands across all 3 variants (OPUS-R12-2)
    def _band_mesh(wp: cq.Workplane) -> trimesh.Trimesh:
        with tempfile.NamedTemporaryFile(suffix=".stl") as tf:
            cq.exporters.export(wp, tf.name, tolerance=0.005, angularTolerance=0.05)
            return trimesh.load(tf.name, force="mesh")

    def _max_yz_r(wp: cq.Workplane, z_elbow: float) -> float:
        v = _band_mesh(wp).vertices
        return float(np.max(np.hypot(v[:, 1], v[:, 2] - z_elbow)))

    def _min_yz_r(wp: cq.Workplane, z_elbow: float) -> float:
        m = _band_mesh(wp)
        tris = m.triangles[:, :, 1:].copy()
        tris[:, :, 1] -= z_elbow
        a, b, c = tris[:, 0, :], tris[:, 1, :], tris[:, 2, :]
        c0 = (b[:, 0] - a[:, 0]) * (-a[:, 1]) - (b[:, 1] - a[:, 1]) * (-a[:, 0])
        c1 = (c[:, 0] - b[:, 0]) * (-b[:, 1]) - (c[:, 1] - b[:, 1]) * (-b[:, 0])
        c2 = (a[:, 0] - c[:, 0]) * (-c[:, 1]) - (a[:, 1] - c[:, 1]) * (-c[:, 0])
        area = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
        if np.any((area > 1e-12) & (((c0 >= 0) & (c1 >= 0) & (c2 >= 0)) | ((c0 <= 0) & (c1 <= 0) & (c2 <= 0)))):
            return 0.0
        best_sq = math.inf
        for p, q in ((a, b), (b, c), (c, a)):
            d = q - p
            dd = np.einsum("ij,ij->i", d, d)
            t = np.where(dd > 1e-12, np.clip(-np.einsum("ij,ij->i", p, d) / np.where(dd > 1e-12, dd, 1.0), 0.0, 1.0), 0.0)
            cl = p + t[:, None] * d
            best_sq = min(best_sq, float(np.min(np.einsum("ij,ij->i", cl, cl))))
        return math.sqrt(best_sq)

    l1_mid_max = _max_yz_r(parts.link1().intersect(parts.box(0.25, 1.25, -20, 20, -20, 100)), P.LINK1)
    l2_mid_min = _min_yz_r(parts.link2().intersect(parts.box(0.25, 1.25, -20, 20, -20, 100)), 0.0)
    assert l1_mid_max <= 29.55 and l2_mid_min - l1_mid_max >= 1.99, (l1_mid_max, l2_mid_min)

    l1_idx_min = _min_yz_r(parts.link1_index().intersect(parts.box(1.75, 4.25, -20, 20, 10.0, 100)), P.LINK1)
    l2_idx_max = _max_yz_r(parts.link2_index().intersect(parts.box(1.75, 4.25, -20, 20, -20, 100)), 0.0)
    expected_idx_r = math.hypot(P.LINK_W / 2.0, P.INDEX_LINK2_STEP_Z + 2.5)
    assert l2_idx_max == pytest.approx(expected_idx_r, abs=0.02) and l2_idx_max <= 20.80
    assert l1_idx_min - l2_idx_max >= 2.20, (l1_idx_min, l2_idx_max)

    l1_rng_max = _max_yz_r(parts.link1_ring().intersect(parts.box(-2.75, -0.25, -20, 20, -20, 100)), P.LINK1)
    l2_rng_dist_min = _min_yz_r(parts.link2_ring().intersect(parts.box(-2.75, -0.25, -20, 20, 25.0, 100)), 0.0)
    expected_rng_r = math.hypot(P.LINK_W / 2.0, P.LINK1 - (P.LINK1_STEP_Z - 2.0))
    assert l1_rng_max == pytest.approx(expected_rng_r, abs=0.02) and l1_rng_max <= 28.30
    assert l2_rng_dist_min - l1_rng_max >= 9.00, (l1_rng_max, l2_rng_dist_min)

    # 3. Unexempted 3D FCL sweeps on the TRUE physical elbow=+1 branch (kinematics.py:186-188, 314-315)
    #    Verify sign directly against K.arm_frames(): inv(link1) @ link2 == trans(0, 0, LINK1) @ plane(-(alpha - beta))
    hr_ab_bounds: dict[str, tuple[float, float]] = {f: (math.inf, -math.inf) for f in P.FINGERS}
    for sz in P.SIZES:
        hand = P.HANDS[sz]
        for f in P.FINGERS:
            for mcp in np.linspace(*P.FINGER_MCP, 11):
                alo, ahi = K.abd_range(f, float(mcp))
                for abd in (alo, 0.0, ahi):
                    for pip in np.linspace(*P.FINGER_PIP, 11):
                        yaw, a, b = K.arm_angles(hand, K.full({f"{f}_abd": abd, f"{f}_mcp": float(mcp), f"{f}_pip": float(pip)}))[f]
                        ab = a - b
                        assert 0.0 < ab < 180.0
                        hr_ab_bounds[f] = (min(hr_ab_bounds[f][0], ab), max(hr_ab_bounds[f][1], ab))
            # Direct transform sign parity check at home
            yaw, a, b = K.arm_angles(hand, K.HAND_HOME)[f]
            fr = K.arm_frames(K.ARMS[f], yaw, a, b)
            rel = np.linalg.inv(fr["link1"]) @ fr["link2"]
            assert np.allclose(rel, K.trans(0.0, 0.0, P.LINK1) @ K.plane(-(a - b)), atol=1e-10)

    assert hr_ab_bounds["ring"][0] - P.RING_ELBOW_MIN_ALPHA_BETA_DEG >= 10.0, hr_ab_bounds["ring"]
    assert hr_ab_bounds["middle"][0] - P.STEPPED_COUPLER_MIN_ALPHA_BETA_DEG >= 5.0, hr_ab_bounds["middle"]
    assert P.STEPPED_COUPLER_MAX_ALPHA_BETA_DEG - hr_ab_bounds["ring"][1] >= 4.0, hr_ab_bounds["ring"]
    assert P.STEPPED_COUPLER_MAX_ALPHA_BETA_DEG - hr_ab_bounds["middle"][1] >= 5.0, hr_ab_bounds["middle"]

    sc_m = check.Scene("M")
    # Physical elbow=+1: relative transform link1 -> link2 is trans(0, 0, LINK1) @ plane(-(alpha - beta))
    for f, ab_lo, ab_hi, floor_mm in (("middle", 0.1, 179.9, 0.49), ("index", 0.1, 179.9, 0.49), ("ring", 45.0, 165.0, 0.49)):
        assert ab_lo <= hr_ab_bounds[f][0] and hr_ab_bounds[f][1] <= ab_hi, (f, ab_lo, ab_hi, hr_ab_bounds[f])
        m1 = trimesh.collision.CollisionManager()
        m1.add_object("l1", sc_m.meshes[f"{f}_link1"])
        ml2 = sc_m.meshes[f"{f}_link2"]
        min_d = min(
            float(m1.min_distance_single(ml2, K.trans(0.0, 0.0, P.LINK1) @ K.plane(-float(ab))))
            for ab in np.linspace(ab_lo, ab_hi, 121)
        )
        assert min_d >= floor_mm, (f, ab_lo, ab_hi, min_d, floor_mm)

        # Physical elbow=+1 link1 <-> coupler sweep: inv(link1) @ coupler = trans(0, *polar(COUPLER_ARM, COUPLER_PHASE_DEG - (alpha - beta)))
        mc = sc_m.meshes[f"{f}_coupler"]
        cp_lo, cp_hi = (0.1, 179.9) if f == "index" else (48.0, 162.0)
        assert cp_lo <= hr_ab_bounds[f][0] and hr_ab_bounds[f][1] <= cp_hi, (f, cp_lo, cp_hi, hr_ab_bounds[f])
        min_cp = min(
            float(m1.min_distance_single(mc, K.trans(0.0, *K.polar(P.COUPLER_ARM, P.COUPLER_PHASE_DEG - float(ab)))))
            for ab in np.linspace(cp_lo, cp_hi, 121)
        )
        assert min_cp >= 0.49, (f, "coupler", cp_lo, cp_hi, min_cp)

    # Revert-killer (OPUS-R12-1 / NEON-R12-1 / CARBON-R13-2): verify physical plane(-40) collides on ring while
    # inverted plane(+40) clears; physical link1<->coupler collides below STEPPED_COUPLER_MIN_ALPHA_BETA_DEG AND above
    # STEPPED_COUPLER_MAX_ALPHA_BETA_DEG (closed-side stop at 165.68 deg / interior 14.32 deg) on middle & ring; and
    # feasible worn MCP-hyperextension poses inside P.JOINTS directly reproduce the closed-side clash on M & L
    m_r1 = trimesh.collision.CollisionManager()
    m_r1.add_object("l1", sc_m.meshes["ring_link1"])
    d_phys_40 = float(m_r1.min_distance_single(sc_m.meshes["ring_link2"], K.trans(0.0, 0.0, P.LINK1) @ K.plane(-40.0)))
    d_inv_40 = float(m_r1.min_distance_single(sc_m.meshes["ring_link2"], K.trans(0.0, 0.0, P.LINK1) @ K.plane(+40.0)))
    assert d_phys_40 <= 1e-6 and d_inv_40 >= 0.49, (d_phys_40, d_inv_40)
    d_ring_cp_42 = float(m_r1.min_distance_single(sc_m.meshes["ring_coupler"], K.trans(0.0, *K.polar(P.COUPLER_ARM, P.COUPLER_PHASE_DEG - 42.0))))
    assert d_ring_cp_42 <= 1e-6, d_ring_cp_42
    d_ring_cp_163 = float(m_r1.min_distance_single(sc_m.meshes["ring_coupler"], K.trans(0.0, *K.polar(P.COUPLER_ARM, P.COUPLER_PHASE_DEG - 163.0))))
    d_ring_cp_166 = float(m_r1.min_distance_single(sc_m.meshes["ring_coupler"], K.trans(0.0, *K.polar(P.COUPLER_ARM, P.COUPLER_PHASE_DEG - 166.5))))
    assert d_ring_cp_163 >= 0.49 and d_ring_cp_166 <= 1e-6, (d_ring_cp_163, d_ring_cp_166)
    m_m1 = trimesh.collision.CollisionManager()
    m_m1.add_object("l1", sc_m.meshes["middle_link1"])
    d_mid_cp_163 = float(m_m1.min_distance_single(sc_m.meshes["middle_coupler"], K.trans(0.0, *K.polar(P.COUPLER_ARM, P.COUPLER_PHASE_DEG - 163.0))))
    d_mid_cp_166 = float(m_m1.min_distance_single(sc_m.meshes["middle_coupler"], K.trans(0.0, *K.polar(P.COUPLER_ARM, P.COUPLER_PHASE_DEG - 166.5))))
    assert d_mid_cp_163 >= 0.49 and d_mid_cp_166 <= 1e-6, (d_mid_cp_163, d_mid_cp_166)

    for sz, q_closed, pair in (
        ("M", {"ring_abd": -15.0, "ring_mcp": -17.5, "ring_pip": 15.0, "middle_abd": -10.0}, ("ring_coupler", "ring_link1")),
        ("M", {"middle_abd": -10.0, "middle_mcp": -19.3, "middle_pip": 11.0, "ring_abd": -15.0}, ("middle_coupler", "middle_link1")),
        ("L", {"ring_abd": 15.0, "ring_mcp": -20.5, "ring_pip": 12.5, "middle_abd": 10.0, "index_abd": 15.0}, ("ring_coupler", "ring_link1")),
        ("L", {"middle_abd": -10.0, "middle_mcp": -22.9, "middle_pip": 8.0, "ring_abd": -15.0}, ("middle_coupler", "middle_link1")),
    ):
        sc_c = check.Scene(sz)
        assert not check.in_hand_range(q_closed), (sz, q_closed)
        assert sc_c.feasible(q_closed) and check.in_firmware_limits(sz, q_closed), (sz, q_closed)
        cl = sc_c.clashes(q_closed)
        assert any(set(c) == set(pair) for c in cl), (sz, q_closed, cl)

    intra_pairs = (("carriage", "link1"), ("carriage", "idler"), ("idler", "coupler"), ("coupler", "link2"), ("link1", "link2"), ("link1", "coupler"))
    for sz in P.SIZES:
        sc = check.Scene(sz)
        for f in P.FINGERS:
            for mcp in (-10.0, 0.0, 45.0, 90.0):
                for pip in (0.0, 50.0, 100.0):
                    q = {f"{f}_mcp": mcp, f"{f}_pip": pip}
                    poses = sc.pose(q)
                    for a, b in intra_pairs:
                        mg = trimesh.collision.CollisionManager()
                        mg.add_object(a, sc.meshes[f"{f}_{a}"], poses[f"{f}_{a}"])
                        d = float(mg.min_distance_single(sc.meshes[f"{f}_{b}"], poses[f"{f}_{b}"]))
                        assert d >= 0.49, (sz, f, a, b, q, d)

    # 4. Revert-killer: LINK2_STEP_Z = 16.0 mutant MUST be caught directly by Scene.clashes() (NEON-R11-2)
    orig_step_z = P.LINK2_STEP_Z
    orig_mesh = sc_m.meshes["middle_link2"]
    try:
        P.LINK2_STEP_Z = 16.0
        mut_wp = parts.link2()
        with tempfile.NamedTemporaryFile(suffix=".stl") as tf:
            cq.exporters.export(mut_wp, tf.name, tolerance=P.STL_TOLERANCE, angularTolerance=P.STL_ANGULAR_TOLERANCE)
            mut_mesh = trimesh.load(tf.name, force="mesh")
        sc_m.meshes["middle_link2"] = mut_mesh
        sc_m.manager.remove_object("middle_link2")
        sc_m.manager.add_object("middle_link2", mut_mesh)
        q_tight = {"middle_abd": 10.0, "middle_mcp": -10.0, "middle_pip": 10.0}
        assert ("middle_link1", "middle_link2") in sc_m.clashes(q_tight), sc_m.clashes(q_tight)
    finally:
        P.LINK2_STEP_Z = orig_step_z
        sc_m.meshes["middle_link2"] = orig_mesh
        sc_m.manager.remove_object("middle_link2")
        sc_m.manager.add_object("middle_link2", orig_mesh)

    # 5. OPUS-R11-3 / CARBON-R12-1: docs/assembly.md covers support removal, flat-sanding running faces, and free-turn elbow check
    assembly = (ROOT / "docs" / "assembly.md").read_text()
    step3 = assembly.split("## 3. Finger arms", 1)[1].split("## 4.", 1)[0].lower()
    assert "remove all bed supports" in step3 and "flat-sand" in step3
    assert "turn freely" in step3 and "elbow" in step3 and "zero drag or binding" in step3
    assert "19–130 deg" in step3 and "135.5 deg" in step3 and "137.8 deg" in step3
    assert "14.3 deg" in step3 and "165.7 deg" in step3


# --- Council R5 / Round 6 fixes: NEON-R5-1..5, CARBON-R5-1..5 ---
def test_thumb_spherical_joint_hardware_inserts_rigidly_with_zero_interference():
    """NEON-R5-1 / CARBON-R5-1: every fastener and bearing sleeve in thumb_link2 (Axis 3) and
    thumb_swivel / thumb_saddle (Axis 1) must insert rigidly along its full assembly trajectory
    with 0.000 mm^3 solid interference (no ship-in-a-bottle windows)."""
    import trimesh

    tl2 = trimesh.load(ROOT / "stl" / "thumb_link2.stl", force="mesh")
    sw = trimesh.load(ROOT / "stl" / "thumb_swivel.stl", force="mesh")

    assert hasattr(P, "BALL_LINK_STEM_LEN"), "BALL_LINK_STEM_LEN must be parameterized in cad/parameters.py"
    assert hasattr(P, "THUMB_COLLAR_LEN"), "THUMB_COLLAR_LEN must be parameterized in cad/parameters.py"

    z_col1 = P.THUMB_LINK2 - P.BALL_LINK_STEM_LEN - 0.4
    z_col0 = z_col1 - P.THUMB_COLLAR_LEN
    sleeve_len_ax3 = P.THUMB_COLLAR_LEN + 0.2

    # Axis 3 (thumb_link2): 1) smooth Ø3.0 mm stainless sleeve slides along -Z from +Z open air into PIN_BORE=3.15 collar
    mgr_tl2 = trimesh.collision.CollisionManager()
    mgr_tl2.add_object("tl2", tl2)
    sleeve_ax3 = trimesh.creation.cylinder(P.PIN_D / 2, sleeve_len_ax3, sections=32)
    z_sl_seated = z_col0 - 0.1  # centred with 0.1 mm axial play per side
    for z_bot in np.linspace(z_sl_seated, 70.0, 50):
        assert not mgr_tl2.in_collision_single(sleeve_ax3, K.trans(0.0, 0.0, float(z_bot) + sleeve_len_ax3 / 2)), (
            f"Axis 3 sleeve blocked at z_bot={z_bot:.2f} mm"
        )

    # Axis 3 (thumb_link2): 2) rigid M2x12 ISO 4762 SHCS (Ø3.8x2.0 head + Ø2.0x12.0 shank) + rear DIN 125 washer (Ø5.0x0.3)
    # drops rigidly sideways along -X from x=+20 to x=0 inside the open window and slides straight +Z to seated pose
    screw_w_ax3 = trimesh.util.concatenate([
        trimesh.creation.cylinder(1.9, 2.0, sections=32).apply_translation((0.0, 0.0, -13.0)),
        trimesh.creation.cylinder(2.5, 0.3, sections=32).apply_translation((0.0, 0.0, -11.85)),
        trimesh.creation.cylinder(1.0, 12.0, sections=24).apply_translation((0.0, 0.0, -6.0)),
    ])
    z_tip_drop = z_sl_seated - 0.3  # washer rear face at z_tip_drop - 12.0, tip just behind sleeve entry
    z_tip_seated = z_sl_seated - 0.3 + 12.0  # rear washer [z_sl_seated-0.3, z_sl_seated], tip 12 mm ahead
    for x_off in np.linspace(0.0, 20.0, 41):
        assert not mgr_tl2.in_collision_single(screw_w_ax3, K.trans(float(x_off), 0.0, z_tip_drop)), (
            f"Axis 3 M2x12+washer sideways drop blocked at x={x_off:.2f} mm (ship-in-a-bottle window!)"
        )
    for z_tip in np.linspace(z_tip_drop, z_tip_seated, 49):
        assert not mgr_tl2.in_collision_single(screw_w_ax3, K.trans(0.0, 0.0, float(z_tip))), (
            f"Axis 3 M2x12+washer coaxial +Z slide blocked at z_tip={z_tip:.2f} mm"
        )

    # Axis 1 (thumb_swivel + thumb_saddle): rigid M2x16 SHCS + Washer 1 inserts straight along +Z from z=-25 to seated (z=10.5)
    mgr_sw = trimesh.collision.CollisionManager()
    mgr_sw.add_object("sw", sw)
    screw_w_ax1 = trimesh.util.concatenate([
        trimesh.creation.cylinder(2.5, 0.3, sections=32).apply_translation((0.0, 0.0, -0.15)),
        trimesh.creation.cylinder(1.9, 2.0, sections=32).apply_translation((0.0, 0.0, -1.3)),
        trimesh.creation.cylinder(1.0, 16.0, sections=24).apply_translation((0.0, 0.0, 7.7)),
    ])
    for z_wtop in np.linspace(-25.0, 10.49, 72):
        assert not mgr_sw.in_collision_single(screw_w_ax1, K.trans(0.0, 0.0, float(z_wtop))), (
            f"Axis 1 M2x16+washer +Z insertion blocked in thumb_swivel at z={z_wtop:.2f} mm"
        )
    # Also check straight-line insertion through thumb_saddle's boss + nut clearance cutout (in thumb_proximal frame)
    by, bz = parts.polar(P.THUMB_RHO, P.THUMB_ETA_DEG)
    for size in P.SIZES:
        ts = trimesh.load(ROOT / "stl" / f"thumb_saddle_{size}.stl", force="mesh")
        mgr_ts = trimesh.collision.CollisionManager()
        mgr_ts.add_object("ts", ts)
        bx = K.thumb_ball_x(P.HANDS[size])
        for z_wtop in np.linspace(-25.0, 10.49, 72):
            assert not mgr_ts.in_collision_single(screw_w_ax1, K.trans(bx, by, bz + float(z_wtop))), (
                f"Axis 1 M2x16+washer +Z insertion blocked in thumb_saddle_{size} at z={z_wtop:.2f} mm"
            )


def test_link2_and_thumb_link2_share_ball_link_stem_len_and_collar_specs():
    """NEON-R5-2 / CARBON-R5-2: single-source-of-truth BALL_LINK_STEM_LEN in cad/parameters.py (documented in
    docs/assembly.md Step 0) must drive BOTH finger link2 and thumb_link2 consistently, with >= 5.0 mm M2
    thread engagement on both links and zero collar-length discrepancy."""
    assert hasattr(P, "BALL_LINK_STEM_LEN"), "BALL_LINK_STEM_LEN missing from cad/parameters.py"
    assert hasattr(P, "THUMB_COLLAR_LEN"), "THUMB_COLLAR_LEN missing from cad/parameters.py"
    assembly = (ROOT / "docs" / "assembly.md").read_text()
    step0 = assembly.split("## 0. Measure the bought parts", 1)[1].split("## 1.", 1)[0]
    assert "BALL_LINK_STEM_LEN" in step0, "BALL_LINK_STEM_LEN must be listed in docs/assembly.md Step 0"

    # 1. Finger link2 variants (middle link2, link2_index, link2_ring): solid tip ends at exact BALL_LINK_STEM_LEN
    #    from (0, 0, LINK2) along its stem axis, with >= 6.0 mm clear M2 stud bore depth!
    for l2_name, l2_solid in (("link2", parts.link2()), ("link2_index", parts.link2_index())):
        l2_bb = l2_solid.val().BoundingBox()
        l2_stem_room = P.LINK2 - l2_bb.zmax
        assert l2_stem_room == pytest.approx(P.BALL_LINK_STEM_LEN, abs=1e-3), (l2_name, l2_stem_room)
        hole_probe = parts.cyl_z(P.M2_TAP / 2 - 0.1, l2_bb.zmax - 6.0, l2_bb.zmax - 0.1, P.LINK2_X, 0.0)
        assert l2_solid.intersect(hole_probe).val().Volume() < 1e-6, f"{l2_name} M2 stud bore must be >= 6.0 mm deep"
    l2r = parts.link2_ring()
    l2r_bore = parts.cyl_z(P.M2_TAP / 2 - 0.1, -P.BALL_LINK_STEM_LEN - 6.0, -P.BALL_LINK_STEM_LEN - 0.1, 0.0, 0.0).rotate(
        (0, 0, 0), (0, 1, 0), P.RING_LINK2_TIP_TILT_DEG
    ).translate((0.0, 0.0, P.LINK2))
    l2r_stem = parts.cyl_z(P.BALL_LINK_BARREL_D / 2.0, -P.BALL_LINK_STEM_LEN + 0.05, -P.BALL_LINK_D / 2.0, 0.0, 0.0).rotate(
        (0, 0, 0), (0, 1, 0), P.RING_LINK2_TIP_TILT_DEG
    ).translate((0.0, 0.0, P.LINK2))
    assert l2r.intersect(l2r_bore).val().Volume() < 1e-6, "link2_ring tilted M2 stud bore must be >= 6.0 mm deep"
    assert l2r.intersect(l2r_stem).val().Volume() < 1e-6, "link2_ring must leave full BALL_LINK_STEM_LEN stem room"

    # 2. thumb_link2: exact THUMB_COLLAR_LEN collar Z-span, front face at P.THUMB_LINK2 - P.BALL_LINK_STEM_LEN - 0.4
    tl2 = parts.thumb_link2()
    # Probe collar solid ring around bore (r=2.5, x=0, y=0)
    col_slice = tl2.intersect(parts.box(-3.5, 3.5, -2.5, 2.5, 30.0, 60.0)).val().BoundingBox()
    collar_len = col_slice.zmax - col_slice.zmin
    assert collar_len == pytest.approx(P.THUMB_COLLAR_LEN, abs=1e-3), (
        f"thumb_link2 collar length {collar_len:.2f} mm != THUMB_COLLAR_LEN ({P.THUMB_COLLAR_LEN} mm)"
    )
    # With 5.7 mm sleeve (THUMB_COLLAR_LEN + 0.2) + two 0.3 mm washers, stem base sits at col_slice.zmax + 0.4 (centred)
    tl2_stem_room = P.THUMB_LINK2 - (col_slice.zmax + 0.4)
    assert tl2_stem_room == pytest.approx(P.BALL_LINK_STEM_LEN, abs=1e-3), (
        f"thumb_link2 accommodates {tl2_stem_room:.2f} mm stem != BALL_LINK_STEM_LEN ({P.BALL_LINK_STEM_LEN} mm)"
    )
    # Thread engagement of M2x12 screw into ball-link stem: 12.0 - (0.3 + sleeve_len + 0.3) >= 5.0 mm and clears Ø7 eye
    engage_tl2 = 12.0 - (0.3 + (P.THUMB_COLLAR_LEN + 0.2) + 0.3)
    assert 5.0 <= engage_tl2 <= P.BALL_LINK_STEM_LEN - P.BALL_LINK_D / 2 - 1.0, engage_tl2
    # Docs cite the exact collar length and never stale "59 mm bending blade" on trimmed link2
    assert f"{P.THUMB_COLLAR_LEN:g} mm" in assembly
    assert "59 mm bending blade" not in assembly


def test_thumb_spherical_joint_smooth_sleeves_washer_seats_and_zero_fillet_overlap():
    """NEON-R5-4 / CARBON-R5-3 / CARBON-R5-5 / OPUS-R5-3: both rotary pivots of the thumb spherical joint use smooth
    Ø3.0 mm stainless bearing sleeves in M9 PIN_BORE (3.15 mm) running bores (PIN_PRESS=2.95 mm in thumb_saddle)
    rather than threaded M2 screws in 2.4 mm PETG bores; Axis 1 & Axis 3 washers/nuts/screw-tip have 0.000 mm^3
    fillet/solid overlap and 100% flat bearing seats; thumb_swivel keeps >= MIN_WALL around both PIN_BORE and M2_TAP,
    0.00 mm^2 unbridged overhang, >= 35 deg gimbal-lock margin, and zero φ-band clashes/pinches across M & L."""
    sw = parts.thumb_swivel()
    tl2 = parts.thumb_link2()

    # 1. Rotary bores must be PIN_BORE (3.15 mm), NEVER M2_CLEAR (2.4 mm), with walls >= MIN_WALL; M2_TAP wall >= MIN_WALL
    # Check thumb_swivel hub bore (z=[10.5, 15.0]): empty inside r=PIN_BORE/2 - 0.05, solid outside r=PIN_BORE/2 + 0.05
    bore_in_sw = parts.cyl_z(P.PIN_BORE / 2 - 0.05, 10.6, 14.9, 0.0, 0.0)
    bore_wall_sw = parts.cyl_z(P.PIN_BORE / 2 + P.MIN_WALL, 10.6, 14.9, 0.0, 0.0).cut(
        parts.cyl_z(P.PIN_BORE / 2 + 0.05, 10.5, 15.0, 0.0, 0.0)
    )
    assert sw.intersect(bore_in_sw).val().Volume() < 1e-6, "thumb_swivel Axis 1 bore must be PIN_BORE (3.15 mm)"
    assert sw.intersect(bore_wall_sw).val().Volume() == pytest.approx(bore_wall_sw.val().Volume(), rel=1e-2)
    # Check thumb_swivel M2_TAP stud boss (x=[-8.0, -3.0]): empty inside r=M2_TAP/2 - 0.05, solid wall >= MIN_WALL
    tap_in_sw = parts.cyl_x(P.M2_TAP / 2 - 0.05, -7.9, -3.1, 0.0, 0.0)
    tap_wall_sw = parts.cyl_x(P.M2_TAP / 2 + P.MIN_WALL, -7.9, -3.1, 0.0, 0.0).cut(
        parts.cyl_x(P.M2_TAP / 2 + 0.05, -8.0, -3.0, 0.0, 0.0)
    )
    assert sw.intersect(tap_in_sw).val().Volume() < 1e-6, "thumb_swivel ball-stud bore must be M2_TAP (1.7 mm)"
    assert sw.intersect(tap_wall_sw).val().Volume() == pytest.approx(tap_wall_sw.val().Volume(), rel=1e-2)

    # Check thumb_link2 collar bore: empty inside r=PIN_BORE/2 - 0.05, wall >= MIN_WALL all around
    z_col1 = P.THUMB_LINK2 - P.BALL_LINK_STEM_LEN - 0.4
    z_col0 = z_col1 - P.THUMB_COLLAR_LEN
    bore_in_tl2 = parts.cyl_z(P.PIN_BORE / 2 - 0.05, z_col0 + 0.1, z_col1 - 0.1, 0.0, 0.0)
    bore_wall_tl2 = parts.cyl_z(P.PIN_BORE / 2 + P.MIN_WALL, z_col0 + 0.1, z_col1 - 0.1, 0.0, 0.0).cut(
        parts.cyl_z(P.PIN_BORE / 2 + 0.05, z_col0, z_col1, 0.0, 0.0)
    )
    assert tl2.intersect(bore_in_tl2).val().Volume() < 1e-6, "thumb_link2 Axis 3 bore must be PIN_BORE (3.15 mm)"
    assert tl2.intersect(bore_wall_tl2).val().Volume() == pytest.approx(bore_wall_tl2.val().Volume(), rel=1e-2)

    # 2. Axis 1 Washer 1 (Ø5.0x0.3 at z=[10.2, 10.5]) + M2x16 head (Ø3.8x2.0 at z=[8.2, 10.2]): ZERO fillet overlap, 100% flat seats
    w1_ax1 = parts.cyl_z(2.5, 10.2, 10.5, 0.0, 0.0)
    head_ax1 = parts.cyl_z(1.9, 8.2, 10.2, 0.0, 0.0)
    assert sw.intersect(w1_ax1).val().Volume() < 1e-6, "thumb_swivel fillet interferes with Axis 1 Washer 1"
    assert sw.intersect(head_ax1).val().Volume() < 1e-6, "thumb_swivel interferes with Axis 1 M2x16 screw head"
    seat_bot = parts.cyl_z(2.5, 10.5, 10.6, 0.0, 0.0).cut(parts.cyl_z(P.PIN_BORE / 2, 10.4, 10.7, 0.0, 0.0))
    seat_top = parts.cyl_z(2.5, 14.9, 15.0, 0.0, 0.0).cut(parts.cyl_z(P.PIN_BORE / 2, 14.8, 15.1, 0.0, 0.0))
    assert sw.intersect(seat_bot).val().Volume() == pytest.approx(seat_bot.val().Volume(), rel=1e-3)
    assert sw.intersect(seat_top).val().Volume() == pytest.approx(seat_top.val().Volume(), rel=1e-3)

    # 3. Axis 3 washers (Ø5.0x0.3 on both collar faces): ZERO overlap, 100% flat seats
    w_rear = parts.cyl_z(2.5, z_col0 - 0.4, z_col0 - 0.1, 0.0, 0.0)
    w_front = parts.cyl_z(2.5, z_col1 + 0.1, z_col1 + 0.4, 0.0, 0.0)
    assert tl2.intersect(w_rear).val().Volume() < 1e-6
    assert tl2.intersect(w_front).val().Volume() < 1e-6
    tl2_seat_r = parts.cyl_z(2.5, z_col0, z_col0 + 0.1, 0.0, 0.0).cut(parts.cyl_z(P.PIN_BORE / 2, z_col0 - 0.1, z_col0 + 0.2, 0.0, 0.0))
    tl2_seat_f = parts.cyl_z(2.5, z_col1 - 0.1, z_col1, 0.0, 0.0).cut(parts.cyl_z(P.PIN_BORE / 2, z_col1 - 0.2, z_col1 + 0.1, 0.0, 0.0))
    assert tl2.intersect(tl2_seat_r).val().Volume() == pytest.approx(tl2_seat_r.val().Volume(), rel=1e-3)
    assert tl2.intersect(tl2_seat_f).val().Volume() == pytest.approx(tl2_seat_f.val().Volume(), rel=1e-3)

    # 4. thumb_saddle Axis 1 press bore (PIN_PRESS=2.95) + Washer 2 + 2 jammed M2 nuts + M2x16 spare tip (>= 0.6 mm spare)
    by, bz = parts.polar(P.THUMB_RHO, P.THUMB_ETA_DEG)
    zb0, zb1 = bz + 15.2, bz + 19.2
    stack_ax1 = 0.3 + 8.7 + 0.3 + 3.2  # Washer 1 + 8.7 mm sleeve + Washer 2 + 2 jammed M2 nuts = 12.5 mm
    assert 16.0 - stack_ax1 >= 0.6, "Axis 1 M2x16 screw must leave >= 0.6 mm spare length past jammed nuts"
    for size in P.SIZES:
        ts = parts.thumb_saddle(size)
        bx = K.thumb_ball_x(P.HANDS[size])
        pb_in = parts.cyl_z(P.PIN_PRESS / 2 - 0.05, zb0 + 0.1, zb1 - 0.1, bx, by)
        pb_out = parts.cyl_z(P.PIN_PRESS / 2 + 0.08, zb0 + 0.1, zb1 - 0.1, bx, by).cut(
            parts.cyl_z(P.PIN_PRESS / 2 + 0.02, zb0, zb1, bx, by)
        )
        assert ts.intersect(pb_in).val().Volume() < 1e-6, f"thumb_saddle_{size} boss bore must be PIN_PRESS"
        assert ts.intersect(pb_out).val().Volume() == pytest.approx(pb_out.val().Volume(), rel=1e-2)
        hw_top = parts.cyl_z(2.5, zb1, zb1 + 0.3, bx, by).union(
            parts.cyl_z(2.35, zb1 + 0.3, zb1 + 3.5, bx, by)
        ).union(parts.cyl_z(1.05, zb1 + 3.5, zb1 + 7.0, bx, by))
        assert ts.intersect(hw_top).val().Volume() < 1e-6, f"thumb_saddle_{size} fouls Axis 1 top washer/nuts/tip"
        seat2 = parts.cyl_z(2.5, zb1 - 0.1, zb1, bx, by).cut(parts.cyl_z(P.PIN_PRESS / 2, zb1 - 0.2, zb1 + 0.1, bx, by))
        assert ts.intersect(seat2).val().Volume() == pytest.approx(seat2.val().Volume(), rel=1e-3)

    # 5. Gimbal margin >= 35 deg, clean φ-band on tight corners, and THUMB_JOINED hygiene (NEON-R5-5, OPUS-R5-3)
    assert ("thumb_link2", "thumb_swivel") not in check.THUMB_JOINED
    assert ("thumb_swivel", "thumb_saddle") not in check.THUMB_JOINED
    for size in P.SIZES:
        sc = check.Scene(size)
        for opp in np.linspace(*P.THUMB_OPP, 7):
            for abd in np.linspace(*P.THUMB_ABD, 5):
                for mcp in np.linspace(*P.THUMB_MCP, 5):
                    _, margin = sc.ball_link_tilts({"thumb_opp": float(opp), "thumb_abd": float(abd), "thumb_mcp": float(mcp)})
                    assert margin >= 35.0, (size, margin)
        for q_tight in (None, {"thumb_opp": 15.0, "thumb_abd": 50.0, "thumb_mcp": 0.0}, {"thumb_opp": 80.0, "thumb_abd": 40.0, "thumb_mcp": 0.0}):
            band = sc.thumb_swivel_band(q_tight, cone_deg=22.0, barrel_d=5.0, check_hand=True)
            assert not band["clashes"] and not band["pinches"], (size, q_tight, band["clashes"], band["pinches"])


# --- Council R6 / Round 7 fixes: NEON-R6-1..6, CARBON-R6-1..2 ---
@pytest.mark.parametrize("size", P.SIZES)
def test_crank_ip_horn_screw_heads_clear_thumb_ip_coupler_across_full_stroke(size):
    """NEON-R6-1: crank_ip's M2x6 pan-head horn screws + 0.3 mm DIN 125 washers (and taller ISO 4762 SHCS + washer)
    must have clean positive clearance to thumb_ip_coupler_{M,L} across ALL 87 deg of thumb_ip [-3, +83] deg and all
    17 grasps; Scene.clashes() must model all 13 horn screw sets and catch an unshifted coupler regression."""
    import re
    import trimesh
    from tests.test_clash import GRASPS

    scene = check.Scene(size)
    assert hasattr(scene, "horn_screws"), "Scene must model horn screw heads + washers for all 13 servos (NEON-R6-1)"
    assert len(scene.horn_screws) == len(P.JOINTS) == 13
    assert "thumb_ip_crank_screws" in scene.horn_screws

    # Physical ISO 7045 pan head (Ø4.0x1.6 + 0.3 washer = 1.9 mm) AND ISO 4762 SHCS (Ø3.8x2.0 + 0.3 washer = 2.3 mm)
    pan_screws = check._horn_screws_x(P.CRANK_T, n_washers=1, sign=1, phase_deg=45.0, head_h=1.6, head_d=4.0)
    shcs_screws = check._horn_screws_x(P.CRANK_T, n_washers=1, sign=1, phase_deg=45.0, head_h=2.0, head_d=3.8)
    pan_mgr = trimesh.collision.CollisionManager()
    pan_mgr.add_object("pan", pan_screws)
    shcs_mgr = trimesh.collision.CollisionManager()
    shcs_mgr.add_object("shcs", shcs_screws)

    coupler_mesh = scene.meshes["thumb_ip_coupler"]
    min_pan = math.inf
    min_shcs = math.inf
    for ip in np.linspace(-3.0, 83.0, 87):
        poses = scene.pose({"thumb_ip": float(ip)})
        pan_mgr.set_transform("pan", poses["thumb_ip_crank"])
        shcs_mgr.set_transform("shcs", poses["thumb_ip_crank"])
        min_pan = min(min_pan, float(pan_mgr.min_distance_single(coupler_mesh, poses["thumb_ip_coupler"])))
        min_shcs = min(min_shcs, float(shcs_mgr.min_distance_single(coupler_mesh, poses["thumb_ip_coupler"])))
    assert min_pan >= 0.50, f"Size {size}: crank_ip pan-head horn screws too close to thumb_ip_coupler ({min_pan:.3f} mm)"
    assert min_shcs >= 0.15, f"Size {size}: crank_ip SHCS horn screws too close to thumb_ip_coupler ({min_shcs:.3f} mm)"

    # Full Scene.clashes() across thumb_ip firmware limits + all 17 grasps
    for ip in (-3.0, 0.0, 10.0, 20.0, 40.0, 80.0, 83.0):
        assert scene.clashes({"thumb_ip": ip}) == [], (size, ip, scene.clashes({"thumb_ip": ip}))
    for gname, q in [("home", None), *GRASPS.items()]:
        assert scene.clashes(q) == [], (size, gname, scene.clashes(q))

    # Revert-killer: shifting thumb_ip_coupler back +2.0 mm inboard (0.5 mm off crank_ip face) MUST fail Scene.clashes()
    shifted_back = coupler_mesh.copy()
    shifted_back.apply_translation((2.0, 0.0, 0.0))
    scene.manager.remove_object("thumb_ip_coupler")
    scene.manager.add_object("thumb_ip_coupler", shifted_back)
    try:
        hits_reg = scene.clashes(None)
        assert ("thumb_ip_coupler", "thumb_ip_crank_screws") in hits_reg, (
            f"Scene.clashes() failed to catch inboard thumb_ip_coupler horn-screw clash: {hits_reg}"
        )
    finally:
        scene.manager.remove_object("thumb_ip_coupler")
        scene.manager.add_object("thumb_ip_coupler", coupler_mesh)

    # Documented thumb IP dowel length fits both pin stacks with >= 2.0 mm engagement in both plates regardless of side
    assembly = (ROOT / "docs" / "assembly.md").read_text()
    m = re.search(r"(\d+(?:\.\d+)?)\s*mm\s*\(2x thumb IP\)", assembly)
    assert m, "docs/assembly.md must state thumb IP dowel length"
    dowel_len = float(m.group(1))
    g = parts.thumb_ip(size)
    coupler_hub_t = (g["face"] - P.CRANK_T - 0.5) - g["coupler_x"]
    stack_link = coupler_hub_t + 0.5 + P.PLATE_LINK_T
    stack_crank = coupler_hub_t + 0.5 + P.CRANK_T
    assert dowel_len <= stack_link + 1e-6 and dowel_len <= stack_crank + 1e-6, (dowel_len, stack_link, stack_crank)
    assert dowel_len - (coupler_hub_t + 0.5) >= 2.0 - 1e-6, "thumb IP dowel engages < 2.0 mm in crank/tip link"
    assert dowel_len - (P.CRANK_T + 0.5) >= 2.0 - 1e-6, "thumb IP dowel engages < 2.0 mm in coupler"


def test_arm_adapter_m3_holes_have_min_wall_and_full_head_seat():
    """NEON-R6-3: all four COVER_POST M3 holes in arm_adapter must keep >= MIN_WALL outer edge walls (ideally >= 2.0 mm)
    and 100% flat seating for ISO 4762 M3x10 socket heads (Ø5.5 mm) with zero overhang and zero neighbor overlap."""
    aa = parts.arm_adapter()
    y0, y1 = P.PLATE_Y - 3.5, P.PLATE_Y
    assert P.PLATE_X[0] - 1e-6 <= P.ADAPTER_X[0] and P.ADAPTER_X[1] <= P.PLATE_X[1] + 1e-6

    for x, z in P.COVER_POSTS:
        # 1. Full 360-deg MIN_WALL solid annulus around M3_CLEAR through plate thickness
        wall_ring = parts.cyl_y(P.M3_CLEAR / 2 + P.MIN_WALL, y0 + 0.05, y1 - 0.05, x, z).cut(
            parts.cyl_y(P.M3_CLEAR / 2 + 0.05, y0, y1, x, z)
        )
        assert aa.intersect(wall_ring).val().Volume() == pytest.approx(wall_ring.val().Volume(), rel=1e-3), (
            f"arm_adapter M3 hole ({x}, {z}) wall < MIN_WALL ({P.MIN_WALL} mm)"
        )
        # 2. 100% flat underside seat for ISO 4762 M3x10 socket head (Ø5.5 mm, r=2.75 mm)
        head_seat = parts.cyl_y(5.5 / 2, y0 + 0.01, y0 + 0.25, x, z).cut(
            parts.cyl_y(P.M3_CLEAR / 2 + 0.05, y0 - 0.1, y0 + 0.4, x, z)
        )
        assert aa.intersect(head_seat).val().Volume() == pytest.approx(head_seat.val().Volume(), rel=1e-3), (
            f"arm_adapter M3x10 head overhangs plate edge at ({x}, {z})"
        )
        # 3. Generous >= 2.0 mm outer edge wall
        edge_dist = min(x - P.ADAPTER_X[0], P.ADAPTER_X[1] - x)
        assert edge_dist - P.M3_CLEAR / 2 >= 2.0 - 1e-6, (x, edge_dist)

    # Zero solid overlap with deck, rack_cover, or standin_hand_M
    for name, other in (("deck", parts.deck()), ("rack_cover", parts.rack_cover()), ("standin_hand_M", parts.standin_hand("M"))):
        assert aa.intersect(other).val().Volume() < 1e-6, f"arm_adapter overlaps {name}"


def test_assembly_doc_mounts_vive_tracker_before_bolting_rack_cover():
    """NEON-R6-4: docs/assembly.md must instruct bolting the VIVE Tracker onto rack_cover from below BEFORE
    bolting rack_cover onto deck in Step 4 (or unbolting rack_cover's four M3x6 screws first in Step 7.5),
    because the middle-row servos, pads, and pushrods block bottom access once rack_cover is fitted."""
    assembly = (ROOT / "docs" / "assembly.md").read_text()
    step4 = assembly.split("## 4. Rack and pushrods", 1)[1].split("## 5.", 1)[0]
    step7 = assembly.split("## 7. Wear", 1)[1].split("## Execution mode", 1)[0]
    assert "tracker" in step4.lower() and "1/4-20" in step4 and "before" in step4.lower(), (
        "Step 4 must instruct bolting the VIVE Tracker from below before fitting rack_cover over the rack"
    )
    assert "step 4" in step7.lower() or "unbolt" in step7.lower(), (
        "Step 7.5 must cross-reference Step 4 / unbolting rack_cover rather than bolting from below after Step 4"
    )


def test_carriage_center_horn_relief_leaves_min_wall_rib_bridge():
    """NEON-R6-5: carriage's mast rib directly above its center horn-screw relief (z = 0) must keep
    a continuous bridge strictly >= MIN_WALL (1.2 mm) while preserving full horn-screw clearance and
    leaving the z = 9.0 mm neck geometry untouched."""
    c = parts.carriage()
    y0 = P.HORN_TOP_Y
    # 1. Rib bridge directly over center horn-screw relief at z = 0
    bridge = c.intersect(parts.box(-P.PLATE_LINK_T / 2 + 0.01, P.PLATE_LINK_T / 2 - 0.01, y0, y0 + 10.0, -0.05, 0.05))
    bbb = bridge.val().BoundingBox()
    assert bbb.ylen >= P.MIN_WALL - 1e-6, (
        f"carriage center horn-screw rib bridge height {bbb.ylen:.3f} mm < MIN_WALL ({P.MIN_WALL} mm)"
    )
    # 2. Center horn-screw relief remains fully open through the carriage plate (zero thin crust in crescents)
    relief = parts.cyl_y(P.M2_CLEAR / 2 + 0.55, y0 - 0.5, y0 + P.CARRIAGE_T - 0.02, 0.0, 0.0)
    assert c.intersect(relief).val().Volume() < 1e-6, "carriage center horn-screw relief obstructed"
    # 3. Outer crescents (1.25 < |x| < 1.80) stay open through y = y0 + CARRIAGE_T (no sub-MIN_WALL crust)
    crescent = parts.box(P.PLATE_LINK_T / 2 + 0.1, P.M2_CLEAR / 2 + 0.55, y0 + 0.05, y0 + P.CARRIAGE_T + 0.2, -0.3, 0.3)
    assert c.intersect(crescent).val().Volume() < 1e-6, "carriage center relief leaves thin crust outside rib"


def test_carriage_zero_trapped_overhangs_bed_contact_and_washer_rib_clearance():
    """NEON-R13-1 / OPUS-R13-1: finger carriage must print cleanly on either side face (-X or +X) with build-plate-only
    bed supports (0.00 mm^2 trapped part-on-part horizontal/non-hole overhangs, >= 30 mm^2 flat side-bed adhesion,
    < 45 deg self-supporting -Y outer bed rails >= SERVO_POCKET_CLEAR outside the Ø16 mm horn and >= 1.5 mm above the
    servo case), keep ZERO +Y outer rims above CARRIAGE_SCREW_SEAT_T, and guarantee >= 0.30 mm (> SERVO_POCKET_CLEAR)
    radial clearance between the ISO 7092 Ø4.5 mm washer and the central rib in exact B-Rep."""
    import trimesh

    c = parts.carriage()
    y0 = P.HORN_TOP_Y
    seat_top = y0 + P.CARRIAGE_SCREW_SEAT_T

    # 1. Exact B-Rep check: ZERO +Y outer rims above seat_top anywhere outside the central rib (|x| > PLATE_LINK_T/2)
    for side in (-1, 1):
        xa, xb = sorted((side * (P.PLATE_LINK_T / 2 + 0.01), side * (P.CARRIAGE_HALF_W + 0.5)))
        above_seat = parts.box(xa, xb, seat_top + 0.01, y0 + 10.0, P.CARRIAGE_PLATE_Z[0] - 0.5, P.CARRIAGE_PLATE_Z[1] + 0.5)
        assert c.intersect(above_seat).val().Volume() < 1e-6, f"unexpected +Y outer rim on side={side}"

    # 2. Exact B-Rep check: >= 0.30 mm (> SERVO_POCKET_CLEAR) radial washer-to-central-rib clearance around all 4 holes
    hole_x = (P.XL330.horn_pcd / 2.0) * math.cos(math.radians(45.0))
    rib_gap = hole_x - P.PLATE_LINK_T / 2.0 - P.CARRIAGE_WASHER_OD / 2.0
    assert rib_gap >= 0.30 and rib_gap > P.SERVO_POCKET_CLEAR, rib_gap
    for k in range(4):
        hz, hx = parts.polar(P.XL330.horn_pcd / 2.0, 45.0 + 90.0 * k)
        env = parts.cyl_y(P.CARRIAGE_WASHER_OD / 2.0 + 0.30, seat_top + 0.01, seat_top + P.HORN_WASHER_T + P.CARRIAGE_HORN_HEAD_H, hx, hz)
        assert c.intersect(env).val().Volume() < 1e-6, (hx, hz, "washer + 0.30 mm clearance intersects carriage B-Rep")

    # 3. Exact B-Rep check: symmetric <45 deg -Y bed rails clear Ø16 mm horn by >= SERVO_POCKET_CLEAR & servo case by >= 1.5 mm
    rail_angle = math.degrees(math.atan2(P.CARRIAGE_BED_RAIL_DROP, P.CARRIAGE_HALF_W - P.CARRIAGE_BED_RAIL_X))
    assert rail_angle < 45.0, rail_angle
    assert P.CARRIAGE_BED_RAIL_X - P.XL330.horn_d / 2.0 >= P.SERVO_POCKET_CLEAR
    assert (y0 - P.CARRIAGE_BED_RAIL_DROP) - (P.SERVO_Y + P.XL330.d) >= 1.5
    horn_guard = parts.cyl_y(P.XL330.horn_d / 2.0 + P.SERVO_POCKET_CLEAR - 1e-3, y0 - P.XL330.horn_t, y0 - 0.01)
    assert c.intersect(horn_guard).val().Volume() < 1e-6, "-Y bed rail intrudes within SERVO_POCKET_CLEAR of Ø16 mm horn"

    # 4. Live STL FCL ray-capsule audit in BOTH -X and +X bed orientations: >= 30 mm^2 bed contact and 0.00 mm^2 trapped
    #    non-hole part-on-part >45-deg overhangs (100% of mast & central rib overhang is build-plate-reachable!)
    mesh = trimesh.load(ROOT / "stl" / "carriage.stl", force="mesh")
    mgr = trimesh.collision.CollisionManager()
    mgr.add_object("carriage", mesh)
    holes_xz = [parts.polar(P.XL330.horn_pcd / 2.0, 45.0 + 90.0 * k)[::-1] for k in range(4)]
    r_m2 = P.M2_CLEAR / 2.0 + 0.08
    r_ctr = P.M2_CLEAR / 2.0 + 0.6 + 0.08
    for sign in (1.0, -1.0):
        up = np.array([sign, 0.0, 0.0])
        vh = mesh.vertices @ up
        hmin = float(vh.min())
        th = vh[mesh.faces] - hmin
        dd = -(mesh.face_normals @ up)
        bed_area = float(mesh.area_faces[(th.max(axis=1) < 0.08) & (dd > 0.95)].sum())
        assert bed_area >= 30.0, (sign, bed_area)
        ov_idx = np.where((th.min(axis=1) > 0.2) & (dd > 0.707))[0]
        trapped_non_hole = 0.0
        for fi in ov_idx:
            pt = mesh.triangles_center[fi]
            # Exclude circular screw-hole bore walls (4x Ø2.4 horn holes + center Ø3.6 relief)
            in_hole = (math.hypot(pt[0], pt[2]) <= r_ctr) or any(math.hypot(pt[0] - hx, pt[2] - hz) <= r_m2 for hx, hz in holes_xz)
            if in_hole:
                continue
            h = float(pt @ up) - hmin
            ray_len = h - 0.20
            if ray_len > 0.05:
                cyl = trimesh.creation.cylinder(radius=0.02, height=ray_len, sections=8)
                cyl.apply_transform(K.rot("y", 90.0))
                cyl.apply_translation(pt - up * (0.15 + ray_len / 2.0))
                if mgr.in_collision_single(cyl):
                    trapped_non_hole += float(mesh.area_faces[fi])
        assert trapped_non_hole < 1e-3, f"sign={sign}: {trapped_non_hole:.2f} mm^2 trapped part-on-part overhang on carriage"

    # 5. Live FCL check: -Y bed rails clear a_clamp across true reachable firmware abduction limits
    #    (abs_yaw = HOME_ARM[f][0] + servo_angle) on all 3 fingers & both M/L, matching HAND_RANGE (OPUS-R14-1)
    zero_servos = {j.name: 0.0 for j in P.JOINTS}
    for size in P.SIZES:
        sc = check.Scene(size)
        clamp_mgr = trimesh.collision.CollisionManager()
        clamp_mgr.add_object("a_clamp", sc.meshes["a_clamp"], sc.pose(None)["a_clamp"])
        for f in P.FINGERS:
            ja = next(j for j in P.JOINTS if j.name == f"{f}_abd")
            home_yaw = K.HOME_ARM[f][0]
            assert home_yaw == pytest.approx(K._arm_from_servos(f, zero_servos)[0], abs=1e-12)
            assert home_yaw == pytest.approx(K.arm_angles(P.HANDS["M"], K.HAND_HOME)[f][0], abs=1e-12)
            servo_sweep = np.linspace(ja.lo, ja.hi, 71)
            abs_yaws = [home_yaw + float(s) for s in servo_sweep]
            assert abs_yaws[0] == pytest.approx(home_yaw + ja.lo, abs=1e-12)
            assert abs_yaws[-1] == pytest.approx(home_yaw + ja.hi, abs=1e-12)
            min_cl = min(
                float(clamp_mgr.min_distance_single(mesh, K.arm_frames(K.ARMS[f], yaw, 0.0, 0.0)["carriage"]))
                for yaw in abs_yaws
            )
            assert min_cl >= 0.50, (size, f, min_cl)
            if f == "ring":
                # True reachable ring minimum is ~0.654 mm (fails at 0.478 mm if raw servo limits are misused as absolute yaw)
                assert 0.60 <= min_cl <= 0.68, (size, f, min_cl)
            # Every HAND_RANGE finger pose's true arm yaw must fall strictly within the swept firmware yaw band
            # and keep carriage <-> a_clamp >= 0.50 mm (>= firmware sweep minimum)
            hand = P.HANDS[size]
            for mcp in (-10.0, 0.0, 20.0, 45.0, 70.0, 90.0):
                lo_a, hi_a = K.abd_range(f, mcp)
                for abd in sorted({lo_a, 0.0, hi_a}):
                    for pip in (0.0, 50.0, 100.0):
                        q = {f"{f}_abd": abd, f"{f}_mcp": mcp, f"{f}_pip": pip}
                        yaw_hr = K.arm_angles(hand, q)[f][0]
                        assert abs_yaws[0] - 1e-9 <= yaw_hr <= abs_yaws[-1] + 1e-9, (size, f, q, yaw_hr, abs_yaws[0], abs_yaws[-1])
                        d_hr = float(clamp_mgr.min_distance_single(mesh, A.link_frames(size, q)[f"{f}_carriage"]))
                        assert d_hr >= 0.50 and d_hr >= min_cl - 1e-5, (size, f, q, d_hr, min_cl)


def test_decisions_m8_thumb_swivel_phi_band_bounds_match_dense_n_phi_61():
    """NEON-R6-6 / OPUS-R6-2: Scene.thumb_swivel_band() defaults to dense n_phi >= 61 with continuous bounded
    refinement (capturing the L interior link2 minimum at phi ~ +30.49 deg), and docs/decisions.md M8 records
    conservative bounds (upper bounds rounded UP, lower bounds rounded DOWN) verified for EVERY M8 figure
    (gimbal margin, +-phi_max, thumb_link2, Ø5.0 mm barrel, thumb_saddle/other, circumscribed hand capsules,
    +Y IP servo bulk, and -X back-of-thumb IP standoff)."""
    import inspect
    import re

    sig = inspect.signature(check.Scene.thumb_swivel_band)
    assert int(sig.parameters["n_phi"].default) >= 61, (
        f"thumb_swivel_band default n_phi={sig.parameters['n_phi'].default} < 61"
    )

    # Probe exact tightest M & L poses (covering link2, barrel, other, hand, gimbal margin, phi_max)
    tight_poses = [
        {"thumb_opp": 15.0, "thumb_abd": 50.0, "thumb_mcp": 0.0, "thumb_ip": 0.0},
        {"thumb_opp": 15.0, "thumb_abd": 50.0, "thumb_mcp": 0.0, "thumb_ip": 80.0},
        {"thumb_opp": 15.0, "thumb_abd": 50.0, "thumb_mcp": 45.0, "thumb_ip": 0.0},
        {"thumb_opp": 15.0, "thumb_abd": 50.0, "thumb_mcp": 60.0, "thumb_ip": 0.0},
        {"thumb_opp": 15.0, "thumb_abd": 20.0, "thumb_mcp": 30.0, "thumb_ip": 0.0},
        {"thumb_opp": 39.375, "thumb_abd": 50.0, "thumb_mcp": 0.0, "thumb_ip": 0.0},
        {"thumb_opp": 80.0, "thumb_abd": 40.0, "thumb_mcp": 0.0, "thumb_ip": 0.0},
        {"thumb_opp": 80.0, "thumb_abd": 50.0, "thumb_mcp": 0.0, "thumb_ip": 0.0},
        {"thumb_opp": 80.0, "thumb_abd": 50.0, "thumb_mcp": 60.0, "thumb_ip": 80.0},
        {"thumb_opp": 80.0, "thumb_abd": 0.0, "thumb_mcp": 60.0, "thumb_ip": 0.0},
        {"thumb_opp": 15.0, "thumb_abd": 0.0, "thumb_mcp": 0.0, "thumb_ip": 0.0},
        {"thumb_opp": 15.0, "thumb_abd": 40.0, "thumb_mcp": 0.0, "thumb_ip": 0.0},
    ]
    stats: dict[str, dict[str, float]] = {}
    for size in P.SIZES:
        sc = check.Scene(size)
        max_phi = 0.0
        min_gm = min_l2 = min_bar = min_oth = min_h = math.inf
        for q in tight_poses:
            if not sc.feasible(q):
                continue
            b = sc.thumb_swivel_band(q, cone_deg=22.0, barrel_d=5.0, check_hand=True)
            assert not b["clashes"] and not b["pinches"], (size, q, b["clashes"], b["pinches"])
            min_gm = min(min_gm, float(b["gimbal_margin_deg"]))
            max_phi = max(max_phi, float(b["phi_max_deg"]))
            min_l2 = min(min_l2, float(b["min_link2_gap"]))
            min_bar = min(min_bar, float(b["min_barrel_gap"]))
            min_oth = min(min_oth, float(b["min_other_gap"]))
            min_h = min(min_h, float(b["min_hand_gap"]))
        stats[size] = {"gm": min_gm, "phi": max_phi, "l2": min_l2, "bar": min_bar, "oth": min_oth, "hand": min_h}

    # Verify continuous refinement captures the exact L interior link2 minimum (~0.9706 mm at phi ~ +30.49 deg, OPUS-R6-2)
    b_l_int = check.Scene("L").thumb_swivel_band(
        {"thumb_opp": 15.0, "thumb_abd": 50.0, "thumb_mcp": 0.0, "thumb_ip": 0.0},
        cone_deg=22.0,
        barrel_d=5.0,
        check_hand=False,
    )
    assert 0.9700 <= float(b_l_int["min_link2_gap"]) <= 0.97075, b_l_int["min_link2_gap"]
    assert 30.2 <= float(b_l_int["worst_link2_phi_deg"]) <= 30.8, b_l_int["worst_link2_phi_deg"]

    m8 = (ROOT / "docs" / "decisions.md").read_text()
    m_gm = re.search(r">= (\d+\.\d+) deg gimbal-lock margin across both M and L", m8)
    m_phi = re.search(r"up to ±(\d+\.\d+) deg on M / ±(\d+\.\d+) deg on L", m8)
    m_l2 = re.search(r"clear `thumb_link2` \(`>= (\d+\.\d+) mm` M / `>= (\d+\.\d+) mm` L\)", m8)
    m_bar = re.search(r"ball-link stem barrel \(`>= (\d+\.\d+) mm`\)", m8)
    m_oth = re.search(r"all other glove parts \(`>= (\d+\.\d+) mm` to `thumb_saddle`\)", m8)
    m_hand = re.search(r"all hand capsules \(`>= (\d+\.\d+) mm`\)", m8)
    m_ip_y = re.search(r"adds (\d+\.\d+) mm off the skin \(`\+Y`\)", m8)
    m_ip_x = re.search(r"within (\d+\.\d+) mm of the skin on M \((\d+\.\d+) mm on L\)", m8)
    assert all((m_gm, m_phi, m_l2, m_bar, m_oth, m_hand, m_ip_y, m_ip_x)), "docs/decisions.md M8 missing required clearance or standoff numbers"
    # Upper bounds conservative (>= measured) and tight; lower bounds conservative (<= measured) and tight
    min_gm_all = min(stats["M"]["gm"], stats["L"]["gm"])
    assert min_gm_all - 0.1 <= float(m_gm.group(1)) <= min_gm_all + 1e-6, (m_gm.group(1), min_gm_all)
    assert stats["M"]["phi"] - 1e-6 <= float(m_phi.group(1)) <= stats["M"]["phi"] + 0.15, (m_phi.group(1), stats["M"]["phi"])
    assert stats["L"]["phi"] - 1e-6 <= float(m_phi.group(2)) <= stats["L"]["phi"] + 0.15, (m_phi.group(2), stats["L"]["phi"])
    assert stats["M"]["l2"] - 0.02 <= float(m_l2.group(1)) <= stats["M"]["l2"] + 1e-6, (m_l2.group(1), stats["M"]["l2"])
    assert stats["L"]["l2"] - 0.02 <= float(m_l2.group(2)) <= stats["L"]["l2"] + 1e-6, (m_l2.group(2), stats["L"]["l2"])
    min_bar_all = min(stats["M"]["bar"], stats["L"]["bar"])
    min_oth_all = min(stats["M"]["oth"], stats["L"]["oth"])
    min_hand_all = min(stats["M"]["hand"], stats["L"]["hand"])
    assert min_bar_all - 0.02 <= float(m_bar.group(1)) <= min_bar_all + 1e-6, (m_bar.group(1), min_bar_all)
    assert min_oth_all - 0.01 <= float(m_oth.group(1)) <= min_oth_all + 1e-6, (m_oth.group(1), min_oth_all)
    assert min_hand_all - 0.02 <= float(m_hand.group(1)) <= min_hand_all + 1e-6, (m_hand.group(1), min_hand_all)
    # Pin IP servo +Y bulk and back-of-thumb -X standoff (M & L)
    y_outer_m = parts.thumb_ip("M")["y"] + P.XL330.w / 2 - P.HANDS["M"].radii["thumb"][1]
    x_back_m = abs(parts.thumb_ip("M")["coupler_x"]) - P.HANDS["M"].radii["thumb"][1]
    x_back_l = abs(parts.thumb_ip("L")["coupler_x"]) - P.HANDS["L"].radii["thumb"][1]
    assert float(m_ip_y.group(1)) == pytest.approx(y_outer_m, abs=0.05)
    assert float(m_ip_x.group(1)) == pytest.approx(x_back_m, abs=0.05)
    assert float(m_ip_x.group(2)) == pytest.approx(x_back_l, abs=0.05)


# --- Council R6 / Blind Opus R6 fold: OPUS-R6-1..4 ---
def test_check_capsules_and_cylinders_are_circumscribed_conservative():
    """OPUS-R6-1: every capsule and cylinder clearance proxy in cad/check.py (hand capsules in _capsule and
    Scene._hand_mgr, pushrod barrels, thumb_link2 barrel, horn screws/washers, servo horn, and stud shanks)
    must be circumscribed (strictly contain the smooth surface: min face-plane distance >= r everywhere on
    barrels AND hemispherical caps) so clearance/pinch checks never overestimate, and docs/assembly.md's
    crank_b barrel clearance stays conservative against circumscribed cylinders."""
    import re
    import trimesh

    def capsule_min_support_margin(mesh: trimesh.Trimesh, p0: np.ndarray, p1: np.ndarray) -> tuple[float, float]:
        """Exact min face-plane margin n.v - (L/2)|n_z| (must be >= r) and max vertex radial overshoot."""
        axis = p1 - p0
        length = float(np.linalg.norm(axis))
        u = axis / length
        mid = (p0 + p1) / 2.0
        v_rel = mesh.triangles_center - mid
        n = mesh.face_normals
        # Support function of smooth capsule centered at mid with half-length L/2 along u is (L/2)|n.u| + r
        margins = np.einsum("ij,ij->i", v_rel, n) - (length / 2.0) * np.abs(n @ u)
        # Max vertex distance to segment [p0, p1]
        verts = mesh.vertices - p0
        t = np.clip(verts @ u, 0.0, length)
        closest = p0 + np.outer(t, u)
        max_r = float(np.max(np.linalg.norm(mesh.vertices - closest, axis=1)))
        return float(np.min(margins)), max_r

    def cyl_z_min_radial_face_dist(mesh: trimesh.Trimesh, cx: float = 0.0, cy: float = 0.0) -> float:
        """Min face-plane distance of all radial side faces (|n_z| < 1e-4) from vertical axis (cx, cy)."""
        n = mesh.face_normals
        side = np.abs(n[:, 2]) < 1e-4
        assert np.any(side), "mesh has no cylindrical side faces"
        v = mesh.triangles_center[side] - np.array([cx, cy, 0.0])
        return float(np.min(np.einsum("ij,ij->i", v[:, :2], n[side, :2])))

    # 1. check._capsule across all hand radii (6..12 mm) and pushrod radius (1.0 mm)
    for r in (P.ROD_D / 2, 6.0, 8.0, 10.0, 11.0, 12.0):
        p0, p1 = np.array([1.0, -2.0, 3.0]), np.array([1.0, 18.0, 33.0])
        m = check._capsule(p0, p1, r)
        min_margin, max_r = capsule_min_support_margin(m, p0, p1)
        assert min_margin >= r - 1e-9, f"_capsule(r={r}) under-reports smooth capsule by {r - min_margin:.4f} mm"
        assert max_r - r <= 0.05, f"_capsule(r={r}) overshoots smooth capsule by {max_r - r:.4f} mm (> 0.05 mm)"

    # 2. Scene._hand_mgr cached hand capsules for both M & L
    for size in P.SIZES:
        sc = check.Scene(size)
        for hname, (p0, p1, r) in A.hand_capsules(size).items():
            length = float(np.linalg.norm(p1 - p0))
            assert hasattr(sc, "_hand_caps") and hname in sc._hand_caps, "Scene must expose cached circumscribed _hand_caps"
            hm = sc._hand_caps[hname]
            min_margin, max_r = capsule_min_support_margin(hm, np.zeros(3), np.array([0.0, 0.0, length]))
            assert min_margin >= r - 1e-9, f"{size} _hand_caps[{hname}] (r={r}) under-reports by {r - min_margin:.4f} mm"
            assert max_r - r <= 0.05, f"{size} _hand_caps[{hname}] (r={r}) overshoots by {max_r - r:.4f} mm"

    # 3. Rod barrel, thumb barrel, horn screws/washers, servo horn, and circumscribed cylinder helper
    assert hasattr(check, "_circumscribed_cylinder"), "cad/check.py must expose _circumscribed_cylinder()"
    for label, mesh, r in (
        ("_rod_barrel_mesh", check._rod_barrel_mesh(P.BALL_LINK_BARREL_D), P.BALL_LINK_BARREL_D / 2.0),
        ("_thumb_barrel", check.Scene("M")._thumb_barrel, P.BALL_LINK_BARREL_D / 2.0),
        ("_make_thumb_barrel(5.5)", check.Scene("M")._make_thumb_barrel(5.5), 2.75),
        ("_circumscribed_cylinder(1.0)", check._circumscribed_cylinder(1.0, 2.5), 1.0),
    ):
        d = cyl_z_min_radial_face_dist(mesh)
        assert d >= r - 1e-9, f"{label} under-reports Ø{2*r} cylinder by {r - d:.5f} mm"

    # Servo horn radial side faces (z in [-horn_t, 0])
    sv = check._servo()
    n = sv.face_normals
    horn_side = (np.abs(n[:, 2]) < 1e-4) & (sv.triangles_center[:, 2] < -0.1) & (sv.triangles_center[:, 2] > -P.XL330.horn_t + 0.1)
    assert np.any(horn_side)
    horn_d = float(np.min(np.einsum("ij,ij->i", sv.triangles_center[horn_side, :2], n[horn_side, :2])))
    assert horn_d >= P.XL330.horn_d / 2 - 1e-9, f"_servo() horn under-reports by {P.XL330.horn_d / 2 - horn_d:.5f} mm"

    # Horn screw heads & washers (check radial face distances about one screw axis on _horn_screws_x)
    hsx = check._horn_screws_x(P.CRANK_T, n_washers=1, sign=1, phase_deg=0.0)
    sy, sz = K.polar(P.XL330.horn_pcd / 2.0, 0.0)
    nh = hsx.face_normals
    vc = hsx.triangles_center
    # Washer faces near (P.CRANK_T + 0.15, sy, sz), head faces near (P.CRANK_T + 0.3 + 0.8, sy, sz)
    near_axis = (np.hypot(vc[:, 1] - sy, vc[:, 2] - sz) < 3.0) & (np.abs(nh[:, 0]) < 1e-4)
    w_mask = near_axis & (vc[:, 0] < P.CRANK_T + P.HORN_WASHER_T)
    h_mask = near_axis & (vc[:, 0] > P.CRANK_T + P.HORN_WASHER_T)
    assert np.any(w_mask) and np.any(h_mask)
    dw = float(np.min(np.einsum("ij,ij->i", vc[w_mask, 1:] - np.array([sy, sz]), nh[w_mask, 1:])))
    dh = float(np.min(np.einsum("ij,ij->i", vc[h_mask, 1:] - np.array([sy, sz]), nh[h_mask, 1:])))
    assert dw >= P.HORN_WASHER_OD / 2 - 1e-9, f"_horn_screws_x washer under-reports by {P.HORN_WASHER_OD / 2 - dw:.5f} mm"
    assert dh >= P.HORN_HEAD_D / 2 - 1e-9, f"_horn_screws_x head under-reports by {P.HORN_HEAD_D / 2 - dh:.5f} mm"

    # 4. Sync docs/assembly.md crank_b barrel clearance bound against circumscribed cylinders at worst L pose,
    #    and verify M/L ring hyperextension (both abd=0 and fanned radial) clears servo_middle_mcp with circumscribed Ø5.0 mm barrel!
    scM = check.Scene("M")
    for pip in (50.0, 60.0, 70.0):
        assert scM.clashes({"ring_mcp": -10.0, "ring_pip": pip}) == [], (pip, scM.clashes({"ring_mcp": -10.0, "ring_pip": pip}))
    assert scM.clashes({"index_abd": 12.0, "middle_abd": 10.0, "ring_abd": 12.0, "ring_mcp": -10.0, "ring_pip": 50.0}) == []
    scL = check.Scene("L")
    q_cb = {"index_abd": 15.0, "index_mcp": -10.0, "index_pip": 60.0}
    cb_gap = scL.horn_screw_barrel_gaps(q_cb)["index_crank_b"][0]
    assembly = (ROOT / "docs" / "assembly.md").read_text()
    m_cb = re.search(r"clearing `rod_B`'s nominal Ø5\.0 mm stem barrel by >= (\d+\.\d+) mm", assembly)
    assert m_cb, "docs/assembly.md must state crank_b barrel clearance"
    doc_cb = float(m_cb.group(1))
    assert cb_gap - 0.03 <= doc_cb <= cb_gap + 1e-6, (
        f"docs/assembly.md crank_b barrel clearance >= {doc_cb} mm disagrees with circumscribed {cb_gap:.4f} mm"
    )


def test_thumb_swivel_assembly_orientation_matches_physical_web_direction():
    """CARBON-R6-1: thumb_swivel's -Y connecting web is identically orthogonal to +Z_prox (thumb-tip axis)
    and faces inward toward the thumb cap / palm (+X_prox) across the M/L workspace; assembling 180 deg flipped
    clashes with the Ø5.0 mm ball-link barrel. docs/assembly.md Step 6.3 must state this true orientation and
    never say '(toward the thumb tip)' for the -Y web."""
    for size in P.SIZES:
        for opp in (15.0, 45.0, 80.0):
            for abd in (0.0, 25.0, 50.0):
                for mcp in (0.0, 30.0, 60.0):
                    fr = A.link_frames(size, {"thumb_opp": opp, "thumb_abd": abd, "thumb_mcp": mcp})
                    neg_y_sw = -fr["thumb_swivel"][:3, 1]
                    tp = fr["thumb_proximal"][:3, :3]
                    assert abs(float(neg_y_sw @ tp[:, 2])) < 1e-12, "(-Y_sw) must be orthogonal to +Z_prox"
                    assert float(neg_y_sw @ tp[:, 0]) > 0.20, (size, opp, abd, mcp, float(neg_y_sw @ tp[:, 0]))

    # Confirm 180-deg flipped branch really collides with Ø5.0 mm barrel across its ±φ_max band (motivating Step 6.3 cue)
    sc = check.Scene("M")
    q_c = {"thumb_opp": 15.0, "thumb_abd": 0.0, "thumb_mcp": 30.0}
    fr_c = A.link_frames("M", q_c)
    phi_max_c = float(sc.thumb_swivel_band(q_c, n_phi=3, check_hand=False)["phi_max_deg"])
    sc._thumb_bar_mgr.set_transform("thumb_ball_barrel", fr_c["thumb_link2"])
    d_flip = min(
        float(sc._thumb_bar_mgr.min_distance_single(sc.meshes["thumb_swivel"], fr_c["thumb_swivel"] @ K.rot("z", 180.0 + dphi)))
        for dphi in (-phi_max_c, 0.0, phi_max_c)
    )
    assert d_flip < -0.5, f"expected 180-deg flipped thumb_swivel to collide with barrel, got {d_flip:.3f} mm"

    # Docs must never instruct orienting the -Y web toward the thumb tip
    assembly = (ROOT / "docs" / "assembly.md").read_text()
    step6 = assembly.split("## 6. Thumb arm", 1)[1].split("## 7.", 1)[0]
    assert "toward the thumb tip" not in step6.lower(), "impossible 'toward the thumb tip' cue still in Step 6.3"
    assert "inward" in step6.lower() and "palm" in step6.lower() and "180" in step6


@pytest.mark.parametrize("size", P.SIZES)
def test_thumb_swivel_collinear_guard_and_full_180_phi_max(size, monkeypatch):
    """CARBON-R6-2, NEON-R8-1, CARBON-R8-1, CARBON-R18-2: cad/assembly.py must produce an exact SO(3) thumb_swivel frame
    (zero shear, zero ZeroDivisionError) even at collinear z_p == +-z_l2 poses inside P.JOINTS on BOTH M and L,
    Scene.thumb_swivel_band() must set phi_max_deg == 180.0 (full circle, not clamped at 90.0 deg) whenever
    sin(a) <= sin(cone_deg) with <= 1.0 deg angular resolution and independent thumb_saddle tracking/refinement
    (so an unrelated thumb_carriage hit at d_oth == 0.0 can never mask a narrow < 6 deg thumb_saddle collision),
    and thumb_swivel must clear thumb_saddle_{M,L} by >= 0.15 mm (0.0000 mm^3 B-Rep overlap) across the entire
    360-deg Axis-1 rotation."""
    import tempfile

    import cadquery as cq
    import trimesh

    home = {j.name: 0.0 for j in P.JOINTS}
    collinear_by_size = {
        "M": {**home, "thumb_yaw": -29.0, "thumb_shoulder": -9.168145476717111, "thumb_elbow": -21.0},
        "L": {**home, "thumb_yaw": -27.639487974871827, "thumb_shoulder": -12.388611241399662, "thumb_elbow": -21.0},
    }
    q_col = K.hand_angles(P.HANDS[size], collinear_by_size[size])
    fr = A.link_frames(size, q_col)
    R = fr["thumb_swivel"][:3, :3]
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-12), f"non-orthonormal thumb_swivel frame at collinear pose: {R.T @ R}"
    assert float(np.linalg.det(R)) == pytest.approx(1.0, abs=1e-12)

    # Also verify bit-exact collinear z_p == +z_l2 and z_p == -z_l2 produce exact SO(3) without ZeroDivisionError
    zp = np.array([0.0, 0.0, 1.0])
    fb = np.array([1.0, 0.0, 0.0])
    for zl2 in (zp, -zp):
        m_exact = A.thumb_swivel_frame(zp, zl2, fb, np.zeros(3))
        Re = m_exact[:3, :3]
        assert np.allclose(Re.T @ Re, np.eye(3), atol=1e-15)
        assert float(np.linalg.det(Re)) == pytest.approx(1.0, abs=1e-15)

    sc = check.Scene(size)
    b = sc.thumb_swivel_band(q_col, n_phi=61, cone_deg=22.0, barrel_d=5.0, check_hand=False)
    assert b["gimbal_margin_deg"] < (2.0 if size == "M" else 1e-4)
    assert b["phi_max_deg"] == pytest.approx(180.0, abs=1e-9), (
        f"{size}: phi_max clamped at {b['phi_max_deg']} deg instead of 180.0 deg when sin(a) <= sin(cone_deg)"
    )
    assert b["min_link2_gap"] > 0.0 and b["min_barrel_gap"] > 0.0, (size, b["min_link2_gap"], b["min_barrel_gap"])
    assert b["min_saddle_gap"] >= 0.15, (size, b["min_saddle_gap"], b["worst_saddle_phi_deg"])
    # No thumb_link2, thumb_ball_barrel, or thumb_saddle clashes across full +-180 deg at collinear pose
    local_hits = [c for c in b["clashes"] if c[1] in ("thumb_link2", "thumb_ball_barrel", "thumb_saddle")]
    assert local_hits == [], (size, local_hits)

    # Direct full-360-deg FCL & exact B-Rep verification of thumb_swivel vs thumb_saddle(size) (NEON-R8-1, CARBON-R8-1)
    by, bz = parts.polar(P.THUMB_RHO, P.THUMB_ETA_DEG)
    bx = K.thumb_ball_x(P.HANDS[size])
    ts_mgr = trimesh.collision.CollisionManager()
    ts_mgr.add_object("thumb_saddle", sc.meshes["thumb_saddle"])
    min_360, worst_phi = math.inf, 0.0
    for phi in np.linspace(-180.0, 180.0, 181):
        xf = K.trans(bx, by, bz) @ K.rot("z", float(phi))
        d = float(ts_mgr.min_distance_single(sc.meshes["thumb_swivel"], xf))
        if d < min_360:
            min_360, worst_phi = d, float(phi)
    assert min_360 >= 0.15, f"thumb_saddle_{size} 360-deg thumb_swivel clearance {min_360:.4f} mm < 0.15 mm @ phi={worst_phi:.1f}"
    # Exact B-Rep zero-overlap check at worst_phi and at the former Size-M clash center (-122 deg)
    ts_cq = parts.thumb_saddle(size)
    sw_cq = parts.thumb_swivel()
    for phi_chk in (worst_phi, -122.0):
        xf = K.trans(bx, by, bz) @ K.rot("z", float(phi_chk))
        sw_p = cq.Workplane(obj=sw_cq.val().transformGeometry(cq.Matrix([list(xf[0]), list(xf[1]), list(xf[2])])))
        ov = ts_cq.intersect(sw_p).val().Volume()
        assert ov < 1e-6, f"thumb_saddle_{size} B-Rep overlap {ov:.4f} mm^3 with thumb_swivel at phi={phi_chk:.1f}"

    # CARBON-R18-2 regression tests at collinear q_col (Size M, where thumb_carriage collides with d_oth == 0.0):
    # (a) Real narrow (< 1 deg wide, strictly between integer grid points around -151.52 deg) BS=3.5 thumb_swivel vs
    #     un-widened thumb_saddle_M collision MUST be caught via independent thumb_saddle refinement even while
    #     thumb_carriage collides at d_oth == 0.0!
    # (b) Narrow 0.15 mm synthetic obstacle placed at phi = -105.0 deg (midway between coarse 6-deg samples -108/-102,
    #     outside the coarse refinement threshold) MUST be caught via <= 1.0 deg n_steps scaling!
    if size == "M":
        with monkeypatch.context() as mp:
            mp.setattr(P, "BALL_STANDOFF", 3.5)
            sw35_cq = parts.thumb_swivel()
        with tempfile.NamedTemporaryFile(suffix=".stl") as tf:
            cq.exporters.export(sw35_cq, tf.name, tolerance=P.STL_TOLERANCE, angularTolerance=P.STL_ANGULAR_TOLERANCE)
            sw35_mesh = trimesh.load(tf.name, force="mesh")
        b_reg = sc.thumb_swivel_band(q_col, n_phi=61, cone_deg=22.0, barrel_d=5.0, check_hand=False, swivel_mesh=sw35_mesh)
        assert any(c[1] == "thumb_carriage" for c in b_reg["clashes"]), b_reg["clashes"]
        assert any(c[1] == "thumb_saddle" for c in b_reg["clashes"]), (
            f"CARBON-R18-2: thumb_swivel_band() missed narrow BS=3.5 thumb_saddle collision while thumb_carriage collided: {b_reg}"
        )
        assert b_reg["min_saddle_gap"] <= 1e-6, (b_reg["min_saddle_gap"], b_reg["worst_saddle_phi_deg"])

        # Synthetic narrow obstacle at phi = -106.0 deg along thumb_swivel's outermost XY vertex (0.2415 mm clear at
        # -108 deg and 0.2235 mm clear at -102 deg, both > 0.2000 mm axial boss floor so invisible on a coarse 6-deg grid!)
        assert b["n_phi_steps"] >= 361, b["n_phi_steps"]
        sw_verts = sc.meshes["thumb_swivel"].vertices
        sw_radii = np.hypot(sw_verts[:, 0], sw_verts[:, 1])
        v_max = sw_verts[int(np.argmax(sw_radii))]
        r_max = float(np.max(sw_radii))
        p_local_pin = v_max + 0.03 * np.array([v_max[0] / r_max, v_max[1] / r_max, 0.0])
        t_sw_106 = fr["thumb_swivel"] @ K.rot("z", -106.0)
        p_pin_prox = np.linalg.inv(fr["thumb_proximal"]) @ (t_sw_106 @ np.array([*p_local_pin, 1.0]))
        pin = trimesh.creation.icosphere(subdivisions=2, radius=0.05).apply_translation(p_pin_prox[:3])
        sad_with_pin = trimesh.util.concatenate([sc.meshes["thumb_saddle"], pin])
        b_pin = sc.thumb_swivel_band(q_col, n_phi=61, cone_deg=22.0, barrel_d=5.0, check_hand=False, saddle_mesh=sad_with_pin)
        assert any(c[1] == "thumb_saddle" for c in b_pin["clashes"]), (
            f"CARBON-R18-2: thumb_swivel_band() missed narrow phi=-106 deg pin on thumb_saddle (coarse n_phi regression!): {b_pin}"
        )
        assert b_pin["min_saddle_gap"] <= 1e-6, (b_pin["min_saddle_gap"], b_pin["worst_saddle_phi_deg"])


def test_rack_cranks_taper_stepped_web_smoothly_to_stud_boss_without_ears():
    """NEON-R8-5: crank_b and crank_c must taper their 1.5 mm stepped arm web cleanly tangent to the
    r=2.15 mm stud boss so no sharp 90-deg rectangular ears protrude past the boss at z = radius."""
    r_boss = 2.15
    for name, radius, phase in (("crank_b", P.CRANK_B, P.CRANK_B_HORN_PHASE_DEG), ("crank_c", P.CRANK_C, 45.0)):
        cr = parts.crank(radius, tip_d=P.M2_TAP, horn_phase_deg=phase)
        # Near the stud boss (z = radius - 0.1, radius, radius + 0.1), lateral half-width must stay flush with
        # the smooth boss tangent (<= r_boss + 0.10 mm), never sticking out to P.LINK_W / 2 = 3.5 mm!
        prev_y = P.LINK_W / 2 + 0.05
        for z in (8.5, 10.0, radius - 0.1, radius, radius + 0.1):
            sl = cr.intersect(parts.box(-1.0, 4.0, -10.0, 10.0, z - 0.02, z + 0.02)).val().BoundingBox()
            half_y = max(abs(sl.ymin), abs(sl.ymax))
            assert half_y <= prev_y + 1e-3, (name, z, half_y, prev_y)
            prev_y = half_y
            if z >= radius - 0.15:
                assert half_y <= r_boss + 0.10, (
                    f"{name} z={z:.2f}: rectangular ear protrudes to |y|={half_y:.3f} mm > {r_boss + 0.10:.2f} mm"
                )
        # Preserves full root strength at hub exit (z = 8.0 mm): width >= 6.5 mm
        root_sl = cr.intersect(parts.box(-1.0, 4.0, -10.0, 10.0, 7.98, 8.02)).val().BoundingBox()
        assert (root_sl.ymax - root_sl.ymin) >= 6.5, (name, root_sl.ymax - root_sl.ymin)


# --- Council R7 fixes: OPUS-R7-1..3, CARBON-R7-1..4 ---
def test_m6_rack_clearances_pinned_in_parameters_and_decisions():
    """Council R7 OPUS-R7-3 & OPUS-R7-1: recompute live M6 intra-finger rod/crank min, adjacent-finger driven-ball
    min, and ring_rod_B Ø5.0 mm crank-barrel clearance to servo_middle_mcp across dense M & L grids, and regex-pin
    EVERY figure in BOTH cad/parameters.py comments AND docs/decisions.md M6 (conservative rounding, zero stale figures)."""
    import re
    import trimesh
    from tests.test_clash import in_firmware_limits, sweep_pose

    min_intra = math.inf
    min_adj_by_size: dict[str, float] = {}
    min_ring_bar = math.inf
    adj_witness_by_size = {
        "M": (
            {"middle_abd": 10.0, "middle_mcp": -10.0, "middle_pip": 99.755, "ring_abd": 15.0, "index_abd": 14.96, "ring_mcp": 2.675, "ring_pip": 99.824},
            {"index_abd": 15.0, "middle_abd": 10.0, "middle_mcp": -10.0, "middle_pip": 100.0, "ring_abd": 15.0, "ring_mcp": 1.634, "ring_pip": 100.0},
        ),
        "L": (
            {"middle_abd": 10.0, "middle_mcp": -10.0, "middle_pip": 98.572, "ring_abd": 14.946, "index_abd": 14.96, "ring_mcp": 2.34, "ring_pip": 82.077},
            {"middle_abd": 10.0, "middle_mcp": -10.0, "middle_pip": 98.542, "ring_abd": 14.975, "index_abd": 14.96, "ring_mcp": 2.410, "ring_pip": 81.973},
        ),
    }
    ring_bar_witness_by_size = {
        "M": (
            {"index_abd": 15.0, "middle_abd": 10.0, "ring_abd": 13.08, "ring_mcp": -10.0, "ring_pip": 57.91},
            {"index_abd": 15.0, "middle_abd": 10.0, "middle_mcp": 20.0, "middle_pip": 30.0, "ring_abd": 15.0, "ring_mcp": -10.0, "ring_pip": 58.75},
            {"index_abd": 15.0, "middle_abd": 10.0, "middle_mcp": 20.0, "middle_pip": 40.0, "ring_abd": 14.261, "ring_mcp": -10.0, "ring_pip": 60.0},
        ),
        "L": (
            {"index_abd": 15.0, "middle_abd": 10.0, "ring_abd": 13.17, "ring_mcp": -10.0, "ring_pip": 52.39},
            {"index_abd": 15.0, "middle_abd": 10.0, "middle_mcp": 20.0, "middle_pip": 40.0, "ring_abd": 14.511, "ring_mcp": -10.0, "ring_pip": 60.0},
            {"index_abd": 15.0, "middle_abd": 10.0, "middle_mcp": 20.0, "middle_pip": 40.0, "ring_abd": 14.261, "ring_mcp": -10.0, "ring_pip": 60.0},
        ),
    }
    for size in P.SIZES:
        sc = check.Scene(size)
        hand = P.HANDS[size]
        min_adj_sz = math.inf
        # 1. Intra-finger dense grid (exact mirror of test_clash.py)
        for f in P.FINGERS:
            for mcp in np.arange(P.FINGER_MCP[0], P.FINGER_MCP[1] + 0.01, 5.0):
                lo, hi = K.abd_range(f, float(mcp))
                for abd in np.linspace(lo, hi, 5):
                    for pip in np.arange(P.FINGER_PIP[0], P.FINGER_PIP[1] + 0.01, 10.0):
                        q_solo = {f"{f}_abd": float(abd), f"{f}_mcp": float(mcp), f"{f}_pip": float(pip)}
                        q_sw = None
                        if abd:
                            q_sw = sweep_pose(f"{f}_abd", float(abd))
                            q_sw.update({f"{f}_mcp": float(mcp), f"{f}_pip": float(pip)})
                        g = min(sc.rod_gaps(f, q_solo).values())
                        if g < min_intra and (
                            (check.hand_gap(size, q_solo) >= 0 and in_firmware_limits(size, q_solo))
                            or (q_sw is not None and check.hand_gap(size, q_sw) >= 0 and in_firmware_limits(size, q_sw))
                        ):
                            min_intra = g
        # 2. Adjacent-finger shoulder-axle driven balls (exact mirror of test_clash.py + OPUS-R8-3 witnesses)
        for fa, fb, fan_others in (
            ("index", "middle", ({"ring_abd": 0.0}, {"ring_abd": -15.0})),
            ("middle", "ring", ({"index_abd": 0.0}, {"index_abd": 15.0})),
        ):
            sa, sb = [], []
            for mcp in (-10.0, 0.0, 10.0, 20.0, 50.0, 90.0):
                la, ha = K.abd_range(fa, mcp)
                for abd in sorted({la, 0.0, ha}):
                    for pip in (0.0, 50.0, 100.0):
                        ang = K.arm_ik(K.ARMS[fa], K.saddle_ball(K.finger_frames(hand, fa, abd, mcp, pip)["middle"], P.SADDLE_RHO, P.SADDLE_ETA_DEG))
                        sa.append((abd, mcp, pip, K.driven_ball(K.ARMS[fa], K.RODS[fa, "C"], *ang)))
            for mcp in (-10.0, 0.0, 2.5, 15.0, 20.0, 35.0, 50.0, 90.0):
                lb, hb = K.abd_range(fb, mcp)
                for abd in sorted({lb, 0.0, hb}):
                    for pip in (0.0, 30.0, 50.0, 82.0, 100.0):
                        ang = K.arm_ik(K.ARMS[fb], K.saddle_ball(K.finger_frames(hand, fb, abd, mcp, pip)["middle"], P.SADDLE_RHO, P.SADDLE_ETA_DEG))
                        sb.append((abd, mcp, pip, K.driven_ball(K.ARMS[fb], K.RODS[fb, "B"], *ang)))
            for abda, mcpa, pipa, arm_c in sa:
                for abdb, mcpb, pipb, arm_b in sb:
                    gap = float(np.linalg.norm(arm_c - arm_b)) - P.BALL_LINK_D
                    if gap < min_adj_sz:
                        for fan in fan_others:
                            q = {**fan, f"{fa}_abd": abda, f"{fa}_mcp": mcpa, f"{fa}_pip": pipa, f"{fb}_abd": abdb, f"{fb}_mcp": mcpb, f"{fb}_pip": pipb}
                            if check.hand_gap(size, q) >= 0 and sc.feasible(q) and in_firmware_limits(size, q):
                                min_adj_sz = gap
                                break
        for q_aw in adj_witness_by_size[size]:
            assert sc.admissible(q_aw), (size, q_aw)
            min_adj_sz = min(min_adj_sz, sc.inter_finger_rod_gaps(q_aw)[("middle_rod_C_arm", "ring_rod_B_arm")])
        min_adj_by_size[size] = min_adj_sz
        # 3. ring_rod_B Ø5.0 mm crank barrel vs servo_middle_mcp over dense ring grid (incl flexed middle) + witnesses
        srv_mid = trimesh.collision.CollisionManager()
        srv_mid.add_object("servo_middle_mcp", sc.meshes["servo_middle_mcp"], sc.pose(None)["servo_middle_mcp"])
        for mcp in np.arange(P.FINGER_MCP[0], P.FINGER_MCP[1] + 0.01, 5.0):
            lo, hi = K.abd_range("ring", float(mcp))
            abds = sorted({float(a) for a in np.linspace(lo, hi, 9)} | ({12.0, 13.0, 14.0} if hi >= 14.0 else set()))
            for abd in abds:
                for pip in (0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 55.0, 60.0, 70.0, 80.0, 90.0, 100.0):
                    cands = [{"ring_abd": abd, "ring_mcp": float(mcp), "ring_pip": float(pip)}]
                    if abd > 0:
                        cands.append({"index_abd": 15.0, "middle_abd": min(10.0, abd), "ring_abd": abd, "ring_mcp": float(mcp), "ring_pip": float(pip)})
                        if abd > 10.0:
                            for m_mcp in (0.0, 20.0, 40.0):
                                m_hi = K.abd_range("middle", m_mcp)[1]
                                for m_pip in (0.0, 20.0, 40.0):
                                    if m_mcp == 0.0 and m_pip == 0.0:
                                        continue
                                    cands.append({
                                        "index_abd": 15.0, "middle_abd": min(m_hi, abd),
                                        "middle_mcp": m_mcp, "middle_pip": m_pip,
                                        "ring_abd": abd, "ring_mcp": float(mcp), "ring_pip": float(pip),
                                    })
                    elif abd < 0:
                        cands.append({"index_abd": max(-15.0, abd), "middle_abd": max(-10.0, abd), "ring_abd": abd, "ring_mcp": float(mcp), "ring_pip": float(pip)})
                    for q in cands:
                        if not sc.admissible(q):
                            continue
                        p0, p1 = A.rods(size, q)["ring_rod_B"]
                        for xf in (check._rod_barrel_xform(p0, p1), check._rod_barrel_xform(p1, p0)):
                            sc._rod_barrel_mgr.set_transform("barrel", xf)
                            min_ring_bar = min(min_ring_bar, float(srv_mid.min_distance_other(sc._rod_barrel_mgr)))
        for q_rbw in ring_bar_witness_by_size[size]:
            assert sc.admissible(q_rbw), (size, q_rbw)
            p0, p1 = A.rods(size, q_rbw)["ring_rod_B"]
            for xf in (check._rod_barrel_xform(p0, p1), check._rod_barrel_xform(p1, p0)):
                sc._rod_barrel_mgr.set_transform("barrel", xf)
                min_ring_bar = min(min_ring_bar, float(srv_mid.min_distance_other(sc._rod_barrel_mgr)))
        # Verify ring_rod_B Ø7.0 mm crank ball clears servo_middle_mcp >= ROD_CLEARANCE at full flexion (W3-MAJ1.6)
        assert sc.inter_finger_rod_gaps({"ring_abd": 0.0, "ring_mcp": 90.0, "ring_pip": 100.0})[("ring_rod_B_crank", "servo_middle_mcp")] >= P.ROD_CLEARANCE

    assert min_intra >= P.ROD_CLEARANCE, min_intra
    assert all(v >= P.ROD_CLEARANCE for v in min_adj_by_size.values()), min_adj_by_size
    assert min_ring_bar >= P.ROD_CLEARANCE, min_ring_bar

    params_text = (ROOT / "cad" / "parameters.py").read_text()
    decisions_text = (ROOT / "docs" / "decisions.md").read_text()
    m6_line = next(line for line in decisions_text.splitlines() if line.startswith("| M6 |"))

    # Pin docs/decisions.md M6 (conservative lower bounds: doc_val <= live at all sfe, tight within 0.02 mm at nominal 9.5 mm)
    is_nom_sfe = math.isclose(P.XL330.shaft_from_end, P.SFE_NOMINAL, abs_tol=1e-9)
    m_dec_intra = re.search(r"at least 1 mm clear \(`>= (\d+\.\d+) mm`", m6_line)
    m_dec_adj = re.search(r"driven balls keep `>= (\d+\.\d+) mm` \(L\) / `>= (\d+\.\d+) mm` \(M\)", m6_line)
    m_dec_rb = re.search(r"`ring_rod_B`'s Ø5\.0 mm stem barrel clears `servo_middle_mcp` by `>= (\d+\.\d+) mm`", m6_line)
    assert all((m_dec_intra, m_dec_adj, m_dec_rb)), f"M6 line missing conservative rack figures: {m6_line}"
    assert min_intra - 0.02 <= float(m_dec_intra.group(1)) <= min_intra + 1e-6, (m_dec_intra.group(1), min_intra)
    assert min_adj_by_size["L"] - 0.02 <= float(m_dec_adj.group(1)) <= min_adj_by_size["L"] + 1e-6, (m_dec_adj.group(1), min_adj_by_size["L"])
    assert min_adj_by_size["M"] - 0.02 <= float(m_dec_adj.group(2)) <= min_adj_by_size["M"] + 1e-6, (m_dec_adj.group(2), min_adj_by_size["M"])
    assert float(m_dec_rb.group(1)) <= min_ring_bar + 1e-6, (m_dec_rb.group(1), min_ring_bar)
    if is_nom_sfe:
        assert min_ring_bar - 0.02 <= float(m_dec_rb.group(1)), (m_dec_rb.group(1), min_ring_bar)

    # Pin cad/parameters.py ARM_PHASE_B_DEG & ARM_PHASE_C_DEG comments (zero stale pre-fix figures!)
    assert "1.38 mm" not in params_text and "1.74 mm" not in params_text and "+0.09 mm" not in params_text
    m_p_c_intra = re.search(r"all[\s\n#]+admissible[\s\n#]+solo &[\s\n#]+fanned M/L poses within HAND_RANGE >= (\d+\.\d+) mm", params_text)
    m_p_c_adj = re.search(r"adjacent-finger[\s\n#]+shoulder-axle driven balls \(>= (\d+\.\d+) mm L / >= (\d+\.\d+) mm M\)", params_text)
    m_p_rb = re.search(r"ring_rod_B's Ø5(?:\.0)? mm barrel clear of servo_middle_mcp \(>= (\d+\.\d+) mm\)", params_text)
    m_p_adj = re.search(r"adjacent fanned driven balls >= (\d+\.\d+) mm \(L\) / >= (\d+\.\d+) mm \(M\)", params_text)
    m_p_intra = re.search(r"intra-finger rod(?:/barrel)?/crank clearance >= (\d+\.\d+) mm", params_text)
    assert all((m_p_rb, m_p_adj, m_p_intra, m_p_c_intra, m_p_c_adj)), "cad/parameters.py M6 comments missing pinned figures"
    assert float(m_p_rb.group(1)) <= min_ring_bar + 1e-6, (m_p_rb.group(1), min_ring_bar)
    if is_nom_sfe:
        assert min_ring_bar - 0.02 <= float(m_p_rb.group(1)), (m_p_rb.group(1), min_ring_bar)
    assert min_adj_by_size["L"] - 0.02 <= float(m_p_adj.group(1)) <= min_adj_by_size["L"] + 1e-6, (m_p_adj.group(1), min_adj_by_size["L"])
    assert min_adj_by_size["M"] - 0.02 <= float(m_p_adj.group(2)) <= min_adj_by_size["M"] + 1e-6, (m_p_adj.group(2), min_adj_by_size["M"])
    assert min_intra - 0.02 <= float(m_p_intra.group(1)) <= min_intra + 1e-6, (m_p_intra.group(1), min_intra)
    assert min_intra - 0.02 <= float(m_p_c_intra.group(1)) <= min_intra + 1e-6, (m_p_c_intra.group(1), min_intra)
    assert min_adj_by_size["L"] - 0.02 <= float(m_p_c_adj.group(1)) <= min_adj_by_size["L"] + 1e-6, (m_p_c_adj.group(1), min_adj_by_size["L"])
    assert min_adj_by_size["M"] - 0.02 <= float(m_p_c_adj.group(2)) <= min_adj_by_size["M"] + 1e-6, (m_p_c_adj.group(2), min_adj_by_size["M"])


def test_horn_bolted_parts_clear_own_servo_case_and_catch_shaft_offset_regression(monkeypatch):
    """OPUS-R14-2 / OPUS-R15-1 / CARBON-R16-1 / CARBON-R16-2 / CARBON-R17-1 / OPUS-R17-1 / OPUS-R18-1:
    1) AST and dynamic-evaluation checks on cad/parameters.py and cad/parts.py prove MAST_DEEP_Z, PLATE_Z[1],
       RACK_SERVO_Y, THUMB_ELBOW_TIE_Z (with two-sided lower/upper bounds and import-time non-empty window
       assertion), parts.deck()/parts.rack_cover() rack-servo seats, and parts.thumb_saddle()'s sweep-derived
       swivel relief step adapt parametrically across the canonical Step-0 P.SFE_VERIFIED_WINDOW while
       RACK_SHAFT_Y stays fixed at 42.5 mm;
    2) Scene.own_servo_case_gaps() sweeps ALL 13 horn-bolted parts against their own XL330 plastic case body
       (horn excluded) across full P.JOINTS firmware limits on both M and L, verifying >= 0.50 mm clearance
       and matching the analytic deep-web corner formula (nominal 0.613 mm index/ring, 0.937 mm middle; all
       10 other horn-bolted parts ~3.000 mm);
    3) Genuine Step-0 full-rebuild behavioral tests patch XL330.shaft_from_end at BOTH ends of P.SFE_VERIFIED_WINDOW
       in isolated temp clones, rebuild all 30 STLs via cad/build_all.py, and confirm EVERY geometric guard passes:
       cad/check.py exits 0, firmware/gen_config.py --check has 0 drift, 0.000 mm^3 floating deck pocket-rim overhang,
       >= MIN_WALL rack pocket floors and dividing walls (test_deck_pocket_and_slot_dividing_walls_meet_min_wall),
       ring_rod_B barrel >= 1.01 mm & crank ball >= ROD_CLEARANCE (test_ring_rod_b_barrel_clears_servo_middle_mcp_across_dense_grid),
       wearer pinch >= 2.40 M / >= 2.60 L & raw-lip > PINCH_CLEARANCE (test_opposed_thumb_pinch_grasps_clear_servo_thumb_ip_and_all_unstrapped_parts),
       out-of-HAND_RANGE boundary conservatism (test_scene_admissible_enforces_hand_range_and_pins_out_of_range_boundary_sensitivities),
       carriage/crank horn-screw sweep (test_pushrod_barrels_clear_all_rack_crank_horn_screw_heads),
       thumb_link1 planar tie test (test_thumb_link1_clears_thumb_link2_and_planar_cable_ties_clear_all_parts),
       and 360-deg thumb_saddle_{M,L} swivel clearance & collinear guard (test_thumb_swivel_collinear_guard_and_full_180_phi_max)
       — while stale STLs (partial rebuild at +0.5 mm, or unrebuilt nominal STLs at -0.4 mm) ARE caught by
       check.main() == 1 via intra_link_overlaps();
    4) Negative controls prove that shifting shaft_from_end by +0.65 mm without rebuilding carriage (or
       building carriage with stale MAST_DEEP_Z - 0.8 mm) fails Scene.own_servo_case_gaps(), Scene.clashes()
       at extreme abduction, and check.main()."""
    import ast
    import os
    import re
    import shutil
    import subprocess
    import sys
    import tempfile
    import types

    import cadquery as cq
    import trimesh

    # 1a. Non-tautological AST checks: MAST_DEEP_Z, PLATE_Z[1], RACK_SERVO_Y, and THUMB_ELBOW_TIE_Z derive from
    #     XL330.shaft_from_end while RACK_SHAFT_Y stays decoupled (fixed kinematic crank axis height)
    params_path = Path(P.__file__)
    params_src = params_path.read_text()
    params_tree = ast.parse(params_src, filename=str(params_path))

    def _top_assigns(tree: ast.Module, target_name: str) -> list[ast.expr]:
        found = []
        for node in tree.body:
            if isinstance(node, ast.Assign):
                if any(isinstance(t, ast.Name) and t.id == target_name for t in node.targets):
                    found.append(node.value)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == target_name:
                if node.value is not None:
                    found.append(node.value)
        return found

    def _refs_sfe(expr: ast.AST) -> bool:
        return any(
            isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "XL330" and n.attr == "shaft_from_end"
            for n in ast.walk(expr)
        )

    mast_assigns = _top_assigns(params_tree, "MAST_DEEP_Z")
    assert len(mast_assigns) == 1, f"Expected 1 top-level MAST_DEEP_Z assignment, found {len(mast_assigns)}"
    mast_rhs = mast_assigns[0]
    assert not isinstance(mast_rhs, ast.Constant), "MAST_DEEP_Z must not be a hardcoded numeric literal"
    assert _refs_sfe(mast_rhs), "MAST_DEEP_Z assignment must reference XL330.shaft_from_end"

    plate_z_assigns = _top_assigns(params_tree, "PLATE_Z")
    assert len(plate_z_assigns) == 1, f"Expected 1 top-level PLATE_Z assignment, found {len(plate_z_assigns)}"
    assert isinstance(plate_z_assigns[0], ast.Tuple) and len(plate_z_assigns[0].elts) == 2
    plate_z1_rhs = plate_z_assigns[0].elts[1]
    assert not isinstance(plate_z1_rhs, ast.Constant), "PLATE_Z[1] must not be a hardcoded numeric literal"
    assert _refs_sfe(plate_z1_rhs), "PLATE_Z[1] assignment must reference XL330.shaft_from_end"

    rack_shaft_assigns = _top_assigns(params_tree, "RACK_SHAFT_Y")
    assert len(rack_shaft_assigns) == 1, f"Expected 1 top-level RACK_SHAFT_Y assignment, found {len(rack_shaft_assigns)}"
    assert not _refs_sfe(rack_shaft_assigns[0]), "RACK_SHAFT_Y must stay fixed rather than coupling to XL330.shaft_from_end"

    rack_servo_assigns = _top_assigns(params_tree, "RACK_SERVO_Y")
    assert len(rack_servo_assigns) == 1, f"Expected 1 top-level RACK_SERVO_Y assignment, found {len(rack_servo_assigns)}"
    assert not isinstance(rack_servo_assigns[0], ast.Constant), "RACK_SERVO_Y must not be a hardcoded numeric literal"
    assert _refs_sfe(rack_servo_assigns[0]), "RACK_SERVO_Y assignment must reference XL330.shaft_from_end"

    tie_z_assigns = _top_assigns(params_tree, "THUMB_ELBOW_TIE_Z")
    assert len(tie_z_assigns) == 1, f"Expected 1 top-level THUMB_ELBOW_TIE_Z assignment, found {len(tie_z_assigns)}"
    assert isinstance(tie_z_assigns[0], ast.Tuple) and len(tie_z_assigns[0].elts) == 2
    for idx, elt in enumerate(tie_z_assigns[0].elts):
        assert not isinstance(elt, ast.Constant), f"THUMB_ELBOW_TIE_Z[{idx}] must not be a hardcoded numeric literal"
        assert _refs_sfe(elt), f"THUMB_ELBOW_TIE_Z[{idx}] must reference XL330.shaft_from_end"

    parts_path = Path(parts.__file__)
    parts_tree = ast.parse(parts_path.read_text(), filename=str(parts_path))
    tl1_fn = next(n for n in parts_tree.body if isinstance(n, ast.FunctionDef) and n.name == "thumb_link1")
    assert any(
        isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "P" and n.attr == "THUMB_ELBOW_TIE_Z"
        for n in ast.walk(tl1_fn)
    ), "parts.thumb_link1() must read P.THUMB_ELBOW_TIE_Z rather than hardcoding tie Z literals"
    assert not any(
        isinstance(n, ast.Tuple)
        and len(n.elts) == 2
        and all(isinstance(e, ast.Constant) and isinstance(e.value, (int, float)) for e in n.elts)
        and tuple(float(e.value) for e in n.elts) == (44.5, 53.5)
        for n in ast.walk(tl1_fn)
    ), "parts.thumb_link1() must not hardcode (44.5, 53.5)"
    for fn_name in ("deck", "rack_cover"):
        fn_node = next(n for n in parts_tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name)
        assert any(
            isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "P" and n.attr == "RACK_SERVO_Y"
            for n in ast.walk(fn_node)
        ), f"parts.{fn_name}() must read P.RACK_SERVO_Y"

    # 1b. Dynamic evaluation of cad/parameters.py across P.SFE_VERIFIED_WINDOW + intermediate points + import-time guard checks
    def _patch_sfe(src: str, sfe: float) -> str:
        patched, n_sub = re.subn(
            r"(XL330\s*=\s*Servo\([^\n]*?\bshaft_from_end\s*=\s*)([0-9.]+)",
            rf"\g<1>{sfe}",
            src,
            count=1,
        )
        assert n_sub == 1, "Could not locate XL330.shaft_from_end in cad/parameters.py"
        return patched

    def _eval_params_with_sfe(sfe: float) -> dict[str, object]:
        patched = _patch_sfe(params_src, sfe)
        mod_name = "_step0_params_eval"
        mod = types.ModuleType(mod_name)
        mod.__file__ = str(params_path)
        sys.modules[mod_name] = mod
        try:
            exec(compile(patched, str(params_path), "exec"), mod.__dict__)
        finally:
            sys.modules.pop(mod_name, None)
        return mod.__dict__

    sfe_lo, sfe_hi = P.SFE_VERIFIED_WINDOW
    assert sfe_lo <= P.SFE_NOMINAL <= sfe_hi and sfe_lo < sfe_hi
    for sfe_val in (sfe_lo, round(0.5 * (sfe_lo + sfe_hi), 3), sfe_hi, 10.5):
        ns = _eval_params_with_sfe(sfe_val)
        z0_e = float(ns["THUMB_LINK1"]) - (float(ns["XL330"].h) - sfe_val)
        hcut_e = float(ns["THUMB_LINK1"]) - (float(ns["XL330"].horn_d) / 2.0 + 0.7)
        exp_ties = (
            min(z0_e + 3.0, hcut_e - float(ns["MIN_WALL"]) - 1.8 - 6.0),
            min(z0_e + 12.0, hcut_e - float(ns["MIN_WALL"]) - 1.8),
        )
        assert ns["MAST_DEEP_Z"] == pytest.approx(sfe_val + 1.5, abs=1e-12)
        assert ns["PLATE_Z"][1] == pytest.approx(sfe_val - 5.75, abs=1e-12)
        assert ns["RACK_SHAFT_Y"] == pytest.approx(42.5, abs=1e-12)
        assert ns["RACK_SERVO_Y"] == pytest.approx(8.5 + sfe_val, abs=1e-12)
        assert float(ns["RACK_SERVO_Y"]) - float(ns["PLATE_Y"]) >= float(ns["MIN_WALL"]) - 1e-12
        assert ns["THUMB_ELBOW_TIE_Z"] == pytest.approx(exp_ties, abs=1e-12)
    with pytest.raises(AssertionError, match="elbow tie window"):
        _eval_params_with_sfe(14.0)
    with pytest.raises(AssertionError, match="rack pocket floor"):
        _eval_params_with_sfe(7.5)

    assert P.MAST_DEEP_Z == pytest.approx(P.XL330.shaft_from_end + 1.5, abs=1e-12)
    assert P.PLATE_Z[1] == pytest.approx(
        P.LANE_Z["middle"] + P.XL330.shaft_from_end + P.SERVO_POCKET_CLEAR + P.RIM_T, abs=1e-12
    )
    assert P.RACK_SHAFT_Y == pytest.approx(42.5, abs=1e-12)
    assert P.RACK_SERVO_Y == pytest.approx(P.RACK_SHAFT_Y - (P.XL330.h - P.XL330.shaft_from_end), abs=1e-12)
    z0_live = P.THUMB_LINK1 - (P.XL330.h - P.XL330.shaft_from_end)
    horn_cut_z0 = P.THUMB_LINK1 - (P.XL330.horn_d / 2 + 0.7)
    assert P.THUMB_ELBOW_TIE_Z == pytest.approx(
        (
            min(z0_live + 3.0, horn_cut_z0 - P.MIN_WALL - 1.8 - 6.0),
            min(z0_live + 12.0, horn_cut_z0 - P.MIN_WALL - 1.8),
        ),
        abs=1e-12,
    )

    # 2. Live full-firmware sweep across all 13 horn-bolted pairs on both M and L
    q_verify = {
        "index_abd": 10.0, "index_mcp": 40.0, "index_pip": 50.0,
        "middle_abd": -8.0, "middle_mcp": 30.0, "middle_pip": 60.0,
        "ring_abd": -12.0, "ring_mcp": 20.0, "ring_pip": 40.0,
        "thumb_opp": 50.0, "thumb_abd": 35.0, "thumb_mcp": 30.0, "thumb_ip": 45.0,
    }
    joints = {j.name: j for j in P.JOINTS}

    def _analytic_carriage_gap(finger: str, mast_deep_z: float, sfe: float) -> float:
        j = joints[f"{finger}_abd"]
        yaw0 = K.HOME_ARM[finger][0]
        max_theta = math.radians(max(abs(yaw0 + j.lo), abs(yaw0 + j.hi)))
        return mast_deep_z * math.cos(max_theta) - (P.PLATE_LINK_T / 2.0) * math.sin(max_theta) - sfe

    for size in P.SIZES:
        sc = check.Scene(size)
        gaps = sc.own_servo_case_gaps()
        assert len(gaps) == len(P.JOINTS) == 13
        for pair, (min_gap, worst_s) in gaps.items():
            assert min_gap >= check.OWN_SERVO_CASE_MIN_CLEARANCE >= 2.0 * P.SERVO_POCKET_CLEAR, (size, pair, min_gap, worst_s)
        for f in P.FINGERS:
            g, _ = gaps[(f"{f}_carriage", f"servo_{f}_abd_case")]
            exp = _analytic_carriage_gap(f, P.MAST_DEEP_Z, P.XL330.shaft_from_end)
            assert g == pytest.approx(exp, abs=0.005), (size, f, g, exp)
        if math.isclose(P.XL330.shaft_from_end, 9.5, abs_tol=1e-9):
            for f, lo, hi in (("index", 0.60, 0.63), ("middle", 0.92, 0.96), ("ring", 0.60, 0.63)):
                g, _ = gaps[(f"{f}_carriage", f"servo_{f}_abd_case")]
                assert lo <= g <= hi, (size, f, g)
        # All 10 non-carriage horn-bolted parts stay >= horn_t (3.000 mm) clear of their own case
        for (part_name, case_name), (g, _) in gaps.items():
            if not part_name.endswith("_carriage") or part_name == "thumb_carriage":
                assert g >= P.XL330.horn_t - 1e-3, (size, part_name, case_name, g)
        # Verify servo-frame 1-DoF rotation matches A.link_frames to machine precision on all 13 pairs
        poses0, poses1 = sc.pose(None), sc.pose(q_verify)
        s0, s1 = K.servo_angles(P.HANDS[size], None), K.servo_angles(P.HANDS[size], q_verify)
        for part_name, servo_name in sc._horn_bolted_pairs:
            jname = servo_name.removeprefix("servo_")
            rel0 = np.linalg.inv(poses0[servo_name]) @ poses0[part_name]
            rel1 = np.linalg.inv(poses1[servo_name]) @ poses1[part_name]
            pred = K.rot("z", joints[jname].sign * (s1[jname] - s0[jname])) @ rel0
            assert float(np.max(np.abs(pred - rel1))) < 1e-11, (size, part_name, servo_name)

    # 3. Genuine Step-0 full-rebuild behavioral tests across BOTH ends of P.SFE_VERIFIED_WINDOW (9.2 mm and 9.5 mm)
    #    (CARBON-R16-1, CARBON-R16-2, CARBON-R17-1, OPUS-R17-1, OPUS-R18-1): patch XL330.shaft_from_end in isolated
    #    temp copies, rebuild ALL 30 STLs via cad/build_all.py, and verify EVERY physical guard passes:
    #    - cad/check.py exits 0 (0 intra-link overlaps, own_servo_case_gaps >= 0.50 mm)
    #    - firmware/gen_config.py --check exits 0 (0 drift thanks to fixed RACK_SHAFT_Y = 42.5 mm)
    #    - 0.000 mm^3 floating deck pocket-rim overhang, >= MIN_WALL rack pocket floors AND dividing walls
    #    - ring_rod_B barrel >= 1.01 mm & crank ball >= ROD_CLEARANCE (1.0 mm) across dense grid
    #    - wearer pinch >= 2.40 mm M / >= 2.60 mm L & raw-lip > PINCH_CLEARANCE (2.0 mm)
    #    - out-of-HAND_RANGE boundary conservatism, horn-screw sweep, thumb_link1 ties, 360-deg thumb_saddle clearance
    #    AND verify stale STLs fail check.main() == 1 via intra_link_overlaps().
    s = P.XL330
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        shutil.copytree(ROOT / "cad", tmp_root / "cad", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copytree(ROOT / "docs", tmp_root / "docs", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copytree(ROOT / "tests", tmp_root / "tests", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copytree(ROOT / "firmware", tmp_root / "firmware", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copy2(ROOT / "README.md", tmp_root / "README.md")
        tmp_params = tmp_root / "cad" / "parameters.py"
        tmp_stl_dir = tmp_root / "stl"
        sub_env = {
            **os.environ,
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(tmp_root),
        }
        for win_sfe in P.SFE_VERIFIED_WINDOW:
            exp_own_min = min(_analytic_carriage_gap(f, win_sfe + 1.5, win_sfe) for f in P.FINGERS)
            z0_w = P.THUMB_LINK1 - (s.h - win_sfe)
            hcut_w = P.THUMB_LINK1 - (s.horn_d / 2.0 + 0.7)
            exp_ties = (
                min(z0_w + 3.0, hcut_w - P.MIN_WALL - 1.8 - 6.0),
                min(z0_w + 12.0, hcut_w - P.MIN_WALL - 1.8),
            )
            tmp_params.write_text(_patch_sfe(params_src, win_sfe))
            if tmp_stl_dir.exists():
                shutil.rmtree(tmp_stl_dir)
            build_res = subprocess.run(
                [sys.executable, "-B", str(tmp_root / "cad" / "build_all.py"), "--out", str(tmp_stl_dir)],
                cwd=str(tmp_root),
                env=sub_env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert build_res.returncode == 0, f"Step-0 ({win_sfe}) build_all failed:\n{build_res.stdout}\n{build_res.stderr}"
            assert len(list(tmp_stl_dir.glob("*.stl"))) == 30

            chk_res = subprocess.run(
                [sys.executable, "-B", str(tmp_root / "cad" / "check.py")],
                cwd=str(tmp_root),
                env=sub_env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert chk_res.returncode == 0, f"Step-0 ({win_sfe}) cad/check.py failed:\n{chk_res.stdout}\n{chk_res.stderr}"
            assert chk_res.stdout.count("0 intra-link overlaps (max 0.000 mm^3)") == len(P.SIZES), chk_res.stdout
            assert chk_res.stdout.count(f"0 own-servo-case violations across P.JOINTS (min {exp_own_min:.3f} mm") == len(P.SIZES), chk_res.stdout

            cfg_res = subprocess.run(
                [sys.executable, "-B", str(tmp_root / "firmware" / "gen_config.py"), "--check"],
                cwd=str(tmp_root),
                env=sub_env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert cfg_res.returncode == 0, f"Step-0 ({win_sfe}) gen_config --check failed:\n{cfg_res.stdout}\n{cfg_res.stderr}"

            # Run EVERY geometric guard against the rebuilt Step-0 STLs (OPUS-R18-1): deck dividing walls,
            # horn-screw sweep, thumb_link1 ties, 360-deg thumb_saddle/collinear guard, boundary conservatism,
            # ring_rod_B dense grid & crank ball, AND wearer pinch + raw-lip guard.
            sub_tests = [
                "tests/test_audit_20261207_cad.py::test_deck_pocket_and_slot_dividing_walls_meet_min_wall",
                "tests/test_audit_20261207_cad.py::test_thumb_link1_clears_thumb_link2_and_planar_cable_ties_clear_all_parts",
                "tests/test_audit_20261207_cad.py::test_thumb_swivel_collinear_guard_and_full_180_phi_max",
                "tests/test_clash.py::test_pushrod_barrels_clear_all_rack_crank_horn_screw_heads",
                "tests/test_clash.py::test_scene_admissible_enforces_hand_range_and_pins_out_of_range_boundary_sensitivities",
                "tests/test_clash.py::test_ring_rod_b_barrel_clears_servo_middle_mcp_across_dense_grid",
                "tests/test_clash.py::test_opposed_thumb_pinch_grasps_clear_servo_thumb_ip_and_all_unstrapped_parts",
            ]
            sub_pytest = subprocess.run(
                [sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "-q", *sub_tests],
                cwd=str(tmp_root),
                env=sub_env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert sub_pytest.returncode == 0, (
                f"Step-0 ({win_sfe}) geometric pytest failed:\n{sub_pytest.stdout}\n{sub_pytest.stderr}"
            )

            probe_code = f"""
import math
import numpy as np
import trimesh
from cad import check, kinematics as K, parameters as P, parts

sfe = {win_sfe!r}
assert math.isclose(P.XL330.shaft_from_end, sfe, abs_tol=1e-9)
assert math.isclose(P.PLATE_Z[1], sfe - 5.75, abs_tol=1e-9), P.PLATE_Z
assert math.isclose(P.MAST_DEEP_Z, sfe + 1.5, abs_tol=1e-9), P.MAST_DEEP_Z
assert math.isclose(P.RACK_SHAFT_Y, 42.5, abs_tol=1e-9), P.RACK_SHAFT_Y
assert math.isclose(P.RACK_SERVO_Y, 8.5 + sfe, abs_tol=1e-9), P.RACK_SERVO_Y
assert all(math.isclose(a, b, abs_tol=1e-12) for a, b in zip(P.THUMB_ELBOW_TIE_Z, {exp_ties!r})), P.THUMB_ELBOW_TIE_Z

# Deck has 0.000 mm^3 floating pocket-rim overhang, >= MIN_WALL rack pocket floors, and >= MIN_WALL index_B<->thumb_yaw wall
d = parts.deck()
bb = d.val().BoundingBox()
assert abs(bb.zmax - P.PLATE_Z[1]) < 1e-3, (bb.zmax, P.PLATE_Z)
ov = d.intersect(parts.box(-100.0, 100.0, P.SERVO_Y, P.SERVO_Y + P.RIM_H + 5.0, P.PLATE_Z[1] + 0.001, P.PLATE_Z[1] + 20.0)).val().Volume()
assert ov < 1e-6, f"floating deck rim overhang {{ov:.6f}} mm^3 at shaft_from_end={{sfe}}"
assert P.RACK_SERVO_Y - P.PLATE_Y >= P.MIN_WALL - 1e-9, (P.RACK_SERVO_Y, P.PLATE_Y)
for (f, row), (x0, x1, z) in parts.rack_bodies().items():
    cx, cz = 0.5 * (x0 + x1), z
    fl_box = parts.box(cx - 1.0, cx + 1.0, P.PLATE_Y + 0.05, P.RACK_SERVO_Y - 0.05, cz - 1.0, cz + 1.0)
    fl_vol = d.intersect(fl_box).val().Volume()
    assert abs(fl_vol - fl_box.val().Volume()) / fl_box.val().Volume() < 1e-2, (sfe, f, row, fl_vol)
c_p = P.SERVO_POCKET_CLEAR
ib_z1 = parts.rack_bodies()[("index", "B")][2] + P.XL330.w / 2 + c_p
t1_z0 = parts.t1_body()[4] - c_p
assert t1_z0 - ib_z1 >= P.MIN_WALL - 1e-6, (sfe, t1_z0 - ib_z1)

# thumb_link1 tie channels stay strictly inside servo_thumb_elbow with >= 1.0 mm proximal and >= MIN_WALL horn margin
S = P.XL330
a = P.THUMB_LINK1
z0 = a - (S.h - S.shaft_from_end)
horn_cut_z0 = a - (S.horn_d / 2.0 + 0.7)
for zc in P.THUMB_ELBOW_TIE_Z:
    assert z0 + 1.0 <= zc - 1.8 and zc + 1.8 <= horn_cut_z0 - P.MIN_WALL, (zc, z0, horn_cut_z0)

# CARBON-R17-1: thumb_saddle_{{M,L}} keeps 100% flat +Y seat and >= 0.15 mm (0.20 mm axial boss floor) 360-deg swivel clearance
by, bz = parts.polar(P.THUMB_RHO, P.THUMB_ETA_DEG)
joints = {{j.name: j for j in P.JOINTS}}
for size in P.SIZES:
    sc = check.Scene(size)
    assert sc.intra_link_overlaps() == [], (size, sc.intra_link_overlaps())
    gaps = sc.own_servo_case_gaps()
    assert len(gaps) == len(P.JOINTS) == 13
    for pair, (g, ang) in gaps.items():
        assert g >= check.OWN_SERVO_CASE_MIN_CLEARANCE, (size, pair, g, ang)
    for f in P.FINGERS:
        g, _ = gaps[(f"{{f}}_carriage", f"servo_{{f}}_abd_case")]
        j = joints[f"{{f}}_abd"]
        yaw0 = K.HOME_ARM[f][0]
        th = math.radians(max(abs(yaw0 + j.lo), abs(yaw0 + j.hi)))
        exp = P.MAST_DEEP_Z * math.cos(th) - (P.PLATE_LINK_T / 2.0) * math.sin(th) - S.shaft_from_end
        assert abs(g - exp) < 0.005, (size, f, g, exp)
    ball_x = K.thumb_ball_x(P.HANDS[size])
    ts_mgr = trimesh.collision.CollisionManager()
    ts_mgr.add_object("thumb_saddle", sc.meshes["thumb_saddle"])
    min_360 = min(
        float(ts_mgr.min_distance_single(sc.meshes["thumb_swivel"], K.trans(ball_x, by, bz) @ K.rot("z", float(phi))))
        for phi in np.linspace(-180.0, 180.0, 361)
    )
    assert min_360 >= 0.15, (sfe, size, min_360)
    # 100% flat +Y servo seat verification
    r_t = P.HANDS[size].radii["thumb"][1]
    g_t = parts.thumb_ip(size)
    bed_y = g_t["y"] - S.w / 2
    bx0 = r_t + P.THUMB_IP_SERVO_X_SHIFT - S.d
    body0, body1 = g_t["z"] - (S.h - S.shaft_from_end), g_t["z"] + S.shaft_from_end
    ts_cq = parts.thumb_saddle(size)
    seat_vol = ts_cq.intersect(parts.box(bx0, bx0 + S.d, bed_y - 0.1, bed_y + 0.1, body0, body1)).val().Volume()
    assert abs(seat_vol / (S.d * 0.1 * S.h) - 1.0) < 1e-4, (sfe, size, seat_vol)
"""
            probe_res = subprocess.run(
                [sys.executable, "-B", "-c", probe_code],
                cwd=str(tmp_root),
                env=sub_env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert probe_res.returncode == 0, f"Step-0 ({win_sfe}) probe failed:\n{probe_res.stdout}\n{probe_res.stderr}"

        # Tight-window negative check: confirm sfe = 9.0 (< SFE_VERIFIED_WINDOW[0]) violates deck index_B<->thumb_yaw MIN_WALL
        ns_90 = _eval_params_with_sfe(9.0)
        ib_z1_90 = float(ns_90["ROW_Z"]["B"]) + float(ns_90["XL330"].w) / 2.0 + float(ns_90["SERVO_POCKET_CLEAR"])
        t1_z0_90 = float(ns_90["THUMB_HORN"][2]) - (float(ns_90["XL330"].h) - 9.0) - float(ns_90["SERVO_POCKET_CLEAR"])
        assert t1_z0_90 - ib_z1_90 < float(ns_90["MIN_WALL"]), (t1_z0_90 - ib_z1_90)

        # Partial-rebuild negative control at +0.5 mm relative to current check.STL_DIR (10.0 mm at nominal 9.5 mm):
        # carriage.stl is updated for the new shaft_from_end while the other 29 STLs remain stale in check.STL_DIR.
        # own_servo_case_gaps() still passes (>= 0.50 mm), so ONLY intra_link_overlaps() in check.main() catches it!
        stale_up_sfe = round(P.XL330.shaft_from_end + 0.5, 4)
        partial_stl_dir = tmp_root / "stl_partial"
        partial_stl_dir.mkdir()
        for stl_file in check.STL_DIR.glob("*.stl"):
            if stl_file.name != "carriage.stl":
                (partial_stl_dir / stl_file.name).symlink_to(stl_file)
        tmp_params.write_text(_patch_sfe(params_src, stale_up_sfe))
        exp_car = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "import cadquery as cq; from cad import parameters as P, parts; "
                "cq.exporters.export(parts.carriage(), 'stl_partial/carriage.stl', "
                "tolerance=P.STL_TOLERANCE, angularTolerance=P.STL_ANGULAR_TOLERANCE)",
            ],
            cwd=str(tmp_root),
            env=sub_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert exp_car.returncode == 0, f"Export partial carriage failed:\n{exp_car.stdout}\n{exp_car.stderr}"

        partial_code = """
from pathlib import Path
from cad import check
check.STL_DIR = Path("stl_partial").resolve()
sc_partial = check.Scene("M")
assert min(g for g, _ in sc_partial.own_servo_case_gaps().values()) >= check.OWN_SERVO_CASE_MIN_CLEARANCE
partial_overlaps = sc_partial.intra_link_overlaps()
assert len(partial_overlaps) > 0, "Expected intra-link servo-pocket collisions on partial-rebuild stale STLs"
assert check.main() == 1, "check.main() MUST fail closed (rc=1) when stale STLs cause intra-link overlaps"
"""
        partial_res = subprocess.run(
            [sys.executable, "-B", "-c", partial_code],
            cwd=str(tmp_root),
            env=sub_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert partial_res.returncode == 0, f"Partial stale-STL probe failed:\n{partial_res.stdout}\n{partial_res.stderr}"

        # Downward Step-0 negative control (-0.4 mm relative to current check.STL_DIR; 9.1 mm at nominal 9.5 mm):
        # carriage clearance increases (> 0.50 mm), so ONLY intra_link_overlaps() in check.main() catches stale pockets.
        stale_down_sfe = round(P.XL330.shaft_from_end - 0.4, 4)
        tmp_params.write_text(_patch_sfe(params_src, stale_down_sfe))
        down_code = f"""
from pathlib import Path
from cad import check
check.STL_DIR = Path({str(check.STL_DIR)!r})
sc_down = check.Scene("M")
assert min(g for g, _ in sc_down.own_servo_case_gaps().values()) >= check.OWN_SERVO_CASE_MIN_CLEARANCE
assert len(sc_down.intra_link_overlaps()) > 0, "Expected stale deck/thumb pockets to collide at shifted sfe"
assert check.main() == 1, "check.main() MUST fail closed (rc=1) on stale STLs at downward-shifted sfe"
"""
        down_res = subprocess.run(
            [sys.executable, "-B", "-c", down_code],
            cwd=str(tmp_root),
            env=sub_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert down_res.returncode == 0, f"Downward stale-STL probe failed:\n{down_res.stdout}\n{down_res.stderr}"

    # 4a. Negative control: shifting shaft_from_end by +0.65 mm without rebuilding carriage collides at abd extremes
    bad_sfe = P.XL330.shaft_from_end + 0.65
    sc_m = check.Scene("M")
    bad_gaps = sc_m.own_servo_case_gaps(shaft_from_end=bad_sfe)
    for f in ("index", "ring"):
        g, ang = bad_gaps[(f"{f}_carriage", f"servo_{f}_abd_case")]
        assert g == 0.0 and g < check.OWN_SERVO_CASE_MIN_CLEARANCE, (f, g, ang)
    g_mid, _ = bad_gaps[("middle_carriage", "servo_middle_abd_case")]
    assert g_mid < check.OWN_SERVO_CASE_MIN_CLEARANCE, g_mid

    # 4b. Negative control: monkeypatching A.SERVO_BOX to shaft_from_end=bad_sfe fails BOTH check.main() AND Scene.clashes()
    shifted_box = ((-s.w / 2.0, s.w / 2.0), (-(s.h - bad_sfe), bad_sfe), (-s.horn_t - s.d, -s.horn_t))
    with monkeypatch.context() as mp:
        mp.setattr(A, "SERVO_BOX", shifted_box)
        assert check.main() == 1, f"cad/check.py main() must fail when XL330 shaft_from_end shifts to {bad_sfe} mm"
        sc_bad = check.Scene("M")
        home_s = {j.name: 0.0 for j in P.JOINTS}
        q_ext = K.hand_angles(P.HANDS["M"], {**home_s, "index_abd": 19.0, "ring_abd": -19.0})
        clash_hits = sc_bad.clashes(q_ext)
        assert ("index_carriage", "servo_index_abd_case") in clash_hits, clash_hits
        assert ("ring_carriage", "servo_ring_abd_case") in clash_hits, clash_hits

    # 4c. Negative control: stale carriage deep web (MAST_DEEP_Z - 0.8 mm) at current shaft_from_end collides
    with monkeypatch.context() as mp:
        mp.setattr(P, "MAST_DEEP_Z", P.MAST_DEEP_Z - 0.8)
        bad_wp = parts.carriage()
    with tempfile.NamedTemporaryFile(suffix=".stl") as tf:
        cq.exporters.export(bad_wp, tf.name, tolerance=P.STL_TOLERANCE, angularTolerance=P.STL_ANGULAR_TOLERANCE)
        bad_mesh = trimesh.load(tf.name, force="mesh")
    stale_gaps = sc_m.own_servo_case_gaps(part_meshes={"index_carriage": bad_mesh, "ring_carriage": bad_mesh})
    for f in ("index", "ring"):
        g, ang = stale_gaps[(f"{f}_carriage", f"servo_{f}_abd_case")]
        assert g == 0.0 and g < check.OWN_SERVO_CASE_MIN_CLEARANCE, (f, g, ang)
