"""Every printed glove1 part, as CadQuery solids built only from cad/parameters.py.

Each part is modelled in the frame of the link it rides on (cad/assembly.py lists the frames),
so the assembly places it with that link's transform and nothing else. Arm plates lie in the
link's YZ plane and are extruded along X. docs/decisions.md M4-M10 explain the shapes.
"""

from __future__ import annotations

import math

import cadquery as cq

from cad import kinematics as K
from cad import parameters as P

S = P.XL330
T = P.PLATE_LINK_T


# --- Primitives -----------------------------------------------------------------------
def box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> cq.Workplane:
    return cq.Workplane("XY").box(x1 - x0, y1 - y0, z1 - z0, centered=False).translate((x0, y0, z0))


def cyl_x(r: float, x0: float, x1: float, y: float = 0.0, z: float = 0.0) -> cq.Workplane:
    return cq.Workplane("YZ").center(y, z).circle(r).extrude(x1 - x0).translate((x0, 0, 0))


def cyl_y(r: float, y0: float, y1: float, x: float = 0.0, z: float = 0.0) -> cq.Workplane:
    return cq.Workplane("ZX").center(z, x).circle(r).extrude(y1 - y0).translate((0, y0, 0))


def cyl_z(r: float, z0: float, z1: float, x: float = 0.0, y: float = 0.0) -> cq.Workplane:
    return cq.Workplane("XY").center(x, y).circle(r).extrude(z1 - z0).translate((0, 0, z0))


def polar(radius: float, deg: float) -> tuple[float, float]:
    """(y, z) at `deg` from +Z towards +Y: the angle convention of cad/kinematics.py."""
    return radius * math.sin(math.radians(deg)), radius * math.cos(math.radians(deg))


def bar(p0: tuple[float, float], p1: tuple[float, float], width: float, x0: float, t: float = T,
        r0: float | None = None, r1: float | None = None) -> cq.Workplane:
    """A flat plate in the YZ plane from p0 to p1 (each (y, z)) with a round boss at each end."""
    (y0, z0), (y1, z1) = p0, p1
    length = math.hypot(y1 - y0, z1 - z0)
    ny, nz = -(z1 - z0) / length * width / 2, (y1 - y0) / length * width / 2
    body = cq.Workplane("YZ").polyline([(y0 + ny, z0 + nz), (y1 + ny, z1 + nz), (y1 - ny, z1 - nz), (y0 - ny, z0 - nz)])
    out = body.close().extrude(t).translate((x0, 0, 0))
    for (y, z), r in ((p0, r0), (p1, r1)):
        out = out.union(cyl_x(width / 2 if r is None else r, x0, x0 + t, y, z))
    return out


def pin(solid: cq.Workplane, y: float, z: float, d: float = P.PIN_BORE) -> cq.Workplane:
    return solid.cut(cyl_x(d / 2, -60, 60, y, z))


def horn_holes_x(solid: cq.Workplane, y: float = 0.0, z: float = 0.0, phase_deg: float = 45.0) -> cq.Workplane:
    """Four M2 clearance holes on the horn's pitch circle plus the centre screw, along X."""
    solid = solid.cut(cyl_x(P.M2_CLEAR / 2 + 0.6, -60, 60, y, z))
    for k in range(4):
        dy, dz = polar(S.horn_pcd / 2, phase_deg + 90 * k)
        solid = solid.cut(cyl_x(P.M2_CLEAR / 2, -60, 60, y + dy, z + dz))
    return solid


def cap(radius: float, z0: float, z1: float) -> cq.Workplane:
    """Finger cap: covers only the back of the finger, no wider than the finger itself, so neighbouring
    fingers can close. A 10 mm strap threads the two slots and goes round the finger."""
    r_in = radius + P.SADDLE_PAD
    r_out = r_in + P.CAP_WALL
    half = math.degrees(math.asin(radius / r_out))  # edges flush with the finger's sides
    far = 3 * r_out
    wedge = cq.Workplane("XY").polyline([(0, 0), (-far * math.tan(math.radians(half)), far), (far * math.tan(math.radians(half)), far)])
    ring = cyl_z(r_out, z0, z1).cut(cyl_z(r_in, z0 - 1, z1 + 1)).intersect(wedge.close().extrude(z1 - z0).translate((0, 0, z0)))
    for side in (1, -1):
        slot = box(-1.0, 1.0, r_in - 1, r_out + 1, z0 + 2, z1 - 2).rotate((0, 0, 0), (0, 0, 1), side * (half - 14.5))
        ring = ring.cut(slot)
    return ring


# --- Rack servo slots -------------------------------------------------------------------
def rack_bodies() -> dict[tuple[str, str], tuple[float, float, float]]:
    """(x0, x1, shaft z) of each rack servo body."""
    out = {}
    for f in P.FINGERS:
        for row in ("B", "C"):
            x_h, s = K.rack_slot(f, row)
            inner, outer = x_h - s * S.horn_t, x_h - s * (S.horn_t + S.d)
            out[f, row] = (min(inner, outer), max(inner, outer), P.ROW_Z[row])
    return out


def a_body(f: str) -> tuple[float, float, float, float]:
    """(x0, x1, z0, z1) of an abduction servo body."""
    x, z = P.LANE_X[f], P.LANE_Z[f]
    return x - S.w / 2, x + S.w / 2, z - (S.h - S.shaft_from_end), z + S.shaft_from_end


def t1_body() -> tuple[float, float, float, float, float, float]:
    hx, hy, hz = P.THUMB_HORN
    return (hx - S.horn_t - S.d, hx - S.horn_t, hy - S.w / 2, hy + S.w / 2, hz - (S.h - S.shaft_from_end),
            hz + S.shaft_from_end)  # fmt: skip


# --- Deck -------------------------------------------------------------------------------
def deck() -> cq.Workplane:
    y0, y1 = P.PLATE_Y, P.SERVO_Y
    plate = box(P.PLATE_X[0], P.PLATE_X[1], y0, y1, P.PLATE_Z[0], P.PLATE_Z[1]).edges("|Y").fillet(P.PLATE_CORNER_R)
    c, rim = P.SERVO_POCKET_CLEAR, P.RIM_T
    abd_pockets = [a_body(f) for f in P.FINGERS]
    rack_pockets = [(x0, x1, z - S.w / 2, z + S.w / 2) for x0, x1, z in rack_bodies().values()]
    ry = P.RACK_SERVO_Y
    rack_rim_top = max(y1, ry) + P.RIM_H
    cut_top = rack_rim_top + 1
    walls = None
    for x0, x1, z0, z1 in abd_pockets:
        w = box(x0 - c - rim, x1 + c + rim, y1, y1 + P.RIM_H, z0 - c - rim, z1 + c + rim)
        walls = w if walls is None else walls.union(w)
    for x0, x1, z0, z1 in rack_pockets:
        w = box(x0 - c - rim, x1 + c + rim, y1, rack_rim_top, z0 - c - rim, z1 + c + rim)
        walls = w if walls is None else walls.union(w)
    tx0, tx1, _, _, tz0, tz1 = t1_body()  # thumb swing servo lies on the plate between two rails, horn end open
    for z in (tz0 - c - rim, tz1 + c):
        walls = walls.union(box(tx0, tx1, y1, y1 + P.RIM_H, z, z + rim))
    walls = walls.union(box(tx0 - c - rim, tx0 - c, y1, y1 + P.RIM_H, tz0 - c - rim, tz1 + c + rim))
    out = plate.union(walls)
    for x0, x1, z0, z1 in abd_pockets:
        out = out.cut(box(x0 - c, x1 + c, y1, cut_top, z0 - c, z1 + c))
    for x0, x1, z0, z1 in rack_pockets:
        out = out.cut(box(x0 - c, x1 + c, ry, cut_top, z0 - c, z1 + c))
    out = out.cut(box(tx0 - c, tx1 + 5, y1, cut_top, tz0 - c, tz1 + c))
    lx, lz = P.STRAP_SLOT
    for x, z in (*P.WRIST_SLOTS, *P.PALM_SLOTS):
        out = out.cut(box(x - lz / 2, x + lz / 2, y0 - 1, y1 + P.RIM_H + 1, z - lx / 2, z + lx / 2))
    def _cbore_with_bridges(solid: cq.Workplane, cx: float, cz: float, d_clear: float, d_cbore: float) -> cq.Workplane:
        """Cut underside counterbore, 2-layer sequential FDM bridges (0.2 + 0.2 mm), and through-bore."""
        y_cb = y0 + P.DECK_CBORE_DEPTH
        lh = P.DECK_BRIDGE_LAYER
        solid = solid.cut(cyl_y(d_clear / 2, y0 - 1, y1 + 1, cx, cz))
        solid = solid.cut(cyl_y(d_cbore / 2, y0 - 1, y_cb, cx, cz))
        slot1 = box(cx - d_cbore / 2, cx + d_cbore / 2, y_cb, y_cb + lh, cz - d_clear / 2, cz + d_clear / 2).intersect(
            cyl_y(d_cbore / 2, y_cb - 0.1, y_cb + lh + 0.1, cx, cz)
        )
        slot2 = box(cx - d_clear / 2, cx + d_clear / 2, y_cb + lh, y_cb + 2 * lh, cz - d_clear / 2, cz + d_clear / 2)
        return solid.cut(slot1).cut(slot2)

    for x, z in P.COVER_POSTS:
        out = _cbore_with_bridges(out, x, z, P.M3_CLEAR, P.M3_CBORE_D)
    for side in (1, -1):
        cx, cz = side * sum(P.CLAMP_LEG_X) / 2, sum(P.CLAMP_Z) / 2
        out = _cbore_with_bridges(out, cx, cz, P.M2_CLEAR, P.M2_CBORE_D)
    return out


def a_clamp() -> cq.Workplane:
    """Bar across the tops of the three abduction servos, with a pad down onto the thumb swing servo."""
    top = P.SERVO_Y + S.d
    z0, z1 = P.CLAMP_Z
    xi, xo = P.CLAMP_LEG_X
    tx0, tx1, _, ty1, _, _ = t1_body()
    out = box(-xo, tx1 - 8, top + 0.3, top + 3.0, z0, z1)
    out = out.union(box(tx0 + 2, tx1 - 8, ty1 + 0.3, top + 0.3, z0, z1))
    for side in (1, -1):
        leg = box(xi, xo, P.SERVO_Y, top + 0.3, z0, z1) if side > 0 else box(-xo, -xi, P.SERVO_Y, top + 0.3, z0, z1)
        out = out.union(leg).cut(cyl_y(P.M2_INSERT_D / 2, P.SERVO_Y - 1, P.SERVO_Y + P.M2_INSERT_DEPTH + 1.0,
                                       side * (xi + xo) / 2, (z0 + z1) / 2))  # fmt: skip
    return out


def rack_cover() -> cq.Workplane:
    """Bridge over the rack: holds the six standing servos down, guards the cranks, carries tracker and camera."""
    y0, y1 = P.COVER_Y, P.COVER_Y + P.COVER_T
    z0, z1 = P.COVER_Z
    out = box(*P.COVER_X, y0, y1, z0, z1)
    half = P.COVER_POST / 2
    for x, z in P.COVER_POSTS:
        out = out.union(box(x - half, x + half, P.SERVO_Y, y0, z - half, z + half))
        out = out.cut(cyl_y(P.M3_INSERT_D / 2, P.SERVO_Y - 1, P.SERVO_Y + P.M3_INSERT_DEPTH, x, z))
    servo_top = P.RACK_SERVO_Y + S.h
    for (f, row), (x0, x1, z) in rack_bodies().items():
        px0, px1 = (x1 - 9, x1 - 2) if (f, row) == ("middle", "B") else (x0 + 5, x1 - 5)  # clear of the rod that flies over
        out = out.union(box(px0, px1, servo_top + 0.3, y0, z - 6, z + 6))
    cz = (z0 + z1) / 2
    boss_top = y1 + P.TRACKER_BOSS_H
    out = out.union(box(-10, 10, y1, boss_top, cz - P.TRACKER_PIN_OFFSET - 6, cz + 10))  # tracker boss
    out = out.union(cyl_y(P.TRACKER_PIN_D / 2, boss_top, boss_top + P.TRACKER_PIN_H, 0, cz - P.TRACKER_PIN_OFFSET))  # integral locating pin
    out = out.cut(cyl_y(P.TRACKER_SCREW_D / 2, y0 - 1, boss_top + 1, 0, cz))  # 1/4-20 x 3/8 in screw from below
    tab = box(-16, 16, y1, y1 + 16, z1 - 3, z1)  # camera tab on the front edge
    for side in (1, -1):
        tab = tab.cut(cyl_z(P.M3_CLEAR / 2, z1 - 4, z1 + 1, side * P.CAMERA_BOLT_SPACING / 2, y1 + 10))
    return out.union(tab)


# --- Finger arm ---------------------------------------------------------------------------
def carriage() -> cq.Workplane:
    """On the abduction horn: a plate, and a mast running forward to the shoulder pin. Frame: the yawed arm base.
    The flat open horn-screw plate (|x| in [1.25, 9.50]) sits at CARRIAGE_SCREW_SEAT_T (1.2 mm = MIN_WALL) with zero
    +Y outer rims so ISO 7092 Ø4.5 x 0.3 mm narrow washers keep 0.389 mm (>= 0.30 mm > SERVO_POCKET_CLEAR) radial
    clearance to the central rib and M2x4 pan-head self-tapping plastic screws engage 2.5 mm into the 3.0 mm horn
    with pan-head tops at y = 50.10 mm (<= 50.50 mm at conservative 2.0 mm envelope, >= CARRIAGE_SCREW_ROD_MIN_CLEARANCE_MM
    = 1.25 mm > ROD_CLEARANCE clear of rod_B at full fist on both M and L). Symmetric 43.8 deg (<45 deg) self-supporting
    -Y outer bed-contact rails (|x| in [CARRIAGE_BED_RAIL_X, CARRIAGE_HALF_W] = [8.30, 9.50], dropping
    CARRIAGE_BED_RAIL_DROP = 1.15 mm below HORN_TOP_Y outside the Ø16 mm horn by 0.30 mm and 1.85 mm above the servo
    case) give 32.43 mm^2 (>= 30 mm^2) flat side-bed adhesion at x = ±9.50 with 0.00 mm^2 trapped part-on-part
    horizontal overhangs so build-plate-only bed supports reach 100% of the mast and central rib (OPUS-R12-5,
    NEON-R13-1/2, CARBON-R13-1, OPUS-R13-1)."""
    y0, top = P.HORN_TOP_Y, P.SHOULDER_Y + P.MAST_TOP
    z0, z1 = P.CARRIAGE_PLATE_Z
    hw = P.CARRIAGE_HALF_W
    out = box(-hw, hw, y0, y0 + P.CARRIAGE_SCREW_SEAT_T, z0, z1)
    for side in (-1, 1):
        pts = [
            (side * P.CARRIAGE_BED_RAIL_X, y0),
            (side * hw, y0),
            (side * hw, y0 - P.CARRIAGE_BED_RAIL_DROP),
        ]
        if side < 0:
            pts.reverse()
        rail = cq.Workplane("XY").polyline(pts).close().extrude(z1 - z0).translate((0, 0, z0))
        out = out.union(rail)
    out = out.union(box(-T / 2, T / 2, y0, top, z0, P.SHOULDER_Z))  # rib over the servo
    # Local +0.5 mm rib crown over the center horn-screw relief keeps a 1.49 mm >= MIN_WALL bridge at z=0 (NEON-R6-5)
    out = out.union(box(-T / 2, T / 2, top, top + 0.5, z0, 3.5))
    out = out.union(box(-T / 2, T / 2, P.MAST_DEEP_Y, top, P.MAST_DEEP_Z, P.SHOULDER_Z))  # deep web ahead of it
    out = out.union(cyl_x(P.MAST_BOSS_R, -T / 2, T / 2, P.SHOULDER_Y, P.SHOULDER_Z))
    out = out.cut(cyl_x(P.PIN_PRESS / 2, -5, 5, P.SHOULDER_Y, P.SHOULDER_Z))
    out = out.cut(cyl_y(P.M2_CLEAR / 2 + 0.6, y0 - 1, y0 + P.CARRIAGE_T + 0.01))
    for k in range(4):
        z, x = polar(S.horn_pcd / 2, 45 + 90 * k)
        if abs(x) > T / 2 + 1.5:
            out = out.cut(cyl_y(P.M2_CLEAR / 2, y0 - 1, y0 + P.CARRIAGE_T + 0.01, x, z))
    return out


def link1() -> cq.Workplane:
    """Middle finger shoulder to elbow, with the drive arm for the MCP pushrod. Frame: shoulder pin, +Z to the elbow.
    The distal half (z >= LINK1_STEP_Z = 46 mm) steps ELBOW_X_STEP (-1.5 mm) inboard from x=[1.75, 4.25] to
    [0.25, 2.75] across a 5 mm overlap bridge, preserving full 2.5 mm plate thickness, shoulder boss, and z=36 mm
    mid-span cross-section (OPUS-R10-1; index and ring use outboard-stepped link1_index / link1_ring, CARBON-R11-1)."""
    x0 = P.LINK1_X - T / 2
    x0_d = x0 - P.ELBOW_X_STEP
    z_s = P.LINK1_STEP_Z
    out = bar((0, 0), (0, z_s), P.LINK_W, x0, r0=P.HUB_R, r1=P.LINK_W / 2)
    out = out.union(box(x0_d, x0 + T, -P.LINK_W / 2, P.LINK_W / 2, z_s - 2.0, z_s + 3.0))
    out = out.union(bar((0, z_s), (0, P.LINK1), P.LINK_W, x0_d, r0=P.LINK_W / 2, r1=P.HUB_R))
    tip = polar(P.ARM_B, P.ARM_PHASE_B_DEG)
    out = out.union(bar((0, 0), tip, P.LINK_W, x0, r0=P.HUB_R, r1=3.5))
    # +X stepped r=2.15 mm stud boss (>= MIN_WALL around M2_TAP, 5.0 mm tapped depth) keeps rod_B's Ø5.0 mm stem
    # barrel clear across full pushrod tilt without protruding into coupler (NEON-R4-2, DEEP-G1-C01)
    out = out.union(cyl_x(2.15, x0 + T, x0 + T + P.STUD_BOSS_T, *tip))
    out = pin(pin(out, 0, 0), 0, P.LINK1)
    return pin(out, *tip, d=P.M2_TAP)


def link1_index() -> cq.Workplane:
    """Index finger shoulder to elbow, stepped INDEX_ELBOW_X_STEP (+3.0 mm) outboard (+X, away from middle) at
    z >= LINK1_STEP_Z (46 mm) from x=[+1.75, +4.25] to [+4.75, +7.25] so index's elbow stack sits entirely outboard
    of coupler (x=[+1.75, +7.25]) and clears an adjacent extended middle finger across all abducted-flexed poses
    within HAND_RANGE by >= NEIGHBOR_LINK_MIN_CLEARANCE_MM (CARBON-R11-1). Preserves shoulder hub, z=36 mm section,
    drive arm, and +X stud boss identically to middle link1."""
    x0 = P.LINK1_X - T / 2
    x0_d = x0 + P.INDEX_ELBOW_X_STEP
    z_s = P.LINK1_STEP_Z
    out = box(x0, x0 + T, -P.LINK_W / 2, P.LINK_W / 2, 0.0, z_s).union(cyl_x(P.HUB_R, x0, x0 + T, 0.0, 0.0))
    out = out.union(box(x0, x0_d + T, -P.LINK_W / 2, P.LINK_W / 2, z_s - 2.0, z_s + 3.0))
    out = out.union(box(x0_d, x0_d + T, -P.LINK_W / 2, P.LINK_W / 2, z_s, P.LINK1)).union(
        cyl_x(P.HUB_R, x0_d, x0_d + T, 0.0, P.LINK1)
    )
    tip = polar(P.ARM_B, P.ARM_PHASE_B_DEG)
    out = out.union(bar((0, 0), tip, P.LINK_W, x0, r0=P.HUB_R, r1=3.5))
    out = out.union(cyl_x(2.15, x0 + T, x0 + T + P.STUD_BOSS_T, *tip))
    out = pin(pin(out, 0, 0), 0, P.LINK1)
    return pin(out, *tip, d=P.M2_TAP)


def link1_ring() -> cq.Workplane:
    """Ring finger shoulder to elbow, stepped RING_ELBOW_X_STEP (-4.5 mm) outboard (-X, away from middle) at
    z >= LINK1_STEP_Z (46 mm) from x=[+1.75, +4.25] to [-2.75, -0.25] so ring_link1 clears an adjacent extended
    middle finger across all abducted-flexed poses within HAND_RANGE by >= NEIGHBOR_LINK_MIN_CLEARANCE_MM
    (CARBON-R11-1). Preserves shoulder hub, z=36 mm section, drive arm, and +X stud boss identically to middle link1."""
    x0 = P.LINK1_X - T / 2
    x0_d = x0 + P.RING_ELBOW_X_STEP
    z_s = P.LINK1_STEP_Z
    out = box(x0, x0 + T, -P.LINK_W / 2, P.LINK_W / 2, 0.0, z_s).union(cyl_x(P.HUB_R, x0, x0 + T, 0.0, 0.0))
    out = out.union(box(x0_d, x0 + T, -P.LINK_W / 2, P.LINK_W / 2, z_s - 2.0, z_s + 3.0))
    out = out.union(box(x0_d, x0_d + T, -P.LINK_W / 2, P.LINK_W / 2, z_s, P.LINK1)).union(
        cyl_x(P.HUB_R, x0_d, x0_d + T, 0.0, P.LINK1)
    )
    tip = polar(P.ARM_B, P.ARM_PHASE_B_DEG)
    out = out.union(bar((0, 0), tip, P.LINK_W, x0, r0=P.HUB_R, r1=3.5))
    out = out.union(cyl_x(2.15, x0 + T, x0 + T + P.STUD_BOSS_T, *tip))
    out = pin(pin(out, 0, 0), 0, P.LINK1)
    return pin(out, *tip, d=P.M2_TAP)


def idler() -> cq.Workplane:
    """Free on the shoulder pin: the PIP pushrod turns it, the coupler carries that to link 2. +Z along link 2."""
    x0 = P.IDLER_X - T / 2
    tip, mid = polar(P.ARM_C, P.ARM_PHASE_C_DEG), polar(P.COUPLER_ARM, P.COUPLER_PHASE_DEG)
    out = bar((0, 0), tip, P.LINK_W, x0, r0=P.HUB_R, r1=3.5).union(bar((0, 0), mid, P.LINK_W, x0, r0=P.HUB_R, r1=3.5))
    # -X stepped r=2.15 mm stud boss (>= MIN_WALL around M2_TAP, 5.0 mm tapped depth) clears rod_C's Ø5.0 mm stem
    # barrel across full pushrod tilt while keeping the +X face flat on the print bed with zero overhangs (DEEP-G1-C01)
    out = out.union(cyl_x(2.15, x0 - P.STUD_BOSS_T, x0, *tip))
    return pin(pin(pin(out, 0, 0), *mid), *tip, d=P.M2_TAP)


def coupler() -> cq.Workplane:
    """Runs above link 1 from the idler arm to link 2's arm. Frame: its idler pin, +Z along link 1."""
    out = bar((0, 0), (0, P.LINK1), P.LINK_W - 2.5, P.COUPLER_X - T / 2, r0=3.5, r1=3.5)
    return pin(pin(out, 0, 0), 0, P.LINK1)


def link2() -> cq.Workplane:
    """Middle finger elbow to the saddle's ball link. Frame: elbow pin, +Z to the ball. Its coupler arm is in the
    idler's plane. The proximal elbow blade (z <= LINK2_STEP_Z = 34 mm) steps ELBOW_X_STEP (-1.5 mm) to
    x=[-2.75, -0.25] (0.50 mm running gap to stepped link1 at [+0.25, +2.75]; inside the shared X band
    [+0.25, +1.25], link1 stays within r <= 29.5 mm of the elbow pin while link2 stays beyond r >= 31.5 mm, a
    2.0 mm radial margin that keeps exact 0.50 mm separation at any fold angle; OPUS-R11-2) before stepping back
    to x=[-1.25, +1.25] centered on the saddle ball; its -X coupler arm uses LINK2_ARM_T (2.0 mm, x=[-3.75, -1.75],
    exact 5.00 mm flush stack with coupler) and r1 = LINK2_ARM_TIP_R (3.0 mm) so middle_link2 clears adducted
    neighboring fingers within HAND_RANGE by >= NEIGHBOR_LINK_MIN_CLEARANCE_MM (OPUS-R10-1, CARBON-R11-1). Tip
    terminates square at z = LINK2 - BALL_LINK_STEM_LEN (53.5 mm) so the single RC M2 ball-link SKU seats flush
    with 6.0 mm M2 thread engagement on both ends of its 12 mm stud (NEON-R5-2, CARBON-R5-2)."""
    x0 = P.LINK2_X - T / 2
    x0_p = x0 - P.ELBOW_X_STEP
    arm_x1 = P.IDLER_X + T / 2
    arm_x0 = arm_x1 - P.LINK2_ARM_T
    z_s = P.LINK2_STEP_Z
    z_tip = P.LINK2 - P.BALL_LINK_STEM_LEN
    out = box(x0_p, x0_p + T, -P.LINK_W / 2, P.LINK_W / 2, 0.0, z_s).union(cyl_x(P.HUB_R, x0_p, x0_p + T, 0.0, 0.0))
    out = out.union(box(x0_p, x0 + T, -P.LINK_W / 2, P.LINK_W / 2, z_s - 2.5, z_s + 2.5))
    out = out.union(box(x0, x0 + T, -P.LINK_W / 2, P.LINK_W / 2, z_s, z_tip))
    arm_tip = polar(P.COUPLER_ARM, P.COUPLER_PHASE_DEG)
    out = out.union(bar((0, 0), arm_tip, 2.0 * P.LINK2_ARM_TIP_R, arm_x0, t=P.LINK2_ARM_T, r0=P.HUB_R, r1=P.LINK2_ARM_TIP_R))
    out = out.union(cyl_x(P.HUB_R, arm_x0, x0_p + T))
    out = pin(pin(out, 0, 0), *arm_tip)
    return out.cut(cyl_z(P.M2_TAP / 2, z_tip - 8.0, z_tip + 1.0, P.LINK2_X, 0))  # the ball link's 12 mm M2 stud


def link2_index() -> cq.Workplane:
    """Index finger elbow to the saddle's ball link (CARBON-R11-1). Proximal elbow blade (z <= INDEX_LINK2_STEP_Z =
    18 mm) and full-thickness 2.5 mm coupler arm both sit outboard (+X, away from middle) of coupler at
    x=[+1.75, +4.25] (0.50 mm running gap to coupler [-1.25, +1.25] and 0.50 mm running gap to link1_index distal
    [+4.75, +7.25]; 5.50 mm flush elbow & coupler stacks for 5 mm dowels). Inside the shared X band [+1.75, +4.25],
    link2_index proximal + bridge stays within true 3D radius r <= 20.8 mm (corner hypot(3.5, 20.5) = 20.797 mm;
    coupler arm r <= 17.5 mm) of the elbow pin while link1_index proximal + bridge stays beyond r >= 23.0 mm
    (>= 2.2 mm true radial margin, 2.203 mm exact, 0.50 mm clearance across 0..360 deg fold; OPUS-R12-2, NEON-R12-3);
    distal blade (z >= 18 mm) sits at [-1.25, +1.25] (0.50 mm X-gap to all of link1_index).
    Prints flat on its +X face (x=+4.25) so neither running face touches bed supports."""
    x0 = P.LINK2_X - T / 2
    x0_p = P.LINK1_X - T / 2
    z_s = P.INDEX_LINK2_STEP_Z
    z_tip = P.LINK2 - P.BALL_LINK_STEM_LEN
    out = box(x0_p, x0_p + T, -P.LINK_W / 2, P.LINK_W / 2, 0.0, z_s).union(cyl_x(P.HUB_R, x0_p, x0_p + T, 0.0, 0.0))
    out = out.union(box(x0, x0_p + T, -P.LINK_W / 2, P.LINK_W / 2, z_s - 2.5, z_s + 2.5))
    out = out.union(box(x0, x0 + T, -P.LINK_W / 2, P.LINK_W / 2, z_s, z_tip))
    arm_tip = polar(P.COUPLER_ARM, P.COUPLER_PHASE_DEG)
    out = out.union(bar((0, 0), arm_tip, P.LINK_W, x0_p, t=T, r0=P.HUB_R, r1=3.5))
    out = pin(pin(out, 0, 0), *arm_tip)
    return out.cut(cyl_z(P.M2_TAP / 2, z_tip - 8.0, z_tip + 1.0, P.LINK2_X, 0))


def link2_ring() -> cq.Workplane:
    """Ring finger elbow to the saddle's ball link (CARBON-R11-1). Proximal elbow blade and full-thickness 2.5 mm
    coupler arm sit outboard (-X, away from middle) at x=[-5.75, -3.25] (0.50 mm running gap to link1_ring distal
    [-2.75, -0.25], exact 5.50 mm elbow stack for a 5 mm dowel), with an r=3.0 mm +X pin boss at the coupler-arm
    tip reaching x=-1.75 (0.50 mm running gap to coupler [-1.25, +1.25], exact 7.00 mm flush stack for a 7 mm
    dowel; overlaps link1_ring distal [-2.75, -0.25] in X by 1.00 mm, keeping >= 0.50 mm clearance across all of
    HAND_RANGE alpha-beta in [57.56, 161.02] deg / interior elbow angle [18.98, 122.44] deg and touching on the
    physical elbow=+1 branch only at unworn extension alpha-beta <= 42.16 deg / interior angle >= 137.84 deg,
    beyond stepped link1<->coupler contact at alpha-beta <= 44.50 deg; NEON-R12-1, CARBON-R12-1, OPUS-R12-1). At
    z_bend = 34.0 mm (well beyond link1_ring's bridge corner radius hypot(3.5, 28.0) = 28.218 <= 28.3 mm; OPUS-R12-2),
    the 2.5 mm blade bends smoothly at RING_LINK2_TIP_TILT_DEG (+8.0 deg) toward +X to a square tip perpendicular
    to the stem axis at exact distance BALL_LINK_STEM_LEN (12.5 mm) from the kinematic ball center (0, 0, LINK2):
    keeps ring_link2_barrel >= 2.85 mm (ES upper bound <= 2.92 mm) clear of middle_middle, improves own-saddle
    clearance to >= 0.93 mm (live 0.9393 mm), stays <= 11.9 deg (live 11.8051 deg) inside the 22 deg radial cone,
    keeps >= 2.25 mm X-gap to link1_ring proximal, and prints flat on -X (x=-5.75) with zero supports on either
    running face (NEON-R12-2, NEON-R12-3)."""
    x0_p = (P.LINK1_X - T / 2) + P.RING_ELBOW_X_STEP - 0.5 - T
    th = math.radians(P.RING_LINK2_TIP_TILT_DEG)
    s_tip = P.BALL_LINK_STEM_LEN
    nx, nz = math.cos(th), -math.sin(th)
    xt, zt = -s_tip * math.sin(th), P.LINK2 - s_tip * math.cos(th)
    p_tip_hi = (xt + (T / 2) * nx, zt + (T / 2) * nz)
    p_tip_lo = (xt - (T / 2) * nx, zt - (T / 2) * nz)
    u_lo = (p_tip_lo[0] - x0_p) / math.sin(th)
    z_lo = p_tip_lo[1] - u_lo * math.cos(th)
    u_hi = (p_tip_hi[0] - (x0_p + T)) / math.sin(th)
    z_hi = p_tip_hi[1] - u_hi * math.cos(th)
    blade = (
        cq.Workplane("ZX")
        .polyline([
            (0.0, x0_p), (z_lo, x0_p), (p_tip_lo[1], p_tip_lo[0]),
            (p_tip_hi[1], p_tip_hi[0]), (z_hi, x0_p + T), (0.0, x0_p + T),
        ])
        .close()
        .extrude(P.LINK_W)
        .translate((0.0, -P.LINK_W / 2, 0.0))
    )
    out = blade.union(cyl_x(P.HUB_R, x0_p, x0_p + T, 0.0, 0.0))
    arm_tip = polar(P.COUPLER_ARM, P.COUPLER_PHASE_DEG)
    out = out.union(bar((0, 0), arm_tip, P.LINK_W, x0_p, t=T, r0=P.HUB_R, r1=3.5))
    out = out.union(cyl_x(P.LINK2_ARM_TIP_R, x0_p + T, P.COUPLER_X - T / 2 - 0.5, *arm_tip))
    out = pin(pin(out, 0, 0), *arm_tip)
    bore = (
        cyl_z(P.M2_TAP / 2, -s_tip - 8.0, -s_tip + 1.0, 0.0, 0.0)
        .rotate((0, 0, 0), (0, 1, 0), P.RING_LINK2_TIP_TILT_DEG)
        .translate((0.0, 0.0, P.LINK2))
    )
    return out.cut(bore)


def crank(radius: float, tip_d: float = P.M2_TAP, horn_phase_deg: float = 45.0) -> cq.Workplane:
    """Rack crank on a horn. Frame: horn face centre, the plate grows along +X, the arm along +Z.
    Ball-stud rack cranks taper and step their arm web to 1.5 mm from the full 7.0 mm hub exit tangent onto an
    r=2.15 mm full-depth (3.0 mm) stud boss so the pushrod's Ø5.0 mm stem barrel clears the crank plate across
    full tilt with zero sharp tip ears while printing flat on -X (DEEP-G1-C01, NEON-R8-5)."""
    if tip_d == P.M2_TAP:
        r_boss = 2.15
        r_hub = S.horn_d / 2
        y_root = P.LINK_W / 2
        z_root = math.sqrt(r_hub * r_hub - y_root * y_root)
        dist = math.hypot(y_root, z_root - radius)
        ang_t = math.atan2(z_root - radius, y_root) + math.acos(r_boss / dist)
        yt, zt = r_boss * math.cos(ang_t), radius + r_boss * math.sin(ang_t)
        if yt < 0.0:
            ang_t = math.atan2(z_root - radius, y_root) - math.acos(r_boss / dist)
            yt, zt = r_boss * math.cos(ang_t), radius + r_boss * math.sin(ang_t)
        hub = cyl_x(r_hub, 0.0, P.CRANK_T, 0.0, 0.0)
        web = cq.Workplane("YZ").polyline([
            (-y_root, 0.0), (-y_root, z_root), (-yt, zt), (yt, zt), (y_root, z_root), (y_root, 0.0),
        ]).close().extrude(1.5)
        boss = cyl_x(r_boss, 0.0, P.CRANK_T, 0.0, radius)
        out = hub.union(web).union(boss)
    else:
        out = bar((0, 0), (0, radius), P.LINK_W, 0.0, t=P.CRANK_T, r0=S.horn_d / 2, r1=3.5)
    return pin(horn_holes_x(out, phase_deg=horn_phase_deg), 0, radius, d=tip_d)


def saddle(size: str) -> cq.Workplane:
    """Strapped to the middle phalanx; the fin carries link 2's ball. Frame: PIP, +Z along the phalanx, +Y dorsal."""
    r = P.HANDS[size].radii["index"][1]
    r_in = r + P.SADDLE_PAD
    r_out = r_in + P.CAP_WALL
    half = math.degrees(math.asin(r / r_out))
    slot_ang = math.radians(-(half - 14.5))
    z0, z1 = P.SADDLE_START, P.SADDLE_START + P.SADDLE_LEN
    out = cap(r, z0, z1)
    by, bz = polar(P.SADDLE_RHO, P.SADDLE_ETA_DEG)
    fx = P.BALL_STANDOFF  # inner stud-boss face sits BALL_STANDOFF from the ball centre (same stud SKU as cranks/arms)
    # Step the fin posts and truss +0.9 mm outboard (x=[3.9, 6.0], t=2.1 mm >= MIN_WALL, <= ring_r - 1.5) behind the
    # r=3.0 mm M2 ball-stud boss (x=[3.0, 6.0], 3.0 mm >= BALL_STUD_SHANK_MAX tapped depth) so finger link2's Ø5.0 mm
    # ball-link stem barrel clears its own saddle by >= 0.34 mm across all admissible M & L poses within HAND_RANGE (OPUS-R7-2, CARBON-R7-2, OPUS-R9-2).
    fx_truss, t_truss, r_boss = fx + 0.9, 2.1, 3.0
    fx_out = fx_truss + t_truss
    foot_y = math.sqrt(r_out**2 - fx_out**2) - 0.8
    # Anchor the fin on the cap's two solid 2 mm end rings (z=[z0,z0+2] and [z1-2,z1]) and bridge above the +X
    # strap slot + dorsal crown strap corridor so both 10 mm strap slots stay 100% open across all Z-slices.
    y_slot_clear = -1.0 * math.sin(slot_ang) + (r_out + 2.2) * math.cos(slot_ang)
    y_crown_clear = math.sqrt((r_out + 1.8) ** 2 - fx_truss**2)
    y_bridge = max(y_slot_clear, y_crown_clear) + 2.5
    front_post = box(fx_truss, fx_out, foot_y, y_bridge + 1.0, z0, z0 + 2.0)
    rear_post = box(fx_truss, fx_out, foot_y, y_bridge + 1.0, z1 - 2.0, z1)
    truss = bar((y_bridge, z0 + 1.5), (by, bz), 5.0, fx_truss, t=t_truss, r0=2.0, r1=r_boss).union(
        bar((y_bridge, z1 - 1.5), (by, bz), 5.0, fx_truss, t=t_truss, r0=2.0, r1=r_boss)
    ).intersect(box(fx_truss - 1, fx_out + 1, -50, 50, -50, z1))
    boss = cyl_x(r_boss, fx, fx_out, by, bz)
    out = out.union(front_post).union(rear_post).union(truss).union(boss)
    out = out.cut(cyl_z(r_in, -20.0, z1 + 5.0))
    for side in (1, -1):
        slot = box(-1.0, 1.0, r_in - 1.0, r_out + 2.2, z0 + 2.0, z1 - 2.0).rotate((0, 0, 0), (0, 0, 1), side * (half - 14.5))
        out = out.cut(slot)
    return out.cut(cyl_x(P.M2_TAP / 2, fx - 1, fx_out + 1, by, bz))


# --- Thumb arm ----------------------------------------------------------------------------
def thumb_carriage() -> cq.Workplane:
    """On the swing horn: a bed for the shoulder servo. Frame: the swung arm base (+Y out of the horn, +Z forward)."""
    sy, sz = P.THUMB_SHOULDER[1], P.THUMB_SHOULDER[0]
    x0, x1 = P.THUMB_T2_FACE_X + S.horn_t, P.THUMB_T2_FACE_X + S.horn_t + S.d  # shoulder servo body
    z0, z1 = sz - (S.h - S.shaft_from_end), sz + S.shaft_from_end
    t = P.THUMB_BED_T
    lip_t = 1.8  # >= 1.5 * MIN_WALL stop lips
    z_neg_lip, z_pos_lip = z0 - 0.3 - lip_t, z1 + 0.3 + lip_t
    out = box(-S.horn_d / 2 - 1, x1 + 2.5, 0, t, -S.horn_d / 2 - 1, z_pos_lip + 2.4 + 1.6)
    servo_y0 = sy - S.w / 2
    out = out.union(box(x0 - 0.3, x1 + 2.5, t, servo_y0 + 4.0, z1 + 0.3, z_pos_lip))  # +Z stop lip
    out = out.union(box(x0 - 0.3, x1 + 2.5, t, servo_y0 + 4.0, z_neg_lip, z0 - 0.3))  # -Z stop lip
    out = out.union(box(x1 + 0.3, x1 + 2.5, t, servo_y0 + 6.0, z_neg_lip, z_pos_lip))  # rear wall
    out = out.union(box(x0, x1, t, servo_y0, z0 + 4, z1 - 4))  # riser flush under the servo body
    # Longitudinal YZ-plane cable-tie slots strictly behind the shoulder horn (x >= 12 > 7.25) and clear of yaw horn (r=8)
    for xc in (14.5, 26.5):
        out = out.cut(box(xc - 2.5, xc + 2.5, -1, t + 1, z_neg_lip - 2.4, z_neg_lip))
        out = out.cut(box(xc - 2.5, xc + 2.5, -1, t + 1, z_pos_lip, z_pos_lip + 2.4))
    out = out.cut(cyl_y(P.M2_CLEAR / 2 + 0.6, -1, t + 1))
    for k in range(4):
        z, x = polar(S.horn_pcd / 2, 45 + 90 * k)
        out = out.cut(cyl_y(P.M2_CLEAR / 2, -1, t + 1, x, z))
    return out


def thumb_link1() -> cq.Workplane:
    """Shoulder horn to the elbow servo, which rides in the frame at the far end. Frame: shoulder, +Z to the elbow."""
    x0 = P.THUMB_LINK1_X - T / 2
    a = P.THUMB_LINK1
    z0, z1 = a - (S.h - S.shaft_from_end), a + S.shaft_from_end
    bx0 = P.THUMB_T3_FACE_X + S.horn_t  # elbow servo body starts here
    y_outer = S.w / 2 + 4.3  # 14.3 mm: leaves 1.5 mm >= MIN_WALL outer rails past the +-Y through-X tie slots
    y_slot_in, y_slot_out = S.w / 2 + 0.3, S.w / 2 + 2.8
    slot_z_half = 1.8  # 3.6 mm Z-width for 2.5 mm cable ties (3.6 mm horizontal bridge on -X print bed, zero supports)
    out = bar((0, 0), (0, z0), 9.0, x0, r0=S.horn_d / 2 + 1, r1=4.5)
    out = out.union(box(x0, x0 + T, -y_outer, y_outer, z0 - 2.5, z1 + 2.5))
    # Frame walls share the exact YZ footprint of the -X base plate (zero unsupported overhangs when printed flat on -X).
    wall = box(x0 + T, bx0 + 7.5, -y_outer, y_outer, z0 - 2.5, z1 + 2.5)
    wall = wall.cut(box(x0, bx0 + 8.5, -S.w / 2 - 0.3, S.w / 2 + 0.3, z0 - 0.3, z1 + 0.3))
    out = out.union(wall)
    # Two planar XY cable-tie paths strictly inside servo_thumb_elbow Z=[z0, z1] (nominal [41.5, 75.5]) and clear of the elbow horn cutout:
    # 1.3 mm deep recessed -X channels (leaving 1.2 mm = MIN_WALL ceiling and >= 0.5 mm axial clearance to thumb_link2)
    # feeding full-height through-X slots inside the 1.5 mm +-Y outer retaining rails (0 deg off-end slip angle).
    for zc in P.THUMB_ELBOW_TIE_Z:
        out = out.cut(box(x0 - 0.1, x0 + 1.3, -y_slot_out, y_slot_out, zc - slot_z_half, zc + slot_z_half))
        for sy in (1, -1):
            ya, yb = sorted((sy * y_slot_in, sy * y_slot_out))
            out = out.cut(box(x0 - 0.1, bx0 + 8.5, ya, yb, zc - slot_z_half, zc + slot_z_half))
    out = out.cut(cyl_x(S.horn_d / 2 + 0.7, -5, 10, 0, a))  # the elbow horn passes through the plate
    return horn_holes_x(out)


def thumb_link2() -> cq.Workplane:
    """Elbow horn to the thumb swivel's ball link, with a free-spinning axial M9 bearing-sleeve swivel collar at its tip
    (NEON-R4-1, NEON-R5-1/R5-2, CARBON-R5-1/R5-2/R5-5, OPUS-R5-3: Axis 3 along +Z_l2, paired with thumb_swivel on +Z_prox
    so the radial ball link stays within its ±22 deg swivel cone across the full M and L thumb workspace). A 16.6 mm open
    window lets the rigid 14.0 mm M2x12 SHCS + 0.3 mm DIN 125 washer drop straight in sideways with 0 deg tilt and slide
    coaxially through a 5.7 mm Ø3.0xØ2.2 mm stainless bearing sleeve inside the 5.5 mm PIN_BORE (3.15 mm) collar, locking
    0.20 mm axial play with zero thread-in-PETG contact. Frame: elbow, +Z to ball."""
    z_col1 = P.THUMB_LINK2 - P.BALL_LINK_STEM_LEN - 0.4  # 51.1: 0.1 mm play + 0.3 mm front washer -> stem base at 51.5, ball at 64.0
    z_col0 = z_col1 - P.THUMB_COLLAR_LEN  # 45.6: exact 5.5 mm axial thrust collar
    z_win0 = z_col0 - 16.6  # 29.0: 16.6 mm open window >> 14.3 mm rigid M2x12 + rear washer
    hub = cyl_x(S.horn_d / 2 + 1.0, -T / 2, T / 2, 0.0, 0.0)
    neck = bar((0, 0), (0, 12.0), 8.0, -T / 2, r0=S.horn_d / 2 + 1.0, r1=4.0)
    # Thickened 4.25 mm beam (x=[-3.0, +1.25]) seats flat on -X print bed with bed supports only under 1.75 mm horn hub
    beam = box(-3.0, T / 2, -4.0, 4.0, 10.5, z_win0 + 0.5)
    out = hub.union(neck).union(beam)
    for sy in (-1, 1):
        ya, yb = sorted((sy * 3.0, sy * 5.0))
        out = out.union(box(-3.0, T / 2, ya, yb, z_win0 - 1.5, z_col0 + 1.5))
    # Solid 5.5 mm axial thrust collar (6.0 x 7.2 mm, >= 1.425 mm > MIN_WALL around PIN_BORE=3.15 mm, vertical +X walls: zero overhangs)
    collar = box(-3.0, 3.0, -3.6, 3.6, z_col0, z_col1)
    bridge = box(-3.0, T / 2, -5.0, 5.0, z_col0, z_col0 + 2.5)
    out = out.union(bridge).union(collar)
    out = horn_holes_x(out)
    out = out.cut(cyl_z(P.PIN_BORE / 2, z_col0 - 1.0, z_col1 + 1.0, 0.0, 0.0))
    return out.cut(box(-5.0, 5.0, -2.95, 2.95, z_win0, z_col0))


def thumb_swivel() -> cq.Workplane:
    """Spherical-joint swivel block on thumb_saddle (NEON-R4-1, NEON-R5-4, CARBON-R5-3/R5-5, OPUS-R5-3): pivots on a
    smooth Ø3.0xØ2.2x8.7 mm stainless bearing sleeve pressed into thumb_saddle (Axis 1, PIN_BORE=3.15 mm in 4.5 mm hub)
    and carries the standard M2 ball stud along +X (Axis 2, mounting face at x=-BALL_STANDOFF, 5.0 mm tapped boss) so
    thumb_link2's radial ball link stays within its ±22 deg radial swivel cone across the full M and L thumb workspace.
    Because the Axis-1 swivel angle φ is an uncentred free DoF bounded by the ±22 deg ball-link cone (|φ| <= φ_max(a)),
    the connecting web sits on the -Y half (Y=[-3.8, -0.5], 3.3 mm thick) behind an arched r=2.15 mm stud boss and
    compact x=[-3.4, +3.4] Axis-1 hub (flat washer seats x=[-3.0, +3.0], 0.000 mm^3 washer overlap, >= MIN_WALL around
    both PIN_BORE and M2_TAP), clearing thumb_link2, a nominal Ø5.0 mm ball-link stem barrel, thumb_saddle, and all hand
    capsules across the entire [-φ_max(a), +φ_max(a)] band. Prints flat on -Y (Y=-3.8) with zero supports and 0.00 mm^2
    unbridged overhang. Frame: origin at ball centre."""
    hub_x, boss_r, web_ymax = 3.4, 2.15, -0.5
    x_face = -P.BALL_STANDOFF
    x_back = -(P.BALL_STANDOFF + 5.0)
    x_neck = min(x_face - 1.0, -4.0)
    base_pts = [
        (x_back, -boss_r), (x_face, -boss_r), (x_face, boss_r), (x_neck, boss_r + 1.0),
        (x_neck, 10.5), (hub_x, 10.5), (hub_x, 15.0), (-hub_x, 15.0), (x_back, 10.5),
    ]
    base = (
        cq.Workplane("ZX")
        .polyline([(z, x) for x, z in base_pts])
        .close()
        .extrude(web_ymax + 3.8)
        .translate((0.0, -3.8, 0.0))
        .edges("|Y")
        .fillet(0.5)
    )
    hub = (
        cq.Workplane("ZX")
        .polyline([(10.5, -hub_x), (10.5, hub_x), (15.0, hub_x), (15.0, -hub_x)])
        .close()
        .extrude(7.6)
        .translate((0.0, -3.8, 0.0))
        .edges("|Y")
        .fillet(0.4)
    )
    boss = box(x_back, x_face, -3.8, 0.0, -boss_r, boss_r).union(cyl_x(boss_r, x_back, x_face, 0.0, 0.0))
    out = base.union(hub).union(boss)
    out = out.cut(cyl_x(P.M2_TAP / 2, x_back - 1.0, x_face + 1.0, 0.0, 0.0))
    return out.cut(cyl_z(P.PIN_BORE / 2, 9.5, 16.0, 0.0, 0.0))


def thumb_ip(size: str) -> dict[str, float]:
    """The IP parallelogram in the thumb's proximal frame: servo axis (y, z), horn face x, plate planes,
    the crank angle at ip = 0 and the coupler's length and heading. The servo body is recessed -X by
    THUMB_IP_SERVO_X_SHIFT off the finger-facing +X side with its short end distal (+Z) so the long end runs
    proximally over the thumb metacarpal and clears opposing fingertips in all admissible pinch poses within
    HAND_RANGE (and uncoupled G13 thumb_ip firmware limits [-3, +83] deg; NEON-R7-1, NEON-R9-1, OPUS-R9-2)."""
    hand = P.HANDS[size]
    r, lp = hand.radii["thumb"][1], hand.lengths["thumb"][1]
    y = r + P.SADDLE_PAD + P.CAP_WALL + P.THUMB_CROWN_GAP + P.THUMB_BED_GAP + S.w / 2
    z = P.THUMB_IP_SERVO_Z
    line = math.degrees(math.atan2(0.0 - y, lp - z))  # heading of servo axis -> IP axis
    face = r + P.THUMB_IP_SERVO_X_SHIFT - S.d - S.horn_t
    return {"y": y, "z": z, "face": face, "crank_x": face - P.CRANK_T,
            "coupler_x": face - P.CRANK_T - T - (0.5 + P.THUMB_IP_COUPLER_BOSS_H),
            "crank0": line + P.THUMB_IP_LEAD_DEG, "line": line, "length": math.hypot(y, lp - z)}  # fmt: skip


def thumb_saddle(size: str) -> cq.Workplane:
    """Strapped to the thumb's proximal phalanx: ball fin, and a bed for the IP servo on the outer side."""
    r = P.HANDS[size].radii["thumb"][1]
    g = thumb_ip(size)
    z0, z1 = P.THUMB_SADDLE_START, P.THUMB_SADDLE_START + P.THUMB_SADDLE_LEN
    out = cap(r, z0, z1)
    by, bz = polar(P.THUMB_RHO, P.THUMB_ETA_DEG)
    top = r + P.SADDLE_PAD + P.CAP_WALL
    ball_x = K.thumb_ball_x(P.HANDS[size])  # the ball link stands off the back of the thumb; the fin is beside it
    fin_x = ball_x + P.BALL_STANDOFF_NOMINAL  # inner fin face offset +3.0 mm inboard of Axis-1 pivot centre ball_x (ball stud sits on thumb_swivel)
    edge = top * math.cos(math.asin(r / top))  # y of the cap's side edges
    body = (g["z"] - (S.h - S.shaft_from_end), g["z"] + S.shaft_from_end)  # short end distal (+Z), long end proximal (-Z; NEON-R7-1)
    bed_y = g["y"] - S.w / 2
    bed_bot = bed_y - P.THUMB_BED_GAP  # top + THUMB_CROWN_GAP: 4.0 mm dorsal crown tunnel; clears tip link & 3.0 mm tip-strap overlap to ip=-3 deg
    bx0, bx1 = r + P.THUMB_IP_SERVO_X_SHIFT - S.d, r + P.THUMB_IP_SERVO_X_SHIFT
    # Anchor both the ball-fin web/posts and the IP-bed bridge posts strictly on the cap's solid 2 mm end rings
    # (z=[z0, z0+2] and [z1-2, z1]), keeping the full 10 mm dorsal crown strap corridor [z0+2, z1-2] 100% open and
    # keeping >= MIN_WALL horizontal steps to both underside tie channels (X=[-5.0, -1.0] central posts).
    for za, zb in ((z0, z0 + 2.0), (z1 - 2.0, z1)):
        out = out.union(box(fin_x, -r + 1.0, edge - 3.0, edge, za, zb))
        out = out.union(box(fin_x, fin_x + T, edge - 3.0, bed_bot + 0.1, za, zb))
        out = out.union(box(-5.0, -1.0, top - 2.0, bed_bot + 0.1, za, zb))
    # Z-axis swivel pivot boss centred on (ball_x, by) (Axis 1 of NEON-R4-1 spherical joint, z=[bz+15.2, bz+19.2]):
    # press-fits (PIN_PRESS=2.95 mm) the smooth Ø3.0xØ2.2x8.7 mm stainless bearing sleeve, leaving 0.20 mm axial
    # running clearance to thumb_swivel's 4.5 mm hub (z=bz+15.0) across all 360 deg (CARBON-R5-5).
    zb0, zb1 = bz + 15.2, bz + 19.2
    zb_mid = (zb0 + zb1) / 2
    struts = bar((edge + 2.5, z0 + 1.0), (by, zb_mid), 5.0, fin_x, r0=2.0, r1=3.0).union(
        bar((edge + 2.5, z1 - 1.0), (by, zb_mid), 5.0, fin_x, r0=2.0, r1=3.0)
    ).intersect(box(-50.0, 50.0, -50.0, 50.0, zb0, 100.0))
    boss = box(ball_x, fin_x + T, by - 3.8, by + 3.8, zb0, zb1).union(cyl_z(3.8, zb0, zb1, ball_x, by))
    out = out.union(struts).union(boss)
    out = out.cut(cyl_z(P.PIN_PRESS / 2, zb0 - 1.0, zb1 + 1.0, ball_x, by))
    out = out.cut(cyl_z(2.7, zb1 + 0.01, zb1 + 7.5, ball_x, by))  # room above boss for Ø5 mm Washer 2, 2 jammed M2 nuts & M2x16 tip (zero strut notch)
    # Bed extends +THUMB_IP_BED_GUARD_X (+2.0 mm) flush past servo_thumb_ip's +X face (holding bed +X at r - 2.5 mm)
    # and +THUMB_IP_BED_GUARD_Z (+10.0 mm) past its +Z face (zero overhangs when printed +Y down) so opposing
    # fingertips stay > PINCH_CLEARANCE across all admissible poses within HAND_RANGE and thumb_ip in [-3, +83] deg.
    bed = box(min(bx0 - 1.0, fin_x), bx1 + P.THUMB_IP_BED_GUARD_X, bed_bot, bed_y, body[0] - 4.5, body[1] + P.THUMB_IP_BED_GUARD_Z)
    # Full-height XZ relief notch on the unused rear-outer (-X, -Z) bed corner up to body[0], plus a 0.5 mm underside
    # step along bed_bot derived from thumb_swivel's 360-deg sweep envelope (sw_x_back = BALL_STANDOFF + 5.0, hub_x = 3.4,
    # y_max = 3.8, diagonal rear edge z in [10.5, 15.0]): keeps the exact nominal (-4.25 mm, ball_x + 6.1 mm) relief at
    # nominal (shaft_from_end = 9.5 mm, BALL_STANDOFF = 3.0 mm) with 0 STL drift while tracking Step-0 shaft_from_end
    # and BALL_STANDOFF edits at the full 0.20 mm axial boss floor, 100% flat +Y servo seat, 2.0 mm >= MIN_WALL bed
    # thickness, zero overhang when printed +Y down, and >= MIN_WALL to the -X tie slot (NEON-R8-1, CARBON-R8-1,
    # CARBON-R17-1, NEON-R18-1, CARBON-R18-1, OPUS-R18-2).
    sw_x_back = P.BALL_STANDOFF + 5.0
    sw_r_xy = math.hypot(sw_x_back, 3.8)
    dy_bed = bed_bot - by
    sw_x_clear = math.sqrt(max(0.0, (dy_bed - 0.35) ** 2 - 3.8**2))
    sw_z_clear = 10.5 + (15.0 - 10.5) * max(0.0, sw_x_back - sw_x_clear) / max(1e-6, sw_x_back - 3.4)
    z_step = max(body[0] + 0.25, bz + sw_z_clear)
    sw_dx_req = math.sqrt(max(0.0, (sw_r_xy + 0.25) ** 2 - dy_bed**2))
    notch_x = ball_x + max(6.1, sw_dx_req)
    bed = bed.cut(box(min(bx0 - 1.0, fin_x) - 1.0, notch_x, bed_bot - 1.0, bed_y + 1.0, body[0] - 5.0, body[0]))
    bed = bed.cut(box(min(bx0 - 1.0, fin_x) - 1.0, notch_x, bed_bot - 1.0, bed_bot + 0.5, body[0] - 0.1, z_step))
    out = out.union(bed)
    # Longitudinal YZ-plane cable-tie slots strictly outside servo_thumb_ip's body span [body[0], body[1]], inboard of the
    # -X horn and recessed inside +X=r+THUMB_IP_SERVO_X_SHIFT, with 1.3 mm underside channels (>= MIN_WALL to posts, notch, and roof).
    for x_lo, x_hi in ((bx0 + P.THUMB_IP_TIE_NEG_OFFSET, bx0 + P.THUMB_IP_TIE_NEG_OFFSET + 4.0), (bx1 - 5.2, bx1 - 1.2)):
        out = out.cut(box(x_lo, x_hi, bed_bot - 1, bed_y + 1, body[0] - 2.9, body[0] - 0.3))
        out = out.cut(box(x_lo, x_hi, bed_bot - 1, bed_y + 1, body[1] + 0.3, body[1] + 2.9))
        out = out.cut(box(x_lo, x_hi, bed_bot - 0.1, bed_bot + 1.3, body[0] - 0.4, body[1] + 0.4))
    return out.cut(cyl_z(r + P.SADDLE_PAD, -20.0, body[1] + 10.0))


def thumb_ip_coupler(size: str) -> cq.Workplane:
    """From the IP crank to the tip link. Frame: its crank pin, +Z towards the IP joint.
    The main bar stands 2.50 mm outboard of crank_ip (clearing M2x6 horn screw heads + DIN 125 washers by >= 0.60 mm
    across thumb_ip in [-3, +83] deg, NEON-R6-1), while two 2.0 mm +X dowel bosses keep a 0.50 mm running gap to both
    crank_ip and thumb_ip_link and grow upward from the flat -X print bed with zero overhangs."""
    g = thumb_ip(size)
    cx = g["coupler_x"]
    out = bar((0, 0), (0, g["length"]), 6.0, cx, r0=3.5, r1=3.5)
    for z_pin in (0.0, g["length"]):
        out = out.union(cyl_x(3.5, cx + T, cx + T + P.THUMB_IP_COUPLER_BOSS_H, 0.0, z_pin))
    return pin(pin(out, 0, 0), 0, g["length"])


def thumb_ip_link(size: str) -> cq.Workplane:
    """Strapped over the thumb tip; the coupler turns it about the IP joint. Frame: thumb IP, +Z along the tip."""
    rd = P.HANDS[size].radii["thumb"][2]
    g = thumb_ip(size)
    x0 = g["crank_x"]
    tz0, tz1 = P.THUMB_TIP_TAB_Z
    top = rd + P.SADDLE_PAD
    k = polar(P.THUMB_IP_CRANK, g["crank0"])
    out = pin(bar(k, (top + 1.25, (tz0 + tz1) / 2), 7.0, x0, r0=3.5, r1=3.5), *k)
    tab = box(x0, rd, top, top + 2.5, tz0 - 0.5, tz1 + 0.5).cut(
        box(rd - 3.8, rd - 1.3, top - 1, top + 4, tz0 + 1, tz1 - 1)
    )
    return out.union(tab)


# --- Accessories -----------------------------------------------------------------------------
def cuff() -> cq.Workplane:
    """Forearm tray for the controller (M2 bosses) and the power hub (M3 insert bosses). Frame: its own; +Y up."""
    lx, lz, t = P.CUFF_SIZE
    out = box(-lx / 2, lx / 2, 0, t, -lz / 2, lz / 2).edges("|Y").fillet(4.0)
    for sx in (1, -1):
        for sz in (1, -1):
            x, z = sx * P.OPENRB_HOLES[0] / 2, P.CUFF_OPENRB_Z + sz * P.OPENRB_HOLES[1] / 2
            out = out.union(cyl_y(3.0, t, t + 4.0, x, z)).cut(cyl_y(P.M2_TAP / 2, 1.5, t + 5.0, x, z))
            x, z = sx * P.PHB_HOLES[0] / 2, P.CUFF_PHB_Z + sz * P.PHB_HOLES[1] / 2
            out = out.union(cyl_y(3.8, t, t + 4.0, x, z)).cut(
                cyl_y(P.M3_INSERT_D / 2, t + 4.0 - P.M3_INSERT_DEPTH, t + 5.0, x, z)
            )
    slot_l, slot_w = P.STRAP_SLOT
    for sx in (1, -1):
        for z in P.CUFF_STRAP_Z:
            out = out.cut(box(sx * (lx / 2 - 5) - slot_w / 2, sx * (lx / 2 - 5) + slot_w / 2, -1, t + 1, z - slot_l / 2, z + slot_l / 2))
    return out


def arm_adapter() -> cq.Workplane:
    """Execution mode: bolts under the deck with the cover-post screws, carries an ISO 9409-1-50-4-M6 flange."""
    y0, y1 = P.PLATE_Y - 3.5, P.PLATE_Y
    zf = P.PLATE_Z[0] - 25.0  # flange face, behind everything
    out = box(*P.ADAPTER_X, y0, y1, zf - 6, P.COVER_POSTS[2][1] + 6)
    for x, z in P.COVER_POSTS:
        out = out.cut(cyl_y(P.M3_CLEAR / 2, y0 - 1, y1 + 1, x, z))
    cy = y1 + 2.0
    flange = cyl_z(P.ARM_FLANGE_D / 2, zf - 6, zf, 0, cy)
    out = out.union(flange)
    # Gussets sit inboard of the four ISO 9409-1-50-4-M6 bolts (x = +-17.68 mm) so every bore and M6 socket head clears.
    for x in (-9, 9):
        g = cq.Workplane("YZ").polyline([(y1 - 1, zf - 1), (y1 + 20, zf - 1), (y1 - 1, zf + 21)]).close().extrude(4).translate((x - 2, 0, 0))
        out = out.union(g)
    for k in range(4):
        fy, fx = polar(P.ARM_FLANGE_PCD / 2, 45 + 90 * k)
        out = out.cut(cyl_z(P.ARM_FLANGE_BOLT_D / 2, zf - 7, zf + 1, fx, cy + fy))
    return out


def standin_hand(size: str = "M") -> cq.Workplane:
    """Execution mode: a TPU hand the glove wears in place of the operator's. Flexure webs are its joints.

    Frame: the deck frame, fingers straight. Flat on the dorsal side so it prints without support.
    """
    hand = P.HANDS[size]
    top = P.PLATE_Y - 4.0  # under the arm adapter
    web = 1.2
    out = box(-33.0, 33.0, top - 22, top, hand.wrist_z + 6, -10.0).edges("|Y").fillet(4.0)

    def segment(x: float, r: float, z0: float, z1: float) -> cq.Workplane:
        return box(x - r, x + r, top - 2 * r, top, z0, z1)

    for f in P.FINGERS:
        x, _, z = hand.mcp[f]
        lp, lm, ld = hand.lengths[f]
        rp, rm, _ = hand.radii[f]
        gap = 7.0
        out = out.union(segment(x, rp, z + gap, z + lp - gap)).union(segment(x, rm, z + lp + gap, z + lp + lm + ld))
        out = out.union(box(x - rm, x + rm, top - web, top, -10.5, z + lp + gap + 0.5))  # dorsal strip: MCP and PIP flexures
    cx, _, cz = hand.cmc
    lm, lp, ld = hand.lengths["thumb"]
    r = hand.radii["thumb"][0]
    s = math.radians(P.THUMB_SPLAY0 + K.HAND_HOME["thumb_abd"])
    thumb = box(-r, r, top - 2 * r, top, 8.0, lm - 7.0).union(box(-r, r, top - 2 * r, top, lm + 7.0, lm + lp - 7.0))
    thumb = thumb.union(box(-r, r, top - 2 * r, top, lm + lp + 7.0, lm + lp + ld)).union(box(-r, r, top - web, top, -4.0, lm + lp + 8.0))
    thumb = thumb.rotate((0, 0, 0), (0, 1, 0), math.degrees(s)).translate((cx - 6.0, 0, cz + 4.0))
    return out.union(thumb)


def all_parts() -> dict[str, tuple[cq.Workplane, int, str, str]]:
    """name -> (solid, print quantity, material, use: worn / execution / both)."""
    n = len(P.FINGERS)
    out = {
        "deck": (deck(), 1, "PETG", "both"), "a_clamp": (a_clamp(), 1, "PETG", "both"),
        "rack_cover": (rack_cover(), 1, "PETG", "both"), "carriage": (carriage(), n, "PETG", "both"),
        "link1": (link1(), 1, "PETG", "both"), "link1_index": (link1_index(), 1, "PETG", "both"),
        "link1_ring": (link1_ring(), 1, "PETG", "both"), "idler": (idler(), n, "PETG", "both"),
        "coupler": (coupler(), n, "PETG", "both"), "link2": (link2(), 1, "PETG", "both"),
        "link2_index": (link2_index(), 1, "PETG", "both"), "link2_ring": (link2_ring(), 1, "PETG", "both"),
        "crank_b": (crank(P.CRANK_B, horn_phase_deg=P.CRANK_B_HORN_PHASE_DEG), n, "PETG", "both"),
        "crank_c": (crank(P.CRANK_C), n, "PETG", "both"),
        "crank_ip": (crank(P.THUMB_IP_CRANK, tip_d=P.PIN_BORE), 1, "PETG", "both"),
        "thumb_carriage": (thumb_carriage(), 1, "PETG", "both"), "thumb_link1": (thumb_link1(), 1, "PETG", "both"),
        "thumb_link2": (thumb_link2(), 1, "PETG", "both"), "thumb_swivel": (thumb_swivel(), 1, "PETG", "both"),
        "cuff": (cuff(), 1, "PETG", "worn"),
        "arm_adapter": (arm_adapter(), 1, "PETG", "execution"), "standin_hand_M": (standin_hand("M"), 1, "TPU", "execution"),
    }  # fmt: skip
    for size in P.SIZES:
        out[f"saddle_{size}"] = (saddle(size), n, "PETG", "both")
        out[f"thumb_saddle_{size}"] = (thumb_saddle(size), 1, "PETG", "both")
        out[f"thumb_ip_link_{size}"] = (thumb_ip_link(size), 1, "PETG", "both")
        out[f"thumb_ip_coupler_{size}"] = (thumb_ip_coupler(size), 1, "PETG", "both")
    return out
