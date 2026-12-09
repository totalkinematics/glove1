"""Every glove1 dimension, joint limit and safety number, in one place.

Units: millimetres, degrees, newton metres, milliamperes, milliseconds.

Frame (docs/decisions.md M1): right hand, the deck frame. Origin on the flexion axis of the
medium hand's middle-finger knuckle (MCP), +Z distal (towards the fingertips), +X radial
(towards the thumb), +Y dorsal (out of the back of the hand). Fingers flex towards -Y.
A left glove is the mirror image in X of every part.

Values marked "nominal" come from a datasheet or from memory of one and must be measured on
the bought part before printing (docs/assembly.md step 0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# --- Printer and fits (decisions M9) -------------------------------------------------
PRINT_BED = (220.0, 220.0, 250.0)
PIN_D = 3.0  # every pivot is a 3 mm stainless dowel
PIN_BORE = PIN_D + 0.15  # running fit
PIN_PRESS = PIN_D - 0.05  # press fit
M2_CLEAR, M2_TAP, M2_INSERT_D, M2_INSERT_DEPTH = 2.4, 1.7, 3.2, 4.0
M3_CLEAR, M3_INSERT_D, M3_INSERT_DEPTH = 3.4, 4.2, 5.0
M2_INSERT_OD, M3_INSERT_OD = 3.6, 4.6  # the bought heat-set inserts' outside diameter (bom/bom.csv)
MIN_WALL = 1.2  # three 0.4 mm perimeters: the least print around an insert or a tapped hole (Neon review 2026-12-02)
STRAP_BAR = 3.0  # the least plate between a strap slot and the deck's edge, which takes the strap's pull
STL_TOLERANCE, STL_ANGULAR_TOLERANCE = 0.02, 0.1
PETG_DENSITY, TPU_DENSITY = 1.27e-3, 1.21e-3  # g/mm^3


# --- Servo: DYNAMIXEL XL330-M077-T (decisions O1) -------------------------------------
@dataclass(frozen=True)
class Servo:
    w: float  # body, across the output axis (short side of the horn face)
    h: float  # body, long side of the horn face
    d: float  # body, along the output axis
    shaft_from_end: float  # output axis from the near end of the long side (nominal)
    horn_d: float  # horn outer diameter (nominal)
    horn_t: float  # horn height above the case (nominal)
    horn_pcd: float  # 4 x M2 self-tapping holes on this pitch circle (nominal)
    mass_g: float


XL330 = Servo(w=20.0, h=34.0, d=26.0, shaft_from_end=9.5, horn_d=16.0, horn_t=3.0, horn_pcd=11.0, mass_g=18.0)
SFE_NOMINAL = 9.5  # nominal XL330.shaft_from_end baseline (docs/assembly.md step 0)
SFE_VERIFIED_WINDOW = (9.2, 9.5)  # verified Step-0 XL330.shaft_from_end window (mm): every clearance & wall floor holds (deck index_B<->thumb_yaw wall >= MIN_WALL = 1.2 mm from 9.2 mm; ring_rod_B barrel >= 1.01 mm & crank ball >= 1.00 mm >= ROD_CLEARANCE, and servo_thumb_ip pinch >= 2.40 mm M / >= 2.60 mm L with > 2.0 mm raw-lip clearance through 9.5 mm; docs/assembly.md step 0)
SERVO_MODEL = "XL330-M077-T"
SERVO_STALL_TORQUE_NM, SERVO_STALL_CURRENT_A = 0.215, 1.47  # at 5.0 V (ROBOTIS e-manual)
SERVO_NO_LOAD_RPM, SERVO_GEAR_RATIO = 383.0, 77.5
SERVO_COUNTS_PER_REV = 4096
SERVO_POCKET_CLEAR = 0.25  # per side, around a servo body in its cradle
SERVO_STANDBY_MA = 17  # e-manual


# The XL330 measures current at its supply input, not in the motor (e-manual, notes to Current Limit(38) and
# Goal Current(102)). Stalled at PWM duty D the winding carries D x the stall current, so the torque is
# D x the stall torque, and the supply carries D^2 x the stall current. Torque therefore grows with the
# square root of the register, which lies above the straight stall line at every current below stall: the
# caps are set from this curve until docs/calibration.md section 4 measures the real one (safety S1).
def servo_torque_nm(ma: float) -> float:
    """Stalled torque (N.m, signed) at a supply current (mA, signed)."""
    return math.copysign(SERVO_STALL_TORQUE_NM * math.sqrt(abs(ma) / 1000.0 / SERVO_STALL_CURRENT_A), ma)


def servo_current_ma(nm: float) -> float:
    """Supply current (mA, signed) that stalls at this torque (N.m, signed): the inverse of servo_torque_nm."""
    return math.copysign(SERVO_STALL_CURRENT_A * 1000.0 * (nm / SERVO_STALL_TORQUE_NM) ** 2, nm)


# --- Safety (docs/safety.md, decisions F1-F4) ------------------------------------------
# ISO/TS 15066:2016 table A.2, body region "hands and fingers", quasi-static contact.
ISO_FINGER_FORCE_N = 140.0
ISO_BACK_OF_HAND_PRESSURE_N_CM2 = 190.0  # the lowest pressure limit in the hand region
WORN_TORQUE_CAP_NM = 0.07  # per actuator, worn mode
EXEC_TORQUE_CAP_NM = 0.10  # per actuator, execution mode (mode jumper fitted, not worn)
WORN_CURRENT_CAP_MA = int(servo_current_ma(WORN_TORQUE_CAP_NM))  # 155 mA
EXEC_CURRENT_CAP_MA = int(servo_current_ma(EXEC_TORQUE_CAP_NM))  # 318 mA
SADDLE_FORCE_LIMIT_N = 14.0  # 10 % of ISO_FINGER_FORCE_N; tests hold the worn worst case below this
SADDLE_PAD_AREA_CM2 = 2.0  # padded contact area of the smallest saddle
LINK_TIMEOUT_MS = 100  # no valid host command for this long: torque off on every joint
CONTROL_PERIOD_MS = 10  # controller tick: read, clamp, write
SERVO_BUS_WATCHDOG_MS = 100  # each servo stops by itself if the controller goes quiet (20 ms units)
RELEASE_TIME_MS = LINK_TIMEOUT_MS + 2 * CONTROL_PERIOD_MS  # stated worst case, tested in firmware
PINCH_CLEARANCE = 2.0  # no glove part comes closer than this to a finger it is not strapped to
SCISSOR_MIN_DEG = 15.0  # no two links close to less than this angle at a pivot
POSITION_KP_MA_PER_DEG, POSITION_KD_MA_PER_DEG_S = 30.0, 0.6  # firmware PD for position goals
SLEW_DEG_PER_S = 360.0  # position goals move at most this fast

# --- Electrical (decisions E1-E4) ----------------------------------------------------------
SUPPLY_V, SUPPLY_A = 5.0, 10.0
# ATC blade fuse in the supply lead, both modes: the largest that protects the thinnest conductor it feeds, a hub
# socket's 3 A JST EH contact and the servo cables (decisions E3; Neon review 2026-12-02, M21). 7.5 and 10 A fuses
# let a shorted servo cable carry the supply's whole current.
FUSE_A = 3.0
DXL_BAUD = 1_000_000
USB_BAUD = 115200  # USB CDC ignores it; kept for serial adapters
MODE_PIN = 2  # OpenRB-150 D2: open (pulled up) = worn, jumper to GND = execution
HUB_TTL_SOCKETS = 3  # U2D2 Power Hub Board, J3 to J5 (e-manual layout); one is the controller's
JST_EH_A = 3.0  # per contact: the hub's sockets and the servos' connectors
FIRMWARE_NAME, FIRMWARE_VERSION = "glove1", "0.1.0"
ZERO_TRIM_LIMIT_DEG = 50.0  # largest home offset from mid travel: a horn's four holes put a part within 45 deg

# --- Hand sizes (decisions M2) -----------------------------------------------------------
FINGERS = ("index", "middle", "ring")


@dataclass(frozen=True)
class Hand:
    name: str
    breadth: float  # across the four knuckles
    thickness: float  # palm, at the metacarpals
    wrist_z: float  # wrist crease
    mcp: dict  # finger -> (x, y, z) of the MCP centre in the deck frame
    lengths: dict  # finger -> (proximal, middle, distal); thumb -> (metacarpal, proximal, distal)
    radii: dict  # finger -> (proximal, middle, distal) segment radius
    cmc: tuple  # thumb CMC centre


HANDS = {
    "M": Hand(
        "M", 84.0, 28.0, -96.0,
        {"index": (21.0, 0.0, -3.0), "middle": (0.0, 0.0, 0.0), "ring": (-21.0, 0.0, -5.0), "pinky": (-40.0, -1.0, -14.0)},
        {"index": (43.0, 24.0, 23.0), "middle": (47.0, 28.0, 24.0), "ring": (43.0, 26.0, 23.0), "pinky": (33.0, 19.0, 21.0),
         "thumb": (45.0, 32.0, 28.0)},
        {"index": (9.0, 8.0, 7.0), "middle": (9.0, 8.0, 7.0), "ring": (8.5, 7.5, 6.5), "pinky": (8.0, 7.0, 6.0),
         "thumb": (11.0, 10.0, 9.0)},
        (30.0, -12.0, -74.0),
    ),
    "L": Hand(
        "L", 93.0, 31.0, -105.0,
        {"index": (23.0, -1.5, -3.5), "middle": (0.0, -1.5, 0.0), "ring": (-23.0, -1.5, -5.5), "pinky": (-44.0, -2.5, -15.0)},
        {"index": (47.0, 27.0, 25.0), "middle": (52.0, 31.0, 26.0), "ring": (48.0, 29.0, 25.0), "pinky": (36.0, 21.0, 23.0),
         "thumb": (50.0, 35.0, 31.0)},
        {"index": (10.0, 9.0, 8.0), "middle": (10.0, 9.0, 8.0), "ring": (9.5, 8.5, 7.5), "pinky": (9.0, 8.0, 7.0),
         "thumb": (12.0, 11.0, 10.0)},
        (33.0, -13.0, -81.0),
    ),
}
SIZES = tuple(HANDS)
DIP_PER_PIP = 2.0 / 3.0  # the hand model's DIP follows its PIP (the glove leaves the DIP free)

# Operator joint ranges the glove must follow (decisions M3). Finger: abduction, MCP, PIP.
FINGER_ABD = {"index": (-15.0, 15.0), "middle": (-10.0, 10.0), "ring": (-15.0, 15.0)}
FINGER_MCP = (-10.0, 90.0)
ABD_FREE_MCP, ABD_ZERO_MCP = 20.0, 70.0  # abduction is free up to this MCP flexion and gone by this (collateral ligaments)
FINGER_PIP = (0.0, 100.0)
# Thumb: opposition about an axis parallel to +Z through the CMC, metacarpal splay from +Z
# (THUMB_SPLAY0 at abd = 0), MCP flexion, IP flexion.
THUMB_OPP, THUMB_ABD, THUMB_MCP, THUMB_IP = (15.0, 80.0), (0.0, 50.0), (0.0, 60.0), (0.0, 80.0)
THUMB_SPLAY0 = 20.0
THUMB_PLANE0_DEG = -20.0  # heading of the thumb plane at opp = 0, from +X towards +Y (negative: palmar)

# --- Deck: the plate on the back of the hand (decisions M4, M6) ----------------------------
PLATE_Y, PLATE_T = 15.0, 3.0  # underside height above the MCP axis (3 mm of padding on a medium hand); thickness
LANE_X = {"index": 22.0, "middle": 0.0, "ring": -22.0}  # abduction axes on the deck
LANE_Z = {"index": -11.0, "middle": -8.0, "ring": -13.0}  # 8 mm behind the knuckle: the ball never nears the axis
SERVO_Y = PLATE_Y + PLATE_T  # servos stand on the plate
HORN_TOP_Y = SERVO_Y + XL330.d + XL330.horn_t  # top of an abduction servo's horn
RIM_H, RIM_T = 5.0, 2.0  # cradle rim around each servo footprint
PLATE_X = (-68.5, 70.0)  # ulnar edge 5 mm past ulnar strap slots
PLATE_Z = (
    -90.5,
    LANE_Z["middle"] + XL330.shaft_from_end + SERVO_POCKET_CLEAR + RIM_T,
)  # rear edge 4.5 mm past cover posts; front edge flush with middle-abd pocket rim (3.75 mm at nominal shaft_from_end = 9.5 mm; CARBON-R16-2)
PLATE_CORNER_R = 5.0
DECK_CBORE_DEPTH = 1.5  # underside counterbore depth (leaves 1.5 mm >= MIN_WALL seat; keeps M2/M3 heads inside 3 mm foam)
DECK_BRIDGE_LAYER = 0.2  # 0.2 mm print layer height for two-stage sequential bridges above deck's -Y counterbores
M2_CBORE_D, M3_CBORE_D = 4.4, 6.0  # ISO 4762 M2 (3.8 mm) and M3 (5.5 mm) socket-head counterbore diameters
PAD_T = 3.0  # self-adhesive foam under the plate
STRAP_SLOT = (22.0, 3.0)  # 20 mm hook-and-loop strap
WRIST_SLOTS = ((63.5, -66.0), (-63.5, -66.0))  # (x, z) centre of each wrist-strap slot, long side along Z
PALM_SLOTS = ((38.0, -11.0), (-63.5, -18.0))  # palm strap: up through the thumb web, round the ulnar edge  # wrist strap, palm strap

# --- Finger arm: carriage, link 1, idler, coupler, link 2 (decisions M5) ---------------------
CARRIAGE_T = 2.5  # nominal carriage rib/plate reference height (center horn-screw relief clears through y0 + CARRIAGE_T)
CARRIAGE_SCREW_SEAT_T = MIN_WALL  # 1.2 mm flat open horn-screw seat plate (|x| in [1.25, 9.50], zero +Y outer rims) for M2x4 pan-head self-tapping plastic screws + 1x 0.3 mm ISO 7092 Ø4.5 mm narrow washer: 2.5 mm into 3.0 mm horn, pan-head top y=50.10 mm (<= 50.50 mm at 2.0 mm head envelope, >= 1.25 mm > ROD_CLEARANCE below rod_B at full fist on M & L; OPUS-R12-5, NEON-R13-1/2, CARBON-R13-1, OPUS-R13-1)
CARRIAGE_BED_RAIL_X = 8.30  # inner X start of symmetric 43.8 deg (<45 deg) self-supporting -Y bed-contact rails (|x| in [8.30, 9.50], 0.30 mm >= SERVO_POCKET_CLEAR outside Ø16 mm horn; NEON-R13-1)
CARRIAGE_BED_RAIL_DROP = 1.15  # -Y drop of outer bed rails (y=[45.85, 48.20], >= 1.8 mm above servo case; gives 32.43 mm^2 >= 30 mm^2 flat side-bed contact at x=±9.50 with 0.00 mm^2 trapped part-on-part horizontal overhangs; NEON-R13-1)
CARRIAGE_WASHER_OD = 4.5  # ISO 7092 / DIN 433 M2 narrow flat washer OD (0.3 mm thick): keeps 0.389 mm >= 0.30 mm (> SERVO_POCKET_CLEAR) radial clearance to central rib (|x|=1.25 mm; OPUS-R13-1)
CARRIAGE_HORN_SCREW_LEN = 4.0  # M2x4 stainless pan-head self-tapping plastic screw on finger carriages (coarse plastic thread matching XL330 horn; 1.2 mm seat + 0.3 mm ISO 7092 washer -> 2.5 mm into 3.0 mm horn; OPUS-R12-5, NEON-R13-2, CARBON-R13-1, OPUS-R13-1)
CARRIAGE_HORN_HEAD_H = 2.0  # conservative 2.0 mm head-height envelope on finger carriages (strictly circumscribes 1.6 mm pan-head self-tapping screws with +0.4 mm vendor tolerance: pan head at 1.6 mm gives y=50.10 mm, 1.681 mm L ring rod_B; 2.0 mm envelope gives y=50.50 mm, 1.281 mm >= 1.25 mm)
CARRIAGE_SCREW_ROD_MIN_CLEARANCE_MM = 1.25  # conservative doc/test pin for finger carriage horn screws vs moving pushrods across HAND_RANGE at the 2.0 mm head envelope (live worst case 1.281 mm L ring rod_B at full fist, 1.681 mm at 1.6 mm pan head, > ROD_CLEARANCE; OPUS-R12-5)
CARRIAGE_PLATE_Z = (-6.8, 7.0)  # extent about the abduction axis (>= MIN_WALL & full washer seat behind rear M2 holes)
CARRIAGE_HALF_W = 9.5
MAST_BOSS_R = 4.5
MAST_TOP, MAST_DEEP_Y = 2.0, 38.0  # mast: this far above the shoulder axis; deep web underside ahead of the servo
MAST_DEEP_Z = XL330.shaft_from_end + 1.5  # 11.0 mm nominal (0.613 mm worst own-servo-case clearance at nominal shaft_from_end = 9.5 mm); tracks Step-0 XL330.shaft_from_end updates above the 0.50 mm floor (OPUS-R14-2, OPUS-R15-1)
SHOULDER_Z = 26.0  # shoulder axle (G1) ahead of the abduction axis
SHOULDER_Y = HORN_TOP_Y + 1.5  # 48.5: the mast runs forward from the carriage plate
RACK_SHAFT_Y = 42.5  # fixed kinematic rack crank axis height: decouples pushrod/crank/carriage-screw clearances and firmware limits from Step-0 XL330.shaft_from_end (OPUS-R17-1)
RACK_SERVO_Y = RACK_SHAFT_Y - (XL330.h - XL330.shaft_from_end)  # rack servo pocket seat Y (18.0 mm == SERVO_Y at nominal shaft_from_end = 9.5 mm; recesses into deck below 9.5 mm, integral riser above; OPUS-R17-1)
assert RACK_SERVO_Y - PLATE_Y >= MIN_WALL, (
    f"rack pocket floor {RACK_SERVO_Y - PLATE_Y:.2f} mm < MIN_WALL ({MIN_WALL} mm) for XL330.shaft_from_end={XL330.shaft_from_end}"
)
LINK1, LINK2 = 72.0, 66.0  # shoulder to elbow, elbow to saddle ball
LINK_W = 7.0  # link width in its plane
HUB_R = 4.5
PLATE_LINK_T = 2.5  # every arm part is a flat plate this thick
LINK1_X, IDLER_X, COUPLER_X, LINK2_X = 3.0, -3.0, 0.0, 0.0  # lateral plane of each plate; the mast is at 0
ELBOW_X_STEP = 1.5  # middle finger inboard (-X) shift of link1 distal half & link2 elbow hub: narrows elbow stack to 6.5 mm (6 mm flush dowel) (OPUS-R10-1)
LINK1_STEP_Z = 46.0  # link1 steps above mid-span (preserving z=36 mm section & shoulder drive arm); middle distal x=[+0.25, +2.75]
LINK2_STEP_Z = 34.0  # middle link2 elbow blade steps from [-2.75, -0.25] back to [-1.25, +1.25] well behind M2 tip bore (z=45.5..53.5); inside shared X=[+0.25, +1.25] link1 stays within r <= 29.5 mm of the elbow pin while link2 stays beyond r >= 31.5 mm (2.0 mm radial margin, 0.50 mm clearance at any fold angle; OPUS-R11-2)
LINK2_ARM_T = 2.0  # thickness of middle link2's -X coupler arm (x=[-3.75, -1.75], exact 5.00 mm flush stack with coupler for 5 mm dowel; OPUS-R10-1)
LINK2_ARM_TIP_R = 3.0  # middle link2 coupler-arm tip boss radius around PIN_BORE=3.15 mm (1.425 mm > MIN_WALL)
INDEX_ELBOW_X_STEP = 3.0  # index +X outboard shift of link1_index distal ([+4.75, +7.25]) so link2_index proximal blade + coupler arm sit outboard of coupler at [+1.75, +4.25] (5.5 mm elbow & coupler stacks, 5 mm dowels; CARBON-R11-1)
INDEX_LINK2_STEP_Z = 18.0  # link2_index proximal blade + bridge (true 3D corner radius hypot(LINK_W/2, 20.5) = 20.797 <= 20.8 mm) stays >= 2.2 mm (2.203 mm) radially clear of link1_index proximal + bridge (r >= 23.0 mm) in shared X=[+1.75, +4.25] at any fold angle 0..360 deg (CARBON-R11-1, OPUS-R12-2, NEON-R12-3)
RING_ELBOW_X_STEP = -4.5  # ring -X outboard shift of link1_ring distal ([-2.75, -0.25]) so link2_ring proximal blade sits at [-5.75, -3.25] (5.5 mm elbow stack, 5 mm dowel; +X coupler-arm pin boss to -1.75 forms 7.0 mm flush stack with coupler for 7 mm dowel; CARBON-R11-1)
RING_ELBOW_MIN_ALPHA_BETA_DEG = 42.5  # physical elbow=+1 (beta-alpha < 0) contact onset between ring_link1 distal and ring_link2 +X coupler-arm pin boss is alpha-beta = 42.16 deg (interior elbow angle 180-(alpha-beta) = 137.84 deg; reaches 0.49 mm by alpha-beta = 44.45 deg), >= 15.0 deg outside ring HAND_RANGE [57.56, 161.02] deg (NEON-R12-1, CARBON-R12-1, OPUS-R12-1)
STEPPED_COUPLER_MIN_ALPHA_BETA_DEG = 44.5  # physical elbow=+1 open-side contact onset between stepped middle/ring link1 distal and coupler is alpha-beta = 44.50 deg (interior elbow angle 135.50 deg, lead = 150.00 deg), strictly outside HAND_RANGE [50.31, 161.02] deg (NEON-R12-1, CARBON-R12-1)
STEPPED_COUPLER_MAX_ALPHA_BETA_DEG = 165.5  # physical elbow=+1 closed-side contact onset between stepped middle/ring link1 distal and coupler is alpha-beta = 165.68 deg (interior elbow angle 14.32 deg, lead = 28.82 deg; drops below 0.49 mm at 163.37 deg; middle coupler<->link2 also touches at 165.70 deg), 4.66 deg past M ring HAND_RANGE max (161.02 deg) and reachable at feasible worn MCP-hyperextension poses inside P.JOINTS (ring_mcp <= -17.5 deg M / -20.5 deg L, middle_mcp <= -19.3 deg M / -22.9 deg L; CARBON-R13-2)
RING_LINK2_TIP_TILT_DEG = 8.0  # smooth +8.0 deg distal bend on link2_ring from z=34.0 mm (x=-4.50) to square tip perpendicular to stem at BALL_LINK_STEM_LEN=12.5 mm from exact kinematic ball (0, 0, LINK2): keeps ring_link2_barrel >= RING_LINK2_BARREL_MIN_CLEARANCE_MM (2.85 mm) clear of middle_middle, raises ring_saddle clearance to >= 0.93 mm (live 0.9393 mm), and keeps cone tilt <= 11.9 deg (live 11.8051 deg << 22 deg) with zero change to kinematics or firmware/config.h (CARBON-R11-1, NEON-R12-2, NEON-R12-3)
RING_LINK2_BARREL_MIN_CLEARANCE_MM = 2.85  # conservative doc/test pin for ring_link2_barrel vs middle_middle across HAND_RANGE (converged ES search upper bound <= 2.920 mm Size M; NEON-R12-2)
NEIGHBOR_ARM_MIN_CLEARANCE_MM = {"M": 2.05, "L": 2.35}  # single-constant doc/test pin for ALL unstrapped finger-arm bodies (including fixed kinematic saddle_ball) across all 4 abducted-flexed neighbor-finger families within HAND_RANGE (search upper bounds <= 2.119 mm M index_saddle_ball (F1) / <= 2.402 mm L ring_saddle_ball (F4), both > PINCH_CLEARANCE; CARBON-R11-1, OPUS-R11-5, OPUS-R12-3)
NEIGHBOR_LINK_MIN_CLEARANCE_MM = {"M": 2.50, "L": 3.50}  # single-constant doc/test pin for all printed finger-arm links (link1/link2/coupler/idler/carriage) & link2_barrel across all 4 abducted-flexed neighbor-finger families within HAND_RANGE (search upper bounds <= 2.558 mm M middle_link2 (F3) / <= 3.610 mm L index_link2_barrel (F1) and <= 3.612 mm L middle_link2 (F3); CARBON-R11-1, OPUS-R11-5, OPUS-R12-3)
CRANK_B, CRANK_C = 14.5, 22.0  # rack crank radius (MCP row, PIP row)
CRANK_B_HORN_PHASE_DEG = 0.0  # 0/90/180/270 deg horn holes on crank_b keep M2x6 heads+washers >= 3.00 mm clear of rod_B Ø5 mm barrel across all admissible M & L poses within HAND_RANGE (NEON-R6-2, OPUS-R6-1, OPUS-R7-1, OPUS-R9-2, W3-MAJ1)
HORN_HEAD_D, HORN_HEAD_H, HORN_WASHER_OD, HORN_WASHER_T = 4.0, 1.6, 5.0, 0.3  # ISO 7045 M2 pan head + DIN 125 M2 flat washer (docs/assembly.md)
ARM_B, ARM_C = 8.95, 22.0  # driven arm radii: scaled with CRANK_B/CRANK_C to lift ring_rod_B's Ø5.0 mm barrel >= ROD_CLEARANCE above servo_middle_mcp while keeping P.JOINTS unchanged and adjacent driven balls well separated (CARBON-R4-1, OPUS-R7-1/CARBON-R7-1)
CRANK_T, BALL_STANDOFF = 3.0, 3.0  # crank thickness; consistent ball-centre standoff across all 16 ball studs (cranks, link1, idler, saddles, thumb_swivel)
BALL_STANDOFF_NOMINAL = 3.0  # nominal M2 ball-stud standoff baseline (docs/assembly.md step 0)
BALL_STANDOFF_VERIFIED_WINDOW = (2.65, 3.0)  # verified Step-0 global BALL_STANDOFF window (mm) on current rack and finger saddles (Axis-1 Ø5.0 mm washer +Z insertion >= 0.15 mm from 2.65 mm; rack crank-ball separation >= 0.00 mm and saddle_M fin <= r_ring - 1.5 through 3.0 mm; >= 2.85 mm keeps P.JOINTS unchanged without re-syncing limits)
THUMB_SWIVEL_BALL_STANDOFF_WINDOW = (2.65, 3.3)  # verified Step-0 local thumb_swivel + thumb_saddle window (mm): Axis-1 Ø5.0 mm washer +Z insertion >= 0.15 mm, 360-deg B-Rep swivel gap >= 0.15 mm (0.20 mm axial boss floor) with >= MIN_WALL -X tie-slot wall, and thumb_swivel_band() barrel >= 0.15 mm / hand >= PINCH_CLEARANCE across [2.65, 3.3] mm
STUD_BOSS_T, BALL_STUD_SHANK_MAX = 2.5, 2.5  # +X stud bosses on link1 and thumb_swivel, -X stepped r=2.15 mm stud boss on idler (all 5.0 mm), cranks (3.0 mm), saddles (3.0 mm) all >= BALL_STUD_SHANK_MAX (2.5 mm): 0.0 mm bare thread protrusion across all 16 studs (NEON-R4-2, CARBON-R4-2, W3-MIN13)
ARM_X_B = LINK1_X + PLATE_LINK_T / 2 + STUD_BOSS_T + BALL_STANDOFF  # 9.75: link 1 outer boss face + BALL_STANDOFF
ARM_X_C = -(abs(IDLER_X) + PLATE_LINK_T / 2 + STUD_BOSS_T + BALL_STANDOFF)  # -9.75: idler outer -X boss face - BALL_STANDOFF
ARM_PHASE_B_DEG = 88.5  # link 1's drive arm leads link 1 by this, keeping ring_rod_B's Ø5.0 mm barrel clear of servo_middle_mcp (>= 1.01 mm) including flexed-middle poses (unconstrained HAND_RANGE floor 1.013 mm M at nominal XL330.shaft_from_end = 9.5 mm; holds across Step-0 verified window [9.2, 9.5] mm), adjacent fanned driven balls >= 1.14 mm (L) / >= 1.76 mm (M) apart, and intra-finger rod/barrel/crank clearance >= 1.15 mm across all admissible poses within HAND_RANGE (CARBON-R4-1, NEON-R5-3, OPUS-R6-1, OPUS-R7-1, OPUS-R7-3, NEON-R7-3, OPUS-R8-3, OPUS-R9-2, W3-MAJ1)
# The idler's drive arm leads link 2 by this. The back row's rod flies over the front row's crank and its ball
# link in the same plane; this phase, the 22.0 mm driven arm and the 22.0 mm crank keep both intra-finger (all
# admissible solo & fanned M/L poses within HAND_RANGE >= 1.15 mm, including Ø5.0 mm barrels) and adjacent-finger
# shoulder-axle driven balls (>= 1.14 mm L / >= 1.76 mm M) >= ROD_CLEARANCE apart within HAND_RANGE (NEON-R3-1,
# CARBON-R4-1, NEON-R5-3, OPUS-R7-1, OPUS-R7-3, NEON-R7-3, OPUS-R8-3, OPUS-R9-2, W3-MAJ1, W3-MIN12).
ARM_PHASE_C_DEG = 230.5
ADJ_DRIVEN_BALL_MIN_CLEARANCE_MM = {"M": 1.76, "L": 1.14}  # single-constant doc/test pin for adjacent shoulder-axle driven balls (live 1.7615 mm M / 1.1511 mm L; OPUS-R8-3, W3-MIN12)
RING_ROD_B_BARREL_MIN_CLEARANCE_MM = 1.01  # single-constant doc/test pin for ring_rod_B Ø5.0 mm crank barrel vs servo_middle_mcp including flexed-middle poses (nominal XL330.shaft_from_end = 9.5 mm baseline: live admissible 1.0218 mm M / 1.1090 mm L, unconstrained HAND_RANGE floor 1.0132 mm M; holds >= 1.01 mm across Step-0 verified window [9.2, 9.5] mm; OPUS-R8-3, W3-MAJ1)
COUPLER_ARM = 14.0  # coupler pin radius on the idler arm = link 2's arm (parallelogram along link 1)
COUPLER_PHASE_DEG = 194.5  # the coupler arms stay 33 to 145 deg off link 1 over the whole range: clear of the dead points
ROD_D, BALL_LINK_D = 2.0, 7.0  # M2 pushrod; ball-link body diameter (nominal)
BALL_LINK_STEM_LEN = 12.5  # RC M2 radial ball-link centre-to-stem-base length (nominal, 3.5 mm eye + 9.0 mm female M2 stem; measured in assembly step 0; shared by link2 & thumb_link2, NEON-R5-2/CARBON-R5-2)
BALL_LINK_BARREL_D = 5.0  # RC M2 radial ball-link stem barrel OD (nominal, [BALL_LINK_D/2, BALL_LINK_STEM_LEN]; measured in assembly step 0, NEON-R6-2)
ROD_CLEARANCE = 1.0  # a finger's pushrods, their ball links and the other row's crank keep this apart (tests/test_clash.py)

# --- Rack: the six flexion servos, standing in two rows (decisions M6) -----------------------
ROW_Z = {"B": -50.0, "C": -76.0}  # shaft z of the MCP row and the PIP row
# finger -> (horn face x, direction the horn faces: +1 = +X). The body lies behind the horn.
RACK = {"index": (29.0, -1), "middle_B": (10.0, 1), "middle_C": (-10.0, -1), "ring": (-29.0, 1)}
COVER_Y, COVER_T = 70.0, 2.5  # rack cover underside and thickness (clears 22.0 mm PIP cranks/balls by >= 1.93 mm and rod_C Ø5 mm barrels by >= 2.16 mm)
assert RACK_SERVO_Y + XL330.h + 0.3 < COVER_Y, (
    f"rack servo top {RACK_SERVO_Y + XL330.h:.2f} mm leaves no hold-down pad under COVER_Y={COVER_Y}"
)
COVER_POSTS = ((-63.5, -86.0), (63.5, -86.0), (-63.5, -46.0), (63.5, -46.0))
COVER_POST = 6.0  # square post
COVER_X, COVER_Z = (-67.0, 68.0), (-89.0, -39.0)
ADAPTER_X = (-68.5, 68.5)  # execution-mode arm adapter under the deck (flush inside PLATE_X; >= 3.30 mm M3 edge wall & 100% ISO 4762 M3x10 head seat, NEON-R6-3)
CLAMP_Z, CLAMP_LEG_X = (-32.5, -23.0), (34.5, 40.5)  # the bar that holds the three abduction servos down, its legs 0.25 mm inside the deck's rims  # (x, z), M3
TRACKER_BOSS_H = 3.5  # tracker boss above rack_cover roof (6.0 mm stack -> 3.53 mm 1/4-20 x 3/8 in protrusion <= ISO 1222 4.5 mm)
TRACKER_SCREW_D, TRACKER_SCREW_LEN_MM = 6.6, 9.525  # 1/4-20 clearance; 3/8 in button-head screw length
TRACKER_PIN_D, TRACKER_PIN_H, TRACKER_PIN_OFFSET = 3.8, 3.5, 14.0  # integral anti-rotation locating pin for VIVE Tracker 3.0 / ISO 1222 Fig 5 Ø4.2 mm socket

# --- Saddles (decisions M7) ----------------------------------------------------------------
SADDLE_RHO, SADDLE_ETA_DEG = 24.0, 120.0  # ball centre from the PIP axis, in the middle phalanx frame
SADDLE_START, SADDLE_LEN = 5.0, 14.0  # cap along the middle phalanx
SADDLE_PAD = 1.0  # foam lining
CAP_WALL = 2.0  # finger cap shell

# --- Thumb arm: direct drive (decisions M8) -------------------------------------------------
THUMB_HORN = (72.0, 28.0, -13.5)  # horn face of the thumb swing servo (+0.5 mm forward so deck wall to rack index_B is 1.50 mm >= MIN_WALL, NEON-R4-3); axis parallel to +X
THUMB_FORWARD_DEG = -110.0  # heading of the thumb arm at zero swing, in the YZ plane from +Z towards +Y
THUMB_ELBOW = 1  # the thumb arm's elbow bends outwards (+X)
THUMB_LINK1_X, THUMB_T2_FACE_X, THUMB_T3_FACE_X = 3.0, 4.25, 1.25  # link 1 plane (0.5 mm clear of link 2); horn faces of shoulder and elbow servos
THUMB_BED_T = 3.0
THUMB_SHOULDER = (22.0, 14.0)  # shoulder axis: (forward of the swing axis, out along it from the horn face)
THUMB_LINK1, THUMB_LINK2 = 66.0, 64.0
THUMB_ELBOW_TIE_Z = (
    min(
        THUMB_LINK1 - (XL330.h - XL330.shaft_from_end) + 3.0,
        THUMB_LINK1 - (XL330.horn_d / 2 + 0.7) - MIN_WALL - 1.8 - 6.0,
    ),
    min(
        THUMB_LINK1 - (XL330.h - XL330.shaft_from_end) + 12.0,
        THUMB_LINK1 - (XL330.horn_d / 2 + 0.7) - MIN_WALL - 1.8,
    ),
)  # planar XY cable-tie centres bounded by both servo_thumb_elbow's proximal face (+1.0+1.8 mm) and the elbow horn cutout (-MIN_WALL-1.8 mm); (44.5, 53.5) mm at nominal shaft_from_end = 9.5 mm (CARBON-R16-2, CARBON-R17-1, OPUS-R17-1)
assert (
    THUMB_LINK1 - (XL330.h - XL330.shaft_from_end) + 1.0 + 1.8 <= THUMB_ELBOW_TIE_Z[0]
    and THUMB_ELBOW_TIE_Z[1] - THUMB_ELBOW_TIE_Z[0] >= 6.0
    and THUMB_ELBOW_TIE_Z[1] <= THUMB_LINK1 - (XL330.horn_d / 2 + 0.7) - MIN_WALL - 1.8
), f"thumb_link1 elbow tie window empty for XL330.shaft_from_end={XL330.shaft_from_end}: {THUMB_ELBOW_TIE_Z}"
THUMB_COLLAR_LEN = 5.5  # axial length of thumb_link2's Axis 3 thrust collar (rides on 5.7 mm Ø3.0xØ2.2 mm stainless bearing sleeve for 0.2 mm axial play, NEON-R5-1/CARBON-R5-2)
THUMB_RHO, THUMB_ETA_DEG = 20.0, 150.0  # saddle ball from the thumb MCP axis, in the proximal phalanx frame
THUMB_BALL_BACK = 9.0  # and this far off the skin on the back of the thumb (-X), where the arm reaches it from above
THUMB_SADDLE_START, THUMB_SADDLE_LEN = 6.0, 14.0
# The IP servo lies on the outer side of the proximal phalanx; a parallelogram (crank, coupler, tip
# link) on the back of the thumb carries its angle to the IP joint one to one (decisions M8).
THUMB_BED_GAP = 2.5  # bed plate between the cradle and the IP servo
THUMB_CROWN_GAP = 4.0  # dorsal strap tunnel above the thumb cap crown (clears thumb_ip_link >= 1.90 mm & 3.0 mm tip-strap overlap >= 0.58 mm to ip=-3 deg)
THUMB_IP_SERVO_Z = 20.0  # IP servo axis along the proximal phalanx, from the MCP (short end distal +Z, long end proximal -Z; NEON-R7-1)
THUMB_IP_SERVO_X_SHIFT = -4.5  # recess IP servo -4.5 mm off the finger-facing +X thumb edge (with THUMB_IP_BED_GUARD_X = 2.0 mm keeping thumb_saddle's +X bed edge at r - 2.5 mm and THUMB_IP_BED_GUARD_Z = 10.0 mm guarding the distal +Z lip) so opposing fingertips stay >= 2.40 mm M / >= 2.60 mm L (> PINCH_CLEARANCE) clear across all admissible poses within HAND_RANGE (and uncoupled G13 thumb_ip firmware limits [-3, +83] deg) at nominal XL330.shaft_from_end = 9.5 mm and across Step-0 verified window [9.2, 9.5] mm, including the curled-thumb thumb_ip=80/83 basins and the ulnar-index abd_range taper ridge (NEON-R7-1, NEON-R8-3, CARBON-R8-3, OPUS-R8-2, NEON-R9-1, NEON-R9-2, OPUS-R9-2, CARBON-R10-1, NEON-R10-1)
THUMB_IP_BED_GUARD_X = 2.0  # integral flush +X bed guard lip past servo_thumb_ip (keeps thumb_saddle bed +X edge at r - 2.5 mm, zero overhang on +Y print bed, guards curled-thumb index-over-thumb pinch through firmware thumb_ip = 83 deg; NEON-R9-1)
THUMB_IP_BED_GUARD_Z = 10.0  # integral flush +Z distal bed guard extension past servo_thumb_ip's +Z face (body[1] + 10.0 mm, zero overhang on +Y print bed, clears thumb_ip_link >= 4.21 mm & 3.0 mm tip strap >= 3.78 mm across [-3, +83] deg, eliminates the thumb_opp~73 deg distal-edge thumb_ip=83 pinch basin; NEON-R9-1)
THUMB_IP_TIE_NEG_OFFSET = 8.0  # -X cable-tie slot inner offset from bx0 on thumb_saddle (keeps >= 1.40 mm M / >= 3.40 mm L wall to swivel relief notch and >= 2.00 mm to fin post)
PINCH_MIN_CLEARANCE_MM = {"M": 2.40, "L": 2.60}  # conservative single-constant doc/test pin strictly below verified nominal XL330.shaft_from_end = 9.5 mm continuous M/L ulnar-taper ridge minima (2.4189 mm M / 2.6222 mm L; >= 2.40 mm M / >= 2.60 mm L holds across Step-0 verified window [9.2, 9.5] mm) across all admissible poses within HAND_RANGE and uncoupled thumb_ip firmware limits [-3, +83] deg (OPUS-R8-2, NEON-R9-2, OPUS-R9-2, CARBON-R10-1, NEON-R10-1)
THUMB_IP_CRANK = 10.0  # crank = tip-link arm
THUMB_IP_COUPLER_BOSS_H = 2.0  # +X dowel bosses on thumb_ip_coupler_{M,L}: shifts main bar 2.5 mm off crank_ip (>= 0.60 mm clear of M2x6 pan head + washer, NEON-R6-1) while keeping 0.50 mm hub gap
THUMB_IP_LEAD_DEG = 130.0  # crank leads the servo-to-IP line by this at ip = 0 (50 at full flexion)
THUMB_TIP_TAB_Z = (11.0, 23.0)  # the tip link's strap tab along the distal phalanx

# --- Accessories -------------------------------------------------------------------------------
ARM_FLANGE_PCD, ARM_FLANGE_BOLT_D, ARM_FLANGE_D = 50.0, 6.6, 63.0  # ISO 9409-1-50-4-M6
CUFF_SIZE = (86.0, 112.0, 3.0)
OPENRB_SIZE, PHB_SIZE = (66.0, 25.0), (57.0, 48.0)  # published board envelopes (OpenRB-150, U2D2 Power Hub Board)
CUFF_OPENRB_Z, CUFF_PHB_Z = -38.0, 18.0  # board centres along Z on the cuff (19.5 mm apart, clear of edges)
CUFF_STRAP_Z = (-12.5, 18.0)  # forearm cinch-strap slot centres along Z: clear of OpenRB-150 USB-C ends (Z=[-50.5, -25.5]) and all four PHB M3 bosses (Z=[-0.8, 6.8] and [29.2, 36.8])
OPENRB_HOLES = (60.0, 19.5)  # controller mounting holes, nominal (M2)
PHB_HOLES = (42.0, 30.0)  # U2D2 power hub board mounting holes, nominal (M3)
CAMERA_BOLT_SPACING = 20.0  # two M3 on the camera boss


# --- Joints (decisions F5): one row per servo --------------------------------------------------
@dataclass(frozen=True)
class Joint:
    code: str  # G01..G13
    name: str
    dxl_id: int
    lo: float  # servo-angle limits, degrees from the home pose
    hi: float
    sign: int  # +1: servo counts rise with the joint angle


def _finger(n0: int, f: str, abd: tuple, mcp: tuple, pip: tuple) -> list[Joint]:
    # An XL330 counts up anticlockwise seen facing its horn (Drive Mode 0). Crank angles run from +Z towards +Y,
    # a turn about -X, so a rack servo whose horn faces +X counts against them. tests/test_cad.py derives every
    # sign from the posed assembly.
    b, c = (-(RACK.get(f"{f}_{row}") or RACK[f])[1] for row in "BC")
    return [
        Joint(f"G{n0:02d}", f"{f}_abd", n0, *abd, 1),
        Joint(f"G{n0 + 1:02d}", f"{f}_mcp", n0 + 1, *mcp, b),
        Joint(f"G{n0 + 2:02d}", f"{f}_pip", n0 + 2, *pip, c),
    ]


# Limits are the image of the operator ranges above, for both hand sizes, plus LIMIT_MARGIN_DEG, rounded
# outwards; tests/test_cad.py recomputes the image from cad/kinematics.py and checks them.
LIMIT_MARGIN_DEG = 3.0
JOINTS: list[Joint] = [
    *_finger(1, "index", (-16.0, 19.0), (-38.0, 35.0), (-16.0, 60.0)),
    *_finger(4, "middle", (-13.0, 13.0), (-44.0, 32.0), (-15.0, 58.0)),
    *_finger(7, "ring", (-19.0, 16.0), (-41.0, 32.0), (-15.0, 64.0)),
    Joint("G10", "thumb_yaw", 10, -29.0, 17.0, 1),
    Joint("G11", "thumb_shoulder", 11, -31.0, 30.0, 1),
    Joint("G12", "thumb_elbow", 12, -21.0, 67.0, 1),
    Joint("G13", "thumb_ip", 13, -13.0, 73.0, -1),  # its crank turns against the IP joint (cad/assembly.py)
]
JOINT_NAMES = tuple(j.name for j in JOINTS)
