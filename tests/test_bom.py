"""BOM acceptance (docs/spec.md): every line linked, priced and dated or marked an estimate; the total
under the ceiling; the tracker and camera listed but outside it; the bought parts cover what the design
needs. No network: prices were read on the date in each note."""

from __future__ import annotations

import re
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

from bom import total as T
from cad import kinematics as K
from cad import parameters as P

ROOT = Path(__file__).resolve().parents[1]
LINES = T.load()
EXCLUDED = T.load(T.EXCLUDED_CSV)
READ = re.compile(r"[Pp]rice read 20\d\d-\d\d-\d\d")
PCS = re.compile(r"\((\d+) pcs\)")


def one(pattern: str, lines=LINES) -> T.Line:
    found = [line for line in lines if re.search(pattern, line.part, re.I)]
    assert len(found) == 1, f"expected one line matching {pattern!r}, got {len(found)}"
    return found[0]


def pieces(line: T.Line) -> int:
    m = PCS.search(line.part)
    return line.qty * (int(m.group(1)) if m else 1)


def run_total(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(ROOT / "bom" / "total.py"), *args], cwd=ROOT, capture_output=True,
                          text=True, timeout=60)  # fmt: skip


def test_every_line_is_dated_or_marked_an_estimate():
    for line in (*LINES, *EXCLUDED):
        read, estimate = bool(READ.search(line.note)), line.note.startswith("Estimate")
        assert read != estimate, f"{line.part}: a price is either read on a dated page or an estimate"


def test_total_is_within_the_ceiling():
    assert T.CEILING == Decimal("800.00")
    assert T.total(LINES) <= T.CEILING


def test_tracker_and_camera_are_listed_outside_the_ceiling():
    assert {line.category for line in EXCLUDED} == {"Tracker", "Camera"}
    assert not any(re.search(r"tracker|realsense|camera|base station", line.part, re.I) for line in LINES)


def test_script_prints_the_total_and_fails_over_the_ceiling():
    ok = run_total()
    assert ok.returncode == 0 and f"TOTAL ${T.total(LINES)} USD" in ok.stdout and "within the ceiling" in ok.stdout
    over = run_total("--ceiling", "100")
    assert over.returncode == 1 and "OVER THE CEILING" in over.stdout


def test_the_readme_counts_the_unread_amazon_lines():
    unread = sum(line.note.startswith("Estimate") and "Amazon" in line.supplier for line in LINES)
    assert f"{unread} BOM lines are estimates until read in a browser" in (ROOT / "README.md").read_text()


def test_bom_covers_what_the_design_needs():
    servo = one(P.SERVO_MODEL)
    assert servo.qty >= len(P.JOINTS)
    assert pieces(one(r"ball link")) >= 2 * len(K.RODS) + len(K.ARMS)
    pivots = 4 * len(P.FINGERS) + 2  # shoulder, elbow and two coupler pins per finger; two in the thumb's IP linkage
    assert pieces(one(r"dowel pin 3 x")) >= pivots
    rod_mm = sum(r.length for r in K.RODS.values()) + 12 * len(P.FINGERS)  # six pushrods + three 12 mm finger link2 studs
    assert 250 * pieces(one(r"threaded rod")) >= rod_mm
    supply = one(r"5 V 10 A")
    assert f"{P.SUPPLY_V:.0f} V {P.SUPPLY_A:.0f} A" in supply.part
    assert f"{P.FUSE_A:g} A fuse" in one(r"fuse holder").note
    for needed in (r"OpenRB-150", r"Power Hub", r"USB A to USB C", r"PETG", r"TPU", r"foam", r"cinch strap",
                   r"cyanoacrylate", r"M6 x 12", r"socket-head screw kit",
                   r"stainless steel tube 3 mm OD x 2\.2 mm ID"):  # glue, arm-adapter bolts, screw kit, M9 thumb bearing sleeves
        one(needed)
    # four horn screws each: two washers on carriages & thumb links, one on cranks & thumb carriage; plus 4 thumb spherical-joint thrust washers (2 Axis 1, 2 Axis 3)
    washers = 4 * (2 * (len(P.FINGERS) + 2) + len(K.RODS) + 1 + 1) + 4
    assert pieces(one(r"M2 flat washer")) >= washers and f"{washers} needed" in one(r"M2 flat washer").note
