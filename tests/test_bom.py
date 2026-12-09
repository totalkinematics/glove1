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
                   r"cyanoacrylate", r"M6 x 12", r"socket-head screw kit", r"M2 x 4 mm.*self-tapping",
                   r"M2 narrow flat washer.*ISO 7092",
                   r"stainless steel tube 3 mm OD x 2\.2 mm ID"):  # glue, arm-adapter bolts, screw kits, narrow washers, M9 thumb bearing sleeves
        one(needed)
    # 12 finger-carriage horn fasteners: dedicated M2x4 self-tapping plastic screws + ISO 7092 Ø4.5 mm narrow washers (OPUS-R13-1, NEON-R13-2, CARBON-R13-1)
    car_n = 4 * len(P.FINGERS)
    car_screws = one(r"M2 x 4 mm.*self-tapping")
    assert pieces(car_screws) >= car_n and f"{car_n} needed" in car_screws.note and "self-tapping" in car_screws.note.lower()
    car_washers = one(r"M2 narrow flat washer.*ISO 7092")
    assert pieces(car_washers) >= car_n and f"{car_n} needed" in car_washers.note and f"{P.CARRIAGE_WASHER_OD:g} mm OD" in car_washers.part
    # DIN 125 Ø5.0 mm flat washers: two under each horn screw of the two thumb links, one on seven cranks & thumb carriage, plus 4 thumb spherical-joint thrust washers
    washers = 4 * (2 * 2 + len(K.RODS) + 1 + 1) + 4
    assert pieces(one(r"M2 flat washer")) >= washers and f"{washers} needed" in one(r"M2 flat washer").note


def test_bom_csvs_are_strict_rfc4180_and_loader_rejects_bad_column_counts(tmp_path):
    """Council R7 CARBON-R7-4: every row of bom/bom.csv and bom/excluded.csv must parse to exactly len(T.COLUMNS)
    RFC-4180 fields (no unquoted commas silently overflowing into DictReader's None key), preserving full Note text,
    and T.load() must raise ValueError on both overflow and short rows."""
    import csv
    import pytest

    for path in (T.BOM_CSV, T.EXCLUDED_CSV):
        with open(path, newline="") as fh:
            rows = list(csv.reader(fh))
        assert tuple(rows[0]) == T.COLUMNS, path.name
        for lineno, row in enumerate(rows[1:], start=2):
            assert len(row) == len(T.COLUMNS), f"{path.name}:{lineno}: {len(row)} cols != {len(T.COLUMNS)}"

    # Previously truncated Note tails must survive T.load() intact
    assert "It has no USB interface" in one(r"Power Hub").note
    assert "fuse holder" in one(r"fuse holder").part.lower() and "Decisions E3" in one(r"fuse holder").note
    screw_note = one(r"socket-head screw kit").note
    assert "M2x4" not in screw_note, "metric socket-head machine screw kit must not supply plastic-horn M2x4 carriage screws"
    assert "M2x6" in screw_note and "M2x12" in screw_note and "M2x16" in screw_note and "M3x10" in screw_note
    d405_note = one(r"D405", lines=EXCLUDED).note
    assert "open decision" in d405_note and "Decisions O3" in d405_note

    # Strict validation: T.load() rejects unquoted-comma overflow (8 cols) and missing-column short row (6 cols)
    header = ",".join(T.COLUMNS) + "\n"
    overflow = tmp_path / "overflow.csv"
    overflow.write_text(header + "Widget,1,Mechanical,Acme,https://example.com/w,5.00,Estimate: foo, bar\n")
    with pytest.raises(ValueError, match="columns"):
        T.load(overflow)

    short = tmp_path / "short.csv"
    short.write_text(header + "Widget,1,Mechanical,Acme,https://example.com/w,5.00\n")
    with pytest.raises(ValueError, match="columns"):
        T.load(short)


def test_bom_loader_and_cli_reject_nan_inf_subcent_and_invalid_ceiling(tmp_path):
    """DEEP-G1-M09 & OPUS-R8-1: T.load() must raise ValueError (never uncaught InvalidOperation) on NaN/Inf/sub-cent
    prices, exponent/oversized numbers, underscores, Unicode digits, invalid headers, empty CSVs, bad numbers,
    non-positive values, bad URLs, or empty fields; Line.total must guard InvalidOperation; and bom/total.py CLI
    must exit cleanly with code 2 (no traceback) on invalid --ceiling or --csv inputs."""
    import pytest

    header = ",".join(T.COLUMNS) + "\n"
    bad_rows = [
        ("nan_price", header + "Widget,1,Mechanical,Acme,https://example.com/w,NaN,Estimate: x\n", "finite"),
        ("snan_price", header + "Widget,1,Mechanical,Acme,https://example.com/w,sNaN,Estimate: x\n", "finite"),
        ("inf_price", header + "Widget,1,Mechanical,Acme,https://example.com/w,Infinity,Estimate: x\n", "finite"),
        ("huge_price_1e27", header + "Widget,1,Mechanical,Acme,https://example.com/w,1e27,Estimate: x\n", "out of range"),
        ("huge_price_1e100", header + "Widget,1,Mechanical,Acme,https://example.com/w,1e100,Estimate: x\n", "out of range"),
        ("huge_price_1e400", header + "Widget,1,Mechanical,Acme,https://example.com/w,1e400,Estimate: x\n", "out of range"),
        ("neg_huge_price", header + "Widget,1,Mechanical,Acme,https://example.com/w,-1e100,Estimate: x\n", "out of range"),
        ("huge_line_total", header + "Widget,100,Mechanical,Acme,https://example.com/w,1e25,Estimate: x\n", "out of range"),
        ("price_29digits", header + f"Widget,1,Mechanical,Acme,https://example.com/w,{'9' * 29},Estimate: x\n", "out of range"),
        ("qty_29digits", header + f"Widget,1{'0' * 28},Mechanical,Acme,https://example.com/w,5.00,Estimate: x\n", "out of range"),
        ("exp_price_1e2", header + "Widget,1,Mechanical,Acme,https://example.com/w,1e2,Estimate: x\n", "out of range"),
        ("underscore_qty", header + "Widget,1_0,Mechanical,Acme,https://example.com/w,5.00,Estimate: x\n", "ASCII"),
        ("underscore_price", header + "Widget,1,Mechanical,Acme,https://example.com/w,1_0.00,Estimate: x\n", "ASCII"),
        ("unicode_price", header + "Widget,1,Mechanical,Acme,https://example.com/w,\u0661\u0660.\u0660\u0660,Estimate: x\n", "ASCII"),
        ("unicode_qty", header + "Widget,\u0661\u0660,Mechanical,Acme,https://example.com/w,5.00,Estimate: x\n", "ASCII"),
        ("subcent_price", header + "Widget,100,Mechanical,Acme,https://example.com/w,5.004,Estimate: x\n", "sub-cent"),
        ("alpha_qty", header + "Widget,abc,Mechanical,Acme,https://example.com/w,5.00,Estimate: x\n", "ASCII|not a number"),
        ("alpha_price", header + "Widget,1,Mechanical,Acme,https://example.com/w,abc,Estimate: x\n", "ASCII|not a number"),
        ("zero_qty", header + "Widget,0,Mechanical,Acme,https://example.com/w,5.00,Estimate: x\n", "positive"),
        ("neg_price", header + "Widget,1,Mechanical,Acme,https://example.com/w,-5.00,Estimate: x\n", "positive"),
        ("http_link", header + "Widget,1,Mechanical,Acme,http://example.com/w,5.00,Estimate: x\n", "https"),
        ("no_netloc", header + "Widget,1,Mechanical,Acme,https:///w,5.00,Estimate: x\n", "https"),
        ("empty_note", header + "Widget,1,Mechanical,Acme,https://example.com/w,5.00,   \n", "empty"),
        ("empty_csv", header, "no lines"),
        ("bad_header", "Wrong,Header\n1,2\n", "columns"),
    ]
    for label, text, match in bad_rows:
        p = tmp_path / f"{label}.csv"
        p.write_text(text)
        with pytest.raises(ValueError, match=match):
            T.load(p)

    # OPUS-R8-1: Line.total directly guards decimal.InvalidOperation -> ValueError
    huge_line = T.Line("Widget", 10**28, "Mechanical", "Acme", "https://example.com/w", Decimal("1.00"), "Estimate: x")
    with pytest.raises(ValueError, match="out of range"):
        _ = huge_line.total

    # CLI --csv happy path
    good = tmp_path / "good.csv"
    good.write_text(header + "Widget,2,Mechanical,Acme,https://example.com/w,12.50,Estimate: test\n")
    ok_csv = run_total("--csv", str(good), "--ceiling", "30.00")
    assert ok_csv.returncode == 0 and "TOTAL $25.00 USD" in ok_csv.stdout

    # CLI invalid --csv inputs must exit 2 (distinct from exit 1 = over ceiling) with zero traceback
    for label in ("huge_price_1e400", "price_29digits", "qty_29digits", "underscore_qty", "unicode_price"):
        res = run_total("--csv", str(tmp_path / f"{label}.csv"))
        assert res.returncode == 2, (label, res.returncode, res.stderr)
        assert "Traceback" not in res.stderr, (label, res.stderr)

    # CLI invalid --ceiling inputs must exit 2 via argparse with zero raw Python traceback
    for bad_c in ("abc", "NaN", "Infinity", "-5", "0", "100.005", "1e2", "1e26", "1e27", "1e100", "1e400", "\u0661\u0660\u0660", "1_000"):
        res = run_total("--ceiling", bad_c)
        assert res.returncode == 2, (bad_c, res.returncode, res.stderr)
        assert "Traceback" not in res.stderr, (bad_c, res.stderr)

