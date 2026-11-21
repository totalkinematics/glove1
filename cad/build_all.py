"""Export every glove1 printable part to stl/.

Usage: uv run python cad/build_all.py [--out DIR]

Each part must be one valid solid and fit the print bed. Writes <out>/<part>.stl and
<out>/manifest.csv (print quantity, material, use, bounding box, volume, mass). Old STLs are
removed first, so a renamed part leaves nothing stale. Every dimension comes from
cad/parameters.py.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cadquery as cq  # noqa: E402

from cad import parameters as P  # noqa: E402
from cad import parts  # noqa: E402

DENSITY = {"PETG": P.PETG_DENSITY, "TPU": P.TPU_DENSITY}


def fits_bed(dims: tuple[float, float, float]) -> bool:
    return all(d <= b for d, b in zip(sorted(dims), sorted(P.PRINT_BED)))


def export_all(out: Path) -> list[dict[str, str]]:
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.stl"):
        old.unlink()
    manifest = []
    for name, (wp, qty, material, use) in parts.all_parts().items():
        shape = wp.val()
        n_solids = len(wp.solids().vals())
        if not shape.isValid() or n_solids != 1:
            raise RuntimeError(f"{name}: valid={shape.isValid()} solids={n_solids}")
        bb = shape.BoundingBox()
        dims = (bb.xlen, bb.ylen, bb.zlen)
        if not fits_bed(dims):
            raise RuntimeError(f"{name}: {dims} does not fit the {P.PRINT_BED} bed")
        cq.exporters.export(wp, str(out / f"{name}.stl"), tolerance=P.STL_TOLERANCE, angularTolerance=P.STL_ANGULAR_TOLERANCE)
        manifest.append({
            "part": name, "file": f"{name}.stl", "qty": str(qty), "material": material, "use": use,
            "bbox_x": f"{bb.xlen:.2f}", "bbox_y": f"{bb.ylen:.2f}", "bbox_z": f"{bb.zlen:.2f}",
            "volume_mm3": f"{shape.Volume():.0f}", "mass_g": f"{shape.Volume() * DENSITY[material]:.1f}",
        })  # fmt: skip
    with open(out / "manifest.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "stl", help="output folder (default: stl/)")
    args = ap.parse_args(argv)
    manifest = export_all(args.out)
    for row in manifest:
        print(f"{row['file']:24s} x{row['qty']} {row['material']:4s} {row['mass_g']:>6s} g  ({row['bbox_x']}, {row['bbox_y']}, {row['bbox_z']})")
    grams = sum(float(r["mass_g"]) * int(r["qty"]) for r in manifest)
    print(f"{len(manifest)} STL files, {sum(int(r['qty']) for r in manifest)} prints, {grams:.0f} g solid -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
