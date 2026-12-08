"""Total the glove1 bill of materials.

Usage: uv run python bom/total.py [--csv PATH] [--ceiling USD]

Reads bom/bom.csv (Part, Qty, Category, Supplier, Link, Unit Price, Note). Line totals are
Qty x Unit Price, computed here and never stored. Prints the lines, a subtotal per category
and the grand total, then the tracker and camera of bom/excluded.csv, which the brief keeps
outside the ceiling. Exits 1 if the total is over the ceiling: docs/spec.md sets USD 800.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).parent
BOM_CSV, EXCLUDED_CSV = HERE / "bom.csv", HERE / "excluded.csv"
COLUMNS = ("Part", "Qty", "Category", "Supplier", "Link", "Unit Price", "Note")
CEILING = Decimal("800.00")
CENT = Decimal("0.01")
QTY_RE = re.compile(r"^[0-9]{1,6}$", re.ASCII)
USD_RE = re.compile(r"^[0-9]{1,7}(?:\.[0-9]{1,2})?$", re.ASCII)


@dataclass(frozen=True)
class Line:
    part: str
    qty: int
    category: str
    supplier: str
    link: str
    unit_price: Decimal
    note: str

    @property
    def total(self) -> Decimal:
        try:
            return (self.unit_price * self.qty).quantize(CENT)
        except InvalidOperation as exc:
            raise ValueError(f"{self.part}: line total out of range for cent precision") from exc


def _parse_qty(raw: str) -> int:
    """Parse a positive integer quantity using strict ASCII digits (OPUS-R8-1)."""
    s = raw.strip()
    if not QTY_RE.fullmatch(s):
        if re.fullmatch(r"[0-9]{7,}", s, re.ASCII):
            raise ValueError(f"quantity out of range (expected 1-6 ASCII digits): {raw!r}")
        if re.fullmatch(r"-[0-9]+", s, re.ASCII):
            raise ValueError(f"quantity must be positive: {raw!r}")
        raise ValueError(f"quantity is not a valid ASCII integer: {raw!r}")
    qty = int(s)
    if qty <= 0:
        raise ValueError(f"quantity must be positive: {raw!r}")
    return qty


def _parse_usd_decimal(raw: str) -> Decimal:
    """Parse a positive finite ASCII USD amount with at most cent precision (DEEP-G1-M09, OPUS-R8-1)."""
    s = raw.strip()
    if not USD_RE.fullmatch(s):
        if re.fullmatch(r"[0-9]{1,7}\.[0-9]{3,}", s, re.ASCII):
            raise ValueError(f"USD amount has sub-cent precision: {raw!r}")
        if s.lower().lstrip("+-") in ("nan", "snan", "inf", "infinity"):
            raise ValueError(f"USD amount must be a finite number: {raw!r}")
        if (
            re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?[eE][+-]?[0-9]+", s, re.ASCII)
            or re.fullmatch(r"[+-]?[0-9]{8,}(?:\.[0-9]+)?", s, re.ASCII)
        ):
            raise ValueError(f"USD amount out of range (expected <= 7 integer digits, no exponent): {raw!r}")
        if re.fullmatch(r"-[0-9]{1,7}(?:\.[0-9]{1,2})?", s, re.ASCII):
            raise ValueError(f"USD amount must be positive: {raw!r}")
        raise ValueError(f"invalid ASCII USD amount: {raw!r}")
    try:
        val = Decimal(s)
        q = val.quantize(CENT)
    except InvalidOperation as exc:
        raise ValueError(f"USD amount out of range for cent precision: {raw!r}") from exc
    if not val.is_finite() or val <= 0:
        raise ValueError(f"USD amount must be finite and positive: {raw!r}")
    if val != q:
        raise ValueError(f"USD amount has sub-cent precision: {raw!r}")
    return q


def load(path: Path = BOM_CSV) -> list[Line]:
    """Parse and validate every row. Raises ValueError naming the bad line."""
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f"{path}: columns {reader.fieldnames} != {list(COLUMNS)}")
        lines = []
        for n, row in enumerate(reader, start=2):
            where = f"{path.name}:{n}"
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"{where}: expected {len(COLUMNS)} columns")
            try:
                qty = _parse_qty(row["Qty"])
                price = _parse_usd_decimal(row["Unit Price"])
            except ValueError as exc:
                raise ValueError(f"{where}: {exc}") from exc
            url = urlparse(row["Link"].strip())
            if url.scheme != "https" or not url.netloc:
                raise ValueError(f"{where}: needs an https link")
            try:
                (price * qty).quantize(CENT)
            except InvalidOperation as exc:
                raise ValueError(f"{where}: line total out of range for cent precision") from exc
            if not all(row[k].strip() for k in ("Part", "Category", "Supplier", "Note")):
                raise ValueError(f"{where}: empty part, category, supplier or note")
            lines.append(Line(row["Part"].strip(), qty, row["Category"].strip(), row["Supplier"].strip(),
                              row["Link"].strip(), price, row["Note"].strip()))  # fmt: skip
    if not lines:
        raise ValueError(f"{path}: no lines")
    return lines


def total(lines: list[Line]) -> Decimal:
    return sum((line.total for line in lines), Decimal("0.00"))


def _parse_usd(raw: str) -> Decimal:
    """Parse a positive finite ASCII USD amount with at most cent precision for CLI flags (DEEP-G1-M09, OPUS-R8-1)."""
    try:
        return _parse_usd_decimal(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", type=Path, default=BOM_CSV, help="BOM file (default: bom/bom.csv)")
    ap.add_argument("--ceiling", type=_parse_usd, default=CEILING, help="ceiling in USD (default: 800.00)")
    args = ap.parse_args(argv)
    try:
        lines = load(args.csv)
    except (ValueError, OSError) as exc:
        ap.error(str(exc))
    width = max(len(line.part) for line in lines)
    subtotal: dict[str, Decimal] = defaultdict(lambda: Decimal("0.00"))
    for line in lines:
        subtotal[line.category] += line.total
        print(f"{line.part:{width}s} {line.qty:>3d} x ${line.unit_price:>7} = ${line.total:>8}")
    print()
    for category, amount in sorted(subtotal.items()):
        print(f"{category:{width}s}       subtotal ${amount:>8}")
    grand = total(lines)
    ok = grand <= args.ceiling
    print(f"\nTOTAL ${grand} USD (ceiling ${args.ceiling}): {'within the ceiling' if ok else 'OVER THE CEILING'}")
    if EXCLUDED_CSV.exists():
        extra = load(EXCLUDED_CSV)
        print(f"Outside the ceiling (tracker and camera): ${total(extra)} USD")
        for line in extra:
            print(f"  {line.part} {line.qty} x ${line.unit_price}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
