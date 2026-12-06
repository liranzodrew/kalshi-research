#!/usr/bin/env python3
"""Small helpers for reading the backfilled trade history one window at a time."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze  # noqa: E402


def floats(s):
    return [float(x) for x in str(s).split(",") if x.strip()]


def iter_trade_records(hist: Path):
    """Yield (ticker, trades) from the trades folder and from first-version window records."""
    seen = set()
    for folder in (hist / "kalshi_trades", hist / "kalshi"):
        for f in sorted(folder.glob("*.jsonl.gz")):
            for line in analyze.gz_lines(f):
                if folder.name == "kalshi" and b'"trades":' not in line:
                    continue
                rec = json.loads(line)
                tk = rec.get("ticker")
                if tk and tk not in seen and rec.get("trades") is not None:
                    seen.add(tk)
                    yield tk, rec["trades"]
