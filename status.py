#!/usr/bin/env python3
"""
Quick health check for the recorder's data.

    python status.py            # overview of every stream
    python status.py --events   # also print the last 15 events (gaps, errors, summaries)
"""

import json
import os
import sys
import time
import zlib
from pathlib import Path

DATA_DIR = Path(os.environ.get("DATA_DIR", str(Path(__file__).with_name("data"))))
STREAMS = ["brti", "kalshi", "coinbase", "markets", "results", "events"]


def read_lines(path: Path):
    """Read a .jsonl.gz file, tolerating a file that is still being written."""
    raw = path.read_bytes()
    out = b""
    while raw:
        d = zlib.decompressobj(16 + zlib.MAX_WBITS)
        try:
            out += d.decompress(raw)
        except zlib.error:
            break
        raw = d.unused_data
        if not d.eof:
            break
    # Files written before the newline fix hold each record as '{...<raw>\n}\n'; rejoin them.
    out = out.replace(b"\n}\n", b"}\n")
    lines = out.split(b"\n")
    if out and not out.endswith(b"\n"):
        lines = lines[:-1]          # drop a partially flushed last line
    return [l for l in lines if l]


def fmt_age(seconds: float) -> str:
    if seconds < 120:
        return f"{seconds:.0f}s ago"
    if seconds < 7200:
        return f"{seconds / 60:.0f}m ago"
    return f"{seconds / 3600:.1f}h ago"


def main():
    if not DATA_DIR.exists():
        print(f"No data yet at {DATA_DIR}")
        return
    now = time.time()
    print(f"Data folder: {DATA_DIR}\n")
    print(f"{'stream':<10}{'files':>7}{'size MB':>10}   last write   newest file")
    for s in STREAMS:
        files = sorted((DATA_DIR / s).glob("*/*.jsonl.gz"))
        if not files:
            print(f"{s:<10}{0:>7}{0:>10.1f}   -            (none)")
            continue
        size = sum(f.stat().st_size for f in files) / 1e6
        newest = files[-1]
        age = fmt_age(now - newest.stat().st_mtime)
        print(f"{s:<10}{len(files):>7}{size:>10.1f}   {age:<12} {newest.relative_to(DATA_DIR)}")

    ev_files = sorted((DATA_DIR / "events").glob("*/*.jsonl.gz"))
    if ev_files:
        lines = read_lines(ev_files[-1])
        kinds = {}
        for l in lines:
            try:
                k = json.loads(l).get("event")
            except ValueError:
                continue
            if k is None:
                continue
            kinds[k] = kinds.get(k, 0) + 1
        problems = {k: v for k, v in kinds.items()
                    if any(x in k for x in ("gap", "error", "disconnected", "closed"))}
        print(f"\nThis hour's events: {sum(kinds.values())} total")
        print("Problems this hour:", problems if problems else "none")

        if "--events" in sys.argv:
            print("\nLast 15 events:")
            for l in lines[-15:]:
                print(" ", l.decode()[:240])

    brti_files = sorted((DATA_DIR / "brti").glob("*/*.jsonl.gz"))
    if brti_files:
        lines = read_lines(brti_files[-1])
        bad = 0
        for l in reversed(lines):          # newest line that parses cleanly
            try:
                msg = json.loads(l).get("d", {}).get("msg", {})
                print(f"\nLatest BRTI 60s average: {msg.get('avg_60s_data', {}).get('value')}")
                break
            except ValueError:
                bad += 1
        if bad:
            print(f"(skipped {bad} unfinished line(s) at the end of {brti_files[-1].name}; "
                  "normal while the hour's file is still being written)")


if __name__ == "__main__":
    main()
