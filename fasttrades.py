#!/usr/bin/env python3
"""
Fast trade history.

The backfill stores each 15-minute window as one big JSON record (~37,000 trades), which is slow to read:
every test spent most of its time unzipping and parsing text. This converts it once into a compact binary
store, one file per day, with just what the tests use for each trade: time, taker side, YES price, size.

  history/trades_fast/<YYYY-MM-DD>.tfb     (day = the window's close day, UTC)

Convert (one time, ~30 min; safe to stop and rerun; only adds windows it doesn't have yet):
  python fasttrades.py convert > fasttrades_out.txt 2>&1 &
Check it matches the original on a sample of windows:
  python fasttrades.py check

Tests read it with iter_rows(); if the store isn't there they fall back to the slow original.
"""

import argparse
import json
import os
import struct
import sys
import time
import zlib
from array import array
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze  # noqa: E402

MAGIC = b"TFB1"
HEAD = struct.Struct("<IIIII")      # n trades, then the compressed length of each of the 4 arrays


def _day(ts):
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d")


def parse_trades(trades):
    """JSON trade dicts -> sorted list of (unix s, is_yes_taker, yes_price, size)."""
    rows = []
    for tr in trades:
        side = tr.get("taker_outcome_side") or tr.get("taker_side")
        px = analyze.num(tr.get("yes_price_dollars"))
        ct = tr.get("created_time")
        if side not in ("yes", "no") or not ct or px is None:
            continue
        n = analyze.num(tr.get("count_fp")) or analyze.num(tr.get("count")) or 0.0
        rows.append((datetime.fromisoformat(ct.replace("Z", "+00:00")).timestamp(), side == "yes", px, n))
    rows.sort()
    return rows


def _encode(tk, rows):
    t = array("q", (round(r[0] * 1000) for r in rows))
    s = array("B", (1 if r[1] else 0 for r in rows))
    p = array("H", (round(r[2] * 10000) for r in rows))
    n = array("f", (r[3] for r in rows))
    if sys.byteorder != "little":
        for a in (t, p, n):
            a.byteswap()
    blobs = [zlib.compress(a.tobytes(), 3) for a in (t, s, p, n)]
    tkb = tk.encode()
    return struct.pack("<H", len(tkb)) + tkb + HEAD.pack(len(rows), *map(len, blobs)) + b"".join(blobs)


def _scan(path):
    """-> (tickers in the file, byte offset where the last complete record ends)."""
    tks, end = [], 0
    size = path.stat().st_size
    with open(path, "rb") as f:
        if f.read(4) != MAGIC:
            return tks, 0
        end = 4
        while True:
            h = f.read(2)
            if len(h) < 2:
                break
            (L,) = struct.unpack("<H", h)
            tk = f.read(L)
            hb = f.read(HEAD.size)
            if len(tk) < L or len(hb) < HEAD.size:
                break
            n, *lens = HEAD.unpack(hb)
            nxt = f.tell() + sum(lens)
            if nxt > size:
                break
            f.seek(nxt)
            tks.append(tk.decode())
            end = nxt
    return tks, end


def _records(path, decode=True, only=None):
    """Yield (ticker, rows or None) from one day file. Stops quietly at a cut-off end."""
    with open(path, "rb") as f:
        if f.read(4) != MAGIC:
            return
        while True:
            h = f.read(2)
            if len(h) < 2:
                return
            (L,) = struct.unpack("<H", h)
            tk = f.read(L).decode()
            hb = f.read(HEAD.size)
            if len(hb) < HEAD.size:
                return
            n, *lens = HEAD.unpack(hb)
            if not decode or (only is not None and tk not in only):
                f.seek(sum(lens), 1)
                if not decode:
                    yield tk, None
                continue
            raw = f.read(sum(lens))
            if len(raw) < sum(lens):
                return
            out, pos = [], 0
            for code, ln in zip("qBHf", lens):
                a = array(code)
                a.frombytes(zlib.decompress(raw[pos:pos + ln]))
                if sys.byteorder != "little" and code in "qHf":
                    a.byteswap()
                out.append(a)
                pos += ln
            t, s, p, q = out
            yield tk, [(t[i] / 1000.0, s[i] == 1, p[i] / 10000.0, q[i]) for i in range(n)]


def fast_dir(hist):
    return Path(hist) / "trades_fast"


def have_fast(hist):
    d = fast_dir(hist)
    return d.is_dir() and any(d.glob("*.tfb"))


def iter_rows(hist, min_day="", max_day="9999"):
    """Yield (ticker, rows) with rows = sorted [(unix s, is_yes_taker, yes_price, size)].
    Uses the fast store if it exists (only reading days in range), else the original JSON history."""
    hist = Path(hist)
    if have_fast(hist):
        for f in sorted(fast_dir(hist).glob("*.tfb")):
            if min_day <= f.stem <= max_day:
                yield from _records(f)
        return
    from flow import iter_trade_records
    for tk, trades in iter_trade_records(hist):
        if trades:
            yield tk, parse_trades(trades)


def convert(hist):
    from flow import iter_trade_records
    hist = Path(hist)
    d = fast_dir(hist)
    d.mkdir(exist_ok=True)
    have = set()
    for f in d.glob("*.tfb"):
        tks, end = _scan(f)
        if end < f.stat().st_size:          # a run was stopped mid-write: drop the partial record
            with open(f, "r+b") as fh:
                fh.truncate(end)
            print(f"  trimmed an unfinished record from {f.name}", flush=True)
        have.update(tks)
    print(f"already converted: {len(have):,} windows", flush=True)
    close_day = {w["ticker"]: _day(w["close"]) for w in analyze.load_windows(hist / "kalshi")}
    files = {}
    done = skipped = trades_n = 0
    t0 = time.time()
    try:
        for tk, trades in iter_trade_records(hist):
            if tk in have or not trades:
                skipped += 1
                continue
            rows = parse_trades(trades)
            if not rows:
                continue
            day = close_day.get(tk) or _day(rows[-1][0])
            fh = files.get(day)
            if fh is None:
                p = d / f"{day}.tfb"
                fh = open(p, "ab")
                if fh.tell() == 0:
                    fh.write(MAGIC)
                files[day] = fh
            fh.write(_encode(tk, rows))
            have.add(tk)
            done += 1
            trades_n += len(rows)
            if done % 250 == 0:
                print(f"  {done:,} windows converted ({trades_n:,} trades), {time.time() - t0:.0f} s", flush=True)
    finally:
        for fh in files.values():
            fh.flush()
            os.fsync(fh.fileno())
            fh.close()
    size = sum(f.stat().st_size for f in d.glob("*.tfb")) / 1e9
    print(f"done: {done:,} new windows ({trades_n:,} trades), {skipped:,} already there; store is {size:.2f} GB", flush=True)


def check(hist, sample=40):
    """Compare the fast store with the original JSON on a sample of windows."""
    from flow import iter_trade_records
    hist = Path(hist)
    where = {}
    for f in sorted(fast_dir(hist).glob("*.tfb")):
        for tk in _scan(f)[0]:
            where[tk] = f
    print(f"fast store holds {len(where):,} windows", flush=True)
    slow = {}
    for tk, trades in iter_trade_records(hist):
        if tk in where:
            slow[tk] = parse_trades(trades)
            if len(slow) >= sample:
                break
    fast = {}
    for f in {where[tk] for tk in slow}:
        for tk, rows in _records(f, only=set(slow)):
            fast[tk] = rows
    ok = bad = 0
    for tk, a in slow.items():
        b = fast.get(tk, [])
        same = len(a) == len(b) and all(abs(x[0] - y[0]) < 0.0011 and x[1] == y[1] and abs(x[2] - y[2]) < 1e-4
                                        and abs(x[3] - y[3]) < 1e-3 * max(1, x[3]) for x, y in zip(a, b))
        ok += same
        bad += not same
        if not same:
            print(f"  MISMATCH {tk}: {len(a)} vs {len(b)} trades")
    print(f"checked {ok + bad} windows: {ok} match, {bad} differ")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["convert", "check"])
    ap.add_argument("--history", default=str(HERE / "history"))
    a = ap.parse_args()
    convert(a.history) if a.cmd == "convert" else check(a.history)
