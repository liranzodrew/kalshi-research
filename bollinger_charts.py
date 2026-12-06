#!/usr/bin/env python3
"""
Save a few 15-minute windows of the Bollinger test for charting: 5 s mid candles, the bands, and every trade.

Picks windows from the most recent days so that each way a trade can end shows up (2 windows per exit by default).
Uses the same rules as bollinger.py (mid candles, checkpoint 2 minutes before close).

Run:  python bollinger_charts.py > bollinger_charts_out.txt 2>&1
Then: sed -n '/CHART DATA START/,/CHART DATA END/p' bollinger_charts_out.txt
"""

import argparse
import base64
import gzip
import json
import sys
import textwrap
from bisect import bisect_right
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze  # noqa: E402
import bollinger as B  # noqa: E402
from candles import make_candles  # noqa: E402
from fasttrades import iter_rows  # noqa: E402

WANT = ["upper band target", "initial stop", "breakeven stop", "middle band rejection",
        "checkpoint: winning, held to settlement", "checkpoint: losing, sold"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", default=str(HERE / "history"))
    ap.add_argument("--days", type=int, default=7, help="look only at the most recent N days")
    ap.add_argument("--per-exit", type=int, default=2)
    ap.add_argument("--checkpoint", type=int, default=120)
    args = ap.parse_args()
    cfg = B.SETTINGS
    bar = cfg["bar_s"]

    hist = Path(args.history)
    windows = {w["ticker"]: w for w in analyze.load_windows(hist / "kalshi")}
    days = sorted({datetime.fromtimestamp(w["close"], timezone.utc).strftime("%Y-%m-%d") for w in windows.values()})
    min_day = days[-args.days] if len(days) >= args.days else days[0]
    need = {r: args.per_exit for r in WANT}
    picked = []
    seen = 0

    for tk, rows in iter_rows(hist, min_day=min_day):
        w = windows.get(tk)
        if not w or not rows:
            continue
        day = datetime.fromtimestamp(w["close"], timezone.utc).strftime("%Y-%m-%d")
        if day < min_day:
            continue
        seen += 1
        yt = [r[0] for r in rows if r[1]]
        yp = [r[2] for r in rows if r[1]]
        nt = [r[0] for r in rows if not r[1]]
        npx = [r[2] for r in rows if not r[1]]
        o, c = w["open"], w["close"]
        qcache = {}

        def quote(t):
            if t in qcache:
                return qcache[t]
            a, b = bisect_right(yt, t) - 1, bisect_right(nt, t) - 1
            q = None
            if a >= 0 and b >= 0 and t - yt[a] <= cfg["stale_s"] and t - nt[b] <= cfg["stale_s"] and 0 < npx[b] < yp[a] < 1:
                q = (npx[b], yp[a])
            qcache[t] = q
            return q

        def mid_end(s):
            q = quote(s + 1)
            return None if q is None else (q[0] + q[1]) / 2

        def sec_mid(s):
            m = mid_end(s)
            return None if m is None else (m, m)

        mid_c, _ = make_candles(o, c, bar, mid_end, [])
        bands = B.bands_for(mid_c, cfg["band_n"], cfg["band_k"])
        outcome = 1.0 if w["yes"] else 0.0
        res = B.simulate(o, c, bar, mid_c, bands, sec_mid, quote, outcome, args.checkpoint, cfg["skip_first_s"], cfg["fee"])
        if not res:
            continue
        useful = [t["reason"] for t in res if need.get(t["reason"], 0) > 0]
        if not useful:
            continue
        for r in set(useful):
            need[r] -= 1
        r1 = lambda v: None if v is None else round(v * 100, 1)
        picked.append({
            "ticker": tk, "open": o, "close": c, "yes": bool(w["yes"]),
            "candles": [None if cd is None else [cd[0] - o, r1(cd[1]), r1(cd[2]), r1(cd[3]), r1(cd[4])] for cd in mid_c],
            "bands": [None if b is None else [r1(b[0]), r1(b[1]), r1(b[2])] for b in bands],
            "trades": [{"side": "YES" if t["d"] > 0 else "NO", "entry_s": t["t_e"] - o, "entry_c": r1(t["cost"]),
                        "exit_s": t["t_x"] - o, "exit_c": r1(t["x_val"]) if t["x_val"] is not None else None,
                        "reason": t["reason"], "pnl_c": r1(t["pnl"])} for t in res],
        })
        print(f"  picked {tk}: " + ", ".join(t["reason"] for t in res), flush=True)
        if all(v <= 0 for v in need.values()):
            break

    print(f"looked at {seen} windows, picked {len(picked)}")
    blob = json.dumps({"windows": picked}, separators=(",", ":"))
    packed = base64.b64encode(gzip.compress(blob.encode(), 9)).decode()
    print("----- CHART DATA START -----")
    print("\n".join(textwrap.wrap(packed, 100)))
    print("----- CHART DATA END -----")


if __name__ == "__main__":
    main()
