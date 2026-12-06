#!/usr/bin/env python3
"""
Bollinger reversal vs volume breakout on the KXBTC15M contract chart, with band-state tags to find a filter.

CANDLES: 5 s mid-price candles; volume = contracts traded in those 5 s. BANDS: 20 candles, 2 SD (as bollinger.py).

REVERSAL: exactly bollinger.py's rules (initial stop, middle-band rejection, band target, breakeven stop, checkpoint).

BREAKOUT, buy YES (buy NO is the mirror):
  the candle is green, closes above the highest high of the previous 10 candles, closes above the upper band,
  and its volume is higher than each of the previous 10 candles' volumes -> buy YES at the ask one second later.
  Stop: price touches the breakout candle's open        (version A)
        price touches the middle of its body            (version B, for comparison)
  Target: the first red candle after entry closes -> sell at the bid.
  No entries in the first 3 minutes of the window (both plays).
  Checkpoint (2 min left): winning side (mid >= 50c for YES) held to settlement, otherwise sold. No entries after it.
  One trade at a time per play. Every exit sells at the bid one second after the trigger, taker fee in and out.

BAND STATE at the signal candle, recorded for every trade:
  width in cents; squeeze level = where today's width ranks among the last 24 candles (2 min):
  narrowest third / middle third / widest third; widening or narrowing vs the previous candle.

Run:  python breakout.py > breakout_out.txt 2>&1 &
"""

import argparse
import base64
import gzip
import json
import sys
import textwrap
from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze  # noqa: E402
import bollinger as B  # noqa: E402
from candles import make_candles  # noqa: E402
from fasttrades import iter_rows  # noqa: E402
from markout import WAcc  # noqa: E402

SETTINGS = {"skip_first_s": 180, "n": 10, "squeeze_lookback": 24, "checkpoint": 120, "split": 0.6, "days": 0,
            "sample_windows": 10, "sample_days": 3}
EPS = B.EPS
PLAYS = ["reversal", "breakout, stop at open", "breakout, stop at mid-body"]
REASONS = B.REASONS + ["breakout stop", "next opposite candle"]


def breakout_signal(cds, vols, bands, i, n):
    cd, b = cds[i], bands[i]
    if cd is None or b is None or i < n:
        return 0
    prev = cds[i - n:i]
    if any(p is None for p in prev):
        return 0
    _, op, hi, lo, cl = cd
    pv = max(vols[i - n:i])
    if vols[i] <= pv:
        return 0
    if cl > op + EPS and cl > max(p[2] for p in prev) + EPS and cl > b[1] + EPS:
        return 1
    if cl < op - EPS and cl < min(p[3] for p in prev) - EPS and cl < b[2] - EPS:
        return -1
    return 0


def simulate_breakout(o, c, bar, cds, vols, bands, sec_px, quote, outcome, cp, skip_first, fee_mode, n, stop_mode):
    trades = []
    free_after = -1

    def exit_val(q, d):
        return q[0] if d > 0 else 1 - q[1]

    def first_quote(t):
        for tt in range(t, c + 1):
            q = quote(tt)
            if q is not None:
                return q
        return None

    for i in range(len(cds)):
        cd = cds[i]
        if cd is None or cd[0] <= free_after or cd[0] < o + skip_first or cd[0] >= c - cp:
            continue
        d = breakout_signal(cds, vols, bands, i, n)
        if not d:
            continue
        t_e = cd[0] + 1
        q0 = quote(t_e)
        if q0 is None:
            continue
        _, op, hi, lo, cl = cd
        stop_lvl = op if stop_mode == "open" else (op + cl) / 2
        cost = q0[1] if d > 0 else 1 - q0[0]
        fee0 = analyze.taker_fee(cost, fee_mode)
        m0 = (q0[0] + q0[1]) / 2
        reason = x_val = t_x = None
        best = worst = 0.0
        for s in range(t_e, c):
            q = quote(s + 1)
            if q is not None:
                mv = ((q[0] + q[1]) / 2 - m0) * d
                best, worst = max(best, mv), min(worst, mv)
            if s + 1 >= c - cp:
                m = None if q is None else (q[0] + q[1]) / 2
                if m is not None and ((m >= 0.5) if d > 0 else (m <= 0.5)):
                    reason, t_x = "checkpoint: winning, held to settlement", c
                else:
                    qx = first_quote(s + 2)
                    if qx is None:
                        reason, t_x = "no quote, settled", c
                    else:
                        reason, x_val, t_x = "checkpoint: losing, sold", exit_val(qx, d), s + 2
                break
            px = sec_px(s)
            if px is not None and ((d > 0 and px[1] <= stop_lvl + EPS) or (d < 0 and px[0] >= stop_lvl - EPS)):
                qx = first_quote(s + 2)
                if qx is not None:
                    reason, x_val, t_x = "breakout stop", exit_val(qx, d), s + 2
                    break
            j = (s - o) // bar
            if j > i and j < len(cds) and cds[j] is not None and s + 1 == cds[j][0]:
                _, jo, _, _, jc = cds[j]
                if (d > 0 and jc < jo - EPS) or (d < 0 and jc > jo + EPS):
                    qx = first_quote(s + 2)
                    if qx is not None:
                        reason, x_val, t_x = "next opposite candle", exit_val(qx, d), s + 2
                        break
        if reason is None:
            reason, t_x = "no quote, settled", c
        win_side = outcome if d > 0 else 1 - outcome
        pnl = (win_side - cost - fee0) if x_val is None else (x_val - cost - fee0 - analyze.taker_fee(x_val, fee_mode))
        q60 = quote(t_e + 60)
        alt60 = None if q60 is None else exit_val(q60, d) - cost - fee0 - analyze.taker_fee(exit_val(q60, d), fee_mode)
        trades.append({"d": d, "t_e": t_e, "t_x": t_x, "x_val": x_val, "cost": cost, "pnl": pnl, "reason": reason,
                       "hold": t_x - t_e, "alt60": alt60, "alt_settle": win_side - cost - fee0,
                       "best": best, "worst": worst, "i": i})
        free_after = t_x
    return trades


def band_state(bands, i, lookback):
    b = bands[i]
    if b is None:
        return None, None, None
    w = b[1] - b[2]
    ws = [x[1] - x[2] for x in bands[max(0, i - lookback + 1): i + 1] if x is not None]
    rank = sum(1 for x in ws if x < w - EPS) / max(1, len(ws) - 1) if len(ws) > 1 else 0.5
    sq = "narrowest third" if rank < 1 / 3 else "middle third" if rank < 2 / 3 else "widest third"
    pb = bands[i - 1] if i > 0 else None
    wid = None if pb is None else ("widening" if w > (pb[1] - pb[2]) + EPS else "narrowing or flat")
    wc = w * 100
    wb = ("width <2¢" if wc < 2 else "width 2-4¢" if wc < 4 else "width 4-8¢" if wc < 8 else "width 8¢+")
    return wb, sq, wid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", default=str(HERE / "history"))
    for k, v in SETTINGS.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    args = ap.parse_args()
    cfg = {k: getattr(args, k) for k in SETTINGS}
    bc = B.SETTINGS
    bar = bc["bar_s"]
    cp = cfg["checkpoint"]
    hist = Path(args.history)
    print("Loading windows ...", flush=True)
    windows = {w["ticker"]: w for w in analyze.load_windows(hist / "kalshi")}
    all_days = sorted({datetime.fromtimestamp(w["close"], timezone.utc).strftime("%Y-%m-%d") for w in windows.values()})
    min_day = all_days[-cfg["days"]] if cfg["days"] and cfg["days"] <= len(all_days) else ""
    sample_from = all_days[-cfg["sample_days"]] if len(all_days) >= cfg["sample_days"] else all_days[0]

    acc = defaultdict(WAcc)        # (play, dn, day, metric)
    wins = defaultdict(lambda: [0, 0])
    reasons = defaultdict(WAcc)    # (play, day, reason)
    brk = defaultdict(WAcc)        # (play, dim, bucket, day)
    daily = defaultdict(lambda: [0, 0.0])
    counts = defaultdict(int)
    sample = []
    used, used_days = 0, []

    print("Processing windows ...", flush=True)
    for tk, rows in iter_rows(hist, min_day=min_day):
        w = windows.get(tk)
        if not w or not rows:
            continue
        day = datetime.fromtimestamp(w["close"], timezone.utc).strftime("%Y-%m-%d")
        if day < min_day:
            continue
        yt = [r[0] for r in rows if r[1]]
        yp = [r[2] for r in rows if r[1]]
        nt = [r[0] for r in rows if not r[1]]
        npx = [r[2] for r in rows if not r[1]]
        all_t = [r[0] for r in rows]
        cum = [0.0]
        for r in rows:
            cum.append(cum[-1] + (r[3] if len(r) > 3 else 1.0))
        o, c = w["open"], w["close"]
        qcache = {}

        def quote(t):
            if t in qcache:
                return qcache[t]
            a, b = bisect_right(yt, t) - 1, bisect_right(nt, t) - 1
            q = None
            if a >= 0 and b >= 0 and t - yt[a] <= bc["stale_s"] and t - nt[b] <= bc["stale_s"] and 0 < npx[b] < yp[a] < 1:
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
        vols = []
        for start in range(o, c, bar):
            a, b = bisect_left(all_t, start), bisect_left(all_t, start + bar)
            vols.append(cum[b] - cum[a])
        bands = B.bands_for(mid_c, bc["band_n"], bc["band_k"])
        outcome = 1.0 if w["yes"] else 0.0
        used += 1
        used_days.append(day)

        res = {
            "reversal": B.simulate(o, c, bar, mid_c, bands, sec_mid, quote, outcome, cp, cfg["skip_first_s"], bc["fee"]),
            "breakout, stop at open": simulate_breakout(o, c, bar, mid_c, vols, bands, sec_mid, quote, outcome, cp,
                                                        cfg["skip_first_s"], bc["fee"], cfg["n"], "open"),
            "breakout, stop at mid-body": simulate_breakout(o, c, bar, mid_c, vols, bands, sec_mid, quote, outcome, cp,
                                                            cfg["skip_first_s"], bc["fee"], cfg["n"], "mid"),
        }
        for play, trs in res.items():
            for tr in trs:
                d = tr["d"]
                dname = "bull" if d > 0 else "bear"
                counts[(play, dname)] += 1
                i = tr.get("i", (tr["t_e"] - 1 - o) // bar - 1)
                wb, sq, wid = band_state(bands, i, cfg["squeeze_lookback"])
                minute = (tr["t_e"] - o) // 60 + 1
                mb = "minute 02-05" if minute <= 5 else "minute 06-10" if minute <= 10 else "minute 11-14"
                pb = min(int(tr["cost"] * 10), 9) * 10
                for dn in (dname, "both"):
                    base = (play, dn, day)
                    for m in ("pnl", "alt_settle", "best", "worst"):
                        acc[base + (m,)].add(tk, tr[m], 1.0)
                    acc[base + ("hold",)].add(tk, tr["hold"] / 100, 1.0)
                    if tr["alt60"] is not None:
                        acc[base + ("alt60",)].add(tk, tr["alt60"], 1.0)
                    wins[base][0] += tr["pnl"] > 0
                    wins[base][1] += 1
                reasons[(play, day, tr["reason"])].add(tk, tr["pnl"], 1.0)
                for dim, bkt in (("direction", dname), ("band width", wb), ("squeeze level", sq), ("widening", wid),
                                 ("band state", None if sq is None or wid is None else f"{sq}, {wid}"),
                                 ("minute", mb), ("price", f"price {pb:02d}-{pb + 10}¢"), ("exit", tr["reason"])):
                    if bkt is not None:
                        brk[(play, dim, bkt, day)].add(tk, tr["pnl"], 1.0)
                daily[(play, day)][0] += 1
                daily[(play, day)][1] += tr["pnl"]

        if day >= sample_from and len(sample) < cfg["sample_windows"] and res["breakout, stop at open"]:
            r1 = lambda v: None if v is None else round(v * 100, 1)
            sample.append({
                "ticker": tk, "open": o, "close": c, "yes": bool(w["yes"]),
                "candles": [None if cd is None else [cd[0] - o, r1(cd[1]), r1(cd[2]), r1(cd[3]), r1(cd[4]), round(v)]
                            for cd, v in zip(mid_c, vols)],
                "bands": [None if b is None else [r1(b[0]), r1(b[1]), r1(b[2])] for b in bands],
                "trades": [{"play": play, "side": "YES" if t["d"] > 0 else "NO", "entry_s": t["t_e"] - o,
                            "entry_c": r1(t["cost"]), "exit_s": t["t_x"] - o,
                            "exit_c": r1(t["x_val"]) if t["x_val"] is not None else None,
                            "reason": t["reason"], "pnl_c": r1(t["pnl"])}
                           for play in ("reversal", "breakout, stop at open") for t in res[play]],
            })
        if used % 250 == 0:
            print(f"  {used} windows", flush=True)

    if not used:
        raise SystemExit("No windows.")
    days = sorted(set(used_days))
    cut = days[min(int(len(days) * cfg["split"]), len(days) - 1)]
    HS = ("earlier", "later", "all")

    def halves(dd):
        return ("all", "earlier" if dd < cut else "later")

    A, R, Bk = defaultdict(WAcc), defaultdict(WAcc), defaultdict(WAcc)
    for k, a in acc.items():
        for h in halves(k[2]):
            A[k[:2] + (h,) + k[3:]].merge(a)
    for k, a in reasons.items():
        for h in halves(k[1]):
            R[(k[0], h, k[2])].merge(a)
    for k, a in brk.items():
        for h in halves(k[3]):
            Bk[k[:3] + (h,)].merge(a)
    Wn = defaultdict(lambda: [0, 0])
    for k, (a, b) in wins.items():
        for h in halves(k[2]):
            Wn[k[:2] + (h,)][0] += a
            Wn[k[:2] + (h,)][1] += b

    def res_(a):
        n, mean, t = (a or WAcc()).result()
        return [round(n), None if mean != mean else round(mean * 100, 2), None if t != t else round(t, 1)]

    def cell(a):
        n, mean, t = res_(a)
        return f"{n:>7,} {'' if mean is None else f'{mean:+.2f}¢':>8} {'' if t is None else f'{t:+.1f}':>6}"

    print("\n=== DATA ===")
    print("settings: " + "  ".join(f"{k}={v}" for k, v in cfg.items()))
    print(f"windows: {used:,} ({days[0]} to {days[-1]}); earlier = before {cut}, later = from {cut} on")
    out = {"meta": {"windows": used, "first_day": days[0], "last_day": days[-1], "split_day": cut, "settings": cfg},
           "groups": {}, "reasons": {}, "breakdowns": {}, "daily": {}, "sample": sample}
    for play in PLAYS:
        print(f"\n######## {play.upper()} ########")
        for dn in ("bull", "bear", "both"):
            base = (play, dn)
            n_sig = counts.get(base, sum(counts.get((play, x), 0) for x in ("bull", "bear")))
            print(f"-- {dn}: {n_sig:,} trades --")
            for m, lab in (("pnl", "P&L, rule exits"), ("alt60", "same entries, out at 60 s"),
                           ("alt_settle", "same entries, held to settle")):
                print(f"{lab:>30} {cell(A.get(base + ('earlier', m))):>23}   {cell(A.get(base + ('later', m))):>23}")
            we, wl = Wn.get(base + ("earlier",), [0, 0]), Wn.get(base + ("later",), [0, 0])
            print(f"{'win rate':>30} {(we[0] / we[1] if we[1] else 0):>23.0%}   {(wl[0] / wl[1] if wl[1] else 0):>23.0%}")
            out["groups"][f"{play}|{dn}"] = {
                "trades": n_sig,
                **{m: {h: res_(A.get(base + (h, m))) for h in HS} for m in ("pnl", "alt60", "alt_settle", "best", "worst", "hold")},
                "win": {h: (Wn[base + (h,)][0] / Wn[base + (h,)][1] if Wn[base + (h,)][1] else None) for h in HS},
            }
        out["reasons"][play] = {r: {h: res_(R.get((play, h, r))) for h in HS} for r in REASONS if R.get((play, "all", r))}
        for r, v in out["reasons"][play].items():
            print(f"{'exit: ' + r:>46} {cell(R.get((play, 'earlier', r))):>23}   {cell(R.get((play, 'later', r))):>23}")
        bd = {}
        for dim in ("band state", "squeeze level", "widening", "band width", "direction", "minute", "price", "exit"):
            bd[dim] = {}
            for bkt in sorted({k[2] for k in Bk if k[0] == play and k[1] == dim}):
                bd[dim][bkt] = {h: res_(Bk.get((play, dim, bkt, h))) for h in HS}
                print(f"{dim + ': ' + bkt:>60} {cell(Bk.get((play, dim, bkt, 'earlier'))):>23}   "
                      f"{cell(Bk.get((play, dim, bkt, 'later'))):>23}")
        out["breakdowns"][play] = bd
        out["daily"][play] = [[dd, daily[(play, dd)][0], round(daily[(play, dd)][1] * 100, 2)] for dd in days]

    blob = json.dumps(out, separators=(",", ":"))
    (HERE / "breakout_results.json").write_text(blob)
    packed = base64.b64encode(gzip.compress(blob.encode(), 9)).decode()
    print(f"\nsample windows saved: {len(sample)}")
    print("----- CHART DATA START -----")
    print("\n".join(textwrap.wrap(packed, 100)))
    print("----- CHART DATA END -----")


if __name__ == "__main__":
    main()
