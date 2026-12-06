#!/usr/bin/env python3
"""
Bollinger band reversal test on the KXBTC15M contract chart.

CANDLES: 5 s, built two ways (mid price and last trade), as in candles.py.
BANDS:   middle = average close of the last 20 candles; upper/lower = middle +/- 2 standard deviations.
         Each 15-minute window starts fresh (first bands after 20 candles).

ENTRY, buy YES (buy NO is the mirror image):
  previous candle is red and its low is below the lower band (wick or close),
  current candle is green, closes above the lower band,
  and closes above the middle of the previous candle's body.
  -> buy YES at the ask one second after the candle closes. One trade at a time.

EXITS, buy YES (whichever comes first):
  1. before any close above the middle band: a candle's high reaches the middle band but it closes below it
     -> sell at the bid.
  2. once a candle has closed above the middle band (the entry candle counts):
     target = the price touches the upper band -> sell at the bid;
     breakeven stop = once the bid has been above the price paid, sell if the bid falls back to it.
  Initial stop (the whole trade): price touches the signal's red candle's low
  (buy NO: touches the signal's green candle's high) -> sell at the bid. Checked every second.
  Checkpoint (2 min left; also run at 1 min): still open and on the winning side
  (mid >= 50c for YES, <= 50c for NO) -> hold to settlement; otherwise sell at the bid.
  No new entries after the checkpoint.

Every exit executes at the quote one second after the trigger, as a taker, with Kalshi's taker fee.

MEASURED: P&L per trade after fees, win rate, how trades exit, holding time, the same entries with plain
exits (in and out at 60 s, held to settlement) for comparison, breakdowns, and daily P&L.
Earlier vs later periods; t-values clustered by window.

Run:  python bollinger.py > bollinger_out.txt 2>&1 &
"""

import argparse
import json
import math
import sys
from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze  # noqa: E402
from candles import make_candles  # noqa: E402
from fasttrades import iter_rows  # noqa: E402
from markout import WAcc  # noqa: E402

SETTINGS = {
    "bar_s": 5,
    "band_n": 20, "band_k": 2.0,
    "skip_first_s": 60,
    "checkpoints": "120,60",      # seconds before close; the first is the main one
    "stale_s": 5.0,
    "days": 0, "split": 0.6, "fee": "exact",
    "vol_short": 15, "vol_long": 60, "vol_combine": "max", "vol_sample_s": 5,
}
EPS = 1e-9
REASONS = ["initial stop", "middle band rejection", "upper band target", "breakeven stop",
           "checkpoint: losing, sold", "checkpoint: winning, held to settlement", "no quote, settled"]


def bands_for(cds, n, k):
    """Band (mid, upper, lower) at each candle's close, from the last n available closes (None until n)."""
    out, closes = [], []
    for cd in cds:
        if cd is not None:
            closes.append(cd[4])
            if len(closes) > n:
                closes.pop(0)
        if cd is None or len(closes) < n:
            out.append(None)
            continue
        m = sum(closes) / n
        sd = math.sqrt(sum((x - m) ** 2 for x in closes) / n)
        out.append((m, m + k * sd, m - k * sd))
    return out


def entry_signal(prev, cd, b_prev, b):
    """+1 buy YES, -1 buy NO, 0 nothing."""
    if prev is None or cd is None or b_prev is None or b is None:
        return 0
    _, po, ph, pl, pc = prev
    _, op, hi, lo, cl = cd
    pmid = (po + pc) / 2
    if pc < po - EPS and pl < b_prev[2] - EPS and cl > op + EPS and cl > b[2] + EPS and cl > pmid + EPS:
        return 1
    if pc > po + EPS and ph > b_prev[1] + EPS and cl < op - EPS and cl < b[1] - EPS and cl < pmid - EPS:
        return -1
    return 0


def simulate(o, c, bar, cds, bands, sec_px, quote, outcome, cp, skip_first, fee_mode):
    """Run the rules through one window. Returns a list of trade dicts."""
    trades = []
    n = len(cds)
    i = 1
    free_after = -1     # next entry needs a candle closing after this time

    def exit_val(q, d):
        return q[0] if d > 0 else 1 - q[1]

    def first_quote(t):
        for tt in range(t, c + 1):
            q = quote(tt)
            if q is not None:
                return q
        return None

    while i < n:
        cd = cds[i]
        if cd is None or cd[0] <= free_after:
            i += 1
            continue
        t_close = cd[0]
        if t_close < o + skip_first or t_close >= c - cp:
            i += 1
            continue
        d = entry_signal(cds[i - 1], cd, bands[i - 1], bands[i])
        if not d:
            i += 1
            continue
        t_e = t_close + 1
        q0 = quote(t_e)
        if q0 is None:
            i += 1
            continue
        cost = q0[1] if d > 0 else 1 - q0[0]
        fee0 = analyze.taker_fee(cost, fee_mode)
        m0 = (q0[0] + q0[1]) / 2
        b = bands[i]
        stop_lvl = cds[i - 1][3] if d > 0 else cds[i - 1][2]
        past_mid = (cd[4] > b[0] + EPS) if d > 0 else (cd[4] < b[0] - EPS)
        reached = False
        reason, x_val, t_x = None, None, None
        best = worst = 0.0
        for s in range(t_e, c):
            q = quote(s + 1)                  # state at the end of second s
            if q is not None:
                mv = ((q[0] + q[1]) / 2 - m0) * d
                best, worst = max(best, mv), min(worst, mv)
            # checkpoint
            if s + 1 >= c - cp:
                m = None if q is None else (q[0] + q[1]) / 2
                right = m is not None and ((m >= 0.5) if d > 0 else (m <= 0.5))
                if right:
                    reason, t_x = "checkpoint: winning, held to settlement", c
                else:
                    qx = first_quote(s + 2)
                    if qx is None:
                        reason, t_x = "no quote, settled", c
                    else:
                        reason, x_val, t_x = "checkpoint: losing, sold", exit_val(qx, d), s + 2
                break
            j = (s - o) // bar
            # target: touch of the far band (band as of the last closed candle)
            if past_mid and j >= 1 and bands[j - 1] is not None:
                px = sec_px(s)
                if px is not None:
                    hi_s, lo_s = px
                    bm, bu, bl = bands[j - 1]
                    if bu > bm + EPS and ((d > 0 and hi_s >= bu - EPS) or (d < 0 and lo_s <= bl + EPS)):
                        qx = first_quote(s + 2)
                        if qx is not None:
                            reason, x_val, t_x = "upper band target", exit_val(qx, d), s + 2
                            break
            # initial stop: a touch of the signal candle's low (YES) / high (NO)
            px0 = sec_px(s)
            if px0 is not None and ((d > 0 and px0[1] <= stop_lvl + EPS) or (d < 0 and px0[0] >= stop_lvl - EPS)):
                qx = first_quote(s + 2)
                if qx is not None:
                    reason, x_val, t_x = "initial stop", exit_val(qx, d), s + 2
                    break
            # breakeven stop
            if q is not None:
                v = exit_val(q, d)
                if v > cost + EPS:
                    reached = True
                elif past_mid and reached and v <= cost + EPS:
                    qx = first_quote(s + 2)
                    if qx is not None:
                        reason, x_val, t_x = "breakeven stop", exit_val(qx, d), s + 2
                        break
            # candle close checks
            if j < n and cds[j] is not None and s + 1 == cds[j][0] and j > i:
                _, op, hi, lo, cl = cds[j]
                if bands[j] is None:
                    continue
                mid_b = bands[j][0]
                if not past_mid:
                    if d > 0 and hi >= mid_b - EPS and cl < mid_b - EPS or d < 0 and lo <= mid_b + EPS and cl > mid_b + EPS:
                        qx = first_quote(s + 2)
                        if qx is not None:
                            reason, x_val, t_x = "middle band rejection", exit_val(qx, d), s + 2
                            break
                    elif (d > 0 and cl > mid_b + EPS) or (d < 0 and cl < mid_b - EPS):
                        past_mid = True
        if reason is None:
            reason, t_x = "no quote, settled", c
        win_side = outcome if d > 0 else 1 - outcome
        if x_val is None:
            pnl = win_side - cost - fee0
        else:
            pnl = x_val - cost - fee0 - analyze.taker_fee(x_val, fee_mode)
        # same entry, plain exits
        q60 = quote(t_e + 60)
        alt60 = None if q60 is None else exit_val(q60, d) - cost - fee0 - analyze.taker_fee(exit_val(q60, d), fee_mode)
        trades.append({"d": d, "t_e": t_e, "t_x": t_x, "x_val": x_val, "cost": cost, "pnl": pnl, "reason": reason,
                       "hold": t_x - t_e,
                       "alt60": alt60, "alt_settle": win_side - cost - fee0, "best": best, "worst": worst,
                       "width": b[1] - b[2]})
        free_after = t_x
        i += 1
    return trades


def main():
    ap = argparse.ArgumentParser(description="Bollinger band reversal test. See the top of the file.")
    ap.add_argument("--history", default=str(HERE / "history"))
    ap.add_argument("--json", default=str(HERE / "bollinger_results.json"))
    for k, v in SETTINGS.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    args = ap.parse_args()
    cfg = {k: getattr(args, k) for k in SETTINGS}
    bar = cfg["bar_s"]
    cps = [int(x) for x in cfg["checkpoints"].split(",") if x.strip()]
    vcfg = {**analyze.SETTINGS, **{k: cfg[k] for k in ("vol_short", "vol_long", "vol_combine", "vol_sample_s")}}

    hist = Path(args.history)
    print("Loading windows ...", flush=True)
    windows = {w["ticker"]: w for w in analyze.load_windows(hist / "kalshi")}
    all_days = sorted({datetime.fromtimestamp(w["close"], timezone.utc).strftime("%Y-%m-%d") for w in windows.values()})
    min_day = all_days[-cfg["days"]] if cfg["days"] and cfg["days"] <= len(all_days) else ""
    print("Loading BRTI history ...", flush=True)
    brti = analyze.Brti(hist / "brti")

    acc = defaultdict(WAcc)          # (ct, cp, dn, day, metric) -> value
    wins = defaultdict(lambda: [0, 0])
    reasons = defaultdict(WAcc)      # (ct, cp, dn, day, reason) -> pnl
    brk = defaultdict(WAcc)          # (ct, cp, dim, bucket, day) -> pnl
    daily = defaultdict(lambda: [0, 0.0])   # (ct, cp, day) -> [trades, pnl sum]
    counts = defaultdict(int)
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
        all_p = [r[2] for r in rows]
        o, c = w["open"], w["close"]
        stale = cfg["stale_s"]
        qcache = {}

        def quote(t):
            if t in qcache:
                return qcache[t]
            a, b = bisect_right(yt, t) - 1, bisect_right(nt, t) - 1
            q = None
            if a >= 0 and b >= 0 and t - yt[a] <= stale and t - nt[b] <= stale and 0 < npx[b] < yp[a] < 1:
                q = (npx[b], yp[a])
            qcache[t] = q
            return q

        def mid_end(s):
            q = quote(s + 1)
            return None if q is None else (q[0] + q[1]) / 2

        def sec_mid(s):
            m = mid_end(s)
            return None if m is None else (m, m)

        def sec_trade(s):
            a, b = bisect_left(all_t, s), bisect_left(all_t, s + 1)
            if a >= b:
                return None
            ps = all_p[a:b]
            return (max(ps), min(ps))

        mid_c, trd_c = make_candles(o, c, bar, mid_end, [(r[0], r[2]) for r in rows])
        used += 1
        used_days.append(day)
        outcome = 1.0 if w["yes"] else 0.0

        for ct, cds, secf in (("mid", mid_c, sec_mid), ("trade", trd_c, sec_trade)):
            bands = bands_for(cds, cfg["band_n"], cfg["band_k"])
            for cp in cps:
                for tr in simulate(o, c, bar, cds, bands, secf, quote, outcome, cp, cfg["skip_first_s"], cfg["fee"]):
                    d = tr["d"]
                    dname = "bull" if d > 0 else "bear"
                    counts[(ct, cp, dname)] += 1
                    t_e = tr["t_e"]
                    minute = (t_e - o) // 60 + 1
                    mb = "minute 02-05" if minute <= 5 else "minute 06-10" if minute <= 10 else "minute 11-14"
                    pb = min(int(tr["cost"] * 10), 9) * 10
                    pbucket = f"price {pb:02d}-{pb + 10}¢"
                    wc = tr["width"] * 100
                    wb = ("band width <2¢" if wc < 2 else "band width 2-4¢" if wc < 4
                          else "band width 4-8¢" if wc < 8 else "band width 8¢+")
                    dist = "unknown"
                    s0 = brti.at(int(t_e)) if brti else None
                    vol, _ = analyze.combined_vol(None, int(t_e), vcfg, brti) if brti else (None, None)
                    if s0 is not None and vol is not None:
                        z = (s0 - w["target"]) / analyze.settle_sd(s0, (c - t_e) / 60, vol, 0.0) * d
                        dist = ("target far against you (z<-1)" if z < -1 else "target near (|z|<=1)" if z <= 1
                                else "target far in your favour (z>1)")
                    for dn in (dname, "both"):
                        base = (ct, cp, dn, day)
                        acc[base + ("pnl",)].add(tk, tr["pnl"], 1.0)
                        acc[base + ("hold",)].add(tk, tr["hold"] / 100, 1.0)   # stored /100 so res() gives seconds
                        acc[base + ("best",)].add(tk, tr["best"], 1.0)
                        acc[base + ("worst",)].add(tk, tr["worst"], 1.0)
                        acc[base + ("alt_settle",)].add(tk, tr["alt_settle"], 1.0)
                        if tr["alt60"] is not None:
                            acc[base + ("alt60",)].add(tk, tr["alt60"], 1.0)
                        wins[base][0] += tr["pnl"] > 0
                        wins[base][1] += 1
                        reasons[base + (tr["reason"],)].add(tk, tr["pnl"], 1.0)
                    for dim, bkt in (("direction", dname), ("minute", mb), ("price", pbucket),
                                     ("band width", wb), ("distance to target", dist), ("exit", tr["reason"])):
                        brk[(ct, cp, dim, bkt, day)].add(tk, tr["pnl"], 1.0)
                    daily[(ct, cp, day)][0] += 1
                    daily[(ct, cp, day)][1] += tr["pnl"]
        if used % 250 == 0:
            print(f"  {used} windows", flush=True)

    if not used:
        raise SystemExit("No windows with trades yet.")
    days = sorted(set(used_days))
    cut = days[min(int(len(days) * cfg["split"]), len(days) - 1)]

    def halves(day):
        return ("all", "earlier" if day < cut else "later")

    A, R, B = defaultdict(WAcc), defaultdict(WAcc), defaultdict(WAcc)
    for k, a in acc.items():
        for h in halves(k[3]):
            A[k[:3] + (h,) + k[4:]].merge(a)
    for k, a in reasons.items():
        for h in halves(k[3]):
            R[k[:3] + (h,) + k[4:]].merge(a)
    for k, a in brk.items():
        for h in halves(k[4]):
            B[k[:4] + (h,)].merge(a)
    Wn = defaultdict(lambda: [0, 0])
    for k, (a, b) in wins.items():
        for h in halves(k[3]):
            Wn[k[:3] + (h,)][0] += a
            Wn[k[:3] + (h,)][1] += b

    def res(a):
        n, mean, t = (a or WAcc()).result()
        return [round(n), None if mean != mean else round(mean * 100, 2), None if t != t else round(t, 1)]

    def cell(a):
        n, mean, t = res(a)
        return f"{n:>7,} {'' if mean is None else f'{mean:+.2f}¢':>8} {'' if t is None else f'{t:+.1f}':>6}"

    HS = ("earlier", "later", "all")
    print("\n=== DATA ===")
    print("settings: " + "  ".join(f"{k}={v}" for k, v in cfg.items()))
    print(f"windows: {used:,} ({days[0]} to {days[-1]}); earlier = before {cut}, later = from {cut} on")
    print("Cents per contract after taker fees. t clustered by window.")
    summary = {"meta": {"windows": used, "first_day": days[0], "last_day": days[-1], "split_day": cut,
                        "settings": cfg, "checkpoints": cps, "reasons": REASONS},
               "groups": {}, "breakdowns": {}, "daily": {}}
    for ct in ("mid", "trade"):
        for cp in cps:
            print(f"\n######## {ct.upper()} CANDLES, checkpoint {cp}s before close ########")
            for dn in ("bull", "bear", "both"):
                base = (ct, cp, dn)
                n_sig = counts.get(base, sum(counts.get((ct, cp, x), 0) for x in ("bull", "bear")))
                print(f"-- {dn}: {n_sig:,} trades --")
                print(f"{'':>46} {'earlier (n, avg, t)':>23}   {'later (n, avg, t)':>23}")
                for m, lab in (("pnl", "P&L, your exits"), ("alt60", "same entries, out at 60 s"),
                               ("alt_settle", "same entries, held to settle"), ("best", "best within the trade"),
                               ("worst", "worst within the trade")):
                    print(f"{lab:>46} {cell(A.get(base + ('earlier', m))):>23}   {cell(A.get(base + ('later', m))):>23}")
                he, hl = res(A.get(base + ("earlier", "hold"))), res(A.get(base + ("later", "hold")))
                print(f"{'avg hold (s)':>46} {'' if he[1] is None else f'{he[1]:.0f}':>23}   {'' if hl[1] is None else f'{hl[1]:.0f}':>23}")
                we, wl = Wn.get(base + ("earlier",), [0, 0]), Wn.get(base + ("later",), [0, 0])
                print(f"{'win rate':>46} {(we[0] / we[1] if we[1] else 0):>23.0%}   {(wl[0] / wl[1] if wl[1] else 0):>23.0%}")
                for r in REASONS:
                    if R.get(base + ("all", r)):
                        print(f"{'exit: ' + r:>46} {cell(R.get(base + ('earlier', r))):>23}   {cell(R.get(base + ('later', r))):>23}")
                summary["groups"][f"{ct}|{cp}|{dn}"] = {
                    "trades": n_sig,
                    **{m: {h: res(A.get(base + (h, m))) for h in HS}
                       for m in ("pnl", "alt60", "alt_settle", "best", "worst", "hold")},
                    "win": {h: (Wn[base + (h,)][0] / Wn[base + (h,)][1] if Wn[base + (h,)][1] else None) for h in HS},
                    "reasons": {r: {h: res(R.get(base + (h, r))) for h in HS} for r in REASONS},
                }
            print(f"\n-- breakdowns ({ct} candles, checkpoint {cp}s, both directions, your exits) --")
            bd = {}
            for dim in ("direction", "minute", "price", "band width", "distance to target", "exit"):
                bd[dim] = {}
                for bkt in sorted({k[3] for k in B if k[0] == ct and k[1] == cp and k[2] == dim}):
                    bd[dim][bkt] = {h: res(B.get((ct, cp, dim, bkt, h))) for h in HS}
                    print(f"{dim + ': ' + bkt:>48} {cell(B.get((ct, cp, dim, bkt, 'earlier'))):>23}   "
                          f"{cell(B.get((ct, cp, dim, bkt, 'later'))):>23}")
            summary["breakdowns"][f"{ct}|{cp}"] = bd
            summary["daily"][f"{ct}|{cp}"] = [[dd, daily[(ct, cp, dd)][0], round(daily[(ct, cp, dd)][1] * 100, 2)]
                                              for dd in days]

    blob = json.dumps(summary, separators=(",", ":"))
    Path(args.json).write_text(blob)
    import base64, gzip as _gz, textwrap
    packed = base64.b64encode(_gz.compress(blob.encode(), 9)).decode()
    print(f"\nChart data saved to {args.json}.")
    print("To get the charts, copy everything between the two CHART DATA lines below and paste it in the chat:")
    print("----- CHART DATA START -----")
    print("\n".join(textwrap.wrap(packed, 100)))
    print("----- CHART DATA END -----")


if __name__ == "__main__":
    main()
