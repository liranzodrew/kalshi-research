#!/usr/bin/env python3
"""
Candlestick pattern test on the KXBTC15M contract chart (phase 1: no structure yet).

CANDLES (5 seconds, built two ways; every pattern is tested on both)
  mid   : open = mid at the start of the 5 s, high/low = extremes of the per-second mids, close = mid at the end
  trade : open = first trade, high/low = extreme trade prices, close = last trade;
          no trades -> a flat candle at the previous close
  (mid = halfway between the best bid and ask, rebuilt from the trades)

PATTERNS
  Wick rejection
    bullish: lower wick >= 2 x body, and lower wick > upper wick
    bearish: upper wick >= 2 x body, and upper wick > lower wick
  Engulfing
    bullish: previous candle closed down, this one closes up;
             this body covers the previous body (open <= previous close, close >= previous open);
             close above the previous HIGH (wick included) by >= 1/4 of the previous body
    bearish: mirror image (close below the previous LOW by >= 1/4 of the previous body)

RULES
  ignore the first 60 s of each window; no new signals in the last 60 s;
  30 s cooldown per pattern + direction; signal at the candle's close;
  entry at the NEXT second's quote as a taker: bullish buys YES at the ask, bearish buys NO at 1 - bid.

MEASURED
  price path after entry (5..120 s), best/worst point within 120 s, P&L after fees
  (in-and-out at 15/30/60/120 s, and held to settlement), earlier vs later halves,
  breakdowns (location, minute, price, distance to target, overlap), BTC's move for reference.
  t-values are clustered by window.

OUTPUT: a text report, plus a compact JSON summary (candles_results.json) to turn into charts.

Run:  python candles.py | tee candles.txt
"""

import argparse
import json
import math
import sys
from bisect import bisect_right
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze  # noqa: E402
from fasttrades import iter_rows  # noqa: E402
from markout import WAcc  # noqa: E402

SETTINGS = {
    "bar_s": 5,
    "skip_first_s": 60, "skip_last_s": 60,
    "cooldown_s": 30,
    "wick_ratio": 2.0,           # wick >= this x body
    "engulf_extra": 0.25,        # close beyond previous high/low by this x previous body
    "location_bars": 12,         # 'at a 1-minute extreme' = this candle's low/high is the extreme of the last N
    "stale_s": 5.0,
    "days": 0, "split": 0.6, "fee": "exact",
    "vol_short": 15, "vol_long": 60, "vol_combine": "max", "vol_sample_s": 5,
}
PATH_H = list(range(5, 125, 5))          # seconds after entry for the price path
EXITS = [15, 30, 60, 120]
NAN = float("nan")


# --------------------------------------------------------------------------
# candles and patterns
# --------------------------------------------------------------------------

def make_candles(o, c, bar, mid_at_end_of_second, trades_sorted):
    """Return (mid_candles, trade_candles), each a list of (t_close, open, high, low, close) or None."""
    mid_c, trd_c = [], []
    last_trade_close = None
    ti = 0
    n_tr = len(trades_sorted)
    for start in range(o, c, bar):
        end = start + bar
        # mid: value at the start (end of previous second) then the end of each second in the candle
        vals = [mid_at_end_of_second(s) for s in range(start - 1, end)]
        vals = [v for v in vals if v is not None]
        mid_c.append((end, vals[0], max(vals), min(vals), vals[-1]) if len(vals) >= 2 else None)
        # trade candle
        prices = []
        while ti < n_tr and trades_sorted[ti][0] < end:
            if trades_sorted[ti][0] >= start:
                prices.append(trades_sorted[ti][1])
            ti += 1
        if prices:
            trd_c.append((end, prices[0], max(prices), min(prices), prices[-1]))
            last_trade_close = prices[-1]
        elif last_trade_close is not None:
            p = last_trade_close
            trd_c.append((end, p, p, p, p))
        else:
            trd_c.append(None)
    return mid_c, trd_c


EPS = 1e-9   # prices are in dollars; avoids 0.55 + 0.01 != 0.56 rounding surprises


def wick(cd, ratio):
    _, op, hi, lo, cl = cd
    body = abs(cl - op)
    upper = hi - max(op, cl)
    lower = min(op, cl) - lo
    if lower >= ratio * body - EPS and lower > upper + EPS:
        return 1
    if upper >= ratio * body - EPS and upper > lower + EPS:
        return -1
    return 0


def engulf(prev, cd, extra):
    _, po, ph, pl, pc = prev
    _, op, hi, lo, cl = cd
    pbody = abs(pc - po)
    if pc < po - EPS and cl > op + EPS and op <= pc + EPS and cl >= po - EPS and cl >= ph + extra * pbody - EPS:
        return 1
    if pc > po + EPS and cl < op - EPS and op >= pc - EPS and cl <= po + EPS and cl <= pl - extra * pbody + EPS:
        return -1
    return 0


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Candlestick pattern test. See the top of the file.")
    ap.add_argument("--history", default=str(HERE / "history"))
    ap.add_argument("--json", default=str(HERE / "candles_results.json"))
    for k, v in SETTINGS.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    args = ap.parse_args()
    cfg = {k: getattr(args, k) for k in SETTINGS}
    bar = cfg["bar_s"]
    vcfg = {**analyze.SETTINGS, **{k: cfg[k] for k in ("vol_short", "vol_long", "vol_combine", "vol_sample_s")}}

    hist = Path(args.history)
    print("Loading windows ...", flush=True)
    windows = {w["ticker"]: w for w in analyze.load_windows(hist / "kalshi")}
    all_days = sorted({datetime.fromtimestamp(w["close"], timezone.utc).strftime("%Y-%m-%d") for w in windows.values()})
    min_day = all_days[-cfg["days"]] if cfg["days"] and cfg["days"] <= len(all_days) else ""
    print("Loading BRTI history ...", flush=True)
    brti = analyze.Brti(hist / "brti")

    # accumulators keyed by (candle type, pattern, direction, half, metric) ...
    path = defaultdict(WAcc)        # (ct, pat, dirn, half, h) -> signed mid move
    pnl = defaultdict(WAcc)         # (ct, pat, dirn, half, exit) -> P&L
    wins = defaultdict(lambda: [0, 0])
    extra = defaultdict(WAcc)       # (ct, pat, dirn, half, 'mfe'/'mae'/'btc60')
    brk = defaultdict(WAcc)         # (ct, pat, dimension, bucket, half, metric)
    counts = defaultdict(int)
    cofire = defaultdict(int)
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
        o, c = w["open"], w["close"]
        stale = cfg["stale_s"]
        quote_cache = {}

        def quote(t):
            """(bid, ask) as of time t, or None."""
            if t in quote_cache:
                return quote_cache[t]
            a, b = bisect_right(yt, t) - 1, bisect_right(nt, t) - 1
            q = None
            if a >= 0 and b >= 0 and t - yt[a] <= stale and t - nt[b] <= stale and 0 < npx[b] < yp[a] < 1:
                q = (npx[b], yp[a])
            quote_cache[t] = q
            return q

        def mid_end(s):
            q = quote(s + 1)
            return None if q is None else (q[0] + q[1]) / 2

        mid_c, trd_c = make_candles(o, c, bar, mid_end, [(r[0], r[2]) for r in rows])
        used += 1
        used_days.append(day)
        outcome = 1.0 if w["yes"] else 0.0
        half_key = day     # folded into earlier/later at the end

        for ct, cds in (("mid", mid_c), ("trade", trd_c)):
            sigs = []      # (index, pattern, direction)
            last_sig = {}
            for i in range(1, len(cds)):
                cd, prev = cds[i], cds[i - 1]
                if cd is None:
                    continue
                t_close = cd[0]
                if t_close < o + cfg["skip_first_s"] or t_close > c - cfg["skip_last_s"]:
                    continue
                found = [("wick", wick(cd, cfg["wick_ratio"]))]
                if prev is not None:
                    found.append(("engulf", engulf(prev, cd, cfg["engulf_extra"])))
                for pat, d in found:
                    if not d:
                        continue
                    key = (pat, d)
                    if key in last_sig and t_close - last_sig[key] < cfg["cooldown_s"]:
                        continue
                    last_sig[key] = t_close
                    sigs.append((i, pat, d))

            for i, pat, d in sigs:
                cd = cds[i]
                t_e = cd[0] + 1
                q0 = quote(t_e)
                if q0 is None:
                    continue
                bid0, ask0 = q0
                cost = ask0 if d > 0 else 1 - bid0
                fee0 = analyze.taker_fee(cost, cfg["fee"])
                m0 = (bid0 + ask0) / 2
                dname = "bull" if d > 0 else "bear"
                counts[(ct, pat, dname)] += 1

                # overlap with the other pattern on the same or neighbouring candles
                other = "engulf" if pat == "wick" else "wick"
                near = [dd for (j, pp, dd) in sigs if pp == other and abs(j - i) <= 1]
                ov = "alone" if not near else ("agree" if d in near else "conflict")
                if pat == "wick":
                    cofire[(ct, ov)] += 1

                # location: at a 1-minute extreme?
                lb = [x for x in cds[max(0, i - cfg["location_bars"] + 1): i + 1] if x is not None]
                if d > 0:
                    at_ext = cd[3] <= min(x[3] for x in lb)
                else:
                    at_ext = cd[2] >= max(x[2] for x in lb)
                loc = "at 1-min extreme" if at_ext else "elsewhere"
                minute = (t_e - o) // 60 + 1
                mb = "minute 02-05" if minute <= 5 else "minute 06-10" if minute <= 10 else "minute 11-14"
                pb = min(int(cost * 10), 9) * 10
                pbucket = f"price {pb:02d}-{pb + 10}¢"
                dist = "unknown"
                s0 = brti.at(int(t_e)) if brti else None
                vol, _ = analyze.combined_vol(None, int(t_e), vcfg, brti) if brti else (None, None)
                if s0 is not None and vol is not None:
                    z = (s0 - w["target"]) / analyze.settle_sd(s0, (c - t_e) / 60, vol, 0.0) * d
                    dist = ("target far against you (z<-1)" if z < -1 else "target near (|z|<=1)" if z <= 1
                            else "target far in your favour (z>1)")

                # path, best/worst
                path_vals = {}
                best, worst = 0.0, 0.0
                for h in range(1, 121):
                    q = quote(t_e + h)
                    if q is None:
                        continue
                    mv = ((q[0] + q[1]) / 2 - m0) * d
                    best, worst = max(best, mv), min(worst, mv)
                    if h % 5 == 0:
                        path_vals[h] = mv
                results = {}
                for h in EXITS:
                    q = quote(t_e + h)
                    if q is None:
                        continue
                    ex = q[0] if d > 0 else 1 - q[1]
                    results[f"in-out {h}s"] = ex - cost - fee0 - analyze.taker_fee(ex, cfg["fee"])
                settle = (outcome if d > 0 else 1 - outcome) - cost - fee0
                results["settlement"] = settle
                btc60 = None
                if brti:
                    s1 = brti.at(int(t_e) + 60)
                    if s0 is not None and s1 is not None:
                        btc60 = (s1 - s0) * d

                for dn in (dname, "both"):
                    base = (ct, pat, dn, half_key)
                    for h, mv in path_vals.items():
                        path[base + (h,)].add(tk, mv, 1.0)
                    for k, v in results.items():
                        pnl[base + (k,)].add(tk, v, 1.0)
                    wins[base][0] += settle > 0
                    wins[base][1] += 1
                    extra[base + ("best",)].add(tk, best, 1.0)
                    extra[base + ("worst",)].add(tk, worst, 1.0)
                    if btc60 is not None:
                        extra[base + ("btc60",)].add(tk, btc60, 1.0)
                for dim, bkt in (("location", loc), ("minute", mb), ("price", pbucket),
                                 ("distance to target", dist), ("overlap", ov), ("direction", dname)):
                    for metric in ("settlement", "in-out 60s"):
                        if metric in results:
                            brk[(ct, pat, dim, bkt, half_key, metric)].add(tk, results[metric], 1.0)
                    if 60 in path_vals:
                        brk[(ct, pat, dim, bkt, half_key, "move 60s")].add(tk, path_vals[60], 1.0)
        if used % 250 == 0:
            print(f"  {used} windows", flush=True)

    if not used:
        raise SystemExit("No windows with trades yet.")
    days = sorted(set(used_days))
    cut = days[min(int(len(days) * cfg["split"]), len(days) - 1)]

    def fold(src, key_len_before_day):
        """Merge per-day accumulators into 'earlier'/'later'/'all'."""
        out = defaultdict(WAcc)
        for k, acc in src.items():
            day = k[key_len_before_day]
            rest = k[:key_len_before_day] + k[key_len_before_day + 1:]
            for half in ("all", "earlier" if day < cut else "later"):
                out[rest[:key_len_before_day] + (half,) + rest[key_len_before_day:]].merge(acc)
        return out

    P, L, X, B = fold(path, 3), fold(pnl, 3), fold(extra, 3), fold(brk, 4)
    W = defaultdict(lambda: [0, 0])
    for k, (a, b) in wins.items():
        for half in ("all", "earlier" if k[3] < cut else "later"):
            W[k[:3] + (half,)][0] += a
            W[k[:3] + (half,)][1] += b

    def res(acc):
        n, mean, t = (acc or WAcc()).result()
        return [round(n), None if mean != mean else round(mean * 100, 2), None if t != t else round(t, 1)]

    def cell(acc):
        n, mean, t = res(acc)
        return f"{n:>7,} {'' if mean is None else f'{mean:+.2f}¢':>8} {'' if t is None else f'{t:+.1f}':>6}"

    print("\n=== DATA ===")
    print("settings: " + "  ".join(f"{k}={v}" for k, v in cfg.items()))
    print(f"windows: {used:,} ({days[0]} to {days[-1]}); earlier = before {cut}, later = from {cut} on")
    print("Values are cents per contract. 'move' = mid change in the trade's direction. P&L after taker fees.")

    summary = {"meta": {"windows": used, "first_day": days[0], "last_day": days[-1], "split_day": cut,
                        "settings": cfg, "path_seconds": PATH_H, "exits": [f"in-out {h}s" for h in EXITS] + ["settlement"]},
               "groups": {}, "breakdowns": {}, "overlap": {}}
    for ct in ("mid", "trade"):
        print(f"\n######## {ct.upper()} CANDLES ########")
        for pat in ("wick", "engulf"):
            title = "WICK REJECTION" if pat == "wick" else "ENGULFING"
            print(f"\n=== {title} ({ct} candles) ===")
            for dn in ("bull", "bear", "both"):
                base = (ct, pat, dn)
                n_sig = counts.get((ct, pat, dn), sum(counts.get((ct, pat, x), 0) for x in ("bull", "bear")))
                g = {"signals": n_sig}
                print(f"-- {dn}: {n_sig:,} signals --")
                print(f"{'':>16} {'earlier (n, avg, t)':>23}   {'later (n, avg, t)':>23}")
                for h in (15, 30, 60, 120):
                    print(f"{'move +' + str(h) + 's':>16} {cell(P.get(base + ('earlier', h))):>23}   "
                          f"{cell(P.get(base + ('later', h))):>23}")
                for k in summary["meta"]["exits"]:
                    print(f"{'P&L ' + k:>16} {cell(L.get(base + ('earlier', k))):>23}   "
                          f"{cell(L.get(base + ('later', k))):>23}")
                for k, lab in (("best", "best within 2m"), ("worst", "worst within 2m"), ("btc60", "BTC $ move 60s")):
                    e, l = X.get(base + ("earlier", k)), X.get(base + ("later", k))
                    if k == "btc60":
                        fmt = lambda a: f"{res(a)[0]:>7,} {('' if res(a)[1] is None else f'{res(a)[1] / 100:+.1f}$'):>8} {'':>6}"
                        print(f"{lab:>16} {fmt(e):>23}   {fmt(l):>23}")
                    else:
                        print(f"{lab:>16} {cell(e):>23}   {cell(l):>23}")
                we, wl = W.get(base + ("earlier",), [0, 0]), W.get(base + ("later",), [0, 0])
                print(f"{'win (settle)':>16} {(we[0] / we[1] if we[1] else 0):>23.0%}   {(wl[0] / wl[1] if wl[1] else 0):>23.0%}")
                g["path"] = {half: [res(P.get(base + (half, h))) for h in PATH_H] for half in ("earlier", "later")}
                g["pnl"] = {half: {k: res(L.get(base + (half, k))) for k in summary["meta"]["exits"]}
                            for half in ("earlier", "later", "all")}
                g["best"] = {half: res(X.get(base + (half, "best"))) for half in ("earlier", "later", "all")}
                g["worst"] = {half: res(X.get(base + (half, "worst"))) for half in ("earlier", "later", "all")}
                g["btc60_usd"] = {half: [res(X.get(base + (half, "btc60")))[0],
                                         None if res(X.get(base + (half, "btc60")))[1] is None
                                         else round(res(X.get(base + (half, "btc60")))[1] / 100, 2)]
                                  for half in ("earlier", "later", "all")}
                g["win_settle"] = {half: (W[base + (half,)][0] / W[base + (half,)][1] if W[base + (half,)][1] else None)
                                   for half in ("earlier", "later", "all")}
                summary["groups"][f"{ct}|{pat}|{dn}"] = g

            print(f"\n-- breakdowns ({title}, {ct} candles, both directions) --")
            print(f"{'':>34} {'settle: earlier':>23}   {'later':>23}   {'in-out 60s: earlier':>23}   {'later':>23}")
            bd = {}
            for dim in ("location", "minute", "price", "distance to target", "overlap", "direction"):
                buckets = sorted({k[3] for k in B if k[0] == ct and k[1] == pat and k[2] == dim})
                bd[dim] = {}
                for bkt in buckets:
                    row = {m: {h: res(B.get((ct, pat, dim, bkt, h, m))) for h in ("earlier", "later")}
                           for m in ("settlement", "in-out 60s")}
                    bd[dim][bkt] = row
                    print(f"{dim + ': ' + bkt:>34} {cell(B.get((ct, pat, dim, bkt, 'earlier', 'settlement'))):>23}   "
                          f"{cell(B.get((ct, pat, dim, bkt, 'later', 'settlement'))):>23}   "
                          f"{cell(B.get((ct, pat, dim, bkt, 'earlier', 'in-out 60s'))):>23}   "
                          f"{cell(B.get((ct, pat, dim, bkt, 'later', 'in-out 60s'))):>23}")
            summary["breakdowns"][f"{ct}|{pat}"] = bd
        tot = sum(cofire[(ct, x)] for x in ("alone", "agree", "conflict"))
        summary["overlap"][ct] = {x: cofire[(ct, x)] for x in ("alone", "agree", "conflict")}
        if tot:
            print(f"\nOverlap ({ct}): of {tot:,} wick signals, {cofire[(ct, 'agree')] / tot:.0%} had an engulfing "
                  f"in the same direction within 1 candle, {cofire[(ct, 'conflict')] / tot:.0%} the opposite direction.")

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
