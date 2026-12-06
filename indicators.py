#!/usr/bin/env python3
"""
Do classic technical indicators predict KXBTC15M outcomes better than the market already does?

Indicators (a fixed, short list on 1-minute BRTI closes, so we don't fish for luck):
  mom_1m, mom_5m, mom_15m   BTC return over the last 1/5/15 minutes, in units of current volatility
  rsi_14                    14-period RSI
  boll_z_20                 distance from the 20-minute average, in standard deviations
  macd_hist                 MACD(12,26,9) histogram, in basis points of price

At every minute mark inside every window (where Kalshi's candle gives a two-sided quote):
  market residual = outcome (1 if YES won) - market mid
A useful indicator moves this residual: e.g. high momentum -> YES wins more often than the market priced.
Readings are split into quintiles using the EARLIER half only; both halves are then scored.

Trading check per quintile: Q5 = buy YES at the ask, Q1 = buy NO at 1-bid (taker fee), hold to settlement.
(Q2-Q4 are shown as predictions only.) t-values are clustered by window.

Run:  python indicators.py | tee indicators.txt
"""

import argparse
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze  # noqa: E402
from markout import WAcc  # noqa: E402

SETTINGS = {"split": 0.6, "fee": "exact", "min_minute": 1, "max_minute": 14,
            "vol_short": 15, "vol_long": 60, "vol_combine": "max", "vol_sample_s": 5}
NAMES = ["mom_1m", "mom_5m", "mom_15m", "rsi_14", "boll_z_20", "macd_hist"]


def ema_series(xs, n):
    out, a, e = [], 2 / (n + 1), None
    for x in xs:
        e = x if e is None else (x if x != x else a * x + (1 - a) * e)
        out.append(e)
    return out


def minute_indicators(closes):
    """closes: list of 1-minute BRTI closes (NaN where missing). Returns dict name -> list."""
    n = len(closes)
    # RSI (Wilder)
    rsi = [float("nan")] * n
    ag = al = None
    for i in range(1, n):
        a, b = closes[i], closes[i - 1]
        if a != a or b != b:
            continue
        ch = a - b
        g, l = max(ch, 0.0), max(-ch, 0.0)
        if ag is None:
            ag, al = g, l
        else:
            ag, al = (ag * 13 + g) / 14, (al * 13 + l) / 14
        if i >= 15:
            rsi[i] = 100.0 if al == 0 else 100 - 100 / (1 + ag / al)
    # Bollinger z over 20
    boll = [float("nan")] * n
    for i in range(20, n):
        win = [x for x in closes[i - 19:i + 1] if x == x]
        if len(win) >= 15:
            m = sum(win) / len(win)
            sd = math.sqrt(sum((x - m) ** 2 for x in win) / len(win))
            if sd > 0 and closes[i] == closes[i]:
                boll[i] = (closes[i] - m) / sd
    # MACD histogram in bp
    filled = []
    last = None
    for x in closes:
        last = x if x == x else last
        filled.append(last if last is not None else float("nan"))
    e12, e26 = ema_series(filled, 12), ema_series(filled, 26)
    macd = [a - b for a, b in zip(e12, e26)]
    sig = ema_series(macd, 9)
    hist = [((m - s) / p * 1e4) if p and p == p else float("nan") for m, s, p in zip(macd, sig, filled)]
    return {"rsi_14": rsi, "boll_z_20": boll, "macd_hist": hist}


def main():
    ap = argparse.ArgumentParser(description="Indicator test. See the top of the file.")
    ap.add_argument("--history", default=str(HERE / "history"))
    for k, v in SETTINGS.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    args = ap.parse_args()
    cfg = {k: getattr(args, k) for k in SETTINGS}
    vcfg = {**analyze.SETTINGS, **{k: cfg[k] for k in ("vol_short", "vol_long", "vol_combine", "vol_sample_s")}}

    hist = Path(args.history)
    print("Loading windows ...", flush=True)
    windows = analyze.load_windows(hist / "kalshi")
    print("Loading BRTI history ...", flush=True)
    brti = analyze.Brti(hist / "brti")
    if not brti:
        raise SystemExit("BRTI history is needed.")

    # 1-minute closes over the whole BRTI range (value at each minute boundary)
    m0 = (brti.start + 59) // 60 * 60
    n_min = (brti.start + brti.n - m0) // 60
    closes = []
    for k in range(n_min):
        v = brti.at(m0 + 60 * k)
        closes.append(v if v is not None else float("nan"))
    ind = minute_indicators(closes)
    print(f"  {n_min:,} minutes of BRTI closes", flush=True)

    rows = []
    for w in windows:
        for k in range(cfg["min_minute"], cfg["max_minute"] + 1):
            ts = w["open"] + 60 * k
            q = w["candles"].get(ts)
            if not q or q[0] is None or q[1] is None or not (0 < q[0] < q[1] < 1):
                continue
            mi = (ts - m0) // 60
            if mi < 16 or mi >= n_min:
                continue
            px = closes[mi]
            vol, _ = analyze.combined_vol(None, ts, vcfg, brti)
            if px != px or vol is None:
                continue
            feats = {}
            for name, lag in (("mom_1m", 1), ("mom_5m", 5), ("mom_15m", 15)):
                past = closes[mi - lag]
                if past == past and past > 0:
                    feats[name] = math.log(px / past) / (vol * math.sqrt(lag))
            for name in ("rsi_14", "boll_z_20", "macd_hist"):
                v = ind[name][mi]
                if v == v:
                    feats[name] = v
            p = analyze.norm_cdf((px - w["target"]) / analyze.settle_sd(px, (w["close"] - ts) / 60, vol, 0.0))
            rows.append({"tk": w["ticker"], "day": datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d"),
                         "y": 1.0 if w["yes"] else 0.0, "bid": q[0], "ask": q[1], "mid": (q[0] + q[1]) / 2,
                         "p": p, **feats})
    if not rows:
        raise SystemExit("No usable minutes.")
    days = sorted({r["day"] for r in rows})
    cut = days[min(int(len(days) * cfg["split"]), len(days) - 1)]

    print("\n=== DATA ===")
    print("settings: " + "  ".join(f"{k}={v}" for k, v in cfg.items()))
    print(f"minute marks: {len(rows):,} in {len({r['tk'] for r in rows}):,} windows ({days[0]} to {days[-1]})")
    print(f"earlier = before {cut} (quintile edges set here), later = from {cut} on")
    print("residual = how much more often YES won than the market's mid implied, in cents (+ = YES underpriced).")
    print("Trade: Q5 buys YES at the ask, Q1 buys NO; taker fee, held to settlement. |t| > ~2-3 and the same")
    print("sign in BOTH halves is the bar; with 6 indicators x 5 quintiles, a few |t|~2 cells will be luck.\n")

    for name in NAMES:
        early_vals = sorted(r[name] for r in rows if r["day"] < cut and name in r)
        if len(early_vals) < 50:
            continue
        edges = [early_vals[int(len(early_vals) * f)] for f in (0.2, 0.4, 0.6, 0.8)]
        res = defaultdict(WAcc)     # (quintile, half, kind)
        for r in rows:
            if name not in r:
                continue
            qi = sum(r[name] > e for e in edges) + 1
            half = "earlier" if r["day"] < cut else "later"
            res[(qi, half, "mkt")].add(r["tk"], r["y"] - r["mid"], 1.0)
            res[(qi, half, "model")].add(r["tk"], r["y"] - r["p"], 1.0)
            if qi == 5:
                fee = analyze.taker_fee(r["ask"], cfg["fee"])
                res[(qi, half, "pnl")].add(r["tk"], r["y"] - r["ask"] - fee, 1.0)
            elif qi == 1:
                cost = 1 - r["bid"]
                fee = analyze.taker_fee(cost, cfg["fee"])
                res[(qi, half, "pnl")].add(r["tk"], (1 - r["y"]) - cost - fee, 1.0)

        def c(a):
            W, mean, t = (a or WAcc()).result()
            return f"{W:>7,.0f} {mean * 100:>+6.2f}¢ {t:>+5.1f}" if W else f"{0:>7} {'':>7} {'':>5}"

        print(f"-- {name}  (quintile edges: {', '.join(f'{e:.2f}' for e in edges)}) --")
        print(f"{'':>3} {'market residual: earlier':>27} {'later':>21}   {'trade P&L: earlier':>22} {'later':>21}")
        for qi in range(1, 6):
            pe = c(res.get((qi, "earlier", "pnl"))) if qi in (1, 5) else ""
            pl = c(res.get((qi, "later", "pnl"))) if qi in (1, 5) else ""
            print(f"Q{qi} {c(res.get((qi, 'earlier', 'mkt'))):>27} {c(res.get((qi, 'later', 'mkt'))):>21}   "
                  f"{pe:>22} {pl:>21}")
        print()
    print("Reading it: if Q5 shows + residual and Q1 shows - in both halves, the indicator is trend-following")
    print("information the market misses; the reverse means mean reversion. Then check the P&L columns:")
    print("the residual must exceed fee + half spread (~2¢ near 50¢) for the trade to pay.")


if __name__ == "__main__":
    main()
