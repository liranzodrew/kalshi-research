#!/usr/bin/env python3
"""
Maker (resting-order) markout test for KXBTC15M: is scalping with resting orders viable?

Every trade in the history is a fill that some resting order received:
  taker bought YES at the ask p  ->  the maker SOLD YES at p
  taker bought NO  (YES bid p)   ->  the maker BOUGHT YES at p
A markout measures what that fill was worth a little later, from the maker's side:
  bought YES at p:  mid(t+H) - p          sold YES at p:  p - mid(t+H)
and at settlement: outcome - p  /  p - outcome.  Minus the maker fee (none on this series by default).

Positive average markout = resting orders earn more than they lose to adverse selection.
Mids come from quotes rebuilt from the trades (as in fastflow.py), on a 1-second grid.

Breakdowns show WHEN resting orders do well or badly, which is what a quoting rule would use:
  taker trade size, recent flow (are you filled against the crowd?), fair-value agreement,
  price level, minute in the window, volatility ratio, spread.

Limits: history can't show queue position (whether YOUR order would have been first at that price),
so these are fills "somewhere in the queue". Treat it as the best case for a resting order.

Run:  python markout.py | tee markout.txt
      --days 14 for the most recent two weeks only; --sample-every 5 to use every 5th trade (faster)
"""

import argparse
import bisect
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze  # noqa: E402
from tradeio import iter_trade_records, floats  # noqa: E402

SETTINGS = {
    "horizons": "5,10,30,60",    # seconds after the fill
    "maker_fee_rate": 0.0,       # 0 on this series; set 0.0175 to apply Kalshi's maker formula
    "stale_s": 2.0,              # rebuilt bid/ask must have printed within this many seconds
    "flow_lookback_s": 10,       # recent flow window for the 'against the crowd' breakdown
    "days": 0,                   # only the most recent N days (0 = all)
    "sample_every": 1,           # use every Nth trade (speed)
    "split": 0.6,
    "vol_short": 15, "vol_long": 60, "vol_combine": "max", "vol_sample_s": 5,
}


class WAcc:
    """Contract-weighted mean with a window-clustered t-value."""

    __slots__ = ("by",)

    def __init__(self):
        self.by = {}

    def add(self, cluster, x, w):
        s = self.by.get(cluster)
        if s is None:
            self.by[cluster] = [x * w, w]
        else:
            s[0] += x * w
            s[1] += w

    def merge(self, other):
        for cl, (s, w) in other.by.items():
            cur = self.by.get(cl)
            if cur is None:
                self.by[cl] = [s, w]
            else:
                cur[0] += s
                cur[1] += w

    def result(self):
        W = sum(w for _, w in self.by.values())
        if W <= 0:
            return 0.0, float("nan"), float("nan")
        mean = sum(s for s, _ in self.by.values()) / W
        g = len(self.by)
        if g < 3:
            return W, mean, float("nan")
        var = sum((s - mean * w) ** 2 for s, w in self.by.values()) * g / (g - 1) / W ** 2
        return W, mean, mean / math.sqrt(var) if var > 0 else float("nan")


def cell(a):
    W, mean, t = (a or WAcc()).result()
    if not W:
        return f"{'0':>9} {'':>8} {'':>6}"
    return f"{W:>9,.0f} {mean * 100:>+7.2f}¢ {t:>+6.1f}"


def maker_fee(p, rate):
    return rate * p * (1 - p)


def main():
    ap = argparse.ArgumentParser(description="Maker markout test. See the top of the file.")
    ap.add_argument("--history", default=str(HERE / "history"))
    for k, v in SETTINGS.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    args = ap.parse_args()
    cfg = {k: getattr(args, k) for k in SETTINGS}
    horizons = [int(x) for x in floats(cfg["horizons"])]
    cols = [f"+{h}s" for h in horizons] + ["settle"]
    vcfg = {**analyze.SETTINGS, **{k: cfg[k] for k in ("vol_short", "vol_long", "vol_combine", "vol_sample_s")}}

    hist = Path(args.history)
    print("Loading windows ...", flush=True)
    windows = {w["ticker"]: w for w in analyze.load_windows(hist / "kalshi")}
    all_days = sorted({datetime.fromtimestamp(w["close"], timezone.utc).strftime("%Y-%m-%d") for w in windows.values()})
    min_day = all_days[-cfg["days"]] if cfg["days"] and cfg["days"] <= len(all_days) else ""
    print("Loading BRTI history ...", flush=True)
    brti = analyze.Brti(hist / "brti")
    if not brti:
        raise SystemExit("BRTI history is needed for fair value. Run the backfill with --brti first.")

    # results: (group label, day) -> column -> WAcc ; folded into earlier/later at the end
    res = defaultdict(lambda: defaultdict(WAcc))
    used, fills, contracts = 0, 0, 0.0
    used_days = []

    print("Processing trades window by window ...", flush=True)
    for tk, trades in iter_trade_records(hist):
        w = windows.get(tk)
        if not w or not trades:
            continue
        day = datetime.fromtimestamp(w["close"], timezone.utc).strftime("%Y-%m-%d")
        if day < min_day:
            continue
        rows = []
        for tr in trades:
            side = tr.get("taker_outcome_side") or tr.get("taker_side")
            n = analyze.num(tr.get("count_fp")) or analyze.num(tr.get("count")) or 0.0
            px = analyze.num(tr.get("yes_price_dollars"))
            ct = tr.get("created_time")
            if side in ("yes", "no") and ct and n > 0 and px is not None:
                rows.append((datetime.fromisoformat(ct.replace("Z", "+00:00")).timestamp(), side == "yes", n, px))
        if not rows:
            continue
        rows.sort()
        times = [r[0] for r in rows]
        cy, cn, y_, n_ = [0.0], [0.0], 0.0, 0.0
        for r in rows:
            if r[1]:
                y_ += r[2]
            else:
                n_ += r[2]
            cy.append(y_)
            cn.append(n_)
        yser = ([r[0] for r in rows if r[1]], [r[3] for r in rows if r[1]])
        nser = ([r[0] for r in rows if not r[1]], [r[3] for r in rows if not r[1]])
        used += 1
        used_days.append(day)
        o, c = w["open"], w["close"]
        stale = cfg["stale_s"]

        # 1-second grids: rebuilt bid/ask, mid, fair value, vol ratio
        mid, spread, fair, vratio = {}, {}, {}, {}
        yt, yp = yser
        nt, npx = nser
        for s in range(o, c + 61):
            i = bisect.bisect_right(yt, s) - 1
            j = bisect.bisect_right(nt, s) - 1
            if i >= 0 and j >= 0 and s - yt[i] <= stale and s - nt[j] <= stale and 0 < npx[j] < yp[i] < 1:
                mid[s] = (npx[j] + yp[i]) / 2
                spread[s] = yp[i] - npx[j]
            if s < c:
                px = brti.at(s)
                vol, vr = analyze.combined_vol(None, s, vcfg, brti)
                if px is not None and vol is not None:
                    fair[s] = analyze.norm_cdf((px - w["target"]) / analyze.settle_sd(px, (c - s) / 60, vol, 0.0))
                    vratio[s] = vr
        outcome = 1.0 if w["yes"] else 0.0

        # walk the fills in time order
        for idx, (t, yes_taker, size, p) in enumerate(rows):
            if idx % cfg["sample_every"]:
                continue
            s = int(t)
            if s >= c or s < o:
                continue
            maker_bought = not yes_taker            # NO-taker hit a resting YES bid
            fee = maker_fee(p, cfg["maker_fee_rate"])
            vals = {}
            for h in horizons:
                m2 = mid.get(s + h)
                if m2 is not None:
                    vals[f"+{h}s"] = (m2 - p if maker_bought else p - m2) - fee
            vals["settle"] = (outcome - p if maker_bought else p - outcome) - fee
            fills += 1
            contracts += size

            # conditions
            minute = (s - o) // 60 + 1
            fv = fair.get(s)
            sp = spread.get(s)
            i0 = bisect.bisect_left(times, t - cfg["flow_lookback_s"])
            i1 = bisect.bisect_left(times, t)
            fy, fn = cy[i1] - cy[i0], cn[i1] - cn[i0]
            groups = ["ALL"]
            groups.append("size " + ("a 1-5" if size <= 5 else "b 6-20" if size <= 20
                                     else "c 21-100" if size <= 100 else "d >100"))
            if fy + fn >= 10:
                imb = (fy - fn) / (fy + fn)
                # flow toward the taker's side = you are filled against the crowd
                against = imb if yes_taker else -imb
                groups.append("flow " + ("a with you (<-0.3)" if against < -0.3 else
                                         "b mixed" if against <= 0.3 else "c against you (>0.3)"))
            else:
                groups.append("flow d quiet (<10 contracts)")
            if fv is not None:
                edge = (fv - p) if maker_bought else (p - fv)     # model value of the maker's fill
                groups.append("fair value " + ("a fill looks bad (<-2¢)" if edge < -0.02 else
                                               "b slightly bad (-2..0¢)" if edge < 0 else
                                               "c slightly good (0..2¢)" if edge < 0.02 else
                                               "d looks good (>2¢)"))
            lo = min(int(p * 10), 9) * 10
            groups.append(f"price {lo:02d}-{lo + 10}¢")
            groups.append("minute " + ("01-05" if minute <= 5 else "06-10" if minute <= 10 else "11-15"))
            vr = vratio.get(s)
            if vr is not None:
                groups.append("vol ratio " + ("a <0.8" if vr < 0.8 else "b 0.8-1.25" if vr <= 1.25
                                              else "c 1.25-2" if vr <= 2 else "d >2"))
            if sp is not None:
                groups.append("spread " + ("1¢" if sp <= 0.011 else "2¢" if sp <= 0.021 else "3¢+"))
            for g in groups:
                bucket = res[(g, day)]
                for col, v in vals.items():
                    bucket[col].add(tk, v, size)
        if used % 100 == 0:
            print(f"  {used} windows, {fills:,} fills", flush=True)

    if not used:
        raise SystemExit("No windows with trades yet. Let the backfill's trades step run a while.")
    days_seen = sorted(set(used_days))
    split_day = days_seen[min(int(len(days_seen) * cfg["split"]), len(days_seen) - 1)]

    folded = defaultdict(lambda: defaultdict(WAcc))   # (group, sample) -> col -> WAcc
    for (g, day), cols_ in res.items():
        for col, acc in cols_.items():
            folded[(g, "all")][col].merge(acc)
            folded[(g, "earlier" if day < split_day else "later")][col].merge(acc)

    print("\n=== DATA ===")
    print("settings: " + "  ".join(f"{k}={v}" for k, v in cfg.items()))
    print(f"windows: {used}  ({days_seen[0]} to {days_seen[-1]}), fills: {fills:,}, contracts: {contracts:,.0f}")
    print(f"earlier = before {split_day}, later = from {split_day} on")
    print("Numbers are cents per contract for the RESTING side, contract-weighted. t clustered by window.")
    print("Half the spread is what a maker 'earns' instantly; a negative markout means the price")
    print("moved against the fill by more than that (adverse selection).\n")

    print("=== 1. OVERALL ===")
    print(f"{'sample':>8} " + " ".join(f"{c + ' (contracts, ¢, t)':>25}" for c in cols))
    for sample in ("all", "earlier", "later"):
        print(f"{sample:>8} " + " ".join(f"{cell(folded[('ALL', sample)].get(c)):>25}" for c in cols))

    print("\n=== 2. WHEN DO RESTING ORDERS DO WELL? ===")
    show = [f"+{horizons[min(1, len(horizons) - 1)]}s", f"+{horizons[-1]}s", "settle"]
    print(f"{'condition':>32} {'sample':>7} " + " ".join(f"{c + ' (contracts, ¢, t)':>25}" for c in show))
    for g in sorted({g for (g, _) in folded if g != "ALL"}):
        for sample in ("all", "later"):
            label = g if sample == "all" else ""
            print(f"{label:>32} {sample:>7} " + " ".join(f"{cell(folded[(g, sample)].get(c)):>25}" for c in show))
    print("\nA usable quoting rule needs positive markouts at your holding horizon in BOTH halves,")
    print("in conditions that happen often enough to matter. Remember: queue position isn't modelled.")


if __name__ == "__main__":
    main()
