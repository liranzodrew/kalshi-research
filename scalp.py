#!/usr/bin/env python3
"""
Maker scalping simulator for KXBTC15M: enter with a resting order, exit at a profit target.

ENTRY  = a resting order getting filled, sampled from real fills in the trade history:
           taker bought NO  -> a resting YES bid filled -> you are LONG YES at that price
           taker bought YES -> a resting YES ask filled -> you are SHORT YES (= long NO)
         entry_mode=touch : every such fill counts (best case: you were first in the queue)
         entry_mode=sweep : only fills where the next trade on that side printed at a worse price,
                            i.e. the whole level was cleared (worst case: you were last in the queue)
EXIT   = whichever comes first:
         take-profit: a resting order at entry +target (cents, or % of the price paid). Filled when
                      a later taker trades at the target (exit_mode=touch) or beyond it (exit_mode=through,
                      the conservative queue assumption). No fee on maker fills by default.
         stop-loss:   if the bid (for longs) falls `stop` cents below entry, sell at the bid as a taker.
         time stop:   after `max_hold` seconds, sell at the bid as a taker ('settle' = hold to settlement).
         settlement:  if the window closes first, the contract pays 1 or 0.
P&L is per contract, in cents, after fees. t-values are clustered by window.

Run:  python scalp.py | tee scalp.txt
      settings at the top can be changed from the command line, e.g. --targets 1,2,3 --stops 0,3,5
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
from markout import WAcc  # noqa: E402

SETTINGS = {
    "targets": "1,2,3",          # take-profit in cents (used when target_pct = 0)
    "target_pct": 0.0,           # if > 0: take-profit = this fraction of the price paid (e.g. 0.05 = 5%), min 1¢
    "stops": "0,3,6",            # stop-loss in cents (0 = no stop)
    "max_holds": "30,120,settle",# time stop in seconds, or 'settle' to hold to settlement
    "entry_mode": "touch",       # touch | sweep
    "exit_mode": "through",      # touch | through
    "maker_fee_rate": 0.0,       # 0 on this series by default; 0.0175 = Kalshi maker formula
    "taker_fee": "exact",        # exact | cent
    "stale_s": 2.0,
    "min_minute": 1, "max_minute": 14,
    "min_fair_edge": -1.0,       # only enter if the fair-value model rates the fill at least this good ($)
    "sample_every": 200,         # use every Nth fill as an entry (speed; averages stay unbiased)
    "days": 0, "split": 0.6,
    "vol_short": 15, "vol_long": 60, "vol_combine": "max", "vol_sample_s": 5,
}


def cell(a):
    W, mean, t = (a or WAcc()).result()
    if not W:
        return f"{0:>7} {'':>7} {'':>8} {'':>6}"
    return f"{W:>7,.0f} {a.win / a.n if a.n else 0:>6.0%} {mean * 100:>+7.2f}¢ {t:>+6.1f}"


class RAcc(WAcc):
    """WAcc plus win counting (weight 1 per trade)."""

    __slots__ = ("win", "n")

    def __init__(self):
        super().__init__()
        self.win = 0
        self.n = 0

    def add_trade(self, cluster, pnl):
        self.add(cluster, pnl, 1.0)
        self.n += 1
        self.win += pnl > 0

    def merge(self, other):
        super().merge(other)
        self.win += other.win
        self.n += other.n


def main():
    ap = argparse.ArgumentParser(description="Maker scalping simulator. See the top of the file.")
    ap.add_argument("--history", default=str(HERE / "history"))
    for k, v in SETTINGS.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    args = ap.parse_args()
    cfg = {k: getattr(args, k) for k in SETTINGS}
    targets = [round(x / 100, 4) for x in floats(cfg["targets"])]
    stops = [round(x / 100, 4) for x in floats(cfg["stops"])]
    holds = [x.strip() for x in cfg["max_holds"].split(",")]
    vcfg = {**analyze.SETTINGS, **{k: cfg[k] for k in ("vol_short", "vol_long", "vol_combine", "vol_sample_s")}}
    tick_thru = 0.0099 if cfg["exit_mode"] == "through" else -1e-9

    hist = Path(args.history)
    print("Loading windows ...", flush=True)
    windows = {w["ticker"]: w for w in analyze.load_windows(hist / "kalshi")}
    all_days = sorted({datetime.fromtimestamp(w["close"], timezone.utc).strftime("%Y-%m-%d") for w in windows.values()})
    min_day = all_days[-cfg["days"]] if cfg["days"] and cfg["days"] <= len(all_days) else ""
    print("Loading BRTI history ...", flush=True)
    brti = analyze.Brti(hist / "brti")
    if not brti:
        raise SystemExit("BRTI history is needed. Run the backfill with --brti first.")

    rules = [(tg, st, ho) for tg in (targets if cfg["target_pct"] <= 0 else [None]) for st in stops for ho in holds]
    res = defaultdict(RAcc)          # (rule, group, day) -> RAcc
    used, entries = 0, 0
    used_days = []
    print("Processing windows ...", flush=True)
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
                rows.append((datetime.fromisoformat(ct.replace("Z", "+00:00")).timestamp(), side == "yes", px))
        if not rows:
            continue
        rows.sort()
        used += 1
        used_days.append(day)
        o, c = w["open"], w["close"]
        outcome = 1.0 if w["yes"] else 0.0

        # per-second grids
        n_s = c - o + 1
        yes_max = [-1.0] * n_s          # highest price a YES taker paid in that second
        no_min = [2.0] * n_s            # lowest YES price a NO taker hit in that second
        for t, yes_t, px in rows:
            i = int(t) - o
            if 0 <= i < n_s:
                if yes_t:
                    if px > yes_max[i]:
                        yes_max[i] = px
                elif px < no_min[i]:
                    no_min[i] = px
        yt = [r[0] for r in rows if r[1]]
        yp = [r[2] for r in rows if r[1]]
        nt = [r[0] for r in rows if not r[1]]
        npx = [r[2] for r in rows if not r[1]]
        bid, ask, fair = [None] * n_s, [None] * n_s, [None] * n_s
        for i in range(n_s):
            s = o + i
            a = bisect.bisect_right(yt, s + 0.999) - 1
            b = bisect.bisect_right(nt, s + 0.999) - 1
            if a >= 0 and b >= 0 and s + 1 - yt[a] <= cfg["stale_s"] and s + 1 - nt[b] <= cfg["stale_s"] \
                    and 0 < npx[b] < yp[a] < 1:
                bid[i], ask[i] = npx[b], yp[a]
            if i % 5 == 0 and s < c:
                px = brti.at(s)
                vol, _ = analyze.combined_vol(None, s, vcfg, brti)
                if px is not None and vol is not None:
                    fair[i] = analyze.norm_cdf((px - w["target"]) / analyze.settle_sd(px, (c - s) / 60, vol, 0.0))
        for i in range(1, n_s):
            if fair[i] is None:
                fair[i] = fair[i - 1]

        # entries
        for idx, (t, yes_taker, px) in enumerate(rows):
            if idx % cfg["sample_every"]:
                continue
            i0 = int(t) - o
            minute = i0 // 60 + 1
            if not (cfg["min_minute"] <= minute <= cfg["max_minute"]) or i0 >= n_s - 1:
                continue
            long_yes = not yes_taker                    # resting bid filled
            if cfg["entry_mode"] == "sweep":
                # next trade on the same side must print at a worse price for us (level cleared)
                nxt = None
                for t2, y2, p2 in rows[idx + 1: idx + 40]:
                    if y2 == yes_taker:
                        nxt = p2
                        break
                if nxt is None or (long_yes and not nxt < px) or (not long_yes and not nxt > px):
                    continue
            fv = fair[i0]
            if fv is None:
                continue
            fair_edge = (fv - px) if long_yes else (px - fv)
            if fair_edge < cfg["min_fair_edge"]:
                continue
            entries += 1
            paid = px if long_yes else 1 - px            # price paid for the side we hold
            rate = cfg["maker_fee_rate"]
            fee_in = rate * paid * (1 - paid)
            groups = ["ALL",
                      "fair value " + ("a looks bad (<-2¢)" if fair_edge < -0.02 else "b -2..0¢" if fair_edge < 0
                                       else "c 0..2¢" if fair_edge < 0.02 else "d looks good (>2¢)"),
                      "minute " + ("01-05" if minute <= 5 else "06-10" if minute <= 10 else "11-14"),
                      f"price {min(int(paid * 10), 9) * 10:02d}-{min(int(paid * 10), 9) * 10 + 10}¢"]

            # one pass over the rest of the window: first second each target / stop is reached
            tgs = [tg if tg is not None else max(0.01, math.ceil(paid * cfg["target_pct"] * 100) / 100)
                   for tg in (targets if cfg["target_pct"] <= 0 else [None])]
            tp_at = [None] * len(tgs)
            sl_at = [None] * len(stops)
            sl_px = [None] * len(stops)
            last_q = None
            q_at = {}
            need_q = {n_s - 1 if h == "settle" else min(n_s - 1, i0 + int(h)) for h in holds}
            todo = len(tgs) + sum(1 for st in stops if st > 0)
            horizon = max(need_q)
            finite = [x for x in need_q if x < n_s - 1]
            last_needed = max(finite) if finite else i0
            for i in range(i0 + 1, horizon + 1):
                if long_yes:
                    hi = yes_max[i]
                    for k, tg in enumerate(tgs):
                        if tp_at[k] is None and hi >= px + tg + tick_thru:
                            tp_at[k] = i
                            todo -= 1
                    q = bid[i]
                    if q is not None:
                        last_q = q
                        for k, st in enumerate(stops):
                            if st > 0 and sl_at[k] is None and q <= px - st:
                                sl_at[k], sl_px[k] = i, q
                                todo -= 1
                else:
                    lo = no_min[i]
                    for k, tg in enumerate(tgs):
                        if tp_at[k] is None and lo <= px - tg - tick_thru:
                            tp_at[k] = i
                            todo -= 1
                    q = None if ask[i] is None else 1 - ask[i]
                    if ask[i] is not None:
                        last_q = q
                        for k, st in enumerate(stops):
                            if st > 0 and sl_at[k] is None and ask[i] >= px + st:
                                sl_at[k], sl_px[k] = i, q
                                todo -= 1
                if i in need_q:
                    q_at[i] = last_q
                if todo <= 0 and i >= last_needed:
                    break

            settle_val = (outcome if long_yes else 1 - outcome) - paid - fee_in
            for ti, tg in enumerate(tgs):
                for si, st in enumerate(stops):
                    for ho in holds:
                        limit = n_s - 1 if ho == "settle" else min(n_s - 1, i0 + int(ho))
                        t_tp = tp_at[ti] if tp_at[ti] is not None and tp_at[ti] <= limit else None
                        t_sl = sl_at[si] if st > 0 and sl_at[si] is not None and sl_at[si] <= limit else None
                        if t_tp is not None and (t_sl is None or t_tp <= t_sl):
                            exit_px = paid + tg
                            pnl = tg - fee_in - rate * exit_px * (1 - exit_px)
                        elif t_sl is not None:
                            ex = sl_px[si]
                            pnl = ex - paid - fee_in - analyze.taker_fee(ex, cfg["taker_fee"])
                        elif ho == "settle" or limit >= n_s - 1:
                            pnl = settle_val
                        else:
                            q = q_at.get(limit)
                            if q is None:
                                continue
                            pnl = q - paid - fee_in - analyze.taker_fee(q, cfg["taker_fee"])
                        rule = (targets[ti] if cfg["target_pct"] <= 0 else None, st, ho)
                        for g in groups:
                            res[(rule, g, day)].add_trade(tk, pnl)
        if used % 100 == 0:
            print(f"  {used} windows, {entries:,} sampled entries", flush=True)

    if not used:
        raise SystemExit("No windows with trades yet.")
    days_seen = sorted(set(used_days))
    split_day = days_seen[min(int(len(days_seen) * cfg["split"]), len(days_seen) - 1)]
    folded = defaultdict(RAcc)
    for (rule, g, day), acc in res.items():
        folded[(rule, g, "all")].merge(acc)
        folded[(rule, g, "earlier" if day < split_day else "later")].merge(acc)

    def rname(rule):
        tg, st, ho = rule
        t = f"+{tg * 100:.0f}¢" if tg is not None else f"+{cfg['target_pct']:.0%}"
        return f"{t:>5} {('none' if st == 0 else f'-{st * 100:.0f}¢'):>5} {ho:>7}"

    print("\n=== DATA ===")
    print("settings: " + "  ".join(f"{k}={v}" for k, v in cfg.items()))
    print(f"windows: {used} ({days_seen[0]} to {days_seen[-1]}), sampled entries: {entries:,}")
    print(f"earlier = before {split_day}, later = from {split_day} on")
    print("P&L per contract after fees. win = share of trades that made money. t clustered by window.\n")

    print("=== 1. RULES (all entries) ===")
    print(f"{'target':>5} {'stop':>5} {'hold':>7}   {'earlier: trades win avg t':>32}   {'later: trades win avg t':>32}")
    ranked = []
    for rule in rules:
        e, l = folded.get((rule, "ALL", "earlier")), folded.get((rule, "ALL", "later"))
        print(f"{rname(rule)}   {cell(e):>32}   {cell(l):>32}")
        a = folded.get((rule, "ALL", "all"))
        if a and a.n:
            ranked.append((min((e or RAcc()).result()[1] if e else -9, (l or RAcc()).result()[1] if l else -9), rule))

    best = max(ranked)[1] if ranked else None
    if best:
        print(f"\n=== 2. BEST RULE (judged by its weaker half): target {" ".join(rname(best).split()[:1])}, stop {rname(best).split()[1]}, hold {rname(best).split()[2]} — broken down ===")
        print(f"{'condition':>26} {'sample':>7}   {'trades win avg t':>32}")
        for g in sorted({g for (r, g, s) in folded if r == best and g != "ALL"}):
            for sample in ("all", "later"):
                print(f"{(g if sample == 'all' else ''):>26} {sample:>7}   {cell(folded.get((best, g, sample))):>32}")
    print("\nCaveats: entries/exits use real prints, but your order's queue position is unknown; compare")
    print("--entry-mode touch vs sweep and --exit-mode touch vs through to see how much that matters.")


if __name__ == "__main__":
    main()
