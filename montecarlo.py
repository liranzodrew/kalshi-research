#!/usr/bin/env python3
"""
Month-ahead odds for any list of binary-contract trades: what a strategy's next 30 days could look like.

Input: a CSV of trades, one row per trade, with these columns (extra columns are ignored):
  close_ts   when the trade settled (unix seconds or ISO 8601)
  price      price paid per contract, 0-1 (e.g. 0.93)
  won        1 if the contract settled in your favour, 0 if not
  exit       optional: price the position was sold at before settlement (0-1); blank = held to settlement

Three ways to build "months" from the trades:
  1. Rolling 30-day stretches of the real history (one per start day): what actually happened.
  2. Trades shuffled: each simulated month draws the average monthly number of trades at random.
     Spreads losses evenly, so it is the optimistic resampling.
  3. Days shuffled: each simulated month strings together 30 random real days. Keeps bad days'
     clusters of losses together, so it is the cautious resampling.

For each, two money paths:
  * compounding: start from --start dollars and stake --stake of the balance on every trade
  * fixed size:  --contracts contracts on every trade, optionally with a fill rate and slippage

Fees use Kalshi's taker formula, ceil(0.07 * n * p * (1 - p)) cents per order.
--shift raises every entry price (e.g. 0.01 = 1c) to test how the results hold up if prices rise.

Run:   python montecarlo.py trades.csv --stake 0.25 --contracts 2000
Demo:  python montecarlo.py --demo        (random made-up trades, just to see the output)
"""

import argparse
import csv
import math
import random
from collections import defaultdict
from datetime import datetime


def fee_order(n, p):
    """Taker fee in dollars for one order of n contracts at price p (rounded up to the cent)."""
    return math.ceil(0.07 * n * p * (1 - p) * 100 - 1e-9) / 100


def fee_c(p):
    return 0.07 * p * (1 - p)


def parse_ts(s):
    s = str(s).strip()
    try:
        return float(s)
    except ValueError:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def load(path):
    out = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            ex = (r.get("exit") or "").strip()
            out.append({"close": parse_ts(r["close_ts"]), "price": float(r["price"]),
                        "won": str(r["won"]).strip() in ("1", "true", "True", "yes"),
                        "ex": float(ex) if ex else None})
    out.sort(key=lambda t: t["close"])
    return out


def demo_trades(seed=1, days=90, per_day=12):
    """Made-up trades: coin-flip-ish prices, true win rate 5 points above the price. Not real data."""
    rnd = random.Random(seed)
    t0, out = 1.7e9, []
    for d in range(days):
        for _ in range(rnd.randint(per_day // 2, per_day * 3 // 2)):
            p = round(rnd.uniform(0.35, 0.65), 2)
            out.append({"close": t0 + d * 86400 + rnd.uniform(0, 86400), "price": p,
                        "won": rnd.random() < p + 0.05, "ex": None})
    return sorted(out, key=lambda t: t["close"])


def per_contract(t, shift):
    p = min(0.99, t["price"] + shift)
    got = (t["ex"] - fee_c(t["ex"])) if t["ex"] is not None else (1.0 if t["won"] else 0.0)
    return got - p - fee_c(p)


def compound(trades, shift, start, stake):
    bal, peak, dd = start, start, 0.0
    for t in trades:
        p = min(0.99, t["price"] + shift)
        n = int(stake * bal / p)
        while n > 0 and n * p + fee_order(n, p) > stake * bal:
            n -= 1
        if n >= 1:
            got = (n * t["ex"] - fee_order(n, t["ex"])) if t["ex"] is not None else (n if t["won"] else 0)
            bal += got - n * p - fee_order(n, p)
        peak = max(peak, bal)
        dd = max(dd, 1 - bal / peak)
    return bal, dd


def fixed(trades, shift, n, fill, slip):
    return sum(n * fill * (per_contract(t, shift) - slip) for t in trades)


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(round(p * (len(xs) - 1)))))]


def report(label, months, a):
    ends, dds = zip(*(compound(m, a.shift, a.start, a.stake) for m in months))
    pr = [fixed(m, a.shift, a.contracts, a.fill, a.slip) for m in months]
    ps = [(0.01, "1 in 100 bad"), (0.10, "1 in 10 bad"), (0.50, "median"), (0.90, "1 in 10 good"), (0.99, "1 in 100 good")]
    print(f"   {label}  ({len(months):,} months)")
    print(f"      from ${a.start:,.0f} at {a.stake:.0%} stakes: worst ${min(ends):,.0f}  " +
          "  ".join(f"{n} ${q(ends, p):,.0f}" for p, n in ps) + f"  best ${max(ends):,.0f}")
    print(f"         ended below start {sum(e < a.start for e in ends) / len(ends):.1%}   "
          f"typical worst drop {q(dds, 0.5):.0%}, 1 in 10 worse than {q(dds, 0.9):.0%}")
    print(f"      {a.contracts:,} contracts a trade: worst ${min(pr):,.0f}  " +
          "  ".join(f"{n} ${q(pr, p):,.0f}" for p, n in ps) + f"  best ${max(pr):,.0f}"
          f"   losing month {sum(x < 0 for x in pr) / len(pr):.1%}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="?", help="trades CSV (see above)")
    ap.add_argument("--demo", action="store_true", help="use made-up trades instead of a CSV")
    ap.add_argument("--start", type=float, default=1000.0, help="starting balance for compounding")
    ap.add_argument("--stake", type=float, default=0.25, help="share of the balance staked per trade")
    ap.add_argument("--contracts", type=int, default=1000, help="contracts per trade for the fixed-size path")
    ap.add_argument("--fill", type=float, default=1.0, help="share of each fixed-size order that fills")
    ap.add_argument("--slip", type=float, default=0.0, help="slippage per contract, dollars (0.01 = 1c)")
    ap.add_argument("--shift", type=float, default=0.0, help="raise every entry price by this much")
    ap.add_argument("--sims", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    if not a.csv and not a.demo:
        ap.error("give a trades CSV or --demo")
    tr = demo_trades() if a.demo else load(a.csv)
    if not tr:
        raise SystemExit("no trades")
    t0, t1 = tr[0]["close"], tr[-1]["close"]
    ndays = int((t1 - t0) // 86400) + 1
    rnd = random.Random(a.seed)
    pc = [per_contract(t, a.shift) for t in tr]
    m = sum(pc) / len(pc)
    se = math.sqrt(sum((x - m) ** 2 for x in pc) / max(1, len(pc) - 1) / len(pc))
    print(f"{len(tr):,} trades over {ndays} days{' (DEMO DATA)' if a.demo else ''}; "
          f"per contract after fees {m * 100:+.2f}c (+/-{se * 100:.2f}c){f', entries raised {a.shift * 100:.1f}c' if a.shift else ''}\n")

    print("1. Rolling 30-day stretches of the real history")
    rolling = []
    d = 0
    while t0 + (d + 30) * 86400 <= t1 + 1:
        rolling.append([t for t in tr if t0 + d * 86400 <= t["close"] < t0 + (d + 30) * 86400])
        d += 1
    if rolling:
        report("rolling", rolling, a)
    else:
        print("   fewer than 30 days of trades: skipped")

    per_month = len(tr) / max(1.0, (t1 - t0) / 86400) * 30
    by_day = defaultdict(list)
    for t in tr:
        by_day[int((t["close"] - t0) // 86400)].append(t)
    days = [by_day.get(i, []) for i in range(ndays)]
    shuffled, dayblocks = [], []
    for _ in range(a.sims):
        k = int(per_month) + (1 if rnd.random() < per_month - int(per_month) else 0)
        shuffled.append(rnd.choices(tr, k=k))
        dayblocks.append([t for dd in rnd.choices(days, k=30) for t in dd])
    print(f"\n2. Randomized months (about {per_month:.0f} trades a month)")
    report("trades shuffled", shuffled, a)
    report("days shuffled (keeps bad days together)", dayblocks, a)
    print("\nResampling assumes the coming months look like the history you gave it.")


if __name__ == "__main__":
    main()
