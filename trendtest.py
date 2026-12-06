#!/usr/bin/env python3
"""
BTC trend following, its own strategy (for the Coinbase perp, not Kalshi). Classic rules with textbook settings,
fixed before looking; nothing is tuned.

Data: Coinbase spot BTC-USD hourly candles since 2016 (public, no key), saved to history/coinbase_1h.csv.gz and
topped up on each run. Daily bars = UTC days.

Rules (long and short, like a perp allows; a long-only version too):
  S1 Breakout (daily)    long when the close beats the prior 20-day high, exit below the prior 10-day low;
                         short the mirror image
  S2 Momentum (daily)    long if the last 30 days' return is positive, short if negative; checked daily
  S3 Moving averages     long when the 9-day EMA is above the 50-day EMA, short when below
  S4 Breakout (hourly)   S1 on hours: 48-hour high / 24-hour low

Sizing: aim for 40% yearly volatility (BTC itself runs ~50-80%): position = 0.4 / BTC's last-30-day volatility,
at most 2x the account, reset daily. Signals use a closed bar and trade at the next bar's open.
Costs: fee + slippage on every change of position, at 0.05% (low tier) and 0.30% (retail-like) per side;
funding: longs pay 10% a year (perps usually cost longs), shorts receive nothing (cautious).

Run:  python trendtest.py > trendtest_out.txt 2>&1 < /dev/null &
Then: sed -n '/RESULTS/,$p' trendtest_out.txt
"""
import csv
import gzip
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

OUT = HERE / "history" / "coinbase_1h.csv.gz"
START = "2016-01-01"
TARGET_VOL, MAX_LEV = 0.40, 2.0
FUND_LONG = 0.10                       # per year, paid by longs
COSTS = (0.0005, 0.0030)               # per side, fraction of the position traded
SPLIT = 0.6


def log(*a):
    print(datetime.now().strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- data
def fetch_hourly():
    from backfill import COINBASE, Http
    rows = {}
    if OUT.exists():
        with gzip.open(OUT, "rt") as f:
            for r in csv.DictReader(f):
                rows[int(r["time"])] = tuple(float(r[k]) for k in ("open", "high", "low", "close", "volume"))
    t = max(rows) + 3600 if rows else int(datetime.strptime(START, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())
    now = int(time.time()) // 3600 * 3600
    http = Http(per_second=5)
    n0 = len(rows)
    while t < now:
        end = min(t + 300 * 3600, now)
        s = datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        e = datetime.fromtimestamp(end, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        try:
            page = http.get(f"{COINBASE}/products/BTC-USD/candles?granularity=3600&start={s}&end={e}")
        except Exception as err:          # noqa: BLE001
            log(f"  candles {s}: {err!r:.80}; skipping this chunk")
            page = []
        for c in page or []:
            ts, lo, hi, op, cl, vol = c
            if t <= ts < end:
                rows[int(ts)] = (float(op), float(hi), float(lo), float(cl), float(vol))
        t = end
        if len(rows) % 6000 < 300:
            log(f"  hourly candles: {len(rows):,} (up to {s[:10]})")
    if len(rows) != n0:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        tmp = OUT.with_suffix(".tmp")
        with gzip.open(tmp, "wt", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time", "open", "high", "low", "close", "volume"])
            for ts in sorted(rows):
                w.writerow([ts, *rows[ts]])
        tmp.replace(OUT)
    return rows


def bars(rows, step):
    """Aggregate hourly rows into bars of `step` seconds (3600 or 86400): list of (ts, open, high, low, close)."""
    out, cur = [], None
    for ts in sorted(rows):
        o, h, lo, c, _ = rows[ts]
        k = ts - ts % step
        if cur and cur[0] == k:
            cur[2], cur[3], cur[4] = max(cur[2], h), min(cur[3], lo), c
        else:
            if cur:
                out.append(tuple(cur))
            cur = [k, o, h, lo, c]
    if cur:
        out.append(tuple(cur))
    return out


# ---------------------------------------------------------------- signals: +1 long, -1 short, 0 flat, per bar close
def sig_breakout(b, enter, leave):
    s, pos = [0] * len(b), 0
    for i in range(enter, len(b)):
        c = b[i][4]
        hi_e = max(x[2] for x in b[i - enter:i])
        lo_e = min(x[3] for x in b[i - enter:i])
        hi_l = max(x[2] for x in b[i - leave:i])
        lo_l = min(x[3] for x in b[i - leave:i])
        if pos == 1 and c < lo_l:
            pos = 0
        elif pos == -1 and c > hi_l:
            pos = 0
        if pos == 0:
            if c > hi_e:
                pos = 1
            elif c < lo_e:
                pos = -1
        s[i] = pos
    return s


def sig_momentum(b, look):
    return [0] * look + [1 if b[i][4] > b[i - look][4] else -1 for i in range(look, len(b))]


def sig_ema3(b, spans):
    a = [2 / (n + 1) for n in spans]
    e = [b[0][4]] * 3
    s = [0] * len(b)
    for i in range(1, len(b)):
        c = b[i][4]
        e = [x + k * (c - x) for x, k in zip(e, a)]
        if i >= max(spans):
            s[i] = 1 if e[0] > e[1] > e[2] else -1 if e[0] < e[1] < e[2] else 0
    return s


def sig_ema(b, fast, slow):
    s, ef, es = [0] * len(b), b[0][4], b[0][4]
    af, as_ = 2 / (fast + 1), 2 / (slow + 1)
    for i in range(1, len(b)):
        c = b[i][4]
        ef += af * (c - ef)
        es += as_ * (c - es)
        s[i] = (1 if ef > es else -1) if i >= slow else 0
    return s


# ---------------------------------------------------------------- simulation
def realized_vol(b, i, n, per_year):
    if i < n + 1:
        return None
    r = [math.log(b[k][4] / b[k - 1][4]) for k in range(i - n + 1, i + 1)]
    m = sum(r) / n
    return math.sqrt(sum((x - m) ** 2 for x in r) / (n - 1) * per_year)


def vol_series(b, n, per_year):
    out = [None] * len(b)
    r = [0.0] + [math.log(b[k][4] / b[k - 1][4]) for k in range(1, len(b))]
    s1 = s2 = 0.0
    for i in range(1, len(b)):
        s1 += r[i]
        s2 += r[i] * r[i]
        if i > n:
            s1 -= r[i - n]
            s2 -= r[i - n] * r[i - n]
        if i >= n + 1:
            var = (s2 - s1 * s1 / n) / (n - 1)
            out[i] = math.sqrt(max(var, 0.0) * per_year)
    return out


_VOLS = {}


def simulate(b, sig, per_year, vol_n, cost, long_only=False, fund=True):
    """Returns per-bar account returns (aligned with b) and trades [(entry_i, exit_i, side, return)]."""
    key = (id(b), vol_n)
    if key not in _VOLS:
        _VOLS[key] = vol_series(b, vol_n, per_year)
    vols = _VOLS[key]
    rets, w, trades, open_t = [0.0] * len(b), 0.0, [], None
    acc_in_trade = 1.0
    for i in range(1, len(b)):
        # position chosen at the close of bar i-1 earns bar i's move (open-to-close ~ close-to-close here)
        r_btc = b[i][4] / b[i - 1][4] - 1
        r = w * r_btc
        if fund and w > 0:
            r -= w * FUND_LONG / per_year
        # new target position from bar i's close
        s = sig[i]
        if long_only and s < 0:
            s = 0
        v = vols[i]
        tgt = 0.0 if (s == 0 or not v) else s * min(MAX_LEV, TARGET_VOL / v)
        r -= abs(tgt - w) * cost
        rets[i] = r
        # trade bookkeeping (by side changes)
        side_old = (w > 0) - (w < 0)
        side_new = (tgt > 0) - (tgt < 0)
        if open_t is not None:
            acc_in_trade *= 1 + r
        if side_new != side_old:
            if open_t is not None:
                trades.append((open_t[0], i, open_t[1], acc_in_trade - 1))
                open_t = None
            if side_new != 0:
                open_t, acc_in_trade = (i, side_new), 1.0
        w = tgt
    return rets, trades


def stats(rets, per_year):
    rets = [r for r in rets]
    n = len(rets)
    if n < 2:
        return None
    eq, peak, dd, ups = 1.0, 1.0, 0.0, []
    for r in rets:
        eq *= 1 + r
        peak = max(peak, eq)
        dd = min(dd, eq / peak - 1)
    years = n / per_year
    cagr = eq ** (1 / years) - 1 if eq > 0 else -1
    m = sum(rets) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in rets) / (n - 1))
    sharpe = m / sd * math.sqrt(per_year) if sd else 0
    return {"cagr": cagr, "vol": sd * math.sqrt(per_year), "sharpe": sharpe, "dd": dd, "mult": eq}


def fmt(st):
    if not st:
        return "n/a"
    return (f"{st['cagr']:+7.1%}/yr  vol {st['vol']:5.1%}  Sharpe {st['sharpe']:5.2f}  worst drop {st['dd']:6.1%}  "
            f"x{st['mult']:.2f}")


def main():
    log("fetching / updating Coinbase hourly candles ...")
    rows = fetch_hourly()
    if len(rows) < 24 * 400:
        print(f"only {len(rows)} hourly candles; need more history")
        return
    day = bars(rows, 86400)
    hour = bars(rows, 3600)
    log(f"{len(day):,} days, {len(hour):,} hours")
    systems = [
        ("S1 Breakout 20/10 (daily)", day, sig_breakout(day, 20, 10), 365, 30),
        ("S2 Momentum 30-day (daily)", day, sig_momentum(day, 30), 365, 30),
        ("S3 EMA 9/50 (daily)", day, sig_ema(day, 9, 50), 365, 30),
        ("S4 Breakout 48h/24h (hourly)", hour, sig_breakout(hour, 48, 24), 8760, 720),
    ]

    print("\nRESULTS")
    d0 = datetime.fromtimestamp(day[0][0], timezone.utc)
    d1 = datetime.fromtimestamp(day[-1][0], timezone.utc)
    print(f"BTC-USD {d0:%Y-%m-%d} to {d1:%Y-%m-%d}. Sizing aims at {TARGET_VOL:.0%} yearly volatility, max {MAX_LEV:.0f}x."
          f" Longs pay {FUND_LONG:.0%}/yr funding.")
    bh = [0.0] + [day[i][4] / day[i - 1][4] - 1 for i in range(1, len(day))]
    print(f"\n   Buy and hold BTC (for comparison):            {fmt(stats(bh, 365))}")

    split_ts = day[int(len(day) * SPLIT)][0]
    print(f"\n== 1. Whole period, and each half (first 60% / last 40%, split at {datetime.fromtimestamp(split_ts, timezone.utc):%Y-%m-%d})")
    keep = {}
    for name, b, sig, py, vn in systems:
        print(f"\n   {name}")
        for cost in COSTS:
            for lo in (False, True):
                rets, trades = simulate(b, sig, py, vn, cost, long_only=lo)
                if cost == COSTS[0] and not lo:
                    keep[name] = (b, rets, trades, py)
                first = [r for r, x in zip(rets, b) if x[0] < split_ts]
                last = [r for r, x in zip(rets, b) if x[0] >= split_ts]
                lab = f"{'long only ' if lo else 'long+short'} cost {cost:.2%}"
                print(f"      {lab:<26} all {fmt(stats(rets, py))}")
                print(f"      {'':<26} 1st {fmt(stats(first, py))}")
                print(f"      {'':<26} 2nd {fmt(stats(last, py))}")

    print(f"\n== 2. Trades (long+short, cost {COSTS[0]:.2%})")
    for name, (b, rets, trades, py) in keep.items():
        if not trades:
            continue
        n = len(trades)
        wins = [t[3] for t in trades if t[3] > 0]
        losses = [t[3] for t in trades if t[3] <= 0]
        yrs = len(b) / py
        hold = sum(t[1] - t[0] for t in trades) / n * (24 if py == 365 else 1)
        streak = best = 0
        for t in trades:
            streak = streak + 1 if t[3] <= 0 else 0
            best = max(best, streak)
        print(f"   {name:<30} {n / yrs:5.1f} trades/yr  won {len(wins) / n:5.1%}  avg win {sum(wins) / max(1, len(wins)):+6.1%}"
              f"  avg loss {sum(losses) / max(1, len(losses)):+6.1%}  avg hold {hold:6.0f} h  longest losing run {best}")

    print(f"\n== 3. By year (long+short, cost {COSTS[0]:.2%})")
    names = list(keep)
    years = sorted({datetime.fromtimestamp(x[0], timezone.utc).year for x in day})
    print("   year    BTC     " + "  ".join(f"{n[:2]:>7}" for n in names))
    for y in years:
        line = []
        for n in names:
            b, rets, _, py = keep[n]
            yr = [r for r, x in zip(rets, b) if datetime.fromtimestamp(x[0], timezone.utc).year == y]
            m = 1.0
            for r in yr:
                m *= 1 + r
            line.append(f"{m - 1:+7.0%}")
        by = [r for r, x in zip(bh, day) if datetime.fromtimestamp(x[0], timezone.utc).year == y]
        mb = 1.0
        for r in by:
            mb *= 1 + r
        print(f"   {y}  {mb - 1:+6.0%}   " + "  ".join(line))

    print("\n== 4. Calm vs wild markets (daily systems; BTC's 30-day volatility vs its 1-year median)")
    vols = [realized_vol(day, i, 30, 365) for i in range(len(day))]
    wild = [False] * len(day)
    for i in range(365, len(day)):
        past = sorted(v for v in vols[i - 365:i] if v)
        if past and vols[i]:
            wild[i] = vols[i] >= 1.5 * past[len(past) // 2]
    print(f"   wild days (vol >= 1.5x median): {sum(wild)} of {len(day) - 365}")
    for name in names:
        b, rets, _, py = keep[name]
        if py != 365:
            continue
        cw = [rets[i] for i in range(365, len(day)) if wild[i - 1]]
        cc = [rets[i] for i in range(365, len(day)) if not wild[i - 1]]
        f = lambda xs: (sum(xs) / len(xs) * 365) if xs else 0
        print(f"   {name:<30} average yearly-rate return on calm days {f(cc):+7.1%}, on wild days {f(cw):+7.1%}")

    print("\n== 5. Recent (long+short, cost 0.05%)")
    for name, (b, rets, _, py) in keep.items():
        for label, secs in (("last 90 days", 90 * 86400), ("last 14 days", 14 * 86400)):
            cut = b[-1][0] - secs
            m = 1.0
            for r, x in zip(rets, b):
                if x[0] > cut:
                    m *= 1 + r
            print(f"   {name:<30} {label}: {m - 1:+6.1%}")
    m90 = day[-1][4] / day[-91][4] - 1 if len(day) > 91 else 0
    m14 = day[-1][4] / day[-15][4] - 1 if len(day) > 15 else 0
    print(f"   BTC itself: last 90 days {m90:+.1%}, last 14 days {m14:+.1%}")
    print("\n   A system only counts if it does well in BOTH halves at the higher cost, not just overall.")


if __name__ == "__main__":
    main()
