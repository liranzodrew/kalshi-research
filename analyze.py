#!/usr/bin/env python3
"""
Fair-value model + mispricing check for KXBTC15M, on the backfilled history.

For every past window and every minute inside it, the model estimates
P(YES) = P(final-minute BRTI average >= target) from:
  * distance from the current price to the target
  * time left
  * BTC volatility (spike-aware: short and long lookbacks, OHLC-based by default)
  * the 60-second averaging at settlement
  * the small, noisy gap between Coinbase (our price source) and BRTI

It then compares the model with the market's YES bid/ask at that minute and asks:
  1. Is the model calibrated? (when it says 70%, does YES win ~70%?)  Same for the market.
  2. How often does the market misprice by more than the taker fee?
  3. If you had bought those mispricings at the ask and held to settlement, what happened?
  4. Does that hold up during volatility / volume spikes?

TUNING: every setting lives in SETTINGS below and can be overridden from the command line,
e.g.  --vol-short 10 --vol-combine blend.  To compare several settings in one go:
      --sweep "vol_method=close,parkinson; vol_short=10,15,30"

Pure standard library, nothing to install.
Run:  python analyze.py
"""

import argparse
import csv
import gzip
import itertools
import json
import math
import os
from array import array
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent

# --------------------------------------------------------------------------
# SETTINGS  (defaults; every one can be overridden with --name-with-dashes)
# --------------------------------------------------------------------------
SETTINGS = {
    # price source
    "price_source": "brti",      # brti (exact settlement index, if downloaded) | coinbase
    "vol_sample_s": 5,           # brti only: volatility from returns over this many seconds
    "brti_noise": 0.0,           # brti only: extra USD noise allowance (0 = none needed)
    # volatility
    "vol_method": "parkinson",   # coinbase only: close | parkinson | garman_klass
    "vol_short": 15,             # minutes, fast-reacting estimate
    "vol_long": 60,              # minutes, stable estimate
    "vol_combine": "max",        # max | short | long | blend
    "vol_blend_weight": 0.5,     # weight on the short estimate when vol_combine = blend
    # spike measures (used for the breakdown and the optional filters)
    "volume_short": 5,           # minutes of recent volume ...
    "volume_long": 60,           # ... compared with this baseline
    # filters on trades (0 = off)
    "max_vol_ratio": 0.0,        # skip trades when short vol / long vol is above this
    "max_volume_ratio": 0.0,     # skip trades when recent volume / baseline is above this
    "min_minute": 1,             # only trade from this minute of the window ...
    "max_minute": 14,            # ... up to this one
    # Coinbase-vs-BRTI gap
    "basis_lookback": 96,        # windows used to estimate the gap
    # evaluation
    "fee": "exact",              # exact (multi-contract order) | cent (rounded up per single contract)
    "split": 0.6,                # share of days in the earlier (fitting) half
    "scale": 0.0,                # fix the uncertainty scale (0 = fit it on the earlier half)
    "breakdown_threshold": 0.02, # edge threshold used for the breakdown tables and the CSV
}
CHOICES = {"price_source": ["brti", "coinbase"], "vol_method": ["close", "parkinson", "garman_klass"],
           "vol_combine": ["max", "short", "long", "blend"], "fee": ["exact", "cent"]}


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def iso_ts(s):
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()) if s else None


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def gz_lines(path):
    try:
        with gzip.open(path, "rb") as g:
            for line in g:
                if line.endswith(b"\n"):
                    yield line
    except (EOFError, OSError):
        return   # file cut off by an earlier stop: complete lines were already yielded


def quote_close(q):
    """Candle close price in dollars. Live candles use 'close_dollars'; archived (historical-tier)
    candles use 'close'. Values above 1 are treated as cents."""
    q = q or {}
    v = num(q.get("close_dollars"))
    if v is None:
        v = num(q.get("close"))
    if v is not None and v > 1:
        v /= 100
    return v


def load_windows(folder: Path):
    windows = {}
    for f in sorted(folder.glob("*.jsonl.gz")):
        for line in gz_lines(f):
            r = json.loads(line)
            m = r.get("market") or {}
            if not r.get("candles") and r["ticker"] in windows:
                continue
            open_ts, close_ts = iso_ts(m.get("open_time")), iso_ts(m.get("close_time"))
            target = num(m.get("floor_strike"))
            if not (open_ts and close_ts and target) or m.get("result") not in ("yes", "no"):
                continue
            candles = {}
            for c in r.get("candles") or []:
                candles[int(c["end_period_ts"])] = (quote_close(c.get("yes_bid")), quote_close(c.get("yes_ask")))
            windows[r["ticker"]] = {
                "ticker": r["ticker"], "tier": r.get("tier", "live"),
                "open": open_ts, "close": close_ts, "target": target,
                "yes": m["result"] == "yes", "exp": num(m.get("expiration_value")), "candles": candles,
            }
    return sorted(windows.values(), key=lambda w: w["close"])


def load_coinbase(folder: Path):
    """minute start ts -> (open, high, low, close, volume)"""
    px = {}
    for f in sorted(folder.glob("*.csv.gz")):
        with gzip.open(f, "rt") as g:
            for row in csv.DictReader(g):
                px[int(float(row["time"]))] = (float(row["open"]), float(row["high"]), float(row["low"]),
                                              float(row["close"]), float(row["volume"]))
    return px


# --------------------------------------------------------------------------
# BRTI history: one value per second, cached as a compact binary file
# --------------------------------------------------------------------------

NAN = float("nan")


class Brti:
    def __init__(self, folder: Path):
        self.files = sorted(folder.glob("*/*.json.gz"))
        self.start = self.n = 0
        self.v = array("d")
        self._k = None
        if not self.files:
            return
        def hour_ts(f):
            return int(datetime.strptime(f"{f.parent.name} {f.name[:2]}", "%Y-%m-%d %H")
                       .replace(tzinfo=timezone.utc).timestamp())
        self.start = hour_ts(self.files[0])
        self.n = hour_ts(self.files[-1]) + 3600 - self.start
        cache, meta = folder / "brti_1s.bin", folder / "brti_1s.json"
        stamp = {"start": self.start, "n": self.n, "files": len(self.files),
                 "newest": max(os.path.getmtime(f) for f in self.files)}
        if cache.exists() and meta.exists() and json.loads(meta.read_text()) == stamp:
            with open(cache, "rb") as fh:
                self.v.fromfile(fh, self.n)
            return
        print(f"  building 1-second BRTI series from {len(self.files)} hour files (cached afterwards) ...",
              flush=True)
        self.v = array("d", [NAN]) * self.n
        for f in self.files:
            try:
                payload = (json.loads(gzip.open(f).read()).get("data") or {}).get("payload") or []
            except (ValueError, OSError, EOFError):
                continue
            for pt in payload:
                t = pt.get("time")
                if t is not None and t % 1000 == 0:
                    i = t // 1000 - self.start
                    if 0 <= i < self.n:
                        self.v[i] = float(pt["value"])
        with open(cache, "wb") as fh:
            self.v.tofile(fh)
        meta.write_text(json.dumps(stamp))

    def __bool__(self):
        return self.n > 0

    def at(self, ts):
        """Value at second ts, or the latest within 5 seconds before it."""
        for back in range(6):
            i = ts - back - self.start
            if 0 <= i < self.n and self.v[i] == self.v[i]:
                return self.v[i]
        return None

    def mean(self, a, b):
        """Average of the per-second values for seconds a..b-1 (None if more than 5 missing)."""
        vals = [self.v[i - self.start] for i in range(a, b) if 0 <= i - self.start < self.n]
        vals = [x for x in vals if x == x]
        return sum(vals) / len(vals) if len(vals) >= (b - a) - 5 else None

    def prepare_vol(self, k):
        """Prefix sums of squared k-second log returns, so any window's volatility is O(1)."""
        if self._k == k:
            return
        self._k = k
        self.ps, self.pc = array("d", [0.0]) * (self.n + 1), array("q", [0]) * (self.n + 1)
        v, ps, pc = self.v, self.ps, self.pc
        acc, cnt = 0.0, 0
        for i in range(self.n):
            if i >= k:
                a, b = v[i], v[i - k]
                if a == a and b == b and a > 0 and b > 0:
                    r = math.log(a / b)
                    acc += r * r
                    cnt += 1
            ps[i + 1], pc[i + 1] = acc, cnt
        self._k = k

    def vol(self, ts, minutes, k):
        """Per-minute volatility from the `minutes` minutes before ts."""
        self.prepare_vol(k)
        i1, i0 = ts - self.start, ts - 60 * minutes - self.start
        if i0 < 0 or i1 > self.n:
            return None
        c = self.pc[i1] - self.pc[i0]
        if c < 0.6 * minutes * 60:
            return None
        return max(math.sqrt((self.ps[i1] - self.ps[i0]) / c * 60 / k), 1e-5)


# --------------------------------------------------------------------------
# Prices, volatility and spike measures
# --------------------------------------------------------------------------

LN2 = math.log(2)


class Prices:
    def __init__(self, px):
        self.px = px
        self.var = {m: {} for m in CHOICES["vol_method"]}   # minute start -> per-minute variance
        for t, (o, h, l, c, _) in px.items():
            if h > 0 and l > 0:
                hl = math.log(h / l)
                self.var["parkinson"][t] = hl * hl / (4 * LN2)
                if o > 0 and c > 0:
                    co = math.log(c / o)
                    self.var["garman_klass"][t] = max(0.5 * hl * hl - (2 * LN2 - 1) * co * co, 0.0)
            prev = px.get(t - 60)
            if prev and prev[3] > 0 and c > 0:
                r = math.log(c / prev[3])
                self.var["close"][t] = r * r

    def price_at(self, ts):
        """BTC price at the instant ts = close of the minute that ends at ts."""
        c = self.px.get(ts - 60)
        return c[3] if c else None

    def minute_avg(self, start):
        c = self.px.get(start)
        return sum(c[:4]) / 4 if c else None

    def vol(self, ts, minutes, method):
        """Per-minute volatility from the `minutes` minutes before ts (None if too little data)."""
        series = self.var[method]
        vals = [series[t] for t in range(ts - 60 * minutes, ts, 60) if t in series]
        if len(vals) < max(3, minutes * 0.6):
            return None
        return max(math.sqrt(sum(vals) / len(vals)), 1e-5)

    def volume(self, ts, minutes):
        vals = [self.px[t][4] for t in range(ts - 60 * minutes, ts, 60) if t in self.px]
        return sum(vals) / len(vals) if vals else None


def combined_vol(prices, ts, cfg, brti=None):
    if brti is not None:
        short = brti.vol(ts, cfg["vol_short"], cfg["vol_sample_s"])
        long = brti.vol(ts, cfg["vol_long"], cfg["vol_sample_s"])
    else:
        short = prices.vol(ts, cfg["vol_short"], cfg["vol_method"])
        long = prices.vol(ts, cfg["vol_long"], cfg["vol_method"])
    if short is None or long is None:
        return None, None
    how = cfg["vol_combine"]
    if how == "max":
        v = max(short, long)
    elif how == "short":
        v = short
    elif how == "long":
        v = long
    else:
        w = cfg["vol_blend_weight"]
        v = math.sqrt(w * short ** 2 + (1 - w) * long ** 2)
    return v, short / long


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------

def norm_cdf(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def taker_fee(p, mode):
    fee = 0.07 * p * (1 - p)
    return math.ceil(fee * 100 - 1e-9) / 100 if mode == "cent" else fee


def settle_sd(price, tau_min, vol, basis_sd):
    """Std dev (USD) of the final-minute average around today's price: diffusion over the
    remaining minutes with the last minute averaged (1/3 of a minute's variance), plus the
    Coinbase-vs-BRTI measurement noise."""
    return math.sqrt((price * vol) ** 2 * max(tau_min - 2 / 3, 1 / 3) + basis_sd ** 2) or 1e-9


def fit_scale(rows):
    """One number fitted on the earlier half only: how much to stretch or shrink the model's
    uncertainty so its probabilities match outcomes (minimum log loss)."""
    best = (float("inf"), 1.0)
    for m in [x / 20 for x in range(8, 41)]:          # 0.40 .. 2.00
        loss = 0.0
        for r in rows:
            p = min(max(norm_cdf(r["dist"] / (m * r["sd"])), 1e-6), 1 - 1e-6)
            loss -= math.log(p if r["yes"] else 1 - p)
        best = min(best, (loss, m))
    return best[1]


def build_rows(windows, prices, cfg, brti=None):
    use_brti = cfg["price_source"] == "brti" and bool(brti)
    rows, basis_hist, close_gaps = [], [], []
    skipped = defaultdict(int)
    for w in windows:
        if use_brti:
            basis, basis_sd = 0.0, cfg["brti_noise"]
            # how well can we reconstruct Kalshi's own numbers from the BRTI history?
            for name, a, b, actual in (("settle (C-60..C-1)", w["close"] - 60, w["close"], w["exp"]),
                                       ("settle (C-59..C)", w["close"] - 59, w["close"] + 1, w["exp"]),
                                       ("target (O-60..O-1)", w["open"] - 60, w["open"], w["target"]),
                                       ("target (O-59..O)", w["open"] - 59, w["open"] + 1, w["target"])):
                est = brti.mean(a, b)
                if est is not None and actual is not None:
                    close_gaps.append((name, actual - est))
        else:
            cb_open = prices.minute_avg(w["open"] - 60)
            cb_close = prices.minute_avg(w["close"] - 60)
            if w["exp"] and cb_close:
                close_gaps.append(("settle vs coinbase final minute", w["exp"] - cb_close))
            if len(basis_hist) < 20:
                if cb_open:
                    basis_hist.append(w["target"] - cb_open)
                skipped["warming up basis"] += 1
                continue
            recent = basis_hist[-cfg["basis_lookback"]:]
            basis = statistics.median(recent)
            basis_sd = max(1.4826 * statistics.median(abs(b - basis) for b in recent), 0.5)

        for k in range(1, 15):
            ts = w["open"] + 60 * k
            q = w["candles"].get(ts)
            if not q or q[0] is None or q[1] is None or not (0 < q[0] < q[1] < 1):
                skipped["no two-sided quote"] += 1
                continue
            s = brti.at(ts) if use_brti else prices.price_at(ts)
            vol, vol_ratio = combined_vol(prices, ts, cfg, brti if use_brti else None)
            v_now, v_base = prices.volume(ts, cfg["volume_short"]), prices.volume(ts, cfg["volume_long"])
            if s is None or vol is None:
                skipped["no price/vol data"] += 1
                continue
            tau = (w["close"] - ts) / 60
            rows.append({"ticker": w["ticker"], "ts": ts, "minute": k, "tau": tau,
                         "sd": settle_sd(s, tau, vol, basis_sd), "dist": s + basis - w["target"],
                         "bid": q[0], "ask": q[1], "mid": (q[0] + q[1]) / 2, "yes": w["yes"],
                         "vol_bp": vol * 1e4, "vol_ratio": vol_ratio,
                         "volume_ratio": (v_now / v_base) if v_now is not None and v_base else 1.0,
                         "day": datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d")})
        if not use_brti and cb_open:
            basis_hist.append(w["target"] - cb_open)
    return rows, skipped, close_gaps


def split_and_fit(rows, cfg):
    days = sorted({r["day"] for r in rows})
    cut = days[min(int(len(days) * cfg["split"]), len(days) - 1)]
    early = [r for r in rows if r["day"] < cut]
    late = [r for r in rows if r["day"] >= cut]
    scale = cfg["scale"] or fit_scale(early or rows)
    for r in rows:
        r["p"] = norm_cdf(r["dist"] / (scale * r["sd"]))
    return cut, early, late, scale


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------

def brier(pairs):
    return sum((p - y) ** 2 for p, y in pairs) / len(pairs) if pairs else float("nan")


def calibration(rows, key):
    bins = defaultdict(list)
    for r in rows:
        bins[min(int(r[key] * 10), 9)].append(r)
    return [(f"{b * 10:>3}-{b * 10 + 10}%", len(bins[b]), sum(r[key] for r in bins[b]) / len(bins[b]),
             sum(r["yes"] for r in bins[b]) / len(bins[b])) for b in range(10) if bins.get(b)]


def passes_filters(r, cfg):
    if not (cfg["min_minute"] <= r["minute"] <= cfg["max_minute"]):
        return False
    if cfg["max_vol_ratio"] and r["vol_ratio"] > cfg["max_vol_ratio"]:
        return False
    if cfg["max_volume_ratio"] and r["volume_ratio"] > cfg["max_volume_ratio"]:
        return False
    return True


def signals(rows, edge_min, cfg):
    """Taker entries where model value beats the price paid plus fee. Hold to settlement."""
    out = []
    for r in rows:
        if not passes_filters(r, cfg):
            continue
        fee_y = taker_fee(r["ask"], cfg["fee"])
        edge_y = r["p"] - r["ask"] - fee_y
        no_ask = 1 - r["bid"]
        fee_n = taker_fee(no_ask, cfg["fee"])
        edge_n = (1 - r["p"]) - no_ask - fee_n
        if edge_y > edge_min and edge_y >= edge_n:
            out.append({**r, "side": "YES", "cost": r["ask"], "fee": fee_y, "edge": edge_y,
                        "pnl": (1.0 if r["yes"] else 0.0) - r["ask"] - fee_y})
        elif edge_n > edge_min:
            out.append({**r, "side": "NO", "cost": no_ask, "fee": fee_n, "edge": edge_n,
                        "pnl": (0.0 if r["yes"] else 1.0) - no_ask - fee_n})
    return out


def first_per_window(sigs):
    seen, out = set(), []
    for s in sorted(sigs, key=lambda s: s["ts"]):
        if s["ticker"] not in seen:
            seen.add(s["ticker"])
            out.append(s)
    return out


def summary(sigs):
    if not sigs:
        return 0, float("nan"), float("nan"), float("nan"), float("nan"), 0.0
    pnl = [s["pnl"] for s in sigs]
    mean = sum(pnl) / len(pnl)
    sd = statistics.pstdev(pnl)
    t = mean / (sd / math.sqrt(len(pnl))) if sd > 0 else float("nan")
    win = sum(1 for s in sigs if s["pnl"] > 0) / len(sigs)
    cost = sum(s["cost"] for s in sigs) / len(sigs)
    return len(sigs), win, cost, mean, t, sum(pnl)


def fmt(sigs):
    n, win, cost, mean, t, total = summary(sigs)
    if not n:
        return f"{0:>7}"
    return f"{n:>7} {win:>6.1%} {cost * 100:>8.1f}¢ {mean * 100:>+8.2f}¢ {t:>+6.1f} {total:>+9.1f}"


def bucket(value, edges, labels):
    for e, lab in zip(edges, labels):
        if value < e:
            return lab
    return labels[-1]


# --------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------

def full_report(windows, prices, cfg, csv_path, brti=None):
    rows, skipped, close_gaps = build_rows(windows, prices, cfg, brti)
    if not rows:
        raise SystemExit(f"No usable minutes yet (skipped: {dict(skipped)}). Is the Coinbase backfill done?")
    cut, early, late, scale = split_and_fit(rows, cfg)

    print("\n=== SETTINGS ===")
    print("  " + "  ".join(f"{k}={v}" for k, v in cfg.items()))

    print("\n=== DATA ===")
    print(f"windows: {len(windows)}  ({datetime.fromtimestamp(windows[0]['close'], timezone.utc):%Y-%m-%d} "
          f"to {datetime.fromtimestamp(windows[-1]['close'], timezone.utc):%Y-%m-%d})")
    print(f"minute snapshots used: {len(rows)}   skipped: {dict(skipped)}")
    src = "BRTI (exact settlement index)" if cfg["price_source"] == "brti" and brti else "Coinbase (BRTI stand-in)"
    print(f"price source: {src}")
    print(f"uncertainty scale fitted on the earlier half: {scale:.2f}  (1.00 = raw volatility model)")
    for tier in sorted({w["tier"] for w in windows}):
        ws = [w for w in windows if w["tier"] == tier]
        ok = sum(1 for w in ws for c in w["candles"].values()
                 if c[0] is not None and c[1] is not None and 0 < c[0] < c[1] < 1)
        tot = sum(len(w["candles"]) for w in ws)
        print(f"{tier}-tier windows: {len(ws)}, candles with a two-sided quote: {ok / max(tot, 1):.0%}")
    print(f"YES rate across windows: {sum(w['yes'] for w in windows) / len(windows):.1%}")
    mism = sum(1 for w in windows if w["exp"] is not None and (w["exp"] >= w["target"]) != w["yes"])
    print(f"settlement sanity (result vs expiration value >= target): {mism} mismatches")
    by = defaultdict(list)
    for name, gap in close_gaps:
        by[name].append(gap)
    for name, g in by.items():
        g.sort()
        exact = sum(1 for x in g if abs(x) < 0.015) / len(g)
        print(f"{name}: Kalshi minus ours  median {statistics.median(g):+.2f}  "
              f"middle 90% {g[len(g) // 20]:+.2f} to {g[-len(g) // 20 - 1]:+.2f} USD  exact (<1.5¢) {exact:.0%}")
    spikes = sum(1 for r in rows if r["vol_ratio"] > 2) / len(rows)
    vspikes = sum(1 for r in rows if r["volume_ratio"] > 4) / len(rows)
    print(f"spike minutes: {spikes:.1%} with short vol > 2x long vol, {vspikes:.1%} with volume > 4x baseline")

    print("\n=== CALIBRATION (all minutes) ===")
    print("Model and market mid are each bucketed by the probability they gave;")
    print("'actual' is how often YES really won. Well calibrated = actual close to predicted.\n")
    print(f"{'bucket':>9} {'n':>7} {'model said':>11} {'actual':>8}     {'n':>7} {'market said':>12} {'actual':>8}")
    mc, kc = calibration(rows, "p"), calibration(rows, "mid")
    for i in range(max(len(mc), len(kc))):
        a = mc[i] if i < len(mc) else ("", 0, 0, 0)
        b = kc[i] if i < len(kc) else ("", 0, 0, 0)
        print(f"{a[0]:>9} {a[1]:>7} {a[2]:>11.1%} {a[3]:>8.1%}     {b[1]:>7} {b[2]:>12.1%} {b[3]:>8.1%}")
    for name, part in (("all", rows), ("earlier", early), ("later", late)):
        print(f"Brier score ({name:>7}, lower is better): model {brier([(r['p'], r['yes']) for r in part]):.4f}"
              f"  market mid {brier([(r['mid'], r['yes']) for r in part]):.4f}"
              f"  50/50 blend {brier([((r['p'] + r['mid']) / 2, r['yes']) for r in part]):.4f}")
    calm = [r for r in late if r["vol_ratio"] <= 1.5]
    hot = [r for r in late if r["vol_ratio"] > 1.5]
    for name, part in (("calm", calm), ("spiky", hot)):
        if part:
            print(f"Brier score (later, {name:>5} minutes, n={len(part)}): "
                  f"model {brier([(r['p'], r['yes']) for r in part]):.4f}  "
                  f"market mid {brier([(r['mid'], r['yes']) for r in part]):.4f}")

    print("\n=== MISPRICINGS: buy at the ask when model edge > threshold, hold to settlement ===")
    print(f"'first per window' = only the first signal in each window (realistic).")
    print(f"earlier = before {cut} (the uncertainty scale was fitted here), "
          f"later = from {cut} on (true out-of-sample).\n")
    print(f"{'threshold':>9} {'sample':>8} {'mode':>16} {'trades':>7} {'win':>6} {'avg cost':>9} "
          f"{'avg P&L':>9} {'t':>6} {'total $/ct':>10}")
    for thr in (0.0, 0.01, 0.02, 0.03, 0.05, 0.10):
        for name, part in (("earlier", early), ("later", late)):
            sigs = signals(part, thr, cfg)
            print(f"{thr * 100:>8.0f}¢ {name:>8} {'every minute':>16} {fmt(sigs)}")
            print(f"{'':>9} {'':>8} {'first per window':>16} {fmt(first_per_window(sigs))}")
    print("\n'avg P&L' is per contract after fees; 't' above ~2-3 suggests it isn't luck.")

    thr = cfg["breakdown_threshold"]
    first_all = first_per_window(signals(early, thr, cfg)) + first_per_window(signals(late, thr, cfg))
    first_late = [s for s in first_all if s["day"] >= cut]
    print(f"\n=== {thr * 100:.0f}¢ threshold, first signal per window, broken down ===")
    print("(all = both halves; spikes are rare, so the later half alone can be thin)")
    print(f"{'group':>26} {'sample':>7} {'trades':>7} {'win':>6} {'avg cost':>9} {'avg P&L':>9} {'t':>6} {'total':>9}")
    groups = defaultdict(list)
    for s in first_all:
        groups["minute " + ("01-05" if s["minute"] <= 5 else "06-10" if s["minute"] <= 10 else "11-14")].append(s)
        lo = int(s["cost"] * 10) * 10
        groups[f"price {lo:02d}-{lo + 10}¢"].append(s)
        groups[f"side {s['side']}"].append(s)
        groups["vol ratio " + bucket(s["vol_ratio"], [0.8, 1.25, 2.0],
                                     ["a <0.8 (calming)", "b 0.8-1.25", "c 1.25-2", "d >2 (spike)"])].append(s)
        groups["volume " + bucket(s["volume_ratio"], [1, 2, 4],
                                  ["a <1x", "b 1-2x", "c 2-4x", "d >4x (spike)"])].append(s)
    for g in sorted(groups):
        late_g = [s for s in groups[g] if s["day"] >= cut]
        print(f"{g:>26} {'all':>7} {fmt(groups[g])}")
        print(f"{'':>26} {'later':>7} {fmt(late_g)}")

    out = Path(csv_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ticker", "time_utc", "minute", "side", "price_paid", "fee", "model_p", "bid", "ask",
                    "edge", "pnl", "yes_won", "dist_usd", "vol_bp_per_min", "vol_ratio", "volume_ratio",
                    "out_of_sample"])
        for s in sorted(first_all, key=lambda s: s["ts"]):
            w.writerow([s["ticker"], datetime.fromtimestamp(s["ts"], timezone.utc).isoformat(), s["minute"],
                        s["side"], f"{s['cost']:.4f}", f"{s['fee']:.4f}", f"{s['p']:.4f}", s["bid"], s["ask"],
                        f"{s['edge']:.4f}", f"{s['pnl']:.4f}", int(s["yes"]), f"{s['dist']:.2f}",
                        f"{s['vol_bp']:.2f}", f"{s['vol_ratio']:.2f}", f"{s['volume_ratio']:.2f}",
                        int(s["day"] >= cut)])
    print(f"\nTrade-by-trade detail ({thr * 100:.0f}¢, first per window): {out}")


def sweep_report(windows, prices, cfg, spec, brti=None):
    grid = {}
    for part in spec.split(";"):
        if part.strip():
            key, vals = part.split("=", 1)
            key = key.strip().replace("-", "_")
            if key not in SETTINGS:
                raise SystemExit(f"unknown setting in --sweep: {key}")
            typ = type(SETTINGS[key])
            grid[key] = [typ(v.strip()) for v in vals.split(",")]
    keys = list(grid)
    thr = cfg["breakdown_threshold"]
    print(f"\n=== SWEEP ({len(list(itertools.product(*grid.values())))} combinations) ===")
    print(f"Scored on the later half. Signals: {thr * 100:.0f}¢ threshold, first per window.")
    print("Note: picking the best row here uses the later half for choosing, so confirm the winner")
    print("on new data (the recorder's) before trusting it.\n")
    head = " ".join(f"{k:>14}" for k in keys)
    print(f"{head} {'scale':>6} {'Brier model':>12} {'Brier mkt':>10} {'trades':>7} {'avg P&L':>9} {'t':>6}")
    results = []
    for combo in itertools.product(*grid.values()):
        c = {**cfg, **dict(zip(keys, combo))}
        rows, _, _ = build_rows(windows, prices, c, brti)
        if not rows:
            continue
        _, _, late, scale = split_and_fit(rows, c)
        sigs = first_per_window(signals(late, thr, c))
        n, _, _, mean, t, _ = summary(sigs)
        results.append((brier([(r["p"], r["yes"]) for r in late]), combo, scale,
                        brier([(r["mid"], r["yes"]) for r in late]), n, mean, t))
    for b, combo, scale, bm, n, mean, t in sorted(results):
        vals = " ".join(f"{str(v):>14}" for v in combo)
        print(f"{vals} {scale:>6.2f} {b:>12.4f} {bm:>10.4f} {n:>7} {mean * 100:>+8.2f}¢ {t:>+6.1f}")


def main():
    ap = argparse.ArgumentParser(description="Fair-value model and mispricing check. "
                                             "All SETTINGS can be overridden; see the top of the file.")
    ap.add_argument("--history", default=str(HERE / "history"))
    ap.add_argument("--csv", default=str(HERE / "history" / "analysis_signals.csv"))
    ap.add_argument("--sweep", default="", help='e.g. "vol_method=close,parkinson; vol_short=10,15,30"')
    for key, default in SETTINGS.items():
        ap.add_argument("--" + key.replace("_", "-"), type=type(default), default=default,
                        choices=CHOICES.get(key))
    args = ap.parse_args()
    cfg = {k: getattr(args, k) for k in SETTINGS}

    hist = Path(args.history)
    print("Loading windows ...", flush=True)
    windows = load_windows(hist / "kalshi")
    print("Loading Coinbase prices ...", flush=True)
    prices = Prices(load_coinbase(hist / "coinbase_1m"))
    brti = None
    if cfg["price_source"] == "brti":
        print("Loading BRTI history ...", flush=True)
        brti = Brti(hist / "brti")
        if not brti:
            print("  no BRTI history found; using Coinbase instead", flush=True)
            cfg["price_source"] = "coinbase"
        else:
            covered = [w for w in windows if brti.start <= w["open"] - 3600 and w["close"] <= brti.start + brti.n]
            print(f"  BRTI covers {len(covered)} of {len(windows)} windows", flush=True)
            windows = covered
    if not windows or not prices.px:
        raise SystemExit("No data yet: run the backfill first.")

    if args.sweep:
        sweep_report(windows, prices, cfg, args.sweep, brti)
    else:
        full_report(windows, prices, cfg, args.csv, brti)


if __name__ == "__main__":
    main()
