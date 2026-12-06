#!/usr/bin/env python3
"""
Technical indicators on the KXBTC15M CONTRACT chart (the YES price), not on BTC.

Each 15-minute window is its own chart. Bars are built from the trades: the latest YES-taker
print is the ask, the latest NO-taker print is the bid, mid = their average, sampled every `bar_s`
seconds (default 5). Indicators on those bars (all settings adjustable):
  mom_a / mom_b / mom_c   change in the mid over 6 / 12 / 24 bars (30 / 60 / 120 s), in dollars
  rsi                     RSI over `rsi_n` bars
  boll_z                  distance from the `boll_n`-bar average, in standard deviations
  macd_hist               MACD(fast, slow, signal) histogram, in dollars

The contract drifts toward 0 or 1 as the close nears and mirrors BTC, so a move is judged by its
EXCESS: (mid change) - (fair value change from the BRTI model). A chart signal is only useful
if it predicts that excess, or the final outcome better than the market's price.

For each indicator, readings are split into quintiles using the EARLIER half only. Reported:
  * excess move over the next 30 / 60 / 120 s, by quintile
  * trading the extremes: Q5 = buy YES at the ask, Q1 = buy NO (taker fee),
      in-and-out (sell at the bid after H seconds, second fee) and held to settlement
t-values are clustered by window.

Run:  python contract_ind.py | tee contract_ind.txt
"""

import argparse
import math
import sys
from array import array
from bisect import bisect_right
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze  # noqa: E402
from tradeio import iter_trade_records, floats  # noqa: E402
from markout import WAcc  # noqa: E402

SETTINGS = {
    "bar_s": 5,
    "mom_bars": "6,12,24",
    "rsi_n": 14, "boll_n": 20, "macd": "12,26,9",
    "horizons": "30,60,120",
    "stale_s": 5.0,              # a rebuilt bid/ask must have printed within this many seconds
    "skip_first_s": 60, "skip_last_s": 30,
    "days": 0, "split": 0.6, "fee": "exact",
    "vol_short": 15, "vol_long": 60, "vol_combine": "max", "vol_sample_s": 5,
}
NAN = float("nan")


def ema(xs, n):
    a, e, out = 2 / (n + 1), None, []
    for x in xs:
        if x == x:
            e = x if e is None else a * x + (1 - a) * e
        out.append(e if e is not None else NAN)
    return out


def bar_indicators(mid, cfg, moms):
    n = len(mid)
    f = {}
    for k, m in zip("abc", moms):
        f[f"mom_{k}"] = [mid[i] - mid[i - m] if i >= m and mid[i] == mid[i] and mid[i - m] == mid[i - m]
                         else NAN for i in range(n)]
    # RSI (Wilder) on bar changes
    rn, rsi, ag, al, cnt = cfg["rsi_n"], [NAN] * n, 0.0, 0.0, 0
    for i in range(1, n):
        if mid[i] != mid[i] or mid[i - 1] != mid[i - 1]:
            continue
        ch = mid[i] - mid[i - 1]
        g, l = max(ch, 0.0), max(-ch, 0.0)
        cnt += 1
        if cnt <= rn:
            ag += g / rn
            al += l / rn
        else:
            ag, al = (ag * (rn - 1) + g) / rn, (al * (rn - 1) + l) / rn
        if cnt >= rn:
            rsi[i] = 50.0 if ag == al == 0 else (100.0 if al == 0 else 100 - 100 / (1 + ag / al))
    f["rsi"] = rsi
    bn, boll = cfg["boll_n"], [NAN] * n
    for i in range(bn - 1, n):
        win = [x for x in mid[i - bn + 1:i + 1] if x == x]
        if len(win) >= bn * 0.75 and mid[i] == mid[i]:
            m = sum(win) / len(win)
            sd = math.sqrt(sum((x - m) ** 2 for x in win) / len(win))
            boll[i] = (mid[i] - m) / sd if sd > 1e-9 else 0.0
    f["boll_z"] = boll
    fa, sl, sg = (int(x) for x in cfg["macd"].split(","))
    e1, e2 = ema(mid, fa), ema(mid, sl)
    macd = [a - b if a == a and b == b else NAN for a, b in zip(e1, e2)]
    sig = ema(macd, sg)
    f["macd_hist"] = [m - s if i >= sl + sg and m == m and s == s else NAN
                      for i, (m, s) in enumerate(zip(macd, sig))]
    return f


def main():
    ap = argparse.ArgumentParser(description="Contract-chart indicator test. See the top of the file.")
    ap.add_argument("--history", default=str(HERE / "history"))
    for k, v in SETTINGS.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    args = ap.parse_args()
    cfg = {k: getattr(args, k) for k in SETTINGS}
    bar = cfg["bar_s"]
    moms = [int(x) for x in floats(cfg["mom_bars"])]
    horizons = [int(x) for x in floats(cfg["horizons"])]
    hb = [max(1, round(h / bar)) for h in horizons]
    vcfg = {**analyze.SETTINGS, **{k: cfg[k] for k in ("vol_short", "vol_long", "vol_combine", "vol_sample_s")}}
    names = [f"mom_{k}" for k in "abc"[:len(moms)]] + ["rsi", "boll_z", "macd_hist"]
    labels = {f"mom_{k}": f"momentum {m * bar}s" for k, m in zip("abc", moms)}
    labels.update({"rsi": f"RSI-{cfg['rsi_n']}", "boll_z": f"Bollinger z-{cfg['boll_n']}",
                   "macd_hist": f"MACD({cfg['macd']}) hist"})

    hist = Path(args.history)
    print("Loading windows ...", flush=True)
    windows = {w["ticker"]: w for w in analyze.load_windows(hist / "kalshi")}
    all_days = sorted({datetime.fromtimestamp(w["close"], timezone.utc).strftime("%Y-%m-%d") for w in windows.values()})
    min_day = all_days[-cfg["days"]] if cfg["days"] and cfg["days"] <= len(all_days) else ""
    print("Loading BRTI history ...", flush=True)
    brti = analyze.Brti(hist / "brti")
    if not brti:
        raise SystemExit("BRTI history is needed.")

    # compact storage: one entry per (window, bar) observation
    feat = {n: array("d") for n in names}
    win_id, day_of = array("i"), []
    excess = [array("d") for _ in horizons]
    io_yes = [array("d") for _ in horizons]       # in-and-out P&L buying YES
    io_no = [array("d") for _ in horizons]        # in-and-out P&L buying NO
    st_yes, st_no = array("d"), array("d")        # held to settlement
    tickers, day_index = [], {}
    used = 0

    print("Processing windows ...", flush=True)
    for tk, trades in iter_trade_records(hist):
        w = windows.get(tk)
        if not w or not trades:
            continue
        day = datetime.fromtimestamp(w["close"], timezone.utc).strftime("%Y-%m-%d")
        if day < min_day:
            continue
        yt, yp, nt, npx = [], [], [], []
        for tr in trades:
            side = tr.get("taker_outcome_side") or tr.get("taker_side")
            px = analyze.num(tr.get("yes_price_dollars"))
            ct = tr.get("created_time")
            if side not in ("yes", "no") or not ct or px is None:
                continue
            t = datetime.fromisoformat(ct.replace("Z", "+00:00")).timestamp()
            (yt if side == "yes" else nt).append((t, px))
        if not yt or not nt:
            continue
        yt.sort()
        nt.sort()
        ytt, ypp = [a for a, _ in yt], [b for _, b in yt]
        ntt, npp = [a for a, _ in nt], [b for _, b in nt]
        o, c = w["open"], w["close"]
        times = list(range(o + bar, c + 1, bar))
        bid, ask, mid, fair = [], [], [], []
        for t in times:
            i, j = bisect_right(ytt, t) - 1, bisect_right(ntt, t) - 1
            if i >= 0 and j >= 0 and t - ytt[i] <= cfg["stale_s"] and t - ntt[j] <= cfg["stale_s"] \
                    and 0 < npp[j] < ypp[i] < 1:
                bid.append(npp[j]); ask.append(ypp[i]); mid.append((npp[j] + ypp[i]) / 2)
            else:
                bid.append(None); ask.append(None); mid.append(NAN)
            fv = None
            if t < c:
                px = brti.at(t)
                vol, _ = analyze.combined_vol(None, t, vcfg, brti)
                if px is not None and vol is not None:
                    fv = analyze.norm_cdf((px - w["target"]) / analyze.settle_sd(px, (c - t) / 60, vol, 0.0))
            fair.append(fv)
        ind = bar_indicators(mid, cfg, moms)
        used += 1
        wid = len(tickers)
        tickers.append(tk)
        if day not in day_index:
            day_index[day] = len(day_index)
        y = 1.0 if w["yes"] else 0.0
        for i, t in enumerate(times):
            if t < o + cfg["skip_first_s"] or t > c - cfg["skip_last_s"]:
                continue
            if bid[i] is None or fair[i] is None:
                continue
            vals = {n: ind[n][i] for n in names}
            if all(v != v for v in vals.values()):
                continue
            exs, iy, inn = [], [], []
            for k, h in enumerate(hb):
                j = i + h
                if j < len(times) and bid[j] is not None and fair[j] is not None:
                    exs.append((mid[j] - mid[i]) - (fair[j] - fair[i]))
                    fee_y = analyze.taker_fee(ask[i], cfg["fee"])
                    iy.append(bid[j] - ask[i] - fee_y - analyze.taker_fee(bid[j], cfg["fee"]))
                    no_in, no_out = 1 - bid[i], 1 - ask[j]
                    inn.append(no_out - no_in - analyze.taker_fee(no_in, cfg["fee"]) - analyze.taker_fee(no_out, cfg["fee"]))
                else:
                    exs.append(NAN); iy.append(NAN); inn.append(NAN)
            for n in names:
                feat[n].append(vals[n])
            win_id.append(wid)
            day_of.append(day)
            for k in range(len(hb)):
                excess[k].append(exs[k]); io_yes[k].append(iy[k]); io_no[k].append(inn[k])
            st_yes.append(y - ask[i] - analyze.taker_fee(ask[i], cfg["fee"]))
            no_in = 1 - bid[i]
            st_no.append((1 - y) - no_in - analyze.taker_fee(no_in, cfg["fee"]))
        if used % 250 == 0:
            print(f"  {used} windows, {len(win_id):,} observations", flush=True)

    if not win_id:
        raise SystemExit("No usable windows yet (needs downloaded trades).")
    days = sorted(day_index)
    cut = days[min(int(len(days) * cfg["split"]), len(days) - 1)]
    early = [d < cut for d in day_of]

    print("\n=== DATA ===")
    print("settings: " + "  ".join(f"{k}={v}" for k, v in cfg.items()))
    print(f"windows: {used:,} ({days[0]} to {days[-1]}), {bar}s-bar observations: {len(win_id):,}")
    print(f"earlier = before {cut} (quintile edges set here), later = from {cut} on")
    print("excess = contract mid change minus the fair-value change, in cents, + = YES rose more than BTC explains.")
    print("Trades: Q5 buys YES at the ask, Q1 buys NO; taker fees. Bar: |t| > ~2-3, same sign in BOTH halves,")
    print("and big enough to pay costs (~3-4¢ in-and-out, ~2¢ held to settlement near 50¢).\n")

    def c(acc):
        W, mean, t = acc.result()
        return f"{W:>8,.0f} {mean * 100:>+6.2f}¢ {t:>+5.1f}" if W else f"{0:>8} {'':>7} {'':>5}"

    for n in names:
        vals_e = sorted(v for v, e in zip(feat[n], early) if e and v == v)
        if len(vals_e) < 100:
            continue
        edges = [vals_e[int(len(vals_e) * q)] for q in (0.2, 0.4, 0.6, 0.8)]
        acc = defaultdict(WAcc)
        for idx, v in enumerate(feat[n]):
            if v != v:
                continue
            qi = sum(v > e for e in edges) + 1
            half = "earlier" if early[idx] else "later"
            cl = win_id[idx]
            for k, h in enumerate(horizons):
                x = excess[k][idx]
                if x == x:
                    acc[("ex", h, qi, half)].add(cl, x, 1.0)
                if qi in (1, 5):
                    pnl = io_yes[k][idx] if qi == 5 else io_no[k][idx]
                    if pnl == pnl:
                        acc[("io", h, qi, half)].add(cl, pnl, 1.0)
            if qi in (1, 5):
                acc[("st", 0, qi, half)].add(cl, st_yes[idx] if qi == 5 else st_no[idx], 1.0)

        print(f"-- {labels[n]}  (quintile edges: {', '.join(f'{e:.3g}' for e in edges)}) --")
        print(f"{'':>3} " + "".join(f"{'excess +' + str(h) + 's: earlier':>27} {'later':>21} " for h in horizons))
        for qi in range(1, 6):
            print(f"Q{qi:<2} " + "".join(f"{c(acc[('ex', h, qi, 'earlier')]):>27} {c(acc[('ex', h, qi, 'later')]):>21} "
                                       for h in horizons))
        for qi, side in ((5, "Q5 buy YES"), (1, "Q1 buy NO ")):
            cells = "".join(f"  in-out +{h}s: {c(acc[('io', h, qi, 'earlier')])} | {c(acc[('io', h, qi, 'later')])}"
                            for h in horizons)
            print(f"{side}{cells}")
            print(f"{'':>10}  held to settlement: {c(acc[('st', 0, qi, 'earlier')])} | {c(acc[('st', 0, qi, 'later')])}")
        print()
    print("Reading it: Q5 + and Q1 - excess in both halves = chart momentum the market misses;")
    print("the reverse = mean reversion (fade it). Then the trade rows must be positive after fees.")


if __name__ == "__main__":
    main()
