#!/usr/bin/env python3
"""
One-off historical backfill for the KXBTC15M research.

Pulls, for every 15-minute BTC window in the chosen period:
  * the market record (target / floor_strike, open & close times, result, expiration_value)
  * all 1-minute candlesticks (YES bid, YES ask and traded-price OHLC, volume, open interest)
  * every public trade (price, size, taker side, timestamp)
plus BTC-USD 1-minute candles from Coinbase for the same period, and optionally
CF Benchmarks BRTI tick history (only if your Kalshi key has that entitlement).

It is completely separate from the live recorder:
  * writes only to history/ (never touches data/)
  * uses Kalshi's public endpoints without your key (no hit on your request budget);
    only the optional --brti step uses the key, at 1 request/second
  * is slow on purpose, backs off on rate limits, and can be stopped and re-run:
    it skips whatever it already downloaded.

Order: window records + candles (fast) -> Coinbase -> BRTI -> every trade (slow,
roughly 25,000 trades per window). Everything runs newest-first.

Usage (on the server):
    cd kalshi-research
    nohup nice -n 10 python backfill.py --days 90 > backfill.log 2>&1 &
    tail -f backfill.log          # Ctrl+C stops watching, not the backfill
"""

import argparse
import base64
import gzip
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
KALSHI = "https://external-api.kalshi.com/trade-api/v2"
KALSHI_PATH = "/trade-api/v2"
COINBASE = "https://api.exchange.coinbase.com"
UA = {"User-Agent": "kalshi-research-backfill/1.0", "Accept": "application/json"}


def log(*a):
    print(datetime.now().strftime("%H:%M:%S"), *a, flush=True)


def iso_to_ts(s):
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()) if s else None


def day_of(ts):
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d")


# --------------------------------------------------------------------------
# HTTP with throttling and retries
# --------------------------------------------------------------------------

class Http:
    """Throttled GET. Adapts its pace: slows down 20% on every 429 and speeds back up
    slowly (never above the starting rate) after a run of successful requests."""

    def __init__(self, per_second: float):
        self.min_gap = 1.0 / per_second
        self.gap = self.min_gap
        self.next_at = 0.0
        self.requests = 0
        self.ok_streak = 0

    def _slow_down(self):
        self.gap = min(self.gap * 1.25, 5.0)
        self.ok_streak = 0
        log(f"  rate limited; now {1 / self.gap:.1f} requests/s")

    def _success(self):
        self.ok_streak += 1
        if self.ok_streak >= 300 and self.gap > self.min_gap:
            self.gap = max(self.gap * 0.95, self.min_gap)
            self.ok_streak = 0

    def get(self, url: str, headers=None, raw=False, tries=10):
        """Returns parsed JSON (or bytes if raw). Returns None on 404.
        headers may be a function, so signed headers are re-created on every retry.
        Rate limits (429) slow the pace and retry; they don't count as failed attempts."""
        backoff, failures, limited = 5, 0, 0
        while True:
            wait = self.next_at - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self.next_at = time.monotonic() + self.gap
            self.requests += 1
            hdrs = headers() if callable(headers) else (headers or {})
            try:
                req = urllib.request.Request(url, headers={**UA, **hdrs})
                with urllib.request.urlopen(req, timeout=30) as r:
                    body = r.read()
                self._success()
                return body if raw else json.loads(body)
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    self._success()
                    return None
                if e.code == 429 and tries > 1 and limited < 200:
                    limited += 1
                    self._slow_down()
                    time.sleep(2)
                    continue
                if e.code >= 500 or e.code == 429:
                    failures += 1
                    if failures >= tries:
                        raise
                    log(f"  HTTP {e.code}, waiting {backoff}s")
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 300)
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                failures += 1
                if failures >= tries:
                    raise
                log(f"  network error {e!r}, waiting {backoff}s")
                time.sleep(backoff)
                backoff = min(backoff * 2, 300)


def kalshi_url(path, params):
    params = {k: v for k, v in params.items() if v not in (None, "")}
    return f"{KALSHI}{path}?{urllib.parse.urlencode(params)}"


def paged(http, path, params, key):
    cursor, seen = "", set()
    while True:
        data = http.get(kalshi_url(path, {**params, "cursor": cursor})) or {}
        items = data.get(key) or []
        yield from items
        cursor = data.get("cursor") or ""
        if not cursor or not items or cursor in seen:
            return
        seen.add(cursor)


# --------------------------------------------------------------------------
# Storage helpers
# --------------------------------------------------------------------------

def read_gz_lines(path: Path):
    """Read a .jsonl.gz written in appended gzip members, tolerating a crash mid-write."""
    raw, out = path.read_bytes(), b""
    while raw:
        d = zlib.decompressobj(16 + zlib.MAX_WBITS)
        try:
            out += d.decompress(raw)
        except zlib.error:
            break
        raw = d.unused_data
        if not d.eof:
            break
    lines = out.split(b"\n")
    if out and not out.endswith(b"\n"):
        lines = lines[:-1]
    return [l for l in lines if l]


# --------------------------------------------------------------------------
# Kalshi windows
# --------------------------------------------------------------------------

def list_markets(http, series, since_ts):
    """All settled markets in the series that closed after since_ts, tagged by tier."""
    found = {}
    log("Listing settled markets (live tier)...")
    for m in paged(http, "/markets", {"series_ticker": series, "status": "settled",
                                       "min_settled_ts": since_ts, "limit": 1000}, "markets"):
        found[m["ticker"]] = ("live", m)
    log(f"  {len(found)} live-tier markets")
    log("Listing archived markets (historical tier)...")
    n = 0
    for m in paged(http, "/historical/markets", {"series_ticker": series, "limit": 1000}, "markets"):
        close = iso_to_ts(m.get("close_time"))
        if close and close >= since_ts and m["ticker"] not in found:
            found[m["ticker"]] = ("historical", m)
            n += 1
    log(f"  {n} historical-tier markets")
    return found


def fetch_candles(http, series, ticker, tier, open_ts, close_ts):
    params = {"start_ts": open_ts, "end_ts": close_ts, "period_interval": 1}
    live = f"/series/{series}/markets/{ticker}/candlesticks"
    hist = f"/historical/markets/{ticker}/candlesticks"
    order = (live, hist) if tier == "live" else (hist, live)
    for path in order:   # fall back if the cutoff moved while we were running
        data = http.get(kalshi_url(path, params))
        if data is not None:
            return data.get("candlesticks") or []
    return []


def fetch_trades(http, ticker, open_ts, close_ts, trades_cutoff):
    params = {"ticker": ticker, "min_ts": open_ts - 60, "max_ts": close_ts + 60, "limit": 1000}
    paths = []
    if trades_cutoff is None or open_ts < trades_cutoff:
        paths.append("/historical/trades")
    if trades_cutoff is None or close_ts >= trades_cutoff:
        paths.append("/markets/trades")
    trades = {}
    for path in paths:
        for t in paged(http, path, params, "trades"):
            trades[t.get("trade_id") or json.dumps(t, sort_keys=True)] = t
    return sorted(trades.values(), key=lambda t: t.get("created_time") or "")


class DayFiles:
    """Appends JSON lines to one gzip file per UTC day. Windows are processed in day order,
    so only the current day's file is kept open. Saved tickers are listed in done.txt
    (written after each flush) so restarts don't have to re-read gigabytes of data."""

    RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")

    def __init__(self, out: Path):
        self.out, self.day, self.fh, self.pending = out, None, None, []
        out.mkdir(parents=True, exist_ok=True)
        self.done_file = out / "done.txt"

    def write(self, day, rec):
        if day != self.day:
            self.flush()
            if self.fh:
                self.fh.close()
            # a new file per run, so we never append to a file an earlier run left unfinished
            self.fh, self.day = gzip.open(self.out / f"{day}_{self.RUN_ID}.jsonl.gz", "ab"), day
        self.fh.write(json.dumps(rec, separators=(",", ":")).encode() + b"\n")
        self.pending.append(rec["ticker"])

    def flush(self):
        if self.fh:
            self.fh.flush()
        if self.pending:
            with open(self.done_file, "a") as f:
                f.write("\n".join(self.pending) + "\n")
            self.pending = []

    def close(self):
        self.flush()
        if self.fh:
            self.fh.close()
        self.fh, self.day = None, None


def saved_tickers(folder: Path, need_key=None, scan=True):
    """Tickers already saved: from done.txt, plus a streaming scan of files written by the
    first version of this script (which had no done.txt)."""
    done = set()
    done_file = folder / "done.txt"
    if done_file.exists() and need_key is None:   # done.txt lists windows saved in *that* folder
        done.update(t for t in done_file.read_text().split() if t)
    marker = b'"%s":' % need_key.encode() if need_key else None
    for f in sorted(folder.glob("*.jsonl.gz")) if scan else []:
        try:
            with gzip.open(f, "rb") as g:
                for line in g:
                    if not line.startswith(b'{"ticker":"') or not line.endswith(b"\n"):
                        continue
                    if marker and marker not in line:
                        continue
                    done.add(line[11:line.index(b'"', 11)].decode())
        except (EOFError, OSError, gzip.BadGzipFile):
            pass   # file cut off mid-write by an earlier stop; complete lines were counted
    return done


def progress(i, n, t0, day, extra=""):
    rate = i / (time.monotonic() - t0)
    left = (n - i) / rate / 60 if rate else 0
    log(f"  {i}/{n} windows ({day}){extra}, ~{left:.0f} min left")


def backfill_kalshi(http, out: Path, series, since_ts, phase):
    """phase 'windows': market record + 1-minute candles (1 request per window, fast).
       phase 'trades':  every trade per window (many pages per window, slow).
       Both go newest-first, so the most recent data is ready earliest."""
    cutoff = http.get(f"{KALSHI}/historical/cutoff") or {}
    trades_cutoff = iso_to_ts(cutoff.get("trades_created_ts"))
    log(f"[{phase}] historical cutoffs: {cutoff}")

    windows_dir, trades_dir = out / "kalshi", out / "kalshi_trades"
    if phase == "windows":
        done = saved_tickers(windows_dir)
    else:  # windows saved by the first version of this script already include trades
        done = saved_tickers(trades_dir, scan=False) | saved_tickers(windows_dir, need_key="trades")

    markets = list_markets(http, series, since_ts)
    todo = sorted(((iso_to_ts(m.get("close_time")) or 0, tk, tier, m)
                   for tk, (tier, m) in markets.items() if tk not in done), reverse=True)
    log(f"[{phase}] {len(markets)} windows in range, {len(markets) - len(todo)} already saved, "
        f"{len(todo)} to fetch")

    files = DayFiles(windows_dir if phase == "windows" else trades_dir)
    t0, n_trades = time.monotonic(), 0
    try:
        for i, (close_ts, tk, tier, m) in enumerate(todo, 1):
            open_ts = iso_to_ts(m.get("open_time")) or close_ts - 900
            day = day_of(close_ts)
            if phase == "windows":
                candles = fetch_candles(http, series, tk, tier, open_ts, close_ts)
                files.write(day, {"ticker": tk, "tier": tier, "market": m, "candles": candles})
            else:
                trades = fetch_trades(http, tk, open_ts, close_ts, trades_cutoff)
                n_trades += len(trades)
                files.write(day, {"ticker": tk, "trades": trades})
            if i % (200 if phase == "windows" else 25) == 0 or i == len(todo):
                files.flush()
                progress(i, len(todo), t0, day, f", {n_trades} trades" if phase == "trades" else "")
    finally:
        files.close()
    log(f"[{phase}] done: {len(todo)} windows" + (f", {n_trades} trades" if phase == "trades" else ""))


# --------------------------------------------------------------------------
# Coinbase 1-minute candles
# --------------------------------------------------------------------------

def backfill_coinbase(http, out: Path, product, since_ts):
    out.mkdir(parents=True, exist_ok=True)
    now = int(time.time())
    day_start = since_ts - since_ts % 86400
    while day_start < now:
        day = day_of(day_start)
        path = out / f"{day}.csv.gz"
        complete = day_start + 86400 <= now - 120
        if path.exists() and complete:
            day_start += 86400
            continue
        rows = {}
        end_of_day = min(day_start + 86400, now)
        chunk = day_start
        while chunk < end_of_day:
            chunk_end = min(chunk + 300 * 60, end_of_day)
            q = urllib.parse.urlencode({
                "granularity": 60,
                "start": datetime.fromtimestamp(chunk, timezone.utc).isoformat(),
                "end": datetime.fromtimestamp(chunk_end - 60, timezone.utc).isoformat(),
            })
            for c in http.get(f"{COINBASE}/products/{product}/candles?{q}") or []:
                rows[int(c[0])] = c       # [time, low, high, open, close, volume]
            chunk = chunk_end
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wt") as f:
            f.write("time,low,high,open,close,volume\n")
            for t in sorted(rows):
                f.write(",".join(str(x) for x in rows[t]) + "\n")
        tmp.replace(path)
        log(f"  Coinbase {day}: {len(rows)} minutes")
        day_start += 86400
    log("Coinbase done")


# --------------------------------------------------------------------------
# Optional: BRTI tick history via Kalshi's CF Benchmarks passthrough
# --------------------------------------------------------------------------

def load_env():
    env = {}
    p = HERE / ".env"
    if p.exists():
        for line in p.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env


def backfill_brti(out: Path, since_ts, index_id="BRTI"):
    env = load_env()
    sys.path.insert(0, str(HERE))
    os.environ.update({k: v for k, v in env.items() if k not in os.environ})
    from recorder import Signer
    signer = Signer(env.get("KALSHI_KEY_ID", ""), env.get("KALSHI_KEY_PATH", str(HERE / "kalshi.key")))
    http = Http(per_second=1)      # 50 tokens each; leaves most of the budget to the recorder
    path = KALSHI_PATH + "/cfbenchmarks/history/values"
    hour = since_ts - since_ts % 3600
    last_full_hour = int(time.time()) // 3600 * 3600 - 3600
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    while hour <= last_full_hour:
        stamp = datetime.fromtimestamp(hour, timezone.utc)
        f = out / stamp.strftime("%Y-%m-%d") / f"{stamp:%H}.json.gz"
        if not f.exists():
            q = urllib.parse.urlencode({"id": index_id, "timespan": "HOUR",
                                        "timestamp": stamp.strftime("%Y-%m-%dT%H:00:00.000Z")})
            try:
                body = http.get(f"https://external-api.kalshi.com{path}?{q}",
                                headers=lambda: signer.headers("GET", path), raw=True,
                                tries=1 if n == 0 else 5)   # first call is a quick access check
            except (urllib.error.HTTPError, urllib.error.URLError, RuntimeError) as e:
                code = getattr(e, "code", e)
                if n == 0:
                    log(f"BRTI history not available on your key ({code}). Skipping; "
                        "Coinbase prices will stand in for BRTI.")
                else:
                    log(f"BRTI stopped at {stamp:%Y-%m-%d %H}:00 ({code}). Re-run with --brti "
                        "--skip-kalshi --skip-coinbase later to continue.")
                return
            if body is None:
                log(f"  BRTI {stamp:%Y-%m-%d %H}:00 not found, skipping hour")
            else:
                f.parent.mkdir(parents=True, exist_ok=True)
                with gzip.open(f, "wb") as g:
                    g.write(body)
                n += 1
                if n % 24 == 0:
                    log(f"  BRTI through {stamp:%Y-%m-%d %H}:00")
        hour += 3600
    log(f"BRTI done ({n} hours fetched)")


# --------------------------------------------------------------------------

def _stop(signum, frame):
    raise KeyboardInterrupt   # lets open files close cleanly on kill / pkill


def main():
    import signal
    signal.signal(signal.SIGTERM, _stop)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=90, help="how many days back (default 90)")
    ap.add_argument("--series", default="KXBTC15M")
    ap.add_argument("--product", default="BTC-USD")
    ap.add_argument("--out", default=str(HERE / "history"))
    ap.add_argument("--brti", action="store_true", help="also pull BRTI tick history (needs entitlement)")
    ap.add_argument("--index", default="BRTI", help="CF Benchmarks index id for --brti (e.g. ETHUSD_RTI)")
    ap.add_argument("--skip-kalshi", action="store_true")
    ap.add_argument("--skip-coinbase", action="store_true")
    ap.add_argument("--skip-trades", action="store_true", help="skip the slow every-trade download")
    args = ap.parse_args()

    out = Path(args.out)
    since_ts = int(time.time()) - args.days * 86400
    log(f"Backfilling {args.days} days (since {day_of(since_ts)}) into {out}")

    if not args.skip_kalshi:
        backfill_kalshi(Http(per_second=4), out, args.series, since_ts, "windows")
    if not args.skip_coinbase:
        backfill_coinbase(Http(per_second=3), out / "coinbase_1m", args.product, since_ts)
    if args.brti:
        backfill_brti(out / "brti", since_ts, args.index)
    if not args.skip_kalshi and not args.skip_trades:
        log("Windows, prices and BRTI are ready for analysis. Now pulling every trade (slow)...")
        backfill_kalshi(Http(per_second=4), out, args.series, since_ts, "trades")
    log("All done.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("Stopped. Run the same command again to continue where it left off.")
