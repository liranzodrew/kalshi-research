#!/usr/bin/env python3
"""
Kalshi KXBTC15M data recorder.

Records, 24/7, everything needed to research and backtest the
imbalance-momentum + fair-value strategy:

  brti      CF Benchmarks BRTI index (1/sec) incl. Kalshi's trailing 60s
            average and the final-minute settlement average      (Kalshi WS)
  kalshi    order book snapshots + deltas, ticker, public trades for the
            live 15-minute BTC markets                           (Kalshi WS)
  coinbase  BTC-USD level-2 order book                           (Coinbase WS)
  markets   market metadata (target/floor_strike, open/close times, status)
  results   settled outcomes (result + expiration value)
  events    connects, disconnects, sequence gaps, errors, minute summaries

Every line is JSON with "rx" = local receive time in Unix milliseconds.
Raw exchange messages are stored untouched under "d" so nothing is lost.
Files: data/<stream>/<YYYY-MM-DD>/<HH>.jsonl.gz  (UTC, one file per hour)

The recorder never places orders. It only reads market data.
"""

import asyncio
import base64
import gzip
import json
import logging
import os
import random
import shutil
import signal
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

try:
    import orjson

    def loads(s):
        return orjson.loads(s)
except ImportError:  # works without orjson, just slower
    def loads(s):
        return json.loads(s)

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, padding, rsa

# --------------------------------------------------------------------------
# Configuration (from environment / .env loaded by systemd)
# --------------------------------------------------------------------------

ENDPOINTS = {
    "prod": (
        "https://external-api.kalshi.com/trade-api/v2",
        "wss://external-api-ws.kalshi.com/trade-api/ws/v2",
    ),
    "demo": (
        "https://demo-api.kalshi.co/trade-api/v2",
        "wss://external-api-ws.demo.kalshi.co/trade-api/ws/v2",
    ),
}
WS_SIGN_PATH = "/trade-api/ws/v2"
COINBASE_WS = "wss://advanced-trade-ws.coinbase.com"

KALSHI_KEY_ID = os.environ.get("KALSHI_KEY_ID", "")
KALSHI_KEY_PATH = os.environ.get("KALSHI_KEY_PATH", str(Path(__file__).with_name("kalshi.key")))
KALSHI_ENV = os.environ.get("KALSHI_ENV", "prod").lower()
SERIES = os.environ.get("SERIES", "KXBTC15M")
INDEX_ID = os.environ.get("INDEX_ID", "BRTI")
COINBASE_PRODUCT = os.environ.get("COINBASE_PRODUCT", "BTC-USD")
# spot + nano BTC perp-style future (Coinbase Derivatives); level2 book and trades for each
COINBASE_PRODUCTS = [x.strip() for x in os.environ.get("COINBASE_PRODUCTS", f"{COINBASE_PRODUCT},BIP-20DEC30-CDE").split(",") if x.strip()]
COINBASE_CHANNELS = ["level2", "market_trades"]
RECORD_COINBASE = os.environ.get("RECORD_COINBASE", "1") == "1"
DATA_DIR = Path(os.environ.get("DATA_DIR", str(Path(__file__).with_name("data"))))

MARKET_CHANNELS = ["orderbook_delta", "ticker", "trade"]
KEEP_AFTER_SEEN_S = 180       # stay subscribed this long after a market stops being listed
PRE_OPEN_SUBSCRIBE_S = 120    # subscribe to the next window this long before it opens
FLUSH_EVERY_S = 5
SUMMARY_EVERY_S = 60

log = logging.getLogger("recorder")


def now_ms() -> int:
    return time.time_ns() // 1_000_000


def parse_ts(value):
    """ISO-8601 string -> Unix seconds (float), or None."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except (ValueError, AttributeError):
        return None


def seconds_to_next_quarter(t: float) -> float:
    return 900 - (t % 900)


# --------------------------------------------------------------------------
# Request signing (Ed25519 or RSA-PSS, per Kalshi docs)
# --------------------------------------------------------------------------

class Signer:
    def __init__(self, key_id: str, key_path: str):
        if not key_id:
            raise SystemExit("KALSHI_KEY_ID is not set. Put it in the .env file.")
        path = Path(key_path)
        if not path.exists():
            raise SystemExit(f"Private key not found at {path}. See setup steps.")
        self.key_id = key_id
        self.key = serialization.load_pem_private_key(path.read_bytes(), password=None)
        if not isinstance(self.key, (ed25519.Ed25519PrivateKey, rsa.RSAPrivateKey)):
            raise SystemExit("Key must be an Ed25519 or RSA private key in PEM format.")

    def headers(self, method: str, path: str) -> dict:
        ts = str(now_ms())
        message = (ts + method.upper() + path).encode()
        if isinstance(self.key, ed25519.Ed25519PrivateKey):
            sig = self.key.sign(message)
        else:
            sig = self.key.sign(
                message,
                padding.PSS(mgf=padding.MGF1(hashes.SHA256()),
                            salt_length=padding.PSS.DIGEST_LENGTH),
                hashes.SHA256(),
            )
        return {
            "KALSHI-ACCESS-KEY": self.key_id,
            "KALSHI-ACCESS-TIMESTAMP": ts,
            "KALSHI-ACCESS-SIGNATURE": base64.b64encode(sig).decode(),
        }


# --------------------------------------------------------------------------
# Storage: hourly-rotated gzip JSON lines
# --------------------------------------------------------------------------

class StreamWriter:
    def __init__(self, root: Path, name: str):
        self.dir = root / name
        self.name = name
        self.fh = None
        self.hour_key = None
        self.count = 0          # messages since last summary
        self.total = 0

    def _ensure_file(self):
        key = datetime.now(timezone.utc).strftime("%Y-%m-%d/%H")
        if key != self.hour_key:
            self.close()
            path = self.dir / f"{key}.jsonl.gz"
            path.parent.mkdir(parents=True, exist_ok=True)
            self.fh = gzip.open(path, "ab", compresslevel=6)
            self.hour_key = key

    def write_raw(self, rx: int, raw):
        """Store an exchange message exactly as received."""
        if isinstance(raw, str):
            raw = raw.encode()
        raw = raw.strip()   # Kalshi frames end with a newline; keep one record per line
        self._ensure_file()
        self.fh.write(b'{"rx":%d,"d":' % rx + raw + b"}\n")
        self.count += 1
        self.total += 1

    def write_obj(self, obj: dict):
        self._ensure_file()
        self.fh.write(json.dumps(obj, separators=(",", ":"), default=str).encode() + b"\n")
        self.count += 1
        self.total += 1

    def flush(self):
        if self.fh:
            self.fh.flush()

    def close(self):
        if self.fh:
            self.fh.close()
            self.fh = None
            self.hour_key = None


class Events:
    """Operational log: goes to the events stream and to the console/journal."""

    def __init__(self, writer: StreamWriter):
        self.w = writer

    def __call__(self, kind: str, level=logging.INFO, **fields):
        self.w.write_obj({"rx": now_ms(), "event": kind, **fields})
        extra = " ".join(f"{k}={v}" for k, v in fields.items())
        log.log(level, "%s %s", kind, extra)


# --------------------------------------------------------------------------
# Kalshi REST (market discovery, metadata, results)
# --------------------------------------------------------------------------

class KalshiRest:
    def __init__(self, base: str, signer: Signer):
        self.base = base
        self.base_path = urllib.parse.urlparse(base).path
        self.signer = signer

    def _get(self, path: str, params: dict) -> dict:
        url = f"{self.base}{path}?{urllib.parse.urlencode(params)}"
        headers = {"Accept": "application/json", "User-Agent": "kalshi-recorder/1.0"}
        headers.update(self.signer.headers("GET", self.base_path + path))
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read())

    async def get(self, path: str, params: dict) -> dict:
        return await asyncio.to_thread(self._get, path, params)


# --------------------------------------------------------------------------
# Kalshi WebSocket recorder
# --------------------------------------------------------------------------

class KalshiFeed:
    def __init__(self, ws_url, signer, w_kalshi, w_brti, events):
        self.ws_url = ws_url
        self.signer = signer
        self.w_kalshi = w_kalshi
        self.w_brti = w_brti
        self.events = events
        self.wanted = set()        # tickers the poller wants recorded
        self.wanted_changed = asyncio.Event()
        self._reset_connection_state()
        self.last_brti = None

    def _reset_connection_state(self):
        self.ws = None
        self.next_id = 1
        self.sids = {}             # channel -> sid (from "subscribed")
        self.last_seq = {}         # sid -> last seq seen
        self.subscribed = set()    # tickers sent to the server on this connection
        self.market_sub_sent = False
        self.last_resnapshot = 0.0

    def set_wanted(self, tickers: set):
        if tickers != self.wanted:
            self.wanted = set(tickers)
            self.wanted_changed.set()

    async def _send(self, cmd: str, params: dict | None = None):
        if self.ws is None:
            return
        msg = {"id": self.next_id, "cmd": cmd}
        if params is not None:
            msg["params"] = params
        self.next_id += 1
        await self.ws.send(json.dumps(msg))

    # -- message handling ---------------------------------------------------

    def handle(self, raw, rx: int):
        try:
            m = loads(raw)
        except Exception:
            self.w_kalshi.write_obj({"rx": rx, "unparsed": raw if isinstance(raw, str) else raw.decode("utf-8", "replace")})
            return
        mtype = m.get("type")
        if mtype == "cfbenchmarks_value":
            self.w_brti.write_raw(rx, raw)
            avg = (m.get("msg") or {}).get("avg_60s_data") or {}
            self.last_brti = avg.get("value") or self.last_brti
        else:
            self.w_kalshi.write_raw(rx, raw)

        if mtype == "subscribed":
            info = m.get("msg") or {}
            if "channel" in info and "sid" in info:
                self.sids[info["channel"]] = info["sid"]
                self.events("kalshi_subscribed", channel=info["channel"], sid=info["sid"])
        elif mtype == "error":
            self.events("kalshi_ws_error", logging.WARNING, detail=m.get("msg"), id=m.get("id"))

        sid, seq = m.get("sid"), m.get("seq")
        if sid is not None and seq is not None:
            last = self.last_seq.get(sid)
            if last is not None and seq != last + 1:
                self.events("kalshi_seq_gap", logging.WARNING, sid=sid, expected=last + 1, got=seq)
                if sid == self.sids.get("orderbook_delta"):
                    self._request_resnapshot()
            self.last_seq[sid] = seq

    def _request_resnapshot(self):
        t = time.monotonic()
        if t - self.last_resnapshot < 5 or not self.subscribed:
            return
        self.last_resnapshot = t
        sid = self.sids.get("orderbook_delta")
        asyncio.get_running_loop().create_task(self._send(
            "update_subscription",
            {"sid": sid, "market_tickers": sorted(self.subscribed), "action": "get_snapshot"},
        ))
        self.events("kalshi_resnapshot_requested", logging.WARNING, sid=sid)

    # -- subscription management ---------------------------------------------

    async def _reconcile(self):
        """Make server-side market subscriptions match self.wanted."""
        to_add = sorted(self.wanted - self.subscribed)
        to_remove = sorted(self.subscribed - self.wanted)

        if to_add:
            if not self.market_sub_sent:
                await self._send("subscribe", {"channels": MARKET_CHANNELS, "market_tickers": to_add})
                self.market_sub_sent = True
                self.subscribed.update(to_add)
                self.events("kalshi_markets_added", tickers=to_add)
            elif all(ch in self.sids for ch in MARKET_CHANNELS):
                for ch in MARKET_CHANNELS:
                    await self._send("update_subscription", {
                        "sid": self.sids[ch], "market_tickers": to_add, "action": "add_markets"})
                self.subscribed.update(to_add)
                self.events("kalshi_markets_added", tickers=to_add)
            # else: still waiting for "subscribed" acks; try again next pass

        # Never remove the last market from a subscription; a stale one is harmless.
        if to_remove and len(self.subscribed) - len(to_remove) >= 1 \
                and all(ch in self.sids for ch in MARKET_CHANNELS):
            for ch in MARKET_CHANNELS:
                await self._send("update_subscription", {
                    "sid": self.sids[ch], "market_tickers": to_remove, "action": "delete_markets"})
            self.subscribed.difference_update(to_remove)
            self.events("kalshi_markets_removed", tickers=to_remove)

    async def _sync_loop(self):
        while True:
            try:
                await asyncio.wait_for(self.wanted_changed.wait(), timeout=2)
            except asyncio.TimeoutError:
                pass
            self.wanted_changed.clear()
            await self._reconcile()

    # -- connection loop -------------------------------------------------------

    async def run(self):
        from websockets.asyncio.client import connect

        backoff = 1
        while True:
            connected_at = None
            sync_task = None
            try:
                headers = self.signer.headers("GET", WS_SIGN_PATH)
                async with connect(self.ws_url, additional_headers=headers, max_size=None,
                                   ping_interval=20, ping_timeout=30, open_timeout=15,
                                   close_timeout=5) as ws:
                    self._reset_connection_state()
                    self.ws = ws
                    connected_at = time.monotonic()
                    self.events("kalshi_connected", url=self.ws_url)
                    await self._send("subscribe", {"channels": ["cfbenchmarks_value"], "index_ids": [INDEX_ID]})
                    sync_task = asyncio.create_task(self._sync_loop())
                    async for raw in ws:
                        self.handle(raw, now_ms())
                self.events("kalshi_closed", logging.WARNING)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self.events("kalshi_disconnected", logging.WARNING, error=repr(e)[:300])
            finally:
                if sync_task:
                    sync_task.cancel()
                self.ws = None
            if connected_at and time.monotonic() - connected_at > 60:
                backoff = 1
            await asyncio.sleep(backoff + random.random())
            backoff = min(backoff * 2, 60)


# --------------------------------------------------------------------------
# Market discovery + metadata + results polling
# --------------------------------------------------------------------------

META_FIELDS = ("status", "open_time", "close_time", "expected_expiration_time",
               "floor_strike", "cap_strike", "strike_type", "result", "expiration_value")


class MarketPoller:
    def __init__(self, rest: KalshiRest, feed: KalshiFeed, w_markets, w_results, events):
        self.rest = rest
        self.feed = feed
        self.w_markets = w_markets
        self.w_results = w_results
        self.events = events
        self.seen_until = {}       # ticker -> keep subscribed until (unix s)
        self.meta_seen = {}        # ticker -> tuple of META_FIELDS
        self.results_seen = set()

    async def _list(self, **params) -> list:
        params = {"series_ticker": SERIES, "limit": 200, **params}
        data = await self.rest.get("/markets", params)
        return data.get("markets") or []

    def _record_meta(self, markets: list):
        for m in markets:
            key = tuple(str(m.get(f)) for f in META_FIELDS)
            if self.meta_seen.get(m.get("ticker")) != key:
                self.meta_seen[m.get("ticker")] = key
                self.w_markets.write_obj({"rx": now_ms(), "d": m})

    async def run_discovery(self):
        backoff = 5
        while True:
            t = time.time()
            to_quarter = seconds_to_next_quarter(t)
            near_boundary = to_quarter < 75 or (900 - to_quarter) < 20
            try:
                markets = await self._list(status="open")
                if to_quarter < PRE_OPEN_SUBSCRIBE_S:
                    for m in await self._list(status="unopened"):
                        opens = parse_ts(m.get("open_time"))
                        if opens is not None and opens - t < PRE_OPEN_SUBSCRIBE_S:
                            markets.append(m)
                self._record_meta(markets)
                for m in markets:
                    if m.get("ticker"):
                        self.seen_until[m["ticker"]] = t + KEEP_AFTER_SEEN_S
                self.seen_until = {k: v for k, v in self.seen_until.items() if v > t}
                self.feed.set_wanted(set(self.seen_until))
                backoff = 5
                await asyncio.sleep(3 if near_boundary else 15)
            except urllib.error.HTTPError as e:
                self.events("rest_http_error", logging.WARNING, where="discovery", code=e.code)
                await asyncio.sleep(30 if e.code == 429 else backoff)
                backoff = min(backoff * 2, 120)
            except Exception as e:
                self.events("rest_error", logging.WARNING, where="discovery", error=repr(e)[:300])
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 120)

    async def run_results(self):
        while True:
            try:
                since = int(time.time()) - 6 * 3600
                for m in await self._list(status="settled", min_settled_ts=since):
                    tk = m.get("ticker")
                    if tk and tk not in self.results_seen:
                        self.results_seen.add(tk)
                        self.w_results.write_obj({"rx": now_ms(), "d": m})
                if len(self.results_seen) > 5000:   # keep memory bounded
                    self.results_seen = set(sorted(self.results_seen)[-2000:])
            except urllib.error.HTTPError as e:
                self.events("rest_http_error", logging.WARNING, where="results", code=e.code)
            except Exception as e:
                self.events("rest_error", logging.WARNING, where="results", error=repr(e)[:300])
            await asyncio.sleep(60)


# --------------------------------------------------------------------------
# Coinbase level-2 recorder
# --------------------------------------------------------------------------

async def run_coinbase_channel(channel: str, writer: StreamWriter, events: Events):
    """One connection per channel, so each has its own message sequence to check for gaps."""
    from websockets.asyncio.client import connect

    backoff = 1
    while True:
        connected_at = None
        try:
            async with connect(COINBASE_WS, max_size=None, ping_interval=20, ping_timeout=30,
                               open_timeout=15, close_timeout=5) as ws:
                connected_at = time.monotonic()
                events("coinbase_connected", channel=channel, products=",".join(COINBASE_PRODUCTS))
                await ws.send(json.dumps({"type": "subscribe", "product_ids": COINBASE_PRODUCTS,
                                          "channel": channel}))
                await ws.send(json.dumps({"type": "subscribe", "channel": "heartbeats"}))
                last_seq = None
                async for raw in ws:
                    rx = now_ms()
                    m = loads(raw)
                    seq = m.get("sequence_num")
                    if last_seq is not None and seq is not None and seq != last_seq + 1:
                        # Data can't be trusted after a gap: reconnect for a fresh snapshot.
                        events("coinbase_seq_gap", logging.WARNING, channel=channel, expected=last_seq + 1, got=seq)
                        break
                    if seq is not None:
                        last_seq = seq
                    ch = m.get("channel")
                    if ch == "heartbeats" or ch == "subscriptions":
                        continue
                    if m.get("type") == "error" or ch == "error":
                        events("coinbase_error", logging.WARNING, channel=channel, detail=str(m)[:300])
                    writer.write_raw(rx, raw)
            events("coinbase_closed", logging.WARNING, channel=channel)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            events("coinbase_disconnected", logging.WARNING, channel=channel, error=repr(e)[:300])
        if connected_at and time.monotonic() - connected_at > 60:
            backoff = 1
        await asyncio.sleep(backoff + random.random())
        backoff = min(backoff * 2, 60)


async def run_coinbase(writer: StreamWriter, events: Events):
    await asyncio.gather(*(run_coinbase_channel(ch, writer, events) for ch in COINBASE_CHANNELS))


# --------------------------------------------------------------------------
# Housekeeping
# --------------------------------------------------------------------------

async def flusher(writers):
    while True:
        await asyncio.sleep(FLUSH_EVERY_S)
        for w in writers:
            try:
                w.flush()
            except Exception as e:
                log.warning("flush failed for %s: %r", w.name, e)


async def summarizer(writers, feed: KalshiFeed, events: Events):
    while True:
        await asyncio.sleep(SUMMARY_EVERY_S)
        counts = {w.name: w.count for w in writers if w.name != "events"}
        for w in writers:
            w.count = 0
        free_gb = shutil.disk_usage(DATA_DIR).free / 1e9
        level = logging.WARNING if free_gb < 5 else logging.INFO
        events("summary", level, msgs_last_min=counts, markets=sorted(feed.subscribed),
               brti_avg60=feed.last_brti, disk_free_gb=round(free_gb, 1))


async def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if KALSHI_ENV not in ENDPOINTS:
        raise SystemExit("KALSHI_ENV must be 'prod' or 'demo'")
    rest_base, ws_url = ENDPOINTS[KALSHI_ENV]
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    signer = Signer(KALSHI_KEY_ID, KALSHI_KEY_PATH)
    names = ["brti", "kalshi", "markets", "results", "events"] + (["coinbase"] if RECORD_COINBASE else [])
    w = {n: StreamWriter(DATA_DIR, n) for n in names}
    events = Events(w["events"])
    events("recorder_start", env=KALSHI_ENV, series=SERIES, index=INDEX_ID,
           coinbase=RECORD_COINBASE and ",".join(COINBASE_PRODUCTS), data_dir=str(DATA_DIR))

    feed = KalshiFeed(ws_url, signer, w["kalshi"], w["brti"], events)
    poller = MarketPoller(KalshiRest(rest_base, signer), feed, w["markets"], w["results"], events)

    tasks = [
        asyncio.create_task(feed.run(), name="kalshi_ws"),
        asyncio.create_task(poller.run_discovery(), name="discovery"),
        asyncio.create_task(poller.run_results(), name="results"),
        asyncio.create_task(flusher(list(w.values())), name="flusher"),
        asyncio.create_task(summarizer(list(w.values()), feed, events), name="summary"),
    ]
    if RECORD_COINBASE:
        tasks.append(asyncio.create_task(run_coinbase(w["coinbase"], events), name="coinbase"))

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)

    waiter = asyncio.create_task(stop.wait())
    done, _ = await asyncio.wait(tasks + [waiter], return_when=asyncio.FIRST_COMPLETED)
    for t in done:
        if t is not waiter and t.exception():
            log.error("task %s crashed: %r", t.get_name(), t.exception())
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    events("recorder_stop")
    for writer in w.values():
        writer.close()


if __name__ == "__main__":
    asyncio.run(main())
