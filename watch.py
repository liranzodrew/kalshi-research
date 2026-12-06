#!/usr/bin/env python3
"""
Live view of the current KXBTC15M window, one line per second:

  time  BRTI  target  distance  |  YES bid/ask  |  book depth (top 3 levels)  |  taker flow  |  time left

Uses its own read-only connection; the recorder is not affected.
Run:   python watch.py        (Ctrl+C to stop)
"""

import asyncio
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
for line in (HERE / ".env").read_text().splitlines() if (HERE / ".env").exists() else []:
    if "=" in line and not line.strip().startswith("#"):
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())
sys.path.insert(0, str(HERE))
import recorder  # noqa: E402  (reuses its signing and endpoints)

DEPTH = 3


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


class View:
    def __init__(self):
        self.reset(None, None, None)
        self.brti = self.brti_avg = None

    def reset(self, ticker, target, close_ts):
        self.ticker, self.target, self.close_ts = ticker, target, close_ts
        self.yes, self.no = {}, {}           # price -> contracts resting (bids on each side)
        self.flow_yes = self.flow_no = 0.0   # taker contracts this second
        self.last = None

    def on(self, m):
        t, msg = m.get("type"), m.get("msg") or {}
        if t == "cfbenchmarks_value":
            try:
                self.brti = f(json.loads(msg.get("data") or "{}").get("value"))
            except ValueError:
                pass
            self.brti_avg = f((msg.get("avg_60s_data") or {}).get("value")) or self.brti_avg
        elif msg.get("market_ticker") != self.ticker:
            return
        elif t == "orderbook_snapshot":
            self.yes = {f(p): f(q) for p, q in msg.get("yes_dollars_fp") or []}
            self.no = {f(p): f(q) for p, q in msg.get("no_dollars_fp") or []}
        elif t == "orderbook_delta":
            book = self.yes if msg.get("side") == "yes" else self.no
            p = f(msg.get("price_dollars"))
            q = book.get(p, 0.0) + f(msg.get("delta_fp"))
            if q > 1e-9:
                book[p] = q
            else:
                book.pop(p, None)
        elif t == "trade":
            side = msg.get("taker_outcome_side") or msg.get("taker_side")
            n = f(msg.get("count_fp"))
            if side == "yes":
                self.flow_yes += n
            elif side == "no":
                self.flow_no += n
            self.last = (f(msg.get("yes_price_dollars")), n, side)

    def line(self):
        now = time.time()
        parts = [datetime.now().strftime("%H:%M:%S")]
        if self.brti:
            parts.append(f"BRTI {self.brti:,.2f}")
        if self.target and self.brti_avg:
            d = self.brti_avg - self.target
            parts.append(f"vs target {d:+,.2f} ({d / self.target:+.3%})")
        bids = sorted(self.yes.items(), reverse=True)
        asks = sorted(((1 - p, q) for p, q in self.no.items()))     # a NO bid at p = YES ask at 1-p
        bid = f"{bids[0][0] * 100:.0f}" if bids else "--"
        ask = f"{asks[0][0] * 100:.0f}" if asks else "--"
        parts.append(f"YES {bid}/{ask}¢")
        bd, ad = sum(q for _, q in bids[:DEPTH]), sum(q for _, q in asks[:DEPTH])
        imb = (bd - ad) / (bd + ad) if bd + ad else 0
        parts.append(f"depth {bd:,.0f} bid / {ad:,.0f} ask ({imb:+.0%})")
        parts.append(f"flow {self.flow_yes:,.0f} YES / {self.flow_no:,.0f} NO")
        if self.close_ts:
            left = max(0, int(self.close_ts - now))
            parts.append(f"{left // 60}m{left % 60:02d}s left")
        self.flow_yes = self.flow_no = 0.0
        return " | ".join(parts)


async def current_market(rest):
    data = await rest.get("/markets", {"series_ticker": recorder.SERIES, "status": "open", "limit": 50})
    now = time.time()
    best = None
    for m in data.get("markets") or []:
        close = recorder.parse_ts(m.get("close_time"))
        if close and close > now and (best is None or close < best[0]):
            best = (close, m)
    return best


async def main():
    rest_base, ws_url = recorder.ENDPOINTS[recorder.KALSHI_ENV]
    signer = recorder.Signer(recorder.KALSHI_KEY_ID, recorder.KALSHI_KEY_PATH)
    rest = recorder.KalshiRest(rest_base, signer)
    from websockets.asyncio.client import connect

    view = View()
    print(__doc__.strip().splitlines()[2].strip(), "\n", flush=True)
    while True:
        found = await current_market(rest)
        if not found:
            print("No open window right now; checking again in 10s", flush=True)
            await asyncio.sleep(10)
            continue
        close_ts, m = found
        view.reset(m["ticker"], f(m.get("floor_strike")) or None, close_ts)
        print(f"--- {m['ticker']}  target {view.target}  closes {datetime.fromtimestamp(close_ts):%H:%M:%S}",
              flush=True)
        try:
            async with connect(ws_url, additional_headers=signer.headers("GET", recorder.WS_SIGN_PATH),
                               max_size=None, ping_interval=20, ping_timeout=30) as ws:
                await ws.send(json.dumps({"id": 1, "cmd": "subscribe", "params": {
                    "channels": ["cfbenchmarks_value"], "index_ids": [recorder.INDEX_ID]}}))
                await ws.send(json.dumps({"id": 2, "cmd": "subscribe", "params": {
                    "channels": ["orderbook_delta", "trade"], "market_tickers": [view.ticker]}}))

                async def printer():
                    while True:
                        await asyncio.sleep(1)
                        print(view.line(), flush=True)
                        if time.time() > close_ts + 2:
                            await ws.close()       # window over: reconnect on the next one
                            return

                task = asyncio.create_task(printer())
                try:
                    async for raw in ws:
                        view.on(recorder.loads(raw))
                finally:
                    task.cancel()
        except Exception as e:
            print(f"(connection issue: {e!r}; retrying)", flush=True)
            await asyncio.sleep(3)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
