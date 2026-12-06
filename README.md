# Kalshi 15-minute BTC: data and research toolkit

Tools for studying Kalshi's 15-minute Bitcoin markets (series `KXBTC15M`). Every 15 minutes Kalshi lists a
binary contract that pays $1 if BTC's settlement index (CF Benchmarks' BRTI, averaged over the final 60 seconds)
ends at or above a target price. The contract trades from about 0¢ to 100¢ during the window.

The repo covers the whole research loop:

- **Collect:** record live market data around the clock, and backfill months of history.
- **Model:** price the contract from BTC's distance to the target, the time left and volatility.
- **Test:** run fixed, pre-stated rules against that history, after fees, on data the rules never saw.
- **Size:** turn a list of trades into month-ahead odds.

Nothing here places orders. A read-only Kalshi API key is enough.

## Layout

| Script | What it does |
|---|---|
| `recorder.py` | Records, 24/7: Kalshi order books, trades, market metadata and results for the series; BRTI ticks; Coinbase spot and futures order books and trades. Raw messages are stored untouched, stamped with local receive time in milliseconds, as `data/<stream>/<YYYY-MM-DD>/<HH>.jsonl.gz`. Reconnects on sequence gaps so a book is never built from incomplete data. |
| `status.py` | Health check: how fresh each stream is and how many messages it holds. |
| `watch.py` | Live one-line-per-second view of the current window. |
| `backfill.py` | Historical download: every window's market record, 1-minute candles and every public trade, plus Coinbase 1-minute candles and (with entitlement) BRTI tick history. Rate-limit aware and resumable. `--index` selects another CF Benchmarks index, e.g. `ETHUSD_RTI`. |
| `fasttrades.py` | Converts the trade history (~25k–40k trades per window) into a compact binary store, one file per day, so tests read it in seconds instead of minutes. |
| `tradeio.py` | Helpers for streaming the trade history one window at a time. |
| `analyze.py` | The fair-value model and a calibration and mispricing report (details below). |
| `montecarlo.py` | Month-ahead odds for any CSV of trades: rolling 30-day windows, shuffled trades and shuffled days, with compounding and fixed-size paths, fill rate, slippage and price-shift stress. `--demo` runs it on made-up data. |

## The fair-value model (`analyze.py`)

At any moment the contract settles YES if the final-minute BRTI average ends at or above the target. The model
treats that average as normally distributed around today's price:

- **Volatility:** a fast (15-minute) and a slow (60-minute) estimate, from BRTI returns or Coinbase OHLC
  (close-to-close, Parkinson or Garman–Klass). Combined by max, blend or either one alone.
- **Settlement averaging:** a 60-second average moves less than a spot price, so the variance of the final
  minute is reduced accordingly.
- **Source basis:** when pricing from Coinbase rather than BRTI, a noise term for the gap between the two,
  estimated from recent windows.

Then `z = (price − target) / settlement SD` and `P(YES) = Φ(z)`. A single scale factor is fitted on the earlier
part of the history only, and everything is scored on the later part.

The report covers:

- calibration of the model and of the market (when either says 70%, does YES win 70%?), with Brier scores;
- how often the market differs from the model by more than the taker fee, and what buying those differences at
  the ask and holding to settlement returned;
- breakdowns by volatility and volume spikes.

Every setting is a command-line flag, and `--sweep` compares several at once.

## How tests are run

Every test script follows the same rules:

- **Rules are fixed before looking at results.** Thresholds are textbook or set once, not tuned to the data.
- **Earlier vs later split.** History is cut by day: the first 60% fits anything that needs fitting, and a rule
  only counts if it makes money in **both** halves.
- **Costs are real.** Kalshi's taker fee, `ceil(0.07 × contracts × p × (1 − p))` cents per order. Entries pay the
  ask, exits hit the bid.
- **Honest error bars.** Minutes and trades inside one window share a BTC path, so t-values and standard errors
  are clustered by window (or by hour for hourly markets), not by trade.
- **No look-ahead.** Recorder timestamps are when the server received each message, which is what a live
  system could act on.

## Ideas tested and set aside

Kept as a record of what was tried. Each script's docstring states its exact rules. Results aren't included:
run them on your own download.

| Script | Question |
|---|---|
| `indicators.py` | Do classic indicators on BTC's 1-minute closes (momentum, RSI, Bollinger distance, MACD) predict the outcome beyond what the contract price already says? |
| `contract_ind.py` | Do the same indicators work on the contract's own chart, judged by moves in excess of fair value? |
| `candles.py` | Candlestick patterns on 5-second contract candles, built from mids and from last trades. |
| `bollinger.py`, `breakout.py`, `bollinger_charts.py` | Bollinger band reversals vs volume breakouts on the contract chart, with stops, targets and band-state filters. |
| `markout.py` | Is resting-order (maker) liquidity worth providing? Markouts of every historical fill, by size, flow, price level and time in the window. |
| `scalp.py` | Maker scalping simulator: enter with a resting order, exit at a profit target or stop. |
| `trendtest.py` | BTC trend following on Coinbase hourly candles since 2016: 20/10 breakout, 30-day momentum, 9/50 EMA cross and 48h/24h, volatility-targeted, long/short and long-only, at two cost levels. |

## Setup

Python 3.11 or newer.

```
git clone <this repo> && cd kalshi-research
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt          # only the recorder needs these
cp .env.example .env                     # add your read-only key id and key path
```

Download history, then run the model:

```
nohup nice -n 10 python backfill.py --days 90 > backfill.log 2>&1 &
python fasttrades.py convert
python analyze.py
```

To record live, run `recorder.py` (see `recorder.service.example` for a systemd unit), then check it with
`python status.py`.

Market data stays out of the repo (see `.gitignore`). It is large, and Kalshi's terms govern redistribution.

## Disclaimer

For research and education. Nothing here is investment advice. Prediction markets carry real risk of loss.
