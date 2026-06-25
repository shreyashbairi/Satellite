# Satellite — local backtesting + paper-trading harness

A small, self-contained framework for a **satellite** algorithmic-trading sleeve.
Define a strategy behind a clean interface, backtest it fast with **vectorbt**,
re-run it realistically with **backtrader** (commission + slippage), optionally
enrich signals with **offline** sentiment from a local **ollama** model, and
deploy a validated strategy to an **Alpaca paper** account — always compared
against a buy-and-hold benchmark.

> ### ⚠️ Paper only by design
> This project **never trades live capital by default**. The Alpaca client is
> created with `paper=True`. Live trading requires **both** the environment
> variable `ALPACA_ALLOW_LIVE=true` **and** an explicit `--live` CLI flag, and it
> prints a loud warning banner. This is a *separate* project from any portfolio
> tracker — keep it in its own repo. **Never commit your `.env` / API keys.**

Core guarantees, enforced in code and tests:

1. **Paper by default**, dual-gated live mode.
2. **Zero look-ahead** — indicators use only data up to the current bar, trades
   execute on the **next bar's open**, and sentiment joined to a bar may use only
   items timestamped at/before that bar's **open**. Asserted in `tests/`.
3. **5% max risk per trade** — `risk = |entry − stop| × size ≤ 5% of equity`,
   hard-enforced (resize or reject). Asserted in `tests/`.
4. **The LLM never runs in the loop** — sentiment is precomputed offline to a
   static parquet; the backtest/trading loop reads numbers only.
5. **Resilient I/O** — all Alpaca/network calls retry with backoff, log, and
   degrade gracefully (skip a bar / use cached data) instead of crashing.

---

## 1. Requirements

- **Python 3.12**
- An **Alpaca** account (free) for paper trading + market data
- **ollama** (optional, only for the offline sentiment step)

This project pins a specific dependency set for compatibility. In short:
`vectorbt 0.26.2` (the last open-source release) requires `numpy < 2`, so the
whole stack stays on numpy 1.26. Technical indicators use OpenBB's maintained
`pandas-ta` fork (`pandas-ta-openbb`, which still imports as `pandas_ta`); if it
is ever unavailable, `indicators.py` falls back to equivalent pure-pandas code.
`plotly` is pinned `< 6` because vectorbt 0.26.2 uses a template plotly 6 removed.

## 2. Setup

### macOS / Linux
```bash
cd Satellite
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env        # then edit .env with your PAPER keys
```

### Windows (PowerShell)
```powershell
cd Satellite
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env       # then edit .env with your PAPER keys
```

All paths in the code use `pathlib`, so it runs identically on macOS and Windows.
Logs are written to `./logs/satellite.log` (rotating, 5 MB × 5).

## 3. Alpaca paper account + keys

1. Sign up / log in at <https://app.alpaca.markets>.
2. Switch to **Paper Trading** (toggle in the dashboard).
3. **Generate** an API key pair under *Paper Trading → API Keys*.
4. Put them in `.env`:
   ```ini
   ALPACA_API_KEY=PK...your_paper_key...
   ALPACA_SECRET_KEY=...your_paper_secret...
   ```
   Keep `ALPACA_ALLOW_LIVE=false`. `.env` is git-ignored — never commit it.

### STEP 0 — connection test (run this first)
```bash
python connection_test.py
# or:  python run.py connection-test
```
Expected output:
```
=== Alpaca connection OK ===
  Mode           : PAPER
  Account number : PA........
  Status         : ACTIVE
  Buying power   : $200,000.00
  ...
```
If it **fails**, fix `.env` and re-run before doing anything else. The error is
printed verbatim (e.g. `403 forbidden` ⇒ wrong/missing keys; network errors ⇒
check connectivity).

## 4. Run a backtest (works on first run)

`data.py` caches OHLCV to `data/` (git-ignored). **If no keys are set or Alpaca
is unreachable, it falls back to deterministic *synthetic* data** (clearly
logged) so the pipeline always produces a result + benchmark comparison.

```bash
# Fast vectorbt backtest of the example SMA+RSI strategy vs buy-and-hold
python run.py backtest-vbt --symbols AAPL --start 2021-01-01

# Realistic event-driven pass with commission + slippage
python run.py backtest-bt --symbols AAPL --start 2021-01-01

# Force the offline synthetic demo data (no keys needed)
python run.py backtest-vbt --symbols DEMO --synthetic
```
Sample output:
```
========================================================
  AAPL  —  sma_rsi [vectorbt]
========================================================
Metric            sma_rsi [vector…        Buy & Hold
------------------------------------------------------
Total Return              42.13%            58.40%
CAGR                      12.05%            16.10%
Sharpe                      0.91              0.78
Max Drawdown             -14.20%           -31.40%
Win Rate                  55.00%           100.00%
Exposure                  61.30%           100.00%
Final Equity             $1,158.59         $1,290.10
```

Useful flags: `--timeframe 1Hour`, `--cash 5000`, `--fast 10 --slow 30`,
`--rsi-overbought 75`, `--commission 0.001 --slippage 0.001`, `--no-sentiment`.

## 5. Offline sentiment (optional)

The model runs **only** in this step, never inside a backtest or the trading loop.

### Install ollama + a small model
- **macOS:** `brew install ollama` (or download from <https://ollama.com/download>),
  then `ollama serve` in one terminal.
- **Windows:** install from <https://ollama.com/download>; it runs as a service.

Pull a small model and set it in `.env`:
```bash
ollama pull llama3.2:3b      # ~2 GB; or qwen2.5:3b / gemma2:2b
# .env -> SENTIMENT_MODEL=llama3.2:3b
```

### Precompute the sentiment parquet
Drop raw text into `sentiment_raw/` (see `sample_headlines.jsonl`). Supported:
- **`.jsonl`** — one JSON object per line: `{"timestamp": "...", "symbol": "AAPL", "text": "..."}`
- **`.csv`**  — columns `timestamp, symbol, text` (symbol optional)
- **`.txt`**  — filename like `2024-03-01T13-30-00Z_AAPL_news.txt`; one headline per line

Then build it (run manually, separate from any backtest):
```bash
python sentiment.py build
# -> data/sentiment/sentiment.parquet
```
Backtests and the paper loop automatically join it with **no look-ahead** (each
bar only sees sentiment dated at/before its open). Disable with `--no-sentiment`.

## 6. Paper trading

Run a validated strategy against your Alpaca **paper** account:
```bash
# Single pass right now, without submitting (safe to try anytime)
python run.py paper --symbols AAPL,MSFT --once --ignore-clock --dry-run

# Live paper loop every 5 minutes during market hours, real paper orders
python run.py paper --symbols AAPL,MSFT --interval 300
```
Each pass pulls the latest bars, generates the next-bar signal, sizes it with an
ATR-based stop under the **5% risk cap**, and submits the delta as a paper market
order (retry-wrapped). `--dry-run` logs intended orders without sending them.

> Live mode (discouraged): only if you *really* mean it, set
> `ALPACA_ALLOW_LIVE=true` in `.env` **and** pass `--live`. Anything less stays
> paper. You will see a red-flag banner if live ever activates.

## 7. Tests

```bash
pytest -q
```
- `tests/test_no_lookahead.py` — truncation invariance, future-perturbation
  invariance, the next-bar execution shift, and the sentiment-join no-look-ahead.
- `tests/test_risk_cap.py` — the 5% cap holds across 2,000 random inputs, plus
  resize/reject edge cases.

## 8. Configuration (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `ALPACA_API_KEY` / `ALPACA_SECRET_KEY` | — | Paper keys |
| `ALPACA_ALLOW_LIVE` | `false` | One of two gates for live (also needs `--live`) |
| `SATELLITE_EQUITY_USD` | `815` | Sleeve size (≈ AED 3,000); default backtest cash |
| `MAX_RISK_PER_TRADE` | `0.05` | Hard 5% per-trade risk cap |
| `COMMISSION` | `0.0` | Fraction of notional (backtrader pass) |
| `SLIPPAGE` | `0.0005` | Fraction applied against fills (backtrader pass) |
| `UNIVERSE` | `SPY,AAPL,MSFT` | Symbols to test/trade |
| `ALPACA_DATA_FEED` | `iex` | Market-data feed (free plans use `iex`) |
| `SENTIMENT_MODEL` | `llama3.2:3b` | Local ollama model for offline scoring |

## 9. Project layout

```
config.py          settings + paths + the live-trading safety gate
logging_config.py  rotating file + console logging -> ./logs/
data.py            Alpaca OHLCV fetch + parquet cache + synthetic fallback
indicators.py      SMA / RSI / ATR (pandas_ta, with pure-pandas fallback)
strategy.py        Strategy ABC + SMA-crossover-filtered-by-RSI example
sentiment.py       OFFLINE ollama scoring + no-look-ahead loader (run manually)
risk.py            position sizing + 5% risk cap (resize/reject)
metrics.py         returns/CAGR/Sharpe/maxDD/win-rate/exposure + benchmark
backtest_vbt.py    vectorbt backtest (fast; next-bar-open execution)
backtest_bt.py     backtrader backtest (commission + slippage)
paper_trade.py     Alpaca paper loop with all safety constraints
connection_test.py STEP 0 connection check
run.py             CLI: connection-test / backtest-vbt / backtest-bt / paper
tests/             no-look-ahead + risk-cap property tests
```

## 10. Defining your own strategy

Subclass `Strategy` and return desired positions in `{-1, 0, +1}` using only
past/current data — the engines handle next-bar execution and the benchmark:

```python
import indicators
from strategy import Strategy

class MyStrategy(Strategy):
    name = "my_strategy"
    def generate_signals(self, df):
        self._require_columns(df)
        fast = indicators.sma(df["close"], 10)
        slow = indicators.sma(df["close"], 40)
        signal = (fast > slow).astype(int)          # 1 = long, 0 = flat
        return self._finalize(signal, df.index)
```
Register it in `strategy.STRATEGIES` to select it via `--strategy my_strategy`.
```
