"""Historical OHLCV: fetch via alpaca-py, cache to parquet, clean frames.

DataFrame contract (used everywhere downstream):
  * index: tz-aware UTC ``DatetimeIndex`` named ``timestamp``; each timestamp is
    the bar's OPEN time (Alpaca's convention). This matters for the no-look-ahead
    sentiment join, which only attaches sentiment dated at/before the bar open.
  * columns: lowercase ``open, high, low, close, volume``.

If Alpaca is unreachable or keys are unset, :func:`get_data` degrades to a
deterministic SYNTHETIC series (clearly logged) so the backtest pipeline still
produces a result on first run. Synthetic data is NOT real market data.
"""
from __future__ import annotations

import time
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from config import CACHE_DIR, ensure_dirs, get_config
from logging_config import get_logger

logger = get_logger(__name__)

OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]


def _to_utc(ts) -> pd.Timestamp:
    """Coerce any date-like to a UTC tz-aware Timestamp (naive or aware safe)."""
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


# --------------------------------------------------------------------------- #
# Generic retry-with-backoff (also used by paper_trade for order calls)
# --------------------------------------------------------------------------- #
def retry_call(
    fn: Callable,
    *,
    attempts: int = 3,
    base_delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
    what: str = "operation",
):
    """Call ``fn`` with exponential backoff; re-raise the last error on failure."""
    delay = base_delay
    last_exc: BaseException | None = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except exceptions as exc:  # noqa: BLE001 - intentional broad guard
            last_exc = exc
            logger.warning("%s attempt %d/%d failed: %s", what, attempt, attempts, exc)
            if attempt < attempts:
                time.sleep(delay)
                delay *= backoff
    assert last_exc is not None
    raise last_exc


# --------------------------------------------------------------------------- #
# Timeframe parsing
# --------------------------------------------------------------------------- #
def parse_timeframe(timeframe: str) -> tuple[int, str]:
    """Parse e.g. ``"15Min"`` -> ``(15, "Minute")``. Units: Day/Hour/Minute."""
    tf = timeframe.strip()
    num = "".join(ch for ch in tf if ch.isdigit()) or "1"
    unit_raw = "".join(ch for ch in tf if ch.isalpha()).lower()
    unit_map = {
        "d": "Day", "day": "Day", "days": "Day",
        "h": "Hour", "hour": "Hour", "hours": "Hour",
        "m": "Minute", "min": "Minute", "minute": "Minute", "minutes": "Minute",
    }
    if unit_raw not in unit_map:
        raise ValueError(f"Unsupported timeframe {timeframe!r}")
    return int(num), unit_map[unit_raw]


def to_pandas_freq(timeframe: str) -> str:
    amount, unit = parse_timeframe(timeframe)
    if unit == "Day":
        return "B" if amount == 1 else f"{amount}B"  # business days
    if unit == "Hour":
        return f"{amount}h"
    return f"{amount}min"


def periods_per_year_for(timeframe: str) -> float:
    amount, unit = parse_timeframe(timeframe)
    if unit == "Day":
        return 252.0 / amount
    if unit == "Hour":
        return 252.0 * 6.5 / amount
    return 252.0 * 390.0 / amount


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise columns/index, drop dupes & bad rows, sort ascending."""
    df = df.copy()
    df.columns = [str(c).lower() for c in df.columns]
    missing = [c for c in OHLCV_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"OHLCV frame missing columns: {missing}")
    df = df[OHLCV_COLUMNS]

    idx = pd.DatetimeIndex(df.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    df.index = idx
    df.index.name = "timestamp"

    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=OHLCV_COLUMNS)
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    return df


# --------------------------------------------------------------------------- #
# Alpaca fetch
# --------------------------------------------------------------------------- #
def fetch_ohlcv(
    symbol: str,
    start,
    end,
    timeframe: str = "1Day",
    *,
    feed: str | None = None,
) -> pd.DataFrame:
    """Fetch bars from Alpaca's market-data API (retry-wrapped)."""
    from alpaca.data.enums import DataFeed
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

    cfg = get_config()
    key, secret = cfg.require_keys()
    feed = (feed or cfg.data_feed).lower()
    amount, unit = parse_timeframe(timeframe)
    tf = TimeFrame(amount, getattr(TimeFrameUnit, unit))

    client = StockHistoricalDataClient(key, secret)
    req = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=tf,
        start=pd.Timestamp(start).to_pydatetime(),
        end=pd.Timestamp(end).to_pydatetime(),
        feed=DataFeed(feed),
    )
    bars = retry_call(
        lambda: client.get_stock_bars(req),
        what=f"Alpaca get_stock_bars({symbol})",
    )
    df = bars.df
    if df is None or df.empty:
        raise RuntimeError(f"Alpaca returned no bars for {symbol} ({timeframe})")
    if isinstance(df.index, pd.MultiIndex):
        level = "symbol" if "symbol" in df.index.names else df.index.names[0]
        df = df.xs(symbol, level=level)
    return clean_ohlcv(df)


# --------------------------------------------------------------------------- #
# Synthetic fallback (deterministic GBM) — demo only, NOT real market data
# --------------------------------------------------------------------------- #
def synthetic_ohlcv(
    symbol: str,
    start,
    end,
    timeframe: str = "1Day",
    *,
    seed: int | None = None,
    annual_drift: float = 0.08,
    annual_vol: float = 0.20,
    start_price: float = 100.0,
) -> pd.DataFrame:
    """Deterministic geometric-Brownian-motion OHLCV so backtests run offline."""
    freq = to_pandas_freq(timeframe)
    idx = pd.date_range(start=_to_utc(start), end=_to_utc(end), freq=freq)
    n = len(idx)
    if n < 2:
        raise ValueError("Synthetic range too short; widen --start/--end")

    if seed is None:
        # Stable across processes (unlike builtin hash(), which is salted), so
        # synthetic backtests are reproducible run-to-run.
        seed = zlib.crc32(symbol.upper().encode()) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)

    ppy = periods_per_year_for(timeframe)
    dt = 1.0 / ppy
    drift = (annual_drift - 0.5 * annual_vol**2) * dt
    diffusion = annual_vol * np.sqrt(dt)
    log_rets = rng.normal(drift, diffusion, n)
    close = start_price * np.exp(np.cumsum(log_rets))

    open_ = np.empty(n)
    open_[0] = close[0]
    open_[1:] = close[:-1]  # open at prior close
    wick = np.abs(rng.normal(0.0, diffusion * 0.5, n)) * close
    high = np.maximum(open_, close) + wick
    low = np.clip(np.minimum(open_, close) - wick, 0.01, None)
    volume = rng.integers(100_000, 5_000_000, n).astype("float64")

    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )
    df.index.name = "timestamp"
    return clean_ohlcv(df)


# --------------------------------------------------------------------------- #
# Orchestration: cache -> Alpaca -> synthetic
# --------------------------------------------------------------------------- #
def _cache_path(symbol: str, timeframe: str, start, end, feed: str) -> Path:
    s = pd.Timestamp(start).strftime("%Y%m%d")
    e = pd.Timestamp(end).strftime("%Y%m%d")
    return CACHE_DIR / f"{symbol.upper()}_{timeframe}_{feed}_{s}_{e}.parquet"


def get_data(
    symbol: str,
    start,
    end,
    timeframe: str = "1Day",
    *,
    feed: str | None = None,
    use_cache: bool = True,
    allow_synthetic: bool = True,
    force_synthetic: bool = False,
) -> pd.DataFrame:
    """Return cleaned OHLCV, preferring cache, then Alpaca, then synthetic."""
    ensure_dirs()
    cfg = get_config()
    feed = (feed or cfg.data_feed).lower()

    if force_synthetic:
        logger.warning("Using forced SYNTHETIC data for %s (demo only).", symbol)
        return synthetic_ohlcv(symbol, start, end, timeframe)

    path = _cache_path(symbol, timeframe, start, end, feed)
    if use_cache and path.exists():
        try:
            df = clean_ohlcv(pd.read_parquet(path))
            logger.info("Loaded %d cached bars for %s (%s)", len(df), symbol, path.name)
            return df
        except Exception as exc:  # noqa: BLE001
            logger.warning("Cache read failed (%s); refetching: %s", path.name, exc)

    try:
        df = fetch_ohlcv(symbol, start, end, timeframe, feed=feed)
        try:
            df.to_parquet(path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Cache write failed for %s: %s", symbol, exc)
        logger.info("Fetched %d bars for %s from Alpaca [%s]", len(df), symbol, feed)
        return df
    except Exception as exc:  # noqa: BLE001
        logger.warning("Alpaca fetch failed for %s: %s", symbol, exc)
        if not allow_synthetic:
            raise
        logger.warning(
            "Falling back to SYNTHETIC data for %s (demo only; NOT real market data).",
            symbol,
        )
        return synthetic_ohlcv(symbol, start, end, timeframe)


def get_latest_bars(
    symbol: str,
    timeframe: str = "1Day",
    *,
    lookback_bars: int = 200,
    feed: str | None = None,
) -> pd.DataFrame:
    """Fetch the most recent ``lookback_bars`` bars from Alpaca (no cache).

    Used by the live paper loop. Pulls a generous calendar window and returns
    the trailing slice, so indicators with long warmups have enough history.
    """
    amount, unit = parse_timeframe(timeframe)
    now = datetime.now(timezone.utc)
    if unit == "Day":
        span = timedelta(days=int(lookback_bars * 1.6) + 10)
    elif unit == "Hour":
        span = timedelta(hours=amount * lookback_bars * 3 + 24)
    else:
        span = timedelta(minutes=amount * lookback_bars * 3 + 60)
    df = fetch_ohlcv(symbol, now - span, now, timeframe, feed=feed)
    return df.tail(lookback_bars)
