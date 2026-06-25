"""Assert no future data leaks into features, signals, or the sentiment join."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import data
import indicators
from sentiment import join_sentiment
from strategy import SmaRsiStrategy, to_next_bar_target


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    # Deterministic synthetic OHLCV, long enough to clear all warmups.
    return data.synthetic_ohlcv("TEST", "2018-01-01", "2024-01-01", "1Day", seed=7)


@pytest.fixture(scope="module")
def strat() -> SmaRsiStrategy:
    # use_sentiment off so this exercises the pure indicator path.
    return SmaRsiStrategy(fast=20, slow=50, rsi_period=14, use_sentiment=False)


def test_truncation_invariance(df, strat):
    """Signals on a truncated history must equal the prefix of the full-history
    signals — i.e. future bars cannot change past signals."""
    full = strat.generate_signals(df)
    for k in (80, 150, 400, len(df) - 1):
        trunc = strat.generate_signals(df.iloc[:k])
        pd.testing.assert_series_equal(
            trunc, full.iloc[:k], check_freq=False, check_names=False
        )


def test_future_perturbation_does_not_change_past_signals(df, strat):
    """Mutating bars after k must leave every signal at/below k unchanged."""
    k = 600
    orig = strat.generate_signals(df)

    poisoned = df.copy()
    future = poisoned.index[k + 1:]
    poisoned.loc[future, ["open", "high", "low", "close"]] *= 5.0  # wildly different future
    perturbed = strat.generate_signals(poisoned)

    pd.testing.assert_series_equal(
        perturbed.iloc[: k + 1], orig.iloc[: k + 1], check_freq=False
    )


def test_indicators_only_use_past_bars(df):
    """RSI/SMA/ATR at bar t must be invariant to changes after t."""
    k = 500
    base_close = df["close"]
    rsi_full = indicators.rsi(base_close, 14)
    sma_full = indicators.sma(base_close, 20)

    poisoned = df.copy()
    poisoned.iloc[k + 1:, poisoned.columns.get_loc("close")] *= 3.0
    rsi_p = indicators.rsi(poisoned["close"], 14)
    sma_p = indicators.sma(poisoned["close"], 20)

    pd.testing.assert_series_equal(rsi_p.iloc[: k + 1], rsi_full.iloc[: k + 1], check_names=False)
    pd.testing.assert_series_equal(sma_p.iloc[: k + 1], sma_full.iloc[: k + 1], check_names=False)


def test_next_bar_target_is_shifted_by_one():
    """Execution target at bar t must equal the signal decided at bar t-1."""
    s = pd.Series([0, 1, 1, 0, -1, 1], dtype=float)
    target = to_next_bar_target(s)
    assert target.iloc[0] == 0.0  # nothing to act on at the first bar
    for i in range(1, len(s)):
        assert target.iloc[i] == s.iloc[i - 1]


def test_sentiment_join_has_no_lookahead():
    """A sentiment item timestamped AFTER a bar's open must not reach that bar."""
    opens = pd.date_range("2024-01-01", periods=10, freq="D", tz="UTC")  # bar OPEN times (00:00)
    bars = pd.DataFrame(
        {
            "open": np.arange(10, dtype=float) + 100,
            "high": np.arange(10, dtype=float) + 101,
            "low": np.arange(10, dtype=float) + 99,
            "close": np.arange(10, dtype=float) + 100.5,
            "volume": 1_000.0,
        },
        index=opens,
    )
    bars.index.name = "timestamp"

    sentiment = pd.DataFrame(
        {
            "timestamp": [
                pd.Timestamp("2023-12-31 12:00", tz="UTC"),  # before bar 0 -> applies from bar 0
                pd.Timestamp("2024-01-03 09:00", tz="UTC"),  # AFTER Jan-03 open (00:00)
            ],
            "symbol": ["MARKET", "MARKET"],
            "score": [0.5, -0.8],
        }
    )

    joined = join_sentiment(bars, sentiment, symbol="TEST")
    s = joined["sentiment"]
    # Jan 01-03 only "see" the 0.5 item; the -0.8 (09:00 on Jan-03) leaks only
    # into Jan-04 onward, because it is timestamped after the Jan-03 open.
    assert (s.loc["2024-01-01":"2024-01-03"] == 0.5).all()
    assert (s.loc["2024-01-04":"2024-01-10"] == -0.8).all()
