"""Strategy interface and one worked example (SMA crossover filtered by RSI).

Signal convention
-----------------
``generate_signals(df)`` returns an integer Series aligned to ``df.index`` whose
values are the *desired position* for each bar, in ``{-1, 0, +1}``:

    +1  -> want to be long
     0  -> want to be flat
    -1  -> want to be short

CRITICAL — no look-ahead: the signal at bar ``t`` is computed using ONLY data up
to and including bar ``t`` (its close). Turning that desire into an executed
trade is the backtest/execution layer's job, and it always defers execution to
the NEXT bar's open via :func:`to_next_bar_target` (vectorbt path) or
backtrader's native next-bar fill. A signal is therefore never actionable on the
same bar that produced it.
"""
from __future__ import annotations

import abc

import numpy as np
import pandas as pd

import indicators
from logging_config import get_logger

logger = get_logger(__name__)

REQUIRED_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume")
VALID_SIGNALS: frozenset[int] = frozenset({-1, 0, 1})


def to_next_bar_target(signals: pd.Series) -> pd.Series:
    """Shift desired positions forward one bar (next-bar-open execution).

    ``signal[t]`` is decided at the close of bar ``t``; the earliest it can be
    acted upon is the open of bar ``t+1``. Shifting by one bar encodes exactly
    that and is the single place look-ahead is prevented on the vectorbt path.
    """
    return signals.shift(1).fillna(0.0)


class Strategy(abc.ABC):
    """Abstract base for all strategies."""

    #: Short identifier used in logs / CLI selection.
    name: str = "strategy"

    @abc.abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """Return desired positions in ``{-1, 0, 1}`` aligned to ``df.index``.

        Implementations MUST use only data up to and including each bar.
        """
        raise NotImplementedError

    @staticmethod
    def _require_columns(df: pd.DataFrame) -> None:
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"DataFrame missing required columns: {missing}")

    @staticmethod
    def _finalize(signals: pd.Series, index: pd.Index) -> pd.Series:
        """Align to ``index``, fill warmup NaNs with 0, validate the domain."""
        out = signals.reindex(index).fillna(0).astype(int)
        extra = set(np.unique(out.to_numpy())) - VALID_SIGNALS
        if extra:
            raise ValueError(f"Signals contain illegal values {extra}; must be -1/0/1")
        out.name = "signal"
        return out


class SmaRsiStrategy(Strategy):
    """Long/flat SMA crossover, filtered by RSI (the worked example).

    Go long when the fast SMA is above the slow SMA (uptrend) *and* RSI is below
    the overbought threshold (don't chase exhausted moves); otherwise stay flat.

    Optional sentiment gate: if the input frame carries a ``sentiment`` column
    (joined offline, with no look-ahead, by :mod:`sentiment`), longs are
    additionally suppressed whenever the as-of sentiment is below
    ``sentiment_floor``. The column is *read as numbers only* — no model ever
    runs here.
    """

    name = "sma_rsi"

    def __init__(
        self,
        fast: int = 20,
        slow: int = 50,
        rsi_period: int = 14,
        rsi_overbought: float = 70.0,
        use_sentiment: bool = True,
        sentiment_floor: float = -0.25,
    ) -> None:
        if fast >= slow:
            raise ValueError(f"fast ({fast}) must be < slow ({slow})")
        self.fast = fast
        self.slow = slow
        self.rsi_period = rsi_period
        self.rsi_overbought = rsi_overbought
        self.use_sentiment = use_sentiment
        self.sentiment_floor = sentiment_floor

    @property
    def params(self) -> dict:
        return {
            "fast": self.fast,
            "slow": self.slow,
            "rsi_period": self.rsi_period,
            "rsi_overbought": self.rsi_overbought,
            "use_sentiment": self.use_sentiment,
            "sentiment_floor": self.sentiment_floor,
        }

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        self._require_columns(df)
        close = df["close"]

        fast_sma = indicators.sma(close, self.fast)
        slow_sma = indicators.sma(close, self.slow)
        rsi = indicators.rsi(close, self.rsi_period)

        long_cond = (fast_sma > slow_sma) & (rsi < self.rsi_overbought)

        if self.use_sentiment and "sentiment" in df.columns:
            # Numbers only — the sentiment column was precomputed offline.
            long_cond = long_cond & (df["sentiment"].fillna(0.0) >= self.sentiment_floor)
            logger.debug("Sentiment gate active (floor=%s)", self.sentiment_floor)

        signal = pd.Series(0, index=df.index, dtype=int)
        signal[long_cond.fillna(False)] = 1
        return self._finalize(signal, df.index)


#: Registry for CLI selection.
STRATEGIES: dict[str, type[Strategy]] = {
    SmaRsiStrategy.name: SmaRsiStrategy,
}


def get_strategy(name: str, **params) -> Strategy:
    """Instantiate a registered strategy by name."""
    try:
        cls = STRATEGIES[name]
    except KeyError:
        raise KeyError(
            f"Unknown strategy {name!r}. Available: {sorted(STRATEGIES)}"
        ) from None
    return cls(**params)
