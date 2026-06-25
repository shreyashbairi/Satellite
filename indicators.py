"""Technical indicators.

Prefers ``pandas_ta`` (the OpenBB-maintained fork; see requirements.txt) when it
is importable, and otherwise falls back to vetted pure-pandas implementations
that produce equivalent results. Either way, EVERY indicator here is computed
using ONLY past and current bars (rolling / ewm / shift-of-prior), so they never
leak future information — the property tests in ``tests/`` rely on this.
"""
from __future__ import annotations

import pandas as pd

try:  # pragma: no cover - exercised implicitly depending on environment
    # The OpenBB pandas_ta fork's maps.py calls importlib.metadata.distribution()
    # but only does `import importlib`; pre-importing the submodule here registers
    # `importlib.metadata` so that call resolves on Python 3.12.
    import importlib.metadata  # noqa: F401
    import pandas_ta as _pta  # noqa: F401  (OpenBB fork imports as `pandas_ta`)

    _HAS_PTA = True
except Exception:  # pragma: no cover
    _pta = None
    _HAS_PTA = False


def has_pandas_ta() -> bool:
    """Return True if the pandas_ta backend is available."""
    return _HAS_PTA


def sma(series: pd.Series, length: int) -> pd.Series:
    """Simple moving average over ``length`` bars (backward-looking)."""
    if _HAS_PTA:
        out = _pta.sma(series, length=length)
        if out is not None:
            return out
    return series.rolling(window=length, min_periods=length).mean()


def rsi(series: pd.Series, length: int = 14) -> pd.Series:
    """Wilder's Relative Strength Index (0..100), backward-looking."""
    if _HAS_PTA:
        out = _pta.rsi(series, length=length)
        if out is not None:
            return out
    return _rsi_wilder(series, length)


def atr(
    high: pd.Series, low: pd.Series, close: pd.Series, length: int = 14
) -> pd.Series:
    """Average True Range (Wilder smoothing), backward-looking."""
    if _HAS_PTA:
        out = _pta.atr(high, low, close, length=length)
        if out is not None:
            return out
    return _atr_wilder(high, low, close, length)


# --------------------------------------------------------------------------- #
# Pure-pandas fallbacks (Wilder's RMA smoothing)
# --------------------------------------------------------------------------- #
def _rsi_wilder(series: pd.Series, length: int) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    rs = avg_gain / avg_loss
    out = 100.0 - (100.0 / (1.0 + rs))
    # When avg_loss == 0 the RSI is defined as 100.
    out = out.where(avg_loss != 0, 100.0)
    out.name = f"RSI_{length}"
    return out


def _atr_wilder(
    high: pd.Series, low: pd.Series, close: pd.Series, length: int
) -> pd.Series:
    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out = true_range.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    out.name = f"ATR_{length}"
    return out
