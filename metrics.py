"""Performance metrics and the buy-and-hold benchmark.

Every backtest (vectorbt and backtrader) reports the SAME set of metrics through
this module, and always alongside a buy-and-hold benchmark on the same price
series, so results are comparable apples-to-apples.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

TRADING_DAYS: float = 252.0


@dataclass
class BacktestResult:
    """Bundle returned by the backtest engines."""

    name: str
    equity: pd.Series
    returns: pd.Series
    metrics: dict
    benchmark_equity: pd.Series
    benchmark_metrics: dict
    trades: pd.DataFrame | None = None
    meta: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Individual metrics
# --------------------------------------------------------------------------- #
def infer_periods_per_year(index: pd.DatetimeIndex) -> float:
    """Best-effort annualisation factor from the bar spacing."""
    if index is None or len(index) < 3:
        return TRADING_DAYS
    diffs = np.diff(index.asi8.astype("float64"))  # nanoseconds
    med_ns = float(np.median(diffs))
    if med_ns <= 0:
        return TRADING_DAYS
    seconds = med_ns / 1e9
    if seconds >= 0.9 * 86400:  # ~daily or coarser
        return TRADING_DAYS
    minutes = seconds / 60.0
    if minutes >= 55:  # ~hourly within a 6.5h regular session
        return TRADING_DAYS * 6.5
    if minutes >= 0.9:  # ~1-minute bars, 390 min/session
        return TRADING_DAYS * 390.0
    return TRADING_DAYS


def total_return(equity: pd.Series) -> float:
    if len(equity) < 2 or float(equity.iloc[0]) == 0:
        return float("nan")
    return float(equity.iloc[-1]) / float(equity.iloc[0]) - 1.0


def cagr(equity: pd.Series) -> float:
    if len(equity) < 2:
        return float("nan")
    start_v, end_v = float(equity.iloc[0]), float(equity.iloc[-1])
    if start_v <= 0 or end_v <= 0:
        return float("nan")
    years = (equity.index[-1] - equity.index[0]).total_seconds() / (365.25 * 86400)
    if years <= 0:
        return float("nan")
    return (end_v / start_v) ** (1.0 / years) - 1.0


def sharpe(returns: pd.Series, periods_per_year: float, rf: float = 0.0) -> float:
    r = returns.dropna()
    if len(r) < 2:
        return float("nan")
    excess = r - rf / periods_per_year
    sd = float(excess.std(ddof=1))
    if sd == 0 or np.isnan(sd):
        return float("nan")
    return float(np.sqrt(periods_per_year) * excess.mean() / sd)


def max_drawdown(equity: pd.Series) -> float:
    if len(equity) == 0:
        return float("nan")
    dd = equity / equity.cummax() - 1.0
    return float(dd.min())


def win_rate(trade_returns) -> float:
    if trade_returns is None:
        return float("nan")
    arr = np.asarray(list(trade_returns), dtype="float64")
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return float("nan")
    return float((arr > 0).mean())


def exposure(position) -> float:
    if position is None or len(position) == 0:
        return float("nan")
    p = np.asarray(position, dtype="float64")
    return float((p != 0).mean())


def compute_metrics(
    equity: pd.Series,
    *,
    position: pd.Series | None = None,
    trade_returns=None,
    periods_per_year: float | None = None,
) -> dict:
    """Compute the full metric set from an equity curve."""
    equity = equity.dropna()
    if periods_per_year is None:
        periods_per_year = infer_periods_per_year(equity.index)
    rets = equity.pct_change().dropna()
    return {
        "total_return": total_return(equity),
        "cagr": cagr(equity),
        "sharpe": sharpe(rets, periods_per_year),
        "max_drawdown": max_drawdown(equity),
        "win_rate": win_rate(trade_returns),
        "exposure": exposure(position),
        "periods_per_year": periods_per_year,
        "final_equity": float(equity.iloc[-1]) if len(equity) else float("nan"),
        "n_bars": int(len(equity)),
    }


# --------------------------------------------------------------------------- #
# Buy-and-hold benchmark
# --------------------------------------------------------------------------- #
def buy_and_hold_equity(price: pd.Series, init_cash: float) -> pd.Series:
    """Equity curve of buying at the first bar and holding to the last."""
    price = price.dropna()
    if len(price) == 0:
        return pd.Series(dtype="float64")
    shares = float(init_cash) / float(price.iloc[0])
    return (price * shares).rename("benchmark_equity")


def benchmark_metrics(
    price: pd.Series, init_cash: float, *, periods_per_year: float | None = None
) -> tuple[pd.Series, dict]:
    """Buy-and-hold equity curve and its metrics on the same price series."""
    eq = buy_and_hold_equity(price, init_cash)
    pos = pd.Series(1.0, index=eq.index)
    trades = [total_return(eq)] if len(eq) >= 2 else []
    m = compute_metrics(
        eq, position=pos, trade_returns=trades, periods_per_year=periods_per_year
    )
    return eq, m


# --------------------------------------------------------------------------- #
# Pretty comparison table
# --------------------------------------------------------------------------- #
_PCT_KEYS = {"total_return", "cagr", "max_drawdown", "win_rate", "exposure"}


def _fmt(key: str, val) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "n/a"
    if key in _PCT_KEYS:
        return f"{val * 100:,.2f}%"
    if key == "sharpe":
        return f"{val:,.2f}"
    if key == "final_equity":
        return f"${val:,.2f}"
    return str(val)


def format_comparison(strategy_name: str, strat: dict, bench: dict) -> str:
    """Render a strategy-vs-benchmark table as text for the CLI."""
    rows = [
        ("Total Return", "total_return"),
        ("CAGR", "cagr"),
        ("Sharpe", "sharpe"),
        ("Max Drawdown", "max_drawdown"),
        ("Win Rate", "win_rate"),
        ("Exposure", "exposure"),
        ("Final Equity", "final_equity"),
    ]
    name = (strategy_name or "Strategy")[:18]
    header = f"{'Metric':<16}{name:>18}{'Buy & Hold':>18}"
    lines = [header, "-" * len(header)]
    for label, key in rows:
        lines.append(f"{label:<16}{_fmt(key, strat.get(key)):>18}{_fmt(key, bench.get(key)):>18}")
    return "\n".join(lines)
