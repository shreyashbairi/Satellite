"""Fast vectorbt backtest of a :class:`Strategy` (primary, rapid iteration).

Execution model — NO look-ahead:
  * ``strategy.generate_signals(df)`` yields the desired position per bar, decided
    at that bar's close.
  * :func:`strategy.to_next_bar_target` shifts those desires forward one bar, and
    we feed ``price=open`` to vectorbt, so every position change is filled at the
    NEXT bar's open. A signal can never trade on the bar that produced it.

Sizing here is all-in/all-out (target 100% of equity) for a clean comparison
against buy-and-hold; the live paper loop applies the 5% risk cap from
:mod:`risk` instead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import get_config
from logging_config import get_logger
from metrics import (
    BacktestResult,
    benchmark_metrics,
    compute_metrics,
    infer_periods_per_year,
)
from strategy import Strategy, to_next_bar_target

logger = get_logger(__name__)


def _infer_freq(index: pd.DatetimeIndex):
    if len(index) < 2:
        return None
    try:
        f = pd.infer_freq(index)
        if f:
            return f
    except Exception:  # noqa: BLE001
        pass
    return pd.Timedelta(int(np.median(np.diff(index.asi8))), unit="ns")


def _trade_returns(pf) -> np.ndarray | None:
    try:
        rec = pf.trades.records_readable
        if "Return" in rec.columns:
            return rec["Return"].to_numpy(dtype="float64")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not extract vbt trade returns: %s", exc)
    return None


def run_vbt_backtest(
    strategy: Strategy,
    df: pd.DataFrame,
    *,
    init_cash: float,
    fees: float | None = None,
    slippage: float | None = None,
    name: str | None = None,
) -> BacktestResult:
    """Run a vectorbt backtest and return metrics + equity curve + benchmark."""
    import vectorbt as vbt
    from vectorbt.portfolio.enums import Direction, SizeType

    cfg = get_config()
    fees = cfg.commission if fees is None else fees
    slippage = cfg.slippage if slippage is None else slippage

    signals = strategy.generate_signals(df)
    target = to_next_bar_target(signals).astype("float64")  # shift -> next-bar open

    close = df["close"].astype("float64")
    open_ = df["open"].astype("float64")
    freq = _infer_freq(df.index)

    pf = vbt.Portfolio.from_orders(
        close=close,
        size=target,
        size_type=SizeType.TargetPercent,
        price=open_,  # fill at the (next) bar's open
        direction=Direction.Both,  # honor {-1, 0, +1} (long / flat / short)
        init_cash=float(init_cash),
        fees=float(fees),
        slippage=float(slippage),
        freq=freq,
    )

    equity = pf.value()
    equity.name = "equity"
    ppy = infer_periods_per_year(df.index)

    metrics = compute_metrics(
        equity, position=target, trade_returns=_trade_returns(pf), periods_per_year=ppy
    )
    bench_eq, bench_metrics = benchmark_metrics(close, init_cash, periods_per_year=ppy)

    logger.info(
        "vbt backtest %s: total_return=%.2f%% sharpe=%.2f maxDD=%.2f%% (bench %.2f%%)",
        name or strategy.name,
        metrics["total_return"] * 100,
        metrics["sharpe"],
        metrics["max_drawdown"] * 100,
        bench_metrics["total_return"] * 100,
    )

    trades = None
    try:
        trades = pf.trades.records_readable
    except Exception:  # noqa: BLE001
        pass

    return BacktestResult(
        name=name or strategy.name,
        equity=equity,
        returns=equity.pct_change().dropna(),
        metrics=metrics,
        benchmark_equity=bench_eq,
        benchmark_metrics=bench_metrics,
        trades=trades,
        meta={
            "engine": "vectorbt",
            "init_cash": float(init_cash),
            "fees": float(fees),
            "slippage": float(slippage),
            "params": getattr(strategy, "params", {}),
        },
    )
