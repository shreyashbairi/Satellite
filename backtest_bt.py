"""Event-driven backtest with backtrader, modelling commission + slippage.

Use this pass when fill realism matters (the vectorbt pass is for fast iteration).
The SAME :class:`Strategy` is reused: we precompute its desired positions and feed
them as an extra ``signal`` data line. backtrader fills market orders at the NEXT
bar's open by default, which — combined with the signal being decided at the
current bar's close — gives the same no-look-ahead, next-bar execution as the
vectorbt path (here the engine does the shift, so we feed the RAW signal).
"""
from __future__ import annotations

# Defensive cross-version shim: very old backtrader builds referenced the
# pre-3.10 ``collections.Iterable`` aliases. Harmless if already present.
import collections
import collections.abc as _abc

for _name in ("Iterable", "Mapping", "MutableMapping", "Sequence", "Callable"):
    if not hasattr(collections, _name):  # pragma: no cover
        setattr(collections, _name, getattr(_abc, _name))

import backtrader as bt  # noqa: E402
import pandas as pd  # noqa: E402

from config import get_config  # noqa: E402
from logging_config import get_logger  # noqa: E402
from metrics import (  # noqa: E402
    BacktestResult,
    benchmark_metrics,
    compute_metrics,
    infer_periods_per_year,
)
from strategy import Strategy, to_next_bar_target  # noqa: E402

logger = get_logger(__name__)


class _SignalData(bt.feeds.PandasData):
    """PandasData carrying an extra precomputed ``signal`` line in {-1,0,1}."""

    lines = ("signal",)
    params = (
        ("datetime", None),
        ("open", "open"),
        ("high", "high"),
        ("low", "low"),
        ("close", "close"),
        ("volume", "volume"),
        ("openinterest", None),
        ("signal", "signal"),
    )


class _SignalStrategy(bt.Strategy):
    """Rebalance to the target percent implied by the signal, on changes only."""

    def __init__(self) -> None:
        self.signal_line = self.datas[0].signal
        self._last_target: float | None = None

    def next(self) -> None:
        target = float(self.signal_line[0])  # -1/0/1 desired position (this bar's close)
        if self._last_target is None or target != self._last_target:
            # order_target_percent submits a market order -> filled NEXT bar open.
            self.order_target_percent(target=target)
            self._last_target = target


class _ValueRecorder(bt.Analyzer):
    """Record broker portfolio value at each bar to reconstruct the equity curve."""

    def start(self) -> None:
        self.values: dict = {}

    def next(self) -> None:
        dt = self.strategy.datetime.datetime(0)
        self.values[dt] = float(self.strategy.broker.getvalue())

    def get_analysis(self) -> dict:
        return self.values


def run_bt_backtest(
    strategy: Strategy,
    df: pd.DataFrame,
    *,
    init_cash: float,
    commission: float | None = None,
    slippage: float | None = None,
    name: str | None = None,
) -> BacktestResult:
    """Run a backtrader backtest with commission + slippage; return metrics."""
    cfg = get_config()
    commission = cfg.commission if commission is None else commission
    slippage = cfg.slippage if slippage is None else slippage

    signals = strategy.generate_signals(df)  # raw; backtrader does the next-bar shift
    feed_df = df[["open", "high", "low", "close", "volume"]].copy()
    feed_df["signal"] = signals.astype("float64")

    cerebro = bt.Cerebro(stdstats=False)
    cerebro.broker.setcash(float(init_cash))
    cerebro.broker.setcommission(commission=float(commission))
    cerebro.broker.set_slippage_perc(perc=float(slippage))
    cerebro.adddata(_SignalData(dataname=feed_df))
    cerebro.addstrategy(_SignalStrategy)
    cerebro.addanalyzer(_ValueRecorder, _name="equity")
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")

    logger.info(
        "Running backtrader: cash=%.2f commission=%.4f slippage=%.4f",
        init_cash, commission, slippage,
    )
    strat = cerebro.run()[0]

    # --- reconstruct equity curve ---
    values = strat.analyzers.equity.get_analysis()
    equity = pd.Series(values, dtype="float64").sort_index()
    equity.index = pd.DatetimeIndex(equity.index)
    if equity.index.tz is None:
        equity.index = equity.index.tz_localize("UTC")
    equity.name = "equity"

    ppy = infer_periods_per_year(df.index)
    position = to_next_bar_target(signals)  # held position per bar (for exposure)
    metrics = compute_metrics(equity, position=position, periods_per_year=ppy)

    # --- win rate from backtrader's trade analyzer ---
    ta = strat.analyzers.trades.get_analysis()
    closed = int(ta.get("total", {}).get("closed", 0) or 0)
    won = int(ta.get("won", {}).get("total", 0) or 0)
    metrics["win_rate"] = (won / closed) if closed else float("nan")

    bench_eq, bench_metrics = benchmark_metrics(
        df["close"], init_cash, periods_per_year=ppy
    )

    logger.info(
        "bt backtest %s: total_return=%.2f%% sharpe=%.2f maxDD=%.2f%% trades=%d (bench %.2f%%)",
        name or strategy.name,
        metrics["total_return"] * 100,
        metrics["sharpe"],
        metrics["max_drawdown"] * 100,
        closed,
        bench_metrics["total_return"] * 100,
    )

    return BacktestResult(
        name=name or strategy.name,
        equity=equity,
        returns=equity.pct_change().dropna(),
        metrics=metrics,
        benchmark_equity=bench_eq,
        benchmark_metrics=bench_metrics,
        trades=None,
        meta={
            "engine": "backtrader",
            "init_cash": float(init_cash),
            "commission": float(commission),
            "slippage": float(slippage),
            "n_trades": closed,
            "params": getattr(strategy, "params", {}),
        },
    )
