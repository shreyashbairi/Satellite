"""Satellite CLI.

Subcommands:
  connection-test   STEP 0: verify the Alpaca PAPER connection.
  backtest-vbt      Fast vectorbt backtest vs buy-and-hold.
  backtest-bt       Event-driven backtrader backtest (commission + slippage).
  paper             Run a strategy against the Alpaca PAPER account on a schedule.

Heavy engines are imported lazily inside each handler, so `connection-test`
works even if vectorbt/backtrader are unavailable. Everything defaults to paper.
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from config import SENTIMENT_PARQUET, get_config
from logging_config import get_logger, setup_logging

logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def _resolve_dates(args) -> tuple[pd.Timestamp, pd.Timestamp]:
    end = pd.Timestamp(args.end) if args.end else pd.Timestamp.now(tz="UTC").normalize()
    if end.tzinfo is None:
        end = end.tz_localize("UTC")
    start = pd.Timestamp(args.start) if args.start else end - pd.DateOffset(years=3)
    if start.tzinfo is None:
        start = start.tz_localize("UTC")
    return start, end


def _symbols(args) -> list[str]:
    cfg = get_config()
    if args.symbols:
        return [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    return [cfg.universe[0]] if cfg.universe else ["SPY"]


def _build_strategy(args):
    from strategy import get_strategy

    if args.strategy == "sma_rsi":
        return get_strategy(
            "sma_rsi",
            fast=args.fast,
            slow=args.slow,
            rsi_period=args.rsi_period,
            rsi_overbought=args.rsi_overbought,
            use_sentiment=not args.no_sentiment,
        )
    return get_strategy(args.strategy)


def _load_df(symbol: str, start, end, args) -> pd.DataFrame:
    from data import get_data

    df = get_data(
        symbol, start, end, args.timeframe, force_synthetic=args.synthetic
    )
    if not args.no_sentiment and SENTIMENT_PARQUET.exists():
        from sentiment import join_sentiment, load_sentiment

        df = join_sentiment(df, load_sentiment(), symbol=symbol)
        logger.info("Joined offline sentiment for %s (no look-ahead)", symbol)
    return df


def _print_result(symbol: str, engine: str, result) -> None:
    from metrics import format_comparison

    title = f"{result.name} [{engine}]"
    print("\n" + "=" * 56)
    print(f"  {symbol}  —  {title}")
    print("=" * 56)
    print(format_comparison(title, result.metrics, result.benchmark_metrics))
    n_trades = result.meta.get("n_trades")
    if n_trades is not None:
        print(f"\n  Trades: {n_trades}")
    verdict = (
        "OUTPERFORMED" if result.metrics["total_return"] > result.benchmark_metrics["total_return"]
        else "UNDERPERFORMED"
    )
    print(f"  Strategy {verdict} buy-and-hold on total return.\n")


# --------------------------------------------------------------------------- #
# Handlers
# --------------------------------------------------------------------------- #
def _cmd_connection_test(args) -> int:
    from connection_test import run_connection_test

    return run_connection_test(live=getattr(args, "live", False))


def _cmd_backtest(args, engine: str) -> int:
    cfg = get_config()
    start, end = _resolve_dates(args)
    cash = args.cash if args.cash is not None else cfg.satellite_equity_usd
    if not (cfg.alpaca_api_key and cfg.alpaca_secret_key) and not args.synthetic:
        print("[note] No Alpaca keys detected — data.py will fall back to SYNTHETIC "
              "demo data so the pipeline still runs. Add keys in .env for real data.\n")

    strategy = _build_strategy(args)
    rc = 0
    for symbol in _symbols(args):
        try:
            df = _load_df(symbol, start, end, args)
            if engine == "vectorbt":
                from backtest_vbt import run_vbt_backtest

                result = run_vbt_backtest(
                    strategy, df, init_cash=cash,
                    fees=args.commission, slippage=args.slippage,
                )
            else:
                from backtest_bt import run_bt_backtest

                result = run_bt_backtest(
                    strategy, df, init_cash=cash,
                    commission=args.commission, slippage=args.slippage,
                )
            _print_result(symbol, engine, result)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Backtest failed for %s: %s", symbol, exc)
            print(f"[error] Backtest failed for {symbol}: {exc}")
            rc = 1
    return rc


def _cmd_paper(args) -> int:
    from paper_trade import PaperTrader

    strategy = _build_strategy(args)
    universe = (
        [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
        if args.symbols else None
    )
    try:
        trader = PaperTrader(
            strategy,
            live=args.live,
            timeframe=args.timeframe,
            universe=universe,
            atr_mult=args.atr_mult,
            use_sentiment=not args.no_sentiment,
            dry_run=args.dry_run,
        )
    except Exception as exc:  # noqa: BLE001 - e.g. missing keys; fail cleanly
        print(f"[error] Could not start paper trader: {exc}")
        print("Run `python run.py connection-test` first and set your keys in .env.")
        return 1
    trader.run(interval_seconds=args.interval, once=args.once, ignore_clock=args.ignore_clock)
    return 0


# --------------------------------------------------------------------------- #
# Argparse wiring
# --------------------------------------------------------------------------- #
def _add_strategy_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--strategy", default="sma_rsi", help="strategy name (default: sma_rsi)")
    p.add_argument("--fast", type=int, default=20, help="fast SMA period")
    p.add_argument("--slow", type=int, default=50, help="slow SMA period")
    p.add_argument("--rsi-period", type=int, default=14)
    p.add_argument("--rsi-overbought", type=float, default=70.0)
    p.add_argument("--no-sentiment", action="store_true", help="ignore the sentiment parquet")


def _add_backtest_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--symbols", default=None, help="comma-separated; default: first UNIVERSE symbol")
    p.add_argument("--start", default=None, help="ISO date (default: 3 years ago)")
    p.add_argument("--end", default=None, help="ISO date (default: today)")
    p.add_argument("--timeframe", default="1Day", help="e.g. 1Day, 1Hour, 15Min")
    p.add_argument("--cash", type=float, default=None, help="initial cash (default: SATELLITE_EQUITY_USD)")
    p.add_argument("--commission", type=float, default=None, help="override COMMISSION")
    p.add_argument("--slippage", type=float, default=None, help="override SLIPPAGE")
    p.add_argument("--synthetic", action="store_true", help="force synthetic demo data")
    _add_strategy_args(p)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="satellite", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_conn = sub.add_parser("connection-test", help="STEP 0: verify Alpaca paper connection")
    p_conn.add_argument("--live", action="store_true", help=argparse.SUPPRESS)
    p_conn.set_defaults(func=_cmd_connection_test)

    p_vbt = sub.add_parser("backtest-vbt", help="fast vectorbt backtest vs buy-and-hold")
    _add_backtest_args(p_vbt)
    p_vbt.set_defaults(func=lambda a: _cmd_backtest(a, "vectorbt"))

    p_bt = sub.add_parser("backtest-bt", help="backtrader backtest with commission + slippage")
    _add_backtest_args(p_bt)
    p_bt.set_defaults(func=lambda a: _cmd_backtest(a, "backtrader"))

    p_paper = sub.add_parser("paper", help="run a strategy against Alpaca PAPER")
    p_paper.add_argument("--symbols", default=None, help="comma-separated (default: UNIVERSE)")
    p_paper.add_argument("--timeframe", default="1Day")
    p_paper.add_argument("--interval", type=int, default=300, help="seconds between passes")
    p_paper.add_argument("--once", action="store_true", help="single pass then exit")
    p_paper.add_argument("--ignore-clock", action="store_true", help="trade even if market closed")
    p_paper.add_argument("--dry-run", action="store_true", help="compute + log orders, do not submit")
    p_paper.add_argument("--atr-mult", type=float, default=2.0, help="ATR multiple for the risk stop")
    p_paper.add_argument("--live", action="store_true",
                         help="attempt LIVE (also requires ALPACA_ALLOW_LIVE=true)")
    _add_strategy_args(p_paper)
    p_paper.set_defaults(func=_cmd_paper)

    return parser


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
