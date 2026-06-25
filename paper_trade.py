"""Run a validated :class:`Strategy` against an Alpaca PAPER account.

Every loop iteration, per symbol:
  1. Pull the latest bars from Alpaca (retry-wrapped; skip the symbol on error).
  2. Optionally enrich with OFFLINE-precomputed sentiment (numbers only).
  3. Generate the desired next-bar position from the strategy.
  4. Size it with an ATR-based stop under the hard 5% risk cap (:mod:`risk`).
  5. Submit the delta as a market (paper) order, or log it under --dry-run.

Safety constraints enforced here:
  * PAPER by default. Live needs BOTH ``ALPACA_ALLOW_LIVE=true`` AND ``--live``
    (gate + banner live in :mod:`config`).
  * The 5% per-trade risk cap is hard-enforced; violators are resized or rejected.
  * No model ever runs in this loop — sentiment is read from a static parquet.
  * All network calls are guarded with retry/backoff and degrade gracefully
    (skip symbol/bar) rather than crashing the loop.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import pandas as pd

import indicators
import risk
from config import SENTIMENT_PARQUET, build_trading_client, get_config
from data import get_latest_bars, retry_call
from logging_config import get_logger
from strategy import Strategy

logger = get_logger(__name__)


@dataclass
class TradeDecision:
    """What the trader intends to do for one symbol this iteration."""

    symbol: str
    target_signal: int  # -1 / 0 / +1
    entry: float
    stop: float
    target_qty: float  # signed desired position (already risk-capped)
    current_qty: float
    delta_qty: float  # signed order to send (target - current)
    risk_fraction: float
    reason: str


class PaperTrader:
    """Drives a strategy against Alpaca paper trading on a schedule."""

    def __init__(
        self,
        strategy: Strategy,
        *,
        live: bool = False,
        timeframe: str = "1Day",
        universe: list[str] | None = None,
        atr_period: int = 14,
        atr_mult: float = 2.0,
        max_position_pct: float = 1.0,
        allow_fractional: bool = True,
        use_sentiment: bool = True,
        dry_run: bool = False,
    ) -> None:
        self.cfg = get_config()
        self.strategy = strategy
        self.timeframe = timeframe
        self.universe = universe or self.cfg.universe
        self.atr_period = atr_period
        self.atr_mult = atr_mult
        self.max_position_pct = max_position_pct
        self.allow_fractional = allow_fractional
        self.use_sentiment = use_sentiment
        self.dry_run = dry_run

        # Paper unless BOTH live gates are open; prints a banner if truly live.
        self.client = build_trading_client(live_flag=live)
        self._sentiment_cache: pd.DataFrame | None = None
        logger.info(
            "PaperTrader ready: strategy=%s universe=%s timeframe=%s dry_run=%s",
            strategy.name, self.universe, timeframe, dry_run,
        )

    # ------------------------------------------------------------------ #
    # Account / market helpers (all guarded)
    # ------------------------------------------------------------------ #
    def account_equity(self) -> float:
        account = retry_call(self.client.get_account, what="get_account")
        if getattr(account, "trading_blocked", False):
            raise RuntimeError("Alpaca account has trading_blocked=True")
        return float(account.equity)

    def market_is_open(self) -> bool:
        try:
            clock = retry_call(self.client.get_clock, what="get_clock")
            return bool(clock.is_open)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not fetch market clock: %s", exc)
            return False

    def current_position(self, symbol: str) -> float:
        try:
            pos = self.client.get_open_position(symbol)
            return float(pos.qty)
        except Exception:  # noqa: BLE001 - 404 (no position) is normal
            return 0.0

    def _load_sentiment(self) -> pd.DataFrame | None:
        if not self.use_sentiment:
            return None
        if self._sentiment_cache is not None:
            return self._sentiment_cache
        if not SENTIMENT_PARQUET.exists():
            return None
        try:
            from sentiment import load_sentiment

            self._sentiment_cache = load_sentiment(SENTIMENT_PARQUET)
            logger.info("Loaded %d offline sentiment rows", len(self._sentiment_cache))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load sentiment parquet: %s", exc)
            self._sentiment_cache = None
        return self._sentiment_cache

    # ------------------------------------------------------------------ #
    # Core decision
    # ------------------------------------------------------------------ #
    def decide(self, symbol: str, equity: float) -> TradeDecision | None:
        """Compute the risk-capped order for one symbol (no side effects)."""
        bars = get_latest_bars(symbol, self.timeframe, lookback_bars=250)
        if len(bars) < max(self.atr_period + 1, 50):
            logger.warning("Not enough bars for %s (%d); skipping", symbol, len(bars))
            return None

        sentiment = self._load_sentiment()
        if sentiment is not None:
            from sentiment import join_sentiment

            bars = join_sentiment(bars, sentiment, symbol=symbol)

        signals = self.strategy.generate_signals(bars)
        target_signal = int(signals.iloc[-1])  # desired position for the next bar

        entry = float(bars["close"].iloc[-1])  # proxy for the next open
        atr = float(indicators.atr(bars["high"], bars["low"], bars["close"], self.atr_period).iloc[-1])
        if not (atr > 0):
            logger.warning("ATR unavailable for %s; skipping (cannot size risk)", symbol)
            return None
        stop_distance = self.atr_mult * atr

        if target_signal == 0:
            target_qty, risk_frac, reason = 0.0, 0.0, "flat target"
            stop = entry
        else:
            stop = entry - stop_distance if target_signal > 0 else entry + stop_distance
            # Shorts must be whole shares on Alpaca; longs may be fractional.
            allow_frac = self.allow_fractional and target_signal > 0
            decision = risk.size_position(
                equity, entry, stop, self.cfg.max_risk_per_trade,
                allow_fractional=allow_frac, max_position_pct=self.max_position_pct,
            )
            if not decision.approved:
                logger.warning("Risk rejected %s: %s", symbol, decision.reason)
                return None
            target_qty = decision.qty * (1 if target_signal > 0 else -1)
            risk_frac, reason = decision.risk_fraction, decision.reason

        current_qty = self.current_position(symbol)
        delta = round(target_qty - current_qty, 6)
        return TradeDecision(
            symbol=symbol, target_signal=target_signal, entry=entry, stop=stop,
            target_qty=target_qty, current_qty=current_qty, delta_qty=delta,
            risk_fraction=risk_frac, reason=reason,
        )

    def _submit(self, symbol: str, qty: float, side_buy: bool) -> None:
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest

        req = MarketOrderRequest(
            symbol=symbol,
            qty=abs(qty),
            side=OrderSide.BUY if side_buy else OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
        )
        order = retry_call(
            lambda: self.client.submit_order(req), what=f"submit_order({symbol})"
        )
        logger.info(
            "ORDER placed %s %s %.6f (id=%s)",
            "BUY" if side_buy else "SELL", symbol, abs(qty), getattr(order, "id", "?"),
        )

    def process_symbol(self, symbol: str, equity: float) -> None:
        """Decide and (unless dry-run) place the order for one symbol."""
        try:
            decision = self.decide(symbol, equity)
        except Exception as exc:  # noqa: BLE001 - never let one symbol kill the loop
            logger.warning("Skipping %s after error: %s", symbol, exc)
            return
        if decision is None:
            return

        logger.info(
            "%s: signal=%+d target_qty=%.6f current=%.6f delta=%.6f risk=%.2f%% (%s)",
            decision.symbol, decision.target_signal, decision.target_qty,
            decision.current_qty, decision.delta_qty, decision.risk_fraction * 100,
            decision.reason,
        )

        # Final safety net: re-verify the target position respects the cap.
        if decision.target_qty != 0:
            rf = risk.risk_fraction(decision.target_qty, equity, decision.entry, decision.stop)
            if rf > self.cfg.max_risk_per_trade + 1e-9:
                logger.error(
                    "BLOCKED %s: target risk %.2f%% exceeds cap %.2f%%",
                    symbol, rf * 100, self.cfg.max_risk_per_trade * 100,
                )
                return

        if abs(decision.delta_qty) < 1e-6:
            logger.info("%s: already at target; no order", symbol)
            return
        if self.dry_run:
            logger.info("[DRY-RUN] would %s %s %.6f shares",
                        "BUY" if decision.delta_qty > 0 else "SELL", symbol, abs(decision.delta_qty))
            return

        try:
            self._submit(symbol, decision.delta_qty, side_buy=decision.delta_qty > 0)
        except Exception as exc:  # noqa: BLE001
            logger.error("Order failed for %s (degrading gracefully): %s", symbol, exc)

    # ------------------------------------------------------------------ #
    # Scheduling
    # ------------------------------------------------------------------ #
    def run_once(self, *, ignore_clock: bool = False) -> None:
        if not ignore_clock and not self.market_is_open():
            logger.info("Market is closed; skipping this pass (use --ignore-clock to override).")
            return
        try:
            equity = self.account_equity()
        except Exception as exc:  # noqa: BLE001
            logger.error("Could not read account equity; skipping pass: %s", exc)
            return
        logger.info("Satellite equity = $%.2f (paper). Processing %d symbols.",
                    equity, len(self.universe))
        for symbol in self.universe:
            self.process_symbol(symbol, equity)

    def run(
        self, *, interval_seconds: int = 300, once: bool = False, ignore_clock: bool = False
    ) -> None:
        """Run the loop; ``once`` does a single pass, else loops on the interval."""
        logger.info("Starting paper loop (once=%s, interval=%ss).", once, interval_seconds)
        try:
            while True:
                self.run_once(ignore_clock=ignore_clock)
                if once:
                    break
                logger.info("Sleeping %ss until next pass...", interval_seconds)
                time.sleep(interval_seconds)
        except KeyboardInterrupt:
            logger.info("Paper loop interrupted by user; exiting cleanly.")
