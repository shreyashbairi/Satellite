"""Central configuration for the Satellite paper-trading harness.

Loads settings from environment variables (optionally via a local ``.env``
file) and exposes them as a single immutable :class:`Config` object plus a
handful of filesystem paths and safety helpers.

SAFETY: this project is PAPER-ONLY by default. Touching the live Alpaca
endpoint requires BOTH the ``ALPACA_ALLOW_LIVE=true`` environment variable
AND an explicit ``--live`` command-line flag (see :func:`resolve_paper`).
Secrets live only in ``.env`` (git-ignored); ``.env.example`` ships blanks.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Filesystem layout (cross-platform via pathlib)
# --------------------------------------------------------------------------- #
PROJECT_ROOT: Path = Path(__file__).resolve().parent
LOGS_DIR: Path = PROJECT_ROOT / "logs"
DATA_DIR: Path = PROJECT_ROOT / "data"
CACHE_DIR: Path = DATA_DIR / "ohlcv"
SENTIMENT_RAW_DIR: Path = PROJECT_ROOT / "sentiment_raw"
SENTIMENT_OUT_DIR: Path = DATA_DIR / "sentiment"
SENTIMENT_PARQUET: Path = SENTIMENT_OUT_DIR / "sentiment.parquet"

# Alpaca REST endpoints. We never hard-code keys here.
PAPER_ENDPOINT: str = "https://paper-api.alpaca.markets"
LIVE_ENDPOINT: str = "https://api.alpaca.markets"

# Load .env if present (no-op otherwise). override=False so real environment
# variables win over the file, which is convenient for CI / one-off overrides.
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _as_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def _as_float(raw: str | None, default: float) -> float:
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Could not parse float from %r; using default %s", raw, default)
        return default


def _as_list(raw: str | None, default: list[str]) -> list[str]:
    if not raw or not raw.strip():
        return list(default)
    return [s.strip().upper() for s in raw.split(",") if s.strip()]


@dataclass(frozen=True)
class Config:
    """Immutable snapshot of all runtime configuration."""

    alpaca_api_key: str | None
    alpaca_secret_key: str | None
    allow_live: bool
    satellite_equity_usd: float
    max_risk_per_trade: float
    commission: float
    slippage: float
    universe: list[str]
    data_feed: str
    sentiment_model: str

    def require_keys(self) -> tuple[str, str]:
        """Return ``(api_key, secret_key)`` or raise a clear error if unset."""
        if not self.alpaca_api_key or not self.alpaca_secret_key:
            raise RuntimeError(
                "ALPACA_API_KEY / ALPACA_SECRET_KEY are not set. Copy "
                ".env.example to .env and paste your *paper* keys from "
                "https://app.alpaca.markets/  ->  Paper Trading  ->  API Keys."
            )
        return self.alpaca_api_key, self.alpaca_secret_key


@lru_cache(maxsize=1)
def get_config() -> Config:
    """Build (and cache) the :class:`Config` from the current environment."""
    return Config(
        alpaca_api_key=os.getenv("ALPACA_API_KEY") or None,
        alpaca_secret_key=os.getenv("ALPACA_SECRET_KEY") or None,
        allow_live=_as_bool(os.getenv("ALPACA_ALLOW_LIVE"), default=False),
        satellite_equity_usd=_as_float(os.getenv("SATELLITE_EQUITY_USD"), 815.0),
        max_risk_per_trade=_as_float(os.getenv("MAX_RISK_PER_TRADE"), 0.05),
        commission=_as_float(os.getenv("COMMISSION"), 0.0),
        slippage=_as_float(os.getenv("SLIPPAGE"), 0.0005),
        universe=_as_list(os.getenv("UNIVERSE"), ["SPY", "AAPL", "MSFT"]),
        data_feed=os.getenv("ALPACA_DATA_FEED", "iex").strip().lower(),
        sentiment_model=os.getenv("SENTIMENT_MODEL", "llama3.2:3b").strip(),
    )


def ensure_dirs() -> None:
    """Create runtime directories if they do not exist (idempotent)."""
    for d in (LOGS_DIR, DATA_DIR, CACHE_DIR, SENTIMENT_RAW_DIR, SENTIMENT_OUT_DIR):
        d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Live-trading safety gate
# --------------------------------------------------------------------------- #
_LIVE_BANNER = r"""
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!!                                                                          !!
!!   LIVE TRADING MODE ACTIVE  ---  REAL CAPITAL IS AT RISK                  !!
!!                                                                          !!
!!   This project is intended to be PAPER ONLY. Live mode was explicitly    !!
!!   enabled (ALPACA_ALLOW_LIVE=true AND --live). Press Ctrl-C now to abort.!!
!!                                                                          !!
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
"""


def resolve_paper(live_flag: bool) -> bool:
    """Return ``True`` if the PAPER endpoint must be used.

    Live trading is permitted ONLY when both gates are open: the
    ``ALPACA_ALLOW_LIVE`` env var is true *and* the caller passed an explicit
    ``--live`` flag. In every other case we force paper; if the user asked for
    live without the env gate, we log a loud refusal.
    """
    cfg = get_config()
    if live_flag and not cfg.allow_live:
        logger.warning(
            "Refusing live mode: --live was passed but ALPACA_ALLOW_LIVE is not "
            "true in the environment. Forcing the PAPER endpoint."
        )
    return not (live_flag and cfg.allow_live)


def build_trading_client(live_flag: bool = False):
    """Construct an Alpaca ``TradingClient``, paper by default.

    The alpaca-py import is deferred so config (and the test-suite) can be
    imported without the broker SDK installed.

    Args:
        live_flag: value of the ``--live`` CLI flag. Live is only honoured if
            the ``ALPACA_ALLOW_LIVE`` env gate is also open.

    Returns:
        An authenticated ``alpaca.trading.client.TradingClient``.
    """
    from alpaca.trading.client import TradingClient

    cfg = get_config()
    key, secret = cfg.require_keys()
    paper = resolve_paper(live_flag)

    if not paper:
        print(_LIVE_BANNER, flush=True)
        logger.critical("LIVE TRADING MODE ACTIVE — real capital is at risk.")
    else:
        logger.info("Alpaca client initialised in PAPER mode (paper=True).")

    return TradingClient(api_key=key, secret_key=secret, paper=paper)
