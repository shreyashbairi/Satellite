"""STEP 0 — verify the Alpaca PAPER connection before doing anything else.

Initializes the Alpaca ``TradingClient`` with ``paper=True``, calls
``get_account()``, prints the account number, status and buying power, then
exits. If it fails, it prints the exact error and returns a non-zero code so the
rest of the harness is not run against a broken connection.
"""
from __future__ import annotations

import sys

from config import build_trading_client, resolve_paper
from logging_config import get_logger, setup_logging

logger = get_logger(__name__)


def run_connection_test(live: bool = False) -> int:
    """Return 0 on a successful paper-account handshake, 1 otherwise."""
    setup_logging()
    try:
        client = build_trading_client(live_flag=live)  # paper=True by default
        account = client.get_account()
    except Exception as exc:  # noqa: BLE001 - we want the exact error surfaced
        logger.error("Connection test FAILED: %s", exc)
        print("\n[FAIL] Alpaca connection test failed:")
        print(f"  {type(exc).__name__}: {exc}\n")
        print("Fix: copy .env.example to .env and add your Alpaca PAPER API keys")
        print("     (https://app.alpaca.markets -> Paper Trading -> API Keys), then re-run.")
        return 1

    mode = "PAPER" if resolve_paper(live) else "LIVE"
    print("\n=== Alpaca connection OK ===")
    print(f"  Mode           : {mode}")
    print(f"  Account number : {account.account_number}")
    print(f"  Status         : {account.status}")
    print(f"  Buying power   : ${float(account.buying_power):,.2f}")
    print(f"  Cash           : ${float(account.cash):,.2f}")
    print(f"  Equity         : ${float(account.equity):,.2f}")
    logger.info(
        "Connection test OK: account=%s status=%s buying_power=%s",
        account.account_number, account.status, account.buying_power,
    )
    return 0


if __name__ == "__main__":
    sys.exit(run_connection_test())
