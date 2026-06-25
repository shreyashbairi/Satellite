"""Position sizing and the hard 5%-per-trade risk cap.

The cap is defined on *entry-to-stop risk*, not notional:

    risk_dollars = |entry_price - stop_price| * qty   <=   equity * MAX_RISK_PER_TRADE

:func:`size_position` returns the largest qty that satisfies the cap (and a
no-leverage notional ceiling). :func:`enforce_risk_cap` vets an externally
proposed qty and either approves it, resizes it down, or rejects it. Both the
backtest sizing and the live paper loop go through this module, and the test in
``tests/test_risk_cap.py`` asserts the invariant holds for random inputs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from logging_config import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class RiskDecision:
    """Outcome of a sizing / vetting call."""

    approved: bool
    qty: float  # shares to trade (0.0 if rejected); always within the cap
    risk_fraction: float  # fraction of equity actually risked by ``qty``
    risk_dollars: float  # |entry-stop| * qty
    max_risk_dollars: float  # equity * max_risk_pct (the budget)
    reason: str


def risk_per_share(entry_price: float, stop_price: float) -> float:
    """Absolute entry-to-stop distance per share."""
    return abs(float(entry_price) - float(stop_price))


def max_risk_dollars(equity: float, max_risk_pct: float) -> float:
    """Dollar risk budget for a single position."""
    return float(equity) * float(max_risk_pct)


def risk_fraction(
    qty: float, equity: float, entry_price: float, stop_price: float
) -> float:
    """Fraction of equity risked by holding ``qty`` with the given stop."""
    if equity <= 0:
        return math.inf
    return abs(qty) * risk_per_share(entry_price, stop_price) / float(equity)


def _invalid(equity: float, entry_price: float, max_risk_pct: float) -> bool:
    return equity <= 0 or entry_price <= 0 or max_risk_pct <= 0


def enforce_risk_cap(
    requested_qty: float,
    equity: float,
    entry_price: float,
    stop_price: float,
    max_risk_pct: float,
    *,
    allow_fractional: bool = True,
    tol: float = 1e-9,
) -> RiskDecision:
    """Vet ``requested_qty`` against the risk cap; resize or reject as needed.

    Returns a :class:`RiskDecision`. The returned ``qty`` is guaranteed to risk
    no more than ``equity * max_risk_pct`` (subject to fractional rounding,
    which only ever reduces risk).
    """
    budget = max_risk_dollars(equity, max_risk_pct)
    if _invalid(equity, entry_price, max_risk_pct):
        return RiskDecision(False, 0.0, 0.0, 0.0, max(budget, 0.0),
                            "rejected: invalid equity / price / risk parameters")

    rps = risk_per_share(entry_price, stop_price)
    if rps <= 0:
        return RiskDecision(False, 0.0, 0.0, 0.0, budget,
                            "rejected: zero entry-to-stop distance; cannot size under cap")

    requested_qty = max(float(requested_qty), 0.0)
    max_qty = budget / rps
    qty = min(requested_qty, max_qty)
    if not allow_fractional:
        qty = float(math.floor(qty))

    r_dollars = qty * rps
    r_frac = r_dollars / float(equity)
    was_resized = qty < requested_qty - tol

    if qty <= 0:
        approved, reason = False, (
            "rejected: risk cap admits zero shares (stop too wide for this equity)"
        )
    elif was_resized:
        approved, reason = True, (
            f"resized {requested_qty:.6f} -> {qty:.6f} shares to honor the "
            f"{max_risk_pct:.1%} risk cap"
        )
    else:
        approved, reason = True, "approved within risk cap"

    decision = RiskDecision(approved, qty, r_frac, r_dollars, budget, reason)
    if was_resized or not approved:
        logger.warning("Risk check: %s", reason)
    return decision


def size_position(
    equity: float,
    entry_price: float,
    stop_price: float,
    max_risk_pct: float,
    *,
    allow_fractional: bool = True,
    max_position_pct: float = 1.0,
) -> RiskDecision:
    """Compute the recommended qty: the most we can buy without breaching the
    risk cap, also capped by a no-leverage notional ceiling.

    Args:
        equity: current satellite equity (USD).
        entry_price: expected fill price.
        stop_price: protective stop used to define risk.
        max_risk_pct: cap as a fraction (e.g. 0.05 for 5%).
        allow_fractional: permit fractional shares (Alpaca supports them).
        max_position_pct: fraction of equity allowed as notional (1.0 = no
            leverage, the whole sleeve).
    """
    budget = max_risk_dollars(equity, max_risk_pct)
    if _invalid(equity, entry_price, max_risk_pct):
        return RiskDecision(False, 0.0, 0.0, 0.0, max(budget, 0.0),
                            "rejected: invalid equity / price / risk parameters")

    rps = risk_per_share(entry_price, stop_price)
    if rps <= 0:
        return RiskDecision(False, 0.0, 0.0, 0.0, budget,
                            "rejected: zero entry-to-stop distance; cannot size")

    qty_by_risk = budget / rps
    qty_by_notional = (float(equity) * float(max_position_pct)) / float(entry_price)
    qty = min(qty_by_risk, qty_by_notional)
    if not allow_fractional:
        qty = float(math.floor(qty))

    # Re-run through the enforcer so metadata + invariant are computed identically.
    return enforce_risk_cap(
        qty, equity, entry_price, stop_price, max_risk_pct,
        allow_fractional=allow_fractional,
    )
