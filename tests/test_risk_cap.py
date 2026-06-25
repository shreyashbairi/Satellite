"""Assert the hard 5% (configurable) per-trade risk cap can never be breached."""
from __future__ import annotations

import numpy as np
import pytest

import risk

TOL = 1e-9
MAX_RISK = 0.05


def test_size_position_respects_cap_for_random_inputs():
    """size_position must never recommend a qty risking > the cap."""
    rng = np.random.default_rng(12345)
    for _ in range(2000):
        equity = float(rng.uniform(100, 100_000))
        entry = float(rng.uniform(1, 1000))
        # stop strictly below entry (a long), distance up to 30% of price
        stop = entry * (1 - float(rng.uniform(0.001, 0.30)))
        max_risk = float(rng.choice([0.01, 0.02, 0.05, 0.1]))
        d = risk.size_position(equity, entry, stop, max_risk)
        if d.approved:
            assert d.risk_fraction <= max_risk + TOL
            # and the recommended notional never exceeds equity (no leverage)
            assert d.qty * entry <= equity + 1e-6


def test_enforce_resizes_oversized_order_down_to_cap():
    equity, entry, stop = 10_000.0, 100.0, 95.0  # risk_per_share = 5
    # Max qty under 5% = (10000*0.05)/5 = 100 shares. Request way more.
    d = risk.enforce_risk_cap(10_000, equity, entry, stop, MAX_RISK)
    assert d.approved
    assert d.qty == pytest.approx(100.0)
    assert d.risk_fraction == pytest.approx(MAX_RISK, abs=1e-9)
    assert "resized" in d.reason


def test_enforce_approves_compliant_order_unchanged():
    equity, entry, stop = 10_000.0, 100.0, 95.0
    d = risk.enforce_risk_cap(50, equity, entry, stop, MAX_RISK)  # risk = 50*5/10000 = 2.5%
    assert d.approved
    assert d.qty == pytest.approx(50.0)
    assert d.risk_fraction == pytest.approx(0.025, abs=1e-9)


def test_zero_stop_distance_is_rejected():
    d = risk.enforce_risk_cap(10, 10_000.0, 100.0, 100.0, MAX_RISK)
    assert not d.approved
    assert d.qty == 0.0


def test_invalid_equity_rejected():
    d = risk.size_position(0.0, 100.0, 95.0, MAX_RISK)
    assert not d.approved and d.qty == 0.0


def test_integer_shares_never_exceed_cap():
    # Wide stop so the cap admits a fractional number of shares; flooring must
    # only ever reduce risk, never push it above the cap.
    equity, entry, stop = 1_000.0, 100.0, 50.0  # risk_per_share = 50; max qty = (50)/50 = 1.0
    d = risk.enforce_risk_cap(5, equity, entry, stop, MAX_RISK, allow_fractional=False)
    assert d.qty == float(int(d.qty))
    assert d.risk_fraction <= MAX_RISK + TOL


def test_short_side_uses_absolute_distance():
    # Stop above entry (a short). Risk is symmetric in |entry - stop|.
    equity, entry, stop = 10_000.0, 100.0, 105.0  # risk_per_share = 5
    d = risk.size_position(equity, entry, stop, MAX_RISK)
    assert d.approved
    assert d.risk_fraction <= MAX_RISK + TOL


def test_risk_fraction_helper_matches_definition():
    assert risk.risk_fraction(100, 10_000.0, 100.0, 95.0) == pytest.approx(0.05)
