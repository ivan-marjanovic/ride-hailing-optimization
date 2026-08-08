"""Correctness checks.

Run with:  python -m pytest tests -q
"""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import gamma

from src.config import NYC
from src.dynamic_program import solve as solve_dp
from src.markov_chain import (
    reachable_rate,
    service_rate,
    steady_state,
    wtp_tail,
)
from src.policies import (
    evaluate,
    evaluate_unpriced,
    flat_schedule,
    ramp_schedule,
    two_tier_schedule,
)


# ---------------------------------------------------------------------------
# The closed-form truncated mean
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("threshold", [0.0, 10.0, 15.0, 20.0, 23.5, 27.0, 40.0, 60.0])
def test_wtp_tail_matches_quadrature(threshold):
    """The shape-bump identity should agree with brute-force integration.

    This is the single place where an analytic shortcut replaces a numerical
    one, so it gets checked directly rather than trusted.
    """
    cfg = NYC
    p_closed, mean_closed = wtp_tail(threshold, cfg)

    def density(v):
        return gamma.pdf(v - cfg.wtp_shift, a=cfg.wtp_shape, scale=cfg.wtp_scale)

    lower = max(threshold, cfg.wtp_shift)
    p_numeric, _ = quad(density, lower, cfg.wtp_shift + 400, limit=400)
    mean_numeric, _ = quad(lambda v: v * density(v), lower,
                           cfg.wtp_shift + 400, limit=400)

    assert p_closed == pytest.approx(p_numeric, abs=1e-9)
    assert mean_closed == pytest.approx(mean_numeric, abs=1e-7)


def test_wtp_tail_below_support_returns_full_mean():
    """Below the shift the whole distribution qualifies, so E[V 1{V>=t}] = E[V]."""
    p, mean = wtp_tail(0.0, NYC)
    assert p == pytest.approx(1.0)
    assert mean == pytest.approx(NYC.mean_wtp)


# ---------------------------------------------------------------------------
# Chain mechanics
# ---------------------------------------------------------------------------

def test_steady_state_is_a_distribution():
    pi = steady_state(reachable_rate(NYC), service_rate(NYC))
    assert pi.sum() == pytest.approx(1.0)
    assert np.all(pi >= 0)
    assert np.all(np.isfinite(pi))


def test_service_rate_turns_over():
    """mu should rise, peak, then fall as pickup time dominates -- the wild goose
    chase. A monotone mu would mean the congestion feedback is absent."""
    mu = service_rate(NYC)
    peak = int(np.argmax(mu))
    assert 0 < peak < NYC.drivers
    assert mu[-1] < mu[peak]


def test_boundary_state_accepts_nothing():
    assert reachable_rate(NYC)[NYC.drivers] == 0.0


# ---------------------------------------------------------------------------
# Published figures
# ---------------------------------------------------------------------------

def test_reproduces_reported_figures():
    """Anchors against the numbers reported in the README to the dollar."""
    cfg = NYC
    assert evaluate_unpriced(cfg).unserved == pytest.approx(0.331, abs=5e-4)

    ad_hoc = evaluate(two_tier_schedule(cfg, 215, 30.0), cfg)
    assert ad_hoc.revenue_per_hour == pytest.approx(303_804, abs=1.0)
    assert ad_hoc.unserved == pytest.approx(0.278, abs=5e-4)

    tier = evaluate(two_tier_schedule(cfg, 195, 23.5), cfg)
    assert tier.revenue_per_hour == pytest.approx(322_990, abs=1.0)

    ramp = evaluate(ramp_schedule(cfg, 180, 26.0), cfg)
    assert ramp.revenue_per_hour == pytest.approx(326_586, abs=1.0)


def test_utilisation_exceeds_productive_fraction():
    """The wild goose chase in one inequality: busy is not the same as earning."""
    flat = evaluate(flat_schedule(NYC), NYC)
    assert flat.utilization > flat.productive_fraction
    assert 0.0 <= flat.productive_fraction <= flat.utilization <= 1.0


# ---------------------------------------------------------------------------
# Dynamic program
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def dp():
    return solve_dp(NYC)


def test_thresholds_non_negative_and_monotone(dp):
    """theta is an opportunity cost, so it cannot be negative, and scarcity only
    ever raises it."""
    theta = dp.thresholds[: NYC.drivers]
    assert np.all(theta >= -1e-8)
    assert np.all(np.diff(theta) >= -1e-8)


def test_dp_dominates_every_posted_price(dp):
    """First-degree discrimination bounds any self-selection policy from above."""
    cfg = NYC
    posted = max(
        evaluate(flat_schedule(cfg), cfg).revenue_per_hour,
        evaluate(two_tier_schedule(cfg, 195, 23.5), cfg).revenue_per_hour,
        evaluate(ramp_schedule(cfg, 183, 26.0), cfg).revenue_per_hour,
    )
    assert dp.revenue_per_hour > posted


def test_dp_converged(dp):
    assert dp.iterations < 200_000
    assert np.isfinite(dp.gain) and dp.gain > 0
