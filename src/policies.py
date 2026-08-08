"""Posted-price policies and their optimization.

A policy maps system state to a quoted price. Riders self-select: a request
survives only if a driver is reachable AND the rider's valuation clears the
quoted price. These are the deployable policies -- unlike the dynamic program in
`dynamic_program.py`, none of them requires observing a rider's private
valuation.
"""

from __future__ import annotations

import numpy as np

from .config import MarketConfig
from .markov_chain import (
    Diagnostics,
    diagnostics,
    priced_arrival_rate,
    reachable_rate,
    service_rate,
    steady_state,
)


# ---------------------------------------------------------------------------
# Price schedules
# ---------------------------------------------------------------------------

def flat_schedule(cfg: MarketConfig, price: float | None = None) -> np.ndarray:
    """One price in every state."""
    price = cfg.base_price if price is None else price
    return np.full(cfg.drivers + 1, float(price))


def two_tier_schedule(cfg: MarketConfig, trigger: int, surge_price: float) -> np.ndarray:
    """Base price until `trigger` busy drivers, then a step to `surge_price`."""
    n = np.arange(cfg.drivers + 1)
    return np.where(n <= trigger, cfg.base_price, float(surge_price)).astype(float)


def ramp_schedule(cfg: MarketConfig, start: int, cap: float) -> np.ndarray:
    """Base price until `start`, then linear to `cap` as n approaches capacity.

    Removes the discontinuity of the step policy. At the trigger of a two-tier
    schedule the acceptance probability drops off a cliff, so the chain is
    repelled from states just above it; a ramp never destroys demand abruptly.
    """
    c = cfg.drivers
    n = np.arange(c + 1).astype(float)
    ramped = cfg.base_price + (float(cap) - cfg.base_price) * (n - start) / (c - start)
    return np.where(n <= start, cfg.base_price, ramped)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(prices: np.ndarray, cfg: MarketConfig) -> Diagnostics:
    """Steady-state performance of a posted-price schedule."""
    lambdas = priced_arrival_rate(prices, cfg)
    mus = service_rate(cfg)
    pi = steady_state(lambdas, mus)
    charged = prices.copy()
    charged[cfg.drivers] = 0.0          # no rides dispatched from a full system
    return diagnostics(pi, lambdas, charged, cfg)


def evaluate_unpriced(cfg: MarketConfig) -> Diagnostics:
    """Baseline with abandonment only and no price filter at all.

    Every rider accepts the quoted price, so the only loss channel is waiting.
    This isolates the congestion mechanism from the demand-throttling effect of
    price, which is what makes it the right reference for the utilization and
    abandonment diagnostics -- and the wrong reference for revenue comparisons,
    since it counts riders who would have refused to pay.
    """
    lambdas = reachable_rate(cfg)
    mus = service_rate(cfg)
    pi = steady_state(lambdas, mus)
    prices = flat_schedule(cfg)
    prices[cfg.drivers] = 0.0
    return diagnostics(pi, lambdas, prices, cfg)


# ---------------------------------------------------------------------------
# Optimization
# ---------------------------------------------------------------------------

def optimize_two_tier(cfg: MarketConfig, triggers=None, surge_prices=None):
    """Grid-search the step policy over (trigger, surge price)."""
    c = cfg.drivers
    triggers = range(int(0.60 * c), c) if triggers is None else triggers
    surge_prices = np.arange(20.5, 50.0, 0.5) if surge_prices is None else surge_prices

    best = None
    for trigger in triggers:
        for price in surge_prices:
            result = evaluate(two_tier_schedule(cfg, trigger, price), cfg)
            if best is None or result.revenue_per_hour > best[0].revenue_per_hour:
                best = (result, int(trigger), float(price))
    return best


def optimize_ramp(cfg: MarketConfig, starts=None, caps=None):
    """Grid-search the ramp over (start state, price cap).

    The cap range deliberately extends well past the revenue peak. A search
    truncated near the optimum cannot distinguish "this is the best cap" from
    "this is the edge of the grid", and the shape of the revenue curve above the
    peak is itself the result: revenue falls monotonically, because a high cap
    raises prices across states carrying real probability mass rather than only
    in the rarely-visited tail.
    """
    c = cfg.drivers
    starts = range(int(0.55 * c), c - 5) if starts is None else starts
    caps = np.arange(20.5, 60.0, 0.5) if caps is None else caps

    best = None
    for start in starts:
        for cap in caps:
            result = evaluate(ramp_schedule(cfg, start, cap), cfg)
            if best is None or result.revenue_per_hour > best[0].revenue_per_hour:
                best = (result, int(start), float(cap))
    return best


def fleet_sweep(cfg: MarketConfig, city_sizes=None):
    """Productive driver fraction across citywide fleet sizes.

    Non-monotonic: a thin fleet leaves drivers perpetually busy but unproductive,
    an oversized one clears pickup congestion and then dilutes utilization with
    idle time.
    """
    from dataclasses import replace

    city_sizes = np.arange(3000, 7001, 100) if city_sizes is None else city_sizes
    fractions = []
    for size in city_sizes:
        scaled = replace(cfg, city_drivers=int(size))
        fractions.append(evaluate_unpriced(scaled).productive_fraction)
    fractions = np.asarray(fractions)
    best = int(np.argmax(fractions))
    return np.asarray(city_sizes), fractions, int(city_sizes[best]), float(fractions[best])
