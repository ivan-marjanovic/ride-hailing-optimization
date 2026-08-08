"""The birth-death chain: transition rates, stationary distribution, diagnostics.

State n is the number of busy drivers in a region, n in {0, ..., c}. Both
transition rates depend on n, which is what produces the congestion feedback:
fewer free drivers means longer pickups, longer pickups means drivers stay busy
longer, which leaves fewer free drivers.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import gamma

from .config import MarketConfig


# ---------------------------------------------------------------------------
# Willingness to pay
# ---------------------------------------------------------------------------

def wtp_tail(threshold, cfg: MarketConfig):
    """For V = shift + Gamma(shape, scale), return (P(V >= t), E[V * 1{V >= t}]).

    The truncated mean uses the identity

        E[G * 1{G >= x}] = shape * scale * P(Gamma(shape + 1, scale) >= x)

    which follows from g * g^(k-1) e^(-g/s) = g^k e^(-g/s) together with
    Gamma(k+1) = k * Gamma(k): multiplying by g turns the density into that of a
    Gamma with shape bumped by one, up to the constant k*s. So the truncated
    first moment is a survival function, exact and cheap, with no quadrature
    error leaking into the value iteration.
    """
    x = np.maximum(np.asarray(threshold, dtype=float) - cfg.wtp_shift, 0.0)
    p_accept = gamma.sf(x, a=cfg.wtp_shape, scale=cfg.wtp_scale)
    truncated_mean = cfg.wtp_shape * cfg.wtp_scale * gamma.sf(
        x, a=cfg.wtp_shape + 1.0, scale=cfg.wtp_scale
    )
    return p_accept, cfg.wtp_shift * p_accept + truncated_mean


# ---------------------------------------------------------------------------
# Transition rates
# ---------------------------------------------------------------------------

def reachable_rate(cfg: MarketConfig) -> np.ndarray:
    """alpha[n]: rate of requests that find a free driver within reach.

    Free drivers form a spatial Poisson field of density (c - n) / a. A rider
    abandons when no free driver lies inside a disk of radius s * delta, so the
    surviving request rate scales by the probability that at least one does.
    """
    c = cfg.drivers
    n = np.arange(c + 1)
    density = (c - n) / cfg.area
    reach_area = np.pi * (cfg.driver_speed_km_per_min * cfg.abandon_minutes) ** 2

    p_none_in_reach = np.exp(-density * reach_area)
    alpha = cfg.request_rate * (1.0 - p_none_in_reach)
    alpha[c] = 0.0                      # fleet fully committed
    return alpha


def service_rate(cfg: MarketConfig) -> np.ndarray:
    """mu[n]: completion rate, from en-route time plus expected pickup time.

    Expected pickup distance under the same spatial Poisson field scales as
    sqrt(a / (c - n + 1)); dividing by speed and doubling gives the pickup time.
    As n approaches c that term grows without bound, so mu rises, peaks, then
    turns over: the system does more work and finishes fewer rides.
    """
    c = cfg.drivers
    n = np.arange(c + 1)
    pickup = 1.0 / (
        2.0 * cfg.driver_speed_km_per_min * np.sqrt((c - n + 1) / cfg.area)
    )
    return n / (cfg.ride_minutes + pickup)


def priced_arrival_rate(prices: np.ndarray, cfg: MarketConfig) -> np.ndarray:
    """lambda[n] under a posted price schedule: reachability AND price acceptance."""
    p_accept, _ = wtp_tail(prices, cfg)
    lam = reachable_rate(cfg) * p_accept
    lam[cfg.drivers] = 0.0
    return lam


# ---------------------------------------------------------------------------
# Stationary distribution
# ---------------------------------------------------------------------------

def steady_state(lambdas: np.ndarray, mus: np.ndarray) -> np.ndarray:
    """Stationary distribution by detailed balance, anchored at equilibrium.

    Detailed balance gives pi[n+1] = pi[n] * lambda[n] / mu[n+1], which in
    principle unrolls from pi[0]. In practice that underflows: with 230 states
    and rate ratios far from unity the unnormalized products reach zero long
    before the distribution is assembled. Anchoring instead at the state where
    lambda and mu cross -- where the probability mass actually concentrates --
    and propagating outward in both directions keeps every intermediate product
    inside representable range.
    """
    size = len(lambdas)
    pi = np.zeros(size)
    equilibrium = int(np.argmin(np.abs(lambdas[:-1] - mus[1:])))
    pi[equilibrium] = 1.0

    for n in range(equilibrium, 0, -1):
        if lambdas[n - 1] > 0:
            pi[n - 1] = pi[n] * (mus[n] / lambdas[n - 1])
    for n in range(equilibrium, size - 1):
        if mus[n + 1] > 0:
            pi[n + 1] = pi[n] * (lambdas[n] / mus[n + 1])

    total = pi.sum()
    if not np.isfinite(total) or total <= 0:
        raise FloatingPointError("stationary distribution failed to normalize")
    return pi / total


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

class Diagnostics:
    """Summary statistics for one policy evaluation."""

    __slots__ = ("revenue_per_hour", "unserved", "utilization", "productive_fraction")

    def __init__(self, revenue_per_hour, unserved, utilization, productive_fraction):
        self.revenue_per_hour = revenue_per_hour
        self.unserved = unserved
        self.utilization = utilization
        self.productive_fraction = productive_fraction


def diagnostics(pi, lambdas, prices, cfg: MarketConfig) -> Diagnostics:
    """Throughput, revenue, and the two utilization measures.

    `utilization` is the share of drivers busy at all -- E[n] / c. It is the
    number that looks healthy in a congested market. `productive_fraction` is
    the share actually carrying a passenger, handled_load * tau / c by Little's
    law. The gap between them is the wild goose chase.
    """
    n = np.arange(len(pi))
    handled = float(np.sum(pi * lambdas))
    return Diagnostics(
        revenue_per_hour=float(np.sum(pi * lambdas * prices)) * cfg.city_hourly_factor,
        unserved=1.0 - handled / cfg.request_rate,
        utilization=float(np.sum(pi * n)) / cfg.drivers,
        productive_fraction=handled * cfg.ride_minutes / cfg.drivers,
    )
