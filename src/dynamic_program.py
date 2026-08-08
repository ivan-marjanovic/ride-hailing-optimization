"""Personalized pricing as an average-reward Markov decision process.

The posted-price policies let riders self-select against a quoted price. This
module asks the harder question: if the platform observed a rider's private
valuation V before dispatch, which requests should it serve?

Committing a driver is not free. It moves the system to a state with one fewer
idle driver, which lengthens future pickups and lowers future throughput. The
correct comparison is immediate revenue against that continuation cost, which
makes this a dynamic program over the number of busy drivers rather than a
static threshold rule.

The resulting revenue is an upper bound on any posted-price policy, not a
deployable one: it assumes V is observed, and it charges each rider their full
valuation. Its value is as a yardstick -- it measures how much money posted
pricing leaves on the table.
"""

from __future__ import annotations

import numpy as np

from .config import MarketConfig
from .markov_chain import reachable_rate, service_rate, wtp_tail


class DPSolution:
    """Result of the value iteration."""

    __slots__ = ("gain", "revenue_per_hour", "relative_values", "thresholds", "iterations")

    def __init__(self, gain, revenue_per_hour, relative_values, thresholds, iterations):
        self.gain = gain                        # revenue per region per minute
        self.revenue_per_hour = revenue_per_hour
        self.relative_values = relative_values  # h[n]
        self.thresholds = thresholds            # theta[n]
        self.iterations = iterations


def solve(cfg: MarketConfig, tol: float = 1e-11, max_iterations: int = 200_000) -> DPSolution:
    r"""Relative value iteration on the uniformized chain.

    Uniformizing with Lambda >= max_n (alpha[n] + mu[n]) converts the
    continuous-time MDP into a discrete-time one whose transitions occur at a
    constant rate, with the leftover probability becoming a self-loop. The
    optimality equation is

        g + h[n] = ( alpha[n] * E[max(V + h[n+1], h[n])]
                     + mu[n] * h[n-1]
                     + (Lambda - alpha[n] - mu[n]) * h[n] ) / Lambda

    Accepting yields V now and continues from n+1; refusing yields nothing and
    stays at n. Factoring h[n+1] out of the maximum,

        max(V + h[n+1], h[n]) = h[n+1] + max(V, h[n] - h[n+1])

    so the optimal policy is a threshold rule: accept iff V >= theta[n], where

        theta[n] = h[n] - h[n+1]

    is exactly the opportunity cost of committing a driver -- the drop in
    expected future value from moving to a state with one fewer idle driver. It
    is non-negative, so the rule refuses cheap rides under scarcity and takes
    nearly everything when supply is ample. Both properties are asserted below.

    Two implementation details matter for correctness:

    1. The iterate is re-centred every sweep (h <- Th - Th[0]). Without that,
       h grows by roughly g per sweep and the increment converges to g rather
       than to zero, so a stopping rule on |h_new - h| never fires.
    2. The rejection branch contributes theta * P(V < theta). Dropping it values
       a refused rider at h[n+1] instead of h[n], which quietly advances the
       state on requests the platform turned away.
    """
    c = cfg.drivers
    alpha = reachable_rate(cfg)
    mu = service_rate(cfg)

    uniformization = float(np.max(alpha + mu))
    idle = uniformization - alpha - mu           # self-loop mass
    if np.any(idle < -1e-12):
        raise ValueError("uniformization constant below max event rate")

    h = np.zeros(c + 1)
    gain_per_step = 0.0
    iterations = 0

    for iterations in range(1, max_iterations + 1):
        theta = np.zeros(c + 1)
        theta[:c] = h[:c] - h[1:]
        # theta[c] is unused: alpha[c] = 0, nothing can be accepted from a full system

        p_accept, truncated_mean = wtp_tail(theta, cfg)

        # E[max(V + h[n+1], h[n])] = h[n+1] + theta * P(V < theta) + E[V * 1{V >= theta}]
        arrival_value = np.zeros(c + 1)
        arrival_value[:c] = (
            h[1:] + theta[:c] * (1.0 - p_accept[:c]) + truncated_mean[:c]
        )

        below = np.concatenate(([0.0], h[:-1]))  # h[n-1]; mu[0] = 0 so index 0 is inert

        updated = (alpha * arrival_value + mu * below + idle * h) / uniformization

        gain_per_step = float(updated[0])
        recentred = updated - gain_per_step

        if np.max(np.abs(recentred - h)) < tol:
            h = recentred
            break
        h = recentred
    else:
        raise RuntimeError(
            f"value iteration did not converge in {max_iterations} sweeps"
        )

    theta = np.zeros(c + 1)
    theta[:c] = h[:c] - h[1:]

    if np.any(theta[:c] < -1e-8):
        raise AssertionError("acceptance threshold went negative; check the recursion")
    if np.any(np.diff(theta[:c]) < -1e-8):
        raise AssertionError("acceptance threshold is not monotone in n")

    gain = gain_per_step * uniformization        # per region, per minute
    return DPSolution(
        gain=gain,
        revenue_per_hour=gain * cfg.city_hourly_factor,
        relative_values=h,
        thresholds=theta,
        iterations=iterations,
    )
