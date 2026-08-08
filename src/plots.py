"""Figures for the README.

    python -m src.plots
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import NYC
from .dynamic_program import solve as solve_dp
from .markov_chain import (
    priced_arrival_rate,
    reachable_rate,
    service_rate,
    steady_state,
)
from .policies import (
    evaluate,
    fleet_sweep,
    flat_schedule,
    ramp_schedule,
    two_tier_schedule,
)

FIGURES = Path(__file__).resolve().parent.parent / "figures"
INK, ACCENT, MUTED = "#1b1b1b", "#c1442f", "#4a6fa5"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(alpha=0.18, linewidth=0.6)
    ax.set_axisbelow(True)


def congestion_equilibrium(cfg=NYC):
    """Arrival and service rates crossing -- the mechanism in one picture."""
    alpha, mu = reachable_rate(cfg), service_rate(cfg)
    n = np.arange(cfg.drivers + 1)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(n, alpha, color=ACCENT, lw=2, label=r"arrival rate $\lambda_n$")
    ax.plot(n, mu, color=MUTED, lw=2, label=r"service rate $\mu_n$")

    peak = int(np.argmax(mu))
    ax.axvline(peak, color=INK, ls=":", lw=1)
    ax.annotate(f"$\\mu_n$ peaks at n={peak},\nthen falls as pickups dominate",
                xy=(peak, mu[peak]), xytext=(peak - 118, mu[peak] + 1.4),
                fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))

    ax.set_xlabel("busy drivers $n$")
    ax.set_ylabel("rate (riders / min)")
    ax.set_title("Congestion feedback: service rate turns over near capacity",
                 fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "congestion_equilibrium.png", dpi=170)
    plt.close(fig)


def price_schedules(cfg=NYC):
    """The DP threshold against the deployable posted-price schedules."""
    dp = solve_dp(cfg)
    n = np.arange(cfg.drivers)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(n, dp.thresholds[: cfg.drivers], color=ACCENT, lw=2.2,
            label=r"DP threshold $\theta(n)$ (needs $V$ observed)")
    ax.plot(n, ramp_schedule(cfg, 183, 26.0)[: cfg.drivers], color=MUTED, lw=2,
            label="optimized ramp ($26.00 from n=183)")
    ax.plot(n, two_tier_schedule(cfg, 197, 23.5)[: cfg.drivers], color=INK,
            lw=1.4, ls="--", label="optimized two-tier ($23.50 at n=197)")

    lam = priced_arrival_rate(ramp_schedule(cfg, 183, 26.0), cfg)
    pi = steady_state(lam, service_rate(cfg))
    ax.fill_between(n, 0, 45 * pi[: cfg.drivers] / pi.max(),
                    color=MUTED, alpha=0.10, lw=0,
                    label="stationary mass under the ramp (scaled)")

    ax.set_ylim(0, 45)
    ax.set_xlabel("busy drivers $n$")
    ax.set_ylabel("dollars")
    ax.set_title("Posted prices and the opportunity cost of a driver",
                 fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "price_schedules.png", dpi=170)
    plt.close(fig)


def ramp_cap_sensitivity(cfg=NYC):
    """Revenue against the ramp's price cap: the peak is interior."""
    caps = np.arange(21, 60, 0.5)
    revenue = [evaluate(ramp_schedule(cfg, 183, c), cfg).revenue_per_hour for c in caps]
    best = int(np.argmax(revenue))

    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    ax.plot(caps, np.asarray(revenue) / 1000, color=MUTED, lw=2)
    ax.scatter([caps[best]], [revenue[best] / 1000], color=ACCENT, zorder=5, s=34)
    ax.annotate(f"peak ${caps[best]:.2f}\n${revenue[best]:,.0f}/hr",
                xy=(caps[best], revenue[best] / 1000),
                xytext=(caps[best] + 7, revenue[best] / 1000 - 9),
                fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))

    ax.set_xlabel("ramp price cap ($)")
    ax.set_ylabel("citywide revenue ($ thousands / hr)")
    ax.set_title("Raising the cap past the optimum destroys demand where the mass is",
                 fontsize=11, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "ramp_cap_sensitivity.png", dpi=170)
    plt.close(fig)


def fleet_curve(cfg=NYC):
    """Productive driver share against fleet size."""
    sizes, fractions, best_fleet, best_fraction = fleet_sweep(cfg)

    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    ax.plot(sizes, 100 * fractions, color=MUTED, lw=2)
    ax.scatter([best_fleet], [100 * best_fraction], color=ACCENT, zorder=5, s=34)
    ax.annotate(f"{best_fleet:,} drivers\n{best_fraction:.1%} productive",
                xy=(best_fleet, 100 * best_fraction),
                xytext=(best_fleet + 250, 100 * best_fraction - 2.2),
                fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))

    ax.set_xlabel("citywide drivers")
    ax.set_ylabel("time carrying a passenger (%)")
    ax.set_title("Fleet size buys productivity slowly", fontsize=11, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "fleet_curve.png", dpi=170)
    plt.close(fig)


def main():
    FIGURES.mkdir(exist_ok=True)
    congestion_equilibrium()
    price_schedules()
    ramp_cap_sensitivity()
    fleet_curve()
    print(f"figures written to {FIGURES}")


if __name__ == "__main__":
    main()
