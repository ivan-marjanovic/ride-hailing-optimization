"""Regenerate every figure and table cell reported in the README.

    python -m src.main            # full run, including both grid searches
    python -m src.main --quick    # skip the searches, use the reported optima
"""

from __future__ import annotations

import argparse

import numpy as np

from .config import NYC
from .dynamic_program import solve as solve_dp
from .policies import (
    evaluate,
    evaluate_unpriced,
    fleet_sweep,
    flat_schedule,
    optimize_ramp,
    optimize_two_tier,
    ramp_schedule,
    two_tier_schedule,
)

ROW = "{:<40} {:>12} {:>10} {:>13} {:>12}"


def _fmt(diag, revenue=True):
    return (
        f"${diag.revenue_per_hour:,.0f}" if revenue else "n/a",
        f"{diag.unserved:.1%}",
        f"{diag.utilization:.1%}",
        f"{diag.productive_fraction:.1%}",
    )


def main(quick: bool = False) -> None:
    cfg = NYC

    print(f"Region: a = {cfg.area:.1f} km^2, c = {cfg.drivers} drivers, "
          f"lambda = {cfg.request_rate:.3f}/min, E[V] = ${cfg.mean_wtp:.0f}\n")

    print(ROW.format("Policy", "Revenue/hr", "Unserved", "Utilization", "Productive"))
    print("-" * 91)

    unpriced = evaluate_unpriced(cfg)
    print(ROW.format("Unpriced $20 (abandonment only)", *_fmt(unpriced, revenue=False)))

    flat = evaluate(flat_schedule(cfg), cfg)
    print(ROW.format("Flat $20 with WTP filter", *_fmt(flat)))

    ad_hoc = evaluate(two_tier_schedule(cfg, trigger=215, surge_price=30.0), cfg)
    print(ROW.format("Two-tier ad hoc ($30 at n=215)", *_fmt(ad_hoc)))

    if quick:
        tier, tier_trigger, tier_price = (
            evaluate(two_tier_schedule(cfg, 197, 23.5), cfg), 197, 23.5)
        ramp, ramp_start, ramp_cap = (
            evaluate(ramp_schedule(cfg, 183, 26.0), cfg), 183, 26.0)
    else:
        tier, tier_trigger, tier_price = optimize_two_tier(cfg)
        ramp, ramp_start, ramp_cap = optimize_ramp(cfg)

    print(ROW.format(
        f"Two-tier optimized (${tier_price:.2f} at n={tier_trigger})", *_fmt(tier)))
    print(ROW.format(
        f"Ramp optimized (${ramp_cap:.2f} from n={ramp_start})", *_fmt(ramp)))

    dp = solve_dp(cfg)
    print(ROW.format("DP optimal (upper bound)",
                     f"${dp.revenue_per_hour:,.0f}", "n/a", "n/a", "n/a"))

    print(f"\nValue iteration converged in {dp.iterations:,} sweeps.")
    print(f"DP exceeds the best posted price by "
          f"{dp.revenue_per_hour / ramp.revenue_per_hour - 1:.1%}.")

    sizes, fractions, best_fleet, best_fraction = fleet_sweep(cfg)
    print(f"Fleet sweep: productive share peaks at {best_fraction:.1%} "
          f"near {best_fleet:,} citywide drivers.")

    print("\nAcceptance threshold and the optimized ramp, by state")
    print(f"  {'n':>5} {'theta(n)':>10} {'ramp price':>12} {'served':>9}")
    ramp_prices = ramp_schedule(cfg, ramp_start, ramp_cap)
    from .markov_chain import wtp_tail
    for n in (0, 50, 100, 150, 180, 195, 210, 220, 229):
        served, _ = wtp_tail(dp.thresholds[n], cfg)
        print(f"  {n:>5} {dp.thresholds[n]:>10.2f} {ramp_prices[n]:>12.2f} {served:>9.1%}")

    print("\nRamp revenue against the price cap (start fixed at "
          f"n={ramp_start}); the peak is interior, not a grid edge:")
    for cap in (22, 24, 26, 26.5, 28, 30, 35, 40, 50):
        result = evaluate(ramp_schedule(cfg, ramp_start, cap), cfg)
        print(f"  cap ${cap:>5}   ${result.revenue_per_hour:>9,.0f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true",
                        help="skip the grid searches and use the reported optima")
    main(**vars(parser.parse_args()))
