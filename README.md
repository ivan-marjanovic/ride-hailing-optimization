# Congestion and Pricing in a Ride-Hailing Market

A continuous-time Markov model of the "wild goose chase" failure mode, and four
pricing policies evaluated against it - ending with a dynamic program that prices
the opportunity cost of committing a driver.

Calibrated to a 630 km² service area with 20,000 requests per hour against 4,600
drivers. Every number below is produced by `python -m src.main`.

---

## The failure mode

An undersupplied ride-hailing market does not simply run slow. It runs a feedback
loop. Fewer free drivers means each is farther from the next request, which means
longer pickups, which means each driver stays occupied longer, which means fewer
free drivers.

The state $n$ is the number of busy drivers in a region. Free drivers form a
spatial Poisson field of density $(c-n)/a$, so a rider abandons when none lies
within reach of a $\delta$-minute pickup:

$$\lambda_n = \lambda\left(1 - \exp\left(-\frac{c-n}{a}\pi s^2\delta^2\right)\right)$$

Service time is the ride itself plus the spatially derived pickup time:

$$\mu_n = \frac{n}{\tau + 2\sqrt{\dfrac{a}{c-n+1}}}$$

The second term in the denominator is what drives the collapse. As $n$ approaches
$c$ it grows without bound, so $\mu_n$ rises, peaks, and turns over - **the system
does more work and completes fewer rides.**

![Arrival and service rates](figures/congestion_equilibrium.png)

At the baseline fleet, drivers are occupied **97.8%** of the time while **33.1%**
of riders abandon. Those two numbers describe the same system and are not in
tension: only **72.7%** of driver time is spent carrying a passenger, and the rest
is spent driving toward one. High utilization and poor throughput coexist. That
gap is the whole problem.

---

## Results

| Policy | Revenue/hr | Unserved | Utilization | Carrying |
|---|---:|---:|---:|---:|
| Unpriced $20 (abandonment only) | — | 33.1% | 97.8% | 72.7% |
| Flat $20 with WTP filter | $273,114 | 31.7% | 97.1% | 74.2% |
| Two-tier ad hoc ($30 at n=215) | $303,804 | 27.8% | 92.5% | 78.5% |
| Two-tier optimized ($23.50 at n=197) | $323,024 | 29.1% | 89.5% | 77.1% |
| Ramp optimized ($26.00 from n=183) | $326,640 | 28.7% | 89.9% | 77.5% |
| **DP optimal** (upper bound, needs $V$ observed) | **$421,008** | — | — | — |

Two baselines appear because they answer different questions. The *unpriced* run
has no willingness-to-pay filter at all, isolating congestion from price and
giving the honest utilization and abandonment diagnostics. The *flat $20* run
applies the same demand filter every priced policy faces, and is the only valid
reference for revenue comparisons.

**Surge pricing serves more riders, not fewer.** Against the flat-price baseline,
the ad hoc two-tier policy raises revenue 11% while cutting unserved demand from
31.7% to 27.8%. Throttling demand before the feedback loop engages leaves the
fleet with enough free drivers to keep pickups short.

**Optimizing the posted price schedule is worth almost nothing.** The grid search
moves the two-tier trigger from n=215 to n=197 and the surge from $30 to $23.50,
earlier and cheaper than intuition suggests, for 6.3%. Replacing the step with a
ramp adds 1.1% more by removing the discontinuity that repels the chain from
states just above the trigger. But every posted-price policy lands between
$303,804 and $326,640, an 8% spread.

![Ramp cap sensitivity](figures/ramp_cap_sensitivity.png)

The ramp's cap optimum is interior at $26.00, and revenue falls monotonically
above it, $316,456 at a $40 cap. A high cap raises prices across the states that
carry real probability mass rather than only in the rarely-visited tail.

Fleet expansion is the weaker lever: productive share peaks at 78.2% near 6,100
drivers, a 33% fleet expansion for about four points of productivity.

![Fleet curve](figures/fleet_curve.png)

---

## Pricing the opportunity cost

Posted prices let riders self-select. Suppose instead the platform observed a
rider's valuation $V$ before dispatch. Committing a driver is not free, it moves
the system to a state with one fewer idle driver, lengthening every future pickup.
The right comparison is immediate revenue against continuation cost, which makes
this a dynamic program rather than a static threshold.

Uniformizing with $\Lambda \geq \max_n(\alpha_n + \mu_n)$ gives the optimality
equation

$$g + h_n = \frac{1}{\Lambda}\Big(\alpha_n\,\mathbb{E}\big[\max(V + h_{n+1},\,h_n)\big] + \mu_n h_{n-1} + (\Lambda - \alpha_n - \mu_n)h_n\Big)$$

Accepting yields $V$ now and continues from $n+1$; refusing yields nothing and
stays at $n$. Factoring $h_{n+1}$ out of the maximum,

$$\max(V + h_{n+1},\, h_n) = h_{n+1} + \max(V,\, h_n - h_{n+1})$$

so the optimal policy is a threshold rule, accept iff $V \geq \theta_n$, where

$$\theta_n = h_n - h_{n+1}$$

is exactly the opportunity cost of committing a driver. It is non-negative and
monotone in $n$, both asserted in the solver: the rule refuses cheap rides under
scarcity and takes nearly everything when supply is ample.

![Price schedules](figures/price_schedules.png)

The threshold climbs from $5.95 in an empty system to $40 at capacity, far steeper
than any posted schedule. But note where the stationary mass sits: the divergence
happens above n=225, which the system almost never visits. **The DP's 29% advantage
is not better congestion control, it is surplus extraction.** A posted price both
filters riders and caps what the platform collects from those who would have paid
more. The threshold only filters.

That reframes the finding. Tuning the price schedule is worth 8%; observing $V$ is
worth 29%. The asset is the demand data, not the policy.

---

## Why that data cannot be recovered from platform logs

The natural next step is to fit $\theta_n$ from history. It fails, for reasons
that have nothing to do with the algorithm.

The platform observes only rides that were accepted. Every rider who saw a quoted
price and declined is absent, and those are exactly the observations identifying
the lower tail of the valuation distribution. The fitted distribution is censored,
biased upward, and biased hardest in the region the policy most depends on.

This is structurally the newsvendor problem: a manager forecasting demand from
sales data, with lost sales never recorded, systematically underestimates demand.
The remedy is the same. The missing data has to be generated deliberately,
randomized price experimentation across a small share of requests would
reconstruct the uncensored tail.

Given that the DP is where nearly all of the available revenue sits, that
experimentation is not a refinement. It is the prerequisite, and it is the
recommendation this analysis actually supports.

---

## Assumptions and limitations

Results are conditional on modeling choices a production system would revisit.

- **Regional independence.** The 20 regions are isolated queues with balancing
  cross-border flow. Real demand is spatially correlated and directional; morning
  flows into Manhattan are not offset by symmetric outflows.
- **Constant demand.** A fixed 20,000 requests/hour ignores diurnal and weekly
  cycles, so the optimal fleet and price thresholds are almost certainly
  time-varying.
- **Memoryless service.** The birth-death formulation assumes exponential service
  times; actual trip durations are closer to log-normal, with lighter tails.
- **Uniform spatial density.** Free drivers are assumed uniform within a region,
  which understates pickup times where drivers cluster around demand hotspots.
- **Static supply.** Driver participation does not respond to price. In practice
  surge draws additional drivers onto the platform, partly offsetting the demand
  throttling modeled here.
- **Compliant drivers.** Drivers accept every dispatch. Real drivers decline fares
  whose destination or fuel cost makes them unprofitable, which makes the
  effective service rate itself price-sensitive.
- **Single-parameter valuations.** Willingness-to-pay is one fixed Gamma for all
  riders at all times, with no segmentation by trip length, time of day, or
  history.
- **Speed calibration.** Effective driver speed is set to 15 km/hr so the spatial
  Poisson cancellation formula and the expected-picku-time derivation resolve to
  the same physics. Without that calibration the two expressions imply different
  speeds and the model is internally inconsistent.

---

## Numerical notes

Two places where the obvious implementation fails.

**The stationary distribution underflows if unrolled from $\pi_0$.** With 230
states and rate ratios far from unity, the unnormalized products reach zero long
before the distribution is assembled. The solver instead anchors at the state
where $\lambda$ and $\mu$ cross, sets its unnormalized mass to 1, and propagates
outward in both directions before normalizing, keeping every intermediate product
inside representable range.

**Value iteration must be re-centred each sweep.** Under the average-reward
criterion $h$ grows by roughly $g$ per sweep, so the increment converges to the
gain rather than to zero and a stopping rule on $|h_{k+1} - h_k|$ never fires.
Subtracting a reference state each sweep fixes it; the solver converges in 2,843
sweeps.

The truncated mean is closed form rather than quadrature, using

$$\mathbb{E}[G \cdot \mathbb{1}\{G \geq x\}] = k s \cdot P(\text{Gamma}(k+1, s) \geq x)$$

which follows from $g \cdot g^{k-1}e^{-g/s} = g^k e^{-g/s}$ together with
$\Gamma(k+1) = k\Gamma(k)$. Two survival-function calls, exact, with no
integration error leaking into the threshold. `tests/test_model.py` checks it
against numerical quadrature at eight thresholds.

---

## Repository

```
src/
  config.py            MarketConfig dataclass; a new city is a new instance
  markov_chain.py      transition rates, WTP tail, stationary solver, diagnostics
  policies.py          posted-price schedules, evaluation, grid searches
  dynamic_program.py   uniformization and relative value iteration
  plots.py             figure generation
  main.py              regenerates every number in this README
tests/
  test_model.py        closed-form identity, published figures, DP invariants
```

## Reproducing

```bash
pip install -r requirements.txt
python -m src.main          # full run, both grid searches (~2 min)
python -m src.main --quick  # skip searches, use reported optima
python -m src.plots         # regenerate figures
python -m pytest tests -q   # 17 tests
```

## References

1. Castillo, J. C., Knoepfle, D., & Weyl, E. G. (2017). Surge pricing solves the
   wild goose chase. *Proceedings of the 2017 ACM Conference on Economics and
   Computation*, 241–242.
2. Arnott, R. (1996). Taxi travel should be subsidized. *Journal of Urban
   Economics*, 40(3), 316–333.
3. Puterman, M. L. (1994). *Markov Decision Processes: Discrete Stochastic
   Dynamic Programming*. Wiley. (Uniformization and average-reward value
   iteration.)

## Acknowledgments

The original analysis, the birth–death formulation, baseline evaluation, fleet
sweep, and two-tier pricing search, was joint work with my friend Eric Sullivan. The dynamic program, ramp optimization, corrected flat-price baseline, test suite, 
and this implementation are my own.

Generative AI was used during the original analysis for code drafting and
debugging. The dynamic program and the results in this repository were derived and
verified independently.
