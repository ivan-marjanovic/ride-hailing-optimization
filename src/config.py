"""Model parameters.

Everything downstream reads from a MarketConfig, so a different city or demand
regime is a new instance rather than an edit to the model code.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class MarketConfig:
    """A calibration of the ride-hailing market.

    Attributes are per-region unless noted. The service area is partitioned into
    `regions` uniform cells; cross-border trips are assumed to balance in
    equilibrium, so one representative region is analyzed and scaled up.
    """

    # Spatial partition
    regions: int = 20                  # K
    city_area_km2: float = 630.0
    city_drivers: int = 4600

    # Demand and service
    city_requests_per_hour: float = 20_000.0
    ride_minutes: float = 15.0         # tau, time carrying a passenger
    driver_speed_km_per_min: float = 0.25   # s, i.e. 15 km/hr
    abandon_minutes: float = 7.0       # delta, pickup time at which a rider gives up

    # Rider willingness-to-pay: V = shift + Gamma(shape, scale)
    wtp_shift: float = 15.0
    wtp_shape: float = 4.0
    wtp_scale: float = 3.0

    base_price: float = 20.0

    # -- derived, per region -------------------------------------------------

    @property
    def area(self) -> float:
        """a, region area in km^2."""
        return self.city_area_km2 / self.regions

    @property
    def drivers(self) -> int:
        """c, drivers per region."""
        return self.city_drivers // self.regions

    @property
    def request_rate(self) -> float:
        """lambda, requests per minute per region."""
        return (self.city_requests_per_hour / 60.0) / self.regions

    @property
    def city_hourly_factor(self) -> float:
        """Scales a per-region per-minute rate to a citywide hourly one."""
        return 60.0 * self.regions

    @property
    def mean_wtp(self) -> float:
        return self.wtp_shift + self.wtp_shape * self.wtp_scale


NYC = MarketConfig()
