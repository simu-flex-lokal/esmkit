"""A capacity the optimisation sizes, and the annualisation of its investment costs."""

from dataclasses import dataclass

from oemof import solph

HOURS_PER_YEAR = 8760.0


def annuity_factor(lifetime_a: float, wacc_ratio: float) -> float:
    """The capital recovery factor (1/a) for a lifetime in years and a weighted average cost of capital (1/a)."""
    if wacc_ratio > 0:
        return ((1 + wacc_ratio) ** lifetime_a) * wacc_ratio / (((1 + wacc_ratio) ** lifetime_a) - 1)
    # Without a cost of capital the annuity is straight-line repayment.
    return 1.0 / lifetime_a


@dataclass(frozen=True)
class Investment:
    """A capacity the optimisation sizes between `min_capacity` and `max_capacity` (None: unbounded), in the unit of
    the component's capacity, at `capex_eur_per_unit` over `lifetime_a` years with a cost of capital `wacc_ratio`
    (1/a) and fixed operating costs of `opex_fix_share` of the capex per year."""

    capex_eur_per_unit: float
    lifetime_a: float
    wacc_ratio: float = 0.0
    opex_fix_share: float = 0.0
    min_capacity: float = 0.0
    max_capacity: float | None = None

    def problems(self, path: str) -> list[str]:
        """What makes this investment meaningless, every problem at once."""
        problems = []
        if not self.lifetime_a > 0:
            problems.append(f"{path}: the lifetime must be positive")
        if self.capex_eur_per_unit < 0 or self.wacc_ratio < 0 or self.opex_fix_share < 0:
            problems.append(f"{path}: capex, cost of capital and fixed operating costs must not be negative")
        if self.max_capacity is not None and self.max_capacity < self.min_capacity:
            problems.append(f"{path}: the maximum capacity lies below the minimum")
        return problems

    def nominal(self, hours: float) -> solph.Investment:
        """The solph investment over a horizon of `hours` h.

        Annualised costs are scaled to the modelled horizon, or a short run would pay a full year of capex against a
        fraction of the yield.
        """
        annual_share = annuity_factor(self.lifetime_a, self.wacc_ratio) + self.opex_fix_share
        return solph.Investment(
            ep_costs=self.capex_eur_per_unit * annual_share * hours / HOURS_PER_YEAR,
            minimum=self.min_capacity,
            maximum=self.max_capacity,
        )


type Capacity = float | Investment


def nominal(capacity: Capacity | None, hours: float) -> float | solph.Investment | None:
    """A fixed capacity as it is, an investment as solph's over `hours` h; None is unlimited."""
    return capacity.nominal(hours) if isinstance(capacity, Investment) else capacity


def capacity_problems(capacity: Capacity | None, path: str) -> list[str]:
    """What makes a capacity meaningless: a negative fixed size, or an investment's problems."""
    if isinstance(capacity, Investment):
        return capacity.problems(path)
    if capacity is not None and not capacity >= 0:
        return [f"{path} must not be negative"]
    return []
