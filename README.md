# esmkit — Energy System Model Kit

`esmkit` builds and solves [oemof-solph](https://oemof-solph.readthedocs.io) energy system optimisation models from
typed Python objects. A system is a UTC time index and a list of components; each component is a frozen dataclass
that carries its parameters, its series (pandas Series on the system's index) and its buses. `solve(system)` builds
the solph model, solves it and returns a `Solution`, which gives each component's typed result: `solution[pv]` is a
`PvResult`, `solution[building]` a `BuildingResult`.

`esmkit.Building` is one building with its technologies, PV, balcony PV, battery, heat pump with backup heater,
thermal storage, hot water and space heat, wired on buses it lays out itself. The space heat is a fixed demand or the
5R1C thermal model of `esmkit.thermal`, whose three temperatures float within a comfort band, so the building's
thermal mass is a dispatchable flexibility in the same optimisation as storage and prices.

## Install

```bash
pip install esmkit[highs]          # HiGHS, the free solver, comes with the extra
uv sync --group dev --extra highs  # in a clone of this repo
```

Requires Python >= 3.12.

## Quickstart

```python
import numpy as np
import pandas as pd

import esmkit as ek

index = pd.date_range("2026-06-01", periods=24, freq="h", tz="UTC")
sun = pd.Series(np.clip(np.sin((index.hour - 6) / 12 * np.pi), 0, None), index=index)

house = ek.Building(
    "house",
    import_price_eur_per_kwh=0.35,
    export_price_eur_per_kwh=0.08,
    electricity_demand_kw=2.0,
    pv=ek.Pv(capacity_kwp=3.0, yield_kw_per_kwp=sun),
)
solution = ek.solve(ek.System(index, [house]))
result = solution[house]

print("pv generation:", round(result.pv.power_kw.sum(), 2), "kWh")
print("grid import:  ", round(result.grid.import_kw.sum(), 2), "kWh")
print("grid export:  ", round(result.grid.export_kw.sum(), 2), "kWh")
print("cost:         ", round(solution.objective_eur, 2), "EUR")
```

```
pv generation: 22.79 kWh
grid import:   29.45 kWh
grid export:   4.23 kWh
cost:          9.97 EUR
```

## The package

| import | what |
| --- | --- |
| `esmkit` | `Building` and its technologies `Pv`, `Battery`, `HeatPump`, `ThermalStorage`; `System`, `solve`, `Solution`; `Investment`; the errors |
| `esmkit.thermal` | the 5R1C thermal model: `ThermalModel5R1C`, `ThermalParameters`, `ThermalGains`, `ComfortBand`, `ComfortSeries`, `ComfortMean`, `HeatingLimit`, `Cooling`, `NoCooling`, `ThermalResult`; `ThermalLoad` puts a model on a heat bus, `heat_demand` solves it alone |
| `esmkit.components` | the free components with buses: `Bus`, `Grid`, `Source`, `Demand`, `Meter`, `Pv`, `HeatPump`, `Battery`, `ThermalStorage`, their results, and the base `Component` for components of one's own |
| `esmkit.plotting` | plots of a solution (extra `plots`) |

Every parameter carries its unit in its name (`_kw`, `_kwh`, `_kwp`, `_eur_per_kwh`, `_c`, `_ratio`, `_share`, …). A
parameter typed `Profile` is a float for every step or a Series on the system's index.

## The building

`Building` takes a name, the import price and everything the building has:

```python
house = ek.Building(
    "house",
    import_price_eur_per_kwh=tariff,  # float or Series, EUR/kWh
    export_price_eur_per_kwh=0.08,
    electricity_demand_kw=household_kw,
    pv=ek.Pv(capacity_kwp=6.0, yield_kw_per_kwp=rooftop_yield),
    balcony_pv=(ek.Pv(capacity_kwp=0.8, yield_kw_per_kwp=balcony_yield),),
    battery=ek.Battery(capacity_kwh=6.0, power_kw=3.0, is_pv_only=True),
    heat_pump=ek.HeatPump(capacity_kw=9.0, cop_ratio=cop, backup_heater_kw=7.9),
    thermal_storage=ek.ThermalStorage(capacity_kwh=3.5, standby_loss_kw=0.07, efficiency_ratio=0.99),
    hot_water_kw=hot_water_kw,
    space_heat=thermal_model,  # a ThermalModel5R1C, or a fixed demand in kW
)
```

It wires them as follows. The electricity bus carries the grid connection, the household demand, the balcony PV and
the PV. A battery with `is_pv_only` charges from the PV only: the PV then feeds a PV bus of its own, which passes it
on to the electricity bus through a lossless meter and charges the battery; the balcony PV stays on the electricity
bus. With a heat pump, one heat bus serves the space heat and the hot water, with the backup heater (one kWh of heat
per kWh of electricity, up to `backup_heater_kw`) and the thermal storage. Hot water, space heat and a thermal storage
need the heat pump, and a battery that charges from the PV only needs PV; the system refuses a building that breaks
either rule. Every node carries the building's name (`house.grid.import`, `house.heat_pump`, …), so many buildings
share one system without a clash. `BuildingResult` holds the result of each part and `grid_exchange_kw`, the net
exchange at the grid connection, import positive.

## The thermal model

```python
from esmkit import thermal

model = thermal.ThermalModel5R1C(
    parameters=thermal.ThermalParameters(
        mass_surface_kw_per_k=3.94,
        surface_air_kw_per_k=2.69,
        heat_capacity_kwh_per_k=8.42,
        wall_kw_per_k=0.178,
        roof_kw_per_k=0.092,
        floor_kw_per_k=0.067,
        window_kw_per_k=0.096,
        ventilation_kw_per_k=0.087,
        max_load_kw=20.0,
    ),
    outdoor_temperature_c=outdoor_c,
    gains=thermal.ThermalGains(mass_kw=mass_gain, surface_kw=surface_gain, air_kw=air_gain),
    comfort=thermal.ComfortBand(21.0, 21.0, heating_limit=thermal.HeatingLimit(limit_c=17.0)),
    cooling=thermal.NoCooling(penalty_eur_per_kh=1.0),
)
```

The model is the building as one thermal zone of three nodes, air, inner surface and mass, per DIN EN ISO 13790,
annex C, in the formulation of Schuetz et al. 2017. The heat it takes is bounded by `max_load_kw`; heat above it is a
priced slack, reported as `max_load_violation_kw`.

The comfort band bounds the air temperature. `ComfortBand(lower_c, upper_c)` sets a constant band, or a setpoint
where both are equal. Its `heating_limit` releases the floor wherever the centred running mean of the outdoor
temperature over `window_h` hours reaches the heating limit temperature (Heizgrenztemperatur): outside the heating
period the building is not obliged to heat, and cost minimisation switches the heating off. A caller with a control
of its own, for example presence-dependent bounds, passes `ComfortSeries(lower_c, upper_c)` instead; it is used
unchanged. `heating_period` and `released_floor` are the same rule as functions. `ComfortMean(setpoint_c,
window_id)` adds a setpoint the air temperature must meet on average over each window id.

`Cooling(price_eur_per_kwh)` lets the model shed heat at that price (free by default) and keeps the ceiling hard;
`NoCooling(penalty_eur_per_kh)` forbids cooling and prices each kelvin-hour above the ceiling, or keeps it hard
without a penalty. The deliberate deviations from the source papers are in
[docs/model-deviations.md](docs/model-deviations.md).

`ThermalLoad(name, heat_bus=..., model=...)` puts a model on a heat bus of one's own. `heat_demand(model, index)`
solves the model alone against a heat supply and returns its `ThermalResult`: the least heat that holds its band.

## Free components

For systems other than a building, the components of `esmkit.components` are wired on buses by hand:

```python
from esmkit.components import Battery, Bus, Demand, Grid, Pv

elec = Bus("elec", carrier="electricity")
grid = Grid("grid", bus=elec, import_price_eur_per_kwh=price, export_price_eur_per_kwh=0.08)
pv = Pv("pv", bus=elec, yield_kw_per_kwp=sun, capacity_kwp=5.0)
battery = Battery("battery", charge_bus=elec, discharge_bus=elec, capacity_kwh=10.0)
solution = ek.solve(ek.System(index, [grid, pv, battery, Demand("demand", bus=elec, profile_kw=1.0)]))
solution[battery].content_kwh  # at the bounds of the steps, one value more than the index
```

| component | parameters |
| --- | --- |
| `Demand` | `bus`, `profile_kw` (the fixed load) |
| `Source` | `bus`, `price_eur_per_kwh` = 0, `capacity_kw` = unlimited |
| `Grid` | `bus`, `import_price_eur_per_kwh` = 0, `export_price_eur_per_kwh` = none (no export), `max_import_kw`, `max_export_kw` = unlimited |
| `Meter` | `upstream_bus`, `downstream_bus`, `price_eur_per_kwh` = 0, `efficiency_ratio` = 1, `max_power_kw` = unlimited |
| `Pv` | `bus`, `yield_kw_per_kwp`, `capacity_kwp` (a size or an `Investment`), `is_curtailable` = True |
| `HeatPump` | `electricity_bus`, `heat_bus`, `cop_ratio` (steps with a COP ≤ 0 are unavailable), `capacity_kw` = unlimited or an `Investment` |
| `Battery`, `ThermalStorage` | `charge_bus`, `discharge_bus`, `capacity_kwh` (a size or an `Investment`), `charge_power_kw`, `discharge_power_kw` = unlimited, `charge_efficiency_ratio`, `discharge_efficiency_ratio` = 0.95, `self_discharge_share_per_h` = 0, `standby_loss_kw` = 0, `min_soc_share` = 0, `max_soc_share` = 1, `charge_price_eur_per_kwh` = 0, `initial_soc_share` = none, `is_balanced` = True |

Bus names and component names share one namespace in solph, so a bus cannot be named like a component.
`solution.bus_flows(bus)` gives every flow on a bus as a frame, positive into the bus.

## Investment

A size typed `Capacity` takes an `Investment(capex_eur_per_unit, lifetime_a, wacc_ratio=0, opex_fix_share=0,
min_capacity=0, max_capacity=None)` instead of a number, which turns it into a decision variable. The annualised cost
is scaled to the modelled horizon, so a one-week run is not charged a full year of capex. The result reports the size
chosen.

## Validation

`System` checks everything when it is created and raises one `InputError` that names every problem: an index that is
not an evenly spaced UTC index of at least two steps, two components of one name, a bus with two carriers, a series
off the index or not finite, a value out of range, a building wired wrongly.

## A component of one's own

Derive a frozen dataclass from `esmkit.components.Component[R]`: it names its buses as fields of type `Bus`, builds
its solph nodes in `build(context)` (`context.bus(bus)` gives the solph bus) and reads its result of type `R` in
`result(solved, built)`. It then takes part in a system like any stock component. `examples/district_chp.py` is a
complete worked example. If the component carries its own pyomo constraints, derive the block from `esmkit.components.EsmBlock`
(or set `CONSTRAINT_GROUP = True` on it): solph silently drops a block without that flag, so the model still solves
but the component constrains nothing. `solve` raises rather than let that happen.

## Solvers

`detect_solver()` honours the `SOLVER` environment variable first, then tries `gurobi`, `cplex`, `scip`, `cbc`,
`highs` in that order — commercial solvers first, HiGHS last as the free fallback. Install one with the `[highs]` or
`[gurobi]` extra, or bring your own (`apt install coinor-cbc`). HiGHS is driven through `pyomo.contrib.appsi` on one
thread, as the other solvers run without given options, and retries with progressively more conservative interior
point settings if a run does not terminate optimally. The retries stop at a run that proves the model infeasible or
unbounded. Every solver's termination condition is checked: the solution carries a `SolveReport` (solver,
termination condition, options), and `solve` raises `SolveError`, a `RuntimeError`, when a solve ends without an
optimal solution; its `attempts` list every run with its options and termination condition. `solve(...,
time_limit_s=60)` bounds the whole solve, every HiGHS retry together, and raises `TimeLimitError`, a `SolveError`,
when the limit is reached. `glpk` is explicitly refused: it is a MILP solver, but it fails on badly conditioned
models such as the 5R1C thermal model. See `esmkit/core/solverutils.py`.

## Errors

Every error esmkit raises derives from `EsmkitError`: `InputError` (also a `ValueError`) for a system, a parameter or a
series that cannot be built, `SolveError` for a solve without an optimal solution and its `TimeLimitError` for one
that reached its time limit, `ComponentError` for a component defined wrongly, `ResultsError` for a result the solution
does not hold. Validation collects every problem before it raises.

## Plotting

`esmkit.plotting` draws a solution: `plot_dispatch(solution, bus)` (every flow on a bus, stacked), `plot_storage`,
`plot_grid_exchange` (with the tariff behind it) and `plot_price_response`. Every function takes an optional `ax` and
returns the axes it drew on; nothing calls `plt.show()`. It needs matplotlib, which the kit itself does not require:

```bash
pip install esmkit[plots]
```

```python
from esmkit import plotting

with plotting.use_style():
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    plotting.plot_dispatch(solution, house.electricity_bus, ax=a1, window=("2010-01-04", "2010-01-11"))
    plotting.plot_grid_exchange(result.grid_exchange_kw, tariff, ax=a2, window=("2010-01-04", "2010-01-11"))
```

## Documentation

- [docs/01_grid_pv_battery.ipynb](docs/01_grid_pv_battery.ipynb) — grid, PV and a battery as free components
- [docs/02_thermal_model_heat_pump.ipynb](docs/02_thermal_model_heat_pump.ipynb) — the 5R1C thermal model on a heat pump
- [docs/03_building.ipynb](docs/03_building.ipynb) — a building with all its technologies
- [docs/model-deviations.md](docs/model-deviations.md) — known, deliberate deviations of the thermal model from its
  source papers

## Development

The gate, run before every commit:

```bash
uv sync --group dev --extra highs
uv run ruff check && uv run ruff format --check && uv run mypy esmkit && SOLVER=highs uv run pytest
```

The tests check the thermal model against hand-computed references: the steady state of its network and its energy
balance over a cyclic horizon. `docs/data/` holds the inputs of a TABULA reference building, captured from tsib, which
the notebooks use.

## License

MIT. See [LICENSE](LICENSE).
