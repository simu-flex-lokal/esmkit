"""The plots of a solution: each returns its axes, draws what it is given and narrows it to a window.

The dispatch plot draws the flows of a solved building, solved once for the module; the other plots take series and
storage results. Assertions are on the returned axes rather than on pixels: what matters is that the right artists
carry the right labels, that `window` narrows the data, and that no function draws to a global figure or calls
`plt.show()`.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from esmkit import Battery, Building, HeatPump, Pv, ResultsError, System, solve  # noqa: E402
from esmkit.components import Bus  # noqa: E402
from esmkit.plotting import (  # noqa: E402
    plot_dispatch,
    plot_grid_exchange,
    plot_price_response,
    plot_storage,
    use_style,
)

N = 48
INDEX = pd.date_range("2010-01-01", periods=N, freq="h", tz="UTC")
PRICE = pd.Series(np.where((INDEX.hour >= 17) & (INDEX.hour < 21), 0.55, 0.15), index=INDEX)
SUN = pd.Series(np.clip(np.sin((INDEX.hour.to_numpy() - 6) / 12 * np.pi), 0, None), index=INDEX)


@pytest.fixture(scope="module")
def building():
    """A building with PV, a battery and a heat pump, solved."""
    house = Building(
        "house",
        import_price_eur_per_kwh=PRICE,
        export_price_eur_per_kwh=0.08,
        electricity_demand_kw=0.8,
        pv=Pv(capacity_kwp=3.0, yield_kw_per_kwp=SUN),
        battery=Battery(capacity_kwh=5.0, power_kw=2.5),
        heat_pump=HeatPump(capacity_kw=6.0, cop_ratio=3.0),
        hot_water_kw=0.5,
        space_heat=4.0,
    )
    solution = solve(System(INDEX, (house,)))
    return house, solution, solution[house]


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def legend(ax):
    return [text.get_text() for text in ax.get_legend().get_texts()]


def test_every_plot_returns_its_axes(building):
    house, solution, result = building
    _, ax = plt.subplots()
    assert plot_dispatch(solution, house.electricity_bus, ax=ax) is ax
    assert plot_grid_exchange(result.grid_exchange_kw, PRICE, ax=ax) is ax
    assert plot_storage({"battery": result.battery}, ax=ax) is ax
    assert plot_price_response(result.grid_exchange_kw, PRICE, ax=ax) is ax


def test_plots_create_their_own_axes_when_given_none(building):
    house, solution, _ = building
    before = len(plt.get_fignums())
    ax = plot_dispatch(solution, house.electricity_bus)
    assert len(plt.get_fignums()) == before + 1
    assert ax.figure in [plt.figure(n) for n in plt.get_fignums()]


def test_dispatch_labels_each_node_on_the_bus_once_and_the_net(building):
    house, solution, _ = building
    labels = legend(plot_dispatch(solution, house.electricity_bus))
    assert {"house.pv", "house.grid.import", "house.heat_pump", "house.electricity_demand", "net"} <= set(labels)
    assert len(labels) == len(set(labels)), "a node was labelled twice"


def test_dispatch_on_the_heat_bus_shows_the_heat_side(building):
    house, solution, _ = building
    labels = legend(plot_dispatch(solution, house.heat_bus))
    assert {"house.heat_pump", "house.hot_water", "house.space_heat"} <= set(labels)


def test_dispatch_rejects_a_bus_nothing_touches(building):
    _, solution, _ = building
    with pytest.raises(ResultsError, match="bus 'gas'"):
        plot_dispatch(solution, Bus("gas"))


def test_window_narrows_the_data(building):
    house, solution, _ = building
    full = plot_dispatch(solution, house.electricity_bus)
    windowed = plot_dispatch(solution, house.electricity_bus, window=12)
    assert windowed.get_xlim()[1] - windowed.get_xlim()[0] < full.get_xlim()[1] - full.get_xlim()[0]


def test_window_accepts_a_date_range(building):
    _, _, result = building
    ax = plot_grid_exchange(result.grid_exchange_kw, window=("2010-01-01", "2010-01-01 05:00"))
    assert len(ax.get_lines()[0].get_xdata()) == 6


def test_storage_content_is_drawn_at_the_bounds_of_the_steps(building):
    _, _, result = building
    drawn = plot_storage({"battery": result.battery}).get_lines()[0].get_ydata()
    assert len(drawn) == N + 1


def test_storage_reports_when_there_is_none():
    with pytest.raises(ResultsError, match="No storage"):
        plot_storage({})


def test_grid_exchange_shades_the_expensive_hours(building):
    _, _, result = building
    shaded = plot_grid_exchange(result.grid_exchange_kw, PRICE)
    plain = plot_grid_exchange(result.grid_exchange_kw)
    assert len(shaded.collections) > len(plain.collections)
    assert any("price >=" in label for label in legend(shaded))


def test_grid_exchange_keeps_price_aligned_under_a_window(building):
    """A window must narrow price and exchange together, not shift them."""
    _, _, result = building
    ax = plot_grid_exchange(result.grid_exchange_kw, PRICE, window=("2010-01-01 17:00", "2010-01-01 20:00"))
    # those four hours are all expensive, so the shading spans the window
    assert ax.collections[0].get_paths(), "the expensive hours were not shaded"


def test_price_response_bins_by_price(building):
    _, _, result = building
    ax = plot_price_response(result.grid_exchange_kw, PRICE, bins=4)
    assert len(ax.patches) == 4
    assert ax.get_ylabel().startswith("mean import")


def test_use_style_does_not_leak():
    before = plt.rcParams["axes.grid"]
    with use_style():
        pass
    assert plt.rcParams["axes.grid"] == before
