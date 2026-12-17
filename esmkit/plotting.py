"""Plots of a solved energy system: dispatch on a bus, storage content, the exchange at the grid connection and the
load's response to a price signal.

Every function takes an optional `ax` and returns the axes it drew on, so one function draws one thing and the
caller composes the figure. Nothing calls `plt.show()` or touches global state outside `use_style()`. A year is 8760
points and does not read as a line plot: `window=` zooms in on a few days. Needs matplotlib, the extra
`esmkit[plots]`.
"""

import contextlib
import itertools
from collections.abc import Iterator, Mapping
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from matplotlib.axes import Axes

from .components.results import StorageResult
from .core.component import Bus
from .core.errors import ResultsError
from .core.series import Series
from .core.solution import Solution

#: The same colour for the same thing across figures.
COLORS = {
    "heat": "#c1440e",
    "pv": "#e0a800",
    "grid": "#4a4a4a",
    "battery": "#2e6f9e",
    "secondary": "#8c8c8c",
    "cool": "#4a90a4",
}
#: Colours by the last part of a node's label, the names `esmkit.Building` gives its parts; any other name takes the
#: next fallback colour.
ROLE_COLORS = {
    "import": COLORS["grid"],
    "export": "#6b9a6b",
    "grid": COLORS["grid"],
    "pv": COLORS["pv"],
    "pv_feed": COLORS["pv"],
    "battery": COLORS["battery"],
    "heat_pump": COLORS["heat"],
    "backup_heater": "#8c2d04",
    "thermal_storage": "#e08a4a",
    "heat_supply": COLORS["heat"],
    "thermal_model": COLORS["secondary"],
    "space_heat": COLORS["secondary"],
    "hot_water": "#7fa8c4",
    "electricity_demand": COLORS["secondary"],
}
FALLBACK_COLORS = ("#6a51a3", "#31a354", "#d95f0e", "#756bb1", "#636363")
RC_PARAMS = {
    "figure.figsize": (11, 3.2),
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.fontsize": 8,
    "legend.frameon": False,
}
#: A band thinner than this is not drawn, kW.
VISIBLE_KW = 1e-9


@contextlib.contextmanager
def use_style(**overrides: Any) -> Iterator[None]:
    """Apply the kit's figure defaults (size, grid, spines) for the duration of the block.

    The plot functions colour their own artists, so this affects the figure furniture only.
    """
    rc: dict[Any, Any] = {**RC_PARAMS, **overrides}
    with plt.rc_context(rc):
        yield


def _color(name: str, cycle: Iterator[str] | None = None) -> str:
    role = name.rsplit(".", 1)[-1]
    if role in ROLE_COLORS:
        return ROLE_COLORS[role]
    return next(cycle) if cycle is not None else COLORS["secondary"]


def _legend(ax: Axes, ncol: int = 1) -> Axes:
    """Add the legend with enough headroom that it clears the data."""
    ax.margins(y=0.20)
    ax.legend(loc="upper right", ncol=ncol)
    return ax


def _ax(ax: Axes | None) -> Axes:
    if ax is not None:
        return ax
    _, created = plt.subplots()
    return created


def _window(obj: Any, window: Any) -> Any:
    """Narrow a Series or DataFrame to `window`.

    Accepts an int (the first n steps), a slice of positions, a `(start, end)` pair of dates, or a single partial
    date string such as "2010-01".
    """
    if window is None:
        return obj
    if isinstance(window, int):
        return obj.iloc[:window]
    if isinstance(window, slice) and all(isinstance(bound, int | None) for bound in (window.start, window.stop)):
        return obj.iloc[window]
    if isinstance(window, tuple):
        window = slice(*window)
    return obj.loc[window]


def _stack(ax: Axes, flows: pd.DataFrame) -> None:
    """Supply stacked above zero, demand below; each component labelled once, on the side it first appears."""
    cycle = itertools.cycle(FALLBACK_COLORS)
    colors = {name: _color(name, cycle) for name in flows.columns}
    labelled: set[str] = set()
    for clip in ((0, None), (None, 0)):
        base = np.zeros(len(flows.index))
        for name in flows.columns:
            part = np.clip(flows[name].to_numpy(), *clip)
            if not np.any(np.abs(part) > VISIBLE_KW):
                continue
            label = None if name in labelled else name
            ax.fill_between(
                flows.index, base, base + part, step="post", alpha=0.85, color=colors[name], label=label, linewidth=0
            )
            labelled.add(name)
            base = base + part


def plot_dispatch(  # noqa: PLR0913 - keyword-only display options of a matplotlib-style plot
    solution: Solution,
    bus: Bus,
    *,
    ax: Axes | None = None,
    window: Any = None,
    net: bool = True,
    title: str | None = None,
) -> Axes:
    """Every flow on one bus in kW, stacked: supply above zero, demand below; `net` also draws the net balance, which
    should sit on zero."""
    ax = _ax(ax)
    flows = _window(solution.bus_flows(bus), window)
    _stack(ax, flows)
    if net:
        ax.step(flows.index, flows.sum(axis=1).to_numpy(), where="post", color="black", lw=0.8, ls=":", label="net")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel("kW")
    ax.set_title(title if title is not None else f"Dispatch on '{bus.name}'")
    return _legend(ax, ncol=3)


def plot_storage(
    storages: Mapping[str, StorageResult],
    *,
    ax: Axes | None = None,
    window: Any = None,
    title: str | None = None,
) -> Axes:
    """The content (kWh) of each storage, by name, at the bounds of the steps."""
    if not storages:
        raise ResultsError("No storage to plot")
    ax = _ax(ax)
    cycle = itertools.cycle(FALLBACK_COLORS)
    for name, storage in storages.items():
        shown = _window(storage.content_kwh, window)
        ax.plot(shown.index, shown.to_numpy(), lw=1.3, color=_color(name, cycle), label=name)
    ax.set_ylabel("storage content [kWh]")
    ax.set_title(title if title is not None else "Storage")
    return _legend(ax, ncol=2)


def _shade_expensive(ax: Axes, net: pd.Series, expensive: npt.NDArray[np.bool_], threshold: float) -> None:
    span = max(abs(net.min()), abs(net.max())) or 1.0
    ax.fill_between(
        net.index,
        -span,
        span,
        where=expensive,
        step="post",
        color=COLORS["heat"],
        alpha=0.10,
        linewidth=0,
        label=f"price >= {threshold:.2f}",
    )


def _draw_price(ax: Axes, net: pd.Series, price: pd.Series) -> None:
    twin = ax.twinx()
    twin.step(net.index, price.to_numpy(), where="post", color=COLORS["pv"], lw=0.9, alpha=0.8)
    # The tariff sits in the lower band of the axes, so it reads as context next to the exchange.
    span = (price.max() - price.min()) or 1.0
    twin.set_ylim(price.min() - 0.1 * span, price.max() + 1.5 * span)
    twin.set_ylabel("price [EUR/kWh]")
    twin.grid(visible=False)


def plot_grid_exchange(  # noqa: PLR0913 - keyword-only display options of a matplotlib-style plot
    exchange_kw: Series,
    price: Series | None = None,
    *,
    ax: Axes | None = None,
    window: Any = None,
    price_quantile: float = 0.75,
    show_price: bool = True,
    title: str | None = None,
) -> Axes:
    """The net exchange at the grid connection in kW, import positive, with the tariff (EUR/kWh) behind it.

    Steps at or above `price_quantile` of `price` are shaded, which makes a load shift visible at a glance;
    `show_price` draws the tariff on a secondary axis.
    """
    ax = _ax(ax)
    net = _window(exchange_kw, window)
    tariff = None
    if price is not None:
        # The quantile is taken over the full horizon before either is narrowed.
        threshold = float(price.quantile(price_quantile))
        tariff = _window(price, window)
        _shade_expensive(ax, net, (tariff >= threshold).to_numpy(), threshold)
    ax.step(net.index, net.to_numpy(), where="post", color=COLORS["grid"], lw=1.2, label="net exchange")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel("kW (import > 0)")
    ax.set_title(title if title is not None else "Grid exchange")
    _legend(ax, ncol=2)
    if tariff is not None and show_price:
        _draw_price(ax, net, tariff)
    return ax


def plot_price_response(
    exchange_kw: Series,
    price: Series,
    *,
    ax: Axes | None = None,
    bins: int = 5,
    title: str | None = None,
) -> Axes:
    """The mean import power (kW) per price bin (EUR/kWh): did the tariff move the load?

    Mean power rather than energy, because bins hold different numbers of steps: a flat chart means the tariff
    changed nothing, a downward slope that the building buys when it is cheap. The step count per bin is annotated,
    so a bin resting on few steps is not over-read.
    """
    ax = _ax(ax)
    imported = np.clip(exchange_kw.to_numpy(dtype=np.float64), 0, None)
    prices = price.to_numpy(dtype=np.float64)
    edges = np.linspace(prices.min(), prices.max(), bins + 1)
    # The top edge is inclusive, or the most expensive step drops out.
    which = np.clip(np.digitize(prices, edges) - 1, 0, bins - 1)
    counts = [int((which == b).sum()) for b in range(bins)]
    means = [imported[which == b].mean() if counts[b] else 0.0 for b in range(bins)]
    positions = np.arange(bins)
    ax.bar(positions, means, color=COLORS["grid"], alpha=0.85, width=0.7)
    for position, mean, count in zip(positions, means, counts, strict=True):
        ax.annotate(f"{count} h", (position, mean), ha="center", va="bottom", fontsize=7, color=COLORS["secondary"])
    ax.set_xticks(positions)
    ax.set_xticklabels([f"{edges[b]:.2f}\n{edges[b + 1]:.2f}" for b in range(bins)], fontsize=7)
    ax.set_xlabel("price bin [EUR/kWh]")
    ax.set_ylabel("mean import [kW]")
    ax.set_title(title if title is not None else "Price response")
    return ax
