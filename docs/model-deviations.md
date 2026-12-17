# Known deviations of the 5R1C thermal model

`esmkit/thermal/block.py` implements the 5R1C reduced-order model of
DIN EN ISO 13790 as formulated by Schuetz et al. 2017 (*Optimal design of energy
conversion units and envelopes for residential building retrofits using a
comprehensive MILP model*, Applied Energy 185, Eqs. 20-22) and extended by
Kotzur 2018 (dissertation, Sec. 3.2.2, Eqs. 3.1-3.2): the building as one thermal
zone of three nodes, air, inner surface and mass.

Some node balances still do **not** match those references. What is listed below
is what remains after the envelope wiring was corrected on 2026-09-09.

## Removed on 2026-09-09: windows and ventilation on the mass node

Until then, `air_node_balance` drove ventilation from `T_m` instead of `T_air`
(against Schuetz Eq. 22) and `surface_node_balance` drove window transmission
from `T_m` instead of `T_s` (against Eq. 21). Both referenced the loss to the
coldest indoor node while heating, so both understated the driving temperature
difference and with it the heat demand - by 11.0 kWh/m2a on the
reference building, 5.6 % of the old figure (198.111 to 209.143 kWh/m2a).

They had been carried deliberately, for parity with the pre-migration tsib
implementation, and were kept because the lower figure sat closer to the TABULA
benchmark. That argument does not hold: the TABULA comparison is confounded by
larger, uncontrolled differences - TABULA adds a thermal-bridging surcharge of
0.1 W/m2K that tsib omits (worth about 21 kWh/m2a), applies a temperature
reduction factor of 0.8385 that the LP does not (about 40 kWh/m2a), and has no
counterpart to the constant longwave radiation term in `tsib.envelope.gains`
(about 19 kWh/m2a over the heating season). A benchmark that is uncalibrated at
three larger points cannot arbitrate an 11 kWh/m2a question.

The figures were measured on the TABULA reference building whose inputs are in
`docs/data/` (DE.N.SFH.06.Gen.ReEx.001.001, 173.25 m2).

## 1. The surface gain is spent twice, and there is no air-node gain

*Code*: without an air gain (`ThermalGains.air_kw`), the right-hand side of
`air_node_balance` is the surface gain `- Q_cool + Q_heat` - the very same series
that already appears on the right-hand side of `surface_node_balance`.
*Reference*: Schuetz Eq. (22) has `phi_ia + phi_HC`, where `phi_ia = 0.5 * phi_int`
(Eq. 14) is a separate quantity from the surface gain `phi_st` (Eq. 19).
*Consequence*: the surface gain is credited at both nodes, and the convective
share of the internal gains is not modelled in its own right unless an air gain
is supplied. The air node is over-supplied with gains, which lowers the computed
heating load.

## 2. The comfort band bounds the air temperature

*Code*: the floor and ceiling of the band (`ComfortBand`, `ComfortSeries`)
constrain `T_air`.
*Reference*: this one follows the papers - Schuetz Eq. (26) and Kotzur
Eqs. (3.1)-(3.2) bound `theta_air` too. It is ISO 13790 itself that defines the
set point on the *operative* temperature, roughly `0.3 * T_air + 0.7 * T_s`.
*Consequence*: the radiant half of perceived comfort is ignored. In winter the
surfaces sit below the air, so an air-temperature band is the looser constraint
and the heating load comes out slightly lower than an operative band would give.

## 3. Cooling is free by default

*Code*: with the default `Cooling()`, cooling is `Q_cool`, a non-negative
variable at a price of 0 EUR/kWh, so it appears in no cost term.
`Cooling(price_eur_per_kwh=...)` prices each kWh of heat removed; `NoCooling()`
fixes it to zero, and its `penalty_eur_per_kh` prices the band breach that then
follows (none: the ceiling stays hard).
*Reference*: Schuetz models no cooling system at all and deliberately omits the
upper temperature bound (Sec. 2.3.5). Kotzur adds the upper bound (Eq. 3.2),
reads the resulting cooling load off it, but never prices it either - and notes
that the 5R1C model overestimates cooling demand against VDI 6007 (p. 33).
*Consequence*: summer overheating is relieved at zero cost, so the reported
cooling load is an unpriced upper bound and the building never trades summer
comfort against anything else in the system. Give cooling a price whenever it
should compete for money. A cooling device with a capacity of its own is not
modelled.

## 4. The mass balance steps forward, not backward

*Code*: `mass_node_balance` evaluates every conductance and gain term at step `t`
and sets them against `C_m * (T_m[t+1] - T_m[t]) / dt`, with `C_m` the heat
capacity `heat_capacity_kwh_per_k`.
*Reference*: Schuetz Sec. 2.3.5 approximates `C_m * d(theta_m)/dt` as
`C_m * (theta_m,t - theta_m,t-1) / dt`, a backward difference taken at the same
instant the balance is written.
*Consequence*: an explicit rather than an implicit Euler step. Annual sums are
barely affected; hourly traces are shifted by one step against a backward-Euler
implementation of the same equations.

## Extension: a comfort setpoint met on average

Not a deviation from the references but an addition neither has. Given a
`ComfortMean` (a setpoint and window ids), `comfort_mean` requires, for every
window id,

    sum_t dt * (T_air - comfort_violation) >= sum_t dt * comfort_setpoint

over the steps that carry that id and a finite setpoint, on top of the band.
*Why*: with the band alone the floor is the baseline. Every shift of heat has
to go above it, which raises the mean air temperature and costs heat. Summing
the three node balances over a cyclic horizon cancels the storage term, so
the total heat depends only on the mean air temperature. Once the mean is
fixed, shifting heat around the setpoint costs no extra heat.
*Consequences*: the mean treats 1 K too cold as fully compensated by 1 K too
warm later in the same window, which is an assumption about comfort, not
physics. The LP uses it to the full and drives the air temperature from one
bound to the other. Under a flat price and a constant COP every trajectory
with the right mean costs the same, so the trajectory the solver returns is
arbitrary. Which hours may compensate each other is the caller's choice via
the window ids. With one window per calendar day, warm night hours pay for
cold evening hours whenever nights are cheap. Subtracting `comfort_violation`
caps the credit at the ceiling, so overheating above the band cannot pay for
hours below the setpoint.

## Boundary condition on `T_m`

Not a deviation, but easy to trip over: at the last step `mass_rule` balances
back around to step 0, so `T_m` closes cyclically over the horizon. Passing
`initial_mass_temperature_c` drops that wrap-around and pins the first step instead, turning
the horizon open. Neither paper specifies this; a short horizon solved cyclically
will disagree with the same horizon solved from a fixed start.

## Before changing any of this

`test/test_thermal.py` checks the model against references with the same node
structure, computed by hand: the steady state of the 5R1C network and the energy
balance over a cyclic horizon, which counts the surface gain twice as item 1
says. A change to one of the balances fails them until the hand reference is
changed with it, so a deliberate change shows up as a change to both. The TABULA
figure cannot arbitrate between formulations - see the section above.
