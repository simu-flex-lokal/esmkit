"""The SystemSpec contract: serialisation and versioning, "@key" input references, and the validation that runs
before anything is built."""

import numpy as np
import pandas as pd
import pytest

from esmkit import (
    SpecError,
    SystemSpec,
    build_system,
    capacity_params,
    check_inputs,
    required_inputs,
    resolve_profile,
    validate,
)
from esmkit.core.spec import SPEC_VERSION


def elec_spec(**demand):
    spec = SystemSpec()
    spec.add_bus("elec", carrier="electricity")
    spec.add_component("grid", "grid", bus="elec", import_price=0.3)
    spec.add_component("demand", "demand", bus="elec", **(demand or {"profile": 1.0}))
    return spec


def hours(n=24):
    return pd.date_range("2010-01-01", periods=n, freq="h")


def test_spec_round_trip():
    spec = elec_spec(profile="@elecLoad")
    restored = SystemSpec.from_json(spec.to_json())
    assert restored.to_dict() == spec.to_dict()


def test_spec_carries_its_schema_version():
    assert SystemSpec().to_dict()["version"] == SPEC_VERSION

    with pytest.raises(SpecError, match="version '99'"):
        SystemSpec.from_dict({"version": "99", "buses": {}, "components": {}})


def test_spec_rejects_duplicates():
    spec = SystemSpec()
    spec.add_bus("elec")
    with pytest.raises(SpecError, match="Duplicate bus"):
        spec.add_bus("elec")
    spec.add_component("grid", "grid", bus="elec")
    with pytest.raises(SpecError, match="Duplicate component"):
        spec.add_component("grid", "grid", bus="elec")


def test_spec_copy_is_deep():
    spec = elec_spec()
    clone = spec.copy()
    clone.components["grid"]["import_price"] = 9.9
    assert spec.components["grid"]["import_price"] == 0.3


def test_capacity_params_offers_two_forms():
    assert capacity_params(8.0) == {"capacity": 8.0}
    invest = {"capex_per_unit": 1200.0, "lifetime": 25.0}
    assert capacity_params(invest) == invest
    assert capacity_params(invest) is not invest


def test_profile_reference_resolution():
    inputs = {"load": pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])}
    values = resolve_profile("@load", inputs, 5, "test")
    assert isinstance(values, np.ndarray)
    assert values.tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_scalars_pass_through():
    assert resolve_profile(0.35, {}, 24, "test") == 0.35


def test_profile_errors_are_specific():
    inputs = {"load": pd.Series([1.0, 2.0])}
    with pytest.raises(SpecError, match="missing"):
        resolve_profile("@missing", inputs, 5, "test")
    with pytest.raises(SpecError, match="has 2 values, expected 5"):
        resolve_profile("@load", inputs, 5, "test")
    with pytest.raises(SpecError, match="must be an input reference"):
        resolve_profile("elecLoad", inputs, 5, "test")


def test_required_inputs_is_the_contract():
    spec = SystemSpec()
    spec.add_bus("elec")
    spec.add_component("grid", "grid", bus="elec", import_price="@price")
    spec.add_component("demand", "demand", bus="elec", profile="@load")
    spec.add_component("pv", "pv", bus="elec", specific_yield=0.4, capacity=5.0)

    assert required_inputs(spec) == ["load", "price"]
    assert required_inputs(SystemSpec()) == []


def test_validate_reports_every_problem_at_once():
    spec = SystemSpec()
    spec.add_bus("elec")
    spec.add_component("thing", "wind_turbine", bus="elec")
    spec.add_component("grid", "grid", bus="heat", import_price=0.3)
    spec.add_component("demand", "demand", bus="elec", profil=1.0)

    with pytest.raises(SpecError) as excinfo:
        validate(spec)
    message = str(excinfo.value)
    assert "unknown type 'wind_turbine'" in message
    assert "undeclared bus 'heat'" in message
    assert "component 'demand' of type 'demand' has unknown parameters: profil" in message


def test_validate_finds_suffixed_bus_parameters():
    spec = SystemSpec()
    spec.add_bus("heat")
    spec.add_component("hp", "heat_pump", bus_in="elec", bus_out="heat", cop=3.0)

    with pytest.raises(SpecError, match="undeclared bus 'elec'"):
        validate(spec)


def test_unknown_component_type_lists_alternatives():
    spec = SystemSpec()
    spec.add_bus("elec")
    spec.add_component("thing", "wind_turbine", bus="elec")
    with pytest.raises(SpecError, match="available: battery"):
        build_system(spec, {}, hours())


def test_missing_bus_parameter_is_rejected():
    spec = SystemSpec()
    spec.add_bus("elec")
    spec.add_component("grid", "grid", import_price=0.3)
    with pytest.raises(SpecError, match="needs a 'bus'"):
        build_system(spec, {}, hours())


def test_check_inputs_names_what_is_missing():
    spec = elec_spec(profile="@load")

    with pytest.raises(SpecError, match="missing: load"):
        check_inputs(spec, {}, 24)
    with pytest.raises(SpecError, match="missing: load"):
        check_inputs(spec, {"load": None}, 24)
    with pytest.raises(SpecError, match=r"load \(10 of 24\)"):
        check_inputs(spec, {"load": np.ones(10)}, 24)

    check_inputs(spec, {"load": np.ones(24)}, 24)
    check_inputs(spec, {"load": 1.5}, 24)


def test_build_system_checks_inputs_before_building():
    spec = elec_spec(profile="@load")
    with pytest.raises(SpecError, match="load"):
        build_system(spec, {}, hours())


def test_missing_and_misshapen_inputs_are_reported_together():
    spec = elec_spec(profile="@load")
    spec.components["grid"]["import_price"] = "@price"
    with pytest.raises(SpecError, match=r"missing: price; inputs with the wrong number of steps: load \(3 of 24\)"):
        check_inputs(spec, {"load": np.ones(3)}, 24)


def test_a_misspelt_parameter_stops_the_build():
    spec = elec_spec(profile=1.0)
    spec.components["grid"]["import_prize"] = 0.4
    with pytest.raises(SpecError, match="unknown parameters: import_prize"):
        build_system(spec, {}, hours())


@pytest.mark.parametrize(
    ("component", "message"),
    [
        ({"type": "thermal_storage", "standby_loss_kW": 0.1, "fixed_losses_absolute": 0.1}, "gives both"),
        ({"type": "battery", "capacity": 5.0, "capex_per_unit": 500.0, "lifetime": 15}, "both a fixed 'capacity'"),
        ({"type": "battery", "capex_per_unit": 500.0}, "no 'lifetime'"),
    ],
    ids=["two losses", "fixed and invested", "no lifetime"],
)
def test_contradicting_parameters_are_refused(component, message):
    spec = elec_spec()
    spec.components["store"] = {"bus_in": "elec", "bus_out": "elec"} | component
    with pytest.raises(SpecError, match=message):
        build_system(spec, {}, hours())


def test_scalars_and_index_like_series_resolve():
    assert resolve_profile(1, {}, 3, "test") == 1.0
    np.testing.assert_array_equal(resolve_profile(pd.Index([1, 2, 3]), {}, 3, "test"), [1.0, 2.0, 3.0])
