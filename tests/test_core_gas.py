"""Gas models: tabulated and real gases, and the gas temperature."""

import numpy as np
import pytest

from openairbearing import core, study
from openairbearing.core import cases
from openairbearing.core import gas as gases

POROUS = core.Porous(kappa=1.5e-15, hp=4e-3)
PS = 0.6e6


def _pad(gas):
    film = core.circular_pad(18.5e-3, porous=POROUS, ps=PS, gas=gas)
    return core.solve_static(film, [5e-6, 0.0, 0.0])


def test_a_table_of_ideal_gas_data_is_the_ideal_gas():
    p = np.geomspace(2e3, 2e6, 200)
    table = gases.TabulatedGas("air", 293.15, p, core.AIR.rho(p), core.AIR.mu(p))
    q = np.array([1e3, 5e4, 101325.0, 3e5, 6e5])  # the first is below the table
    for function in ("rho", "drho_dp", "phi", "dphi_dp", "d2phi_dp2"):
        # 1e-10: splines through data that is linear or quadratic in p.
        np.testing.assert_allclose(
            getattr(table, function)(q), getattr(core.AIR, function)(q), rtol=1e-10
        )
    np.testing.assert_allclose(table.p_from_phi(core.AIR.phi(q)), q, rtol=1e-10)
    ideal, tabulated = _pad(core.AIR), _pad(table)
    assert tabulated.force("h") == pytest.approx(ideal.force("h"), rel=1e-9)
    assert tabulated.flow_supply == pytest.approx(ideal.flow_supply, rel=1e-9)
    with pytest.raises(ValueError, match="increasing pressures"):
        gases.TabulatedGas("bad", 293.15, p[::-1], core.AIR.rho(p), core.AIR.mu(p))


def test_presets_need_no_property_library_and_unknown_gases_are_named():
    assert gases.gas_at("air") is core.AIR
    assert gases.gas_at("hydrogen", 293.15) is core.HYDROGEN
    with pytest.raises(ValueError, match="Unknown gas"):
        gases.gas_at("steam")


def test_presets_agree_with_the_property_library():
    pytest.importorskip("CoolProp")
    for name, preset in gases.PRESETS.items():
        library = gases.ideal_gas(name, 293.15)
        # 1 %: the presets are rounded handbook values.
        assert preset.mu0 == pytest.approx(library.mu0, rel=0.01), name
        assert preset.R == pytest.approx(library.R, rel=1e-3), name


def test_warmer_gas_is_more_viscous_and_passes_less_mass():
    pytest.importorskip("CoolProp")
    cold, hot = gases.ideal_gas("air", 293.15), gases.ideal_gas("air", 353.15)
    assert hot.mu0 > 1.1 * cold.mu0
    a, b = _pad(cold), _pad(hot)
    # Without sliding the pressure field does not depend on the gas.
    assert b.force("h") == pytest.approx(a.force("h"), rel=1e-9)
    # Mass flow goes as 1 / (mu T) for an ideal gas. 1e-6: same pressure field.
    expected = cold.mu0 * cold.T / (hot.mu0 * hot.T)
    assert b.flow_supply / a.flow_supply == pytest.approx(expected, rel=1e-6)


def test_real_gas_is_a_small_correction_for_air_and_a_larger_one_for_co2():
    pytest.importorskip("CoolProp")
    changes = {}
    for name in ("air", "carbon dioxide"):
        ideal = _pad(gases.ideal_gas(name, 293.15))
        real = _pad(gases.real_gas(name, 293.15, p_max=1e6))
        assert abs(real.mass_imbalance) < 1e-9
        changes[name] = real.flow_supply / ideal.flow_supply - 1.0
    # Air at 6 bar is within 0.3 % of ideal; CO2 is denser than ideal by
    # about 3 % at the supply pressure, so more mass passes.
    assert abs(changes["air"]) < 3e-3
    assert 0.01 < changes["carbon dioxide"] < 0.04


def test_gas_temperature_and_real_gas_are_case_fields_that_can_be_swept():
    pytest.importorskip("CoolProp")
    case = cases.case_from_dict(
        {"kind": "circular_pad", "gas": "nitrogen", "temperature": 320.0}
    )
    film = case.film()
    assert film.gas.T == 320.0 and film.gas.name == "nitrogen"
    assert isinstance(
        cases.set_path(case, "real_gas", True).film().gas, gases.TabulatedGas
    )
    result = study.run(
        {
            "cases": [{"name": "pad", "case": {"kind": "circular_pad"}}],
            "sweep": [{"path": "temperature", "values": [280.0, 320.0, 360.0]}],
        }
    )
    flow = result["cases"][0]["outputs"]["flow_supply"]["values"]
    assert flow[0] > flow[1] > flow[2]
    with pytest.raises(ValueError, match="Gas temperature must be at most"):
        cases.case_from_dict({"kind": "circular_pad", "temperature": 2000.0})
