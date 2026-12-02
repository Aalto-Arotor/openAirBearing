"""Normalisation schemes: each against a number worked out by hand.

The numbers are chosen so that the arithmetic is exact in decimal; the
derivation of each is in the comment beside it. Where a test compares
floats, the tolerance is pytest.approx's default relative 1e-6, far wider
than the rounding of these few operations (about 1e-16) and far narrower
than any mistake in a formula.
"""

import matplotlib

matplotlib.use("Agg")

import math

import matplotlib.pyplot as plt
import numpy as np
import pytest

from openairbearing import core, normalise, plots, study

PS, PA, AREA = 0.6e6, 0.1e6, 1e-3  # ps − pa = 0.5e6 Pa, so (ps − pa)·A = 500 N


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_load_schemes():
    # 100 N / (0.5e6 Pa · 1e-3 m²) = 100 / 500 = 0.2
    w = normalise.load_over_gauge_supply(100.0, ps=PS, pa=PA, area=AREA)
    assert w.values == pytest.approx(0.2)
    assert w.label == "W/((ps − pa)·A)"
    # 250 N / (0.5e6 Pa · 1e-3 m²) = 0.5, with ps absolute
    w = normalise.load_over_supply(250.0, ps=0.5e6, area=AREA)
    assert w.values == pytest.approx(0.5) and w.label == "W/(ps·A)"
    # 25 N / (1e5 Pa · 1e-3 m²) = 25 / 100 = 0.25
    w = normalise.load_over_ambient(25.0, pa=1e5, area=AREA)
    assert w.values == pytest.approx(0.25) and w.label == "W/(pa·A)"
    # an array stays an array, None becomes NaN: [50, 100, None] / 500
    w = normalise.load_over_gauge_supply([50.0, 100.0, None], ps=PS, pa=PA, area=AREA)
    assert w.values == pytest.approx([0.1, 0.2, np.nan], nan_ok=True)


def test_moment_and_pressure():
    # 1.5 N·m / (0.5e6 Pa · 2e-3 m² · 0.05 m) = 1.5 / 50 = 0.03
    m = normalise.moment_over_gauge_supply(1.5, ps=PS, pa=PA, area=2e-3, length=0.05)
    assert m.values == pytest.approx(0.03) and m.label == "M/((ps − pa)·A·L)"
    # (p − 0.1e6)/0.5e6 at p = 0.1, 0.35 and 0.6 MPa: 0, 0.25/0.5, 1
    p = normalise.pressure_over_gauge_supply([0.1e6, 0.35e6, 0.6e6], ps=PS, pa=PA)
    assert p.values == pytest.approx([0.0, 0.5, 1.0])
    assert p.label == "(p − pa)/(ps − pa)"


def test_stiffness_schemes_and_the_names_in_the_labels():
    # 2e7 N/m · 5e-6 m = 100 N, / 500 N = 0.2
    k = normalise.stiffness_over_gauge_supply(2e7, gap=5e-6, ps=PS, pa=PA, area=AREA)
    assert k.values == pytest.approx(0.2) and k.label == "k·h/((ps − pa)·A)"
    # one gap per point: 2e7 · 5e-6 and 4e7 · 2.5e-6 are both 100 N
    k = normalise.stiffness_over_gauge_supply(
        [2e7, 4e7], gap=[5e-6, 2.5e-6], ps=PS, pa=PA, area=AREA, gap_name="c"
    )
    assert k.values == pytest.approx([0.2, 0.2]) and k.label == "k·c/((ps − pa)·A)"
    # 100 N / (1e5 Pa · 1e-3 m²) = 1
    k = normalise.stiffness_over_ambient(2e7, gap=5e-6, pa=1e5, area=AREA)
    assert k.values == pytest.approx(1.0) and k.label == "k·h/(pa·A)"
    # the symbols of gap and area name what was divided by
    w = normalise.load_over_gauge_supply(1.0, ps=PS, pa=PA, area=AREA, area_name="π·R²")
    assert w.label == "W/((ps − pa)·π·R²)"
    m = normalise.moment_over_gauge_supply(
        1.0, ps=PS, pa=PA, area=AREA, length=0.05, area_name="D·L"
    )
    assert m.label == "M/((ps − pa)·D·L·L)"


def test_flow_scheme():
    # 3e-5 / 6e-5 = 0.5, in whatever unit both are given
    q = normalise.flow_over_free_flow(3e-5, free_flow=6e-5)
    assert q.values == pytest.approx(0.5) and q.label == "Q/Q_free"


def test_feeding_parameter_and_its_inverse():
    # 12 · (0.02 m)² · 1e-14 m² = 12 · 4e-4 · 1e-14 = 4.8e-17 m⁴;
    # hp·h³ = 5e-3 m · (1e-5 m)³ = 5e-18 m⁴; 4.8e-17 / 5e-18 = 9.6
    lam = normalise.feeding_parameter(1e-5, kappa=1e-14, hp=5e-3, radius=0.02)
    assert lam.values == pytest.approx(9.6) and lam.label == "Λ = 12·κ·R²/(hp·h³)"
    h = normalise.gap_of_feeding_parameter([9.6, 9.6 / 8.0], kappa=1e-14, hp=5e-3,
                                           radius=0.02)  # fmt: skip
    # Λ goes as 1/h³: an eighth of it is twice the gap
    assert h == pytest.approx([1e-5, 2e-5])


def test_gap_over_conductance_gap():
    # 12 · 2e-14 m² · (1/30) m = 8e-15 m³, whose cube root is 2e-5 m;
    # 1e-5 m / 2e-5 m = 0.5
    r = normalise.gap_over_conductance_gap(1e-5, kappa=2e-14, hp=1.0 / 30.0)
    assert r.values == pytest.approx(0.5) and r.label == "h/(12·κ·hp)^(1/3)"


@pytest.mark.parametrize("bad", [None, 0.0, -1e-3, np.nan, np.inf, [1e-3, 0.0]])
def test_a_reference_quantity_missing_or_not_positive_is_refused(bad):
    with pytest.raises(ValueError, match="area"):
        normalise.load_over_gauge_supply(1.0, ps=PS, pa=PA, area=bad)
    with pytest.raises(ValueError, match="^h "):
        normalise.stiffness_over_gauge_supply(1.0, gap=bad, ps=PS, pa=PA, area=AREA)
    with pytest.raises(ValueError, match="free_flow"):
        normalise.flow_over_free_flow(1.0, free_flow=bad)
    with pytest.raises(ValueError, match="kappa"):
        normalise.feeding_parameter(1e-5, kappa=bad, hp=5e-3, radius=0.02)


@pytest.mark.parametrize("ps, pa", [(PA, PA), (PA, PS)])
def test_supply_not_above_ambient_is_refused(ps, pa):
    with pytest.raises(ValueError, match="ps must be above pa"):
        normalise.load_over_gauge_supply(1.0, ps=ps, pa=pa, area=AREA)
    with pytest.raises(ValueError, match="ps must be above pa"):
        normalise.pressure_over_gauge_supply(1.0, ps=ps, pa=pa)


def test_reference_quantities_of_a_case():
    # π · (0.02 m)² = 4e-4 π m², from a case document or a case
    pad = {"kind": "circular_pad", "radius": 0.02}
    assert normalise.circular_pad_area(pad) == pytest.approx(4e-4 * math.pi)
    assert normalise.circular_pad_area(core.cases.case_from_dict(dict(pad))) == (
        pytest.approx(4e-4 * math.pi)
    )
    assert pad == {"kind": "circular_pad", "radius": 0.02}  # left as it was
    # π · ((0.02 m)² − (0.01 m)²) = 3e-4 π m²
    ring = {"kind": "annular_pad", "r_in": 0.01, "r_out": 0.02}
    assert normalise.annular_pad_area(ring) == pytest.approx(3e-4 * math.pi)
    # L·D = 0.04 m · 2 · 0.02 m = 1.6e-3 m²
    bore = {"kind": "journal", "radius": 0.02, "length": 0.04}
    assert normalise.journal_projected_area(bore) == pytest.approx(1.6e-3)
    with pytest.raises(ValueError, match="circular pad"):
        normalise.circular_pad_area(bore)
    with pytest.raises(ValueError, match="journal_pads"):
        normalise.journal_projected_area({"kind": "journal_pads"})

    kappa, hp = normalise.uniform_restrictor(
        {"kind": "circular_pad", "porous": {"kappa": 2e-15, "hp": 3e-3}}
    )
    assert (kappa, hp) == (2e-15, 3e-3)
    varying = core.cases.CircularPad(
        porous=core.Porous(kappa=lambda x: 1e-15 + 0.0 * x[0], hp=3e-3)
    )
    with pytest.raises(ValueError, match="varies over the face"):
        normalise.uniform_restrictor(varying)


@pytest.fixture(scope="module")
def two_pads():
    """The same small pad at two supply pressures, over two film thicknesses."""
    pad = {"kind": "circular_pad", "mesh_refinements": 2}
    return study.run(
        {
            "cases": [
                {"name": "A", "case": pad},
                {"name": "B", "case": {**pad, "ps": 0.4e6}},
            ],
            "sweep": [{"path": "position.h", "values": [5e-6, 1e-5]}],
        }
    )


def test_plot_output_draws_a_scheme_with_its_label(two_pads):
    case = core.cases.CircularPad()
    area = normalise.circular_pad_area(case)
    kappa, hp = normalise.uniform_restrictor(case)
    h = np.array([5e-6, 1e-5])
    ax = plots.plot_output(
        two_pads, "force.h", cases=["A"],
        normalise=lambda w, at: normalise.load_over_gauge_supply(
            w, ps=case.ps, pa=case.pa, area=area),
        x_normalise=lambda x, at: normalise.feeding_parameter(
            x, kappa=kappa, hp=hp, radius=case.radius),
    )  # fmt: skip
    (line,) = ax.get_lines()
    load = np.array(two_pads["cases"][0]["outputs"]["force.h"]["values"])
    # the drawn values are the result's SI values through the formulas
    assert line.get_ydata() == pytest.approx(load / ((case.ps - case.pa) * area))
    assert line.get_xdata() == pytest.approx(12 * case.radius**2 * kappa / (hp * h**3))
    assert ax.get_ylabel() == "W/((ps − pa)·A) [-]"
    assert ax.get_xlabel() == "Λ = 12·κ·R²/(hp·h³) [-]"

    # per case, with its own supply pressure; sign is applied before the scheme
    per_case = {
        name: (lambda w, at, ps=ps: normalise.load_over_gauge_supply(
            w, ps=ps, pa=case.pa, area=area))
        for name, ps in (("A", case.ps), ("B", 0.4e6))
    }  # fmt: skip
    ax = plots.plot_output(two_pads, "force.h", sign=-1.0, normalise=per_case)
    b = np.array(two_pads["cases"][1]["outputs"]["force.h"]["values"])
    assert ax.get_lines()[1].get_ydata() == pytest.approx(
        -b / ((0.4e6 - case.pa) * area)
    )
    assert ax.get_xlabel() == "Film thickness [µm]"  # x left in display units
    with pytest.raises(ValueError, match="No normalisation is given for case 'B'"):
        plots.plot_output(two_pads, "force.h", normalise={"A": per_case["A"]})

    # schemes that label the same axis differently cannot share it
    names = {"A": "π·R²", "B": "A"}
    differing = {
        name: (lambda w, at, n=n: normalise.load_over_gauge_supply(
            w, ps=0.4e6, pa=case.pa, area=area, area_name=n))
        for name, n in names.items()
    }  # fmt: skip
    with pytest.raises(ValueError, match="different labels for the vertical axis"):
        plots.plot_output(two_pads, "force.h", normalise=differing)


H3 = [4e-6, 6e-6, 8e-6]  # m
PS3 = [0.4e6, 0.5e6, 0.6e6]  # Pa, as many as the gaps: a transposed axis would fit


@pytest.fixture(scope="module")
def gap_by_supply():
    """A sweep of two quantities, both references of the scheme drawn."""
    return study.run(
        {
            "cases": [{"name": "A", "case": {"kind": "circular_pad",
                                             "mesh_refinements": 2}}],
            "sweep": [{"path": "position.h", "values": H3},
                      {"path": "ps", "values": PS3}],
        }
    )  # fmt: skip


@pytest.mark.parametrize("x_axis", [0, 1])
def test_plot_output_takes_swept_references_point_by_point(gap_by_supply, x_axis):
    """Each line gets the gap and the supply pressure of its own points."""
    pa = core.cases.CircularPad().pa
    area = normalise.circular_pad_area(core.cases.CircularPad())
    # the force stands in for a stiffness: the plot only does arithmetic on it
    ax = plots.plot_output(
        gap_by_supply, "force.h", x_axis=x_axis,
        normalise=lambda k, at: normalise.stiffness_over_gauge_supply(
            k, gap=at["position.h"], ps=at["ps"], pa=pa, area=area),
        x_normalise=lambda x, at: normalise.pressure_over_gauge_supply(
            at["ps"], ps=at["ps"] + 1e5, pa=pa),
    )  # fmt: skip
    k = np.array(gap_by_supply["cases"][0]["outputs"]["force.h"]["values"])
    assert k.shape == (3, 3)  # rows follow h, columns ps
    lines = ax.get_lines()
    assert len(lines) == 3
    for n, line in enumerate(lines):
        # line n holds ps[n] over h (x_axis 0) or h[n] over ps (x_axis 1);
        # point m of it is k[i, j]·h[i]/((ps[j] − pa)·A), worked out entry
        # by entry, and its x is (ps[j] − pa)/(ps[j] + 1e5 − pa)
        expected, x = [], []
        for m in range(3):
            i, j = (m, n) if x_axis == 0 else (n, m)
            expected.append(k[i, j] * H3[i] / ((PS3[j] - pa) * area))
            x.append((PS3[j] - pa) / (PS3[j] + 1e5 - pa))
        assert line.get_ydata() == pytest.approx(expected)
        assert line.get_xdata() == pytest.approx(x)
    assert ax.get_ylabel() == "k·h/((ps − pa)·A) [-]"
    assert ax.get_xlabel() == "(p − pa)/(ps − pa) [-]"


def test_plot_output_without_a_scheme_is_unchanged(two_pads):
    ax = plots.plot_output(two_pads, "force.h", cases=["A"])
    load = np.array(two_pads["cases"][0]["outputs"]["force.h"]["values"])
    assert ax.get_lines()[0].get_ydata() == pytest.approx(load)
    assert ax.get_lines()[0].get_xdata() == pytest.approx([5.0, 10.0])
    assert ax.get_ylabel() == "Film force h [N]"
    assert ax.get_xlabel() == "Film thickness [µm]"
