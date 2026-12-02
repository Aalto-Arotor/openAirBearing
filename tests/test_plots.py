"""Plots of core results: the drawn numbers are the solved ones, in display units."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from openairbearing import core, display, plots, study
from openairbearing.core import reference

RADIUS = 18.5e-3
GAP = 5e-6
POROUS = core.Porous(kappa=1.5e-15, hp=4e-3)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def state():
    film = core.circular_pad(RADIUS, porous=POROUS, ps=0.5e6)
    return core.solve_static(film, [GAP, 0.0, 0.0])


def test_display_units():
    shown = display.shown([1e6, None], "N/m")
    assert shown == pytest.approx([1.0, np.nan], nan_ok=True)
    assert display.label("Stiffness", "N/m") == "Stiffness [N/µm]"
    assert display.label("x", "m", coordinate=True) == "x [mm]"
    assert display.shown(np.pi, "rad", coordinate=True) == pytest.approx(180.0)
    # a unit without an entry is shown as it is
    assert display.label("Load", "N") == "Load [N]"
    assert display.shown(3.0, "N") == 3.0
    assert display.dof_units("h") == ("m", "N")
    assert display.dof_units("rx") == ("rad", "N·m")


def test_field_of_a_state(state):
    ax = plots.plot_field(state, gauge=True)
    image = ax.collections[-1]
    shown = image.get_array()
    gauge = (state.p - state.film.pa) * 1e-6
    assert shown.max() == pytest.approx(gauge.max(), rel=1e-6)
    assert shown.min() == pytest.approx(0.0, abs=1e-9)
    assert image.get_cmap().name == "jet"
    assert ax.get_xlabel() == "x [mm]" and ax.get_ylabel() == "y [mm]"
    assert ax.get_aspect() == 1.0
    assert ax.figure.axes[-1].get_ylabel() == "Gauge pressure [MPa]"

    ax = plots.plot_field(state, "h", colorbar=False, cmap="viridis")
    assert len(ax.figure.axes) == 1
    assert np.asarray(ax.collections[-1].get_array()) == pytest.approx(GAP * 1e6)
    assert ax.collections[-1].get_cmap().name == "viridis"
    with pytest.raises(ValueError, match='"p" or "h"'):
        plots.plot_field(state, "q")


def test_state_and_document_draw_the_same_field(state):
    doc = study.field(
        {"kind": "circular_pad", "radius": RADIUS, "ps": 0.5e6, "porous": {
            "kappa": POROUS.kappa, "hp": POROUS.hp}},
        {"h": GAP},
    )  # fmt: skip
    from_doc = plots.plot_profile(doc, gauge=True).lines[0].get_ydata()
    from_state = plots.plot_profile(state, gauge=True).lines[0].get_ydata()
    assert np.nanmax(from_doc) == pytest.approx(np.nanmax(from_state), rel=1e-3)


def test_profile_follows_the_closed_form(state):
    ax = plots.plot_profile(state, gauge=True, color="k")
    (line,) = ax.lines
    x, p = line.get_data()
    assert line.get_color() == "k"
    assert ax.get_xlabel() == "x [mm]" and ax.get_ylabel() == "Gauge pressure [MPa]"
    assert x[0] == pytest.approx(-RADIUS * 1e3) and x[-1] == pytest.approx(RADIUS * 1e3)
    exact = reference.circular_pad(RADIUS, GAP, porous=POROUS, ps=0.5e6)
    expected = np.interp(np.abs(x), exact.x * 1e3, (exact.p - state.film.pa) * 1e-6)
    assert np.nanmax(np.abs(p - expected)) < 0.01 * expected.max()

    # along y, off the centre: the chord is shorter than the diameter
    ax = plots.plot_profile(state, along="y", at=0.5 * RADIUS)
    y, p = ax.lines[0].get_data()
    inside = y[np.isfinite(p)]
    assert ax.get_xlabel() == "y [mm]"
    assert inside.max() == pytest.approx(RADIUS * 1e3 * np.sqrt(0.75), rel=0.02)
    with pytest.raises(ValueError, match="film coordinates"):
        plots.plot_profile(state, along="theta")


def test_profile_of_a_journal_in_its_own_coordinates():
    film = core.journal(20e-3, 40e-3, 10e-6, porous=POROUS, ps=0.5e6, n_circ=24)
    q = np.zeros(film.n_q)
    ax = plots.plot_profile(core.solve_static(film, q), "h")
    assert ax.get_xlabel() == f"{film.coords[0][0]} [mm]"
    assert ax.get_ylabel() == "Film thickness [µm]"
    assert np.isfinite(ax.lines[0].get_ydata()).all()


def test_geometry_shows_mesh_feed_and_prescribed_edges():
    """Every element is drawn in the colour of what is behind it, and every
    edge is named."""
    blocked = core.Porous(kappa=lambda x: 1.5e-15 * (np.hypot(*x) > 5e-3), hp=4e-3)
    film = core.circular_pad(RADIUS, porous=blocked, ps=0.5e6)
    ax = plots.plot_geometry(film)
    kind = ax.collections[0].get_array()
    assert len(kind) == film.basis.mesh.nelements
    # the centre passes nothing, the rest is porous and fed over its back
    assert set(np.unique(kind)) == {0, 2}
    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert labels[:2] == ["porous, gas supply", "nonporous"]
    assert any(name in label for label in labels for name in film.boundaries)
    assert any("0.1013 MPa" in label for label in labels)  # absolute, display unit
    assert ax.get_xlabel() == "x [mm]" and ax.get_aspect() == 1.0


def test_geometry_tells_porous_without_supply_from_supplied():
    """A restrictor fed over a part of its back is porous everywhere and
    supplied only there."""
    hole = core.Porous(
        kappa=1.5e-15, hp=4e-3, model="volume",
        feed_area=lambda x: np.hypot(*x) <= 5e-3, rim_open=True,
    )  # fmt: skip
    film = core.circular_pad(RADIUS, porous=hole, ps=0.5e6, rings=[5e-3])
    ax = plots.plot_geometry(film)
    assert set(np.unique(ax.collections[0].get_array())) == {1, 2}
    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert labels[:2] == ["porous, gas supply", "porous"]


def test_geometry_of_a_journal_is_unrolled():
    film = core.journal(20e-3, 40e-3, 10e-6, porous=POROUS, ps=0.5e6, n_circ=24)
    ax = plots.plot_geometry(film, legend=False)
    corners = np.vstack([path.vertices for path in ax.collections[0].get_paths()])
    # the whole circumference, in mm, and nothing folded back across it
    assert corners[:, 0].max() == pytest.approx(2 * np.pi * 20.0)
    assert ax.get_legend() is None


def test_study_results_are_plotted_by_output_and_as_a_field():
    plot_field, plot_output = plots.plot_field, plots.plot_output

    result = study.run(
        {
            "cases": [
                {"name": "A", "case": {"kind": "journal", "n_circ": 24}},
                {
                    "name": "B",
                    "case": {"kind": "journal", "n_circ": 24, "length": 0.03},
                },
            ],
            "sweep": [{"path": "position.x", "values": [0.0, 3e-6, 6e-6]}],
        }
    )
    ax = plot_output(
        result,
        "force.x",
        sign=-1.0,
        label="Restoring force [N]",
        cases=["B"],
        color="k",
    )
    (line,) = ax.get_lines()
    assert line.get_label() == "B" and line.get_color() == "k"
    assert line.get_ydata()[-1] > 0.0  # flipped: the restoring force is positive
    assert ax.get_ylabel() == "Restoring force [N]"
    with pytest.raises(ValueError, match="None of the named cases"):
        plot_output(result, "force.x", cases=["missing"])

    doc = study.field({"kind": "circular_pad", "mesh_refinements": 3}, {"rx": 5e-5})
    ax = plot_field(doc, "p", gauge=True)
    assert ax.get_xlabel() == "x [mm]" and ax.get_aspect() == 1.0
    plot_field(doc, "h")
    with pytest.raises(ValueError, match='"p" or "h"'):
        plot_field(doc, "q")
