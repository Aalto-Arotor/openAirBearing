"""Sintered iron thrust pads of Andrisano and Maggiore 1978: load and flow.

Three 50 mm pads fed over the whole back, rim held in epoxy: the closed form
for a flat pad, the film thickness being the measured clearance plus a
roughness allowance, Ra or Rp, as the reference adds it.
"""

import functools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from openairbearing import core, normalise
from openairbearing.core import reference
from validation.common import Comparison, load_columns
from validation.figures import geometry, show

TITLE = "Andrisano 1978, Circular thrust, three pads"
SOURCE = (
    "A. Andrisano, A. Maggiore, Theoretical and experimental analysis of an "
    "externally pressurized porous gas thrust bearing, Tribology International "
    "11 (1978) 285-288, doi:10.1016/0301-679X(78)90059-2"
)
KIND = "measurement"
JOURNAL = "Tribology International"
MATERIAL = "sintered iron"
# parameter, value, where the reference gives it, and a mark for what it does
# not give: assumed, estimated or fitted
PARAMETERS = [
    ("Pad radius", "25 mm, all three", "Table 1, p. 286", ""),
    ("Thickness", "A 8 mm, B 8 mm, C 5 mm", "Table 1, p. 286", ""),
    (
        "Permeability",
        "A 1.20e-14, B 2.17e-14, C 1.52e-14 m²",
        "Table 1, p. 286, the mean over several supply pressures",
        "",
    ),
    (
        "Roughness Ra, mean profile depth Rp",
        "A 3.2 and 8.9 µm, B 2.8 and 8.1 µm, C 3.0 and 8.0 µm",
        "Table 1, p. 286",
        "",
    ),
    ("Supply pressure", "0.5 MPa absolute", "Figs. 3 and 4, p. 287", ""),
    ("Reference pressure", "0.1 MPa absolute, the ambient", "nomenclature, p. 285", ""),
    (
        "Feed",
        "whole back at the supply pressure, rim sealed: flow through the thickness",
        "pads cemented with epoxy into the holder, p. 286",
        "assumed",
    ),
    (
        "Film thickness",
        "measured clearance hm plus Ra, or plus Rp",
        "the reference's correction, p. 287",
        "",
    ),
    (
        "Zero of the clearance",
        "the measured clearance taken as it is",
        "not given; capacitance probes, p. 286",
        "assumed",
    ),
    (
        "Pad and plate",
        "flat and parallel",
        "plate levelled by screws, p. 286",
        "assumed",
    ),
    (
        "W*, Q*",
        "W / ((Ps − Po) π Rb²); Q over the flow at infinite clearance, here "
        "the free flow of the present solution",
        "nomenclature, p. 285",
        "",
    ),
    (
        "Bearing number",
        "Λa = 12 Rb² ψ / (t (hm + Ra)³): gives hm of the points of Fig. 4",
        "p. 287",
        "",
    ),
    (
        "Reference measurement",
        "digitised; the flow of Fig. 4 and some of its load points could not be "
        "told apart and were not read",
        "Figs. 3 and 4, p. 287",
        "",
    ),
]
VERDICTS = {
    "ra": "Prediction with the roughness allowance Ra of the reference.",
    "rp": "Prediction with the profile depth allowance Rp of the reference.",
}

DATA = Path(__file__).with_name("data")
RADIUS = 25e-3  # Table 1, p. 286
PS, PA = 0.5e6, 0.1e6  # absolute; p. 285 and p. 287
AREA = np.pi * RADIUS**2
# Table 1, p. 286: thickness m, permeability m², Ra and Rp m
BEARINGS = {
    "A": (8e-3, 1.20e-14, 3.2e-6, 8.9e-6),
    "B": (8e-3, 2.17e-14, 2.8e-6, 8.1e-6),
    "C": (5e-3, 1.52e-14, 3.0e-6, 8.0e-6),
}
ALLOWANCES = {"ra": "hm + Ra", "rp": "hm + Rp"}
# bearing B is drawn alone in Fig. 3, so it takes the first colour
COLOURS = {"B": "blue", "A": "red", "C": "black"}
# the reference draws each point twice: filled at hm + Ra, open at hm + Rp
FILL = {"ra": True, "rp": False}
LEGEND = {"ra": "clearance + roughness Ra", "rp": "clearance + profile depth Rp"}
MARKERS = {"A": "^", "B": "o", "C": "s"}  # of the reference, filled there

# rms deviation when last looked at, rounded up
TOLERANCE = {
    "bearing B: W*, film hm + Ra": 0.20,
    "bearing B: W*, film hm + Rp": 0.20,
    "bearing B: Q*, film hm + Ra": 0.17,
    "bearing B: Q*, film hm + Rp": 0.11,
    "bearing A: W*, film hm + Ra": 0.82,
    "bearing A: W*, film hm + Rp": 0.33,
    "bearing C: W*, film hm + Ra": 0.22,
    "bearing C: W*, film hm + Rp": 0.17,
    "bearing A: Q*, film hm + Ra": 0.09,
    "bearing A: Q*, film hm + Rp": 0.02,
    "bearing C: Q*, film hm + Ra": 0.25,
    "bearing C: Q*, film hm + Rp": 0.11,
}


def porous(name: str):
    t, kappa, _, _ = BEARINGS[name]
    return core.Porous(kappa=kappa, hp=t)


def allowance(name: str, key: str) -> float:
    return BEARINGS[name][2 if key == "ra" else 3]


@functools.cache
def _flat(name: str, film: float):
    return reference.circular_pad(RADIUS, film, porous=porous(name), ps=PS, pa=PA)


def _w_star(loads) -> np.ndarray:
    """W* = W / ((Ps − Po) π Rb²) of loads (N)."""
    return normalise.load_over_gauge_supply(loads, ps=PS, pa=PA, area=AREA).values


def _q_star(name, flows) -> np.ndarray:
    """Q* = Q / Q(h → ∞) of mass flows (kg/s), Q(h → ∞) the free flow."""
    free = porous(name).free_flow(AREA, PS, PA) * float(core.AIR.rho(PA))
    return normalise.flow_over_free_flow(flows, free_flow=free).values


def w_star(name, key, hm_um) -> np.ndarray:
    films = np.asarray(hm_um, float) * 1e-6 + allowance(name, key)
    return _w_star([_flat(name, float(h)).load for h in films])


def q_star(name, key, hm_um) -> np.ndarray:
    films = np.asarray(hm_um, float) * 1e-6 + allowance(name, key)
    return _q_star(name, [_flat(name, float(h)).flow_supply for h in films])


def bearing_number(name: str, film) -> np.ndarray:
    """12 Rb² ψ / (t h³) at the film thickness h (m)."""
    t, kappa, _, _ = BEARINGS[name]
    return normalise.feeding_parameter(film, kappa=kappa, hp=t, radius=RADIUS).values


def measured_clearance(name: str, lam) -> np.ndarray:
    """hm in µm from the bearing number Λa of Fig. 4."""
    t, kappa, ra, _ = BEARINGS[name]
    film = normalise.gap_of_feeding_parameter(lam, kappa=kappa, hp=t, radius=RADIUS)
    return (film - ra) * 1e6


def _points():
    """(bearing, quantity) -> (hm in µm, measured value, where)."""
    out = {}
    b_ra = BEARINGS["B"][2] * 1e6
    for quantity, file, column in (
        ("W*", "bearing_b_load.csv", "w_star"),
        ("Q*", "bearing_b_flow.csv", "q_star"),
    ):
        d = load_columns(DATA / file)
        # Fig. 3 plots the filled points at hm + Ra
        out["B", quantity] = (d["h_plot_um"] - b_ra, d[column], "Fig. 3, p. 287")
    for quantity, file, column in (
        ("W*", "fig4_load.csv", "w_star"),
        ("Q*", "fig4_flow.csv", "q_star"),
    ):
        d = load_columns(DATA / file)
        for k, name in ((1, "A"), (3, "C")):
            pick = d["bearing"] == k
            out[name, quantity] = (
                measured_clearance(name, d["lambda_a"][pick]),
                d[column][pick],
                "Fig. 4, p. 287",
            )
    return out


def comparisons() -> list:
    out = []
    for (name, quantity), (hm, value, where) in _points().items():
        model = w_star if quantity == "W*" else q_star
        for key in ALLOWANCES:
            label = f"bearing {name}: {quantity}, film {ALLOWANCES[key]}"
            out.append(
                Comparison(
                    label, "-", "measured clearance hm [µm]", hm, value,
                    model(name, key, hm), tolerance=TOLERANCE[label],
                    verdict=VERDICTS[key], where=where, digitised=True,
                )
            )  # fmt: skip
    return out


def _legend(fig, rows):
    """Legend above the panels: one row per bearing, the reference
    measurement first, then the present solution; None leaves a place empty."""
    found = {}
    for ax in fig.axes:
        for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
            found.setdefault(label, handle)
    blank = plt.Line2D([], [], linestyle="none")
    width = max(len(r) for r in rows)
    entries = [r[k] if k < len(r) else None for k in range(width) for r in rows]
    fig.legend(
        [found[e] if e else blank for e in entries], [e or "" for e in entries],
        loc="outside upper center", ncol=width, fontsize=7, frameon=False,
    )  # fmt: skip


def _points_at(ax, name, hm_um, y, abscissa):
    """The measurement of one bearing twice, as the reference draws it:
    filled at the film hm + Ra, open at hm + Rp. abscissa(film in m)."""
    row = []
    for key in ALLOWANCES:
        film = np.asarray(hm_um, float) * 1e-6 + allowance(name, key)
        label = f"reference measurement, {name}, film = {LEGEND[key]}"
        ax.plot(abscissa(film), y, MARKERS[name], color=COLOURS[name], ms=5,
                mfc=COLOURS[name] if FILL[key] else "none", label=label)  # fmt: skip
        row.append(label)
    return row


def _flat_curve(name, films):
    """W* and Q* of the flat pad at the films (m)."""
    states = [_flat(name, float(h)) for h in films]
    return (
        _w_star([s.load for s in states]),
        _q_star(name, [s.flow_supply for s in states]),
    )


def figure(comparisons):
    """Figs. 3 and 4 of the reference; Fig. 4 also in units. Figs. 5 and 6
    hold calculations only. As in the reference, the present solution is the
    flat pad over the film thickness and each measurement is drawn at the
    measured clearance plus Ra and again plus Rp."""
    by_name = {c.name: c for c in comparisons}

    def measured(name, quantity):
        c = by_name[f"bearing {name}: {quantity}, film hm + Ra"]
        return c.x, c.measured

    films = np.linspace(0.5, 60.0, 120) * 1e-6
    microns = films * 1e6

    def in_microns(film):
        return film * 1e6

    # Fig. 3: bearing B, load and flow over the film thickness
    fig3, axes = plt.subplots(1, 2, figsize=(10.0, 4.4), constrained_layout=True)
    curves = _flat_curve("B", films)
    for ax, quantity, curve in zip(axes, ("W*", "Q*"), curves, strict=True):
        hm, y = measured("B", quantity)
        row = _points_at(ax, "B", hm, y, in_microns)
        ax.plot(microns, curve, "-", color=COLOURS["B"], label="present solution, B")
        ax.set_xlim(0.0, 60.0)
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("Film thickness h [µm]", fontsize=9)
        ax.set_ylabel(
            "W* = W / ((Ps − Po) π Rb²) [-]" if quantity == "W*"
            else "Q* = Q / Q(h → ∞) [-]", fontsize=9,
        )  # fmt: skip
    _legend(fig3, [[*row, "present solution, B"]])

    # Fig. 4: load and flow of the three bearings over the bearing number; on
    # this axis the present solutions of the three coincide
    fig4, (left, right) = plt.subplots(
        1, 2, figsize=(10.0, 4.6), constrained_layout=True
    )
    units, (load_ax, flow_ax) = plt.subplots(
        1, 2, figsize=(10.0, 4.6), constrained_layout=True
    )
    rows = []
    wide = np.geomspace(0.3, 200.0, 160) * 1e-6
    scale = (PS - PA) * AREA
    for name in BEARINGS:
        lam = bearing_number(name, wide)
        w_curve, q_curve = _flat_curve(name, wide)
        free = porous(name).free_flow(AREA, PS, PA) * float(core.AIR.rho(PA)) * 1e3
        label = f"present solution, {name}"
        for ax, quantity, curve in ((left, "W*", w_curve), (right, "Q*", q_curve)):
            hm, y = measured(name, quantity)
            row = _points_at(ax, name, hm, y, lambda f, n=name: bearing_number(n, f))
            ax.plot(lam, curve, "-", color=COLOURS[name], label=label)
        rows.append([*row, label])
        w_film, q_film = _flat_curve(name, films)
        for ax, quantity, factor, curve in (
            (load_ax, "W*", scale, w_film),
            (flow_ax, "Q*", free, q_film),
        ):
            hm, y = measured(name, quantity)
            _points_at(ax, name, hm, y * factor, in_microns)
            ax.plot(microns, curve * factor, "-", color=COLOURS[name], label=label)
    for ax, name in ((left, "W* = W / ((Ps − Po) π Rb²) [-]"),
                     (right, "Q* = Q / Q(h → ∞) [-]")):  # fmt: skip
        ax.set_xscale("log")
        ax.set_xlim(0.1, 100.0)
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("Bearing number Λ = 12 Rb² ψ / (t h³) [-]", fontsize=9)
        ax.set_ylabel(name, fontsize=9)
    _legend(fig4, rows)
    for ax, name in ((load_ax, "Load [N]"), (flow_ax, "Mass flow [g/s]")):
        ax.set_xlim(0.0, 60.0)
        ax.set_ylim(bottom=0.0)
        ax.set_xlabel("Film thickness h [µm]", fontsize=9)
        ax.set_ylabel(name, fontsize=9)
    _legend(units, rows)

    return {
        "Fig. 3 of the reference: bearing B.": fig3,
        "Fig. 4 of the reference: load and flow; the present solutions of the "
        "three bearings coincide on this axis.": fig4,
        "Fig. 4 in units; the measured flow is Q* times the present "
        "solution's free flow.": units,
        "Mesh of the same pad as a finite-element film; the comparisons use "
        "the closed form along the radius.": geometry(
            core.circular_pad(RADIUS, porous=porous("B"), ps=PS, pa=PA)
        ),
    }


if __name__ == "__main__":
    show(comparisons, figure)
