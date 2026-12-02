"""Porous graphite journal bearing, non-rotating: one load-displacement curve."""

import functools
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import fsolve

from openairbearing import core
from validation.common import Comparison, load_columns
from validation.figures import MARKERS, geometry, legend, overlay, show

TITLE = "Li 2021, Journal, hybrid operation"
SOURCE = (
    "W. Li, S. Wang, Z. Zhao, K. Zhang, K. Feng, W. Hou, Numerical and "
    "experimental investigation on the performance of hybrid porous gas journal "
    "bearings, Lubrication Science 33 (2021) 60-78, doi:10.1002/ls.1527"
)
KIND = "measurement"
JOURNAL = "Lubrication Science"
MATERIAL = "graphite"
RELATED = [
    "L. San Andrés, J. Yang, A. Devitt, Applied Sciences 11 (2021) 7949, "
    "doi:10.3390/app11177949: Section 12 and Fig. 9 compare their models with "
    "this bearing.",
]
# parameter, value, where the reference gives it, and a mark for what it does
# not give: assumed, estimated or fitted
PARAMETERS = [
    ("Bore diameter, length", "12.5 mm, 57 mm", "Table 2, p. 69", ""),
    ("Graphite wall", "2.5 mm", "Table 2, p. 69", ""),
    (
        "Radial clearance, stated",
        "16 and 31 µm",
        "Table 2, p. 69; legend of Fig. 12(A), p. 70",
        "",
    ),
    (
        "Radial clearance of the 31 µm bearing",
        "{clearance_printed:.1f} µm (printed permeability), "
        "{clearance_fitted:.1f} µm (fitted permeability)",
        "least squares on the displacements of Fig. 13(A) to (C)",
        "fitted",
    ),
    ("Permeability, printed", "1.0e-15 m² (10e-10 mm²)", "Table 2, p. 69", ""),
    (
        "Permeability",
        "{kappa:.2f}e-15 m²",
        "flow test of the bearing without shaft, Fig. A1",
        "fitted",
    ),
    ("Flow of the flow test", "free air at ambient", "not given", "assumed"),
    ("Supply pressure", "3.7 bar, taken as gauge", "Fig. 12(A), p. 70", "assumed"),
    ("Ambient pressure", "101.3 kPa", "Table 1, p. 66", ""),
    (
        "Feed",
        "whole bore, flow through the wall",
        "grooves on the back, not dimensioned, p. 61",
        "assumed",
    ),
    (
        "Zero displacement",
        "centred shaft; the bearing weight is ignored",
        "not given",
        "assumed",
    ),
    ("Shaft and bore", "round, straight, aligned", "not given", "assumed"),
    (
        "Displacement",
        "along the load, the shaft free to move across it",
        "not given",
        "assumed",
    ),
    (
        "Reference measurement",
        "digitised, loops at 0, 12 and 24 krpm and displacement under load",
        "Fig. 12(A), p. 70; Fig. 13, p. 71",
        "",
    ),
]
# what the case computes and the table above shows, as last computed:
# the permeability fitted to the flow test, in 1e-15 m², and the clearance
# of the bearing stated as 31 µm, fitted with each permeability, in µm; the
# clearance fit starts from these
STORED = {"kappa": 2.09, "clearance_printed": 18.744, "clearance_fitted": 20.220}

DATA = Path(__file__).with_name("data")
PA = 101.3e3  # Table 1, p. 66
PS = PA + 3.7e5  # Fig. 12(A), p. 70
RADIUS, LENGTH = 6.25e-3, 57e-3  # Table 2, p. 69
CLEARANCE = 16e-6  # Table 2, p. 69
POROUS = core.Porous(kappa=1.0e-15, hp=2.5e-3)  # Table 2, p. 69
AREA = 2.0 * np.pi * RADIUS * LENGTH  # the bore
GRID = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.5]) * 1e-6
VERDICTS = {
    "prediction": "Prediction with the clearance and permeability named in "
    "the comparison.",
    "flow_test": "The fitted permeability is fitted to this curve; the printed "
    "one is the stated value.",
    "fitted": "Clearance fitted to these displacements.",
}


@functools.cache
def fitted_porous():
    """The wall with the permeability that passes the flow test of Fig. A1.

    The bearing without its shaft discharges through the whole bore: free
    Darcy flow of an ideal gas through the 2.5 mm wall over the bore area,
    least squares on the flows.
    """
    test = load_columns(DATA / "flow_test.csv")
    unit = np.array(
        [POROUS.free_flow(AREA, PA + p * 1e5, PA) * 6e4 for p in test["ps_bar_gauge"]]
    )
    factor = float(test["flow_lpm"] @ unit) / float(unit @ unit)
    return replace(POROUS, kappa=POROUS.kappa * factor)


def fitted() -> dict:
    """The computed values of STORED, in their units."""
    return {
        "kappa": fitted_porous().kappa * 1e15,
        "clearance_printed": fitted_clearance("printed") * 1e6,
        "clearance_fitted": fitted_clearance("fitted") * 1e6,
    }


def _porous(name: str):
    return POROUS if name == "printed" else fitted_porous()


# the fit stops on a step this small, m: far below the digitising error of
# the displacements, which is about 0.02 µm
CLEARANCE_TOLERANCE = 1e-8


@functools.cache
def fitted_clearance(name: str) -> float:
    """Clearance in m of the bearing stated as 31 µm, with the printed or the
    fitted permeability.

    Least squares on its measured displacements under static load, Fig.
    13(A) to (C), which hold load, speed and supply pressure and include the
    load and speed of Fig. 12(A). Gauss-Newton steps on the one unknown from
    the stored value, the slope taken between the last two clearances tried.
    """
    porous = _porous(name)
    bars = [(panel, x, m) for panel in "ABC" for x, m in _bars(panel)]

    def residual(clearance):
        return np.array(
            [
                displacement(*_condition(panel, x, clearance), porous) - m
                for panel, x, m in bars
            ]
        )

    clearance = STORED[f"clearance_{name}"] * 1e-6
    r = residual(clearance)
    other = 1.01 * clearance
    r_other = residual(other)
    for _ in range(20):
        slope = (r_other - r) / (other - clearance)
        step = -float(slope @ r) / float(slope @ slope)
        other, r_other = clearance, r
        clearance = min(max(clearance + step, 8e-6), 31e-6)
        if abs(step) < CLEARANCE_TOLERANCE:
            return clearance
        r = residual(clearance)
    raise RuntimeError(f"The fit of the clearance ({name}) did not converge.")


def film(clearance=CLEARANCE, porous=POROUS, ps=PS, rpm=0.0):
    return core.journal(
        RADIUS, LENGTH, clearance, porous=porous, ps=ps, pa=PA,
        omega=rpm * 2.0 * np.pi / 60.0,
    )  # fmt: skip


@functools.cache
def displacement(load, clearance, ps_bar, rpm, porous):
    """Displacement in µm along a static load in N, the bearing free to move
    across it: the position at which the film carries the load."""
    bearing = film(clearance, porous, PA + ps_bar * 1e5, rpm)

    def residual(position_um):
        x, y = np.asarray(position_um) * 1e-6
        state = core.solve_static(bearing, [x, y, 0.0, 0.0])
        return [-state.force("x") - load, -state.force("y")]

    # start from the position found for the same load at a nearby clearance,
    # as the clearance fit tries them in turn, which saves most iterations
    key = (load, ps_bar, rpm, porous.kappa)
    guess = _LAST_POSITION.get(key, [0.3 * clearance * 1e6, 0.0])
    # small first steps: a long one from a close start can reach the bore
    found, info, ok, message = fsolve(
        residual, guess, full_output=True, xtol=1e-6, factor=0.1
    )
    if ok != 1:
        raise RuntimeError(f"no position carries {load} N: {message}")
    _LAST_POSITION[key] = list(found)
    return float(found[0])


_LAST_POSITION = {}  # (load, supply, speed, permeability): position in µm


@functools.cache  # the figure draws the curve that the comparison solved
def load_curve(clearance=CLEARANCE, porous=POROUS, ps=PS):
    """Restoring force on GRID, N."""
    bearing = film(clearance, porous, ps)
    return np.array(
        [0.0]
        + [-core.solve_static(bearing, [x, 0.0, 0.0, 0.0]).force("x") for x in GRID[1:]]
    )


PANELS = {
    "A": "static load [N]",
    "B": "speed [krpm]",
    "C": "supply pressure [bar]",
    "D": "clearance [µm]",
}


def _panel(panel: str) -> dict:
    """The bars of one panel of Fig. 13, by column, as float arrays."""
    lines = [
        line.split(",")
        for line in (DATA / "fig13_displacement.csv").read_text().splitlines()
        if line and not line.startswith("#")
    ]
    header, rows = lines[0], [row for row in lines[1:] if row[0] == panel]
    return {
        name: np.array([float(row[k]) for row in rows])
        for k, name in enumerate(header)
        if name != "panel"
    }


def _bars(panel: str):
    """(x, measured displacement in µm) of the bars of one panel of Fig. 13."""
    data = _panel(panel)
    return list(zip(data["x"], data["measured_um"], strict=True))


def _condition(panel: str, x: float, clearance: float):
    """(load N, clearance m, supply bar gauge, speed rpm) of a bar of Fig. 13,
    for the bearing of the given clearance; in panel D the bar at 16 µm is
    the other bearing."""
    load, ps, rpm = 15.0, 3.7, 24000.0
    if panel == "A":
        load = float(x)
    elif panel == "B":
        rpm = float(x) * 1e3
    elif panel == "C":
        ps = float(x)
    elif float(x) == 16.0:
        clearance = 16e-6
    return load, clearance, ps, rpm


def _clearance(which: str, name: str) -> float:
    """The fitted clearance of the 31 µm bearing, or the stated 16 µm."""
    return 16e-6 if which == "16" else fitted_clearance(name)


def _at(panel, x, which, name):
    clearance = _clearance(which, name)
    return displacement(*_condition(panel, x, clearance), _porous(name))


def _label(which, name):
    clearance = "16 µm" if which == "16" else "fitted clearance"
    return f"{clearance}, {name} permeability"


def _variants(panel):
    """(which clearance, permeability, label, tolerance key) of a panel of
    Fig. 13; panel D holds the clearance on its axis."""
    whiches = ("fit",) if panel == "D" else ("fit", "16")
    return [
        (
            which,
            name,
            f"{name} permeability" if panel == "D" else _label(which, name),
            f"{panel}_{which}_{name}",
        )
        for which in whiches
        for name in ("printed", "fitted")
    ]


def _inputs():
    """The present solutions of Fig. 12(A), with the fitted clearance:
    (which, name, label, key)."""
    return [
        ("fit", name, _label("fit", name), f"fit_{name}")
        for name in ("printed", "fitted")
    ]


SPEEDS = (12.0, 24.0)  # krpm of the rotating series of Fig. 12(A)
LOADS = np.array([2.5, 5.0, 7.5, 10.0, 12.5, 15.0])  # N, where those are solved


@functools.cache
def displacement_curve(krpm: float, name: str) -> np.ndarray:
    """Displacement in µm along the load at LOADS, with the fitted clearance."""
    clearance = fitted_clearance(name)
    return np.array(
        [displacement(w, clearance, 3.7, krpm * 1e3, _porous(name)) for w in LOADS]
    )


def _displacement_at(load, krpm, name):
    """The curve at loads of either sign: the bearing is symmetric about the
    centre, so a reversed load gives the reversed displacement."""
    load = np.asarray(load, float)
    curve = np.concatenate([[0.0], displacement_curve(krpm, name)])
    return np.sign(load) * np.interp(
        np.abs(load), np.concatenate([[0.0], LOADS]), curve
    )


def comparisons() -> list:
    d = load_columns(DATA / "load_displacement_0rpm.csv")
    x = d["displacement_um"] * 1e-6
    out = []
    for which, name, label, key in _inputs():
        curve = load_curve(_clearance(which, name), _porous(name))
        out.append(
            Comparison(
                f"load at measured displacement, 0 rpm, {label}", "N",
                "displacement [µm]", d["displacement_um"], d["load_n"],
                np.sign(x) * np.interp(np.abs(x), GRID, curve),
                tolerance=TOLERANCE[key],
                verdict=VERDICTS["prediction"], where="Fig. 12(A), p. 70",
                digitised=True,
            )
        )  # fmt: skip
    rotating = load_columns(DATA / "load_displacement_rotating.csv")
    for krpm in SPEEDS:
        pick = rotating["speed_krpm"] == krpm
        load = rotating["load_n"][pick]
        for _which, name, label, key in _inputs():
            out.append(
                Comparison(
                    f"displacement at measured load, {krpm:.0f} krpm, {label}",
                    "µm", "static load [N]", load,
                    rotating["displacement_um"][pick],
                    _displacement_at(load, krpm, name),
                    tolerance=TOLERANCE[f"{krpm:.0f}krpm_{key}"],
                    verdict=VERDICTS["prediction"], where="Fig. 12(A), p. 70",
                    digitised=True,
                )
            )  # fmt: skip
    for panel, label in PANELS.items():
        bars = _panel(panel)
        for which, name, text, key in _variants(panel):
            out.append(
                Comparison(
                    f"displacement, Fig. 13({panel}), {text}", "µm",
                    label, bars["x"], bars["measured_um"],
                    [_at(panel, x, which, name) for x in bars["x"]],
                    tolerance=TOLERANCE[key],
                    verdict=VERDICTS["fitted" if which == "fit" and panel != "D"
                                     else "prediction"],
                    where="Fig. 13, p. 71",
                    digitised=True,
                )
            )  # fmt: skip
    test = load_columns(DATA / "flow_test.csv")
    ps = PA + test["ps_bar_gauge"] * 1e5
    for porous, name in ((POROUS, "printed"), (fitted_porous(), "fitted")):
        out.append(
            Comparison(
                f"flow test, {name} permeability", "L/min",
                "supply pressure [bar gauge]", test["ps_bar_gauge"],
                test["flow_lpm"],
                [porous.free_flow(AREA, p, PA) * 6e4 for p in ps],
                tolerance=TOLERANCE[f"test_{name}"],
                verdict=VERDICTS["flow_test"], where="Fig. A1, p. 77",
                digitised=True,
            )
        )  # fmt: skip
    return out


# rms deviation when last looked at, rounded up
TOLERANCE = {
    "fit_printed": 0.35,
    "fit_fitted": 0.52,
    "test_printed": 0.51,
    "test_fitted": 0.09,
    "A_fit_printed": 0.34,
    "A_fit_fitted": 0.41,
    "A_16_printed": 0.15,
    "A_16_fitted": 0.21,
    "B_fit_printed": 0.23,
    "B_fit_fitted": 0.29,
    "B_16_printed": 0.40,
    "B_16_fitted": 0.48,
    "C_fit_printed": 0.19,
    "C_fit_fitted": 0.21,
    "C_16_printed": 0.22,
    "C_16_fitted": 0.30,
    "D_fit_printed": 0.18,
    "D_fit_fitted": 0.19,
    "12krpm_fit_printed": 0.25,
    "12krpm_fit_fitted": 0.29,
    "24krpm_fit_printed": 0.42,
    "24krpm_fit_fitted": 0.49,
}


def figure(comparisons):
    """Figs. 12(A) and A1 of the reference."""
    by_name = {c.name: c for c in comparisons}
    colours = {"fit": "blue", "16": "red"}
    styles = {"printed": "-", "fitted": "--"}

    fig, ax = plt.subplots(figsize=(7.4, 5.6), constrained_layout=True)
    # one colour and marker per speed
    speed_colours = {0.0: "blue", 12.0: "red", 24.0: "black"}
    speed_markers = dict(zip(speed_colours, MARKERS, strict=False))
    still = by_name[f"load at measured displacement, 0 rpm, {_inputs()[0][2]}"]
    ax.plot(
        still.x, still.measured, speed_markers[0.0], color=speed_colours[0.0],
        mfc="none", label="0 krpm, reference measurement",
    )  # fmt: skip
    rotating = load_columns(DATA / "load_displacement_rotating.csv")
    for krpm in SPEEDS:
        pick = rotating["speed_krpm"] == krpm
        ax.plot(
            rotating["displacement_um"][pick], rotating["load_n"][pick],
            speed_markers[krpm], color=speed_colours[krpm], mfc="none",
            label=f"{krpm:.0f} krpm, reference measurement",
        )  # fmt: skip
    loads = np.concatenate([-LOADS[::-1], [0.0], LOADS])
    for which, name, _text, _key in _inputs():
        # without rotation, the solved curve read at the loads of the others
        curve = load_curve(_clearance(which, name), _porous(name))
        still = np.sign(loads) * np.interp(np.abs(loads), curve, GRID * 1e6)
        ax.plot(
            still, loads, styles[name], color=speed_colours[0.0],
            label=f"0 krpm, present solution, {name} permeability",
        )  # fmt: skip
        for krpm in SPEEDS:
            ax.plot(
                _displacement_at(loads, krpm, name), loads, styles[name],
                color=speed_colours[krpm],
                label=f"{krpm:.0f} krpm, present solution, {name} permeability",
            )  # fmt: skip
    ax.axhline(0.0, color="0.5", lw=0.6)
    ax.axvline(0.0, color="0.5", lw=0.6)
    ax.set_xlabel("Displacement [µm]", fontsize=9)
    ax.set_ylabel("Static load [N]", fontsize=9)
    ax.set_xlim(-12.0, 12.0)
    ax.set_ylim(-18.0, 18.0)
    ax.set_yticks(np.arange(-18, 19, 6))
    legend(
        fig,
        ax,
        [
            (
                f"{krpm:.0f} krpm, reference measurement",
                f"{krpm:.0f} krpm, present solution, printed permeability",
                f"{krpm:.0f} krpm, present solution, fitted permeability",
            )
            for krpm in speed_colours
        ],
        fontsize=6,
    )
    ax.set_title("Present solution with the fitted clearance", fontsize=8)

    test, ax_test = plt.subplots(figsize=(5.2, 4.0), constrained_layout=True)
    overlay(ax_test, [by_name["flow test, printed permeability"]], model=False)
    ps = np.linspace(0.0, 4.5, 40)
    for porous, name in ((POROUS, "printed"), (fitted_porous(), "fitted")):
        ax_test.plot(
            ps,
            [porous.free_flow(AREA, PA + p * 1e5, PA) * 6e4 for p in ps],
            styles[name],
            color="blue",
            label=f"present solution, {name} permeability",
        )
    ax_test.set_xlabel("Supply pressure [bar gauge]", fontsize=9)
    ax_test.set_ylabel("Flow [L/min]", fontsize=9)
    ax_test.set_xlim(0.0, 4.5)
    ax_test.set_ylim(bottom=0.0)
    legend(
        test,
        ax_test,
        [
            ("reference measurement", "present solution, printed permeability"),
            (None, "present solution, fitted permeability"),
        ],
        fontsize=8,
    )
    bars, panels = plt.subplots(2, 2, figsize=(9.5, 7.5), constrained_layout=True)
    for ax, (panel, label) in zip(panels.flat, PANELS.items(), strict=True):
        data = _panel(panel)
        x = data["x"]
        ax.errorbar(
            x, data["measured_um"],
            yerr=[data["measured_um"] - data["low_um"],
                  data["high_um"] - data["measured_um"]],
            fmt="o", color="black", mfc="none", capsize=3, elinewidth=0.8,
            label="reference measurement",
        )  # fmt: skip
        ax.plot(
            x, data["reference_solution_um"], "s", color="black", mfc="none",
            label="reference solution",
        )  # fmt: skip
        for which, name, text, _key in _variants(panel):
            ax.plot(
                x, [_at(panel, v, which, name) for v in x],
                styles[name] + "x", color=colours[which],
                label=f"present solution, {text}",
            )  # fmt: skip
        ax.set_xticks(x)
        ax.set_xlabel(label[0].upper() + label[1:], fontsize=9)
        ax.set_ylabel("Displacement [µm]", fontsize=9)
        ax.set_ylim(bottom=0.0)
        ax.set_title(f"({panel})", fontsize=9)
    # in columns: the reference, the fitted clearance, 16 µm
    handles, labels = panels[0, 0].get_legend_handles_labels()
    order = sorted(
        range(len(labels)),
        key=lambda k: (
            0 if "reference measurement" in labels[k]
            else 1 if "reference solution" in labels[k]
            else 2 if "fitted clearance" in labels[k]
            else 3,
            labels[k].endswith("fitted permeability"),
        ),
    )  # fmt: skip
    bars.legend(
        [handles[k] for k in order],
        [labels[k] for k in order],
        loc="outside upper center",
        ncol=3,
        fontsize=7,
        frameon=False,
    )
    return {
        "Fig. 12(A) of the reference.": fig,
        "Fig. 13 of the reference: displacement under a static load.": bars,
        "Fig. A1 of the reference: flow test without shaft.": test,
        "Mesh of the bore, unrolled.": geometry(film(16e-6)),
    }


if __name__ == "__main__":
    show(comparisons, figure)
