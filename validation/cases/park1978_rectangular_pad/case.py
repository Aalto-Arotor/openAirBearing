"""Park et al. 1978: Y-12 4 x 4 in ATJ graphite test pad, load, flow and profiles."""

from functools import cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from openairbearing import core
from validation.common import Comparison, load_columns
from validation.figures import geometry, show

TITLE = "Park 1978, Rectangular thrust, Y-12 test pad"
SOURCE = (
    "J. E. Park, G. E. Giles Jr., W. H. Rasnick, P. J. Steger, Computation and "
    "measurement of flow rate and load capacities for graphite-fed externally "
    "pressurized gas bearings, K/CSD/TM-7, Union Carbide Corporation Nuclear "
    "Division, Oak Ridge, 1978, doi:10.2172/6425542."
)
KIND = "measurement"
JOURNAL = "Report, Oak Ridge"
MATERIAL = "graphite"
RELATED = [
    "W. H. Rasnick, T. A. Arehart, D. E. Littleton, P. J. Steger, Porous graphite "
    "air-bearing components as applied to machine tools, Y-DA-5970 / SME MRR74-02, "
    "1974 (OSTI 5110726): the 4 x 4 in test pad of the Y-12 rig, Fig. 12."
]
# parameter, value, where the reference gives it, and a mark for what it does
# not give: assumed, estimated or fitted
PARAMETERS = [
    (
        "Pad",
        "4 x 4 in (101.6 mm) square, open to ambient on its four edges",
        "profiles run to 2.0 in from the centre; Rasnick 1974, p. 12",
        "estimated",
    ),
    (
        "Graphite",
        "ATJ, pad no. 5, open (ATJ5V) and impregnated (ATJ5IB)",
        "Table VI.1, p. 62",
        "",
    ),
    (
        "Graphite thickness",
        "1.25 in (31.75 mm)",
        "not given; the stated permeability reproduces the free flow of Fig. VI.2 "
        "at 1.24 in, from which the reference derived it",
        "estimated",
    ),
    (
        "Permeability, stated",
        "open 2.5276e-11 in² (1.63e-14 m²), impregnated 3.8431e-12 in² "
        "(2.48e-15 m²), the overall values, grooves and layer included",
        "Table VI.1, p. 62",
        "",
    ),
    (
        "Feed",
        "the whole back at supply pressure, as in the reference's model",
        "Fig. II.1, p. 23; the grooves of the real pad are sketched only, Fig. VI.1",
        "assumed",
    ),
    ("Sides of the pad", "sealed", "epoxy, p. 26", ""),
    (
        "Supply pressure",
        "80 psig (0.55 MPa gauge)",
        "not given; the measured film pressure levels off at 94 to 95 psia, "
        "Figs. VII.6 and VII.7",
        "estimated",
    ),
    (
        "Film thickness",
        "0.0001 and 0.0004 in (2.54 and 10.16 µm), flat",
        "Table VII.1, p. 73",
        "",
    ),
    (
        "Slip at the porous face",
        "none",
        "the reference fits a slip factor per test, p. 63",
        "assumed",
    ),
    ("Ambient, gas", "14.7 psia, air at 20 °C", "not given", "assumed"),
    ("Mass flow", "lbm/s", "list of symbols, p. 11", ""),
    ("Free flow", "cubic feet per minute of free air", "axis of Fig. VI.2", "assumed"),
    (
        "Reference measurement",
        "load and mass flow tabulated; free flow and film pressure digitised",
        "Table VII.1, p. 73; Fig. VI.2, p. 61; Figs. VII.6 to VII.13, pp. 74-81",
        "",
    ),
]
VERDICTS = {
    "stated": "Prediction with the stated permeability and an estimated supply "
    "pressure.",
    "free_stated": "The reference derived the permeability from this flow; the "
    "thickness is estimated from it.",
}

DATA = Path(__file__).with_name("data")
INCH = 0.0254
PSI = 6894.757
PA = 14.7 * PSI
PS = PA + 80.0 * PSI  # estimated, PARAMETERS
SIDE = 4.0 * INCH
# estimated, PARAMETERS: the stated permeability gives the free flow of Fig. VI.2
# by least squares at 1.24 in, so the pad is taken as the stock 1 1/4 in
THICKNESS = 1.25 * INCH
# Table VI.1, p. 62: overall permeability, in² to m²
KAPPA = {"open": 2.5276e-11 * INCH**2, "impregnated": 3.8431e-12 * INCH**2}
PADS = ("open", "impregnated")
MODELS = {"stated": "stated permeability"}
GAPS_UM = (2.54, 10.16)
# 64 x 64: load and flow within 1e-5 of a 96 x 96 mesh; the film pressure
# moves only within the last element of the edge, at the thinner film
N = 64
QUADRANT = (SIDE / 2.0) ** 2  # area of one quadrant of the face, m²
LPM = 6e4  # m³/s to L/min


def film(kappa: float):
    return core.rectangular_pad(
        SIDE, SIDE, porous=core.Porous(kappa=kappa, hp=THICKNESS), ps=PS, pa=PA,
        nx=N, ny=N,
    )  # fmt: skip


def _free_flow_unit(psg):
    """Free flow of one quadrant (L/min of free air) per m² of permeability."""
    porous = core.Porous(kappa=1.0, hp=THICKNESS)
    return np.array([porous.free_flow(QUADRANT, PA + p, PA) * LPM for p in psg])


def kappa_of(pad: str) -> float:
    return KAPPA[pad]


@cache
def solve(pad: str, model: str, gap_um: float):
    return core.solve_static(film(kappa_of(pad)), [gap_um * 1e-6, 0.0, 0.0])


def along(state, line: int, offset: float, distance) -> np.ndarray:
    """Absolute film pressure, Pa, on a line of constant X (line 0) or Y (1)
    at offset from the centre, at the given distances along it (m)."""
    distance = np.minimum(np.asarray(distance, float), SIDE / 2.0 * (1.0 - 1e-9))
    other = np.full_like(distance, offset)
    points = np.array([other, distance] if line == 0 else [distance, other])
    return state.film.basis.probes(points) @ state.p


# rms deviation when last looked at, rounded up, by comparison name
TOLERANCE = {
    "load, open pad, stated permeability": 0.20,
    "mass flow, open pad, stated permeability": 0.64,
    "load, impregnated pad, stated permeability": 0.24,
    "mass flow, impregnated pad, stated permeability": 0.48,
    "free flow per quadrant, open pad, stated permeability": 0.11,
    "film pressure, open pad, 2.54 µm, X = 0.0 mm, stated permeability": 0.13,
    "film pressure, open pad, 2.54 µm, X = 18.4 mm, stated permeability": 0.15,
    "film pressure, open pad, 2.54 µm, X = 36.9 mm, stated permeability": 0.21,
    "film pressure, open pad, 2.54 µm, Y = 0.0 mm, stated permeability": 0.21,
    "film pressure, open pad, 2.54 µm, Y = 19.0 mm, stated permeability": 0.24,
    "film pressure, open pad, 2.54 µm, Y = 39.1 mm, stated permeability": 0.27,
    "film pressure, open pad, 10.16 µm, X = 0.0 mm, stated permeability": 0.12,
    "film pressure, open pad, 10.16 µm, X = 18.4 mm, stated permeability": 0.10,
    "film pressure, open pad, 10.16 µm, X = 36.9 mm, stated permeability": 0.11,
    "film pressure, open pad, 10.16 µm, Y = 0.0 mm, stated permeability": 0.08,
    "film pressure, open pad, 10.16 µm, Y = 19.0 mm, stated permeability": 0.14,
    "film pressure, open pad, 10.16 µm, Y = 39.1 mm, stated permeability": 0.13,
    "film pressure, impregnated pad, 2.54 µm, X = 0.0 mm, stated permeability": 0.18,
    "film pressure, impregnated pad, 2.54 µm, X = 18.4 mm, stated permeability": 0.19,
    "film pressure, impregnated pad, 2.54 µm, X = 36.9 mm, stated permeability": 0.29,
    "film pressure, impregnated pad, 2.54 µm, Y = 0.0 mm, stated permeability": 0.19,
    "film pressure, impregnated pad, 2.54 µm, Y = 19.0 mm, stated permeability": 0.29,
    "film pressure, impregnated pad, 2.54 µm, Y = 39.1 mm, stated permeability": 0.27,
    "film pressure, impregnated pad, 10.16 µm, X = 0.0 mm, stated permeability": 0.07,
    "film pressure, impregnated pad, 10.16 µm, X = 18.4 mm, stated permeability": 0.06,
    "film pressure, impregnated pad, 10.16 µm, X = 36.9 mm, stated permeability": 0.07,
    "film pressure, impregnated pad, 10.16 µm, Y = 0.0 mm, stated permeability": 0.08,
    "film pressure, impregnated pad, 10.16 µm, Y = 19.0 mm, stated permeability": 0.07,
    "film pressure, impregnated pad, 10.16 µm, Y = 39.1 mm, stated permeability": 0.10,
}


def comparisons() -> list:
    out = []
    table = load_columns(DATA / "load_flow.csv")
    where = "Table VII.1, p. 73"
    for flag, pad in enumerate(PADS):
        rows = table["impregnated"] == flag
        gap = table["gap_um"][rows]
        for model in MODELS:
            states = [solve(pad, model, float(h)) for h in gap]
            for quantity, unit, measured, values in (
                ("load", "N", table["load_n"][rows], [s.force("h") for s in states]),
                ("mass flow", "g/s", table["flow_g_per_s"][rows],
                 [s.flow_supply * 1e3 for s in states]),
            ):  # fmt: skip
                name = f"{quantity}, {pad} pad, {MODELS[model]}"
                out.append(
                    Comparison(
                        name, unit, "film thickness [µm]", gap, measured, values,
                        tolerance=TOLERANCE[name],
                        verdict=VERDICTS[model], where=where,
                    )
                )  # fmt: skip

    free = load_columns(DATA / "free_flow.csv")
    psg = free["supply_kpa_gauge"] * 1e3
    for model in MODELS:
        name = f"free flow per quadrant, open pad, {MODELS[model]}"
        out.append(
            Comparison(
                name, "L/min", "supply pressure [kPa gauge]", free["supply_kpa_gauge"],
                free["flow_lpm"], _free_flow_unit(psg) * kappa_of("open"),
                tolerance=TOLERANCE[name],
                verdict=VERDICTS[f"free_{model}"], where="Fig. VI.2, p. 61",
                digitised=True,
            )
        )  # fmt: skip

    profiles = load_columns(DATA / "profiles.csv")
    for flag, pad in enumerate(PADS):
        for gap_um in GAPS_UM:
            for line, offset_mm in _lines(profiles, flag, gap_um):
                pick = _pick(profiles, flag, gap_um, line, offset_mm)
                distance = profiles["distance_mm"][pick]
                figure = int(profiles["figure"][pick][0])
                for model in MODELS:
                    state = solve(pad, model, gap_um)
                    values = along(state, line, offset_mm * 1e-3, distance * 1e-3)
                    name = _profile_name(pad, gap_um, line, offset_mm, model)
                    out.append(
                        Comparison(
                            name, "kPa", "distance from the centre [mm]", distance,
                            profiles["pressure_kpa_abs"][pick], values * 1e-3,
                            tolerance=TOLERANCE[name],
                            scale=(PS - PA) * 1e-3,
                            verdict=VERDICTS[model],
                            where=f"Fig. VII.{figure}, p. {68 + figure}",
                            digitised=True,
                        )
                    )  # fmt: skip
    return out


def _lines(profiles, flag, gap_um):
    """(line, offset_mm) of the measured lines of one pad and film, in order."""
    pick = (profiles["pad"] == flag) & np.isclose(profiles["gap_um"], gap_um)
    pairs = {(int(a), float(b)) for a, b in zip(
        profiles["line"][pick], profiles["offset_mm"][pick], strict=True)}  # fmt: skip
    return sorted(pairs)


def _pick(profiles, flag, gap_um, line, offset_mm):
    return (
        (profiles["pad"] == flag)
        & np.isclose(profiles["gap_um"], gap_um)
        & (profiles["line"] == line)
        & np.isclose(profiles["offset_mm"], offset_mm)
    )


def _profile_name(pad, gap_um, line, offset_mm, model):
    axis = "X" if line == 0 else "Y"
    return (
        f"film pressure, {pad} pad, {gap_um} µm, {axis} = {offset_mm:.1f} mm, "
        f"{MODELS[model]}"
    )


# one colour per pad in every figure; the reference measurement is black
PAD_COLOURS = {"open": "blue", "impregnated": "red"}
STYLES = {"stated": "-", "fitted": "--"}
GRID_UM = np.array([1.5, 2.0, 2.54, 3.0, 4.0, 5.0, 6.0, 7.0, 8.5, 10.16, 11.5, 13.0])


def _legend(fig, axes, rows):
    """Legend above the panels: one row per series, the reference measurement
    first, then the present solutions."""
    found = {}
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
            found.setdefault(label, handle)
    order = [label for column in zip(*rows, strict=True) for label in column]
    fig.legend(
        [found[label] for label in order], order, loc="outside upper center",
        ncol=len(rows[0]), fontsize=7, frameon=False,
    )  # fmt: skip


def _table_figure(by_name):
    """Table VII.1: load and mass flow over film thickness, both pads, the
    present solution as curves over the film thickness."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.4), constrained_layout=True)
    rows = []
    for pad, marker in zip(PADS, ("o", "^"), strict=True):
        for ax, quantity in zip(axes, ("load", "mass flow"), strict=True):
            c = by_name[f"{quantity}, {pad} pad, {MODELS['stated']}"]
            ax.plot(c.x, c.measured, marker, color="black", mfc="none",
                    label=f"reference measurement, {pad} pad")  # fmt: skip
            for model in MODELS:
                states = [solve(pad, model, float(h)) for h in GRID_UM]
                values = [
                    s.force("h") if quantity == "load" else s.flow_supply * 1e3
                    for s in states
                ]
                ax.plot(GRID_UM, values, STYLES[model], color=PAD_COLOURS[pad],
                        label=f"present solution, {pad} pad")  # fmt: skip
        rows.append(
            [f"reference measurement, {pad} pad"]
            + [f"present solution, {pad} pad" for m in MODELS]
        )
    for ax, label in zip(axes, ("Load [N]", "Mass flow [g/s]"), strict=True):
        ax.set_xlabel("Film thickness [µm]", fontsize=9)
        ax.set_ylabel(label, fontsize=9)
        ax.set_xlim(0.0, 13.0)
        ax.set_ylim(bottom=0.0)
    _legend(fig, axes, rows)
    return fig


def _free_flow_figure():
    """Fig. VI.2: free flow per quadrant of the open pad."""
    fig, ax = plt.subplots(figsize=(6.4, 4.6), constrained_layout=True)
    free = load_columns(DATA / "free_flow.csv")
    for codes, marker, label in (
        ((0,), "o", "reference measurement, all four quadrants"),
        ((1,), "^", "reference measurement, quadrant 1"),
        ((2, 4), "s", "reference measurement, quadrants 2 to 4"),
    ):
        pick = np.isin(free["quadrant"], codes)
        ax.plot(free["supply_kpa_gauge"][pick], free["flow_lpm"][pick], marker,
                color="black", mfc="none", label=label)  # fmt: skip
    psg = np.linspace(0.0, 360e3, 37)
    for model in MODELS:
        ax.plot(psg * 1e-3, _free_flow_unit(psg) * kappa_of("open"),
                STYLES[model], color=PAD_COLOURS["open"],
                label="present solution, open pad")  # fmt: skip
    ax.set_xlabel("Supply pressure [kPa gauge]", fontsize=9)
    ax.set_ylabel("Free flow per quadrant [L/min]", fontsize=9)
    ax.set_xlim(0.0, 360.0)
    ax.set_ylim(bottom=0.0)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, fontsize=7,
               frameon=False)  # fmt: skip
    return fig


PAD_MARKERS = {"open": "o", "impregnated": "^"}


def _profile_figure(by_name, gap_um: float):
    """Both pads at one film: lines of constant X on top, of constant Y
    below, from the centre line out. The lines are at the same places on
    both pads; the measurement takes the colour of its pad."""
    profiles = load_columns(DATA / "profiles.csv")
    fig, axes = plt.subplots(
        2, 3, figsize=(11.0, 6.4), sharex=True, sharey=True, constrained_layout=True
    )
    line_mm = np.linspace(0.0, SIDE / 2.0 * 1e3, 300)
    for pad in PADS:
        flag = PADS.index(pad)
        lines = list(_lines(profiles, flag, gap_um))
        for line, offset_mm in lines:
            offsets = [o for k, o in lines if k == line]
            ax = axes[line, offsets.index(offset_mm)]
            c = by_name[_profile_name(pad, gap_um, line, offset_mm, "stated")]
            ax.plot(c.x, c.measured, PAD_MARKERS[pad], color=PAD_COLOURS[pad],
                    mfc="none", ms=5,
                    label=f"reference measurement, {pad} pad")  # fmt: skip
            for model in MODELS:
                values = along(solve(pad, model, gap_um), line, offset_mm * 1e-3,
                               line_mm * 1e-3)  # fmt: skip
                ax.plot(line_mm, values * 1e-3, STYLES[model],
                        color=PAD_COLOURS[pad],
                        label=f"present solution, {pad} pad")  # fmt: skip
            if pad == PADS[0]:
                axis = "X" if line == 0 else "Y"
                ax.set_title(f"{axis} = {offset_mm:.1f} mm", fontsize=9)
            ax.set_xlim(0.0, SIDE / 2.0 * 1e3)
            ax.set_ylim(0.0, 760.0)
    for ax in axes[1]:
        ax.set_xlabel("Distance from the centre [mm]", fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("Film pressure [kPa abs]", fontsize=9)
    rows = [
        [f"reference measurement, {pad} pad", f"present solution, {pad} pad"]
        for pad in PADS
    ]
    _legend(fig, axes.flat, rows)
    return fig


def figure(comparisons):
    """Table VII.1, Fig. VI.2 and Figs. VII.6 to VII.13 of the reference."""
    by_name = {c.name: c for c in comparisons}
    out = {
        "Table VII.1 of the reference: load and mass flow.": _table_figure(by_name),
        "Fig. VI.2 of the reference: free flow of the open pad.": (_free_flow_figure()),
    }
    numbers = {
        2.54: "Figs. VII.6, VII.7, VII.12 and VII.13",
        10.16: "Figs. VII.8 to VII.11",
    }
    for gap_um, number in numbers.items():
        caption = f"{number} of the reference: film pressure at {gap_um} µm."
        out[caption] = _profile_figure(by_name, gap_um)
    out["Mesh of the square pad, fed over its whole back, open on its four edges."] = (
        geometry(film(KAPPA["open"]))
    )
    return out


if __name__ == "__main__":
    show(comparisons, figure)
