"""Porous alumina pads of Kwan 1996: load, stiffness and pressure profiles.

Two 40 mm pads fed over the whole back, rim sealed: a single-layer pad and a
two-layered one, a 0.5 mm fine-pored layer on a coarse substrate. Both are
column models through the thickness. The two-layered restrictor is its three
layers in series: for isothermal Darcy and Forchheimer flow straight through
the thickness the differences of p² across the layers add, so a column of
the summed resistances is exact. The volume model with the fine layers as a
surface layer would add only the flow along the coarse substrate, which
takes a small part of the pressure drop and so acts as a plenum: it gives
the same load (checked once against it). The solutions are the closed form.
"""

import functools
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from openairbearing import core
from openairbearing.core import reference
from validation.common import Comparison, disc_pad, load_columns
from validation.figures import geometry, show

TITLE = "Kwan 1996, Circular thrust, single and two-layer pads"
SOURCE = (
    "Y. B. P. Kwan, Processing and fluid flow characteristics of hot isostatically "
    "pressed porous alumina for aerostatic bearing applications, PhD thesis, "
    "Cranfield University, 1996, chapters 10 and 11"
)
KIND = "measurement"
JOURNAL = "PhD thesis, Cranfield University"
MATERIAL = "alumina"
RELATED = [
    "Y. B. P. Kwan, J. Corbett, A simplified method for the correction of "
    "velocity slip and inertia effects in porous aerostatic thrust bearings, "
    "Tribology International 31 (1998) 779-786, doi:10.1016/S0301-679X(98)00101-7",
    "Y. B. P. Kwan, J. Corbett, Porous aerostatic bearings: an updated review, "
    "Wear 222 (1998) 69-73, doi:10.1016/S0043-1648(98)00285-3",
]
# parameter, value, where the reference gives it, and a mark for what it does
# not give: assumed, estimated or fitted
PARAMETERS = [
    ("Pad diameter", "40 mm, both pads", "p. 165", ""),
    ("Single-layer pad", "7 µm alumina, porosity 0.208", "p. 176", ""),
    ("Single-layer thickness", "6 mm, as the two-layered pad", "not given", "assumed"),
    (
        "Single-layer permeability",
        "4.75e-15 m², Darcy; measured before the tests",
        "p. 176; 5.04e-15 m² over the face after them, p. 178",
        "",
    ),
    (
        "Two-layered pad",
        "slip-cast layer 0.44 mm, tape-cast layer 0.09 mm, substrate 5.47 mm; "
        "6 mm in total",
        "pp. 173, 178-179",
        "",
    ),
    (
        "Two-layered permeability",
        "2.19e-16, 9.85e-16 and 2.68e-13 m², in series: 2.83e-15 m² over 6 mm",
        "pp. 178-179",
        "",
    ),
    (
        "Restrictor model",
        "column through the thickness: the closed form for Darcy flow",
        "whole back fed, rim sealed with silicone, p. 166",
        "",
    ),
    (
        "Back of the pad",
        "fed over the whole face; the narrow shoulder that carries the pad is left out",
        "shoulder width not given, p. 166",
        "assumed",
    ),
    ("Supply pressure", "1 to 5 bar gauge", "Figs. 10.12 to 10.17", ""),
    ("Ambient, gas", "101325 Pa, air at 20 °C", "not given", "assumed"),
    (
        "Gap",
        "as measured, zeroed in contact before every point",
        "p. 168",
        "",
    ),
    (
        "Equivalent clearance, single layer",
        "3 µm added to the gap in the flow",
        "the reference's estimate for slip at the porous face, p. 194",
        "",
    ),
    (
        "Equivalent clearance, two layers",
        "3.75 µm added to the gap in the flow",
        "measured on a slip-cast specimen, Fig. 11.2, p. 188",
        "",
    ),
    (
        "Debris on the two-layered face",
        "1.4 µm proud of the face: not added, as in the reference's "
        "Figs. 11.3 and 11.5",
        "p. 184",
        "",
    ),
    (
        "Face and plate",
        "flat and parallel",
        "plate convex by 0.6 µm over 40 mm, pads ground slightly concave, p. 192",
        "assumed",
    ),
    ("W0", "π r² (supply − ambient)", "Figs. 11.3, 11.5 and 11.10", ""),
    (
        "Reference measurement",
        "digitised from scanned figures",
        "Figs. 10.12 to 10.14, 10.17, 11.3, 11.5, 11.8 and 11.10, pp. 177-195",
        "",
    ),
]

VERDICTS = {
    "darcy": "Prediction with the measured gap as the film thickness.",
    "estimate": "Prediction with the equivalent clearance estimated by the reference.",
    "clearance": "Prediction with the equivalent clearance measured on a "
    "separate specimen.",
}

DATA = Path(__file__).with_name("data")
RADIUS = 20.0e-3  # 40 mm pad, p. 165
PA = 101325.0
BAR = 1.0e5
THICKNESS = 6.0e-3
SINGLE = core.Porous(kappa=4.75e-15, hp=THICKNESS)
# (thickness m, permeability m², inertia permeability m), pp. 178-179
_LAYERS = (
    (0.44e-3, 2.19e-16, 3.28e-14),
    (0.09e-3, 9.85e-16, 1.25e-10),
    (5.47e-3, 2.68e-13, 1.72e-7),
)
# in series: p² differences add, so thickness over permeability adds, and
TWO_LAYER = core.Porous(
    kappa=THICKNESS / sum(t / k for t, k, _ in _LAYERS), hp=THICKNESS
)
CLEARANCE = {"single": 3.0e-6, "two": 3.75e-6}  # pp. 194 and 188
CONTACT = 0.05e-6  # film where the measured gap is zero or below
PADS = {"single": SINGLE, "two": TWO_LAYER}
# the solutions of each pad: Darcy at the measured gap, with the equivalent
# clearance
VARIANTS = {
    "single": ("darcy", "estimate"),
    "two": ("darcy", "clearance"),
}
STYLES = {
    "darcy": "-",
    "estimate": "--",
    "clearance": "--",
}
LABELS = {
    "darcy": "Darcy",
    "estimate": "gap + 3 µm",
    "clearance": "gap + 3.75 µm",
}
# the same in the legends, written out
LEGEND = {
    "darcy": "measured gap",
    "estimate": "gap + equivalent clearance",
    "clearance": "gap + equivalent clearance",
}
# the disc mesh of the face, drawn for the pad; the solutions are the closed form
NREFS, RADIAL = 2, 3


def restrictor(pad: str, variant: str):
    porous = PADS[pad]
    if variant in ("estimate", "clearance"):
        porous = replace(porous, equivalent_clearance=CLEARANCE[pad])
    return porous


@functools.cache
def _film(pad: str, ps_bar: float, variant: str):
    return disc_pad(
        RADIUS, restrictor(pad, variant), PA + ps_bar * BAR, PA,
        nrefs=NREFS, radial=RADIAL,
    )  # fmt: skip


@functools.cache
def _load(pad: str, ps_bar: float, variant: str, gap: float) -> float:
    """Load in N at one film thickness gap (m)."""
    gap = max(gap, CONTACT)
    porous = restrictor(pad, variant)
    return reference.circular_pad(
        RADIUS, gap, porous=porous, ps=PA + ps_bar * BAR, pa=PA
    ).load


def load(pad, ps_bar, variant, gaps_um) -> np.ndarray:
    return np.array([_load(pad, ps_bar, variant, float(g) * 1e-6) for g in gaps_um])


def w0(ps_bar: float) -> float:
    return np.pi * RADIUS**2 * ps_bar * BAR


def stiffness(pad, ps_bar, variant, gaps_um) -> np.ndarray:
    """-dW/dh in N/µm by central difference, ±0.05 µm."""
    gaps = np.maximum(np.asarray(gaps_um, float), 0.1)
    return (
        load(pad, ps_bar, variant, gaps - 0.05)
        - load(pad, ps_bar, variant, gaps + 0.05)
    ) / 0.1


@functools.cache
def profile(pad: str, ps_bar: float, variant: str, gap_um: float):
    """Radius in mm and gauge pressure in bar."""
    gap = gap_um * 1e-6
    flat = reference.circular_pad(
        RADIUS, gap, porous=restrictor(pad, variant), ps=PA + ps_bar * BAR, pa=PA
    )
    return flat.x * 1e3, (flat.p - PA) / BAR


# rms deviation when last looked at, rounded up
TOLERANCE = {
    "single layer, 1 bar: load, Darcy": 0.44,
    "single layer, 1 bar: load, gap + 3 µm": 0.16,
    "single layer, 1.5 bar: load, Darcy": 0.29,
    "single layer, 1.5 bar: load, gap + 3 µm": 0.25,
    "single layer, 2.5 bar: load, Darcy": 0.18,
    "single layer, 2.5 bar: load, gap + 3 µm": 0.14,
    "single layer, 3 bar: load, Darcy": 0.16,
    "single layer, 3 bar: load, gap + 3 µm": 0.13,
    "single layer, 3.5 bar: load, Darcy": 0.13,
    "single layer, 3.5 bar: load, gap + 3 µm": 0.17,
    "single layer, 4 bar: load, Darcy": 0.14,
    "single layer, 4 bar: load, gap + 3 µm": 0.12,
    "two layers, 4 bar: W/W0, Darcy": 1.26,
    "two layers, 4 bar: W/W0, gap + 3.75 µm": 0.45,
    "two layers, 2 bar: W/W0, Darcy": 1.27,
    "two layers, 2 bar: W/W0, gap + 3.75 µm": 0.35,
    "single layer, 2 bar: W/W0, Darcy": 0.19,
    "single layer, 2 bar: W/W0, gap + 3 µm": 0.20,
    "two layers, 3 bar: load, Darcy": 1.04,
    "two layers, 3 bar: load, gap + 3.75 µm": 0.22,
    "two layers, 5 bar: load, Darcy": 0.82,
    "two layers, 5 bar: load, gap + 3.75 µm": 0.17,
    "two layers, 2 bar: stiffness, Darcy": 2.40,
    "two layers, 2 bar: stiffness, gap + 3.75 µm": 0.92,
    "two layers, 4 bar: stiffness, Darcy": 1.61,
    "two layers, 4 bar: stiffness, gap + 3.75 µm": 0.70,
    "single layer, 2 bar, 5 µm: pressure, Darcy": 0.20,
    "single layer, 2 bar, 5 µm: pressure, gap + 3 µm": 0.05,
    "single layer, 2 bar, 9 µm: pressure, Darcy": 0.08,
    "single layer, 2 bar, 9 µm: pressure, gap + 3 µm": 0.12,
    "two layers, 4 bar, 2.5 µm: pressure, Darcy": 0.38,
    "two layers, 4 bar, 2.5 µm: pressure, gap + 3.75 µm": 0.09,
    "two layers, 4 bar, 5 µm: pressure, Darcy": 0.39,
    "two layers, 4 bar, 5 µm: pressure, gap + 3.75 µm": 0.09,
    "two layers, 4 bar, 7.5 µm: pressure, Darcy": 0.32,
    "two layers, 4 bar, 7.5 µm: pressure, gap + 3.75 µm": 0.08,
}

PRESSURES_SINGLE = (1.0, 1.5, 2.5, 3.0, 3.5, 4.0)  # Fig. 10.12; 2 bar from Fig. 11.10
RATIO_FILES = {
    ("two", 4.0): ("fig11_3_load_ratio_4bar.csv", "Fig. 11.3, p. 189"),
    ("two", 2.0): ("fig11_5_load_ratio_2bar.csv", "Fig. 11.5, p. 190"),
    ("single", 2.0): ("fig11_10_load_ratio_2bar.csv", "Fig. 11.10, p. 195"),
}
LOAD_FILES = {
    3.0: "fig10_14_load_two_layer_3bar.csv",
    5.0: "fig10_14_load_two_layer_5bar.csv",
}
PROFILE_FILES = {5.0: "fig10_13_profile_5um.csv", 9.0: "fig10_13_profile_9um.csv"}
PAD_NAMES = {"single": "single layer", "two": "two layers"}


def _comparison(name, unit, x_label, x, measured, model, variant, where, **kw):
    return Comparison(
        name, unit, x_label, x, measured, model,
        tolerance=TOLERANCE[name], verdict=VERDICTS[variant],
        where=where, digitised=True, **kw,
    )  # fmt: skip


def _columns(path) -> dict:
    """load_columns for a file with empty fields (a point the reference
    leaves unmarked): NaN."""
    lines = [s for s in Path(path).read_text().splitlines() if not s.startswith("#")]
    header, *rows = (s.split(",") for s in lines)
    body = np.array([[float(v) if v else np.nan for v in r] for r in rows])
    return {name.strip(): body[:, k] for k, name in enumerate(header)}


def comparisons() -> list:
    out = []
    gap_label = "measured gap [µm]"
    single = _columns(DATA / "fig10_12_load.csv")
    for ps in PRESSURES_SINGLE:
        # the points the reference reports as marginal are drawn, not compared
        pick = (single["ps_bar"] == ps) & (single["stable"] == 1)
        for v in VARIANTS["single"]:
            out.append(_comparison(
                f"single layer, {ps:g} bar: load, {LABELS[v]}", "N", gap_label,
                single["gap_um"][pick], single["load_n"][pick],
                load("single", ps, v, single["gap_um"][pick]), v,
                "Fig. 10.12, p. 177",
            ))  # fmt: skip
    for (pad, ps), (file, where) in RATIO_FILES.items():
        d = _columns(DATA / file)
        for v in VARIANTS[pad]:
            out.append(_comparison(
                f"{PAD_NAMES[pad]}, {ps:g} bar: W/W0, {LABELS[v]}", "-", gap_label,
                d["gap_um"], d["load_ratio"],
                load(pad, ps, v, d["gap_um"]) / w0(ps), v, where,
            ))  # fmt: skip
    for ps, file in LOAD_FILES.items():
        d = load_columns(DATA / file)
        for v in VARIANTS["two"]:
            out.append(_comparison(
                f"two layers, {ps:g} bar: load, {LABELS[v]}", "N", gap_label,
                d["gap_um"], d["load_n"], load("two", ps, v, d["gap_um"]), v,
                "Fig. 10.14, p. 180",
            ))  # fmt: skip
    k = load_columns(DATA / "fig11_8_stiffness.csv")
    for ps in (2.0, 4.0):
        pick = k["ps_bar"] == ps
        for v in VARIANTS["two"]:
            out.append(_comparison(
                f"two layers, {ps:g} bar: stiffness, {LABELS[v]}", "N/µm", gap_label,
                k["gap_um"][pick], k["stiffness_n_per_um"][pick],
                stiffness("two", ps, v, k["gap_um"][pick]), v, "Fig. 11.8, p. 193",
            ))  # fmt: skip
    for gap, file in PROFILE_FILES.items():
        d = load_columns(DATA / file)
        for v in VARIANTS["single"]:
            r, p = profile("single", 2.0, v, gap)
            out.append(_comparison(
                f"single layer, 2 bar, {gap:g} µm: pressure, {LABELS[v]}", "bar",
                "radial position [mm]", d["r_mm"], d["p_bar"],
                np.interp(np.abs(d["r_mm"]), r, p), v, "Fig. 10.13, p. 177",
                scale=2.0,
            ))  # fmt: skip
    d = load_columns(DATA / "fig10_17_profiles.csv")
    # the 10 µm profile of Fig. 10.17 is left out: the profiles of both pads
    # share one legend, and five film thicknesses would need a fifth colour
    for gap in (2.5, 5.0, 7.5):
        pick = d["gap_um"] == gap
        for v in VARIANTS["two"]:
            r, p = profile("two", 4.0, v, gap)
            out.append(_comparison(
                f"two layers, 4 bar, {gap:g} µm: pressure, {LABELS[v]}", "bar",
                "radial position [mm]", d["r_mm"][pick], d["p_bar"][pick],
                np.interp(np.abs(d["r_mm"][pick]), r, p), v, "Fig. 10.17, p. 181",
                scale=4.0,
            ))  # fmt: skip
    return out


# One colour per supply pressure [bar] in every figure. Eight pressures and
# four colours: 1 and 5 bar share one, as no figure has both (1 bar is only
# on the single-layer pad, 5 bar only on the two-layered one); the 1.5, 2.5
# and 3.5 bar of Fig. 10.12 take the colours in order in a panel and legend
# of their own.
PRESSURE_COLOURS = {2.0: "blue", 4.0: "red", 3.0: "black", 5.0: "magenta",
                    1.0: "magenta", 1.5: "blue", 2.5: "red", 3.5: "black"}  # fmt: skip
# One colour per film thickness [µm] of the profiles of both pads
GAP_COLOURS = {2.5: "blue", 5.0: "red", 7.5: "black", 9.0: "magenta"}
# and one marker for each, with the colour, in every figure
PRESSURE_MARKERS = {2.0: "o", 4.0: "^", 3.0: "s", 5.0: "D",
                    1.0: "D", 1.5: "o", 2.5: "^", 3.5: "s"}  # fmt: skip
GAP_MARKERS = {2.5: "o", 5.0: "^", 7.5: "s", 9.0: "D"}


def _legend(fig, rows, title=None, height=None):
    """Legend above the panels of fig (a figure or a subfigure): one row per
    series, its reference measurement first and its present solutions after;
    labels shared by several panels appear once. Empty rows up to height, so
    that subfigures side by side keep panels of one height."""
    found = {}
    for a in fig.axes:
        for handle, label in zip(*a.get_legend_handles_labels(), strict=True):
            found.setdefault(label, handle)
    unique = []
    for row in rows:
        if row not in unique:
            unique.append(row)
    width = max(len(r) for r in unique)
    blank = plt.Line2D([], [], linestyle="none")
    unique = [list(r) + [None] * (width - len(r)) for r in unique]
    unique += [[None] * width] * ((height or 0) - len(unique))
    entries = [r[k] for k in range(width) for r in unique]
    fig.legend(
        [found[e] if e else blank for e in entries], [e or "" for e in entries],
        loc="outside upper center", ncol=width, fontsize=7, frameon=False,
        title=title, title_fontsize=8,
    )  # fmt: skip


def _stacked(figsize):
    """A figure of two panels one above the other, each with a legend of its
    own above it: (figure, subfigures, axes)."""
    fig = plt.figure(figsize=figsize, layout="constrained")
    subs = fig.subfigures(2, 1)
    return fig, subs, [sub.subplots() for sub in subs]


def _series(ax, x, y, marker, colour, label, pad, curve):
    """Measured points and the present solutions (line style by variant) of
    one series, in its colour; curve(variant) gives (x, y) of a solution.
    Returns the labels of its legend row."""
    row = [f"reference measurement, {label}"]
    ax.plot(x, y, marker, color=colour, mfc="none", ms=4.5, label=row[0])
    for v in VARIANTS[pad]:
        cx, cy = curve(v)
        row.append(f"present solution, {label}, {LEGEND[v]}")
        ax.plot(cx, cy, STYLES[v], color=colour, lw=1.2, label=row[-1])
    return row


GRID_UM = np.concatenate([np.linspace(0.0, 2.0, 9), np.linspace(2.5, 36.0, 68)])


def _load_panel(ax, pad, series, ratio=False):
    """series: (ps, measured gaps, measured values, label)."""
    rows = []
    for ps, x, y, label in series:
        top = max(x.max() * 1.05, 6.0)
        gaps = GRID_UM[GRID_UM <= top]
        scale = 1.0 / w0(ps) if ratio else 1.0
        rows.append(_series(
            ax, x, y, PRESSURE_MARKERS[ps], PRESSURE_COLOURS[ps], label, pad,
            lambda v, ps=ps, gaps=gaps, s=scale: (gaps, load(pad, ps, v, gaps) * s),
        ))  # fmt: skip
    ax.set_xlim(left=0.0)
    ax.set_ylim(bottom=0.0)
    ax.set_xlabel("Measured gap [µm]", fontsize=9)
    ax.set_ylabel("W / W0 [-]" if ratio else "Load [N]", fontsize=9)
    return rows


def figure(comparisons):
    """Figs. 10.12, 10.13, 10.14, 10.17, 11.3, 11.5, 11.8 and 11.10 of the
    reference. Figs. 11.1, 11.4 and 11.9 draw the points of Figs. 11.3, 11.5
    and 11.10 against bearing numbers; Figs. 11.6 and 11.11 those of
    Figs. 10.17 and 10.13; Figs. 10.15 and 10.16 the tilt of the pad."""
    by_name = {c.name: c for c in comparisons}

    def measured(name):
        c = by_name[name]
        return c.x, c.measured

    # Fig. 10.12: the integer supply pressures left, the others right, each
    # with a legend of its own (the colours repeat between them); lighter the
    # points not compared: reported as marginal, or left unmarked (NaN)
    single, subs, axes = _stacked((10.5, 10.0))
    ratio = _columns(DATA / RATIO_FILES["single", 2.0][0])
    points = _columns(DATA / "fig10_12_load.csv")
    marginal = "reference measurement, reported as marginal"
    for sub, ax, pressures in zip(
        subs, axes, ((1.0, 2.0, 3.0, 4.0), (1.5, 2.5, 3.5)), strict=True
    ):
        series = []
        for ps in pressures:
            if ps == 2.0:
                stable = ratio["stable"] == 1
                x, y = ratio["gap_um"], ratio["load_ratio"] * w0(ps)
                lx, ly = x[~stable], y[~stable]
                x, y = x[stable], y[stable]
            else:
                x, y = measured(f"single layer, {ps:g} bar: load, Darcy")
                other = (points["ps_bar"] == ps) & (points["stable"] != 1)
                lx, ly = points["gap_um"][other], points["load_n"][other]
            ax.plot(lx, ly, PRESSURE_MARKERS[ps], color=PRESSURE_COLOURS[ps],
                    mfc="none", ms=4.5, alpha=0.4)  # fmt: skip
            series.append((ps, x, y, f"{ps:g} bar"))
        rows = _load_panel(ax, "single", series)
        ax.plot([], [], "o", color="grey", mfc="none", ms=4.5, alpha=0.4,
                label=marginal)  # fmt: skip
        _legend(sub, rows + [[marginal]], height=5)
        ax.set_ylim(0.0, 500.0)
        ax.set_xlim(0.0, 36.0)

    # Figs. 11.5 and 11.3: load over W0 of the two-layered pad
    ratios, ax = plt.subplots(figsize=(10.0, 4.8), constrained_layout=True)
    series = []
    for ps in (2.0, 4.0):
        x, y = measured(f"two layers, {ps:g} bar: W/W0, Darcy")
        series.append((ps, x, y, f"{ps:g} bar"))
    rows = _load_panel(ax, "two", series, ratio=True)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlim(0.0, 31.0)
    _legend(ratios, rows)

    # Fig. 10.14 in N: 2 and 4 bar from Figs. 11.5 and 11.3, 3 and 5 bar from 10.14
    two, axes = plt.subplots(1, 2, figsize=(10.5, 5.0), constrained_layout=True)
    rows = {}
    for ax, pressures in zip(axes, ((2.0, 4.0), (3.0, 5.0)), strict=True):
        series = []
        for ps in pressures:
            if ps in (2.0, 4.0):
                x, y = measured(f"two layers, {ps:g} bar: W/W0, Darcy")
                y = y * w0(ps)
            else:
                x, y = measured(f"two layers, {ps:g} bar: load, Darcy")
            series.append((ps, x, y, f"{ps:g} bar"))
        panel = _load_panel(ax, "two", series)
        rows.update(zip(pressures, panel, strict=True))
        ax.set_ylim(0.0, 700.0)
    axes[0].set_xlim(0.0, 30.0)
    axes[1].set_xlim(0.0, 13.0)
    axes[0].set_title("2 and 4 bar: points of Figs. 11.5 and 11.3", fontsize=9)
    axes[1].set_title("3 and 5 bar: points of Fig. 10.14", fontsize=9)
    _legend(two, [rows[ps] for ps in sorted(rows)])

    # Figs. 10.13 and 10.17: pressure across the diameter; one film thickness
    # keeps its marker and colour on both pads
    profiles, axes = plt.subplots(1, 2, figsize=(11.0, 5.0), constrained_layout=True)
    rows = {}
    for ax, pad, ps, gaps, number in (
        (axes[0], "single", 2.0, (5.0, 9.0), "10.13"),
        (axes[1], "two", 4.0, (2.5, 5.0, 7.5), "10.17"),
    ):
        for gap in gaps:
            x, y = measured(
                f"{PAD_NAMES[pad]}, {ps:g} bar, {gap:g} µm: pressure, Darcy"
            )

            def curve(v, gap=gap, pad=pad, ps=ps):
                r, p = profile(pad, ps, v, gap)
                return np.concatenate([-r[::-1], r]), np.concatenate([p[::-1], p])

            rows[gap] = _series(
                ax, x, y, GAP_MARKERS[gap], GAP_COLOURS[gap], f"{gap:g} µm", pad,
                curve,
            )  # fmt: skip
        ax.set_xlim(-20.5, 20.5)
        ax.set_ylim(0.0, ps)
        ax.set_xlabel("Radial position [mm]", fontsize=9)
        ax.set_ylabel("Gauge pressure [bar]", fontsize=9)
        ax.set_title(
            f"{PAD_NAMES[pad].capitalize()}, {ps:g} bar: Fig. {number}", fontsize=9
        )
    _legend(profiles, [rows[g] for g in sorted(rows)])

    # Fig. 11.8, stiffness of the two-layered pad, next to Fig. 11.10, load
    # over W0 of the single-layer pad
    stiff, (ax, right) = plt.subplots(
        1, 2, figsize=(10.5, 4.8), constrained_layout=True
    )
    rows = []
    gaps = np.linspace(0.1, 23.0, 70)
    for ps in (2.0, 4.0):
        x, y = measured(f"two layers, {ps:g} bar: stiffness, Darcy")
        rows.append(_series(
            ax, x, y, PRESSURE_MARKERS[ps], PRESSURE_COLOURS[ps], f"{ps:g} bar",
            "two", lambda v, ps=ps: (gaps, stiffness("two", ps, v, gaps)),
        ))  # fmt: skip
    ax.set_xlim(0.0, 25.0)
    ax.set_ylim(0.0, None)
    ax.set_xlabel("Measured gap [µm]", fontsize=9)
    ax.set_ylabel("Stiffness [N/µm]", fontsize=9)
    ax.set_title("Two layers: Fig. 11.8", fontsize=9)
    x, y = measured("single layer, 2 bar: W/W0, Darcy")
    rows += _load_panel(right, "single", [(2.0, x, y, "2 bar")], ratio=True)
    right.set_ylim(0.0, 1.05)
    right.set_xlim(0.0, 31.0)
    right.set_title("Single layer: Fig. 11.10", fontsize=9)
    _legend(stiff, rows)

    return {
        "Figs. 11.5 and 11.3 of the reference: load over W0 of the two-layered "
        "pad; in units in Fig. 10.14. Equivalent clearance 3.75 µm.": ratios,
        "Fig. 10.12 of the reference: single-layer pad; the 2 bar points are "
        "those of Fig. 11.10. Lighter: reported as marginal, or for 3 bar beyond "
        "23 µm and 2 bar at 24 to 28 µm left unmarked; not compared. Equivalent "
        "clearance 3 µm.": single,
        "Fig. 10.14 of the reference: two-layered pad. Equivalent clearance "
        "3.75 µm.": two,
        "Figs. 10.13 and 10.17 of the reference: pressure across the "
        "diameter. Equivalent clearance 3 µm on the single-layer pad, 3.75 µm "
        "on the two-layered one.": profiles,
        "Figs. 11.8 and 11.10 of the reference: stiffness of the two-layered "
        "pad, and load over W0 of the single-layer one. Equivalent clearance "
        "3.75 µm and 3 µm.": stiff,
        "Pad face; the solutions are the closed form along the radius.": geometry(
            _film("two", 4.0, "darcy")
        ),
    }


if __name__ == "__main__":
    show(comparisons, figure)
