"""Gargiulo and Gilmour 1968: graphite thrust pads fed through part of their back.

Two pads: one fed through a central manifold over 75 % of its back (Figs. 9
and 10), and a design example fed through a central hole and four annular
grooves (Figs. 11 to 13). Both have the rim sealed and gas spreads inside
the pad from the fed part of the back, which the reference's solution and the
volume model resolve.
"""

from functools import cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from openairbearing import core, normalise
from validation.common import Comparison, disc_pad, load_columns
from validation.figures import geometry, show

TITLE = "Gargiulo 1968, Circular thrust, central and groove feed"
SOURCE = (
    "E. P. Gargiulo Jr., P. W. Gilmour, A numerical solution for the design of "
    "externally pressurized porous gas bearings: thrust bearings, Journal of "
    "Lubrication Technology 90 (1968) 810-817, doi:10.1115/1.3601725."
)
KIND = "measurement"
JOURNAL = "Journal of Lubrication Technology"
MATERIAL = "graphite"
RELATED = [
    "R. P. Murti, Analysis of externally pressurized gas porous bearings, "
    "Journal of Lubrication Technology 96 (1974) 354-360, doi:10.1115/1.3451963 "
    "(replots Figs. 9 and 10)",
    "R. P. Murti, Effect of velocity slip in an externally pressurized porous "
    "thrust bearing working with an incompressible fluid, Journal of "
    "Lubrication Technology 98 (1976) 507-511, doi:10.1115/1.3423880 "
    "(replots Figs. 9 and 10)",
]
# parameter, value, where the reference gives it, and a mark for what it does
# not give: assumed, estimated or fitted
PARAMETERS = [
    ("Pad diameter, thickness", "2.50 in, 0.25 in (63.5 mm, 6.35 mm)", "p. 816", ""),
    (
        "Feed",
        "central manifold of 2.16 in diameter (75 % of the face); back sealed "
        "outside it, rim sealed",
        "p. 816; boundary conditions (33), p. 814",
        "",
    ),
    (
        "Permeability",
        "1.68e-11 in² (1.08e-14 m²), isotropic",
        "p. 816, measured on the whole pad with nitrogen; isotropy assumed there",
        "",
    ),
    ("Gas", "nitrogen", "p. 816", ""),
    (
        "Gas temperature",
        "20 °C; the dimensionless results do not depend on it",
        "not given",
        "assumed",
    ),
    ("Supply pressure", "three times ambient", "Figs. 9 and 10, p. 815", ""),
    ("Ambient pressure", "101325 Pa", "not given", "assumed"),
    (
        "Bearing number",
        "12 Ro² kz/(H c³); the gap of each point follows from it with the "
        "stated permeability and dimensions",
        "p. 810",
        "",
    ),
    (
        "Face and runner",
        "flat, smooth, parallel",
        "roughness estimated at 50 µin, p. 816",
        "assumed",
    ),
    (
        "Design example",
        "5.0 in diameter, 0.5 in thick, fed through a central hole of 0.125 in "
        "radius and four grooves 0.25 in wide centred at 0.5, 1.0, 1.5 and 2.0 in "
        "radius; rim sealed",
        "Fig. 11, p. 816",
        "",
    ),
    (
        "Design example, permeability",
        "that of the first pad; the dimensionless results do not depend on it",
        "not given",
        "assumed",
    ),
    (
        "Design example, supply pressure",
        "2.33, 3.0 and 7.67 times ambient",
        "Figs. 12 and 13, pp. 816-817",
        "",
    ),
    (
        "Restrictor",
        "Darcy flow in the whole pad from the fed part of the back, as the "
        "reference's solution",
        "p. 811",
        "",
    ),
    (
        "Reference measurement and solution",
        "digitised from raster figures",
        "Figs. 9, 10, 12 and 13, pp. 815-817",
        "",
    ),
]

DATA = Path(__file__).with_name("data")
INCH = 0.0254
PA = 101325.0
GAS = core.NITROGEN
KAPPA = 1.68e-11 * INCH**2  # p. 816
# the pad of Figs. 9 and 10 (p. 816)
R_PAD = 1.25 * INCH
R_SUPPLY = 1.08 * INCH
THICKNESS = 0.25 * INCH
# the design example of Figs. 11 to 13 (Fig. 11, p. 816): a central hole and
# four annular grooves in the back
R_DESIGN = 2.5 * INCH
THICKNESS_DESIGN = 0.5 * INCH
GROOVES = tuple(
    (a * INCH, b * INCH)
    for a, b in (
        (0.0, 0.125),
        (0.375, 0.625),
        (0.875, 1.125),
        (1.375, 1.625),
        (1.875, 2.125),
    )
)
# The disc mesh: nrefs and the refinement along the radius (meshes.disc).
# Against nrefs 3 and radial 5, load and flow of the volume model at bearing
# numbers 1, 10 and 100 move by under 0.3 % on the design example and 0.1 %
# on the central-feed pad (Nov 2026); radial 2 would move them by 1 %.
NREFS = 2
RADIAL = 3

VERDICTS = {
    "measured": "Prediction from the stated inputs; the film thickness "
    "follows from the bearing number.",
    "code": "Code to code on the same equations; the reference solution is digitised.",
    "code_flow": "Code to code on the same equations, flow; the reference "
    "solution is digitised.",
}

PADS = {
    "central": {"radius": R_PAD, "hp": THICKNESS},
    "design": {"radius": R_DESIGN, "hp": THICKNESS_DESIGN},
}


def _fed(pad: str):
    """True on the fed part of the back of a pad, as a function of x = (x, y)."""
    if pad == "central":
        return lambda x: np.hypot(x[0], x[1]) <= R_SUPPLY + 1e-9
    return lambda x: (
        sum(
            (np.hypot(x[0], x[1]) >= a - 1e-9) & (np.hypot(x[0], x[1]) <= b + 1e-9)
            for a, b in GROOVES
        )
        > 0
    )


def _rings(pad: str) -> tuple:
    if pad == "central":
        return (R_SUPPLY,)
    return tuple(r for groove in GROOVES for r in groove if r > 0.0)


@cache
def film(pad: str, model: str, ps_ratio: float):
    """One pad, moving axially only: Darcy flow in the whole pad, fed through
    the fed part of its back, rim sealed."""
    if model != "volume":
        raise ValueError(f"{model!r}: this case solves the pad as a volume only.")
    spec = PADS[pad]
    porous = core.Porous(
        kappa=KAPPA, hp=spec["hp"], model="volume", feed_area=_fed(pad)
    )
    return disc_pad(
        spec["radius"],
        porous,
        ps_ratio * PA,
        PA,
        gas=GAS,
        rings=_rings(pad),
        nrefs=NREFS,
        radial=RADIAL,
    )


def gap(pad: str, bearing_number):
    """Film thickness, m, of the reference's bearing number 12 Ro² kz/(H c³)."""
    spec = PADS[pad]
    return normalise.gap_of_feeding_parameter(
        bearing_number, kappa=KAPPA, hp=spec["hp"], radius=spec["radius"]
    )


def full_flow(pad: str, ps_ratio: float) -> float:
    """Mass flow of the pad fed over its whole back with the face at ambient,
    kg/s: the reference's normal of the flow (p. 813)."""
    spec = PADS[pad]
    area = np.pi * spec["radius"] ** 2
    return KAPPA / spec["hp"] * area * (GAS.phi(ps_ratio * PA) - GAS.phi(PA))


@cache
def solve(pad: str, model: str, ps_ratio: float, bearing_number: float) -> tuple:
    """Dimensionless load and flow as the reference defines them."""
    state = core.solve_static(film(pad, model, ps_ratio), [gap(pad, bearing_number)])
    area = np.pi * PADS[pad]["radius"] ** 2
    load = normalise.load_over_gauge_supply(
        state.force("h"), ps=ps_ratio * PA, pa=PA, area=area
    )
    flow = normalise.flow_over_free_flow(
        state.flow_supply, free_flow=full_flow(pad, ps_ratio)
    )
    return float(load.values), float(flow.values)


MODELS = {"volume": "volume"}
# rms deviation when last looked at, rounded up
TOLERANCE = {
    ("central", "load", "measured", "volume"): 0.15,
    ("central", "flow", "measured", "volume"): 0.87,
    # code to code: the load of the digitised curve
    ("central", "load", "solution", "volume"): 0.02,
    # code to code: the flow leaves through a narrow layer at the rim at high
    # bearing numbers; a finer mesh here moves nothing
    ("central", "flow", "solution", "volume"): 0.55,
    ("design", "load", "measured", "volume"): 0.16,
    ("design", "flow", "measured", "volume"): 0.11,
    ("design", "load", "solution", "volume"): 0.03,
    ("design", "flow", "solution", "volume"): 0.34,
}
X_LABEL = "bearing number 12 Ro² kz / (H c³)"


def _central(out):
    for quantity, fig in (("load", 9), ("flow", 10)):
        measured = load_columns(DATA / f"{quantity}_measured.csv")
        solution = load_columns(DATA / f"{quantity}_source_solution.csv")
        k = 0 if quantity == "load" else 1
        for model in MODELS:
            out.append(
                Comparison(
                    f"central feed, {quantity}, reference measurement, {model}",
                    "-",
                    X_LABEL,
                    measured["bearing_number"],
                    measured[quantity],
                    [
                        solve("central", model, 3.0, float(n))[k]
                        for n in measured["bearing_number"]
                    ],
                    tolerance=TOLERANCE["central", quantity, "measured", model],
                    verdict=VERDICTS["measured"],
                    where=f"Fig. {fig}, p. 815, experimental points",
                    digitised=True,
                )
            )
        out.append(
            Comparison(
                f"central feed, {quantity}, reference solution, volume",
                "-",
                X_LABEL,
                solution["bearing_number"],
                solution[quantity],
                [
                    solve("central", "volume", 3.0, float(n))[k]
                    for n in solution["bearing_number"]
                ],
                tolerance=TOLERANCE["central", quantity, "solution", "volume"],
                verdict=VERDICTS["code" if quantity == "load" else "code_flow"],
                where=f"Fig. {fig}, p. 815, compressible solution",
                digitised=True,
            )
        )


def _design(out):
    for quantity, fig, page in (("load", 12, 816), ("flow", 13, 817)):
        measured = load_columns(DATA / f"fig{fig}_{quantity}_design.csv")
        k = 0 if quantity == "load" else 1
        for model in MODELS:
            out.append(
                Comparison(
                    f"design, {quantity}, reference measurement, {model}",
                    "-",
                    X_LABEL,
                    measured["bearing_number"],
                    measured[quantity],
                    [
                        solve("design", model, float(p), float(n))[k]
                        for p, n in zip(
                            measured["ps_ratio"],
                            measured["bearing_number"],
                            strict=True,
                        )
                    ],
                    tolerance=TOLERANCE["design", quantity, "measured", model],
                    verdict=VERDICTS["measured"],
                    where=f"Fig. {fig}, p. {page}",
                    digitised=True,
                    extra={"ps_ratio": measured["ps_ratio"]},
                )
            )
        solution = load_columns(DATA / f"fig{fig}_{quantity}_design_solution.csv")
        ratio = solution.get("ps_ratio", np.full(solution["bearing_number"].size, 3.0))
        out.append(
            Comparison(
                f"design, {quantity}, reference solution, volume",
                "-",
                X_LABEL,
                solution["bearing_number"],
                solution[quantity],
                [
                    solve("design", "volume", float(p), float(n))[k]
                    for p, n in zip(ratio, solution["bearing_number"], strict=True)
                ],
                tolerance=TOLERANCE["design", quantity, "solution", "volume"],
                verdict=VERDICTS["code" if quantity == "load" else "code_flow"],
                where=f"Fig. {fig}, p. {page}, curves",
                digitised=True,
                extra={"ps_ratio": ratio},
            )
        )


def comparisons() -> list:
    out = []
    _central(out)
    _design(out)
    return out


# ---------------------------------------------------------------- figures

STYLES = {"volume": "-"}
LABELS = {
    "volume": "present solution",
}
# the design example: one colour and one marker per supply pressure ratio
DESIGN_COLOURS = {3.0: "blue", 7.67: "red", 2.33: "black"}
DESIGN_MARKERS = {3.0: "o", 7.67: "^", 2.33: "s"}
SIZE = 5
GRID = np.geomspace(0.15, 600.0, 25)
DESIGN_GRID = np.geomspace(1.0, 100.0, 9)


def _legend(fig, rows):
    """Legend above the panels, one row per series: the reference first, the
    present solutions on its right. rows: tuples of handles, None for a gap."""
    blank = Line2D([], [], linestyle="none")
    width = max(len(r) for r in rows)
    rows = [tuple(r) + (None,) * (width - len(r)) for r in rows]
    handles = [
        h if h is not None else blank for col in zip(*rows, strict=True) for h in col
    ]
    fig.legend(
        handles,
        [h.get_label() for h in handles],
        loc="outside upper center",
        ncol=width,
        fontsize=7,
        frameon=False,
    )


def _handle(label, colour, marker=None, style="", filled=False):
    return Line2D(
        [],
        [],
        color=colour,
        marker=marker,
        ls=style,
        lw=1.5,
        ms=SIZE,
        mfc=colour if filled else "none",
        label=label,
    )


def _central_figure(by_name, units: bool):
    """Figs. 9 and 10, dimensionless as the reference draws them, or in units:
    load in N and flow in L/min of free nitrogen over the film thickness that
    the stated permeability gives each bearing number."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.4), constrained_layout=True)
    area = np.pi * R_PAD**2
    scale = {
        "load": area * 2.0 * PA,
        "flow": full_flow("central", 3.0) / float(GAS.rho(PA)) * 6e4,
    }

    def x_of(n):
        return gap("central", np.asarray(n)) * 1e6 if units else n

    for ax, quantity, number in zip(axes, ("load", "flow"), (9, 10), strict=True):
        y = scale[quantity] if units else 1.0
        m = by_name[f"central feed, {quantity}, reference measurement, volume"]
        s = by_name[f"central feed, {quantity}, reference solution, volume"]
        ax.plot(x_of(m.x), m.measured * y, "o", color="black", mfc="none", ms=SIZE)
        ax.plot(x_of(s.x), s.measured * y, "o", color="blue", ms=SIZE)
        k = 0 if quantity == "load" else 1
        for model in MODELS:
            curve = [solve("central", model, 3.0, float(n))[k] for n in GRID]
            ax.plot(
                x_of(GRID), np.array(curve) * y, STYLES[model], color="blue", lw=1.5
            )
        if units:
            ax.set_xlabel("Film thickness [µm]", fontsize=9)
            ax.set_ylabel(
                "Load [N]" if quantity == "load" else "Flow [L/min]", fontsize=9
            )
            ax.set_xlim(0.0, 40.0)
            ax.set_ylim(bottom=0.0)
        else:
            ax.set_xscale("log")
            ax.set(xlim=(0.1, 1000.0), ylim=(0.0, 1.0))
            ax.set_xlabel("Bearing number 12 Ro² kz / (H c³) [-]", fontsize=9)
            ax.set_ylabel(
                "Load / (π Ro² (ps − pa)) [-]"
                if quantity == "load"
                else "Flow / free flow of the fully fed pad [-]",
                fontsize=9,
            )
        ax.set_title(f"Fig. {number}", fontsize=9)
    _legend(
        fig,
        [
            (
                _handle("reference measurement", "black", "o"),
                _handle("reference solution, compressible", "blue", "o", filled=True),
                _handle(LABELS["volume"], "blue", style="-"),
            ),
        ],
    )
    return fig


def _design_figure(by_name, units: bool):
    """Figs. 12 and 13: the design example, by supply pressure ratio,
    dimensionless as the reference draws them, or in units: load in N and
    flow in L/min of free nitrogen over the film thickness that each bearing
    number gives with the assumed permeability.

    The present solution is drawn at the pressure ratio of the measured
    points; the reference solution for 7.7 belongs to the series of 7.67."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.4), constrained_layout=True)
    area = np.pi * R_DESIGN**2
    rows = {}

    def x_of(n):
        return gap("design", np.asarray(n, float)) * 1e6 if units else n

    def y_scale(quantity, ratio):
        if not units:
            return 1.0
        if quantity == "load":
            return area * (ratio - 1.0) * PA
        return full_flow("design", ratio) / float(GAS.rho(PA)) * 6e4

    for ax, quantity, number in zip(axes, ("load", "flow"), (12, 13), strict=True):
        m = by_name[f"design, {quantity}, reference measurement, volume"]
        s_ = by_name[f"design, {quantity}, reference solution, volume"]
        k = 0 if quantity == "load" else 1
        for ratio, colour in DESIGN_COLOURS.items():
            pick = m.extra["ps_ratio"] == ratio
            if not np.any(pick):
                continue
            y = y_scale(quantity, ratio)
            ax.plot(
                x_of(m.x[pick]), m.measured[pick] * y, DESIGN_MARKERS[ratio],
                color=colour, mfc="none", ms=SIZE,
            )  # fmt: skip
            for model in MODELS:
                curve = [
                    solve("design", model, ratio, float(n))[k] for n in DESIGN_GRID
                ]
                ax.plot(
                    x_of(DESIGN_GRID), np.array(curve) * y, STYLES[model],
                    color=colour, lw=1.5,
                )  # fmt: skip
            rows.setdefault(
                ratio,
                [
                    _handle(
                        f"reference measurement, Ps/Pa = {ratio:g}",
                        colour,
                        DESIGN_MARKERS[ratio],
                    ),
                    None,
                    _handle(
                        f"present solution, Ps/Pa = {ratio:g}",
                        colour,
                        style="-",
                    ),
                ],
            )
        for ratio in np.unique(s_.extra["ps_ratio"]):
            pick = s_.extra["ps_ratio"] == ratio
            series = 7.67 if ratio > 7.0 else float(ratio)
            colour = DESIGN_COLOURS[series]
            y = y_scale(quantity, float(ratio))
            ax.plot(
                x_of(s_.x[pick]), s_.measured[pick] * y, DESIGN_MARKERS[series],
                color=colour, ms=SIZE,
            )  # fmt: skip
            rows[series][1] = _handle(
                f"reference solution, Ps/Pa = {series:g}",
                colour,
                DESIGN_MARKERS[series],
                filled=True,
            )
        if units:
            ax.set_xlabel("Film thickness [µm]", fontsize=9)
            ax.set_ylabel(
                "Load [N]" if quantity == "load" else "Flow [L/min]", fontsize=9
            )
            ax.set_ylim(bottom=0.0)
        else:
            ax.set_xscale("log")
            ax.set(xlim=(1.0, 100.0), ylim=(0.0, 1.0))
            ax.set_xlabel("Bearing number 12 Ro² kz / (H c³) [-]", fontsize=9)
            ax.set_ylabel(
                "Load / (π Ro² (ps − pa)) [-]"
                if quantity == "load"
                else "Flow / free flow of the fully fed pad [-]",
                fontsize=9,
            )
        ax.set_title(f"Fig. {number}", fontsize=9)
    _legend(fig, [tuple(rows[r]) for r in sorted(DESIGN_COLOURS)])
    return fig


def figure(comparisons):
    """Figs. 9, 10, 12 and 13 of the reference, then the same in units."""
    by_name = {c.name: c for c in comparisons}
    return {
        "Figs. 9 and 10 of the reference: the pad fed over the central 75 %, "
        "supply at three times ambient.": _central_figure(by_name, units=False),
        "Figs. 12 and 13 of the reference: the design example fed through a "
        "hole and four grooves.": _design_figure(by_name, units=False),
        "Figs. 9 and 10 in units, at the film thickness the stated permeability "
        "gives each bearing number.": _central_figure(by_name, units=True),
        "Figs. 12 and 13 in units, with the permeability of the first pad, "
        "which the reference does not give for this one.": _design_figure(
            by_name, units=True
        ),
        "Mesh: the face of each pad, with circles of nodes on the edges of the "
        "fed part of the back.": geometry(
            [film("central", "volume", 3.0), film("design", "volume", 3.0)],
            titles=["central feed, 75 %", "design example, hole and grooves"],
        ),
    }


if __name__ == "__main__":
    show(comparisons, figure)
