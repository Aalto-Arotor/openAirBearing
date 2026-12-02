"""Vainio et al. 2023: in-house 37 mm graphite pads, load, flow and stiffness."""

import functools
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from openairbearing import core, display, plots
from validation.common import Comparison, disc_pad, load_columns
from validation.figures import COLOURS, GEOMETRY, geometry, legend, overlay, show

TITLE = "Vainio 2023, Circular thrust, lapped faces, groove feed"
SOURCE = (
    "V. Vainio, M. Miettinen, J. Majuri, R. Theska, R. Viitala, Manufacturing and "
    "static performance of porous aerostatic bearings, Precision Engineering 84 "
    "(2023) 177-190, doi:10.1016/j.precisioneng.2023.06.014"
)
KIND = "measurement"
JOURNAL = "Precision Engineering"
MATERIAL = "graphite"
RELATED = [
    "M. Hübner et al., Behaviour of porous aerostatic bearings with various "
    "restrictor permeabilities, euspen 21st International Conference, 2021: "
    "the same pad design, with the dimensions of its feed grooves.",
]
# parameter, value, where the reference gives it, and a mark for what it does
# not give: assumed, estimated or fitted
PARAMETERS = [
    ("Graphite diameter", "37 mm", "p. 181", ""),
    ("Graphite thickness", "4.5 mm", "p. 181", ""),
    ("Samples", "T lapped and Q lapped, of nine", "Figs. 11 to 14", ""),
    ("Supply pressure", "6 bar, taken as gauge", "p. 184", "assumed"),
    ("Ambient", "101325 Pa, 20 °C", "not given", "assumed"),
    ("Flow", "free air at ambient conditions", "not given", "assumed"),
    (
        "Feed grooves",
        "two, 3 mm wide, outer diameters 17.5 and 30 mm",
        "Hübner 2021, Table 1",
        "",
    ),
    (
        "Back between the grooves and rim of the graphite",
        "sealed by the frame",
        "not given",
        "assumed",
    ),
    (
        "Permeability",
        "{kappa_t:.2f}e-15 m² (T), {kappa_q:.2f}e-15 m² (Q)",
        "short-circuit flow at 6 bar, Fig. 13",
        "fitted",
    ),
    (
        "Fitted geometry",
        "parabolic: gap + height · (r/R)², lowest gap at the centre",
        "planarity shown as surface plots, Fig. 17",
        "assumed",
    ),
    (
        "Height of the fitted geometry",
        "{height_t:.2f} µm (T), {height_q:.2f} µm (Q)",
        "least squares on the flow of Fig. 12",
        "fitted",
    ),
    ("Planarity, peak to peak", "3.75 µm (T), 7.5 µm (Q)", "Fig. 17, not used", ""),
    ("Gap", "as published, from 1 µm up", "Figs. 11, 12 and 14", ""),
    ("Accuracy of the flow sensor", "±5 % of 50 l/min", "Table 1, p. 181", ""),
    ("Accuracy of the load", "2.5 N", "Section 4.3, p. 188", ""),
]
# what the case computes and the table above shows, as last computed:
# permeability in 1e-15 m², height of the fitted geometry in µm
STORED = {"kappa_t": 2.05, "kappa_q": 2.12, "height_t": 2.64, "height_q": 5.10}

DATA = Path(__file__).with_name("data")
PA = 101325.0
PS = PA + 6e5
RADIUS = 18.5e-3
HP = 4.5e-3
AREA = np.pi * RADIUS**2
GAP_MIN_UM = 1.0
LPM = 6e4  # m³/s to L/min
SAMPLES = {"T lapped": "t_lapped", "Q lapped": "q_lapped"}
# feed grooves in the back of the graphite, inner and outer radius, m: 3 mm
# wide at outer diameters 17.5 and 30 mm (Hübner 2021, Table 1, p. 2)
GROOVES = ((5.75e-3, 8.75e-3), (12.0e-3, 15.0e-3))
LIFT = 1.5e-3  # the pad is lifted this far for the short-circuit flow, m (p. 185)
# peak-to-peak planarity from the CMM, µm (Fig. 17, p. 187)
PLANARITY = {"T lapped": 3.75, "Q lapped": 7.5}
# Accuracy of the instruments. Bearing flow sensor SMC PFM7-50-C6-E, range
# 1-50 l/min, ±5 % of full scale (Table 1, p. 181). Force transducer HBM U2B,
# 10 kN, ±1 % of full scale in the same table, but its amplifier was
# calibrated with known masses and "the maximum error on the measuring range
# during calibration was 2.5 N" (section 4.3, p. 188): the calibrated value is
# used. The length gauges (±0.2 µm) measure the gap, which is the x axis.
FLOW_ACCURACY = 0.05 * 50.0  # L/min
LOAD_ACCURACY = 2.5  # N

VERDICTS = {
    "short": "Permeability calibrated on this curve at 6 bar.",
    "flat": "Prediction with the flat geometry; permeability from the "
    "short-circuit flow.",
    "flat_stiffness": "Prediction; permeability from the short-circuit flow. "
    "The reference stiffness is a numerical derivative of its load curve.",
    "fitted_flow": "Height of the fitted geometry fitted to these points.",
    "fitted_load": "Prediction with the height fitted to the flow; the "
    "parabolic shape is assumed.",
    "fitted_stiffness": "Prediction with the height fitted to the flow. The "
    "reference stiffness is a numerical derivative of its load curve.",
    "fitted_height": "Fitted paraboloid height against the measured "
    "peak-to-peak planarity of the face.",
}


# rms deviation of the comparisons when last looked at, rounded up
TOLERANCE = {
    "flat": {
        "flow": {"T lapped": 0.35, "Q lapped": 0.46},
        "load": {"T lapped": 0.85, "Q lapped": 1.05},
        "stiffness": {"T lapped": 0.32, "Q lapped": 0.36},
    },
    "fitted": {
        "flow": {"T lapped": 0.03, "Q lapped": 0.03},  # fitted, so the residual
        "load": {"T lapped": 0.55, "Q lapped": 0.42},
        "stiffness": {"T lapped": 0.32, "Q lapped": 0.34},
    },
    "height": {"T lapped": 0.32, "Q lapped": 0.34},
}


def porous(sample: str):
    """Restrictor that passes the sample's measured short-circuit flow at 6 bar
    if its whole back is fed: the first step to the groove-fed one."""
    free = load_columns(DATA / f"{SAMPLES[sample]}_short_circuit.csv")
    at_6_bar = free["flow_lpm"][np.argmin(np.abs(free["supply_bar"] - 6.0))]
    return core.Porous.from_free_flow(at_6_bar / LPM, AREA, PS, HP, pa=PA)


def _fed(x):
    """True on the feed grooves in the back of the graphite."""
    r = np.hypot(x[0], x[1])
    return sum((r >= a - 1e-9) & (r <= b + 1e-9) for a, b in GROOVES) > 0


def _ringed(restrictor, height):
    """The pad on the disc mesh, with circles of nodes on the groove edges.

    The gap is the published gap at the centre and larger by height at the
    rim, h = gap + height (r/R)²: a face that is highest at its centre.
    """
    rings = [r for groove in GROOVES for r in groove]
    film = disc_pad(RADIUS, restrictor, PS, PA, rings=rings, nrefs=NREFS, radial=RADIAL)
    return replace(
        film, gap=lambda x, q: q[0] + height * (x[0] ** 2 + x[1] ** 2) / RADIUS**2
    )


# Eight elements around (the pad and its motion are the same all around)
# and the rings of the third refinement along the radius.
NREFS = 2
RADIAL = 3


@functools.cache
def grooved_porous(sample: str):
    """Restrictor of the groove-fed pad, from the same short-circuit flow.

    Darcy flow is in proportion to the permeability, so one solve of the
    lifted pad with the uniform-feed value gives the factor between them.
    """
    uniform = porous(sample)
    measured = uniform.free_flow(AREA, PS, PA)  # the measured flow, by calibration
    trial = replace(uniform, model="volume", feed_area=_fed)
    passed = core.solve_static(_ringed(trial, 0.0), [LIFT]).flow_normal
    return replace(trial, kappa=uniform.kappa * measured / passed)


def grooved_film(sample: str, height: float = 0.0):
    """The pad as built: fed through its two grooves, flat or with a height."""
    return _ringed(grooved_porous(sample), height)


def grooved(sample, height, gaps_um):
    """Solved states of the groove-fed pad at the published gaps."""
    film = grooved_film(sample, height)
    return [core.solve_static(film, [h * 1e-6]) for h in gaps_um]


def measured_load_flow(sample):
    """Gap in µm, load in N and flow in L/min of Figs. 11 and 12, from 1 µm."""
    data = load_columns(DATA / f"{SAMPLES[sample]}_load_flow.csv")
    keep = data["gap_um"] >= GAP_MIN_UM
    return tuple(data[k][keep] for k in ("gap_um", "load_n", "flow_lpm"))


# Where the fit of the face height starts, m: its result when last run. It is a
# start only. The fit converges to the same height from any start, and from
# this one in a single step while nothing in the case or the solver has changed.
HEIGHT_START = {"T lapped": 2.63e-6, "Q lapped": 5.09e-6}
HEIGHT_TOLERANCE = 2e-8  # m


@functools.cache
def fitted_height(sample: str) -> float:
    """Height of the fitted geometry, m, fitted to the measured flow of Fig. 12.

    Least squares on the flow of the groove-fed pad over the published gap,
    from 1 µm up. This is the one input of the case that is fitted to the
    data it is compared with.

    Gauss-Newton steps on the one unknown, the slope of the flow with the
    height taken between the last two heights tried.
    """
    gap, _, flow = measured_load_flow(sample)

    def residual(height):
        states = grooved(sample, height, gap)
        return np.array([s.flow_normal for s in states]) * LPM - flow

    height = HEIGHT_START[sample]
    r = residual(height)
    other = 1.05 * height
    r_other = residual(other)
    for _ in range(25):
        slope = (r_other - r) / (other - height)
        step = -float(slope @ r) / float(slope @ slope)
        other, r_other = height, r
        height = min(max(height + step, 0.0), 20e-6)
        if abs(step) < HEIGHT_TOLERANCE:
            return height
        r = residual(height)
    raise RuntimeError(f"The fit of the face height of {sample} did not converge.")


def fitted() -> dict:
    """The computed values of STORED, in its units."""
    out = {}
    for sample, tag in (("T lapped", "t"), ("Q lapped", "q")):
        out[f"kappa_{tag}"] = grooved_porous(sample).kappa * 1e15
        out[f"height_{tag}"] = fitted_height(sample) * 1e6
    return out


def comparisons() -> list:
    out = []
    for sample, stem in SAMPLES.items():
        # Darcy flow: the short-circuit curve is the same for any feed that
        # passes the measured flow at 6 bar
        restrictor = porous(sample)
        free = load_columns(DATA / f"{stem}_short_circuit.csv")
        keep = free["supply_bar"] > 0.9  # below 1 bar the flow is under 0.2 L/min
        bar, measured = free["supply_bar"][keep], free["flow_lpm"][keep]
        model = [restrictor.free_flow(AREA, PA + p * 1e5, PA) * LPM for p in bar]
        out.append(
            Comparison(
                f"short-circuit flow, {sample}", "L/min", "supply pressure [bar]",
                bar, measured, model, tolerance=0.13, verdict=VERDICTS["short"],
                where="Fig. 13, p. 185", digitised=True,
                extra={"uncertainty": FLOW_ACCURACY},
            )
        )  # fmt: skip

        gap, load, flow = measured_load_flow(sample)
        stiff = load_columns(DATA / f"{stem}_stiffness.csv")
        height = fitted_height(sample)
        for geometry_, rise, keys in (
            ("flat", 0.0, ("flat", "flat", "flat_stiffness")),
            ("fitted", height, ("fitted_flow", "fitted_load", "fitted_stiffness")),
        ):
            flow_key, load_key, stiffness_key = keys
            states = grooved(sample, rise, gap)
            film = grooved_film(sample, rise)
            marker = TOLERANCE[geometry_]
            tag = f"{sample}, {geometry_} geometry"
            out.append(
                Comparison(
                    f"flow, {tag}", "L/min", "published air gap [µm]", gap, flow,
                    [s.flow_normal * LPM for s in states],
                    tolerance=marker["flow"][sample],
                    verdict=VERDICTS[flow_key], where="Fig. 12, p. 184",
                    digitised=True, extra={"uncertainty": FLOW_ACCURACY},
                )
            )  # fmt: skip
            out.append(
                Comparison(
                    f"load, {tag}", "N", "published air gap [µm]", gap, load,
                    [s.force("h") for s in states],
                    tolerance=marker["load"][sample],
                    verdict=VERDICTS[load_key], where="Fig. 11, p. 184",
                    digitised=True, extra={"uncertainty": LOAD_ACCURACY},
                )
            )  # fmt: skip
            model = [
                core.stiffness(film, [h * 1e-6])[0, 0] * 1e-6 for h in stiff["gap_um"]
            ]
            out.append(
                Comparison(
                    f"stiffness, {tag}", "N/µm", "published air gap [µm]",
                    stiff["gap_um"], stiff["k_n_per_um"], model,
                    tolerance=marker["stiffness"][sample],
                    verdict=VERDICTS[stiffness_key], where="Fig. 14, p. 185",
                    digitised=True,
                )
            )  # fmt: skip
        out.append(
            Comparison(
                f"height of the fitted geometry, {sample}", "µm",
                "measured peak-to-peak planarity [µm]", [PLANARITY[sample]],
                [PLANARITY[sample]], [height * 1e6],
                tolerance=TOLERANCE["height"][sample],
                verdict=VERDICTS["fitted_height"], where="Fig. 17, p. 187",
            )
        )  # fmt: skip
    return out


def figure(comparisons):
    """Figs. 11 to 14 of the reference for the two lapped samples.

    The present solution is drawn over the axis range of the reference's
    figure: solid for the flat geometry, dashed for the fitted one.
    """
    colours = COLOURS[:2]  # T and Q
    by_name = {c.name: c for c in comparisons}
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.5), constrained_layout=True)
    panels = dict(
        zip(("load", "flow", "short-circuit flow", "stiffness"), axes.flat, strict=True)
    )
    for quantity, ax in panels.items():
        suffix = "" if quantity == "short-circuit flow" else ", flat geometry"
        overlay(
            ax,
            [by_name[f"{quantity}, {sample}{suffix}"] for sample in SAMPLES],
            labels=list(SAMPLES),
            colours=colours,
            model=False,
        )

    gaps = np.geomspace(GAP_MIN_UM, 20.0, 28)  # µm
    bar = np.linspace(0.0, 6.0, 40)
    for sample, colour in zip(SAMPLES, colours, strict=True):
        restrictor = porous(sample)
        panels["short-circuit flow"].plot(
            bar,
            [restrictor.free_flow(AREA, PA + p * 1e5, PA) * LPM for p in bar],
            color=colour,
        )
        for rise, style, name in (
            (0.0, "-", "flat"),
            (fitted_height(sample), "--", "fitted"),
        ):
            states = grooved(sample, rise, gaps)
            load = np.array([s.force("h") for s in states])
            panels["load"].plot(
                gaps, load, style, color=colour,
                label=f"{sample}, present solution, {name} geometry",
            )  # fmt: skip
            panels["flow"].plot(
                gaps, [s.flow_normal * LPM for s in states], style, color=colour
            )
            panels["stiffness"].plot(  # N/µm: the slope of the load over the gap in µm
                gaps, -np.gradient(load, gaps), style, color=colour
            )

    gap_label = display.label("Published air gap", "m")
    flow_label = display.label("Flow", "m³/s")
    for quantity in ("load", "flow", "stiffness"):
        panels[quantity].set_xlabel(gap_label, fontsize=9)
    panels["load"].set(xlim=(0.0, 20.0), ylim=(0.0, 800.0), title="Fig. 11")
    panels["load"].set_ylabel("Load [N]", fontsize=9)
    panels["flow"].set(xlim=(0.0, 20.0), ylim=(0.0, 4.5), title="Fig. 12")
    panels["flow"].set_ylabel(flow_label, fontsize=9)
    panels["short-circuit flow"].set(xlim=(0.0, 6.0), ylim=(0.0, 4.5), title="Fig. 13")
    panels["short-circuit flow"].set_xlabel("Supply pressure [bar]", fontsize=9)
    panels["short-circuit flow"].set_ylabel(flow_label, fontsize=9)
    panels["stiffness"].set(xlim=(1.0, 10.0), ylim=(0.0, 100.0), title="Fig. 14")
    panels["stiffness"].set_ylabel(display.label("Stiffness", "N/m"), fontsize=9)
    for ax in panels.values():
        ax.title.set_fontsize(9)
    legend(
        fig,
        axes,
        [
            (
                f"{sample}, reference measurement",
                f"{sample}, present solution, flat geometry",
                f"{sample}, present solution, fitted geometry",
            )
            for sample in SAMPLES
        ],
    )

    shape, ax_shape = plt.subplots(figsize=(6.4, 3.6), constrained_layout=True)
    for sample, colour in zip(SAMPLES, colours, strict=True):
        height = fitted_height(sample)
        plots.plot_profile(
            grooved(sample, height, [5.0])[0], "h", ax_shape, color=colour,
            ls="--", label=f"{sample}, fitted geometry",
        )  # fmt: skip
    rim = float(display.shown(RADIUS, "m", coordinate=True))
    ax_shape.plot([0.0, rim], [5.0, 5.0], color="black", label="flat geometry")
    ax_shape.set_xlim(0.0, rim)
    ax_shape.set_ylim(0.0, None)
    ax_shape.legend(fontsize=8, frameon=False)
    shape.set_label(GEOMETRY)  # shown with the mesh
    return {
        "Figs. 11 to 14 of the reference, for samples T lapped and Q lapped.": fig,
        "Mesh and feed grooves.": geometry(grooved_film("T lapped")),
        "Film thickness at a published gap of 5 µm.": shape,
    }


if __name__ == "__main__":
    show(comparisons, figure)
