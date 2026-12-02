"""New Way 40 mm flat round porous pad: load, stiffness, flow and pressure profile."""

import functools
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from openairbearing import core, display
from openairbearing.core import reference
from validation.common import Comparison, disc_pad, load_columns
from validation.figures import geometry, legend, overlay, show

TITLE = "Miettinen 2024, Circular thrust, New Way 40 mm pad"
SOURCE = (
    "M. Miettinen, V. Vainio, R. Theska, R. Viitala, On the static performance "
    "of aerostatic elements, Precision Engineering 89 (2024) 1-10, "
    "doi:10.1016/j.precisioneng.2024.05.017"
)
KIND = "measurement"
JOURNAL = "Precision Engineering"
MATERIAL = "graphite"
# parameter, value, where the reference gives it, and a mark for what it does
# not give: assumed, estimated or fitted
PARAMETERS = [
    ("Face diameter", "36.83 mm", "Section 2.1, p. 2", ""),
    ("Restrictor thickness", "4.5 mm", "New Way pad, not in the reference", ""),
    ("Uniform feed", "whole back, flow through the thickness", "Section 2.2", ""),
    (
        "Groove feed",
        "two grooves, 3 mm wide, outer diameters 17.5 and 30 mm",
        "grooves of the Vainio 2023 pad",
        "assumed",
    ),
    (
        "Permeability, uniform feed",
        "1.44e-15 m²",
        "Section 3, p. 5, short-circuit flow",
        "",
    ),
    (
        "Permeability, groove feed",
        "{kappa_grooves:.2f}e-15 m²",
        "the same short-circuit flow through the grooves",
        "fitted",
    ),
    ("Face", "flat, parallel to the guide surface", "Section 2.2", ""),
    ("Supply pressure", "0.2, 0.4 and 0.6 MPa gauge", "Section 2.4, p. 4", ""),
    ("Ambient pressure", "101325 Pa", "not given", "assumed"),
    ("Film thickness of the pressure profile", "6 µm", "Fig. 6", ""),
    ("Accuracy of the flow sensor", "±5 % of 5 L/min", "Table 1, p. 5", ""),
    ("Accuracy of the pressure sensors", "±1 % of 0.6 MPa", "Table 1, p. 5", ""),
    ("Reference measurement", "the measured data", "Figs. 5 and 6", ""),
]
# what the case computes and the table above shows, as last computed:
# permeability of the groove feed in 1e-15 m²
STORED = {"kappa_grooves": 1.99}

DATA = Path(__file__).with_name("data")
RADIUS = 36.83e-3 / 2
POROUS = core.Porous(kappa=1.44e-15, hp=4.5e-3)
PA = 101325.0
PROFILE_GAP = 6e-6
# Accuracy of the instruments, Table 1 of the reference (p. 5): supply flow
# sensor SMC PF2M705, 0-5 L/min, ±5 % of full scale; pressure sensors
# SMC PSE540A, 0-0.6 MPa, ±1 % of full scale. None is given for the load
# cell or the gap sensors.
FLOW_ACCURACY = 0.05 * 5.0  # L/min
PRESSURE_ACCURACY = 0.01 * 0.6  # MPa

# feed grooves behind the graphite, inner and outer radius, m. Those of the
# New Way pad are not published: these are the grooves of the in-house pad of
# the same size (Vainio 2023 case).
GROOVES = ((5.75e-3, 8.75e-3), (12.0e-3, 15.0e-3))
LIFT = 1.5e-3  # gap of the short-circuit flow that calibrates the groove feed, m
GAPS_UM = np.geomspace(1.0, 14.0, 24)  # where the groove-fed pad is solved
# the disc mesh as in the Vainio 2023 case: eight elements around and the
# rings of the third refinement along the radius
NREFS = 2
RADIAL = 3
# rms deviation of the groove-feed comparisons when last looked at, rounded up
TOLERANCE = {
    "load": {0.2: 0.20, 0.4: 0.07, 0.6: 0.04},
    "flow": {0.2: 0.22, 0.4: 0.10, 0.6: 0.05},
    "stiffness": {0.2: 0.11, 0.4: 0.13, 0.6: 0.13},
    "profile": {0.2: 0.03, 0.4: 0.03, 0.6: 0.01},
}

VERDICTS = {
    "prediction": "Prediction: permeability from the reference's short-circuit "
    "flow, geometry of the pad.",
    "grooves": "Prediction with assumed groove dimensions.",
    "stiffness": "Prediction. The measured stiffness is a derivative of the "
    "measured load.",
}


def _fed(x):
    """True on the feed grooves behind the graphite."""
    r = np.hypot(x[0], x[1])
    return sum((r >= a - 1e-9) & (r <= b + 1e-9) for a, b in GROOVES) > 0


@functools.cache
def grooved_film(ps_mpa: float):
    """The pad fed through two grooves, with flow in all directions in the
    graphite, its permeability such that it passes the short-circuit flow of
    the uniform feed (Darcy flow is in proportion to the permeability)."""
    ps = PA + ps_mpa * 1e6
    rings = [r for groove in GROOVES for r in groove]
    wanted = POROUS.free_flow(np.pi * RADIUS**2, ps, PA)
    trial = replace(POROUS, model="volume", feed_area=_fed)
    passed = core.solve_static(
        disc_pad(RADIUS, trial, ps, PA, rings=rings, nrefs=NREFS, radial=RADIAL), [LIFT]
    ).flow_normal
    fitted = replace(trial, kappa=POROUS.kappa * wanted / passed)
    return disc_pad(RADIUS, fitted, ps, PA, rings=rings, nrefs=NREFS, radial=RADIAL)


@functools.cache
def grooved(ps_mpa: float):
    """Load in N and flow in L/min of the groove-fed pad over GAPS_UM."""
    film = grooved_film(ps_mpa)
    states = [core.solve_static(film, [h * 1e-6]) for h in GAPS_UM]
    load = np.array([s.force("h") for s in states])
    flow = np.array([s.flow_normal for s in states]) * 6e4
    return load, flow


def grooved_profile(ps_mpa: float):
    """Radius in m and gauge pressure in Pa of the groove-fed pad at 6 µm."""
    film = grooved_film(ps_mpa)
    state = core.solve_static(film, [PROFILE_GAP])
    r = np.hypot(*film.basis.doflocs)
    order = np.argsort(r)
    return r[order], state.p[order] - PA


def fitted() -> dict:
    """The computed value of STORED, in its unit."""
    return {"kappa_grooves": grooved_film(0.6).porous.kappa * 1e15}


def comparisons() -> list:
    out = []
    for ps_mpa in (0.2, 0.4, 0.6):
        ps = PA + ps_mpa * 1e6
        kwargs = {"porous": POROUS, "ps": ps, "pa": PA}
        tag = f"{ps_mpa} MPa gauge"

        w = load_columns(DATA / f"bearing_w_{ps_mpa}MPa.csv")
        gaps = w["h_um"] * 1e-6
        model = [reference.circular_pad(RADIUS, h, **kwargs).load for h in gaps]
        out.append(
            Comparison(
                f"load, {tag}", "N", "film thickness [µm]", w["h_um"], w["w_n"], model,
                tolerance={0.2: 0.25, 0.4: 0.12, 0.6: 0.06}[ps_mpa],
                verdict=VERDICTS["prediction"],
                where="Fig. 5",
            )
        )  # fmt: skip

        q = load_columns(DATA / f"bearing_q_{ps_mpa}MPa.csv")
        gaps = q["h_um"] * 1e-6
        model = [
            reference.circular_pad(RADIUS, h, **kwargs).flow_normal * 6e4 for h in gaps
        ]
        out.append(
            Comparison(
                f"flow, {tag}", "L/min", "film thickness [µm]", q["h_um"], q["qa_lpm"],
                model, tolerance=0.30,
                extra={"uncertainty": FLOW_ACCURACY},
                verdict=VERDICTS["prediction"],
                where="Fig. 5",
            )
        )  # fmt: skip

        k = load_columns(DATA / f"bearing_k_{ps_mpa}MPa.csv")
        gaps = k["h_um"] * 1e-6
        model = [
            reference.stiffness(reference.circular_pad, h, RADIUS, **kwargs) * 1e-6
            for h in gaps
        ]
        out.append(
            Comparison(
                f"stiffness, {tag}", "N/µm", "film thickness [µm]", k["h_um"],
                k["k_n_per_um"], model, tolerance=0.15,
                verdict=VERDICTS["stiffness"],
                where="Fig. 5",
            )
        )  # fmt: skip

        p = load_columns(DATA / f"bearing_p_{ps_mpa}MPa.csv")
        profile = reference.circular_pad(RADIUS, PROFILE_GAP, **kwargs)
        model = np.interp(np.abs(p["x_mm"]) * 1e-3, profile.x, (profile.p - PA) * 1e-6)
        out.append(
            Comparison(
                f"pressure profile at 6 µm, {tag}", "MPa", "radius [mm]", p["x_mm"],
                p["p_mpa"], model, tolerance=0.05, scale=ps_mpa,
                extra={"uncertainty": PRESSURE_ACCURACY},
                verdict=VERDICTS["prediction"],
                where="Fig. 6",
            )
        )  # fmt: skip

        # the same four with the groove feed; its curves are smooth, so they
        # are interpolated between the gaps where the pad is solved
        load, flow = grooved(ps_mpa)
        slope = -np.gradient(load, GAPS_UM)  # N/µm
        radius, pressure = grooved_profile(ps_mpa)
        for name, key, unit, data, column, curve in (
            ("load", "load", "N", w, "w_n", load),
            ("flow", "flow", "L/min", q, "qa_lpm", flow),
            ("stiffness", "stiffness", "N/µm", k, "k_n_per_um", slope),
        ):
            out.append(
                Comparison(
                    f"{name}, {tag}, groove feed", unit, "film thickness [µm]",
                    data["h_um"], data[column],
                    np.interp(data["h_um"], GAPS_UM, curve),
                    tolerance=TOLERANCE[key][ps_mpa],
                    verdict=VERDICTS["grooves"], where="Fig. 5",
                )
            )  # fmt: skip
        out.append(
            Comparison(
                f"pressure profile at 6 µm, {tag}, groove feed", "MPa",
                "radius [mm]", p["x_mm"], p["p_mpa"],
                np.interp(np.abs(p["x_mm"]) * 1e-3, radius, pressure * 1e-6),
                tolerance=TOLERANCE["profile"][ps_mpa], scale=ps_mpa,
                verdict=VERDICTS["grooves"], where="Fig. 6",
            )
        )  # fmt: skip
    return out


def figure(comparisons):
    """Figs. 5 and 6 of the reference, the present solution as curves over
    the whole range of film thickness."""
    colours = {0.2: "blue", 0.4: "red", 0.6: "black"}  # MPa gauge
    by_name = {c.name: c for c in comparisons}
    gaps = np.linspace(1e-6, 14e-6, 53)
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.5), constrained_layout=True)
    names = ("load", "stiffness", "flow", "pressure profile at 6 µm")
    panels = dict(zip(names, axes.flat, strict=True))
    for quantity, ax in panels.items():
        overlay(
            ax,
            [by_name[f"{quantity}, {ps} MPa gauge"] for ps in colours],
            labels=[f"{ps} MPa" for ps in colours],
            colours=tuple(colours.values()),
            model=False,
        )
    for ps_mpa, colour in colours.items():
        kwargs = {"porous": POROUS, "ps": PA + ps_mpa * 1e6, "pa": PA}
        pads = [reference.circular_pad(RADIUS, h, **kwargs) for h in gaps]
        stiff = [
            reference.stiffness(reference.circular_pad, h, RADIUS, **kwargs)
            for h in gaps
        ]
        h = display.shown(gaps, "m")
        uniform = f"{ps_mpa} MPa, present solution, uniform feed"
        groove = f"{ps_mpa} MPa, present solution, groove feed"
        panels["load"].plot(h, [pad.load for pad in pads], color=colour, label=uniform)
        panels["stiffness"].plot(h, display.shown(stiff, "N/m"), color=colour)
        flow = display.shown([pad.flow_normal for pad in pads], "m³/s")
        panels["flow"].plot(h, flow, color=colour)
        profile = reference.circular_pad(RADIUS, PROFILE_GAP, **kwargs)
        panels["pressure profile at 6 µm"].plot(
            display.shown(profile.x, "m", coordinate=True),
            display.shown(profile.p - PA, "Pa"),
            color=colour,
        )
        load, flow = grooved(ps_mpa)
        panels["load"].plot(GAPS_UM, load, "--", color=colour, label=groove)
        panels["stiffness"].plot(
            GAPS_UM, -np.gradient(load, GAPS_UM), "--", color=colour
        )
        panels["flow"].plot(GAPS_UM, flow, "--", color=colour)
        radius, pressure = grooved_profile(ps_mpa)
        panels["pressure profile at 6 µm"].plot(
            display.shown(radius, "m", coordinate=True),
            display.shown(pressure, "Pa"),
            "--",
            color=colour,
        )
    panels["load"].set_ylabel("Load [N]", fontsize=9)
    panels["stiffness"].set_ylabel(display.label("Stiffness", "N/m"), fontsize=9)
    panels["flow"].set_ylabel(display.label("Flow", "m³/s"), fontsize=9)
    panels["pressure profile at 6 µm"].set_ylabel(
        display.label("Gauge pressure at 6 µm", "Pa"), fontsize=9
    )
    for quantity in ("load", "stiffness", "flow"):
        panels[quantity].set_xlabel(display.label("Film thickness", "m"), fontsize=9)
    panels["pressure profile at 6 µm"].set_xlabel(
        display.label("Radius", "m", coordinate=True), fontsize=9
    )
    legend(
        fig,
        axes,
        [
            (
                f"{ps} MPa, reference measurement",
                f"{ps} MPa, present solution, uniform feed",
                f"{ps} MPa, present solution, groove feed",
            )
            for ps in colours
        ],
    )
    return {
        "Figs. 5 and 6 of the reference.": fig,
        "Mesh and feed grooves. The uniform feed is a closed form.": geometry(
            grooved_film(0.6)
        ),
    }


if __name__ == "__main__":
    show(comparisons, figure)
