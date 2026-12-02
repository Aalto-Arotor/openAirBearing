"""Undamaged 47 mm graphite pad: load against clearance and one pressure profile."""

import functools
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar

from openairbearing import core, display
from openairbearing.core import reference
from validation.common import Comparison, load_columns
from validation.figures import geometry, legend, overlay, show

TITLE = "Li 2022, Circular thrust, undamaged pad"
SOURCE = (
    "W. Li, S. Wang, K. Feng, Numerical and experimental study on the effect of "
    "surface damages on the performances of porous aerostatic bearings, "
    "Tribology International 175 (2022) 107791, "
    "doi:10.1016/j.triboint.2022.107791"
)
KIND = "measurement"
JOURNAL = "Tribology International"
MATERIAL = "graphite"
# parameter, value, where the reference gives it, and a mark for what it does
# not give: assumed, estimated or fitted
PARAMETERS = [
    ("Graphite diameter", "47 mm", "Table 3, p. 13", ""),
    ("Graphite thickness", "3 mm", "Table 3, p. 13", ""),
    ("Permeability, printed", "2.59e-14 m² (2.59e-8 mm²)", "Table 3, p. 13", ""),
    (
        "Permeability, fitted",
        "{kappa_fitted:.2f}e-15 m²",
        "least squares on the load of Fig. 16(a)",
        "fitted",
    ),
    ("Supply pressure", "4 bar, taken as absolute", "p. 13", "assumed"),
    ("Ambient pressure", "1 bar", "Table 1, p. 8", ""),
    ("Clearance of the pressure profile", "10 µm", "p. 13", ""),
    (
        "Feed",
        "whole back, flow through the thickness",
        "two annular grooves in the photo of Fig. 1, not dimensioned",
        "assumed",
    ),
    ("Rim of the graphite", "sealed by the housing", "not given", "assumed"),
    ("Face", "flat, parallel to the granite surface", "not given", "assumed"),
    ("Reference measurement", "digitised, undamaged pad", "Figs. 15(a), 16(a)", ""),
    (
        "Load of the reference pressure profile",
        "measured pressure above ambient, integrated over the face",
        "Fig. 15(a)",
        "",
    ),
]
# what the case computes and the table above shows, as last computed:
# the fitted permeability in 1e-15 m²
STORED = {"kappa_fitted": 2.84}

DATA = Path(__file__).with_name("data")
RADIUS = 23.5e-3  # Table 3, p. 13
POROUS = core.Porous(kappa=2.59e-14, hp=3e-3)  # Table 3, p. 13
PS = 4e5  # p. 13
PA = 1e5  # Table 1, p. 8
PROFILE_GAP = 10e-6  # p. 13

VERDICTS = {
    "printed": "Prediction with the printed permeability and a uniform feed.",
    "fitted_load": "Permeability fitted to this curve.",
    "fitted_profile": "Prediction with the permeability fitted to the measured load.",
}


@functools.cache
def fitted_porous():
    """The restrictor with the permeability that fits the measured load.

    Least squares on the load over clearance of Fig. 16(a), with the uniform
    feed. The pad is fed through two grooves whose dimensions are not given,
    so a permeability of the uniformly fed pad is fitted here; it stands for
    the feed as well as for the graphite.
    """
    data = load_columns(DATA / "load.csv")
    gaps, measured = data["h_um"] * 1e-6, data["load_n"]

    def misfit(log_kappa):
        porous = replace(POROUS, kappa=10.0**log_kappa)
        load = reference.circular_pad(RADIUS, gaps, porous=porous, ps=PS, pa=PA).load
        return float(np.sum((load - measured) ** 2))

    found = minimize_scalar(misfit, bounds=(-17.0, -13.0), method="bounded")
    return replace(POROUS, kappa=10.0**found.x)


def load_of_profile() -> float:
    """Load, N, that the measured pressure profile of Fig. 15(a) carries.

    The measured pressure above ambient, integrated over the face around the
    axis, with straight lines between the ten measured radii.
    """
    data = load_columns(DATA / "pressure_10um.csv")
    order = np.argsort(data["r_mm"])
    r = data["r_mm"][order] * 1e-3
    gauge = data["p_bar"][order] * 1e5 - PA
    return float(np.trapezoid(gauge * 2.0 * np.pi * r, r))


def fitted() -> dict:
    """The computed value of STORED, in its unit."""
    return {"kappa_fitted": fitted_porous().kappa * 1e15}


def comparisons() -> list:
    kwargs = {"porous": POROUS, "ps": PS, "pa": PA}
    load = load_columns(DATA / "load.csv")
    model = [
        reference.circular_pad(RADIUS, h * 1e-6, **kwargs).load for h in load["h_um"]
    ]
    out = [
        Comparison(
            "load", "N", "clearance [µm]", load["h_um"], load["load_n"], model,
            tolerance=2.1,
            verdict=VERDICTS["printed"],
            where="Fig. 16(a), p. 14", digitised=True,
        )
    ]  # fmt: skip
    p = load_columns(DATA / "pressure_10um.csv")
    profile = reference.circular_pad(RADIUS, PROFILE_GAP, **kwargs)
    model = np.interp(p["r_mm"] * 1e-3, profile.x, profile.p) * 1e-5
    out.append(
        Comparison(
            "pressure profile at 10 µm", "bar", "radius [mm]", p["r_mm"],
            p["p_bar"], model, tolerance=0.47, scale=(PS - PA) * 1e-5,
            verdict=VERDICTS["printed"],
            where="Fig. 15(a), p. 14", digitised=True,
        )
    )  # fmt: skip
    fitted = {"porous": fitted_porous(), "ps": PS, "pa": PA}
    model = reference.circular_pad(RADIUS, load["h_um"] * 1e-6, **fitted).load
    out.append(
        Comparison(
            "load, fitted permeability", "N", "clearance [µm]", load["h_um"],
            load["load_n"], model, tolerance=0.13,  # the residual of the fit
            verdict=VERDICTS["fitted_load"],
            where="Fig. 16(a), p. 14", digitised=True,
        )
    )  # fmt: skip
    profile = reference.circular_pad(RADIUS, PROFILE_GAP, **fitted)
    model = np.interp(p["r_mm"] * 1e-3, profile.x, profile.p) * 1e-5
    out.append(
        Comparison(
            "pressure profile at 10 µm, fitted permeability", "bar", "radius [mm]",
            p["r_mm"], p["p_bar"], model, tolerance=0.19, scale=(PS - PA) * 1e-5,
            verdict=VERDICTS["fitted_profile"],
            where="Fig. 15(a), p. 14", digitised=True,
        )
    )  # fmt: skip
    return out


def _legend(fig, ax, *extra):
    """Legend above the panel: the reference in the first column, the present
    solutions on its right; extra rows below."""
    legend(
        fig,
        ax,
        [
            ("reference measurement", "present solution, printed permeability"),
            (None, "present solution, fitted permeability"),
            *extra,
        ],
        fontsize=8,
    )


def figure(comparisons):
    """Figs. 15(a) and 16(a) of the reference, for the undamaged pad."""
    by_name = {c.name: c for c in comparisons}
    kwargs = {"porous": POROUS, "ps": PS, "pa": PA}

    pressure, ax = plt.subplots(figsize=(5.6, 4.4), constrained_layout=True)
    overlay(ax, [by_name["pressure profile at 10 µm"]], model=False)
    profile = reference.circular_pad(RADIUS, PROFILE_GAP, **kwargs)
    fitted = {"porous": fitted_porous(), "ps": PS, "pa": PA}
    for inputs, style, label in (
        (kwargs, "-", "printed permeability"),
        (fitted, "--", "fitted permeability"),
    ):
        profile = reference.circular_pad(RADIUS, PROFILE_GAP, **inputs)
        ax.plot(
            display.shown(profile.x, "m", coordinate=True),
            profile.p * 1e-5,
            style,
            color="blue",
            label=f"present solution, {label}",
        )
    ax.set_xlabel(display.label("Radius", "m", coordinate=True), fontsize=9)
    ax.set_ylabel("Pressure [bar]", fontsize=9)
    _legend(pressure, ax)

    load, ax = plt.subplots(figsize=(5.6, 4.4), constrained_layout=True)
    overlay(ax, [by_name["load"]], model=False)
    gaps = np.linspace(5e-6, 25e-6, 41)
    for inputs, style, label in (
        (kwargs, "-", "printed permeability"),
        (fitted, "--", "fitted permeability"),
    ):
        ax.plot(
            display.shown(gaps, "m"),
            reference.circular_pad(RADIUS, gaps, **inputs).load,
            style,
            color="blue",
            label=f"present solution, {label}",
        )
    ax.plot(
        display.shown(PROFILE_GAP, "m"),
        load_of_profile(),
        "^",
        color="black",
        mfc="none",
        label="load of the reference pressure profile, Fig. 15(a)",
    )
    ax.set_xlabel(display.label("Clearance", "m"), fontsize=9)
    ax.set_ylabel("Load [N]", fontsize=9)
    _legend(load, ax, ("load of the reference pressure profile, Fig. 15(a)",))

    pad = core.circular_pad(RADIUS, **kwargs)
    return {
        "Fig. 15(a) of the reference: pressure at a clearance of 10 µm.": pressure,
        "Fig. 16(a) of the reference: load over clearance.": load,
        "Pad face. The comparison uses the closed form along the radius.": geometry(
            pad
        ),
    }


if __name__ == "__main__":
    show(comparisons, figure)
