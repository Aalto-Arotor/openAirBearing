"""Cui et al. 2017: 40 x 70 mm porous graphite journal, load vs eccentricity."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from openairbearing import core
from validation.common import Comparison, load_columns
from validation.figures import geometry, legend, overlay, show

TITLE = "Cui 2017, Journal, 40 x 70 mm, two spindles"
SOURCE = (
    "H. Cui, Y. Wang, X. Yue, M. Huang, W. Wang, Effects of manufacturing errors "
    "on the static characteristics of aerostatic journal bearings with porous "
    "restrictor, Tribology International 115 (2017) 246-260, "
    "doi:10.1016/j.triboint.2017.05.008"
)
KIND = "measurement"
JOURNAL = "Tribology International"
MATERIAL = "graphite"
# parameter, value, where the reference gives it, and a mark for what it does
# not give: assumed, estimated or fitted
PARAMETERS = [
    ("Diameter, length", "40 mm, 70 mm", "Table 3, p. 258", ""),
    ("Porous wall", "8 mm, a cylindrical sleeve", "Table 3, p. 258", ""),
    (
        "Permeability",
        "7.877e-15 m² ± 0.72e-15, on a flat 8 mm disc",
        "p. 248",
        "",
    ),
    (
        "Inertial coefficient",
        "2.616e-8 m, neglected (below 1 % of the viscous loss)",
        "p. 248",
        "",
    ),
    ("Film thickness", "10 µm, taken as radial clearance", "Table 3", "assumed"),
    ("Supply pressure", "5 bar gauge", "Tables 2 and 3", ""),
    ("Ambient", "101325 Pa, air at 293 K, 1.789e-5 Pa·s", "Table 2", ""),
    (
        "Feed",
        "whole outer surface of the wall; its ends sealed",
        "the reference's CFD model, Fig. 8",
        "",
    ),
    (
        "Spindle errors",
        "not modelled: I, 2-lobe waviness 1.02 µm, taper 2.26 µm; II, 3-lobe "
        "waviness 0.15 µm, concavity 1.28 µm",
        "Table 3, p. 258; the sign of taper and concavity not given",
        "assumed",
    ),
    (
        "Load",
        "film force on the whole bearing along the displacement; also half of "
        "it, the load of the reference's 180° CFD model",
        "Fig. 8 shows the half model; what Fig. 21 plots is not given",
        "assumed",
    ),
    (
        "Reference measurement",
        "digitised, spindles I and II, load in y",
        "Figs. 19 and 21, pp. 258 and 259",
        "",
    ),
]

DATA = Path(__file__).with_name("data")
PA = 101325.0
PS = PA + 5.0e5
GAS = core.IdealGas("air", mu0=1.789e-5, R=287.05, T=293.0)
RADIUS = 20e-3
LENGTH = 70e-3
CLEARANCE = 10e-6
HP = 8e-3
KAPPA = 7.877e-15
MESH = {"n_circ": 48, "n_axial": 16}

VERDICTS = {
    "measured": "Prediction from the stated inputs: load of the whole bearing.",
    "half": "Prediction from the stated inputs: load of half the bearing, as "
    "in the reference's half model.",
}


def film(kappa=KAPPA, clearance=CLEARANCE, shape=None):
    # the 8 mm wall is modelled as a sleeve (wall="outside", the default)
    return core.journal(
        RADIUS, LENGTH, clearance, porous=core.Porous(kappa=kappa, hp=HP),
        ps=PS, pa=PA, gas=GAS, shape=shape, **MESH,
    )  # fmt: skip


def loads(ecc_ratio, kappa=KAPPA, clearance=CLEARANCE, shape=None):
    bearing = film(kappa, clearance, shape)
    return np.array(
        [
            -core.solve_static(bearing, [e * clearance, 0.0, 0.0, 0.0]).force("x")
            for e in ecc_ratio
        ]
    )


# the two spindles: data file, figure, page
SPINDLES = {
    "I": ("fig19_load_spindle1.csv", "Fig. 19, p. 258"),
    "II": ("fig21_load_spindle2.csv", "Fig. 21, p. 259"),
}
# rms deviation when last looked at, rounded up
TOLERANCE = {
    ("I", "whole"): 0.67,
    ("I", "half"): 0.18,
    ("II", "whole"): 1.01,
    ("II", "half"): 0.03,
}


def comparisons() -> list:
    out = []
    for spindle, (file, where) in SPINDLES.items():
        measured = load_columns(DATA / file)
        whole = loads(measured["ecc_ratio"])
        for part, factor in (("whole", 1.0), ("half", 0.5)):
            out.append(
                Comparison(
                    f"load vs eccentricity ratio, spindle {spindle}, {part} bearing",
                    "N", "eccentricity ratio", measured["ecc_ratio"],
                    measured["load_n"], factor * whole,
                    tolerance=TOLERANCE[spindle, part],
                    verdict=VERDICTS["measured" if part == "whole" else "half"],
                    where=where, digitised=True,
                )
            )  # fmt: skip
    return out


def figure(comparisons):
    """Figs. 19 and 21 of the reference: load over eccentricity ratio."""
    by_name = {c.name: c for c in comparisons}
    ratio = np.linspace(0.0, 0.5, 11)
    whole = loads(ratio)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), constrained_layout=True)
    for ax, (spindle, (_file, where)) in zip(axes, SPINDLES.items(), strict=True):
        overlay(
            ax,
            [by_name[f"load vs eccentricity ratio, spindle {spindle}, whole bearing"]],
            model=False,
        )
        ax.plot(
            ratio, whole, "-", color="blue",
            label="present solution, whole bearing",
        )  # fmt: skip
        ax.plot(
            ratio, 0.5 * whole, "--", color="blue",
            label="present solution, half the bearing",
        )  # fmt: skip
        ax.set_xlabel("Eccentricity ratio [-]", fontsize=9)
        ax.set_ylabel("Load [N]", fontsize=9)
        ax.set_xlim(0.0, 0.5)
        ax.set_ylim(bottom=0.0)
        ax.set_title(f"{where.split(',')[0]}, spindle {spindle}", fontsize=9)
    legend(
        fig,
        axes,
        [
            (
                "reference measurement",
                "present solution, whole bearing",
                "present solution, half the bearing",
            )
        ],
        fontsize=8,
    )
    return {
        "Figs. 19 and 21 of the reference.": fig,
        "Mesh of the bore, unrolled.": geometry(film()),
    }


if __name__ == "__main__":
    show(comparisons, figure)
