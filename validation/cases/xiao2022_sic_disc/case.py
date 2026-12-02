"""43 mm porous SiC pad of high permeability: load against film thickness."""

import functools
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from openairbearing import core, display
from validation.common import Comparison, disc_pad, load_columns
from validation.figures import geometry, legend, overlay, show

TITLE = "Xiao 2022, Circular thrust, partly fed back"
SOURCE = (
    "P. Xiao, D. Li, Y. Tang, Z. Tang, H. Huang, Study on static characteristics "
    "of aerostatic bearing based on porous SiC ceramic membranes, Membranes 12 "
    "(2022) 898, doi:10.3390/membranes12090898"
)
KIND = "measurement"
JOURNAL = "Membranes"
MATERIAL = "silicon carbide"
# parameter, value, where the reference gives it, and a mark for what it does
# not give: assumed, estimated or fitted
PARAMETERS = [
    ("Disc diameter", "43 mm", "Table 2, p. 9", ""),
    ("Disc thickness", "5 mm", "Table 2, p. 9", ""),
    (
        "Permeability, printed",
        "2.78e-13 m²",
        "Table 2, p. 9; from the free flow over the full face",
        "",
    ),
    (
        "Permeability",
        "{kappa:.2f}e-13 m²",
        "free flow of the bearing through its feed, Table 1 and Fig. 3",
        "fitted",
    ),
    ("Free flow", "volume flow of free air at ambient", "Table 1", "assumed"),
    ("Supply pressure", "0.3, 0.4 and 0.5 MPa, taken as gauge", "p. 8", "assumed"),
    ("Ambient pressure", "0.1 MPa", "Table 2, p. 9", ""),
    ("Feed", "35 mm diameter at the back", "Fig. 1", ""),
    ("Rim and the rest of the back", "sealed", "not given", "assumed"),
    ("Face", "flat, parallel to the support plate", "not given", "assumed"),
    ("Reference measurement", "digitised", "Fig. 10(a), p. 12", ""),
]
# what the case computes and the table above shows, as last computed:
# the fitted permeability in 1e-13 m²
STORED = {"kappa": 2.89}

DATA = Path(__file__).with_name("data")
RADIUS = 21.5e-3  # Table 2, p. 9
POROUS = core.Porous(kappa=2.78e-13, hp=5e-3)  # Table 2, p. 9
PA = 0.1e6  # Table 2, p. 9
FEED_RADIUS = 17.5e-3  # the back is fed over a diameter of 35 mm (Fig. 1)
LIFT = 1.5e-3  # gap that stands for the free flow of the permeability test, m
# the disc mesh: eight elements around and the rings of the third refinement
# along the radius, with a circle of nodes on the edge of the fed area
NREFS = 2
RADIAL = 3

VERDICTS = {
    "prediction": "Prediction: permeability from the free flow of the "
    "bearing through its feed.",
}


def _film(porous, ps: float):
    """The pad on the disc mesh, a circle of nodes on the edge of its feed."""
    return disc_pad(
        RADIUS, porous, ps, PA, rings=[FEED_RADIUS], nrefs=NREFS, radial=RADIAL
    )


@functools.cache
def fitted_porous():
    """The disc fed over the middle of its back, with flow in all directions
    and a sealed rim, and the permeability that fits the free flow of the
    bearing (Table 1).

    The reference took its permeability from the same flows with the full
    face as the area; the bearing passes them through its 35 mm feed. Darcy
    flow is in proportion to the permeability, so one solve per pressure
    drop gives the least-squares factor.
    """
    trial = replace(
        POROUS,
        model="volume",
        feed_area=lambda x: np.hypot(x[0], x[1]) <= FEED_RADIUS + 1e-9,
    )
    test = load_columns(DATA / "free_flow.csv")
    measured = test["flow_1e-5_m3_per_s"] * 1e-5
    passed = np.array(
        [
            core.solve_static(_film(trial, PA + dp * 1e6), [LIFT]).flow_normal
            for dp in test["dp_mpa"]
        ]
    )
    factor = float(measured @ passed) / float(passed @ passed)
    return replace(trial, kappa=POROUS.kappa * factor)


@functools.cache
def film(ps_mpa: float):
    """The pad at a supply pressure in MPa gauge."""
    return _film(fitted_porous(), PA + ps_mpa * 1e6)


def fitted() -> dict:
    """The computed value of STORED, in its unit."""
    return {"kappa": fitted_porous().kappa * 1e13}


def load(ps_mpa: float, gaps_um) -> np.ndarray:
    """Load in N at the film thicknesses in µm."""
    pad = film(ps_mpa)
    return np.array([core.solve_static(pad, [h * 1e-6]).force("h") for h in gaps_um])


def comparisons() -> list:
    d = load_columns(DATA / "load.csv")
    out = []
    for ps_mpa, tolerance in ((0.3, 0.35), (0.4, 0.28), (0.5, 0.35)):
        pick = d["ps_mpa"] == ps_mpa
        gaps = d["h_um"][pick]
        model = load(ps_mpa, gaps)
        out.append(
            Comparison(
                f"load, {ps_mpa} MPa gauge", "N", "gas film thickness [µm]", gaps,
                d["load_n"][pick], model, tolerance=tolerance,
                verdict=VERDICTS["prediction"],
                where="Fig. 10(a), p. 12", digitised=True,
            )
        )  # fmt: skip
    return out


def figure(comparisons):
    """Fig. 10(a) of the reference: load over film thickness."""
    colours = {0.3: "blue", 0.4: "red", 0.5: "black"}  # MPa gauge
    by_name = {c.name: c for c in comparisons}
    fig, ax = plt.subplots(figsize=(6.0, 4.6), constrained_layout=True)
    overlay(
        ax,
        [by_name[f"load, {ps} MPa gauge"] for ps in colours],
        labels=[f"{ps} MPa" for ps in colours],
        colours=tuple(colours.values()),
        model=False,
    )
    gaps = np.linspace(5.0, 25.0, 17)  # µm
    for ps_mpa, colour in colours.items():
        ax.plot(
            gaps, load(ps_mpa, gaps), color=colour,
            label=f"{ps_mpa} MPa, present solution",
        )  # fmt: skip
    ax.set_xlabel(display.label("Film thickness", "m"), fontsize=9)
    ax.set_ylabel("Load [N]", fontsize=9)
    ax.set_ylim(bottom=0.0)
    legend(
        fig,
        ax,
        [
            (f"{ps} MPa, reference measurement", f"{ps} MPa, present solution")
            for ps in colours
        ],
        fontsize=8,
    )
    return {
        "Fig. 10(a) of the reference.": fig,
        "Mesh and fed area.": geometry(film(0.5)),
    }


if __name__ == "__main__":
    show(comparisons, figure)
