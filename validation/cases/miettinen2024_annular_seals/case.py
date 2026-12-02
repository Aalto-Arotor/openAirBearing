"""Miettinen et al. 2024: two annular graphite seals, nondimensional performance."""

import functools
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from openairbearing import core
from openairbearing.core import meshes, reference
from openairbearing.core.gas import AIR
from validation.common import Comparison, load_columns
from validation.figures import geometry, legend, overlay, show

TITLE = "Miettinen 2024, Annular thrust, annular seals"
SOURCE = (
    "M. Miettinen, V. Vainio, R. Viitala, Aerostatic porous annular thrust "
    "bearings as seals, Tribology International 200 (2024) 110073, "
    "doi:10.1016/j.triboint.2024.110073"
)
KIND = "measurement"
JOURNAL = "Tribology International"
MATERIAL = "graphite"
# parameter, value, where the reference gives it, and a mark for what it does
# not give: assumed, estimated or fitted
PARAMETERS = [
    ("Inner diameter", "18 mm", "Fig. 1", ""),
    ("Outer diameter", "62 mm", "Fig. 1", ""),
    ("Restrictor thickness", "4.5 mm", "Fig. 1", ""),
    (
        "Permeability",
        "9.65e-16 m² (seal 1), 5.36e-16 m² (seal 2)",
        "Fig. 6, p. 5, short-circuit flow",
        "",
    ),
    ("Uniform feed", "whole back, flow through the thickness", "Section 2.3", ""),
    (
        "Groove feed",
        "three grooves, 3 mm wide, at radii 12.25, 18.5 and 24.75 mm to their "
        "inner edge",
        "width from Fig. 1; radii measured from its drawing",
        "estimated",
    ),
    (
        "Permeability, groove feed",
        "{kappa_ratio:.2f} times that of the uniform feed",
        "the same short-circuit flow through the grooves",
        "fitted",
    ),
    ("Slip at the porous face", "none", "the reference also uses 0.1", ""),
    ("Supply pressure over ambient", "2.97, 4.95, 6.92", "Fig. 9", ""),
    ("Chamber pressure over ambient", "1, 2.97, 4.95, 6.92", "Fig. 9", ""),
    ("Ambient pressure", "101325 Pa", "not given", "assumed"),
    ("Feeding number of the pressure profiles", "50", "Fig. 9, measured 45 to 55", ""),
    ("Reference measurement", "digitised from the figures", "Figs. 9 and 10", ""),
]
# what the case computes and the table above shows, as last computed:
# permeability of the groove feed over that of the uniform feed
STORED = {"kappa_ratio": 1.28}

DATA = Path(__file__).with_name("data")
PA = 101325.0
R_IN = 9e-3
R_OUT = 31e-3
HP = 4.5e-3
AREA = np.pi * (R_OUT**2 - R_IN**2)
# The results are nondimensional, and without slip they do not depend on the
# permeability: one curve is the present solution for both seals.
POROUS = core.Porous(kappa=9.65e-16, hp=HP)
SEALS = (1, 2)
PROFILE_BETA = 50.0
SUPPLY = (6.92, 4.95, 2.97)  # columns of Fig. 9
CHAMBER = (1, 2.97, 4.95, 6.92)  # rows of Fig. 9
QUANTITIES = {
    "W": "Load W",
    "K": "Stiffness K",
    "Ms": "Supply mass flow",
    "Mc": "Chamber mass flow",
    "Ma": "Ambient mass flow",
}

# supply grooves behind the graphite, inner and outer radius, m: 3 mm wide
# (Fig. 1); their radii are not dimensioned and are measured from the drawing
GROOVES = ((12.25e-3, 15.25e-3), (18.5e-3, 21.5e-3), (24.75e-3, 27.75e-3))
LIFT = 1.5e-3  # gap of the short-circuit flow that calibrates the groove feed, m
BETAS = np.geomspace(0.1, 2000.0, 36)  # where the groove-fed seal is solved

VERDICTS = {
    "performance": "Prediction: the closed form with the permeability of the "
    "reference; no slip, no supply grooves.",
    "grooves": "Prediction with the supply grooves; their radii are measured "
    "from the drawing of the reference.",
    "chamber": "Prediction of the chamber mass flow: the closed form with the "
    "permeability of the reference.",
    "profile": "Prediction at the nominal feeding number; the measured "
    "profiles are at set load, near it.",
}
# rms deviation when last looked at, rounded up
TOLERANCE = {
    "W": {1: 0.15, 2: 0.22},
    "K": {1: 0.09, 2: 0.13},
    "Ms": {1: 0.10, 2: 0.18},
    "Mc": {1: 0.09, 2: 0.22},
    "Ma": {1: 0.10, 2: 0.16},
}
# the same for the pressure profiles, by (supply, chamber, seal)
PROFILE_TOLERANCE = {
    (6.92, 1, 1): 0.09,
    (6.92, 1, 2): 0.19,
    (4.95, 1, 1): 0.11,
    (4.95, 1, 2): 0.18,
    (2.97, 1, 1): 0.29,
    (2.97, 1, 2): 0.34,
    (6.92, 2.97, 1): 0.07,
    (6.92, 2.97, 2): 0.13,
    (4.95, 2.97, 1): 0.07,
    (4.95, 2.97, 2): 0.13,
    (2.97, 2.97, 1): 0.08,
    (2.97, 2.97, 2): 0.24,
    (6.92, 4.95, 1): 0.05,
    (6.92, 4.95, 2): 0.12,
    (4.95, 4.95, 1): 0.08,
    (4.95, 4.95, 2): 0.24,
    (2.97, 4.95, 1): 0.05,
    (2.97, 4.95, 2): 0.21,
    (6.92, 6.92, 1): 0.04,
    (6.92, 6.92, 2): 0.10,
    (4.95, 6.92, 1): 0.03,
    (4.95, 6.92, 2): 0.06,
}
# and the same two for the groove feed
GROOVE_TOLERANCE = {
    "W": {1: 0.15, 2: 0.21},
    "K": {1: 0.10, 2: 0.11},
    "Ms": {1: 0.02, 2: 0.08},
    "Mc": {1: 0.06, 2: 0.12},
    "Ma": {1: 0.04, 2: 0.08},
}
GROOVE_PROFILE_TOLERANCE = {
    (6.92, 1, 1): 0.07,
    (6.92, 1, 2): 0.15,
    (4.95, 1, 1): 0.08,
    (4.95, 1, 2): 0.14,
    (2.97, 1, 1): 0.25,
    (2.97, 1, 2): 0.30,
    (6.92, 2.97, 1): 0.05,
    (6.92, 2.97, 2): 0.09,
    (4.95, 2.97, 1): 0.04,
    (4.95, 2.97, 2): 0.09,
    (2.97, 2.97, 1): 0.06,
    (2.97, 2.97, 2): 0.22,
    (6.92, 4.95, 1): 0.04,
    (6.92, 4.95, 2): 0.09,
    (4.95, 4.95, 1): 0.07,
    (4.95, 4.95, 2): 0.21,
    (2.97, 4.95, 1): 0.04,
    (2.97, 4.95, 2): 0.22,
    (6.92, 6.92, 1): 0.03,
    (6.92, 6.92, 2): 0.07,
    (4.95, 6.92, 1): 0.03,
    (4.95, 6.92, 2): 0.04,
}


def gap(beta):
    """Film thickness, m, at the feeding number beta = 6 kappa ra² / (hp h³)."""
    return np.cbrt(6.0 * POROUS.kappa * R_OUT**2 / (HP * np.asarray(beta, float)))


def performance(beta, supply: float, chamber: float) -> dict:
    """The nondimensional results of Eq. 1 of the reference over beta.

    Mass flows are positive toward larger radius, so the chamber flow is
    negative where gas leaves the seal into the chamber.
    """
    beta = np.atleast_1d(np.asarray(beta, float))
    h = gap(beta)
    kwargs = {"porous": POROUS, "ps": supply * PA, "pa": PA, "p_inner": chamber * PA}
    flat = reference.annular_pad(R_IN, R_OUT, h, **kwargs)
    stiffness = reference.stiffness(reference.annular_pad, h, R_IN, R_OUT, **kwargs)
    radius = flat.x / R_OUT
    squared = (flat.p / PA) ** 2
    slope = np.gradient(squared, radius, axis=-1, edge_order=2)
    # Eq. 4 toward larger radius, per face area as the supply flow (Eq. 1)
    flow = -radius * slope / (2.0 * beta[:, None]) * (np.pi * R_OUT**2 / AREA)
    scale = float(AIR.mu(PA)) * HP / (AREA * POROUS.kappa * PA)
    return {
        "W": flat.load / (AREA * PA),
        "K": stiffness * h / (AREA * PA),
        "Ms": flat.flow_normal * scale,
        "Mc": flow[:, 0],
        "Ma": flow[:, -1],
        "R": radius,
        "P": flat.p / PA,
    }


def _fed(x):
    """True on the supply grooves behind the graphite; x = (r, theta)."""
    r = x[0]
    return sum((r >= a - 1e-9) & (r <= b + 1e-9) for a, b in GROOVES) > 0


def _film(porous, supply: float, chamber: float, spacing: float = 0.35e-3):
    """The seal face in (r, theta), meshed in circles with nodes on the groove
    edges and packed toward the bore and the rim."""
    marks = sorted({R_IN, *[r for groove in GROOVES for r in groove], R_OUT})
    nodes = [np.array([R_IN])]
    for a, b in zip(marks[:-1], marks[1:], strict=True):
        n = max(2, int(np.ceil((b - a) / spacing)))
        part = np.linspace(a, b, n + 1)
        if a == R_IN or b == R_OUT:  # fine at the edge of the film only
            both = meshes.graded(a, b, 2 * n + 1, 2.0)
            part = both[: n + 1] if a == R_IN else both[n:]
            part = a + (part - part[0]) * (b - a) / (part[-1] - part[0])
        nodes.append(part[1:])
    basis, edges = meshes.unwrapped(np.concatenate(nodes), n_theta=4)
    return core.Film(
        basis=basis,
        boundaries={
            "bore": (edges["s_min"], chamber * PA),
            "rim": (edges["s_max"], PA),
        },
        gap=lambda x, q: q[0] + 0.0 * x[0],
        dof_names=("h",),
        porous=porous,
        ps=supply * PA,
        pa=PA,
        gas=AIR,
        metric=lambda x: (1.0 + 0.0 * x[0], x[0]),
        coords=(("r", "m"), ("theta", "rad")),
        name="annular seal",
    )


@functools.cache
def grooved_porous():
    """Restrictor fed through the grooves, with flow in all directions in the
    graphite. Its permeability is such that the lifted seal passes the
    short-circuit flow from which the reference took its value (Eq. 22)."""
    wanted = POROUS.free_flow(AREA, 6.92 * PA, PA)
    trial = replace(POROUS, model="volume", feed_area=_fed)
    passed = core.solve_static(_film(trial, 6.92, 1.0), [LIFT]).flow_normal
    return replace(trial, kappa=POROUS.kappa * wanted / passed)


@functools.cache
def grooved_film(supply: float, chamber: float):
    return _film(grooved_porous(), supply, chamber)


def _grooved_point(beta: float, supply: float, chamber: float) -> dict:
    film = grooved_film(supply, chamber)
    h = float(gap(beta))
    state = core.solve_static(film, [h])
    rho = float(AIR.rho(PA))
    scale = float(AIR.mu(PA)) * HP / (AREA * POROUS.kappa * PA) / rho
    r = film.basis.doflocs[0]
    order = np.argsort(r)
    return {
        "W": state.force("h") / (AREA * PA),
        "K": core.stiffness(film, [h])[0, 0] * h / (AREA * PA),
        "Ms": state.flow_supply * scale,
        "Mc": -state.flow_out["bore"] * scale,
        "Ma": state.flow_out["rim"] * scale,
        "R": r[order] / R_OUT,
        "P": state.p[order] / PA,
    }


@functools.cache
def grooved_performance() -> dict:
    """The groove-fed seal over BETAS at supply 6.92 and chamber 1 (Fig. 10)."""
    points = [_grooved_point(beta, 6.92, 1.0) for beta in BETAS]
    return {key: np.array([point[key] for point in points]) for key in QUANTITIES}


@functools.cache
def grooved_profile(supply: float, chamber: float) -> dict:
    """The groove-fed seal at the feeding number of Fig. 9."""
    return _grooved_point(PROFILE_BETA, supply, chamber)


def fitted() -> dict:
    """The computed value of STORED."""
    return {"kappa_ratio": grooved_porous().kappa / POROUS.kappa}


def comparisons() -> list:
    out = []
    for seal in SEALS:
        for key, name in QUANTITIES.items():
            data = load_columns(DATA / f"fig10_{key}_seal{seal}.csv")
            beta, measured = data.values()
            model = performance(beta, 6.92, 1.0)[key]
            out.append(
                Comparison(
                    f"{name}, seal {seal}", "-", "feeding number beta [-]",
                    beta, measured, model,
                    tolerance=TOLERANCE[key][seal],
                    verdict=VERDICTS["chamber" if key == "Mc" else "performance"],
                    where="Fig. 10, p. 8", digitised=True,
                )
            )  # fmt: skip
            out.append(
                Comparison(
                    f"{name}, seal {seal}, groove feed", "-",
                    "feeding number beta [-]", beta, measured,
                    np.interp(
                        np.log(beta), np.log(BETAS), grooved_performance()[key]
                    ),
                    tolerance=GROOVE_TOLERANCE[key][seal],
                    verdict=VERDICTS["grooves"],
                    where="Fig. 10, p. 8", digitised=True,
                )
            )  # fmt: skip
    for chamber in CHAMBER:
        for supply in SUPPLY:
            solved = performance(PROFILE_BETA, supply, chamber)
            for seal in SEALS:
                file = DATA / f"fig9_ps{supply}_pc{chamber}_seal{seal}.csv"
                if not file.exists():  # the seal was unstable at this point
                    continue
                data = load_columns(file)
                radius, measured = data.values()
                out.append(
                    Comparison(
                        f"pressure profile, Ps {supply}, Pc {chamber}, seal {seal}",
                        "-", "radius over outer radius [-]", radius, measured,
                        np.interp(radius, solved["R"], solved["P"][0]),
                        tolerance=PROFILE_TOLERANCE.get((supply, chamber, seal), 1.0),
                        scale=max(supply, chamber),
                        verdict=VERDICTS["profile"], where="Fig. 9, p. 7",
                        digitised=True,
                    )
                )  # fmt: skip
                fed = grooved_profile(supply, chamber)
                out.append(
                    Comparison(
                        f"pressure profile, Ps {supply}, Pc {chamber}, seal {seal}, "
                        "groove feed",
                        "-", "radius over outer radius [-]", radius, measured,
                        np.interp(radius, fed["R"], fed["P"]),
                        tolerance=GROOVE_PROFILE_TOLERANCE.get(
                            (supply, chamber, seal), 1.0
                        ),
                        scale=max(supply, chamber),
                        verdict=VERDICTS["grooves"], where="Fig. 9, p. 7",
                        digitised=True,
                    )
                )  # fmt: skip
    return out


def _legend(fig, axes):
    """Legend above the panels: the seals' measurements on the left, the
    present solution, one for both seals, on their right."""
    legend(
        fig,
        axes,
        [
            ("seal 1, reference measurement", "present solution, uniform feed"),
            ("seal 2, reference measurement", "present solution, groove feed"),
        ],
    )


def figure(comparisons):
    """Figs. 9 and 10 of the reference."""
    colours = ("blue", "red")  # seal 1, seal 2; black: the present solution
    labels = [f"seal {seal}" for seal in SEALS]
    by_name = {c.name: c for c in comparisons}

    fig10, axes = plt.subplots(2, 3, figsize=(10.5, 6.0), constrained_layout=True)
    beta = np.geomspace(0.1, 2000.0, 160)
    solved = performance(beta, 6.92, 1.0)
    for ax, (key, name) in zip(axes.flat, QUANTITIES.items(), strict=False):
        overlay(
            ax,
            [by_name[f"{name}, seal {seal}"] for seal in SEALS],
            labels=labels,
            colours=colours,
            model=False,
        )
        ax.plot(
            beta, solved[key], color="black", label="present solution, uniform feed"
        )
        ax.plot(
            BETAS,
            grooved_performance()[key],
            "--",
            color="black",
            label="present solution, groove feed",
        )
        ax.set_xscale("log")
        ax.set_xlabel("Feeding number β [-]", fontsize=9)
        ax.set_ylabel(f"{name} [-]", fontsize=9)
    _legend(fig10, axes)
    axes.flat[-1].set_visible(False)

    fig9, grid = plt.subplots(
        4, 3, figsize=(10.5, 9.5), sharex=True, sharey=True, constrained_layout=True
    )
    for row, chamber in zip(grid, CHAMBER, strict=True):
        for ax, supply in zip(row, SUPPLY, strict=True):
            shown = [
                by_name[name]
                for seal in SEALS
                if (name := f"pressure profile, Ps {supply}, Pc {chamber}, seal {seal}")
                in by_name
            ]
            if shown:
                overlay(ax, shown, labels=labels, colours=colours, model=False)
            solved = performance(PROFILE_BETA, supply, chamber)
            ax.plot(
                solved["R"],
                solved["P"][0],
                color="black",
                label="present solution, uniform feed",
            )
            fed = grooved_profile(supply, chamber)
            ax.plot(
                fed["R"],
                fed["P"],
                "--",
                color="black",
                label="present solution, groove feed",
            )
            ax.set_title(f"Ps = {supply}, Pc = {chamber}", fontsize=8)
            ax.set_xlabel("")
            ax.set_ylabel("")
    for ax in grid[-1]:
        ax.set_xlabel("Radius over outer radius [-]", fontsize=9)
    for ax in grid[:, 0]:
        ax.set_ylabel("Pressure over ambient [-]", fontsize=9)
    _legend(fig9, grid)

    return {
        "Fig. 10 of the reference: supply pressure 6.92, chamber pressure 1.": fig10,
        "Fig. 9 of the reference: pressure profiles at feeding number 50.": fig9,
        "Mesh and supply grooves. The uniform feed is a closed form.": geometry(
            grooved_film(6.92, 4.95)
        ),
    }


if __name__ == "__main__":
    show(comparisons, figure)
