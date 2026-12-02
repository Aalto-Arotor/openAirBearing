"""New Way SiC porous pad of Schenk et al. 2008: load, stiffness and gas load."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from openairbearing import core
from openairbearing.core import reference
from validation.common import Comparison, load_columns
from validation.figures import geometry, show

TITLE = "Schenk 2008, Circular thrust, ambient and high vacuum"
SOURCE = (
    "C. Schenk, S. Buschmann, S. Risse, R. Eberhardt, A. Tünnermann, Comparison "
    "between flat aerostatic gas-bearing pads with orifice and porous feedings "
    "at high-vacuum conditions, Precision Engineering 32 (2008) 319-328, "
    "doi:10.1016/j.precisioneng.2008.01.001; details from C. Schenk, "
    "dissertation, TU Ilmenau, 2007"
)
KIND = "measurement"
JOURNAL = "Precision Engineering"
MATERIAL = "silicon carbide"
# parameter, value, where the reference gives it, and a mark for what it does
# not give: assumed, estimated or fitted
PARAMETERS = [
    ("Face diameter", "38 mm", "Table 1, p. 320; dissertation Tab. A.1", ""),
    ("Restrictor", "New Way silicon carbide insert", "p. 320", ""),
    ("Permeability", "1.1e-15 m²", "p. 320", ""),
    (
        "Restrictor thickness",
        "4.5 mm, as the New Way pad of the Miettinen 2024 case",
        "not given",
        "assumed",
    ),
    ("Feed", "whole back, flow through the thickness", "not given", "assumed"),
    ("Gas", "nitrogen, 293.15 K", "nitrogen, p. 320; temperature not given", "assumed"),
    ("Supply pressure", "0.3 MPa above ambient", "p. 323", ""),
    ("Ambient pressure", "101325 Pa", "not given", "assumed"),
    (
        "High vacuum",
        "supply pressure absolute, exhaust groove at 100 Pa; the same below 1 kPa",
        "supply defined against the environment, p. 323; groove near 0, p. 321",
        "assumed",
    ),
    (
        "Film at high vacuum",
        "continuum, no slip at the walls",
        "the reference uses wall slip",
        "assumed",
    ),
    (
        "Exhaust groove at the rim",
        "at ambient; the seal land outside carries no load",
        "not evacuated in the ambient test",
        "assumed",
    ),
    ("Face", "flat, parallel", "form error of about 1 µm stated", "assumed"),
    ("Slip at the porous face", "none", "the reference's coefficient not given", ""),
    ("Flow", "normal litres, 273.15 K and 101325 Pa", "dissertation p. 41", ""),
    (
        "Accuracy",
        "gap ±0.05 µm, load ±0.15 % of 1 kN, flow ±0.8 % of reading "
        "+ 0.3 % of 3 l_N/min",
        "dissertation Tab. A.6, p. 140",
        "",
    ),
    (
        "Reference measurement",
        "digitised; stiffness from a polynomial fit of the load",
        "Fig. 5 a to c, p. 324; Figs. 6 to 9, p. 325; dissertation p. 66",
        "",
    ),
]

DATA = Path(__file__).with_name("data")
RADIUS = 19.0e-3  # Table 1, p. 320
POROUS = core.Porous(kappa=1.1e-15, hp=4.5e-3)
PA = 101325.0
PS = PA + 3.0e5
GAS = core.NITROGEN
RHO_NORMAL = PA / (GAS.R * 273.15)  # kg/m³ at DIN 1343 normal conditions
# High vacuum: the supply pressure is given against the environment, so it is
# the absolute one; the exhaust groove at the rim is near zero (p. 321). Load,
# stiffness and flow change by less than 0.5 % between 1 kPa and 10 Pa there.
PG = 100.0
OPERATING_GAP = 5e-6  # the operating point of the porous pad (p. 324)

VERDICTS = {
    "vacuum": "Prediction at high vacuum with the same pad; the film is a "
    "continuum without wall slip.",
    "thickness": "Prediction with an assumed restrictor thickness.",
    "stiffness": "Prediction with an assumed restrictor thickness. The reference "
    "stiffness is the slope of a polynomial fitted to its load points.",
}


def _inputs(vacuum: bool, supply: float = 3.0e5) -> dict:
    """Pressures of the closed form: supply above the environment, which is
    ambient or, at high vacuum, the exhaust groove."""
    pa = PG if vacuum else PA
    return {"porous": POROUS, "ps": pa + supply, "pa": pa, "gas": GAS}


def _state(h, vacuum: bool, supply: float = 3.0e5):
    """Load in N, stiffness in N/µm and gas load in l_N/min at gap h (m)."""
    kwargs = _inputs(vacuum, supply)
    pad = reference.circular_pad(RADIUS, h, **kwargs)
    stiff = reference.stiffness(reference.circular_pad, h, RADIUS, **kwargs)
    return pad.load, stiff * 1e-6, pad.flow_supply / RHO_NORMAL * 6e4


def comparisons() -> list:
    kwargs = {"porous": POROUS, "ps": PS, "pa": PA, "gas": GAS}
    where = "Fig. 5{}, p. 324"

    w = load_columns(DATA / "fig5a_load.csv")
    model = [reference.circular_pad(RADIUS, h, **kwargs).load for h in w["h_um"] * 1e-6]
    load = Comparison(
        "load, 0.3 MPa gauge", "N", "gap height [µm]", w["h_um"], w["load_n"], model,
        tolerance=0.03,
        verdict=VERDICTS["thickness"],
        where=where.format("a"), digitised=True,
    )  # fmt: skip

    k = load_columns(DATA / "fig5b_stiffness.csv")
    model = [
        reference.stiffness(reference.circular_pad, h, RADIUS, **kwargs) * 1e-6
        for h in k["h_um"] * 1e-6
    ]
    stiffness = Comparison(
        "stiffness, 0.3 MPa gauge", "N/µm", "gap height [µm]", k["h_um"],
        k["stiffness_n_per_um"], model, tolerance=0.07,
        verdict=VERDICTS["stiffness"],
        where=where.format("b"), digitised=True,
    )  # fmt: skip

    q = load_columns(DATA / "fig5c_flow.csv")
    model = [
        reference.circular_pad(RADIUS, h, **kwargs).flow_supply / RHO_NORMAL * 6e4
        for h in q["h_um"] * 1e-6
    ]
    flow = Comparison(
        "gas load, 0.3 MPa gauge", "l_N/min", "gap height [µm]", q["h_um"],
        q["flow_ln_per_min"], model, tolerance=0.05,
        verdict=VERDICTS["thickness"],
        where=where.format("c"), digitised=True,
    )  # fmt: skip
    out = [load, stiffness, flow]
    for column, file, unit, label, letter in (
        (0, "fig5a_load_vacuum.csv", "N", "load", "a"),
        (1, "fig5b_stiffness_vacuum.csv", "N/µm", "stiffness", "b"),
        (2, "fig5c_flow_vacuum.csv", "l_N/min", "gas load", "c"),
    ):
        d = load_columns(DATA / file)
        y = [v for k, v in d.items() if k != "h_um"][0]
        out.append(
            Comparison(
                f"{label}, high vacuum", unit, "gap height [µm]", d["h_um"], y,
                [_state(h * 1e-6, True)[column] for h in d["h_um"]],
                tolerance=VACUUM_TOLERANCE[label], verdict=VERDICTS["vacuum"],
                where=where.format(letter), digitised=True,
            )
        )  # fmt: skip
    op = load_columns(DATA / "fig6_9_operating_points.csv")
    for column, key, unit, label, fig in (
        (0, "load_n", "N", "load", "6"),
        (1, "stiffness_n_per_um", "N/µm", "stiffness", "7"),
        (2, "flow_ln_per_min", "l_N/min", "gas load", "9"),
    ):
        out.append(
            Comparison(
                f"{label} at the operating point, high vacuum", unit,
                "supply pressure [bar]", op["ps_bar"], op[key],
                [_state(OPERATING_GAP, True, p * 1e5)[column] for p in op["ps_bar"]],
                tolerance=VACUUM_TOLERANCE[f"{label} at the operating point"],
                verdict=VERDICTS["vacuum"], where=f"Fig. {fig}, p. 325",
                digitised=True,
            )
        )  # fmt: skip
    return out


# rms deviation when last looked at, rounded up
VACUUM_TOLERANCE = {
    "load": 0.02,
    "stiffness": 0.10,
    "gas load": 0.10,
    "load at the operating point": 0.02,
    "stiffness at the operating point": 0.09,
    "gas load at the operating point": 0.08,
}


def figure(comparisons):
    """Figs. 5 to 9 of the reference."""
    by_name = {c.name: c for c in comparisons}
    gaps = np.linspace(0.5e-6, 14e-6, 55)
    series = {False: ("ambient", "blue", "^"), True: ("high vacuum", "red", "^")}
    names = {False: ("load, 0.3 MPa gauge", "stiffness, 0.3 MPa gauge",
                     "gas load, 0.3 MPa gauge"),
             True: ("load, high vacuum", "stiffness, high vacuum",
                    "gas load, high vacuum")}  # fmt: skip
    labels = ("Load [N]", "Stiffness [N/µm]", "Gas load [l_N/min]")
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), constrained_layout=True)
    for vacuum, (text, colour, marker) in series.items():
        curves = np.array([_state(h, vacuum) for h in gaps])
        for k, ax in enumerate(axes):
            c = by_name[names[vacuum][k]]
            ax.plot(
                c.x, c.measured, marker, color="black",
                mfc="none" if vacuum else "black",
                label=f"{text}, reference measurement",
            )  # fmt: skip
            ax.plot(
                gaps * 1e6, curves[:, k], color=colour,
                label=f"{text}, present solution",
            )  # fmt: skip
    for ax, label, letter in zip(axes, labels, "abc", strict=True):
        ax.set_xlabel("Gap height [µm]", fontsize=9)
        ax.set_ylabel(label, fontsize=9)
        ax.set_title(f"({letter})", fontsize=9, loc="left")
        ax.set_xlim(0.0, 14.0)
        ax.set_ylim(bottom=0.0)
    axes[0].legend(fontsize=7, frameon=False)

    points, grid = plt.subplots(2, 2, figsize=(9.5, 7.0), constrained_layout=True)
    supply = np.linspace(2.0, 5.0, 13)
    model = np.array([_state(OPERATING_GAP, True, p * 1e5) for p in supply])
    op = load_columns(DATA / "fig6_9_operating_points.csv")
    for ax, key, column, label, fig_number in (
        (grid[0, 0], "load_n", 0, "Load [N]", 6),
        (grid[0, 1], "stiffness_n_per_um", 1, "Stiffness [N/µm]", 7),
        (grid[1, 0], "h_um", None, "Gap [µm]", 8),
        (grid[1, 1], "flow_ln_per_min", 2, "Gas load [l_N/min]", 9),
    ):
        ax.plot(
            op["ps_bar"], op[key], "o", color="black", mfc="none",
            label="reference measurement",
        )  # fmt: skip
        values = (
            np.full_like(supply, OPERATING_GAP * 1e6)
            if column is None
            else model[:, column]
        )
        ax.plot(supply, values, color="red", label="present solution")
        ax.set_xlabel("Supply pressure [bar]", fontsize=9)
        ax.set_ylabel(label, fontsize=9)
        ax.set_title(f"Fig. {fig_number}", fontsize=9)
        ax.set_xlim(1.8, 5.2)
        ax.set_ylim(bottom=0.0)
    grid[1, 0].set_ylim(4.3, 7.1)
    grid[0, 0].legend(fontsize=7, frameon=False)

    pad = core.circular_pad(RADIUS, porous=POROUS, ps=PS, pa=PA, gas=GAS)
    return {
        "Fig. 5 (a) to (c) of the reference, at ambient pressure and at high "
        "vacuum.": fig,
        "Figs. 6 to 9 of the reference: the operating point at high vacuum.": points,
        "Pad face. The comparison uses the closed form along the radius.": geometry(
            pad
        ),
    }


if __name__ == "__main__":
    show(comparisons, figure)
