"""40 mm thrust pad fed through discrete porous inserts: load and flow."""

import functools
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

from openairbearing import core, display
from validation.common import Comparison, load_columns
from validation.figures import geometry, show

TITLE = "Hosokawa 2015, Circular thrust, porous inlet ports"
SOURCE = (
    "T. Hosokawa, K. Somaya, M. Miyatake, S. Yoshimoto, Static characteristics of "
    "aerostatic thrust bearings with multiple porous inlet ports, Journal of "
    "Tribology 137 (2015) 021702, doi:10.1115/1.4028999"
)
KIND = "measurement"
JOURNAL = "Journal of Tribology"
MATERIAL = "sintered metal"
# parameter, value, where the reference gives it, and a mark for what it does
# not give: assumed, estimated or fitted
PARAMETERS = [
    ("Bearing diameter", "40 mm, solid face", "Table 2, p. 6", ""),
    (
        "Inserts, No. 1",
        "eight, 6 mm, on a 24 mm pitch circle, 4.3 mm thick, 3 mm feed hole",
        "Table 2 and Fig. 10, p. 6",
        "",
    ),
    (
        "Inserts, No. 2",
        "four, 12 mm, on a 25 mm pitch circle, 4.0 mm thick, 5 mm feed hole",
        "Table 2 and Fig. 10, p. 6",
        "",
    ),
    (
        "Restrictor, Darcy",
        "set from the free flow after grinding at 0.49 MPa, used at both pressures",
        "Fig. 12, p. 6",
        "fitted",
    ),
    (
        "Restrictor, Darcy + Knudsen",
        "Darcy bulk fitted to the free flow before grinding, with a Knudsen skin "
        "on it fitted to the free flow after grinding, both by least squares",
        "Fig. 12, p. 6",
        "fitted",
    ),
    (
        "Restrictor, Knudsen",
        "a Knudsen skin alone, on an open bulk, fitted by least squares to the "
        "free flow after grinding",
        "Fig. 12, p. 6",
        "fitted",
    ),
    (
        "Insert",
        "flow through its thickness only, fed over its whole back",
        "a feed hole behind it, Fig. 10",
        "assumed",
    ),
    ("Flow", "at atmospheric pressure and 293 K", "as stated for Fig. 13", ""),
    ("Supply pressure", "0.29 and 0.49 MPa gauge", "Figs. 13 and 14", ""),
    ("Ambient pressure", "101325 Pa", "not given", "assumed"),
    (
        "Face",
        "convex, parabolic, the gap larger by the flatness, 2.0 µm (No. 1) and "
        "1.6 µm (No. 2), at the 39 mm circle than at the centre",
        "the reference's correction, Fig. 16, p. 8",
        "",
    ),
    ("Runner", "parallel to the face", "not given", "assumed"),
    (
        "Reference measurement",
        "digitised",
        "Figs. 13 to 15, p. 7; Fig. 12, p. 6",
        "",
    ),
]

DATA = Path(__file__).with_name("data")
PA = 101325.0
R01 = 20e-3  # Table 2, p. 6
# Table 2 and Fig. 10, p. 6: ports, port diameter, pitch circle diameter
# (circumscribed circle minus one port diameter), port thickness, flatness
BEARINGS = {
    "no1": {"n": 8, "d": 6e-3, "pitch": 24e-3, "hp": 4.3e-3, "flat": 2.0e-6},
    "no2": {"n": 4, "d": 12e-3, "pitch": 25e-3, "hp": 4.0e-3, "flat": 1.6e-6},
}
GRID = np.array([0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 7, 8.5, 10, 12, 14, 17]) * 1e-6

VERDICTS = {
    "knudsen": "Prediction with one Knudsen skin alone for both supply "
    "pressures, fitted to the free flow after grinding.",
    "skin": "Prediction with one Knudsen skin for both supply pressures, set "
    "from the free flow at the higher one.",
    "skin_free_flow": "Knudsen skin fitted to these points.",
    "before": "Bulk permeability fitted to these points.",
    "free_flow": "Darcy restrictor set from this curve at the higher supply pressure.",
    "parabolic": "Prediction with a convex face whose rise is the measured "
    "flatness; the shape is assumed.",
}


def _after_grinding(name: str):
    """Supply gauge pressure (Pa) and free flow (L/min) after grinding of one
    bearing, Fig. 12."""
    test = load_columns(DATA / "fig12_free_flow.csv")
    pick = test["bearing"] == int(name[-1])
    return test["psg_mpa"][pick] * 1e6, test["q_lpm"][pick]


def _measured_free_flow(name: str, psg: float) -> float:
    """Measured free flow after grinding at psg (Pa), m³/s of free air,
    interpolated between the neighbouring points of Fig. 12."""
    pressure, flow = _after_grinding(name)
    return float(np.interp(psg, pressure, flow)) / 6e4


def _area(name: str) -> float:
    spec = BEARINGS[name]
    return spec["n"] * np.pi * spec["d"] ** 2 / 4.0


# The Darcy restrictor is set at the higher supply pressure, where the free
# flow is largest and its reading error smallest in proportion, and used at
# both; the Knudsen skin is fitted to the whole curve after grinding.
SKIN_PSG = 0.49e6


@functools.cache
def bulk(name: str):
    """Darcy restrictor of one bearing's inserts before grinding: the
    permeability that fits the free flow before grinding by least squares
    (Darcy flow is in proportion to the permeability)."""
    spec = BEARINGS[name]
    before = load_columns(DATA / "fig12_free_flow_before.csv")
    trial = core.Porous(kappa=1e-14, hp=spec["hp"])
    unit = np.array(
        [
            trial.free_flow(_area(name), PA + p * 1e6, PA) * 6e4
            for p in before["psg_mpa"]
        ]
    )
    factor = float(before["q_lpm"] @ unit) / float(unit @ unit)
    return core.Porous(kappa=trial.kappa * factor, hp=spec["hp"])


# Bulk permeability of the skin alone, m²: so open that the skin takes all
# but a negligible part of the pressure drop.
OPEN_BULK = 1e-9


@functools.cache
def skin(name: str, alone: bool = False):
    """Uniform restrictor of one bearing's inserts after grinding: a Knudsen
    skin on the bulk fitted before grinding, or alone on an open bulk, its
    resistance fitted by least squares to the free flow after grinding
    (Fig. 12); one restrictor for both supply pressures."""
    hp = BEARINGS[name]["hp"]
    under = core.Porous(kappa=OPEN_BULK, hp=hp) if alone else bulk(name)
    pressure, flow = _after_grinding(name)
    # the skin that passes the measured flow at the higher pressure: a start
    start = under.with_knudsen_skin(
        _measured_free_flow(name, SKIN_PSG), _area(name), PA + SKIN_PSG, PA
    ).knudsen_resistance

    def misfit(log_factor):
        porous = replace(under, knudsen_resistance=start * np.exp(log_factor))
        model = [porous.free_flow(_area(name), PA + p, PA) * 6e4 for p in pressure]
        return float(np.sum((np.array(model) - flow) ** 2))

    found = minimize_scalar(misfit, bounds=(-1.0, 1.0), method="bounded")
    return replace(under, knudsen_resistance=start * np.exp(found.x))


def restrictor(name: str, psg: float, model: str = "darcy"):
    """Uniform restrictor of the inserts, the same at every supply pressure
    psg: Darcy set from the measured free flow at SKIN_PSG ("darcy"), a
    Knudsen skin on the bulk before grinding ("both") or alone ("knudsen"),
    both fitted to the whole free flow after grinding."""
    if model == "both":
        return skin(name)
    if model == "knudsen":
        return skin(name, alone=True)
    return core.Porous.from_free_flow(
        _measured_free_flow(name, SKIN_PSG), _area(name), PA + SKIN_PSG,
        BEARINGS[name]["hp"], pa=PA,
    )  # fmt: skip


# the flatness is the largest peak-to-valley height of the centre and eight
# points on a 39 mm circle (Fig. 16, p. 7): the convex face rises by it
# between the centre and that circle
FLATNESS_RADIUS = 19.5e-3


def face(name: str):
    """Extra gap of the convex face, m: zero at the centre, growing with the
    square of the radius to the flatness at FLATNESS_RADIUS."""
    rise = BEARINGS[name]["flat"] / FLATNESS_RADIUS**2
    return lambda x: rise * (x[0] ** 2 + x[1] ** 2)


def film(name: str, psg: float, model: str = "darcy", shape: str = "flat"):
    """Pad whose face is fed only through the insert faces; flat, or convex
    with shape="parabolic"."""
    spec = BEARINGS[name]
    lumped = restrictor(name, psg, model)
    angles = 2.0 * np.pi * np.arange(spec["n"]) / spec["n"]
    centres = 0.5 * spec["pitch"] * np.array([np.cos(angles), np.sin(angles)])

    def kappa(x):
        inside = np.zeros(x.shape[1:], dtype=bool)
        for cx, cy in centres.T:
            inside |= np.hypot(x[0] - cx, x[1] - cy) <= 0.5 * spec["d"]
        return np.where(inside, lumped.kappa, 0.0)

    porous = replace(lumped, kappa=kappa)
    # element edges on the edge of every insert
    inserts = [(cx, cy, 0.5 * spec["d"]) for cx, cy in centres.T]
    return core.circular_pad(
        R01, porous=porous, ps=PA + psg, pa=PA, nrefs=NREFS, circles=inserts,
        shape=face(name) if shape == "parabolic" else None,
    )  # fmt: skip


NREFS = 4

# RMS deviation achieved, rounded up: (bearing, pressure, quantity, film shape)
TOLERANCE = {
    ("no1", "0p49", "free flow"): 0.33,
    ("no2", "0p49", "free flow"): 0.33,
    ("no1", "0p49", "load", "parabolic"): 0.07,
    ("no1", "0p49", "flow", "parabolic"): 0.39,
    ("no1", "0p29", "load", "parabolic"): 0.04,
    ("no1", "0p29", "flow", "parabolic"): 0.49,
    ("no2", "0p49", "load", "parabolic"): 0.06,
    ("no2", "0p49", "flow", "parabolic"): 0.13,
    ("no2", "0p29", "load", "parabolic"): 0.12,
    ("no2", "0p29", "flow", "parabolic"): 0.22,
    ("no1", "0p49", "stiffness", "parabolic"): 0.18,
    ("no1", "0p29", "stiffness", "parabolic"): 0.28,
    ("no2", "0p49", "stiffness", "parabolic"): 0.10,
    ("no2", "0p29", "stiffness", "parabolic"): 0.31,
}
# the same for the Knudsen skin on the bulk before grinding
SKIN_TOLERANCE = {
    ("no1", "0p49", "load", "parabolic"): 0.06,
    ("no1", "0p49", "flow", "parabolic"): 0.44,
    ("no1", "0p29", "load", "parabolic"): 0.03,
    ("no1", "0p29", "flow", "parabolic"): 0.48,
    ("no2", "0p49", "load", "parabolic"): 0.07,
    ("no2", "0p49", "flow", "parabolic"): 0.10,
    ("no2", "0p29", "load", "parabolic"): 0.04,
    ("no2", "0p29", "flow", "parabolic"): 0.20,
    ("no1", "free flow"): 0.14,
    ("no1", "before"): 0.02,
    ("no2", "before"): 0.02,
    ("no2", "free flow"): 0.05,
    ("no1", "0p49", "stiffness", "parabolic"): 0.15,
    ("no1", "0p29", "stiffness", "parabolic"): 0.28,
    ("no2", "0p49", "stiffness", "parabolic"): 0.18,
    ("no2", "0p29", "stiffness", "parabolic"): 0.26,
}
# the same for the Knudsen skin alone
KNUDSEN_TOLERANCE = {
    ("no1", "0p49", "load", "parabolic"): 0.07,
    ("no1", "0p49", "flow", "parabolic"): 0.46,
    ("no1", "0p29", "load", "parabolic"): 0.04,
    ("no1", "0p29", "flow", "parabolic"): 0.47,
    ("no2", "0p49", "load", "parabolic"): 0.07,
    ("no2", "0p49", "flow", "parabolic"): 0.10,
    ("no2", "0p29", "load", "parabolic"): 0.04,
    ("no2", "0p29", "flow", "parabolic"): 0.20,
    ("no1", "free flow"): 0.03,
    ("no2", "free flow"): 0.04,
    ("no1", "0p49", "stiffness", "parabolic"): 0.16,
    ("no1", "0p29", "stiffness", "parabolic"): 0.28,
    ("no2", "0p49", "stiffness", "parabolic"): 0.18,
    ("no2", "0p29", "stiffness", "parabolic"): 0.26,
}


def free_flow_before(name: str, psg):
    """Free flow in L/min of the bulk before grinding at the gauge pressures
    psg (Pa)."""
    porous = bulk(name)
    return np.array(
        [porous.free_flow(_area(name), PA + p, PA) * 6e4 for p in np.atleast_1d(psg)]
    )


def free_flow(name: str, psg_ref: float, psg, model: str = "darcy"):
    """Free flow in L/min at the supply gauge pressures psg (Pa) of the
    inserts of one bearing, their restrictor as film() sets it (Darcy from
    the measured free flow at psg_ref, or the Knudsen skin)."""
    lumped = restrictor(name, psg_ref, model)
    return np.array(
        [lumped.free_flow(_area(name), PA + p, PA) * 6e4 for p in np.atleast_1d(psg)]
    )


@functools.cache
def curves(name: str, psg: float, model: str = "darcy", shape: str = "flat"):
    """Dimensionless load and flow in L/min on GRID, the gap being the
    smallest one, at the centre of the face."""
    pad = film(name, psg, model, shape)
    states = [core.solve_static(pad, [h, 0.0, 0.0]) for h in GRID]
    w = np.array([s.force("h") for s in states]) / (psg * np.pi * R01**2)
    q = np.array([s.flow_normal for s in states]) * 6e4
    return w, q


def stiffness(name: str, psg: float, model: str, gaps) -> np.ndarray:
    """Dimensionless static stiffness Ks = -h dW/dh (the reference's Eq. 22)
    of the convex face at the gaps (m), from a spline of W on GRID."""
    w = curves(name, psg, model, "parabolic")[0]
    spline = CubicSpline(GRID, w)
    gaps = np.asarray(gaps, float)
    return -gaps * spline(gaps, 1)


def _tolerances(law: str) -> dict:
    return {"darcy": TOLERANCE, "both": SKIN_TOLERANCE, "knudsen": KNUDSEN_TOLERANCE}[
        law
    ]


def _verdict(law: str, darcy_key: str) -> str:
    return {"darcy": darcy_key, "both": "skin", "knudsen": "knudsen"}[law]


def comparisons() -> list:
    out = []
    for name in BEARINGS:
        for tag, psg in (("0p49", 0.49e6), ("0p29", 0.29e6)):
            for law, suffix in (
                ("darcy", ""),
                ("both", ", Darcy + Knudsen"),
                ("knudsen", ", Knudsen"),
            ):
                label = f"No. {name[-1]}, {psg * 1e-6:.2f} MPa"
                for quantity, unit, column, fig in (
                    ("load", "-", 0, "Fig. 14"),
                    ("flow", "L/min", 1, "Fig. 13"),
                ):
                    d = load_columns(DATA / f"{name}_{quantity}_{tag}mpa.csv")
                    measured = d["w" if quantity == "load" else "q_lpm"]
                    for shape, key in (("parabolic", "parabolic"),):
                        grid = curves(name, psg, law, shape)[column]
                        model = np.interp(d["h_um"] * 1e-6, GRID, grid)
                        out.append(
                        Comparison(
                            f"{quantity}, {label}, {shape}{suffix}", unit,
                            "bearing clearance [µm]", d["h_um"], measured, model,
                            tolerance=_tolerances(law)[name, tag, quantity, shape],
                            verdict=VERDICTS[_verdict(law, key)],
                            where=f"{fig}, p. 7", digitised=True,
                        )
                    )  # fmt: skip
    stiff = load_columns(DATA / "fig15_stiffness.csv")
    for name in BEARINGS:
        for tag, psg in (("0p49", 0.49e6), ("0p29", 0.29e6)):
            pick = (stiff["bearing"] == int(name[-1])) & np.isclose(
                stiff["psg_mpa"], psg * 1e-6
            )
            label = f"No. {name[-1]}, {psg * 1e-6:.2f} MPa"
            for law, suffix in (
                ("darcy", ""),
                ("both", ", Darcy + Knudsen"),
                ("knudsen", ", Knudsen"),
            ):
                out.append(
                    Comparison(
                        f"stiffness, {label}, parabolic{suffix}", "-",
                        "bearing clearance [µm]", stiff["h_um"][pick],
                        stiff["ks"][pick],
                        stiffness(name, psg, law, stiff["h_um"][pick] * 1e-6),
                        tolerance=_tolerances(law)[
                            name, tag, "stiffness", "parabolic"
                        ],
                        verdict=VERDICTS[_verdict(law, "parabolic")],
                        where="Fig. 15, p. 7", digitised=True,
                    )
                )  # fmt: skip
    before = load_columns(DATA / "fig12_free_flow_before.csv")
    test = load_columns(DATA / "fig12_free_flow.csv")
    for name in BEARINGS:
        out.append(
            Comparison(
                f"free flow before grinding, No. {name[-1]}, Darcy", "L/min",
                "supply pressure [MPa]", before["psg_mpa"], before["q_lpm"],
                free_flow_before(name, before["psg_mpa"] * 1e6),
                tolerance=SKIN_TOLERANCE[name, "before"],
                verdict=VERDICTS["before"], where="Fig. 12, p. 6",
                digitised=True,
            )
        )  # fmt: skip
        pick = test["bearing"] == int(name[-1])
        out.append(
            Comparison(
                f"free flow, No. {name[-1]}, Darcy", "L/min",
                "supply pressure [MPa]", test["psg_mpa"][pick],
                test["q_lpm"][pick],
                free_flow(name, SKIN_PSG, test["psg_mpa"][pick] * 1e6),
                tolerance=TOLERANCE[name, "0p49", "free flow"],
                verdict=VERDICTS["free_flow"], where="Fig. 12, p. 6",
                digitised=True,
            )
        )  # fmt: skip
        for law, suffix in (("both", "Darcy + Knudsen"), ("knudsen", "Knudsen")):
            out.append(
                Comparison(
                    f"free flow, No. {name[-1]}, {suffix}", "L/min",
                    "supply pressure [MPa]", test["psg_mpa"][pick],
                    test["q_lpm"][pick],
                    free_flow(name, SKIN_PSG, test["psg_mpa"][pick] * 1e6, law),
                    tolerance=_tolerances(law)[name, "free flow"],
                    verdict=VERDICTS["skin_free_flow"], where="Fig. 12, p. 6",
                    digitised=True,
                )
            )  # fmt: skip
    return out


# the same colour for a bearing in every figure; the reference measurement
# is black
BEARING_COLOURS = {"no1": "blue", "no2": "red"}
MARKERS = {"no1": "o", "no2": "^"}  # of the reference measurement, as the reference


def _source_figure(by_name, quantity: str, label: str):
    """One figure of the reference, the lower supply pressure on the left and
    the higher on the right, both bearings in each.

    The present solution in the colour of the bearing, with the convex face:
    Darcy solid, Darcy + Knudsen dashed, Knudsen alone dotted.
    """
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), constrained_layout=True)
    for ax, psg in zip(axes, ("0.29", "0.49"), strict=True):
        for name in BEARINGS:
            case = f"No. {name[-1]}, {psg} MPa"
            measured = by_name[f"{quantity}, {case}, parabolic"]
            order = np.argsort(measured.x)
            ax.plot(
                measured.x[order], measured.measured[order], MARKERS[name],
                color="black", mfc="none",
                label=f"No. {name[-1]}, reference measurement",
            )  # fmt: skip
            for suffix, style, text in (
                ("", "-", "Darcy"),
                (", Darcy + Knudsen", "--", "Darcy + Knudsen"),
                (", Knudsen", ":", "Knudsen"),
            ):
                c = by_name[f"{quantity}, {case}, parabolic{suffix}"]
                order = np.argsort(c.x)
                ax.plot(
                    c.x[order], c.model[order], style,
                    color=BEARING_COLOURS[name],
                    label=f"No. {name[-1]}, present solution, {text}",
                )  # fmt: skip
        ax.set_title(f"{psg} MPa", fontsize=9)
        ax.set_xlabel(display.label("Clearance", "m"), fontsize=9)
        ax.set_ylabel(label, fontsize=9)
        ax.set_xlim(0.0, 15.0)
        ax.set_ylim(bottom=0.0)
    # a row per bearing, columns reference, Darcy, Darcy + Knudsen, Knudsen
    # (the legend fills column by column)
    handles, labels = axes[0].get_legend_handles_labels()
    order = [0, 4, 1, 5, 2, 6, 3, 7]
    fig.legend(
        [handles[k] for k in order], [labels[k] for k in order],
        loc="outside upper center", ncol=4, fontsize=7, frameon=False,
    )  # fmt: skip
    return fig


def figure(comparisons):
    """Figs. 12 to 15 of the reference."""
    by_name = {c.name: c for c in comparisons}
    flow = _source_figure(by_name, "flow", display.label("Flow", "m³/s"))
    load = _source_figure(by_name, "load", "Load / (psg π r01²) [-]")
    stiffness_figure = _source_figure(by_name, "stiffness", "Ks = -h dW/dh [-]")
    test, (ax_before, ax) = plt.subplots(
        1, 2, figsize=(9.5, 4.2), constrained_layout=True
    )
    pressures = np.linspace(0.0, 0.6e6, 49)
    before = by_name["free flow before grinding, No. 1, Darcy"]
    ax_before.plot(
        before.x, before.measured, "o", color="black",
        label="No. 1 and No. 2, reference measurement",
    )  # fmt: skip
    for name, colour in BEARING_COLOURS.items():
        ax_before.plot(
            pressures * 1e-6, free_flow_before(name, pressures), "-", color=colour,
            label=f"No. {name[-1]}, Darcy",
        )  # fmt: skip
        c = by_name[f"free flow, No. {name[-1]}, Darcy"]
        ax.plot(
            c.x, c.measured, MARKERS[name], color="black", mfc="none",
            label=f"No. {name[-1]}, reference measurement",
        )  # fmt: skip
        ax.plot(
            pressures * 1e-6, free_flow(name, SKIN_PSG, pressures), "-",
            color=colour, label=f"No. {name[-1]}, Darcy",
        )  # fmt: skip
        for law, style, text in (
            ("both", "--", "Darcy + Knudsen"),
            ("knudsen", ":", "Knudsen"),
        ):
            ax.plot(
                pressures * 1e-6, free_flow(name, SKIN_PSG, pressures, law),
                style, color=colour, label=f"No. {name[-1]}, {text}",
            )  # fmt: skip
    for axis, title in ((ax_before, "before grinding"), (ax, "after grinding")):
        axis.set_xlabel("Supply pressure [MPa]", fontsize=9)
        axis.set_ylabel("Free flow [L/min]", fontsize=9)
        axis.set_xlim(0.0, 0.6)
        axis.set_ylim(bottom=0.0)
        axis.set_title(title.capitalize(), fontsize=9)
        axis.legend(fontsize=7, frameon=False, loc="upper left")
    ax.set_ylim(0.0, 5.0)

    return {
        "Fig. 12 of the reference.": test,
        "Fig. 13 of the reference.": flow,
        "Fig. 14 of the reference.": load,
        "Fig. 15 of the reference.": stiffness_figure,
        "Mesh and inserts.": geometry(
            [film(name, 0.49e6) for name in BEARINGS],
            titles=["No. 1", "No. 2"],
        ),
    }


if __name__ == "__main__":
    show(comparisons, figure)
