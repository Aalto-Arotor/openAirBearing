"""Heidler 2015: New Way 40 mm porous bushings, load, stiffness, tilt and flow."""

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.interpolate import CubicSpline

from openairbearing import core
from validation.common import Comparison, load_columns
from validation.figures import MARKERS, geometry, legend, overlay, show

TITLE = "Heidler 2015, Journal, New Way bushings"
SOURCE = (
    "N. Heidler, Untersuchungen zylindrischer Gasführungselemente für "
    "Hochvakuumanwendungen, dissertation, Technische Universität Ilmenau, 2015, "
    "https://www.db-thueringen.de/receive/dbt_mods_00027178"
)
KIND = "measurement"
JOURNAL = "Dissertation, TU Ilmenau"
MATERIAL = "graphite"
# parameter, value, where the reference gives it, and a mark for what it does
# not give: assumed, estimated or fitted
PARAMETERS = [
    ("Bore length", "76.2 mm", "p. 56", ""),
    ("Cylinder diameter", "40.017 mm", "Table 3.1, p. 58", ""),
    (
        "Radial clearance A, B, C",
        "11.0, 14.5, 19.0 µm (±2.0 to 2.5 µm, 2 sigma)",
        "Table 3.1, p. 58",
        "",
    ),
    (
        "Sleeve thickness",
        "3.2 mm",
        "not taken from the reference, p. 58",
        "assumed",
    ),
    (
        "Permeability A, B, C",
        "1.55, 1.52, 1.42 e-15 m², flat-layer formula on the bare-bushing flow",
        "p. 86",
        "",
    ),
    (
        "Permeability in the model",
        "the shell value with the same bare-bushing flow",
        "from the flat-layer value",
        "",
    ),
    (
        "Feed",
        "whole back of the sleeve; the feed grooves in the graphite of the "
        "New Way bushing are not modelled",
        "a distribution structure, p. 75; the CAD view of Abb. 3.23",
        "assumed",
    ),
    ("Densified bore surface", "in the lumped permeability", "p. 56", "assumed"),
    ("Form deviations", "not modelled, 4 to 5 µm", "Table 3.1", "assumed"),
    ("Gas", "nitrogen, 20 °C, 1.76e-5 Pa·s", "nitrogen only, p. 68", "assumed"),
    ("Supply pressure", "300, 400, 500 kPa absolute", "pp. 68 and 69", ""),
    ("Ambient pressure", "100 kPa and 1 kPa", "pp. 68 and 69", ""),
    ("Film at 1 kPa", "continuum, no slip", "not given", "assumed"),
    ("Minimum gap", "clearance minus eccentricity, shaft parallel", "p. 69", ""),
    ("Flow", "standard litres, 273.15 K and 101325 Pa", "DIN 1343, p. 44", ""),
    ("Accuracy of the force sensor", "±0.2 % of 1 kN", "Tabelle D.5, p. 165", ""),
    (
        "Reference measurement",
        "digitised, vector figures",
        "Abb. C.1 to C.3, pp. 156 to 158; Abb. 3.16 and 3.17, pp. 85 and 88",
        "",
    ),
]

DATA = Path(__file__).with_name("data")
GAS = core.NITROGEN
RADIUS = 20.01e-3
LENGTH = 76.2e-3
HP = 3.2e-3
CLEARANCE = {1: 11.0e-6, 2: 14.5e-6, 3: 19.0e-6}
# Permeabilities as the author reports them (p. 86). He derived them from the
# flow of the bare bushing with a flat-layer formula (his Eq. 2.20), so what he
# measured is that flow. The material permeability is re-extracted from the
# same flow with the sleeve as it is, a cylindrical shell, and the bearing is
# then modelled with that wall too.
KAPPA_FLAT_FORMULA = {1: 1.55e-15, 2: 1.52e-15, 3: 1.42e-15}
_BORE = 2.0 * np.pi * RADIUS * LENGTH


def _material_permeability(k_flat: float) -> float:
    bare_flow = core.Porous(kappa=k_flat, hp=HP).free_flow(_BORE, 5e5, gas=GAS)
    return core.Porous.from_free_flow(
        bare_flow, _BORE, 5e5, HP, gas=GAS, radius=RADIUS, wall="outside"
    ).kappa


KAPPA = {k: _material_permeability(v) for k, v in KAPPA_FLAT_FORMULA.items()}
NAME = {1: "A", 2: "B", 3: "C"}
RHO_N = 101325.0 / (GAS.R * 273.15)
MESH = {"n_circ": 48, "n_axial": 12}
NODES = 7
# Accuracy of the force sensor, Tabelle D.5 of the reference (p. 165): strain
# gauge sensor, range 1 kN, ±0.2 % of full scale. The flow meter is given as
# ±0.8 % of the reading plus ±0.3 % of full scale, which is not one absolute
# value, and none applies to the stiffness, a derivative of the load.
LOAD_ACCURACY = 0.002 * 1000.0  # N

VERDICTS = {
    "prediction": "Prediction from the stated inputs.",
    "vacuum": "Prediction. The film is treated as a continuum without slip at "
    "1 kPa ambient.",
    "stiffness": "Prediction. The measured stiffness is a numerical derivative of "
    "the load.",
    "flow": "Prediction with an assumed sleeve thickness.",
}
# Tolerance of each comparison: (quantity, bushing, ambient pressure [kPa]).
TOLERANCES = {
    ("load", 1, 100): 0.03,
    ("load", 2, 100): 0.11,
    ("load", 3, 100): 0.04,
    ("load", 1, 1): 0.07,
    ("load", 2, 1): 0.15,
    ("load", 3, 1): 0.02,
    ("stiff", 1, 100): 0.06,
    ("stiff", 2, 100): 0.16,
    ("stiff", 3, 100): 0.08,
    ("stiff", 1, 1): 0.06,
    ("stiff", 2, 1): 0.17,
    ("stiff", 3, 1): 0.07,
    ("flow", 1, 100): 0.38,
    ("flow", 2, 100): 0.58,
    ("flow", 3, 100): 0.34,
    ("flow", 1, 1): 0.37,
    ("flow", 2, 1): 0.59,
    ("flow", 3, 1): 0.34,
    "tilt": 0.16,
    ("supply flow", 1): 0.35,
    ("supply flow", 2): 0.55,
    ("supply flow", 3): 0.35,
}


def film(k, ps_kpa, pk_kpa):
    return core.journal(
        RADIUS, LENGTH, CLEARANCE[k], porous=core.Porous(kappa=KAPPA[k], hp=HP),
        ps=ps_kpa * 1e3, pa=pk_kpa * 1e3, gas=GAS, **MESH,
    )  # fmt: skip


def curves(k, ps_kpa, pk_kpa, h_lo, h_hi):
    """Splines of load [N] and flow [lN/min] over the minimum gap [µm]."""
    f = film(k, ps_kpa, pk_kpa)
    gaps = np.linspace(h_lo, min(h_hi, CLEARANCE[k] * 1e6), NODES)
    load, flow = [], []
    for h in gaps:
        state = core.solve_static(f, [CLEARANCE[k] - h * 1e-6, 0.0, 0.0, 0.0])
        load.append(-state.force("x"))
        flow.append(state.flow_supply / RHO_N * 6e4)
    return CubicSpline(gaps, load), CubicSpline(gaps, flow)


def centred_flow(k, ps_kpa, pk_kpa):
    """Gas consumption in lN/min of the centred bushing."""
    state = core.solve_static(film(k, ps_kpa, pk_kpa), [0.0, 0.0, 0.0, 0.0])
    return state.flow_supply / RHO_N * 6e4


def tilt_stiffness(k, ps_kpa, pk_kpa, gaps_um):
    """Tilt stiffness in the load plane, N·m/mrad, at each minimum gap."""
    f = film(k, ps_kpa, pk_kpa)
    out = []
    for h in gaps_um:
        e = CLEARANCE[k] - h * 1e-6
        step = 1e-3 * h * 1e-6 / (0.5 * LENGTH)
        plus = core.solve_static(f, [e, 0.0, 0.0, step]).force("ry")
        minus = core.solve_static(f, [e, 0.0, 0.0, -step]).force("ry")
        out.append(-(plus - minus) / (2.0 * step) * 1e-3)
    return np.array(out)


def comparisons() -> list:
    load = load_columns(DATA / "figC1_load.csv")
    stiff = load_columns(DATA / "figC2_radial_stiffness.csv")
    flow = load_columns(DATA / "figC3_gas_consumption.csv")
    model = {name: np.zeros_like(t["hmin_um"]) for name, t in
             (("load", load), ("stiff", stiff), ("flow", flow))}  # fmt: skip
    for k in (1, 2, 3):
        for ps in (300, 400, 500):
            for pk in (100, 1):

                def rows(t, k=k, ps=ps, pk=pk):
                    return (
                        (t["combination"] == k) & (t["ps_kpa"] == ps)
                        & (t["pk_kpa"] == pk)
                    )  # fmt: skip

                masks = {"load": rows(load), "stiff": rows(stiff), "flow": rows(flow)}
                gaps = np.concatenate(
                    [t["hmin_um"][masks[n]] for n, t in
                     (("load", load), ("stiff", stiff), ("flow", flow))]
                )  # fmt: skip
                f_spline, q_spline = curves(k, ps, pk, gaps.min(), gaps.max())
                h = np.minimum(load["hmin_um"][masks["load"]], CLEARANCE[k] * 1e6)
                model["load"][masks["load"]] = f_spline(h)
                model["stiff"][masks["stiff"]] = -f_spline(
                    stiff["hmin_um"][masks["stiff"]], 1
                )
                h = np.minimum(flow["hmin_um"][masks["flow"]], CLEARANCE[k] * 1e6)
                model["flow"][masks["flow"]] = q_spline(h)

    out = []
    for pk in (100, 1):
        for k in (1, 2, 3):
            for name, t, column, unit, where, scale in (
                ("load", load, "load_n", "N", "Abb. C.1, p. 156", True),
                ("stiff", stiff, "stiffness_n_per_um", "N/µm", "Abb. C.2, p. 157",
                 False),
                ("flow", flow, "flow_ln_per_min", "lN/min", "Abb. C.3, p. 158", False),
            ):  # fmt: skip
                mask = (t["combination"] == k) & (t["pk_kpa"] == pk)
                label = {"load": "load", "stiff": "radial stiffness", "flow": "flow"}
                key = {
                    "load": "prediction" if pk == 100 else "vacuum",
                    "stiff": "stiffness",
                    "flow": "flow",
                }[name]
                out.append(
                    Comparison(
                        f"{label[name]}, {NAME[k]}, pk {pk} kPa", unit,
                        "minimum gap [µm]", t["hmin_um"][mask], t[column][mask],
                        model[name][mask], tolerance=TOLERANCES[name, k, pk],
                        verdict=VERDICTS[key],
                        where=where, digitised=True,
                        # the load passes through zero at the centred position:
                        # relate deviations to the largest measured load
                        scale=float(t[column][mask].max()) if scale else None,
                        extra={"ps_kpa": t["ps_kpa"][mask]}
                        | ({"uncertainty": LOAD_ACCURACY} if name == "load" else {}),
                    )
                )  # fmt: skip

    supply = load_columns(DATA / "fig3_16_flow_supply.csv")
    for k in (1, 2, 3):
        mask = supply["combination"] == k
        out.append(
            Comparison(
                f"flow over supply pressure, {NAME[k]}", "lN/min",
                "supply pressure [kPa]", supply["ps_kpa"][mask],
                supply["flow_ln_per_min"][mask],
                [centred_flow(k, ps, pk) for ps, pk in
                 zip(supply["ps_kpa"][mask], supply["pk_kpa"][mask], strict=True)],
                tolerance=TOLERANCES["supply flow", k], verdict=VERDICTS["flow"],
                where="Abb. 3.16, p. 85", digitised=True,
                extra={"pk_kpa": supply["pk_kpa"][mask]},
            )
        )  # fmt: skip

    tilt = load_columns(DATA / "fig3_17_tilt_stiffness.csv")
    nodes = np.linspace(tilt["h_um"].min(), tilt["h_um"].max(), NODES)
    spline = CubicSpline(nodes, tilt_stiffness(2, 300, 100, nodes))
    out.append(
        Comparison(
            "tilt stiffness, B, 300 kPa, pk 100 kPa", "N·m/mrad", "mean gap [µm]",
            tilt["h_um"], tilt["ck_nm_per_mrad"], spline(tilt["h_um"]),
            tolerance=TOLERANCES["tilt"], verdict=VERDICTS["prediction"],
            where="Abb. 3.17, p. 88", digitised=True,
        )
    )  # fmt: skip
    return out


SUPPLY_MARKERS = {500: "s", 400: "^", 300: "o"}  # kPa, as the reference
AMBIENT_COLOURS = {100: "blue", 1: "red"}  # kPa


def _by_supply(c):
    """The curves packed into one comparison, one per supply pressure [kPa],
    each in the order of the gap."""
    out = {}
    for ps in np.unique(c.extra["ps_kpa"]):
        rows = np.nonzero(c.extra["ps_kpa"] == ps)[0]
        rows = rows[np.argsort(c.x[rows], kind="stable")]
        out[int(ps)] = replace(
            c, x=c.x[rows], measured=c.measured[rows], model=c.model[rows]
        )
    return out


def _bushings(by_name, quantity, label):
    """One panel per bushing, as the reference: the colour tells the ambient
    pressure (blue 100 kPa, red 1 kPa), the marker the supply pressure."""
    fig, axes = plt.subplots(
        1, 3, figsize=(11.5, 4.4), sharey=True, constrained_layout=True
    )
    for ax, k in zip(axes, NAME, strict=True):
        for pk, colour in AMBIENT_COLOURS.items():
            curves = _by_supply(by_name[f"{quantity}, {NAME[k]}, pk {pk} kPa"])
            for ps, marker in SUPPLY_MARKERS.items():
                first = len(ax.lines)
                overlay(ax, [curves[ps]], colours=(colour,))
                ax.lines[first].set_marker(marker)
        ax.set_xlim(left=0.0)
        ax.set_xlabel("Minimum gap [µm]", fontsize=9)
        ax.set_ylabel("")
        ax.set_title(f"{NAME[k]}, {CLEARANCE[k] * 1e6:g} µm", fontsize=9)
    axes[0].set_ylim(bottom=0.0)  # the panels share it: set once all are drawn
    axes[0].set_ylabel(label, fontsize=9)
    handles = [
        Line2D([], [], color=colour, lw=1.5, label=f"ambient {pk} kPa")
        for pk, colour in AMBIENT_COLOURS.items()
    ]
    handles += [
        Line2D([], [], color="grey", marker=marker, mfc="none", ms=5, ls="none",
               label=f"supply {ps} kPa")
        for ps, marker in SUPPLY_MARKERS.items()
    ]  # fmt: skip
    fig.legend(
        handles=handles,
        title="Markers: reference measurement. Lines: present solution.",
        title_fontsize=8,
        loc="outside upper center",
        ncol=5,
        fontsize=8,
        frameon=False,
    )
    return fig


def figure(comparisons):
    """Abb. C.1 to C.3, 3.16 and 3.17 of the reference."""
    by_name = {c.name: c for c in comparisons}

    tilt, ax = plt.subplots(figsize=(5.6, 4.4), constrained_layout=True)
    c = by_name["tilt stiffness, B, 300 kPa, pk 100 kPa"]
    order = np.argsort(c.x, kind="stable")
    overlay(
        ax, [replace(c, x=c.x[order], measured=c.measured[order], model=c.model[order])]
    )
    ax.set_xlim(2.0, 14.0)
    ax.set_ylim(0.0, 30.0)
    ax.set_xlabel("Mean gap [µm]", fontsize=9)
    ax.set_ylabel("Tilt stiffness [N·m/mrad]", fontsize=9)
    legend(tilt, ax, [("reference measurement", "present solution")], fontsize=8)

    # one panel per bushing, as Abb. C.1 to C.3: six series do not share one
    supply, axes = plt.subplots(
        1, 3, figsize=(11.5, 4.4), sharey=True, constrained_layout=True
    )
    pressures = np.linspace(300.0, 500.0, 5)
    for ax, k in zip(axes, NAME, strict=True):
        c = by_name[f"flow over supply pressure, {NAME[k]}"]
        for (pk, colour), marker in zip(AMBIENT_COLOURS.items(), MARKERS, strict=False):
            rows = c.extra["pk_kpa"] == pk
            ax.plot(
                c.x[rows], c.measured[rows], marker, color=colour, mfc="none",
                label=f"ambient {pk} kPa, reference measurement",
            )  # fmt: skip
            ax.plot(
                pressures, [centred_flow(k, ps, pk) for ps in pressures],
                "-", color=colour, label=f"ambient {pk} kPa, present solution, centred",
            )  # fmt: skip
        ax.set_xlabel("Supply pressure [kPa]", fontsize=9)
        ax.set_title(f"{NAME[k]}, {CLEARANCE[k] * 1e6:g} µm", fontsize=9)
    axes[0].set_ylabel("Gas consumption [lN/min]", fontsize=9)
    axes[0].set_ylim(bottom=0.0)
    legend(
        supply,
        axes,
        [
            (
                f"ambient {pk} kPa, reference measurement",
                f"ambient {pk} kPa, present solution, centred",
            )
            for pk in AMBIENT_COLOURS
        ],
        fontsize=8,
    )

    return {
        "Abb. C.1 of the reference.": _bushings(by_name, "load", "Load [N]"),
        "Abb. C.2 of the reference.": _bushings(
            by_name, "radial stiffness", "Radial stiffness [N/µm]"
        ),
        "Abb. C.3 of the reference.": _bushings(
            by_name, "flow", "Gas consumption [lN/min]"
        ),
        "Abb. 3.16 of the reference.": supply,
        "Abb. 3.17 of the reference, bushing B, 300 kPa.": tilt,
        "Mesh of the bore, unrolled.": geometry(film(2, 300, 100)),
    }


if __name__ == "__main__":
    show(comparisons, figure)
