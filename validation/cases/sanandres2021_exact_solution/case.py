"""San Andrés, Yang, Devitt 2021: 76 mm porous journal, analytical and FE results."""

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from openairbearing import core
from validation.common import Comparison, load_columns
from validation.figures import COLOURS, MARKERS, geometry, legend, overlay, show

TITLE = "San Andrés 2021, Journal, exact solution"
SOURCE = (
    "L. San Andrés, J. Yang, A. Devitt, Porous gas journal bearings: an exact "
    "solution revisited and force coefficients for stable rotordynamic "
    "performance, Applied Sciences 11 (2021) 7949, doi:10.3390/app11177949"
)
KIND = "benchmark"
JOURNAL = "Applied Sciences"
MATERIAL = "carbon graphite"
RELATED = [
    "New Way Air Bearings, Specification sheet for Porous Media air bushing, "
    "3.00 inch inside diameter, part no. 3307501 (the reference's [27]): the "
    "static stiffness of the bushing at 5.15 bar.",
]
# parameter, value, where the reference gives it, and a mark for what it does
# not give: assumed, estimated or fitted
PARAMETERS = [
    ("Diameter, length", "76.2 mm, 88.8 mm", "Table 1, p. 9", ""),
    ("Porous layer thickness", "2.71 mm", "Table 1, p. 9", ""),
    (
        "Permeability",
        "8.2e-16 m²",
        "Table 1; fitted by the reference to its flow test, Fig. 3",
        "",
    ),
    ("Radial clearance", "0.010 mm", "pp. 10 to 17", ""),
    ("Supply pressure", "2 to 8 bar absolute", "Table 1, p. 9", ""),
    ("Ambient pressure", "1 bar", "Table 1, p. 9", ""),
    ("Gas", "air, 18.3e-6 Pa·s, 287.05 J/(kg·K), 294 K", "Table 1, p. 9", ""),
    (
        "Speed",
        "25 000 rpm",
        "Table 1 (25 krpm); speed number 7",
        "",
    ),
    (
        "Porous layer",
        "flat, flow through the thickness only",
        "Eq. 1, p. 2",
        "",
    ),
    ("Flow in standard litres", "air density 1.2 kg/m³", "Table 1, p. 9", ""),
    (
        "Stiffness",
        "central difference, 0.1 % of the clearance",
        "not from the reference",
        "assumed",
    ),
    (
        "Data sheet stiffness",
        "159 MN/m at 5.15 bar, clearance 0.010 mm",
        "p. 13, from the specification sheet [27]",
        "",
    ),
    (
        "Reference solution",
        "tabulated (Table 2, text), digitised (Figs. 3 and 8)",
        "pp. 10 to 17",
        "",
    ),
]

DATA = Path(__file__).with_name("data")
PA = 1.0e5
GAS = core.IdealGas("air", mu0=18.3e-6, R=287.05, T=294.0)
RADIUS = 38.1e-3
LENGTH = 88.8e-3
CLEARANCE = 10e-6
POROUS = core.Porous(kappa=8.2e-16, hp=2.71e-3)
AREA = 2.0 * np.pi * RADIUS * LENGTH
RPM = 25000.0
MESH = {"n_circ": 48, "n_axial": 16}
# the manufacturer's static stiffness, MN/m, at 5.15 bar absolute (p. 13)
DATA_SHEET_PS = 5.15
DATA_SHEET_KS = 159.0

VERDICTS = {
    "exact": "Code to code on the same equations, to the printed digits of the "
    "reference.",
    "rotation": "Code to code. With rotation the reference's closed form uses the "
    "axially averaged film pressure in the speed number.",
    "fe": "Code to code on the same equations, against the FE reference "
    "solution; digitised.",
    "fit": "Permeability fitted by the reference to these measured points.",
    "data_sheet": "Prediction against the manufacturer's value; the clearance "
    "of that bushing is nominal.",
}


def film(ps_bar, rpm=0.0):
    return core.journal(
        RADIUS, LENGTH, CLEARANCE, porous=POROUS, ps=ps_bar * 1e5, pa=PA, gas=GAS,
        omega=rpm * 2.0 * np.pi / 60.0, **MESH,
        wall="flat",  # the reference's exact solution is for a flat wall
    )  # fmt: skip


def stiffness_x(f):
    """(Kxx, Kyx) in N/m at the centre: the force change per unit x displacement."""
    e = np.array([1e-3 * CLEARANCE, 0.0, 0.0, 0.0])
    plus, minus = core.solve_static(f, e).wrench, core.solve_static(f, -e).wrench
    return -(plus[:2] - minus[:2]) / (2.0 * e[0])


def comparisons() -> list:
    out = []

    t = load_columns(DATA / "table2_stiffness.csv")
    still = np.array([stiffness_x(film(ps))[0] for ps in t["ps_bar"]]) * 1e-6
    turning = np.array([stiffness_x(film(ps, RPM)) for ps in t["ps_bar"]]) * 1e-6
    where = "Table 2, p. 16 (tabulated, analytical solution)"
    out.append(
        Comparison(
            "aerostatic stiffness KS, 0 rpm", "MN/m", "supply pressure [bar abs]",
            t["ps_bar"], t["ks_mn_per_m"], still, tolerance=0.01,
            verdict=VERDICTS["exact"],
            where=where,
        )
    )  # fmt: skip
    out.append(
        Comparison(
            "direct stiffness KXX, 25 000 rpm", "MN/m", "supply pressure [bar abs]",
            t["ps_bar"], t["kxx_mn_per_m"], turning[:, 0], tolerance=0.04,
            verdict=VERDICTS["rotation"],
            where=where,
        )
    )  # fmt: skip
    out.append(
        Comparison(
            "cross stiffness |KXY|, 25 000 rpm", "MN/m", "supply pressure [bar abs]",
            t["ps_bar"], t["kxy_mn_per_m"], np.abs(turning[:, 1]), tolerance=0.04,
            verdict=VERDICTS["rotation"],
            where=where,
        )
    )  # fmt: skip

    v = load_columns(DATA / "text_values.csv")["value"]
    limit = POROUS.free_flow(AREA, 6e5, PA, GAS) * float(GAS.rho(PA)) * 1e3
    flow_6 = core.solve_static(film(6.0), np.zeros(4)).flow_supply * 1e3
    f515 = film(5.15)
    flow_515 = core.solve_static(f515, np.zeros(4)).flow_supply / 1.2 * 6e4
    model = [limit, flow_6 / limit, stiffness_x(f515)[0] * 1e-6, flow_515]
    out.append(
        Comparison(
            "numbers quoted in the text", "g/s, -, MN/m, L/min", "item (see CSV)",
            [1, 2, 3, 4], v, model, tolerance=0.005,
            verdict=VERDICTS["exact"],
            where="pp. 10 and 13 (quoted numbers, analytical solution)",
        )
    )  # fmt: skip

    out.append(
        Comparison(
            "aerostatic stiffness KS, data sheet", "MN/m",
            "supply pressure [bar abs]", [DATA_SHEET_PS], [DATA_SHEET_KS],
            [stiffness_x(f515)[0] * 1e-6], tolerance=0.03,
            verdict=VERDICTS["data_sheet"],
            where="p. 13, specification sheet [27] of the reference",
        )
    )  # fmt: skip

    d = load_columns(DATA / "fig8_load_fe.csv")
    films = {}
    load = []
    for rpm, ps, ecc in zip(d["speed_rpm"], d["ps_bar"], d["ecc_ratio"], strict=True):
        if (rpm, ps) not in films:
            films[rpm, ps] = film(ps, rpm)
        state = core.solve_static(films[rpm, ps], [ecc * CLEARANCE, 0.0, 0.0, 0.0])
        load.append(np.hypot(state.force("x"), state.force("y")))
    load = np.array(load)
    for rpm, tolerance in ((0.0, 0.03), (RPM, 0.02)):
        mask = d["speed_rpm"] == rpm
        out.append(
            Comparison(
                f"load vs eccentricity, reference solution, FE, {rpm:.0f} rpm", "N",
                "eccentricity ratio", d["ecc_ratio"][mask], d["load_n"][mask],
                load[mask], tolerance=tolerance, verdict=VERDICTS["fe"],
                where="Fig. 8, p. 17", digitised=True,
                extra={"ps_bar": d["ps_bar"][mask]},
            )
        )  # fmt: skip

    test = load_columns(DATA / "fig3_flow_test.csv")
    ps = np.sqrt(test["dp2_bar2"] + 1.0) * 1e5
    model = [POROUS.free_flow(AREA, p, PA, GAS) * float(GAS.rho(PA)) * 1e3 for p in ps]
    out.append(
        Comparison(
            "measured flow of the bare bushing (fit check)", "g/s",
            "ps² - pa² [bar²]", test["dp2_bar2"], test["mass_flow_g_per_s"], model,
            tolerance=0.08,
            verdict=VERDICTS["fit"],
            where="Fig. 3, p. 10", digitised=True,
        )
    )  # fmt: skip
    return out


ECCENTRICITIES = np.linspace(0.0, 0.95, 20)  # where the curves of Fig. 8 are drawn


def load_curve(ps_bar, rpm):
    """Load in N of the shaft displaced along x, over ECCENTRICITIES."""
    f = film(ps_bar, rpm)
    loads = []
    for ecc in ECCENTRICITIES:
        state = core.solve_static(f, [ecc * CLEARANCE, 0.0, 0.0, 0.0])
        loads.append(np.hypot(state.force("x"), state.force("y")))
    return np.array(loads)


def _by_supply(c):
    """The curves packed into one comparison, one per supply pressure [bar]."""
    ps = c.extra["ps_bar"]
    return {
        p: replace(
            c, x=c.x[ps == p], measured=c.measured[ps == p], model=c.model[ps == p]
        )
        for p in np.unique(ps)
    }


def figure(comparisons):
    """Fig. 8, Table 2 and Fig. 3 of the reference.

    The present solution is drawn through the points at which it was solved,
    which are the points of the reference.
    """
    by_name = {c.name: c for c in comparisons}
    colours = {2.0: "blue", 4.0: "red", 6.0: "black", 8.0: "magenta"}  # bar

    loads, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), constrained_layout=True)
    for ax, rpm, title in zip(
        axes, (0.0, RPM), ("(a) 0 rpm", "(b) 25 000 rpm"), strict=True
    ):
        curves = _by_supply(
            by_name[f"load vs eccentricity, reference solution, FE, {rpm:.0f} rpm"]
        )
        overlay(
            ax,
            [curves[ps] for ps in colours],
            labels=[f"{ps:.0f} bar" for ps in colours],
            colours=tuple(colours.values()),
            reference="reference solution, FE",
            model=False,
        )
        # the present solution over the whole axis of the reference's figure
        for ps, colour in colours.items():
            ax.plot(
                ECCENTRICITIES, load_curve(ps, rpm), color=colour,
                label=f"{ps:.0f} bar, present solution",
            )  # fmt: skip
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 4000.0)
        ax.set_xlabel("Eccentricity ratio", fontsize=9)
        ax.set_ylabel("Load [N]", fontsize=9)
        ax.set_title(title, fontsize=9)
    legend(
        loads,
        axes,
        [
            (f"{ps:.0f} bar, reference solution, FE", f"{ps:.0f} bar, present solution")
            for ps in colours
        ],
    )

    stiffness, ax = plt.subplots(figsize=(5.2, 4.0), constrained_layout=True)
    overlay(
        ax,
        [
            by_name["aerostatic stiffness KS, 0 rpm"],
            by_name["direct stiffness KXX, 25 000 rpm"],
            by_name["cross stiffness |KXY|, 25 000 rpm"],
        ],
        labels=["KS, 0 rpm", "KXX, 25 000 rpm", "|KXY|, 25 000 rpm"],
        reference="reference solution, analytical",
    )
    ax.plot(
        DATA_SHEET_PS,
        DATA_SHEET_KS,
        MARKERS[3],
        color=COLOURS[0],  # KS, as the first series
        mfc="none",
        label="KS, data sheet",
    )
    ax.set_xlabel("Supply pressure [bar]", fontsize=9)
    ax.set_ylabel("Stiffness [MN/m]", fontsize=9)
    legend(
        stiffness,
        ax,
        [
            (
                "KS, 0 rpm, reference solution, analytical",
                "KS, 0 rpm, present solution",
            ),
            ("KS, data sheet", None),
            (
                "KXX, 25 000 rpm, reference solution, analytical",
                "KXX, 25 000 rpm, present solution",
            ),
            (
                "|KXY|, 25 000 rpm, reference solution, analytical",
                "|KXY|, 25 000 rpm, present solution",
            ),
        ],
    )

    flow, (ax, ax_lpm) = plt.subplots(1, 2, figsize=(9.5, 4.0), constrained_layout=True)
    test = by_name["measured flow of the bare bushing (fit check)"]
    overlay(ax, [test])
    ax.set_xlim(0.0, 50.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("ps² - pa² [bar²]", fontsize=9)
    ax.set_ylabel("Mass flow [g/s]", fontsize=9)
    legend(flow, ax, [("reference measurement", "present solution")], fontsize=8)
    # the same in litres per minute of air at ambient over the pressure drop
    lpm = 1e-3 / float(GAS.rho(PA)) * 6e4  # g/s to L/min at ambient
    drop = np.sqrt(test.x + 1.0) - 1.0  # ps - pa in bar, from ps² - pa² with pa = 1
    overlay(
        ax_lpm,
        [replace(test, x=drop, measured=test.measured * lpm, model=test.model * lpm)],
        model=False,
    )
    ps = np.linspace(1.0, 7.5, 60) * 1e5
    ax_lpm.plot(
        (ps - PA) * 1e-5,
        [POROUS.free_flow(AREA, p, PA, GAS) * 6e4 for p in ps],
        color="blue",
    )
    ax_lpm.set_xlim(0.0, 6.5)
    ax_lpm.set_ylim(bottom=0.0)
    ax_lpm.set_xlabel("ps - pa [bar]", fontsize=9)
    ax_lpm.set_ylabel("Flow [L/min at ambient]", fontsize=9)

    return {
        "Fig. 8 of the reference.": loads,
        "Table 2 of the reference.": stiffness,
        "Fig. 3 of the reference: flow of the bare bushing.": flow,
        "Mesh of the bore, unwrapped.": geometry(film(6.0)),
    }


if __name__ == "__main__":
    show(comparisons, figure)
