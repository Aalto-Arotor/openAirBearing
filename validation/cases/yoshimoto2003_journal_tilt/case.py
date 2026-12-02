"""8 mm graphite journal bearing with a surface layer: tilt moment, load, free flow."""

import functools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar

from openairbearing import core
from validation.common import Comparison, load_columns
from validation.figures import geometry, show

TITLE = "Yoshimoto 2003, Journal, tilt moment"
SOURCE = (
    "S. Yoshimoto, H. Tozuka, S. Dambara, Static characteristics of aerostatic "
    "porous journal bearings with a surface-restricted layer, Proceedings of "
    "the Institution of Mechanical Engineers Part J: Journal of Engineering "
    "Tribology 217 (2003) 125-133, doi:10.1243/13506500360603552"
)
KIND = "measurement"
JOURNAL = "Proc. IMechE Part J"
MATERIAL = "graphite"
# parameter, value, where the reference gives it, and a mark for what it does
# not give: assumed, estimated or fitted
PARAMETERS = [
    ("Bore diameter, length", "8.0 mm, 12 mm", "Table 2, p. 130", ""),
    ("Bush outer diameter", "12 mm: a wall of 2 mm", "Table 2, p. 130", ""),
    (
        "Feed",
        "a circumferential groove 8 mm wide around the middle of the bush",
        "Table 2 and Fig. 6, p. 130",
        "",
    ),
    ("End faces of the bush", "sealed", "end seal, Table 2, p. 130", ""),
    (
        "Bulk permeability",
        "4.3e-15 m², as stated",
        "Table 2, p. 130, fitted by the reference to Fig. 9",
        "",
    ),
    (
        "Bulk permeability, refitted",
        "{kappa:.2f}e-15 m², least squares on the free flow before smearing",
        "Fig. 9, p. 130",
        "fitted",
    ),
    (
        "Surface layer",
        "conductance ratio to the bulk alpha = 1.44, as stated",
        "p. 130, fitted by the reference to Fig. 9",
        "",
    ),
    (
        "Surface layer, refitted",
        "alpha = {alpha:.2f}, least squares on the free flow after smearing",
        "Fig. 9, p. 130",
        "fitted",
    ),
    (
        "Surface layer thickness",
        "50 µm; load and moment hardly depend on it",
        "not given",
        "assumed",
    ),
    ("Permeability along the wall", "equal to that through it", "not given", "assumed"),
    ("Supply pressure", "0.49 MPa gauge", "Figs. 11 and 12, p. 131", ""),
    ("Ambient, gas", "101325 Pa, air at 20 °C", "not given", "assumed"),
    ("Clearances", "8, 11 and 14 µm", "Figs. 11 and 12, p. 131", ""),
    ("Shaft and bush", "round and straight", "not given", "assumed"),
    ("Volume flow", "referred to ambient", "not given", "assumed"),
    (
        "Dimensionless load and moment",
        "w/((ps - pa) D L) and m/((ps - pa) D L²)",
        "p. 125",
        "",
    ),
    (
        "Eccentricity ratio under a couple",
        "shaft displacement at the bearing end over the clearance",
        "p. 131",
        "",
    ),
    (
        "Column model",
        "fed over the 8 mm that face the groove, the 2 mm at each end sealed",
        "groove width, Table 2, p. 130",
        "",
    ),
    ("Reference measurement", "digitised", "Figs. 9, 11 and 12, pp. 130-131", ""),
]
# what the case computes and the table above shows, as last computed: the
# refitted bulk permeability in 1e-15 m² and the layer conductance ratio
STORED = {"kappa": 3.85, "alpha": 1.17}
VERDICTS = {
    "stated": "Prediction with the permeability and layer the reference "
    "fitted to the free flow with its own model.",
    "fitted": "Prediction with permeability and layer refitted to the free "
    "flow with this model.",
    "column": "Prediction; the 2 mm at each end of the film are sealed.",
    "flow": "Permeability and layer fitted to these points, by the reference or here.",
}

DATA = Path(__file__).with_name("data")
PA = 101325.0
PS = PA + 0.49e6  # Figs. 11 and 12, p. 131
R0 = 4e-3  # Table 2, p. 130
R1 = 6e-3  # Table 2, p. 130
LENGTH = 12e-3  # Table 2, p. 130
GROOVE = 8e-3  # Table 2, p. 130
K_BULK = 4.3e-15  # Table 2, p. 130
ALPHA = 1.44  # p. 130
HP = R1 - R0  # the sleeve wall; its curvature is taken by wall="outside"
LAYER = 50e-6  # assumed; 25 to 100 µm move load and moment by under 0.1 %
# The 24 x 16 mesh: load and moment within 0.1 % of a 32 x 24 one, free flow
# within 0.5 %.
N_CIRC, N_AXIAL = 24, 16
EPS = np.round(np.arange(0.0, 0.91, 0.1), 2)
EPS_MAX = 0.9
CLEARANCES = (8, 11, 14)  # µm
SCALE = (PS - PA) * 2.0 * R0 * LENGTH
MODELS = {
    "stated": "volume, as stated",
    "fitted": "volume, refitted",
    "column": "column",
}


def _groove(x):
    """The back of the bush that faces the supply groove."""
    return np.abs(x[1]) <= GROOVE / 2.0 + 1e-9


def film(clearance: float, model: str = "stated", ps: float = PS):
    """The journal film of one present solution.

    volume: the 2 mm wall as a body fed from the groove on its outside, its
    end faces sealed, the epoxy as a surface layer that takes 1/(1 + alpha)
    of the bulk flow. column: fed only where the film faces the groove.
    """
    if model == "column":
        series = K_BULK * ALPHA / (1.0 + ALPHA)

        def kappa(x):
            return np.where(np.abs(x[1]) <= GROOVE / 2.0, series, 0.0)

        porous = core.Porous(kappa=kappa, hp=HP)
    else:
        bulk, alpha = (K_BULK, ALPHA) if model == "stated" else fitted_inputs()
        porous = _volume(bulk, alpha)
    return core.journal(
        R0, LENGTH, clearance, porous=porous, ps=ps, pa=PA, n_circ=N_CIRC,
        n_axial=N_AXIAL, axial_marks=(-GROOVE / 2.0, GROOVE / 2.0),
    )  # fmt: skip


def _volume(bulk: float, alpha: float | None):
    """The bush as a volume; alpha None: no surface layer (before smearing)."""
    if alpha is None:
        return core.Porous(kappa=bulk, hp=HP, model="volume", feed_area=_groove)
    return core.Porous(
        kappa=bulk * alpha / (1.0 + alpha), hp=HP, model="volume",
        feed_area=_groove, layer_flow_reduction=1.0 / (1.0 + alpha),
        layer_thickness=LAYER,
    )  # fmt: skip


def _free_flow(bulk: float, alpha: float | None, ratios) -> np.ndarray:
    """Flow through the bush without a shaft, L/min referred to ambient, at
    (ps - pa)/pa: a clearance of 1 mm leaves the bore at ambient."""
    out = []
    for ratio in ratios:
        f = core.journal(
            R0, LENGTH, 1e-3, porous=_volume(bulk, alpha), ps=PA * (1.0 + ratio),
            pa=PA, n_circ=N_CIRC, n_axial=N_AXIAL,
            axial_marks=(-GROOVE / 2.0, GROOVE / 2.0),
        )  # fmt: skip
        state = core.solve_static(f, [0.0, 0.0, 0.0, 0.0])
        out.append(state.flow_supply / float(f.gas.rho(PA)) * 6e4)
    return np.array(out)


def _column_free_flow(kappa: float, ratios) -> np.ndarray:
    """The same with the column under the groove, L/min."""
    porous = core.Porous(kappa=kappa, hp=HP)
    area = 2.0 * np.pi * R0 * GROOVE
    return np.array([
        porous.free_flow(area, PA * (1.0 + r), PA, radius=R0, wall="outside") * 6e4
        for r in ratios
    ])  # fmt: skip


@functools.cache
def fitted_inputs() -> tuple:
    """Bulk permeability (m²) by least squares on the relative free flow
    before smearing, then alpha on that after smearing, both with the volume."""
    flow = load_columns(DATA / "free_flow.csv")
    before, after = flow["layer"] == 0, flow["layer"] == 1

    def misfit(model, pick):
        return np.sum((model / flow["q_lpm"][pick] - 1.0) ** 2)

    k = minimize_scalar(
        lambda x: misfit(_free_flow(np.exp(x), None, flow["ps"][before]), before),
        bracket=(np.log(STORED["kappa"] * 0.95e-15), np.log(STORED["kappa"] * 1e-15)),
        tol=1e-5,
    ).x  # fmt: skip
    bulk = float(np.exp(k))
    a = minimize_scalar(
        lambda x: misfit(_free_flow(bulk, np.exp(x), flow["ps"][after]), after),
        bracket=(np.log(STORED["alpha"] * 0.95), np.log(STORED["alpha"])),
        tol=1e-5,
    ).x  # fmt: skip
    return bulk, float(np.exp(a))


def fitted() -> dict:
    """The computed values of STORED, in their units."""
    bulk, alpha = fitted_inputs()
    return {"kappa": bulk * 1e15, "alpha": alpha}


@functools.cache
def curves(h_um: int, model: str):
    """Dimensionless load and tilt moment on EPS."""
    clearance = h_um * 1e-6
    f = film(clearance, model)
    load, moment = [0.0], [0.0]
    for eps in EPS[1:]:
        radial = core.solve_static(f, [eps * clearance, 0.0, 0.0, 0.0])
        tilted = core.solve_static(f, [0.0, 0.0, 0.0, 2.0 * eps * clearance / LENGTH])
        load.append(-radial.force("x") / SCALE)
        moment.append(-tilted.force("ry") / (SCALE * LENGTH))
    return np.array(load), np.array(moment)


# rms deviation when last looked at, rounded up
TOLERANCE = {
    ("free flow", "stated"): 0.23,
    ("free flow", "fitted"): 0.07,
    ("free flow", "column"): 0.11,
    ("load", 8, "stated"): 0.48,
    ("load", 8, "fitted"): 0.47,
    ("load", 8, "column"): 0.38,
    ("load", 11, "stated"): 0.08,
    ("load", 11, "fitted"): 0.08,
    ("load", 11, "column"): 0.07,
    ("load", 14, "stated"): 0.10,
    ("load", 14, "fitted"): 0.14,
    ("load", 14, "column"): 0.12,
    ("tilt moment", 8, "stated"): 0.20,
    ("tilt moment", 8, "fitted"): 0.24,
    ("tilt moment", 8, "column"): 0.34,
    ("tilt moment", 11, "stated"): 0.05,
    ("tilt moment", 11, "fitted"): 0.12,
    ("tilt moment", 11, "column"): 0.24,
    ("tilt moment", 14, "stated"): 0.14,
    ("tilt moment", 14, "fitted"): 0.23,
    ("tilt moment", 14, "column"): 0.35,
}


def comparisons() -> list:
    out = []
    flow = load_columns(DATA / "free_flow.csv")
    bulk, alpha = fitted_inputs()
    for layer, text in ((0, "before smearing"), (1, "after smearing")):
        pick = flow["layer"] == layer
        ratios = flow["ps"][pick]
        models = {
            "stated": _free_flow(K_BULK, ALPHA if layer else None, ratios),
            "fitted": _free_flow(bulk, alpha if layer else None, ratios),
            "column": _column_free_flow(
                K_BULK * ALPHA / (1.0 + ALPHA) if layer else K_BULK, ratios
            ),
        }
        for model, values in models.items():
            out.append(
                Comparison(
                    f"free flow, {text}, {MODELS[model]}", "L/min",
                    "(ps - pa) / pa", ratios, flow["q_lpm"][pick], values,
                    tolerance=TOLERANCE["free flow", model],
                    verdict=VERDICTS["flow"], where="Fig. 9, p. 130",
                    digitised=True,
                )
            )  # fmt: skip
    for h_um in CLEARANCES:
        for model in MODELS:
            w_grid, m_grid = curves(h_um, model)
            for name, column, grid, fig in (
                ("tilt moment", "m", m_grid, "Fig. 12"),
                ("load", "w", w_grid, "Fig. 11"),
            ):
                d = load_columns(DATA / f"{name.replace(' ', '_')}_h{h_um}um.csv")
                eps = d["eps_c" if name == "tilt moment" else "eps_s"]
                keep = eps <= EPS_MAX
                out.append(
                    Comparison(
                        f"{name}, h0 = {h_um} µm, {MODELS[model]}", "-",
                        "eccentricity ratio", eps[keep], d[column][keep],
                        np.interp(eps[keep], EPS, grid),
                        tolerance=TOLERANCE[name, h_um, model],
                        verdict=VERDICTS[model], where=f"{fig}, p. 131",
                        digitised=True,
                    )
                )  # fmt: skip
    return out


STYLES = {"stated": "-", "fitted": "--", "column": ":"}
COLOURS = {8: "blue", 11: "red", 14: "black"}
MARKERS = {8: "o", 11: "^", 14: "s"}


def _legend(fig, ax, rows):
    """Legend above the panels: one row per series, the reference measurement
    first, then the present solutions."""
    handles, labels = ax.get_legend_handles_labels()
    found = dict(zip(labels, handles, strict=True))
    order = [label for column in zip(*rows, strict=True) for label in column]
    fig.legend(
        [found[label] for label in order], order, loc="outside upper center",
        ncol=len(rows[0]), fontsize=7, frameon=False,
    )  # fmt: skip


def _static_figure(by_name, units: bool):
    """Figs. 11 and 12 side by side, dimensionless as the reference draws
    them, or in units: load in N and moment in N·m over displacement in µm
    (the eccentricity ratio times the clearance)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.9), constrained_layout=True)
    for ax, quantity, label, unit in zip(
        axes,
        ("load", "tilt moment"),
        ("Load / ((ps - pa) D L) [-]", "Tilt moment / ((ps - pa) D L²) [-]"),
        ("Load [N]", "Tilt moment [N·m]"),
        strict=True,
    ):
        factor = SCALE if quantity == "load" else SCALE * LENGTH
        for h_um in CLEARANCES:
            x_scale = h_um if units else 1.0
            y_scale = factor if units else 1.0
            c = by_name[f"{quantity}, h0 = {h_um} µm, {MODELS['stated']}"]
            ax.plot(c.x * x_scale, c.measured * y_scale, MARKERS[h_um],
                    color=COLOURS[h_um], mfc="none",
                    label=f"h0 = {h_um} µm, reference measurement")  # fmt: skip
            for model in MODELS:
                grid = curves(h_um, model)[0 if quantity == "load" else 1]
                ax.plot(EPS * x_scale, grid * y_scale, STYLES[model],
                        color=COLOURS[h_um],
                        label=f"h0 = {h_um} µm, {MODELS[model]}")  # fmt: skip
        if units:
            ax.set_xlabel(
                "Radial displacement [µm]" if quantity == "load"
                else "Displacement at the bearing end [µm]", fontsize=9,
            )  # fmt: skip
            ax.set_ylabel(unit, fontsize=9)
            ax.set_xlim(0.0, None)
        else:
            ax.set_xlabel("Eccentricity ratio [-]", fontsize=9)
            ax.set_ylabel(label, fontsize=9)
            ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, None)
    rows = [
        [f"h0 = {h} µm, reference measurement"]
        + [f"h0 = {h} µm, {MODELS[m]}" for m in MODELS]
        for h in CLEARANCES
    ]
    _legend(fig, axes[0], rows)
    axes[0].set_title("Fig. 11: load", fontsize=9)
    axes[1].set_title("Fig. 12: tilt moment", fontsize=9)
    return fig


def figure(comparisons):
    """Figs. 9, 11 and 12 of the reference."""
    by_name = {c.name: c for c in comparisons}
    bulk, alpha = fitted_inputs()

    flow, ax = plt.subplots(figsize=(11.0, 4.9), constrained_layout=True)
    ratios = np.linspace(0.0, 5.0, 11)
    rows = []
    for layer, text, colour, marker in (
        (0, "before smearing", "blue", "o"),
        (1, "after smearing", "red", "^"),
    ):
        c = by_name[f"free flow, {text}, {MODELS['stated']}"]
        ax.plot(c.x, c.measured, marker, color="black", mfc="none",
                label=f"{text}, reference measurement")  # fmt: skip
        lines = {
            "stated": _free_flow(K_BULK, ALPHA if layer else None, ratios),
            "fitted": _free_flow(bulk, alpha if layer else None, ratios),
            "column": _column_free_flow(
                K_BULK * ALPHA / (1.0 + ALPHA) if layer else K_BULK, ratios
            ),
        }
        for model, values in lines.items():
            ax.plot(ratios, values, STYLES[model], color=colour,
                    label=f"{text}, {MODELS[model]}")  # fmt: skip
        rows.append(
            [f"{text}, reference measurement"]
            + [f"{text}, {MODELS[m]}" for m in MODELS]
        )
    ax.set_xlabel("(ps - pa) / pa [-]", fontsize=9)
    ax.set_ylabel("Flow [L/min]", fontsize=9)
    ax.set_xlim(0.0, 5.3)
    ax.set_ylim(0.0, None)
    _legend(flow, ax, rows)

    static = _static_figure(by_name, units=False)
    in_units = _static_figure(by_name, units=True)

    return {
        "Fig. 9 of the reference: flow through the bush without a shaft.": flow,
        "Figs. 11 and 12 of the reference.": static,
        "Figs. 11 and 12 in units: load over the radial displacement, tilt "
        "moment over the displacement at the bearing end.": in_units,
        "Mesh of the film, unrolled; the bush below it is fed from the groove "
        "between the two lines.": geometry(film(11e-6)),
    }


if __name__ == "__main__":
    show(comparisons, figure)
