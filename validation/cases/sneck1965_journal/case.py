"""3 in sintered-iron journal bushing fed over its whole outside: flow and load."""

import functools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from openairbearing import core
from validation.common import Comparison, load_columns
from validation.figures import COLOURS, MARKERS, geometry, legend, show

TITLE = "Sneck 1965, Journal, bushing fed all over"
SOURCE = (
    "H. J. Sneck, R. C. Elwell, The externally pressurized, porous wall, "
    "gas-lubricated journal bearing. II, ASLE Transactions 8 (1965) 339-345, "
    "doi:10.1080/05698196508972105"
)
KIND = "measurement"
JOURNAL = "ASLE Trans."
MATERIAL = "sintered iron"
RELATED = [
    "H. J. Sneck, K. T. Yen, The externally pressurized, porous wall, "
    "gas-lubricated journal bearing. I, ASLE Transactions 7 (1964) 288-298, "
    "doi:10.1080/05698196408972058 (the theory compared with)",
    "H. J. Sneck, K. T. Yen, The externally pressurized, porous wall, "
    "gas-lubricated journal bearing. III, ASLE Transactions 10 (1967) "
    "339-347, doi:10.1080/05698196708972192 (shaft rotation, theory only)",
]
# parameter, value, where the reference gives it, and a mark for what it does
# not give: assumed, estimated or fitted
PARAMETERS = [
    ("Shaft diameter", "3 in (76.2 mm), nominal", "Fig. 1 and p. 340", ""),
    (
        "Bushing length",
        "l/R = 0.952: 72.5 mm",
        "Figs. 4 to 8; p. 340 gives 2 7/8 in (73.0 mm)",
        "",
    ),
    ("Bushing wall", "1/4 in (6.35 mm) of sintered iron", "p. 340", ""),
    ("Feed", "over the whole outer surface", "p. 339", ""),
    ("Ends of the bushing", "sealed with epoxy", "p. 339", ""),
    (
        "Flow constant per bore area, left and right",
        "0.783e-7 and 0.655e-7 lbm in²/(lbf² s): 1.16e-12 and 9.69e-13 kg/(s m² Pa²)",
        "p. 341, fitted by the reference to Fig. 3",
        "",
    ),
    (
        "Permeability, left and right",
        "{kappa_left:.2f}e-14 and {kappa_right:.2f}e-14 m², from the flow "
        "constants through the curved wall",
        "p. 341",
        "",
    ),
    ("Flow law in the bushing", "Darcy (sigma = 1)", "Fig. 3, p. 341", ""),
    ("Permeability along the wall", "equal to that through it", "not given", "assumed"),
    (
        "Clearances",
        "measured 0.70 to 1.75 mil (18 to 44 µm); hydraulic 0.98 to 2.16 mil",
        "Tables 1 and 2, p. 342",
        "",
    ),
    (
        "Bore roughness",
        "225 µin (5.7 µm) Ra, added to the gap in the flow terms",
        "p. 343 gives 200 to 250 µin",
        "estimated",
    ),
    ("Supply pressure", "3 and 6 times ambient", "Tables 1 and 2, p. 342", ""),
    ("Ambient", "101325 Pa", "not given", "assumed"),
    (
        "Gas",
        "air at 70 °F (294 K), viscosity 1.82e-5 Pa·s; the comparisons do "
        "not depend on it",
        "70 °F, p. 341",
        "",
    ),
    ("Shaft and bore", "round and straight, aligned", "within 0.1 mil, p. 340", ""),
    (
        "Load coefficient",
        "W/(ps L D), ps absolute",
        "Part I, p. 289",
        "",
    ),
    (
        "Resistance ratio",
        "(l/R) sqrt(Lambda), Lambda from the flow coefficient at zero "
        "eccentricity by Eq. 3",
        "Eq. 3, p. 341",
        "",
    ),
    (
        "Reference measurement",
        "tabulated and digitised",
        "Tables 1 and 2, p. 342; Figs. 3 to 6, pp. 341-343",
        "",
    ),
]
# what the case computes and the table above shows, as last computed: the
# permeabilities in 1e-14 m²
STORED = {"kappa_left": 2.09, "kappa_right": 1.75}
VERDICTS = {
    "free flow": "Flow constants fitted by the reference to these points.",
    "measured": "Prediction from the measured clearance.",
    "rough": "Prediction from the measured clearance with the bore roughness "
    "added, as in the reference.",
    "eccentricity": "The clearance is set by the flow at zero eccentricity; "
    "the fall with eccentricity is predicted.",
    "load": "The clearance is set by the measured flow, as the reference "
    "sets it; the load is predicted.",
    "theory": "Code to code: the perturbation solution of Part I and the "
    "column model solve the same equations.",
}

DATA = Path(__file__).with_name("data")
IN = 0.0254  # m
MIL = 1e-3 * IN
PA = 101325.0
RADIUS = 1.5 * IN  # p. 340: 3 in shaft
L_OVER_R = 0.952  # Figs. 4 to 8: l/R of the test bearings, l the half length
LENGTH = 2.0 * L_OVER_R * RADIUS
HP = 0.25 * IN  # p. 340
AREA = 2.0 * np.pi * RADIUS * LENGTH  # bore area, to which the flow constant refers
GAS = core.AIR.at((70.0 - 32.0) / 1.8 + 273.15, mu0=1.82e-5)  # 70 °F, p. 341
# flow constant K1 of the mass flux per bore area (Eq. 6 of Part I), p. 341,
# in lbm in²/(lbf² s), and its unit in kg/(s m² Pa²)
K1 = {"left": 0.783e-7, "right": 0.655e-7}
K1_UNIT = 0.45359237 / IN**2 / (4.4482216152605 / IN**2) ** 2
# Lambda c³ of Eqs. 2a and 2b, p. 341, in³ -> m³: the reference's hydraulic
# clearance from an apparent feeding parameter
LAMBDA_C3 = {"left": 3.77e-9 * IN**3, "right": 3.15e-9 * IN**3}
ROUGHNESS = 225e-6 * IN  # p. 343: 200 to 250 µin Ra
BEARINGS = ("left", "right")
RATIOS = (3, 6)  # ps/pa
EPS_LOAD = (0.2, 0.4, 0.6)
EPS_FLOW = np.round(np.arange(0.0, 0.81, 0.1), 2)
# resistance ratios of the load curves compared, and of Part I's bearing
RR_GRID = tuple(np.linspace(0.45, 1.9, 12))
PART1_GRID = tuple(np.linspace(0.7, 1.8, 23))
# those of the curves drawn: over the whole axis of Figs. 5 and 6
FIGURE_GRID = tuple(np.linspace(0.1, 2.0, 20))
# 12 elements around, 8 along: flow coefficient and load within 0.1 % of a
# 24 x 16 mesh at eccentricity 0.6 for both restrictor models.
N_CIRC, N_AXIAL = 12, 8
MODELS = {"volume": "volume"}


def kappa(bearing: str) -> float:
    """Permeability whose free flow through the 1/4 in wall, fed outside and
    vented into the bore, is that of the flow constant (p. 341)."""
    ps = 3.0 * PA
    mass = K1[bearing] * K1_UNIT * AREA * (ps**2 - PA**2)
    porous = core.Porous.from_free_flow(
        mass / float(GAS.rho(PA)), AREA, ps, HP, PA, GAS, radius=RADIUS,
        wall="outside",
    )  # fmt: skip
    return float(porous.kappa)


def fitted() -> dict:
    """The computed values of STORED, in their units."""
    return {f"kappa_{b}": kappa(b) * 1e14 for b in BEARINGS}


def _porous(bearing, model, rough=False, hp=HP):
    return core.Porous(
        kappa=kappa(bearing), hp=hp, model=model,
        equivalent_clearance=ROUGHNESS if rough else 0.0,
    )  # fmt: skip


def film(clearance, bearing="left", model="volume", ratio=3, rough=False):
    """The test bearing: the bushing wall as a body fed over its whole outside
    and sealed at both ends (volume), or the flow through it taken radial
    under each point of the film (column)."""
    return core.journal(
        RADIUS, LENGTH, clearance, porous=_porous(bearing, model, rough),
        ps=ratio * PA, pa=PA, gas=GAS, n_circ=N_CIRC, n_axial=N_AXIAL,
    )  # fmt: skip


def _part1_film(clearance, ratio):
    """Part I's bearing for its theory curves: l/R = 1.0, a thin flat wall
    whose flux is K (ps² - p²) under each point (Eq. 6 of Part I)."""
    return core.journal(
        RADIUS, 2.0 * RADIUS, clearance, porous=_porous("left", "column"),
        ps=ratio * PA, pa=PA, gas=GAS, wall="flat", n_circ=N_CIRC,
        n_axial=N_AXIAL,
    )  # fmt: skip


def _mmax(bearing, ratio):
    """Mass flow through the bushing with the shaft removed, kg/s."""
    porous = _porous(bearing, "column")
    q = porous.free_flow(AREA, ratio * PA, PA, GAS, radius=RADIUS, wall="outside")
    return q * float(GAS.rho(PA))


@functools.cache
def _solve(clearance, eps, bearing, model, ratio, rough=False):
    """Flow coefficient and load coefficient at an eccentricity ratio."""
    f = film(clearance, bearing, model, ratio, rough)
    state = core.solve_static(f, [eps * clearance, 0.0, 0.0, 0.0])
    load = -state.force("x") / (ratio * PA * LENGTH * 2.0 * RADIUS)
    return state.flow_supply / _mmax(bearing, ratio), load


def _lambda_c3(bearing="left"):
    """Lambda c³ of this model's wall, m³ (Eq. 1 with the curved wall)."""
    return 12.0 * kappa(bearing) * RADIUS / np.log1p(HP / RADIUS)


def resistance_ratio(flow_coefficient):
    """(l/R) sqrt(Lambda) that Eq. 3 gives for a flow coefficient at zero
    eccentricity: the reference's way to place a test on its abscissa."""
    return brentq(lambda x: np.tanh(x) / x - flow_coefficient, 1e-6, 50.0)


@functools.cache
def load_curve(model, ratio, grid=RR_GRID):
    """Load coefficient at EPS_LOAD over the resistance ratio that Eq. 3
    gives for the model's own flow at zero eccentricity, through clearances
    whose feeding parameter spans grid. The dimensionless result is the
    same for both bearings."""
    clearances = (_lambda_c3() / (np.array(grid) / L_OVER_R) ** 2) ** (1.0 / 3.0)
    x, loads = [], []
    for c in clearances:
        x.append(resistance_ratio(_solve(c, 0.0, "left", model, ratio)[0]))
        loads.append([_solve(c, e, "left", model, ratio)[1] for e in EPS_LOAD])
    return np.array(x), np.array(loads).T


@functools.cache
def part1_curve(ratio, grid=PART1_GRID):
    """Load coefficient of the column model on Part I's bearing over its
    resistance ratio (l/R) sqrt(Lambda), Lambda = 12 kappa R²/(hp c³), at the
    ratios of grid."""
    rr = np.array(grid)
    lam_c3 = 12.0 * kappa("left") * RADIUS**2 / HP
    out = []
    for x in rr:
        c = (lam_c3 / x**2) ** (1.0 / 3.0)
        f = _part1_film(c, ratio)
        loads = []
        for e in EPS_LOAD:
            state = core.solve_static(f, [e * c, 0.0, 0.0, 0.0])
            loads.append(-state.force("x") / (ratio * PA * 4.0 * RADIUS**2))
        out.append(loads)
    return rr, np.array(out).T


@functools.cache
def flow_curve(lambda_app, model):
    """Flow coefficient over EPS_FLOW at the clearance whose flow at zero
    eccentricity is that of the series (Eq. 3 with lambda_app)."""
    x = L_OVER_R * np.sqrt(lambda_app)
    target = np.tanh(x) / x
    if model == "column":  # Eq. 3 is the column model's own
        c = (_lambda_c3() / lambda_app) ** (1.0 / 3.0)
    else:
        log_c = brentq(
            lambda u: _solve(float(np.exp(u)), 0.0, "left", model, 3)[0] - target,
            np.log(10e-6), np.log(100e-6), xtol=1e-5,
        )  # fmt: skip
        c = float(np.exp(log_c))
    return np.array([_solve(c, e, "left", model, 3)[0] for e in EPS_FLOW])


def _table():
    return load_columns(DATA / "flow_coefficient.csv")


VARIANTS = {
    "measured": ("volume", False, "volume, measured clearance"),
    "rough": ("volume", True, "volume, with roughness"),
}


def table_model(bearing, ratio, variant):
    """Flow coefficient at zero eccentricity at the measured clearances."""
    t = _table()
    pick = (t["bearing"] == BEARINGS.index(bearing)) & (t["ps_pa"] == ratio)
    model, rough, _ = VARIANTS[variant]
    values = [
        _solve(c * MIL, 0.0, bearing, model, ratio, rough)[0] for c in t["c_mil"][pick]
    ]
    return t["c_mil"][pick] * MIL * 1e6, t["ratio"][pick], np.array(values)


# rms deviation when last looked at, rounded up
TOLERANCE = {
    ("free flow", "left"): 0.11,
    ("free flow", "right"): 0.11,
    ("table", "left", 3, "measured"): 0.21,
    ("table", "left", 3, "rough"): 0.06,
    ("table", "left", 6, "measured"): 0.16,
    ("table", "left", 6, "rough"): 0.06,
    ("table", "right", 3, "measured"): 0.21,
    ("table", "right", 3, "rough"): 0.06,
    ("table", "right", 6, "measured"): 0.19,
    ("table", "right", 6, "rough"): 0.06,
    ("eccentricity", 0.452, "volume"): 0.02,
    ("eccentricity", 1.06, "volume"): 0.01,
    ("eccentricity", 1.47, "volume"): 0.02,
    ("eccentricity", 2.25, "volume"): 0.02,
    ("eccentricity", 2.89, "volume"): 0.02,
    ("eccentricity", 3.57, "volume"): 0.03,
    ("load", 3, 0.2, "volume"): 0.21,
    ("load", 3, 0.4, "volume"): 0.21,
    ("load", 3, 0.6, "volume"): 0.24,
    ("load", 6, 0.2, "volume"): 0.03,
    ("load", 6, 0.4, "volume"): 0.02,
    ("load", 6, 0.6, "volume"): 0.04,
    # Part I's perturbation solution, read off the figure, against the column
    # model: the theory is truncated in eccentricity, the reading is 0.003
    ("theory", 3, 0.2): 0.05,
    ("theory", 3, 0.4): 0.02,
    ("theory", 3, 0.6): 0.03,
    ("theory", 6, 0.2): 0.07,
    ("theory", 6, 0.4): 0.03,
    ("theory", 6, 0.6): 0.02,
}


def _tol(key):
    return TOLERANCE[key]


def comparisons() -> list:
    out = []
    flow = load_columns(DATA / "free_flow.csv")
    for k, bearing in enumerate(BEARINGS):
        pick = flow["bearing"] == k
        dp2 = flow["dp2_psi2"][pick] * (4.4482216152605 / IN**2) ** 2  # Pa²
        measured = flow["mdot_mlbm_s"][pick] * 1e-3 * 0.45359237
        model = K1[bearing] * K1_UNIT * AREA * dp2
        q = 6e4 / float(GAS.rho(PA))  # kg/s -> L/min at ambient
        out.append(
            Comparison(
                f"free flow, {bearing} bearing", "L/min", "ps² - pa² [MPa²]",
                dp2 * 1e-12, measured * q, model * q,
                tolerance=_tol(("free flow", bearing)),
                verdict=VERDICTS["free flow"], where="Fig. 3, p. 341",
                digitised=True,
            )
        )  # fmt: skip
    for bearing in BEARINGS:
        for ratio in RATIOS:
            for variant, (_, _, label) in VARIANTS.items():
                x, measured, model = table_model(bearing, ratio, variant)
                out.append(
                    Comparison(
                        f"flow coefficient, {bearing}, ps/pa = {ratio}, {label}",
                        "-", "measured clearance [µm]", x, measured, model,
                        tolerance=_tol(("table", bearing, ratio, variant)),
                        verdict=VERDICTS["rough" if "rough" in variant else "measured"],
                        where="Tables 1 and 2, p. 342",
                    )
                )  # fmt: skip
    ecc = load_columns(DATA / "flow_eccentricity.csv")
    for lam in LAMBDAS:
        pick = ecc["lambda_app"] == lam
        for model in MODELS:
            out.append(
                Comparison(
                    f"flow coefficient, Lambda_app = {lam}, {model}", "-",
                    "eccentricity ratio", ecc["eps"][pick], ecc["ratio"][pick],
                    np.interp(ecc["eps"][pick], EPS_FLOW, flow_curve(lam, model)),
                    tolerance=_tol(("eccentricity", lam, model)),
                    verdict=VERDICTS["eccentricity"], where="Fig. 4, p. 342",
                    digitised=True,
                )
            )  # fmt: skip
    load = load_columns(DATA / "load.csv")
    theory = load_columns(DATA / "theory_part1.csv")
    for ratio, fig in zip(RATIOS, ("Fig. 5", "Fig. 6"), strict=True):
        for j, eps in enumerate(EPS_LOAD):
            pick = (load["ps_pa"] == ratio) & (load["eps"] == eps)
            for model in MODELS:
                x, w = load_curve(model, ratio)
                out.append(
                    Comparison(
                        f"load, ps/pa = {ratio}, eps = {eps}, {model}", "-",
                        "resistance ratio", load["rr"][pick], load["w"][pick],
                        np.interp(load["rr"][pick], x, w[j]),
                        tolerance=_tol(("load", ratio, eps, model)),
                        verdict=VERDICTS["load"], where=f"{fig}, p. 343",
                        digitised=True,
                    )
                )  # fmt: skip
            pick = (theory["ps_pa"] == ratio) & (theory["eps"] == eps)
            rr, w = part1_curve(ratio)
            out.append(
                Comparison(
                    f"load, ps/pa = {ratio}, eps = {eps}, Part I theory", "-",
                    "resistance ratio", theory["rr"][pick], theory["w"][pick],
                    np.interp(theory["rr"][pick], rr, w[j]),
                    tolerance=_tol(("theory", ratio, eps)),
                    verdict=VERDICTS["theory"], where=f"{fig}, p. 343",
                    digitised=True,
                )
            )  # fmt: skip
    return out


LAMBDAS = (0.452, 1.06, 1.47, 2.25, 2.89, 3.57)
STYLES = {"volume": "-"}
SIZE = 5
# the variants of Tables 1 and 2 as the legend writes them
VARIANT_LEGEND = {
    "measured": "volume model, smooth bore",
    "rough": f"volume model, roughness {ROUGHNESS * 1e6:.1f} µm",
}
VARIANT_STYLES = {"measured": ":", "rough": "-"}


def _free_flow_figure(by_name):
    """Fig. 3 in SI: free flow at ambient over ps² - pa², and the free flow
    of the wall with the permeability that the flow constant gives."""
    fig, ax = plt.subplots(figsize=(7.4, 5.0), constrained_layout=True)
    rows = []
    for k, bearing in enumerate(BEARINGS):
        c = by_name[f"free flow, {bearing} bearing"]
        row = (
            f"reference measurement, {bearing} bearing",
            f"present solution, {bearing} bearing, permeability "
            f"{kappa(bearing) * 1e14:.2f}e-14 m²",
        )
        ax.plot(c.x, c.measured, MARKERS[k], color=COLOURS[k], mfc="none",
                ms=SIZE, label=row[0])  # fmt: skip
        dp2 = np.linspace(0.0, 0.25, 11)  # MPa²
        porous = _porous(bearing, "column")
        q = [
            porous.free_flow(AREA, np.sqrt(PA**2 + d * 1e12), PA, GAS,
                             radius=RADIUS, wall="outside") * 6e4
            for d in dp2
        ]  # fmt: skip
        ax.plot(dp2, q, "-", color=COLOURS[k], label=row[1])
        rows.append(row)
    ax.set_xlabel("ps² − pa², absolute [MPa²]", fontsize=9)
    ax.set_ylabel("Flow at ambient [L/min]", fontsize=9)
    ax.set_xlim(0.0, 0.25)
    ax.set_ylim(0.0, None)
    legend(fig, ax, rows)
    return fig


def _table_figure(by_name):
    """Tables 1 and 2: flow coefficient over measured clearance, a panel per
    bearing, a colour per supply pressure."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), constrained_layout=True)
    c_um = np.linspace(15.0, 47.0, 9)
    rows = {}
    for ax, bearing in zip(axes, BEARINGS, strict=True):
        for m, ratio in enumerate(RATIOS):
            name = f"ps/pa = {ratio}"
            c = by_name[f"flow coefficient, {bearing}, ps/pa = {ratio}, "
                        f"{VARIANTS['measured'][2]}"]  # fmt: skip
            row = [f"reference measurement, {name}"]
            ax.plot(c.x, c.measured, MARKERS[m], color=COLOURS[m], mfc="none",
                    ms=SIZE, label=row[0])  # fmt: skip
            for variant, (model, rough, _) in VARIANTS.items():
                row.append(f"present solution, {name}, {VARIANT_LEGEND[variant]}")
                values = [
                    _solve(x * 1e-6, 0.0, bearing, model, ratio, rough)[0] for x in c_um
                ]
                ax.plot(c_um, values, VARIANT_STYLES[variant], color=COLOURS[m],
                        lw=1.2, label=row[-1])  # fmt: skip
            rows[ratio] = row
        ax.set_xlabel("Measured clearance [µm]", fontsize=9)
        ax.set_ylabel("Flow coefficient M/Mmax [-]", fontsize=9)
        ax.set_title(f"Table {BEARINGS.index(bearing) + 1}: {bearing} bearing",
                     fontsize=9)  # fmt: skip
        ax.set_xlim(15.0, 47.0)
        ax.set_ylim(0.3, 1.0)
    legend(fig, axes, [rows[r] for r in RATIOS])
    return fig


# The bearing and supply pressure of each series of Fig. 4, from the rows of
# Tables 1 and 2 with the same apparent feeding parameter and flow coefficient
# at zero eccentricity. The series labelled 2.25 is taken as the left
# bearing's 2.15 at ps/pa = 6; 1.06 is in both tables at ps/pa = 3 with the
# same flow coefficient (0.768 and 0.770), and is taken as the left
# bearing's, listed first.
FIG4_SERIES = {
    0.452: ("left", 3), 1.06: ("left", 3), 1.47: ("left", 6),
    2.25: ("left", 6), 2.89: ("right", 3), 3.57: ("left", 6),
}  # fmt: skip


def _eccentricity_figure(by_name):
    """Fig. 4: flow coefficient over eccentricity, and the same in L/min (the
    coefficient times the free flow of the series' bearing at its pressure),
    three series a row, the rows one above the other, each with its legend
    (the colours repeat between them)."""
    fig = plt.figure(figsize=(12.0, 10.0), layout="constrained")
    per_min = 6e4 / float(GAS.rho(PA))  # kg/s -> L/min at ambient
    for sub, group, top in zip(
        fig.subfigures(2, 1), (LAMBDAS[:3], LAMBDAS[3:]), ((0.6, 0.95), (0.45, 0.7)),
        strict=True,
    ):  # fmt: skip
        ax, right = sub.subplots(1, 2)
        rows = []
        for k, lam in enumerate(group):
            bearing, ratio = FIG4_SERIES[lam]
            free = _mmax(bearing, ratio) * per_min
            name = f"Λapp = {lam}"
            row = [f"reference measurement, {name}"]
            c = by_name[f"flow coefficient, Lambda_app = {lam}, volume"]
            for axis, scale in ((ax, 1.0), (right, free)):
                axis.plot(c.x, c.measured * scale, MARKERS[k], color=COLOURS[k],
                          mfc="none", ms=SIZE, label=row[0])  # fmt: skip
            for model in MODELS:
                row.append(f"present solution, {name}, {model} model")
                curve = flow_curve(lam, model)
                for axis, scale in ((ax, 1.0), (right, free)):
                    axis.plot(EPS_FLOW, curve * scale, STYLES[model],
                              color=COLOURS[k], lw=1.2, label=row[-1])  # fmt: skip
            rows.append(row)
        for axis in (ax, right):
            axis.set_xlabel("Eccentricity ratio [-]", fontsize=9)
            axis.set_xlim(0.0, 0.8)
        ax.set_ylabel("Flow coefficient M/Mmax [-]", fontsize=9)
        ax.set_ylim(*top)
        right.set_ylabel("Flow at ambient [L/min]", fontsize=9)
        right.set_ylim(bottom=0.0)
        legend(sub, ax, rows)
    return fig


def _load_figure():
    """Figs. 5 and 6 side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), constrained_layout=True)
    load = load_columns(DATA / "load.csv")
    theory = load_columns(DATA / "theory_part1.csv")
    rows = {}
    for ax, ratio, fig_no in zip(axes, RATIOS, (5, 6), strict=True):
        for j, eps in enumerate(EPS_LOAD):
            colour, marker, name = COLOURS[j], MARKERS[j], f"ε = {eps}"
            row = [f"reference measurement, {name}"]
            pick = (load["ps_pa"] == ratio) & (load["eps"] == eps)
            ax.plot(load["rr"][pick], load["w"][pick], marker, color=colour,
                    mfc="none", ms=SIZE, label=row[0])  # fmt: skip
            for model in MODELS:
                row.append(f"present solution, {name}, {model} model")
                x, w = load_curve(model, ratio, FIGURE_GRID)
                ax.plot(x, w[j], STYLES[model], color=colour, lw=1.2,
                        label=row[-1])  # fmt: skip
            row.append(f"reference solution, {name}, Part I theory, l/R = 1")
            pick = (theory["ps_pa"] == ratio) & (theory["eps"] == eps)
            ax.plot(theory["rr"][pick], theory["w"][pick], marker, color=colour,
                    ms=SIZE - 1, label=row[-1])  # fmt: skip
            row.append(f"present solution, {name}, column model, l/R = 1")
            rr, w = part1_curve(ratio, FIGURE_GRID)
            ax.plot(rr, w[j], ":", color=colour, lw=1.2, label=row[-1])
            rows[eps] = row
        ax.set_xlabel("Resistance ratio (l/R) √Λapp [-]", fontsize=9)
        ax.set_ylabel("Load / (ps L D) [-]", fontsize=9)
        ax.set_title(f"Fig. {fig_no}: ps/pa = {ratio}", fontsize=9)
        ax.set_xlim(0.0, 2.0)
        ax.set_ylim(0.0, 0.45)
    legend(fig, axes, [rows[e] for e in EPS_LOAD], fontsize=6.5)
    return fig


def _hydraulic_um(rr, bearing):
    """The reference's hydraulic clearance, µm, for a resistance ratio."""
    lam = (np.asarray(rr) / L_OVER_R) ** 2
    return (LAMBDA_C3[bearing] / lam) ** (1.0 / 3.0) * 1e6


def _load_units_figure():
    """Figs. 5 and 6 in units: load in N over the hydraulic clearance that
    the reference infers from the flow, one bearing a column."""
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.4), constrained_layout=True)
    load = load_columns(DATA / "load.csv")
    rows = {}
    for i, ratio in enumerate(RATIOS):
        newton = ratio * PA * LENGTH * 2.0 * RADIUS
        for k, bearing in enumerate(BEARINGS):
            ax = axes[i, k]
            for j, eps in enumerate(EPS_LOAD):
                colour, name = COLOURS[j], f"ε = {eps}"
                row = [f"reference measurement, {name}"]
                pick = (
                    (load["ps_pa"] == ratio) & (load["eps"] == eps)
                    & (load["bearing"] == k)
                )  # fmt: skip
                ax.plot(_hydraulic_um(load["rr"][pick], bearing),
                        load["w"][pick] * newton, MARKERS[j], color=colour,
                        mfc="none", ms=SIZE, label=row[0])  # fmt: skip
                for model in MODELS:
                    row.append(f"present solution, {name}, {model} model")
                    x, w = load_curve(model, ratio, FIGURE_GRID)
                    ax.plot(_hydraulic_um(x, bearing), w[j] * newton,
                            STYLES[model], color=colour, lw=1.2,
                            label=row[-1])  # fmt: skip
                rows[eps] = row
            ax.set_xlabel("Hydraulic clearance [µm]", fontsize=9)
            ax.set_ylabel("Load [N]", fontsize=9)
            ax.set_title(f"ps/pa = {ratio}, {bearing} bearing", fontsize=9)
            ax.set_xlim(20.0, 70.0)
            ax.set_ylim(0.0, None)
    legend(fig, axes, [rows[e] for e in EPS_LOAD])
    return fig


def figure(comparisons):
    """Figs. 3 to 6 and Tables 1 and 2 of the reference."""
    by_name = {c.name: c for c in comparisons}
    return {
        "Fig. 3 of the reference in SI units: flow through the bushings with "
        "the shaft removed; the permeability is that of the reference's flow "
        "constant.": _free_flow_figure(by_name),
        "Tables 1 and 2 of the reference: flow coefficient with the shaft "
        "centred; the roughness is the mean of the range the reference "
        "gives.": _table_figure(by_name),
        "Fig. 4 of the reference: flow coefficient over eccentricity, and in "
        "L/min with the bearing and pressure of each series from Tables 1 and 2 "
        "(Λapp = 1.06 may be either bearing; taken as the left).":
            _eccentricity_figure(by_name),
        "Figs. 5 and 6 of the reference (Figs. 7 and 8 show the same "
        "measurements).": _load_figure(),
        "Figs. 5 and 6 in units: load over the hydraulic clearance.":
            _load_units_figure(),
        "Mesh of the film, unrolled; the bushing behind it is fed over its "
        "whole outside.": geometry(film(1.2 * MIL)),
    }  # fmt: skip


if __name__ == "__main__":
    show(comparisons, figure)
