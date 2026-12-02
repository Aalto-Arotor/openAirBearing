"""Groove-fed porous pad of Luong et al. 2004: free flow, load and mass flow.

Two present solutions for the pad are compared with the reference measurements,
and with the reference solutions where those could be digitised from its figures:

- uniform feed over the whole back (the reference's "1D model"): the closed
  form for a flat gap, a finite-element film for the parabolic gap;
- the pad as built, fed through three grooves in the back with the rim of
  the disc open to ambient (the reference's "3D model, linear D'Arcy"): Darcy
  flow in the whole porous body (``Porous.model = "volume"``), with a flat
  gap, with the reference's parabolic gap and with its Beavers-Joseph slip.

The reference also adds Forchheimer flow to the second. The solver has that
only for flow straight through the thickness, so it is not reproduced.
"""

import functools
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

from openairbearing import core
from openairbearing.core import cases, reference
from validation.common import Comparison, disc_pad, load_columns
from validation.figures import geometry, legend, show

TITLE = "Luong 2004, Circular thrust, groove feed and open rim"
SOURCE = (
    "T. S. Luong, W. Potze, J. B. Post, R. A. J. van Ostayen, A. van Beek, "
    "Numerical and experimental analysis of aerostatic thrust bearings with "
    "porous restrictors, Tribology International 37 (2004) 825-832, "
    "doi:10.1016/j.triboint.2004.05.004"
)
KIND = "measurement"
JOURNAL = "Tribology International"
MATERIAL = "not confirmed"
# parameter, value, where the reference gives it, and a mark for what it does
# not give: assumed, estimated or fitted
PARAMETERS = [
    ("Face diameter, thickness", "47.5 mm, 4.5 mm", "p. 829", ""),
    ("Supply pressure", "0.55 MPa gauge", "p. 829", ""),
    ("Gas", "air, 288 J/(kg·K), 298 K, 1.85e-5 Pa·s", "p. 829", ""),
    ("Ambient pressure", "0.1013 MPa", "p. 829", ""),
    (
        "Uniform feed",
        "whole back, flow through the thickness, rim sealed: the reference's 1D model",
        "p. 828",
        "",
    ),
    (
        "Grooves and open rim",
        "three grooves 2.25 mm wide (radii 4.63-6.88, 11.13-13.38, 17.63-19.88 mm), "
        "Darcy flow in the whole disc, rim open: the reference's 3D linear model",
        "Fig. 10, p. 830",
        "",
    ),
    (
        "Rim of the disc",
        "open over its whole height",
        "glued over the 0.75 mm next to the back, Fig. 10",
        "assumed",
    ),
    (
        "Permeability",
        "9.32e-16 m² (uniform feed), 1.30e-15 m² (grooves and open rim)",
        "fitted by the reference to its free flow at 0.55 MPa, p. 830",
        "",
    ),
    (
        "Flow in the disc",
        "Darcy; the reference also has a model with Forchheimer flow, not reproduced",
        "p. 830",
        "",
    ),
    (
        "Uniform feed, Darcy + Knudsen",
        "bulk {kappa_bulk:.2f}e-15 m² with a Knudsen skin of resistance "
        "{skin:.0f}, both fitted to the free flow by least squares",
        "Fig. 9, p. 829",
        "fitted",
    ),
    (
        "Face",
        "flat; or the gap h_min + dh (r/R)² with dh = 1 µm (measured) or 3 µm",
        "p. 829; 3 µm fitted by the reference to its flow at 6 µm, p. 832",
        "",
    ),
    (
        "Slip at the porous face",
        "none; or Beavers-Joseph with coefficient 3.9e-3",
        "Table 1, p. 827; coefficient fitted by the reference at 10 µm, p. 831",
        "",
    ),
    ("Film thickness", "the gap at the centre", "p. 829", ""),
    (
        "Flow",
        "the supply flow; free flow in normal litres at 0.1 MPa, 273 K",
        "Figs. 9 and 11",
        "",
    ),
    (
        "Reference measurement and solutions",
        "digitised from raster figures",
        "Figs. 9, 11, 12 and 13, pp. 829 to 831",
        "",
    ),
]

VERDICTS = {
    "flat": "Prediction with a flat gap; the permeability is the reference's fit "
    "to its free flow.",
    "crown": "Prediction with the crown the reference measured in free flow.",
    "fitted": "Gap shape fitted by the reference to its measured flow.",
    "slip": "Slip coefficient fitted by the reference to its measured flow at one gap.",
    "skin_free": "Bulk permeability and Knudsen skin fitted to these points.",
    "free": "Permeability fitted by the reference to this curve at the highest "
    "pressure.",
    "code": "Code to code on the same equations; the reference solution is digitised.",
    "rim": "Code to code on the same equations; digitised, and the reference's "
    "rim is sealed over part of its height.",
}

# what the case computes and the table above shows, as last computed: the
# bulk permeability in 1e-15 m² and the Knudsen resistance of the skin
STORED = {
    "kappa_bulk": 4.63,
    "skin": 71558.0,
}

DATA = Path(__file__).with_name("data")
RADIUS = 47.5e-3 / 2  # p. 829
POROUS = core.Porous(kappa=9.32e-16, hp=4.5e-3)
PA = 0.1013e6
PS = PA + 0.55e6
GAS = core.IdealGas("air", mu0=1.85e-5, R=288.0, T=298.0)
# The pad as built (Fig. 10 and p. 830): fed through three grooves of width
# b = 2.25 mm in the back, the first a = 4.63 mm from the axis, c = 4.25 mm
# of glued back between them.
GROOVES = tuple(
    (4.63e-3 + k * 6.5e-3, 4.63e-3 + k * 6.5e-3 + 2.25e-3) for k in range(3)
)
KAPPA_GROOVE_FED = 1.30e-15  # fitted by the reference for this geometry (p. 830)
SLIP_COEFFICIENT = 3.9e-3  # Beavers-Joseph alpha, chosen by the reference (p. 831)
CROWN = 3e-6  # gap variation fitted by the reference (p. 832)
# normal conditions of the reference's volume flow, and the test temperature (p. 829)
P_NORMAL, T_NORMAL, T_TEST = 0.1e6, 273.0, 298.0
# The measured points were digitised from Fig. 11, which the reference draws with its
# uniform-gap models. Fig. 13 (p. 831) shows the same points with its
# parabolic-gap models, for a gap variation of 3 µm; the 1 µm it measured
# (section 6.1.2) is in no figure of the reference. Fig. 12 (p. 831) shows them
# with its slip models.
WHERE = "Fig. 11({}), p. 830"
WHERE_CROWN_1 = WHERE + "; the reference draws no solution with this crown"
WHERE_CROWN_3 = "Fig. 13({0}), p. 831; points digitised from Fig. 11({0}), p. 830"
WHERE_SLIP = "Fig. 12({0}), p. 831; points digitised from Fig. 11({0}), p. 830"


def _free_flow_test():
    """Supply pressures (Pa) and flows per face area (m/s, normal) of Fig. 9."""
    f = load_columns(DATA / "fig9_free_flow.csv")
    # the ordinate of Fig. 9 is (ps² - pa²)/(2 pr) · Tr/Ta
    ordinate = f["pressure_function_mpa"]
    ps = np.sqrt(PA**2 + 2.0 * P_NORMAL * ordinate * 1e6 * T_TEST / T_NORMAL)
    return ps, f["q_per_area_m_per_s"]


def _per_area(porous, ps):
    """Free flow per face area of the uniformly fed pad, normal m/s."""
    area = np.pi * RADIUS**2
    rho_normal = P_NORMAL / (GAS.R * T_NORMAL)
    return np.array(
        [porous.free_flow(area, p, PA, GAS) * float(GAS.rho(PA)) for p in ps]
    ) / (rho_normal * area)


@functools.cache
def skin_porous():
    """Uniform-feed restrictor with a Knudsen skin: the bulk permeability and
    the skin resistance fitted together to the free flow of Fig. 9 by least
    squares on the relative flow."""
    ps, flow = _free_flow_test()

    def residual(x):
        porous = replace(
            POROUS, kappa=float(np.exp(x[0])), knudsen_resistance=float(np.exp(x[1]))
        )
        return _per_area(porous, ps) / flow - 1.0

    start = [np.log(STORED["kappa_bulk"] * 1e-15), np.log(STORED["skin"])]
    found = least_squares(residual, start).x
    return replace(
        POROUS,
        kappa=float(np.exp(found[0])),
        knudsen_resistance=float(np.exp(found[1])),
    )


def fitted() -> dict:
    """The computed values of STORED, in their units."""
    porous = skin_porous()
    return {
        "kappa_bulk": porous.kappa * 1e15,
        "skin": porous.knudsen_resistance,
    }


def _film(crown, porous=None):
    """The uniformly fed pad as a finite-element film with a parabolic gap.

    The reference's h = h_min + dh (r/R)² is the built-in quadratic form error
    of a round pad, convex: the gap is smallest at the centre.
    """
    pad = cases.CircularPad(
        radius=RADIUS,
        porous=POROUS if porous is None else porous,
        ps=PS,
        pa=PA,
        form_error=-crown,
        form_error_type="quadratic",
    )
    return replace(pad.film(), gas=GAS)  # the gas values of the reference


def _crowned(gaps_um, crown, porous=None):
    """Load in N and mass flow in kg/s with the reference's parabolic gap."""
    film = _film(crown, porous)
    states = [core.solve_static(film, [h * 1e-6, 0.0, 0.0]) for h in gaps_um]
    return [s.force("h") for s in states], [s.flow_supply for s in states]


def _fed(x):
    """True on the grooves in the back of the disc."""
    r = np.hypot(x[0], x[1])
    return sum((r >= a - 1e-9) & (r <= b + 1e-9) for a, b in GROOVES) > 0


def _groove_film(crown=0.0, slip_coefficient=0.0, ps=PS, kappa=None, skin=0.0):
    """The pad as built: fed through the grooves, rim open, Darcy flow in the disc.

    The disc mesh with circles of nodes on the groove edges. The gap is the
    reference's h = h_min + crown (r/R)². kappa and skin: the bulk permeability
    (the reference's fit by default) and the Knudsen resistance of a skin on the
    face (none by default).
    """
    porous = replace(
        POROUS,
        kappa=KAPPA_GROOVE_FED if kappa is None else kappa,
        knudsen_resistance=skin,
        model="volume",
        feed_area=_fed,
        rim_open=True,
        slip_coefficient=slip_coefficient,
    )
    rings = [r for groove in GROOVES for r in groove]
    film = disc_pad(
        RADIUS, porous, ps, PA, gas=GAS, rings=rings, nrefs=NREFS, radial=RADIAL
    )
    return replace(
        film, gap=lambda x, q: q[0] + crown * (x[0] ** 2 + x[1] ** 2) / RADIUS**2
    )


# Eight elements around (the pad and its motion are the same all around)
# and the rings of the third refinement along the radius.
NREFS = 2
RADIAL = 3


def _groove_fed(gaps_um, **kwargs):
    """Load in N and mass flow in kg/s of the groove-fed pad at each gap.

    The mass flow is what enters through the grooves, as the reference measures
    it: it includes the gas that leaves through the rim of the disc without
    reaching the film.
    """
    film = _groove_film(**kwargs)
    states = [core.solve_static(film, [h * 1e-6]) for h in gaps_um]
    return [s.force("h") for s in states], [s.flow_supply for s in states]


def _free_flow():
    """The two present solutions, both Darcy, against the free-flow test of Fig. 9."""
    f = load_columns(DATA / "fig9_free_flow.csv")
    ordinate = f["pressure_function_mpa"]
    # the ordinate of Fig. 9 is (ps² - pa²)/(2 pr) · Tr/Ta
    ps = np.sqrt(PA**2 + 2.0 * P_NORMAL * ordinate * 1e6 * T_TEST / T_NORMAL)
    area = np.pi * RADIUS**2
    per_speed = P_NORMAL / (GAS.R * T_NORMAL) * area  # kg/s per m/s of Q/A
    uniform = [POROUS.free_flow(area, p, PA, GAS) * GAS.rho(PA) for p in ps]
    # no counter surface: a gap so wide that the face is at ambient pressure
    grooved = [core.solve_static(_groove_film(ps=p), [2e-3]).flow_supply for p in ps]
    return [
        Comparison(
            f"free flow, {tag}", "m/s", "supply pressure, gauge [MPa]",
            (ps - PA) * 1e-6, f["q_per_area_m_per_s"], np.array(flow) / per_speed,
            tolerance=tol, verdict=VERDICTS["free"], where="Fig. 9, p. 829",
            digitised=True,
            extra={"ordinate_mpa": ordinate},
        )
        # markers: the rms deviation when last looked at, rounded up
        for tag, flow, tol in (
            ("uniform feed", uniform, 0.32),
            ("grooves and open rim", grooved, 0.32),
        )
    ]  # fmt: skip


def _source_curve(model, tag, file, solve, tol, verdict, where):
    """The present solution against a reference solution digitised from its figure.

    solve(gaps in µm) returns loads in N and mass flows in kg/s.
    """
    d = load_columns(DATA / file)
    loads, flows = solve(d["h_um"])
    return [
        Comparison(
            f"reference solution, {model}: {quantity}, {tag}", unit,
            "film thickness [µm]",
            d["h_um"], d[column], ours, tolerance=t, verdict=VERDICTS[verdict],
            where=where.format(panel), digitised=True,
        )
        for quantity, unit, column, ours, t, panel in (
            ("load", "N", "load_n", loads, tol[0], "a"),
            ("mass flow", "1e-5 kg/s", "mass_flow_1e-5_kg_per_s",
             [f * 1e5 for f in flows], tol[1], "b"),
        )
    ]  # fmt: skip


def _uniform_flat(gaps_um):
    """Load in N and mass flow in kg/s of the uniformly fed pad with a flat
    gap: the closed form."""
    kwargs = {"porous": POROUS, "ps": PS, "pa": PA, "gas": GAS}
    states = [reference.circular_pad(RADIUS, h * 1e-6, **kwargs) for h in gaps_um]
    return [s.load for s in states], [s.flow_supply for s in states]


def comparisons() -> list:
    w = load_columns(DATA / "fig11a_load.csv")
    m = load_columns(DATA / "fig11b_mass_flow.csv")
    m_meas = m["mass_flow_1e-5_kg_per_s"]

    def pair(tag, loads, flows, tol, verdict, where=WHERE):
        return [
            Comparison(
                f"load, {tag}", "N", "film thickness [µm]", w["h_um"],
                w["load_n"], loads, tolerance=tol[0], verdict=VERDICTS[verdict],
                where=where.format("a"), digitised=True,
            ),
            Comparison(
                f"mass flow, {tag}", "1e-5 kg/s", "film thickness [µm]",
                m["h_um"], m_meas, [f * 1e5 for f in flows], tolerance=tol[1],
                verdict=VERDICTS[verdict], where=where.format("b"), digitised=True,
            ),
        ]  # fmt: skip

    def grooved(tag, tol, verdict, where, **kwargs):
        """The groove-fed pad against the measured load and mass flow."""
        loads, _ = _groove_fed(w["h_um"], **kwargs)
        _, flows = _groove_fed(m["h_um"], **kwargs)
        return pair(f"grooves and open rim, {tag}", loads, flows, tol, verdict, where)

    # ---- uniform feed, the reference's 1D model, against the measurement
    out = pair(
        "uniform feed, flat gap",
        _uniform_flat(w["h_um"])[0],
        _uniform_flat(m["h_um"])[1],
        (0.43, 0.41),
        "flat",
    )
    out += pair(
        "uniform feed, 1 µm crown (measured)",
        *_crowned(w["h_um"], 1e-6),
        (0.29, 0.30),
        "crown",
        where=WHERE_CROWN_1,
    )
    out += pair(
        "uniform feed, 3 µm crown (fitted by the reference)",
        *_crowned(w["h_um"], CROWN),
        (0.06, 0.13),
        "fitted",
        where=WHERE_CROWN_3,
    )

    # ---- grooves and open rim, the reference's 3D linear model, against the
    # measurement. Markers: the rms deviation when last looked at, rounded up.
    out += grooved(
        "flat gap",
        (0.32, 0.23),
        "flat",
        WHERE,
    )
    out += grooved(
        "3 µm crown",
        (0.05, 0.07),
        "fitted",
        WHERE_CROWN_3,
        crown=CROWN,
    )
    out += grooved(
        "Beavers-Joseph slip",
        (0.15, 0.11),
        "slip",
        WHERE_SLIP,
        slip_coefficient=SLIP_COEFFICIENT,
    )

    # ---- the free-flow test
    out += _free_flow()
    ps, flow = _free_flow_test()
    out.append(
        Comparison(
            "free flow, uniform feed, Darcy + Knudsen", "m/s",
            "supply pressure, gauge [MPa]", (ps - PA) * 1e-6, flow,
            _per_area(skin_porous(), ps), tolerance=0.08,
            verdict=VERDICTS["skin_free"], where="Fig. 9, p. 829", digitised=True,
        )
    )  # fmt: skip

    # ---- the present solutions against the reference solutions, where the
    # equations are the same. Markers: the rms deviation when last looked at,
    # rounded up; they are of the size of the reading error of the curves.
    out += _source_curve(
        "1D", "flat gap", "fig11_model_1d.csv", _uniform_flat,
        (0.005, 0.01), "code", WHERE,
    )  # fmt: skip
    # The mass flow of the two 3D linear curves is marked at 2 %: on the disc
    # mesh it deviates by a little over 1 %, and refining along the radius
    # moves it 0.2 % further from the reference.
    out += _source_curve(
        "3D linear", "flat gap", "fig11_model_3d_linear.csv", _groove_fed,
        (0.01, 0.02), "rim", WHERE,
    )  # fmt: skip
    out += _source_curve(
        "3D linear", "3 µm crown", "fig13_model_3d_linear.csv",
        lambda gaps: _groove_fed(gaps, crown=CROWN),
        (0.01, 0.02), "rim", "Fig. 13({}), p. 831",
    )  # fmt: skip
    out += _source_curve(
        "3D linear", "Beavers-Joseph slip", "fig12_model_3d_beavers_joseph.csv",
        lambda gaps: _groove_fed(gaps, slip_coefficient=SLIP_COEFFICIENT),
        (0.02, 0.02), "rim", "Fig. 12({}), p. 831",
    )  # fmt: skip
    return out


# a present solution keeps its colour in every figure: uniform feed blue,
# grooves and open rim red, a line style per variant; the reference
# measurement is black open circles, a reference solution filled circles in
# the colour of the present solution it belongs to
UNIFORM, GROOVED = "blue", "red"
SIZE = 5
# film thicknesses of the curves drawn, µm: over the whole axis
GAPS_UM = tuple(np.linspace(1.0, 20.0, 20))


def _variants():
    """Each present solution drawn: (load N, mass flow kg/s) over gaps in µm."""
    return {
        "uniform": _uniform_flat,
        "uniform, crown 1": lambda g: _crowned(g, 1e-6),
        "uniform, crown 3": lambda g: _crowned(g, CROWN),
        "grooves": _groove_fed,
        "grooves, crown 3": lambda g: _groove_fed(g, crown=CROWN),
        "grooves, slip": lambda g: _groove_fed(g, slip_coefficient=SLIP_COEFFICIENT),
    }


@functools.cache
def _curve(variant):
    """Load in N and mass flow in 1e-5 kg/s of a present solution at GAPS_UM."""
    loads, flows = _variants()[variant](GAPS_UM)
    return np.array(loads), np.array(flows) * 1e5


def _column(axes, by_name, lines, curves=(), x_name="Film thickness [µm]"):
    """Load and mass flow over film thickness, into two axes.

    lines: (variant of _curve, label, colour, line style) for each present
    solution. curves: (tag of a comparison with a reference solution, label,
    colour) for each reference solution.
    """
    for ax, quantity, k, name, top in zip(
        axes,
        ("load", "mass flow"),
        (0, 1),
        ("Load [N]", "Mass flow [10⁻⁵ kg/s]"),
        (900.0, 6.0),
        strict=True,
    ):
        # every present solution is against the same measured points: draw them once
        measured = by_name[f"{quantity}, uniform feed, flat gap"]
        ax.plot(
            measured.x, measured.measured, "o", color="black", mfc="none", ms=SIZE,
            label="reference measurement",
        )  # fmt: skip
        for variant, label, colour, style in lines:
            ax.plot(GAPS_UM, _curve(variant)[k], style, color=colour, lw=1.2,
                    label=label)  # fmt: skip
        for tag, label, colour in curves:
            c = by_name[tag.format(quantity)]
            ax.plot(
                c.x, c.measured, "o", color=colour, ms=SIZE - 1, label=label,
                clip_on=False,
            )  # fmt: skip
        ax.set_xlim(0.0, 20.0)
        ax.set_ylim(0.0, top)
        ax.set_xticks(range(0, 21, 4))
        ax.set_xlabel(x_name, fontsize=9)
        ax.set_ylabel(name, fontsize=9)


def _sci(value):
    """A number as the legend writes it: 7.2e4."""
    exponent = int(np.floor(np.log10(value)))
    return f"{value / 10**exponent:.1f}e{exponent}"


def _free_flow_figure(by_name):
    """Fig. 9: left as the reference draws it, the pressure function over flow
    per face area; right in normal litres per minute (0.1 MPa, 273 K) over
    supply pressure above ambient."""
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11.0, 4.9), constrained_layout=True
    )
    first = by_name["free flow, uniform feed"]
    ordinate = first.extra["ordinate_mpa"]
    to_litres = np.pi * RADIUS**2 * 6e4  # m/s of Q/A to l/min of Q
    measured = "reference measurement"
    left.plot(first.measured, ordinate, "o", color="black", mfc="none", ms=SIZE,
              label=measured)  # fmt: skip
    right.plot(first.x, first.measured * to_litres, "o", color="black",
               mfc="none", ms=SIZE)  # fmt: skip
    bulk = skin_porous()
    labels = {
        "uniform feed": "present solution, uniform feed, Darcy, permeability "
        f"{POROUS.kappa * 1e15:.2f}e-15 m²",
        "uniform feed, Darcy + Knudsen": "present solution, uniform feed, "
        f"Darcy and Knudsen, fitted permeability {bulk.kappa * 1e15:.2f}e-15 m², "
        f"skin {_sci(bulk.knudsen_resistance)}",
        "grooves and open rim": "present solution, grooves and open rim, Darcy, "
        f"permeability {KAPPA_GROOVE_FED * 1e15:.2f}e-15 m²",
    }
    for tag, colour, style in (
        ("uniform feed", UNIFORM, "-"),
        ("uniform feed, Darcy + Knudsen", UNIFORM, "--"),
        ("grooves and open rim", GROOVED, "-"),
    ):
        c = by_name[f"free flow, {tag}"]
        # no pressure difference, no flow: the lines start at the origin
        model = np.array([0.0, *c.model])
        left.plot(model, [0.0, *ordinate], style, color=colour, lw=1.2,
                  label=labels[tag])  # fmt: skip
        right.plot([0.0, *c.x], model * to_litres, style, color=colour, lw=1.2)
    left.set_xlim(0.0, 0.022)
    left.set_ylim(0.0, 2.0)
    left.set_xticks(np.arange(0.0, 0.0211, 0.003))
    left.set_yticks(np.arange(0.0, 2.01, 0.2))
    left.set_xlabel("Normal flow per face area Q/A [m/s]", fontsize=9)
    left.set_ylabel("(ps² − pa²)/(2 pr) · Tr/Ta [MPa]", fontsize=9)
    right.set_xlim(0.0, None)
    right.set_ylim(0.0, None)
    right.set_xlabel("Supply pressure, gauge [MPa]", fontsize=9)
    right.set_ylabel("Free flow [l_N/min]", fontsize=9)
    legend(
        fig, left,
        (
            (measured, labels["uniform feed"]),
            (None, labels["uniform feed, Darcy + Knudsen"]),
            (None, labels["grooves and open rim"]),
        ),
    )  # fmt: skip
    return fig


def figure(comparisons):
    """Figs. 9, 11, 12 and 13 of the reference.

    The present solutions are drawn over the whole axis; the reference
    solutions as markers, where they could be digitised.
    """
    by_name = {c.name: c for c in comparisons}
    curve = "reference solution, {}: {{}}, {}"
    measured = "reference measurement"
    darcy = "present solution, {}, Darcy"
    uniform, grooved = "uniform feed", "grooves and open rim"

    flat, axes = plt.subplots(1, 2, figsize=(11.0, 4.9), constrained_layout=True)
    _column(
        axes, by_name,
        (
            ("uniform", darcy.format(uniform), UNIFORM, "-"),
            ("grooves", darcy.format(grooved), GROOVED, "-"),
        ),
        (
            (curve.format("1D", "flat gap"), "reference solution, 1D model",
             UNIFORM),
            (curve.format("3D linear", "flat gap"),
             "reference solution, 3D linear model", GROOVED),
        ),
    )  # fmt: skip
    legend(
        flat, axes,
        (
            (measured, None),
            ("reference solution, 1D model", darcy.format(uniform)),
            ("reference solution, 3D linear model", darcy.format(grooved)),
        ),
    )  # fmt: skip

    slip, axes = plt.subplots(1, 2, figsize=(11.0, 4.9), constrained_layout=True)
    slip_label = f"Beavers-Joseph slip, fitted coefficient {SLIP_COEFFICIENT:.2g}"
    _column(
        axes, by_name,
        (
            ("grooves", f"{darcy.format(grooved)}, no slip", GROOVED, "-"),
            ("grooves, slip", f"{darcy.format(grooved)}, {slip_label}", GROOVED,
             "-."),
        ),
        (
            (curve.format("3D linear", "Beavers-Joseph slip"),
             f"reference solution, 3D linear model, {slip_label}", GROOVED),
        ),
    )  # fmt: skip
    legend(
        slip, axes,
        (
            (measured, f"{darcy.format(grooved)}, no slip"),
            (f"reference solution, 3D linear model, {slip_label}",
             f"{darcy.format(grooved)}, {slip_label}"),
        ),
    )  # fmt: skip

    measured_crown = "measured crown 1 µm"
    fitted_crown = f"fitted crown {CROWN * 1e6:g} µm"
    crown, axes = plt.subplots(1, 2, figsize=(12.0, 4.9), constrained_layout=True)
    _column(
        axes, by_name,
        (
            ("uniform, crown 1", f"{darcy.format(uniform)}, {measured_crown}",
             UNIFORM, ":"),
            ("uniform, crown 3", f"{darcy.format(uniform)}, {fitted_crown}",
             UNIFORM, "-"),
            ("grooves, crown 3", f"{darcy.format(grooved)}, {fitted_crown}",
             GROOVED, "-"),
        ),
        (
            (curve.format("3D linear", "3 µm crown"),
             f"reference solution, 3D linear model, {fitted_crown}", GROOVED),
        ),
        x_name="Film thickness at the centre [µm]",
    )  # fmt: skip
    legend(
        crown, axes,
        (
            (measured, f"{darcy.format(uniform)}, {measured_crown}",
             f"{darcy.format(uniform)}, {fitted_crown}"),
            (f"reference solution, 3D linear model, {fitted_crown}", None,
             f"{darcy.format(grooved)}, {fitted_crown}"),
        ),
    )  # fmt: skip

    return {
        "Fig. 9 of the reference: free flow; the Darcy permeabilities are the "
        "reference's fits, the Darcy and Knudsen one fitted here.":
            _free_flow_figure(by_name),
        "Fig. 11 of the reference: flat gap.": flat,
        "Fig. 12 of the reference: slip at the porous face.": slip,
        "Fig. 13 of the reference: parabolic gap.": crown,
        "Mesh: uniform feed (left), grooves and open rim (right).": geometry(
            [_film(1e-6), _groove_film()],
            titles=["Uniform feed", "Grooves and open rim"],
        ),
    }  # fmt: skip


if __name__ == "__main__":
    show(comparisons, figure)
