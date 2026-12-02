"""Sintered brass plates of Mori et al. 1965, fed through a hole in the back.

A plate 60 mm across and 5 mm thick is fed through a 10 mm hole in the middle
of its back; the rest of the back is closed by the rotor it is set in, and the
rim of the plate is open. The gas spreads radially inside the plate before it
reaches the film, so the restrictor is the volume model (Darcy flow in the
whole plate) with the hole as its fed area and the rim open.

Compared with the reference measurement: the film pressure at three operating
points for each of the three plates (Fig. 7), film thickness against supply
pressure at constant load (Fig. 8) and against load at constant supply
pressure (Fig. 9), which Fig. 10 draws again in the reference's dimensionless
form; and, from the second reference on the same rig, the pressure on the face
with the pad in contact (its Fig. 9), which involves the plate alone.

The films of Figs. 8 and 9 are compared through the load: the present solution
is solved at each measured film thickness and supply pressure and its load set
against the measured one, which is never zero. The reference's own solutions
are not reproduced: they are incompressible and feed the plate with a uniform
flux over the hole, other equations than the present ones.
"""

import csv
import functools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from openairbearing import core
from validation.common import Comparison, disc_pad
from validation.figures import COLOURS, MARKERS, geometry, legend, show

TITLE = "Mori 1965, Circular thrust, central hole feed"
SOURCE = (
    "H. Mori, H. Yabe, T. Ono, Theory of externally pressurized circular thrust "
    "porous gas bearing, Journal of Basic Engineering 87 (1965) 613-620, "
    "doi:10.1115/1.3650618"
)
KIND = "measurement"
JOURNAL = "Journal of Basic Engineering"
MATERIAL = "sintered brass"
RELATED = [
    "H. Mori, H. Yabe, T. Shibayama, Theoretical solution as a boundary value "
    "problem for externally pressurized porous gas-bearings, Journal of Basic "
    "Engineering 87 (1965) 622-630, doi:10.1115/1.3650621",
]
# parameter, value, where the reference gives it, and a mark for what it does
# not give: assumed, estimated or fitted
PARAMETERS = [
    ("Face diameter, plate thickness", "60.0 mm, 5.0 mm", "p. 616", ""),
    (
        "Feed",
        "a 10.0 mm hole in the middle of the back; the rest of the back closed "
        "by the rotor",
        "p. 616; Figs. 1 and 2, p. 614",
        "",
    ),
    ("Rim of the plate", "open to ambient over its whole height", "Eq. 15, p. 614", ""),
    (
        "Permeability",
        "4.35e-13, 7.09e-13 and 9.73e-13 m² (plates I, II and III)",
        "Table 1, p. 617: the mean of Fig. 5, p. 616, from the authors' "
        "radial-flow test and their own model",
        "",
    ),
    (
        "Permeability along the face",
        "the same as across it",
        "the second reference's K = 1, p. 627",
        "assumed",
    ),
    (
        "Supply pressure",
        "absolute in Figs. 7 and 9, above ambient in Fig. 8",
        "nomenclature, p. 613; axis of Fig. 8, p. 618",
        "",
    ),
    (
        "Ambient pressure",
        "1.00 kg/cm² (98.1 kPa)",
        "second reference, Fig. 9, p. 628",
        "",
    ),
    ("Gas", "air at 20 °C, 1.81e-5 Pa·s", "not given", "assumed"),
    ("Load", "kg read as kilogram-force, 9.807 N", "Figs. 7 to 10", ""),
    (
        "Flow",
        "viscous film (Reynolds equation, no inertia), Darcy flow in the plate",
        "the reference's assumptions, pp. 613-614",
        "",
    ),
    (
        "Pad in contact",
        "a gap of 0.01 µm",
        "second reference, Fig. 9, p. 628",
        "assumed",
    ),
    (
        "Reference measurement",
        "digitised from raster figures; Fig. 8 read on the lines drawn through "
        "its markers",
        "Figs. 7 to 10, pp. 617-620; second reference, Fig. 9, p. 628",
        "",
    ),
]

VERDICTS = {
    "profile": "Prediction from the stated permeability.",
    "contact": "Prediction for the plate alone, which does not depend on its "
    "permeability.",
    "load": "Prediction: the load carried at each measured film and supply pressure.",
    "drawn": "Prediction at points read on the lines the reference drew through "
    "its markers.",
}

DATA = Path(__file__).with_name("data")
KGF = 9.80665  # N per kilogram-force
KG_CM2 = 98066.5  # Pa per kg/cm²
PA = 1.00 * KG_CM2  # second reference, Fig. 9, p. 628
RADIUS, HOLE, THICKNESS = 30e-3, 5e-3, 5e-3  # p. 616
KAPPA = {"I": 4.35e-13, "II": 7.09e-13, "III": 9.73e-13}  # Table 1, cm² -> m²
GAS = core.AIR  # not given: air at 20 °C
CONTACT = 1e-8  # gap of the pad in contact, m: no film to speak of
# Fig. 7: (panel, plate) -> (film thickness in µm, supply pressure absolute in
# kg/cm²), the tables in the panels, p. 617
FIG7 = {
    ("a", "I"): (43, 2.7), ("a", "II"): (50, 2.0), ("a", "III"): (57, 2.2),
    ("b", "I"): (38, 2.3), ("b", "II"): (45, 2.5), ("b", "III"): (50, 2.7),
    ("c", "I"): (34, 2.0), ("c", "II"): (40, 2.0), ("c", "III"): (44, 2.3),
}  # fmt: skip
BETA = {"a": 0.70, "b": 0.78, "c": 0.88}  # h'/h of each panel of Fig. 7
CONTACT_PS = (1.05, 2.00, 3.15)  # of the five of the second reference's Fig. 9
# supply pressures above ambient (kg/cm²) at which the curves of Figs. 8 and 9
# are drawn, closer where the pad lifts off; those of Fig. 9 (2.0 to 3.5
# absolute) are among them
PS_GRID = np.array((0.125, 0.25, 0.375, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0))
GAPS_UM = (2, 5, 10, 20, 30, 45, 60, 80, 105, 140, 190, 240)

# Mesh: eight elements around (nothing changes around the pad), the third
# refinement along the radius, a circle of nodes on the edge of the hole.
# Refined once along the radius or around, the load at 5, 40 and 100 µm and
# the face pressure in contact move by less than 0.4 %.
NREFS = 2
RADIAL = 3

# Where the model's assumptions stop holding (computed with this model, plate
# I to III at 3.5 to 4 kg/cm² absolute, the largest films of Figs. 8 and 9):
# - film inertia: the modified Reynolds number (rho u h/mu)(h/r) of the film
#   flow is 15 to 90 at the edge of the hole for films of 90 to 180 µm, 4 to
#   23 at r = 10 mm and 0.4 to 2.5 at the rim; the Reynolds number rho u h/mu
#   reaches 800 to 2500 at the hole, below 300 at 30 µm. The viscous film
#   holds for the films of Fig. 7 and of the smaller loads' upper half only.
# - flow in the plate: the superficial flux through the hole gives a Reynolds
#   number on the grain size (5, 10, 20 µm, Table 1) of 2 to 20 and on
#   sqrt(kappa) of 0.2 to 1, where Forchheimer (inertial) losses are no
#   longer negligible; the reference's own Fig. 5 shows the permeability
#   falling with supply pressure. The volume model has Darcy flow only.
# - rarefaction: films of tens of micrometres in air, Knudsen number below
#   0.003: none.

# Markers: the rms deviation when last looked at, rounded up.
TOL_PROFILE = {
    ("a", "I"): 0.69, ("a", "II"): 0.52, ("a", "III"): 0.34,
    ("b", "I"): 0.42, ("b", "II"): 0.46, ("b", "III"): 0.56,
    ("c", "I"): 0.36, ("c", "II"): 0.35, ("c", "III"): 0.52,
}  # fmt: skip
TOL_CONTACT = (0.18, 0.27, 0.31)
TOL_FIG8 = {"I": 0.92, "II": 0.67, "III": 1.16}
TOL_FIG9 = {"I": 0.87, "II": 0.54, "III": 1.28}


def _rows(name):
    """The rows of a data file as dicts of strings (# lines are comments)."""
    with open(DATA / name, newline="") as handle:
        return list(csv.DictReader(line for line in handle if not line.startswith("#")))


def _fed(x):
    """True on the supply hole in the back of the plate."""
    return np.hypot(x[0], x[1]) <= HOLE + 1e-9


@functools.cache
def film(plate, ps):
    """The pad with plate I, II or III at absolute supply pressure ps (Pa)."""
    porous = core.Porous(
        kappa=KAPPA[plate], hp=THICKNESS, model="volume", feed_area=_fed,
        rim_open=True,
    )  # fmt: skip
    return disc_pad(
        RADIUS, porous, ps, PA, gas=GAS, rings=[HOLE], nrefs=NREFS, radial=RADIAL
    )


@functools.cache
def _solve(plate, ps, h):
    """Static state at absolute supply pressure ps (Pa) and film thickness h (m)."""
    return core.solve_static(film(plate, ps), [h])


def _load(plate, ps, h):
    return _solve(plate, ps, h).force("h")


def _profile(state):
    """Radii (m) and (p - pa)/(ps - pa) along the radius, averaged around."""
    r = np.round(np.hypot(*state.film.basis.doflocs), 9)
    radii = np.unique(r)
    p = np.array([state.p[r == value].mean() for value in radii])
    return radii, (p - PA) / (state.film.ps - PA)


def _gap_at_load(plate, ps, load):
    """Film thickness (µm) carrying load (N) at absolute ps (Pa); 0 in contact."""
    loads = np.array([_load(plate, ps, h * 1e-6) for h in GAPS_UM])
    if load >= loads[0]:
        return 0.0
    if load <= loads[-1]:
        return np.nan  # beyond the gaps solved
    return float(np.exp(np.interp(-load, -loads, np.log(GAPS_UM))))


def _profiles():
    """Fig. 7, and the pad in contact (second reference, Fig. 9)."""
    rows = _rows("fig7_pressure.csv")
    out = []
    for (panel, plate), (h_um, ps) in FIG7.items():
        mine = [r for r in rows if r["panel"] == panel and r["plate"] == plate]
        r_mm = np.array([float(r["r_mm"]) for r in mine])
        ratio = np.array([float(r["pressure_ratio"]) for r in mine])
        radii, model = _profile(_solve(plate, ps * KG_CM2, h_um * 1e-6))
        out.append(
            Comparison(
                f"pressure, Fig. 7({panel}), plate {plate}", "-", "radius [mm]",
                r_mm, ratio, np.interp(r_mm * 1e-3, radii, model),
                # markers: the rms deviation when last looked at, rounded up
                tolerance=TOL_PROFILE[(panel, plate)], verdict=VERDICTS["profile"],
                where=f"Fig. 7({panel}), p. 617", digitised=True,
                # the ratio falls to zero at the rim: deviations against its peak
                scale=float(ratio.max()),
                extra={"radii": radii, "profile": model, "ps": ps * KG_CM2},
            )
        )  # fmt: skip
    contact = _rows("mori1965b_fig9_contact.csv")
    rb = np.array([float(r["r_over_b"]) for r in contact])
    high = np.array([float(r["ratio_high"]) for r in contact])
    low = np.array([float(r["ratio_low"]) for r in contact])
    for ps, tol in zip(CONTACT_PS, TOL_CONTACT, strict=True):
        radii, model = _profile(_solve("III", ps * KG_CM2, CONTACT))
        out.append(
            Comparison(
                f"pressure in contact, ps = {ps:.2f} kg/cm²", "-", "r/b",
                rb, 0.5 * (high + low), np.interp(rb * RADIUS, radii, model),
                tolerance=tol, verdict=VERDICTS["contact"],
                where="second reference, Fig. 9, p. 628", digitised=True,
                scale=float(high.max()),
                extra={"radii": radii, "profile": model, "high": high, "low": low},
            )
        )  # fmt: skip
    return out


def _films():
    """Figs. 8 and 9: the load at each measured film and supply pressure."""
    out = []
    fig8 = _rows("fig8_film_thickness_supply.csv")
    fig9 = _rows("fig9_film_thickness_load.csv")
    for plate in KAPPA:
        mine = [r for r in fig8 if r["plate"] == plate]
        gauge = np.array([float(r["ps_gauge_kg_per_cm2"]) for r in mine])
        h_um = np.array([float(r["h_um"]) for r in mine])
        load = np.array([float(r["load_kg"]) for r in mine]) * KGF
        model = [
            _load(plate, PA + g * KG_CM2, max(h, 1.0) * 1e-6)
            for g, h in zip(gauge, h_um, strict=True)
        ]
        out.append(
            Comparison(
                f"load, Fig. 8, plate {plate}", "N", "film thickness [µm]",
                h_um, load, model, tolerance=TOL_FIG8[plate],
                verdict=VERDICTS["drawn"], where="Fig. 8, p. 618", digitised=True,
                extra={"ps_gauge": gauge * KG_CM2},
            )
        )  # fmt: skip
        mine = [r for r in fig9 if r["plate"] == plate]
        ps = np.array([float(r["ps_kg_per_cm2"]) for r in mine])
        h_um = np.array([float(r["h_um"]) for r in mine])
        load = np.array([float(r["load_kg"]) for r in mine]) * KGF
        # at a film of a micrometre or less the pad rests on the stator and the
        # film does not carry the load: those points are drawn, not compared
        lifted = h_um > 1.0
        model = [
            _load(plate, p * KG_CM2, h * 1e-6)
            for p, h in zip(ps[lifted], h_um[lifted], strict=True)
        ]
        out.append(
            Comparison(
                f"load, Fig. 9, plate {plate}", "N", "film thickness [µm]",
                h_um[lifted], load[lifted], model, tolerance=TOL_FIG9[plate],
                verdict=VERDICTS["load"], where="Fig. 9, p. 619", digitised=True,
                extra={"ps": ps * KG_CM2, "all_h": h_um, "all_load": load},
            )
        )  # fmt: skip
    return out


def comparisons() -> list:
    return _profiles() + _films()


# a plate keeps its colour and marker in every figure where the plates are
# the series (Figs. 7 and 10); in Figs. 8 and 9 a panel is one plate and the
# series are loads or supply pressures, in the colours and markers of the
# series of every case
COLOUR = {"I": "blue", "II": "red", "III": "black"}
MARKER = {"I": "o", "II": "^", "III": "s"}
SIZE = 5


def _mpa(p):
    """An absolute pressure in Pa as the legend writes it."""
    return f"{p * 1e-6:.3f} MPa absolute"


def _fig7(by_name, units):
    """Fig. 7: three panels, the three plates in each; dimensionless as the
    reference draws it, or the pressure above ambient in kPa."""
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.6), constrained_layout=True)
    theory = _theory()
    for ax, panel in zip(axes, "abc", strict=True):
        for plate in KAPPA:
            c = by_name[f"pressure, Fig. 7({panel}), plate {plate}"]
            factor = (c.extra["ps"] - PA) * 1e-3 if units else 1.0
            ax.plot(
                c.x, c.measured * factor, MARKER[plate], color=COLOUR[plate],
                mfc="none", ms=SIZE, label=f"reference measurement, plate {plate}",
            )  # fmt: skip
            ax.plot(
                c.extra["radii"] * 1e3, c.extra["profile"] * factor, "-",
                color=COLOUR[plate], label=f"present solution, plate {plate}",
            )  # fmt: skip
        if not units:  # the theory is dimensionless, one curve for all plates
            pick = theory["panel"] == panel
            ax.plot(theory["r_mm"][pick], theory["pressure_ratio"][pick], "o",
                    color="black", ms=3, label=THEORY)  # fmt: skip
        h = ", ".join(f"{FIG7[(panel, p)][0]}" for p in KAPPA)
        ax.set_title(f"({panel}) β = {BETA[panel]:.2f}, h = {h} µm", fontsize=9)
        ax.set_xlim(0.0, 30.0)
        ax.set_ylim(0.0, None if units else 0.6)
        ax.set_xlabel("Radius [mm]", fontsize=9)
        ax.set_ylabel(
            "Film pressure, gauge [kPa]" if units else "(p − pa)/(ps − pa) [-]",
            fontsize=9,
        )
    rows = [(f"reference measurement, plate {p}", f"present solution, plate {p}")
            for p in KAPPA]  # fmt: skip
    if not units:
        rows.append((THEORY, None))
    legend(fig, axes, rows)
    return fig


# the reference's own theory in Fig. 7, which is incompressible
THEORY = "reference solution, incompressible theory"


def _theory():
    """The theory lines of Fig. 7 as columns: panel, r_mm, pressure_ratio."""
    rows = _rows("fig7_theory.csv")
    return {
        "panel": np.array([r["panel"] for r in rows]),
        "r_mm": np.array([float(r["r_mm"]) for r in rows]),
        "pressure_ratio": np.array([float(r["pressure_ratio"]) for r in rows]),
    }


def _series(ax, k, x, y, curve, name):
    """One series of Fig. 8 or 9, the k-th of its legend: measured points and
    the present solution in its colour. Returns its legend row."""
    row = (f"reference measurement, {name}", f"present solution, {name}")
    ax.plot(x, y, MARKERS[k], color=COLOURS[k], mfc="none", ms=SIZE - 0.5,
            label=row[0])  # fmt: skip
    ax.plot(*curve, "-", color=COLOURS[k], lw=1.2, label=row[1])
    return row


def _fig8():
    """Fig. 8: film thickness over supply pressure at constant load, a column
    per plate. Seven loads in all, up to five on one plate: the lighter
    three in the upper row, the heavier four in the lower, each row with
    its legend."""
    fig = plt.figure(figsize=(13.0, 9.6), layout="constrained")
    rows = _rows("fig8_film_thickness_supply.csv")
    loads = sorted({float(r["load_kg"]) for r in rows})
    for sub, group in zip(fig.subfigures(2, 1), (loads[:3], loads[3:]), strict=True):
        axes = sub.subplots(1, 3)
        entries = {}
        for ax, plate in zip(axes, KAPPA, strict=True):
            mine = [r for r in rows if r["plate"] == plate]
            gauge = np.array([float(r["ps_gauge_kg_per_cm2"]) for r in mine])
            h_um = np.array([float(r["h_um"]) for r in mine])
            load = np.array([float(r["load_kg"]) for r in mine])
            for k, kg in enumerate(group):
                pick = load == kg
                if not np.any(pick):
                    continue
                gaps = [_gap_at_load(plate, PA + g * KG_CM2, kg * KGF) for g in PS_GRID]
                entries[kg] = _series(
                    ax, k, gauge[pick] * KG_CM2 * 1e-6, h_um[pick],
                    ([0.0, *(PS_GRID * KG_CM2 * 1e-6)], [0.0, *gaps]),
                    f"{kg * KGF:.1f} N",
                )  # fmt: skip
            ax.set_xlim(0.0, 0.3)
            ax.set_ylim(0.0, 200.0)
            ax.set_xlabel("Supply pressure, gauge [MPa]", fontsize=9)
            ax.set_ylabel("Film thickness [µm]", fontsize=9)
            ax.set_title(f"Plate {plate}", fontsize=9)
        legend(sub, axes, [entries[kg] for kg in sorted(entries)])
    return fig


def _fig9(by_name):
    """Fig. 9: film thickness over load at constant supply pressure, a panel
    per plate."""
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.9), constrained_layout=True)
    loads = np.linspace(15.0, 60.0, 31)
    entries = {}
    for ax, plate in zip(axes, KAPPA, strict=True):
        c = by_name[f"load, Fig. 9, plate {plate}"]
        ps = c.extra["ps"]
        for k, p in enumerate(sorted(set(ps))):
            pick = ps == p
            entries[p] = _series(
                ax, k, c.extra["all_load"][pick], c.extra["all_h"][pick],
                (loads, [_gap_at_load(plate, p, w) for w in loads]), _mpa(p),
            )  # fmt: skip
        ax.set_xlim(15.0, 60.0)
        ax.set_ylim(0.0, 150.0)
        ax.set_xlabel("Load [N]", fontsize=9)
        ax.set_ylabel("Film thickness [µm]", fontsize=9)
        ax.set_title(f"Plate {plate}", fontsize=9)
    legend(fig, axes, [entries[p] for p in sorted(entries)])
    return fig


def _fig10():
    """Fig. 10: dimensionless load over 1/β = h/h', all plates together.

    In these variables the present solution is the same for every plate (the
    film conducts as h³ and the plate as 12 k t); it depends on the supply
    pressure, which the reference's incompressible theory does not.
    """
    fig, ax = plt.subplots(figsize=(9.6, 5.4), constrained_layout=True)
    rows = _rows("fig10_load.csv")
    for plate in KAPPA:
        mine = [r for r in rows if r["plate"] == plate]
        ax.plot(
            [float(r["inverse_beta"]) for r in mine],
            [float(r["load_ratio"]) for r in mine],
            MARKER[plate], color=COLOUR[plate], mfc="none", ms=SIZE,
            label=f"reference measurement, plate {plate}",
        )  # fmt: skip
    h_eq = (12.0 * KAPPA["II"] * THICKNESS) ** (1.0 / 3.0)
    area = np.pi * RADIUS**2
    solutions = []
    for gauge, style in ((0.01, ":"), (1.0, "--"), (2.5, "-")):
        ps = PA + gauge * KG_CM2
        label = f"present solution, supply {_mpa(ps)}"
        ratio = [_load("II", ps, h * 1e-6) / ((ps - PA) * area) for h in GAPS_UM]
        x = np.array(GAPS_UM) * 1e-6 / h_eq
        ax.plot(x, ratio, style, color="black", label=label)
        solutions.append(label)
    ax.set_xlim(0.0, 4.0)
    ax.set_ylim(0.0, 0.3)
    ax.set_xlabel("1/β = h/h' [-]", fontsize=9)
    ax.set_ylabel("W/((ps − pa) π r₁²) [-]", fontsize=9)
    # the present solutions belong to no plate: a row of their own
    legend(
        fig, ax,
        [tuple(f"reference measurement, plate {p}" for p in KAPPA),
         tuple(solutions)],
    )  # fmt: skip
    return fig


def _contact(by_name):
    """Second reference, Fig. 9: pressure on the face with the pad in contact."""
    fig, ax = plt.subplots(figsize=(7.0, 5.2), constrained_layout=True)
    first = by_name[f"pressure in contact, ps = {CONTACT_PS[0]:.2f} kg/cm²"]
    high, low = first.extra["high"], first.extra["low"]
    measured = (
        f"reference measurement, supply {CONTACT_PS[0] * KG_CM2 * 1e-6:.3f} to "
        f"{_mpa(CONTACT_PS[-1] * KG_CM2)}"
    )
    ax.errorbar(
        first.x, 0.5 * (high + low), yerr=0.5 * (high - low), fmt="o",
        color="black", mfc="none", ms=SIZE, capsize=2, label=measured,
    )  # fmt: skip
    solutions = []
    for ps, style in zip(CONTACT_PS, (":", "--", "-"), strict=True):
        c = by_name[f"pressure in contact, ps = {ps:.2f} kg/cm²"]
        solutions.append(f"present solution, supply {_mpa(ps * KG_CM2)}")
        ax.plot(
            c.extra["radii"] / RADIUS, c.extra["profile"], style, color="black",
            label=solutions[-1],
        )  # fmt: skip
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("r/b [-]", fontsize=9)
    ax.set_ylabel("(p − pa)/(ps − pa) [-]", fontsize=9)
    legend(
        fig, ax, [(measured, solutions[0]), (None, solutions[1]), (None, solutions[2])]
    )
    return fig


def figure(comparisons):
    """Figs. 7 to 10 of the reference and Fig. 9 of the second, then Fig. 7
    in kPa. Fig. 9 is Fig. 10 in units."""
    by_name = {c.name: c for c in comparisons}
    return {
        "Fig. 7 of the reference: film pressure.": _fig7(by_name, units=False),
        "Fig. 8 of the reference: film thickness at constant load; markers "
        "read on the reference's lines.": _fig8(),
        "Fig. 9 of the reference: film thickness at constant supply pressure "
        "(Fig. 10 in units).": _fig9(by_name),
        "Fig. 10 of the reference: dimensionless load.": _fig10(),
        "Fig. 9 of the second reference: pad in contact.": _contact(by_name),
        "Fig. 7 of the reference in kPa.": _fig7(by_name, units=True),
        "Mesh: the hole in the back is the fed area, the rim of the plate is "
        "open.": geometry([film("II", PA + KG_CM2)]),
    }


if __name__ == "__main__":
    show(comparisons, figure)
