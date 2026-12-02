"""Knudsen skin at the face of a porous restrictor (Porous.knudsen_resistance).

The flux through a free-molecular skin is c_K·(p_i - p_f)/R_K, in series
with Darcy flow through the bulk. Each tolerance is stated next to its
assertion with the reason for it.
"""

import dataclasses

import numpy as np
import pytest
from scipy.integrate import solve_bvp

from openairbearing import core, study
from openairbearing.core import reference
from openairbearing.core.restrictor import knudsen_coefficient

PA = 101325.0
PS = PA + 0.49e6
RADIUS = 20e-3
GAS = core.AIR
BULK = core.Porous(kappa=1.5e-14, hp=4e-3)
# a skin that takes about half of the free-flow pressure drop with BULK
SKINNED = dataclasses.replace(BULK, knudsen_resistance=2e3)


def _series_flux(porous, p_film, ps=PS, gas=GAS):
    """Mass flux of bulk and skin in series, from the quadratic of an ideal gas.

    a·(ps² - p_i²) = c·(p_i - p_f) with a = kappa/(hp·2·R·T·mu) and
    c = (2/3)·sqrt(8/(pi·R·T))/R_K, written out here and not taken from the
    code under test.
    """
    rt = gas.R * gas.T
    a = porous.kappa / (porous.hp * 2.0 * rt * gas.mu0)
    c = (2.0 / 3.0) * np.sqrt(8.0 / (np.pi * rt)) / porous.knudsen_resistance
    p_i = (-c + np.sqrt(c**2 + 4.0 * a * (a * ps**2 + c * p_film))) / (2.0 * a)
    return c * (p_i - p_film)


def test_knudsen_coefficient_follows_the_molar_mass_and_temperature():
    rt = GAS.R * GAS.T
    # 1e-14: the same closed form, evaluated through p/rho at 1 Pa.
    assert knudsen_coefficient(GAS) == pytest.approx(
        (2 / 3) * np.sqrt(8 / (np.pi * rt)), rel=1e-14
    )
    # v-bar grows as sqrt(R·T): helium, seven times lighter, and hot air
    ratio = knudsen_coefficient(core.HELIUM) / knudsen_coefficient(GAS)
    assert ratio == pytest.approx(np.sqrt(GAS.R / core.HELIUM.R), rel=1e-14)
    hot = GAS.at(2 * GAS.T)
    assert knudsen_coefficient(hot) == pytest.approx(
        knudsen_coefficient(GAS) / np.sqrt(2), rel=1e-14
    )
    # A tabulated gas, which has no R: the same air as a table.
    p = np.geomspace(2e3, 2e6, 40)
    table = core.TabulatedGas("air", GAS.T, p, GAS.rho(p), GAS.mu(p))
    # 1e-12: below the table it is continued as the ideal gas it is.
    assert knudsen_coefficient(table) == pytest.approx(
        knudsen_coefficient(GAS), rel=1e-12
    )


def test_knudsen_coefficient_and_flow_against_numbers_worked_by_hand():
    """c_K of air at 293.15 K and one free-molecular flow, as literals.

    Air: R = 287.05 J/(kg K), T = 293.15 K, so R·T = 84148.7 J/kg and the
    mean molecular speed v = sqrt(8·R·T/pi) = sqrt(214283) = 462.9 m/s.
    c_K = (2/3)·v/(R·T) = (2/3)·462.9/84148.7 = 3.6674e-3 s/m.
    """
    assert (GAS.R, GAS.T) == (287.05, 293.15)
    # 1e-4: the literal is rounded to five digits.
    assert knudsen_coefficient(GAS) == pytest.approx(3.6674e-3, rel=1e-4)
    # R_K = 5e3 on a bulk far more open, 1e-3 m², 0.49 MPa above ambient:
    # m = 3.6674e-3/5e3·0.49e6 = 0.35940 kg/(m² s); rho_a = 101325/84148.7
    # = 1.20412 kg/m³; Q = 0.35940·1e-3/1.20412 = 2.9848e-4 m³/s.
    skin = core.Porous(kappa=1e-6, hp=4.3e-3, knudsen_resistance=5e3)
    # 1e-4: the literal's five digits; the open bulk takes about 1e-8.
    assert skin.free_flow(1e-3, PA + 0.49e6, PA) == pytest.approx(2.9848e-4, rel=1e-4)


def test_free_flow_of_a_pure_knudsen_skin_is_linear_in_the_pressure_difference():
    """With a bulk far more open than the skin, Q = c_K/R_K·(ps - pa)·A/rho_a."""
    area = 8 * np.pi * 3e-3**2
    skin = core.Porous(kappa=1e-6, hp=4.3e-3, knudsen_resistance=5e3)
    for psg in (0.1e6, 0.29e6, 0.49e6):
        closed = knudsen_coefficient(GAS) / 5e3 * psg * area / GAS.rho(PA)
        # 1e-7: the bulk of 1e-6 m² takes about 1e-8 of the drop.
        assert skin.free_flow(area, PA + psg, PA) == pytest.approx(closed, rel=1e-7)
    # The film's free flow is that of the bare restrictor over its face.
    pad = core.circular_pad(RADIUS, porous=skin, ps=PA + 0.49e6, pa=PA)
    # 1e-5: the area of the polygonal disc against pi·R² (default mesh).
    assert core.free_flow(pad) == pytest.approx(
        skin.free_flow(np.pi * RADIUS**2, PA + 0.49e6, PA), rel=1e-5
    )


def test_series_flux_against_the_closed_form_and_the_free_flow_inverts():
    p_film = np.array([PA, 2e5, 4e5, PS - 1e3])
    dphi = GAS.phi(PS) - GAS.phi(p_film)
    flux, slope = SKINNED.mass_flux(dphi, GAS.mu0, gas=GAS, p_supply=PS)
    # 1e-12: Newton is iterated to rounding of the pressure under the skin.
    assert flux == pytest.approx(_series_flux(SKINNED, p_film), rel=1e-12)
    # The skin takes a real share: the flux lies between bulk and skin alone.
    bulk = BULK.kappa / BULK.hp * dphi
    assert np.all(flux < 0.8 * bulk)
    # slope in phi against a central difference of the closed form
    step = 1e-3 * dphi[0]
    p_up = GAS.p_from_phi(GAS.phi(PS) - dphi - step)
    p_down = GAS.p_from_phi(GAS.phi(PS) - dphi + step)
    numeric = (_series_flux(SKINNED, p_up) - _series_flux(SKINNED, p_down)) / (2 * step)
    # 1e-5: the difference quotient's truncation at this step.
    assert slope == pytest.approx(numeric, rel=1e-5)

    # with_knudsen_skin is the exact inverse of free_flow, on a flat and a
    # curved wall
    area = np.pi * RADIUS**2
    flow = SKINNED.free_flow(area, PS, PA)
    found = BULK.with_knudsen_skin(flow, area, PS, PA)
    # 1e-10: closed-form inversion; the residue is the Newton forward solve.
    assert found.knudsen_resistance == pytest.approx(2e3, rel=1e-10)
    curved = SKINNED.free_flow(area, PS, PA, radius=25e-3, wall="outside")
    found = BULK.with_knudsen_skin(curved, area, PS, PA, radius=25e-3, wall="outside")
    assert found.knudsen_resistance == pytest.approx(2e3, rel=1e-10)
    assert found.curvature == 0.0  # the restrictor is returned flat, as given
    with pytest.raises(ValueError, match="bulk alone"):
        BULK.with_knudsen_skin(2 * BULK.free_flow(area, PS, PA), area, PS, PA)


def _radial_model(porous, h, ps=PS):
    """Independent 1-D model of a circular pad: load and supply flow.

    (1/r) d/dr (r·h³/12·dphi/dr) = -m(p) with m the series flux of
    ``_series_flux``, dphi/dr = 0 at the centre and p = pa at the rim.
    Solved by scipy's collocation solver in u = phi/phi(pa) over x = r/R,
    the centre's 1/x term given to it as its singular term.
    """
    rt, mu, phi_a = GAS.R * GAS.T, GAS.mu0, GAS.phi(PA)
    k = 12 * RADIUS**2 / (h**3 * phi_a)

    def p_of(u):
        return np.sqrt(2 * rt * mu * phi_a * np.maximum(u, 1e-6))

    def rhs(x, y):  # y = (u, du/dx); the -y[1]/x term is in S
        return np.vstack([y[1], -k * _series_flux(porous, p_of(y[0]), ps)])

    def bc(y0, y1):
        return np.array([y0[1], y1[0] - 1.0])

    x = np.linspace(0.0, 1.0, 200)
    u_s = GAS.phi(ps) / phi_a
    guess = np.vstack([1 + (u_s - 1) * (1 - x**2), -2 * (u_s - 1) * x])
    S = np.array([[0.0, 0.0], [0.0, -1.0]])
    sol = solve_bvp(rhs, bc, x, guess, S=S, tol=1e-9, max_nodes=100000)
    assert sol.success, sol.message
    x = np.linspace(0.0, 1.0, 20001)
    p = p_of(sol.sol(x)[0])
    r = RADIUS * x
    load = np.trapezoid((p - PA) * 2 * np.pi * r, r)
    flow = np.trapezoid(_series_flux(porous, p, ps) * 2 * np.pi * r, r)
    return load, flow


@pytest.mark.parametrize("h", [3e-6, 8e-6])
def test_pad_with_a_skin_against_an_independent_radial_model(h):
    film = core.circular_pad(RADIUS, porous=SKINNED, ps=PS, pa=PA)
    state = core.solve_static(film, [h, 0.0, 0.0])
    load, flow = _radial_model(SKINNED, h)
    # 1e-3: mesh error of the default disc, as for the Darcy pad against its
    # closed form (test_core_restrictor); measured below 2e-4 here.
    assert state.force("h") == pytest.approx(load, rel=1e-3)
    assert state.flow_supply == pytest.approx(flow, rel=1e-3)
    # 1e-9: conservation holds with the nonlinear feed.
    assert abs(state.mass_imbalance) < 1e-9 * state.flow_supply
    # The skin takes load and flow away from the bare bulk.
    bare = core.solve_static(dataclasses.replace(film, porous=BULK), [h, 0.0, 0.0])
    assert state.force("h") < bare.force("h")
    assert state.flow_supply < bare.flow_supply


def test_without_a_skin_the_restrictor_is_the_darcy_column_of_before():
    """knudsen_resistance = 0 is today's restrictor; a vanishing skin tends to it."""
    film = core.circular_pad(RADIUS, porous=BULK, ps=PS, pa=PA)
    darcy = core.solve_static(film, [5e-6, 0.0, 0.0])
    off = dataclasses.replace(BULK, knudsen_resistance=0.0)
    again = core.solve_static(dataclasses.replace(film, porous=off), [5e-6, 0.0, 0.0])
    # exact: the same code path
    assert again.force("h") == darcy.force("h")
    assert again.flow_supply == darcy.flow_supply
    assert off.free_flow(1e-3, PS, PA) == BULK.free_flow(1e-3, PS, PA)
    # A skin a thousand times thinner than the one above changes the result
    # by its share of the drop: measured 4e-5 in load and 2e-4 in flow.
    thin = dataclasses.replace(BULK, knudsen_resistance=2.0)
    near = core.solve_static(dataclasses.replace(film, porous=thin), [5e-6, 0.0, 0.0])
    assert near.force("h") == pytest.approx(darcy.force("h"), rel=1e-3)
    assert near.flow_supply == pytest.approx(darcy.flow_supply, rel=1e-3)
    assert near.force("h") < darcy.force("h")
    # A skin over part of the face only: a function of position, 0 elsewhere.
    half = dataclasses.replace(BULK, knudsen_resistance=lambda x: 2e3 * (x[0] > 0.0))
    part = core.solve_static(dataclasses.replace(film, porous=half), [5e-6, 0.0, 0.0])
    whole = core.solve_static(
        dataclasses.replace(film, porous=SKINNED), [5e-6, 0.0, 0.0]
    )
    assert whole.flow_supply < part.flow_supply < darcy.flow_supply


def test_a_vanishing_skin_tends_to_the_bulk_without_cancellation():
    """R_K from 1e-12 to 1e3: every pad solves, and the flux tends to the bulk's.

    A skin far more open than the bulk leaves p_i - p_f a difference of
    nearly equal pressures; the flux is then taken from the bulk side.
    """
    darcy = np.full(5, BULK.kappa / BULK.hp)
    p_film = np.linspace(PA, PS - 1e3, 5)
    dphi = GAS.phi(PS) - GAS.phi(p_film)
    film = core.circular_pad(RADIUS, porous=BULK, ps=PS, pa=PA)
    q = [5e-6, 0.0, 0.0]
    bare = core.solve_static(film, q)
    last_flux, last_flow = np.inf, np.inf
    for skin in 10.0 ** np.arange(3, -13, -1):
        porous = dataclasses.replace(BULK, knudsen_resistance=skin)
        flux, _ = porous.mass_flux(dphi, GAS.mu0, gas=GAS, p_supply=PS)
        err_flux = np.max(np.abs(flux / (darcy * dphi) - 1))
        state = core.solve_static(dataclasses.replace(film, porous=porous), q)
        err_flow = abs(state.flow_supply / bare.flow_supply - 1)
        # The skin's share of the drop is proportional to R_K: measured
        # 4.0e-4·R_K in the flux at the rim and 1.14e-4·R_K in the pad's flow
        # (3.5e-13 and 1.1e-13 at 1e-9, before rounding at 1e-12), against
        # 4e-4 and a failed solve for R_K <= 1e-5 when the flux came from
        # the skin side. 1e-14: rounding of the flux.
        assert err_flux <= 5e-4 * skin + 1e-14
        assert err_flow <= 1.5e-4 * skin + 1e-14
        assert err_flux <= last_flux and err_flow <= last_flow
        last_flux, last_flow = err_flux, err_flow


@pytest.mark.parametrize("skin", [1e-8, 2e3])
def test_feed_jacobian_matches_a_difference_of_the_residual(skin):
    from openairbearing.core.film import _Scaled

    porous = dataclasses.replace(BULK, knudsen_resistance=skin)
    film = core.circular_pad(RADIUS, porous=porous, ps=PS, pa=PA)
    q = [5e-6, 1e-4, 0.0]
    state = core.solve_static(film, q)
    sc, basis = _Scaled(film, q), film.basis
    P = state.p / PA * (1 + 0.05 * np.sin(np.arange(basis.N)))

    def residual(P):
        Pf = basis.interpolate(P)
        return sc.residual(Pf, sc.gas_fields(np.asarray(Pf)))

    Pf = basis.interpolate(P)
    J = sc.jacobian(Pf, sc.gas_fields(np.asarray(Pf)))
    v = np.random.default_rng(0).standard_normal(basis.N)
    eps = 1e-5
    fd = (residual(P + eps * v) - residual(P - eps * v)) / (2 * eps)
    # 1e-9: central difference at this step, measured 1.3e-11 at both R_K.
    assert np.linalg.norm(fd - J @ v) < 1e-9 * np.linalg.norm(J @ v)


def test_what_the_skin_is_not_implemented_for_is_refused():
    film = core.circular_pad(RADIUS, porous=SKINNED, ps=PS, pa=PA)
    q = [5e-6, 0.0, 0.0]
    # The volume model takes a skin, but not one that is zero over part of
    # the face, nor one on a film of several faces.
    half = dataclasses.replace(
        SKINNED, model="volume", knudsen_resistance=lambda x: 2e3 * (x[0] > 0.0)
    )
    with pytest.raises(NotImplementedError, match="zero over part of the face"):
        core.solve_static(dataclasses.replace(film, porous=half), q)
    bushing = core.thrust_bushing(
        20e-3, 19.98e-3, 20e-3, 40e-3, 10e-6, porous_journal=BULK, ps=PS
    )
    skinned = dataclasses.replace(
        bushing.porous, model="volume", knudsen_resistance=2e3
    )
    with pytest.raises(NotImplementedError, match="several faces"):
        core.solve_static(
            dataclasses.replace(bushing, porous=skinned), np.zeros(bushing.n_q)
        )
    with pytest.raises(ValueError, match="Knudsen skin"):
        reference.circular_pad(RADIUS, 5e-6, porous=SKINNED, ps=PS)
    both = dataclasses.replace(SKINNED, inertial_resistance=1e10)
    with pytest.raises(NotImplementedError, match="inertial"):
        both.free_flow(1e-3, PS, PA)
    with pytest.raises(NotImplementedError, match="restrictor option knudsen"):
        core.thrust_bushing(
            20e-3, 19.98e-3, 20e-3, 40e-3, 10e-6,
            porous_thrust=SKINNED, porous_journal=BULK, ps=PS,
        )  # fmt: skip
    with pytest.raises(ValueError, match="gas and the supply pressure"):
        SKINNED.mass_flux(1e6, GAS.mu0)
    varying = dataclasses.replace(BULK, knudsen_resistance=lambda x: 2e3 + 0 * x[0])
    with pytest.raises(ValueError, match="uniform Knudsen skin"):
        varying.free_flow(1e-3, PS, PA)
    # the workbench does not offer what the bushing refuses
    paths = [row["path"] for row in core.cases.describe("thrust_bushing")]
    assert "porous.knudsen_resistance" not in paths
    assert "porous_thrust.knudsen_resistance" not in paths
    assert "porous.knudsen_resistance" in [
        row["path"] for row in core.cases.describe("circular_pad")
    ]


def test_permeability_from_free_flow_with_a_skin():
    doc = {"kind": "circular_pad", "porous": {"knudsen_resistance": 2e3}}
    flow = study.free_flow(doc)["values"]["porous"]
    kappa = study.permeability(doc, "porous", flow)
    case = core.cases.case_from_dict(doc)
    # 1e-9: brentq on log10(kappa) to 1e-12.
    assert kappa == pytest.approx(case.porous.kappa, rel=1e-9)
    with pytest.raises(ValueError, match="Knudsen skin alone limits"):
        study.permeability(doc, "porous", 1e3 * flow)


# ---------------------------------------------------------------- volume model


def _volume(porous, **changes):
    return dataclasses.replace(porous, model="volume", **changes)


def _pad(porous):
    return core.circular_pad(RADIUS, porous=porous, ps=PS, pa=PA)


def _sleeve(porous):
    return core.journal(
        16e-3, 30e-3, 12e-6, porous=porous, ps=PS, pa=PA, n_circ=24, n_axial=8
    )


def _radial_skin(x):
    """A skin that doubles from the centre to the rim of the pad."""
    return 1e3 * (1.0 + np.hypot(x[0], x[1]) / RADIUS)


@pytest.mark.parametrize(
    "build, skin, rel",
    # The same equations once nothing moves along the face, the skin a
    # conductance between the face of the body and the film, so what is left
    # is the mesh. 1e-4 on the pad, as for the Darcy restrictor
    # (test_core_restrictor): measured below 3e-7 in load and 1e-5 in flow,
    # uniform or varying. 2e-4 on the sleeve, where the widening of the body
    # is integrated on the film mesh in the volume and in closed form in the
    # column: measured 8e-5 in flow (2e-5 in load), 6e-6 on a film mesh
    # twice as fine, not changed by a finer depth mesh; this bulk without a
    # skin differs by 3e-4 on the same mesh.
    [
        pytest.param(_pad, 2e3, 1e-4, marks=pytest.mark.slow),
        pytest.param(_pad, _radial_skin, 1e-4, marks=pytest.mark.slow),
        (_sleeve, 2e3, 2e-4),
    ],
    ids=["pad", "pad-varying", "sleeve"],
)
def test_volume_with_a_skin_is_the_column_model_without_flow_along_the_face(
    build, skin, rel
):
    """Whole back fed, rim sealed, no flow along the face: the column is exact."""
    porous = dataclasses.replace(BULK, knudsen_resistance=skin)
    film = build(porous)
    q = np.zeros(film.n_q)
    q[0] = 5e-6
    column = core.solve_static(film, q)
    volume = core.solve_static(build(_volume(porous, inplane_ratio=1e-9)), q)
    assert volume.wrench == pytest.approx(column.wrench, rel=rel, abs=1e-6)
    assert volume.flow_supply == pytest.approx(column.flow_supply, rel=rel)
    # 1e-9: conservation, with the skin between the body and the film.
    assert abs(volume.mass_imbalance) < 1e-9
    # the skin carries a good share of the drop
    bare = core.solve_static(build(_volume(BULK, inplane_ratio=1e-9)), q)
    assert volume.flow_supply < 0.9 * bare.flow_supply


def test_a_vanishing_skin_in_the_volume_tends_to_the_bulk_without_cancellation():
    """R_K from 1e3 to 1e-12 in the volume model: every pad solves at rounding.

    The face of the body has the drop across the skin as unknown, scaled to
    the bulk's where the skin conducts more (RestrictorVolume), so that the
    skin flux is not a large conductance times a difference of nearly equal
    pressures. With P_i as unknown the imbalance was 9.6e-6 at R_K = 1e-9
    and the solve failed at 1e-12.
    """
    bulk = _volume(core.Porous(kappa=1.5e-15, hp=4e-3))

    def pad(porous):
        return core.circular_pad(18.5e-3, porous=porous, ps=0.5e6, pa=PA, nrefs=3)

    q = [5e-6, 0.0, 0.0]
    bare = core.solve_static(pad(bulk), q)
    for skin in 10.0 ** np.arange(3, -13, -1):
        state = core.solve_static(
            pad(dataclasses.replace(bulk, knudsen_resistance=skin)), q
        )
        # The skin's share of the drop: measured 1.155e-5·R_K in flow, down
        # to the rounding of the flow, at most 1.2e-14 below R_K = 1e-8.
        assert abs(state.flow_supply / bare.flow_supply - 1) <= 1.2e-5 * skin + 3e-14
        # 1e-12: rounding; measured 1.5e-13 to 2.5e-13, 1.8e-13 with no skin.
        assert abs(state.mass_imbalance) < 1e-12


@pytest.mark.parametrize("nrefs", [3, pytest.param(4, marks=pytest.mark.slow)])
def test_a_vanishing_skin_with_a_face_seal_tends_to_the_volume_without_one(nrefs):
    """The skin joins body and film node by node, as the face is shared without it.

    Taken per quadrature point instead, the seal edge moved: at R_K = 1e-9
    the flow was 27 % (nrefs 3) and 12 % (nrefs 4) above the pad without a
    skin.
    """

    def seal(x):
        return np.hypot(x[0], x[1]) > RADIUS - 3e-3

    bulk = _volume(BULK, face_seal=seal)

    def pad(porous):
        return core.circular_pad(RADIUS, porous=porous, ps=PS, pa=PA, nrefs=nrefs)

    q = [5e-6, 0.0, 0.0]
    bare = core.solve_static(pad(bulk), q)
    near = core.solve_static(pad(dataclasses.replace(bulk, knudsen_resistance=1e-9)), q)
    # 1e-10: the Newton stopping test (tol 1e-10); measured at most 1.6e-12
    # in flow and 1.3e-11 in load (nrefs 4). The skin's own share is
    # 1.6e-4 to 2.5e-4 of the flow per unit of R_K, 4e-13 here.
    assert near.flow_supply == pytest.approx(bare.flow_supply, rel=1e-10)
    assert near.force("h") == pytest.approx(bare.force("h"), rel=1e-10)


def test_drop_scale_next_to_a_solid_part_takes_the_permeable_element():
    """A face node where kappa is 0 but an element around it is permeable.

    With kappa at the node alone its bulk conductance was 0 and its scale
    1 beside a skin far more open: 28 of 456 face nodes of this pad.
    """

    def kappa(x):
        return np.where(np.hypot(x[0], x[1]) < 6e-3, 0.0, BULK.kappa)

    porous = _volume(BULK, kappa=kappa, knudsen_resistance=1e-9)
    film = core.circular_pad(RADIUS, porous=porous, ps=PS, pa=PA, nrefs=3)
    vol = core.solve_static(film, [5e-6, 0.0, 0.0]).restrictor
    b = BULK.kappa / BULK.hp * GAS.dphi_dp(PS)
    # 1e-12: rounding; every node beside a permeable element takes b/c.
    assert vol.drop_scale == pytest.approx(
        b / (knudsen_coefficient(GAS) / 1e-9), rel=1e-12
    )


@pytest.mark.parametrize("skin", [1e-10, pytest.param(2e3, marks=pytest.mark.slow)])
def test_volume_jacobian_with_a_skin_matches_a_difference_of_the_residual(skin):
    from openairbearing.core.film import _Scaled

    film = _pad(_volume(BULK, knudsen_resistance=skin))
    q = [5e-6, 1e-4, 0.0]
    vol = core.solve_static(film, q).restrictor
    sc, basis = _Scaled(film, q), film.basis
    X = vol.X * (1 + 0.03 * np.cos(np.arange(vol.X.size)))

    def residual(X):
        Pf = basis.interpolate(X[vol.film_index])
        r = vol.flow(X, sc)
        r[vol.film_index] += sc.residual(
            Pf, sc.gas_fields(np.asarray(Pf)), with_feed=False
        )
        return r

    Pf = basis.interpolate(X[vol.film_index])
    film_J = sc.jacobian(Pf, sc.gas_fields(np.asarray(Pf)), with_feed=False)
    J = (vol.flow_jacobian(X, sc) + vol.embed(film_J)).tocsr()
    v = np.random.default_rng(0).standard_normal(X.size)
    eps = 1e-5
    fd = (residual(X + eps * v) - residual(X - eps * v)) / (2 * eps)
    # 1e-9: central difference at this step, measured 1.1e-10 and 8.6e-11.
    assert np.linalg.norm(fd - J @ v) < 1e-9 * np.linalg.norm(J @ v)


@pytest.mark.slow
def test_volume_without_a_skin_is_the_volume_of_before():
    """knudsen_resistance = 0 is the volume model as it was; a thin skin tends to it."""
    q = [5e-6, 0.0, 0.0]
    bare = core.solve_static(_pad(_volume(BULK)), q)
    # exact: the same code path, for 0 and for a function that is 0
    for off in (0.0, lambda x: 0.0 * x[0]):
        again = core.solve_static(_pad(_volume(BULK, knudsen_resistance=off)), q)
        assert np.array_equal(again.p, bare.p)
        assert again.flow_supply == bare.flow_supply
    # A skin a thousand times thinner than SKINNED changes the result by its
    # share of the drop: measured 2e-5 in load and 5e-4 in flow.
    near = core.solve_static(_pad(_volume(BULK, knudsen_resistance=2.0)), q)
    assert near.force("h") == pytest.approx(bare.force("h"), rel=1e-3)
    assert near.flow_supply == pytest.approx(bare.flow_supply, rel=1e-3)
    assert near.flow_supply < bare.flow_supply


@pytest.mark.slow
def test_volume_with_a_skin_on_a_thin_restrictor_and_in_free_flow():
    """Isotropic and thin against the face, and venting freely through a wide gap."""
    thin = dataclasses.replace(SKINNED, hp=1e-3, kappa=SKINNED.kappa / 4.0)
    bare = dataclasses.replace(thin, knudsen_resistance=0.0)

    def solve(porous, h=5e-6):
        return core.solve_static(_pad(porous), [h, 0.0, 0.0])

    # Flow along the face near the sealed rim is what the column model
    # leaves out. A skin, which takes part of the drop at the face, makes
    # that flow smaller: the volume is nearer the column with the skin than
    # without. Measured 3.0e-3 (load) and 2.3e-2 (flow) with the skin,
    # 5.3e-3 and 4.4e-2 without.
    differences = []
    for porous in (thin, bare):
        column, volume = solve(porous), solve(_volume(porous))
        differences.append(
            np.abs(
                [
                    volume.force("h") / column.force("h") - 1.0,
                    volume.flow_supply / column.flow_supply - 1.0,
                ]
            )
        )
    with_skin, without = differences
    assert np.all(with_skin < without)
    # 1e-2 in load, 5e-2 in flow: the column/volume difference of this pad
    # with the skin, measured above, with room for the mesh.
    assert with_skin[0] < 1e-2 and with_skin[1] < 5e-2

    # Through a gap of 2 mm the film is all at ambient pressure and the
    # volume vents as the bare restrictor does in free flow, skin included.
    wide = solve(_volume(thin), h=2e-3)
    # 1e-4: the area of the polygonal disc against pi·R² and what film
    # pressure is left at this gap; measured 4e-6 (6e-7 against the free
    # flow over the mesh, core.free_flow).
    assert wide.flow_normal == pytest.approx(
        thin.free_flow(np.pi * RADIUS**2, PS, PA), rel=1e-4
    )
