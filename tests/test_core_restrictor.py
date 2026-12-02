"""Restrictor and film options beyond plain Darcy flow through a flat slab.

Each tolerance is stated next to its assertion with the reason for it.
"""

import dataclasses

import numpy as np
import pytest

from openairbearing import core, study
from openairbearing.core import geometry, reference, restrictor

PS, PA = 0.5e6, 101325.0
RADIUS = 18.5e-3
PLAIN = core.Porous(kappa=1.5e-15, hp=4e-3)


def _pad(porous, h=4e-6):
    film = core.circular_pad(RADIUS, porous=porous, ps=PS)
    return core.solve_static(film, [h, 0.0, 0.0])


@pytest.mark.slow
def test_equivalent_clearance_is_a_thicker_film_and_nothing_else():
    """A pad at 4 µm with 2 µm of equivalent clearance flows like one at 6 µm."""
    cleared = core.Porous(kappa=1.5e-15, hp=4e-3, equivalent_clearance=2e-6)
    with_clearance, at_six = _pad(cleared, 4e-6), _pad(PLAIN, 6e-6)
    # 1e-9: the same equations on the same mesh.
    assert with_clearance.force("h") == pytest.approx(at_six.force("h"), rel=1e-9)
    assert with_clearance.flow_supply == pytest.approx(at_six.flow_supply, rel=1e-9)
    assert with_clearance.h_min == pytest.approx(4e-6)  # the gap itself is reported
    # The closed form uses the same thicker film.
    exact = reference.circular_pad(RADIUS, 4e-6, porous=cleared, ps=PS)
    assert exact.load == reference.circular_pad(RADIUS, 6e-6, porous=PLAIN, ps=PS).load


@pytest.mark.slow
def test_beavers_joseph_slip_depends_on_the_gap_and_matches_the_closed_form():
    slipping = core.Porous(kappa=1.5e-15, hp=4e-3, slip_coefficient=0.1)
    # sigma = h / sqrt(kappa); the factor falls as the gap opens.
    small, large = slipping.slip_factor(2e-6)[0], slipping.slip_factor(20e-6)[0]
    sigma = 2e-6 / np.sqrt(1.5e-15)
    assert small == pytest.approx(3 * (sigma + 0.2) / (sigma * (1 + 0.1 * sigma)))
    assert small > large > 0.0
    # its slope with the gap, against a finite difference
    psi, dpsi = slipping.slip_factor(np.array([5e-6]))
    numeric = (slipping.slip_factor(5e-6 + 1e-10)[0] - psi[0]) / 1e-10
    assert dpsi[0] == pytest.approx(numeric, rel=1e-4)

    state = _pad(slipping)
    exact = reference.circular_pad(RADIUS, 4e-6, porous=slipping, ps=PS)
    # 1e-3: mesh error of the default disc.
    assert state.force("h") == pytest.approx(exact.load, rel=1e-3)
    assert state.flow_supply == pytest.approx(exact.flow_supply, rel=1e-3)
    assert state.force("h") < _pad(PLAIN).force("h")  # slip lets the film drain
    # A constant slip factor of the same size gives the same film.
    constant = core.Porous(kappa=1.5e-15, hp=4e-3, slip=slipping.slip_factor(4e-6)[0])
    assert _pad(constant).force("h") == pytest.approx(state.force("h"), rel=1e-9)


def test_inertial_restrictor_flow_satisfies_the_forchheimer_column():
    """-rho dp/dz = mu m/kappa + beta m², integrated across the thickness."""
    gas = core.AIR
    # Kwan's fine alumina layer: viscous 2.43e-16 m², inertial 3.64e-13 m.
    porous = core.Porous(kappa=2.43e-16, hp=0.5e-3, inertial_resistance=1 / 3.64e-13)
    ps = 6e5
    flux, slope = porous.mass_flux(gas.phi(ps) - gas.phi(PA), gas.mu0)
    driving = (ps**2 - PA**2) / (2 * gas.R * gas.T)  # integral of rho dp
    resisting = gas.mu0 * flux / porous.kappa + porous.inertial_resistance * flux**2
    # 1e-12: the flux is the root of this quadratic.
    assert resisting * porous.hp == pytest.approx(driving, rel=1e-12)
    darcy = porous.kappa / porous.hp * (gas.phi(ps) - gas.phi(PA))
    assert 0.3 * darcy < flux < 0.7 * darcy  # inertia matters for this layer
    step = (porous.mass_flux(gas.phi(ps) - gas.phi(PA) + 1.0, gas.mu0)[0] - flux) / 1.0
    assert slope == pytest.approx(step, rel=1e-3)
    area = np.pi * 0.02**2
    assert porous.free_flow(area, ps) == pytest.approx(flux * area / gas.rho(PA))

    film = core.circular_pad(20e-3, porous=porous, ps=ps)
    state = core.solve_static(film, [8e-6, 0.0, 0.0])
    plain = core.Porous(kappa=2.43e-16, hp=0.5e-3)
    without = core.solve_static(
        core.circular_pad(20e-3, porous=plain, ps=ps), [8e-6, 0.0, 0.0]
    )
    # 1e-9: conservation holds with the nonlinear feed too.
    assert abs(state.mass_imbalance) < 1e-9
    assert state.flow_supply < without.flow_supply
    assert state.force("h") < without.force("h")
    # A weak inertial term changes nothing measurable.
    weak = core.Porous(kappa=2.43e-16, hp=0.5e-3, inertial_resistance=1.0)
    nearly = core.solve_static(
        core.circular_pad(20e-3, porous=weak, ps=ps), [8e-6, 0.0, 0.0]
    )
    assert nearly.force("h") == pytest.approx(without.force("h"), rel=1e-6)
    # What is not derived is refused, not approximated silently.
    with pytest.raises(ValueError, match="Darcy flow only"):
        reference.circular_pad(20e-3, 8e-6, porous=porous, ps=ps)


def test_curved_wall_of_a_journal_sleeve():
    """Resistance of a cylindrical shell per unit of film area."""
    porous = core.Porous(kappa=2.32e-15, hp=6.4e-3)
    radius = 25.5e-3
    outside = geometry._curved_wall(porous, radius, "outside")
    inside = geometry._curved_wall(porous, radius, "inside")
    # Thickness and permeability stay the material's; only the curvature is added.
    assert outside.hp == inside.hp == porous.hp and outside.kappa == porous.kappa
    assert outside.curvature == pytest.approx(1 / radius) == -inside.curvature
    # Darcy resistance: radius·ln(r_outer/r_inner), per unit of film area.
    assert outside.equivalent_thickness() == pytest.approx(
        radius * np.log((radius + 6.4e-3) / radius)
    )
    assert inside.equivalent_thickness() == pytest.approx(
        radius * np.log(radius / (radius - 6.4e-3))
    )
    # a sleeve outside spreads the flow, one inside squeezes it
    assert outside.equivalent_thickness() < porous.hp < inside.equivalent_thickness()
    assert geometry._curved_wall(porous, radius, "flat") is porous
    # Inertial resistance: the flux per film area falls as radius/r, so the
    # v² term integrates to hp·radius/r_outer.
    heavy = core.Porous(kappa=2.32e-15, hp=6.4e-3, inertial_resistance=1e12)
    gas, dphi = core.AIR, core.AIR.phi(4e5) - core.AIR.phi(101325.0)
    flux, _ = heavy.curved(radius, "outside").mass_flux(dphi, gas.mu0)
    viscous = gas.mu0 * flux / heavy.kappa * radius * np.log((radius + 6.4e-3) / radius)
    inertial = heavy.inertial_resistance * flux**2 * 6.4e-3 * radius / (radius + 6.4e-3)
    # 1e-12: the flux is the root of this balance.
    assert viscous + inertial == pytest.approx(gas.mu0 * dphi, rel=1e-12)

    kwargs = dict(porous=porous, ps=4e5)
    flat = core.solve_static(
        core.journal(radius, 51e-3, 14e-6, wall="flat", **kwargs), np.zeros(4)
    )
    # A sleeve around the shaft is what a journal is unless told otherwise.
    default = core.solve_static(
        core.journal(radius, 51e-3, 14e-6, **kwargs), np.zeros(4)
    )
    sleeve = core.solve_static(
        core.journal(radius, 51e-3, 14e-6, wall="outside", **kwargs), np.zeros(4)
    )
    assert 1.05 < sleeve.flow_supply / flat.flow_supply < 1.12
    assert default.flow_supply == sleeve.flow_supply
    with pytest.raises(ValueError, match="wall must be one of"):
        core.journal(radius, 51e-3, 14e-6, wall="round", **kwargs)
    # A thin wall on a large radius is flat.
    thin = geometry._curved_wall(core.Porous(kappa=1e-15, hp=1e-4), 1.0, "outside")
    assert thin.equivalent_thickness() == pytest.approx(1e-4, rel=1e-4)
    # The form a user fills in does not show the curvature: the geometry sets it.
    assert "porous.curvature" not in [
        row["path"] for row in core.cases.describe("journal")
    ]


def test_supply_flow_is_reported_per_face_of_a_thrust_bushing():
    film = core.cases.ThrustBushing(n_theta=24, n_journal=24, n_thrust=14).film()
    state = core.solve_static(film, np.zeros(6))
    assert set(state.flow_regions) == {"thrust", "journal"}
    # 1e-12: the two faces cover the film exactly once.
    assert sum(state.flow_regions.values()) == pytest.approx(
        state.flow_supply, rel=1e-12
    )
    assert state.flow_regions["journal"] > state.flow_regions["thrust"] > 0.0
    result = study.run(
        {"cases": [{"name": "b", "case": {"kind": "thrust_bushing", "n_theta": 24}}]}
    )
    out = result["cases"][0]["outputs"]
    assert out["flow_supply.journal"]["unit"] == "kg/s"
    assert _pad(PLAIN).flow_regions == {}  # a plain pad has no named faces


def test_closed_forms_take_an_array_of_film_thicknesses():
    gaps = np.linspace(2e-6, 15e-6, 30)
    kwargs = dict(porous=PLAIN, ps=PS)
    many = reference.circular_pad(RADIUS, gaps, **kwargs)
    one_by_one = [reference.circular_pad(RADIUS, h, **kwargs) for h in gaps]
    np.testing.assert_allclose(many.load, [f.load for f in one_by_one], rtol=1e-12)
    np.testing.assert_allclose(
        many.flow_supply, [f.flow_supply for f in one_by_one], rtol=1e-12
    )
    assert many.p.shape == (30, many.x.size)
    ring = reference.annular_pad(10e-3, 25e-3, gaps, p_inner=2e5, **kwargs)
    assert ring.load[5] == pytest.approx(
        reference.annular_pad(10e-3, 25e-3, gaps[5], p_inner=2e5, **kwargs).load
    )
    band = reference.strip(40e-3, gaps, **kwargs)
    assert band.load.shape == (30,)
    k = reference.stiffness(reference.circular_pad, gaps, RADIUS, **kwargs)
    assert k[7] == pytest.approx(
        reference.stiffness(reference.circular_pad, gaps[7], RADIUS, **kwargs)
    )
    with pytest.raises(ValueError, match="must be positive"):
        reference.circular_pad(RADIUS, 0.0, **kwargs)


# ---------------------------------------------------------------- volume model


def _volume(porous, **changes):
    return dataclasses.replace(porous, model="volume", **changes)


@pytest.mark.parametrize(
    "build",
    [
        lambda porous: core.circular_pad(RADIUS, porous=porous, ps=PS, nrefs=3),
        # a thick sleeve around a shaft: the body widens away from the film
        lambda porous: core.journal(
            16e-3, 30e-3, 12e-6, porous=porous, ps=PS, n_circ=24, n_axial=8
        ),
    ],
    ids=["pad", "sleeve"],
)
def test_volume_without_flow_along_the_face_is_the_column_model(build):
    layered = dataclasses.replace(
        PLAIN, layer_flow_reduction=0.4, layer_thickness=80e-6
    )
    film = build(layered)
    q = np.zeros(film.n_q)
    q[0] = 5e-6
    column = core.solve_static(film, q)
    volume = core.solve_static(build(_volume(layered, inplane_ratio=1e-9)), q)
    # 1e-4: the two are the same equations once nothing moves along the face;
    # measured 4e-5 (pad) and 3e-5 (sleeve, where the widening of the body is
    # integrated numerically in the volume and in closed form in the column).
    assert volume.wrench == pytest.approx(column.wrench, rel=1e-4, abs=1e-6)
    assert volume.flow_supply == pytest.approx(column.flow_supply, rel=1e-4)
    assert abs(volume.mass_imbalance) < 1e-9


def test_volume_adds_flow_along_the_face_and_needs_it_for_a_partial_feed():
    q = [5e-6, 0.0, 0.0]

    def solve(porous):
        return core.solve_static(
            core.circular_pad(RADIUS, porous=porous, ps=PS, nrefs=3), q
        )

    column, volume = solve(PLAIN), solve(_volume(PLAIN))
    # Gas can now also reach the rim of the film through the body: more flow,
    # less pressure under the face.
    assert volume.flow_supply > 1.02 * column.flow_supply
    assert volume.force("h") < 0.99 * column.force("h")
    assert abs(volume.mass_imbalance) < 1e-9
    # more so the easier the body lets gas move along the face
    easy = solve(_volume(PLAIN, inplane_ratio=5.0))
    assert easy.flow_supply > volume.flow_supply and easy.force("h") < volume.force("h")

    # An open rim leaks supply air past the film, and says how much. The fed
    # part of the back stops short of it (otherwise refused, see below).
    def inner(x):
        return np.hypot(x[0], x[1]) < RADIUS - 2e-3

    fed_inside = solve(_volume(PLAIN, feed_area=inner))
    leaky = solve(_volume(PLAIN, rim_open=True, feed_area=inner))
    assert leaky.flow_out["restrictor_rim"] > 0.0
    assert leaky.flow_supply > fed_inside.flow_supply
    assert abs(leaky.mass_imbalance) < 1e-9
    assert "restrictor_rim" not in volume.flow_out
    # The whole back fed (the default) always meets an open rim: the error
    # says so and what to give instead.
    with pytest.raises(ValueError, match="stop short of the rim") as refused:
        solve(_volume(PLAIN, rim_open=True))
    assert "the whole back is fed" in str(refused.value)
    assert "feed_area" in str(refused.value) and "margin" in str(refused.value)
    # A feed that reaches the rim says the same without that remark.
    with pytest.raises(ValueError, match="stop short of the rim") as refused:
        solve(_volume(PLAIN, rim_open=True, feed_area=lambda x: x[0] > -1.0))
    assert "the whole back is fed" not in str(refused.value)
    # The form says what the option needs before it is tried.
    rows = {row["path"]: row for row in core.cases.describe("circular_pad")}
    assert "sealed margin" in rows["porous.rim_open"]["help"]
    assert "ambient" not in rows["porous.rim_open"]["label"]

    def ring(x):
        r = np.hypot(x[0], x[1])
        return (r > 8e-3) & (r < 12e-3)

    # Fed through a ring on the back only: the rest of the face still gets gas.
    fed = solve(_volume(PLAIN, feed_area=ring))
    assert 0.3 * volume.flow_supply < fed.flow_supply < 0.8 * volume.flow_supply
    assert 0.5 * volume.force("h") < fed.force("h") < volume.force("h")
    assert abs(fed.mass_imbalance) < 1e-9
    centre = np.argmin(np.hypot(*fed.film.basis.doflocs))
    assert fed.p[centre] > 0.5 * PS  # pressure spreads under the unfed centre
    # The column model has no way to do that, and says so.
    with pytest.raises(ValueError, match="needs the volume model"):
        solve(dataclasses.replace(PLAIN, feed_area=ring))
    with pytest.raises(ValueError, match="does not cover any part"):
        solve(_volume(PLAIN, feed_area=lambda x: x[0] > 1.0))


def test_volume_handles_a_partly_sealed_face_and_refuses_what_it_cannot_do():
    def half(x):  # permeable on one half of the face only
        return np.where(x[0] > 0.0, 1.5e-15, 0.0)

    q = [5e-6, 0.0, 0.0]
    sealed = dataclasses.replace(PLAIN, kappa=half)
    column = core.solve_static(core.circular_pad(RADIUS, porous=sealed, ps=PS), q)
    volume = core.solve_static(
        core.circular_pad(RADIUS, porous=_volume(sealed, inplane_ratio=1e-9), ps=PS), q
    )
    # 1 %: the edge of the sealed half runs through elements in both models.
    assert volume.force("h") == pytest.approx(column.force("h"), rel=0.01)
    assert volume.force("ry") != 0.0  # the load is off centre

    heavy = _volume(PLAIN, inertial_resistance=1e12)
    with pytest.raises(NotImplementedError, match="Inertial"):
        core.solve_static(core.circular_pad(RADIUS, porous=heavy, ps=PS), q)
    tapered = _volume(PLAIN, hp=lambda x: 4e-3 - 1e-3 * np.hypot(x[0], x[1]) / RADIUS)
    with pytest.raises(NotImplementedError, match="uniform restrictor thickness"):
        core.solve_static(core.circular_pad(RADIUS, porous=tapered, ps=PS), q)
    odd = dataclasses.replace(PLAIN, model="3d")
    with pytest.raises(ValueError, match="Restrictor model"):
        core.solve_static(core.circular_pad(RADIUS, porous=odd, ps=PS), q)


@pytest.mark.slow
def test_open_rim_is_open_only_at_real_edges_of_the_film():
    def solve(feed, **slab):
        # fed over the back except a 2 mm margin along the open sides
        porous = _volume(PLAIN, rim_open=True, feed_area=feed)
        film = core.rectangular_pad(
            40e-3, 40e-3, porous=porous, ps=PS, nx=20, ny=20, **slab
        )
        return core.solve_static(film, [6e-6, 0.0, 0.0])

    whole = solve(lambda x: (np.abs(x[0]) < 18e-3) & (np.abs(x[1]) < 18e-3))
    # A slice of a long pad: its other two edges are symmetry lines, of the
    # film and of the body behind it alike, so it is fed right up to them.
    strip = solve(lambda x: np.abs(x[0]) < 18e-3, open_edges=("left", "right"))
    assert abs(strip.mass_imbalance) < 1e-9
    # It leaks through its two open sides only. Fed length along open sides:
    # 2 x 40 mm against 4 x 36 mm for the whole pad, a ratio of 0.56, with
    # the corners of the whole pad leaking a little less (measured 0.60). With
    # the symmetry lines wrongly open it leaked more than the whole pad.
    ratio = strip.flow_out["restrictor_rim"] / whole.flow_out["restrictor_rim"]
    assert 0.5 < ratio < 0.7


@pytest.mark.slow
def test_a_sealed_face_keeps_the_body_behind_it():
    def centre(x):
        return np.hypot(x[0], x[1]) < 9e-3

    def solid(x):  # the other way to block it: no permeability at all there
        return np.where(centre(x), 0.0, 1.5e-15)

    q = [6e-6, 0.0, 0.0]

    def solve(porous):
        return core.solve_static(
            core.circular_pad(RADIUS, porous=porous, ps=PS, nrefs=3, rings=(9e-3,)), q
        )

    sealed = dataclasses.replace(PLAIN, face_seal=centre)
    blocked = dataclasses.replace(PLAIN, kappa=solid)
    # In the column model nothing reaches the film there either way.
    assert solve(sealed).force("h") == pytest.approx(solve(blocked).force("h"))
    # The volume without flow along the face is that column model. 1 %: a
    # circle of mesh nodes is on the edge of the seal (rings), so the two
    # end at the same place. Measured 0.5 %; 1.9 % without that circle.
    thin = solve(_volume(sealed, inplane_ratio=1e-9))
    assert thin.force("h") == pytest.approx(solve(sealed).force("h"), rel=0.01)
    # With it, the body behind the seal carries gas to the open face, which a
    # solid block there cannot: more flow and more load.
    behind, block = solve(_volume(sealed)), solve(_volume(blocked))
    assert abs(behind.mass_imbalance) < 1e-9 and abs(block.mass_imbalance) < 1e-9
    assert behind.flow_supply > 1.02 * block.flow_supply
    assert behind.force("h") > 1.03 * block.force("h")


def test_spherical_seat_curves_in_both_directions():
    radius, hp = 25e-3, 5e-3
    porous = core.Porous(kappa=2e-15, hp=hp, inertial_resistance=1e12)
    seat = porous.curved(radius, "outside", spherical=True)
    sleeve = porous.curved(radius, "outside")
    # Area grows as (r/radius)², so the path is radius·hp/(radius + hp).
    assert seat.equivalent_thickness() == pytest.approx(radius * hp / (radius + hp))
    assert seat.equivalent_thickness() < sleeve.equivalent_thickness() < hp
    assert seat.area_factor(hp) == pytest.approx(((radius + hp) / radius) ** 2)
    # Inertial term: the integral of (radius/r)⁴ over the thickness.
    r = np.linspace(radius, radius + hp, 20001)
    assert seat._inertial_length(hp) == pytest.approx(
        np.trapezoid((radius / r) ** 4, r), rel=1e-8
    )

    # The spherical bearing uses it, and its volume model without flow along
    # the face is its column model.
    case = core.cases.SphericalBearing(n_theta=24)
    film = case.film()
    assert film.porous.spherical and film.porous.curvature == pytest.approx(
        1.0 / case.radius
    )
    q = np.array([0.0, 0.0, 2e-6])
    column = core.solve_static(film, q)
    thin = dataclasses.replace(film, porous=_volume(film.porous, inplane_ratio=1e-9))
    volume = core.solve_static(thin, q)
    # 1e-3: the area factor is integrated numerically in the volume.
    assert volume.wrench == pytest.approx(column.wrench, rel=1e-3, abs=1e-6)
    assert volume.flow_supply == pytest.approx(column.flow_supply, rel=1e-3)
    flat = dataclasses.replace(case, wall="flat").film()
    assert core.solve_static(flat, q).flow_supply < column.flow_supply


@pytest.mark.slow
def test_flow_past_an_open_rim_converges_with_a_sealed_margin():
    """With the feed stopping short of the open rim the flow it leaks has a
    limit as the mesh through the depth is refined; a feed up to the rim is
    refused, because there it has none."""
    from openairbearing.core import restrictor

    def leak(back):
        porous = _volume(
            PLAIN, rim_open=True,
            feed_area=lambda x: np.hypot(x[0], x[1]) < RADIUS - 1e-3,
        )  # fmt: skip
        film = core.circular_pad(RADIUS, porous=porous, ps=PS, nrefs=4)
        defaults = restrictor.depth_edges.__defaults__
        restrictor.depth_edges.__defaults__ = (defaults[0], defaults[1], back)
        try:
            return core.solve_static(film, [6e-6, 0.0, 0.0]).flow_supply
        finally:
            restrictor.depth_edges.__defaults__ = defaults

    coarse, fine = leak(300e-6), leak(30e-6)
    # 1 %: measured 0.4 % between a back element of 300 and of 30 µm; with
    # the feed up to the rim the flow grew by 40 % over the same range.
    assert fine == pytest.approx(coarse, rel=0.01)


def test_open_rim_is_at_the_pressure_of_the_film_edge_above_it():
    """Ambient under an ambient edge, the bore pressure under a bore that is
    a chamber: the side of the body is exposed to the gas outside that edge."""
    bore = 2e5

    def band(x):
        r = np.hypot(x[0], x[1])
        return (r > 13e-3) & (r < 22e-3)

    def solve(**options):
        film = core.annular_pad(
            10e-3, 25e-3, porous=_volume(PLAIN, feed_area=band, **options),
            ps=PS, p_inner=bore, n_circ=24, n_radial=8,
        )  # fmt: skip
        return film, core.solve_static(film, [6e-6, 0.0, 0.0])

    film, state = solve(rim_open=True)
    vol = state.restrictor
    assert set(np.unique(vol.rim_pressure)) == {PA, bore}
    # every rim node lies under the film edge whose pressure it has
    n = film.basis.N
    for name, (dofs, pressure) in film.boundaries.items():
        under = np.isin(vol.rim % n, dofs)
        assert under.any() and np.all(vol.rim_pressure[under] == pressure), name
    # The pore pressure next to the open side is the edge pressure, so the
    # leak through it is finite, positive and accounted for.
    sealed = solve()[1]
    assert state.flow_out["restrictor_rim"] > 0.0
    assert state.flow_supply > sealed.flow_supply
    assert abs(state.mass_imbalance) < 1e-9  # the solve is converged


@pytest.mark.filterwarnings("error")
def test_surface_layer_over_a_face_that_is_partly_solid_or_sealed_is_defined():
    """Where nothing passes the layer has no permeability: 0, not inf - inf."""
    layer = {"layer_flow_reduction": 0.4, "layer_thickness": 30e-6}
    whole = dataclasses.replace(PLAIN, **layer)
    solid = dataclasses.replace(whole, kappa=lambda x: PLAIN.kappa * (x[0] > 0.0))
    seal = dataclasses.replace(whole, face_seal=lambda x: x[0] <= 0.0)
    x = np.array([[-5e-3, 0.0, 5e-3, 10e-3], [1e-3, 2e-3, 0.0, -3e-3]])
    open_part = x[0] > 0.0
    uniform = restrictor.restrictor_layers(whole, x)
    for porous in (solid, seal):
        layers = restrictor.restrictor_layers(porous, x)
        for part, full in zip(layers, uniform, strict=True):
            assert np.all(np.isfinite(part.kappa))
            assert np.all(part.kappa[~open_part] == 0.0)
            # 1e-12: the same formula as for a uniform restrictor
            assert part.kappa[open_part] == pytest.approx(
                full.kappa[open_part], rel=1e-12
            )
    # The formula itself, where it was always defined: the two layers in
    # series are the restrictor as a whole (1e-12: rounding of four terms).
    top, bulk = uniform
    series = top.thickness / top.kappa + bulk.thickness / bulk.kappa
    assert series == pytest.approx(PLAIN.hp / PLAIN.kappa, rel=1e-12)
    assert bulk.kappa == pytest.approx(PLAIN.kappa / 0.6, rel=1e-12)
