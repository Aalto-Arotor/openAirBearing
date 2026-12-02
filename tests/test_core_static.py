"""Static film solver against closed forms and basic physics.

Each tolerance is stated next to its assertion with the reason for it.
"""

from dataclasses import replace

import numpy as np
import pytest
from scipy.special import i0, k0

from openairbearing import core

PA = 101325.0
PS = 0.5e6
POROUS = core.Porous(kappa=1.5e-15, hp=4e-3)
MU = core.AIR.mu0


def _feed_number(h, porous=POROUS):
    """m in eta'' + eta'/r = m² eta, with eta = ps² - p²."""
    return np.sqrt(12.0 * porous.kappa / (porous.hp * h**3))


def _free_flow(eta_integral, porous=POROUS):
    """Free-air volume flow from the area integral of eta."""
    return porous.kappa / (2.0 * MU * porous.hp * PA) * eta_integral


def test_circular_pad_matches_bessel_solution():
    """Axisymmetric porous disc: eta = (ps² - pa²) I0(m r) / I0(m R)."""
    R, h = 18.5e-3, 5e-6
    m = _feed_number(h)
    r = np.linspace(0.0, R, 20001)
    eta = (PS**2 - PA**2) * i0(m * r) / i0(m * R)
    W = np.trapezoid((np.sqrt(PS**2 - eta) - PA) * 2 * np.pi * r, r)
    Q = _free_flow(np.trapezoid(eta * 2 * np.pi * r, r))

    state = core.solve_static(core.circular_pad(R, porous=POROUS, ps=PS), [h, 0.0, 0.0])

    # 1e-3: measured error at the default mesh is 2.5e-4 in load and 5e-5 in flow.
    assert state.force("h") == pytest.approx(W, rel=1e-3)
    assert state.flow_normal == pytest.approx(Q, rel=1e-3)


def test_annular_pad_matches_bessel_solution():
    """Porous annulus with a pressurised bore: eta = A I0(m r) + B K0(m r)."""
    a, b, h, p_inner = 10e-3, 25e-3, 6e-6, 0.2e6
    m = _feed_number(h)
    M = np.array([[i0(m * a), k0(m * a)], [i0(m * b), k0(m * b)]])
    A, B = np.linalg.solve(M, [PS**2 - p_inner**2, PS**2 - PA**2])
    r = np.linspace(a, b, 20001)
    eta = A * i0(m * r) + B * k0(m * r)
    W = np.trapezoid((np.sqrt(PS**2 - eta) - PA) * 2 * np.pi * r, r)
    Q = _free_flow(np.trapezoid(eta * 2 * np.pi * r, r))

    film = core.annular_pad(a, b, porous=POROUS, ps=PS, p_inner=p_inner)
    state = core.solve_static(film, [h, 0.0, 0.0])

    # 1e-3: quadratic elements on a 96 x 12 curved mesh resolve this to about 1e-4.
    assert state.force("h") == pytest.approx(W, rel=1e-3)
    assert state.flow_normal == pytest.approx(Q, rel=1e-3)
    # The chamber is above ambient here, so gas leaves through both edges.
    assert state.flow_out["outer"] > 0.0


def test_infinite_strip_matches_cosh_solution():
    """Only two opposite edges open: eta = (ps² - pa²) cosh(m x) / cosh(m L/2)."""
    L, width, h = 40e-3, 10e-3, 6e-6
    m = _feed_number(h)
    x = np.linspace(-L / 2, L / 2, 20001)
    eta = (PS**2 - PA**2) * np.cosh(m * x) / np.cosh(m * L / 2)
    W = width * np.trapezoid(np.sqrt(PS**2 - eta) - PA, x)
    Q = _free_flow(width * np.trapezoid(eta, x))

    film = core.rectangular_pad(
        L, width, porous=POROUS, ps=PS, open_edges=("left", "right"), nx=48, ny=2
    )
    state = core.solve_static(film, [h, 0.0, 0.0])

    # 1e-4: the solution is one-dimensional and smooth on 48 quadratic elements.
    assert state.force("h") == pytest.approx(W, rel=1e-4)
    assert state.flow_normal == pytest.approx(Q, rel=1e-4)
    # Symmetric outflow through the two open edges.
    assert state.flow_out["left"] == pytest.approx(state.flow_out["right"], rel=1e-9)


def test_centred_journal_matches_strip_solution_and_carries_no_load():
    radius, length, c = 20e-3, 30e-3, 12e-6
    m = _feed_number(c)
    z = np.linspace(-length / 2, length / 2, 20001)
    eta = (PS**2 - PA**2) * np.cosh(m * z) / np.cosh(m * length / 2)
    Q = _free_flow(2 * np.pi * radius * np.trapezoid(eta, z))

    # The strip solution is for a flat restrictor, so the wall is flat here.
    film = core.journal(radius, length, c, porous=POROUS, ps=PS, wall="flat")
    state = core.solve_static(film, np.zeros(4))

    # 1e-4: axially one-dimensional and smooth on 16 quadratic elements.
    assert state.flow_normal == pytest.approx(Q, rel=1e-4)
    # 1e-6 N against a pressure force scale of ps·R·L = 300 N: roundoff only.
    assert np.abs(state.wrench[:2]).max() < 1e-6


@pytest.mark.parametrize("omega", [0.0, 1500.0])
def test_journal_force_is_independent_of_eccentricity_direction(omega):
    """The periodic seam must be invisible, with and without shaft rotation."""
    radius, length, c = 20e-3, 30e-3, 12e-6
    film = core.journal(radius, length, c, porous=POROUS, ps=PS, omega=omega)
    components = []
    for angle in np.deg2rad([0.0, 37.0, 90.0, 180.0, 271.0]):
        e = 0.6 * c * np.array([np.cos(angle), np.sin(angle)])
        fx, fy = core.solve_static(film, [e[0], e[1], 0.0, 0.0]).wrench[:2]
        radial = fx * np.cos(angle) + fy * np.sin(angle)
        tangential = -fx * np.sin(angle) + fy * np.cos(angle)
        components.append((radial, tangential))
    components = np.array(components)

    # 1e-3 relative: the mesh is uniform in theta, so only the position of the
    # eccentricity relative to the element grid changes between directions.
    assert np.ptp(components[:, 0]) < 1e-3 * abs(components[0, 0])
    assert np.ptp(components[:, 1]) < 1e-3 * abs(components[0, 0])
    assert components[0, 0] < 0.0  # restoring force on the shaft
    if omega == 0.0:
        assert abs(components[0, 1]) < 1e-6 * abs(components[0, 0])
    else:
        assert abs(components[0, 1]) > 1e-3 * abs(components[0, 0])  # cross-coupling


def test_mass_balance_closes_with_sliding():
    """Supply flow equals the sum of the edge outflows when the film is sheared."""
    film = core.rectangular_pad(
        40e-3, 20e-3, porous=POROUS, ps=PS, velocity=lambda x: (30.0, 0.0)
    )
    state = core.solve_static(film, [4e-6, 0.0, 0.0])

    # 1e-9: conservation is exact in the discrete equations, so this checks
    # that Newton converged and that every edge flow is accounted for.
    assert abs(state.mass_imbalance) < 1e-9
    # Sliding in +x carries gas out of the right edge and starves the left one.
    assert state.flow_out["right"] > state.flow_out["left"]
    assert state.flow_out["top"] == pytest.approx(state.flow_out["bottom"], rel=1e-6)
    assert state.shear[0] < 0.0  # drag on the moving surface


def test_stiffness_matches_differentiated_closed_form_and_is_restoring_in_tilt():
    R, h = 18.5e-3, 6e-6

    def load(gap):
        m = _feed_number(gap)
        r = np.linspace(0.0, R, 20001)
        eta = (PS**2 - PA**2) * i0(m * r) / i0(m * R)
        return np.trapezoid((np.sqrt(PS**2 - eta) - PA) * 2 * np.pi * r, r)

    dh = 1e-9
    k_exact = -(load(h + dh) - load(h - dh)) / (2 * dh)

    film = core.circular_pad(R, porous=POROUS, ps=PS)
    K = core.stiffness(film, [h, 0.0, 0.0])

    # 2e-3: mesh error of the load (2.5e-4) is amplified by differentiation.
    assert K[0, 0] == pytest.approx(k_exact, rel=2e-3)
    assert K[1, 1] > 0.0 and K[2, 2] > 0.0
    # 1e-9: the mesh of the disc is the same about x and y (measured 4e-14).
    assert K[1, 1] == pytest.approx(K[2, 2], rel=1e-9)
    # No coupling between lift and tilt for a flat centred pad.
    assert abs(K[0, 1]) < 1e-6 * K[0, 0] * R


def test_pressure_field_is_independent_of_the_gas_without_sliding():
    """Without sliding only the mass flow depends on the gas, as rho/mu."""
    R, q = 18.5e-3, [5e-6, 0.0, 0.0]
    air = core.solve_static(core.circular_pad(R, porous=POROUS, ps=PS), q)
    h2 = core.solve_static(
        core.circular_pad(R, porous=POROUS, ps=PS, gas=core.HYDROGEN), q
    )

    # 1e-9: same equations up to a constant factor.
    assert h2.force("h") == pytest.approx(air.force("h"), rel=1e-9)
    ratio = (core.AIR.R * core.AIR.mu0) / (core.HYDROGEN.R * core.HYDROGEN.mu0)
    assert h2.flow_supply / air.flow_supply == pytest.approx(ratio, rel=1e-9)


def test_solver_accepts_a_gas_that_is_not_ideal():
    """A gas given only through the Gas interface, with phi not equal to p²."""

    class StiffGas:
        # rho = p / (R T (1 + b p)): a compressibility factor Z = 1 + b p
        name, R, T, mu0, b = "stiff", 287.05, 293.15, 1.81e-5, 2e-7

        def rho(self, p):
            return p / (self.R * self.T * (1 + self.b * p))

        def drho_dp(self, p):
            return 1.0 / (self.R * self.T * (1 + self.b * p) ** 2)

        def mu(self, p):
            return self.mu0 + 0.0 * p

        def phi(self, p):
            c = self.R * self.T * self.mu0
            return (p / self.b - np.log1p(self.b * p) / self.b**2) / c

        def dphi_dp(self, p):
            return self.rho(p) / self.mu0

        def d2phi_dp2(self, p):
            return self.drho_dp(p) / self.mu0

        def p_from_phi(self, phi):
            p = np.sqrt(2 * self.R * self.T * self.mu0 * np.asarray(phi, dtype=float))
            for _ in range(50):  # Newton on phi(p) = phi
                p = p - (self.phi(p) - phi) / self.dphi_dp(p)
            return p

    gas = StiffGas()
    assert isinstance(gas, core.Gas)
    film = core.rectangular_pad(
        40e-3, 20e-3, porous=POROUS, ps=PS, gas=gas, velocity=lambda x: (20.0, 0.0)
    )
    state = core.solve_static(film, [5e-6, 0.0, 0.0])
    ideal = core.solve_static(
        core.rectangular_pad(
            40e-3, 20e-3, porous=POROUS, ps=PS, velocity=lambda x: (20.0, 0.0)
        ),
        [5e-6, 0.0, 0.0],
    )

    assert abs(state.mass_imbalance) < 1e-9  # converged, conservative
    # Z is about 1.1 at the supply pressure: the load changes, but only slightly.
    assert state.force("h") != pytest.approx(ideal.force("h"), rel=1e-4)
    assert state.force("h") == pytest.approx(ideal.force("h"), rel=0.05)
    assert state.flow_supply < ideal.flow_supply  # a less dense gas at pressure


def test_contact_and_bad_position_are_reported():
    film = core.circular_pad(18.5e-3, porous=POROUS, ps=PS)
    with pytest.raises(core.ContactError):
        core.solve_static(film, [1e-6, 1e-3, 0.0])  # tilt closes the gap at the rim
    with pytest.raises(ValueError, match="position"):
        core.solve_static(film, [5e-6])


def test_contact_between_the_nodes_is_reported():
    """The gap that decides contact is the one the solver integrates with.

    A shaft pushed toward a point between two nodes of the bore reaches the
    wall there while the gap at the nearest nodes is still open; the solver
    takes the gap at the quadrature points, where it is then negative.
    """
    radius, c = 25e-3, 10e-6
    film = core.journal(radius, 50e-3, c, porous=POROUS, ps=PS, n_circ=48, n_axial=8)
    nodes = film.basis.doflocs
    quadrature = film.basis.mapping.F(film.basis.X)
    # toward the quadrature point farthest from a node line round the bore
    angles = np.unique(np.round(quadrature[0] / radius, 12))
    spacing = 2.0 * np.pi / (2 * 48)  # Quad2: a node line every half element
    off = np.abs((angles / spacing + 0.5) % 1.0 - 0.5)
    angle = angles[np.argmax(off)]

    def at(e):
        return [e * np.cos(angle), e * np.sin(angle), 0.0, 0.0]

    # past the wall by less than the gap left at the nearest nodes
    q = at(1.00002 * c)
    assert np.min(film.gap(nodes, q)) > 0.0
    assert np.min(film.gap(quadrature, q)) < 0.0
    assert film.thinnest(q) == np.min(film.gap(quadrature, q))
    with pytest.raises(core.ContactError):
        core.solve_static(film, q)
    with pytest.raises(core.ContactError):
        core.stiffness(film, q)

    # just short of it the film solves, reports that gap, and its stiffness
    # is stepped within it
    q = at(0.9999 * c)
    state = core.solve_static(film, q)
    assert 0.0 < state.h_min < np.min(film.gap(nodes, q))
    assert state.h_min == film.thinnest(q)
    assert np.all(np.isfinite(core.stiffness(film, q)))

    # a dent narrower than an element, between the nodes: found as well
    def dent(x):
        away = (x[0] / radius - angle + np.pi) % (2.0 * np.pi) - np.pi
        return -9.5e-6 * np.exp(-((away / (0.15 * spacing)) ** 2))

    dented = replace(film, gap=lambda x, q: film.gap(x, q) + dent(x))
    assert np.min(dented.gap(nodes, at(1e-6))) > 5e-6
    with pytest.raises(core.ContactError):
        core.solve_static(dented, at(1e-6))


def _sliding_strip_reference(width, gap, speed, cells):
    """Tilted porous strip with a sliding surface, by finite volumes.

    One-dimensional mass balance of an isothermal ideal gas, written here
    from the equations and sharing nothing with the solver:

        d/dx( -h³/(24 mu) d(p²)/dx + p h U/2 ) = kappa (ps² - p²)/(2 mu hp)

    with p = pa at both edges. Returns per unit length the load (N/m), the
    moment conjugate to ry (N), the supply mass flow times R·T (Pa·m²/s)
    and the shear force on the sliding surface (N/m).
    """
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve

    x = np.linspace(-width / 2, width / 2, cells + 1)
    dx = x[1] - x[0]
    h = gap(0.5 * (x[1:] + x[:-1]))
    a, b = h**3 / (24.0 * MU * dx), h * speed / 4.0
    feed = dx * POROUS.kappa / (2.0 * MU * POROUS.hp)
    p = np.full(cells + 1, PA)
    for _ in range(60):
        flux = -a * (p[1:] ** 2 - p[:-1] ** 2) + b * (p[1:] + p[:-1])
        r = flux[1:] - flux[:-1] - feed * (PS**2 - p[1:-1] ** 2)
        right, left = -2.0 * a * p[1:] + b, 2.0 * a * p[:-1] + b
        jacobian = diags(
            [-left[1:-1], left[1:] - right[:-1] + 2.0 * feed * p[1:-1], right[1:-1]],
            [-1, 0, 1],
            format="csc",
        )
        dp = spsolve(jacobian, -r)
        p[1:-1] += dp
        if np.abs(dp).max() < 1e-9 * PA:
            break
    else:
        raise RuntimeError("the reference did not converge")
    slope = (p[1:] - p[:-1]) / dx
    return np.array(
        [
            np.trapezoid(p - PA, x),
            np.trapezoid(-(p - PA) * x, x),
            np.trapezoid(POROUS.kappa * (PS**2 - p**2) / (2.0 * MU * POROUS.hp), x),
            np.sum(-(MU * speed / h + h * slope / 2.0)) * dx,
        ]
    )


def test_sliding_strip_matches_an_independent_finite_volume_solution():
    """Couette term, feed, generalised forces and shear, all at once.

    A strip of infinite length, tilted across its width so that the gap
    converges from 10 µm to 6 µm, under a surface sliding at 50 m/s: the
    bearing number 6 mu U L/(pa h²) is about 33, so the film is far from
    incompressible. The sliding lowers the load: it draws the film toward
    p·h = constant, which is below what the supply holds without it.
    """
    width, length, speed, h0, ry = 40e-3, 4e-3, 50.0, 8e-6, 1e-4
    coarse, fine = (
        _sliding_strip_reference(width, lambda x: h0 - ry * x, speed, n)
        for n in (4000, 8000)
    )
    reference = fine + (fine - coarse) / 3.0  # second order: Richardson
    film = core.rectangular_pad(
        width, length, porous=POROUS, ps=PS, open_edges=("left", "right"),
        velocity=lambda x: (speed + 0.0 * x[0], 0.0 * x[0]), nx=64, ny=2,
    )  # fmt: skip
    state = core.solve_static(film, [h0, 0.0, ry])
    rt = core.AIR.R * core.AIR.T
    solved = np.array(
        [state.force("h"), state.wrench[2], state.flow_supply * rt, state.shear[0]]
    )
    still = core.solve_static(replace(film, velocity=None), [h0, 0.0, ry])
    assert state.force("h") < 0.9 * still.force("h")  # the sliding matters here
    # The two differ by 2e-7 at most (the moment), which is the solver's
    # error on 64 quadratic elements; the reference changes by 5e-7 between
    # its two grids before the extrapolation and far less after it.
    assert solved / length == pytest.approx(reference, rel=2e-6)
    assert abs(state.mass_imbalance) < 1e-9


def test_blocked_region_reduces_flow_and_load():
    """kappa as a function of position: half of the face is sealed."""
    R, q = 18.5e-3, [5e-6, 0.0, 0.0]
    full = core.solve_static(core.circular_pad(R, porous=POROUS, ps=PS), q)
    half = core.Porous(kappa=lambda x: POROUS.kappa * (x[0] > 0.0), hp=POROUS.hp)
    blocked = core.solve_static(core.circular_pad(R, porous=half, ps=PS), q)

    assert 0.3 * full.flow_supply < blocked.flow_supply < 0.8 * full.flow_supply
    assert blocked.force("h") < full.force("h")
    assert blocked.force("ry") != pytest.approx(0.0, abs=1e-6)  # load is off-centre
    assert abs(blocked.mass_imbalance) < 1e-9


def test_free_flow_and_permeability_convert_both_ways():
    """Free flow of the bare restrictor, the usual way permeability is measured."""
    area, psc = np.pi * (18.5e-3) ** 2, 0.6e6
    # Ideal gas: Q = kappa A (psc² - pa²) / (2 mu hp pa), free volume at pa.
    expected = POROUS.kappa * area * (psc**2 - PA**2) / (2 * MU * POROUS.hp * PA)
    flow = POROUS.free_flow(area, psc)

    # 1e-12: both are the same closed form.
    assert flow == pytest.approx(expected, rel=1e-12)
    back = core.Porous.from_free_flow(flow, area, psc, hp=POROUS.hp)
    assert back.kappa == pytest.approx(POROUS.kappa, rel=1e-12)  # no rounding


@pytest.mark.parametrize("beta", [0.0, 2e10])
def test_free_flow_of_a_film_is_that_of_its_bare_restrictor(beta):
    """film.free_flow integrates the feed over the face; Porous.free_flow is
    the closed form for a uniform restrictor of known area."""
    from openairbearing.core.film import free_flow

    porous = core.Porous(kappa=1.5e-15, hp=4e-3, inertial_resistance=beta)
    R, L = 20e-3, 40e-3
    for wall in (
        "flat",
        "outside",
        "inside",
    ):  # a sleeve: the curved wall changes the flow
        film = core.journal(R, L, 12e-6, porous=porous, ps=PS, wall=wall)
        closed = porous.free_flow(2 * np.pi * R * L, PS, radius=R, wall=wall)
        # 1e-12: the unrolled bore is meshed exactly, so only roundoff is
        # left (measured 4e-16).
        assert free_flow(film) == pytest.approx(closed, rel=1e-12)

    pad = core.circular_pad(18.5e-3, porous=porous, ps=PS)
    closed = porous.free_flow(np.pi * 18.5e-3**2, PS)
    # 1e-5: the area of the meshed disc. Its rim is a parabola on each
    # element, which leaves the area short by pi**4 / (30 N**4) for N elements
    # around (meshes.disc): 3.1e-6 at the default refinement, as measured.
    assert free_flow(pad) == pytest.approx(closed, rel=1e-5)

    # Half of the face sealed passes half of the flow (3.1e-6 as above).
    half = replace(porous, kappa=lambda x: porous.kappa * (x[0] > 0.0))
    sealed = core.circular_pad(18.5e-3, porous=half, ps=PS)
    assert free_flow(sealed) == pytest.approx(0.5 * closed, rel=1e-5)


def test_free_flow_refuses_a_restrictor_that_spreads_gas_sideways():
    from openairbearing.core.film import free_flow

    ring = replace(POROUS, model="volume", feed_area=lambda x: np.hypot(*x) < 5e-3)
    with pytest.raises(ValueError, match="part of its back"):
        free_flow(core.circular_pad(18.5e-3, porous=ring, ps=PS))
    rim = replace(POROUS, model="volume", rim_open=True)
    with pytest.raises(ValueError, match="open rim"):
        free_flow(core.circular_pad(18.5e-3, porous=rim, ps=PS))


def test_spherical_band_at_the_equator_is_a_short_journal():
    """A narrow band around the equator of a sphere is a journal of the same width."""
    R, c, half = 25e-3, 12e-6, 0.08  # band of ±0.08 rad, 4 mm wide
    band = core.spherical_bearing(
        R, c, np.pi / 2 - half, np.pi / 2 + half, porous=POROUS, ps=PS, grading=1.0,
        wall="flat",
    )  # fmt: skip
    # This compares the films: both restrictors are flat slabs.
    sleeve = core.journal(
        R, 2 * R * half, c, porous=POROUS, ps=PS, n_axial=24, wall="flat"
    )
    on_band = core.solve_static(band, [0.5 * c, 0.0, 0.0])
    on_sleeve = core.solve_static(sleeve, [0.5 * c, 0.0, 0.0, 0.0])

    # 1e-2: the sphere differs from the cylinder by terms of order half² = 0.6 %.
    assert on_band.force("x") == pytest.approx(on_sleeve.force("x"), rel=1e-2)
    assert on_band.flow_supply == pytest.approx(on_sleeve.flow_supply, rel=1e-2)
    assert abs(on_band.force("z")) < 1e-6 * abs(on_band.force("x"))  # symmetric band


def test_hemispherical_seat_carries_axial_and_radial_load():
    R, c = 25e-3, 12e-6
    seat = core.spherical_bearing(R, c, 0.3, np.pi / 2, porous=POROUS, ps=PS)
    centred = core.solve_static(seat, np.zeros(3))
    K = core.stiffness(seat, np.zeros(3))

    # The film pushes the ball out of the seat (toward -z) and, centred, not sideways.
    assert centred.force("z") < 0.0
    assert np.abs(centred.wrench[:2]).max() < 1e-6 * abs(centred.force("z"))
    assert abs(centred.mass_imbalance) < 1e-9
    # Restoring in all three directions, and the same in x and y by symmetry.
    assert np.all(np.diag(K) > 0.0)
    # 1e-4: only the theta mesh breaks the symmetry.
    assert K[0, 0] == pytest.approx(K[1, 1], rel=1e-4)


def test_edge_grading_resolves_the_thin_pressure_layer_at_small_gaps():
    """At 1 µm the pressure falls to ambient within 0.5 mm of the rim."""
    R, h = 18.5e-3, 1e-6
    m = _feed_number(h)
    r = np.linspace(0.0, R, 400001)
    eta = (PS**2 - PA**2) * i0(m * r) / i0(m * R)
    W = np.trapezoid((np.sqrt(PS**2 - eta) - PA) * 2 * np.pi * r, r)
    Q = _free_flow(np.trapezoid(eta * 2 * np.pi * r, r))

    state = core.solve_static(core.circular_pad(R, porous=POROUS, ps=PS), [h, 0.0, 0.0])

    # 2e-3: measured 1e-5 in load and 3e-4 in flow on the default graded
    # mesh; a uniform mesh of the same size is 6e-3 and 7e-2 off.
    assert state.force("h") == pytest.approx(W, rel=2e-3)
    assert state.flow_normal == pytest.approx(Q, rel=2e-3)


def test_disc_mesh_is_quadrilateral_and_puts_circles_of_nodes_on_given_radii():
    """An O-grid: quadrilaterals only, the same about both axes, exact circles."""
    from openairbearing.core import meshes

    radius, rings = 20e-3, (6.25e-3, 9.25e-3, 12.5e-3, 15.5e-3)
    for nrefs in (2, 3, 4):
        basis, edges = meshes.disc(radius, nrefs)
        n = 2 ** (nrefs - 1)
        # a core of n x n, n/2 layers to the first circle, n rings, 4n around
        assert basis.mesh.t.shape == (4, n * n + 4 * n * (max(1, n // 2) + n))
        assert np.all(basis.dx > 0.0)  # no element is folded
        assert edges["rim"].size == 8 * n
        x, y = basis.doflocs
        # 1e-12 of the radius: the nodes are mirrored exactly, up to rounding
        for mirrored in ([-x, y], [x, -y], [y, x]):
            gaps = np.hypot(x[:, None] - mirrored[0], y[:, None] - mirrored[1])
            assert gaps.min(axis=1).max() < 1e-12 * radius

    basis, edges = meshes.disc(radius, 4, rings=rings)
    r = np.hypot(*basis.doflocs)
    for ring in rings:
        # a full circle of nodes, 64 around, on the radius to rounding
        assert np.sum(np.abs(r - ring) < 1e-12 * radius) == 64
    assert np.all(basis.dx > 0.0)
    # every node is on or inside the rim, and the rim nodes are on it
    assert r.max() <= radius * (1.0 + 1e-12)
    assert np.allclose(r[edges["rim"]], radius, rtol=1e-12)
    # a small hole makes a small core, still a valid mesh
    assert np.all(meshes.disc(radius, 4, rings=(1e-3,))[0].dx > 0.0)

    # No element is folded or flat at any of its nine nodes either (the
    # quadrature points above are all inside): the area element there is at
    # least a third of that at the centre of the element. Measured: 0.64 at
    # the corners of the core at nrefs = 2, more on every finer mesh.
    nodes = np.array(
        [[0, 1, 1, 0, 0.5, 1, 0.5, 0, 0.5], [0, 0, 1, 1, 0, 0.5, 1, 0.5, 0.5]], float
    )

    def area_element(basis, at):
        J = basis.mapping.DF(at)
        return J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]

    for nrefs, marks, radial in (
        (2, (), None),
        (2, rings, None),
        (2, rings, 3),
        (3, rings, None),
        (4, (1e-3,), None),
    ):
        basis, _ = meshes.disc(radius, nrefs, rings=marks, radial=radial)
        centre = area_element(basis, np.array([[0.5], [0.5]]))
        assert np.all(area_element(basis, nodes) > centre / 3.0)

    # Toward each of these radii, and toward the rim, the rings get as thin
    # as the rim ring of the plain mesh (0.25·radius / 8² at nrefs = 4).
    circles = np.unique(np.round(r[r >= rings[0] - 1e-12], 12))[::2]  # corner nodes
    thickness = np.diff(circles)
    thin = 0.25 * radius / 8**2
    for edge in (*rings, radius):
        at_edge = np.isclose(circles[1:], edge) | np.isclose(circles[:-1], edge)
        assert np.all(thickness[at_edge] <= thin * (1.0 + 1e-9))
    assert thickness.max() > 5.0 * thin  # and thicker in between
    # the coarsest mesh takes them too
    assert np.all(meshes.disc(radius, 2, rings=rings)[0].dx > 0.0)
    with pytest.raises(ValueError, match="between the centre and the rim"):
        meshes.disc(radius, 4, rings=(radius,))

    # radial refines along the radius only: the rings of the finer mesh, the
    # core and the number of elements around of the coarser one.
    fine, _ = meshes.disc(radius, 4, rings=rings)
    mixed, edges = meshes.disc(radius, 2, rings=rings, radial=4)
    assert edges["rim"].size == 16 and np.all(mixed.dx > 0.0)

    def circle_radii(basis):
        r = np.hypot(*basis.doflocs)
        return np.unique(np.round(r[r >= rings[0] - 1e-12], 12))

    assert np.allclose(circle_radii(mixed), circle_radii(fine), rtol=0.0, atol=1e-12)
    with pytest.raises(ValueError, match="at least 2"):
        meshes.disc(radius, 2, radial=1)


def _inserts(n, pitch, d, turn=0.0):
    """n circles of diameter d, equally spaced on a pitch circle: (x, y, r)."""
    angle = turn + 2.0 * np.pi * np.arange(n) / n
    return [(0.5 * pitch * np.cos(t), 0.5 * pitch * np.sin(t), 0.5 * d) for t in angle]


def _inside(circles):
    """True inside any of the circles, at points x."""

    def inside(x):
        found = np.zeros(np.shape(x)[1:], dtype=bool)
        for cx, cy, r in circles:
            found |= np.hypot(x[0] - cx, x[1] - cy) <= r
        return found

    return inside


# The Hosokawa 2015 insert pads (eight of 6 mm, four of 12 mm, on a 40 mm
# pad), and circles one inside another and side by side.
CIRCLE_SETS = {
    "eight": _inserts(8, 24e-3, 6e-3),
    "four": _inserts(4, 25e-3, 12e-3),
    "mixed": [
        (0.0, 0.0, 5e-3),
        (0.0, 0.0, 8e-3),
        (14e-3, 0.0, 1e-3),
        (-3e-3, 1e-3, 1e-3),
    ],
}


def _check_disc_circles(basis, edges, radius, circles, nrefs):
    """The element quality and the fed areas of a disc_circles mesh."""
    assert basis.mesh.t.shape[0] == 3 and np.all(basis.dx > 0.0)
    # No element is folded or flat at any of its six nodes or quadrature
    # points: the area element there is at least half that at its centroid
    # (measured 0.64 at the least, eight inserts at nrefs = 2).
    nodes = np.array([[0, 1, 0, 0.5, 0.5, 0], [0, 0, 1, 0, 0.5, 0.5]], float)
    centre = basis.mapping.DF(np.array([[1.0 / 3.0], [1.0 / 3.0]]))
    for at in (nodes, basis.quadrature[0]):
        J = basis.mapping.DF(at)
        ratio = (J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]) / (
            centre[0, 0] * centre[1, 1] - centre[0, 1] * centre[1, 0]
        )
        assert ratio.min() > 0.5
    # No sliver: every angle of the straight triangles is at least 20
    # degrees (measured 22.7 at the least, four inserts at nrefs = 2).
    p, t = basis.mesh.p, basis.mesh.t
    for k in range(3):
        u, v = p[:, t[(k + 1) % 3]] - p[:, t[k]], p[:, t[k - 1]] - p[:, t[k]]
        cos = np.sum(u * v, axis=0) / (np.hypot(*u) * np.hypot(*v))
        assert np.degrees(np.arccos(cos)).min() > 20.0
    x = basis.doflocs
    # 1e-12 of the radius: the nodes are placed on the circles to rounding
    assert np.hypot(*x).max() <= radius * (1.0 + 1e-12)
    assert np.allclose(np.hypot(*x[:, edges["rim"]]), radius, rtol=1e-12)
    corners = basis.mesh.p[:, np.unique(basis.mesh.t)]
    areas = basis.dx.sum(axis=1)  # of each element
    middle = basis.mapping.F(np.array([[1.0 / 3.0], [1.0 / 3.0]]))[:, :, 0]
    for cx, cy, r in circles:
        # no element has corners on both sides of the circle (1e-12 of r:
        # the corners on it, to rounding)
        side = np.hypot(p[0, t] - cx, p[1, t] - cy) - r
        assert not np.any((side > 1e-12 * r).any(0) & (side < -1e-12 * r).any(0))
        # Each element edge on the circle is a parabola through its two
        # ends and the middle of the arc between them. For an arc of
        # angle theta that leaves out the circular segment, r² (theta -
        # sin theta) / 2, less the parabolic one, 2/3 of chord times
        # sagitta: about r² (theta / 2)**5 / 30.
        on = np.abs(np.hypot(corners[0] - cx, corners[1] - cy) - r) < 1e-12 * r
        angle = np.sort(np.arctan2(corners[1, on] - cy, corners[0, on] - cx))
        theta = np.diff(np.append(angle, angle[0] + 2.0 * np.pi))
        assert theta.size >= 3 * 2**nrefs  # elements around (disc_circles)
        half = theta / 2.0
        parabolic = 4.0 / 3.0 * np.sin(half) * (1.0 - np.cos(half))
        lost = r**2 * np.sum((theta - np.sin(theta)) / 2.0 - parabolic)
        inside = _inside([(cx, cy, r)])(middle)
        # 1e-12: rounding (measured 8e-14 at the least, a circle of 1 µm on
        # 20 mm); the staircase of the plain disc mesh misses the eight
        # inserts by 0.9 % at nrefs = 5.
        assert areas[inside].sum() == pytest.approx(np.pi * r**2 - lost, rel=1e-12)


@pytest.mark.parametrize("name", CIRCLE_SETS)
def test_disc_circles_puts_element_edges_on_the_circles(name):
    """Fed area of off-centre circles: exact but for the parabolic edges."""
    from openairbearing.core import meshes

    radius, circles = 20e-3, CIRCLE_SETS[name]
    for nrefs in (2, 3):
        basis, edges = meshes.disc_circles(radius, circles, nrefs)
        _check_disc_circles(basis, edges, radius, circles, nrefs)
    # the same mesh on every call
    again, _ = meshes.disc_circles(radius, circles, 3)
    assert np.array_equal(again.doflocs, basis.doflocs)


def test_disc_circles_refuses_circles_that_cut_or_leave_the_face():
    from openairbearing.core import meshes

    radius = 20e-3
    for circles in (
        [(0.0, 0.0, 5e-3), (4e-3, 0.0, 2e-3)],  # cut each other
        [(0.0, 0.0, 5e-3), (7e-3, 0.0, 2e-3)],  # touch
        [(0.0, 0.0, 5e-3), (0.0, 0.0, 5e-3)],  # the same circle
        [(15e-3, 0.0, 5e-3)],  # touches the rim
        [(25e-3, 0.0, 2e-3)],  # outside
        [(0.0, 0.0, 30e-3)],  # around the pad
    ):
        with pytest.raises(ValueError, match="inside the rim"):
            meshes.disc_circles(radius, circles)
    with pytest.raises(ValueError, match="above zero"):
        meshes.disc_circles(radius, [(0.0, 0.0, 0.0)])
    with pytest.raises(ValueError, match=r"\(x, y, r\)"):
        meshes.disc_circles(radius, [(0.0, 5e-3)])
    with pytest.raises(ValueError, match="at least 2"):
        meshes.disc_circles(radius, [(0.0, 0.0, 5e-3)], nrefs=1)
    with pytest.raises(ValueError, match="circle \\(0, 0, r\\)"):
        core.circular_pad(
            radius, porous=POROUS, ps=PS, rings=(5e-3,), circles=[(0.0, 0.0, 9e-3)]
        )
    # without circles the pad keeps the mesh of meshes.disc
    plain = core.circular_pad(radius, porous=POROUS, ps=PS, nrefs=3, circles=())
    assert np.array_equal(plain.basis.doflocs, meshes.disc(radius, 3)[0].doflocs)


def test_feed_circle_matches_closed_form_and_the_ring_mesh():
    """A pad fed inside a centred circle, sealed outside it.

    Inside, eta = ps² - p² = A I0(m r); outside the feed, p² is linear in
    ln r; p and the radial flow are continuous at the edge of the feed, and
    p = pa at the rim.
    """
    from scipy.special import i1

    R, a, h = 18.5e-3, 9e-3, 2e-6
    m = _feed_number(h)
    A = (PS**2 - PA**2) / (i0(m * a) + a * m * i1(m * a) * np.log(R / a))
    D = a * A * m * i1(m * a)
    r1, r2 = np.linspace(0.0, a, 20001), np.linspace(a, R, 20001)
    eta1, eta2 = A * i0(m * r1), A * i0(m * a) + D * np.log(r2 / a)
    W = np.trapezoid((np.sqrt(PS**2 - eta1) - PA) * 2 * np.pi * r1, r1)
    W += np.trapezoid((np.sqrt(PS**2 - eta2) - PA) * 2 * np.pi * r2, r2)
    Q = _free_flow(2.0 * np.pi * A * a * i1(m * a) / m)

    porous = replace(
        POROUS, kappa=lambda x: np.where(_inside([(0, 0, a)])(x), POROUS.kappa, 0.0)
    )
    fitted = core.solve_static(
        core.circular_pad(R, porous=porous, ps=PS, nrefs=3, circles=[(0, 0, a)]),
        [h, 0.0, 0.0],
    )
    ring = core.solve_static(
        core.circular_pad(R, porous=porous, ps=PS, rings=(a,)), [h, 0.0, 0.0]
    )
    # About four times what is measured: the triangles 4.2e-5 off in load
    # and 3.7e-4 in flow at this thin film, 3.6e-5 from the ring mesh in
    # load; the ring mesh 6.4e-6 and 2.6e-5.
    assert fitted.force("h") == pytest.approx(W, rel=2e-4)
    assert fitted.flow_normal == pytest.approx(Q, rel=1.5e-3)
    assert ring.force("h") == pytest.approx(W, rel=3e-5)
    assert ring.flow_normal == pytest.approx(Q, rel=1e-4)
    assert fitted.force("h") == pytest.approx(ring.force("h"), rel=1.5e-4)


def test_inserts_off_the_centre_turn_with_their_pattern():
    """Eight inserts turned on their pitch circle: the same load and flow.

    The mesh is unstructured and follows the inserts wherever they are, so
    turning the pattern moves only the mesh error; and a pattern that is
    the same about the centre gives no moment.
    """
    radius, h = 20e-3, 1e-6
    states = []
    for turn in (0.0, 0.3):
        circles = _inserts(8, 24e-3, 6e-3, turn)
        porous = replace(
            POROUS, kappa=lambda x, c=circles: np.where(_inside(c)(x), 1e-14, 0.0)
        )
        film = core.circular_pad(radius, porous=porous, ps=PS, circles=circles, nrefs=3)
        states.append(core.solve_static(film, [h, 0.0, 0.0]))
    first, turned = states
    # 1e-3: the mesh error at this thin film (measured 3e-5 in load and
    # 1.8e-4 in flow between the two, and up to 6e-4 in load against
    # nrefs = 5 on the Hosokawa pads).
    assert turned.force("h") == pytest.approx(first.force("h"), rel=1e-3)
    assert turned.flow_normal == pytest.approx(first.flow_normal, rel=1e-3)
    for state in states:
        # 1e-3 of load times radius: measured 3.1e-5
        assert abs(state.force("rx")) < 1e-3 * state.force("h") * radius
        assert abs(state.force("ry")) < 1e-3 * state.force("h") * radius


def test_triangles_give_the_load_and_flow_of_the_quadrilateral_disc():
    """A uniformly fed pad on disc_circles without circles: the quadratic
    triangles reach the closed form and the O-grid of meshes.disc."""
    from openairbearing.core import meshes

    R, h = 18.5e-3, 5e-6
    m = _feed_number(h)
    r = np.linspace(0.0, R, 20001)
    eta = (PS**2 - PA**2) * i0(m * r) / i0(m * R)
    W = np.trapezoid((np.sqrt(PS**2 - eta) - PA) * 2 * np.pi * r, r)
    Q = _free_flow(np.trapezoid(eta * 2 * np.pi * r, r))

    quads = core.circular_pad(R, porous=POROUS, ps=PS)
    basis, edges = meshes.disc_circles(R, [], nrefs=4)
    triangles = replace(quads, basis=basis, boundaries={"rim": (edges["rim"], PA)})
    on_quads = core.solve_static(quads, [h, 0.0, 0.0])
    on_triangles = core.solve_static(triangles, [h, 0.0, 0.0])
    # About four times what is measured: the triangles 7.9e-5 off in load
    # and 1.5e-5 in flow, 7.2e-5 and 1.5e-5 from the O-grid; the O-grid
    # 6.9e-6 and 1.2e-7.
    assert on_triangles.force("h") == pytest.approx(W, rel=3e-4)
    assert on_triangles.flow_normal == pytest.approx(Q, rel=6e-5)
    assert on_quads.force("h") == pytest.approx(W, rel=3e-5)
    assert on_quads.flow_normal == pytest.approx(Q, rel=5e-7)
    assert on_triangles.force("h") == pytest.approx(on_quads.force("h"), rel=3e-4)
    assert on_triangles.flow_normal == pytest.approx(on_quads.flow_normal, rel=6e-5)


def test_volume_model_on_triangles_matches_the_ring_mesh():
    """The volume model on the triangles of a feed circle (circles=) gives
    the statics of the quadrilaterals of the same feed (rings=): the
    restrictor volume takes any film element."""
    R, a = 18.5e-3, 9e-3
    porous = replace(
        POROUS,
        kappa=lambda x: np.where(_inside([(0, 0, a)])(x), POROUS.kappa, 0.0),
        model="volume",
    )
    q = [5e-6, 0.0, 0.0]
    results = []
    for mesh in ({"circles": [(0.0, 0.0, a)]}, {"rings": (a,)}):
        film = core.circular_pad(R, porous=porous, ps=PS, nrefs=4, **mesh)
        state = core.solve_static(film, q)
        # 1e-11: mass balance of the volume solve, measured 2.2e-13
        assert abs(state.mass_imbalance) < 1e-11
        results.append((state.force("h"), state.flow_normal))
    # About four times the difference measured at nrefs = 4: load 9.1e-6,
    # flow 4.2e-5.
    for got, want, rel in zip(*results, (4e-5, 2e-4), strict=True):
        assert got == pytest.approx(want, rel=rel)


def test_disc_circles_meshes_narrow_gaps_and_small_circles():
    """Narrow gaps and small circles mesh, at a size set by the features.

    The starting nodes follow the local length (a quadtree), so the mesh
    grows with what the narrow places need: along a gap g between two
    circles of radius r the length is a share of the gap over a stretch of
    about the square root of r g, about (r / g)**0.5 nodes, not with
    (radius / g)**2 as a lattice over the whole disc would.
    """
    from openairbearing.core import meshes

    radius, r, nrefs = 20e-3, 2e-3, 3

    def pair(gap):
        return [(-(r + 0.5 * gap), 0.0, r), (r + 0.5 * gap, 0.0, r)]

    nodes = {}
    for name, circles in {
        "wide": pair(1e-3),
        "20 µm": pair(20e-6),
        "2 µm": pair(2e-6),
        "50 µm from the rim": [(17.95e-3, 0.0, 2e-3)],
        "1 µm circle": [(5e-3, 0.0, 1e-6)],
    }.items():
        basis, edges = meshes.disc_circles(radius, circles, nrefs)
        _check_disc_circles(basis, edges, radius, circles, nrefs)
        nodes[name] = basis.N
    # Measured 2.4e3 nodes for the wide pair, 7.8e3 at 20 µm and 2.3e4 at
    # 2 µm (2.9 times: (r / g)**0.5 gives 3.2); 4.5e3 by the rim, 7.1e3 for
    # the 1 µm circle. The bounds are some 1.5 times that; a lattice at the
    # smallest length would have 1e11 nodes at 2 µm.
    assert nodes["20 µm"] < 1.2e4 and nodes["2 µm"] < 4.5 * nodes["20 µm"]
    assert nodes["50 µm from the rim"] < 7e3 and nodes["1 µm circle"] < 1.1e4


@pytest.mark.slow
@pytest.mark.parametrize("n", [4, 8])
def test_disc_circles_meshes_the_hosokawa_pads_finely(n):
    """The Hosokawa 2015 insert pads at nrefs = 6 (the case is at 4)."""
    from openairbearing.core import meshes

    radius = 20e-3
    circles = _inserts(4, 25e-3, 12e-3) if n == 4 else _inserts(8, 24e-3, 6e-3)
    basis, edges = meshes.disc_circles(radius, circles, 6)
    _check_disc_circles(basis, edges, radius, circles, 6)
    # measured 7.0e4 and 6.9e4 nodes, 2.4 times those at nrefs = 5 (one
    # refinement more takes at most four)
    assert basis.N < 1e5


def test_graded_meshes_keep_the_area_of_the_face():
    from skfem import Functional

    from openairbearing.core import meshes

    def area(basis):
        return Functional(lambda w: 1.0 + 0.0 * w.x[0]).assemble(basis)

    # The rim of the disc is a parabola through three points of the circle on
    # each of its 32 elements, which leaves the area short by pi^4 / (30·32^4)
    # = 3.1e-6. 2e-8: the next term of that series (measured 4e-9); the
    # grading does not move the boundary.
    short = np.pi**4 / (30.0 * 32**4)
    assert area(meshes.disc(0.02)[0]) == pytest.approx(
        np.pi * 0.02**2 * (1.0 - short), rel=2e-8
    )
    assert area(meshes.rectangle(0.04, 0.02)[0]) == pytest.approx(8e-4, rel=1e-12)
    assert area(meshes.cylinder(0.02, 0.03)[0]) == pytest.approx(
        2 * np.pi * 0.02 * 0.03, rel=1e-12
    )


def test_thrust_pads_carry_n_times_one_pad_and_no_moment():
    """Equally spaced sector pads: the load adds up and the moments cancel."""
    kwargs = dict(porous=POROUS, ps=PS)
    one = core.thrust_pads(10e-3, 25e-3, 1, np.deg2rad(80.0), **kwargs)
    four = core.thrust_pads(10e-3, 25e-3, 4, np.deg2rad(80.0), **kwargs)
    single = core.solve_static(one, [5e-6, 0.0, 0.0])
    all_four = core.solve_static(four, [5e-6, 0.0, 0.0])

    # 1e-7: four copies of the same mesh, rotated; the difference is the
    # rounding of the rotated node positions (2e-9 measured).
    assert all_four.force("h") == pytest.approx(4 * single.force("h"), rel=1e-7)
    assert abs(single.force("ry")) > 1e-3  # one pad alone is off-centre
    # 1e-7 N·m against a single-pad moment of 1 N·m.
    assert np.abs(all_four.wrench[1:]).max() < 1e-7
    # A pad with open sides carries less than the same share of a closed
    # annulus: its side edges are at ambient pressure too.
    ring = core.solve_static(core.annular_pad(10e-3, 25e-3, **kwargs), [5e-6, 0.0, 0.0])
    assert 4 * single.force("h") < ring.force("h") * (4 * 80.0 / 360.0)
    assert abs(all_four.mass_imbalance) < 1e-9


def test_a_narrow_journal_pad_is_a_rectangular_pad():
    """A 20° arc of a large journal, pushed toward its centre, is nearly flat."""
    radius, length, c, angle = 50e-3, 30e-3, 12e-6, np.deg2rad(20.0)
    arc = core.journal_pads(
        radius, length, c, 1, angle, porous=POROUS, ps=PS, wall="flat"
    )
    flat = core.rectangular_pad(radius * angle, length, porous=POROUS, ps=PS)
    e = 4e-6
    on_arc = core.solve_static(arc, [e, 0.0, 0.0, 0.0])
    on_flat = core.solve_static(flat, [c - e, 0.0, 0.0])

    # 2 %: cos(10°) = 0.985, so the gap at the pad ends is up to 0.4 µm wider
    # than at its centre, and the film force is not exactly along x.
    assert -on_arc.force("x") == pytest.approx(on_flat.force("h"), rel=0.02)
    assert on_arc.flow_supply == pytest.approx(on_flat.flow_supply, rel=0.02)


def test_journal_pads_centre_the_shaft_and_respond_to_rotation():
    kwargs = dict(porous=POROUS, ps=PS)
    film = core.journal_pads(20e-3, 30e-3, 12e-6, 3, np.deg2rad(100.0), **kwargs)
    centred = core.solve_static(film, np.zeros(4))
    # Three equal pads at 120°: no net force on a centred shaft.
    # 1e-3 N against a pad force of several hundred newtons (2e-5 measured:
    # rounding of the rotated node positions).
    assert np.abs(centred.wrench[:2]).max() < 1e-3
    K = core.stiffness(film, np.zeros(4))
    assert K[0, 0] > 0.0
    # 1e-3: three-fold symmetry makes the radial stiffness isotropic, up to
    # the mesh of each pad.
    assert K[0, 0] == pytest.approx(K[1, 1], rel=1e-3)
    spinning = core.journal_pads(
        20e-3, 30e-3, 12e-6, 3, np.deg2rad(100.0), omega=3000.0, **kwargs
    )
    state = core.solve_static(spinning, [5e-6, 0.0, 0.0, 0.0])
    assert state.force("x") < 0.0 and abs(state.force("y")) > 1e-3 * abs(
        state.force("x")
    )
    with pytest.raises(ValueError, match="fit in one turn"):
        core.journal_pads(20e-3, 30e-3, 12e-6, 4, np.deg2rad(100.0), **kwargs)


def test_pad_taper_tilts_each_pad_and_converging_pads_carry_more_when_turning():
    """Taper is the rise of the gap across a pad; the smallest gap stays put."""
    omega, h, taper = 2000.0, 5e-6, 4e-6

    def pads(value):
        return core.thrust_pads(
            10e-3, 25e-3, 3, np.deg2rad(100.0), porous=POROUS, ps=PS, taper=value,
            velocity=lambda x: (-omega * x[1], omega * x[0]),
        )  # fmt: skip

    converging, diverging, flat = pads(taper), pads(-taper), pads(0.0)
    gap = converging.gap(converging.basis.doflocs, [h, 0.0, 0.0])
    # 1e-9 m: the pad edges are mesh nodes.
    assert gap.min() == pytest.approx(h, abs=1e-9)
    assert gap.max() == pytest.approx(h + taper, abs=1e-9)
    loads = {
        name: core.solve_static(film, [h, 0.0, 0.0]).force("h")
        for name, film in (("in", converging), ("out", diverging), ("flat", flat))
    }
    # The runner turns toward +theta: a gap that closes that way builds
    # pressure, one that opens loses it. Both have a larger mean gap than
    # the flat pad, so both carry less than it.
    assert loads["flat"] > loads["in"] > loads["out"] > 0.0
    # Equal pads, equally tilted: still no net moment. 1e-6 N·m against 1 N·m per pad.
    state = core.solve_static(converging, [h, 0.0, 0.0])
    assert np.abs(state.wrench[1:]).max() < 1e-6

    # Radial taper: positive closes the gap toward the outer radius.
    radial = core.thrust_pads(
        10e-3, 25e-3, 3, np.deg2rad(100.0), porous=POROUS, ps=PS, taper_radial=taper
    )
    x = radial.basis.doflocs
    r = np.hypot(*x)
    g = radial.gap(x, [h, 0.0, 0.0])
    assert g[np.argmax(r)] == pytest.approx(h, abs=1e-9)
    assert g[np.argmin(r)] == pytest.approx(h + taper, abs=1e-9)


def test_journal_pad_taper_keeps_the_shaft_centred_and_follows_the_spin():
    kwargs = dict(porous=POROUS, ps=PS, omega=3000.0)
    stiffness = {}
    for name, taper in (("in", 4e-6), ("out", -4e-6)):
        film = core.journal_pads(
            20e-3, 30e-3, 12e-6, 3, np.deg2rad(100.0), taper=taper, **kwargs
        )
        centred = core.solve_static(film, np.zeros(4))
        # Three equal pads: no net force. 1e-3 N against hundreds per pad.
        assert np.abs(centred.wrench[:2]).max() < 1e-3
        assert centred.h_min == pytest.approx(12e-6, abs=1e-9)
        stiffness[name] = core.stiffness(film, np.zeros(4))[0, 0]
    assert (
        stiffness["in"] > stiffness["out"] > 0.0
    )  # converging with the spin is stiffer
    axial = core.journal_pads(
        20e-3,
        30e-3,
        12e-6,
        3,
        np.deg2rad(100.0),
        taper_axial=3e-6,
        porous=POROUS,
        ps=PS,
    )
    x = axial.basis.doflocs
    g = axial.gap(x, np.zeros(4))
    assert g[np.argmax(x[1])] == pytest.approx(12e-6, abs=1e-9)  # closes toward +z
    assert g[np.argmin(x[1])] == pytest.approx(15e-6, abs=1e-9)


@pytest.mark.slow
def test_journal_form_errors_keep_the_clearance_and_act_as_their_shape_says():
    """Conicity, out of roundness and crowning each add gap; none removes any."""
    R, L, c, size = 20e-3, 40e-3, 12e-6, 3e-6

    def journal(**form):
        return core.journal(
            R, L, c, porous=POROUS, ps=PS, n_circ=48, shape=core.bore_form(R, L, **form)
        )

    assert core.bore_form(R, L) is None  # a perfect cylinder needs no shape
    round_bore = core.stiffness(journal(), np.zeros(4))
    for form in (
        {"conicity": size},
        {"conicity": -size},
        {"roundness": size, "lobes": 2},
        {"roundness": size, "lobes": 3, "lobe_angle": 0.4},
        {"crowning": size},
        {"crowning": -size},
    ):
        film = journal(**form)
        gap = film.gap(film.basis.doflocs, np.zeros(4))
        # 1e-9 m: tight spots and far ends are mesh nodes, or within one
        # element of one for the rotated lobes.
        assert gap.min() == pytest.approx(c, abs=2e-8), form
        assert gap.max() == pytest.approx(c + size, abs=2e-8), form
        # More gap somewhere, so more flow and less stiffness than a round bore.
        state = core.solve_static(film, np.zeros(4))
        assert state.flow_supply > core.solve_static(journal(), np.zeros(4)).flow_supply
        assert core.stiffness(film, np.zeros(4))[0, 0] < round_bore[0, 0]

    # An oval bore is stiffer across its tight spots (on the x axis) than
    # along its wide ones; three lobes leave the stiffness the same all round.
    oval = core.stiffness(journal(roundness=size, lobes=2), np.zeros(4))
    assert oval[0, 0] > 1.03 * oval[1, 1]
    three = core.stiffness(journal(roundness=size, lobes=3), np.zeros(4))
    # 1e-3: three-fold symmetry, up to the mesh.
    assert three[0, 0] == pytest.approx(three[1, 1], rel=1e-3)
    # Turning the oval by 90° swaps the two directions.
    turned = core.stiffness(
        journal(roundness=size, lobes=2, lobe_angle=np.pi / 2), np.zeros(4)
    )
    assert turned[1, 1] == pytest.approx(oval[0, 0], rel=1e-3)

    # A cone couples sideways motion to tilt (the tight end pushes harder);
    # a round or crowned bore, symmetric about its middle, does not.
    cone = core.stiffness(journal(conicity=size), np.zeros(4))
    crowned = core.stiffness(journal(crowning=size), np.zeros(4))
    scale = np.sqrt(cone[0, 0] * cone[3, 3])
    assert abs(cone[3, 0]) > 0.02 * scale
    assert abs(crowned[3, 0]) < 1e-6 * scale
    # The cone opens toward +z, so reversing it reverses the coupling.
    reversed_cone = core.stiffness(journal(conicity=-size), np.zeros(4))
    assert reversed_cone[3, 0] == pytest.approx(-cone[3, 0], rel=1e-6)
    with pytest.raises(ValueError, match="lobes"):
        core.bore_form(R, L, roundness=size, lobes=2.5)


def test_journal_form_errors_are_case_fields():
    from openairbearing.core import cases

    case = cases.case_from_dict(
        {"kind": "journal", "roundness": 2e-6, "lobes": 3, "crowning": -1e-6}
    )
    assert case.lobes == 3 and isinstance(case.lobes, int)
    film = case.film()
    assert film.gap(film.basis.doflocs, np.zeros(4)).max() > case.clearance + 2e-6
    with pytest.raises(ValueError, match="Lobes must be one of"):
        cases.case_from_dict({"kind": "journal", "lobes": 5})
    pads = cases.case_from_dict({"kind": "journal_pads", "conicity": 2e-6}).film()
    assert pads.gap(pads.basis.doflocs, np.zeros(4)).max() == pytest.approx(
        14e-6, abs=1e-8
    )


def test_journal_mesh_carries_node_lines_at_marked_axial_positions():
    from openairbearing.core import meshes

    marks = (-8e-3, -5e-3, 5e-3, 8e-3)
    film = core.journal(
        10e-3, 20e-3, 8e-6, porous=POROUS, ps=PS, n_circ=12, n_axial=16,
        axial_marks=marks,
    )  # fmt: skip
    z = np.unique(np.round(film.basis.doflocs[1], 12))
    assert all(np.any(np.isclose(z, mark, atol=1e-12)) for mark in marks)
    assert z[0] == pytest.approx(-10e-3) and z[-1] == pytest.approx(10e-3)
    # The film itself is the same bearing: 1 % on the load of an eccentric
    # shaft against the unmarked mesh (the node lines moved a little).
    plain = core.journal(
        10e-3, 20e-3, 8e-6, porous=POROUS, ps=PS, n_circ=12, n_axial=16
    )
    q = [3e-6, 0.0, 0.0, 0.0]
    assert core.solve_static(film, q).force("x") == pytest.approx(
        core.solve_static(plain, q).force("x"), rel=0.01
    )
    with pytest.raises(ValueError, match="not inside the mesh"):
        meshes.marked(np.linspace(0.0, 1.0, 5), [1.5])
    with pytest.raises(ValueError, match="more marks than|too few node lines"):
        meshes.marked(np.linspace(0.0, 1.0, 4), [0.4, 0.5, 0.6])


def test_what_a_user_of_the_core_needs_is_exported_at_the_top():
    from openairbearing.core import film, gas, meshes

    assert all(hasattr(core, name) for name in core.__all__)
    assert len(set(core.__all__)) == len(core.__all__)
    assert core.free_flow is film.free_flow
    assert core.ideal_gas is gas.ideal_gas and core.PRESETS is gas.PRESETS
    for name in ("free_flow", "ideal_gas", "PRESETS"):
        assert name in core.__all__, name
    # Every name the module docstring promises is there.
    for name in (
        "gas_at",
        "ideal_gas",
        "real_gas",
        "PRESETS",
        "Porous",
        "stiffness",
        "free_flow",
        "cases",
        "porous_body",
        "reference",
        "restrictor",
    ):
        assert f"``{name}``" in core.__doc__ and name in core.__all__, name
    # geometry.py uses meshes.marked: public, so listed.
    assert "marked" in meshes.__all__
    assert all(hasattr(meshes, name) for name in meshes.__all__)
