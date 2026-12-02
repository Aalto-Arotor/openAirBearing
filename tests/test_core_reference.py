"""Closed forms against the finite-element solver, including a non-ideal gas."""

import dataclasses

import numpy as np
import pytest

from openairbearing import core
from openairbearing.core import reference

PS = 0.5e6
POROUS = core.Porous(kappa=1.5e-15, hp=4e-3, slip=0.3)


class StiffGas:
    """rho = p / (R T (1 + b p)): compressibility factor Z = 1 + b p."""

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
        phi = np.asarray(phi, dtype=float)
        p = np.sqrt(2 * self.R * self.T * self.mu0 * phi)
        for _ in range(50):  # Newton on phi(p) = phi
            p = p - (self.phi(p) - phi) / self.dphi_dp(p)
        return p


@pytest.mark.parametrize("gas", [core.AIR, core.HYDROGEN, StiffGas()])
@pytest.mark.parametrize("h", [1e-6, 5e-6, 15e-6])
def test_circular_pad_closed_form_matches_the_solver(gas, h):
    R = 18.5e-3
    exact = reference.circular_pad(R, h, porous=POROUS, ps=PS, gas=gas)
    state = core.solve_static(
        core.circular_pad(R, porous=POROUS, ps=PS, gas=gas), [h, 0.0, 0.0]
    )
    # 2e-3: mesh error of the default graded disc, largest at 1 µm.
    assert state.force("h") == pytest.approx(exact.load, rel=2e-3)
    assert state.flow_supply == pytest.approx(exact.flow_supply, rel=2e-3)


def test_annular_pad_and_strip_closed_forms_match_the_solver():
    a, b, h, p_inner = 10e-3, 25e-3, 6e-6, 0.2e6
    exact = reference.annular_pad(a, b, h, porous=POROUS, ps=PS, p_inner=p_inner)
    state = core.solve_static(
        core.annular_pad(a, b, porous=POROUS, ps=PS, p_inner=p_inner), [h, 0.0, 0.0]
    )
    # 1e-3: graded 96 x 16 curved mesh.
    assert state.force("h") == pytest.approx(exact.load, rel=1e-3)
    assert state.flow_supply == pytest.approx(exact.flow_supply, rel=1e-3)

    width, length = 40e-3, 10e-3
    exact = reference.strip(width, h, porous=POROUS, ps=PS)
    film = core.rectangular_pad(
        width, length, porous=POROUS, ps=PS, open_edges=("left", "right"), ny=2
    )
    state = core.solve_static(film, [h, 0.0, 0.0])
    # 1e-4: one-dimensional and smooth; the strip result is per metre.
    assert state.force("h") == pytest.approx(exact.load * length, rel=1e-4)
    assert state.flow_supply == pytest.approx(exact.flow_supply * length, rel=1e-4)


def test_closed_forms_stay_finite_for_very_thin_films():
    """m R is about 7000 at 50 nm, far past where I0 overflows."""
    pad = reference.circular_pad(18.5e-3, 50e-9, porous=POROUS, ps=PS)
    ring = reference.annular_pad(10e-3, 25e-3, 50e-9, porous=POROUS, ps=PS)
    band = reference.strip(40e-3, 50e-9, porous=POROUS, ps=PS)
    for flat in (pad, ring, band):
        assert np.all(np.isfinite(flat.p)) and np.isfinite(flat.load)
    # The film is at supply pressure almost everywhere: load -> (ps - pa) A.
    area = np.pi * 18.5e-3**2
    assert pad.load == pytest.approx((PS - 101325.0) * area, rel=1e-2)


def test_reference_stiffness_matches_the_solver():
    R, h = 18.5e-3, 6e-6
    k = reference.stiffness(reference.circular_pad, h, R, porous=POROUS, ps=PS)
    K = core.stiffness(core.circular_pad(R, porous=POROUS, ps=PS), [h, 0.0, 0.0])
    # 2e-3: mesh error of the load, amplified by differentiation.
    assert K[0, 0] == pytest.approx(k, rel=2e-3)


@pytest.mark.parametrize(
    "option, named",
    [
        ({"feed_area": lambda x: np.hypot(x[0], x[1]) < 5e-3}, "feed_area"),
        ({"face_seal": lambda x: x[0] < 0.0}, "face_seal"),
        ({"curvature": 50.0}, "curvature"),
        ({"model": "volume"}, "model='volume'"),
        ({"equivalent_clearance": lambda x: 1e-6 + 0.0 * x[0]}, "equivalent_clearance"),
    ],
)
def test_closed_forms_refuse_what_they_do_not_cover_and_name_it(option, named):
    """Column model, flat wall, whole back fed, whole face open: nothing else."""
    porous = dataclasses.replace(POROUS, **option)
    for solution, size in (
        (reference.circular_pad, (18.5e-3,)),
        (reference.annular_pad, (10e-3, 25e-3)),
        (reference.strip, (40e-3,)),
    ):
        with pytest.raises(ValueError, match=named):
            solution(*size, 6e-6, porous=porous, ps=PS)
    with pytest.raises(ValueError, match=named):
        reference.stiffness(reference.circular_pad, 6e-6, 18.5e-3, porous=porous, ps=PS)


def test_closed_forms_take_what_changes_nothing_in_the_column_model():
    exact = reference.circular_pad(18.5e-3, 6e-6, porous=POROUS, ps=PS)
    # A sleeve restrictor that curved() left flat, and the options that only
    # the volume model reads.
    for same in (
        POROUS.curved(20e-3, "flat"),
        dataclasses.replace(POROUS, inplane_ratio=4.0, rim_open=True),
    ):
        assert reference.circular_pad(18.5e-3, 6e-6, porous=same, ps=PS).load == (
            exact.load
        )
    # A restrictor marked for the volume model: the column answer is given
    # only when it is asked for.
    marked = dataclasses.replace(POROUS, model="volume")
    asked = dataclasses.replace(marked, model="column")
    assert reference.circular_pad(18.5e-3, 6e-6, porous=asked, ps=PS).load == exact.load
