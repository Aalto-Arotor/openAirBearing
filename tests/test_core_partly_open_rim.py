"""A rim open from the film face down to a depth, sealed below it.

The restrictor is glued into its housing over the part of its side next
to the back and open over the rest (``Porous.rim_open_depth``). Each
tolerance is stated next to its assertion with the reason for it.
"""

import dataclasses

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from openairbearing import core
from openairbearing.core import restrictor

PS, PA = 0.5e6, 101325.0
RADIUS, HP = 18.5e-3, 4.5e-3
KAPPA = 1.5e-15
# Luong 2004: the 0.75 mm of the side next to the back glued, the rest open
OPEN = 3.75e-3
BODY = core.Porous(kappa=KAPPA, hp=HP, model="volume")


def _solve(porous, h=6e-6, nrefs=3, rings=()):
    film = core.circular_pad(RADIUS, porous=porous, ps=PS, nrefs=nrefs, rings=rings)
    return core.solve_static(film, [h, 0.0, 0.0])


def _graded(knots, size, grow):
    """Cell edges through the knots, cells growing by grow from size at each."""
    edges = [knots[0]]
    for a, b in zip(knots[:-1], knots[1:], strict=True):
        front, back, total, near, far = [], [], 0.0, size, size
        while total < b - a or len(front) + len(back) < 2:
            if near <= far:
                front.append(near)
                total, near = total + near, near * grow
            else:
                back.append(far)
                total, far = total + far, far * grow
        h = np.array(front + back[::-1])
        edges.extend(a + (b - a) * np.cumsum(h) / h.sum())
    return np.array(edges)


def _darcy_disc(depth, ratio=1.0, feed=None, size=5e-6, grow=1.08):
    """(supply, rim) mass flow of an axisymmetric porous disc, kg/s.

    Written separately from restrictor.py: a finite-volume solution of
    div(K grad phi) = 0 on cells in (r, z), z the depth below the face, with
    K = kappa·diag(ratio, 1). The face is at ambient, the back at supply
    pressure out to the radius feed (None: all of it) and sealed beyond, the
    side at ambient from the face down to depth and sealed below it. Cells
    are graded toward every place where a boundary condition changes.
    """
    gas = core.AIR
    phi_s, phi_a = float(gas.phi(PS)), float(gas.phi(PA))
    r = _graded([0.0, RADIUS] if feed is None else [0.0, feed, RADIUS], size, grow)
    z = _graded(sorted({0.0, depth, HP}), size, grow)
    nr, nz = r.size - 1, z.size - 1
    rc, zc, dr, dz = (r[1:] + r[:-1]) / 2, (z[1:] + z[:-1]) / 2, np.diff(r), np.diff(z)
    area = np.pi * (r[1:] ** 2 - r[:-1] ** 2)
    cell = np.arange(nr * nz).reshape(nr, nz)
    pairs = [  # conductance between neighbouring cells, m³
        (cell[:-1], cell[1:], ratio * KAPPA * 2 * np.pi * r[1:-1, None] * dz
         / np.diff(rc)[:, None]),
        (cell[:, :-1], cell[:, 1:], KAPPA * area[:, None] / np.diff(zc)[None, :]),
    ]  # fmt: skip
    fed = np.ones(nr, bool) if feed is None else rc < feed
    held = [  # (cells, conductance to the boundary, phi there)
        (cell[:, 0], KAPPA * area / (dz[0] / 2), phi_a),
        (cell[:, -1], KAPPA * area / (dz[-1] / 2) * fed, phi_s),
        (cell[-1, :], ratio * KAPPA * 2 * np.pi * RADIUS * dz / (dr[-1] / 2)
         * (zc < depth), phi_a),
    ]  # fmt: skip
    rows, cols, vals = [], [], []
    for a, b, g in pairs:
        a, b, g = a.ravel(), b.ravel(), g.ravel()
        rows += [a, b, a, b]
        cols += [b, a, a, b]
        vals += [-g, -g, g, g]
    rhs = np.zeros(nr * nz)
    for c, g, phi in held:
        rows.append(c)
        cols.append(c)
        vals.append(g)
        np.add.at(rhs, c, g * phi)
    A = sp.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(nr * nz, nr * nz),
    )
    phi = spsolve(A, rhs)
    (_, _, _), (back, g_back, _), (side, g_side, _) = held
    return float(g_back @ (phi_s - phi[back])), float(g_side @ (phi[side] - phi_a))


@pytest.mark.parametrize(
    ("depth", "ratio", "feed"),
    [(OPEN, 1.0, None), (1.5e-3, 4.0, None), (OPEN, 1.0, RADIUS - 3e-3)],
)
def test_flow_through_a_partly_open_rim_matches_an_axisymmetric_darcy_solution(
    depth, ratio, feed
):
    """A gap of 1 mm leaves the film at ambient (its pressure rises by a few
    parts in a million): the restrictor alone, between supply, face and rim."""
    # The finite-volume reference converges at first order in the cell size,
    # its error being set by the corner where the seal begins: between cells
    # of 10 and 5 µm its flows moved by 0.06 % at most, so the extrapolation
    # from the two is good to a few parts in ten thousand.
    coarse = _darcy_disc(depth, ratio, feed, size=10e-6, grow=1.1)
    fine = _darcy_disc(depth, ratio, feed)
    supply, rim = (2 * f - c for f, c in zip(fine, coarse, strict=True))
    feed_area = None if feed is None else (lambda x: np.hypot(x[0], x[1]) < feed)
    porous = dataclasses.replace(
        BODY, rim_open=True, rim_open_depth=depth, inplane_ratio=ratio,
        feed_area=feed_area,
    )  # fmt: skip
    state = _solve(porous, h=1e-3, rings=() if feed is None else (feed,))
    # 1 % and 2.5 %: measured 0.45 %, 0.08 % and 0.58 % for the supply,
    # 1.1 %, 0.57 % and 1.6 % for the rim. The film mesh (nrefs=3) at the rim
    # and at the edge of the feed sets them: on the first case they fell to
    # 0.12 % and 0.29 % at nrefs=4 and 0.06 % and 0.15 % at 5, but at 5
    # only with the elements at the seal of 40 µm; with 300 µm they stayed
    # at 0.3 % and 0.7 %.
    assert state.flow_supply == pytest.approx(supply, rel=0.01)
    assert state.flow_out["restrictor_rim"] == pytest.approx(rim, rel=0.025)
    assert abs(state.mass_imbalance) < 1e-9


def test_open_over_the_whole_thickness_is_the_open_rim_and_near_the_face_the_sealed():
    def margin(x):
        return np.hypot(x[0], x[1]) < RADIUS - 2e-3

    # The whole height open, given or not, is one and the same model: the
    # same mesh and the same nodes held, so the same numbers to the bit.
    left = _solve(dataclasses.replace(BODY, rim_open=True, feed_area=margin))
    given = _solve(
        dataclasses.replace(BODY, rim_open=True, feed_area=margin, rim_open_depth=HP)
    )
    assert given.flow_supply == left.flow_supply
    assert given.flow_out == left.flow_out
    assert np.array_equal(given.p, left.p)

    # Open over less and less of the side next to the face, with the whole
    # back fed, the pad tends to the one with a sealed rim. Supply flow above
    # it measured 0.87 % at 0.3 mm, 0.031 % at 30 µm and 0.0087 % at 10 µm,
    # the load below it by 0.49 %, 0.024 % and 0.0070 %.
    sealed = _solve(BODY)
    excess = []
    for depth in (300e-6, 30e-6, 10e-6):
        state = _solve(dataclasses.replace(BODY, rim_open=True, rim_open_depth=depth))
        assert state.flow_supply > sealed.flow_supply
        assert state.force("h") < sealed.force("h")
        excess.append(state.flow_supply / sealed.flow_supply - 1.0)
    assert excess[0] > excess[1] > excess[2]
    # 5e-4: twice the excess measured at 30 µm, against 0.87 % at 0.3 mm
    assert excess[1] < 5e-4


def test_rim_and_supply_flow_rise_with_the_open_depth():
    flows = []
    for depth in (0.5e-3, 1.5e-3, 2.5e-3, OPEN, 4.4e-3):
        state = _solve(dataclasses.replace(BODY, rim_open=True, rim_open_depth=depth))
        flows.append((state.flow_supply, state.flow_out["restrictor_rim"]))
        assert abs(state.mass_imbalance) < 1e-9
    supply, rim = np.array(flows).T
    assert np.all(np.diff(supply) > 0.0) and np.all(np.diff(rim) > 0.0)
    # The open depth has a level of the depth mesh of its own, so the side
    # changes from open to sealed there and not at the level nearest to it.
    vol = state.restrictor
    held = np.unique(vol.depth[vol.rim // vol.n2])
    assert held.max() == pytest.approx(4.4e-3, rel=1e-12)
    # The grading elsewhere is kept: the element at the face is about 40 µm
    # either way (each piece is scaled to fill its part of the thickness;
    # measured 39.9 against 39.0 µm, so 10 %).
    edges = restrictor.depth_edges([HP], marks=(OPEN,))
    plain = restrictor.depth_edges([HP])
    assert edges[1] == pytest.approx(plain[1], rel=0.1)
    assert np.any(np.isclose(edges, OPEN, rtol=1e-12))


def test_what_a_partly_open_rim_does_not_cover_is_refused():
    # The whole back fed and the rim open down to it: supply and ambient meet
    # along an edge, as before.
    for depth in (None, HP):
        with pytest.raises(ValueError, match="stop short of the rim") as refused:
            _solve(dataclasses.replace(BODY, rim_open=True, rim_open_depth=depth))
        assert "rim_open_depth" in str(refused.value)
    # a depth that is not in the restrictor
    for depth in (0.0, -1e-3, 1.01 * HP):
        with pytest.raises(ValueError, match="at most the restrictor thickness"):
            _solve(dataclasses.replace(BODY, rim_open=True, rim_open_depth=depth))
    with pytest.raises(ValueError, match="one number"):
        _solve(
            dataclasses.replace(
                BODY, rim_open=True, rim_open_depth=lambda x: 1e-3 + 0 * x[0]
            )
        )
    # the free flow, which part of the gas would bypass through the side
    film = core.circular_pad(
        RADIUS,
        porous=dataclasses.replace(BODY, rim_open=True, rim_open_depth=OPEN),
        ps=PS,
    )
    with pytest.raises(ValueError, match="open rim"):
        core.free_flow(film)
    # the bushing, whose two faces have no rim of their own
    bushing = core.cases.ThrustBushing()
    with pytest.raises(NotImplementedError, match="does not take"):
        dataclasses.replace(
            bushing, porous=dataclasses.replace(bushing.porous, rim_open_depth=1e-3)
        ).film()


def test_a_shallow_open_rim_gets_its_totals_right_and_its_rim_share_from_the_mesh():
    """Open 10 µm deep, a quarter of the first depth element and far less
    than the in-plane element along the rim (millimetres at nrefs 3 and 4):
    supply and load converge, the share of the rim in the outflow does not."""
    porous = dataclasses.replace(BODY, rim_open=True, rim_open_depth=10e-6)
    coarse, fine = _solve(porous, nrefs=3), _solve(porous, nrefs=4)
    # The totals: from nrefs 3 to 4 the supply flow moved by 1.5e-5 of
    # itself and the load by 1.4e-4 (a sealed rim moves its load by 1.1e-4
    # over the same step); 1e-4 and 1e-3 leave a margin of six to seven.
    assert fine.flow_supply == pytest.approx(coarse.flow_supply, rel=1e-4)
    assert fine.force("h") == pytest.approx(coarse.force("h"), rel=1e-3)
    # The rim share is the mesh's: 1.70 % of the supply at nrefs 3, 0.75 % at
    # 4 and 0.59 % at 5 (1.49 %, 0.46 % and 0.19 % for a depth of 1.1 µm),
    # falling with the in-plane element along the rim. 1.5 is below the
    # measured ratio of 2.3 and well away from the 1 of a converged share.
    share = [s.flow_out["restrictor_rim"] / s.flow_supply for s in (coarse, fine)]
    assert share[1] > 0.0 and share[0] / share[1] > 1.5


@pytest.mark.slow
def test_a_thin_seal_next_to_a_fed_back_converges_with_the_film_mesh_along_the_rim():
    """Sealed over only 30 µm next to a back fed up to the rim: supply and
    the open side come close, and the error is set by that band against the
    in-plane element along the rim (millimetres), which refinement shrinks."""
    band = 30e-6
    depth = HP - band
    # The reference as in the first test, with cells of a quarter and an
    # eighth of the band so that they resolve it; between the two its supply
    # and rim flows moved by 0.58 % and 0.88 %, so the extrapolation is good
    # to a few tenths of a percent, small against what is checked here.
    coarse = _darcy_disc(depth, size=band / 4, grow=1.1)
    fine = _darcy_disc(depth, size=band / 8)
    supply, rim = (2 * f - c for f, c in zip(fine, coarse, strict=True))
    porous = dataclasses.replace(BODY, rim_open=True, rim_open_depth=depth)
    errors = []
    for nrefs in (3, 4):
        state = _solve(porous, h=1e-3, nrefs=nrefs)
        errors.append(
            (
                state.flow_supply / supply - 1.0,
                state.flow_out["restrictor_rim"] / rim - 1.0,
            )
        )
    (s3, r3), (s4, r4) = errors
    # Measured: supply +10.2 % at nrefs 3 and +1.8 % at 4 (+0.62 % at 5),
    # rim +15.3 % and +2.7 %, about 1.6 times the supply. Over bands of
    # 750, 300, 100, 30 µm the supply error at nrefs 3 is +0.45, +0.98,
    # +2.5, +10.2 %: smooth in the band, with no step at any size of the
    # depth elements. On the pad at a 6 µm gap (no reference, only the
    # change between meshes) the supply flow for this band went 6.54, 5.97,
    # 5.89e-5 kg/s at nrefs 3, 4, 5 (11 % from 3 to 5), and for 10 µm 9.92,
    # 7.27, 6.92e-5: steps that shrink, the same convergence as here.
    # The bounds: a fall by more than three (measured 5.6 and 5.7) and
    # about 1.5 times each error measured.
    assert 0.0 < s4 < s3 / 3 and s3 < 0.15 and s4 < 0.03
    assert 0.0 < r4 < r3 / 3 and r3 < 0.23 and r4 < 0.045


def test_an_open_depth_given_with_a_sealed_rim_is_refused():
    sealed = _solve(BODY)
    with pytest.raises(ValueError, match="needs rim_open=True"):
        _solve(dataclasses.replace(BODY, rim_open_depth=1e-3))
    # The thickness, which the depth follows and a form may send, is no open
    # part: the same sealed rim to the bit.
    state = _solve(dataclasses.replace(BODY, rim_open_depth=HP))
    assert state.flow_supply == sealed.flow_supply
    assert np.array_equal(state.p, sealed.p)


def test_a_case_form_takes_a_rim_glued_next_to_the_back():
    """The whole back is fed in a case form, so an open rim needs the seal."""
    rows = {row["path"]: row for row in core.cases.describe("circular_pad")}
    row = rows["porous.rim_open_depth"]
    assert row["follows"] == "porous.hp" and "sealed" in row["help"]
    case = core.cases.CircularPad(mesh_refinements=3)
    case = core.cases.set_path(case, "porous.model", "volume")
    case = core.cases.set_path(case, "porous.rim_open", True)
    case = core.cases.set_path(case, "porous.rim_open_depth", 0.75 * case.porous.hp)
    state = core.solve_static(case.film(), [6e-6, 0.0, 0.0])
    assert state.flow_out["restrictor_rim"] > 0.0


@pytest.mark.slow
def test_whole_back_fed_with_a_partly_open_rim_converges_with_the_mesh():
    """The corner where the seal of the rim ends is singular, as the edge of
    a feed is; the flow past it still has a limit."""
    porous = dataclasses.replace(BODY, rim_open=True, rim_open_depth=OPEN)
    kwdefaults = restrictor.depth_edges.__kwdefaults__

    def solve(nrefs, mark):
        restrictor.depth_edges.__kwdefaults__ = {**kwdefaults, "mark": mark}
        try:
            state = _solve(porous, nrefs=nrefs)
        finally:
            restrictor.depth_edges.__kwdefaults__ = kwdefaults
        return np.array(
            [state.flow_supply, state.flow_out["restrictor_rim"], state.force("h")]
        )

    coarse, fine, finer = solve(3, 40e-6), solve(4, 40e-6), solve(4, 20e-6)
    # The film mesh: from nrefs 3 to 4 supply and rim flow moved by 0.42 %
    # and 0.70 %, the load by 0.016 %; from 4 to 5 by 0.079 %, 0.13 % and
    # 0.002 %, about five times less at each step.
    assert fine == pytest.approx(coarse, rel=0.01)
    # The elements at the seal: 40 µm against 20 µm moved the flows by
    # 0.005 % at most at nrefs 4 (80 against 40 µm by 0.06 %).
    assert finer == pytest.approx(fine, rel=5e-4)
