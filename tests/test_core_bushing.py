"""Thrust bushing: the coupled corner and its channel.

Each tolerance is stated next to its assertion with the reason for it.
"""

import dataclasses

import numpy as np
import pytest

from openairbearing import core

Q = np.array([4e-6, -2e-6, 1e-6, 3e-5, -2e-5, 0.0])  # eccentric, lifted, tilted

# New Way S253502-like bushing.
GEOMETRY = dict(
    bore_diameter=35.020e-3,
    shaft_diameter=35.000e-3,
    length=66.68e-3,
    thrust_diameter=76.2e-3,
    thrust_gap=3.81e-6,
)
JOURNAL = core.Porous(5e-15, 3e-3)
THRUST = core.Porous(5e-15, 4.5e-3)
PS, PA = 101325.0 + 0.43e6, 101325.0
GAS = core.IdealGas("air", mu0=1.85e-5)

# Recorded values of the sharp-corner model at Q, from an independent
# solver of the same equations on the same mesh: Fx, Fy, Fz [N], Mx, My
# [N·m], and flows in L/min of free air.
SHARP_LOADS = [-43.91195667220557, 62.67851702810871, -1449.16928630564,
             -4.41105362282546, -1.6968799002753217]  # fmt: skip
SHARP_FLOW = 7.444268980712236
SHARP_OUTFLOW = {"thrust_edge": 1.5186464950019647, "journal_edge": 5.925600008540852}


def _bushing(**overrides):
    kwargs = dict(
        **GEOMETRY,
        porous_journal=JOURNAL,
        porous_thrust=THRUST,
        ps=PS,
        pa=PA,
        gas=GAS,
        wall="flat",  # as the model that the recorded numbers come from
    )
    kwargs.update(overrides)
    return core.thrust_bushing(**kwargs)


def _corner_pressure(film, state):
    return state.p[np.abs(film.basis.doflocs[0]) < 1e-12]


def test_sharp_corner_reproduces_the_recorded_values():
    """Same mesh and equations as the recorded solution, different solver."""
    state = core.solve_static(_bushing(rotor_round=0.0, bushing_chamfer=0.0), Q)

    # 1e-5: the two discretise the same equation in p² and in p; measured
    # difference is below 1e-6 on this mesh.
    np.testing.assert_allclose(state.wrench[:5], SHARP_LOADS, rtol=1e-5)
    assert state.flow_normal * 6e4 == pytest.approx(SHARP_FLOW, rel=1e-5)
    to_lpm = 6e4 / float(core.AIR.rho(101325.0))
    for edge in ("thrust_edge", "journal_edge"):
        # 1e-4: the old edge flows come from the p² residual, ours from p.
        assert state.flow_out[edge] * to_lpm == pytest.approx(
            SHARP_OUTFLOW[edge], rel=1e-4
        )


def test_corner_channel_has_the_cross_section_of_chamfer_minus_round():
    c, r = 0.5e-3, 0.2e-3
    a = np.linspace(0.0, c, 200001)
    relief = core.corner_relief(a, r, c)
    area = 2.0 * np.trapezoid(relief, a)  # two legs

    # 1e-6: trapezoid rule on a smooth integrand.
    assert area == pytest.approx(c**2 / 2 - r**2 * (1 - np.pi / 4), rel=1e-6)
    assert relief.min() >= 0.0  # the round clears the chamfer everywhere
    assert relief[0] == pytest.approx(0.5 * (c - r))


def test_corner_channel_evens_out_the_corner_pressure():
    """The channel carries flow around the shaft, so an eccentric shaft sees an
    almost uniform corner pressure; a sharp corner does not."""
    sharp = _bushing(rotor_round=0.0, bushing_chamfer=0.0)
    relieved = _bushing()  # 0.2 mm round, 0.5 mm chamfer
    p_sharp = _corner_pressure(sharp, core.solve_static(sharp, Q))
    state = core.solve_static(relieved, Q)
    p_relieved = _corner_pressure(relieved, state)

    # Measured: 1.0 kPa of variation sharp, 0.02 kPa with the channel.
    assert np.ptp(p_relieved) < 0.1 * np.ptp(p_sharp)
    # 1e-9: discrete conservation, checks convergence with the large gap ratio.
    assert abs(state.mass_imbalance) < 1e-9
    # The channel is 1 mm of a 87 mm film: mean corner pressure moves little.
    assert p_relieved.mean() == pytest.approx(p_sharp.mean(), rel=0.01)


def test_vented_corner_carries_no_load_coupling_and_vents_gas():
    vented = _bushing(vented=True, rotor_round=0.0, bushing_chamfer=0.0)
    state = core.solve_static(vented, np.zeros(6))

    assert state.flow_out["vent"] > 0.0
    assert abs(state.mass_imbalance) < 1e-9
    # Centred and vented, the thrust face is a plain annulus with both edges
    # at ambient. 1e-3: different meshes of the same face.
    annulus = core.annular_pad(
        0.5 * GEOMETRY["bore_diameter"],
        0.5 * GEOMETRY["thrust_diameter"],
        porous=THRUST,
        ps=PS,
        gas=GAS,
    )
    load = core.solve_static(annulus, [GEOMETRY["thrust_gap"], 0.0, 0.0]).force("h")
    assert -state.force("z") == pytest.approx(load, rel=1e-3)


def test_rotation_adds_cross_coupling_to_the_journal_force():
    still = core.solve_static(_bushing(), [4e-6, 0.0, 0.0, 0.0, 0.0, 0.0])
    turning = core.solve_static(_bushing(omega=3000.0), [4e-6, 0.0, 0.0, 0.0, 0.0, 0.0])

    # Shaft displaced in +x: restoring force in -x, and with rotation a force
    # across the displacement. 1e-6 N: symmetry without rotation.
    assert still.force("x") < 0.0
    assert abs(still.force("y")) < 1e-6
    assert abs(turning.force("y")) > 1e-3 * abs(turning.force("x"))
    assert abs(turning.mass_imbalance) < 1e-9


# ------------------------------------------------- one-piece porous bushing

PIECE_GEOMETRY = (25e-3, 25e-3 - 2 * 10e-6, 30e-3, 50e-3, 10e-6)
PIECE_MESH = {"ps": 6e5, "n_theta": 12, "n_journal": 12, "n_thrust": 10, "n_corner": 1}


def _piece(construction, hp=3e-3, kappa=5e-15, **more):
    porous = core.Porous(kappa=kappa, hp=hp)
    return core.thrust_bushing(
        *PIECE_GEOMETRY, porous_journal=porous, construction=construction,
        **(PIECE_MESH | more),
    )  # fmt: skip


def test_monolithic_bushing_lets_gas_around_the_corner():
    q = [3e-6, 0.0, 2e-6, 0.0, 0.0, 0.0]
    bonded = core.solve_static(_piece("bonded"), q)
    one_piece = core.solve_static(_piece("monolithic"), q)
    assert one_piece.film.body is not None and bonded.film.body is None
    assert abs(one_piece.mass_imbalance) < 1e-8
    # In one piece the corner of the material is a short way from both backs
    # to the film: more flow than two sealed pieces pass.
    assert one_piece.flow_supply > 1.02 * bonded.flow_supply
    # The same bearing all the same: loads within 10 % of each other.
    assert one_piece.force("x") == pytest.approx(bonded.force("x"), rel=0.10)
    assert one_piece.force("z") == pytest.approx(bonded.force("z"), rel=0.10)


def test_monolithic_bushing_with_thin_walls_is_the_bonded_one():
    """With walls thin against the faces nothing moves along them inside the
    material, and the corner is a small part of it: the two constructions
    are then the same bearing."""
    hp = 0.3e-3
    thin = {"hp": hp, "kappa": 5e-15 * hp / 3e-3, "wall": "flat"}
    q = [3e-6, 0.0, 2e-6, 0.0, 0.0, 0.0]
    bonded = core.solve_static(_piece("bonded", **thin), q)
    one_piece = core.solve_static(_piece("monolithic", **thin), q)
    # 1 %: measured 0.4 % in the radial load, 0.01 % in the axial load and
    # 0.3 % in the flow; with 3 mm walls they differ by 2 to 5 %.
    assert one_piece.force("x") == pytest.approx(bonded.force("x"), rel=0.01)
    assert one_piece.force("z") == pytest.approx(bonded.force("z"), rel=0.01)
    assert one_piece.flow_supply == pytest.approx(bonded.flow_supply, rel=0.01)


def test_monolithic_bushing_says_what_it_cannot_do():
    skewed = core.Porous(kappa=5e-15, hp=3e-3, inplane_ratio=3.0)
    with pytest.raises(NotImplementedError, match="material axes"):
        core.thrust_bushing(
            *PIECE_GEOMETRY,
            porous_journal=skewed,
            construction="monolithic",
            **PIECE_MESH,
        )
    with pytest.raises(ValueError, match="sleeve wall is as thick"):
        _piece("monolithic", hp=20e-3)
    with pytest.raises(ValueError, match="construction must be"):
        _piece("glued")
    case = core.cases.ThrustBushing(
        construction="monolithic", n_theta=12, n_journal=12, n_thrust=10
    )
    assert case.film().body is not None


def test_monolithic_bushing_with_a_surface_layer():
    q = [3e-6, 0.0, 2e-6, 0.0, 0.0, 0.0]
    bare = core.solve_static(_piece("monolithic"), q)
    layered = core.Porous(
        kappa=5e-15, hp=3e-3, layer_flow_reduction=0.5,
        layer_thickness=25e-6,
    )  # fmt: skip
    film = core.thrust_bushing(
        *PIECE_GEOMETRY,
        porous_journal=layered,
        construction="monolithic",
        **PIECE_MESH,
    )
    state = core.solve_static(film, q)
    assert abs(state.mass_imbalance) < 1e-8
    # The same overall resistance of a column, half of it now at the face
    # where the gas can no longer spread: 3 % less flow here.
    assert state.flow_supply < 0.99 * bare.flow_supply
    assert 0.5 * bare.flow_supply < state.flow_supply < 2.0 * bare.flow_supply
    # with thin walls it is again the bonded bushing with the same layer
    hp = 0.3e-3
    thin = core.Porous(
        kappa=5e-15 * hp / 3e-3, hp=hp, layer_flow_reduction=0.5,
        layer_thickness=25e-6,
    )  # fmt: skip
    pair = [
        core.solve_static(
            core.thrust_bushing(
                *PIECE_GEOMETRY,
                porous_journal=thin,
                construction=kind,
                wall="flat",
                **PIECE_MESH,
            ),
            q,
        )
        for kind in ("bonded", "monolithic")
    ]
    # 5 %: the layer of the body has no thickness, while that of the column
    # is 25 µm of a 0.3 mm wall (8 % of it), and the corner as before
    # (measured 0.8 % in the axial load and 2.0 % in the flow).
    assert pair[1].force("z") == pytest.approx(pair[0].force("z"), rel=0.05)
    assert pair[1].flow_supply == pytest.approx(pair[0].flow_supply, rel=0.05)


def test_monolithic_bushing_with_inertial_flow():
    q = [3e-6, 0.0, 2e-6, 0.0, 0.0, 0.0]
    # coarser than PIECE_MESH: the effect is the same (flow ratio 0.18 against
    # 0.19) and the nonlinear solve costs a third of the time
    mesh = {"ps": 6e5, "n_theta": 8, "n_journal": 8, "n_thrust": 6, "n_corner": 1}
    coarse = core.Porous(kappa=2e-13, hp=3e-3, inertial_resistance=3e9)
    plain = dataclasses.replace(coarse, inertial_resistance=0.0)
    flows = []
    for porous in (coarse, plain):
        film = core.thrust_bushing(
            *PIECE_GEOMETRY,
            porous_journal=porous,
            construction="monolithic",
            **mesh,
        )
        state = core.solve_static(film, q)
        assert abs(state.mass_imbalance) < 1e-8
        flows.append(state.flow_supply)
    assert flows[0] < 0.95 * flows[1]  # inertia holds the flow back


def test_every_restrictor_option_reaches_the_bushing_or_is_refused():
    """Each face takes its own options; none is dropped without a word."""
    geometry = (25e-3, 25e-3 - 2 * 10e-6, 30e-3, 50e-3, 10e-6)
    mesh = {"ps": 6e5, "n_theta": 12, "n_journal": 12, "n_thrust": 10, "n_corner": 1}
    q = [3e-6, 0.0, 2e-6, 0.0, 0.0, 0.0]
    base = core.Porous(kappa=5e-15, hp=3e-3)

    def solve(porous=base, **more):
        film = core.thrust_bushing(*geometry, porous_journal=porous, **(mesh | more))
        state = core.solve_static(film, q)
        return state.flow_supply, state.force("z")

    reference = solve()
    # The wall of the bore curves the sleeve's flow and only the sleeve's.
    flat, inside = solve(wall="flat"), solve(wall="inside")
    assert flat[0] < reference[0] and inside[0] < flat[0]
    film = core.thrust_bushing(*geometry, porous_journal=base, **mesh)
    porous = film.porous.at(np.array([[-1e-3, 1e-3], [0.0, 0.0]]))  # thrust, bore
    assert porous.curvature[0] == 0.0 and porous.curvature[1] == pytest.approx(80.0)
    # Each of these options changes the result (it was silently dropped).
    for option in (
        {"equivalent_clearance": 5e-6},
        {"slip_coefficient": 0.5},
        {"inertial_resistance": 1e13},
    ):
        changed = solve(dataclasses.replace(base, **option))
        assert changed[0] != pytest.approx(reference[0], rel=1e-3), option
    # An option the bushing has no use for is refused.
    with pytest.raises(NotImplementedError, match="does not take"):
        solve(dataclasses.replace(base, rim_open=True))
    # The in-plane ratio is taken face by face by the volume model.
    volume = dataclasses.replace(base, model="volume")
    assert solve(dataclasses.replace(volume, inplane_ratio=3.0))[0] != pytest.approx(
        solve(volume)[0], rel=1e-3
    )
    # A spherical wall is refused on either face, also on the bore, whose
    # curvature the builder sets itself (it was required to match and then
    # dropped).
    seat = dataclasses.replace(base, spherical=True)
    for faces in (
        {"porous_journal": seat},
        {"porous_journal": seat, "wall": "flat"},
        {"porous_journal": base, "porous_thrust": seat},
    ):
        with pytest.raises(NotImplementedError, match="does not take .* spherical"):
            core.thrust_bushing(*geometry, **(mesh | faces))
    # The thrust face is flat, and both faces share one restrictor model.
    with pytest.raises(ValueError, match="no curvature"):
        core.thrust_bushing(
            *geometry, porous_journal=base,
            porous_thrust=base.curved(12.5e-3, "outside"), **mesh,
        )  # fmt: skip
    with pytest.raises(ValueError, match="share model"):
        core.thrust_bushing(
            *geometry, porous_journal=base,
            porous_thrust=dataclasses.replace(base, model="volume"), **mesh,
        )  # fmt: skip


# ------------------------------------- bonded bushing in the volume model

BONDED = {"ps": 6e5, "n_theta": 12, "n_journal": 12, "n_thrust": 10, "n_corner": 1}


def _bonded(model, ratio=1.0, hp=3e-3, kappa=5e-15, **more):
    """A bonded bushing whose two pieces differ in thickness."""
    journal = core.Porous(kappa=kappa, hp=hp, model=model, inplane_ratio=ratio)
    thrust = dataclasses.replace(journal, hp=1.5 * hp)
    return core.thrust_bushing(
        *PIECE_GEOMETRY, porous_journal=journal, porous_thrust=thrust,
        **(BONDED | more),
    )  # fmt: skip


@pytest.mark.parametrize("wall", ["outside", "flat"])
def test_bonded_volume_without_flow_along_the_faces_is_the_column_model(wall):
    q = [3e-6, 0.0, 2e-6, 0.0, 0.0, 0.0]
    column = core.solve_static(_bonded("column", wall=wall), q)
    volume = core.solve_static(_bonded("volume", ratio=1e-9, wall=wall), q)
    assert abs(volume.mass_imbalance) < 1e-9
    # 2e-4: the same equations once nothing moves along the faces; the
    # widening of the sleeve is integrated numerically in the volume and in
    # closed form in the column (measured 2e-5 in load, 5e-5 in flow).
    assert volume.force("x") == pytest.approx(column.force("x"), rel=2e-4)
    assert volume.force("z") == pytest.approx(column.force("z"), rel=2e-4)
    assert volume.flow_supply == pytest.approx(column.flow_supply, rel=2e-4)


def test_bonded_volume_bends_the_bore_round_its_own_coordinate():
    """The bore of a bushing runs (s along the axis, theta) and bends round
    theta, the second film coordinate; a journal runs (radius·theta, z) and
    bends round the first. The same sleeve described both ways is the same
    restrictor, with flow along and round it."""
    from openairbearing.core import Film, meshes

    radius, length, clearance, wall = 12.5e-3, 30e-3, 10e-6, 3e-3
    porous = core.Porous(kappa=5e-15, hp=wall, model="volume")
    journal = core.journal(
        radius, length, clearance, porous=porous, ps=6e5, n_circ=12, n_axial=12
    )
    z = np.unique(np.round(journal.basis.doflocs[1], 12))[::2]
    basis, edges = meshes.unwrapped(z - z[0], 12)
    turned = Film(
        basis=basis,
        boundaries={
            "low": (edges["s_min"], 101325.0),
            "high": (edges["s_max"], 101325.0),
        },
        gap=lambda x, q: clearance - q[0] * np.cos(x[1]) + 0.0 * x[0],
        dof_names=("x",),
        porous=dataclasses.replace(porous.curved(radius, "outside"), bent_axis=1),
        ps=6e5,
        metric=lambda x: (1.0 + 0.0 * x[0], radius + 0.0 * x[0]),
        h_ref=clearance,
    )
    as_journal = dataclasses.replace(
        journal,
        gap=lambda x, q: clearance - q[0] * np.cos(x[0] / radius),
        dof_names=("x",),
    )
    a = core.solve_static(as_journal, [4e-6])
    b = core.solve_static(turned, [4e-6])
    # 1e-9: the same equations on the same meshes, numbered and oriented
    # differently (measured 1e-13)
    assert b.force("x") == pytest.approx(a.force("x"), rel=1e-9)
    assert b.flow_supply == pytest.approx(a.flow_supply, rel=1e-9)
    # and wrongly bent it would differ
    wrong = core.solve_static(
        dataclasses.replace(
            turned, porous=dataclasses.replace(turned.porous, bent_axis=0)
        ),
        [4e-6],
    )
    # (by 0.17 % in flow on this sleeve: little moves round it)
    assert abs(wrong.flow_supply / a.flow_supply - 1.0) > 1e-3


def test_bonded_volume_with_thin_walls_is_the_monolithic_bushing():
    """With walls thin against the faces the two pieces of a bonded bushing
    and one piece behave alike: nothing moves along the walls. The volume
    model comes closer than the column model, which leaves out what moves
    round the bore."""
    hp = 0.3e-3
    q = [3e-6, 0.0, 2e-6, 0.0, 0.0, 0.0]
    porous = core.Porous(kappa=5e-15 * hp / 3e-3, hp=hp)

    def solve(model, construction):
        film = core.thrust_bushing(
            *PIECE_GEOMETRY, porous_journal=dataclasses.replace(porous, model=model),
            construction=construction, **BONDED,
        )  # fmt: skip
        return core.solve_static(film, q)

    one_piece = solve("column", "monolithic")  # the body, whatever the model
    volume, column = solve("volume", "bonded"), solve("column", "bonded")
    # Measured against the one-piece body: the bonded volume 0.056 % in the
    # radial load and 0.011 % in the flow, the bonded column 0.095 % and
    # 0.026 %. The bounds lie between the two.
    assert volume.force("x") == pytest.approx(one_piece.force("x"), rel=7e-4)
    assert volume.flow_supply == pytest.approx(one_piece.flow_supply, rel=2e-4)
    assert volume.force("z") == pytest.approx(one_piece.force("z"), rel=2e-4)
    assert column.force("x") != pytest.approx(one_piece.force("x"), rel=7e-4)
    assert column.flow_supply != pytest.approx(one_piece.flow_supply, rel=2e-4)


def test_bore_of_a_bushing_is_a_journal():
    """A vented sharp corner and a solid thrust face leave the bore a journal
    of its own: the bushing builder's bore, bent round its second coordinate,
    against core.journal, bent round its first, on the same meshes."""
    radius, length, clearance = 12.5e-3, 30e-3, 10e-6
    porous = core.Porous(kappa=5e-15, hp=3e-3, model="volume")
    solid = dataclasses.replace(porous, kappa=0.0, hp=4.5e-3)
    bushing = core.thrust_bushing(
        2 * radius, 2 * radius - 2 * clearance, length, 50e-3, 10e-6,
        porous_journal=porous, porous_thrust=solid, ps=6e5, rotor_round=0.0,
        bushing_chamfer=0.0, vented=True, n_theta=12, n_journal=13, n_thrust=6,
    )  # fmt: skip
    assert bushing.porous.bent_axis == 1
    journal = core.journal(
        radius, length, clearance, porous=porous, ps=6e5, n_circ=12, n_axial=12
    )
    a = core.solve_static(bushing, [3e-6, 0.0, 0.0, 0.0, 0.0, 0.0])
    b = core.solve_static(journal, [3e-6, 0.0, 0.0, 0.0])
    # 1e-10: the same equations on the same meshes (measured 8e-14)
    assert a.force("x") == pytest.approx(b.force("x"), rel=1e-10)
    assert a.flow_regions["journal"] == pytest.approx(b.flow_supply, rel=1e-10)
    assert a.flow_regions["thrust"] == 0.0


def test_bonded_volume_gives_the_supply_flow_of_each_face():
    q = [3e-6, 0.0, 2e-6, 0.0, 0.0, 0.0]
    column = core.solve_static(_bonded("column"), q)
    volume = core.solve_static(_bonded("volume", ratio=1e-9), q)
    assert set(volume.flow_regions) == {"thrust", "journal"}
    # 1e-12: each supply node belongs to one face
    assert sum(volume.flow_regions.values()) == pytest.approx(
        volume.flow_supply, rel=1e-12
    )
    for face in ("thrust", "journal"):
        # 2e-4: the column limit, as for the whole flow (measured 3e-5, 6e-5)
        assert volume.flow_regions[face] == pytest.approx(
            column.flow_regions[face], rel=2e-4
        )


def test_corner_of_the_film_is_exactly_at_the_corner():
    """linspace leaves its middle a rounding error off zero for some sizes;
    the one-piece body then did not meet the film at the corner."""
    porous = core.Porous(kappa=5e-15, hp=3e-3)
    film = core.thrust_bushing(
        *PIECE_GEOMETRY, porous_journal=porous, ps=6e5, bushing_chamfer=0.7e-3,
        n_corner=5, construction="monolithic", n_theta=12, n_journal=12,
        n_thrust=10,
    )  # fmt: skip
    assert np.any(film.basis.doflocs[0] == 0.0)
    assert film.body is not None
