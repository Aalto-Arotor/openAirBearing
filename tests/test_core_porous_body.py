"""The porous part meshed as a body: closed forms, balance, and the other model.

Each tolerance is stated next to its assertion with the reason for it.
"""

import dataclasses
import warnings

import numpy as np
import pytest
from skfem import Functional

from openairbearing import core
from openairbearing.core import porous_body

R_IN, R_OUT, LENGTH, KAPPA = 10e-3, 13e-3, 20e-3, 6.5e-16


def radius(X):
    return np.hypot(X[0], X[1])


def shell(n_r=3, n_z=4, n_theta=12, faces=None):
    section = porous_body.section_grid(
        np.linspace(R_IN, R_OUT, n_r + 1), np.linspace(-LENGTH / 2, LENGTH / 2, n_z + 1)
    )
    faces = faces or {
        "bore": lambda X: radius(X) < R_IN + 1e-6,
        "back": lambda X: radius(X) > R_OUT - 1e-6,
    }
    return porous_body.PorousBody(porous_body.revolve(section, n_theta), KAPPA, faces)


def test_radial_flow_through_a_shell_matches_the_closed_form():
    body = shell()
    volume = Functional(lambda w: 1.0 + 0.0 * w.x[0]).assemble(body.basis)
    # 2e-4: quadratic elements follow the circle with 12 around (measured 1e-4).
    assert volume == pytest.approx(np.pi * (R_OUT**2 - R_IN**2) * LENGTH, rel=2e-4)
    phi = body.solve({"bore": 1.0, "back": 3.0})
    exact = 2.0 * np.pi * LENGTH * KAPPA * (3.0 - 1.0) / np.log(R_OUT / R_IN)
    # 1e-4: three quadratic elements across a logarithmic profile, and the
    # circle as above (measured 2e-5 with two elements and eight around).
    assert body.flow(phi, "bore") == pytest.approx(exact, rel=1e-4)
    # What leaves through the bore entered through the back, to rounding.
    assert body.flow(phi, "bore") + body.flow(phi, "back") == pytest.approx(
        0.0, abs=1e-12 * exact
    )
    assert body.flow(phi, "back") < 0.0  # entering


def test_axial_flow_between_the_ends_is_exact():
    ends = {
        "low": lambda X: X[2] < -LENGTH / 2 + 1e-6,
        "high": lambda X: X[2] > LENGTH / 2 - 1e-6,
    }
    body = shell(faces=ends)
    phi = body.solve({"low": 5.0, "high": 2.0})
    area = np.pi * (R_OUT**2 - R_IN**2)
    # 2e-4: the profile is linear, so only the area of the annulus is
    # approximate (as the volume above).
    assert body.flow(phi, "high") == pytest.approx(
        KAPPA * area * 3.0 / LENGTH, rel=2e-4
    )
    assert phi.min() >= 2.0 - 1e-12 and phi.max() <= 5.0 + 1e-12


def test_a_strip_feed_agrees_with_the_extruded_volume_model():
    """Two feed strips on the back of a sleeve: this body against restrictor.py."""
    gas, pa, ps = core.AIR, 101325.0, 601325.0
    band = (5e-3, 8e-3)

    def in_band(z):
        return (np.abs(z) > band[0] - 1e-9) & (np.abs(z) < band[1] + 1e-9)

    z = np.unique(
        np.concatenate(
            [
                np.linspace(-10e-3, -8e-3, 4), np.linspace(-8e-3, -5e-3, 5),
                np.linspace(-5e-3, 5e-3, 9), np.linspace(5e-3, 8e-3, 5),
                np.linspace(8e-3, 10e-3, 4),
            ]
        )
    )  # fmt: skip
    section = porous_body.section_grid(np.linspace(R_IN, R_OUT, 7), z)
    body = porous_body.PorousBody(
        porous_body.revolve(section, 8),
        KAPPA,
        {
            "bore": lambda X: radius(X) < R_IN + 1e-6,
            "supply": lambda X: (radius(X) > R_OUT - 1e-6) & in_band(X[2]),
        },
    )
    phi = body.solve({"bore": float(gas.phi(pa)), "supply": float(gas.phi(ps))})

    # The same sleeve as the restrictor of a journal with a film so wide
    # that its face is at ambient pressure.
    porous = core.Porous(
        kappa=KAPPA, hp=R_OUT - R_IN, model="volume",
        feed_area=lambda x: in_band(x[1]),
    )  # fmt: skip
    film = core.journal(
        R_IN, LENGTH, 1e-3, porous=porous, ps=ps, pa=pa, n_circ=12, n_axial=16,
        axial_marks=(-band[1], -band[0], band[0], band[1]),
    )  # fmt: skip
    other = core.solve_static(film, np.zeros(4)).flow_supply
    # 2 %: two meshes of a flow with a corner at each edge of the strips,
    # and a film face that is only nearly at ambient pressure (measured 1.3 %).
    assert body.flow(phi, "bore") == pytest.approx(other, rel=0.02)


def test_a_groove_cut_into_the_body_feeds_more_than_a_strip_on_its_back():
    r = np.concatenate([np.linspace(R_IN, 12e-3, 5), [12.5e-3, R_OUT]])
    z = np.linspace(-10e-3, 10e-3, 21)

    def in_groove(rr, zz):
        return rr > 12e-3 and 5e-3 < abs(zz) < 8e-3

    cut = porous_body.revolve(
        porous_body.section_grid(r, z, lambda rr, zz: not in_groove(rr, zz)), 8
    )
    whole = porous_body.revolve(porous_body.section_grid(r, z), 8)
    assert cut.t.shape[1] < whole.t.shape[1]

    def band(X):
        return (np.abs(X[2]) > 5e-3 - 1e-6) & (np.abs(X[2]) < 8e-3 + 1e-6)

    def groove_walls(X):  # floor and both sides of each groove
        inside = (radius(X) > 12e-3 - 1e-6) & (radius(X) < R_OUT - 1e-6)
        return inside & band(X)

    def bore(X):
        return radius(X) < R_IN + 1e-6

    grooved = porous_body.PorousBody(cut, KAPPA, {"bore": bore, "supply": groove_walls})
    strips = porous_body.PorousBody(
        whole,
        KAPPA,
        {"bore": bore, "supply": lambda X: (radius(X) > R_OUT - 1e-6) & band(X)},
    )
    flows = []
    for body in (grooved, strips):
        phi = body.solve({"bore": 0.0, "supply": 1.0})
        flows.append(body.flow(phi, "bore"))
        assert body.flow(phi, "bore") + body.flow(phi, "supply") == pytest.approx(
            0.0, abs=1e-12 * flows[-1]
        )
    # A thinner wall under the groove and its side walls feeding too.
    assert flows[0] > 1.3 * flows[1]


def test_what_cannot_be_meshed_or_solved_says_so():
    with pytest.raises(ValueError, match="no material"):
        porous_body.section_grid([1.0, 2.0], [0.0, 1.0], lambda r, z: False)
    section = porous_body.section_grid([0.0, 1.0], [0.0, 1.0])
    with pytest.raises(ValueError, match="r > 0"):
        porous_body.revolve(section)
    with pytest.raises(ValueError, match="at least three"):
        porous_body.revolve(porous_body.section_grid([1.0, 2.0], [0.0, 1.0]), 2)
    with pytest.raises(ValueError, match="covers no part"):
        shell(faces={"nowhere": lambda X: X[2] > 1.0})
    twice = {
        "bore": lambda X: radius(X) < R_IN + 1e-6,
        "again": lambda X: radius(X) < R_IN + 1e-6,
    }
    with pytest.raises(ValueError, match="overlaps"):
        shell(faces=twice)
    with pytest.raises(ValueError, match="at least one face"):
        shell().solve({})


# ------------------------------------------------- sections with other sides


def test_radial_flow_through_a_spherical_band_matches_the_closed_form():
    """A band of a spherical shell between two cones from the centre: the
    flow is radial, so the conical sides can be sealed without changing it."""
    r_in, r_out = 25e-3, 31e-3
    low, high = np.deg2rad(25.0), np.deg2rad(80.0)  # polar angles from the axis

    def point(r, angle):
        return (r * np.sin(angle), r * np.cos(angle))

    section = porous_body.section_blocks(
        [
            {
                "corners": [
                    point(r_in, low), point(r_out, low),
                    point(r_out, high), point(r_in, high),
                ],
                "n": (2, 4),
                "arcs": {1: (0.0, 0.0), 3: (0.0, 0.0)},
            }
        ]
    )  # fmt: skip
    mesh = porous_body.revolve(section, 12)

    def distance(X):
        return np.sqrt(X[0] ** 2 + X[1] ** 2 + X[2] ** 2)

    body = porous_body.PorousBody(
        mesh,
        KAPPA,
        {
            "seat": lambda X: distance(X) < r_in * (1 + 1e-6),
            "back": lambda X: distance(X) > r_out * (1 - 1e-6),
        },
    )
    # Every node of the seat lies on the sphere, also those between corners.
    on_seat = distance(mesh.doflocs[:, body.nodes["seat"]])
    assert np.abs(on_seat / r_in - 1.0).max() < 1e-12
    cap = np.cos(low) - np.cos(high)
    volume = Functional(lambda w: 1.0 + 0.0 * w.x[0]).assemble(body.basis)
    # 5e-4: quadratic elements on a sphere, four along the arc and twelve
    # around (measured 1.7e-4, and 1e-5 with twice as many).
    assert volume == pytest.approx(
        2.0 * np.pi / 3.0 * (r_out**3 - r_in**3) * cap, rel=5e-4
    )
    phi = body.solve({"seat": 0.0, "back": 1.0})
    exact = 2.0 * np.pi * cap * KAPPA / (1.0 / r_in - 1.0 / r_out)
    # 2e-4: as the volume (measured 5e-5).
    assert body.flow(phi, "seat") == pytest.approx(exact, rel=2e-4)


def test_blocks_with_slanted_sides_and_blocks_that_share_a_side():
    # A conical shell: a slab along a line at 30° to the axis.
    half, thick = np.deg2rad(30.0), 5e-3

    def point(along, across):
        return (
            along * np.sin(half) + across * np.cos(half),
            along * np.cos(half) - across * np.sin(half),
        )

    cone = porous_body.section_blocks(
        [{"corners": [point(20e-3, 0), point(45e-3, 0), point(45e-3, thick),
                      point(20e-3, thick)], "n": (6, 2)}]
    )  # fmt: skip
    body = porous_body.PorousBody(porous_body.revolve(cone, 16), KAPPA)
    volume = Functional(lambda w: 1.0 + 0.0 * w.x[0]).assemble(body.basis)
    centroid = 0.5 * (point(20e-3, 0)[0] + point(45e-3, thick)[0])
    # 2e-4: sixteen quadratic elements around (measured 5e-5). Area times
    # the path of its centroid.
    assert volume == pytest.approx(25e-3 * thick * 2.0 * np.pi * centroid, rel=2e-4)

    # An L-shaped section from two blocks is the one cut from a grid.
    r = np.linspace(10e-3, 16e-3, 4)
    z = np.linspace(0.0, 9e-3, 4)
    grid = porous_body.section_grid(r, z, lambda rr, zz: rr < 12e-3 or zz < 3e-3)
    blocks = porous_body.section_blocks(
        [
            {"corners": [(10e-3, 0), (12e-3, 0), (12e-3, 9e-3), (10e-3, 9e-3)],
             "n": (1, 3)},
            {"corners": [(12e-3, 0), (16e-3, 0), (16e-3, 3e-3), (12e-3, 3e-3)],
             "n": (2, 1)},
        ]
    )  # fmt: skip
    assert blocks.mesh.p.shape == grid.mesh.p.shape
    assert blocks.mesh.t.shape == grid.mesh.t.shape

    def flow(section):
        faces = {
            "bore": lambda X: radius(X) < 10e-3 + 1e-6,
            "rim": lambda X: radius(X) > 16e-3 - 1e-6,
        }
        body = porous_body.PorousBody(porous_body.revolve(section, 8), KAPPA, faces)
        return body.flow(body.solve({"bore": 0.0, "rim": 1.0}), "bore")

    # 1e-9: the same mesh, numbered differently.
    assert flow(blocks) == pytest.approx(flow(grid), rel=1e-9)

    # Blocks that share a side must have the same nodes along it.
    with pytest.raises(ValueError, match="node to node"):
        porous_body.revolve(
            porous_body.section_blocks(
                [
                    {"corners": [(10e-3, 0), (12e-3, 0), (12e-3, 9e-3), (10e-3, 9e-3)],
                     "n": (1, 3)},
                    {"corners": [(12e-3, 0), (16e-3, 0), (16e-3, 9e-3), (12e-3, 9e-3)],
                     "n": (2, 2)},
                ]
            )
        )  # fmt: skip
    with pytest.raises(ValueError, match="same distance"):
        porous_body.section_blocks(
            [{"corners": [(1, 0), (2, 0), (2, 1), (1, 1)], "n": (1, 1),
              "arcs": {0: (0.0, 0.5)}}]
        )  # fmt: skip


# ------------------------------------------------------- a film on the body

SLEEVE = 3e-3
# Coarse: the tests compare two models on the same film mesh, and the
# differences between them stay within the same bounds (checked at 16 x 10).
JOURNAL = {"ps": 6e5, "n_circ": 12, "n_axial": 8}


def journal_on_sleeve(clearance=8e-6, solid=None, supply=None):
    """A journal film on the bore of a sleeve meshed as a body; also the
    same journal with the sleeve as the extruded volume of restrictor.py."""
    porous = core.Porous(kappa=KAPPA, hp=SLEEVE)
    film = core.journal(R_IN, LENGTH, clearance, porous=porous, **JOURNAL)
    z = np.unique(np.round(film.basis.doflocs[1], 12))[::2]  # lines of corners
    r = R_IN + SLEEVE * np.linspace(0.0, 1.0, 5) ** 2  # packed toward the bore
    faces = {
        "bore": lambda X: radius(X) < R_IN + 1e-6,
        "back": supply or (lambda X: radius(X) > R_IN + SLEEVE - 1e-6),
    }
    body = porous_body.PorousBody(
        porous_body.revolve(porous_body.section_grid(r, z, solid), JOURNAL["n_circ"]),
        KAPPA, faces,
    )  # fmt: skip

    def position(x):
        return np.array([R_IN * np.cos(x[0] / R_IN), R_IN * np.sin(x[0] / R_IN), x[1]])

    on_body = porous_body.on_body(film, body, "bore", position, "back")
    extruded = dataclasses.replace(
        film, porous=dataclasses.replace(film.porous, model="volume")
    )
    return on_body, extruded


def test_journal_on_a_sleeve_body_is_the_extruded_volume_model():
    """Two separately written discretisations of the same sleeve: hexahedra
    in space here, the film mesh times a depth mesh in restrictor.py."""
    on_body, extruded = journal_on_sleeve()
    q = [3e-6, 1e-6, 0.0, 0.0]
    a, b = core.solve_static(on_body, q), core.solve_static(extruded, q)
    assert abs(a.mass_imbalance) < 1e-8
    # 1e-4: the same film mesh, and through the wall four quadratic elements
    # here against the depth mesh there (measured 2e-6).
    assert a.wrench[:2] == pytest.approx(b.wrench[:2], rel=1e-4)
    assert a.flow_supply == pytest.approx(b.flow_supply, rel=1e-4)


def test_film_on_a_sleeve_with_grooves_cut_into_it():
    def in_band(z):
        return (np.abs(z) > 5e-3 - 1e-9) & (np.abs(z) < 8e-3 + 1e-9)

    film = core.journal(
        R_IN, LENGTH, 8e-6, porous=core.Porous(kappa=KAPPA, hp=SLEEVE), ps=6e5,
        n_circ=12, n_axial=16, axial_marks=(-8e-3, -5e-3, 5e-3, 8e-3),
    )  # fmt: skip
    z = np.unique(np.round(film.basis.doflocs[1], 12))[::2]
    r = np.array([R_IN, R_IN + 0.3e-3, R_IN + 1e-3, R_IN + 2e-3, R_IN + SLEEVE])

    def position(x):
        return np.array([R_IN * np.cos(x[0] / R_IN), R_IN * np.sin(x[0] / R_IN), x[1]])

    def build(cut):
        solid = (lambda rr, zz: not (rr > R_IN + 2e-3 and in_band(zz))) if cut else None
        deep = R_IN + (2e-3 if cut else SLEEVE)

        def fed(X):
            walls = (radius(X) > deep - 1e-6) & (
                radius(X) < R_IN + SLEEVE - 1e-6 + (0 if cut else 1)
            )
            return walls & in_band(X[2])

        body = porous_body.PorousBody(
            porous_body.revolve(porous_body.section_grid(r, z, solid), 12), KAPPA,
            {"bore": lambda X: radius(X) < R_IN + 1e-6, "supply": fed},
        )  # fmt: skip
        return porous_body.on_body(film, body, "bore", position, "supply")

    q = [3e-6, 0.0, 0.0, 0.0]
    grooved, strips = (core.solve_static(build(cut), q) for cut in (True, False))
    assert abs(grooved.mass_imbalance) < 1e-8 and abs(strips.mass_imbalance) < 1e-8
    # A groove cut into the sleeve feeds the film more than a strip on its back.
    assert grooved.flow_supply > 1.2 * strips.flow_supply
    assert abs(grooved.force("x")) > abs(strips.force("x"))


def test_film_and_body_must_share_their_nodes():
    on_body, _ = journal_on_sleeve()
    body = on_body.body.body
    finer = core.journal(
        R_IN, LENGTH, 8e-6, porous=core.Porous(kappa=KAPPA, hp=SLEEVE), ps=6e5,
        n_circ=24, n_axial=10,
    )  # fmt: skip

    def position(x):
        return np.array([R_IN * np.cos(x[0] / R_IN), R_IN * np.sin(x[0] / R_IN), x[1]])

    with pytest.raises(ValueError, match="do not share their nodes"):
        porous_body.on_body(finer, body, "bore", position, "back")
    with pytest.raises(ValueError, match="no face under supply"):
        porous_body.on_body(on_body, body, "bore", position, "bore")


# ------------------------------------------------ anisotropy, surface layer


def test_anisotropy_along_the_material_axes():
    # Radial flow through a shell only sees the radial permeability.
    exact = 2.0 * np.pi * LENGTH * KAPPA * 2.0 / np.log(R_OUT / R_IN)
    section = porous_body.section_grid(
        np.linspace(R_IN, R_OUT, 4), np.linspace(-LENGTH / 2, LENGTH / 2, 5)
    )
    mesh = porous_body.revolve(section, 12)
    faces = {
        "bore": lambda X: radius(X) < R_IN + 1e-6,
        "back": lambda X: radius(X) > R_OUT - 1e-6,
    }
    for ratios, factor in (((1.0, 7.0, 0.2), 1.0), ((3.0, 1.0, 1.0), 3.0)):
        body = porous_body.PorousBody(mesh, KAPPA, faces, ratios=ratios)
        phi = body.solve({"bore": 1.0, "back": 3.0})
        # 1e-4: as for the isotropic shell.
        assert body.flow(phi, "bore") == pytest.approx(factor * exact, rel=1e-4)
    # Axial flow between the ends only sees the axial one.
    ends = {
        "low": lambda X: X[2] < -LENGTH / 2 + 1e-6,
        "high": lambda X: X[2] > LENGTH / 2 - 1e-6,
    }
    body = porous_body.PorousBody(mesh, KAPPA, ends, ratios=(9.0, 9.0, 0.5))
    phi = body.solve({"low": 5.0, "high": 2.0})
    area = np.pi * (R_OUT**2 - R_IN**2)
    assert body.flow(phi, "high") == pytest.approx(
        0.5 * KAPPA * area * 3.0 / LENGTH, rel=2e-4
    )
    # In cartesian axes a shell is no longer the same all round.
    skewed = porous_body.PorousBody(
        mesh, KAPPA, faces, ratios=(4.0, 1.0, 1.0), axes="cartesian"
    )
    phi = skewed.solve({"bore": 1.0, "back": 3.0})
    assert exact < skewed.flow(phi, "bore") < 4.0 * exact
    with pytest.raises(ValueError, match="axes must be"):
        porous_body.PorousBody(mesh, KAPPA, faces, ratios=(2.0, 1.0, 1.0), axes="polar")


@pytest.mark.parametrize("ratio", [0.2, 5.0])
def test_anisotropic_sleeve_under_a_film_is_the_extruded_model(ratio):
    """For a sleeve, radial is normal to the film face and the other two
    axes lie along it: the in-plane ratio of restrictor.py."""
    porous = core.Porous(kappa=KAPPA, hp=SLEEVE, inplane_ratio=ratio)
    film = core.journal(R_IN, LENGTH, 8e-6, porous=porous, **JOURNAL)
    z = np.unique(np.round(film.basis.doflocs[1], 12))[::2]
    r = R_IN + SLEEVE * np.linspace(0.0, 1.0, 5) ** 2
    body = porous_body.PorousBody(
        porous_body.revolve(porous_body.section_grid(r, z), JOURNAL["n_circ"]),
        KAPPA,
        {
            "bore": lambda X: radius(X) < R_IN + 1e-6,
            "back": lambda X: radius(X) > R_IN + SLEEVE - 1e-6,
        },
        ratios=(1.0, ratio, ratio),
    )

    def position(x):
        return np.array([R_IN * np.cos(x[0] / R_IN), R_IN * np.sin(x[0] / R_IN), x[1]])

    q = [3e-6, 1e-6, 0.0, 0.0]
    a = core.solve_static(porous_body.on_body(film, body, "bore", position, "back"), q)
    extruded = dataclasses.replace(
        film, porous=dataclasses.replace(film.porous, model="volume")
    )
    b = core.solve_static(extruded, q)
    # 1e-4: as for the isotropic sleeve (measured 4e-5 at ratio 5).
    assert a.wrench[:2] == pytest.approx(b.wrench[:2], rel=1e-4)
    assert a.flow_supply == pytest.approx(b.flow_supply, rel=1e-4)


def test_surface_layer_on_the_film_face_is_the_extruded_model_with_a_thin_layer():
    thickness, kappa_layer = 25e-6, KAPPA / 100.0
    # the description whose bulk is KAPPA and whose layer is this one
    wall = core.Porous(kappa=KAPPA, hp=SLEEVE).curved(R_IN, "outside")
    overall = wall.path_length(0.0, SLEEVE) / (
        wall.path_length(0.0, thickness) / kappa_layer
        + wall.path_length(thickness, SLEEVE) / KAPPA
    )
    porous = core.Porous(
        kappa=overall, hp=SLEEVE,
        layer_flow_reduction=1 - overall / KAPPA,
        layer_thickness=thickness,
    )  # fmt: skip
    film = core.journal(R_IN, LENGTH, 8e-6, porous=porous, **JOURNAL)
    z = np.unique(np.round(film.basis.doflocs[1], 12))[::2]
    r = R_IN + SLEEVE * np.linspace(0.0, 1.0, 5) ** 2
    body = porous_body.PorousBody(
        porous_body.revolve(porous_body.section_grid(r, z), JOURNAL["n_circ"]),
        KAPPA,
        {
            "bore": lambda X: radius(X) < R_IN + 1e-6,
            "back": lambda X: radius(X) > R_IN + SLEEVE - 1e-6,
        },
    )

    def position(x):
        return np.array([R_IN * np.cos(x[0] / R_IN), R_IN * np.sin(x[0] / R_IN), x[1]])

    on_body = porous_body.on_body(
        film, body, "bore", position, "back", layer=(thickness, kappa_layer)
    )
    extruded = dataclasses.replace(
        film, porous=dataclasses.replace(film.porous, model="volume")
    )
    q = [3e-6, 1e-6, 0.0, 0.0]
    a, b = core.solve_static(on_body, q), core.solve_static(extruded, q)
    assert abs(a.mass_imbalance) < 1e-7
    # 1 %: the layer has no thickness here and 25 µm of the 3 mm wall there
    # (measured 0.2 % in the load and 0.5 % in the flow).
    assert a.wrench[:2] == pytest.approx(b.wrench[:2], rel=0.01)
    assert a.flow_supply == pytest.approx(b.flow_supply, rel=0.01)
    # and it is a real restriction: well under the flow of the bare sleeve
    bare, _ = journal_on_sleeve()
    assert a.flow_supply < 0.7 * core.solve_static(bare, q).flow_supply


# ------------------------------------------- inertial flow, a sealed face


def test_inertial_flow_through_a_shell_matches_the_closed_form():
    gas, pa, ps = core.AIR, 101325.0, 6e5
    kappa, beta = 3.48e-14, 3e9  # a coarse sintered metal: inertia matters
    mu = float(gas.mu(ps))
    section = porous_body.section_grid(
        np.linspace(R_IN, R_OUT, 5), np.linspace(-LENGTH / 2, LENGTH / 2, 4)
    )
    faces = {
        "bore": lambda X: radius(X) < R_IN + 1e-6,
        "back": lambda X: radius(X) > R_OUT - 1e-6,
    }
    body = porous_body.PorousBody(
        porous_body.revolve(section, 12), kappa, faces, inertial_resistance=beta
    )
    drop = float(gas.phi(ps) - gas.phi(pa))
    phi = body.solve({"bore": float(gas.phi(pa)), "back": float(gas.phi(ps))}, mu)
    # the radial flow law integrated through the wall (restrictor.py)
    wall = core.Porous(kappa=kappa, hp=R_OUT - R_IN, inertial_resistance=beta)
    flux, _ = wall.curved(R_IN, "outside").mass_flux(drop, mu)
    exact = float(flux) * 2.0 * np.pi * R_IN * LENGTH
    # 2e-4: four quadratic elements through the wall, twelve around
    # (measured 3e-5).
    assert body.flow(phi, "bore", mu) == pytest.approx(exact, rel=2e-4)
    assert body.flow(phi, "bore", mu) + body.flow(phi, "back", mu) == pytest.approx(
        0.0, abs=1e-10 * exact
    )
    # and inertia is most of the resistance here: Darcy alone passes three
    # times as much
    plain = porous_body.PorousBody(porous_body.revolve(section, 12), kappa, faces)
    darcy = plain.flow(
        plain.solve({"bore": float(gas.phi(pa)), "back": float(gas.phi(ps))}), "bore"
    )
    assert darcy > 3.0 * exact
    with pytest.raises(ValueError, match="needs the gas viscosity"):
        body.solve({"bore": 0.0, "back": 1.0})
    with pytest.raises(NotImplementedError, match="anisotropic"):
        porous_body.PorousBody(
            porous_body.revolve(section, 12), kappa, faces,
            ratios=(1.0, 2.0, 2.0), inertial_resistance=beta,
        )  # fmt: skip


@pytest.mark.slow
def test_film_on_a_body_with_inertial_flow():
    """A thin sleeve of coarse metal: the body against the column model with
    the same flow law."""
    kappa, beta, wall = 3.48e-14 / 6.0, 3e9, 0.5e-3
    porous = core.Porous(kappa=kappa, hp=wall, inertial_resistance=beta)
    film = core.journal(
        R_IN, LENGTH, 8e-6, porous=porous, ps=6e5, n_circ=12, n_axial=10, wall="flat"
    )
    z = np.unique(np.round(film.basis.doflocs[1], 12))[::2]
    body = porous_body.PorousBody(
        porous_body.revolve(
            porous_body.section_grid(R_IN + wall * np.linspace(0.0, 1.0, 4), z), 12
        ),
        kappa,
        {
            "bore": lambda X: radius(X) < R_IN + 1e-6,
            "back": lambda X: radius(X) > R_IN + wall - 1e-6,
        },
        inertial_resistance=beta,
    )

    def position(x):
        return np.array([R_IN * np.cos(x[0] / R_IN), R_IN * np.sin(x[0] / R_IN), x[1]])

    on_body = porous_body.on_body(film, body, "bore", position, "back")
    q = [3e-6, 0.0, 0.0, 0.0]
    a, b = core.solve_static(on_body, q), core.solve_static(film, q)
    assert abs(a.mass_imbalance) < 1e-8
    # 3 %: the wall is a twentieth of the radius, which the flat column
    # leaves out, and gas moves a little along it (measured 1.9 %).
    assert a.force("x") == pytest.approx(b.force("x"), rel=0.03)
    assert a.flow_supply == pytest.approx(b.flow_supply, rel=0.03)


def test_sealed_part_of_the_film_face_is_the_extruded_model():
    on_body, extruded = journal_on_sleeve()
    body, film = on_body.body.body, dataclasses.replace(on_body, body=None)

    def position(x):
        return np.array([R_IN * np.cos(x[0] / R_IN), R_IN * np.sin(x[0] / R_IN), x[1]])

    sealed = porous_body.on_body(
        film, body, "bore", position, "back", seal=lambda X: X[2] > 2e-3
    )
    other = dataclasses.replace(
        extruded,
        porous=dataclasses.replace(extruded.porous, face_seal=lambda x: x[1] > 2e-3),
    )
    q = [3e-6, 0.0, 0.0, 0.0]
    a, b = core.solve_static(sealed, q), core.solve_static(other, q)
    open_face = core.solve_static(on_body, q)
    assert abs(a.mass_imbalance) < 1e-8
    # 1e-4: as for the unsealed sleeve; the seal ends on the same nodes in both.
    assert a.force("x") == pytest.approx(b.force("x"), rel=1e-4)
    assert a.flow_supply == pytest.approx(b.flow_supply, rel=1e-4)
    # less flow, and the load moves off the middle of the bearing
    assert a.flow_supply < 0.8 * open_face.flow_supply
    assert abs(a.force("ry")) > 1e-3 and abs(open_face.force("ry")) < 1e-9
    # with a surface layer as well
    both = porous_body.on_body(
        film, body, "bore", position, "back",
        seal=lambda X: X[2] > 2e-3, layer=(25e-6, KAPPA / 10.0),
    )  # fmt: skip
    layered = core.solve_static(both, q)
    assert abs(layered.mass_imbalance) < 1e-7
    assert layered.flow_supply < a.flow_supply


def test_free_flow_of_a_film_on_a_body_is_that_of_the_body():
    """Not the column flow of film.porous, which the body replaces."""
    on_body, extruded = journal_on_sleeve()
    gas, ps, pa = on_body.gas, on_body.ps, on_body.pa
    flow = core.free_flow(on_body)
    # The sleeve fed over its whole back is the one case the column model
    # has exactly: the closed form of a cylindrical shell.
    closed = on_body.porous.free_flow(
        2 * np.pi * R_IN * LENGTH, ps, pa, gas, radius=R_IN, wall="outside"
    )
    # 1e-5: twelve quadratic elements around the circle and four across the
    # logarithmic profile (measured 2.3e-6).
    assert flow == pytest.approx(closed, rel=1e-5)
    # The same flow by the body's own solver, which shares no code with it
    # beyond the Darcy operator. 1e-10: two direct solves of one system.
    body = on_body.body.body
    phi = body.solve({"bore": float(gas.phi(pa)), "back": float(gas.phi(ps))})
    entering = -body.flow(phi, "back") / float(gas.rho(pa))
    assert flow == pytest.approx(entering, rel=1e-10)
    # film.porous plays no part: the permeability is that of the body.
    other = dataclasses.replace(on_body.porous, kappa=10 * KAPPA, hp=2 * SLEEVE)
    assert core.free_flow(dataclasses.replace(on_body, porous=other)) == flow

    # Half the bore sealed: half the flow, less what the gas behind the seal
    # still finds its way round to the open half.
    film = dataclasses.replace(on_body, body=None)

    def position(x):
        return np.array([R_IN * np.cos(x[0] / R_IN), R_IN * np.sin(x[0] / R_IN), x[1]])

    sealed = porous_body.on_body(
        film, body, "bore", position, "back", seal=lambda X: X[2] > 0.0
    )
    # 0.573 of the flow on this mesh. Refining film and depth together gives
    # 0.567 and 0.564, converging at first order (the edge of the seal is a
    # corner of the flow) toward about 0.561. 3 % around that limit covers
    # this mesh.
    assert core.free_flow(sealed) == pytest.approx(0.561 * flow, rel=0.03)
    # A surface layer on the film face is a resistance in series: with the
    # permeability of the body and 1 % of the wall, it takes about 1 % away.
    layered = porous_body.on_body(
        film, body, "bore", position, "back", layer=(0.01 * SLEEVE, KAPPA)
    )
    # 2e-3 of the flow: the layer is flat and the wall curved, so its share
    # of the resistance is 1.14 % and not 1 % (measured ratio 0.9887).
    assert core.free_flow(layered) == pytest.approx(flow / 1.0114, rel=2e-3)


@pytest.mark.slow
def test_free_flow_of_a_body_with_inertial_resistance_and_with_a_solid_part():
    on_body, _ = journal_on_sleeve()
    gas, ps, pa = on_body.gas, on_body.ps, on_body.pa
    film = dataclasses.replace(on_body, body=None)
    mesh = on_body.body.body.mesh
    faces = on_body.body.body.faces

    def position(x):
        return np.array([R_IN * np.cos(x[0] / R_IN), R_IN * np.sin(x[0] / R_IN), x[1]])

    darcy = core.free_flow(on_body)
    inertial = porous_body.PorousBody(mesh, KAPPA, faces, inertial_resistance=5e11)
    flow = core.free_flow(porous_body.on_body(film, inertial, "bore", position, "back"))
    assert flow < 0.99 * darcy  # inertia holds the flow back
    mu = float(gas.mu(ps))
    phi = inertial.solve({"bore": float(gas.phi(pa)), "back": float(gas.phi(ps))}, mu)
    # 1e-8: two Newton iterations on the same equations, each stopped when
    # its step is at rounding.
    assert flow == pytest.approx(
        -inertial.flow(phi, "back", mu) / float(gas.rho(pa)), rel=1e-8
    )
    # And against the radial flow law integrated through the wall in closed
    # form (Porous.free_flow), which shares no code with the body.
    wall = dataclasses.replace(on_body.porous, inertial_resistance=5e11)
    closed = wall.free_flow(
        2 * np.pi * R_IN * LENGTH, ps, pa, gas, radius=R_IN, wall="outside"
    )
    # 1e-4: twelve quadratic elements around and four through the wall
    # (measured 1.3e-5); inertia takes a quarter of the Darcy flow away here.
    assert flow == pytest.approx(closed, rel=1e-4)
    with_inertia = flow
    # Half the sleeve solid (kappa = 0): its nodes carry no flow and are
    # left out of the solve, and the other half flows as before, because the
    # solid half is a sealed wall to it: half the flow.
    half = porous_body.PorousBody(mesh, lambda X: KAPPA * (X[2] > 0.0), faces)
    flow = core.free_flow(porous_body.on_body(film, half, "bore", position, "back"))
    # 1e-9: radial flow in the open half is the same at every z.
    assert flow == pytest.approx(0.5 * darcy, rel=1e-9)
    # Both at once, which is what a monolithic bushing with inertial
    # resistance builds for the free flow of one of its pieces: half the
    # inertial flow, and no division by the zero permeability on the way.
    both = porous_body.PorousBody(
        mesh, lambda X: KAPPA * (X[2] > 0.0), faces, inertial_resistance=5e11
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        halved = core.free_flow(
            porous_body.on_body(film, both, "bore", position, "back")
        )
    # 1e-8: the Newton iteration of each stops when its step is at rounding.
    assert halved == pytest.approx(0.5 * with_inertia, rel=1e-8)


def test_free_flow_of_a_monolithic_bushing_is_not_that_of_two_columns():
    """The flange is fed on its back beyond the sleeve only, and the sleeve
    beyond the flange: less than two restrictors fed over their whole backs."""
    mesh = {"n_theta": 12, "n_journal": 16, "n_thrust": 10}
    monolithic = core.cases.ThrustBushing(construction="monolithic", **mesh).film()
    bonded = core.cases.ThrustBushing(construction="bonded", **mesh).film()
    columns = core.free_flow(bonded)
    assert core.free_flow(dataclasses.replace(monolithic, body=None)) == columns
    # The part of each back that the other piece covers is a tenth of the
    # whole: 0.9467 of the column flow on this mesh, 0.9466 and 0.9465 on
    # two finer ones. 1e-3 covers the rest.
    assert core.free_flow(monolithic) == pytest.approx(0.9465 * columns, rel=1e-3)


def test_free_flow_is_refused_where_supply_meets_the_film_face():
    """Under a film the film limits the flow there; in the bare body nothing does."""
    on_body, _ = journal_on_sleeve(supply=lambda X: X[2] > LENGTH / 2 - 1e-9)
    # fed through one end wall, which meets the bore along a circle
    q = np.zeros(on_body.n_q)
    assert core.solve_static(on_body, q).flow_supply > 0.0  # fine under a film
    with pytest.raises(ValueError, match="meets the film face"):
        core.free_flow(on_body)

    def position(x):
        return np.array([R_IN * np.cos(x[0] / R_IN), R_IN * np.sin(x[0] / R_IN), x[1]])

    # a surface layer lies between the two: the flow is defined again
    film = dataclasses.replace(on_body, body=None)
    layered = porous_body.on_body(
        film, on_body.body.body, "bore", position, "back", layer=(25e-6, KAPPA / 10.0)
    )
    assert core.free_flow(layered) > 0.0


@pytest.mark.slow
def test_film_on_a_body_with_a_solid_part():
    """Half of the sleeve solid through its thickness: the body against the
    extruded volume with the same permeability over the face, which
    describes exactly that. With and without inertia."""
    on_body, extruded = journal_on_sleeve()
    film, body = dataclasses.replace(on_body, body=None), on_body.body.body

    def position(x):
        return np.array([R_IN * np.cos(x[0] / R_IN), R_IN * np.sin(x[0] / R_IN), x[1]])

    def open_half(z):
        return z > 0.0

    q = [3e-6, 0.0, 0.0, 0.0]
    for beta in (0.0, 5e11):
        half = porous_body.PorousBody(
            body.mesh, lambda X: KAPPA * open_half(X[2]), body.faces,
            inertial_resistance=beta,
        )  # fmt: skip
        on_half = porous_body.on_body(film, half, "bore", position, "back")
        state = core.solve_static(on_half, q)
        assert abs(state.mass_imbalance) < 1e-8
        # the bare body passes half the flow of the whole one, exactly
        whole = porous_body.PorousBody(
            body.mesh, KAPPA, body.faces, inertial_resistance=beta
        )
        full = core.free_flow(
            porous_body.on_body(film, whole, "bore", position, "back")
        )
        # 1e-9: the solid half carries nothing and the mesh is symmetric
        assert core.free_flow(on_half) == pytest.approx(0.5 * full, rel=1e-9)
        if beta:
            continue  # the extruded volume has no inertial flow
        other = dataclasses.replace(
            extruded,
            porous=dataclasses.replace(
                extruded.porous, kappa=lambda x: KAPPA * open_half(x[1])
            ),
        )
        reference = core.solve_static(other, q)
        # 1e-3: the same film mesh; the edge of the solid half falls on a
        # node line in both (measured 8e-6)
        assert state.force("x") == pytest.approx(reference.force("x"), rel=1e-3)
        assert state.force("ry") == pytest.approx(reference.force("ry"), rel=1e-3)
        assert state.flow_supply == pytest.approx(reference.flow_supply, rel=1e-3)


def test_open_pocket_inside_a_solid_part_is_left_out():
    """Open material that solid parts cut off from every face with a
    pressure has no pressure of its own: it neither breaks the solve nor
    changes the result."""
    on_body, _ = journal_on_sleeve()
    film, body = dataclasses.replace(on_body, body=None), on_body.body.body
    # one element in the middle of the solid half, away from every face
    corners = body.mesh.p[:, body.mesh.t]  # (3, 8, elements)
    radii, axial = np.hypot(corners[0], corners[1]), corners[2]
    angle = np.arctan2(corners[1], corners[0])
    away = (
        (radii.min(axis=0) > R_IN + 1e-6) & (radii.max(axis=0) < R_IN + SLEEVE - 1e-6)
        & (axial.min(axis=0) > -LENGTH / 2 + 1e-6) & (axial.max(axis=0) < -1e-3)
        & (np.ptp(angle, axis=0) < np.pi)
    )  # fmt: skip
    pocket = np.flatnonzero(away)[0]
    box = [
        (values[:, pocket].min(), values[:, pocket].max())
        for values in (radii, axial, angle)
    ]

    def kappa(X):
        here = (np.hypot(X[0], X[1]), X[2], np.arctan2(X[1], X[0]))
        inside = np.ones(np.shape(X[0]), dtype=bool)
        for value, (low, high) in zip(here, box, strict=True):
            inside &= (value > low) & (value < high)
        return KAPPA * ((X[2] > 0.0) | inside)

    def position(x):
        return np.array([R_IN * np.cos(x[0] / R_IN), R_IN * np.sin(x[0] / R_IN), x[1]])

    with_pocket = porous_body.PorousBody(body.mesh, kappa, body.faces)
    without = porous_body.PorousBody(
        body.mesh, lambda X: KAPPA * (X[2] > 0.0), body.faces
    )
    q = [3e-6, 0.0, 0.0, 0.0]
    a = porous_body.on_body(film, with_pocket, "bore", position, "back")
    b = porous_body.on_body(film, without, "bore", position, "back")
    nodes = with_pocket.basis.element_dofs[:, pocket]
    assert np.isin(nodes, a.body.sealed).all()  # the pocket is left out
    assert with_pocket.K.diagonal()[nodes].min() > 0.0  # although it is open
    # 1e-12: the pocket takes no part in anything
    assert core.solve_static(a, q).force("x") == pytest.approx(
        core.solve_static(b, q).force("x"), rel=1e-12
    )
    assert core.free_flow(a) == pytest.approx(core.free_flow(b), rel=1e-12)
