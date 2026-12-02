"""Case serialisation and the study layer."""

import dataclasses
import json

import numpy as np
import pytest

from openairbearing import core, study
from openairbearing.core import cases


@pytest.mark.parametrize("kind", sorted(cases.KINDS))
def test_every_case_kind_round_trips_and_builds(kind):
    case = cases.KINDS[kind]()
    data = json.loads(json.dumps(cases.case_to_dict(case)))
    assert cases.case_from_dict(data) == case
    film = case.film()
    assert set(case.default_position()) == set(film.dof_names)
    # Every field a form would show has a label and a display unit.
    for row in cases.describe(kind):
        assert row["label"] and "display" in row, row["path"]


def test_case_fields_are_set_by_path_without_changing_the_original():
    case = cases.CircularPad()
    changed = cases.set_path(case, "porous.kappa", 3e-15)
    assert changed.porous.kappa == 3e-15
    assert case.porous.kappa == 1e-15
    assert cases.set_path(case, "mesh_refinements", 3.0).mesh_refinements == 3
    with pytest.raises(ValueError, match="no field"):
        cases.set_path(case, "porous.nope", 1.0)
    journal = cases.case_from_dict({"kind": "journal", "gas": "hydrogen"})
    assert journal.film().gas is core.HYDROGEN  # a preset needs no property library
    with pytest.raises(ValueError, match="Gas must be one of"):
        cases.case_from_dict({"kind": "journal", "gas": "steam"})
    with pytest.raises(ValueError, match="Unknown case kind"):
        cases.case_from_dict({"kind": "teapot"})


def test_gap_sweep_matches_direct_solves_and_is_json():
    gaps = [3e-6, 5e-6, 8e-6]
    result = study.run(
        {
            "cases": [{"name": "pad", "case": {"kind": "circular_pad"}}],
            "sweep": [{"path": "position.h", "values": gaps}],
            "stiffness": True,
        }
    )
    json.dumps(result)  # the whole document is JSON-ready
    out = result["cases"][0]["outputs"]
    film = cases.CircularPad().film()
    direct = [core.solve_static(film, [h, 0.0, 0.0]).force("h") for h in gaps]

    assert out["force.h"]["unit"] == "N"
    # Same solver, same film: identical to roundoff.
    np.testing.assert_allclose(out["force.h"]["values"], direct, rtol=1e-12)
    assert out["stiffness.h.h"]["unit"] == "N/m"
    assert all(k > 0.0 for k in out["stiffness.h.h"]["values"])
    assert result["axes"][0]["display"] == "µm"
    assert result["provenance"]["points"] == 3


def test_tilt_sweep_and_two_bearing_comparison():
    """A sweep of tilt, over two bearings compared in one study."""
    tilts = [0.0, 5e-5, 1e-4]
    result = study.run(
        {
            "cases": [
                {"name": "small", "case": {"kind": "circular_pad"}},
                {"name": "large", "case": {"kind": "circular_pad", "radius": 25e-3}},
            ],
            "sweep": [{"path": "position.rx", "values": tilts}],
        }
    )
    small, large = (c["outputs"] for c in result["cases"])

    # No tilt, no moment (1e-9 N·m: symmetry of the mesh); tilt gives a
    # restoring moment that grows with the tilt.
    assert abs(small["force.rx"]["values"][0]) < 1e-9
    assert small["force.rx"]["values"][2] < small["force.rx"]["values"][1] < 0.0
    assert small["force.rx"]["unit"] == "N·m"
    assert large["force.h"]["values"][0] > small["force.h"]["values"][0]


def test_two_axis_sweep_over_a_case_field_and_the_position():
    result = study.run(
        {
            "cases": [{"name": "pad", "case": {"kind": "circular_pad"}}],
            "sweep": [
                {"path": "ps", "values": [0.3e6, 0.6e6]},
                {"path": "position.h", "values": [4e-6, 6e-6, 9e-6]},
            ],
        }
    )
    load = np.array(result["cases"][0]["outputs"]["force.h"]["values"])

    assert load.shape == (2, 3)
    assert np.all(load[1] > load[0])  # more supply pressure, more load
    assert np.all(np.diff(load, axis=1) < 0.0)  # larger gap, less load
    assert result["axes"][0]["display"] == "MPa"


def test_contact_points_are_reported_not_raised():
    result = study.run(
        {
            "cases": [{"name": "pad", "case": {"kind": "circular_pad"}}],
            "sweep": [{"path": "position.rx", "values": [0.0, 1e-2]}],
        }
    )
    case = result["cases"][0]

    assert case["outputs"]["force.h"]["values"][1] is None
    assert case["errors"] == [{"index": [1], "message": case["errors"][0]["message"]}]
    assert "film thickness" in case["errors"][0]["message"]


def test_bad_requests_are_rejected_with_a_reason():
    pad = {"name": "pad", "case": {"kind": "circular_pad"}}
    with pytest.raises(ValueError, match="at least one case"):
        study.run({"cases": []})
    with pytest.raises(ValueError, match="no position coordinate"):
        study.run({"cases": [pad], "sweep": [{"path": "position.x", "values": [0.0]}]})
    with pytest.raises(ValueError, match="no field"):
        study.run({"cases": [pad], "sweep": [{"path": "length", "values": [1.0]}]})
    with pytest.raises(ValueError, match="unique"):
        study.run({"cases": [pad, pad]})


def test_cache_key_depends_on_the_request_only():
    a = {"cases": [{"name": "pad", "case": {"kind": "circular_pad"}}]}
    b = {"cases": [{"case": {"kind": "circular_pad"}, "name": "pad"}]}
    c = {"cases": [{"name": "pad", "case": {"kind": "circular_pad", "ps": 5e5}}]}
    assert study.cache_key(a) == study.cache_key(b) != study.cache_key(c)


def test_outputs_carry_labels_and_display_units():
    result = study.run(
        {
            "cases": [{"name": "pad", "case": {"kind": "circular_pad"}}],
            "stiffness": True,
        }
    )
    out = result["cases"][0]["outputs"]

    assert result["axes"] == []  # a single operating point is a valid study
    assert isinstance(out["force.h"]["values"], float)
    assert (out["flow_normal"]["display"], out["flow_normal"]["scale"]) == (
        "L/min",
        6e4,
    )
    assert out["stiffness.h.h"]["display"] == "N/µm"
    assert out["stiffness.rx.h"]["unit"] == "N·m/m"
    assert out["h_min"]["label"] == "Minimum film thickness"


def test_package_import_does_not_load_the_web_server():
    import subprocess
    import sys

    code = (
        "import sys, openairbearing, openairbearing.study; "
        "assert 'fastapi' not in sys.modules and 'plotly' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_points_dealt_to_worker_processes_give_the_same_result():
    from concurrent.futures import ProcessPoolExecutor

    request = {
        "cases": [
            {"name": "pad", "case": {"kind": "circular_pad", "mesh_refinements": 3}},
            {"name": "journal", "case": {"kind": "journal", "n_circ": 24}},
        ],
        "sweep": [
            {"path": "ps", "values": [0.4e6, 0.6e6]},
            {"path": "position.rx", "values": [0.0, 2e-5, 4e-5]},
        ],
    }
    seen = []
    serial = study.run(request)
    with ProcessPoolExecutor(max_workers=2) as pool:
        parallel = study.run(
            request, executor=pool, progress=lambda done, total: seen.append(done)
        )

    # Same code on the same inputs: identical numbers, whatever the order.
    assert [c["outputs"] for c in parallel["cases"]] == [
        c["outputs"] for c in serial["cases"]
    ]
    assert seen[-1] == 12 and seen == sorted(seen)


def test_partial_nested_fields_keep_the_defaults_of_the_case():
    """A thrust bushing's restrictors differ from the plain Porous defaults."""
    default = cases.ThrustBushing()
    case = cases.case_from_dict(
        {"kind": "thrust_bushing", "porous": {"kappa": 7e-15}, "porous_thrust": {}}
    )
    assert case.porous.kappa == 7e-15
    assert case.porous.hp == default.porous.hp == 3e-3
    assert case.porous_thrust == default.porous_thrust


def test_field_limits_are_enforced_with_a_readable_reason():
    with pytest.raises(ValueError, match="Mesh refinements must be at most 6"):
        cases.case_from_dict({"kind": "circular_pad", "mesh_refinements": 12})
    with pytest.raises(ValueError, match="Pad radius must be at least 0.1 mm"):
        cases.set_path(cases.CircularPad(), "radius", 0.0)
    with pytest.raises(ValueError, match="one of"):
        cases.case_from_dict({"kind": "circular_pad", "form_error_type": "wavy"})
    with pytest.raises(ValueError, match="Elements around must be at most 360"):
        study.validate(
            {
                "cases": [{"name": "j", "case": {"kind": "journal"}}],
                "sweep": [{"path": "n_circ", "values": [48, 5000]}],
            }
        )


def test_thrust_bushing_has_one_slip_factor_for_both_faces():
    paths = [row["path"] for row in cases.describe("thrust_bushing")]
    assert "porous.slip" in paths and "porous_thrust.slip" not in paths
    case = cases.case_from_dict({"kind": "thrust_bushing", "porous": {"slip": 0.1}})
    case.film()  # builds: the thrust face follows the journal's slip factor


def test_solve_count_includes_the_cost_of_stiffness():
    request = {
        "cases": [{"name": "b", "case": {"kind": "thrust_bushing"}}],
        "sweep": [{"path": "position.x", "values": [0.0, 1e-6, 2e-6]}],
    }
    assert study.solve_count(request) == 3
    assert study.solve_count({**request, "stiffness": True}) == 3 * 13


@pytest.mark.parametrize("kind", sorted(cases.KINDS))
def test_field_is_a_valid_triangle_mesh_for_every_kind(kind):
    doc = study.field({"kind": kind})
    json.dumps(doc)
    n = len(doc["p"]["values"])
    assert len(doc["x"]["values"]) == len(doc["y"]["values"]) == n
    assert len(doc["h"]["values"]) == n
    assert len(doc["i"]) == len(doc["j"]) == len(doc["k"]) > 0
    assert max(doc["i"] + doc["j"] + doc["k"]) < n
    # Pressure lies between ambient and supply everywhere in a film at rest.
    case = cases.KINDS[kind]()
    assert case.pa * (1 - 1e-9) <= min(doc["p"]["values"])
    assert max(doc["p"]["values"]) <= case.ps * (1 + 1e-9)
    assert min(doc["h"]["values"]) > 0.0


def test_field_reports_contact_as_an_error():
    with pytest.raises(core.ContactError):
        study.field({"kind": "circular_pad"}, {"rx": 1e-2})


def test_stiffness_labels_say_which_term_and_symmetric_coupling_is_zero():
    result = study.run(
        {
            "cases": [{"name": "pad", "case": {"kind": "circular_pad"}}],
            "stiffness": True,
        }
    )
    out = result["cases"][0]["outputs"]

    assert out["stiffness.rx.rx"]["label"] == "Stiffness rx, rx"
    assert out["stiffness.h.rx"]["label"] == "Coupling stiffness h, rx"
    # A flat centred pad has no lift-tilt coupling: exactly zero, not roundoff.
    assert out["stiffness.h.rx"]["values"] == 0.0
    assert out["stiffness.rx.h"]["values"] == 0.0
    assert out["stiffness.rx.rx"]["values"] > 0.0


@pytest.mark.parametrize("kind", sorted(cases.KINDS))
def test_free_flow_and_permeability_are_inverses_for_every_kind(kind):
    """A permeability set from a free flow gives that free flow back."""
    case = cases.KINDS[kind]()
    flows = study.free_flow({"kind": kind})
    assert flows["unit"] == "m³/s" and flows["display"] == "L/min"
    restrictors = [name for name in ("porous", "porous_thrust") if hasattr(case, name)]
    assert list(flows["values"]) == restrictors
    for name in restrictors:
        flow = flows["values"][name]
        assert flow > 0.0
        # Darcy flow follows the permeability, so twice the flow is twice
        # the permeability; 1e-12 is roundoff of that one division.
        kappa = study.permeability({"kind": kind}, name, 2.0 * flow)
        assert kappa == pytest.approx(2.0 * getattr(case, name).kappa, rel=1e-12)
        doc = {"kind": kind, name: {"kappa": kappa}}
        again = study.free_flow(doc)["values"][name]
        assert again == pytest.approx(2.0 * flow, rel=1e-12)


def test_free_flow_of_a_pad_is_the_closed_form_and_follows_the_case():
    case = cases.CircularPad()
    flow = study.free_flow({"kind": "circular_pad"})["values"]["porous"]
    closed = case.porous.free_flow(np.pi * case.radius**2, case.ps, case.pa)
    # 1e-5: the area of the meshed disc (see test_core_static, measured 3.1e-6).
    assert flow == pytest.approx(closed, rel=1e-5)
    lower = study.free_flow({"kind": "circular_pad", "ps": 0.4e6})
    assert lower["values"]["porous"] < flow


def test_free_flow_is_measured_at_a_pressure_of_its_own():
    """The pressure of the measurement is not the pressure the bearing runs at."""
    pad = {"kind": "circular_pad", "ps": 0.3e6}
    case = cases.CircularPad()
    at = 0.5e6
    flow = study.free_flow(pad, {"porous": at})["values"]["porous"]
    closed = case.porous.free_flow(np.pi * case.radius**2, at, case.pa)
    # 1e-5: the area of the meshed disc (see test_core_static, measured 3.1e-6).
    assert flow == pytest.approx(closed, rel=1e-5)
    # The supply pressure of the bearing plays no part (1e-12: roundoff).
    other = study.free_flow({**pad, "ps": 0.7e6}, {"porous": at})["values"]["porous"]
    assert other == pytest.approx(flow, rel=1e-12)
    # Without a pressure of its own, the measurement is at the bearing's.
    assert study.free_flow(pad)["values"]["porous"] < flow

    kappa = study.permeability(pad, "porous", 2.0 * flow, at)
    assert kappa == pytest.approx(2e-15, rel=1e-12)  # Darcy: roundoff only
    with pytest.raises(ValueError, match="above ambient"):
        study.free_flow(pad, {"porous": 0.1e6})
    with pytest.raises(ValueError, match="above ambient"):
        study.permeability(pad, "porous", flow, 0.1e6)
    with pytest.raises(ValueError, match="no restrictor"):
        study.free_flow(pad, {"porous_thrust": at})


def test_each_face_of_the_bushing_has_its_own_free_flow():
    doc = {"kind": "thrust_bushing"}
    before = study.free_flow(doc)["values"]
    doc["porous_thrust"] = {
        "kappa": study.permeability(doc, "porous_thrust", 0.5 * before["porous_thrust"])
    }
    after = study.free_flow(doc)["values"]
    # 1e-12: roundoff. The bore is untouched by the thrust face's permeability.
    assert after["porous"] == pytest.approx(before["porous"], rel=1e-12)
    assert after["porous_thrust"] == pytest.approx(
        0.5 * before["porous_thrust"], rel=1e-12
    )


def test_permeability_from_free_flow_with_inertial_resistance():
    """With inertial resistance the flow is no longer proportional to kappa."""
    doc = {"kind": "circular_pad", "porous": {"inertial_resistance": 1e10}}
    flow = study.free_flow(doc)["values"]["porous"]
    assert flow < study.free_flow({"kind": "circular_pad"})["values"]["porous"]
    # 1e-9: the root is found to 1e-12 in log10(kappa), 2e-12 relative.
    assert study.permeability(doc, "porous", flow) == pytest.approx(1e-15, rel=1e-9)
    with pytest.raises(ValueError, match="inertial resistance alone limits"):
        study.permeability(doc, "porous", 1.0)  # 60 000 L/min


def test_permeability_from_free_flow_says_why_it_cannot_be_found():
    pad = {"kind": "circular_pad"}
    with pytest.raises(ValueError, match="positive"):
        study.permeability(pad, "porous", 0.0)
    with pytest.raises(ValueError, match="above ambient"):
        study.permeability({**pad, "ps": 0.1e6}, "porous", 1e-5)
    with pytest.raises(ValueError, match="no restrictor"):
        study.permeability(pad, "porous_thrust", 1e-5)


def test_restrictor_options_explain_themselves():
    """Every option of the restrictor carries help for a tooltip."""
    rows = {row["path"]: row for row in cases.describe("circular_pad")}
    for path, row in rows.items():
        if path.startswith("porous."):
            assert len(row.get("help", "")) > 20, path
    assert "Beavers-Joseph" in rows["porous.slip_coefficient"]["help"]


@pytest.mark.parametrize("kind", sorted(cases.KINDS))
def test_mesh_of_every_kind_is_drawn_where_the_film_is(kind):
    drawn = study.mesh({"kind": kind})
    basis = cases.KINDS[kind]().film().basis
    assert drawn["elements"] == basis.mesh.nelements and drawn["nodes"] == basis.N
    for k, axis in enumerate("xy"):
        values = drawn["lines"][axis]
        points = np.array([v for v in values if v is not None])
        # The edges span the film and no more. 1e-4 of the span: the lines
        # are rounded to five digits; a closed surface is drawn up to its
        # seam, where the periodic mesh keeps one node less than a period.
        lo, hi = basis.mapping.F(basis.X)[k].min(), basis.mapping.F(basis.X)[k].max()
        span = hi - lo
        assert points.min() <= lo and points.max() >= hi
        assert points.min() > lo - 0.05 * span and points.max() < hi + 0.05 * span
        assert values.count(None) >= basis.mesh.nelements  # one break per edge
        assert drawn[axis]["name"] and "scale" in drawn[axis]


def test_mesh_follows_the_mesh_fields_and_gives_the_edge_lengths():
    coarse = study.mesh({"kind": "rectangular_pad", "nx": 4, "ny": 2})
    assert coarse["elements"] == 8
    # 4 by 2 elements have 5·2 + 3·4 = 22 edges, each drawn once
    assert coarse["lines"]["x"].count(None) == 22
    # The spacing may be graded, so only the bounds: the edges across x
    # together span the 40 mm, and no edge is longer than the pad.
    assert 1e-6 < coarse["edge"]["min"] <= 10e-3 < coarse["edge"]["max"] <= 40e-3
    fine = study.mesh({"kind": "rectangular_pad", "nx": 8, "ny": 2})
    assert fine["elements"] == 16 and fine["edge"]["min"] < coarse["edge"]["min"]

    # an unrolled journal: no edge runs back across the seam
    journal = study.mesh({"kind": "journal", "n_circ": 12, "n_axial": 4})
    case = cases.Journal()
    around = 2 * np.pi * case.radius / 12
    # The edges around are one twelfth of the circumference (1e-9: roundoff),
    # and none is longer than the longer of that and the bearing length: an
    # edge drawn back across the seam would be eleven twelfths.
    assert journal["edge"]["min"] <= around * (1 + 1e-9)
    assert journal["edge"]["max"] <= max(around, case.length) * (1 + 1e-9)
    # coordinates that are not both lengths have no edge length
    assert study.mesh({"kind": "spherical_bearing"})["edge"] is None


def test_requests_with_numbers_that_are_not_numbers_are_refused():
    pad = {"name": "pad", "case": {"kind": "circular_pad"}}
    for bad in (float("nan"), float("inf")):
        sweep = [{"path": "position.h", "values": [3e-6, bad, 5e-6]}]
        with pytest.raises(ValueError, match="not a number"):
            study.validate({"cases": [pad], "sweep": sweep})
        with pytest.raises(ValueError, match="not a number"):
            study.validate({"cases": [{**pad, "position": {"rx": bad}}]})
    with pytest.raises(ValueError, match="at most"):
        study.validate({"cases": [{**pad, "name": "x" * 500}]})


def test_a_field_the_geometry_sets_cannot_be_given():
    """The curvature of a restrictor wall belongs to the bearing, not the request."""
    with pytest.raises(ValueError, match="set by the geometry"):
        cases.case_from_dict({"kind": "circular_pad", "porous": {"curvature": 50.0}})
    # a document written from a case carries those fields, unchanged: accepted
    written = cases.case_to_dict(cases.CircularPad())
    assert "curvature" in written["porous"]
    assert cases.case_from_dict(written) == cases.CircularPad()


def test_work_counts_solves_on_the_real_meshes():
    pad = {"case": {"kind": "circular_pad"}}
    nodes = cases.CircularPad().film().basis.N
    sweep = [{"path": "position.h", "values": [3e-6, 4e-6, 5e-6]}]
    cost = study.work({"cases": [pad], "sweep": sweep})
    assert cost == {
        "solves": 3, "nodes": nodes, "nodes_volume": 0, "nodes_body": 0,
        "work": 3 * nodes,
    }  # fmt: skip
    # stiffness: two more solves for each of the three position coordinates
    cost = study.work({"cases": [pad], "sweep": sweep, "stiffness": True})
    assert cost["solves"] == study.solve_count(
        {"cases": [pad], "sweep": sweep, "stiffness": True}
    )
    assert cost["solves"] == 21 and cost["work"] == 21 * nodes

    # the volume model counts VOLUME_WEIGHT times, and is reported apart
    volume = {"case": {"kind": "circular_pad", "porous": {"model": "volume"}}}
    cost = study.work({"cases": [pad, volume], "sweep": sweep})
    assert cost["nodes_volume"] == nodes
    assert cost["work"] == 3 * nodes * (1 + study.VOLUME_WEIGHT)

    # a swept mesh size counts at its largest
    coarse = {"case": {"kind": "rectangular_pad", "nx": 4, "ny": 4}}
    sizes = [{"path": "nx", "values": [4, 16, 8]}]
    largest = cases.RectangularPad(nx=16, ny=4).film().basis.N
    assert study.work({"cases": [coarse], "sweep": sizes})["nodes"] == largest


def test_fields_marked_as_without_effect_change_nothing_in_the_column_model():
    """What idle_rules says of the default pad is what the solver does."""
    rules = study.idle_rules("circular_pad")
    assert set(rules) == {
        "form_error",
        "form_error_type",
        "porous.layer_flow_reduction",
        "porous.layer_thickness",
        "porous.inplane_ratio",
        "porous.rim_open",
        "porous.rim_open_depth",
    }
    changed = {
        "form_error": 2e-6,  # with the shape "none"
        "porous.layer_flow_reduction": 0.5,
        "porous.layer_thickness": 100e-6,
        "porous.inplane_ratio": 4.0,
        "porous.rim_open": True,
        "porous.rim_open_depth": 3e-3,  # with the rim sealed and the column model
    }
    base = cases.CircularPad()
    reference = core.solve_static(base.film(), [5e-6, 0.0, 0.0])
    for path, value in changed.items():
        state = core.solve_static(
            cases.set_path(base, path, value).film(), [5e-6, 0.0, 0.0]
        )
        # 1e-12: the same equations are solved, so only roundoff may differ
        assert state.force("h") == pytest.approx(reference.force("h"), rel=1e-12), path
        assert state.flow_supply == pytest.approx(reference.flow_supply, rel=1e-12), (
            path
        )
    # every rule names a field of the case and gives its reason
    paths = {row["path"] for row in cases.describe("circular_pad")}
    for rule in (r for rows in rules.values() for r in rows):
        assert rule["why"] and rule["path"] in paths
    # both faces of the bushing have theirs
    assert "porous_thrust.rim_open" in study.idle_rules("thrust_bushing")
    assert "lobes" in study.idle_rules("journal")


def test_fields_the_volume_model_uses_do_change_its_solution():
    """The other side of idle_rules: with the volume model these are not idle."""
    base = cases.set_path(
        cases.CircularPad(mesh_refinements=3), "porous.model", "volume"
    )
    reference = core.solve_static(base.film(), [5e-6, 0.0, 0.0])
    used = {"porous.layer_flow_reduction": 0.5, "porous.inplane_ratio": 4.0}
    for path, value in used.items():
        state = core.solve_static(
            cases.set_path(base, path, value).film(), [5e-6, 0.0, 0.0]
        )
        # 1e-3: far above roundoff; the measured changes are 1.6 % and 4.6 %
        assert abs(state.force("h") / reference.force("h") - 1.0) > 1e-3, path


def test_a_mesh_too_large_to_draw_is_still_counted_and_measured():
    doc = {"kind": "rectangular_pad", "nx": 8, "ny": 8}
    drawn = study.mesh(doc)
    counted = study.mesh(doc, max_drawn=63)  # it has 64 elements
    assert drawn["lines"] is not None and counted["lines"] is None
    for key in ("elements", "nodes", "edge"):
        assert counted[key] == drawn[key]


def test_model_version_names_the_package_version_and_the_commit():
    import openairbearing

    assert study.MODEL_VERSION.startswith(openairbearing.__version__)
    result = study.run({"cases": [{"case": {"kind": "circular_pad"}}]})
    assert result["provenance"]["model_version"] == study.MODEL_VERSION


def test_free_flow_and_permeability_are_refused_at_once_for_a_monolithic_bushing():
    """Before anything is built: the body takes far longer than a form can wait."""
    case = cases.ThrustBushing(construction="monolithic")  # the default mesh
    doc = cases.case_to_dict(case)
    built = []
    original = cases.ThrustBushing.film
    cases.ThrustBushing.film = lambda self: built.append(1) or original(self)
    try:
        with pytest.raises(ValueError, match="monolithic thrust bushing"):
            study.free_flow(doc)
        with pytest.raises(ValueError, match="monolithic thrust bushing"):
            study.permeability(doc, "porous", 1e-4)
    finally:
        cases.ThrustBushing.film = original
    assert not built
    # the bonded bushing of the same dimensions has both
    bonded = cases.case_to_dict(dataclasses.replace(case, construction="bonded"))
    flows = study.free_flow(bonded)["values"]
    assert flows["porous"] > 0.0 and flows["porous_thrust"] > 0.0


def test_work_counts_a_porous_body_without_building_it(monkeypatch):
    from openairbearing.core import cases, porous_body

    small = cases.ThrustBushing(
        construction="monolithic", n_theta=12, n_journal=12, n_thrust=10
    )
    film = small.film()
    # the size reported without building is that of the body that is built
    assert small.size() == {
        "film": film.basis.N, "body": film.body.body.basis.N, "model": "body"
    }  # fmt: skip

    def refuse(*args, **kwargs):
        raise AssertionError("work must not build the porous body")

    monkeypatch.setattr(porous_body, "PorousBody", refuse)
    request = {
        "cases": [{"case": {"kind": "thrust_bushing", "construction": "monolithic"}}]
    }
    counted = study.work(request)
    # The default one-piece bushing: its film counts as a volume-model film,
    # so a public server's cap on those refuses it, and its body as the
    # hundreds of thousands of nodes it has.
    assert counted["nodes_volume"] == counted["nodes"] > 5_000
    assert counted["nodes_body"] > 100_000
    assert (
        counted["work"] == counted["solves"] * counted["nodes_body"] * study.BODY_WEIGHT
    )
    bonded = study.work({"cases": [{"case": {"kind": "thrust_bushing"}}]})
    assert bonded["nodes_body"] == 0 and bonded["nodes_volume"] == 0


def test_a_depth_typed_while_the_rim_was_open_is_left_out_once_it_is_closed():
    """The form keeps a typed open depth when the rim is unticked and marks
    it as without effect; the study solves as if it had not been typed,
    while the volume model called from Python refuses it."""
    case = {
        "kind": "circular_pad",
        "mesh_refinements": 3,
        "porous": {"model": "volume", "rim_open": False},
    }
    depth = 0.75 * cases.CircularPad().porous.hp
    typed = {**case, "porous": {**case["porous"], "rim_open_depth": depth}}
    position = {"h": 6e-6}

    def run(doc, sweep=()):
        return study.run(
            {
                "cases": [{"name": "pad", "case": doc, "position": position}],
                "sweep": list(sweep),
            }
        )["cases"][0]

    plain, kept = run(case), run(typed)
    assert kept["errors"] == []
    assert kept["outputs"] == plain["outputs"]  # to the bit
    # the depth stays in the case shown back, for the form to keep
    assert kept["case"]["porous"]["rim_open_depth"] == depth
    field = study.field(typed, position)
    assert field["p"] == study.field(case, position)["p"]
    # A sweep over the depth with the rim closed (rim_open, a yes or no,
    # cannot be swept): every point is the pad without it
    swept = run(typed, [{"path": "porous.rim_open_depth", "values": [1e-3, depth]}])
    assert swept["errors"] == []
    flow = swept["outputs"]["flow_supply"]["values"]
    assert flow == 2 * [plain["outputs"]["flow_supply"]["values"]]
    # and with it open, the depth is used
    opened = {**typed, "porous": {**typed["porous"], "rim_open": True}}
    swept = run(opened, [{"path": "porous.rim_open_depth", "values": [1e-3, depth]}])
    assert swept["errors"] == []
    flow = swept["outputs"]["flow_supply"]["values"]
    assert plain["outputs"]["flow_supply"]["values"] < flow[0] < flow[1]
    # Python, not the workbench: the depth with the rim closed is refused
    with pytest.raises(ValueError, match="needs rim_open=True"):
        core.solve_static(cases.case_from_dict(typed).film(), [6e-6, 0.0, 0.0])


def test_a_key_the_request_does_not_take_is_refused_by_name():
    """A misspelt key would otherwise run another study than asked, silently."""
    pad = {"kind": "circular_pad"}
    refused = (
        ({"cases": [{"case": pad}], "sweeps": []}, "A study request has no 'sweeps'"),
        ({"cases": [{"case": pad}], "stifness": True}, "'stifness'"),
        (
            {"cases": [{"case": pad, "positon": {"h": 2e-6}}]},
            "A case entry has no 'positon'",
        ),
        (
            {
                "cases": [{"case": pad}],
                "sweep": [{"path": "ps", "values": [5e5], "units": "Pa"}],
            },
            "A sweep axis has no 'units'",
        ),
        ({"cases": ["circular_pad"]}, "A case entry is a JSON object"),
    )
    for request, reason in refused:
        with pytest.raises(ValueError, match=reason):
            study.validate(request)


def test_an_axis_of_a_result_is_swept_again_as_it_is():
    """Its label, unit, display and scale are taken and change nothing."""
    pad = {"kind": "circular_pad"}
    plain = {
        "cases": [{"case": pad}],
        "sweep": [
            {"path": "position.h", "values": [4e-6, 6e-6]},
            {"path": "ps", "values": [5e5]},
        ],
    }
    first = study.run(plain)
    carried = first["axes"]
    assert all({"label", "unit", "display", "scale"} <= set(axis) for axis in carried)
    again = study.run({"cases": [{"case": pad}], "sweep": carried})
    assert again["axes"] == first["axes"]
    assert again["cases"][0]["outputs"] == first["cases"][0]["outputs"]
    # anything else beside them is still refused, by name
    extra = [{**carried[0], "colour": "red"}, carried[1]]
    with pytest.raises(ValueError, match="A sweep axis has no 'colour'"):
        study.validate({"cases": [{"case": pad}], "sweep": extra})


def _object_keys(source: str) -> list[set]:
    """The keys of every object literal in a piece of JavaScript.

    Enough for buildRequest: braces are matched, entries split at the commas
    of the object itself, and an entry's key is the name before its colon (or
    the name alone, written short); a spread (...x) has none.
    """
    out = []
    for start, char in enumerate(source):
        if char != "{":
            continue
        depth, entries, entry = 0, [], ""
        for c in source[start + 1 :]:
            if c in "{[(":
                depth += 1
            elif c in "}])":
                if depth == 0:
                    break
                depth -= 1
            if c == "," and depth == 0:
                entries.append(entry)
                entry = ""
            else:
                entry += c
        entries.append(entry)
        keys = set()
        for e in entries:
            name = e.split(":")[0].strip()
            if name.isidentifier():
                keys.add(name)
        out.append(keys)
    return out


def test_every_key_the_workbench_page_sends_is_taken():
    """Read from app.js itself, so a key added to the page is checked too."""
    from pathlib import Path

    import openairbearing.ui

    script = (Path(openairbearing.ui.__file__).parent / "web" / "app.js").read_text()
    start = script.index("function buildRequest()")
    body = script[start : script.index("\n}\n", start)]
    objects = _object_keys(body)
    request = next(k for k in objects if "cases" in k)
    entry = next(k for k in objects if "case" in k and "cases" not in k)
    axis = next(k for k in objects if "path" in k)
    assert request == {"cases", "sweep", "stiffness"}  # what the page sends now
    assert set(request) <= set(study._REQUEST_KEYS)
    assert set(entry) <= set(study._ENTRY_KEYS)
    assert set(axis) <= set(study._AXIS_KEYS)
