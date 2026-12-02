"""Bearing cases: fields that follow another one, and what the form texts say.

Each tolerance is stated next to its assertion with the reason for it.
"""

import dataclasses
import json

import numpy as np
import pytest

from openairbearing import study
from openairbearing.core import cases


def _edge_pressures(case) -> dict:
    return {name: p for name, (_, p) in case.film().boundaries.items()}


def test_bore_of_an_annular_pad_follows_ambient_unless_a_pressure_is_given():
    case = cases.AnnularPad()
    assert case.p_inner is None
    assert _edge_pressures(case) == {"inner": case.pa, "outer": case.pa}
    # Ambient pressure changed: the bore goes with it (it stayed at 101325 Pa).
    low = dataclasses.replace(case, pa=50e3)
    assert _edge_pressures(low) == {"inner": 50e3, "outer": 50e3}
    # A bore pressure that is given holds, whatever the ambient pressure.
    chamber = dataclasses.replace(low, p_inner=2e5)
    assert _edge_pressures(chamber) == {"inner": 2e5, "outer": 50e3}


def test_a_following_field_survives_json_paths_limits_and_the_form_description():
    case = cases.AnnularPad()
    # JSON: not given is null, and comes back as not given.
    doc = json.loads(json.dumps(cases.case_to_dict(case)))
    assert doc["p_inner"] is None
    assert cases.case_from_dict(doc) == case
    assert cases.case_from_dict({"kind": "annular_pad", "pa": 50e3}).p_inner is None
    # A number is stored as a float (JSON gives 200000 for 2e5) and round-trips.
    given = cases.case_from_dict({"kind": "annular_pad", "p_inner": 200000})
    assert given.p_inner == 2e5 and isinstance(given.p_inner, float)
    again = json.loads(json.dumps(cases.case_to_dict(given)))
    assert cases.case_from_dict(again) == given
    # By path: a number, and None to follow ambient again.
    by_path = cases.set_path(case, "p_inner", 300000)
    assert by_path.p_inner == 3e5 and isinstance(by_path.p_inner, float)
    assert cases.set_path(by_path, "p_inner", None) == case
    assert cases.get_path(case, "p_inner") is None
    # The limits of the field hold for a given value, in both ways in.
    with pytest.raises(ValueError, match="Bore pressure .* at least"):
        cases.set_path(case, "p_inner", 10.0)
    with pytest.raises(ValueError, match="Bore pressure .* at least"):
        cases.case_from_dict({"kind": "annular_pad", "p_inner": 10.0})
    # None is a value for a following field only.
    with pytest.raises(TypeError):
        cases.set_path(case, "pa", None)
    # A form gets a number to show (what the field takes at the defaults)
    # and the name of the field it follows.
    row = {r["path"]: r for r in cases.describe("annular_pad")}["p_inner"]
    assert row["type"] == "float" and row["default"] == case.pa
    assert row["follows"] == "pa" and "ambient" in row["help"]
    assert json.dumps(cases.describe("annular_pad"))  # nothing a form cannot take
    # The only other field that follows another is the open depth of a rim,
    # which follows the thickness of its own restrictor.
    for kind in cases.KINDS:
        rows = [r for r in cases.describe(kind) if "follows" in r]
        following = {r["path"] for r in rows if r["path"] != "p_inner"}
        restrictors = {"porous"} | (
            {"porous_thrust"} if kind == "thrust_bushing" else set()
        )
        assert following == {f"{r}.rim_open_depth" for r in restrictors}, kind
        for r in rows:
            if r["path"] != "p_inner":
                assert r["follows"] == r["path"].replace("rim_open_depth", "hp")
        assert ("p_inner" in {r["path"] for r in rows}) == (kind == "annular_pad")
    # It can be swept as a number, and a study accepts it.
    request = {
        "cases": [{"case": {"kind": "annular_pad"}}],
        "sweep": [{"path": "p_inner", "values": [1.5e5, 2e5]}],
    }
    (axis,) = study.validate(request)
    assert axis["label"] == "Bore pressure (abs)" and axis["display"] == "MPa"


THRUST_FACES = ("circular_pad", "annular_pad", "rectangular_pad", "thrust_pads")


@pytest.mark.parametrize("kind", THRUST_FACES)
@pytest.mark.parametrize("shape", ["linear", "quadratic"])
@pytest.mark.parametrize("depth", [3e-6, -3e-6])
def test_film_thickness_is_the_smallest_gap_of_an_untilted_face(kind, shape, depth):
    """What the form says of the film thickness, for each kind of thrust face."""
    case = cases.KINDS[kind](form_error=depth, form_error_type=shape)
    film = case.film()
    q = [case.default_position()[name] for name in film.dof_names]
    gap = film.gap(film.basis.doflocs, q)
    # 1e-12 m: the form error is zero at a mesh node (an edge, the centre or
    # the centre line), to the rounding of its position.
    assert gap.min() == pytest.approx(case.gap, abs=1e-12)
    assert gap.max() == pytest.approx(case.gap + abs(depth), abs=1e-12)
    assert "without tilt" in cases.KINDS[kind].help


def test_film_thickness_is_not_the_gap_at_the_centre_of_a_concave_pad():
    case = cases.CircularPad(form_error=3e-6, form_error_type="quadratic")
    film = case.film()
    centre = film.gap(np.zeros((2, 1)), [case.gap, 0.0, 0.0])
    assert centre[0] == pytest.approx(case.gap + 3e-6, abs=1e-15)
    # Annular and sector faces have no film at their origin at all.
    for kind in ("annular_pad", "thrust_pads"):
        nodes = cases.KINDS[kind]().film().basis.doflocs
        assert np.hypot(*nodes).min() > 1e-3
        assert "no film" in cases.KINDS[kind].help


def test_form_error_of_a_rectangular_pad_varies_along_x_only_and_says_so():
    case = cases.RectangularPad(form_error=3e-6, form_error_type="linear")
    film = case.film()
    x = np.array([[0.0, 0.0, 10e-3, 10e-3, -20e-3], [0.0, 15e-3, 0.0, -15e-3, 5e-3]])
    extra = film.gap(x, [0.0, 0.0, 0.0])
    # A roof: the same at every y, falling in proportion to |x| (exact in
    # floating point up to the rounding of |x|/half).
    assert extra == pytest.approx([3e-6, 3e-6, 1.5e-6, 1.5e-6, 0.0], abs=1e-18)
    rows = {r["path"]: r for r in cases.describe("rectangular_pad")}
    assert "roof" in rows["form_error_type"]["help"]
    assert "cylindrical" in rows["form_error_type"]["help"]
    assert "along x only" in rows["form_error"]["help"]
    assert "cone" not in rows["form_error_type"]["help"]
    # The other faces keep the cone and the cap, and the order of the fields
    # of a form is that of every thrust face.
    other = {r["path"]: r for r in cases.describe("circular_pad")}
    assert "cone" in other["form_error_type"]["help"]
    paths = [r["path"] for r in cases.describe("rectangular_pad")]
    assert paths.index("gap") < paths.index("form_error") < paths.index("lx")
