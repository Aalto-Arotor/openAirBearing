"""The store of solved comparisons (validation/store.py): what it keeps, and
when an edit of a case, the package or a library solves it again.

Each test builds a small case and a small package in a folder of its own and
points the store at them. The case module is loaded the way the store loads
a real one (kept between calls, loaded again when case.py changes), so a
process that lives across an edit is tested as it runs.
"""

import json
import sys
import textwrap
import time

import numpy as np
import pytest

from validation import store

CASE = """
import numpy as np
from validation.common import Comparison

TITLE = "a case"
KIND = "benchmark"
SOURCE = "a source"
MATERIAL = "graphite"
STORED = {"k": 2.0}
VERDICTS = {"v": "as it was", "w": "another"}
TOLERANCE = {"one": 0.1, "two": 0.5}
PS = 4e5

def _gain():
    return 1.0

def _model():
    return np.array([1.0, 2.0]) * PS / 4e5 * _gain()

def comparisons():
    return [Comparison("one", "N", "x", [1, 2], [1.0, 2.5], _model(),
                       tolerance=TOLERANCE["one"], verdict=VERDICTS["v"],
                       where="here", extra={"a": np.arange(3), "r": (1, 2)})]

def fitted():
    return {"k": 2.0}

def _style():
    return "-"

def figure(comparisons):
    return _style(), _gain()
"""


@pytest.fixture
def case(tmp_path, monkeypatch):
    """A case and a package in a folder of their own; the store points there.

    case(*edits) applies (old, new) edits to case.py, takes the results and
    returns (solved, comparisons, fitted).
    """
    root = tmp_path / "repo"
    (root / "openairbearing").mkdir(parents=True)
    (root / "openairbearing" / "core.py").write_text("X = 1\n")
    (root / "openairbearing" / "plots.py").write_text("STYLE = '-'\n")
    (root / "uv.lock").write_text("numpy 2\n")
    here = root / "validation"
    (here / "cases" / "demo" / "data").mkdir(parents=True)
    (here / "common.py").write_text("RULES = 1\n")
    path = here / "cases" / "demo" / "case.py"
    path.write_text(textwrap.dedent(CASE))
    (here / "cases" / "demo" / "data" / "points.csv").write_text("x\n1\n")
    monkeypatch.setattr(store, "ROOT", root)
    monkeypatch.setattr(store, "HERE", here)
    monkeypatch.setattr(store, "CASES", here / "cases")
    monkeypatch.setattr(store, "STORE", here / ".results")
    # the process imported the package and common.py after every edit,
    # unless a test says otherwise (run.imported[0])
    imported = [time.time() + 3600.0]
    monkeypatch.setattr(store, "_imported_at", lambda: (imported[0], imported[0]))
    monkeypatch.setattr(store, "_LOADED", {})
    monkeypatch.setattr(store, "WITHHELD", set())
    monkeypatch.delitem(sys.modules, "_validation_store_case_demo", raising=False)
    monkeypatch.delenv("OAB_VALIDATION_FRESH", raising=False)
    solved = []
    real = store._solve
    monkeypatch.setattr(store, "_solve", lambda *a: solved.append(1) or real(*a))

    def run(*edits):
        for old, new in edits:
            text = path.read_text()
            assert old in text, old
            path.write_text(text.replace(old, new))
        solved.clear()
        comparisons, fitted = store.results("demo")
        return bool(solved), comparisons, fitted

    run.root, run.here, run.path, run.imported = root, here, path, imported
    return run


def new_process(monkeypatch):
    """Forget the loaded case module, as a new process would."""
    monkeypatch.setattr(store, "_LOADED", {})
    monkeypatch.delitem(sys.modules, "_validation_store_case_demo", raising=False)


def test_solved_once_then_read_back_as_it_was(case):
    solved, first, fitted = case()
    assert solved and fitted == {"k": 2.0}
    solved, again, fitted = case()
    assert not solved and fitted == {"k": 2.0}
    a, b = first[0], again[0]
    np.testing.assert_array_equal(b.model, a.model)
    np.testing.assert_array_equal(b.extra["a"], np.arange(3))
    assert b.extra["r"] == (1, 2) and b.rms == a.rms and b.status == a.status


def test_values_round_trip(case):
    extra = (
        '{"nan": float("nan"), "inf": -np.inf, "z": 1 + 2j, "zs": np.array([1j, 2]),'
        ' "i": np.int64(3), "keys": {1: "a", (2, 3): "b"}, "nest": ((1, (2,)), [3])}'
    )
    case(('extra={"a": np.arange(3), "r": (1, 2)}', f"extra={extra}"))
    solved, out, _ = case()
    e = out[0].extra
    assert not solved
    assert np.isnan(e["nan"]) and e["inf"] == -np.inf and e["z"] == 1 + 2j
    np.testing.assert_array_equal(e["zs"], np.array([1j, 2]))
    assert e["i"] == 3 and e["keys"] == {1: "a", (2, 3): "b"}
    assert e["nest"] == ((1, (2,)), [3])


def test_figures_and_page_text_do_not_solve_again(case):
    case()
    assert not case(('return "-"', 'return "--"'))[0]  # a figure-only helper
    assert not case(('TITLE = "a case"', 'TITLE = "the case"'))[0]
    solved, out, _ = case(('"as it was"', '"as it is"'))
    assert not solved and out[0].verdict == "as it is"
    solved, out, _ = case(('"one": 0.1', '"one": 0.3'))
    assert not solved and out[0].tolerance == 0.3
    (case.root / "openairbearing" / "plots.py").write_text("STYLE = '--'\n")
    assert not case()[0]  # a drawing module of the package


def test_the_model_its_inputs_and_its_data_solve_again(case):
    case()
    assert case(("PS = 4e5", "PS = 5e5"))[0]
    assert not case()[0]
    (case.here / "cases" / "demo" / "data" / "points.csv").write_text("x\n2\n")
    assert case()[0]


@pytest.mark.parametrize("changed", ["package", "common", "lock", "versions"])
def test_the_package_its_rules_and_the_libraries_solve_again(
    case, monkeypatch, changed
):
    case()
    if changed == "package":
        (case.root / "openairbearing" / "core.py").write_text("X = 2\n")
    elif changed == "common":
        (case.here / "common.py").write_text("RULES = 2\n")
    elif changed == "lock":
        (case.root / "uv.lock").write_text("numpy 3\n")
    else:
        monkeypatch.setattr(store, "_versions", lambda: "another numpy")
    assert case()[0]


def test_the_text_of_the_rules_does_not_solve_again(case):
    """validation/common.py is fingerprinted as code: an edit of its
    docstrings or comments keeps the stored results, an edit of its code
    does not."""
    rules = case.here / "common.py"
    rules.write_text(
        '"""The rules."""\n\n# a comment\nRULES = 1\n\n\n'
        'def rule():\n    """One rule."""\n    return RULES\n'
    )
    assert case()[0]
    rules.write_text(
        '"""The rules, said at length."""\n\n# another comment\nRULES = 1\n\n\n'
        'def rule():\n    """One rule, said better."""\n    return RULES  # it\n'
    )
    assert not case()[0]
    rules.write_text(rules.read_text().replace("return RULES", "return RULES + 1"))
    assert case()[0]


def test_a_process_that_lives_across_an_edit_stores_the_new_solution(case, monkeypatch):
    _, before, _ = case()
    solved, after, _ = case(("PS = 4e5", "PS = 5e5"))
    assert solved
    np.testing.assert_array_equal(after[0].model, 1.25 * before[0].model)
    new_process(monkeypatch)
    solved, again, _ = case()
    assert not solved and store.is_current("demo")
    np.testing.assert_array_equal(again[0].model, after[0].model)


@pytest.mark.parametrize("changed", ["openairbearing/core.py", "validation/common.py"])
def test_a_package_changed_under_the_process_is_not_stored(case, changed):
    # imported (even before the store was), then written on disk
    case()
    case.imported[0] = time.time() - 3600.0
    (case.root / changed).write_text("X = 2\n")
    with pytest.warns(UserWarning, match="not stored"):
        solved = case()[0]
    assert solved and not store.is_current("demo") and "demo" in store.WITHHELD


def test_a_withheld_result_is_marked_and_not_written(case, monkeypatch, tmp_path):
    from validation import __main__ as report

    monkeypatch.setattr(report, "CASES", case.here / "cases")
    monkeypatch.setattr(report, "HERE", tmp_path)
    case()
    case.imported[0] = time.time() - 3600.0
    (case.root / "openairbearing" / "core.py").write_text("X = 2\n")
    with pytest.warns(UserWarning, match="not stored"):
        text = report.report(markdown=False)
    assert "NOT STORED" in text
    with pytest.warns(UserWarning), pytest.raises(SystemExit, match="not written"):
        report.main(["--write"])
    assert not (tmp_path / "RESULTS.md").exists()


@pytest.mark.parametrize(
    "reference",
    [
        "TABLE = {'gain': _gain}\n_used = lambda: TABLE['gain']()",
        "class Model:\n    def gain(self):\n        return _gain()",
        "_used = lambda: globals()['_gain']()",
        "GAIN = _gain()",
        "_used = lambda: _gain()",
    ],
    ids=["dict", "class", "globals", "module-level call", "lambda"],
)
def test_a_helper_the_model_refers_to_indirectly_is_kept(case, reference):
    # the model reaches _gain only through the module-level reference
    case(
        ("    return np.array([1.0, 2.0]) * PS / 4e5 * _gain()",
         "    return np.array([1.0, 2.0]) * PS / 4e5"),
        ("def _model():", f"{reference}\n\ndef _model():"),
    )  # fmt: skip
    assert case(("def _gain():\n    return 1.0", "def _gain():\n    return 2.0"))[0]


def test_a_constant_derived_from_page_text_is_an_input(case):
    case(("PS = 4e5", 'PS = 4e5 if MATERIAL == "graphite" else 5e5'))
    assert case(('MATERIAL = "graphite"', 'MATERIAL = "steel"'))[0]


def test_page_text_the_model_reads_is_an_input(case):
    case(("* _gain()\n", "* _gain() * STORED['k'] / 2\n"))
    assert not case()[0]
    assert case(('STORED = {"k": 2.0}', 'STORED = {"k": 3.0}'))[0]


def test_a_verdict_two_keys_share_solves_again_when_they_change(case):
    case(('"w": "another"', '"w": "as it was"'))
    solved, out, _ = case(('"w": "as it was"', '"w": "other"'))
    assert solved and out[0].verdict == "as it was"


def test_a_composed_verdict_solves_again_when_its_source_changes(case):
    case(('verdict=VERDICTS["v"]', 'verdict=VERDICTS["v"] + "."'))
    solved, out, _ = case(('"as it was"', '"as it is"'))
    assert solved and out[0].verdict == "as it is."


def test_a_marker_under_another_name_solves_again(case):
    case(('tolerance=TOLERANCE["one"]', 'tolerance=TOLERANCE["two"]'))
    solved, out, _ = case(('"two": 0.5', '"two": 0.6'))
    assert solved and out[0].tolerance == 0.6


def test_a_tolerance_keyword_of_another_call_is_an_input(case):
    case(
        ('"two": 0.5}', '"two": 0.5, "solver": 1.0}'),
        (
            "def _model():",
            "def _scale(tolerance):\n    return tolerance\n\ndef _model():",
        ),
        ("* _gain()\n", '* _gain() * _scale(tolerance=TOLERANCE["solver"])\n'),
    )
    solved, out, _ = case(('"solver": 1.0', '"solver": 2.0'))
    assert solved
    np.testing.assert_allclose(out[0].model, [2.0, 4.0])


def test_markers_the_model_reads_are_an_input(case):
    case(("* _gain()\n", "* _gain() * TOLERANCE['one'] * 10\n"))
    solved, out, _ = case(('"one": 0.1', '"one": 0.2'))
    assert solved
    np.testing.assert_allclose(out[0].model, [2.0, 4.0])


@pytest.mark.parametrize(
    "record",
    [
        lambda text: text[:50],
        lambda text: json.dumps({"format": store.FORMAT, "key": store.key("demo")}),
        lambda text: text.replace(f'"format": {store.FORMAT}', '"format": 0'),
        lambda text: "[]",
    ],
    ids=["truncated", "fields missing", "old format", "not a record"],
)
def test_a_malformed_record_is_solved_again(case, record):
    case()
    path = case.here / ".results" / "demo.json"
    path.write_text(record(path.read_text()))
    assert case()[0]


def test_a_value_that_cannot_be_stored_keeps_the_record_before(case):
    case()
    with pytest.raises(TypeError):
        case(('"r": (1, 2)', '"r": object()'))
    assert store._read("demo") is not None


def test_fresh_solves_anyway(case, monkeypatch):
    case()
    monkeypatch.setenv("OAB_VALIDATION_FRESH", "1")
    assert case()[0]
