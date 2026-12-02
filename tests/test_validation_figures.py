"""Every validation case draws its own figures and runs on its own.

Read from the source of each case, so that the check costs nothing: the
figures themselves are drawn when the documentation is built.
"""

import ast
from pathlib import Path

import pytest

CASES = Path(__file__).resolve().parents[1] / "validation" / "cases"
CASE_FILES = sorted(CASES.glob("*/case.py"))


@pytest.mark.parametrize("path", CASE_FILES, ids=lambda p: p.parent.name)
def test_case_draws_its_figures(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert "figure" in functions, "a case defines figure(comparisons)"
    arguments = [a.arg for a in functions["figure"].args.args]
    assert arguments == ["comparisons"]
    # run on its own: python -m validation.cases.<id>.case
    guard = [n for n in tree.body if isinstance(n, ast.If)]
    assert any("__main__" in ast.unparse(n.test) for n in guard)
    assert "show(comparisons, figure)" in ast.unparse(tree)


def test_the_cases_were_found():
    assert len(CASE_FILES) >= 20


# the series colours of `validation.figures.COLOURS`; grey only for the
# generic legend keys, white and none for faces
ALLOWED_COLOURS = {"blue", "red", "black", "magenta", "grey", "white", "none"}


@pytest.mark.parametrize(
    "path",
    [*CASE_FILES, CASES.parent / "figures.py"],
    ids=lambda p: p.parent.name if p.name == "case.py" else p.name,
)
def test_figures_use_only_the_series_colours(path):
    from matplotlib import colors

    named = {*colors.CSS4_COLORS, *colors.TABLEAU_COLORS}
    found = {
        n.value
        for n in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(n, ast.Constant) and isinstance(n.value, str)
    }
    cycle = {f"C{k}" for k in range(10)}
    others = sorted(
        v
        for v in found
        if (v in named and v not in ALLOWED_COLOURS)
        or v in cycle
        or v.startswith("tab:")
    )
    assert not others, f"colours outside blue, red, black, magenta: {others}"
