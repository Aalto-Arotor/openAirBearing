"""Every validation case runs; what it shows is reported, not enforced.

A measurement carries uncertainty of its own, so agreement with one is
evidence to read, not a gate (see validation/common.py). This test fails when

- a case does not run, compares nothing, or has a reference value, a
  result or a deviation that is not finite;
- a case lacks its source, kind, parameters, or the origin of a reference
  value;
- a verdict states magnitudes of agreement, which belong to the computed
  table and go stale in prose;
- a benchmark (another calculation of the same equations, or a closed form)
  deviates more than its marker: there the answer is known.
- a case cannot draw its figures: ``figure`` is called on the comparisons
  just computed, so a broken plot is found here and not when the
  documentation is built.

A measurement that deviates more than its marker, and any comparison that
has come in at under half of it, is reported as a ``ValidationNote`` warning
in the test summary and passes. Look at it, and move the marker.

Slow: ``pytest -m validation``.
"""

import importlib
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from validation import store  # noqa: E402
from validation.common import ValidationNote, verdict_has_magnitudes  # noqa: E402

CASE_DIR = Path(__file__).resolve().parents[1] / "validation" / "cases"
CASES = sorted(path.parent.name for path in CASE_DIR.glob("*/case.py"))
# how far a computed value may be from its stored one before it is reported:
# the stored values are written with three digits
STORED_TOLERANCE = 0.005


@pytest.mark.validation
@pytest.mark.parametrize("case_id", CASES)
def test_validation_case(case_id):
    case = importlib.import_module(f"validation.cases.{case_id}.case")
    for name in ("TITLE", "SOURCE", "KIND", "JOURNAL", "MATERIAL"):
        assert getattr(case, name, None), f"{case_id} must state its {name}"
    assert getattr(case, "PARAMETERS", None), f"{case_id} must state its PARAMETERS"
    assert case.KIND in ("measurement", "benchmark")
    # solved afresh, never read back: the tier checks the code as it is; the
    # result is stored for the figures and the report (validation/store.py)
    comparisons, computed = store.results(case_id, fresh=True)
    assert comparisons, f"{case_id} compares nothing"
    failures = []
    for c in comparisons:
        label = f"{case_id}: {c.name}"
        assert c.verdict and c.where, f"{label} lacks verdict or source"
        assert np.all(np.isfinite(c.model)), f"{label}: model values not finite"
        assert np.all(np.isfinite(c.measured)), f"{label}: reference not finite"
        assert np.isfinite(c.rms), f"{label}: the deviation is not a number"
        stated = verdict_has_magnitudes(c.verdict)
        assert not stated, (
            f"{label}: the verdict states magnitudes {stated}; leave the "
            "numbers to the computed table"
        )
        if c.status == "as before":
            continue
        # a deviation in decades (a log10 compared against one decade) is
        # not a share
        if c.unit == "decades":
            rms, marker = f"{c.rms:.2f} decades", f"{c.tolerance:.2f} decades"
        else:
            rms, marker = f"{c.rms:.1%}", f"{c.tolerance:.0%}"
        message = f"{label}: rms deviation {rms}, marker {marker}: {c.status}"
        if c.status == "worse" and case.KIND == "benchmark":
            failures.append(message)
        else:
            warnings.warn(message, ValidationNote, stacklevel=1)
    # A value the case computes and its table shows (a fitted height, a
    # permeability) that has left its stored value: the table of a page built
    # without solving the case would be wrong, and something moved the fit.
    stored = getattr(case, "STORED", {})
    if stored:
        assert set(computed) == set(stored), f"{case_id}: fitted() and STORED differ"
        for key, was in stored.items():
            moved = abs(computed[key] - was) / abs(was)
            if moved > STORED_TOLERANCE:
                warnings.warn(
                    f"{case_id}: {key} is {computed[key]:.4g}, stored {was:.4g} "
                    f"({moved:.1%} apart): update STORED if the move is understood",
                    ValidationNote,
                    stacklevel=1,
                )
    try:
        drawn = case.figure(comparisons)
        figures = drawn if isinstance(drawn, dict) else {"": drawn}
        assert figures, f"{case_id} draws no figure"
        for caption, fig in figures.items():
            assert fig.axes, f"{case_id}: the figure '{caption[:40]}' is empty"
            fig.canvas.draw()  # what a savefig would run into
    finally:
        plt.close("all")
    assert not failures, "; ".join(failures)
