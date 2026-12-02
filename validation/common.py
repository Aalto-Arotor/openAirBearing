"""What every validation case is built from.

A case module defines:

    TITLE        one line
    SOURCE       full citation with DOI or report number
    KIND         "measurement" (compared with an experiment) or
                 "benchmark" (compared with another author's calculation)
    JOURNAL      where the source was published, for the table of cases
    MATERIAL     the porous material, for the same table
    RELATED      list of other sources the case uses (optional)
    PARAMETERS   list of (parameter, value, where the source gives it, mark):
                 what the case takes from its source, and with the mark
                 "assumed", "estimated" or "fitted"
                 everything the source does not give. Literal, like every
                 constant above: the documentation reads them without
                 running the case
    STORED       dict of the values the case itself computes and shows in
                 PARAMETERS (a fitted height, a permeability), as last
                 computed, in the unit they are shown in; a value of
                 PARAMETERS names one as "{key:.2f}". The page shows the
                 value of the run, and the validation test says so when it
                 has moved from the stored one (optional, with ``fitted``)
    VERDICTS     dict of the verdict texts of its comparisons, by a short
                 key: a literal dict of plain strings, each a few words
    def comparisons() -> list[Comparison]
    def figure(comparisons) -> {caption: matplotlib Figure}
    def fitted() -> dict          the computed values, by the keys of STORED

``comparisons`` solves the model and returns one Comparison per curve or
number that is compared. ``figure`` draws the film that is solved and then
the figures of the source with the result laid over them
(validation/figures.py).

What a comparison is for. A measurement is evidence to read, not a gate to
satisfy: every one carries uncertainty that the source seldom states (the
zero of a gap, the permeability of the actual specimen, a figure read by
eye), and a better model can move away from a measurement as well as toward
it. So:

- The numbers (mean, rms and worst deviation, and where along the curve the
  model is high or low) are computed from the run, every time, and are never
  written down by hand. ``python -m validation`` prints
  them; nothing of it is kept in the repository.
- ``verdict`` says in a few words what one comparison is and what it rests
  on: a prediction from the stated inputs, an input fitted to this curve,
  an assumed input, code to code. NOTES.md says, once for the case, what
  the bearing is, which published data are compared, and which inputs are
  assumed or fitted. Neither evaluates the agreement or states its magnitude:
  the figures and the computed numbers are the result.
- ``tolerance`` is the rms deviation the comparison had when it was last
  looked at, rounded up. It is a marker for change, not a claim of accuracy.
  For a benchmark (another calculation of the same equations, or a closed
  form) exceeding it fails the test: there the answer is known. For a
  measurement it is reported, as is a comparison that has come in at under
  half of it, and the test passes: someone should look, and then move the
  marker.

Honesty rules for a case:

- Every measured number says where it came from: table or figure, and page.
  Numbers read off a figure are marked ``digitised=True``; they are only as
  good as the reading (a few percent of the axis range).
- Model inputs come from the source. Nothing is tuned to improve agreement
  unless the source itself fitted it, and then PARAMETERS says so.
- An equivalent clearance (``Porous.equivalent_clearance``, a constant added
  to the gap) can make almost any thin-film experiment fit. A case may use
  one only if the source measured or states it, never one chosen here, and
  it must also show the comparison without it, as a separate Comparison
  whose name says which is which.
"""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# When this module was imported: see openairbearing._IMPORTED_AT.
_IMPORTED_AT = time.time()

__all__ = [
    "Comparison",
    "ValidationNote",
    "disc_pad",
    "load_columns",
    "summary",
    "verdict_has_magnitudes",
]


class ValidationNote(UserWarning):
    """A comparison moved against its marker: information, not a failure."""


_NUMBER = r"\d+(?:\.\d+)?"
_UNIT = r"(?! ?(?:[µmk]?m|mm|bar|[kM]?Pa|Hz|rpm|K|°)\b)"  # not a quantity with a unit
_MORE = r"(?:as|the|too|higher|lower|larger|smaller|more|less)"
_PART = r"(?:half|third|quarter)"
_MAGNITUDES = (
    _NUMBER + r"\s*(?:%|percent\b|per cent\b)",
    r"\b(?:within|off by|by|to|of) " + _NUMBER + _UNIT,
    r"\ba factor of \w+",
    r"\b" + _NUMBER + r" times " + _MORE + r"\b",
    r"\b(?:two|three|four|five|ten) times\b",
    r"\btwice (?:as|the|that|what)\b",
    r"\b(?:double[ds]?|doubling|halve[ds]?|halving)\b",
    r"\b(?:by|about|nearly|almost|over|under|only) (?:a |one )?" + _PART + r"\b",
    r"\b(?:half|a third|a quarter|two thirds) as\b",
    r"\b(?:half|a third|a quarter|two thirds) of (?:the|its) (?:measured|reference)\b",
)


def verdict_has_magnitudes(text: str) -> list:
    """Agreement magnitudes written into prose: "12 %", "within 0.3", "twice as".

    Returns what was found. A quantity of the bearing itself ("a 3 mm
    groove", "2.5 times ambient", "one half of the bearing", "sampled
    twice") is not one; a percentage always counts, because a layer of 15 %
    belongs in PARAMETERS or the comparison name, not in a verdict.
    """
    import re

    found = []
    for pattern in _MAGNITUDES:
        found += [m.group(0) for m in re.finditer(pattern, text, flags=re.I)]
    return found


@dataclass
class Comparison:
    """One compared quantity: a curve over x, or a single number.

    measured and model are in the same unit. deviation is relative to the
    measured value at each point; ``scale`` replaces the measured value in
    the denominator where it passes through zero (for example a moment).
    """

    name: str
    unit: str
    x_label: str
    x: np.ndarray
    measured: np.ndarray
    model: np.ndarray
    tolerance: float  # rms deviation when last looked at, rounded up: a marker
    verdict: str  # what the comparison rests on; no magnitudes
    where: str  # table or figure and page of the measured values
    digitised: bool = False
    scale: float | None = None
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        self.x = np.atleast_1d(np.asarray(self.x, dtype=float))
        self.measured = np.atleast_1d(np.asarray(self.measured, dtype=float))
        self.model = np.atleast_1d(np.asarray(self.model, dtype=float))

    @property
    def deviation(self) -> np.ndarray:
        """(model - measured) / measured at each point."""
        denominator = self.measured if self.scale is None else self.scale
        return (self.model - self.measured) / denominator

    @property
    def rms(self) -> float:
        return float(np.sqrt(np.mean(self.deviation**2)))

    @property
    def mean(self) -> float:
        return float(np.mean(self.deviation))

    @property
    def worst(self) -> float:
        return float(np.max(np.abs(self.deviation)))

    @property
    def status(self) -> str:
        """Against its marker: "worse", "better" (under half of it) or "as before".

        "undefined" if the deviation is not a number, which must not pass
        for "as before".
        """
        if not np.isfinite(self.rms):
            return "undefined"
        if self.rms > self.tolerance:
            return "worse"
        return "better" if self.rms < 0.5 * self.tolerance else "as before"

    @property
    def trend(self) -> str:
        """Mean deviation over the lowest and the highest third of x.

        Shows where along the curve the model is high or low; empty for
        fewer than six points.
        """
        if self.x.size < 6:
            return ""
        order = np.argsort(self.x, kind="stable")
        third = self.x.size // 3
        low = float(np.mean(self.deviation[order[:third]]))
        high = float(np.mean(self.deviation[order[-third:]]))
        return f"{low:+.0%} at low x, {high:+.0%} at high x"


def load_columns(path: Path | str) -> dict:
    """Columns of a CSV file with a header row, as float arrays by name.

    Lines starting with # are comments (use them for the provenance).
    """
    with open(path, newline="") as handle:
        rows = list(csv.reader(line for line in handle if not line.startswith("#")))
    header, body = rows[0], np.array(rows[1:], dtype=float)
    return {name.strip(): body[:, k] for k, name in enumerate(header)}


def summary(comparisons: list) -> str:
    """Plain-text table of a case's comparisons."""
    head = f"{'quantity':44s} {'points':>6s} {'mean':>8s} {'rms':>8s} {'worst':>8s}"
    lines = [head + "  against marker"]
    for c in comparisons:
        numbers = f"{c.x.size:6d} {c.mean:+8.1%} {c.rms:8.1%} {c.worst:8.1%}"
        lines.append(f"{c.name[:44]:44s} {numbers}  {c.status}")
    return "\n".join(lines)


def disc_pad(radius, porous, ps, pa=101325.0, gas=None, rings=(), nrefs=3, radial=None):
    """Circular pad that moves axially only, with circles of mesh nodes on ``rings``.

    ``core.circular_pad`` with its mesh (circles of nodes on the radii in
    ``rings``, the edges of a feed groove or hole behind the restrictor, and
    thinner elements toward them and the rim), kept to the film thickness h
    as its only position coordinate: an axial load needs no tilt, and one
    coordinate is a third of the work of three. ``porous.feed_area`` and
    position-dependent restrictor data are functions of x = (x, y). Nothing
    changes around such a pad, so nrefs can be low and radial (the refinement
    along the radius, ``meshes.disc``) higher.
    """
    from dataclasses import replace

    from openairbearing import core

    film = core.circular_pad(
        radius, porous=porous, ps=ps, pa=pa, gas=core.AIR if gas is None else gas,
        nrefs=nrefs, radial=radial, rings=[r for r in rings if 0.0 < r < radius],
    )  # fmt: skip
    return replace(film, gap=lambda x, q: q[0] + 0.0 * x[0], dof_names=("h",))
