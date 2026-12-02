"""Figures of the validation cases: the reference and the present solution.

Every case draws its own figures, laid out like the figures of its reference,
because only the case knows how the reference presents its data (which curves
share a plot, what distinguishes them). A case.py defines

    def figure(comparisons):
        fig, axes = plt.subplots(1, 2)
        overlay(axes[0], comparisons[0:3], labels=["0.2 MPa", "0.4 MPa", "0.6 MPa"])
        overlay(axes[1], comparisons[3:6])
        return {
            "The film as it is modelled.": geometry(film()),
            "Fig. 5 of the reference: load and flow over film thickness.": fig,
        }

and ends with

    if __name__ == "__main__":
        show(comparisons, figure)

so that it runs on its own:

    python -m validation.cases.miettinen2024_newway_40mm_pad.case

Each case draws ``geometry`` of the film it solves: the mesh, where the
porous face is, where the gas is supplied, and where the pressure is
prescribed. A report shows it, and
any other figure labelled ``GEOMETRY``, with the mesh. The other figures
reproduce figures of the reference, with a caption of a few words that says
which; what the legend says is not repeated there.

``overlay`` is the shared piece for those: it draws the reference as open
markers (a reference measurement or a reference solution) and the present
solution as a line, and ``legend`` puts the legend above the panels, so that
the figures of all cases read the same way. The colour rule of every figure:
series take blue, red, black and magenta in that order and no other colour;
reference markers are black unless the series of a panel are told apart by
colour, and then each takes the colour of its series; measurement series
take an open circle, triangle, square and diamond in that order; an object
(a pressure, a clearance, a sample) keeps its colour in every figure of a
case; model variants differ by line style, not by colour; a panel with more
than four series is split. Where a comparison states the accuracy of its
instrument, as an absolute value in the unit of the comparison
(``extra={"uncertainty": 0.25}``), the legend names it. Bars are drawn only
where the reference's own figure has them (``bars=True``).

``render_case`` runs one case and saves its figures; the
documentation build calls it once per case, in a worker process.
"""

from __future__ import annotations

import importlib
import traceback
from pathlib import Path

import matplotlib
import matplotlib.lines
import numpy as np

__all__ = ["COLOURS", "MARKERS", "geometry", "legend", "overlay", "render_case", "show"]

# The colours of the series of every validation figure, in this order and no
# others: strong and few, so that the figures of all cases read alike
# whatever the reference used. A panel that would need more is split.
COLOURS = ("blue", "red", "black", "magenta")
# The markers of measurement series, in this order.
MARKERS = ("o", "^", "s", "D")
# The figures of every case: ticks point into the axes, and there is no grid.
matplotlib.rcParams.update(
    {"xtick.direction": "in", "ytick.direction": "in", "axes.grid": False}
)
# label of a figure that draws the film a case solves (`geometry`)
GEOMETRY = "geometry"


def _series(x: np.ndarray) -> list:
    """Index ranges of the curves packed one after another into x.

    A new curve starts where x turns back: the points of one curve are in
    the order of the quantity that was varied.
    """
    if x.size < 3:
        return [slice(0, x.size)]
    step = np.diff(x)
    direction = np.sign(step[np.nonzero(step)[0][0]]) if np.any(step) else 1.0
    breaks = [0, *(np.nonzero(step * direction < 0)[0] + 1), x.size]
    return [slice(a, b) for a, b in zip(breaks[:-1], breaks[1:], strict=True)]


def overlay(
    ax,
    comparisons,
    labels=None,
    colours=None,
    reference="reference measurement",
    model=True,
    bars=False,
):
    """Draw comparisons that share axes into one panel, one colour each.

    labels names what distinguishes them (a supply pressure, a specimen):
    the points of each go into the legend as "<label>, <reference>" and its
    line as "<label>, present solution", for `legend` to lay out. Without
    labels the legend has a generic key for each instead.
    colours are those of the series, `COLOURS` by default; there are at most
    four comparisons. The reference points take the colour of their series
    and the markers of `MARKERS` in order, except for a single comparison
    drawn in the default colours: nothing is told apart by colour there, so
    its points are black and its line blue.
    Axis labels are taken from the first comparison.

    The stated accuracy of an instrument (``extra={"uncertainty": ...}``) is
    named in the legend. It is drawn as bars on the points only with
    bars=True, for a figure whose reference draws error bars too: a figure
    here shows what the figure of the reference shows.

    With model=False only the reference is drawn and the case draws the
    present solution itself, in the same colours: as a smooth curve over the
    whole range, for example, where the comparison has it only at the
    reference points.
    """
    comparisons = list(comparisons)
    single = colours is None and len(comparisons) == 1
    colours = COLOURS if colours is None else colours
    if len(comparisons) > min(len(colours), len(MARKERS)):
        raise ValueError(
            f"{len(comparisons)} series in one panel and {len(colours)} colours:"
            " split the panel"
        )
    notes = []
    for k, c in enumerate(comparisons):
        colour = colours[k]
        points = "black" if single else colour
        label = labels[k] if labels else None
        ax.plot(
            c.x, c.measured, MARKERS[k], color=points, mfc="none", ms=5,
            label=f"{label}, {reference}" if label else None,
        )  # fmt: skip
        accuracy = c.extra.get("uncertainty")
        if accuracy:
            note = f"accuracy of the reference ±{accuracy:g} {c.unit}"
            if note not in notes:
                notes.append(note)
        if accuracy and bars:
            ax.errorbar(
                c.x,
                c.measured,
                yerr=accuracy,
                fmt="none",
                ecolor=points,
                elinewidth=0.7,
                capsize=2,
            )
        if not model:
            continue
        line_label = f"{label}, present solution" if label else None
        for part in _series(c.x):
            line = "-" if part.stop - part.start > 1 else "x"
            ax.plot(
                c.x[part], c.model[part], line, color=colour, lw=1.5, label=line_label
            )
            line_label = None
    first = comparisons[0]
    if not labels:
        # the two generic keys: in the colours of the curve if there is only
        # one, grey (a key, not a series) where the series differ by colour
        many = len(comparisons) > 1
        marker_key = "grey" if many else "black" if single else colours[0]
        line_key = "grey" if many else colours[0]
        ax.plot([], [], "o", color=marker_key, mfc="none", ms=5, label=reference)
        ax.plot([], [], "-", color=line_key, lw=1.5, label="present solution")
    for note in notes:
        ax.plot([], [], " ", label=note)
    ax.set_xlabel(first.x_label, fontsize=9)
    ax.set_ylabel(first.unit, fontsize=9)
    ax.tick_params(labelsize=8)
    return ax


def legend(fig, axes, rows, fontsize=7):
    """One legend above the panels of fig, a row per series: the reference
    in the first column and the present solutions that belong to it on the
    same row.

    rows are tuples of the labels of the entries, as drawn in any of axes;
    None leaves a cell empty. The accuracy that `overlay` names goes into a
    row of its own below them. The figure has a constrained layout.
    """
    found = {}
    for ax in np.atleast_1d(axes).flat:
        for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
            found.setdefault(label, handle)
    named = {label for row in rows for label in row}
    rows = list(rows) + [
        (label,)
        for label in found
        if label.startswith("accuracy of the reference") and label not in named
    ]
    ncol = max(len(row) for row in rows)
    blank = matplotlib.lines.Line2D([], [], linestyle="none")
    # the legend fills its columns one after the other
    entries = [row[k] if k < len(row) else None for k in range(ncol) for row in rows]
    return fig.legend(
        [found[e] if e else blank for e in entries],
        [e or "" for e in entries],
        loc="outside upper center",
        ncol=ncol,
        fontsize=fontsize,
        frameon=False,
    )


def geometry(films, titles=None):
    """Figure of the film or films a case solves: mesh, feed, prescribed edges.

    films is a ``core.Film`` or a list of them (several specimens, or the two
    configurations a case compares); titles names them. Drawn with
    ``openairbearing.plots.plot_geometry``, one panel per film.
    """
    import matplotlib.pyplot as plt

    from openairbearing import plots

    films = list(films) if isinstance(films, (list, tuple)) else [films]
    columns = min(3, len(films))
    rows = -(-len(films) // columns)
    # A long, low film (an unrolled journal) gets a wide, low panel.
    spans = [np.ptp(film.basis.doflocs, axis=1) for film in films]
    same_units = all(film.coords[0][1] == film.coords[1][1] for film in films)
    shape = max(span[1] / span[0] for span in spans) if same_units else 1.0
    width = 4.6 if columns > 1 or shape > 0.5 else 7.0
    height = min(4.2, max(2.0, width * shape + 1.2))
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(width * columns, height * rows),
        squeeze=False,
        constrained_layout=True,
    )
    for k, (ax, film) in enumerate(zip(axes.flat, films, strict=False)):
        plots.plot_geometry(film, ax)
        if titles:
            ax.set_title(titles[k], fontsize=9)
    for ax in axes.flat[len(films) :]:
        ax.set_visible(False)
    fig.set_label(GEOMETRY)  # a report puts it with the mesh, not the results
    return fig


def show(comparisons, figure):
    """Run a case on its own: print its deviations and show its figures."""
    import matplotlib.pyplot as plt

    from validation.common import summary

    compared = comparisons()
    print(summary(compared))
    figure(compared)
    plt.show()


def render_case(case_id: str, out_dir: str | Path) -> dict:
    """Draw one case, save its figures, and return what a report needs.

    The comparisons come from validation/store.py: solved only if what they
    rest on has changed since they were stored.

    The result is JSON-ready: ``figures``, a list of {"file", "caption",
    "geometry"}, the last telling the drawing of the film from the figures of
    the reference, ``fitted``, the values the case computes for its table of
    parameters, and ``error``, the traceback if the case failed.
    """
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {"case": case_id, "figures": [], "error": None}
    try:
        from validation import store

        case = importlib.import_module(f"validation.cases.{case_id}.case")
        comparisons, fitted = store.results(case_id)
        if hasattr(case, "fitted"):  # the values its table of parameters shows
            result["fitted"] = fitted
        drawn = case.figure(comparisons)
        if not isinstance(drawn, dict):
            drawn = {"": drawn}
        for number, (caption, fig) in enumerate(drawn.items()):
            name = f"{case_id}_{number}.png" if len(drawn) > 1 else f"{case_id}.png"
            fig.savefig(out_dir / name, dpi=150)
            result["figures"].append(
                {
                    "file": name,
                    "caption": caption,
                    "geometry": fig.get_label() == GEOMETRY,
                }
            )
            plt.close(fig)
    except Exception:
        result["error"] = traceback.format_exc()
    return result
