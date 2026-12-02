# Validation

Comparisons of openairbearing with published measurements and with other
authors' calculations. The reference documents are not in this repository; each
case cites its reference.

    python -m validation                 # every case: deviations and trend
    python -m validation --markdown      # the same as Markdown, for a report
    python -m validation --write         # the Markdown report, into RESULTS.md
    python -m validation --figures DIR   # the figures of the cases, as PNG files
    pytest -m validation                 # solves every case afresh: what moved

The numbers are computed from the code and are not kept in the repository;
`RESULTS.md` is ignored by git. A solved case's comparisons are kept in
`.results/` (also ignored), keyed by a fingerprint of what they rest on: the
package (less its drawing modules), `common.py`, the installed versions of
Python and the numerical libraries, the lock file, the case's data and its
model code. The report, `--figures` and the documentation read them back
until one of those changes, so an edit of a figure, a verdict or a marker
costs no solution; `--fresh` (or `OAB_VALIDATION_FRESH=1`) solves anyway.
`pytest -m validation` always solves, and stores what it solved. A figure
draws from its comparisons: a heavy case keeps what its figures need there,
in `extra` (`store.py`).

A case is named by its reference and what is compared, the same way for
all: first author and year, bearing type, one distinguishing detail. For
example "Miettinen 2024, Circular thrust, New Way 40 mm pad". Bearing types
are Circular thrust, Annular thrust, Rectangular thrust, Journal and
Tilting-pad journal; one paper is one case. The name is the `TITLE` of
`case.py` and the heading of `NOTES.md`.

Each case is a folder in `cases/` with:

- `case.py`: title, reference, where it was published, the porous
  material, `PARAMETERS` (what the case takes from its reference, each
  value the reference does not give marked as assumed, estimated or fitted),
  `comparisons()`, which computes the present solution and returns what is
  compared, and
  `figure(comparisons)`, which draws the film it solves (mesh, feed and
  prescribed pressures) and then the figures of the reference with the
  present solution laid over them. A case runs on its own, printing its deviations and
  showing its figures: `python -m validation.cases.miettinen2024_newway_40mm_pad.case`;
- `data/`: the measured or published values as CSV, each file starting with
  comment lines that say which table or figure and page it came from, and
  whether it was digitised;
- `NOTES.md`: the name of the case, a factual description of at most three
  sentences (the bearing, the published data compared, the inputs assumed
  or fitted), and the mesh with its convergence.

The rules a case follows are in `common.py`. The important ones:

- Inputs come from the reference and are not tuned for agreement.
- A measurement is evidence to read, not a gate. Each carries uncertainty
  of its own, and a better solution may move away from one. The test fails
  only when a case breaks or a benchmark with a known answer gets worse;
  a measurement that moved is reported, and passes.
- Numbers of agreement are never written by hand. The table and where
  along the curve the present solution is high or low are computed. The
  verdict of a comparison and `NOTES.md` say what is compared and which
  inputs are assumed or fitted; they do not evaluate the agreement. The
  figures are the result.