"""Run the validation cases and print what they show.

    python -m validation [case id ...]            plain text
    python -m validation --markdown [case id ...]  Markdown, for a report
    python -m validation --write                   Markdown into validation/RESULTS.md
    python -m validation --figures DIR [case id ...]  the figures, as PNG files
    ... --fresh                                     solve, even if the stored
                                                    results are current

The comparisons are kept in validation/.results/ (validation/store.py) and
solved again only when what they rest on changes, so redrawing or rereading
a case costs no solution.

The results are not kept in the repository (validation/RESULTS.md and the
store validation/.results/ are ignored by git). The documentation does not
use RESULTS.md: it reads the cases through the store when it is built.
"""

import datetime
import subprocess
import sys
from pathlib import Path

from validation import store
from validation.common import summary

HERE = Path(__file__).parent
CASES = HERE / "cases"


def _revision() -> str:
    try:
        out = subprocess.run(
            ["git", "describe", "--always", "--dirty"],
            cwd=HERE, capture_output=True, text=True, check=True,
        )  # fmt: skip
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown revision"


def report(wanted=(), markdown=True, fresh=False) -> str:
    out = []
    case_ids = sorted(p.parent.name for p in CASES.glob("*/case.py"))
    if markdown:
        out += [
            "# Validation results",
            "",
            f"Computed at {_revision()} on {datetime.date.today().isoformat()} by "
            "`python -m validation`. Deviations are (model - reference) / "
            "reference: mean, root-mean-square and worst over the points of each "
            'comparison. "Along x" is the mean deviation over the lowest and the '
            'highest third of the points. "Marker" compares the rms with the '
            "value it had when the case was last looked at.",
            "",
            "Read each case's parameters and notes before quoting a number "
            "from this table.",
            "",
        ]
    for case_id in case_ids:
        if wanted and case_id not in wanted:
            continue
        comparisons, _ = store.results(case_id, fresh=fresh)
        case = store._load(case_id)
        withheld = (
            "NOT STORED: the package or common.py changed on disk while this ran; "
            "these are the old code's results"
        )
        if not markdown:
            out += [
                f"\n{case_id}: {case.TITLE} [{case.KIND}]",
                f"  {case.SOURCE}",
                "  " + summary(comparisons).replace("\n", "\n  "),
            ]
            if case_id in store.WITHHELD:
                out.append(f"  {withheld}")
            continue
        out += [
            f"## {case_id}",
            "",
            f"{case.TITLE} ({case.KIND}). {case.SOURCE}",
            "",
            *([f"**{withheld}.**", ""] if case_id in store.WITHHELD else []),
            "| Quantity | Points | Mean | RMS | Worst | Along x | Marker "
            "| Read from a plot |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for c in comparisons:
            out.append(
                f"| {c.name} | {c.x.size} | {c.mean:+.1%} | {c.rms:.1%} | "
                f"{c.worst:.1%} | {c.trend} | {c.status} | "
                f"{'yes' if c.digitised else 'no'} |"
            )
        out.append("")
    return "\n".join(out) + "\n"


def figures(out_dir, wanted=(), fresh=False) -> None:
    """Save the figures of the cases as PNG files in out_dir and print them."""
    from validation.figures import render_case

    case_ids = sorted(p.parent.name for p in CASES.glob("*/case.py"))
    for case_id in case_ids:
        if wanted and case_id not in wanted:
            continue
        if fresh:
            store.results(case_id, fresh=True)
        result = render_case(case_id, out_dir)
        if result["error"]:
            print(f"{case_id}: failed\n{result['error']}")
            continue
        for drawn in result["figures"]:
            print(Path(out_dir) / drawn["file"])


def main(arguments):
    fresh = "--fresh" in arguments
    if "--figures" in arguments:
        at = arguments.index("--figures")
        if at + 1 >= len(arguments) or arguments[at + 1].startswith("--"):
            raise SystemExit("--figures takes the folder to save them in.")
        out_dir = arguments[at + 1]
        rest = arguments[:at] + arguments[at + 2 :]
        figures(out_dir, [a for a in rest if not a.startswith("--")], fresh)
        return
    wanted = [a for a in arguments if not a.startswith("--")]
    if "--write" in arguments:
        if wanted:  # a report of some cases must not replace the whole one
            raise SystemExit("--write takes no case ids: it writes every case.")
        target = HERE / "RESULTS.md"
        text = report(wanted, markdown=True, fresh=fresh)
        if store.WITHHELD:
            raise SystemExit(
                "not written: the code changed on disk during the run, and these "
                f"cases are of the old code: {', '.join(sorted(store.WITHHELD))}"
            )
        target.write_text(text)
        print(f"wrote {target}")
        return
    print(report(wanted, markdown="--markdown" in arguments, fresh=fresh), end="")


if __name__ == "__main__":
    main(sys.argv[1:])
