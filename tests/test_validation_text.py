"""The text of the validation cases stays short, and in its place.

No case is solved here: the checks read the files. They hold what the
documentation pages rest on (a name, a literal table of parameters, notes of
a bounded length) and keep each verdict to a few words without magnitudes.
"""

import ast
import re
from pathlib import Path

import pytest

from validation.common import verdict_has_magnitudes

CASES = Path(__file__).resolve().parents[1] / "validation" / "cases"
FOLDERS = sorted(p.parent for p in CASES.glob("*/NOTES.md"))
WITH_CASE = [p for p in FOLDERS if (p / "case.py").exists()]
VERDICT_WORDS = 20
NOTES_WORDS = 600
DESCRIPTION_SENTENCES = 3
MARKS = ("", "assumed", "estimated", "fitted")
# the constants of a case that its page shows (docs/conf.py reads them)
TEXT = ("TITLE", "SOURCE", "KIND", "JOURNAL", "MATERIAL", "RELATED",
        "PARAMETERS", "STORED")  # fmt: skip
# first author and year, bearing type, one detail (validation/README.md)
NAME = re.compile(
    r"^\S.* \d{4}, "
    r"(Circular thrust|Annular thrust|Rectangular thrust|Journal|"
    r"Tilting-pad journal), \S"
)


def _constants(path: Path) -> dict:
    """The module-level constants of a case that are written out as literals."""
    found = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                found[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                found[node.targets[0].id] = NotImplemented  # computed
    return found


def _name(folder: Path) -> str:
    return folder.name


def test_every_case_folder_was_found():
    # one folder per paper
    assert len(FOLDERS) >= 20 and len(WITH_CASE) >= 20


@pytest.mark.parametrize("folder", FOLDERS, ids=_name)
def test_notes_are_named_short_and_plainly_worded(folder):
    notes = (folder / "NOTES.md").read_text(encoding="utf-8")
    heading = notes.split("\n", 1)[0]
    assert heading.startswith("# "), "the notes begin with the name of the case"
    assert NAME.match(heading[2:]), f"not in the naming scheme: {heading[2:]}"
    words = len(notes.split())
    assert words <= NOTES_WORDS, f"{words} words; the notes hold at most {NOTES_WORDS}"
    for phrase in (
        "the source",
        "read from a plot",
        "read off",
        "python -m validation",
    ):
        assert phrase not in notes.lower(), f"the notes say '{phrase}'"


@pytest.mark.parametrize("folder", WITH_CASE, ids=_name)
def test_case_text_is_literal_and_matches_its_notes(folder):
    constants = _constants(folder / "case.py")
    for name in ("TITLE", "SOURCE", "KIND", "JOURNAL", "MATERIAL", "PARAMETERS"):
        assert name in constants, f"{name} is missing"
    for name in (*constants.keys() & set(TEXT), "VERDICTS"):
        assert constants.get(name) is not NotImplemented, (
            f"{name} must be written out as a literal: the documentation reads "
            "it without running the case"
        )
    heading = (folder / "NOTES.md").read_text(encoding="utf-8").split("\n", 1)[0]
    assert constants["TITLE"] == heading[2:], "TITLE is the heading of NOTES.md"


@pytest.mark.parametrize("folder", WITH_CASE, ids=_name)
def test_a_case_is_a_table_and_a_few_sentences(folder):
    """What the page of a case shows: parameters, a description, the mesh."""
    constants = _constants(folder / "case.py")
    assert constants["PARAMETERS"], "the table of parameters is not empty"
    for row in constants["PARAMETERS"]:
        assert len(row) == 4 and all(isinstance(cell, str) for cell in row)
        name, value, where, mark = row
        assert name and value and where
        assert mark in MARKS, f"{name}: '{mark}'"
    stored = constants.get("STORED", {})
    assert isinstance(stored, dict)
    for row in constants["PARAMETERS"]:
        row[1].format_map(stored)  # every computed value it names is stored
    related = constants.get("RELATED", [])
    assert isinstance(related, list) and all(isinstance(r, str) for r in related)
    notes = (folder / "NOTES.md").read_text(encoding="utf-8")
    headings = re.findall(r"^#+ .*$", notes, flags=re.M)[1:]
    assert headings == ["## Mesh"], f"only a description and the mesh: {headings}"
    description = notes.split("\n\n")[1]
    sentences = re.findall(r"[.!?](?:\s|$)", description)
    assert 1 <= len(sentences) <= DESCRIPTION_SENTENCES, description


@pytest.mark.parametrize("folder", WITH_CASE, ids=_name)
def test_verdicts_are_a_few_words_each(folder):
    path = folder / "case.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    verdicts = _constants(path).get("VERDICTS")
    assert isinstance(verdicts, dict) and verdicts, "VERDICTS is a literal dict"
    for key, text in verdicts.items():
        assert isinstance(text, str) and text
        words = len(text.split())
        assert words <= VERDICT_WORDS, f"verdict '{key}': {words} words"
        stated = verdict_has_magnitudes(text)
        assert not stated, f"verdict '{key}' states magnitudes {stated}"
    # no verdict text anywhere else: every comparison takes one from VERDICTS
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "verdict":
            written = isinstance(node.value, (ast.Constant, ast.JoinedStr))
            assert not written, f"line {node.value.lineno}: verdict written in place"


@pytest.mark.parametrize(
    "text",
    [
        "within 0.3 of it",
        "12 percent low",
        "12 % low",
        "a factor of two",
        "the flow doubles",
        "about a third lower",
        "off by 0.12",
        "twice as stiff",
        "3 times higher",
    ],
)
def test_a_magnitude_of_agreement_is_found(text):
    assert verdict_has_magnitudes(text)


@pytest.mark.parametrize(
    "text",
    [
        "one half of the bearing",
        "sampled twice",
        "2.5 times ambient",
        "a 3 mm groove",
        "within 3 mm of the rim",
        "Prediction: no input is fitted to these points.",
    ],
)
def test_a_quantity_of_the_bearing_is_not_a_magnitude(text):
    assert not verdict_has_magnitudes(text)
