"""Sphinx configuration: the documentation is built from the code base.

    uv run --group docs sphinx-build -b html docs docs/_build/html

Three things are generated on every build, and none of them is in git:

- the API reference, from the docstrings (autosummary, into docs/api/generated);
- the example gallery, by running examples/ex*.py (sphinx-gallery, into
  docs/auto_examples);
- one page per validation case: the case is solved and drawn against its
  reference, and the page is put together from that, its case.py and its
  NOTES.md (``write_validation_pages`` below, into docs/validation/cases).

A quick build, for a change of the text: add -D plot_gallery=0 (the examples
are not run) and -D validation_solve=0 (the validation cases are not solved).
"""

from __future__ import annotations

import ast
import builtins
import concurrent.futures
import hashlib
import json
import logging
import multiprocessing
import os
import re
import shutil
import sys
from pathlib import Path

DOCS = Path(__file__).parent
ROOT = DOCS.parent
sys.path.insert(0, str(ROOT))  # the working tree, not an installed copy

from sphinx.util import logging as sphinx_logging  # noqa: E402

import openairbearing  # noqa: E402

logger = sphinx_logging.getLogger(__name__)

# The API pages are written afresh: one left from a module that has since been
# renamed or removed would fail the build.
shutil.rmtree(DOCS / "api" / "generated", ignore_errors=True)

project = "OpenAirBearing"
author = "Mikael Miettinen and contributors"
copyright = "2026 Mikael Miettinen"
release = openairbearing.__version__
version = ".".join(release.split(".")[:2])

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "myst_parser",
    "sphinx_gallery.gen_gallery",
]

exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "validation/cases/table.md",  # written here, shown inside validation/index
]
templates_path = ["_templates"]
# the gallery configuration holds a function, which Sphinx cannot cache
suppress_warnings = ["config.cache"]

# --- pages written in Markdown ---------------------------------------------

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
myst_enable_extensions = ["colon_fence", "deflist", "dollarmath"]
myst_heading_anchors = 3

# --- API reference from the docstrings -------------------------------------

autosummary_generate = True
autodoc_member_order = "bysource"
autodoc_typehints = "signature"
# undocumented members are listed too: a bearing case is described by its fields
autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    # fields a case inherits are its inputs too; stop at the built-in exceptions
    "inherited-members": "RuntimeError",
    "show-inheritance": True,
}
# dataclass fields are described by the comment above each of them
autodoc_preserve_defaults = True
add_module_names = False

_LIST_ITEM = re.compile(r"^([-*+]|\d+[.)]|\[\d+\])\s")
_FIELD = re.compile(r"^([a-z_]\w*(?:, [a-z_]\w*)*): (.*)$")


def _indented(line: str) -> bool:
    return line.startswith((" ", "\t"))


def plain_docstring(app, what, name, obj, options, lines):
    """Turn the plain-text docstrings into reStructuredText.

    The docstrings are written to be read in the source, without markup.
    Three of their habits need translating, paragraph by paragraph:

    - a formula or code sample is an indented paragraph: shown as written,
      as a literal block, instead of being reflowed as a quotation;
    - arguments are described as ``name: text`` lines with hanging
      continuation lines: shown as a list, one item per name;
    - ``|x|`` is an absolute value, not a substitution.
    """
    blocks, block = [], []
    for line in list(lines) + [""]:
        if line.strip():
            block.append(line)
        elif block:
            blocks.append(block)
            block = []

    out: list[str] = []
    literal = False  # inside a run of indented paragraphs
    after_list = False
    for block in blocks:
        if _indented(block[0]):
            if not literal and not after_list:
                out += ["::", ""]
                literal = True
            out += block + [""]
            continue
        literal = False
        text = [line.replace("|", "\\|") for line in block]
        after_list = bool(_LIST_ITEM.match(text[0]))
        if after_list or text[0].startswith(".. ") or text[-1].endswith("::"):
            out += text + [""]
            literal = text[-1].endswith("::")
            continue
        fields = [line for line in text if _FIELD.match(line)]
        if len(fields) >= 2 and _FIELD.match(text[0]):
            for line in text:
                match = None if _indented(line) else _FIELD.match(line)
                if match:
                    out.append(f"- **{match.group(1)}**: {match.group(2)}")
                else:
                    out.append("  " + line.strip())
            out.append("")
            after_list = True
            continue
        out += [line.strip() for line in text] + [""]
    lines[:] = out


# --- example gallery from examples/ ----------------------------------------


def example_file(gallery_conf, fname):
    """Give the example about to run its ``__file__``.

    sphinx-gallery runs each script in a stand-in ``__main__`` without
    ``__file__``; the examples find their data files with it, as any script
    does. A name missing from a module is looked up in builtins.
    """
    builtins.__file__ = str(ROOT / "examples" / Path(fname).name)


# The examples are run inside this process. Worker processes that are forked
# see the functions an example defines; spawned ones could not import them.
multiprocessing.set_start_method("fork", force=True)
logging.getLogger("skfem").setLevel(logging.WARNING)

sphinx_gallery_conf = {
    "reset_modules": ("matplotlib", "seaborn", example_file),
    "examples_dirs": ["../examples"],
    "gallery_dirs": ["auto_examples"],
    # every example is shown; ex00 starts the web server, so it is not run
    "filename_pattern": r"/ex(?!00)\d\d_",
    "ignore_pattern": r"__init__\.py",
    "within_subsection_order": "FileNameSortKey",
    "download_all_examples": False,
    "remove_config_comments": True,
    "matplotlib_animations": False,
    "show_signature": False,
    "abort_on_example_error": False,
    "plot_gallery": "True",
}

# --- validation cases -------------------------------------------------------


# What a page shows of a case, written out in its case.py. None of it
# changes what the case computes.
_TEXT_ONLY = (
    "TITLE",
    "SOURCE",
    "KIND",
    "JOURNAL",
    "MATERIAL",
    "RELATED",
    "PARAMETERS",
    "STORED",
    "VERDICTS",
)


def _constants(path: Path) -> dict:
    """The text constants of a case, without running it."""
    found = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in _TEXT_ONLY:
                try:
                    found[target.id] = ast.literal_eval(node.value)
                except ValueError:  # computed, so it would be missing from the page
                    logger.warning(
                        "%s: %s must be written out as a literal", path, target.id
                    )
    return found


def _code(path: Path) -> bytes:
    """What a Python file computes, for telling whether a result is still good.

    The syntax tree without docstrings, and without the text constants of a
    case that only the page shows: an edit of a comment, a docstring, a
    verdict or a parameter is not a reason to solve a case again.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [
        node
        for node in tree.body
        if not (
            isinstance(node, ast.Assign)
            and all(
                isinstance(t, ast.Name) and t.id in _TEXT_ONLY for t in node.targets
            )
        )
    ]
    owners = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    for node in ast.walk(tree):
        if isinstance(node, owners) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                if isinstance(first.value.value, str):
                    node.body[0] = ast.Pass()
    return ast.dump(tree).encode()


def _digest(paths) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(_code(path) if path.suffix == ".py" else path.read_bytes())
    return digest.hexdigest()


def _versions() -> str:
    """Python and the libraries a result depends on."""
    from importlib.metadata import version

    names = ("numpy", "scipy", "scikit-fem", "matplotlib")
    return " ".join([sys.version.split()[0], *(f"{n} {version(n)}" for n in names)])


def run_validation_cases(case_ids: list, only: str = "") -> dict:
    """Run every case and draw its figure; the result of each, by case id.

    Nothing of a result is kept in the repository, so the cases are solved
    here. A result is reused from docs/_build/validation while what it rests
    on has not changed: the code and data of the case, the solver core, the
    plot module, the validation helpers, and the versions of Python and the
    numerical libraries. The text of a case and the workbench are not part
    of that, so a rebuild after an edit of the text is short. A clean build
    solves them all, and a case that failed is solved again every time.

    With ``only`` (``-D validation_only=...``, for work on one case) the
    cases with that text in their name are solved if they need it, and every
    other case keeps the result of its last build, also an outdated one.
    """
    from validation.figures import render_case

    cache = DOCS / "_build" / "validation"
    cache.mkdir(parents=True, exist_ok=True)
    package = ROOT / "openairbearing"
    solver = _versions() + _digest(
        [
            *package.glob("core/**/*.py"),
            package / "plots.py",
            package / "display.py",
            package / "normalise.py",
            ROOT / "validation" / "common.py",
            ROOT / "validation" / "figures.py",
        ]
    )
    results, keys, todo = {}, {}, []
    names = [name.strip() for name in only.split(",") if name.strip()]

    def chosen(case_id):
        return not names or any(name in case_id for name in names)

    for case_id in case_ids:
        folder = ROOT / "validation" / "cases" / case_id
        files = [
            f
            for f in folder.rglob("*")
            if f.is_file() and f.suffix not in (".pyc", ".md")
        ]
        keys[case_id] = solver + _digest(files)
        stored = cache / f"{case_id}.json"
        if stored.exists():
            result = json.loads(stored.read_text(encoding="utf-8"))
            drawn = all((cache / f["file"]).exists() for f in result["figures"])
            current = result.get("key") == keys[case_id]
            if drawn and (current or (names and not chosen(case_id))):
                results[case_id] = result
                continue
        if chosen(case_id):
            todo.append(case_id)
    if todo:
        logger.info("solving %d validation cases...", len(todo))
        workers = max(1, min(len(todo), (os.cpu_count() or 2) - 1, 8))
        # Fresh processes, not forks of this one: by now it has run the
        # examples, with their solver threads and their own worker pools, and a
        # fork of that can die. They find the validation package by this path.
        paths = [str(ROOT), os.environ.get("PYTHONPATH", "")]
        os.environ["PYTHONPATH"] = os.pathsep.join(p for p in paths if p)
        fresh = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(workers, mp_context=fresh) as pool:
            for result in pool.map(render_case, todo, [str(cache)] * len(todo)):
                result["key"] = keys[result["case"]]
                results[result["case"]] = result
                if not result["error"]:
                    stored = cache / f"{result['case']}.json"
                    stored.write_text(json.dumps(result), encoding="utf-8")
    return results


def _figures(case_id: str, result: dict, target: Path, geometry: bool) -> list:
    """The figures of one case as Markdown lines: of its film, or the others."""
    out = []
    for drawn in result["figures"]:
        if bool(drawn.get("geometry")) != geometry:
            continue
        shutil.copyfile(
            DOCS / "_build" / "validation" / drawn["file"], target / drawn["file"]
        )
        alt = drawn["caption"] or f"Figure of {case_id}"
        out += [f"![{alt}]({drawn['file']})", ""]
        if drawn["caption"]:
            out += [f"*{drawn['caption']}*", ""]
    return out


def _parameters(rows: list) -> list:
    """The table of what the case takes from its reference, as Markdown lines.

    A row is (parameter, value, where in the reference, mark); the mark is
    empty for a value the reference states, or says what it is otherwise
    (assumed, estimated, fitted).
    """
    out = ["| Parameter | Value | From | Mark |", "|---|---|---|---|"]
    for name, value, where, mark in rows:
        out.append(f"| {name} | {value} | {where} | {f'**{mark}**' if mark else ''} |")
    return out + [""]


def _description(notes: str) -> str:
    """What NOTES.md says before its first heading: what the case is, in a
    few sentences, and the equations it needs.

    The rest of the notes (the convergence of the mesh) is for who works on
    the case and is not shown.
    """
    body = notes.partition("\n")[2]
    return re.split(r"^## ", body, maxsplit=1, flags=re.M)[0].strip()


def _table_of_cases(rows: list) -> str:
    """Every case in one table, by first author and year."""
    out = [
        "| Author | Year | Published in | Bearing | Porous material | "
        "Reference is | Note |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in sorted(rows, key=lambda r: (r["author"].casefold(), r["year"], r["id"])):
        out.append(
            f"| [{row['author']}](cases/{row['id']}.md) | {row['year']} | "
            f"{row['journal']} | {row['bearing']} | {row['material']} | "
            f"{row['reference']} | {row['note']} |"
        )
    return "\n".join(out) + "\n"


def _linked(text: str) -> str:
    """Make each DOI in a citation a link."""

    def link(match):
        doi, tail = match.group(1), ""
        while doi.endswith(")") and doi.count(")") > doi.count("("):
            doi, tail = doi[:-1], ")" + tail
        return f"[doi:{doi}](https://doi.org/{doi}){tail}"

    return re.sub(r"doi:\s*(10\.\d{4,9}/[^\s,;]*[^\s,;.])", link, text)


_NAME = re.compile(
    r"^(?P<author>[^,]+) (?P<year>\d{4}), (?P<bearing>[^,]+), (?P<note>.+)$"
)


def write_validation_pages(app):
    """One page per case and the table of all of them.

    A page has a short description, the reference, the figures of the
    reference with the present solution, the film and its mesh, and the
    parameters taken from the reference.
    """
    cases = ROOT / "validation" / "cases"
    target = DOCS / "validation" / "cases"
    target.mkdir(parents=True, exist_ok=True)
    folders = sorted(p for p in cases.iterdir() if (p / "NOTES.md").exists())
    with_case = [p.name for p in folders if (p / "case.py").exists()]
    # -D validation_solve=0 leaves the cases unsolved: a quick build, for a
    # change of the text or a check in continuous integration
    solve = str(app.config.validation_solve).lower() not in ("0", "false", "no")
    only = str(app.config.validation_only or "")
    results = run_validation_cases(with_case, only) if solve else {}
    wanted, table, not_built = set(), [], []
    for folder in folders:
        case_id = folder.name
        notes = (folder / "NOTES.md").read_text(encoding="utf-8").strip()
        info = _constants(folder / "case.py") if (folder / "case.py").exists() else {}
        title = notes.partition("\n")[0].lstrip("# ") or info.get("TITLE", case_id)
        out = target / f"{case_id}.md"
        wanted.add(out)
        if case_id not in with_case:
            # a reference that was looked at and not built: its notes say why
            text = notes + "\n"
            not_built.append(f"- [{title}](cases/{case_id}.md)")
        else:
            description = _description(notes)
            name = _NAME.match(title)
            if name:
                table.append(
                    {
                        "id": case_id,
                        **name.groupdict(),
                        "journal": info.get("JOURNAL", ""),
                        "reference": "model"
                        if info.get("KIND") == "benchmark"
                        else "measurement",
                        "material": info.get("MATERIAL", ""),
                    }
                )
            else:
                logger.warning("%s: the title is not in the naming scheme", case_id)
            page = [f"# {title}", "", f"`validation/cases/{case_id}`", ""]
            if description:
                page += [description, ""]
            if info.get("SOURCE"):
                page += [f"**Reference:** {_linked(info['SOURCE'])}", ""]
            if info.get("RELATED"):
                page += ["**Related:**", ""]
                page += [f"- {_linked(item)}" for item in info["RELATED"]]
                page += [""]
            result = results.get(case_id)
            page += ["## Results", ""]
            if result and result["error"]:
                logger.warning(
                    "validation case %s failed:\n%s", case_id, result["error"]
                )
                page += ["This case failed to run when the page was built.", ""]
            elif result:
                drawn = _figures(case_id, result, target, geometry=False)
                if not drawn:
                    logger.warning("validation case %s draws no figure", case_id)
                page += drawn
                wanted |= {target / f["file"] for f in result["figures"]}
            else:
                page += [
                    "The figures of this case were left out of this build. "
                    f"`python -m validation.cases.{case_id}.case` shows them.",
                    "",
                ]
            page += ["## Mesh", ""]
            if result and not result["error"]:
                page += _figures(case_id, result, target, geometry=True)
            if info.get("PARAMETERS"):
                page += ["## Parameters", ""]
                # a value the case computes: from this build, or the stored
                # one where the case was not solved
                values = dict(info.get("STORED", {}))
                if result and not result["error"]:
                    values.update(result.get("fitted", {}))
                page += _parameters(
                    [
                        (name, value.format_map(values), where, mark)
                        for name, value, where, mark in info["PARAMETERS"]
                    ]
                )
            text = "\n".join(page)
        if not out.exists() or out.read_text(encoding="utf-8") != text:
            out.write_text(text, encoding="utf-8")
    listing = _table_of_cases(table)
    if not_built:
        listing += "\nLooked at and not built; each page says why:\n\n"
        listing += "\n".join(not_built) + "\n"
    out = target / "table.md"
    wanted.add(out)
    if not out.exists() or out.read_text(encoding="utf-8") != listing:
        out.write_text(listing, encoding="utf-8")
    for stale in set(target.iterdir()) - wanted:
        stale.unlink()


def defined_here(app, what, name, obj, skip, options):
    """Describe a function or class on the page of the module that defines it.

    A name that a module only passes on (``core`` passes on the whole public
    interface, ``film`` the restrictor) would otherwise be described again on
    every page that has it, and the pages would disagree about where it lives.
    """
    if what != "module":
        return None
    page = app.env.temp_data.get("autodoc:module")
    home = getattr(obj, "__module__", None)
    if page and home and home.startswith("openairbearing") and home != page:
        return True
    return None


def setup(app):
    app.add_config_value("validation_solve", True, "env", types=[bool, str])
    app.add_config_value("validation_only", "", "env", types=[str])
    app.connect("autodoc-skip-member", defined_here)
    app.connect("autodoc-process-docstring", plain_docstring)
    app.connect("builder-inited", write_validation_pages)


# --- HTML -------------------------------------------------------------------

html_theme = "furo"
html_title = f"OpenAirBearing {release}"
html_logo = "OpenAirBearing.png"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_show_sphinx = False
html_theme_options = {
    "sidebar_hide_name": True,
    "source_repository": "https://github.com/Aalto-Arotor/openAirBearing",
    "source_branch": "main",
    "source_directory": "docs/",
}
