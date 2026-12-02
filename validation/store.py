"""The solved comparisons of each case, kept on disk so that drawing and
reporting a case do not solve it again.

    comparisons, fitted = store.results("miettinen2024_newway_40mm_pad")

The first call solves the case (``case.comparisons()`` and ``case.fitted()``)
and writes validation/.results/<case>.json (ignored by git); later calls read
that file for as long as nothing the solution rests on has changed. What it
rests on is fingerprinted (``key``):

- the package's sources apart from its drawing modules, and the code of
  validation/common.py (without its docstrings and comments, ``_code``);
- the versions of Python and the numerical libraries that are installed,
  and uv.lock;
- the case's data files;
- its case.py less the functions only its figures use and less the text
  its page shows (titles, parameters, verdicts, markers), each left out only
  where nothing else in the case refers to it.

So an edit of a figure, a verdict or a marker is drawn from the stored
result, and an edit of the model, an input, the package or a library solves
the case again. Verdicts and markers are read from the case as it is now; a
stored one that cannot be matched to its source without doubt solves again
(``_refreshed``).

A result is written only when the process solved it with the code that is on
disk: the case module is imported or reloaded for the solve, no source of
the package or common.py may have been written since the process imported
it (``_IMPORTED_AT`` in each), and the fingerprint is taken before and after
the solve. Otherwise the result is returned and not kept, the case is named
in ``WITHHELD``, and ``python -m validation`` marks it (and ``--write``
refuses to write).

What a case refers to is found from its source, statically. A name built at
run time (``getattr(module, "_" + name)``) is not seen: a function reached
only that way is taken for a figure's and left out of the key. A case whose
model reads VERDICTS or TOLERANCE other than as a comparison's verdict and
marker keeps them in its key, and an edit of them solves it again.

``pytest -m validation`` solves every case afresh (and stores it); the store
serves ``python -m validation``, its ``--figures`` and the documentation.
``fresh=True``, or OAB_VALIDATION_FRESH=1 in the environment, solves anyway.

A figure draws from its comparisons; a case whose figure calls the model
itself still solves that part. A heavy case keeps what its figures need in
its comparisons, in ``extra``.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import importlib
import importlib.util
import json
import os
import sys
import warnings
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from validation.common import Comparison

HERE = Path(__file__).parent
ROOT = HERE.parent
CASES = HERE / "cases"
_CASES = CASES  # the cases of the repository, imported as its modules
STORE = HERE / ".results"
FORMAT = 2

# modules of the package that only draw: a change there solves nothing again
DRAWING = ("plots.py",)
# constants of a case that are text for its page, not inputs of its model
TEXT = (
    "TITLE", "SOURCE", "KIND", "JOURNAL", "MATERIAL", "RELATED", "PARAMETERS",
    "STORED", "VERDICTS", "TOLERANCE",
)  # fmt: skip
# text read anew when a stored result is (_refreshed), where it is passed as
# the comparison's own field: elsewhere it is an input like any other
REFRESHED = {"VERDICTS": "verdict", "TOLERANCE": "tolerance"}
# the libraries a solution depends on, by distribution name
LIBRARIES = ("numpy", "scipy", "scikit-fem", "CoolProp")


def _names(node) -> set:
    """Every name a node refers to: as a name, an attribute, or a string
    (``globals()["NAME"]``)."""
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Attribute):
            out.add(n.attr)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str):
            out.add(n.value)
    return out


def _called(call: ast.Call) -> str | None:
    """The name a call calls: ``f(...)`` or ``module.f(...)``."""
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def _refreshed_reads(node) -> set:
    """VERDICTS and TOLERANCE where a node reads them only as the value of the
    keyword of that name of a Comparison (``Comparison(...,
    verdict=VERDICTS[...])``): those reads are refreshed, not inputs. A
    ``tolerance=`` of any other call is an input."""

    def loads(tree, name):
        return sum(
            isinstance(m, ast.Name) and m.id == name and isinstance(m.ctx, ast.Load)
            for m in ast.walk(tree)
        )

    passed = {name: 0 for name in REFRESHED}
    for call in ast.walk(node):
        if not (isinstance(call, ast.Call) and _called(call) == "Comparison"):
            continue
        for n in call.keywords:
            for name, field in REFRESHED.items():
                if n.arg == field:
                    passed[name] += loads(n.value, name)
    total = {name: loads(node, name) for name in REFRESHED}
    return {name for name in REFRESHED if total[name] and total[name] == passed[name]}


def _model_source(path: Path) -> str:
    """case.py without what only its figures use and without its page text.

    A top-level function is left out when it is reachable from ``figure``,
    not from ``comparisons`` or ``fitted``, and nothing that is kept refers to
    it (a function, a class body, a module-level statement, a string). A text
    constant is left out when nothing that is kept reads it, except VERDICTS
    and TOLERANCE read only as a comparison's verdict and marker. Both are
    found to a fixed point, so what a kept part refers to is kept too.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    functions = {
        n.name: n
        for n in tree.body
        if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
    }

    def reach(roots):
        seen, todo = set(), list(roots)
        while todo:
            name = todo.pop()
            if name in seen or name not in functions:
                continue
            seen.add(name)
            todo += [n for n in _names(functions[name]) if n in functions]
        return seen

    candidates = reach(["figure"]) - reach(["comparisons", "fitted"])

    def assigned(node):
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign | ast.AugAssign):
            targets = [node.target]
        else:
            return set()
        return {n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)}

    def is_text(node):
        names = assigned(node)
        return bool(names) and names <= set(TEXT)

    def is_docstring_or_main(node):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            return True
        return isinstance(node, ast.If) and "__name__" in ast.unparse(node.test)

    dropped_functions, dropped_text = set(candidates), set(TEXT)
    while True:
        kept = [
            n for n in tree.body
            if not is_docstring_or_main(n)
            and not (n in functions.values() and n.name in dropped_functions)
            and not (is_text(n) and assigned(n) <= dropped_text)
        ]  # fmt: skip
        refs, refreshed_only = set(), set(REFRESHED)
        for n in kept:
            refs |= _names(n) - assigned(n) if is_text(n) else _names(n)
            if not is_text(n):  # a text constant's own definition reads nothing
                read = {name for name in REFRESHED if name in _names(n)}
                refreshed_only &= _refreshed_reads(n) | (set(REFRESHED) - read)
        functions_now = dropped_functions - refs
        text_now = set(TEXT) - (refs - refreshed_only)
        if functions_now == dropped_functions and text_now == dropped_text:
            break
        dropped_functions, dropped_text = functions_now, text_now
    tree.body = kept
    return ast.unparse(tree)


def _digest(parts) -> str:
    h = hashlib.sha256()
    for name, data in parts:
        h.update(name.encode())
        h.update(b"\0")
        h.update(data)
        h.update(b"\0")
    return h.hexdigest()


def _versions() -> str:
    """Python and the installed numerical libraries."""
    out = [sys.version]
    for name in LIBRARIES:
        try:
            out.append(f"{name} {version(name)}")
        except PackageNotFoundError:
            out.append(f"{name} absent")
    return "\n".join(out)


def _package_parts() -> list:
    package = ROOT / "openairbearing"
    parts = [
        (str(path.relative_to(ROOT)), path.read_bytes())
        for path in sorted(package.rglob("*.py"))
        if path.name not in DRAWING
    ]
    parts.append(("common.py", _code(HERE / "common.py").encode()))
    return parts


def _code(path: Path) -> str:
    """The code of a module without its docstrings and comments: what a
    change of its text leaves alone (validation/common.py documents the
    rules of every case at length; an edit of that is not a change of what
    is solved)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if (
            isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef
                       | ast.AsyncFunctionDef)
            and body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):  # fmt: skip
            node.body = body[1:] or [ast.Pass()]
    return ast.unparse(tree)


def key(case_id: str) -> str:
    """The fingerprint of what the solution of a case rests on."""
    parts = _package_parts()
    parts.append(("versions", _versions().encode()))
    lock = ROOT / "uv.lock"
    if lock.exists():
        parts.append(("uv.lock", lock.read_bytes()))
    folder = CASES / case_id
    for path in sorted(folder.rglob("*")):
        if (
            not path.is_file()
            or path.suffix in (".pyc", ".md", ".tmp")
            or "__pycache__" in path.parts
        ):
            continue
        name = str(path.relative_to(folder))
        if name == "case.py":
            parts.append((name, _model_source(path).encode()))
        else:
            parts.append((name, path.read_bytes()))
    return _digest(parts)


def _imported_at() -> tuple:
    """When this process imported the package and validation/common.py: each
    takes the time as it is imported, before this module may be."""
    import openairbearing
    from validation import common

    return openairbearing._IMPORTED_AT, common._IMPORTED_AT


def _changed_since_import() -> bool:
    """Whether a source of the package or validation/common.py was written
    after this process imported it: its result would be of the old code."""
    package_at, common_at = _imported_at()
    newest = max(
        (
            p.stat().st_mtime
            for p in (ROOT / "openairbearing").rglob("*.py")
            if p.name not in DRAWING
        ),
        default=0.0,
    )
    return newest > package_at or (HERE / "common.py").stat().st_mtime > common_at


# the results this process solved and could not store (see _solve), by case
WITHHELD: set = set()


def _encode(value):
    if isinstance(value, np.ndarray):
        if np.iscomplexobj(value):
            return {
                "__complex_array__": [value.real.tolist(), value.imag.tolist()],
                "dtype": str(value.dtype),
            }
        return {"__array__": value.tolist(), "dtype": str(value.dtype)}
    if isinstance(value, np.generic):
        return _encode(value.item())
    if isinstance(value, complex):
        return {"__complex__": [_encode(value.real), _encode(value.imag)]}
    if isinstance(value, tuple):
        return {"__tuple__": [_encode(v) for v in value]}
    if isinstance(value, list):
        return [_encode(v) for v in value]
    if isinstance(value, dict):
        if all(isinstance(k, str) for k in value):
            return {k: _encode(v) for k, v in value.items()}
        return {"__dict__": [[_encode(k), _encode(v)] for k, v in value.items()]}
    if isinstance(value, float) and not np.isfinite(value):
        return {"__float__": repr(value)}
    if value is None or isinstance(value, bool | int | float | str):
        return value
    raise TypeError(f"cannot store a {type(value).__name__}")


def _key_of(value):
    """A decoded dict key: lists (from JSON) back to hashable tuples."""
    return tuple(_key_of(v) for v in value) if isinstance(value, list) else value


def _decode(value):
    if isinstance(value, dict):
        if "__array__" in value:
            return np.array(value["__array__"], dtype=value["dtype"])
        if "__complex_array__" in value:
            real, imag = value["__complex_array__"]
            return (np.array(real) + 1j * np.array(imag)).astype(value["dtype"])
        if "__complex__" in value:
            real, imag = value["__complex__"]
            return complex(_decode(real), _decode(imag))
        if "__tuple__" in value:
            return tuple(_decode(v) for v in value["__tuple__"])
        if "__float__" in value:
            return float(value["__float__"])
        if "__dict__" in value:
            return {_key_of(_decode(k)): _decode(v) for k, v in value["__dict__"]}
        return {k: _decode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode(v) for v in value]
    return value


def _path(case_id: str) -> Path:
    return STORE / f"{case_id}.json"


# the source of case.py each case module was last loaded from, by case id
_LOADED: dict = {}


def _load(case_id: str):
    """The case module as it is on disk: imported, or loaded again if case.py
    changed since it was loaded here (or was loaded elsewhere)."""
    path = CASES / case_id / "case.py"
    source = path.read_bytes()
    if CASES == _CASES:
        name = f"validation.cases.{case_id}.case"
        if name in sys.modules and _LOADED.get(case_id) == source:
            module = sys.modules[name]
        elif name in sys.modules:
            module = importlib.reload(sys.modules[name])
        else:
            module = importlib.import_module(name)
    else:  # a folder of cases elsewhere (the tests): the same, by path
        name = f"_validation_store_case_{case_id}"
        if name in sys.modules and _LOADED.get(case_id) == source:
            module = sys.modules[name]
        else:
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            exec(compile(source, str(path), "exec"), module.__dict__)
            sys.modules[name] = module
    _LOADED[case_id] = source
    return module


def _read(case_id: str) -> dict | None:
    """The stored record of a case, or None if it is missing or malformed."""
    try:
        record = json.loads(_path(case_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    fields = ("format", "key", "verdicts", "tolerance", "fitted", "comparisons")
    if not isinstance(record, dict) or any(f not in record for f in fields):
        return None
    if record["format"] != FORMAT:
        return None
    return record


def _solve(case_id: str, before: str) -> tuple:
    """Solve a case; store the result if it was solved with the code on disk."""
    WITHHELD.discard(case_id)
    case = _load(case_id)
    comparisons = case.comparisons()
    fitted = (
        {k: float(v) for k, v in case.fitted().items()}
        if hasattr(case, "fitted")
        else {}
    )
    after = key(case_id)
    if after != before or _changed_since_import():
        WITHHELD.add(case_id)
        warnings.warn(
            f"{case_id}: the case or the package changed on disk while this "
            "process ran; the result is returned and not stored",
            stacklevel=3,
        )
        return comparisons, fitted
    record = {
        "format": FORMAT,
        "case": case_id,
        "key": before,
        "verdicts": _encode(getattr(case, "VERDICTS", {})),
        "tolerance": _encode(getattr(case, "TOLERANCE", None)),
        "fitted": fitted,
        "comparisons": [_encode(dataclasses.asdict(c)) for c in comparisons],
    }
    text = json.dumps(record)  # before the file is touched: a failure keeps the old one
    STORE.mkdir(exist_ok=True)
    target = _path(case_id)
    partial = target.with_suffix(f".{os.getpid()}.tmp")  # several processes at once
    partial.write_text(text, encoding="utf-8")
    partial.replace(target)
    return comparisons, fitted


def _refreshed(record: dict, case) -> list | None:
    """The stored comparisons with today's verdicts and markers, or None where
    one that changed cannot be traced to its source without doubt.

    A verdict is traced by its text to the one key of VERDICTS that had it;
    a marker to TOLERANCE[name] only if that was its value. A composed
    verdict, a text two keys shared, or a marker from another key solves
    again once VERDICTS or TOLERANCE change.
    """
    then_v = _decode(record["verdicts"])
    now_v = getattr(case, "VERDICTS", {})
    then_t = _decode(record["tolerance"])
    now_t = getattr(case, "TOLERANCE", None)
    out = []
    for fields in record["comparisons"]:
        c = Comparison(**_decode(fields))
        if now_v != then_v:
            keys = [k for k, text in then_v.items() if text == c.verdict]
            if len(keys) != 1 or keys[0] not in now_v:
                return None
            c.verdict = now_v[keys[0]]
        if now_t != then_t:
            if not (
                isinstance(now_t, dict)
                and isinstance(then_t, dict)
                and c.name in then_t
                and c.name in now_t
                and then_t[c.name] == c.tolerance
            ):
                return None
            c.tolerance = float(now_t[c.name])
        out.append(c)
    return out


def results(case_id: str, fresh: bool = False) -> tuple:
    """(comparisons, fitted) of a case: from the store if it is current,
    solved (and stored, see the module) if not. ``fitted`` is
    ``case.fitted()`` or {}."""
    before = key(case_id)
    fresh = fresh or os.environ.get("OAB_VALIDATION_FRESH") == "1"
    record = None if fresh else _read(case_id)
    if record is not None and record["key"] == before:
        try:
            comparisons = _refreshed(record, _load(case_id))
        except (KeyError, TypeError, ValueError):
            comparisons = None
        if comparisons is not None:
            return comparisons, dict(record["fitted"])
    return _solve(case_id, before)


def is_current(case_id: str) -> bool:
    """Whether the stored result of a case is current (nothing is solved)."""
    record = _read(case_id)
    return record is not None and record["key"] == key(case_id)
