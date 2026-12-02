"""The markers select what they say: the default run, slow, validation.

Nothing is solved here. The selections are checked by collecting the tests
in a pytest of their own, as a run from the command line would.
"""

import subprocess
import sys
from pathlib import Path

from tests.test_validation import CASES

ROOT = Path(__file__).resolve().parents[1]


def _collected(*args) -> set:
    """Node ids that ``pytest --collect-only`` selects with these arguments."""
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            *args,
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    # 5: nothing collected, which the assertions below report
    assert run.returncode in (0, 5), run.stdout + run.stderr
    return {line for line in run.stdout.splitlines() if "::" in line}


def test_validation_selects_every_case_and_nothing_else():
    node = "tests/test_validation.py::test_validation_case[{}]"
    assert CASES
    assert _collected("-m", "validation") == {node.format(c) for c in CASES}


def test_the_default_run_leaves_out_the_slow_and_the_validation_tests():
    every = _collected("-m", "")
    default = _collected()
    slow = _collected("-m", "slow")
    validation = _collected("-m", "validation")
    assert slow and validation and default
    assert not slow & validation
    assert default == every - slow - validation
