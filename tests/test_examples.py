"""Every example runs end to end, at reduced resolution."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pytest

matplotlib.use("Agg")

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"

# example file -> arguments of its main() that keep the run short
QUICK = {
    "ex01_circular_baseline.py": {"n_gaps": 4},
    "ex02_circular_geometry_error_comparison.py": {"n_gaps": 4},
    "ex03_rectangular_velocity_comparison.py": {"n_gaps": 3},
    "ex04_custom_geometry_function.py": {"n_gaps": 3},
    "ex05_experimental_comparison.py": {"n_gaps": 8},
    "ex06_circular_tilt_sweep.py": {"n_tilt": 5},
    "ex07_journal_geometry_error_comparison.py": {"n_points": 3},
    "ex08_parameter_sweep.py": {"quick": True},
    "ex09_newway_thrust_bushing.py": {"quick": True},
    "ex10_study_tilt_and_compare.py": {},
}


def _load_module(example_path: Path):
    spec = spec_from_file_location(example_path.stem, example_path)
    module = module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


# the long ones run in the slow tier
SLOW = ("ex09_", "ex10_")


@pytest.mark.parametrize(
    "example_name",
    [
        pytest.param(name, marks=pytest.mark.slow) if name.startswith(SLOW) else name
        for name in sorted(QUICK)
    ],
)
def test_examples_run(example_name, monkeypatch):
    module = _load_module(EXAMPLES_DIR / example_name)
    monkeypatch.setattr(plt, "show", lambda: None)
    module.main(**QUICK[example_name])
    plt.close("all")


def test_workbench_example_only_starts_the_server():
    """ex00 must import without the web extra and do nothing until run."""
    module = _load_module(EXAMPLES_DIR / "ex00_run_app_local.py")
    assert callable(module.main)
