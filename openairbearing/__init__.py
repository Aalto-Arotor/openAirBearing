"""openairbearing: analysis of externally pressurised gas bearings.

    from openairbearing import core, plots, study

``core`` holds the gas model, the film solver, the bearing geometries and the
closed-form reference solutions; ``study`` runs sweeps and comparisons from
plain request documents; ``plots`` draws their results with matplotlib,
``display`` converts SI values to the units people read and ``normalise`` to
the dimensionless forms of published curves, each scheme by its name;
``python -m openairbearing.ui`` starts the web workbench on top of them.
"""

__version__ = "1.0.0"

import time as _time

# When the package was imported: a source file changed on disk after this is
# not the code this process runs (validation/store.py stores no result then).
_IMPORTED_AT = _time.time()

from . import (  # noqa: E402
    core,
    display,
    normalise,
    plots,
    study,
)

__all__ = [
    "__version__",
    "core",
    "display",
    "normalise",
    "plots",
    "study",
]
