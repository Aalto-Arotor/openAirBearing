"""Solver core: gas models, restrictor, bearing geometries, film solver.

The names used most are exported here: the gas models and the functions
that make one (``gas_at``, ``ideal_gas``, ``real_gas``, the ``PRESETS``),
``Porous``, the functions that build the film of a bearing, and the static
solver with ``stiffness`` and ``free_flow``. The rest is in the submodules,
of which ``cases``, ``porous_body``, ``reference`` and ``restrictor`` are
exported as modules.
``free_flow`` here is that of a film (``film.free_flow``); the one of a
bare restrictor of known area is ``Porous.free_flow``.

    from openairbearing import core

    porous = core.Porous(kappa=1.5e-15, hp=4e-3)
    film = core.circular_pad(18.5e-3, porous=porous, ps=0.5e6)
    state = core.solve_static(film, [5e-6, 0.0, 0.0])
    state.force("h"), state.flow_normal
"""

from . import cases, porous_body, reference, restrictor
from .film import (
    ContactError,
    Film,
    FilmSolveError,
    Porous,
    StaticState,
    free_flow,
    solve_static,
    stiffness,
)
from .gas import (
    AIR,
    HELIUM,
    HYDROGEN,
    NITROGEN,
    PRESETS,
    Gas,
    IdealGas,
    TabulatedGas,
    gas_at,
    ideal_gas,
    real_gas,
)
from .geometry import (
    annular_pad,
    bore_form,
    circular_pad,
    corner_relief,
    journal,
    journal_pads,
    rectangular_pad,
    spherical_bearing,
    thrust_bushing,
    thrust_pads,
)

__all__ = [
    "cases",
    "porous_body",
    "reference",
    "restrictor",
    "AIR",
    "HELIUM",
    "HYDROGEN",
    "NITROGEN",
    "PRESETS",
    "ContactError",
    "Film",
    "FilmSolveError",
    "Gas",
    "IdealGas",
    "Porous",
    "TabulatedGas",
    "StaticState",
    "annular_pad",
    "bore_form",
    "circular_pad",
    "corner_relief",
    "free_flow",
    "ideal_gas",
    "journal",
    "journal_pads",
    "gas_at",
    "real_gas",
    "rectangular_pad",
    "solve_static",
    "spherical_bearing",
    "stiffness",
    "thrust_bushing",
    "thrust_pads",
]
