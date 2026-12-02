[![PyPI Version](https://img.shields.io/pypi/v/openairbearing.svg)](https://pypi.org/project/openairbearing)
[![Unit tests](https://github.com/Aalto-Arotor/openAirBearing/actions/workflows/unittests.yml/badge.svg)](https://github.com/Aalto-Arotor/openAirBearing/actions/workflows/unittests.yml)
[![Test coverage](https://coveralls.io/repos/github/Aalto-Arotor/openAirBearing/badge.svg?branch=main)](https://coveralls.io/github/Aalto-Arotor/openAirBearing?branch=main)
[![MIT license](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/Aalto-Arotor/openAirBearing/blob/main/LICENSE)

<p align="center">
    <img src="https://raw.githubusercontent.com/Aalto-Arotor/openAirBearing/main/docs/OpenAirBearing.png" alt="OpenAirBearing logo" width="80%">
</p>

# OpenAirBearing: open-source porous gas bearing analysis

OpenAirBearing calculates the static performance of externally pressurised
gas bearings with porous restrictors. One finite-element film solver, built on
[scikit-fem](https://github.com/kinnala/scikit-fem), covers every bearing
geometry. Closed-form solutions for flat pads and a set of comparisons with
published data validate the solver.

- **Bearings:** circular, annular and rectangular thrust pads (also infinitely
  long), journal bearings, pad-type thrust and journal bearings, spherical
  bearings, and a thrust bushing whose bore and thrust face are solved as one
  connected film, with a vented or unvented corner.
- **Results:** load, the full stiffness matrix including tilt and
  cross-coupling, gas consumption, tilting moment, shear force, and the
  pressure field.
- **Motion:** a sliding counter surface for pads, and shaft speed for journal,
  spherical and bushing films.
- **Geometry errors:** tilt, concave, convex or any face shape given as a
  function of position, pad taper, and bore form errors (out of roundness
  with two or three lobes, conicity, crowning).
- **Restrictor:** permeability and thickness that may vary over the face, a
  surface layer of lower permeability, slip at the porous face, inertial
  (Forchheimer) resistance, and the curvature of a porous sleeve.
- **Gases:** air, nitrogen, hydrogen and helium as ideal gases at 20 °C, or
  real gases with properties from CoolProp.
- **Workbench:** a browser page for setting up bearings, sweeping any
  quantity and comparing bearings, served locally from the package.

## Online demo

The OpenAirBearing workbench is available online at
https://www.openairbearing.com.

## Install

Python 3.12 or newer is required.

    pip install "openairbearing[web]"

installs the solver and the web workbench. `pip install openairbearing`
installs the solver alone.

## Quickstart

```python
from openairbearing import core

porous = core.Porous(kappa=1.5e-15, hp=4e-3)  # permeability m², thickness m
film = core.circular_pad(18.5e-3, porous=porous, ps=0.5e6)

state = core.solve_static(film, [5e-6, 0.0, 0.0])  # film 5 µm, no tilt
state.force("h")  # load, N
core.stiffness(film, [5e-6, 0.0, 0.0])[0, 0]  # film stiffness, N/m
```

The workbench is started with

    python -m openairbearing.ui

and opened at http://127.0.0.1:8050. To host it for others, see
[docs/deploy.md](docs/deploy.md).

AI coding assistants can run simulations with OpenAirBearing by writing
Python against its study layer. See [docs/agents.md](docs/agents.md).

## Documentation

The documentation is at https://aalto-arotor.github.io/openAirBearing/. It
is built from this repository: the API reference from the docstrings, the
example gallery by running the scripts in `examples/`, and a page for every
validation case in `validation/`. To build it locally:

    pip install --group docs -e ".[web,gas]"
    sphinx-build -b html docs docs/_build/html

Then open `docs/_build/html/index.html`. With uv, `uv run --group docs
sphinx-autobuild docs docs/_build/html` rebuilds and reloads the pages while
you edit.

- [docs/getting-started.md](docs/getting-started.md): a first bearing, sweeps,
  the workbench
- [docs/agents.md](docs/agents.md): running simulations with an AI assistant
- [examples/](examples): numbered scripts, each run with
  `python examples/ex01_circular_baseline.py`
- [validation/](validation): comparisons with published measurements and
  calculations; `python -m validation` computes and prints the comparisons

## Contact

The software is developed at the
[Arotor Lab](https://www.aalto.fi/en/department-of-energy-and-mechanical-engineering/aalto-arotor-lab)
at Aalto University, Finland. The main developer is Mikael Miettinen. Jalmari
Lee contributed to the finite-element solutions, and Tom Gustafsson supported
the use of scikit-fem.

For any questions regarding the software, please contact
mikael.miettinen@aalto.fi.

## Acknowledgements

This software has been developed as part of publicly funded research
projects, including Business Finland projects Power Beyond (grant number
2534/31/2022) and BEST (grant number 1740/31/2025). Raine Viitala is
acknowledged for his significant role in funding acquisition.
