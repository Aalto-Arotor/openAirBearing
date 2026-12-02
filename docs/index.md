# OpenAirBearing

Analysis of externally pressurised gas bearings with porous restrictors:
load, stiffness, gas consumption and tilt, from one finite-element film
solver that is checked against closed-form solutions and against published
measurements.

```python
from openairbearing import core

porous = core.Porous(kappa=1.5e-15, hp=4e-3)
film = core.circular_pad(18.5e-3, porous=porous, ps=0.5e6)
state = core.solve_static(film, [5e-6, 0.0, 0.0])
state.force("h")  # load at a 5 µm film, N
state.flow_normal  # supply flow
```

- [Getting started](getting-started.md): install the package, solve a first
  bearing, start the workbench.
- [Examples](auto_examples/index): the scripts in `examples/`, shown with the
  figures they produce.
- [Validation](validation/index.md): comparisons with published measurements
  and calculations, case by case.
- [API reference](api/index): every public function and class, from its
  docstring.
- [Working with an AI assistant](agents.md): running your simulations
  with an AI coding assistant: what to give it, the conventions, checking
  the results.
- [Hosting the workbench](deploy.md): running the workbench for other people.

```{toctree}
:hidden:

getting-started
auto_examples/index
validation/index
api/index
agents
deploy
about
```
