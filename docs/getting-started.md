# Getting started

## Install

OpenAirBearing needs Python 3.12 or newer.

    pip install "openairbearing[web]"

installs the solver and the web workbench. Without the workbench:

    pip install openairbearing

The `gas` extra adds CoolProp, for gas properties at other temperatures and
for real-gas behaviour: `pip install "openairbearing[gas]"`. It is included
in `web`.

## A first bearing

A bearing is a *film*: a mesh of the gap, a porous restrictor, the supply and
ambient pressures, and a rule that gives the gap from the position of the
supported body. The builders in {mod}`openairbearing.core.geometry` make one
for each bearing type.

```python
from openairbearing import core

porous = core.Porous(kappa=1.5e-15, hp=4e-3)  # permeability m², thickness m
film = core.circular_pad(18.5e-3, porous=porous, ps=0.5e6)

state = core.solve_static(film, [5e-6, 0.0, 0.0])  # film 5 µm, no tilt
state.force("h")  # load, N
state.flow_normal  # supply flow
K = core.stiffness(film, [5e-6, 0.0, 0.0])  # K[0, 0] is the film stiffness, N/m
```

All inputs and results are in SI units, and pressures are absolute. The
position is a list of coordinates that depends on the bearing: film thickness
and two tilts for a pad, shaft displacements for a journal. Each geometry
builder documents its own.

The builders are {func}`~openairbearing.core.geometry.circular_pad`,
{func}`~openairbearing.core.geometry.annular_pad`,
{func}`~openairbearing.core.geometry.rectangular_pad`,
{func}`~openairbearing.core.geometry.journal`,
{func}`~openairbearing.core.geometry.journal_pads`,
{func}`~openairbearing.core.geometry.thrust_pads`,
{func}`~openairbearing.core.geometry.spherical_bearing` and
{func}`~openairbearing.core.geometry.thrust_bushing`.

## Where things are

| Module | Contents |
|---|---|
| {mod}`openairbearing.core.film` | the film, the static solver and stiffness |
| {mod}`openairbearing.core.restrictor` | the porous restrictor: its description, and its column and volume flow models |
| {mod}`openairbearing.core.geometry` | builders for each bearing type, with form errors |
| {mod}`openairbearing.core.porous_body` | the porous part as a body of its own, meshed in three dimensions |
| {mod}`openairbearing.core.meshes` | meshes of the film domains |
| {mod}`openairbearing.core.reference` | closed-form solutions for flat parallel pads |
| {mod}`openairbearing.core.gas` | air, nitrogen, hydrogen and helium as ideal gases; real gases with properties from CoolProp |
| {mod}`openairbearing.core.cases` | bearings as plain data that can be saved as JSON |
| {mod}`openairbearing.study` | sweeps and comparisons from a request document |
| {mod}`openairbearing.plots` | figures of a state, a film and a study result |
| {mod}`openairbearing.display` | the units values are shown in |
| {mod}`openairbearing.normalise` | results in the dimensionless forms of the literature |

## Sweeps and comparisons

{mod}`openairbearing.study` evaluates one or more bearings over one or two
swept quantities. The request and the result are plain dictionaries, so the
same study can be run from a script, saved as JSON, or sent from the
workbench.

```python
from openairbearing import study

result = study.run(
    {
        "cases": [
            {"name": "A", "case": {"kind": "circular_pad"}},
            {"name": "B", "case": {"kind": "circular_pad", "radius": 25e-3}},
        ],
        "sweep": [{"path": "position.h", "values": [3e-6, 5e-6, 8e-6]}],
    }
)
result["cases"][0]["outputs"]["force.h"]["values"]  # N, one per film thickness
```

## The workbench

The web workbench is a local page for setting up bearings, running studies
and plotting the results. It needs the `web` extra.

    python -m openairbearing.ui

then open <http://127.0.0.1:8050>. The `openairbearing` command does the
same. The page is served entirely from the package and makes no request to
any other host. To host it for other people, see [](deploy.md).

## Working with an AI assistant

An AI coding assistant can run your simulations by writing Python against
the study layer, as the examples do. See [](agents.md).

## Next

The [examples](auto_examples/index) are complete scripts, each with its
figures. The [validation cases](validation/index.md) show how far the model
agrees with published data, case by case.
