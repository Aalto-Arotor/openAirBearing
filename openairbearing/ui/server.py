"""FastAPI backend of the workbench: serves the page and runs studies.

It holds no physics. Everything goes through ``openairbearing.study`` and
the case descriptions in ``openairbearing.core.cases``. Requests and answers
are JSON in SI units:

- GET /api/version, /api/kinds: versions and limits; the bearing kinds with
  the fields a form is built from;
- POST /api/jobs, GET /api/jobs/{id}, POST /api/jobs/{id}/cancel: queue a
  study, follow it and fetch its result, withdraw from it (``jobs``);
- POST /api/field, /api/mesh, /api/free_flow, /api/permeability: single
  computations on one bearing, answered directly.

A request over a limit of the server (PUBLIC, LOCAL) is refused before
anything is solved, and a computation is stopped when it has run for the
time allowed, if one is set. A wrong request or one over a limit is answered
with 400, too many waiting with 429, a single computation that cannot be
solved or ran out of time with 422, and a body over MAX_BODY with 413; a
study that fails says so in its state.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Body, FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .. import __version__, study
from ..core import cases
from .jobs import JobStore, QueueFull

WEB = Path(__file__).parent / "web"


def _plotly_script() -> Path:
    """plotly.js as shipped inside the installed plotly package."""
    import plotly

    return Path(plotly.__file__).parent / "package_data" / "plotly.min.js"


# Limits for a site open to anyone. Solves alone do not bound the cost of a
# study, so the mesh and the product of the two are limited as well:
# max_points   film solves of one study;
# max_nodes    pressure unknowns of one film mesh (the default meshes have
#              2 000 to 19 000; a solve at 37 000 takes 2 s, at the largest
#              mesh the form allows, 139 000, 11 s and 1.3 GB);
# max_nodes_volume  the same for the volume restrictor model, which costs
#              more per node the larger the mesh (measured: a solve takes
#              3 s at 1 800 nodes, 13.5 to 14.2 s at 4 200, 8 to 12 s at
#              6 300; see study.VOLUME_WEIGHT). 5 000 keeps one solve of a
#              default pad near 15 s, a quarter of field_seconds; it admits
#              the default circular and rectangular pads, not the default
#              journal (6 300 nodes);
# max_nodes_body  nodes of a porous body (a monolithic thrust bushing), which
#              is solved directly in three dimensions: a solve takes 2 s at
#              14 000 nodes, 8.5 s at 29 000, 33 s at 54 000, and the memory
#              grows faster still (see study.BODY_WEIGHT). 30 000 keeps one
#              solve under 10 s; it refuses the default monolithic bushing
#              (403 000 nodes) before anything of it is built;
# max_work     film solves × nodes, the volume model counted
#              study.VOLUME_WEIGHT times: 8 million is 400 solves of the
#              largest default mesh, some minutes of processor time (an
#              estimate, see study.VOLUME_WEIGHT; job_seconds is the limit
#              that holds);
# job_seconds  longest one study may run, s; field_seconds the same for a
#              pressure field, a mesh, a free flow or a permeability;
# workers      solver processes of a study: all cores but one, at most 4.
PUBLIC = {
    "max_points": 400,
    "max_nodes": 40_000,
    "max_nodes_volume": 5_000,
    "max_nodes_body": 30_000,
    "max_work": 8_000_000,
    "job_seconds": 300,
    "field_seconds": 60,
    "workers": max(1, min(4, (os.cpu_count() or 2) - 1)),
}
# Without --public: only the solves of a study are capped, the rest is for
# the person at the keyboard to judge.
LOCAL = {"max_points": 2000}
# environment variable of each setting
ENVIRONMENT = {
    "max_points": "OAB_MAX_POINTS",
    "max_nodes": "OAB_MAX_NODES",
    "max_nodes_volume": "OAB_MAX_NODES_VOLUME",
    "max_nodes_body": "OAB_MAX_NODES_BODY",
    "max_work": "OAB_MAX_WORK",
    "job_seconds": "OAB_JOB_SECONDS",
    "field_seconds": "OAB_FIELD_SECONDS",
    "workers": "OAB_WORKERS",
}
SECONDS = ("job_seconds", "field_seconds")  # the others are whole
MAX_BODY = 1_000_000  # bytes of one request; a study of many bearings is a few thousand


def _settings(given: dict, preset: dict) -> dict:
    """Each setting from the call, else the environment, else the preset (else None)."""
    out = {}
    for name, variable in ENVIRONMENT.items():
        value = given.get(name)
        if value is None and variable in os.environ:
            value = float(os.environ[variable])
        if value is None:
            value = preset.get(name)
        if value is None:
            out[name] = None
        else:
            out[name] = float(value) if name in SECONDS else int(value)
    return out


class _TooLarge(Exception):
    """A request body is over the limit."""

    pass


class _BodyLimit:
    """Middleware that answers 413 to a body over limit bytes, however it is sent.

    The declared length is checked first and the bytes are counted as they
    arrive, so a body sent in pieces or with a wrong length is refused too.
    """

    def __init__(self, app, limit: int):
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        declared = dict(scope["headers"]).get(b"content-length", b"")
        received, started = 0, False

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.limit:  # whatever length was declared
                    raise _TooLarge
            return message

        async def tracking_send(message):
            nonlocal started
            started = started or message["type"] == "http.response.start"
            await send(message)

        try:
            if declared.isdigit() and int(declared) > self.limit:
                raise _TooLarge
            await self.app(scope, limited_receive, tracking_send)
        except _TooLarge:
            if started:
                raise
            body = b'{"detail":"The request is larger than this server accepts."}'
            headers = [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ]
            await send(
                {"type": "http.response.start", "status": 413, "headers": headers}
            )
            await send({"type": "http.response.body", "body": body})


def create_public_app() -> FastAPI:
    """App factory for a hosted site: ``uvicorn --factory`` can point here.

    The limits are those of PUBLIC; the environment variables of
    ENVIRONMENT (OAB_MAX_POINTS, OAB_WORKERS, ...) override them one by one.
    """
    return create_app(public=True)


def create_app(public: bool = False, **settings) -> FastAPI:
    """Build the app.

    public takes the limits of PUBLIC, for a site open to anyone; without
    it only the solves of a study are capped (LOCAL). Any setting of
    ENVIRONMENT can be given by name, and otherwise comes from its
    environment variable, then from the preset; None is no limit. Raises
    TypeError for a setting that does not exist and ValueError for public
    with workers=0: without worker processes a solve cannot be stopped, so
    job_seconds and field_seconds would not hold.

    max_points: film solves of one study; stiffness counts its extra solves.
    max_nodes, max_nodes_volume: pressure unknowns of one film mesh, and the
        lower limit for a case that uses the volume restrictor model.
    max_nodes_body: nodes of the porous body of one case (a monolithic
        thrust bushing).
    max_work: film solves × nodes of one study (see ``study.work``).
    job_seconds, field_seconds: longest, in s, that a study and a single
        computation outside one (pressure field, mesh, free flow,
        permeability) may run.
    workers: solver processes of a study (default all cores but one, with
        public at most 4; 0 solves in the server process, where a running
        solve cannot be stopped: not allowed with public).
    """
    unknown = set(settings) - set(ENVIRONMENT)
    if unknown:
        raise TypeError(f"create_app has no setting {sorted(unknown)}")
    limits = _settings(settings, PUBLIC if public else LOCAL)
    if public and limits["workers"] == 0:
        raise ValueError(
            "A public server needs worker processes: with workers=0 a solve "
            "that has started cannot be stopped, so the time limits would "
            "not hold. Give at least one worker (--workers, OAB_WORKERS)."
        )
    max_points = limits["max_points"]
    store = JobStore(
        workers=limits["workers"],
        job_seconds=limits["job_seconds"],
        field_seconds=limits["field_seconds"],
    )

    @asynccontextmanager
    async def lifespan(app):
        yield
        store.shutdown()

    # No interactive API pages: they load scripts from another host, and the
    # page is the interface.
    app = FastAPI(
        title="Open Air Bearing",
        version=__version__,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.add_middleware(_BodyLimit, limit=MAX_BODY)
    app.state.store = store

    def check_mesh(cost: dict) -> None:
        """Refuse a film mesh, or a porous body, larger than this server solves."""
        if cost.get("nodes_body"):
            checks = (
                ("nodes", "The film mesh", "", ""),
                ("nodes_body", "The porous body", "", " (a finer film mesh "
                 "makes a finer body; a bonded bushing has none)"),
            )  # fmt: skip
        else:
            checks = (
                ("nodes", "The film mesh", "", ""),
                ("nodes_volume", "The film mesh", " with the volume model",
                 " or the column restrictor model"),
            )  # fmt: skip
        for key, what, word, advice in checks:
            limit = limits.get(f"max_{key}")
            if limit is not None and cost[key] > limit:
                raise HTTPException(
                    400,
                    f"{what} has {cost[key]} nodes; the limit here{word} is "
                    f"{limit}. Use a coarser mesh{advice}.",
                )

    def check_case(case_doc: dict) -> None:
        """The same for one case; ValueError if the case cannot be built."""
        check_mesh(study.work({"cases": [{"case": case_doc}]}))

    def single(function, *args, case: dict, first=None):
        """One computation outside a study, with its limits and error answers.

        400 for a bad case or a mesh over the limit, 429 when too many of
        these wait, 422 if it cannot be solved or runs out of time. first, if
        given, is called with the case before its film is built to count the
        nodes, and refuses with ValueError what need not be built at all.
        """
        try:
            if first is not None:
                first(case)
            check_case(case)
            return store.call(function, *args)
        except QueueFull as exc:
            raise HTTPException(429, str(exc)) from exc
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise HTTPException(400, str(exc)) from exc
        except RuntimeError as exc:  # contact, no convergence, or out of time
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/version")
    def version():
        """Package, model and schema versions, and the limits of this server."""
        return {
            "package": __version__,
            "model": study.MODEL_VERSION,
            "schema": study.SCHEMA_VERSION,
            **{k: v for k, v in limits.items() if k != "workers"},
        }

    @app.get("/api/kinds")
    def kinds():
        """Every bearing kind with the fields and position a form is built from.

        A field that can be without effect on a study carries its rules
        under "idle" (``study.idle_rules``).
        """
        out = []
        for kind, cls in cases.KINDS.items():
            case = cls()
            position = [
                {"name": name, "default": value, **study.position_display(name)}
                for name, value in case.default_position().items()
            ]
            idle = study.idle_rules(kind)
            fields = [
                {**row, "idle": idle[row["path"]]} if row["path"] in idle else row
                for row in cases.describe(kind)
            ]
            out.append(
                {
                    "kind": kind,
                    "title": cls.title,
                    "help": cls.help,
                    "fields": fields,
                    "position": position,
                }
            )
        return out

    @app.post("/api/jobs")
    def submit(
        request: dict = Body(...),  # noqa: B008 (FastAPI idiom)
        client: str | None = Header(None, alias="X-Client"),
    ):
        """Queue a study request (``study.run``) and return {"id"} to follow it.

        The id of an identical study that is waiting, running or done is
        returned instead of running it again. 400 for a request that is
        malformed or over a limit, 429 when too many studies wait. The
        X-Client header names the browser that asks, for cancelling.
        """
        try:  # reject a malformed request now rather than as a failed job
            study.validate(request)
            solves = study.solve_count(request)
            if solves > max_points:
                raise HTTPException(
                    400,
                    f"This study needs {solves} film solves; the limit is "
                    f"{max_points}. Use fewer points or bearings, or turn "
                    "stiffness off.",
                )
            cost = study.work(request)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise HTTPException(400, str(exc)) from exc
        check_mesh(cost)
        if limits["max_work"] is not None and cost["work"] > limits["max_work"]:
            raise HTTPException(
                400,
                f"This study is {cost['work'] / limits['max_work']:.1f} times the "
                "largest that runs here: the limit is on film solves × mesh "
                f"nodes, a solve with the volume restrictor model counted "
                f"{study.VOLUME_WEIGHT:g} times. Use fewer points, a coarser "
                "mesh or the column model.",
            )
        try:
            return {"id": store.submit(request, client)}
        except QueueFull as exc:
            raise HTTPException(429, str(exc)) from exc

    @app.post("/api/field")
    def field(body: dict = Body(...)):  # noqa: B008 (FastAPI idiom)
        """Pressure and gap over the film of one bearing at one position.

        Takes {"case", "position" (optional)}; returns ``study.field``.
        """
        if "case" not in body:
            raise HTTPException(400, "A case is needed.")
        return single(
            study.field, body["case"], body.get("position"), case=body["case"]
        )

    @app.post("/api/mesh")
    def mesh(body: dict = Body(...)):  # noqa: B008 (FastAPI idiom)
        """Element edges and size of the film mesh of one bearing, for drawing.

        Takes {"case"}; returns ``study.mesh``.
        """
        if "case" not in body:
            raise HTTPException(400, "A case is needed.")
        return single(study.mesh, body["case"], case=body["case"])

    @app.post("/api/free_flow")
    def free_flow(body: dict = Body(...)):  # noqa: B008 (FastAPI idiom)
        """Free flow of every restrictor of one bearing, each at its own pressure.

        Takes {"case", "measured_at" (optional, Pa per restrictor)}; returns
        ``study.free_flow``, in m³/s of free gas.
        """
        if "case" not in body:
            raise HTTPException(400, "A case is needed.")
        return single(
            study.free_flow,
            body["case"],
            body.get("measured_at"),
            case=body["case"],
            first=study.free_flow_offered,
        )

    @app.post("/api/permeability")
    def permeability(body: dict = Body(...)):  # noqa: B008 (FastAPI idiom)
        """Permeability that gives one restrictor of a bearing a free flow.

        Takes {"case", "restrictor", "flow" (m³/s of free gas), "measured_at"
        (optional, Pa)}; returns {"kappa": m²} (``study.permeability``).
        """
        missing = {"case", "restrictor", "flow"} - set(body)
        if missing:
            raise HTTPException(400, f"The request lacks {sorted(missing)}.")
        kappa = single(
            study.permeability,
            body["case"],
            body["restrictor"],
            body["flow"],
            body.get("measured_at"),
            case=body["case"],
            first=lambda case: study.free_flow_offered(
                case, "Permeability from a free flow"
            ),
        )
        return {"kappa": kappa}

    @app.get("/api/jobs/{key}")
    def job(key: str):
        """State of a study: {"status", "done", "total", "result", "error"}.

        status is queued, running, done, failed or cancelled; done and total
        count sweep points; result is the result document once done. Asking
        keeps the study alive. 404 for an id that is not known (any more).
        """
        state = store.get(key)
        if state is None:
            raise HTTPException(404, "No such job.")
        return state

    @app.post("/api/jobs/{key}/cancel")
    def cancel(
        key: str,
        client: str | None = Header(None, alias="X-Client"),
        client_query: str | None = Query(None, alias="client"),
    ):
        """Withdraw one browser from a study and return {"cancelled"}.

        "cancelled" says whether the study is being stopped: it is not for
        someone who never asked for it, or while others wait for it. A page
        that is being closed cannot set a header on its last request, so the
        browser id is also taken from the address (?client=). 404 for an id
        that is not known.
        """
        stopping = store.cancel(key, client or client_query)
        if stopping is None:
            raise HTTPException(404, "No such job.")
        return {"cancelled": stopping}

    @app.get("/plotly.min.js")
    def plotly_js():
        """plotly.js from the installed plotly package, so no other host is asked."""
        return FileResponse(_plotly_script(), media_type="text/javascript")

    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
    return app
