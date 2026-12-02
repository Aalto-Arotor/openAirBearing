"""Web workbench backend: the page's API over the study layer."""

import time

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from openairbearing import study  # noqa: E402
from openairbearing.ui.server import create_app  # noqa: E402

PAD = {"name": "pad", "case": {"kind": "circular_pad"}}


@pytest.fixture
def client():
    with TestClient(create_app(max_points=50, workers=0)) as c:
        yield c


def _wait(client, job_id, timeout=60.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = client.get(f"/api/jobs/{job_id}").json()
        if state["status"] in ("done", "failed", "cancelled"):
            return state
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_page_and_its_assets_are_served(client):
    assert "workbench" in client.get("/").text
    assert client.get("/app.js").status_code == 200
    assert client.get("/style.css").status_code == 200
    icons = ("/favicon.ico", "/favicon-32.png", "/apple-touch-icon.png", "/logo.png")
    for image in icons:  # the project's own icon, in the forms browsers ask for
        assert client.get(image).status_code == 200
    script = client.get("/plotly.min.js")
    assert script.status_code == 200 and len(script.content) > 1_000_000


def test_page_makes_no_request_to_another_host(client):
    """Fonts, scripts and styles are all served from this package."""
    import re

    web = client.get("/").text + client.get("/style.css").text
    web += client.get("/app.js").text
    # Links a visitor may click are fine; anything the page loads by itself
    # (scripts, styles, fonts, images) must come from this server.
    loaded = re.sub(r"<a\s[^>]*>", "", web)
    assert not re.findall(
        r"""(?:src|href|url\()\s*=?\s*["'(]?\s*(?:https?:)?//""", loaded
    )
    assert "@import" not in web
    for name in re.findall(r"fonts/[\w\-]+\.woff2", web):
        assert client.get(f"/{name}").status_code == 200, name


def test_kinds_describe_every_field_a_form_needs(client):
    kinds = {k["kind"]: k for k in client.get("/api/kinds").json()}
    assert {"circular_pad", "journal", "thrust_bushing"} <= set(kinds)
    for kind in kinds.values():
        assert kind["title"] and kind["position"]
        for field in kind["fields"]:
            assert {"path", "label", "type", "default", "display", "scale"} <= set(
                field
            )
    gas = next(f for f in kinds["circular_pad"]["fields"] if f["path"] == "gas")
    assert {"air", "nitrogen", "hydrogen"} <= set(gas["choices"])


def test_a_study_runs_as_a_job_and_is_cached(client):
    request = {
        "cases": [PAD],
        "sweep": [{"path": "position.h", "values": [4e-6, 8e-6]}],
    }
    job_id = client.post("/api/jobs", json=request).json()["id"]
    state = _wait(client, job_id)

    assert state["status"] == "done" and state["done"] == state["total"] == 2
    load = state["result"]["cases"][0]["outputs"]["force.h"]["values"]
    assert load[0] > load[1] > 0.0
    # The same request maps to the same finished job.
    assert client.post("/api/jobs", json=request).json()["id"] == job_id


def test_bad_and_oversized_requests_are_refused_with_a_reason(client):
    bad = {"cases": [PAD], "sweep": [{"path": "position.x", "values": [0.0]}]}
    response = client.post("/api/jobs", json=bad)
    assert (
        response.status_code == 400
        and "position coordinate" in response.json()["detail"]
    )

    big = {"cases": [PAD], "sweep": [{"path": "position.h", "values": [5e-6] * 51}]}
    response = client.post("/api/jobs", json=big)
    assert response.status_code == 400 and "limit is 50" in response.json()["detail"]

    # Stiffness multiplies the work: 8 points of a 3-coordinate pad are 56 solves.
    stiff = {
        "cases": [PAD],
        "sweep": [{"path": "position.h", "values": [5e-6] * 8}],
        "stiffness": True,
    }
    response = client.post("/api/jobs", json=stiff)
    assert response.status_code == 400 and "56 film solves" in response.json()["detail"]

    huge_mesh = {
        "cases": [
            {"name": "p", "case": {"kind": "circular_pad", "mesh_refinements": 12}}
        ]
    }
    response = client.post("/api/jobs", json=huge_mesh)
    assert response.status_code == 400 and "at most 6" in response.json()["detail"]

    assert client.get("/api/jobs/nope").status_code == 404


def test_cancelled_job_is_not_reused_and_the_queue_is_bounded():
    from openairbearing.ui.jobs import JobStore, QueueFull

    store = JobStore(workers=0, max_waiting=2)
    store._pool.submit(time.sleep, 0.5)  # keep the single runner busy
    request = {"cases": [PAD]}
    key = store.submit(request)
    first = store._jobs[key]
    store.cancel(key)
    assert store.submit(request) == key
    assert store._jobs[key] is not first and store._jobs[key]["cancel"] is False

    other = {"cases": [{**PAD, "name": "other"}]}
    store.submit(other)
    with pytest.raises(QueueFull):
        store.submit({"cases": [{**PAD, "name": "third"}]})
    store.shutdown()


def test_a_shared_study_stops_only_when_everyone_has_cancelled():
    from openairbearing.ui.jobs import JobStore

    store = JobStore(workers=0)
    store._pool.submit(time.sleep, 0.5)  # keep the single runner busy
    request = {"cases": [PAD]}
    key = store.submit(request, client="ann")
    assert store.submit(request, client="ben") == key
    store.cancel(key, client="ann")
    assert store._jobs[key]["cancel"] is False  # ben is still waiting for it
    store.cancel(key, client="ben")
    assert store._jobs[key]["cancel"] is True
    assert store.cancel("nope", client="ann") is None  # no such job
    store.shutdown()


def test_a_strangers_cancel_stops_nothing_and_says_so(client):
    from openairbearing.ui.jobs import JobStore

    store = JobStore(workers=0)
    store._pool.submit(time.sleep, 0.5)  # keep the single runner busy
    key = store.submit({"cases": [PAD]}, client="ann")
    assert store.cancel(key, client="eve") is False
    assert store._jobs[key]["cancel"] is False
    assert store.cancel(key, client="ann") is True
    store.shutdown()

    # over the API: the answer tells whether the study is being stopped, and
    # a page that is closing can name its browser in the address
    job_id = client.post(
        "/api/jobs", json={"cases": [PAD]}, headers={"X-Client": "ann"}
    )
    job_id = job_id.json()["id"]
    _wait(client, job_id)
    stranger = client.post(f"/api/jobs/{job_id}/cancel", headers={"X-Client": "eve"})
    assert stranger.json() == {"cancelled": False}
    assert client.post(f"/api/jobs/{job_id}/cancel?client=ann").status_code == 200
    assert client.post("/api/jobs/nope/cancel").status_code == 404


def test_pressure_fields_are_limited_and_go_through_the_store(client):
    from openairbearing.ui.jobs import JobStore, QueueFull

    body = {"case": {"kind": "circular_pad"}, "position": {"rx": 5e-5}}
    doc = client.post("/api/field", json=body).json()
    assert len(doc["p"]["values"]) == len(doc["x"]["values"]) > 0
    contact = {"case": {"kind": "circular_pad"}, "position": {"rx": 1e-2}}
    assert client.post("/api/field", json=contact).status_code == 422

    store = JobStore(workers=0, max_fields=1)
    assert store._field.slots.acquire(blocking=False)  # one field is being computed
    with pytest.raises(QueueFull):
        store.call(study.field, {"kind": "circular_pad"}, None)
    store._field.slots.release()
    field = store.call(study.field, {"kind": "circular_pad"}, None)
    assert field["kind"] == "circular_pad"
    store.shutdown()


def test_every_kind_explains_its_position_and_public_limits_are_small(client):
    from openairbearing.ui.server import PUBLIC

    for kind in client.get("/api/kinds").json():
        assert len(kind["help"]) > 60, kind["kind"]
    assert PUBLIC["max_points"] <= 500 and 1 <= PUBLIC["workers"] <= 4


def test_free_flow_and_the_permeability_it_stands_for(client):
    pad = {"kind": "circular_pad"}
    flows = client.post("/api/free_flow", json={"case": pad}).json()
    assert flows["display"] == "L/min" and flows["values"]["porous"] > 0.0
    body = {"case": pad, "restrictor": "porous", "flow": 3 * flows["values"]["porous"]}
    answer = client.post("/api/permeability", json=body)
    # 1e-12: Darcy flow follows the permeability; roundoff only.
    assert answer.json()["kappa"] == pytest.approx(3e-15, rel=1e-12)

    # at a pressure of its own, the flow no longer depends on the bearing's
    at = {"porous": 0.4e6}
    flows = [
        client.post(
            "/api/free_flow", json={"case": {**pad, "ps": ps}, "measured_at": at}
        ).json()["values"]["porous"]
        for ps in (0.3e6, 0.7e6)
    ]
    assert flows[0] == pytest.approx(flows[1], rel=1e-12)  # roundoff
    body = {**body, "flow": 3 * flows[0], "measured_at": 0.4e6}
    answer = client.post("/api/permeability", json=body)
    assert answer.json()["kappa"] == pytest.approx(3e-15, rel=1e-12)

    refused = client.post("/api/permeability", json={**body, "flow": -1.0})
    assert refused.status_code == 400 and "positive" in refused.json()["detail"]
    bad = client.post("/api/free_flow", json={"case": {"kind": "nothing"}})
    assert bad.status_code == 400
    open_rim = {**pad, "porous": {"model": "volume", "rim_open": True}}
    refused = client.post("/api/free_flow", json={"case": open_rim})
    assert refused.status_code == 400 and "open rim" in refused.json()["detail"]


def test_kinds_carry_help_for_the_restrictor_options(client):
    kinds = {k["kind"]: k for k in client.get("/api/kinds").json()}
    fields = {f["path"]: f for f in kinds["journal"]["fields"]}
    assert "Beavers-Joseph" in fields["porous.slip_coefficient"]["help"]
    assert "sleeve" in fields["wall"]["help"]


def test_mesh_of_a_bearing_is_served_for_drawing(client):
    answer = client.post("/api/mesh", json={"case": {"kind": "circular_pad"}})
    mesh = answer.json()
    assert answer.status_code == 200 and mesh["elements"] > 0
    assert len(mesh["lines"]["x"]) == len(mesh["lines"]["y"])
    bad = {"kind": "circular_pad", "mesh_refinements": 40}
    refused = client.post("/api/mesh", json={"case": bad})
    assert refused.status_code == 400 and "Mesh refinements" in refused.json()["detail"]


def test_the_interactive_api_pages_are_not_served(client):
    """They load scripts from another host, and would describe the API to anyone."""
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404, path


def test_a_request_larger_than_the_limit_is_refused(client):
    from openairbearing.ui.server import MAX_BODY

    huge = {"cases": [{**PAD, "name": "x" * (MAX_BODY + 10)}]}
    assert client.post("/api/jobs", json=huge).status_code == 413
    # and a long name within the size limit is refused for what it is
    long_name = client.post("/api/jobs", json={"cases": [{**PAD, "name": "x" * 500}]})
    assert long_name.status_code == 400 and "at most" in long_name.json()["detail"]


def test_requests_the_study_layer_cannot_run_are_refused_at_the_door(client):
    # numbers that are not numbers, which JSON as Python reads it lets through
    body = (
        '{"cases": [{"case": {"kind": "circular_pad"}}], "sweep": '
        '[{"path": "position.h", "values": [NaN, Infinity, 5e-6]}]}'
    )
    headers = {"Content-Type": "application/json"}
    refused = client.post("/api/jobs", content=body, headers=headers)
    assert refused.status_code == 400 and "not a number" in refused.json()["detail"]
    # a field that the geometry sets itself
    curved = {"kind": "circular_pad", "porous": {"curvature": 50}}
    for path, body in (
        ("/api/jobs", {"cases": [{"case": curved}]}),
        ("/api/field", {"case": curved}),
        ("/api/mesh", {"case": curved}),
    ):
        refused = client.post(path, json=body)
        assert refused.status_code == 400, path
        assert "set by the geometry" in refused.json()["detail"]
    assert client.post("/api/field", json={}).status_code == 400


def test_public_limits_follow_the_cost_of_a_study_not_only_its_solves():
    from openairbearing.ui.server import PUBLIC, create_app

    gaps = [
        {"path": "position.h", "values": [(3 + 0.01 * k) * 1e-6 for k in range(400)]}
    ]
    # One worker process: a public server does not run without (below). It
    # only starts if the last study here begins before it is cancelled.
    with TestClient(create_app(public=True, workers=1)) as client:
        limits = client.get("/api/version").json()
        assert limits["max_nodes"] == PUBLIC["max_nodes"]
        assert limits["max_work"] == PUBLIC["max_work"]

        def refusal(case, sweep=None):
            body = {"cases": [{"case": case}], "sweep": sweep or []}
            answer = client.post("/api/jobs", json=body)
            assert answer.status_code == 400, answer.text
            return answer.json()["detail"]

        # one solve on the largest mesh the form allows: 139 000 nodes
        largest = {"kind": "journal", "n_circ": 360, "n_axial": 96}
        assert "138960 nodes" in refusal(largest)
        # the volume model has a lower limit: this mesh is fine for the column model
        fine = {"kind": "rectangular_pad", "nx": 64, "ny": 64}
        assert "volume model" in refusal({**fine, "porous": {"model": "volume"}})
        # 400 solves are allowed, and so is this mesh, but not their product
        middling = {"kind": "journal", "n_circ": 192, "n_axial": 48}
        offsets = [{"path": "position.x", "values": [k * 1e-8 for k in range(400)]}]
        assert "times the largest" in refusal(middling, offsets)
        # single computations have the mesh limits too
        for path in ("/api/field", "/api/mesh", "/api/free_flow"):
            answer = client.post(path, json={"case": largest})
            assert answer.status_code == 400 and "nodes" in answer.json()["detail"], (
                path
            )
        # A one-piece bushing has a cap on its body: this film is under the
        # cap on volume-model films, its body of 124 000 nodes is not.
        body = {
            "kind": "thrust_bushing", "construction": "monolithic",
            "n_theta": 12, "n_journal": 48, "n_thrust": 48,
        }  # fmt: skip
        detail = refusal(body)
        assert "porous body has 123576 nodes" in detail
        assert "column" not in detail  # no use to a body
        # what the public site is for still runs: 400 points of the default pad
        accepted = client.post("/api/jobs", json={"cases": [PAD], "sweep": gaps})
        assert accepted.status_code == 200
        client.post(f"/api/jobs/{accepted.json()['id']}/cancel")


def test_a_public_server_does_not_run_without_worker_processes(monkeypatch):
    """Its time limits need a process that can be ended."""
    from openairbearing.ui import __main__ as command
    from openairbearing.ui.server import create_app, create_public_app

    with pytest.raises(ValueError, match="needs worker processes"):
        create_app(public=True, workers=0)
    monkeypatch.setenv("OAB_WORKERS", "0")
    with pytest.raises(ValueError, match="needs worker processes"):
        create_public_app()
    monkeypatch.delenv("OAB_WORKERS")
    # the command line says so and exits, before anything is served
    monkeypatch.setattr("sys.argv", ["oab", "--public", "--workers", "0"])
    with pytest.raises(SystemExit) as exit_:
        command.main()
    assert exit_.value.code == 2
    create_app(workers=0).state.store.shutdown()  # allowed at one's own desk


def test_settings_come_from_the_call_then_the_environment_then_the_preset(monkeypatch):
    from openairbearing.ui.server import LOCAL, PUBLIC, _settings

    assert _settings({}, LOCAL)["max_points"] == 2000
    assert _settings({}, LOCAL)["max_nodes"] is None  # a local user judges that
    monkeypatch.setenv("OAB_MAX_NODES", "1234")
    monkeypatch.setenv("OAB_JOB_SECONDS", "7.5")
    public = _settings({"max_points": 9}, PUBLIC)
    assert public["max_points"] == 9 and public["max_nodes"] == 1234
    assert public["job_seconds"] == 7.5
    assert public["max_work"] == PUBLIC["max_work"]


# A study that would run for minutes: 20 solves of a journal with the volume
# restrictor model, about 15 s each.
LONG = {
    "cases": [
        {"name": "long", "case": {"kind": "journal", "porous": {"model": "volume"}}}
    ],
    "sweep": [{"path": "position.x", "values": [k * 1e-7 for k in range(20)]}],
}


# These tests start worker processes, which import the package: about a
# second on an idle machine, over a minute when every core is busy with other
# tests. So they wait for events, not for a time. A deadline only keeps a test
# from hanging when the event never comes; it is not a measure of speed.
HANG = 600.0  # s
FOREVER = 100 * HANG  # s, for a computation that is not to finish on its own


def _status(store, key, wanted, timeout=HANG):
    """Wait for a job to reach a status without asking for it as a client would."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if store._jobs[key]["status"] in wanted:
            return store._jobs[key]["status"]
        time.sleep(0.05)
    return store._jobs[key]["status"]


def _run_small(store):
    key = store.submit({"cases": [PAD]})
    assert _status(store, key, ("done", "failed")) == "done", store._jobs[key]
    return store._jobs[key]["result"]


def _solver_processes(store):
    """The study's worker processes, once they have started."""
    deadline = time.monotonic() + HANG
    while time.monotonic() < deadline:
        processes = list((store._solvers._processes or {}).values())
        if processes and all(p.pid for p in processes):
            return processes
        time.sleep(0.05)
    raise AssertionError("the solver processes did not start")


def test_with_worker_processes_fields_are_answered_while_a_study_runs():
    """Studies and single computations have separate processes."""
    from openairbearing.ui.jobs import JobStore

    # nobody polls the study here, which must not count as having left it
    store = JobStore(workers=1, idle_seconds=None)
    try:
        key = store.submit(LONG, client="ann")
        assert _status(store, key, ("running",)) == "running"
        field = store.call(study.field, {"kind": "circular_pad"}, None)
        assert len(field["p"]["values"]) > 0
        assert store.call(study.mesh, {"kind": "circular_pad"})["elements"] > 0
        # Answered while the study runs, not after it: the study has 20 solves
        # of about 15 s each, and they have not all finished. Counted against
        # the request, not the job's total: that is 0 until the study reports
        # its progress for the first time, after it has checked the request
        # and waited on its first solves, and a slow machine answers the
        # field and the mesh before then.
        assert store._jobs[key]["status"] == "running"
        assert store._jobs[key]["done"] < len(LONG["sweep"][0]["values"])

        # cancelling ends the solve that is under way, not only the study
        busy = _solver_processes(store)
        assert store.cancel(key, client="ann") is True
        assert _status(store, key, ("cancelled",)) == "cancelled"
        for process in busy:
            process.join(timeout=HANG)
            assert not process.is_alive()
        assert _run_small(store)["cases"][0]["outputs"]["force.h"]["values"] > 0
    finally:
        store.shutdown()


def test_a_study_is_stopped_at_its_time_limit_and_when_nobody_asks_for_it():
    from openairbearing.ui.jobs import JobStore

    store = JobStore(workers=1, job_seconds=1.0)
    try:
        key = store.submit(LONG)
        assert _status(store, key, ("failed",)) == "failed"
        assert "Stopped after 1 s" in store._jobs[key]["error"]
        # The processes were replaced and the next study runs. It is given
        # no limit: on a busy machine starting its worker takes longer than 1 s.
        store._job_seconds = None
        assert _run_small(store)
    finally:
        store.shutdown()

    store = JobStore(workers=1, idle_seconds=1.0)
    try:
        key = store.submit(LONG)
        # nobody polls: the job is given up after the idle time
        assert _status(store, key, ("cancelled",)) == "cancelled"
    finally:
        store.shutdown()

    # A study that is polled is not given up. The test polls every 0.05 s;
    # 30 s of idle time leaves room for a test thread that a busy machine
    # does not run for a while.
    store = JobStore(workers=1, idle_seconds=30.0)
    try:
        key = store.submit({"cases": [PAD]})
        deadline = time.monotonic() + HANG
        while store.get(key)["status"] not in ("done", "failed"):
            assert time.monotonic() < deadline
            time.sleep(0.05)
        assert store.get(key)["status"] == "done"
    finally:
        store.shutdown()


def test_a_single_computation_has_a_time_limit_and_a_dead_worker_is_replaced():
    import multiprocessing

    from openairbearing.ui.jobs import JobStore

    store = JobStore(workers=1, field_seconds=1.0)
    try:
        # never done on its own; the limit runs from when it starts to
        # compute, however long the process took to start
        with pytest.raises(RuntimeError, match="Stopped after 1 s"):
            store.call(time.sleep, FOREVER)
        # the process was replaced, and the next one is computed; it is
        # given no limit, as it is meant to succeed however busy the machine
        store._field.seconds = None
        field = store.call(study.field, {"kind": "circular_pad"}, None)
        assert len(field["p"]["values"]) > 0

        # a solver process that dies fails the study, and the next one runs
        key = store.submit(LONG)
        assert _status(store, key, ("running",)) == "running"
        for process in _solver_processes(store):
            process.kill()
        assert _status(store, key, ("failed",)) == "failed"
        assert "stopped unexpectedly" in store._jobs[key]["error"]
        assert _run_small(store)
    finally:
        store.shutdown()
    # shutting down leaves no process behind, so the server can exit
    deadline = time.monotonic() + HANG
    while multiprocessing.active_children() and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not multiprocessing.active_children()


def test_stopping_a_single_computation_leaves_the_one_that_waits_alone():
    """The time limit is on the computation, and ends only that one."""
    import threading

    from openairbearing.ui.jobs import JobStore, QueueFull

    store = JobStore(workers=1, max_fields=2, field_seconds=1.0)
    answers = {}

    def ask(name, function, *args):
        try:
            answers[name] = store.call(function, *args)
        except Exception as exc:
            answers[name] = exc

    def wait(event):
        deadline = time.monotonic() + HANG
        while not event():
            assert time.monotonic() < deadline
            time.sleep(0.01)

    try:
        stuck = threading.Thread(target=ask, args=("stuck", time.sleep, FOREVER))
        stuck.start()
        # Its process is being started, so it has its turn and its limit of
        # 1 s. The one that comes next is meant to succeed, so its own limit
        # only guards against hanging.
        wait(lambda: store._field.side._processes)
        store._field.seconds = HANG
        waiting = threading.Thread(
            target=ask, args=("waiting", study.mesh, {"kind": "circular_pad"})
        )
        waiting.start()
        wait(lambda: store._field.slots._value == 0 or not waiting.is_alive())
        # it holds the second place while it waits, so a third is turned away
        if stuck.is_alive() and waiting.is_alive():
            with pytest.raises(QueueFull):
                store.call(study.mesh, {"kind": "circular_pad"})
        stuck.join(HANG)
        waiting.join(HANG)
        assert not stuck.is_alive() and not waiting.is_alive()
        assert isinstance(answers["stuck"], RuntimeError)
        assert "Stopped after 1 s" in str(answers["stuck"])
        # ending the process of the first did not end the second
        assert answers["waiting"]["elements"] > 0, answers["waiting"]
    finally:
        store.shutdown()


def _times_out():
    raise TimeoutError("its own")


def _ignores_requests_to_stop(flag):
    """Never returns; says through the file ``flag`` when it has gone deaf."""
    import pathlib
    import signal

    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    pathlib.Path(flag).touch()
    time.sleep(FOREVER)


def test_a_time_out_raised_by_the_computation_is_its_answer_not_our_limit():
    from openairbearing.ui.jobs import JobStore

    store = JobStore(workers=1, field_seconds=HANG)
    try:
        assert store.call(study.mesh, {"kind": "circular_pad"})["elements"] > 0
        process = next(iter(store._field.side._processes))
        with pytest.raises(TimeoutError, match="its own"):
            store.call(_times_out)
        # the process was not ended for it
        assert next(iter(store._field.side._processes)) == process
    finally:
        store.shutdown()


def test_a_computation_that_ignores_a_request_to_stop_is_ended_all_the_same(
    tmp_path,
):
    """The two ways a process is ended: at the time limit, and at shutdown."""
    import os
    import signal
    import threading

    from openairbearing.ui.jobs import JobStore

    def wait(event):
        deadline = time.monotonic() + HANG
        while not event():
            assert time.monotonic() < deadline
            time.sleep(0.05)

    def gone(pid):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        return False

    started = []  # every process, to end whatever a failure leaves behind

    def deaf_computation(store, name):
        """Start one, wait until it ignores requests to stop; its process."""
        flag = tmp_path / name
        thread = threading.Thread(
            target=lambda: pytest.raises(
                RuntimeError, store.call, _ignores_requests_to_stop, str(flag)
            )
        )
        thread.start()
        wait(flag.exists)
        pid = next(iter(store._field.side._processes))
        started.append(pid)
        return pid, thread

    # No time limit of its own: the process is ended here by the same call
    # the limit makes, once it is known to ignore a request, so that the
    # test does not depend on how long the process took to start.
    store = JobStore(workers=1)
    try:
        first, thread = deaf_computation(store, "first")
        store._field.restart()  # what running out of time does
        wait(lambda: gone(first))
        thread.join(HANG)
        assert not thread.is_alive()

        last, thread = deaf_computation(store, "last")
        store.shutdown()
        wait(lambda: gone(last))
        thread.join(HANG)
        assert not thread.is_alive()
    finally:
        store.shutdown()
        for pid in started:
            if not gone(pid):
                os.kill(pid, signal.SIGKILL)


def test_free_flow_of_a_monolithic_bushing_is_refused_before_its_film_is_built(
    client, monkeypatch
):
    """The server builds a film to count its nodes; this body is not to be built."""
    from openairbearing.core import cases

    def built(self):
        raise AssertionError("the film of the monolithic bushing was built")

    monkeypatch.setattr(cases.ThrustBushing, "film", built)
    case = {"kind": "thrust_bushing", "construction": "monolithic"}  # default mesh
    asked = (
        ("/api/free_flow", {"case": case}),
        ("/api/permeability", {"case": case, "restrictor": "porous", "flow": 1e-4}),
    )
    for path, body in asked:
        answer = client.post(path, json=body)
        assert answer.status_code == 400, answer.text
        assert "monolithic thrust bushing" in answer.json()["detail"]


def test_ending_a_pool_ends_a_process_that_a_submit_is_starting_meanwhile():
    """A study thread may be starting a worker process inside submit (which
    holds the pool's lock) as the server stops. The shutdown of the pool
    then lets go of its table of processes (Python 3.12), so the process was
    missed and ran its points on, after the server had stopped."""
    import multiprocessing
    import threading
    from concurrent.futures import ProcessPoolExecutor

    from openairbearing.ui import jobs

    pool = ProcessPoolExecutor(max_workers=1)
    spawning, release, shutting = (threading.Event() for _ in range(3))
    spawn, shutdown = pool._spawn_process, pool.shutdown

    def slow_spawn():  # as on a loaded machine: started late, lock held
        spawning.set()
        release.wait()
        spawn()

    def watched_shutdown(*args, **kwargs):
        shutting.set()
        shutdown(*args, **kwargs)

    pool._spawn_process, pool.shutdown = slow_spawn, watched_shutdown
    before = set(multiprocessing.active_children())
    submitter = threading.Thread(target=pool.submit, args=(jobs._ready,))
    submitter.start()
    assert spawning.wait(HANG)
    ender = threading.Thread(target=jobs._end, args=(pool,))
    ender.start()
    assert shutting.wait(HANG)  # _end has looked, and now waits for the lock
    release.set()
    submitter.join(HANG)
    ender.join(HANG)
    assert not ender.is_alive()
    left = [p for p in multiprocessing.active_children() if p not in before]
    assert left == []
