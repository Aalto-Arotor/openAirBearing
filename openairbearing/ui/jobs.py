"""Study jobs for the web workbench.

One study runs at a time. A thread follows it while its points are dealt out
to worker processes, so a study uses every core and a crash in a solve
cannot take the server down. The page polls for progress and can cancel.
The most recent results are kept in memory under the cache key of the
request (``study.cache_key``: the request and the model version), so asking
for the same study again returns at once.

Everything else the page asks for (a pressure field, a mesh, a free flow, a
permeability) is a single short computation. Those run one after another in
a worker process of their own, so that they are answered while a study is
running, and only a few may wait at a time. The server hands that process
one computation at a time and keeps the others waiting itself, so the time
allowed for one is the time it computes, and stopping it stops nothing else.

A study stops when everyone who asked for it has cancelled, when it has run
longer than the time allowed for one study, and when nobody has asked for
its progress for a while (the browser that wanted it has gone). Stopping
ends the worker processes, because a solve that has started cannot be
interrupted otherwise; new ones start with the next study. A single
computation is stopped the same way when it runs out of its time.
"""

from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from concurrent.futures.process import BrokenProcessPool

from .. import study

__all__ = ["JobStore", "QueueFull"]


class QueueFull(RuntimeError):
    """Too many studies, or single computations, are already waiting."""


class _Stopped(Exception):
    """Raised inside a running study to end it; carries how it ended."""

    def __init__(self, status: str, error: str | None = None):
        super().__init__(status)
        self.status, self.error = status, error


def _ready() -> None:
    """Nothing: its answer says that a worker process is up and has the package."""


# s that stopping the server waits for the study thread to stop handing work
# to its pool (it stops at its next progress call, at most half a second
# apart while points are solved in worker processes), and for a killed
# process to be reaped.
STOP_SECONDS = 30.0


def _end(pool: ProcessPoolExecutor | None) -> None:
    """Stop a pool now, ending its processes even in the middle of a solve.

    A process that a submit in another thread is starting at this moment is
    ended too: the submit holds the pool's lock while it starts it, so
    shutting the pool down waits for it, and it is then in the pool's own
    table of processes, which is held here because the shutdown lets go of
    it (Python 3.12 sets it to None). Without that, such a process ran the
    points already handed to it after the server had stopped. The ended
    processes are reaped before this returns.
    """
    if pool is None:
        return
    # ProcessPoolExecutor cannot stop a task that has started (before Python
    # 3.14); ending its processes is the only way, and they are ours alone.
    # Killed, not asked to stop: a computation may ignore the request.
    table = getattr(pool, "_processes", None)
    for process in list((table or {}).values()):
        process.kill()  # the running solves, at once
    pool.shutdown(wait=False, cancel_futures=True)
    processes = list((table or {}).values())  # with any started meanwhile
    for process in processes:
        process.kill()
    for process in processes:
        process.join(STOP_SECONDS)


class _Lane:
    """The single computations: their slots, their process, their time.

    slots: computations that may wait or run at once; QueueFull beyond,
        with the text busy. They are computed one at a time in one process
        (none: here, with no time limit), each with seconds (None: no limit)
        from the moment its own computation starts; advice is said when that
        runs out.
    """

    def __init__(self, slots, seconds, process, busy, advice):
        self.slots = threading.BoundedSemaphore(slots)
        self.turn = threading.Lock()  # held by the one that is being computed
        self.seconds = seconds
        self.side = ProcessPoolExecutor(max_workers=1) if process else None
        self.busy, self.advice = busy, advice
        self.closed = False
        self._lock = threading.Lock()

    def call(self, function, *args):
        """function(*args) in the process of this lane; see JobStore.call."""
        if not self.slots.acquire(blocking=False):
            raise QueueFull(self.busy)
        try:
            if self.side is None and not self.closed:
                return function(*args)
            # One at a time in the process, the others wait here: the time
            # limit then starts with the computation, and ending the process
            # ends nobody else's.
            with self.turn:
                if self.closed:
                    raise RuntimeError("The server is shutting down.")
                limit = self.seconds
                future = None
                try:
                    # A new process first has to start and import the
                    # package, which is not the computation's time.
                    self.side.submit(_ready).result()
                    future = self.side.submit(function, *args)
                    return future.result(timeout=limit)
                except FutureTimeout:
                    if future is not None and future.done():
                        # Not our limit: the computation finished, and if it
                        # raised a TimeoutError of its own that is its answer.
                        try:
                            return future.result()
                        except BrokenProcessPool:  # or its process just died
                            self.restart()
                            raise RuntimeError(
                                "A solver process stopped unexpectedly."
                            ) from None
                    self.restart()  # it cannot be stopped otherwise
                    raise RuntimeError(
                        f"Stopped after {limit:g} s, the longest {self.advice}"
                    ) from None
                except BrokenProcessPool:
                    self.restart()
                    raise RuntimeError(
                        "A solver process stopped unexpectedly."
                    ) from None
        finally:
            self.slots.release()

    def restart(self) -> None:
        """End the process now, and start a fresh one for the next computation."""
        with self._lock:
            _end(self.side)
            self.side = None if self.closed else ProcessPoolExecutor(max_workers=1)

    def close(self) -> None:
        self.closed = True
        _end(self.side)


class JobStore:
    """The studies of one server, their worker processes and their results.

    max_results: jobs kept, finished ones included; beyond that the oldest
        finished ones are forgotten.
    workers: solver processes of a study (default: OAB_WORKERS, else all
        cores but one); 0 solves in the server process, where a study is
        stopped only between its points and a single computation not at
        all.
    max_waiting: studies that may be queued or running; QueueFull beyond.
    max_fields: single computations that may wait or run; QueueFull beyond.
    job_seconds: longest a study may run, s; None for no limit.
    idle_seconds: a study nobody has asked about for this long, s, is
        stopped; None for never. The page asks several times a second, but
        a browser slows a tab in the background down to once a minute,
        hence more than that.
    field_seconds: longest a single computation outside a study (a
        pressure field, a mesh, a free flow, a permeability) may compute,
        s; None for no limit. Waiting for its turn, and for the process to
        start, is not counted.
    """

    def __init__(
        self,
        max_results: int = 32,
        workers: int | None = None,
        max_waiting: int = 8,
        max_fields: int = 2,
        job_seconds: float | None = None,
        idle_seconds: float | None = 150.0,
        field_seconds: float | None = None,
    ):
        if workers is None:
            workers = int(
                os.environ.get("OAB_WORKERS", max((os.cpu_count() or 2) - 1, 1))
            )
        self._jobs: OrderedDict[str, dict] = OrderedDict()
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._workers = workers
        self._solvers = ProcessPoolExecutor(max_workers=workers) if workers else None
        # single computations have a process of their own, so a running
        # study does not keep them waiting
        self._field = _Lane(
            max_fields,
            field_seconds,
            workers,
            "Other requests of this kind are being computed. Try again in a moment.",
            "a single computation may take here. Use a coarser mesh or the "
            "column restrictor model.",
        )
        self._max = max_results
        self._max_waiting = max_waiting
        self._job_seconds = job_seconds
        self._idle_seconds = idle_seconds
        self._closed = False  # shut down: no new pool of solvers is started
        self._solvers_lock = threading.Lock()

    def submit(self, request: dict, client: str | None = None) -> str:
        """Queue a study, or join the identical one that is already there.

        Returns the key the job is followed by, the cache key of the
        request. A study that is done is not run again; one that failed or
        was stopped is. client identifies who asked (a browser); a shared
        job is only stopped once everyone who asked for it has cancelled.
        Raises QueueFull when max_waiting studies are queued or running.
        """
        key = study.cache_key(request)
        with self._lock:
            job = self._jobs.get(key)
            # A job that was asked to stop is not reused: this request wants
            # the study run, so it gets a fresh entry under the same key.
            reusable = job is not None and not job["cancel"]
            if reusable and job["status"] in ("queued", "running", "done"):
                job["clients"].add(client)
                job["seen"] = time.monotonic()
                self._jobs.move_to_end(key)
                return key
            waiting = sum(
                1
                for j in self._jobs.values()
                if j["status"] in ("queued", "running") and not j["cancel"]
            )
            if waiting >= self._max_waiting:
                raise QueueFull(
                    f"{waiting} studies are already waiting. Try again in a moment."
                )
            job = self._jobs[key] = {
                "status": "queued",
                "done": 0,
                "total": 0,
                "result": None,
                "error": None,
                "cancel": False,
                "clients": {client},
                "seen": time.monotonic(),  # when somebody last asked about it
            }
            self._jobs.move_to_end(key)
            while len(self._jobs) > self._max:
                oldest = next(iter(self._jobs))
                if self._jobs[oldest]["status"] in ("queued", "running"):
                    break
                del self._jobs[oldest]
        self._pool.submit(self._work, key, request, job)
        return key

    def _abandoned(self, job: dict) -> bool:
        """Whether nobody has asked about the job for idle_seconds."""
        idle = self._idle_seconds
        return idle is not None and time.monotonic() - job["seen"] > idle

    def _work(self, key: str, request: dict, job: dict) -> None:
        """Run one study in the job thread and record in job how it ended."""
        if job["cancel"] or self._abandoned(job):
            job["status"] = "cancelled"
            return
        job["status"] = "running"
        started = time.monotonic()

        def progress(done, total):
            job["done"], job["total"] = done, total
            if job["cancel"]:
                raise _Stopped("cancelled")
            if self._abandoned(job):
                raise _Stopped("cancelled")
            limit = self._job_seconds
            if limit is not None and time.monotonic() - started > limit:
                raise _Stopped(
                    "failed",
                    f"Stopped after {limit:g} s, the longest one study may run "
                    "here. Use fewer points, a coarser mesh or the column "
                    "restrictor model.",
                )

        try:
            job["result"] = study.run(
                request, progress=progress, executor=self._solvers
            )
            job["status"] = "done"
        except _Stopped as stop:
            # Solves that had started would keep their processes busy until
            # they finish: end them, and start afresh for the next study.
            self._restart_solvers()
            job["error"], job["status"] = stop.error, stop.status
        except BrokenProcessPool:
            # A solver process died; start a fresh pool for the next study.
            self._restart_solvers()
            job["error"] = "A solver process stopped unexpectedly. Run the study again."
            job["status"] = "failed"
        except Exception as exc:  # reported to the page, never raised into the server
            # Points handed to the solvers may still be running (or about to,
            # in a process that was being started): end them too.
            self._restart_solvers()
            job["error"] = f"{type(exc).__name__}: {exc}"
            job["status"] = "failed"

    def _restart_solvers(self) -> None:
        """End the solver processes, and start a fresh pool unless shut down."""
        with self._solvers_lock:
            if self._solvers is not None:
                _end(self._solvers)
                self._solvers = (
                    None
                    if self._closed
                    else ProcessPoolExecutor(max_workers=self._workers)
                )

    def get(self, key: str) -> dict | None:
        """State of a job, or None if there is none; asking keeps it alive.

        Returns {"status", "done", "total", "result", "error"}: status is
        queued, running, done, failed or cancelled, done and total count
        sweep points, and result is the result document once done.
        """
        job = self._jobs.get(key)
        if job is None:
            return None
        job["seen"] = time.monotonic()
        return {k: job[k] for k in ("status", "done", "total", "result", "error")}

    def cancel(self, key: str, client: str | None = None) -> bool | None:
        """Withdraw one client's interest; stop the job when nobody is left.

        Returns None if there is no such job, else whether the job is now
        being stopped. It is not when the client never asked for it, or when
        others who did are still waiting.
        """
        with self._lock:
            job = self._jobs.get(key)
            if job is None:
                return None
            if client not in job["clients"]:
                return False
            job["clients"].discard(client)
            if not job["clients"] and job["status"] in ("queued", "running"):
                job["cancel"] = True
            return job["cancel"]

    def call(self, function, *args):
        """One short computation outside a study, in the process kept for those.

        Returns function(*args). Only max_fields may wait or run at once
        (QueueFull otherwise), so that these requests cannot pile up. They
        are computed one at a time, and each has field_seconds from the
        moment its own computation starts: when that runs out its process
        is ended and RuntimeError raised, and the ones that wait are
        computed next, each with its full time. Without worker processes it
        runs here, with no time limit.
        """
        return self._field.call(function, *args)

    def shutdown(self) -> None:
        """Stop everything now, so that the server process can exit.

        Every process is ended and reaped before this returns. The running
        study is told to stop and waited for (STOP_SECONDS at most): until
        it stops it may still be handing points to the pool, and starting a
        process for them, which ending the pool before that would miss. The
        pool is then ended again, with whatever it started meanwhile.
        """
        self._closed = True
        for job in self._jobs.values():
            job["cancel"] = True
        self._pool.shutdown(wait=False, cancel_futures=True)
        _end(self._solvers)  # the running solves stop now
        self._field.close()
        for thread in list(getattr(self._pool, "_threads", ())):
            thread.join(STOP_SECONDS)
        with self._solvers_lock:
            _end(self._solvers)
            self._solvers = None
