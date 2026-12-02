"""Shared test setup: parallel runs, and a record of how long each test takes.

Parallel runs. ``pytest -n auto`` (pytest-xdist) runs the tests in one process
per core. Each of those processes is given a single numerical thread here, so
that the linear algebra libraries of twelve workers do not each start twelve
threads of their own.

Test times. The time of every passed test is kept in pytest's cache
(``.pytest_cache``, not in the repository), separately for each number of
workers, since tests that share the machine run slower. A test that has
become clearly slower than the last time it ran is listed at the end of the
run. It is a note to look at, never a failure. ``pytest --durations=20``
lists the slowest tests of a run.

Worker processes. A test that starts processes (a process pool, the
workbench's lanes) ends them before it ends. One left behind is
ended here and fails that test, so that it cannot be taken up by a later test
in the same process, or keep that process from exiting at the end of the run.
"""

import multiprocessing
import os
import time

import pytest

if "PYTEST_XDIST_WORKER" in os.environ:
    for _name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(_name, "1")

# A test is listed when it takes this many times longer than before and at
# least this many seconds more: timing noise on a busy machine stays out.
SLOWER_FACTOR = 1.5
SLOWER_SECONDS = 2.0

_times = {}

# How long the processes a test started may take to end after it. A killed
# process ends at once and an idle pool worker as soon as it reads its stop;
# the bound leaves room for a machine so loaded that spawning one took tens
# of seconds (a cancel test under a full CPU load).
CHILDREN_SECONDS = 60.0


@pytest.fixture(autouse=True)
def no_worker_process_outlives_its_test(request):
    before = set(multiprocessing.active_children())
    yield
    deadline = time.monotonic() + CHILDREN_SECONDS
    while True:
        left = [p for p in multiprocessing.active_children() if p not in before]
        if not left or time.monotonic() > deadline:
            break
        time.sleep(0.1)
    if left:
        for process in left:
            process.kill()
        pytest.fail(
            f"{request.node.nodeid} left {len(left)} worker process(es) running: "
            + ", ".join(f"{p.name} (pid {p.pid})" for p in left)
        )


def pytest_runtest_logreport(report):
    if report.when == "call" and report.passed:
        _times[report.nodeid] = report.duration


def pytest_terminal_summary(terminalreporter, config):
    # with pytest-xdist the workers report to the main process, which keeps the record
    if "PYTEST_XDIST_WORKER" in os.environ or not _times:
        return
    # no cache with -p no:cacheprovider: nothing to compare with or keep
    if getattr(config, "cache", None) is None:
        return
    workers = getattr(config.option, "numprocesses", None) or 0
    key = f"test-times/{workers}-workers"
    before = config.cache.get(key, {})
    slower = sorted(
        (now / before[test], test, before[test], now)
        for test, now in _times.items()
        if test in before
        and now > SLOWER_FACTOR * before[test]
        and now - before[test] > SLOWER_SECONDS
    )
    if slower:
        terminalreporter.section("tests slower than the last time they ran")
        for _, test, was, now in reversed(slower):
            terminalreporter.write_line(f"{was:7.1f} s -> {now:7.1f} s  {test}")
    config.cache.set(key, {**before, **_times})
