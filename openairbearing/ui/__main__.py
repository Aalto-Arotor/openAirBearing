"""Start the workbench from the command line.

    python -m openairbearing.ui [--host H] [--port P] [--public]
        [--max-solves N] [--workers N]

It listens on 127.0.0.1:8050 unless told otherwise. --public takes the
limits of a site open to anyone (``server.PUBLIC``); --max-solves and
--workers set the film solves allowed per study and the solver processes.
--public needs at least one solver process.
"""

from __future__ import annotations

import argparse

GRACE_SECONDS = 5  # s that a stopped server waits for the requests under way


def main():
    """Read the command line and serve the workbench with uvicorn."""
    parser = argparse.ArgumentParser(description="openairbearing web workbench")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument(
        "--public",
        action="store_true",
        help="limits for a site open to anyone: on the film solves of a "
        "study, the size of a mesh, their product and the running time, "
        "and at most 4 solver processes (see docs/deploy.md)",
    )
    parser.add_argument("--max-solves", type=int, help="film solves allowed per study")
    parser.add_argument(
        "--workers",
        type=int,
        help="solver processes (0: none, solves run in the server and cannot "
        "be stopped; not with --public)",
    )
    args = parser.parse_args()
    try:
        import uvicorn

        from .server import create_app
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"The web workbench needs extra packages ({exc.name} is missing).\n"
            '  pip install "openairbearing[web]"'
        ) from exc
    try:
        app = create_app(
            public=args.public,
            max_points=args.max_solves,
            workers=args.workers,
        )
    except ValueError as exc:  # --public without solver processes, a bad setting
        parser.error(str(exc))
    # Ctrl+C waits this long for requests under way, then the server shuts
    # down, which ends the solver processes: a computation with no time
    # limit could otherwise keep it, and its process, running for minutes.
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        timeout_graceful_shutdown=GRACE_SECONDS,
    )


if __name__ == "__main__":
    main()
