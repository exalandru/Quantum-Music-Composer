"""`python -m qmc.fetch ENGINE MODEL`: download one model, in its own process.

A child rather than a thread so that a download can be cancelled: Hugging Face's client has no way to be interrupted
from outside, and killing a process group is one that works. It also keeps the transfer's memory and sockets out of the
server, and its output is what the dashboard's Logs view shows.
"""

from __future__ import annotations

import sys

from qmc import engines


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: python -m qmc.fetch ENGINE MODEL", file=sys.stderr)
        return 2
    engine_id, model_id = argv
    engine = engines.get(engine_id)
    print(f"downloading {engine_id}/{model_id}", flush=True)
    engine.install(model_id)
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
