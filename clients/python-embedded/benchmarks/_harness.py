"""Timing helpers shared by the ``server_*`` write benchmarks.

Each of those scripts is run on its own (``python server_writes_grpc.py``),
so the script directory is ``sys.path[0]`` and they import this module
plainly: ``from _harness import chunks, timed_async, timed_sync``.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any


def timed_sync(name: str, ops: int, fn: Callable[[], Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    fn()
    elapsed = time.perf_counter() - t0
    return {
        "name": name,
        "operations": ops,
        "seconds": elapsed,
        "ops_per_second": ops / elapsed if elapsed > 0 else None,
        "mode": "sync",
    }


async def timed_async(
    name: str, ops: int, coro_factory: Callable[[], Any]
) -> dict[str, Any]:
    t0 = time.perf_counter()
    await coro_factory()
    elapsed = time.perf_counter() - t0
    return {
        "name": name,
        "operations": ops,
        "seconds": elapsed,
        "ops_per_second": ops / elapsed if elapsed > 0 else None,
        "mode": "async",
    }


def chunks(total: int, parts: int) -> list[tuple[int, int]]:
    parts = max(1, parts)
    size = max(1, (total + parts - 1) // parts)
    return [(s, min(total, s + size)) for s in range(0, total, size)]
