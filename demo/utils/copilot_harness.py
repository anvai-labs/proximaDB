#!/usr/bin/env python3
# Copyright (C) 2025 ProximaDB
# SPDX-License-Identifier: Apache-2.0
"""Shared stdlib-only plumbing for the vertical copilots.

Every ``demo/verticals/<vertical>/copilot_live.py`` carried its own copy of the
same infrastructure — a tiny urllib REST client that prints each call, the
deterministic bag-of-tokens hash embedding, the v2 ``{type, value}`` prop
unwrapper, ISO-timestamp parsing, dataset loading and the analyst/copilot
printer — while only the *domain* hops differ. That plumbing lives here once;
each vertical binds its own constants (embedding tokeniser, speaker labels,
request timeout) through a ``Harness`` instance and keeps its hops untouched.

Per-vertical differences are explicit constructor arguments, never silently
unified: the tokeniser separators, the speaker labels, the request timeout and
whether unexpected error bodies are echoed.

A vertical is run from its own directory, so it puts the ``demo`` root on
``sys.path`` first — the same way ``demo/showcases`` does — before importing:

    demo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    sys.path.insert(0, demo_root)
    from utils.copilot_harness import Harness
"""

from __future__ import annotations

import hashlib
import json
import math
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

#: Punctuation replaced by a space before tokenising for the hash embedding.
DEFAULT_SEPARATORS: tuple[str, ...] = (",", ".", "-")


class Harness:
    """Per-vertical binding of the shared copilot plumbing."""

    def __init__(
        self,
        *,
        base_url: str,
        data_dir: Path | str,
        emb_dim: int = 256,
        separators: tuple[str, ...] = DEFAULT_SEPARATORS,
        timeout: float = 20,
        echo_errors: bool = False,
        analyst_role: str = "analyst",
        analyst_label: str = "🕵️  analyst",
        copilot_label: str = "🤖 copilot",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.data_dir = Path(data_dir)
        self.emb_dim = emb_dim
        self.separators = tuple(separators)
        self.timeout = timeout
        self.echo_errors = echo_errors
        self.analyst_role = analyst_role
        self.analyst_label = analyst_label
        self.copilot_label = copilot_label

    # ── tiny REST client (stdlib) ───────────────────────────────────────────
    def _req(
        self, method: str, path: str, body: dict | None = None
    ) -> tuple[int, dict]:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def api(
        self, method: str, path: str, body: dict | None = None, label: str = ""
    ) -> dict:
        """One REST call; prints ``[API ✓|✗] METHOD path (status, ms)`` when labelled.

        With ``echo_errors`` the body of an unexpected non-2xx reply (anything
        but 404/409) is echoed under the call line.
        """
        t = time.time()
        status, resp = self._req(method, path, body)
        ms = (time.time() - t) * 1000
        ok = 200 <= status < 300
        if label:
            print(
                f"     [API {'✓' if ok else '✗'}] {method} {path}  ({status}, {ms:.0f} ms)"
            )
        if self.echo_errors and not ok and status not in (404, 409):
            print(f"           ↳ {json.dumps(resp)[:200]}")
        return resp

    def embed(self, text: str, dim: int | None = None) -> list[float]:
        """Deterministic bag-of-tokens hash embedding (demo only; production uses a
        real embedder). Stable across runs — unlike Python's salted ``hash()``."""
        dim = self.emb_dim if dim is None else dim
        v = [0.0] * dim
        lowered = text.lower()
        for sep in self.separators:
            lowered = lowered.replace(sep, " ")
        for tok in lowered.split():
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [round(x / norm, 6) for x in v]

    @staticmethod
    def unwrap(x):
        """ProximaDB returns props as typed ``{type, value}`` wrappers — pull the value."""
        return x["value"] if isinstance(x, dict) and "value" in x else x

    @staticmethod
    def iso_ms(iso: str) -> int:
        """Parse a generate_data ISO timestamp to epoch milliseconds."""
        return int(datetime.fromisoformat(iso).timestamp() * 1000)

    def _load(self, name: str):
        return json.loads((self.data_dir / name).read_text())

    def say(self, role, text):
        print(
            f"\n{self.analyst_label if role == self.analyst_role else self.copilot_label}: {text}"
        )
