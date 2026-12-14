"""Fresh native operators with one host cache and two in-memory origins."""

import hashlib
import json
import os
import re
import runpy
import subprocess
import sys
import tempfile
import threading
from collections import Counter
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from cache_loopback import assignment

# Strong validators identify a generation within one object. Distinct
# objects may share the same validator, even at different storage endpoints.
SHARED_TAG = '"0123456789abcdef0123456789abcdef"'
ROOT = "s3://warehouse/orders"
DATA = ("/warehouse/orders/data/old.parquet", "/warehouse/orders/data/new.parquet")


def objects(core, tmp, *, wide=False):
    fixture = runpy.run_path(
        core / "src/test/lakehouse/fixtures/embedded_reader_fixture.py"
    )
    vector = json.loads(fixture["VECTOR_PATH"].read_bytes())
    # Deliberately align lengths, offsets, physical schema and snapshot. The
    # second file should still supply different values after both delete types.
    first, second = vector["data_files"]
    if wide:
        # Pad a position-deleted row so that a prefix check cannot consume
        # a whole object. Keep the live values and both file sizes aligned.
        first["rows"][1][0] = "position" * 450
    second.update(deepcopy(first) | {"id": second["id"]})
    for row in second["rows"]:
        if row[1] is not None:
            row[1] += 20
    vector["position_deletes"][1]["positions"] = [1]
    table = tmp / "orders"
    fixture["materialize"](vector, table, ROOT)
    base = {
        f"/warehouse/{p.relative_to(tmp)}": p.read_bytes()
        for p in table.rglob("*")
        if p.is_file()
    }
    # Keep the exact same metadata and manifest bytes on origin B.
    other = dict(base)
    fields = [vector["schema"][1], vector["schema"][0] | {"name": "old_score"}]
    for name, path in zip(vector["data_files"], DATA, strict=True):
        rows = [
            (key, None if value is None else value + 100) for key, value in name["rows"]
        ]
        fixture["write_parquet"](tmp / "alternate.parquet", fields, rows)
        other[path] = (tmp / "alternate.parquet").read_bytes()
    bodies = [store[path] for store in (base, other) for path in DATA]
    assert len(set(map(len, bodies))) == 1 and len(set(bodies)) == 4
    assert all((len(body) > 2048) == wide for body in bodies)
    return vector, base, other


def exercise(core, tmp, policy):
    wide = policy in ("prefix", "wide-default")
    vector, base, other = objects(core, tmp, wide=wide)
    probe = "bytes=0-2047" if policy == "prefix" else "bytes=0-0"
    scenarios = []
    observed = []
    manifests = []
    traffic = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            if self.path == "/v1/namespaces/benchmark/tables/store_sales":
                observed.append([])
                manifests.append([])
                traffic.append(Counter())
                body = json.dumps(
                    {"metadata-location": ROOT + "/metadata/v1.metadata.json"}
                ).encode()
            elif self.path in base:
                scenario = scenarios[len(observed) - 1]
                store = other if self.server.server_port == port_b else base
                if scenario in ("replacement", "bad-206") and self.path == DATA[0]:
                    store = other
                body = store[self.path]
            else:
                self.send_error(404)
                return
            size = len(body)
            tag = f'"{hashlib.sha256(body).hexdigest()[:32]}"'
            if self.path in DATA and not (
                scenario in ("replacement", "bad-206") and self.path == DATA[0]
            ):
                tag = SHARED_TAG
            check = self.headers.get("If-Match")
            request = self.headers.get("Range")
            if self.path in base:
                kind = (
                    "head"
                    if self.command == "HEAD"
                    else ("range" if request else "whole")
                )
                traffic[-1][kind] += 1
            if self.path in {
                "/warehouse/orders/metadata/data.avro",
                "/warehouse/orders/metadata/deletes.avro",
            }:
                manifests[-1].append((self.path, request, check, tag))
                if scenario == "manifest-changed" and self.path.endswith("/data.avro"):
                    self.send_error(412)
                    return
            if self.path in DATA and self.command == "GET":
                status = 206
                if scenario == "storage-denied":
                    status = 403
                elif check and check != tag and scenario != "bad-206":
                    status = 412
                observed[-1].append((self.path, request, check, status))
                if status != 206:
                    self.send_error(status)
                    return
            if request:
                start, end = map(
                    int, re.fullmatch(r"bytes=(\d+)-(\d+)", request).groups()
                )
                end = min(size - 1, end)
                body = body[start : end + 1]
            self.send_response(206 if request else 200)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("ETag", tag)
            self.send_header("Last-Modified", "Wed, 01 Jan 2025 00:00:00 GMT")
            if request:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if self.command == "GET":
                if (
                    self.path == DATA[0]
                    and scenario == "interrupted"
                    and request == probe
                ):
                    self.wfile.write(body[:1024])
                    self.close_connection = True
                    return
                self.wfile.write(body)

    cases = []
    checks = []

    def add(name, expected, *, catalog=None, storage=None, inventory=None, **changes):
        identity = {
            "authority": "smoke",
            "binding_id": "sales",
            "generation": 1,
        } | changes
        case = assignment(vector, base, ROOT, catalog or port_a, **identity)
        score = (
            [None, None, 110, 120, 130, 140]
            if storage
            else [None, None, 10, 20, 30, 40]
        )
        cases.append(
            case
            | identity
            | {
                "garage_port": storage or port_a,
                "name": name,
                "inventory": inventory or ("fill" if expected == "cold" else "hit"),
                "expected": None if expected == "error" else score,
            }
        )
        if name != "grant-denied":
            scenarios.append(name)
            checks.append(expected)

    with (
        ThreadingHTTPServer(("127.0.0.1", 0), Handler) as a,
        ThreadingHTTPServer(("127.0.0.1", 0), Handler) as b,
    ):
        port_a, port_b = a.server_port, b.server_port
        add("A", "cold")
        add("B", "cold", storage=port_b)
        add("A", "warm")
        add("B", "warm", storage=port_b)
        for axis, change in [
            ("catalog", {"catalog": port_b}),
            ("authority", {"authority": "alternate"}),
            ("binding", {"binding_id": "other"}),
            ("generation", {"generation": 2}),
        ]:
            add(axis, "cold", **change)
            add("A", "warm")
            add(axis, "warm", **change)
        add("grant-denied", "error", inventory="unchanged")
        add("stale-schema", "error", inventory="unchanged")
        add("manifest-changed", "error", inventory="invalidate")
        add("B", "warm", storage=port_b)
        add("restored-manifest", "warm", inventory="fill")
        add("A", "warm")
        add("replacement", "error")
        add("B", "warm", storage=port_b)
        add("restored", "partial")
        # A provider can ignore If-Match. Check the actual response tag.
        add("bad-206", "error")
        add("B", "warm", storage=port_b)
        add("restored", "partial")
        add("storage-denied", "error")
        add("B", "warm", storage=port_b)
        add("restored", "partial")
        add("A", "warm")
        if policy == "prefix":
            add("interrupted", "error")
            add("B", "warm", storage=port_b)
            add("restored", "partial")
        if policy in ("wide-default", "small-prefix"):
            # Isolate file size from opt-in. Both controls must validate
            # the two warm origins using one byte each.
            cases, scenarios, checks = cases[:4], scenarios[:4], checks[:4]
        if policy == "pressure":
            # A, B, A, B cannot all stay resident. Prove that the spill
            # pass below really does need the second tier on this layout.
            cases = cases[:4]
            scenarios = scenarios[:4]
            checks = ["cold"] * 4
        path = tmp / "cases.json"
        path.write_text(json.dumps(cases))
        for server in (a, b):
            threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            summary = subprocess.run(
                [
                    "cargo",
                    "test",
                    "--locked",
                    "--test",
                    "cache_identity",
                    "--",
                    "--ignored",
                    "--nocapture",
                ],
                check=True,
                stdout=subprocess.PIPE,
                text=True,
                env=dict(
                    os.environ,
                    NATIVE_IDENTITY_CASES=str(path),
                    NATIVE_IDENTITY_POLICY=policy,
                ),
            )
        finally:
            a.shutdown()
            b.shutdown()
    assert len(observed) == len(checks), (len(observed), len(checks))
    meters = [
        list(map(int, row.split(",")[1:]))
        for row in summary.stdout.splitlines()
        if row.startswith("meter,")
    ]
    expected_meters = []
    seen = iter(traffic)
    for i, case in enumerate(cases):
        if case["name"] != "grant-denied":
            calls = next(seen)
            expected_meters.append(
                [i, calls["whole"], calls["range"], calls["head"], calls.total()]
            )
    assert meters == expected_meters, (meters, expected_meters)
    active = [case for case in cases if case["name"] != "grant-denied"]
    for i, (case, children) in enumerate(zip(active, manifests, strict=True)):
        names = sorted(Path(c[0]).name for c in children)
        if case["name"] == "manifest-changed":
            assert "data.avro" in names
        else:
            assert names == ["data.avro", "deletes.avro"]
        for path, span, validator, tag in children:
            expected = (
                (None, None) if case["inventory"] == "fill" else ("bytes=0-0", tag)
            )
            assert (span, validator) == expected, (i, path, span, validator)
    for name, expected, actual in zip(scenarios, checks, observed, strict=True):
        print(policy, name, expected, len(actual), "data GETs")
        if expected == "error":
            if name in {"manifest-changed", "stale-schema"}:
                assert not actual, (name, actual)
                continue
            status = {
                "bad-206": 206,
                "replacement": 412,
                "storage-denied": 403,
                "interrupted": 206,
            }[name]
            assert actual == [(DATA[0], probe, SHARED_TAG, status)], (name, actual)
            continue
        counts = Counter(event[0] for event in actual)
        assert set(counts) == set(DATA), (name, actual)
        for path in DATA:
            requests = [e[1:] for e in actual if e[0] == path]
            if expected == "warm" or (expected == "partial" and path == DATA[1]):
                assert requests == [(probe, SHARED_TAG, 206)], (name, actual)
            else:
                assert len(requests) > 1 and not requests[0][1], (name, actual)


if __name__ == "__main__":
    tiers = ["hot", "pressure", "spill", "wide-default", "small-prefix", "prefix"]
    for policy in tiers if "--tiers" in sys.argv else ["hot"]:
        with tempfile.TemporaryDirectory() as tmp:
            exercise(Path(sys.argv[1]).resolve(), Path(tmp), policy)
