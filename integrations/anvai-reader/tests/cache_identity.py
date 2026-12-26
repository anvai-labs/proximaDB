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
import time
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
NO_ORIGIN = {"busy", "grant-denied", "grant-revoked", "lost-proof", "file-limit", "byte-limit"}


def objects(core, tmp, *, wide=False, bounded=False):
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
    if bounded:
        for file in vector["data_files"]:
            # Both origins use these manifests. B adds 100 to each score.
            scores = [v for _, v in file["rows"] if v is not None]
            file["bounds"] = {
                key: [{"key": 7, "value": value.to_bytes(8, "little", signed=True)}]
                for key, value in (
                    ("lower_bounds", min(scores)),
                    ("upper_bounds", max(scores) + 100),
                )
            }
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


def exercise(core, tmp, policy, *, hosted=False):
    shared = policy == "shared"
    native = shared or policy == "pinned-native"
    pinned = native or policy == "pinned-rest"
    wide = policy in ("prefix", "wide-default")
    vector, base, other = objects(core, tmp, wide=wide, bounded=pinned)
    tags_by_path = dict.fromkeys(DATA, SHARED_TAG)
    if pinned:
        tags_by_path[DATA[1]] = '"fedcba9876543210fedcba9876543210"'
    probe = "bytes=0-2047" if policy == "prefix" else "bytes=0-0"
    scenarios = []
    observed = []
    manifests = []
    traffic = []
    stalled = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            catalog = self.path == "/v1/namespaces/benchmark/tables/store_sales"
            if catalog or (
                native and self.path == "/warehouse/orders/metadata/v1.metadata.json"
            ):
                observed.append([])
                manifests.append([])
                traffic.append(Counter())
            if catalog:
                body = json.dumps(
                    {"metadata-location": ROOT + "/metadata/v1.metadata.json"}
                ).encode()
            elif self.path in base:
                scenario = "A" if shared else scenarios[len(observed) - 1]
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
                tag = tags_by_path[self.path]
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
                # The fifth admission of each pass is a warm read. Stop
                # after headers and before the first validation byte.
                if (shared and len(observed) in (5, 12)
                        and self.path in DATA and len(observed[-1]) == 1):
                    arm = len(stalled)
                    stalled.append((self.path, request))
                    (tmp / f"waiting-{arm}").touch(exist_ok=False)
                    deadline = time.monotonic() + 15
                    while not (tmp / f"release-{arm}").exists():
                        if time.monotonic() >= deadline:
                            self.close_connection = True
                            return
                        time.sleep(0.005)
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

    def add(
        name,
        expected,
        *,
        catalog=None,
        storage=None,
        inventory=None,
        owner="shared",
        required=True,
        **changes,
    ):
        identity = {
            "authority": "smoke",
            "binding_id": "sales",
            "generation": 1,
            "profile": "direct-s3" if native else "direct-rest-s3",
        } | changes
        case = assignment(vector, base, ROOT, catalog or port_a, **identity)
        # Freeze expected tags from the synthetic publication. The handler
        # can now replace a same-length object without changing this proof.
        if pinned and name != "immutable" and required:
            case["limits"] = [
                1 if name == "file-limit" else 2,
                1 if name == "byte-limit" else 4096,
            ]
        if pinned and name not in ("immutable", "lost-proof"):
            source = json.loads(case["record"])["inputs"]["sales"]
            tags = {"s3:/" + path: tag for path, tag in tags_by_path.items()}
            if name == "missing-file":
                del tags["s3:/" + DATA[1]]
            case["proof"] = {
                "tags": tags,
                "generation": 2 if name == "wrong-grant" else 1,
                "snapshot": int(source["snapshot_id"]),
                "schema": source["schema_id"],
                "witness": source["metadata_identity"]["value"],
            }
        score = (
            [None, None, 110, 120, 130, 140]
            if storage
            else [None, None, 10, 20, 30, 40]
        )
        if name == "pruned":
            score = []
        cases.append(
            case
            | identity
            | {
                "garage_port": storage or port_a,
                "name": name,
                "owner": owner,
                "inventory": inventory or ("fill" if expected == "cold" else "hit"),
                "no_origin": name in NO_ORIGIN,
                "expected": None if expected == "error" else score,
            }
        )
        if name not in NO_ORIGIN:
            scenarios.append(name)
            checks.append(expected)

    with (
        ThreadingHTTPServer(("127.0.0.1", 0), Handler) as a,
        ThreadingHTTPServer(("127.0.0.1", 0), Handler) as b,
    ):
        port_a, port_b = a.server_port, b.server_port
        if shared:
            add("A", "cold")
        elif pinned:
            add("replacement", "error", inventory="fill")
            add("A", "cold", inventory="hit")
            add("A", "warm")
            # Both owners are warm. Lose the map or reduce one admission
            # limit, then retry with intact evidence under the same grant.
            for name in ("lost-proof", "file-limit", "byte-limit", "grant-revoked"):
                add(name, "error", inventory="unchanged")
                add(name, "error", inventory="bypass", owner="absent")
            add("A", "warm")
            add("grant-denied", "error", inventory="unchanged")
            add("wrong-grant", "error", inventory="unchanged")
            add("busy", "error", inventory="unchanged")
            add("pruned", "empty")
            add("missing-file", "error", inventory="unchanged")
            add("immutable", "cold", inventory="hit")
            add("A", "warm")
            for owner in ("shared", "fresh", "disabled", "absent"):
                add("replacement", "error", owner=owner)
            add("bad-206", "error", owner="absent")
            add("A", "cold", inventory="hit", owner="fresh")
            add("A", "cold", inventory="hit", owner="absent")
            add("A", "cold", inventory="bypass", owner="absent")
            add("replacement", "error", inventory="bypass", owner="absent")
            # Supplying proof still conditions the read without a required policy.
            add("replacement", "error", inventory="bypass", owner="absent", required=False)
            add("A", "cold", inventory="hit", owner="pressure")
            add("B", "cold", storage=port_b, owner="pressure")
            add("replacement", "error", owner="pressure")
            add("A", "cold", inventory="hit", owner="pressure")
        else:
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
        command = ["cargo", "test", "--locked", "--test", "cache_identity", "--",
                   "--ignored", "--nocapture", "--exact"]
        environment = dict(os.environ, NATIVE_IDENTITY_CASES=str(path), NATIVE_IDENTITY_POLICY=policy)
        if pinned:
            # Commit the publisher's digest with the assignment before the
            # reader process starts. Give it no fallback copy of those tags.
            path.write_text(json.dumps(next(c for c in cases if c["name"] == "A")))
            subprocess.run(command + ["publish_sidecar"], env=environment, check=True)
            digest = list(path.read_bytes())
            assert len(digest) == 32
            for case in cases:
                if case["name"] in ("A", "replacement") and "limits" in case:
                    del case["proof"]
                    case["digest"] = digest
        path.write_text(json.dumps(cases))
        for server in (a, b):
            threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            test = ("shared::competing_grants" if shared else
                    "independent_operators_revalidate_cached_files")
            if hosted:
                assert shared
                test = "shared::hosted_competing_grants"
            summary = subprocess.run(
                command + [test],
                check=True, stdout=subprocess.PIPE, text=True, env=environment,
                timeout=90 if shared else None,
            )
        finally:
            a.shutdown()
            b.shutdown()
    meters = [
        list(map(int, row.split(",")[1:]))
        for row in summary.stdout.splitlines()
        if row.startswith("meter,")
    ]
    if shared:
        # Each admission is serialized at the origin. A stream can remain
        # open while another reads. A busy and a denied attempt do no IO.
        assert len(traffic) == len(observed) == len(meters) == 14, (traffic, meters)
        for i, (calls, meter) in enumerate(zip(traffic, meters, strict=True)):
            assert meter == [i, calls["whole"], calls["range"], 0, calls.total()]
        for events in observed:
            for path, span, tag, status in events:
                assert span and tag == tags_by_path[path] and status == 206
        assert stalled == [(DATA[0], probe)] * 2, stalled
        for offset in (0, 7):
            assert not observed[offset], "cancelled before first pull"
            assert observed[offset + 5] == [(DATA[0], probe, tags_by_path[DATA[0]], 206)]
            assert sorted(observed[offset + 6]) == sorted(
                (path, probe, tags_by_path[path], 206) for path in DATA
            )
        print("shared: batch and byte limits, 14 admissions, 4 refusals before IO")
        return
    assert len(observed) == len(checks), (len(observed), len(checks))
    expected_meters = []
    seen = iter(traffic)
    for i, case in enumerate(cases):
        if not case["no_origin"]:
            calls = next(seen)
            expected_meters.append(
                [i, calls["whole"], calls["range"], calls["head"], calls.total()]
            )
    assert meters == expected_meters, (meters, expected_meters)
    active = [case for case in cases if not case["no_origin"]]
    if pinned:
        print(policy, len(cases) - len(active), "refusals before provider IO")
    for i, (case, children) in enumerate(zip(active, manifests, strict=True)):
        names = sorted(Path(c[0]).name for c in children)
        if case["name"] == "manifest-changed":
            assert "data.avro" in names
        else:
            assert names == ["data.avro", "deletes.avro"]
        for path, span, validator, tag in children:
            expected = (
                (None, None)
                if case["inventory"] in ("fill", "bypass")
                else ("bytes=0-0", tag)
            )
            assert (span, validator) == expected, (i, path, span, validator)
    if pinned:
        # Use a real cold scan with neither cache as the reference. A warm
        # probe after apparent eviction is insufficient evidence of a miss.
        cold_span = next(
            events[0][1]
            for case, events in zip(active, observed, strict=True)
            if case["inventory"] == "bypass" and case["name"] == "A"
        )
        assert cold_span and cold_span != probe
    for i, (name, expected, actual) in enumerate(
        zip(scenarios, checks, observed, strict=True)
    ):
        print(policy, name, expected, len(actual), "data GETs")
        if expected == "empty":
            assert not actual, (name, actual)
            continue
        if expected == "error":
            if name in {
                "manifest-changed",
                "stale-schema",
                "wrong-grant",
                "missing-file",
            }:
                assert not actual, (name, actual)
                continue
            status = {
                "bad-206": 206,
                "replacement": 412,
                "storage-denied": 403,
                "interrupted": 206,
            }[name]
            if pinned:
                warm = i > 0 and active[i]["owner"] == "shared"
                span = probe if warm else cold_span
                assert actual == [(DATA[0], span, SHARED_TAG, status)], (name, actual)
            else:
                assert actual == [(DATA[0], probe, SHARED_TAG, status)], (name, actual)
            continue
        counts = Counter(event[0] for event in actual)
        assert set(counts) == set(DATA), (name, actual)
        for path in DATA:
            requests = [e[1:] for e in actual if e[0] == path]
            if pinned and name != "immutable":
                assert all(
                    span and tag == tags_by_path[path] and code == 206
                    for span, tag, code in requests
                )
            if expected == "warm" or (expected == "partial" and path == DATA[1]):
                assert requests == [(probe, tags_by_path[path], 206)], (name, actual)
            else:
                tag = tags_by_path[path] if pinned and name != "immutable" else None
                if tag:
                    assert requests[0][0] == cold_span, (name, actual)
                assert len(requests) > 1 and requests[0][1] == tag, (name, actual)


if __name__ == "__main__":
    tiers = ["hot", "pressure", "spill", "wide-default", "small-prefix", "prefix"]
    tiers.extend(["pinned-rest", "pinned-native", "shared"])
    policies = tiers if "--tiers" in sys.argv else ["hot"]
    for policy in ["shared"] if "--shared" in sys.argv else policies:
        with tempfile.TemporaryDirectory() as tmp:
            exercise(Path(sys.argv[1]).resolve(), Path(tmp), policy)
        if policy == "shared":
            with tempfile.TemporaryDirectory() as tmp:
                exercise(Path(sys.argv[1]).resolve(), Path(tmp), policy, hosted=True)
