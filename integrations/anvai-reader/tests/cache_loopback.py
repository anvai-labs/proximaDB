"""Run the adapter against a disposable in-memory REST/S3 origin."""

import hashlib
import json
import os
import re
import runpy
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def recorded_assignment(vector, files, **identity):
    table = vector["table"]
    snapshot = table["snapshot_id"]
    entry = {
        "resolved_by": "catalog",
        "authority": "smoke",
        "profile": "direct-rest-s3",
        "binding_id": "sales",
        "generation": 1,
        "table_uuid": table["table_uuid"],
        "ref": "main",
        "field_ids": [7],
        "snapshot_id": snapshot,
        **identity,
    }
    selection = {"kind": "exact"}
    request = json.dumps({"version": 1, "selection": selection, "inputs": {"sales": entry}})
    manifest = files[f"/warehouse/orders/metadata/snap-{snapshot}.avro"]
    record = json.dumps(
        {
            "version": 1,
            "selection": selection,
            "installation": "trial",
            "run_id": "job",
            "intent_sha256": hashlib.sha256(request.encode()).hexdigest(),
            "inputs": {
                "sales": entry
                | {
                    "schema_id": table["schema_id"],
                    "metadata_identity": {
                        "kind": "manifest_list_sha256",
                        "value": hashlib.sha256(manifest).hexdigest(),
                    },
                }
            },
        }
    )
    return {"request": request, "record": record, "table_uuid": table["table_uuid"]}


def assignment(vector, files, root, port, **identity):
    rows = [r[0] for r in vector["cases"][0]["expected"]["rows_unordered"]]
    matches = [x for x in rows if x is not None and x > 15]
    return {
        **recorded_assignment(vector, files, **identity),
        "catalog_port": port,
        "garage_port": port,
        "root": root,
        "column": "score",
        "field_id": 7,
        "rows": len(rows),
        "sum": sum(x for x in rows if x is not None),
        "cut": 15,
        "matched": len(matches),
        "matched_sum": sum(matches),
    }


def exercise(core, *, windows=False):
    fixture = runpy.run_path(core / "src/test/lakehouse/fixtures/embedded_reader_fixture.py")
    vector = json.loads(fixture["VECTOR_PATH"].read_bytes())
    if windows:
        # A single small group cannot separate inherited growth from Off.
        # Leave the earlier file intact as the Bulk first-file control.
        newer, = (f for f in vector["data_files"] if f["id"] == "new.parquet")
        extra = range(65_536)
        newer["rows"].extend([value, "keep"] for value in extra)
        newer["row_group_size"] = 4096
        vector["cases"][0]["expected"]["rows_unordered"].extend([value] for value in extra)
    root = "s3://warehouse/orders"
    with tempfile.TemporaryDirectory() as tmp:
        table = Path(tmp) / "orders"
        fixture["materialize"](vector, table, root)
        files = {
            f"/warehouse/{p.relative_to(tmp)}": p.read_bytes()
            for p in table.rglob("*")
            if p.is_file()
        }
    reads = []

    class Origin(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            if self.path == "/v1/namespaces/benchmark/tables/store_sales":
                reads.append([])
                body = json.dumps({"metadata-location": root + "/metadata/v1.metadata.json"}).encode()
            elif self.path in files:
                body = files[self.path]
            else:
                self.send_error(404)
                return
            size = len(body)
            tag = f'"{hashlib.sha256(body).hexdigest()[:32]}"'
            if self.headers.get("If-Match", tag) != tag:
                self.send_error(412)
                return
            request = self.headers.get("Range")
            if request:
                first, last = re.fullmatch(r"bytes=(\d+)-(\d+)", request).groups()
                last = min(int(last), size - 1)
                body = body[int(first) : int(last) + 1]
            if self.path.endswith(("/old.parquet", "/new.parquet")) and self.command == "GET":
                reads[-1].append(
                    (Path(self.path).name, len(body), bool(self.headers.get("If-Match")))
                )
            self.send_response(206 if request else 200)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("ETag", tag)
            self.send_header("Last-Modified", "Wed, 01 Jan 2025 00:00:00 GMT")
            if request:
                self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(body)

    with (
        ThreadingHTTPServer(("127.0.0.1", 0), Origin) as server,
        tempfile.TemporaryDirectory() as tmp,
    ):
        case = Path(tmp) / "case.json"
        case.write_text(json.dumps(assignment(vector, files, root, server.server_port)))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            env = dict(
                os.environ,
                NATIVE_GARAGE_CASE=str(case),
                AWS_ACCESS_KEY_ID="fixture",
                AWS_SECRET_ACCESS_KEY="fixture-secret",
            )
            if not windows:
                for mode in ("off", "on"):
                    reads.clear()
                    subprocess.run(
                        [
                            "cargo",
                            "test",
                            "--locked",
                            "--test",
                            "garage",
                            "--",
                            "--ignored",
                            "--nocapture",
                            "--exact",
                            "metered_published_s3_scan_in_native_pipeline",
                        ],
                        check=True,
                        env=dict(env, NATIVE_CACHE_TRIAL=mode),
                    )
                    totals = [sum(size for _, size, _ in phase) for phase in reads]
                    print(json.dumps({"mode": mode, "data_body_bytes": totals, "data_gets": reads}))
                    assert len(reads) == 3 and totals[0] > 2
                    if mode == "on":
                        for phase in reads[1:]:
                            assert sorted(phase) == [("new.parquet", 1, True), ("old.parquet", 1, True)]
                    else:
                        assert totals[0] == totals[1] == totals[2]

                return

            # Fresh opens with no cache owner. Check both native request
            # counters and the bodies actually sent by the test origin.
            reads.clear()
            subprocess.run(
                [
                    "cargo",
                    "test",
                    "--locked",
                    "--test",
                    "garage",
                    "--",
                    "--ignored",
                    "--nocapture",
                    "--exact",
                    "read_window_growth_reaches_the_embedded_reader",
                ],
                check=True,
                env=dict(env, NATIVE_WINDOW_GROWTH_TRIAL="1"),
            )
            modes = ["unset", "off", "on", "auto", "budgeted", "bulk"]
            pattern = [sorted((name, size) for name, size, _ in phase) for phase in reads]
            print(json.dumps({"window_growth": dict(zip(modes, pattern))}))
            assert len(reads) == len(modes) and pattern[1], pattern
            assert pattern[0] == pattern[modes.index("budgeted")], pattern
            assert len(pattern[0]) < len(pattern[modes.index("off")]), pattern
            assert pattern[modes.index("bulk")] != pattern[0], pattern
        finally:
            server.shutdown()


if __name__ == "__main__":
    checkout = Path(sys.argv[1]).resolve()
    exercise(checkout)
    exercise(checkout, windows=True)
