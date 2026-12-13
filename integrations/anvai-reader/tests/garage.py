"""Compare native scan coverage on one pinned SF1 store_sales snapshot."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import boto3
import pyarrow.compute as pc
from pyiceberg.table import StaticTable

source = Path(sys.argv[1])
port = int(sys.argv[2])
column = sys.argv[3] if len(sys.argv) > 3 else "ss_quantity"
cut = {"ss_quantity": 90, "ss_ticket_number": 216000}[column]
url = f"http://127.0.0.1:{port}"
pin = next(v for v in json.loads(source.read_bytes()) if v["name"] == "store_sales")
uri = pin["metadata_location"]
prefix = "s3://proxima-qualification/tpcds-garage/store_sales/"
client = boto3.client("s3", endpoint_url=url, region_name="garage")


def fetch(path):
    if not path.startswith(prefix):
        raise ValueError("Expected the local store_sales fixture")
    return client.get_object(Bucket="proxima-qualification", Key=path.split("/", 3)[3])[
        "Body"
    ].read()


md = json.loads(fetch(uri))
sid = str(pin["snapshot_id"])
(snapshot,) = (x for x in md["snapshots"] if str(x["snapshot-id"]) == sid)
(schema,) = (x for x in md["schemas"] if x["schema-id"] == snapshot["schema-id"])
(field,) = (x for x in schema["fields"] if x["name"] == column)
digest = hashlib.sha256(fetch(snapshot["manifest-list"])).hexdigest()
src = StaticTable.from_metadata(
    uri,
    properties={
        "s3.endpoint": url,
        "s3.region": "garage",
        "py-io-impl": "pyiceberg.io.pyarrow.PyArrowFileIO",
    },
)
truth = src.scan(snapshot_id=int(sid), selected_fields=(column,)).to_arrow()
matched = truth.filter(pc.greater(truth[column], cut))
selection = {"kind": "exact"}
target = {
    "resolved_by": "catalog",
    "authority": "smoke",
    "profile": "direct-rest-s3",
    "binding_id": "sales",
    "generation": 1,
    "table_uuid": md["table-uuid"],
    "ref": "main",
    "field_ids": [field["id"]],
    "snapshot_id": sid,
}
intent = json.dumps({"version": 1, "selection": selection, "inputs": {"sales": target}})
record = json.dumps(
    {
        "version": 1,
        "installation": "trial",
        "run_id": "job",
        "intent_sha256": hashlib.sha256(intent.encode()).hexdigest(),
        "selection": selection,
        "inputs": {
            "sales": target
            | {
                "schema_id": schema["schema-id"],
                "metadata_identity": {"kind": "manifest_list_sha256", "value": digest},
            }
        },
    }
)
calls = []


class Catalog(BaseHTTPRequestHandler):
    def do_GET(self):
        calls.append(self.path)
        if self.path != "/v1/namespaces/benchmark/tables/store_sales":
            self.send_error(404)
            return
        data = json.dumps({"metadata-location": uri}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


with (
    HTTPServer(("127.0.0.1", 0), Catalog) as catalog,
    tempfile.TemporaryDirectory() as tmp,
):
    cfg = Path(tmp) / "case.json"
    cfg.write_text(
        json.dumps(
            {
                "column": column,
                "cut": cut,
                "matched": len(matched),
                "matched_sum": pc.sum(matched[column]).as_py(),
                "request": intent,
                "record": record,
                "table_uuid": md["table-uuid"],
                "root": md["location"],
                "catalog_port": catalog.server_port,
                "garage_port": port,
                "field_id": field["id"],
                "rows": len(truth),
                "sum": pc.sum(truth[column]).as_py(),
            }
        )
    )
    threading.Thread(target=catalog.serve_forever, daemon=True).start()
    try:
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
            ],
            check=True,
            env=dict(os.environ, NATIVE_GARAGE_CASE=str(cfg)),
        )
        assert len(calls) == 3, calls
    finally:
        catalog.shutdown()
