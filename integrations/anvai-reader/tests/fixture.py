"""Generate the upstream reader's exact Iceberg fixture for native pipeline tests."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import os
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path


def pinned_checkout():
    """Use the same checkout Cargo built, including its fixture generator."""
    meta = json.loads(
        subprocess.check_output(
            [
                "cargo",
                "metadata",
                "--locked",
                "--format-version",
                "1",
                "--filter-platform",
                "x86_64-unknown-linux-gnu",
            ]
        )
    )
    (reader,) = (pkg for pkg in meta["packages"] if pkg["name"] == "pgdatalake-core")
    (resolved,) = (
        node for node in meta["resolve"]["nodes"] if node["id"] == reader["id"]
    )
    # A transitive dependent can re-enable the host feature even when the
    # adapter asks for the embedded build. Check the actual resolved graph.
    if (
        "host-integration" not in reader["features"]
        or "host-integration" in resolved["features"]
    ):
        raise RuntimeError("expected the isolated pgdatalake reader profile")
    manifest = Path(reader["manifest_path"])
    return next(
        parent
        for parent in manifest.parents
        if (parent / "src/test/lakehouse/fixtures/local-run-arrow-check.py").is_file()
    )


parser = argparse.ArgumentParser()
parser.add_argument("source", nargs="?", type=Path)
parser.add_argument("--catalog-cache", action="store_true")
parser.add_argument("--rollback-adapter", type=Path, help="previous adapter directory for pin review")
args = parser.parse_args()
root = args.source.resolve() if args.source else pinned_checkout()
producer = root / "src/test/lakehouse/fixtures"
fixture = runpy.run_path(producer / "local-run-arrow-check.py")
vector = json.loads(
    (root / "specs/lakehouse/modules/fixtures/embedded-reader-v1.json").read_bytes()
)
materialize = runpy.run_path(producer / "embedded_reader_fixture.py")["materialize"]


def prepare(table, vector):
    metadata = materialize(vector, table, fixture["PUBLISHED_ROOT"])
    spec = fixture["assignment"](table, vector["table"], Path(metadata))
    cases = {case["id"]: case for case in vector["cases"]}
    spec["expected"] = [
        row[0]
        for row in cases["renamed-projection-and-deletes"]["expected"]["rows_unordered"]
    ]
    (table / "enrollment.json").write_text(json.dumps(spec))
    (table / "cases.json").write_text(json.dumps(cases))

    # A projected long without a variable-width equality key can grow past
    # the default target. Keep the original deletion fixtures unchanged.
    wide = dict(
        table=dict(vector["table"], snapshot_id="9007199254740998"),
        schema=[vector["schema"][0]],
        data_files=[dict(
            id="scores.parquet", data_sequence_number=1,
            physical_fields=[vector["schema"][0]], rows=[[i] for i in range(8193)],
        )],
        position_deletes=[], equality_deletes=[],
    )
    root = table / "batches"
    meta = materialize(wide, root, fixture["PUBLISHED_ROOT"])
    cfg = fixture["assignment"](root, wide["table"], Path(meta))
    (root / "enrollment.json").write_text(json.dumps(dict(cfg, expected=[])))
    for name, fields in [
        ("count", cases["zero-column-count-after-deletes"]["projection"]),
        ("pair", cases["residual-on-unprojected-field"]["transport_projection"]),
    ]:
        request = json.loads(spec["request"])
        record = json.loads(spec["record"])
        for doc in (request, record):
            doc["inputs"]["orders"]["field_ids"] = fields
        encoded = json.dumps(request)
        record["intent_sha256"] = sha256(encoded.encode()).hexdigest()
        assignment = dict(spec, request=encoded, record=json.dumps(record))
        (table / f"{name}.json").write_text(json.dumps(assignment))


# Same second pin as the FDW control. Swapping which generation is deleted
# cannot hide behind two identical projected scores.
control = deepcopy(vector)
control["table"]["table_uuid"] = "ddfdf603-c421-4103-a738-a71fa031d4d7"
control["table"]["snapshot_id"] = "9007199254740995"
(old,) = (file for file in control["data_files"] if file["id"] == "old.parquet")
(erase,) = (row for row in old["rows"] if row == ["erase", 12])
erase[1] = 120

# No batch can reveal a projection mismatch when every row is deleted.
# Require both the genuine zero scalar and rejection of the score assignment.
empty = deepcopy(vector)
empty["table"]["snapshot_id"] = "9007199254740997"
sizes = {file["id"]: len(file["rows"]) for file in empty["data_files"]}
for delete in empty["position_deletes"]:
    delete["data_sequence_number"] = 4
    delete["positions"] = list(range(sizes[delete["data_file"]]))
for case in empty["cases"]:
    case["expected"]["row_count"] = 0
    if "rows_unordered" in case["expected"]:
        case["expected"]["rows_unordered"] = []

Path("target").mkdir(exist_ok=True)
for generation in (vector, control, empty):
    with tempfile.TemporaryDirectory(dir="target") as directory:
        table = Path(directory).resolve() / "orders"
        prepare(table, generation)
        print("snapshot", generation["table"]["snapshot_id"], flush=True)
        filters = []
        if generation is empty:
            filters = [
                "--exact",
                "visible_count_commits_one_scalar_only_after_successful_close",
                "native_pipeline_rejects_schema_and_generation_changes",
            ]
        subprocess.run(
            [
                "cargo",
                "test",
                "--locked",
                "--test",
                "published",
                "--",
                "--ignored",
                "--nocapture",
                *filters,
            ],
            check=True,
            env=dict(os.environ, NATIVE_READER_FIXTURE=str(table)),
        )

        if args.rollback_adapter and generation is vector:
            from repin import verify

            verify(root, args.rollback_adapter.resolve(), table)

# Exercise the catalog adapter against the very same Iceberg generator
# and dependency pin as the local directory fixture.
if args.catalog_cache:
    for script, flags in [
        ("cache_loopback.py", []),
        ("cache_identity.py", ["--tiers"]),
    ]:
        subprocess.run(
            [sys.executable, Path(__file__).with_name(script), root, *flags], check=True
        )
