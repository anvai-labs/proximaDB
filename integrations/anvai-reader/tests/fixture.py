"""Generate the upstream reader's exact Iceberg fixture for native pipeline tests."""

import argparse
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
args = parser.parse_args()
root = args.source.resolve() if args.source else pinned_checkout()
producer = root / "src/test/lakehouse/fixtures"
fixture = runpy.run_path(producer / "local-run-arrow-check.py")
vector = json.loads(
    (root / "specs/lakehouse/modules/fixtures/embedded-reader-v1.json").read_bytes()
)
Path("target").mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(dir="target") as directory:
    table = Path(directory).resolve() / "orders"
    metadata = subprocess.check_output(
        [
            sys.executable,
            producer / "embedded_reader_fixture.py",
            table,
            "--location",
            fixture["PUBLISHED_ROOT"],
        ],
        text=True,
    ).strip()
    spec = fixture["assignment"](table, vector["table"], Path(metadata))
    spec["expected"] = [r[0] for r in vector["cases"][0]["expected"]["rows_unordered"]]
    (table / "enrollment.json").write_text(json.dumps(spec))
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
        ],
        check=True,
        env=dict(os.environ, NATIVE_READER_FIXTURE=str(table)),
    )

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
