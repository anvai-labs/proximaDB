"""Generate the upstream reader's exact Iceberg fixture for native pipeline tests."""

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
    (manifest,) = (
        Path(pkg["manifest_path"])
        for pkg in meta["packages"]
        if pkg["name"] == "pgdatalake-core"
    )
    return next(
        parent
        for parent in manifest.parents
        if (parent / "src/test/lakehouse/fixtures/local-run-arrow-check.py").is_file()
    )


root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else pinned_checkout()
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
