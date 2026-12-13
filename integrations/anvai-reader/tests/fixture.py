"""Generate the upstream reader's exact Iceberg fixture for native pipeline tests."""

import json
import os
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(sys.argv[1]).resolve()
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
