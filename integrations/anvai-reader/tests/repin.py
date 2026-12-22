"""Local old/new/old reader-pin gate, invoked by fixture.py on its nonempty table."""

from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tomllib


def reader_pin(adapter):
    manifest = tomllib.loads((adapter / "Cargo.toml").read_text())
    dep = manifest["dependencies"]["pgdatalake-core"]
    assert dep["default-features"] is False
    assert dep["git"] == "https://github.com/anvai-labs/pgdatalake.git"
    revision = dep["rev"]
    graph = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--locked", "--format-version", "1",
         "--filter-platform", "x86_64-unknown-linux-gnu"], cwd=adapter,
    ))
    reader, = (p for p in graph["packages"] if p["name"] == "pgdatalake-core")
    assert reader["source"] == f"git+{dep['git']}?rev={revision}#{revision}"
    node, = (n for n in graph["resolve"]["nodes"] if n["id"] == reader["id"])
    assert "host-integration" not in node["features"]
    return revision


def exercise(adapter, table, tests):
    # Cargo succeeds with zero matching tests. Require each passing test by name.
    run = subprocess.run(
        ["cargo", "test", "--locked", "--test", "published", "--", "--ignored",
         "--exact", "--format", "pretty", "--color", "never", *tests],
        cwd=adapter, env=dict(os.environ, NATIVE_READER_FIXTURE=str(table)),
        text=True, stdout=subprocess.PIPE, check=True,
    )
    for name in tests:
        assert f"test {name} ... ok" in run.stdout.splitlines(), run.stdout


def verify(core, previous, table):
    if not __debug__:
        raise RuntimeError("the pin check requires assertions")
    candidate = Path(__file__).resolve().parents[1]
    before, after = reader_pin(previous), reader_pin(candidate)
    assert before != after
    assert subprocess.check_output(
        ["git", "-C", core, "rev-parse", "HEAD"], text=True
    ).strip() == after
    sys.path.insert(0, str(core / "scripts/qualification"))
    from run_input import select_once

    def unavailable():
        raise AssertionError("recovery contacted the resolver")

    # The projections have different intent bytes. Isolate their run keys.
    assignments = []
    for name in ("count", "enrollment"):
        path = table / f"{name}.json"
        spec = json.loads(path.read_bytes())
        record = json.loads(spec.pop("record"))
        db = table.parent / f"{name}.sqlite"
        key = (record["installation"], record["run_id"])
        intent = spec["request"].encode()
        # Ignore the acknowledgement. Every select_once reopens the journal.
        select_once(db, *key, intent, lambda: record)
        path.unlink()
        assignments.append((path, spec, db, key, intent, record))

    def recover():
        for path, spec, db, key, intent, expected in assignments:
            winner = select_once(db, *key, intent, unavailable)
            assert winner == expected
            path.write_text(json.dumps(dict(spec, record=json.dumps(winner))))

    positives = ["visible_count_commits_one_scalar_only_after_successful_close",
                 "native_pipeline_applies_iceberg_projection_and_deletes"]
    recover()
    exercise(previous, table, positives)
    recover()
    exercise(candidate, table, ["interrupted_count_never_exposes_a_partial_or_leaks_a_slot"])
    recover()
    exercise(candidate, table, positives)
    recover()
    exercise(previous, table, positives)

    # Neither changed request bytes nor a damaged record may reach a reader.
    for path, _, db, key, intent, _ in assignments:
        path.unlink()
        for corrupt in (False, True):
            if corrupt:
                with closing(sqlite3.connect(db)) as conn, conn:
                    conn.execute("UPDATE run_inputs SET record = '{}'")
            try:
                select_once(db, *key, intent if corrupt else intent + b" ", unavailable)
            except ValueError as error:
                assert ("digest mismatch" if corrupt else "intent mismatch") in str(error)
            else:
                raise AssertionError("invalid assignment accepted")
    print(f"Recovered count and projection with {before} -> {after} -> {before}", flush=True)
