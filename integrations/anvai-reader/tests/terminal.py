"""Check a native Pipeline against the portable same-file failure oracle."""

import json
from functools import partial
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Timer
from urllib.parse import urlsplit

import pyarrow.parquet as pq

from cache_loopback import recorded_assignment


def build_driver():
    build = subprocess.run(
        [
            "cargo",
            "build",
            "--locked",
            "--example",
            "terminal_probe",
            "--message-format=json",
        ],
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    (binary,) = (
        event["executable"]
        for event in map(json.loads, build.stdout.splitlines())
        if event.get("executable") and event["target"]["name"] == "terminal_probe"
    )
    return binary


def pipeline(binary, mode, route, _enrollment, assignment, groups, first, interrupt):
    """The worker receives a new assignment and cancellation token on each open."""
    port = urlsplit(route["storage_endpoint"]).port
    delivered = []
    with subprocess.Popen(
        [binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as child:

        def send(line):
            child.stdin.write(line + "\n")
            child.stdin.flush()

        def read():
            line = child.stdout.readline()
            assert line, "native probe exited before reporting its result"
            return json.loads(line)

        watchdog = Timer(25, child.kill)
        watchdog.start()
        try:
            send(json.dumps(dict(assignment, port=port)))
            delivered.append(read())
            assert delivered[0] == groups[0]
            interrupt.append(lambda: send("cancel"))
            first.set()
            send(mode)
            if mode == "eof":
                delivered.append(read())
                assert delivered[1] == groups[1]
            result = read()
            assert child.wait(timeout=5) == 0
        finally:
            watchdog.cancel()
            if child.poll() is None:
                child.kill()
    assert result["consumer_after_terminal"] == "fused"
    assert (
        result["grant_checks_after_terminal"]
        == result["requests_started_after_terminal"]
        == 0
    )
    assert result["complete"] == (mode == "eof")
    return dict(
        result,
        delivered_batches=len(delivered),
        delivered_row_count=sum(map(len, delivered)),
    )


def exercise(kit, directory):
    sys.path.insert(0, str(kit / "src/test/lakehouse/fixtures"))
    from embedded_reader_fixture import (
        VECTOR_PATH,
        materialize,
        stream_groups,
        stream_table,
    )
    from recorded_stream_check import check_attempt

    binary = build_driver()
    vector = json.loads(VECTOR_PATH.read_bytes())
    spec = vector["stream_fixture"]
    groups = list(stream_groups(spec))
    assert spec["projection"] == [7] and [g["ordinal"] for g in spec["row_groups"]] == [
        0,
        1,
    ]
    table = stream_table(vector)
    root = "s3://warehouse/orders"
    metadata = materialize(table, directory, root)
    objects = {
        f"/warehouse/orders/{p.relative_to(directory).as_posix()}": p.read_bytes()
        for p in directory.rglob("*")
        if p.is_file()
    }
    path = "data/" + spec["data_file"]
    footer = pq.read_metadata(directory / path)
    assert footer.num_row_groups == len(groups) == 2
    columns = [footer.row_group(i).column(0) for i in range(2)]
    run = recorded_assignment(table, objects, profile="direct-s3")
    run.update(
        root=root, pointer=f"{root}/{metadata.relative_to(directory).as_posix()}"
    )

    def attempt(mode):
        return check_attempt(
            partial(pipeline, binary),
            {},
            None,
            run,
            groups,
            objects,
            "/warehouse/orders/" + path,
            columns,
            mode,
        )

    cases = vector["stream_cases"]
    assert [c["expected"]["terminal_status"] for c in cases] == ["error", "cancelled"]
    for case in cases:
        assert case["fixture"] == spec["id"]
        expected = case["expected"]
        result = attempt(expected["terminal_status"])
        for key, value in expected.items():
            if key == "post_terminal_pull_status":
                # Only the underlying Rust cursor repeats errors. The native
                # stream emits one error and fuses without publishing success.
                assert value == result["terminal_status"]
                continue
            if key == "pulls_started_after_terminal":
                # The worker has returned and each source pull needs a grant.
                assert result["grant_checks_after_terminal"] == value == 0
                continue
            assert result[key] == value, (case["id"], key, result)
        print(case["id"], json.dumps(result))

    retry = attempt("eof")
    assert retry["delivered_batches"] == 2 and retry["delivered_row_count"] == sum(
        map(len, groups)
    )
    print("fresh-attempt", json.dumps(retry))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("terminal checks require Python assertions")
    with tempfile.TemporaryDirectory() as tmp:
        exercise(Path(sys.argv[1]).resolve(), Path(tmp) / "orders")
