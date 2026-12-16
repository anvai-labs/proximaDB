"""Compare selective native reads across every published Iceberg layout."""
import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from active_origin import RangeGate, origin
from evidence import csv_rows, route, same_json, sha
from garage_pg import GarageServer, denied, freeze_fixture, independent, validate_meters
from garage_publish import read_input
from garage_proof import check_runs, check_serial
from report import check_sql, require
from runner import fresh, write_json
from scan_proof import drained


class RecordingGate(RangeGate):
    """Record conditional GETs without staging a partial response."""

    def claim(self, path, start, stop):
        with self.lock:
            self.requests.append((path, start, stop))
        return False


def check_layouts(scale, files, layouts):
    widths = {1: (1, 4, 13), 10: (1, 4, 16, 64, 123)}[scale]
    expected = [(i, w, (files+w-1)//w) for i, w in enumerate(widths, 1)]
    require(files == widths[-1] and same_json(expected, [
        (layout["pin"], layout["width"], layout["manifests"]) for layout in layouts
    ]) and len({layout["list_sha256"] for layout in layouts}) == len(widths),
            "incomplete or changed publication matrix")


def metadata_lengths(folder, fixture, layout):
    pin, width = layout["pin"], layout["width"]
    children = [f"m-{pin:03d}-{start:06d}.avro" for start in range(0, fixture["files"], width)]
    listing = f"list-{pin:03d}.avro"
    names = ["table.metadata.json", listing, *children]
    sizes = {name: (folder / name).stat().st_size for name in names}
    require(sha(folder / listing) == layout["list_sha256"]
            and sizes[listing] == layout["list_bytes"]
            and sizes[names[0]] == fixture["metadata_bytes"]
            and all(sizes[name] > 2048 for name in children)
            and sum(sizes[name] for name in children) == layout["child_bytes"],
            "changed publisher metadata")
    return sizes


def check_requests(requests, prefix, lengths, size, footer_size, chunk, first, scans, reads):
    """Check origin paths and intervals independently of reported meter totals."""
    path = prefix + "data/000000.parquet"
    cold = first == 1
    expected = [(prefix + "metadata/" + name, 0,
                 2048 if not cold and name.startswith("m-") else length)
                for name, length in lengths.items()]
    meta, data = [], []
    for key, start, stop in requests:
        require(type(start) is type(stop) is int and 0 <= start < stop,
                "invalid origin interval")
        if key == path:
            if not cold:
                # A self-join can interleave its two sets of probes. No
                # opening ID travels on the wire to the object store.
                require(Counter(expected * (len(data)+1)) <= Counter(meta),
                        "data before complete metadata validation")
            data.append((key, start, stop))
        else:
            meta.append((key, start, stop))
    require(len(requests) == reads and Counter(meta) == Counter(expected * scans),
            "unexpected admission or meter totals")
    if cold:
        require(scans == 1 and len(data) >= 3 and requests[:len(meta)] == meta
                and data[0][1:] == (size-8, size)
                and data[1][1:] == (size-8-footer_size, size-8)
                and chunk[1] <= data[1][1],
                "missing cold trailer or footer")
        cursor = chunk[0]
        for _, start, stop in sorted(data[2:]):
            require(start == cursor, "overlap or gap in cold column")
            cursor = stop
        require(cursor == chunk[1], "incomplete or excessive column read")
    else:
        require(data == [(path, 0, 2048)] * scans, "wrong warm validation")
    return (len(meta), sum(b-a for _, a, b in meta), len(data), sum(b-a for _, a, b in data))


def measure(host, gate, layout, cases, scale, lengths):
    files = len(gate.file_sizes)
    prefix = f"/published-inventory/scale-{scale}a/"
    path = prefix + "data/000000.parquet"
    results = []
    first = 1
    with host.running() as child, host.meters.open() as log:
        for key, sql, want, scans in cases:
            if key == "restored":
                denied(host, child)
                require(not gate.take_requests(), "denied attempt reached origin")
            row = host.run(key, {"sql": sql, "sha": sha256(sql.encode()).hexdigest()}, 1800)
            require(route(row) == "native" and csv_rows(host.path / f"{key}.csv")[1]
                    == [[str(v) for v in want]], "incorrect selective result or route")
            event, = row["evidence"]
            check_sql(sql, event)
            samples = [json.loads(line) for line in log]
            check_runs(event, samples, list(range(first, first+scans)), drained((files, 1), 4, 3))
            validate_meters(samples, scans, first, len(lengths))
            requests = gate.take_requests()
            write_json(host.path / f"{key}-requests.json", requests)
            reads = sum(m["whole"] + m["ranges"] for m in samples)
            meta, meta_bytes, data, data_bytes = check_requests(
                requests, prefix, lengths, gate.file_sizes[path], gate.footer_sizes[path],
                gate.chunks[path],
                first, scans, reads)
            require(all(m["ranges"] - m["open_ranges"] == (data if first == 1 else 1)
                        for m in samples), "missing per-scan validation")
            results.append(dict(key=key, pin=layout["pin"], width=layout["width"],
                                manifests=layout["manifests"], list_sha256=layout["list_sha256"],
                                metadata_requests=meta, metadata_bytes=meta_bytes,
                                data_requests=data, data_bytes=data_bytes, csv=row["csv_sha"],
                                meters=samples, native=event))
            first += scans
    require(not gate.take_requests(), "late origin traffic")
    check_serial(host, results)
    return results


def run(root, out, binary, stock, scale):
    out = out.resolve()
    fresh(out)
    program = sha(binary)
    records = []
    with origin(root, out, scale, gate_type=RecordingGate) as gate:
        folder = out / f"layout-{scale}a"
        fixture, digest = freeze_fixture(folder / "fixture.json", out)
        layouts = fixture["layouts"]
        check_layouts(scale, fixture["files"], layouts)
        require(len(gate.file_sizes) == fixture["files"], "file count drift")
        cases = list(independent(root, fixture, scale))[2:]
        require([(k, n) for k, _, _, n in cases] == [("selective", 1), ("join", 2),
                                                    ("restored", 1)], "query drift")
        for layout in layouts:
            arm = out / f"pin-{layout['pin']}"
            fresh(arm)
            lengths = metadata_lengths(folder, fixture, layout)
            host = GarageServer(root, arm, binary, scale, stock, out, digest, layout,
                                True, True, scan_coverage=True)
            rows = measure(host, gate, layout, cases, scale, lengths)
            require(sha(binary) == program
                    and sha256(read_input(out / "fixture.json")).hexdigest() == digest,
                    "changed binary or publication")
            if records:
                for baseline, row in zip(records[:3], rows, strict=True):
                    require(all(baseline[k] == row[k] for k in
                                ("key", "csv", "data_requests", "data_bytes")),
                            "result or data traffic changed with metadata layout")
            records.extend(rows)
    require(not gate.take_requests() and gate.get_count == sum(
        r["metadata_requests"] + r["data_requests"] for r in records
    ), "unreported or rejected origin requests")
    write_json(out / "verified.json", dict(scale=scale, program=program, fixture_sha256=digest,
                                            tickets=fixture["digest"], results=records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "out", "binary", "stock"):
        parser.add_argument(name, type=Path)
    parser.add_argument("scale", type=int, choices=(1, 10))
    run(**vars(parser.parse_args()))
