"""Export sanitized statement totals from local, already-qualified host logs."""
import csv
import hashlib
import json
import sys
from pathlib import Path

from verify import geometry, is_cold, metadata_reads, natural
from verify import CLIENTS, COLUMNS, COUNTERS, MODES, ROWS, audit, reconcile, require, size


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def check_openings(sf, query, detail, eof, meters):
    examined, pruned, files, selected = geometry(sf, query, 1)
    expected = len(meters) if files else 0
    for value in detail["filter_bindings"].values():
        natural(value)
    require(natural(detail["hinted_scans"]) == expected and detail["filter_bindings"] ==
            dict(bound=expected, declined=0, unreported=0), "filter mismatch")
    for item in eof:
        for value in item["groups"].values():
            natural(value)
        if item["filter"] is not None:
            require(item["filter"]["bound"] is True, "invalid bound flag")
            natural(item["filter"]["files_selected"])
            natural(item["filter"]["files_considered"])
        selection = dict(bound=True, files_considered=files, files_selected=selected) if files else None
        require(item == dict(filter=selection, groups=dict(examined=examined, pruned=pruned)),
                "per-opening coverage")
    admission = metadata_reads(sf, query)
    cold = is_cold(query)
    whole = admission - 2 if cold else 0
    for m in meters:
        for key in ("resolutions", "grants", "range_4xx", "open_whole", "open_ranges"):
            natural(m[key])
        require(m["ok"] is (query != "short") and m["resolutions"] == 1
                and m["grants"] >= 2 and m["range_4xx"] == 0
                and m["open_whole"] == m["whole"] == whole
                and m["ranges"] > m["open_ranges"] == admission - whole,
                "admission or completion")
        if not cold:
            require(m["ranges"] == admission + (selected or {1: 13, 10: 123}[sf]),
                    "per-opening validation")


def query_text(columns, query):
    c = "ss_ticket_number"
    fields = ("ss_sold_date_sk", "ss_item_sk", "ss_customer_sk",
              "ss_addr_sk", c, "ss_quantity") if columns == 6 else (c,)
    sums = ",".join(f"sum({name}) as s{i}" for i, name in enumerate(fields))
    predicate = f" from sales where {c} between 10 and 20"
    if query in ("filtered", "packed"):
        return f"select count(*) as n,{sums}" + predicate
    if query == "repeat":
        return f"select {sums}, count(*) as n" + predicate
    if columns == 6:
        return {
            "cold": f"select count(*) as n,{sums} from sales",
            "warm": f"select {sums},count(*) as n from sales",
            "short": f"select {','.join(fields)} from sales limit 1",
        }[query]
    return {
        "cold": (f"select count(*) as n, count({c}) as present, min({c}) as lo, "
                 f"max({c}) as hi, sum({c}) as total from sales"),
        "warm": f"select sum({c}) as total, count(*) as n from sales",
        "short": f"SELECT {c} FROM sales LIMIT 1",
        "selective": f"select count(*) as n, sum({c}) as total" + predicate,
        "join": (f"select count(*) as n from sales a join sales b on a.{c}=b.{c} "
                 f"where a.{c} between 10 and 20 and b.{c} between 10 and 20"),
        "restored": f"select count(*) as n from sales where {c} in (1,20,90)",
    }["cold" if query in CLIENTS else query]


def host_rows(path, sf, columns, mode, queries, overlap=0):
    meters = lines(path / "meters.jsonl")
    samples = [json.loads(line.removeprefix("IO_BYTES "))
               for line in (path / "server.err").read_text().splitlines()
               if line.startswith("IO_BYTES ")]
    receipts = lines(path / "receipts.jsonl")
    memory = lines(path / "mem.jsonl")
    require(len(meters) == len(samples) == len(queries) + queries.count("join"),
            "missing or extra reading")
    previous = {}
    attempts = set()
    first = 1
    end = 0
    for query, receipt, mem in zip(queries, receipts, memory, strict=True):
        require(query == mem["key"] and mem["start"] >= end, "unrelated timing")
        end = mem["end"]
        attempt = receipt["attempt_id"]
        require(attempt not in attempts and receipt["route"] == "native"
                and receipt["backend"] == "ProximaDB", "duplicate or foreign attempt")
        sql = query_text(columns, query)
        require(receipt["sql"] == hashlib.sha256(sql.encode()).hexdigest(), "SQL mismatch")
        attempts.add(attempt)
        detail = receipt["receipt"]
        runs = list(range(first, first + 1 + (query == "join")))
        first += len(runs)
        coverage = receipt["scan_coverage"]
        require(natural(detail["scans"]) == len(runs)
                and natural(detail["fields"]) == columns * len(runs)
                and sorted(natural(item["run"]) for item in coverage) == runs, "scan binding")
        require(all((item["eof"] is None) == (query == "short") for item in coverage),
                "unexpected completion")
        eof = [item["eof"] for item in coverage if item["eof"] is not None]
        filters = [e["filter"] for e in eof if e["filter"] is not None]
        related = [m for m in meters if m["attempt_id"] == attempt]
        check_openings(sf, query, detail, eof, related)
        current, admission = reconcile(attempt, runs, related,
                                       [x for x in samples if x["run"] in runs], previous)
        delta = {k: current[k] - previous.get(k, 0) for k in COUNTERS}
        delta["memory_bytes"] = current["memory_bytes"] - previous.get("memory_bytes", 0)
        previous = current
        require(current["disk_bytes"] == current["handle_bytes"] == 0,
                "unexpected delivery tier")
        result = (path / f"{query}.csv").read_bytes()
        require(result, "missing psql answer")
        if query == "repeat":
            original = (path / "packed.csv").read_text()
            before = list(csv.reader(original.splitlines()))
            after = list(csv.reader(result.decode().splitlines()))
            require(len(before) == 2 and after == [r[1:] + r[:1] for r in before],
                    "repeat differs from packed answer")
        yield dict(sf=sf, columns=columns, mode=mode, query=query, scans=len(runs),
                   eof=int(query != "short"), rows=detail["rows_read"],
                   gets=sum(m["whole"] + m["ranges"] for m in related),
                   admission_gets=sum(m["open_whole"] + m["open_ranges"] for m in related),
                   **delta, origin_bytes=size(delta), admission_bytes=admission,
                   arrow_bytes=detail["delivered_arrow_bytes"],
                   peak_reserved=detail["peak_reserved"], rss_kib=mem["rss"],
                   examined=sum(e["groups"]["examined"] for e in eof) if eof else None,
                   pruned=sum(e["groups"]["pruned"] for e in eof) if eof else None,
                   considered=sum(f["files_considered"] for f in filters) if filters else None,
                   selected=sum(f["files_selected"] for f in filters) if filters else None,
                   hwm_kib=mem["hwm"], elapsed_ns=mem["end"] - mem["start"],
                   overlap_ns=overlap, answer=hashlib.sha256(result).hexdigest())


def collect(folder, sf, columns, mode):
    main = ("cold", "warm")
    if columns == 1:
        main += ("selective", "join", "restored")
    serial = "full" if columns == 6 else "pin-1-inventory-1-ranges-1"
    yield from host_rows(folder / serial, sf, columns, mode, main)
    yield from host_rows(folder / "short", sf, columns, mode, ("short",))
    if columns == 1 and mode != "On":
        clocks = [lines(folder / q / "mem.jsonl")[0] for q in CLIENTS]
        overlap = min(c["end"] for c in clocks) - max(c["start"] for c in clocks)
        for q in CLIENTS:
            yield from host_rows(folder / q, sf, columns, mode, (q,), overlap)


if __name__ == "__main__":
    # Each input root contains one or more <mode>-<scale> directories.
    records = []
    for arg in sys.argv[1:]:
        root = Path(arg)
        for sf in ROWS:
            for mode in MODES:
                for width in (1, 6):
                    control = root / str(width) / f"{mode}-{sf}"
                    if (control / "packed").is_dir():
                        records.extend(host_rows(control / "packed", sf, width, mode,
                                                 ("packed", "repeat")))
                    arm = control / "filtered"
                    if arm.is_dir():
                        records.extend(host_rows(arm, sf, width, mode, ("filtered",)))
                folder = root / f"{mode}-{sf}"
                if folder.is_dir():
                    width = 6 if (folder / "full").is_dir() else 1
                    records.extend(collect(folder, sf, width, mode))
    audit(records)
    out = csv.DictWriter(sys.stdout, COLUMNS, lineterminator="\n")
    out.writeheader()
    out.writerows(sorted(records, key=lambda r: tuple(r[k] for k in COLUMNS[:4])))
