# SPDX-License-Identifier: Apache-2.0
"""Check paired evidence and print the underlying measurements. Python 3.11+."""

import csv
import gzip
import itertools
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
FILTERS = "uniform_01 uniform_1 uniform_10 uniform_50 contiguous_1 near_1 far_1".split()
ARMS = "exact sq8 sq8_128 ra256 ra1024 fp16 bounded_ids ideal_post256 ideal_post1024".split()
LAYOUTS = "source cell cell_tenant tenant tenant_cell bucket2_cell_tenant bucket4_cell_tenant bucket8_cell_tenant bucket16_cell_tenant".split()


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def read(name):
    path = ROOT / (name + ".csv")
    handle = path.open() if path.exists() else gzip.open(str(path) + ".gz", "rt")
    with handle:
        return list(csv.DictReader(handle))


def paired(name, fields, axes):
    rows = read(name)
    expected = set(itertools.product(*(map(str, axis) for axis in axes)))
    keys = {tuple(r[f] for f in fields.split()) for r in rows}
    require(
        keys == expected and len(keys) == len(rows),
        f"missing, unexpected or duplicate rows in {name}",
    )
    return rows


def routes():
    print("rank median us / recall@10 %", *ARMS)
    for basis in ("sift", "rotate"):
        grouped = defaultdict(list)
        by_query = {}
        for trial in (1, 2, 3):
            for r in paired(
                f"route-{basis}-{trial}",
                "query filter route",
                (range(32), FILTERS, ARMS),
            ):
                k = (r["query"], r["filter"], r["route"])
                require(r["view"] == basis and int(r["trial"]) == trial, k)
                identity = tuple(
                    v for c, v in r.items() if c not in ("rank_us", "position", "trial")
                )
                require(by_query.setdefault(k, identity) == identity, k)
                require(
                    0
                    <= int(r["hits"])
                    <= int(r["qualified_at_k"])
                    <= int(r["returned"])
                    <= 10,
                    k,
                )
                if k[2] in ("bounded_ids", "exact"):
                    require(int(r["hits"]) == 10, k)
                grouped[k[1:]].append(r)
        half = [
            int(r["hits"])
            for (name, arm), rows in grouped.items()
            if arm == "fp16"
            for r in rows
        ]
        require(
            (min(half) == 10) == (basis == "sift"),
            "expected original FP16 exact and rotated stress loss",
        )
        for key, rows in grouped.items():
            for pos in range(9):
                require(sum(int(r["position"]) == pos for r in rows) in (10, 11), key)
        for name in FILTERS:

            def pair(arm, name=name, grouped=grouped):
                g = grouped[name, arm]
                us = st.median(int(r["rank_us"]) for r in g)
                recall = st.mean(int(r["hits"]) for r in g) * 10
                return f"{us:g}/{recall:.3f}"

            print(basis, name, *(pair(arm) for arm in ARMS))
            g = grouped[name, "bounded_ids"]
            print(
                "  mean blocks, ranges, bytes, raw refinements",
                *(
                    round(st.mean(int(r[c]) for r in g), 3)
                    for c in ("blocks", "gets", "bytes", "proof_reads")
                ),
            )


def layouts():
    groups = defaultdict(list)
    quality = {}
    for row in paired(
        "layout",
        "layout scope q probes",
        (LAYOUTS, ("all", "tenant"), range(32), (8, 16, 32, 64, 128)),
    ):
        key = (row["scope"], row["q"], row["probes"])
        require(quality.setdefault(key, row["hits"]) == row["hits"], key)
        require(row["probes"] != "128" or float(row["hits"]) == 10, key)
        groups[row["layout"], row["scope"], row["probes"]].append(row)
    columns = "hits rows segments pages zone_segments zone_pages box_drop ball_drop either_drop".split()
    print("layout scope probes", *columns)
    for key, group in groups.items():
        print(*key, *(round(st.mean(float(r[c]) for r in group), 5) for c in columns))


def main():
    routes()
    layouts()
    methods = "dense hash binary btree binary_range btree_range".split()
    rows = paired("lookup", "method trial", (methods, range(1, 7)))
    for method in methods:
        print(
            method,
            st.median(float(r["ns_per_lookup"]) for r in rows if r["method"] == method),
            "ns",
        )
    pruning = read("prune")
    expected = {(4096, k) for k in (4, 32, 128, 129, 256)} | {(100, 92)}
    require(
        len(pruning) == len(expected)
        and {(int(r["terms"]), int(r["per_page"])) for r in pruning} == expected,
        "prune coverage",
    )
    for r in pruning:
        cols = "matching zone_kept stats_kept capped_kept compact_kept".split()
        require(
            int(r["pages"]) == 391 and int(r["matching"]) == 391 * int(r["per_page"]), r
        )
        for item, key in (("stats", "current"), ("capped", "160"), ("compact", "128")):
            retained = (
                int(r[item + "_kept"])
                if int(r[item + "_bytes"]) <= 65536
                else int(r["terms"]) * 391
            )
            require(int(r["pxcd_" + key]) == retained, r)
        require(
            all(int(r["matching"]) <= int(r[c]) <= int(r["zone_kept"]) for c in cols), r
        )
        print(
            r["terms"],
            r["per_page"],
            "pages per lookup",
            *(
                round(int(r[c]) / int(r["terms"]), 3)
                for c in cols + ["pxcd_current", "pxcd_160", "pxcd_128"]
            ),
        )
    codecs = "json_objects msgpack_objects json_arrays msgpack_arrays protobuf avro_ocf parquet parquet_delta indexed_delta packed_rows packed_columns".split()
    for r in paired("wire", "case encoding", (("regular", "irregular"), codecs)):
        require(
            int(r["entries"]) == 65536
            and int(r["zstd3_bytes"]) > 0
            and f'{int(r["raw_bytes"])/65536:.3f}' == r["raw_bytes_per_entry"],
            r,
        )
        print(r["case"], r["encoding"], r["raw_bytes_per_entry"], "B")
    widths = defaultdict(list)
    for t in (1, 2, 3):
        for row in paired(
            f"width-{t}", "rows query", ((1000000, 10000000), range(1, 17))
        ):
            require(
                row["dim"] == "1024"
                and row["k"] == {"1000000": "50", "10000000": "10"}[row["rows"]],
                row,
            )
            widths[row["rows"]].append(int(row["scan_us"]) / 1000)
    for n, values in widths.items():
        print(n, "scan ms p50/p95", st.median(values), sorted(values)[45])


if __name__ == "__main__":
    main()
