"""Recompute SF1 request accounting from half-open byte spans, offline."""

import csv
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path

ROOT = Path(__file__).parent / "receipts"


def rows(name):
    with (ROOT / name).open(newline="") as f:
        yield from csv.DictReader(f)


def merge(spans, end, gap=0):
    result = []
    for a, b in sorted(spans):
        b = min(b, end)
        if a >= b:
            continue
        if result and a <= result[-1][1] + gap:
            result[-1] = (result[-1][0], max(b, result[-1][1]))
        else:
            result.append((a, b))
    return result


def verify_ranges():
    plans = defaultdict(lambda: defaultdict(list))
    sizes = Counter()
    with (ROOT / "ranges.tsv").open(newline="") as f:
        for layout, enc, file, key, query, probe, phase, a, b in csv.reader(
            f, delimiter="\t"
        ):
            a, b = int(a), int(b)
            assert 0 <= a < b and phase in {"meta", "data"}

            # The footer includes the last byte in every recorded object.
            obj = layout, enc, file
            sizes[obj] = max(sizes[obj], b)
            plans[obj, key, query, probe][phase].append((a, b))
    assert len(sizes) == 44 and len(plans) == 528
    lengths = {row["file"]: int(row["bytes"]) for row in rows("inputs.csv")}
    assert lengths == {
        f"{layout}-{e}-{i}.parquet": n for (layout, e, i), n in sizes.items()
    }
    measured = {}
    for row in rows("garage.csv"):
        name = tuple(row[k] for k in ("layout", "dict", "key", "query", "mode"))
        assert name not in measured
        measured[name] = tuple(
            int(row[k]) for k in ("gets", "bytes", "index_gets", "data_gets")
        )
    assert len(measured) == 96
    for (layout, enc, key, query, mode), expected in measured.items():
        gap = {"group": 0, "pages": 0, "64KiB": 65536, "256KiB": 262144}[mode]
        probe = "false" if mode == "group" else "true"
        gets = total = indexes = reads = 0
        for i in range(11):
            obj = layout, enc, str(i)
            size = sizes[obj]
            start = size - 4096
            assert start > 0
            phases = plans[obj, key, query, probe]
            meta = merge(phases["meta"], start)
            data = merge(phases["data"], start, gap)
            spans = [(start, size)] + meta + data
            gets += len(spans)
            total += sum(b - a for a, b in spans)
            indexes += len(meta)
            reads += len(data)
        assert (gets, total, indexes, reads) == expected, (
            layout,
            enc,
            key,
            query,
            mode,
        )
    assert sum(item[0] for item in measured.values()) == 2189
    assert sum(item[1] for item in measured.values()) == 168202332


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions for this check")
    dense = list(rows("dense.csv"))
    assert len(dense) == 121
    for row in dense:
        miss = 1 - int(row["distinct"]) / int(row["span"])
        for k in (1, 4, 16, 64):
            assert isclose(miss**k, float(row[f"p{k}"]), rel_tol=1e-12)
    encoding = list(rows("encoding.csv"))
    assert len(encoding) == 253 and all(
        r["dictionary_only"] == "true" for r in encoding
    )
    verify_ranges()
    print("121 dictionaries and 96 replay plans agree with the recorded counts")
