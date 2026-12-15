"""Export redacted, complete statement receipts after offline verification."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pyarrow as pa
import pyarrow.parquet as parquet
from evidence import BINDING_OUTCOMES, COUNTERS, lines, sha, sql_corpus

from report import report, require, summary_status


def inventory(root, scale):
    # The local generator creates fresh tables and never rewrites a snapshot.
    # Physical counts include every Parquet file under each enrolled root.
    pins = json.loads((root / f"sf{scale}-bindings.json").read_bytes())
    digest = hashlib.sha256()
    totals = {
        "tables": len(pins),
        "files": 0,
        "rows": 0,
        "row_groups": 0,
        "parquet_bytes": 0,
    }
    for name, pin in sorted(pins.items()):
        path = Path(pin["root"]).resolve()
        require(
            path == (root / f"sf{scale}-iceberg" / name).resolve(),
            "unexpected published root",
        )
        uri = urlsplit(pin["metadata_uri"])
        metadata = Path(unquote(uri.path)).resolve()
        require(
            uri.scheme == "file"
            and not uri.netloc
            and metadata.is_relative_to(path)
            and sha(metadata) == pin["metadata_sha256"],
            "different local metadata",
        )
        files = rows = 0
        for f in sorted(path.rglob("*")):
            require(not f.is_symlink(), "unrecognized symbolic link")
            if not f.is_file():
                continue
            if f.suffix == ".parquet":
                footer = parquet.read_metadata(f)
                files += 1
                rows += footer.num_rows
                totals["row_groups"] += footer.num_row_groups
                totals["parquet_bytes"] += f.stat().st_size
            with f.open("rb") as stream:
                content = hashlib.file_digest(stream, "sha256").hexdigest()
            digest.update(
                json.dumps([name, str(f.relative_to(path)), content]).encode() + b"\n"
            )
        require(
            files == pin["files"] and rows == pin["rows"],
            "unexpected snapshot dimensions",
        )
        totals["files"] += files
        totals["rows"] += rows
    return {**totals, "content_sha256": digest.hexdigest()}


def rows_for_suite(records, suite, scale):
    items = [r for r in records if r["key"].startswith(suite + ".")]
    templates = sql_corpus.templates(suite)
    require(
        [r["key"] for r in items]
        == [f"{suite}.{i:03}" for i in range(1, len(templates) + 1)],
        "incomplete, duplicated or reordered suite",
    )
    result = []
    for item, (number, suffix) in zip(items, templates, strict=True):
        row = {"scale": scale, "key": item["key"], "template": f"{number}{suffix}"}
        for k in (
            "route",
            "result",
            "metadata",
            "seconds",
            "rows",
            *COUNTERS,
            "sql_sha256",
            "output_sha256",
        ):
            row[k] = item.get(k, "unverified" if k == "metadata" else "")
        for outcome in BINDING_OUTCOMES:
            row["filter_" + outcome] = item.get("filter_bindings", {}).get(outcome, "")
        for name in ("arrow", "postgres", "independent"):
            answer = item.get("references", {}).get(name, {})
            row[name] = answer.get("result", "")
            row[name + "_sha256"] = answer.get("digest", "")
        result.append(row)
    return result


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def floating_references(root, descriptions, records, suite):
    """Record the oracle precision separately from the native PGWire type."""
    wire = {d["key"]: d for d in descriptions}
    require(len(wire) == len(descriptions), "duplicate native description")
    observed = {r["key"]: r for r in records if r["key"].startswith(suite + ".")}
    queries = json.loads((root / "manifest.json").read_bytes())["queries"]
    numeric, unclassified = {}, []
    total = floating = without_pg = 0
    for q in queries:
        key = f"{suite}.{q['id']:03}"
        entry = observed.pop(key, None)
        require(key in wire and entry is not None, "missing comparison")
        desc = wire[key]
        require(
            q["sql_sha256"] == entry["sql_sha256"] == desc["sha"],
            "comparison SQL drift",
        )
        refs = entry.get("references", {})
        if entry.get("metadata") != "match" or "arrow" not in refs:
            unclassified.append(key)
            continue
        answer = root / q["answer"]
        require(sha(answer) == refs["arrow"]["digest"], "comparison answer changed")
        with pa.ipc.open_file(str(answer)) as reader:
            require(len(reader.schema) == len(desc["types"]), "wrong comparison width")
            for pos, (field, oid) in enumerate(
                zip(reader.schema, desc["types"], strict=True), 1
            ):
                total += 1
                if pa.types.is_floating(field.type):
                    floating += 1
                    if oid == 1700:
                        numeric.setdefault(key, []).append(pos)
                        if refs.get("postgres", {}).get("result") != "match":
                            without_pg += 1
    require(not observed, "incomplete comparison inventory")
    return {
        "suite": suite,
        "classified_fields": total,
        "floating_fields": floating,
        "numeric_with_float_reference": numeric,
        "numeric_without_postgres_match": without_pg,
        "unclassified": unclassified,
    }


def export(ds, tpch, binary, revision, dest, prefix, h_prefix):
    require(re.fullmatch("[0-9a-f]{40}", revision), "full source commit required")
    output = {
        "revision": revision,
        "binary_sha256": sha(binary),
        "reader": sql_corpus.READER,
        "notice": "Derived engineering workloads. Results cannot be compared with published TPC results.",
        "runs": [],
    }
    rows = []
    for scale in (1, 10):
        for fixture, suites, tag in [
            (ds, ("px99", "pg103"), prefix),
            (tpch, ("h22",), h_prefix or prefix),
        ]:
            run = fixture / f"{tag}{scale}"
            data = report(fixture, run, binary, scale, fixture / f"sf{scale}-reference")
            records = data.pop("records")
            require(data["binary_sha256"] == output["binary_sha256"], "binary changed")
            require(
                {r["key"].split(".")[0] for r in records} == set(suites),
                "unexpected suites",
            )
            if data["reference_binding"] == "live":
                data["arrow_comparisons"] = floating_references(
                    fixture / f"sf{scale}-reference",
                    lines(run / "native-schema.jsonl"),
                    records,
                    suites[0],
                )
            for suite in suites:
                rows.extend(rows_for_suite(records, suite, scale))
            output["runs"].append(
                {
                    **data,
                    "inventory": inventory(fixture, scale),
                    "strict": data["reference_binding"] == "live"
                    and summary_status(records),
                }
            )
    dest.mkdir(parents=True, exist_ok=False)
    write_csv(dest / "statements.csv", rows)
    output["statements_sha256"] = sha(dest / "statements.csv")
    with (dest / "summary.json").open("x") as f:
        json.dump(output, f, indent=2)
        f.write("\n")
    print(
        len(rows),
        "attempts exported",
        sum(run["strict"] for run in output["runs"]),
        "of 4 strict blocks",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ds", "tpch", "binary", "dest"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--prefix", default="native-sf")
    parser.add_argument("--h-prefix")
    export(**vars(parser.parse_args()))
