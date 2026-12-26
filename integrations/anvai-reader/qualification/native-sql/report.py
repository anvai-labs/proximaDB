"""Replay native PGWire evidence without submitting SQL to a database server."""

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

import duckdb
from evidence import (
    BINDING_OUTCOMES,
    COUNTERS,
    TOLERANCE,
    attempts_by_key,
    compare_pg,
    csv_rows,
    key,
    lines,
    route,
    same_json,
    sha,
    sql_corpus,
    workload,
)
from shared_bench import verify_query


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_context(root, scale, ctx, binary):
    require(ctx["scale"] == scale, "wrong scale")
    require(
        ctx["assignments"] == sha(root / f"sf{scale}-bindings.json"), "assignment drift"
    )
    require(ctx["program"] == sha(binary), "different server binary")


def validate_receipts(attempts, receipts):
    require(
        same_json([ev for row in attempts for ev in row["evidence"]], receipts),
        "host log differs from per-statement receipts",
    )


def plan_map(rows, cases):
    plans = {key(row): row for row in rows}
    require(
        len(rows) == len(plans) and plans.keys() == cases.keys(),
        "plan inventory mismatch",
    )
    for k, p in plans.items():
        require(p.get("sha", cases[k]["sha"]) == cases[k]["sha"], "plan SQL mismatch")
    return plans


def verify_live(output, expected, records):
    path = output / "live-checks.jsonl"
    require(sha(path) == expected, "altered live reference checks")
    require(same_json(lines(path), records), "live and replayed reference checks differ")


class References:
    def __init__(self, root, scale, arrow, *, legacy=False):
        self.scale = scale
        self.root = root
        self.arrow = arrow
        self.pins = json.loads((root / f"sf{scale}-bindings.json").read_bytes())
        manifest = json.loads((arrow / "manifest.json").read_bytes())
        require(manifest.get("sf", manifest.get("scale")) == scale, "wrong Arrow scale")
        require(manifest["duckdb"] == sql_corpus.DUCKDB, "wrong Arrow generator")
        self.queries = {r["id"]: r for r in manifest["queries"]}
        self.family = manifest["suite"]
        count = {"tpcds": 99, "tpch": 22}[self.family]
        require(
            len(manifest["queries"]) == count
            and set(self.queries) == set(range(1, count + 1)),
            "incomplete Arrow answers",
        )
        if not legacy:
            for row in self.queries.values():
                require(
                    row.get("answer_sha256") == sha(arrow / row["answer"]),
                    "missing or altered Arrow reference",
                )
        # Only result rows and order expressions are evaluated by DuckDB.
        self.connection = duckdb.connect(
            config={"enable_external_access": False, "threads": 1}
        )

    def arrow_answer(self, case, actual):
        require(sql_corpus.SETS[case["suite"]][0] == self.family, "wrong Arrow family")
        q = self.queries[case["id"]]
        require(q["sql_sha256"] == case["sha"], "wrong Arrow query")
        digest = sha(self.arrow / q["answer"])
        if "answer_sha256" in q:
            require(digest == q["answer_sha256"], "altered Arrow reference")
        ref = {
            "source": "DuckDB Arrow",
            "digest": digest,
            "prehashed": "answer_sha256" in q,
        }
        headers, rows = actual
        if len(rows) != q["answer_rows"]:
            return dict(ref, result="cardinality")
        values, _, order = verify_query(
            self.connection,
            self.arrow,
            q,
            {"columns": len(headers), "rows": rows},
            (TOLERANCE, TOLERANCE),
        )
        result = "match"
        if values:
            result = "values"
        elif order:
            result = "order_unverified" if "cannot verify" in order else "order"
        return dict(ref, result=result)

    def postgres(self, case, fields, actual):
        filename = f"q{case['id']:03}.json"
        path = self.root / f"pg19-sf{self.scale}" / filename
        result = {"source": "PostgreSQL 19"}
        if not path.exists():
            return dict(result, result="pending")
        for attempt in (0, 1):
            info = json.loads(path.read_bytes())
            require(
                info["id"] == case["id"]
                and info["suite"] == case["suite"]
                and info["sha"] == case["sha"]
                and info["scale"] == self.scale
                and info["reference"].startswith("PostgreSQL 19."),
                "wrong PostgreSQL reference",
            )
            if info["ok"]:
                break
            if "statement timeout" not in info.get("error", ""):
                return dict(result, result="reference_error")
            result["initial"] = "timeout"
            path = self.root / f"pg19-hash-sf{self.scale}" / filename
            if attempt or not path.exists():
                return dict(result, result="reference_timeout")
            result["source"] = "PostgreSQL 19 alternate plan"
        file = path.with_suffix(".csv")
        require(sha(file) == info["csv_sha"], "altered PostgreSQL reference")
        expected = csv_rows(file)
        require(
            len(expected[0]) == info["width"] and len(expected[1]) == info["rows"],
            "reference dimensions changed",
        )
        result["labels_equal"] = actual[0] == expected[0]
        result["digest"] = info["csv_sha"]
        return dict(
            result,
            result=compare_pg(case["sql"], fields, expected, actual, self.connection),
        )

    def supplementary(self, case, fields, actual):
        from derive_fee import CATALOG_SHA, FEE_SHA

        kinds = {
            FEE_SHA: ("fee", {"date_dim", "store", "store_returns", "customer"}),
            CATALOG_SHA: (
                "catalog",
                {"date_dim", "customer_address", "catalog_returns", "customer"},
            ),
        }
        if case["sha"] not in kinds:
            return None
        tag, tables = kinds[case["sha"]]
        path = self.root / "independent" / f"{tag}-sf{self.scale}.json"
        if not path.exists():
            return None
        info = json.loads(path.read_bytes())
        file = path.with_suffix(".csv")
        require(
            info["sha"] == case["sha"] and info["csv_sha"] == sha(file),
            "altered independent answer",
        )
        require(set(info["metadata"]) == tables, "incomplete independent inputs")
        for k, v in info["metadata"].items():
            require(
                self.pins[k]["metadata_sha256"] == v, "different independent snapshot"
            )
        return {
            "source": info["source"],
            "digest": info["csv_sha"],
            "result": compare_pg(
                case["sql"], fields, csv_rows(file), actual, self.connection
            ),
        }

    def check(self, case, plan, actual):
        refs = {}
        if case["suite"] in ("px99", "h22"):
            refs["arrow"] = self.arrow_answer(case, actual)
        if case["suite"] in ("pg103", "h22"):
            refs["postgres"] = self.postgres(case, plan["schema"], actual)
            if refs["postgres"]["result"] == "reference_timeout":
                extra = self.supplementary(case, plan["schema"], actual)
                if extra:
                    refs["independent"] = extra
        return refs


def descriptions(rows, cases):
    by_key = {r["key"]: r for r in rows}
    require(
        len(rows) == len(by_key) and by_key.keys() == cases.keys(),
        "description inventory",
    )
    for k, row in by_key.items():
        require(row["sha"] == cases[k]["sha"], "description SQL mismatch")
        if "error" not in row:
            require(
                row["names"]
                and len(row["names"]) == len(row["types"])
                and all(isinstance(x, str) for x in row["names"])
                and all(type(x) is int and x > 0 for x in row["types"]),
                "invalid RowDescription",
            )
    return by_key


def metadata_result(expected, observed, header):
    if expected is None or observed is None:
        return "unverified"
    if "error" in observed or "error" in expected:
        return "describe_error"
    if expected["types"] != observed["types"]:
        return "type"
    if expected["names"] != observed["names"]:
        return "label"
    return "match" if header == observed["names"] else "header"


def summary_status(rows):
    return bool(rows) and all(r["result"] == r["metadata"] == "match" for r in rows)


def check_sql(text, receipt):
    normalized = text.strip().rstrip(";").rstrip().encode()
    require(
        receipt.get("sql") == hashlib.sha256(normalized).hexdigest(),
        "native completion belongs to different SQL",
    )


def reference_result(evidence):
    require(bool(evidence), "absent reference")
    if "independent" in evidence:
        require(
            set(evidence) == {"postgres", "independent"}
            and evidence["postgres"]["result"] == "reference_timeout",
            "independent answer without the original PostgreSQL timeout",
        )
        return "independent_" + evidence["independent"]["result"]
    return next(
        (ref["result"] for ref in evidence.values() if ref["result"] != "match"),
        "match",
    )


def review(case, attempt, plan, output, refs, expected=None, observed=None, *,
           require_bindings=True):
    entry = {
        "key": key(case),
        "sql_sha256": case["sha"],
        "route": route(attempt, require_bindings=require_bindings),
        "seconds": round(attempt["s"], 6),
        "output_sha256": attempt["csv_sha"],
        "metadata": "unverified",
    }
    csv = output / (key(case) + ".csv")
    require(sha(csv) == attempt["csv_sha"], f"{key(case)} changed result bytes")
    if entry["route"] != "native":
        entry["result"] = entry["route"]
        return entry
    if expected is not None:
        check_sql(case["sql"], attempt["evidence"][0])
    actual = csv_rows(csv)
    entry["metadata"] = metadata_result(expected, observed, actual[0])
    require(
        len(actual[0]) == attempt["columns"] and len(actual[1]) == attempt["rows"],
        "statement dimensions changed",
    )
    entry["rows"] = len(actual[1])
    receipt = attempt["evidence"][0]["receipt"]
    entry.update({k: receipt[k] for k in COUNTERS})
    if "filter_bindings" in receipt:
        entry["filter_bindings"] = receipt["filter_bindings"]
    if "error" in plan or len(plan["schema"]) != len(actual[0]):
        entry["result"] = "plan_mismatch"
        return entry
    evidence = refs.check(case, plan, actual)
    entry["references"] = evidence
    entry["result"] = reference_result(evidence)
    return entry


def summarize(records):
    for suite in sorted({r["key"].split(".")[0] for r in records}):
        rows = [r for r in records if r["key"].startswith(suite + ".")]
        tally = {
            "suite": suite,
            "statements": len(rows),
            "routes": dict(collections.Counter(r["route"] for r in rows)),
            "results": dict(collections.Counter(r["result"] for r in rows)),
            "metadata": dict(collections.Counter(r["metadata"] for r in rows)),
            "seconds": round(sum(r["seconds"] for r in rows), 3),
            "rows": sum(r.get("rows", 0) for r in rows),
            "scans": sum(r.get("scans", 0) for r in rows),
            "hints": sum(r.get("hinted_scans", 0) for r in rows),
            "postgres_label_differences": sum(
                r.get("references", {}).get("postgres", {}).get("labels_equal") is False
                for r in rows
            ),
        }
        observed = [r["filter_bindings"] for r in rows if "filter_bindings" in r]
        if observed:
            require(all(r.get("route") != "native" or "filter_bindings" in r for r in rows),
                    "mixed receipt formats")
            tally["filter_bindings"] = {
                key: sum(b[key] for b in observed) for key in BINDING_OUTCOMES
            }
        yield tally


def report(root, output, binary, scale, arrow):
    cases = workload(root)
    ctx = json.loads((output / "context.json").read_bytes())
    check_context(root, scale, ctx, binary)
    attempts = lines(output / "attempts.jsonl")
    validate_receipts(attempts, lines(output / "receipts.jsonl"))
    by_key = attempts_by_key(attempts, cases)
    plans = plan_map(lines(output / "plan-record.jsonl"), cases)
    expected, observed = {}, {}
    sealed = ctx.get("format") in (3, 4)
    if ctx.get("format") == 2 or sealed:
        complete = json.loads((output / "complete.json").read_bytes())
        if sealed:
            require(
                sha(output / "context.json") == complete["context"], "altered context"
            )
            require(
                sha(arrow / "manifest.json") == ctx["arrow_manifest"],
                "different Arrow manifest",
            )
        else:
            require("live_checks" not in complete, "inconsistent evidence format")
        require(complete["count"] == len(cases), "incomplete run")
        for field, file in [
            ("descriptions", "native-schema"),
            ("receipts", "receipts"),
            ("plans", "plan-record"),
            ("attempts", "attempts"),
        ]:
            require(
                sha(output / (file + ".jsonl")) == complete[field], f"altered {field}"
            )
        require(
            sha(output / "stock-schema.jsonl") == ctx["stock_schema"],
            "altered stock metadata",
        )
        expected = descriptions(lines(output / "stock-schema.jsonl"), cases)
        observed = descriptions(lines(output / "native-schema.jsonl"), cases)
        require(
            all(p["sha"] == cases[k]["sha"] for k, p in plans.items()), "unbound plan"
        )
    else:
        require("format" not in ctx, "unrecognized evidence format")
    refs = References(root, scale, arrow, legacy=not sealed)
    try:
        records = [
            review(
                case,
                by_key[k],
                plans[k],
                output,
                refs,
                expected.get(k),
                observed.get(k),
                require_bindings=ctx.get("format") == 4,
            )
            for k, case in cases.items()
        ]
    finally:
        refs.connection.close()
    if sealed:
        verify_live(output, complete["live_checks"], records)
    return {
        "scale": scale,
        "reference_binding": "live" if sealed else "legacy_unverified",
        "live_checks_sha256": complete["live_checks"] if sealed else None,
        "arrow_manifest_sha256": ctx.get("arrow_manifest"),
        "binary_sha256": ctx["program"],
        "assignment_sha256": ctx["assignments"],
        "reader": sql_corpus.READER,
        "attempts_sha256": sha(output / "attempts.jsonl"),
        "receipts_sha256": sha(output / "receipts.jsonl"),
        "plan_sha256": sha(output / "plan-record.jsonl"),
        "summary": list(summarize(records)),
        "records": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("scale", choices=(1, 10), type=int)
    parser.add_argument("save", type=Path)
    parser.add_argument("--arrow", type=Path)
    args = parser.parse_args()
    out = report(
        args.fixture,
        args.run,
        args.binary,
        args.scale,
        args.arrow or args.fixture / f"sf{args.scale}-reference",
    )
    with args.save.open("x") as stream:
        json.dump(out, stream, indent=2)
        stream.write("\n")
    for row in out["summary"]:
        print(json.dumps(row))
    sys.exit(
        0
        if out["reference_binding"] == "live" and summary_status(out["records"])
        else 1
    )
