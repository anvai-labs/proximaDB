#!/usr/bin/env python3
# Copyright (C) 2025 ProximaDB
# SPDX-License-Identifier: Apache-2.0
"""
D&B / commercial-risk *credit & KYB copilot* — a ProximaDB commercial-risk vertical demo.

A commercial-credit analyst asks one question — "supplier firm-007 was flagged for elevated
risk, is the exposure concentrated?" — and the copilot answers by chaining **four modalities in
one engine** (no ETL between a metrics store, a vector DB, a graph DB, and a search index):

  1. **timeseries** — per-firm days-beyond-terms (payment-delinquency) streams; flag the distress bursts
  2. **vector**     — match the flagged firm's delinquency signature to a known risk *typology*
  3. **graph**      — trace the related-party (common-control) cluster to the UBO (Cypher multi-hop)
  4. **RAG**        — retrieve the credit-policy / KYB guidance with the recommended action

Every hop is a **real ProximaDB v2 API call** (printed with latency). Run it against a
ProximaDB built from the same code (timeseries + multi-hop Cypher):

    cargo build --release -p proximadb-server
    docker build -f Dockerfile.prebuilt -t proximadb:develop .
    docker run -d -p 5678:5678 proximadb:develop
    python generate_data.py && python copilot_live.py

Env: ``PROXIMADB_URL`` (default ``http://localhost:5678``). Pure stdlib (urllib).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Add demo root to path for the shared copilot harness (utils import)
demo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, demo_root)

from utils.copilot_harness import Harness  # noqa: E402

BASE = os.environ.get("PROXIMADB_URL", "http://localhost:5678").rstrip("/")
DATA = Path(os.environ.get("DATA", Path(__file__).parent / "data"))
EMB_DIM = 256
TYP_COLL = "cr_risk_typologies"
CASE_COLL = "cr_casenotes"
BUCKET_MS = 604_800_000  # 7-day buckets (days-beyond-terms is daily data over a year)
BURST_THRESHOLD = 150.0  # a single-window delinquency volume this large signals distress
SEVERITY_SCALE = 100.0   # normalises peak DBT-volume into the O(1..10) feature range
ALERT_FIRM = "firm-007"  # the supplier the risk model flagged

# Shared copilot plumbing (REST client, hash embedding, prop unwrap, dataset
# load, printer) bound to this vertical's constants; the hops below are unchanged.
_harness = Harness(base_url=BASE, data_dir=DATA, emb_dim=EMB_DIM,
                   analyst_label="🕵️  credit")
api = _harness.api
embed = _harness.embed
unwrap = _harness.unwrap
iso_ms = _harness.iso_ms
_load = _harness._load
say = _harness.say


def feature_vector(sums: list[float]) -> list[float]:
    """Scale-normalised shape of a delinquency burst — must match the typology vectors in
    generate_data.py. Scaling each dimension to O(1..10) lets cosine discriminate on burst
    *shape* (a sharp distress event vs a chronically-late payer) not raw day counts."""
    peak = max(sums)
    total = sum(sums) or 1e-6
    mean = total / len(sums)
    spread = sum(1 for s in sums if s > BURST_THRESHOLD) / len(sums)
    return [round(peak / SEVERITY_SCALE, 3), round(peak / (mean or 1e-6), 3),
            round(spread * 10.0, 3), round(peak / total * 10.0, 3)]


# ── setup (real ProximaDB writes) ───────────────────────────────────────────────
def load_typologies(typologies) -> None:
    recs = [{"id": t["id"], "vector": t["features"],
             "props": {"label": t["label"], "case_ref": t["case_ref"] or ""}}
            for t in typologies if t["label"] != "nominal"]
    api("POST", "/api/v2/collections", {"name": TYP_COLL, "dimension": 4, "distance_metric": "cosine"})
    r = api("POST", f"/api/v2/collections/{TYP_COLL}/records/batch", {"records": recs, "upsert": True},
            label="load risk-typology signatures")
    print(f"           ↳ {r.get('inserted_count', 0)} typologies")


def load_casenotes(cases) -> None:
    recs = [{"id": c["id"], "vector": embed(f"{c['typology']} {c['typology']} {c['text']}"),
             "props": {"typology": c["typology"], "resolution": c["resolution"]}}
            for c in cases]
    api("POST", "/api/v2/collections", {"name": CASE_COLL, "dimension": EMB_DIM, "distance_metric": "cosine"})
    r = api("POST", f"/api/v2/collections/{CASE_COLL}/records/batch", {"records": recs, "upsert": True},
            label="load credit-policy / KYB case notes")
    print(f"           ↳ {r.get('inserted_count', 0)} case notes")


def build_ownership_graph(firms) -> None:
    """Firms + holding/UBO entities + `linked` (common-control) edges as a ProximaDB graph."""
    api("POST", "/api/v2/graphs", {"graph_id": "cr"})
    for n in firms["nodes"]:
        api("POST", "/api/v2/graphs/cr/nodes",
            {"node": {"id": n["id"], "labels": ["Firm"], "properties": {"kind": n["kind"]}}})
    for e in firms["edges"]:
        api("POST", "/api/v2/graphs/cr/edges",
            {"edge": {"id": f"{e['from']}->{e['to']}", "from_node_id": e["from"],
                      "to_node_id": e["to"], "edge_type": "linked", "weight": 1.0}})
    print(f"     [graph] built ownership graph: {len(firms['nodes'])} firms/entities (live)")


# ── analysis hops (all live ProximaDB calls) ────────────────────────────────────
def timeseries_scan(ts_firms) -> list[dict]:
    """Ingest each firm's days-beyond-terms stream into ProximaDB time-series, then aggregate SUM
    per 7-day bucket to flag delinquency bursts. Real /api/v2/timeseries/*."""
    print(f"     [timeseries] ingesting {len(ts_firms)} delinquency streams + aggregating (live API)…")
    flagged = []
    for acc in ts_firms:
        pts = acc["points"]
        if len(pts) < 3:
            continue
        coll = "ts_" + acc["firm"].replace("-", "_")
        api("POST", "/api/v2/timeseries/collections", {"name": coll})
        api("POST", f"/api/v2/timeseries/collections/{coll}/ingest",
            {"points": [{"timestamp": iso_ms(p["ts"]), "values": {"dbt": p["dbt"]}} for p in pts]})
        res = api("POST", f"/api/v2/timeseries/collections/{coll}/aggregate",
                  {"start_time": iso_ms(pts[0]["ts"]) - 1, "end_time": iso_ms(pts[-1]["ts"]) + 1,
                   "aggregation": "sum", "bucket_ms": BUCKET_MS})
        sums = [b["values"]["dbt"] for b in res.get("buckets", []) if "dbt" in b.get("values", {})]
        if not sums:
            continue
        peak = max(sums)
        if peak > BURST_THRESHOLD:
            flagged.append({"firm": acc["firm"], "peak": round(peak, 1),
                            "features": feature_vector(sums)})
    return sorted(flagged, key=lambda f: f["peak"], reverse=True)


def trace_cluster(firm) -> list[str]:
    """Trace the related-party cluster downstream of a firm via a live Cypher multi-hop query."""
    q = f"MATCH (a:Firm {{id:'{firm}'}})-[:linked*1..4]->(x:Firm) RETURN x"
    res = api("POST", "/api/v2/graphs/cr/query", {"query": q, "language": "cypher"},
              label=f"Cypher trace related-party cluster from {firm}")
    rows = res.get("data", {}).get("rows", [])
    return [r.get("node_id") or r.get("id") for r in rows]


def main() -> None:
    if not DATA.exists():
        raise SystemExit("dataset missing — run `python generate_data.py` first")
    firms = _load("firms.json")
    ts_firms = _load("dbt.json")
    typologies = _load("typologies.json")
    cases = _load("casenotes.json")

    print("=" * 78)
    print(f"  ProximaDB commercial-risk copilot — LIVE against {BASE}")
    print("  one engine · timeseries + vector + graph + RAG")
    print("=" * 78)
    caps = api("GET", "/api/v2/_meta/capabilities")
    print(f"  engine features: {', '.join(caps.get('features', [])[-4:])}\n")

    print("── setup (real ProximaDB writes across all four modalities) ──")
    load_typologies(typologies)
    load_casenotes(cases)
    build_ownership_graph(firms)

    print("\n── copilot ──")
    say("analyst", f"Supplier {ALERT_FIRM} was flagged for elevated credit risk. Is the exposure concentrated?")

    flagged = timeseries_scan(ts_firms)
    say("copilot", f"[timeseries] scanned {len(ts_firms)} delinquency streams via ProximaDB — "
                   f"{len(flagged)} with distress bursts: " + ", ".join(f["firm"] for f in flagged))

    target = next((f for f in flagged if f["firm"] == ALERT_FIRM), flagged[0] if flagged else None)
    for f in ([target] if target else []):
        firm = f["firm"]
        # VECTOR — match delinquency signature to a risk typology
        res = api("POST", f"/api/v2/collections/{TYP_COLL}/search",
                  {"vector": f["features"], "top_k": 1}, label=f"match {firm} to risk typology")
        hits = res.get("results", [])
        typ = unwrap(hits[0]["props"].get("label", "?")) if hits else "?"
        say("copilot", f"[vector] {firm} delinquency signature → **{typ}** (score {hits[0]['score']:.3f}, live ANN)")

        # GRAPH — trace the related-party cluster to the UBO (multi-hop Cypher)
        cluster = trace_cluster(firm)
        ubo = next((n for n in cluster if n.startswith("ubo-")), cluster[-1] if cluster else "?")
        say("copilot", f"[graph] related-party cluster of {firm} → {' → '.join(cluster) if cluster else 'none'}  "
                       f"(exposure concentrated behind **{ubo}**)")

        # RAG — retrieve the matching credit-policy note + resolution
        res = api("POST", f"/api/v2/collections/{CASE_COLL}/search",
                  {"vector": embed(f"{typ} {typ} {typ}"), "top_k": 1}, label="retrieve credit-policy note (RAG)")
        rhits = res.get("results", [])
        if rhits:
            p = rhits[0]["props"]
            say("copilot", f"[RAG] {rhits[0]['id']} → {unwrap(p.get('resolution', ''))}")

    print("\n" + "-" * 78)
    print("Every [API] line is a real ProximaDB call. In production this runs behind the")
    print("governed MCP control plane — metered/entitlement-checked/PII-redacted per tenant.")


if __name__ == "__main__":
    main()
