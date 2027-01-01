#!/usr/bin/env python3
"""Guard: a collection name is resolved within a tenant, never system-wide.

TD-COLLNAME-1: a collection name is unique only within its owning tenant. A
lookup that resolves a name without a tenant cannot say which tenant's
collection it means: the system-wide scan picked the one holder (another
tenant's collection) and refused once two tenants held the name. PR-2 narrows
the internal lookup to ids and the default tenant and moves every request path
to `get_collection(identifier, Some(tenant))` / `resolve(Tenant(..), ..)`.

This guard keeps that true. It finds every production call (outside test files
and `#[cfg(test)]` items) of a resolver that can take a NAME without a tenant
and fails unless the call site is listed in ``ALLOWED`` below, with its exact
count per file and primitive. A new, unlisted call turns this guard red and
names what to do: resolve within the request tenant, or carry the id.

Guarded primitives (a lightweight line scan, not a Rust parser):

- ``get_collection_internal(`` — the internal lookup (ids, or a name in the
  default tenant only): background work and the explicit internal branch of a
  scoped resolver, never a request path.
- ``.collection_internal(``, and on a ``*collection_service`` receiver
  ``.collection(``, ``.update_collection(``, ``.delete_collection(``,
  ``.create_collection(``, ``.resolve_collection_id(``,
  ``.resolve_collection_name(``, ``.uuid(``, ``.native_index_config(``,
  ``.get_collection_stats(``, ``.update_stats(``,
  ``.update_collection_compression(`` — the ``CollectionService`` system-scope
  entries (a name two tenants hold is an error, one holder is picked).
- ``CollectionScope::System`` — the system scope itself; list every use.
- ``resolve_table_scoped(.., None)`` — a tenantless table resolution reads the
  default tenant's key.
- ``TableIdentifier::new(`` / ``TableIdentifier::parse(`` — a catalog key put
  together by hand. A name a request carried is resolved
  (``resolve_table_scoped``) or keyed by ``collection_keys::collection_key``; a
  listed call builds a key from levels that are already the catalog's own, or
  from a route that names the levels one by one.
- the vector-operations funnel, called from outside its own module
  (``src/services/operations/vectors/``): ``.get_or_load_collection(``,
  ``.resolve_collection_object_id(``, ``.get_engine_for_collection(``,
  ``.handle_vector_batch_proto_vec(``, ``.resolve_vector_read_context(`` and a
  ``.vector(`` whose first argument names a collection. Each resolves a NAME
  through the internal lookup, i.e. the default tenant's collection of that
  name: a caller that checked a request's name in the request tenant and then
  handed the raw name on reached the default tenant's same-named collection
  (PR #2728 review F1/F2/F5/F6). A listed call carries an id the caller
  resolved within the tenant (``collection_id_in_tenant`` /
  ``get_collection(id, Some(tenant))``), or is internal work on ids. Inside the
  funnel module these are its own plumbing and are not listed.

It is the pattern of ``check_provider_store_factory.py`` and the runtime
crate's anonymous-identity guard. Its limits: a call split across lines is seen
only when the primitive's name is on one line; a receiver renamed to something
that does not end in ``collection_service`` is outside what it can see; and
``--self-test`` proves the detector sees the spellings it claims to.

Exit status: 0 when clean; 1 otherwise.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

# The brace-aware lexer and the test-file predicate are the ones every source
# guard in this directory shares (precedent: check_risk_coverage.py imports
# from check_ci_lane_coverage.py); importing them keeps this file free of a
# second copy. The span detection below stays here: it also ends a span at a
# brace-less test-gated item (`#[cfg(test)] static X: T = ..;`), which would
# otherwise mark the rest of the file as test code.
from check_ownerless_create_guard import TEST_ATTR_RE, brace_depths, is_test_file

ROOT = Path(__file__).resolve().parents[1]
FUNNEL = "vector-ops funnel"
KEY = "catalog key built by hand"
SCAN_ROOTS = ("src", "crates", "apps")

#: ``(label, pattern)`` — a hit is a production line matching the pattern.
PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "get_collection_internal",
        re.compile(r"(?<!fn )\bget_collection_internal\s*\("),
    ),
    ("collection_internal", re.compile(r"(?<!fn )\.\s*collection_internal\s*\(")),
    (
        "collection_service.<system entry>",
        re.compile(
            r"\b(?:[A-Za-z_][A-Za-z0-9_]*_)?collection_servic(?:e|_svc)\s*\.\s*"
            r"(?:collection|collection_internal|update_collection|delete_collection|create_collection|"
            r"resolve_collection_id|resolve_collection_name|uuid|native_index_config|"
            r"get_collection_stats|update_stats|update_collection_compression)\s*\("
        ),
    ),
    (
        "CollectionScope::System",
        re.compile(r"CollectionScope::System\b|\bresolve\(\s*System\b"),
    ),
    (
        "resolve_table_scoped(.., None)",
        re.compile(r"\bresolve_table_scoped(_exact)?\s*\([^;]*,\s*None\s*\)"),
    ),
    (
        KEY,
        re.compile(r"\bTableIdentifier::(?:new|parse)\s*\("),
    ),
    (
        FUNNEL,
        re.compile(
            r"\.\s*(?:get_or_load_collection|resolve_collection_object_id|get_engine_for_collection|"
            r"handle_vector_batch_proto_vec|resolve_vector_read_context)\s*\("
            r"|\.\s*vector\s*\(\s*&?\s*(?:[A-Za-z_][A-Za-z0-9_]*\.)*"
            r"[A-Za-z_]*(?:collection|resolved)[A-Za-z0-9_]*\b"
        ),
    ),
]

#: The vector-operations funnel's own module: its internal plumbing is not
#: listed (every entry point of the module is what the funnel label guards).
FUNNEL_MODULE = "src/services/operations/vectors/"


@dataclass(frozen=True)
class Site:
    file: str
    label: str
    # Where the call is; informational (the allow-list keys on file and label).
    line: int = 0
    snippet: str = ""

    def key(self) -> tuple[str, str]:
        return (self.file, self.label)


#: ``(file, primitive, exact count, reason)``. The count is exact in both
#: directions: one more call is unlisted, one fewer leaves room for exactly
#: that (lower it), and a listed site that disappeared is stale.
ALLOWED: list[tuple[str, str, int, str]] = [
    # ── catalog keys built from the catalog's own levels ──
    (
        "crates/control/proximadb-catalog/src/glue.rs",
        KEY,
        1,
        "keys of the tables the external catalog lists in the levels asked for",
    ),
    (
        "crates/control/proximadb-catalog/src/iceberg_rest_service.rs",
        KEY,
        6,
        "the Iceberg REST routes name levels and table apart; scoped_namespace puts the tenant first",
    ),
    (
        "crates/control/proximadb-catalog/src/lib.rs",
        KEY,
        1,
        "the catalog's own listing helper over its levels",
    ),
    (
        "crates/control/proximadb-catalog/src/model_registry_service.rs",
        KEY,
        1,
        "the model registry's own system namespace",
    ),
    (
        "crates/control/proximadb-catalog/src/native.rs",
        KEY,
        5,
        "the native catalog's own entries",
    ),
    (
        "crates/control/proximadb-catalog/src/oltp.rs",
        KEY,
        1,
        "the OLTP catalog's own rows",
    ),
    (
        "crates/control/proximadb-catalog/src/polaris.rs",
        KEY,
        1,
        "keys of the tables the external catalog lists",
    ),
    (
        "crates/control/proximadb-catalog/src/sql_name.rs",
        KEY,
        1,
        "the one builder of a key from a parsed name",
    ),
    (
        "crates/control/proximadb-catalog/src/unity.rs",
        KEY,
        1,
        "keys of the tables the external catalog lists",
    ),
    (
        "src/network/rest/canonical/catalog.rs",
        KEY,
        3,
        "the catalog routes name levels and table apart",
    ),
    (
        "src/services/graph_collection.rs",
        KEY,
        2,
        "the graph collections' reserved namespace, from a validated tenant",
    ),
    (
        "src/services/system_catalog_state.rs",
        KEY,
        3,
        "the catalog state's own entries",
    ),
    # ── the internal lookup: background work and explicit internal branches ──
    (
        "crates/binding/proximadb-embedded/src/lib.rs",
        "get_collection_internal",
        1,
        "embedded flush resolves each WAL key (a collection id) to its metadata",
    ),
    (
        "crates/binding/proximadb-embedded/src/lib.rs",
        "collection_service.<system entry>",
        1,
        "embedded single-process library: create_collection_as_configured (behind "
        "create_collection and create_collection_with_index) takes the tenant-scoped "
        "create when a tenant is configured and the system create (unattributed, the "
        "default tenant's) only without one",
    ),
    (
        "src/services/collection/manager.rs",
        "CollectionScope::System",
        2,
        "the resolver itself: `collection()` is the system entry point and `resolve` matches "
        "on the scope; every caller of either is listed here",
    ),
    (
        "crates/binding/proximadb-embedded/src/lib.rs",
        "collection_service.<system entry>",
        1,
        "the embedded flush updates a collection's stats by the id the flush resolved",
    ),
    (
        "crates/binding/proximadb-embedded/src/lib.rs",
        "collection_service.<system entry>",
        1,
        "the embedded open replays the vector log before the first write and updates each "
        "replayed collection's stats by the id the replay resolved",
    ),
    (
        "src/core/search/search_interface.rs",
        "get_collection_internal",
        1,
        "explicit internal execution (resolution_tenant answered None); a request "
        "resolves within its tenant",
    ),
    (
        "src/query/facade/strategies/vector.rs",
        "get_collection_internal",
        1,
        "explicit internal execution (resolution_tenant answered None); a request "
        "resolves within its tenant",
    ),
    (
        "src/query/federated/execution/mod.rs",
        "get_collection_internal",
        2,
        "explicit internal execution (resolution_tenant answered None) on the vector "
        "ops leg and the store leg; a request resolves within its tenant",
    ),
    (
        "src/query/semantic_analysis/analyzer.rs",
        "get_collection_internal",
        1,
        "explicit internal execution (resolution_tenant answered None); a request "
        "resolves within its tenant",
    ),
    (
        "src/query/sql_frontend/lowering.rs",
        "get_collection_internal",
        1,
        "explicit internal execution (resolution_tenant answered None); a request "
        "resolves within its tenant",
    ),
    (
        "src/services/collection/manager.rs",
        "collection_internal",
        2,
        "the CollectionPort impl of get_collection_internal delegates to it, and "
        "native_index_config (called with AXIS's collection ids) reads through it",
    ),
    (
        "src/services/operations/vectors/legacy.rs",
        "get_collection_internal",
        1,
        "recorded_collection_size_internal: the boot-time owner backfill reads a "
        "recorded size for a default-tenant collection, by id or name",
    ),
    (
        "src/services/operations/vectors/resolver.rs",
        "get_collection_internal",
        2,
        "CollectionResolver is the internal funnel: get_or_load_collection (cache "
        "miss by id, or a name in the default tenant) and get_exact_collection (by "
        "object id); requests resolve in validate_tenant_collection_access first",
    ),
    # ── the system scope with an id ──
    (
        "src/index/axis/management/manager.rs",
        "collection_service.<system entry>",
        2,
        "AXIS reads a collection's index config and distance metric by the "
        "collection id its state is keyed by",
    ),
    (
        "src/storage/persistence/write_ahead_log/flush_coordinator.rs",
        "collection_service.<system entry>",
        1,
        "the flush fallback reads metadata by the WAL key, a collection id",
    ),
    # ── the vector-ops funnel from outside its module: every call carries an id ──
    (
        "src/database.rs",
        FUNNEL,
        1,
        "ProximaDB::force_flush_collection (test/ops helper, no tenant): an id, or a "
        "default-tenant name by contract; a named tenant's collection is flushed through "
        "force_flush_tenant_collection, which resolves in that tenant",
    ),
    (
        "src/network/arrow_ipc/service.rs",
        FUNNEL,
        1,
        "Flight get_vectors reads by the id get_collection_with_tenant_context resolved in "
        "the request tenant",
    ),
    (
        "src/services/bulk_load.rs",
        FUNNEL,
        1,
        "bulk-load fast path: the engine is looked up by the id collection_id_in_tenant "
        "resolved in the caller's tenant",
    ),
    (
        "src/services/fusion_service.rs",
        FUNNEL,
        1,
        "graph fusion's ABAC target is the id collection_id_in_tenant resolved in the request "
        "tenant (abac-policy builds)",
    ),
    (
        "src/storage/entity_store_legacy.rs",
        FUNNEL,
        1,
        "the v1 entity store writes embeddings into the collection it is given: its REST "
        "handlers pass the id require_collection resolved in the request tenant",
    ),
]


def cfg_test_line_spans(lines: list[str]) -> set[int]:
    """1-based line numbers inside test-gated items: `#[cfg(test)]`,
    `#[cfg(all(test, ..))]`, `#[test]` and `#[tokio::test]`, from the attribute
    to the matching close of the item that follows it."""
    starts, ends = brace_depths(lines)
    spans: set[int] = set()
    i = 0
    n = len(lines)
    while i < n:
        if TEST_ATTR_RE.search(lines[i]):
            outer = starts[i]
            # A brace-less item (`static X: T = ...;`, `use ..;`, `mod x;`)
            # ends at its own `;`; it must not swallow the rest of the file.
            k = i
            braceless = False
            while k < n and ends[k] <= outer:
                if k > i and lines[k].rstrip().endswith(";"):
                    braceless = True
                    break
                k += 1
            if braceless:
                spans.update(range(i + 1, k + 2))
                i = k + 1
                continue
            j = i
            while j < n and ends[j] <= outer:
                j += 1
            while j < n and ends[j] > outer:
                j += 1
            spans.update(range(i + 1, min(j, n - 1) + 2))
            i = j + 1
            continue
        i += 1
    return spans


def sites_in_text(rel: str, text: str) -> list[Site]:
    """Every guarded call in one file's production code.

    Patterns run over the whole text, so a call split across lines
    (`.collection_service\\n.update_stats(`) is seen; the line the match starts
    on decides whether it is a comment or test item.
    """
    lines = text.splitlines()
    test_lines = cfg_test_line_spans(lines)
    line_starts = [0]
    for line in lines:
        line_starts.append(line_starts[-1] + len(line) + 1)
    sites: list[Site] = []
    for label, pattern in PATTERNS:
        if label == FUNNEL and rel.startswith(FUNNEL_MODULE):
            continue
        for match in pattern.finditer(text):
            idx = max(
                (number for number, start in enumerate(line_starts, start=1) if start <= match.start()),
                default=1,
            )
            if idx in test_lines or lines[idx - 1].lstrip().startswith("//"):
                continue
            snippet = " ".join(match.group(0).split())
            sites.append(Site(rel, label, idx, snippet))
    return sites


def scan(root: Path = ROOT) -> list[Site]:
    sites: list[Site] = []
    for top in SCAN_ROOTS:
        base = root / top
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.rs")):
            rel = path.relative_to(root)
            if "target" in rel.parts or is_test_file(rel):
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            sites.extend(sites_in_text(rel.as_posix(), text))
    return sites


def problems(found: list[Site]) -> list[str]:
    counts: dict[tuple[str, str], int] = {}
    for site in found:
        counts[site.key()] = counts.get(site.key(), 0) + 1
    listed: dict[tuple[str, str], int] = {}
    for file, label, count, _reason in ALLOWED:
        listed[(file, label)] = listed.get((file, label), 0) + count
    out: list[str] = []
    for key in sorted(set(counts) | set(listed)):
        have, want = counts.get(key, 0), listed.get(key, 0)
        if have == want:
            continue
        file, label = key
        if want == 0:
            out.append(
                f"{file}: {label}: {have} unlisted call(s): resolve the collection "
                "within the request tenant (get_collection(id, Some(tenant)) / "
                "resolve(Tenant(t), id)) or carry the id, or list the call with a reason"
            )
        elif have < want:
            out.append(
                f"{file}: {label}: {have} call(s), {want} listed: lower the count, so an "
                "added call cannot hide"
            )
        else:
            out.append(
                f"{file}: {label}: {have} call(s), {want} listed: pass the request tenant "
                "instead, or list it with a reason"
            )
    return out


def self_test() -> int:
    """The detector must see every guarded spelling and none of the scoped ones."""
    scoped = [
        "let c = port.get_collection(name, Some(tenant)).await?;",
        "let c = svc.collection_for_tenant(name, Some(tenant)).await?;",
        "let c = svc.resolve(Tenant(tenant), name).await?;",
        "let c = s.get_collection_with_tenant_context(n, ctx).await?;",
        "async fn get_collection_internal(&self, id: &str) -> Result<Option<Collection>> {",
        "let c = catalog.resolve_table_scoped(name, Some(tenant)).await?;",
        "let c = self.resolve(Tenant(\"acme\"), name).await?;",
        "let k = collection_key(name, tenant);",
        "let r = reader.vector(file_path, id).await?;",
        "let r = self.inner_reader.vector(&sst_file, id).await;",
    ]
    unscoped = [
        "let k = TableIdentifier::parse(name);",
        "let k = proximadb_catalog::TableIdentifier::new(levels, name);",
        "let c = port.get_collection_internal(name).await?;",
        "let c = self.collection_internal(name).await?;",
        "let c = state.collection_service.collection(name).await?;",
        "let c = self.collection_service.update_stats(name, 1, 1).await?;",
        "let r = service.resolve(System, name).await?;",
        "use proximadb_tenant::CollectionScope::System;",
        "let c = catalog.resolve_table_scoped(name, None).await?;",
        "let r = self.vector_operations_service.vector(collection_id, id, true, true).await;",
        "let r = vops.vector(&resolved.id, id, true, true).await;",
        "let e = svc.get_engine_for_collection(&collection_id).await?;",
        "let c = self.vector.resolve_vector_read_context(&s, t, &collection).await;",
        "vs.handle_vector_batch_proto_vec(collection_id, records).await?;",
        "let id = vops.resolve_collection_object_id(collection).await?;",
        "let c = self.resolver.get_or_load_collection(name).await?;",
    ]
    failures: list[str] = []
    for line in scoped:
        if sites_in_text("x.rs", line):
            failures.append(f"scoped line flagged: {line}")
    for line in unscoped:
        if not sites_in_text("x.rs", line):
            failures.append(f"unscoped line missed: {line}")
    if sites_in_text("x.rs", "// port.get_collection_internal(name)"):
        failures.append("a comment line was flagged")
    if sites_in_text(
        "x.rs",
        "#[cfg(test)]\nmod t {\n    #[test]\n    fn a() {\n        x.get_collection_internal(n);\n    }\n}\n",
    ):
        failures.append("a #[cfg(test)] item was flagged")
    if failures:
        print("collection-name resolution guard SELF-TEST FAILED:")
        for failure in failures:
            print(f"  {failure}")
        return 1
    print(f"collection-name resolution guard: self-test OK ({len(PATTERNS)} primitives)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="check the detector against known spellings instead of scanning",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="also print every call the guard found (for tuning the allow-list)",
    )
    args = parser.parse_args()
    if args.self_test:
        return self_test()

    found = scan()
    if args.list:
        for site in sorted(found, key=lambda s: (s.file, s.line, s.label)):
            print(f"  {site.file}:{site.line}: {site.label}: {site.snippet}")
    issues = problems(found)
    print("Collection-name resolution guard (TD-COLLNAME-1)")
    print(
        f"scanned roots: {', '.join(SCAN_ROOTS)}; {len(found)} system-scope call(s) found, "
        f"{sum(count for _, _, count, _ in ALLOWED)} listed in {len(ALLOWED)} entries"
    )
    if issues:
        print("FAILED:")
        for issue in issues:
            print(f"  {issue}")
        return 1
    print("OK: every system-scope lookup is listed (a name only in the default tenant, or an id)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
