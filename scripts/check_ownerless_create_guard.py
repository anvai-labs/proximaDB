#!/usr/bin/env python3
"""Guard: every path that creates a collection or a catalog row is classified.

TD-METERDIR-1 step 14 (owner's answer of 2026-11-28): on a multi-tenant server a
collection created with no tenant is refused, because an unowned collection
belongs to the default tenant: only the default tenant can read it, and its
storage and requests are billed to nobody.

The acceptance criterion says "the test enumerates the paths". A list in a test,
or a registry that callers must join, cannot see a creation path nobody added to
it. This guard is the enumeration: it finds every production call to a
primitive that creates a collection or a catalog row and fails unless that call
site is classified below. A new path that reaches a primitive without a
classification turns this guard red and names what to add.

It is a lightweight source scan in the spirit of ``check_tenant_path_guard.py``
(the same test-file and ``#[cfg(test)]`` span technique), not a Rust parser: a
creation that avoids the primitives listed in ``PRIMITIVES`` is outside what it
can see. The primitives are the ``Catalog`` row writers (``create_table`` and
``replace_table``, which creates a row when none exists, ``create_namespace``
and its tenant-aware form, and ``create_index``), the collection service's
creation entries, and the document service's collection writers.

A call site is classified by key: the primitive, the file, the enclosing
function and the receiver. That is the guard's limit. A second call with the
same key inside a function already listed passes without review, so a new
creation that reuses a listed function and receiver is not seen. The review of
PR #2600 showed it: a second ``catalog.create_table`` in
``DdlService::create_table`` raised the site count and nothing else.

Exit status: 0 when every call site is classified and no classification is
stale; 1 otherwise.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN_ROOTS = ("src", "crates", "apps")

# ---------------------------------------------------------------------------
# Classes. A creation path has exactly one; do not add others without the
# owner's decision (TD-METERDIR-1 step 14).
# ---------------------------------------------------------------------------
CLASSES: dict[str, str] = {
    "stamped": (
        "the request tenant is recorded as the owner of the collection "
        "(CollectionService::create_collection_for_request or get_or_create_by_name)"
    ),
    "structural": (
        "the tenant is the catalog namespace and no owner is written; a request "
        "that learned no tenant is refused on a multi-tenant server"
    ),
    "system": (
        "the server itself creates it at boot, or an operator-authenticated "
        "request creates it and its authenticated identity is recorded"
    ),
    "single-tenant-only": (
        "the path exists only where no server tenant mode is resolved (the "
        "embedded binding, an in-process tool)"
    ),
}

# Primitive method -> regex that matches a call to it. The catalog crate's own
# backends IMPLEMENT these methods; only its caller-side services are
# scanned (see CATALOG_BACKEND_PREFIX).
PRIMITIVES: dict[str, re.Pattern[str]] = {
    "Catalog::create_table": re.compile(r"\.\s*create_table\s*\("),
    "Catalog::create_namespace": re.compile(r"\.\s*create_namespace\s*\("),
    "Catalog::create_namespace_for_tenant": re.compile(
        r"\.\s*create_namespace_for_tenant\s*\("
    ),
    "Catalog::publish_projection": re.compile(r"\.\s*publish_projection\s*\("),
    "Catalog::replace_table": re.compile(r"\.\s*replace_table\s*\("),
    "Catalog::create_index": re.compile(r"\.\s*create_index\s*\("),
    "CollectionService::create_collection": re.compile(r"\.\s*create_collection\s*\("),
    "CollectionService::create_collection_with_tenant_context": re.compile(
        r"\.\s*create_collection_with_tenant_context\s*\("
    ),
    "CollectionService::create_collection_for_request": re.compile(
        r"\.\s*create_collection_for_request\s*\("
    ),
    "CollectionService::create_collection_inner": re.compile(
        r"\.\s*create_collection_inner\s*\("
    ),
    "CollectionService::get_or_create_by_name": re.compile(r"\.\s*get_or_create_by_name\s*\("),
    "CollectionService::upsert_collection_catalog_asset": re.compile(
        r"\.\s*upsert_collection_catalog_asset\s*\("
    ),
    "CollectionService::write_collection_catalog_asset": re.compile(
        r"\.\s*write_collection_catalog_asset\s*\("
    ),
    "DocumentService::ensure_or_create_collection": re.compile(
        r"\.\s*ensure_or_create_collection\s*\("
    ),
    "RecordRoutePort::ensure_collection": re.compile(r"\.\s*ensure_collection\s*\("),
}

CATALOG_BACKEND_PREFIX = "crates/control/proximadb-catalog/src/"
# Services that live in the catalog crate but CALL the primitives.
CATALOG_CRATE_SERVICES = {
    "crates/control/proximadb-catalog/src/collection_keys.rs",
    "crates/control/proximadb-catalog/src/iceberg_rest_service.rs",
    "crates/control/proximadb-catalog/src/model_registry_service.rs",
}

# ---------------------------------------------------------------------------
# The enumeration. Key: (primitive, path, enclosing fn, receiver chain head).
# Value: (class, note).
# ---------------------------------------------------------------------------
CLASSIFIED: dict[tuple[str, str, str, str], tuple[str, str]] = {
    (
        'Catalog::create_namespace_for_tenant',
        'src/services/graph_collection.rs',
        'persist_graph_to_catalog_inner',
        'catalog',
    ): (
        'structural',
        'graph collection descriptor namespace partitioned by tenant ([tenant, "__graph_collections"] or ["__graph_collections"])',
    ),
    (
        'Catalog::replace_table',
        'src/services/graph_collection.rs',
        'persist_graph_to_catalog_inner',
        'catalog',
    ): (
        'structural',
        'graph collection descriptor stored in tenant-partitioned internal __graph_collections namespace (ADR-098 L0)',
    ),
    (
        'Catalog::create_namespace',
        'src/services/graph_collection.rs',
        'stamp_legacy_migration_complete',
        'catalog',
    ): (
        'system',
        'internal __graph_collections root namespace carrying one-time legacy JSON migration-complete marker',
    ),
    # --- `replace_table` creates a row when none exists; `create_index` is the
    # --- catalog's index writer. In scope since the review of #2600. ---
    (
        'Catalog::create_table',
        'src/services/collection/manager.rs',
        'write_collection_catalog_asset',
        'catalog',
    ): ('stamped', "fresh collection row with the creating tenant's owner and tags"),
    (
        'Catalog::replace_table',
        'src/services/collection/manager.rs',
        'replace_collection_schema',
        'catalog',
    ): ('stamped', "an update, DDL adoption or owner backfill on an existing tenant-keyed row"),
    (
        'Catalog::replace_table',
        'src/services/collection/manager.rs',
        'set_collection_schema_columns',
        'catalog',
    ): ('stamped', "rewrites an existing collection's row with its schema columns; bails unless the row exists; creates none"),
    (
        'Catalog::replace_table',
        'src/services/external_collection/service.rs',
        'set_projection_state',
        'catalog',
    ): ('structural', "rewrites an existing external collection's row; bails unless the row exists; creates none"),
    (
        'Catalog::publish_projection',
        'src/services/snapshot/coordinator.rs',
        'upsert_projection',
        'catalog',
    ): ('structural', "rewrites an existing row's projection state; bails unless the row exists; creates none"),
    (
        'Catalog::create_index',
        'src/services/ddl/mod.rs',
        'execute_scoped',
        'self',
    ): ('structural', "DDL dispatch into the service's own create_index (CREATE INDEX)"),
    (
        'Catalog::create_index',
        'src/services/ddl/mod.rs',
        'create_index',
        'catalog',
    ): ('structural', "CREATE INDEX on an existing table: the index takes the table's tenant scope"),
    (
        'Catalog::create_index',
        'src/services/ddl/mod.rs',
        'create_collection',
        'catalog',
    ): ('structural', 'the automatic index of SQL CREATE COLLECTION: the tenant is the namespace'),
    (
        'Catalog::create_index',
        'src/services/operations/catalog_bulk_write.rs',
        'prepare_bulk_write',
        'catalog',
    ): ('structural', 'the automatic index of a bulk-write auto-created table: the tenant is the namespace'),
    (
        'CollectionService::get_or_create_by_name',
        'src/api_handlers/record_ops_service.rs',
        'ensure_collection',
        'self.collection_service',
    ): ('stamped', "document route: a named tenant is recorded as owner; a bare key is the default tenant's (no owner); unresolved is refused on a multi-tenant server"),
    (
        'CollectionService::create_collection_with_tenant_context',
        'src/network/arrow_ipc/service.rs',
        'do_action',
        'self.collection_service',
    ): ('stamped', "Arrow Flight create_collection action: the request's tenant context"),
    (
        'CollectionService::create_collection',
        'src/network/postgres/protocol.rs',
        'create_vector_collection',
        'self.collection_port',
    ): ('stamped', "legacy pgwire USING VECTOR: the session's tenant"),
    (
        'CollectionService::create_collection',
        'src/network/postgres/protocol.rs',
        'ensure_relational_backing_collection',
        'self.collection_port',
    ): ('stamped', "backing collection of a parsed pgwire CREATE TABLE: the session's tenant; an adopted DDL row receives it as owner"),
    (
        'CollectionService::create_collection',
        'src/network/postgres/protocol.rs',
        'create_document_collection',
        'document_service',
    ): ('stamped', "legacy pgwire USING DOCUMENT: the session's tenant scopes the document-collection key"),
    (
        'CollectionService::create_collection',
        'src/network/postgres/protocol.rs',
        'create_document_collection',
        'self.collection_port',
    ): ('stamped', "the doc_ vector shim of the same statement: the session's tenant"),
    (
        'CollectionService::create_collection_for_request',
        'src/services/collection/manager.rs',
        'create_collection',
        'self',
    ): ('stamped', "the inherent entry (no request tenant: unresolved) and the CollectionPort impl (the request's tenant)"),
    (
        'CollectionService::create_collection_for_request',
        'src/services/collection/manager.rs',
        'get_or_create_by_name',
        'self',
    ): ('stamped', 'records the named request tenant as owner'),
    (
        'CollectionService::create_collection_inner',
        'src/services/collection/manager.rs',
        'create_collection_for_request',
        'self',
    ): ('stamped', 'the refusal and the stamping, with the context loaded for the request tenant'),
    (
        'CollectionService::create_collection_inner',
        'src/services/collection/manager.rs',
        'create_collection_with_tenant_context',
        'self',
    ): ('stamped', "the refusal and the stamping, with the caller's tenant context passed through unchanged"),
    (
        'CollectionService::upsert_collection_catalog_asset',
        'src/services/collection/manager.rs',
        'create_collection_inner',
        'self',
    ): ('stamped', "writes the new collection's row with its owner"),
    (
        'CollectionService::upsert_collection_catalog_asset',
        'src/services/collection/manager.rs',
        'update_stats',
        'self',
    ): ('stamped', "rewrites an existing collection's row; its recorded owner is carried over, never changed"),
    (
        'CollectionService::write_collection_catalog_asset',
        'src/services/collection/manager.rs',
        'upsert_collection_catalog_asset',
        'self',
    ): ('stamped', "carries the validated collection owner into the catalog writer"),
    (
        'CollectionService::write_collection_catalog_asset',
        'src/services/collection/manager.rs',
        'update_resolved_collection',
        'self',
    ): ('stamped', "rewrites an existing collection's row; its recorded owner is carried over, never changed"),
    (
        'CollectionService::upsert_collection_catalog_asset',
        'src/services/collection/manager.rs',
        'update_collection_compression',
        'self',
    ): ('stamped', "rewrites an existing collection's row; its recorded owner is carried over, never changed"),
    (
        'Catalog::create_namespace_for_tenant',
        'crates/control/proximadb-catalog/src/collection_keys.rs',
        'move_collection_entry_with_schema',
        'catalog',
    ): ('stamped', "the destination namespace records the tenant from the validated collection key"),
    (
        'Catalog::create_namespace_for_tenant',
        'src/services/collection/manager.rs',
        'write_collection_catalog_asset',
        'catalog',
    ): ('stamped', "the collection's namespace records the creating tenant"),
    (
        'Catalog::create_namespace_for_tenant',
        'src/services/collection/manager.rs',
        'provision_tenant_system_catalog',
        'catalog',
    ): ('stamped', "a tenant's own system-catalog skeleton"),
    (
        'RecordRoutePort::ensure_collection',
        'src/storage/document/service.rs',
        'create_collection',
        'route',
    ): ('stamped', "the scoped key's tenant: a named tenant is stamped, a bare key is the default tenant's"),
    (
        'CollectionService::create_collection',
        'src/storage/document/service.rs',
        'ensure_or_create_collection',
        'self',
    ): ('stamped', 'first write under a tenant-scoped key funnels into the document create'),
    (
        'DocumentService::ensure_or_create_collection',
        'src/storage/document/service.rs',
        'insert_document_record',
        'self',
    ): ('stamped', 'first write under a tenant-scoped key'),
    (
        'CollectionService::create_collection',
        'src/storage/document/service.rs',
        'create_document_collection',
        'self',
    ): ('stamped', 'DocumentPort: the REST handler scoped the name to the request tenant'),
    (
        'CollectionService::create_collection',
        'src/storage/document/service.rs',
        'create_collection',
        'self',
    ): ('stamped', 'DocumentPort impl of the trait method'),
    (
        'DocumentService::ensure_or_create_collection',
        'src/services/mlflow_run_store.rs',
        'ensure',
        'self.document',
    ): ('stamped', "the run store's key is scoped to its tenant (SubstrateRunStore::for_tenant)"),
    (
        'CollectionService::create_collection',
        'crates/platform/proximadb-api/src/rest/canonical/document.rs',
        'create_collection',
        'state.document_port',
    ): ('stamped', 'REST /api/v2/document-collections: the handler scopes the name to the request tenant'),
    (
        'CollectionService::create_collection',
        'crates/platform/proximadb-runtime/src/handlers.rs',
        'handle_collection_operation_for_tenant',
        'self.collection',
    ): ('stamped', 'the unified handler: REST v2 create, gRPC v2 CreateCollection and document auto-create; passes the request tenant'),
    (
        'Catalog::create_table',
        'src/network/rest/canonical/iceberg_rest_catalog.rs',
        'create_table',
        'state.service',
    ): ('structural', 'Iceberg REST handler into IcebergRestService, which refuses an unresolved tenant'),
    (
        'Catalog::create_namespace',
        'src/network/rest/canonical/iceberg_rest_catalog.rs',
        'create_namespace',
        'state.service',
    ): ('structural', 'Iceberg REST handler into IcebergRestService, which refuses an unresolved tenant'),
    (
        'Catalog::create_namespace_for_tenant',
        'crates/control/proximadb-catalog/src/iceberg_rest_service.rs',
        'create_namespace',
        'catalog',
    ): ('structural', 'Iceberg REST namespace: refused for an unresolved tenant, then scoped to the tenant'),
    (
        'Catalog::create_table',
        'crates/control/proximadb-catalog/src/iceberg_rest_service.rs',
        'create_table',
        'catalog',
    ): ('structural', 'Iceberg REST createTable: refused for an unresolved tenant, then scoped to the tenant'),
    (
        'Catalog::create_namespace_for_tenant',
        'crates/control/proximadb-catalog/src/model_registry_service.rs',
        'ensure_namespace',
        'catalog',
    ): ('structural', 'model registry: the tenant names the namespace; a blank tenant is refused on every server (registry_identifier)'),
    (
        'Catalog::create_table',
        'crates/control/proximadb-catalog/src/model_registry_service.rs',
        'create_registry',
        'catalog',
    ): ('structural', 'model registry: the tenant names the namespace; a blank tenant is refused on every server (registry_identifier)'),
    (
        'Catalog::create_table',
        'src/services/ddl/mod.rs',
        'execute_scoped',
        'self',
    ): ('structural', "DDL dispatch into the service's own create_table, which refuses an unresolved tenant"),
    (
        'Catalog::create_namespace',
        'src/services/ddl/mod.rs',
        'execute_scoped',
        'self',
    ): ('structural', "DDL dispatch into the service's own create_namespace, which refuses an unresolved tenant"),
    (
        'CollectionService::create_collection',
        'src/services/ddl/mod.rs',
        'execute_scoped',
        'self',
    ): ('structural', "DDL dispatch into the service's own create_collection (SQL CREATE COLLECTION), which refuses an unresolved tenant"),
    (
        'Catalog::create_namespace_for_tenant',
        'src/services/ddl/mod.rs',
        'create_table',
        'catalog',
    ): ('structural', 'SQL CREATE TABLE: the tenant is the namespace'),
    (
        'Catalog::create_table',
        'src/services/ddl/mod.rs',
        'create_table',
        'catalog',
    ): ('structural', 'SQL CREATE TABLE: the tenant is the namespace; no owner is written'),
    (
        'Catalog::create_namespace_for_tenant',
        'src/services/ddl/mod.rs',
        'create_namespace',
        'catalog',
    ): ('structural', 'SQL CREATE NAMESPACE: the tenant is recorded on the namespace'),
    (
        'Catalog::create_namespace',
        'src/services/ddl/mod.rs',
        'create_namespace',
        'catalog',
    ): ('structural', 'SQL CREATE NAMESPACE on a single-tenant server only: an unresolved tenant is refused before this'),
    (
        'Catalog::create_namespace_for_tenant',
        'src/services/ddl/mod.rs',
        'create_collection',
        'catalog',
    ): ('structural', 'SQL CREATE COLLECTION: the tenant is the namespace'),
    (
        'Catalog::create_table',
        'src/services/ddl/mod.rs',
        'create_collection',
        'catalog',
    ): ('structural', 'SQL CREATE COLLECTION: the tenant is the namespace; no owner is written'),
    (
        'Catalog::create_namespace_for_tenant',
        'src/services/external_collection/service.rs',
        'register',
        'catalog',
    ): ('structural', 'external collection: refused for an unresolved tenant, then scoped to the request tenant'),
    (
        'Catalog::create_table',
        'src/services/external_collection/service.rs',
        'register',
        'catalog',
    ): ('structural', 'external collection: the tenant is the namespace; no owner is written'),
    (
        'Catalog::create_namespace_for_tenant',
        'src/services/operations/catalog_bulk_write.rs',
        'prepare_bulk_write',
        'catalog',
    ): ('structural', 'Arrow Flight bulk write auto-create: refused for an unresolved tenant'),
    (
        'Catalog::create_table',
        'src/services/operations/catalog_bulk_write.rs',
        'prepare_bulk_write',
        'catalog',
    ): ('structural', 'Arrow Flight bulk write auto-create: the tenant is the namespace'),
    (
        'Catalog::create_table',
        'src/network/rest/canonical/catalog.rs',
        'create_table',
        'catalog',
    ): ('system', 'operator catalog API: reserved properties are stripped from the request and the row records the operator in created_by; it keeps no owner'),
    (
        'Catalog::create_namespace',
        'src/network/rest/canonical/catalog.rs',
        'create_namespace',
        'catalog',
    ): ('system', 'operator catalog API: an operator-authenticated namespace; a namespace records no owner'),
    (
        'CollectionService::create_collection_with_tenant_context',
        'crates/binding/proximadb-embedded/src/lib.rs',
        'create_collection',
        'self.shared_services.collection_service',
    ): ('single-tenant-only', 'embedded binding: in-process, no server tenant mode; stamps the configured tenant'),
    (
        'CollectionService::create_collection',
        'crates/binding/proximadb-embedded/src/lib.rs',
        'create_collection',
        'self.shared_services.collection_service',
    ): ('single-tenant-only', 'embedded binding: in-process, no server tenant mode'),
    (
        'CollectionService::create_collection',
        'crates/binding/proximadb-embedded/src/lib.rs',
        'create_collection_with_index',
        'self.shared_services.collection_service',
    ): ('single-tenant-only', 'embedded binding: in-process, no server tenant mode'),
    (
        'CollectionService::create_collection',
        'crates/binding/proximadb-embedded/src/lib.rs',
        'create_document_collection',
        'doc_service',
    ): ('single-tenant-only', 'embedded binding: in-process, no server tenant mode'),
    (
        'CollectionService::create_collection',
        'crates/binding/proximadb-embedded/src/lib.rs',
        'ensure_vector_backing_collection_for_table',
        'self',
    ): ('single-tenant-only', 'embedded binding: in-process, no server tenant mode'),
    (
        'CollectionService::create_collection',
        'crates/binding/proximadb-embedded/src/c_ffi.rs',
        'proximadb_create_collection',
        'db',
    ): ('single-tenant-only', 'C ABI of the embedded binding: in-process, no server tenant mode'),
    (
        'CollectionService::create_collection',
        'crates/binding/proximadb-embedded/src/java.rs',
        'Java_com_proximadb_embedded_ProximaDB_nativeCreateCollection',
        'db.db',
    ): ('single-tenant-only', 'JNI of the embedded binding: in-process, no server tenant mode'),
    (
        'CollectionService::create_collection',
        'crates/binding/proximadb-embedded/src/nodejs.rs',
        'create_collection',
        'self.inner',
    ): ('single-tenant-only', 'Node binding of the embedded binding: in-process, no server tenant mode'),
    (
        'CollectionService::create_collection',
        'crates/binding/proximadb-embedded/src/python.rs',
        'create_collection',
        'db',
    ): ('single-tenant-only', 'Python binding of the embedded binding: in-process, no server tenant mode'),
}

# Same-named APIs that create no catalog row and no collection-service or
# document collection. Key as above; value: why, and what the path is.
NOT_A_CREATION_PATH: dict[tuple[str, str, str, str], str] = {
    (
        'Catalog::create_index',
        'src/storage/document/service.rs',
        'create_collection',
        'self.index_manager',
    ): "the document service's own index manager (document indexes), not a catalog index",
    (
        'Catalog::create_index',
        'src/query/ddl_dml/mod.rs',
        'execute_ddl',
        'self.index_ops',
    ): 'the legacy DDL executor over a mock-only trait; no surface reaches it',
    (
        'Catalog::create_namespace',
        'src/network/grpc/observability_service.rs',
        'create_namespace',
        'self.observability_service',
    ): "observability-engine namespace (a modality store), not a catalog row or collection-service collection. UNSCOPED: this gRPC v1 surface takes no tenant, so the namespace is shared by name on a multi-tenant server. Outside the decisions of step 14; see the step's note.",
    (
        'Catalog::create_namespace',
        'src/observability/ingestion/adapters/otlp_grpc.rs',
        'create_namespace',
        'self.observability_service',
    ): "observability-engine namespace (a modality store). UNSCOPED: the OTLP gRPC adapter takes no tenant. Outside the decisions of step 14; see the step's note.",
    (
        'Catalog::create_namespace',
        'src/network/postgres/protocol.rs',
        'create_observability_namespace',
        'observability_service',
    ): "observability-engine namespace (a modality store): the legacy USING OBSERVABILITY statement, left as it was. No statement can use the namespace it creates, and pgwire and REST hold different stores; see the note under TD-METERDIR-1 step 14",
    (
        'Catalog::create_namespace',
        'crates/platform/proximadb-api/src/rest/canonical/observability.rs',
        'create_namespace',
        'state.observability_port',
    ): 'observability-engine namespace (a modality store): the REST handler tenant-qualifies the name',
    (
        'Catalog::create_namespace',
        'src/network/shared_services.rs',
        'new',
        'observability_service',
    ): "observability-engine namespace (a modality store): the server's own _proximadb_query namespace at boot; left as it is by step 14",
    (
        'Catalog::create_namespace',
        'src/observability/storage/mod.rs',
        'create_namespace',
        'self',
    ): 'observability storage port delegating to the same store',
    (
        'Catalog::create_namespace',
        'src/storage/multimodel/stores/observability_store.rs',
        'create_namespace',
        'service',
    ): 'observability store facade over the engine',
    (
        'Catalog::create_namespace',
        'crates/modalities/proximadb-observability-engine/src/service.rs',
        'create_namespace',
        'self.storage',
    ): "the observability engine's own create, the end of that path",
    (
        'Catalog::create_namespace',
        'crates/binding/proximadb-embedded/src/lib.rs',
        'create_observability_namespace',
        'self.shared_services.observability_service',
    ): 'observability-engine namespace from the embedded binding: in-process',
    (
        'CollectionService::create_collection',
        'src/network/rest/v2/timeseries.rs',
        'create_timeseries_collection',
        'service',
    ): "time-series collection: the TST modality's per-tenant engine, not a catalog row",
    (
        'Catalog::create_table',
        'src/network/postgres/relational_pipeline.rs',
        'bootstrap_demo_table',
        'engine',
    ): "the relational engine's in-memory demo table, not a catalog row",
    (
        'Catalog::create_table',
        'src/query/ddl_dml/mod.rs',
        'execute_ddl',
        'self.table_ops',
    ): 'the legacy DDL executor over a mock-only trait; no surface reaches it',
    (
        'Catalog::create_table',
        'src/storage/formats/open/delta.rs',
        'write_atomic',
        'self',
    ): "the Open Delta format's own schema registry",
}


@dataclass(frozen=True)
class Site:
    primitive: str
    path: str
    line: int
    fn: str
    head: str
    snippet: str

    @property
    def key(self) -> tuple[str, str, str, str]:
        return (self.primitive, self.path, self.fn, self.head)


def is_test_file(rel: Path) -> bool:
    name = rel.name
    if any(part in {"tests", "test", "benches", "examples"} for part in rel.parts):
        return True
    return (
        name.endswith("_test.rs")
        or name.endswith("_tests.rs")
        or name.startswith("test_")
        or name in {"tests.rs", "testing.rs"}
        or name.endswith("test_utils.rs")
        or name.endswith("test_support.rs")
    )


TEST_ATTR_RE = re.compile(
    r"#\[cfg\((?:all|any)\([^\]]*\btest\b|#\[cfg\(test\)|^\s*#\[(?:tokio::)?test\]"
)
# The opening quote of a string literal: `r"`, `r#"`, `br##"`.
RAW_STRING_RE = re.compile(r"b?r(#*)\"")
# A character literal; a lifetime (`'a`) does not match and is skipped as code.
CHAR_RE = re.compile(r"'(\\[^n]|\\x[0-9a-fA-F]{2}|\\u\{[0-9a-fA-F]+\}|[^'\\])'")


def brace_depths(lines: list[str]) -> tuple[list[int], list[int]]:
    """Brace depth at the start and at the end of every line.

    Counts only braces in code: comments, string literals (raw strings
    included) and character literals are skipped, so a test module full of JSON
    fixtures does not fool the count.
    """
    starts: list[int] = []
    ends: list[int] = []
    depth = 0
    block_comment = 0
    literal: tuple[str, str] | None = None
    for line in lines:
        starts.append(depth)
        i = 0
        n = len(line)
        while i < n:
            if block_comment:
                if line.startswith("/*", i):
                    block_comment += 1
                    i += 2
                elif line.startswith("*/", i):
                    block_comment -= 1
                    i += 2
                else:
                    i += 1
                continue
            if literal is not None:
                kind, hashes = literal
                if kind == "str":
                    j = i
                    while j < n and line[j] != '"':
                        if line[j] == "\\":
                            j += 1
                        j += 1
                    if j < n:
                        literal = None
                        i = j + 1
                    else:
                        i = n
                else:
                    close = line.find('"' + hashes, i)
                    if close < 0:
                        i = n
                    else:
                        literal = None
                        i = close + 1 + len(hashes)
                continue
            char = line[i]
            if line.startswith("//", i):
                break
            if line.startswith("/*", i):
                block_comment = 1
                i += 2
                continue
            if char in "br" and (i == 0 or not (line[i - 1].isalnum() or line[i - 1] == "_")):
                raw = RAW_STRING_RE.match(line, i)
                if raw:
                    literal = ("raw", raw.group(1))
                    i = raw.end()
                    continue
            if char == '"':
                literal = ("str", "")
                i += 1
                continue
            if char == "'":
                character = CHAR_RE.match(line, i)
                if character:
                    i = character.end()
                    continue
                i += 1
                continue
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
            i += 1
        ends.append(depth)
    return starts, ends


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


FN_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:const\s+)?(?:extern\s+\"[A-Za-z:]+\"\s+)?(?:async\s+)?"
    r"(?:unsafe\s+)?(?:extern\s+\"[A-Za-z:]+\"\s+)?fn\s+([A-Za-z0-9_]+)"
)
# The trailing path expression of a receiver: `catalog`, `self.catalog_manager`.
HEAD_RE = re.compile(r"((?:self\s*\.\s*)?[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)\s*$")
# A receiver that is itself a call: `default_catalog().create_table(` -> `default_catalog`.
CALL_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*\)\s*(?:\.await\s*)?\??$")
ATTR_RE = re.compile(r"^\.\s*([A-Za-z_][A-Za-z0-9_]*)")
# A whole line that is one call used as a receiver: `service()?`, `self.db()?`.
CALL_HEAD_RE = re.compile(
    r"^(?:self\s*\.\s*)?[A-Za-z_][A-Za-z0-9_.]*\s*\(\s*\)\s*(?:\.await\s*)?\??$"
)


def enclosing_fn(lines: list[str], idx: int) -> str:
    for j in range(idx, -1, -1):
        found = FN_RE.match(lines[j])
        if found:
            return found.group(1)
    return "<module>"


def chain_head(lines: list[str], idx: int, dot_column: int) -> str:
    """The receiver chain head of the call at ``lines[idx][dot_column]``."""
    before = lines[idx][:dot_column].rstrip()
    attributes: list[str] = []
    j = idx
    while not before or before.endswith(("=", "{", "(", "return", "match")):
        # The receiver is on an earlier line of a multi-line method chain.
        j -= 1
        if j < 0:
            return "<unknown>"
        previous = lines[j].strip()
        if not previous or previous.startswith("//"):
            continue
        attr = ATTR_RE.match(previous)
        if attr and not previous.endswith(";"):
            attributes.append(attr.group(1))
            continue
        before = previous
        if CALL_HEAD_RE.match(previous):
            # `service()?` is itself the receiver, not the end of an earlier statement.
            break
    call = CALL_RE.search(before)
    if call:
        base = call.group(1)
    else:
        head = HEAD_RE.search(before)
        base = re.sub(r"\s+", "", head.group(1)) if head else "<unknown>"
    return base + "".join("." + attribute for attribute in reversed(attributes))


def scan() -> list[Site]:
    sites: list[Site] = []
    for scan_root in SCAN_ROOTS:
        base = ROOT / scan_root
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.rs")):
            rel = path.relative_to(ROOT).as_posix()
            if is_test_file(Path(rel)):
                continue
            if rel.startswith(CATALOG_BACKEND_PREFIX) and rel not in CATALOG_CRATE_SERVICES:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            lines = text.split("\n")
            test_spans = cfg_test_line_spans(lines)
            for idx, line in enumerate(lines):
                if idx + 1 in test_spans:
                    continue
                stripped = line.strip()
                if stripped.startswith("//"):
                    continue
                for primitive, pattern in PRIMITIVES.items():
                    for found in pattern.finditer(line):
                        sites.append(
                            Site(
                                primitive=primitive,
                                path=rel,
                                line=idx + 1,
                                fn=enclosing_fn(lines, idx),
                                head=chain_head(lines, idx, found.start()),
                                snippet=stripped,
                            )
                        )
    return sites


def failure(site: Site) -> str:
    return (
        "ERROR ownerless-create guard: an unclassified creation call site\n"
        f"  primitive: {site.primitive}\n"
        f"  site:      {site.path}:{site.line}\n"
        f"  line:      {site.snippet}\n"
        f"  key:       {site.key!r}\n"
        "Every call that creates a collection or a catalog row must be classified in\n"
        "scripts/check_ownerless_create_guard.py (CLASSIFIED, or NOT_A_CREATION_PATH for a\n"
        "same-named API that creates no row) with ONE of these classes:\n"
        + "".join(f"  {name:<18} {text}\n" for name, text in CLASSES.items())
        + "Or route the new path through a creation entry that already refuses an unresolved\n"
        "tenant: CollectionService::create_collection_for_request, or\n"
        "CatalogManager::require_resolved_tenant before the catalog write."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        action="store_true",
        help="print every call site with its key and classification, then exit 0",
    )
    args = parser.parse_args()

    sites = scan()
    seen = {site.key for site in sites}
    unclassified = [site for site in sites if site.key not in CLASSIFIED and site.key not in NOT_A_CREATION_PATH]
    stale = [
        key
        for key in [*CLASSIFIED, *NOT_A_CREATION_PATH]
        if key not in seen
    ]
    bad_class = [
        (key, value[0])
        for key, value in CLASSIFIED.items()
        if value[0] not in CLASSES
    ]

    print("Ownerless-create guard (TD-METERDIR-1 step 14)")
    print(f"scanned roots: {', '.join(SCAN_ROOTS)}; call sites: {len(sites)}")

    if args.report:
        for site in sites:
            entry = CLASSIFIED.get(site.key)
            note = f"[{entry[0]}] {entry[1]}" if entry else (
                f"[not-a-creation-path] {NOT_A_CREATION_PATH[site.key]}"
                if site.key in NOT_A_CREATION_PATH
                else "[UNCLASSIFIED]"
            )
            print(f"{site.primitive:<48} {site.path}:{site.line} fn={site.fn} head={site.head}")
            print(f"    {site.snippet}")
            print(f"    {note}")
        return 0

    failed = False
    for site in unclassified:
        print(failure(site), file=sys.stderr)
        failed = True
    for key in stale:
        print(
            "ERROR ownerless-create guard: a classification no longer matches any call site\n"
            f"  key: {key!r}\n"
            "Remove it, or update it to the site's current primitive, path, function or receiver.",
            file=sys.stderr,
        )
        failed = True
    for key, name in bad_class:
        print(
            f"ERROR ownerless-create guard: classification {key!r} uses unknown class {name!r}; "
            f"the classes are {sorted(CLASSES)}",
            file=sys.stderr,
        )
        failed = True

    if failed:
        print("Ownerless-create guard FAILED", file=sys.stderr)
        return 1
    print(f"OK: {len(sites)} call site(s), all classified ({len(CLASSIFIED)} keys).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
