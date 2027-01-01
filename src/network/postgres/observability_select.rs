//! Which log or metric namespace a relation name reads, once the catalog has no
//! table of that name.

use crate::observability::ObservabilityService;
use proximadb_catalog::sql_name::{DEFAULT_SCHEMA, SqlName};

/// The schema PostgreSQL clients write by default.
const PUBLIC_SCHEMA: &str = "public";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ObservabilityKind {
    Log,
    Metric,
}

/// A namespace of one tenant, as a relation name reads it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ObservabilityRelation {
    pub kind: ObservabilityKind,
    /// The namespace's key in the service, qualified by its tenant.
    pub key: String,
}

/// `log_<ns>` and `metric_<ns>` read the tenant's namespace `<ns>`, if it has one.
/// The caller asks the catalog first: a table of the name is that table. The prefix
/// alone makes nothing exist.
pub(crate) async fn observability_relation(
    service: &ObservabilityService,
    tenant: &str,
    name: &str,
) -> anyhow::Result<Option<ObservabilityRelation>> {
    let name = SqlName::parse(name)?;
    let table = match name.parts() {
        [table] => table,
        [schema, table] if schema.matches(PUBLIC_SCHEMA) || schema.matches(DEFAULT_SCHEMA) => table,
        _ => return Ok(None),
    };
    let text = match table.quoted {
        true => table.text.clone(),
        false => table.text.to_ascii_lowercase(),
    };
    let (kind, namespace) = if let Some(namespace) = text.strip_prefix("log_") {
        (ObservabilityKind::Log, namespace)
    } else if let Some(namespace) = text.strip_prefix("metric_") {
        (ObservabilityKind::Metric, namespace)
    } else {
        return Ok(None);
    };
    let Ok(key) = proximadb_tenant::tenant_qualified_key(tenant, namespace) else {
        return Ok(None);
    };
    Ok(service
        .get_namespace_stats(&key)
        .await
        .is_ok()
        .then_some(ObservabilityRelation { kind, key }))
}
