//! Trusted-host attachment for native SQL over immutable published tables.
//!
//! Configuration is per server. A connection inherits only that server's
//! host. The host authorizes the entire binding again for every statement.
//! No table, grant, result or execution plan lives in the task local.

use super::datafusion_engine::constant_select::DataFusionSqlError;
use super::datafusion_engine::{arrow_type_to_proxima, record_batches_to_pipeline_result};
use super::engine::{ExecutionControls, ExecutionPipelineResult};
use crate::datafusion::native_tiles::{BoundInput, Limits, NativeQuery, Receipt};
use crate::services::ddl::pinned_external::PinnedExternalFormat;
use proximadb_catalog::CatalogTableSchema;
use proximadb_runtime::OwnedPortIdentity;
use std::{collections::HashMap, sync::Arc, time::Instant};

/// A deployment supplies a resolver for *already enrolled* Iceberg tables.
/// A SQL-supplied location is never credentials, enrollment or authorization.
/// Reject an unknown principal, storage root, identity, policy or generation.
/// The scan must also retain its own live checks and provider meter.
pub trait PublishedHost: Send + Sync {
    /// Resolve one table for this principal and statement, checking the
    /// enrolled root, version, schema and authorization generation.
    fn bind(
        &self,
        identity: &OwnedPortIdentity,
        name: &str,
        table: &CatalogTableSchema,
    ) -> Result<Arc<dyn BoundInput>, BindingError>;
    /// Apply the deployment and tenant quotas to this statement.
    fn limits(&self, identity: &OwnedPortIdentity) -> Limits;
    /// Called only after successful native execution. Host diagnostics
    /// must stay separate from billable provider traffic.
    /// The digest covers the actual dispatched SQL after trimming whitespace
    /// and a final statement separator. Treat it as sensitive query metadata.
    fn completed(&self, identity: &OwnedPortIdentity, sql_digest: [u8; 32], receipt: &Receipt);
}

/// Typed host failures. Denial never reveals the storage layout, current
/// enrollment or any other principal's grant.
#[derive(Debug, Copy, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BindingError {
    /// The principal has no current grant for the requested operation.
    #[error("42501: permission denied for published table")]
    Denied,
    /// No host entry corresponds to the table in this catalog.
    #[error("42P01: unknown published table")]
    Unknown,
    /// The authorized enrollment no longer matches the pinned catalog.
    #[error("55000: published snapshot is no longer enrolled")]
    Stale,
}

/// A trusted resolver shared by connections of a single server.
pub type Host = Arc<dyn PublishedHost>;

tokio::task_local! {
    pub(crate) static CONNECTION: Option<Host>;
}

pub(crate) fn current() -> Option<Host> {
    CONNECTION.try_with(Clone::clone).ok().flatten()
}

/// Inspection never serializes a bound expression, input identity or SQL.
#[derive(serde::Serialize)]
pub(crate) struct Inspection {
    compute_route: &'static str,
    mode: &'static str,
    plan: crate::datafusion::native_tiles::PlanProfile,
    #[serde(skip_serializing_if = "Option::is_none")]
    actual: Option<Actual>,
}

#[derive(serde::Serialize)]
struct Actual {
    rows: usize,
    elapsed_us: u128,
    receipt: Receipt,
}

struct Prepared<'a> {
    query: NativeQuery,
    host: Host,
    sql: &'a str,
    identity: OwnedPortIdentity,
    controls: ExecutionControls,
    limits: Limits,
    start: Instant,
}

pub(crate) async fn execute(
    host: Host,
    sql: &str,
    tables: HashMap<String, CatalogTableSchema>,
    identity: OwnedPortIdentity,
    controls: ExecutionControls,
    start: Instant,
) -> Result<(ExecutionPipelineResult, Vec<bool>), String> {
    let request = prepare(host, sql, tables, identity, controls, start).await?;
    let (rows, varchar, _) = run(request).await?;
    Ok((rows, varchar))
}

pub(crate) async fn inspect(
    host: Host,
    sql: &str,
    tables: HashMap<String, CatalogTableSchema>,
    identity: OwnedPortIdentity,
    controls: ExecutionControls,
    start: Instant,
    analyze: bool,
) -> Result<Inspection, String> {
    let request = prepare(host, sql, tables, identity, controls, start).await?;
    let plan = request
        .query
        .profile_typed()
        .map_err(|e| DataFusionSqlError::classify(&e).to_string())?;
    request
        .controls
        .check_cancelled()
        .map_err(|e| e.to_string())?;
    if (request.limits.cancelled)() {
        return Err("57014: published plan inspection cancelled".into());
    }
    let actual = if analyze {
        Some(run(request).await?.2)
    } else {
        None
    };
    Ok(Inspection {
        compute_route: "Native(Published)",
        mode: if analyze { "analyze" } else { "plan" },
        plan,
        actual,
    })
}

async fn prepare(
    host: Host,
    sql: &str,
    tables: HashMap<String, CatalogTableSchema>,
    identity: OwnedPortIdentity,
    controls: ExecutionControls,
    start: Instant,
) -> Result<Prepared<'_>, String> {
    let mut inputs = Vec::with_capacity(tables.len());
    for (name, table) in tables {
        controls.check_cancelled().map_err(|e| e.to_string())?;
        let mut layouts = table
            .storage_layouts
            .iter()
            .filter_map(PinnedExternalFormat::for_layout);
        if layouts.next() != Some(PinnedExternalFormat::Iceberg) || layouts.next().is_some() {
            return Err("native published SQL requires one pinned Iceberg layout per input".into());
        }
        let source = host
            .bind(&identity, &name, &table)
            .map_err(|err| err.to_string())?;
        let fields = source.schema();
        if fields.fields().len() != table.columns.len()
            || fields
                .fields()
                .iter()
                .zip(&table.columns)
                .any(|(field, col)| {
                    field.name() != &col.name
                        || field.is_nullable() != col.nullable
                        || arrow_type_to_proxima(field.data_type()) != col.data_type
                        || &crate::datafusion::schema_inference::proxima_to_arrow_type(
                            &col.data_type,
                        ) != field.data_type()
                })
        {
            return Err("enrolled schema differs from the catalog".to_string());
        }
        inputs.push((name, source));
    }
    let mut limits = host.limits(&identity);
    if let Some(rows) = controls.max_rows {
        limits.max_rows = limits.max_rows.min(rows);
    }
    let cancelled = limits.cancelled.clone();
    let request = controls.clone();
    limits.cancelled = Arc::new(move || cancelled() || request.check_cancelled().is_err());
    let query = NativeQuery::prepare_typed(sql, inputs, true)
        .await
        .map_err(|e| DataFusionSqlError::classify(&e).to_string())?;
    Ok(Prepared {
        query,
        host,
        sql,
        identity,
        controls,
        limits,
        start,
    })
}

async fn run(
    request: Prepared<'_>,
) -> Result<(ExecutionPipelineResult, Vec<bool>, Actual), String> {
    let Prepared {
        mut query,
        host,
        sql,
        identity,
        controls,
        limits,
        start,
    } = request;
    let schema = query.schema();
    let varchar = std::mem::take(&mut query.varchar);
    crate::observability::io_trace::record_setup_ms(start.elapsed().as_millis() as u64);
    crate::observability::io_trace::record_route("external-pinned", "Native");
    let compute = Instant::now();
    let display = query.display.clone();
    let cancelled = limits.cancelled.clone();
    let execution = query.run_typed(limits).await;
    // Preserve the PGWire SQLSTATE for a client cancellation even if the
    // reader noticed it before the next connection-level check.
    controls.check_cancelled().map_err(|e| e.to_string())?;
    let output = execution.map_err(|e| DataFusionSqlError::classify(&e).to_string())?;
    let rows = if display.is_empty() {
        record_batches_to_pipeline_result(&schema, &output.batches)
    } else {
        use super::datafusion_engine::{arrow_cell_to_proxima, arrow_schema_to_relational};
        use crate::datafusion::native_tiles::wire_decimal;
        use proximadb_data_model::ProximaValue;
        // Only the public columns cross the result boundary. A private
        // companion holds each computed NUMERIC's display scale per row.
        let mut rows = Vec::new();
        for batch in &output.batches {
            for r in 0..batch.num_rows() {
                let mut row = Vec::with_capacity(schema.fields().len());
                for c in 0..schema.fields().len() {
                    row.push(if let Some(&scale) = display.get(&c) {
                        wire_decimal(batch, c, scale, r)
                            .map_err(|e| DataFusionSqlError::classify(&e).to_string())?
                            .map(ProximaValue::Decimal)
                            .unwrap_or(ProximaValue::Null)
                    } else {
                        arrow_cell_to_proxima(batch.column(c).as_ref(), r)
                    });
                }
                rows.push(row);
            }
        }
        ExecutionPipelineResult {
            schema: arrow_schema_to_relational(&schema),
            rows,
        }
    };
    controls.check_cancelled().map_err(|e| e.to_string())?;
    // Conversion may outlive an enrollment or the connection deadline.
    if cancelled() {
        return Err("57014: published execution cancelled".into());
    }
    let elapsed_us = compute.elapsed().as_micros();
    crate::observability::io_trace::record_compute_ms(
        "Native",
        compute.elapsed().as_millis() as u64,
    );
    use sha2::{Digest, Sha256};
    let normalized = sql.trim().trim_end_matches(';').trim_end();
    host.completed(
        &identity,
        Sha256::digest(normalized.as_bytes()).into(),
        &output.receipt,
    );
    let actual = Actual {
        rows: rows.rows.len(),
        elapsed_us,
        receipt: output.receipt,
    };
    Ok((rows, varchar, actual))
}
