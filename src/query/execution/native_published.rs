//! Trusted-host attachment for native SQL over immutable published tables.
//!
//! Configuration is per server. A connection inherits only that server's
//! host. The host authorizes the entire binding again for every statement.
//! No table, grant, result or execution plan lives in the task local.

mod attempt;
pub use attempt::{
    AttemptFailure, AttemptMode, AttemptStage, AttemptWriteError, NativeAttemptEvent,
    NativeAttemptLog,
};

use super::arrow_rows::{arrow_type_to_proxima, record_batches_to_pipeline_result};
use super::datafusion_engine::constant_select::DataFusionSqlError;
use super::engine::{ExecutionControls, ExecutionPipelineResult};
use crate::datafusion::native_tiles::{BoundInput, Limits, NativeQuery, PlanProfile, Receipt};
use crate::services::ddl::pinned_external::PinnedExternalFormat;
use proximadb_catalog::CatalogTableSchema;
use proximadb_runtime::OwnedPortIdentity;
use std::{collections::HashMap, sync::Arc, time::Instant};

/// One authorized, named Flight read. The trusted host supplies the SQL,
/// every permitted input and live limits together for this request only.
pub struct FlightRead {
    /// Server-controlled statement, never ticket text.
    pub sql: String,
    /// Inputs authorized for this named statement.
    pub inputs: Vec<(String, Arc<dyn BoundInput>)>,
    /// Live quota and revocation checks.
    pub limits: Limits,
}

/// A deployment supplies a resolver for *already enrolled* Iceberg tables.
/// A SQL-supplied location is never credentials, enrollment or authorization.
/// Reject an unknown principal, storage root, identity, policy or generation.
/// The scan must also retain its own live checks and provider meter.
pub trait PublishedHost: Send + Sync {
    /// Opt in to loopback, named Arrow results. Resolve the caller and all
    /// grants afresh. None denies access without exposing enrollment.
    fn flight_read(&self, _identity: &OwnedPortIdentity, _name: &str) -> Option<FlightRead> {
        None
    }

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
    /// Opt in per server. An enabled sink must acknowledge both writes.
    fn attempt_log(&self) -> Option<&dyn NativeAttemptLog> {
        None
    }
    /// Preserve the private attempt ID when a host links its existing
    /// completion receipt to the journal. Called instead of `completed`.
    fn completed_attempt(
        &self,
        identity: &OwnedPortIdentity,
        _id: uuid::Uuid,
        sql_digest: [u8; 32],
        receipt: &Receipt,
    ) {
        self.completed(identity, sql_digest, receipt);
    }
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

struct Prepared {
    query: NativeQuery,
    controls: ExecutionControls,
    limits: Limits,
    start: Instant,
}

impl Prepared {
    fn profile(&self) -> Result<PlanProfile, String> {
        let profile = self
            .query
            .profile_typed()
            .map_err(|e| DataFusionSqlError::classify(&e).to_string())?;
        self.controls.check_cancelled().map_err(|e| e.to_string())?;
        if (self.limits.cancelled)() {
            return Err("57014: published plan inspection cancelled".into());
        }
        Ok(profile)
    }
}

struct PublishedStatement<'a> {
    host: Host,
    sql: &'a str,
    identity: OwnedPortIdentity,
    controls: ExecutionControls,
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
    let statement = PublishedStatement {
        host,
        sql,
        identity,
        controls,
        start,
    };
    let (_, rows, varchar, _) = statement
        .perform(tables, AttemptMode::Select, |_| Ok(()))
        .await?;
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
    let statement = PublishedStatement {
        host,
        sql,
        identity,
        controls,
        start,
    };
    let (plan, actual) = if analyze {
        let (plan, _, _, actual) = statement
            .perform(tables, AttemptMode::Analyze, Prepared::profile)
            .await?;
        (plan, Some(actual))
    } else {
        let mut stage = AttemptStage::Binding;
        (
            statement.prepare(tables, &mut stage).await?.profile()?,
            None,
        )
    };
    Ok(Inspection {
        compute_route: "Native(Published)",
        mode: if analyze { "analyze" } else { "plan" },
        plan,
        actual,
    })
}

impl PublishedStatement<'_> {
    // Both execution paths carry the same attempt across admission,
    // planning and conversion. Plain inspection never enters this path.
    async fn perform<T>(
        &self,
        tables: HashMap<String, CatalogTableSchema>,
        mode: AttemptMode,
        describe: fn(&Prepared) -> Result<T, String>,
    ) -> Result<(T, ExecutionPipelineResult, Vec<bool>, Actual), String> {
        let pending = match self.host.attempt_log() {
            Some(sink) => Some(attempt::Pending::begin(sink, &self.identity, mode).await?),
            None => None,
        };
        let mut stage = AttemptStage::Binding;
        let mut after_commit = None;
        let result: Result<_, String> = async {
            let request = self.prepare(tables, &mut stage).await?;
            let plan = describe(&request)?;
            if pending.is_some() {
                after_commit = Some(request.limits.cancelled.clone());
            }
            stage = AttemptStage::Execution;
            let (rows, varchar, actual) = run(
                request,
                &mut stage,
                pending.as_ref().map(attempt::Pending::id),
            )
            .await?;
            Ok((plan, rows, varchar, actual))
        }
        .await;
        let id = if let Some(pending) = &pending {
            let outcome = result
                .as_ref()
                .map(|(_, _, _, a)| a)
                .map_err(String::as_str);
            Some(pending.finish(stage, outcome).await?)
        } else {
            None
        };
        let output = result?;
        // A durable terminal write can outlive the live grant or the
        // client. Conversion happened, but no success may be delivered.
        if after_commit.is_some_and(|cancelled| cancelled()) {
            return Err("57014: published execution cancelled".into());
        }
        use sha2::{Digest, Sha256};
        let normalized = self.sql.trim().trim_end_matches(';').trim_end();
        let digest = Sha256::digest(normalized.as_bytes()).into();
        let receipt = &output.3.receipt;
        if let Some(id) = id {
            self.host
                .completed_attempt(&self.identity, id, digest, receipt);
        } else {
            self.host.completed(&self.identity, digest, receipt);
        }
        Ok(output)
    }

    async fn prepare(
        &self,
        tables: HashMap<String, CatalogTableSchema>,
        stage: &mut AttemptStage,
    ) -> Result<Prepared, String> {
        let PublishedStatement {
            host,
            sql,
            identity,
            controls,
            start,
        } = self;
        let mut inputs = Vec::with_capacity(tables.len());
        for (name, table) in tables {
            controls.check_cancelled().map_err(|e| e.to_string())?;
            let mut layouts = table
                .storage_layouts
                .iter()
                .filter_map(PinnedExternalFormat::for_layout);
            if layouts.next() != Some(PinnedExternalFormat::Iceberg) || layouts.next().is_some() {
                return Err(
                    "native published SQL requires one pinned Iceberg layout per input".into(),
                );
            }
            let source = host
                .bind(identity, &name, &table)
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
        *stage = AttemptStage::Planning;
        let mut limits = host.limits(identity);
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
            controls: controls.clone(),
            limits,
            start: *start,
        })
    }
}

async fn run(
    request: Prepared,
    stage: &mut AttemptStage,
    attempt: Option<uuid::Uuid>,
) -> Result<(ExecutionPipelineResult, Vec<bool>, Actual), String> {
    let Prepared {
        mut query,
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
    let execution = query.run_for_attempt(limits, attempt).await;
    // Preserve the PGWire SQLSTATE for a client cancellation even if the
    // reader noticed it before the next connection-level check.
    controls.check_cancelled().map_err(|e| e.to_string())?;
    let output = execution.map_err(|e| DataFusionSqlError::classify(&e).to_string())?;
    *stage = AttemptStage::Conversion;
    let rows = if display.is_empty() {
        record_batches_to_pipeline_result(&schema, &output.batches)
    } else {
        use super::arrow_rows::{arrow_cell_to_proxima, arrow_schema_to_relational};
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
    let actual = Actual {
        rows: rows.rows.len(),
        elapsed_us,
        receipt: output.receipt,
    };
    Ok((rows, varchar, actual))
}
