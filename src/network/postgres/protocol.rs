// PostgreSQL Wire Protocol v3.0 implementation
//
// Implements:
// - Startup handshake
// - Authentication (trust, password, MD5)
// - Simple query protocol
// - Extended query protocol
// - COPY protocol (for bulk data)

mod bind_shape;
mod legacy_select;
mod row_batch;

use row_batch::RowBatch;

use legacy_select::{LegacySelect, LegacySelectUnsupported};

use super::relational_pipeline::WireProjection;

use std::collections::HashMap;
use std::io::Cursor;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use anyhow::{Context, Result, anyhow};
use bytes::{Buf, BufMut, BytesMut};
use futures::FutureExt;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::RwLock;
use tracing::{debug, error, info, warn};

use super::session::{Session, SessionManager};
use super::translator::QueryTranslator;
use super::types::{FieldDescription, PgType};
use crate::catalog::CatalogManager;
use crate::core::utils::find_ascii_ci;
use crate::graph::GraphService;
use crate::network::arrow_ipc::ArrowProtoCodec;
use crate::observability::ObservabilityService;
use crate::query::execution::{ExecutionControls, ExecutionPipelineResult, RowLimitMode};
use crate::query::multimodal_router::{self, DataModel};
use crate::query::sql_frontend::SqlFrontendParser;
use crate::query::sql_frontend::admission::{
    MAX_SQL_BYTES, STATEMENT_TOO_COMPLEX, SqlAdmissionError, tokenize_admitted,
};
use crate::query::table_write_plan::WriteIntentOverrides;
use crate::services::VectorOperationsService;
use crate::services::dml::{
    RelationalSelectPredicateCondition as SelectPredicateCondition,
    RelationalSelectPredicateInput as SelectPredicate,
    RelationalSelectPredicateOperator as SelectPredicateOperator,
};
use crate::services::{DdlService, DmlService};
use crate::storage::document::DocumentService;
use proximadb_data_model::ProximaType;
use proximadb_data_model::ProximaValue;
use proximadb_relational_types::{ColumnInfo, RelationalSchema};

use proximadb_records::conversions::sql_value_to_json;

fn sql_object_to_json(obj: &crate::proto::proximadb_v1::SqlObject) -> String {
    let value = serde_json::Value::Object(
        obj.fields
            .iter()
            .map(|(key, value)| (key.clone(), sql_value_to_json(value)))
            .collect(),
    );
    serde_json::to_string(&value).unwrap_or_else(|_| "{}".to_string())
}

/// Startup packet length ceiling (real postgres caps this at 10000 bytes;
/// this is generous headroom for connection params, not a real limit).
const MAX_STARTUP_MESSAGE_LEN: i32 = 65536;
/// General pgwire message/CopyData length ceiling — bounds a garbage-but-
/// positive length prefix from requesting an absurd allocation, while
/// staying well above any legitimate query/batch/bulk-COPY payload.
const MAX_PGWIRE_MESSAGE_LEN: i32 = 256 * 1024 * 1024;
/// Parse carries a statement name and up to u16::MAX parameter OIDs.
const MAX_PARSE_BODY_BYTES: usize =
    MAX_SQL_BYTES + MAX_STARTUP_MESSAGE_LEN as usize + u16::MAX as usize * 4 + 4;
/// Bind carries typed values and up to three u16-counted lists. The SQL
/// text rendered from those values has a separate, tighter budget.
const MAX_BIND_BODY_BYTES: usize = 2 * MAX_SQL_BYTES;

/// PostgreSQL protocol handler
pub struct PostgresProtocol {
    #[cfg(feature = "duckdb")]
    pinned_duckdb: crate::query::execution::duckdb_pinned::PinnedSession,
    /// TCP stream
    stream: TcpStream,
    /// Session state
    session: Arc<RwLock<Session>>,
    /// Shared registry used to resolve PostgreSQL CancelRequest backend keys.
    session_manager: Option<Arc<SessionManager>>,
    cancel_request_processed: bool,
    /// Collection service
    collection_port: Arc<dyn proximadb_runtime::CollectionPort>,
    /// Vector operations service for search
    vector_ops: Arc<VectorOperationsService>,
    /// Query translator
    translator: QueryTranslator,
    /// Read buffer
    #[allow(dead_code)]
    read_buffer: BytesMut,
    /// Write buffer
    write_buffer: BytesMut,
    /// Prepared statements cache
    prepared_statements: HashMap<String, PreparedStatement>,
    /// Portals (bound statements ready for execution)
    portals: HashMap<String, Portal>,
    /// DDL service for CREATE/DROP/ALTER operations (optional, for catalog integration)
    #[allow(dead_code)]
    ddl_service: Option<Arc<DdlService>>,
    /// Catalog manager for SQL-facing xCatalog/information_schema introspection.
    catalog_manager: Option<Arc<CatalogManager>>,
    /// DML service for INSERT/UPDATE/DELETE operations (optional, for catalog integration)
    dml_service: Option<Arc<DmlService>>,
    /// Document service for native document collections
    document_service: Option<Arc<DocumentService>>,
    /// Graph service for native graph collections
    graph_service: Option<Arc<GraphService>>,
    /// Observability service for logs/metrics/traces
    observability_service: Option<Arc<ObservabilityService>>,
    /// Slice 6.3: primary-pod write router. Same shape as the gRPC v2
    /// and Arrow Flight gates — when present, `execute_insert/update/
    /// delete_via_dml_service` consult the registry post-parse and
    /// pre-execute, rejecting misrouted DML with SQLSTATE 57P03
    /// (cannot_connect_now) so pgwire clients see "wrong server,
    /// retry elsewhere" semantics.
    primary_pod_gate: Option<PgwirePrimaryPodGate>,
    /// TD-102: when set, `send_row_description` is a no-op. The extended-query
    /// path (`handle_execute`) reports columns once at Describe(statement)
    /// time, so the per-statement `execute_*` RowDescription emitted during
    /// Execute would be a duplicate the client rejects (`UnexpectedMessage`).
    /// Set only around the extended Execute call; the simple-query path leaves
    /// it false and emits RowDescription as before.
    suppress_row_description: bool,
    /// TD-PGEXT-1: the fields Describe advertised for the portal being
    /// executed. While `suppress_row_description` is set, the RowDescription
    /// Execute would have sent is checked against these; a difference is a
    /// `DescribeMismatch` (0A000) before any DataRow, never a desynced stream.
    active_described_fields: Vec<FieldDescription>,
    /// The portal being executed was described with names read off its
    /// statement's text (a parameterised FROM-less SELECT): Execute checks its
    /// columns by type alone, as it sends no names, and the engine names the
    /// bound statement's columns after the values in it.
    active_names_from_text: bool,
    /// TD-PGEXT-1: ErrorResponses sent on this connection. The main loop uses
    /// it to enter the extended protocol's skip-until-Sync state.
    errors_sent: u64,
    /// After an ErrorResponse to an extended-protocol message, every message
    /// until Sync is discarded (PostgreSQL semantics): later Bind/Execute of a
    /// pipelined batch must not run after an earlier one failed.
    ignore_until_sync: bool,
    /// TD-PGEXT-1: per-result-column format codes (1 = binary) and the
    /// described column types for the portal being executed; empty = all text
    /// (simple query, or a Bind that requested text). Consulted by the DataRow
    /// writers so binary-requesting drivers (tokio-postgres, asyncpg, JDBC)
    /// receive encodable values instead of text bytes they must not parse.
    active_result_formats: Vec<i16>,
    active_result_types: Vec<PgType>,
    /// E0 rate-limiting: shared per-IP limiter (None = disabled), checked once at
    /// query entry. Converged with the REST limiter via `RateLimitState`.
    rate_limiter: Option<Arc<crate::network::middleware::rate_limit::RateLimitState>>,
    /// This connection's peer IP — the rate-limit subject and the KOU
    /// result-egress locality subject (classified at each result-set boundary).
    peer_ip: std::net::IpAddr,
    /// KOU result-egress: bytes of DataRow payload accumulated for the current
    /// result set, flushed to the meter (direction=result) at CommandComplete /
    /// PortalSuspended. Zero on the free path / non-row commands.
    result_bytes_pending: u64,
    /// TD-TENANT-1: the deployment's bare tenant-assertion trust policy. On
    /// pgwire there is NO authenticated binding (trust auth), so a startup
    /// `database` (== tenant/catalog, TD-064) or `SET proximadb.write.tenant_id`
    /// naming a non-default tenant is a bare assertion by definition — strict
    /// policies reject it at the assertion point (SQLSTATE 28000) through the
    /// same shared primitive REST/gRPC/Arrow Flight use. Default `Open`.
    tenant_header_trust: proximadb_tenant::HeaderTrustPolicy,
    /// ADR-0053 W8: trust policy for the `proximadb_tier` startup-parameter
    /// claim. pgwire runs trust auth — there is structurally NO authenticated
    /// binding (the same fact the tenant gate above states) — so any strict
    /// policy makes the tier claim inert (dropped, connection proceeds at the
    /// default tier). Default `Open`.
    tier_header_trust: proximadb_tenant::HeaderTrustPolicy,
    /// Request-tenant presence/defaulting contract for this deployment.
    tenant_deployment_mode: proximadb_tenant::TenantDeploymentMode,
    /// TD-ABAC-10 (ADR-087): resolver stamping `tenant_stable_id` on the
    /// session identity ONCE at the startup handshake (the same catalog-backed
    /// resolver REST/gRPC/Arrow use). `None` = unwired ⇒ identity carries no
    /// stable id (pgwire ABAC inert for policy lookup, same default REST had).
    stable_id_resolver: Option<Arc<dyn proximadb_tenant::TenantStableIdResolver>>,
    /// TD-PGWIRE-AUTH-1: coordinator for the SCRAM-SHA-256 mode — verifier
    /// lookups + post-exchange identity resolution. `None` ⇒ SCRAM
    /// unavailable (trust mode only).
    security_coordinator: Option<Arc<crate::security::SecurityCoordinator>>,
    /// TD-PGWIRE-AUTH-1: the resolved pgwire authentication posture (trust |
    /// SCRAM-required), resolved once at startup in `database.rs`.
    pgwire_auth: PgwireAuthMode,
    /// ADR-018 P2.D (TD-076): per-connection transaction write buffer.
    /// Writes inside an explicit transaction accumulate here and replay
    /// sequentially at COMMIT; ROLLBACK discards; dropping the connection
    /// drops the buffer (implicit rollback — in-memory until COMMIT, exactly
    /// per the ADR). Lives on the protocol (not `Session`) because it is
    /// per-connection protocol state, like `prepared_statements`/`portals`.
    transaction_buffer: TransactionBuffer,
    /// ADR-018 amendment 2026-12-15 / ADR-095 D3: the open transaction's
    /// staged write set, from its first DML statement until it ends. Each DML
    /// statement runs against this overlay when it arrives (so the same
    /// connection reads it, and no other does); COMMIT makes it durable as
    /// one unit; ROLLBACK, a statement error in an implicit unit, or a dropped
    /// connection discards it. Lives on the protocol for the same reason as
    /// `transaction_buffer`.
    staged: Option<crate::services::atomic_txn::StagedDmlTransaction>,
    /// An implicit unit is open: the statements of the current simple Query
    /// message (several of them) or of the current extended-protocol Sync
    /// group, with no `BEGIN`. It commits at the end of its message or Sync
    /// (`BEGIN` promotes it); it is never reported in ReadyForQuery.
    implicit_open: bool,
    /// Statement count and admitted-SQL bytes of the open unit — the bounds
    /// the P2.D buffer kept (54000 past them), carried over to staging.
    staged_statements: usize,
    staged_sql_bytes: usize,
}

/// The pgwire authentication posture (TD-PGWIRE-AUTH-1). Resolved ONCE at
/// startup: `security` disabled ⇒ Trust; `[security.authentication] enabled`
/// FORCES `ScramRequired` (fail-closed, mirrors Flight's
/// "coordinator present requires a credential" rule); otherwise the
/// `[security.pgwire] auth` config / `PROXIMADB_PGWIRE_AUTH` env ladder
/// applies (it can raise pgwire above the global default but never lower it).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PgwireAuthMode {
    /// Trust authentication: no credential exchange (dev / embedded default).
    #[default]
    Trust,
    /// SCRAM-SHA-256 required: a startup without a successful exchange is
    /// rejected with FATAL 28000/28P01.
    ScramRequired,
}

impl PgwireAuthMode {
    /// Resolve the effective posture (TD-PGWIRE-AUTH-1) — pure, unit-testable.
    ///
    /// Ladder: `[security.authentication] enabled` FORCES
    /// [`PgwireAuthMode::ScramRequired`] (fail-closed — mirrors Arrow Flight's
    /// "coordinator present requires a credential" rule); a `trust` request
    /// under it is warn-ignored. Otherwise the `PROXIMADB_PGWIRE_AUTH` env
    /// override wins over the `[security.pgwire] auth` config value; unknown
    /// values warn and fall back to trust. The CALLER errors at boot when the
    /// result is `ScramRequired` but no coordinator was built.
    pub fn resolve(
        auth_enabled: bool,
        env_override: Option<&str>,
        configured: Option<&str>,
    ) -> Self {
        let normalize = |value: &str| match value.trim().to_ascii_lowercase().as_str() {
            "password" | "scram" | "scram-sha-256" => Some(Self::ScramRequired),
            "trust" => Some(Self::Trust),
            _ => None,
        };
        let env_mode = env_override.and_then(normalize);
        if let Some(value) = env_override
            && env_mode.is_none()
        {
            tracing::warn!(
                value = %value,
                "ignoring unknown PROXIMADB_PGWIRE_AUTH value (expected 'trust' or 'password')"
            );
        }
        if auth_enabled {
            if env_mode == Some(Self::Trust) || configured.map(normalize) == Some(Some(Self::Trust))
            {
                tracing::warn!(
                    "pgwire auth downgrade to trust ignored: [security.authentication] \
                     enabled forces SCRAM-SHA-256 on pgwire (TD-PGWIRE-AUTH-1)"
                );
            }
            return Self::ScramRequired;
        }
        env_mode
            .or_else(|| configured.and_then(normalize))
            .unwrap_or(Self::Trust)
    }
}

/// A transaction-control statement classified for execution
/// (ADR-018 P2.D / TD-076).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TransactionControl {
    /// `BEGIN` / `START TRANSACTION`.
    Begin { read_only: Option<bool> },
    /// `COMMIT` / `END`.
    Commit,
    /// `ROLLBACK` / `ABORT`.
    Rollback,
    /// `SET TRANSACTION [characteristics]` (`session` false: the current
    /// transaction's; outside one, a WARNING and nothing else) /
    /// `SET SESSION CHARACTERISTICS AS TRANSACTION [characteristics]`
    /// (`session` true: the default of every later transaction of the
    /// session). Carries the READ ONLY/WRITE flag (`None` = unchanged).
    /// ISOLATION LEVEL READ COMMITTED is accepted-and-ignored (it IS the
    /// semantics P2.D provides); other levels decline.
    SetTransaction {
        read_only: Option<bool>,
        session: bool,
    },
}

/// What one statement means for transaction state: real control to execute,
/// or a recognized-but-unsupported form that must fail closed with the
/// carried reason — never silently ignored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TransactionStatement {
    Control(TransactionControl),
    Unsupported(String),
}

/// True when the whitespace-tokenized tail grants the READ ONLY/WRITE mode we
/// honor. Returns `Err(reason)` for modes we cannot claim (SERIALIZABLE,
/// REPEATABLE READ, DEFERRABLE) — an honest Unsupported, not a silent accept.
fn parse_transaction_mode_tail(words: &[&str]) -> Result<Option<bool>, String> {
    let mut read_only = None;
    let mut index = 0;
    while index < words.len() {
        match words[index] {
            "READ" => {
                let next = words.get(index + 1).copied().unwrap_or_default();
                match next {
                    "ONLY" => {
                        read_only = Some(true);
                        index += 2;
                    }
                    "WRITE" => {
                        read_only = Some(false);
                        index += 2;
                    }
                    // A bare/dangling READ (e.g. "BEGIN READ", "BEGIN READ
                    // FROB") is a syntax error in PostgreSQL — fail closed
                    // instead of silently granting a read-write BEGIN. (The
                    // "READ" inside ISOLATION LEVEL READ <level> never starts
                    // this arm: it arrives via the ISOLATION arm below.)
                    _ => {
                        return Err("syntax error in transaction mode (expected READ ONLY | \
                             READ WRITE | ISOLATION LEVEL ...)"
                            .to_string());
                    }
                }
            }
            "ISOLATION" => {
                // ISOLATION LEVEL <level>
                let level = words.get(index + 2).copied().unwrap_or_default();
                if level != "READ" {
                    return Err(
                        "only ISOLATION LEVEL READ COMMITTED is provided (ADR-018 P2.D; \
                         real MVCC is Phase 3)"
                            .to_string(),
                    );
                }
                // Validate the level itself — "ISOLATION LEVEL READ FROB" is a
                // syntax error, not a silent accept.
                let _ = words
                    .get(index + 3)
                    .copied()
                    .filter(|l| *l == "COMMITTED" || *l == "UNCOMMITTED")
                    .ok_or_else(|| {
                        "unsupported ISOLATION LEVEL (only READ COMMITTED is provided; \
                     real MVCC is Phase 3)"
                            .to_string()
                    })?;
                index += 4;
            }
            "WORK" | "TRANSACTION" | "DEFERRABLE" => {
                // DEFERRABLE is a no-op under READ COMMITTED.
                index += 1;
            }
            "NOT" if words.get(index + 1).copied() == Some("DEFERRABLE") => {
                index += 2;
            }
            other => {
                return Err(unsupported_mode_reason(other));
            }
        }
    }
    Ok(read_only)
}

/// Heap-backed reason for an unsupported transaction mode (the caller-facing
/// `Unsupported` carries String — a leaked &'static str per statement is not
/// acceptable).
fn unsupported_mode_reason(mode: &str) -> String {
    format!("unsupported transaction mode `{mode}` (ADR-018 P2.D)")
}

/// Bounds of a staged transaction (mirrors the P2.D buffer: an unbounded
/// transaction could OOM the process). Exceeding either is 54000 and aborts.
const TRANSACTION_MAX_ENTRIES: usize = 10_000;
const TRANSACTION_MAX_BYTES: usize = 8 * 1024 * 1024;

/// Characteristics of one connection's transaction (ADR-018 P2.D). The
/// write set itself lives in `staged` (a `StagedDmlTransaction`).
#[derive(Default)]
struct TransactionBuffer {
    read_only: bool,
    /// The session's default transaction characteristics (`SET SESSION
    /// CHARACTERISTICS AS TRANSACTION READ ONLY|WRITE`): every later `BEGIN`
    /// without its own mode starts this way, until changed again.
    session_default_read_only: Option<bool>,
}

impl TransactionBuffer {
    fn clear(&mut self) {
        self.read_only = false;
    }
}

/// An atomic COMMIT whose outcome is unknown (SQLSTATE 08007, sent as FATAL).
/// Propagating it ends the connection (ADR-095 review F2).
#[derive(Debug)]
struct AtomicCommitFatal(String);

impl std::fmt::Display for AtomicCommitFatal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "atomic COMMIT outcome unknown; connection closed: {}",
            self.0
        )
    }
}

impl std::error::Error for AtomicCommitFatal {}

/// Outcome of [`PostgresProtocol::execute_autocommit_dml`]: an ordinary
/// statement error (mapped by the caller as before) or a failure of the atomic
/// commit machinery (mapped by `send_autocommit_atomic_failure`).
enum AutocommitFailure {
    Statement(anyhow::Error),
    Atomic(crate::services::atomic_txn::AtomicTxnError),
}

/// SQLSTATE for a failed DmlService statement: a typed relational integrity
/// violation (TD-DML-1) maps to its PostgreSQL class (23505 unique, 23503
/// foreign key, 23514 check, 21000 cardinality); anything else keeps the
/// call site's historical `fallback`. A write refused for a spill backlog
/// (nothing written, retryable) is 53000.
fn dml_error_sqlstate(err: &anyhow::Error, fallback: &'static str) -> &'static str {
    if err.chain().any(|cause| {
        cause
            .downcast_ref::<crate::services::record_spill::SpillBacklogFull>()
            .is_some()
    }) {
        return "53000";
    }
    if let Some(violation) =
        proximadb_catalog::relational::find_relational_constraint_violation(err)
    {
        return violation.sqlstate();
    }
    // A table the tenant cannot see reads as missing (typed); otherwise a
    // missing column or table is read from the producers' own messages.
    if proximadb_catalog::TableNotVisible::is(err) {
        return "42P01";
    }
    err.chain()
        .find_map(|cause| not_found_sqlstate(&cause.to_string()))
        .unwrap_or(fallback)
}

/// The SQLSTATE of a missing column (42703) or a missing table (42P01) for
/// one error message, `None` for any other.
///
/// The executors report these as text, so the match is anchored on the
/// WHOLE message in the exact shapes their producers write (the DML/DDL
/// services' `Table 'x' does not exist` / `Column 'x' does not exist [in
/// table 'y']`, the catalog's `Column 'x' not found [in table 'y']`, the
/// relational frontend's `table not found: x` /
/// `column not found: x`, DataFusion's `Schema error: No field named …`,
/// PostgreSQL's `relation "x" does not exist`). A word inside a user value
/// (`'table not found'` in a failed INSERT) never matches: the message must
/// BE the producer's, from its first character.
fn not_found_sqlstate(message: &str) -> Option<&'static str> {
    static PATTERNS: std::sync::LazyLock<Vec<(regex::Regex, &'static str)>> =
        std::sync::LazyLock::new(|| {
            let ident = r#"[^'"\s]+"#;
            [
                (
                    format!(r#"^(?i:column) '{ident}' does not exist( (in|on) table '{ident}')?$"#),
                    "42703",
                ),
                (
                    format!(r#"^vector column '{ident}' does not exist on table '{ident}'$"#),
                    "42703",
                ),
                (format!(r#"^column not found: {ident}$"#), "42703"),
                (
                    format!(r#"^Column '{ident}' not found( in table '{ident}'| in schema)?$"#),
                    "42703",
                ),
                (
                    format!(r#"^column "{ident}"( of relation "{ident}")? does not exist$"#),
                    "42703",
                ),
                (r"^Schema error: No field named ".to_string(), "42703"),
                (format!(r#"^Table '{ident}' does not exist$"#), "42P01"),
                (format!(r#"^table not found: {ident}$"#), "42P01"),
                (format!(r#"^relation "{ident}" does not exist$"#), "42P01"),
            ]
            .into_iter()
            .filter_map(|(pattern, code)| regex::Regex::new(&pattern).ok().map(|re| (re, code)))
            .collect()
        });
    match_sqlstate(message, &PATTERNS)
}

/// The SQLSTATE of an execution error: the first cause in its chain that is
/// a missing column or table (see [`not_found_sqlstate`]), else XX000.
/// Only the classification reads the chain; the client is sent the error's
/// own message, never its internal causes.
fn execution_error_sqlstate(error: &anyhow::Error) -> &'static str {
    if error.is::<LegacySelectUnsupported>() {
        return "0A000";
    }
    // A typed violation (a WHERE whose constant arithmetic overflows: 22003;
    // a zero divisor: 22012) carries its PostgreSQL class.
    if let Some(violation) =
        proximadb_catalog::relational::find_relational_constraint_violation(error)
    {
        return violation.sqlstate();
    }
    if let Some(admission) = error.downcast_ref::<SqlAdmissionError>() {
        return admission.sqlstate();
    }
    error
        .chain()
        .find_map(|cause| not_found_sqlstate(&cause.to_string()))
        .unwrap_or("XX000")
}

/// [`not_found_sqlstate`] for an error that reaches the wire as text only
/// (the relational pipeline's message), else XX000.
fn message_error_sqlstate(message: &str) -> &'static str {
    expression_error_sqlstate(message)
        .or_else(|| not_found_sqlstate(message))
        .unwrap_or("XX000")
}

/// The SQLSTATE of an expression failure the relational executor reports as
/// text — the native engine flattens its typed error into `open: expression
/// error: …` — for the two PostgreSQL codes by class: an arithmetic overflow
/// (`-CAST('-9223372036854775808' AS BIGINT)`, `i64::MIN / -1`) is 22003
/// (`bigint out of range`) and a zero divisor 22012. Matched on the WHOLE
/// message in the shape the engine writes it, so a user value inside another
/// error never reads as one.
fn expression_error_sqlstate(message: &str) -> Option<&'static str> {
    static PATTERNS: std::sync::LazyLock<Vec<(regex::Regex, &'static str)>> =
        std::sync::LazyLock::new(|| {
            [
                (
                    r"^query execution error: open: expression error: arithmetic overflow$",
                    "22003",
                ),
                (
                    r"^query execution error: open: expression error: division by zero$",
                    "22012",
                ),
            ]
            .into_iter()
            .filter_map(|(pattern, code)| regex::Regex::new(pattern).ok().map(|re| (re, code)))
            .collect()
        });
    match_sqlstate(message, &PATTERNS)
}

fn match_sqlstate(
    message: &str,
    patterns: &[(regex::Regex, &'static str)],
) -> Option<&'static str> {
    let message = message.trim();
    patterns
        .iter()
        .find_map(|(re, code)| re.is_match(message).then_some(*code))
}

/// Table names of a `TRUNCATE [TABLE] [ONLY] t[, ...] [RESTART IDENTITY |
/// CONTINUE IDENTITY] [CASCADE | RESTRICT]` statement, or `None` when `query`
/// is not a TRUNCATE.
fn parse_truncate_tables(query: &str) -> Option<Vec<String>> {
    let trimmed = query.trim().trim_end_matches(';').trim();
    let mut words = trimmed.split_whitespace();
    if !words.next()?.eq_ignore_ascii_case("TRUNCATE") {
        return None;
    }
    let rest: Vec<&str> = words.collect();
    let mut joined = rest.join(" ");
    for prefix in ["TABLE ", "ONLY "] {
        if joined.len() >= prefix.len() && joined[..prefix.len()].eq_ignore_ascii_case(prefix) {
            joined = joined[prefix.len()..].to_string();
        }
    }
    let upper = joined.to_ascii_uppercase();
    let cut = [
        " RESTART IDENTITY",
        " CONTINUE IDENTITY",
        " CASCADE",
        " RESTRICT",
    ]
    .iter()
    .filter_map(|option| upper.find(option))
    .min()
    .unwrap_or(joined.len());
    let tables: Vec<String> = joined[..cut]
        .split(',')
        .map(|table| table.trim().trim_matches('"').to_string())
        .filter(|table| !table.is_empty())
        .collect();
    Some(tables).filter(|tables| !tables.is_empty())
}

/// The three canonical pgwire DML verbs (INSERT/DELETE/UPDATE) that share
/// one pgwire execution body (`execute_dml_via_dml_service`). Carries the
/// per-verb wire differences: the misdirected-write phrase, the
/// CommandComplete tag shape, and the statement-failure mapping.
#[derive(Clone, Copy, Debug)]
enum DmlVerb {
    Insert,
    Delete,
    Update,
}

impl DmlVerb {
    fn as_str(self) -> &'static str {
        match self {
            DmlVerb::Insert => "INSERT",
            DmlVerb::Delete => "DELETE",
            DmlVerb::Update => "UPDATE",
        }
    }

    /// Phrase completing the misdirected-write message:
    /// `misdirected_write: <phrase> table '<t>' must go to pod ...`.
    fn gate_phrase(self) -> &'static str {
        match self {
            DmlVerb::Insert => "INSERT for",
            DmlVerb::Delete => "DELETE for",
            DmlVerb::Update => "UPDATE for",
        }
    }

    /// Label for the statement-failure message `"<label> failed: {e}"`.
    /// INSERT/DELETE historically rendered title-case there ("Insert
    /// failed:", "Delete failed:") — distinct from the all-caps verb used
    /// in logs and the misdirected-write gate phrase.
    fn failure_label(self) -> &'static str {
        match self {
            DmlVerb::Insert => "Insert",
            DmlVerb::Delete => "Delete",
            DmlVerb::Update => "Update",
        }
    }

    /// CommandComplete tag. INSERT follows the PostgreSQL row-count
    /// convention `INSERT 0 <rows>` (status string with a leading OID
    /// column, always 0); DELETE/UPDATE report `<VERB> <rows>`.
    fn command_tag(self, rows: u64) -> String {
        match self {
            DmlVerb::Insert => format!("INSERT 0 {rows}"),
            DmlVerb::Delete => format!("DELETE {rows}"),
            DmlVerb::Update => format!("UPDATE {rows}"),
        }
    }
}

/// Classify one statement against the transaction-control grammar.
/// `None` = not a control statement (execute normally). P2.D scope: real
/// BEGIN/COMMIT/ROLLBACK (+ SET TRANSACTION READ ONLY|WRITE, ISOLATION LEVEL
/// READ COMMITTED); savepoints and two-phase commit stay fail-closed
/// Unsupported with the reason spelled out.
fn classify_transaction_statement(query: &str) -> Option<TransactionStatement> {
    let normalized = query.trim().trim_end_matches(';').trim();
    let upper = normalized.to_ascii_uppercase();
    let words: Vec<&str> = upper.split_whitespace().collect();
    let first = words.first().copied().unwrap_or_default();
    let second = words.get(1).copied().unwrap_or_default();
    let unsupported =
        |reason: &'static str| Some(TransactionStatement::Unsupported(reason.to_string()));

    match first {
        "BEGIN" | "START" => {
            if first == "START" && second != "TRANSACTION" {
                return None;
            }
            let tail = &words[if first == "START" { 2 } else { 1 }..];
            let read_only = match parse_transaction_mode_tail(tail) {
                Ok(read_only) => read_only,
                Err(reason) => {
                    return Some(TransactionStatement::Unsupported(reason));
                }
            };
            Some(TransactionStatement::Control(TransactionControl::Begin {
                read_only,
            }))
        }
        "COMMIT" | "END" => match (second, words.len()) {
            (_, 1) => Some(TransactionStatement::Control(TransactionControl::Commit)),
            ("WORK", 2) => Some(TransactionStatement::Control(TransactionControl::Commit)),
            ("TRANSACTION", 2) => Some(TransactionStatement::Control(TransactionControl::Commit)),
            ("PREPARED", _) => {
                unsupported("two-phase commit (COMMIT PREPARED) is not supported (ADR-018 P2.D)")
            }
            ("AND", _) => unsupported("COMMIT AND CHAIN is not supported (ADR-018 P2.D)"),
            // Fail closed on an unrecognized tail: falling through to the
            // generic executor here made a typo'd COMMIT (e.g. "COMMIT
            // TRANSACTON") a silent success that committed nothing while the
            // buffered writes stranded in memory.
            other => Some(TransactionStatement::Unsupported(format!(
                "unsupported {first} tail {other:?} (ADR-018 P2.D)"
            ))),
        },
        "ROLLBACK" | "ABORT" => match (second, words.len()) {
            (_, 1) => Some(TransactionStatement::Control(TransactionControl::Rollback)),
            ("WORK", 2) => Some(TransactionStatement::Control(TransactionControl::Rollback)),
            ("TRANSACTION", 2) => Some(TransactionStatement::Control(TransactionControl::Rollback)),
            ("TO", _) => unsupported(
                "SAVEPOINT/ROLLBACK TO SAVEPOINT is not supported yet (ADR-018 P2.D \
                 defers savepoints to Phase 3)",
            ),
            ("PREPARED", _) => {
                unsupported("two-phase commit (ROLLBACK PREPARED) is not supported (ADR-018 P2.D)")
            }
            ("AND", _) => unsupported("ROLLBACK AND [NO] CHAIN is not supported (ADR-018 P2.D)"),
            other => Some(TransactionStatement::Unsupported(format!(
                "unsupported {first} tail {other:?} (ADR-018 P2.D)"
            ))),
        },
        "SAVEPOINT" | "RELEASE" => unsupported(
            "SAVEPOINT/RELEASE is not supported yet (ADR-018 P2.D defers \
             savepoints to Phase 3)",
        ),
        "PREPARE" if second == "TRANSACTION" => {
            unsupported("two-phase commit (PREPARE TRANSACTION) is not supported (ADR-018 P2.D)")
        }
        "SET" => {
            let session_characteristics = words.as_slice().starts_with(&[
                "SET",
                "SESSION",
                "CHARACTERISTICS",
                "AS",
                "TRANSACTION",
            ]);
            if second == "CONSTRAINTS" {
                return unsupported(
                    "SET CONSTRAINTS is not supported (constraint deferral is not implemented)",
                );
            }
            if second != "TRANSACTION" && !session_characteristics {
                return None;
            }
            let read_only = match parse_transaction_mode_tail(
                &words[if session_characteristics { 5 } else { 2 }..],
            ) {
                Ok(read_only) => read_only,
                Err(reason) => {
                    return Some(TransactionStatement::Unsupported(reason));
                }
            };
            Some(TransactionStatement::Control(
                TransactionControl::SetTransaction {
                    read_only,
                    session: session_characteristics,
                },
            ))
        }
        _ => None,
    }
}

/// `sql` without its leading whitespace and SQL comments: `-- …` to the end
/// of the line and `/* … */` blocks, which nest as in PostgreSQL. An
/// unterminated block is left in place for the dispatcher to reject.
///
/// Health checks send comment-only statements (pgx `Ping()` sends
/// `-- ping`), and tools prefix statements with comments; the dispatcher
/// classifies by the first word, so it must see past them.
fn strip_leading_sql_comments(sql: &str) -> &str {
    let mut rest = sql;
    loop {
        rest = rest.trim_start();
        if let Some(after) = rest.strip_prefix("--") {
            rest = match after.find('\n') {
                Some(end) => &after[end + 1..],
                None => "",
            };
            continue;
        }
        if rest.starts_with("/*") {
            let bytes = rest.as_bytes();
            let mut depth = 0usize;
            let mut i = 0usize;
            let mut end = None;
            while i + 1 < bytes.len() {
                if bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                    if depth == 0 {
                        end = Some(i);
                        break;
                    }
                } else {
                    i += 1;
                }
            }
            match end {
                Some(end) => {
                    rest = &rest[end..];
                    continue;
                }
                None => return rest,
            }
        }
        return rest;
    }
}

/// Whether a classified transaction statement is allowed to end a failed
/// (`25P02`) transaction block: PostgreSQL allows only `COMMIT` (which rolls
/// back) and `ROLLBACK`. `BEGIN` and `SET TRANSACTION` must be rejected with
/// `25P02` so they cannot mutate the transaction's characteristics or mask the
/// aborted state.
fn ends_failed_transaction(statement: &Option<TransactionStatement>) -> bool {
    matches!(
        statement,
        Some(TransactionStatement::Control(
            TransactionControl::Commit | TransactionControl::Rollback
        ))
    )
}

/// Where the tokenizer's line-and-column locations are in the text. Walks the
/// text once, forward: locations are asked for in the order the tokens come,
/// so a long statement with many placeholders costs one pass and not one per
/// placeholder.
struct ByteLocations<'a> {
    chars: std::str::Chars<'a>,
    byte: usize,
    line: u64,
    column: u64,
}

impl<'a> ByteLocations<'a> {
    fn new(sql: &'a str) -> Self {
        Self {
            chars: sql.chars(),
            byte: 0,
            line: 1,
            column: 1,
        }
    }

    /// The byte offset of a location the tokenizer has not been passed yet.
    /// `None` where the location is past the end of the text.
    fn seek(&mut self, location: sqlparser::tokenizer::Location) -> Option<usize> {
        while (self.line, self.column) < (location.line, location.column) {
            let character = self.chars.next()?;
            self.byte += character.len_utf8();
            if character == '\n' {
                self.line += 1;
                self.column = 1;
            } else {
                self.column += 1;
            }
        }
        Some(self.byte)
    }
}

fn tokenize_sql(
    sql: &str,
) -> std::result::Result<
    Vec<sqlparser::tokenizer::TokenWithSpan>,
    sqlparser::tokenizer::TokenizerError,
> {
    sqlparser::tokenizer::Tokenizer::new(&sqlparser::dialect::GenericDialect {}, sql)
        .tokenize_with_location()
}

/// Whether `sql` holds no statement once comments, whitespace and semicolons
/// are gone: PostgreSQL answers it with EmptyQueryResponse.
fn is_empty_sql_statement(sql: &str) -> bool {
    use sqlparser::tokenizer::Token;
    match tokenize_sql(sql) {
        Ok(tokens) => tokens.iter().all(|t| {
            matches!(
                t.token,
                Token::EOF | Token::Whitespace(_) | Token::SemiColon
            )
        }),
        Err(_) => false,
    }
}

/// `sql` with leading/trailing comments, whitespace and semicolons trimmed and
/// enclosing pairs of parentheses removed when they enclose the whole
/// statement (`(SELECT 1)`, `(/* inner */ SELECT 1)`, `(SELECT 1) -- tail`,
/// `(SELECT 1 -- it's\n)`), repeatedly. Token-driven so quotes and comments
/// cannot confuse the parenthesis balance.
///
/// One pass: each opening parenthesis is matched with its closing one once,
/// and a pair is removed while the outermost opening one closes at the end.
/// Matching afresh for every pair made `(((… SELECT 1 …)))` quadratic: 4.5 s
/// for 20,000 pairs. Past [`MAX_PARENTHESIS_NESTING`] pairs nothing is
/// removed, and the SELECT path refuses the statement with 54001.
///
/// [`MAX_PARENTHESIS_NESTING`]: super::relational_pipeline::MAX_PARENTHESIS_NESTING
fn unwrap_parenthesized_statement(sql: &str) -> &str {
    use sqlparser::tokenizer::Token;

    let Ok(tokens) = tokenize_sql(sql) else {
        return sql.trim();
    };
    let mut locations = ByteLocations::new(sql);
    let significant: Vec<&sqlparser::tokenizer::TokenWithSpan> = tokens
        .iter()
        .filter(|t| !matches!(t.token, Token::EOF | Token::Whitespace(_)))
        .collect();
    let mut start = 0usize;
    let mut end = significant.len();
    // Strip leading/trailing empty statement semicolons (`; SELECT 1`, `SELECT 1;;`).
    while start < end && matches!(significant[start].token, Token::SemiColon) {
        start += 1;
    }
    while start < end && matches!(significant[end - 1].token, Token::SemiColon) {
        end -= 1;
    }
    // `closing[i]`: where the parenthesis opened at `i` closes, if it does.
    let mut closing = vec![None; significant.len()];
    let mut open = Vec::new();
    for (index, token) in significant.iter().enumerate().take(end).skip(start) {
        match token.token {
            Token::LParen => open.push(index),
            Token::RParen => {
                if let Some(opened) = open.pop() {
                    closing[opened] = Some(index);
                }
            }
            _ => {}
        }
    }
    // Past the bound, nothing is taken away: the statement stays as written.
    let (outer_start, outer_end) = (start, end);
    while start + 1 < end && closing[start] == Some(end - 1) {
        start += 1;
        end -= 1;
    }
    if start - outer_start > super::relational_pipeline::MAX_PARENTHESIS_NESTING {
        (start, end) = (outer_start, outer_end);
    }
    if start >= end {
        return "";
    }
    match (
        locations.seek(significant[start].span.start),
        locations.seek(significant[end - 1].span.end),
    ) {
        (Some(lo), Some(hi)) if lo <= hi && hi <= sql.len() => &sql[lo..hi],
        _ => sql.trim(),
    }
}

/// The statement the dispatcher routes: leading/trailing comments and
/// semicolons stripped and enclosing pairs of parentheses removed.
fn dispatchable_statement(sql: &str) -> &str {
    unwrap_parenthesized_statement(strip_leading_sql_comments(sql))
}

/// Whether `screened_upper` begins as a `SELECT` or `WITH` query, including
/// parenthesised set operations and limits such as `(SELECT 1) UNION SELECT 2`
/// and `(SELECT 1) LIMIT 1`.
fn starts_as_select_or_with(screened_upper: &str) -> bool {
    let trimmed = screened_upper.trim_start_matches(|c: char| c.is_ascii_whitespace() || c == '(');
    trimmed.starts_with("SELECT") || trimmed.starts_with("WITH")
}

/// Whether the first significant SQL token of `sql` (past comments and
/// whitespace) is the unquoted keyword `SHOW`.
fn is_show_statement(sql: &str) -> bool {
    use sqlparser::keywords::Keyword;
    use sqlparser::tokenizer::Token;

    let Ok(tokens) = tokenize_sql(sql) else {
        return false;
    };
    tokens
        .iter()
        .find(|t| {
            !matches!(
                t.token,
                Token::EOF | Token::Whitespace(_) | Token::SemiColon
            )
        })
        .is_some_and(|t| {
            matches!(
                &t.token,
                Token::Word(w) if w.quote_style.is_none() && w.keyword == Keyword::SHOW
            )
        })
}

/// Validate a PostgreSQL `SHOW` command and return the normalized setting
/// target (`ALL`, `TRANSACTION ISOLATION LEVEL`, or a single optionally
/// dotted identifier). Returns `None` for malformed forms such as
/// `SHOW x AS timezone` or bare `SHOW`, which must error with `42601`.
fn parse_show_setting(sql: &str) -> Option<String> {
    use sqlparser::keywords::Keyword;
    use sqlparser::tokenizer::Token;

    let tokens = tokenize_sql(sql).ok()?;
    let mut sig: Vec<&Token> = tokens
        .iter()
        .map(|t| &t.token)
        .filter(|t| !matches!(t, Token::EOF | Token::Whitespace(_)))
        .collect();
    while matches!(sig.first(), Some(Token::SemiColon)) {
        sig.remove(0);
    }
    while matches!(sig.last(), Some(Token::SemiColon)) {
        sig.pop();
    }
    let Some(Token::Word(first)) = sig.first() else {
        return None;
    };
    if first.quote_style.is_some() || first.keyword != Keyword::SHOW {
        return None;
    }
    let rest = &sig[1..];
    match rest {
        [Token::Word(w)] => Some(w.value.clone()),
        [Token::Word(a), Token::Period, Token::Word(b)] => Some(format!("{}.{}", a.value, b.value)),
        // The two-word forms PostgreSQL accepts: `SHOW TIME ZONE` is `SHOW
        // timezone`, and `SHOW TRANSACTION ISOLATION LEVEL` the isolation
        // level (below). `SHOW TRANSACTION ISOLATION` is a syntax error there
        // (42601, PostgreSQL 14.25), and so here.
        [Token::Word(a), Token::Word(b)]
            if a.quote_style.is_none()
                && b.quote_style.is_none()
                && a.value.eq_ignore_ascii_case("TIME")
                && b.value.eq_ignore_ascii_case("ZONE") =>
        {
            Some("timezone".to_string())
        }
        [Token::Word(a), Token::Word(b), Token::Word(c)]
            if a.quote_style.is_none()
                && b.quote_style.is_none()
                && c.quote_style.is_none()
                && a.value.eq_ignore_ascii_case("TRANSACTION")
                && b.value.eq_ignore_ascii_case("ISOLATION")
                && c.value.eq_ignore_ascii_case("LEVEL") =>
        {
            Some("TRANSACTION ISOLATION LEVEL".to_string())
        }
        _ => None,
    }
}

/// The server's version string: what `SELECT version()` answers on every path,
/// the engine's FROM-less SELECT included.
pub(crate) const PGWIRE_SERVER_VERSION: &str =
    "PostgreSQL 16.0 (ProximaDB 0.2.0 pgwire compatible)";

/// The parameters a Bind message can carry: its count is sixteen bits.
const MAX_PARAMETERS: usize = u16::MAX as usize;

/// A query the dispatcher answers with one text value before any executor
/// runs (`SHOW` translated to `SELECT … AS server_version`, `version()`,
/// `current_schema()`, …). One parse-tree classifier serves Execute, Describe,
/// and the portal fast paths, so every path agrees on the answer and its column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SingleValueQuery {
    ServerVersion,
    Version,
    ServerEncoding,
    ClientEncoding,
    TimeZone,
    SearchPath,
    CurrentSchema,
    CurrentDatabase,
    CurrentUser,
    SessionUser,
    MaxIndexKeys,
    DefaultTransactionIsolation,
}

impl SingleValueQuery {
    /// Classify a statement by its SQL parse tree, returning the variant and
    /// the column name to emit (honoring any explicit alias, folded as
    /// PostgreSQL folds identifiers).
    ///
    /// `from_show` says the statement is what the translator made of a
    /// validated `SHOW`: `SELECT '<value>' AS <setting>`. Only such a statement
    /// is matched by those setting aliases (`SELECT 1 AS timezone` stays the
    /// engine's).
    fn classify(query: &str, from_show: bool) -> Option<(Self, String)> {
        use sqlparser::ast::{
            BinaryOperator, Expr, FunctionArguments, GroupByExpr, Ident, ObjectNamePart,
            SelectItem, SetExpr, Statement, TableFactor, Value,
        };
        use sqlparser::dialect::GenericDialect;
        use sqlparser::parser::Parser;

        let fold_alias = |ident: &Ident| -> String {
            if ident.quote_style.is_some() {
                ident.value.clone()
            } else {
                ident.value.to_ascii_lowercase()
            }
        };

        let statements = match Parser::parse_sql(&GenericDialect {}, query) {
            Ok(statements) => statements,
            Err(_) => {
                // `sqlparser 0.63` rejects `SELECT pg_catalog.session_user()`
                // because `SESSION_USER` is parsed as a keyword expression,
                // whereas PostgreSQL accepts schema-qualified `pg_catalog.session_user()`.
                return Self::classify_qualified_session_user_call(query);
            }
        };
        let mut iter = statements.into_iter();
        let (Some(Statement::Query(mut top)), None) = (iter.next(), iter.next()) else {
            return None;
        };
        // Unwrap any outer parenthesised query wrapper without clauses. An
        // `ORDER BY` is kept for the settings lookup, whose one row it leaves
        // as it is.
        let mut order_by = Vec::new();
        let select = loop {
            if top.with.is_some()
                || top.limit_clause.is_some()
                || top.fetch.is_some()
                || !top.pipe_operators.is_empty()
            {
                return None;
            }
            if let Some(ordering) = top.order_by.take() {
                let sqlparser::ast::OrderByKind::Expressions(exprs) = ordering.kind else {
                    return None;
                };
                order_by.extend(exprs.into_iter().map(|order| order.expr));
            }
            match *top.body {
                SetExpr::Select(sel) => break sel,
                SetExpr::Query(inner) => top = inner,
                _ => return None,
            }
        };
        // `DISTINCT` (not `DISTINCT ON`) and a `GROUP BY` of the column itself
        // are likewise kept for the settings lookup alone.
        let distinct = match &select.distinct {
            None => false,
            Some(sqlparser::ast::Distinct::Distinct) => true,
            Some(_) => return None,
        };
        let group_by = match &select.group_by {
            GroupByExpr::Expressions(exprs, mods) if mods.is_empty() => exprs.clone(),
            _ => return None,
        };
        if select.into.is_some() || select.having.is_some() || select.projection.len() != 1 {
            return None;
        }
        let (expr, alias) = match &select.projection[0] {
            SelectItem::UnnamedExpr(expr) => (expr, None),
            SelectItem::ExprWithAlias { expr, alias } => {
                // PostgreSQL column aliases are unquoted or double-quoted
                // identifiers, never single-quoted string literals (`SELECT
                // version() 'garbage'` is a syntax error in PostgreSQL).
                if !matches!(alias.quote_style, None | Some('"')) {
                    return None;
                }
                (expr, Some(fold_alias(alias)))
            }
            _ => return None,
        };

        // 1. FROM-less one-value queries (SHOW translation or driver session functions).
        // An unquoted name is folded; a quoted one names exactly what it says.
        let names = |ident: &Ident, name: &str| {
            if ident.quote_style.is_some() {
                ident.value == name
            } else {
                ident.value.eq_ignore_ascii_case(name)
            }
        };
        if select.from.is_empty() {
            if select.selection.is_some()
                || distinct
                || !group_by.is_empty()
                || !order_by.is_empty()
            {
                return None;
            }
            if from_show
                && let Expr::Value(val) = expr
                && matches!(val.value, Value::SingleQuotedString(_))
                && let Some(ref alias_name) = alias
            {
                let variant = match alias_name.as_str() {
                    "server_version" => Some(Self::ServerVersion),
                    "server_encoding" => Some(Self::ServerEncoding),
                    "client_encoding" => Some(Self::ClientEncoding),
                    "timezone" => Some(Self::TimeZone),
                    "search_path" => Some(Self::SearchPath),
                    _ => None,
                };
                if let Some(v) = variant {
                    return Some((v, v.column().to_string()));
                }
            }
            let Expr::Function(func) = expr else {
                return None;
            };
            if !matches!(func.parameters, FunctionArguments::None)
                || func.over.is_some()
                || func.filter.is_some()
                || !func.within_group.is_empty()
            {
                return None;
            }
            let idents: Option<Vec<&Ident>> = func
                .name
                .0
                .iter()
                .map(|part| match part {
                    ObjectNamePart::Identifier(id) => Some(id),
                    _ => None,
                })
                .collect();
            let idents = idents?;
            match &func.args {
                FunctionArguments::None => {
                    // Bare SQL-standard keywords `CURRENT_USER` / `SESSION_USER`
                    // (no schema prefix, unquoted).
                    let [id] = idents.as_slice() else {
                        return None;
                    };
                    if id.quote_style.is_some() {
                        return None;
                    }
                    if id.value.eq_ignore_ascii_case("current_user") {
                        return Some((
                            Self::CurrentUser,
                            alias.unwrap_or_else(|| "current_user".to_string()),
                        ));
                    }
                    if id.value.eq_ignore_ascii_case("session_user") {
                        return Some((
                            Self::SessionUser,
                            alias.unwrap_or_else(|| "session_user".to_string()),
                        ));
                    }
                    return None;
                }
                FunctionArguments::List(list)
                    if list.args.is_empty()
                        && list.clauses.is_empty()
                        && list.duplicate_treatment.is_none() =>
                {
                    let (qualified_pg_catalog, fn_ident) = match idents.as_slice() {
                        [name] => (false, *name),
                        [schema, name] if names(schema, "pg_catalog") => (true, *name),
                        _ => return None,
                    };
                    if names(fn_ident, "version") {
                        return Some((
                            Self::Version,
                            alias.unwrap_or_else(|| "version".to_string()),
                        ));
                    }
                    if names(fn_ident, "current_schema") {
                        return Some((
                            Self::CurrentSchema,
                            alias.unwrap_or_else(|| "current_schema".to_string()),
                        ));
                    }
                    if names(fn_ident, "current_database") {
                        return Some((
                            Self::CurrentDatabase,
                            alias.unwrap_or_else(|| "current_database".to_string()),
                        ));
                    }
                    if qualified_pg_catalog && names(fn_ident, "session_user") {
                        return Some((
                            Self::SessionUser,
                            alias.unwrap_or_else(|| "session_user".to_string()),
                        ));
                    }
                    return None;
                }
                _ => return None,
            }
        }

        // 2. The two `pg_settings` lookups drivers send:
        //    `SELECT setting FROM [pg_catalog.]pg_settings WHERE name = '<setting>'`.
        if select.from.len() != 1 || !select.from[0].joins.is_empty() {
            return None;
        }
        let TableFactor::Table {
            name: table_name,
            alias: table_alias,
            ..
        } = &select.from[0].relation
        else {
            return None;
        };
        let table_parts: Option<Vec<&Ident>> = table_name
            .0
            .iter()
            .map(|part| match part {
                ObjectNamePart::Identifier(id) => Some(id),
                _ => None,
            })
            .collect();
        let table_parts = table_parts?;
        let is_pg_settings = match table_parts.as_slice() {
            [tbl] => names(tbl, "pg_settings"),
            [schema, tbl] => names(schema, "pg_catalog") && names(tbl, "pg_settings"),
            _ => false,
        };
        if !is_pg_settings {
            return None;
        }
        let folded = |id: &Ident| {
            if id.quote_style.is_some() {
                id.value.clone()
            } else {
                id.value.to_ascii_lowercase()
            }
        };
        let allowed_qual = |q: &Ident| match table_alias {
            Some(alias) => folded(q) == folded(&alias.name),
            None => names(q, "pg_settings"),
        };
        let is_col = |e: &Expr, expected: &str| -> bool {
            match e {
                Expr::Identifier(id) => names(id, expected),
                Expr::CompoundIdentifier(parts) => match parts.as_slice() {
                    [q, col] => allowed_qual(q) && names(col, expected),
                    [s, q, col] => {
                        table_alias.is_none()
                            && names(s, "pg_catalog")
                            && names(q, "pg_settings")
                            && names(col, expected)
                    }
                    _ => false,
                },
                _ => false,
            }
        };
        if !is_col(expr, "setting") {
            return None;
        }
        // One row, which `DISTINCT`, a `GROUP BY setting` and an `ORDER BY` of
        // the table's two columns (or of the one result column) leave as it is.
        if !group_by.iter().all(|e| is_col(e, "setting"))
            || !order_by.iter().all(|e| {
                is_col(e, "setting")
                    || is_col(e, "name")
                    || matches!(e, Expr::Value(v) if matches!(&v.value, Value::Number(n, _) if n == "1"))
            })
        {
            return None;
        }
        let _ = distinct;
        let Some(Expr::BinaryOp {
            left,
            op: BinaryOperator::Eq,
            right,
        }) = &select.selection
        else {
            return None;
        };
        // The setting's name is a string literal of any PostgreSQL quoting
        // (`'…'`, `E'…'`, `$$…$$`, `U&'…'`, `N'…'`), or a cast of one to a
        // string type (`'max_index_keys'::text`).
        fn setting_literal(e: &Expr) -> Option<&str> {
            match e {
                Expr::Value(v) => match &v.value {
                    Value::SingleQuotedString(s)
                    | Value::EscapedStringLiteral(s)
                    | Value::UnicodeStringLiteral(s)
                    | Value::NationalStringLiteral(s) => Some(s.as_str()),
                    Value::DollarQuotedString(s) => Some(s.value.as_str()),
                    _ => None,
                },
                Expr::Cast {
                    expr, data_type, ..
                } if matches!(
                    data_type,
                    sqlparser::ast::DataType::Text
                        | sqlparser::ast::DataType::Varchar(None)
                        | sqlparser::ast::DataType::CharacterVarying(None)
                ) || matches!(
                    data_type,
                    sqlparser::ast::DataType::Custom(name, modifiers)
                        if modifiers.is_empty() && name.to_string().eq_ignore_ascii_case("name")
                ) =>
                {
                    setting_literal(expr)
                }
                Expr::Nested(inner) => setting_literal(inner),
                _ => None,
            }
        }
        let setting_name = if is_col(left, "name") {
            setting_literal(right)
        } else if is_col(right, "name") {
            setting_literal(left)
        } else {
            None
        }?;
        let col = alias.unwrap_or_else(|| "setting".to_string());
        match setting_name {
            "max_index_keys" => Some((Self::MaxIndexKeys, col)),
            "default_transaction_isolation" => Some((Self::DefaultTransactionIsolation, col)),
            _ => None,
        }
    }

    /// Token-level match exclusively for `SELECT pg_catalog.session_user() [AS alias]`,
    /// which PostgreSQL accepts but `sqlparser 0.63` refuses to parse because
    /// `SESSION_USER` is a reserved keyword.
    fn classify_qualified_session_user_call(query: &str) -> Option<(Self, String)> {
        use sqlparser::keywords::Keyword;
        use sqlparser::tokenizer::Token;

        let tokens = tokenize_sql(query).ok()?;
        let mut sig: Vec<&Token> = tokens
            .iter()
            .map(|t| &t.token)
            .filter(|t| !matches!(t, Token::EOF | Token::Whitespace(_)))
            .collect();
        while matches!(sig.first(), Some(Token::SemiColon)) {
            sig.remove(0);
        }
        while matches!(sig.last(), Some(Token::SemiColon)) {
            sig.pop();
        }
        let is_word = |tok: &Token, expected: &str| matches!(tok, Token::Word(w) if if w.quote_style.is_some() { w.value == expected } else { w.value.eq_ignore_ascii_case(expected) });
        if sig.len() < 6 {
            return None;
        }
        let matches_head = matches!(sig[0], Token::Word(w) if w.quote_style.is_none() && w.keyword == Keyword::SELECT)
            && is_word(sig[1], "pg_catalog")
            && matches!(sig[2], Token::Period)
            && is_word(sig[3], "session_user")
            && matches!(sig[4], Token::LParen)
            && matches!(sig[5], Token::RParen);
        if !matches_head {
            return None;
        }
        let fold_word = |w: &sqlparser::tokenizer::Word| -> String {
            if w.quote_style.is_some() {
                w.value.clone()
            } else {
                w.value.to_ascii_lowercase()
            }
        };
        match &sig[6..] {
            [] => Some((Self::SessionUser, "session_user".to_string())),
            [Token::Word(w)] if w.quote_style.is_some() || w.keyword == Keyword::NoKeyword => {
                Some((Self::SessionUser, fold_word(w)))
            }
            [Token::Word(as_kw), Token::Word(w)]
                if as_kw.quote_style.is_none() && as_kw.keyword == Keyword::AS =>
            {
                Some((Self::SessionUser, fold_word(w)))
            }
            _ => None,
        }
    }

    /// The default name of the one text column the answer carries.
    fn column(self) -> &'static str {
        match self {
            Self::ServerVersion => "server_version",
            Self::Version => "version",
            Self::ServerEncoding => "server_encoding",
            Self::ClientEncoding => "client_encoding",
            Self::TimeZone => "timezone",
            Self::SearchPath => "search_path",
            Self::CurrentSchema => "current_schema",
            Self::CurrentDatabase => "current_database",
            Self::CurrentUser => "current_user",
            Self::SessionUser => "session_user",
            Self::MaxIndexKeys | Self::DefaultTransactionIsolation => "setting",
        }
    }
}

/// What the dispatcher does with a statement no executor claimed.
///
/// The dispatcher used to answer `OK` to every such statement, so a typo
/// (`SELEC * FROM emp`) or a statement ProximaDB does not implement read as
/// a success that did nothing. Only the session statements drivers and
/// pools send on their own are still accepted, each with PostgreSQL's
/// command tag; everything else is an error.
#[derive(Debug, Clone, PartialEq, Eq)]
enum UnroutedStatement {
    /// The empty string the translator leaves for a `SET` inside a batch.
    Empty,
    /// `SET name = value` / `SET name TO value` (the extended protocol).
    Set,
    /// `SHOW name` (the extended protocol; the simple path translates it).
    Show,
    /// Accepted without effect, answered with this command tag:
    /// connection-reset and maintenance statements whose effect ProximaDB
    /// has no state for (`RESET`, `DISCARD`, `DEALLOCATE`, `CLOSE`,
    /// `UNLISTEN`, `ANALYZE`, `VACUUM`).
    Accepted(&'static str),
    /// A PostgreSQL statement ProximaDB does not implement (SQLSTATE 0A000).
    Unsupported(String),
    /// Not a statement ProximaDB or PostgreSQL knows (SQLSTATE 42601).
    Unrecognized(String),
}

/// Classify a statement that reached the end of the dispatcher.
fn classify_unrouted_statement(query: &str) -> UnroutedStatement {
    let normalized = query.trim().trim_end_matches(';').trim();
    let upper = normalized.to_ascii_uppercase();
    let mut words = upper.split_whitespace();
    let Some(first) = words.next() else {
        return UnroutedStatement::Empty;
    };
    let second = words.next().unwrap_or_default();
    let first_word = normalized
        .split_whitespace()
        .next()
        .unwrap_or_default()
        .to_string();
    match first {
        "SET" => UnroutedStatement::Set,
        "SHOW" => UnroutedStatement::Show,
        "RESET" => UnroutedStatement::Accepted("RESET"),
        "DISCARD" => UnroutedStatement::Accepted(if second == "ALL" {
            "DISCARD ALL"
        } else {
            "DISCARD"
        }),
        "DEALLOCATE" => UnroutedStatement::Accepted(if second == "ALL" {
            "DEALLOCATE ALL"
        } else {
            "DEALLOCATE"
        }),
        "CLOSE" => UnroutedStatement::Accepted("CLOSE CURSOR"),
        "UNLISTEN" => UnroutedStatement::Accepted("UNLISTEN"),
        "ANALYZE" | "ANALYSE" => UnroutedStatement::Accepted("ANALYZE"),
        "VACUUM" => UnroutedStatement::Accepted("VACUUM"),
        "VALUES" | "TABLE" | "CALL" | "DO" | "MERGE" | "GRANT" | "REVOKE" | "LOCK" | "DECLARE"
        | "FETCH" | "MOVE" | "LISTEN" | "NOTIFY" | "PREPARE" | "EXECUTE" | "REFRESH"
        | "REINDEX" | "CLUSTER" | "COMMENT" | "CHECKPOINT" | "LOAD" | "SECURITY" | "IMPORT"
        | "REASSIGN" | "SAVEPOINT" | "RELEASE" => UnroutedStatement::Unsupported(first_word),
        _ => UnroutedStatement::Unrecognized(first_word),
    }
}

/// Slice 6.3 gate-input bundle. Distinct type per surface for module
/// privacy; the wire contract (gate logic + error semantics) is the
/// same as gRPC v2 and Arrow Flight.
#[derive(Clone)]
struct PgwirePrimaryPodGate {
    registry: Arc<crate::cluster::primary_pod_registry::PrimaryPodRegistry>,
    self_pod_id: String,
}

/// Slice 6.3 gate consultation result. Surfaces the misrouted target
/// pod up to the caller so the pgwire ERROR message can include it —
/// pgwire clients can read the message in `psql` output and rebuild
/// their connection string.
enum PgwireGateOutcome {
    Allow,
    Misrouted { target_pod: String },
}

/// Slice 6.3 testable helper. Pure function so unit tests can call
/// it without spinning up a TCP listener / Session. Mirrors the
/// gRPC v2 and Arrow Flight gate semantics — `None` gate is a
/// no-op (legacy/embedded paths still pass through unchanged).
fn check_pgwire_primary_pod_gate(
    gate: &Option<PgwirePrimaryPodGate>,
    tenant_id: &str,
    collection_id: &str,
) -> PgwireGateOutcome {
    let Some(gate) = gate else {
        return PgwireGateOutcome::Allow;
    };
    match crate::cluster::primary_pod_registry::consult_for_write(
        &gate.registry,
        &gate.self_pod_id,
        tenant_id,
        collection_id,
    ) {
        crate::cluster::primary_pod_registry::WriteRoutingDecision::Allow => {
            if gate.registry.is_assigned(tenant_id, collection_id) {
                crate::metrics::primary_pod_metrics::record_allowed_bound(tenant_id);
            } else {
                crate::metrics::primary_pod_metrics::record_allowed_unbounded(tenant_id);
            }
            PgwireGateOutcome::Allow
        }
        crate::cluster::primary_pod_registry::WriteRoutingDecision::Misrouted { target_pod } => {
            crate::metrics::primary_pod_metrics::record_misrouted(tenant_id);
            tracing::warn!(
                target = "proximadb.primary_pod.misroute",
                self_pod = %gate.self_pod_id,
                target_pod = %target_pod,
                tenant_id = %tenant_id,
                collection_id = %collection_id,
                "pgwire DML misrouted — client should reconnect to the primary pod"
            );
            PgwireGateOutcome::Misrouted { target_pod }
        }
    }
}

// Note: DmlStatement::target_table_name() (defined in
// src/services/dml/mod.rs) already returns the target table for all
// 6 variants (Insert/Update/Delete/Upsert/InsertSelect/InsertOverwrite),
// so the gate just calls that — no local helper needed here.

/// TD-PGEXT-1: Execute produced a different result shape than Describe
/// advertised (a parameter value or DDL changed the route or the table).
/// Surfaced as 0A000 before any DataRow, like PostgreSQL's "cached plan must
/// not change result type".
#[derive(Debug)]
struct DescribeMismatch(String);

impl std::fmt::Display for DescribeMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for DescribeMismatch {}

/// TD-PGEXT-1: the result shape a statement will have, resolved at Parse.
enum DescribedShape {
    AdmissionRefused(&'static str, String),
    /// Execute will stream exactly these columns (field + its `PgType`).
    Fields(Vec<(FieldDescription, PgType)>),
    /// Use typed parameters for this enrolled native projection only.
    #[cfg(feature = "native-sql-tiles")]
    Published(Vec<(FieldDescription, PgType)>),
    /// Enrolled inputs must never revert to untyped Bind on planning failure.
    #[cfg(feature = "native-sql-tiles")]
    PublishedDeclined,
    #[cfg(feature = "native-sql-tiles")]
    Indeterminate(String),
    /// The shape cannot be known without executing: describe it as empty,
    /// the pre-TD-PGEXT-1 behavior, rather than guess.
    Unknown,
    /// The server declines the shape (an unsupported pgvector form).
    Declined(String),
}

/// Prepared statement
struct PreparedStatement {
    /// Original query
    query: String,
    /// Translated query
    #[allow(dead_code)]
    translated: String,
    /// Parameter types
    param_types: Vec<PgType>,
    /// The ParameterDescription OIDs, as the client declared them or as the
    /// statement deduced them: a declared OID the server has no `PgType` for
    /// is still reported as declared.
    param_oids: Vec<i32>,
    /// The statement answers no rows (a setting, DDL, a transaction command,
    /// a write without RETURNING, an empty statement): Describe answers NoData
    /// for it, as PostgreSQL does, never an empty RowDescription.
    no_result: bool,
    /// A parse-time binding rule. Never reuse it for authorization.
    published: bool,
    /// Result columns resolved at Parse time (TD-PGEXT-1): Describe is the
    /// authority for the extended protocol (Execute suppresses its own
    /// RowDescription), so the shape must be computed without executing.
    /// Empty = unknown (the pre-TD-PGEXT-1 behavior).
    fields: Vec<FieldDescription>,
    /// The `PgType` of each described field, used to binary-encode cells.
    field_types: Vec<PgType>,
    /// A shape the server declines (an unsupported pgvector form): Describe
    /// answers 0A000 instead of a description, as before TD-PGEXT-1.
    describe_error: Option<String>,
}

/// How the text was produced. Bound text has already lost the original
/// parameter types. A new catalog lookup cannot change its binding rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PgQueryOrigin {
    Client,
    TranslatedShow,
    PublishedBind,
    OrdinaryParameters,
}

/// Portal - a bound statement ready for execution
struct Portal {
    origin: PgQueryOrigin,
    /// Statement name this portal was bound from
    #[allow(dead_code)]
    statement_name: String,
    /// Per-result-column format codes from Bind (0 = text, 1 = binary);
    /// TD-PGEXT-1: the server previously ignored these and always sent text,
    /// so drivers that request binary results could not decode typed columns.
    result_formats: Vec<i16>,
    /// The statement's described result-column types, aligned 1:1 with
    /// `result_formats` for binary encoding.
    result_types: Vec<PgType>,
    /// The statement's described fields, so Describe(portal) answers with the
    /// same shape (and this portal's format codes) as Describe(statement).
    result_fields: Vec<FieldDescription>,
    /// The statement's describe error, echoed by Describe(portal).
    describe_error: Option<String>,
    /// The statement answers no rows: Describe(portal) answers NoData.
    no_result: bool,
    /// Why Execute must refuse this portal, set at Bind.
    execute_refusal: Option<String>,
    /// Its fields carry the names of the statement's text, not the names the
    /// engine gives the bound statement's columns.
    names_from_text: bool,
    /// Bound query with parameters substituted
    bound_query: String,
    /// Original translated query
    #[allow(dead_code)]
    translated: String,
    /// Parameter values (already bound)
    #[allow(dead_code)]
    param_values: Vec<Option<Vec<u8>>>,
    /// Max rows to return (0 = unlimited)
    #[allow(dead_code)]
    max_rows: i32,
    /// Materialized result cursor for extended-protocol portal paging.
    execution_state: Option<PortalExecutionState>,
}

/// Outcome of [`PostgresProtocol::execute_portal_fast_paths`].
enum PortalFastPathOutcome {
    /// A fast path claimed the Execute and fully served it.
    Handled,
    /// Neither fast path claims the shape; the caller falls through to the
    /// general (self-governing) execution path.
    Declined,
}

/// Cached execution state for a portal.
struct PortalExecutionState {
    result: ExecutionPipelineResult,
    next_row: usize,
}

// DataModel imported from crate::query::multimodal_router (canonical definition)

/// COPY format type for bulk data transfer
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CopyFormat {
    /// Text format (default PostgreSQL)
    Text,
    /// CSV format
    Csv,
    /// PostgreSQL binary format
    Binary,
    /// Arrow IPC format (ProximaDB extension, most efficient)
    Arrow,
}

fn pg_type_for_catalog_column(column_type: &str) -> PgType {
    match column_type {
        "bool" | "boolean" => PgType::Bool,
        "int2" => PgType::Int2,
        "int4" | "int32" => PgType::Int4,
        "int8" | "int64" => PgType::Int8,
        "float4" | "float32" => PgType::Float4,
        "float8" | "float64" => PgType::Float8,
        "numeric" | "decimal" => PgType::Numeric,
        "json" => PgType::Json,
        "jsonb" => PgType::Jsonb,
        "uuid" => PgType::Uuid,
        "timestamp" => PgType::Timestamp,
        "timestamptz" => PgType::Timestamptz,
        "vector" => PgType::Vector,
        _ => PgType::Text,
    }
}

/// Enforce the pgwire width-safety invariant on a catalog-introspection result
/// before any frame is written: the RowDescription field count MUST equal every
/// DataRow cell count. `RowDescription` and `DataRow` widths are encoded
/// independently on the wire (`send_row_description` writes `fields.len()`;
/// `send_data_row*` writes `values.len()`), so a mismatch emits a desync'd
/// frame that crashes psql with libpq's `"column number N is out of range 0..M"`.
///
/// Rules, in order:
/// 1. If the client's parsed SELECT aliases are present and their count differs
///    from the result's column count, dispatch routed the query to a wrong-shape
///    builder → return a safe EMPTY result (the client's alias names, all `text`,
///    zero rows) so the client renders nothing instead of crashing.
/// 2. Pad `column_types` to `columns.len()` with `"text"` (or truncate if longer).
/// 3. Drop any row whose cell count ≠ column count.
fn sanitize_catalog_result(
    mut result: crate::services::CatalogIntrospectionResult,
    select_aliases: Option<&[String]>,
    query_for_logs: &str,
) -> crate::services::CatalogIntrospectionResult {
    // (1) Dispatch-vs-SELECT shape mismatch → graceful empty.
    if let Some(aliases) = select_aliases
        && aliases.len() != result.columns.len()
    {
        tracing::warn!(
            target: "proximadb::pgwire::catalog",
            query = %query_for_logs,
            expected_columns = aliases.len(),
            got_columns = result.columns.len(),
            "catalog introspection shape mismatch; returning empty result to avoid a width-desync'd pgwire frame"
        );
        return crate::services::CatalogIntrospectionResult {
            columns: aliases.to_vec(),
            column_types: aliases.iter().map(|_| "text".to_string()).collect(),
            rows: Vec::new(),
        };
    }

    // (2) Make column_types exactly columns.len().
    let ncols = result.columns.len();
    if result.column_types.len() < ncols {
        let missing = ncols - result.column_types.len();
        result
            .column_types
            .extend(std::iter::repeat_n("text".to_string(), missing));
        tracing::warn!(
            target: "proximadb::pgwire::catalog",
            query = %query_for_logs,
            padded_to = ncols,
            "padded catalog-introspection column_types with text"
        );
    } else if result.column_types.len() > ncols {
        result.column_types.truncate(ncols);
    }

    // (3) Drop width-mismatched rows.
    let before = result.rows.len();
    result.rows.retain(|row| row.len() == ncols);
    let dropped = before - result.rows.len();
    if dropped > 0 {
        tracing::warn!(
            target: "proximadb::pgwire::catalog",
            query = %query_for_logs,
            dropped,
            expected_width = ncols,
            "dropped catalog-introspection rows with mismatched cell count"
        );
    }

    result
}

fn pg_type_for_catalog_data_type(data_type: &ProximaType) -> PgType {
    match data_type {
        ProximaType::Boolean => PgType::Bool,
        ProximaType::Int8 => PgType::Int2,
        ProximaType::Int16 => PgType::Int2,
        ProximaType::Int32 => PgType::Int4,
        ProximaType::Int64 => PgType::Int8,
        ProximaType::Float32 => PgType::Float4,
        ProximaType::Float64 => PgType::Float8,
        ProximaType::Decimal { .. } => PgType::Numeric,
        ProximaType::Binary => PgType::Bytea,
        ProximaType::Date => PgType::Date,
        ProximaType::Timestamp(_) => PgType::Timestamp,
        ProximaType::TimestampTz(_) => PgType::Timestamptz,
        ProximaType::Json => PgType::Jsonb,
        ProximaType::Uuid => PgType::Uuid,
        ProximaType::DenseVector { .. }
        | ProximaType::SparseVector { .. }
        | ProximaType::BinaryVector { .. } => PgType::Vector,
        // String / Time and any richer ProximaType variant → text.
        _ => PgType::Text,
    }
}

/// PostgreSQL message types (frontend)
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FrontendMessage {
    /// Startup message (no type byte)
    Startup = 0,
    /// Query (simple query protocol)
    Query = b'Q',
    /// Parse (extended query)
    Parse = b'P',
    /// Bind (extended query)
    Bind = b'B',
    /// Execute (extended query)
    Execute = b'E',
    /// Describe (extended query)
    Describe = b'D',
    /// Sync (extended query)
    Sync = b'S',
    /// Flush (extended query)
    Flush = b'H',
    /// Close (extended query)
    Close = b'C',
    /// Password message
    Password = b'p',
    /// Terminate
    Terminate = b'X',
    /// Copy data
    CopyData = b'd',
    /// Copy done
    CopyDone = b'c',
    /// Copy fail
    CopyFail = b'f',
}

impl PostgresProtocol {
    /// Create a new protocol handler
    pub fn new(
        stream: TcpStream,
        session: Session,
        collection_port: Arc<dyn proximadb_runtime::CollectionPort>,
        vector_ops: Arc<VectorOperationsService>,
        document_service: Option<Arc<DocumentService>>,
        graph_service: Option<Arc<GraphService>>,
        observability_service: Option<Arc<ObservabilityService>>,
    ) -> Self {
        Self {
            stream,
            #[cfg(feature = "duckdb")]
            pinned_duckdb: Default::default(),
            session: Arc::new(RwLock::new(session)),
            session_manager: None,
            cancel_request_processed: false,
            collection_port,
            vector_ops,
            translator: QueryTranslator::new(),
            read_buffer: BytesMut::with_capacity(8192),
            write_buffer: BytesMut::with_capacity(8192),
            prepared_statements: HashMap::new(),
            portals: HashMap::new(),
            ddl_service: None,
            catalog_manager: None,
            dml_service: None,
            document_service,
            graph_service,
            observability_service,
            primary_pod_gate: None,
            suppress_row_description: false,
            active_described_fields: Vec::new(),
            active_names_from_text: false,
            errors_sent: 0,
            ignore_until_sync: false,
            active_result_formats: Vec::new(),
            active_result_types: Vec::new(),
            rate_limiter: None,
            peer_ip: std::net::IpAddr::V4(std::net::Ipv4Addr::UNSPECIFIED),
            result_bytes_pending: 0,
            tenant_header_trust: proximadb_tenant::HeaderTrustPolicy::default(),
            tier_header_trust: proximadb_tenant::HeaderTrustPolicy::default(),
            stable_id_resolver: None,
            security_coordinator: None,
            pgwire_auth: PgwireAuthMode::Trust,
            transaction_buffer: TransactionBuffer::default(),
            staged: None,
            implicit_open: false,
            staged_statements: 0,
            staged_sql_bytes: 0,
            tenant_deployment_mode: proximadb_tenant::TenantDeploymentMode::single_tenant_default(),
        }
    }

    pub fn with_session_manager(mut self, manager: Arc<SessionManager>) -> Self {
        self.session_manager = Some(manager);
        self
    }

    /// Attach a shared per-IP rate limiter (and this connection's peer IP) so the
    /// pgwire query path is rate-limited consistently with REST (E0). When unset
    /// or disabled, queries are not rate-limited (default).
    pub fn with_rate_limiter(
        mut self,
        limiter: Arc<crate::network::middleware::rate_limit::RateLimitState>,
        peer_ip: std::net::IpAddr,
    ) -> Self {
        self.rate_limiter = Some(limiter);
        self.peer_ip = peer_ip;
        self
    }

    /// TD-PGWIRE-AUTH-1: attach the security coordinator so the SCRAM-SHA-256
    /// mode can resolve verifiers + identities (the last surface the
    /// coordinator is threaded into — REST/gRPC/Flight already carry it).
    pub fn with_security_coordinator(
        mut self,
        coordinator: Arc<crate::security::SecurityCoordinator>,
    ) -> Self {
        self.security_coordinator = Some(coordinator);
        self
    }

    /// TD-PGWIRE-AUTH-1: set the resolved authentication posture (trust |
    /// SCRAM-required).
    pub fn with_pgwire_auth_mode(mut self, mode: PgwireAuthMode) -> Self {
        self.pgwire_auth = mode;
        self
    }

    /// Create a new protocol handler with DDL/DML services for catalog integration
    pub fn with_catalog_services(
        stream: TcpStream,
        session: Session,
        collection_port: Arc<dyn proximadb_runtime::CollectionPort>,
        vector_ops: Arc<VectorOperationsService>,
        catalog_manager: Arc<CatalogManager>,
    ) -> Self {
        let dml_service = Arc::new(DmlService::new(catalog_manager.clone(), vector_ops.clone()));
        let ddl_service = Arc::new(
            DdlService::new(catalog_manager.clone()).with_record_store(dml_service.record_store()),
        );

        Self {
            stream,
            #[cfg(feature = "duckdb")]
            pinned_duckdb: Default::default(),
            session: Arc::new(RwLock::new(session)),
            session_manager: None,
            cancel_request_processed: false,
            collection_port,
            vector_ops,
            translator: QueryTranslator::new(),
            read_buffer: BytesMut::with_capacity(8192),
            write_buffer: BytesMut::with_capacity(8192),
            prepared_statements: HashMap::new(),
            portals: HashMap::new(),
            ddl_service: Some(ddl_service),
            catalog_manager: Some(catalog_manager),
            dml_service: Some(dml_service),
            document_service: None,
            graph_service: None,
            observability_service: None,
            primary_pod_gate: None,
            suppress_row_description: false,
            active_described_fields: Vec::new(),
            active_names_from_text: false,
            errors_sent: 0,
            ignore_until_sync: false,
            active_result_formats: Vec::new(),
            active_result_types: Vec::new(),
            rate_limiter: None,
            peer_ip: std::net::IpAddr::V4(std::net::Ipv4Addr::UNSPECIFIED),
            result_bytes_pending: 0,
            tenant_header_trust: proximadb_tenant::HeaderTrustPolicy::default(),
            tier_header_trust: proximadb_tenant::HeaderTrustPolicy::default(),
            stable_id_resolver: None,
            security_coordinator: None,
            pgwire_auth: PgwireAuthMode::Trust,
            transaction_buffer: TransactionBuffer::default(),
            staged: None,
            implicit_open: false,
            staged_statements: 0,
            staged_sql_bytes: 0,
            tenant_deployment_mode: proximadb_tenant::TenantDeploymentMode::single_tenant_default(),
        }
    }

    /// Create a new protocol handler whose SQL DML service writes through the
    /// canonical record/WAL path for catalog-routed relational tables.
    ///
    /// Legacy vector-specialized tables still route through `VectorOps` via
    /// `DmlService::with_direct_record_storage`; this constructor only opts the
    /// protocol into the modern canonical branch when xCatalog selects it.
    pub fn with_direct_catalog_services(
        stream: TcpStream,
        session: Session,
        collection_port: Arc<dyn proximadb_runtime::CollectionPort>,
        vector_ops: Arc<VectorOperationsService>,
        catalog_manager: Arc<CatalogManager>,
        canonical_store: Arc<crate::services::record_store::DirectWalTableRecordStore>,
    ) -> Self {
        let dml_service = Arc::new(DmlService::with_direct_record_storage(
            catalog_manager.clone(),
            vector_ops.clone(),
            canonical_store.clone(),
        ));
        let ddl_service = Arc::new(
            DdlService::new(catalog_manager.clone()).with_record_store(dml_service.record_store()),
        );

        Self {
            stream,
            #[cfg(feature = "duckdb")]
            pinned_duckdb: Default::default(),
            session: Arc::new(RwLock::new(session)),
            session_manager: None,
            cancel_request_processed: false,
            collection_port,
            vector_ops,
            translator: QueryTranslator::new(),
            read_buffer: BytesMut::with_capacity(8192),
            write_buffer: BytesMut::with_capacity(8192),
            prepared_statements: HashMap::new(),
            portals: HashMap::new(),
            ddl_service: Some(ddl_service),
            catalog_manager: Some(catalog_manager),
            dml_service: Some(dml_service),
            document_service: None,
            graph_service: None,
            observability_service: None,
            primary_pod_gate: None,
            suppress_row_description: false,
            active_described_fields: Vec::new(),
            active_names_from_text: false,
            errors_sent: 0,
            ignore_until_sync: false,
            active_result_formats: Vec::new(),
            active_result_types: Vec::new(),
            rate_limiter: None,
            peer_ip: std::net::IpAddr::V4(std::net::Ipv4Addr::UNSPECIFIED),
            result_bytes_pending: 0,
            tenant_header_trust: proximadb_tenant::HeaderTrustPolicy::default(),
            tier_header_trust: proximadb_tenant::HeaderTrustPolicy::default(),
            stable_id_resolver: None,
            security_coordinator: None,
            pgwire_auth: PgwireAuthMode::Trust,
            transaction_buffer: TransactionBuffer::default(),
            staged: None,
            implicit_open: false,
            staged_statements: 0,
            staged_sql_bytes: 0,
            tenant_deployment_mode: proximadb_tenant::TenantDeploymentMode::single_tenant_default(),
        }
    }

    /// Slice 6.3: attach the primary-pod write router. Once set,
    /// `execute_insert/update/delete_via_dml_service` consult the
    /// registry post-parse and reject misrouted writes with SQLSTATE
    /// 57P03 (cannot_connect_now) before any catalog state changes.
    /// SharedServices passes the same `Arc<PrimaryPodRegistry>` /
    /// pod_id pair the REST and gRPC v2 paths hold.
    pub fn with_primary_pod_gate(
        mut self,
        registry: Arc<crate::cluster::primary_pod_registry::PrimaryPodRegistry>,
        self_pod_id: String,
    ) -> Self {
        self.primary_pod_gate = Some(PgwirePrimaryPodGate {
            registry,
            self_pod_id,
        });
        self
    }

    /// TD-TENANT-1: set the deployment's bare tenant-assertion trust policy —
    /// the same `HeaderTrustPolicy` REST/gRPC/Arrow Flight enforce.
    pub fn with_tenant_header_trust(mut self, policy: proximadb_tenant::HeaderTrustPolicy) -> Self {
        self.tenant_header_trust = policy;
        self
    }

    /// ADR-0053 W8: set the tier-claim trust policy (same gate the REST
    /// `X-Tenant-Tier` and gRPC `x-tenant-tier` paths enforce).
    pub fn with_tier_header_trust(mut self, policy: proximadb_tenant::HeaderTrustPolicy) -> Self {
        self.tier_header_trust = policy;
        self
    }

    /// TD-ABAC-10 (ADR-087): wire the catalog-backed stable-id resolver so the
    /// session identity carries the ABAC policy key, stamped once at startup.
    pub fn with_stable_id_resolver(
        mut self,
        resolver: Option<Arc<dyn proximadb_tenant::TenantStableIdResolver>>,
    ) -> Self {
        self.stable_id_resolver = resolver;
        self
    }

    /// Attach the process-shared ABAC enforcer to this connection's DML service.
    ///
    /// pgwire constructs a small per-connection DML façade, unlike REST/gRPC's
    /// shared façade. The underlying enforcer must nevertheless be the exact
    /// composition-root instance so live admin writes and every transport read
    /// one policy state. A non-unique DML Arc is a wiring error and remains
    /// unenforced only with an explicit error log; production calls this before
    /// any clone escapes the connection constructor.
    #[cfg(feature = "abac-policy")]
    pub fn with_abac_enforcer(
        mut self,
        enforcer: Option<Arc<crate::security::rls::AbacEnforcer>>,
    ) -> Self {
        if let Some(enforcer) = enforcer {
            match self.dml_service.as_mut().and_then(Arc::get_mut) {
                Some(dml) => dml.set_abac_enforcer(enforcer),
                None => tracing::error!(
                    "pgwire ABAC enforcer could not be attached to the per-connection DML service"
                ),
            }
        }
        self
    }

    pub fn with_tenant_deployment_mode(
        mut self,
        mode: proximadb_tenant::TenantDeploymentMode,
    ) -> Self {
        self.tenant_deployment_mode = mode;
        self
    }

    fn resolve_startup_tenant(
        database: Option<&str>,
        mode: &proximadb_tenant::TenantDeploymentMode,
    ) -> std::result::Result<String, String> {
        proximadb_tenant::resolve_request_tenant_for_mode(database, mode)
            .map_err(|error| error.to_string())
    }

    /// TD-TENANT-1: gate a pgwire tenant assertion (startup `database` or the
    /// tenant session var) through the shared trust primitive. pgwire has no
    /// authenticated binding (trust auth), so the binding is always `None`;
    /// the ONE canonical default tenant does not count as an assertion.
    /// Returns the audit-logged error message to send when rejected.
    fn check_pgwire_tenant_assertion(&self, asserted: &str) -> std::result::Result<(), String> {
        use proximadb_tenant::identity_trust::resolve_tenant_assertion;

        let asserted = asserted.trim();
        if asserted.is_empty() || asserted == proximadb_tenant::DEFAULT_TENANT {
            return Ok(());
        }
        match resolve_tenant_assertion(Some(asserted), None, self.tenant_header_trust) {
            Ok(_) => Ok(()),
            Err(error) => {
                warn!(
                    target: "proximadb::tenant_audit",
                    surface = "pgwire",
                    policy = %self.tenant_header_trust,
                    %error,
                    "rejected bare pgwire tenant assertion"
                );
                Err(error.to_string())
            }
        }
    }

    /// TD-ABAC-10 (ADR-087): build the connection's ONE caller identity from
    /// the gate-accepted startup values. Pure (no `self`, no I/O beyond the
    /// resolver lookup) so the truth table is unit-testable in isolation —
    /// ADR-087's "one reviewable identity function" principle.
    ///
    /// pgwire runs trust auth, so an accepted `user` is a client *assertion*,
    /// never a credential ⇒ [`AuthClass::TrustAsserted`](proximadb_tenant::AuthClass);
    /// empty/`anonymous` ⇒ no subject ⇒ `Anonymous` (the same non-assertion rule
    /// [`Self::check_pgwire_subject_assertion`] applies). The strict-policy
    /// REJECTION of a bare subject stays in that gate, which runs first — this
    /// function only classifies what the gate already admitted. The stable id
    /// (the ABAC policy key) is stamped exactly once, here.
    fn startup_identity(
        tenant: &str,
        user: &str,
        stable_id_resolver: Option<&dyn proximadb_tenant::TenantStableIdResolver>,
    ) -> proximadb_tenant::ResolvedRequestIdentity {
        let subject = Some(user.trim().to_string()).filter(|s| !s.is_empty() && s != "anonymous");
        proximadb_tenant::ResolvedRequestIdentity {
            tenant: tenant.to_string(),
            auth_class: if subject.is_some() {
                proximadb_tenant::AuthClass::TrustAsserted
            } else {
                proximadb_tenant::AuthClass::Anonymous
            },
            subject,
            tenant_stable_id: None,
        }
        .stamp_stable_id(stable_id_resolver)
    }

    /// TD-ABAC-10 (ADR-087): the connection's ABAC subject, read from the ONE
    /// session identity built at the startup handshake — never re-derived from
    /// `session.user` per query. `None` ⇒ no subject ⇒ passthrough (the
    /// composition rule at the seam decides what that means).
    ///
    /// Every pgwire read path that enforces MUST source its subject here, so a
    /// new path cannot silently become a bypass by forgetting to derive one.
    #[cfg(feature = "abac-policy")]
    async fn session_subject(&self) -> Option<proximadb_catalog::fc_metamodel::SubjectId> {
        self.session
            .read()
            .await
            .identity
            .as_ref()
            .and_then(|id| id.subject.clone())
            .map(proximadb_catalog::fc_metamodel::SubjectId)
    }

    /// TD-ABAC-3: gate a pgwire SUBJECT assertion (startup `user`) through the
    /// SAME [`HeaderTrustPolicy`](proximadb_tenant::HeaderTrustPolicy) the tenant
    /// assertion uses. pgwire is trust auth, so the binding is always `None`;
    /// under `Open` (the default) the asserted subject is accepted (same trust
    /// class as the tenant assertion), under a strict policy a bare subject
    /// assertion is rejected at the handshake so ABAC enforcement is not
    /// spoofable on a strict deployment. `anonymous`/empty = no assertion.
    #[cfg(feature = "abac-policy")]
    fn check_pgwire_subject_assertion(&self, asserted: &str) -> std::result::Result<(), String> {
        use proximadb_tenant::identity_trust::resolve_tenant_assertion;

        let asserted = asserted.trim();
        if asserted.is_empty() || asserted == "anonymous" {
            return Ok(());
        }
        // Reuse the shared bare-assertion policy check — its `(Some, None)` arm is
        // generic over any client-asserted identity with no authenticated binding,
        // which is exactly the subject case under pgwire trust auth.
        match resolve_tenant_assertion(Some(asserted), None, self.tenant_header_trust) {
            Ok(_) => Ok(()),
            Err(_error) => {
                warn!(
                    target: "proximadb::tenant_audit",
                    surface = "pgwire",
                    policy = %self.tenant_header_trust,
                    "rejected bare pgwire subject assertion '{asserted}'"
                );
                Err(format!(
                    "subject '{asserted}' asserted without authenticated credentials; \
                     this deployment requires a subject-bound credential (header-trust={})",
                    self.tenant_header_trust
                ))
            }
        }
    }

    /// Attach the durable partition-lease authority to this connection's DDL
    /// service after rank/materializer decoration has finished.
    pub fn with_ddl_lease_manager(
        mut self,
        manager: Arc<crate::cluster::partition_lease::PartitionLeaseManager>,
        registry: Arc<crate::cluster::primary_pod_registry::PrimaryPodRegistry>,
        self_pod_id: String,
    ) -> Self {
        if let Some(ddl) = self.ddl_service.as_mut().and_then(Arc::get_mut) {
            ddl.set_write_lease_authority(manager, registry, self_pod_id);
        } else {
            tracing::error!(
                "pgwire DDL lease authority could not be attached to the per-connection service"
            );
        }
        self
    }

    /// Fence the per-connection DML's live-delete publications on the SAME
    /// write-lease authority DDL got (the fence contract's gate 4: a pod
    /// displaced mid-DELETE cannot publish its DV successor).
    pub fn with_dml_publish_lease(
        mut self,
        lease: Arc<crate::services::write_lease::WriteLeaseAuthority>,
    ) -> Self {
        if let Some(dml) = self.dml_service.as_mut().and_then(Arc::get_mut) {
            dml.set_publish_lease(lease);
        } else {
            tracing::error!(
                "pgwire DML publish lease could not be attached to the per-connection service"
            );
        }
        self
    }

    /// Attach catalog-backed DDL/DML services to an existing protocol handler.
    pub fn with_catalog_manager(mut self, catalog_manager: Arc<CatalogManager>) -> Self {
        let dml_service = Arc::new(DmlService::new(
            catalog_manager.clone(),
            self.vector_ops.clone(),
        ));
        self.ddl_service = Some(Arc::new(
            DdlService::new(catalog_manager.clone())
                .with_record_store(dml_service.record_store())
                .with_collection_compactor(std::sync::Arc::new(
                    crate::services::operations::vectors::VectorOpsCollectionCompactor {
                        vector_ops: self.vector_ops.clone(),
                    },
                )),
        ));
        self.dml_service = Some(dml_service);
        self.catalog_manager = Some(catalog_manager);
        self
    }

    /// Attach catalog-backed DDL/DML services with direct canonical
    /// record/WAL writes enabled for catalog-routed relational tables.
    pub fn with_direct_catalog_manager(
        mut self,
        catalog_manager: Arc<CatalogManager>,
        canonical_store: Arc<crate::services::record_store::DirectWalTableRecordStore>,
        conditional_key_store: Option<Arc<dyn proximadb_storage_ports::ConditionalKeyStore>>,
    ) -> Self {
        // F5 / TD-OLTP-WIRING-1: fence pgwire writes on the SAME shared CKS as
        // gRPC/REST (threaded from SharedServices via DirectPgwireWriteServices).
        let mut dml = DmlService::with_direct_record_storage(
            catalog_manager.clone(),
            self.vector_ops.clone(),
            canonical_store,
        );
        if let Some(cks) = conditional_key_store {
            dml = dml.with_conditional_key_store(cks);
        }
        let dml = Arc::new(dml);
        self.ddl_service = Some(Arc::new(
            DdlService::new(catalog_manager.clone())
                .with_record_store(dml.record_store())
                .with_collection_compactor(std::sync::Arc::new(
                    crate::services::operations::vectors::VectorOpsCollectionCompactor {
                        vector_ops: self.vector_ops.clone(),
                    },
                )),
        ));
        self.dml_service = Some(dml);
        self.catalog_manager = Some(catalog_manager);
        self
    }

    /// Attach the rank-pipeline catalog + live registry to the current
    /// `DdlService` so `CREATE RANK PROFILE` / `DROP RANK PROFILE` SQL
    /// statements lower into the same `RankServices` REST and gRPC share.
    ///
    /// Call this after `with_catalog_manager` / `with_direct_catalog_manager`
    /// / `with_catalog_services` / `with_direct_catalog_services`. If no
    /// `DdlService` is present (no catalog manager attached), this is a
    /// no-op — pgwire DDL is gated by the existence of `ddl_service`
    /// anyway, so a catalog-less handler stays catalog-less.
    pub fn with_rank_pipeline(
        mut self,
        services: Arc<crate::network::rest::canonical::rank::RankServices>,
        store: Arc<dyn crate::services::RankProfileStore>,
        function_store: Arc<dyn crate::services::FunctionStore>,
    ) -> Self {
        let Some(catalog_manager) = self.catalog_manager.clone() else {
            return self;
        };
        let mut ddl = DdlService::new(catalog_manager)
            .with_rank_profile_store(store)
            .with_rank_services(services)
            .with_function_store(function_store)
            .with_collection_compactor(std::sync::Arc::new(
                crate::services::operations::vectors::VectorOpsCollectionCompactor {
                    vector_ops: self.vector_ops.clone(),
                },
            ));
        if let Some(dml) = self.dml_service.as_ref() {
            ddl = ddl.with_record_store(dml.record_store());
        }
        self.ddl_service = Some(Arc::new(ddl));
        self
    }

    /// Wire the warehouse table materializer so `ALTER TABLE … MATERIALIZE`
    /// publishes the table's rows as a Parquet snapshot under `warehouse_root_url`
    /// and flips its catalog layout to the OLAP-readable projection.
    ///
    /// Call this AFTER the catalog/rank builders — it augments the already-assembled
    /// `DdlService`: it unwraps the (not-yet-shared) service, adds a
    /// `DmlTableMaterializer` over the current `DmlService` + an object store opened
    /// from `warehouse_root_url`, and rebuilds it. No-op — the trigger keeps
    /// returning its clean "requires a configured warehouse object store" error —
    /// when there is no `DdlService`/`DmlService`, the `Arc` is already shared, or the
    /// root URL can't be opened, so a misconfigured warehouse never breaks the
    /// connection.
    pub fn with_materializer(mut self, warehouse_root_url: String) -> Self {
        let Some(dml) = self.dml_service.clone() else {
            return self;
        };
        let Some(ddl) = self.ddl_service.take() else {
            return self;
        };
        let ddl = match Arc::try_unwrap(ddl) {
            Ok(ddl) => ddl,
            Err(shared) => {
                // Already shared (unexpected during setup) — leave it untouched.
                self.ddl_service = Some(shared);
                return self;
            }
        };
        let bridge =
            match proximadb_iceberg_engine::IcebergObjectStoreBridge::from_url(&warehouse_root_url)
            {
                Ok(bridge) => Arc::new(bridge)
                    as Arc<dyn proximadb_storage_common::object_store_bridge::ObjectStoreBridge>,
                Err(e) => {
                    tracing::warn!(
                        target: "proximadb::pgwire::materialize",
                        "warehouse object store unavailable at {warehouse_root_url}: {e}; \
                         ALTER TABLE … MATERIALIZE stays unwired"
                    );
                    self.ddl_service = Some(Arc::new(ddl));
                    return self;
                }
            };
        let materializer = Arc::new(crate::services::dml::DmlTableMaterializer::new(
            dml,
            bridge,
            warehouse_root_url,
        ));
        self.ddl_service = Some(Arc::new(ddl.with_materializer(materializer)));
        self
    }

    /// Run the protocol loop
    pub async fn run(&mut self) -> Result<()> {
        // Handle startup
        self.handle_startup().await?;
        if self.cancel_request_processed {
            return Ok(());
        }

        // Main loop
        loop {
            // Read message type
            let msg_type = self.read_byte().await?;

            if msg_type == FrontendMessage::Terminate as u8 {
                debug!("Client terminated connection");
                break;
            }

            // Read message length
            let length = self.read_validated_length(4, i32::MAX, "message").await?;

            // Read message body
            let body_len = length - 4;
            let body_limit = match msg_type {
                b'Q' => MAX_SQL_BYTES + 1, // NUL terminator
                b'P' => MAX_PARSE_BODY_BYTES,
                b'B' => MAX_BIND_BODY_BYTES,
                _ => MAX_SQL_BYTES,
            };
            if body_len > body_limit {
                // The message body is still unread. Close at the frame
                // boundary rather than allocating it or waiting to drain it.
                self.send_error(
                    "FATAL",
                    STATEMENT_TOO_COMPLEX,
                    "PGWire message exceeds its size limit",
                )
                .await?;
                return Ok(());
            }
            let body = self.read_bytes(body_len).await?;

            // Extended protocol: after an ErrorResponse, discard every
            // message until Sync (PostgreSQL semantics).
            if self.ignore_until_sync && msg_type != b'S' {
                continue;
            }
            let errors_before = self.errors_sent;

            // Handle message
            match msg_type {
                b'Q' => self.handle_query(&body).await?,
                b'P' => self.handle_parse(&body).await?,
                b'B' => self.handle_bind(&body).await?,
                b'E' => self.handle_execute(&body).await?,
                b'D' => self.handle_describe(&body).await?,
                b'S' => self.handle_sync().await?,
                b'H' => self.handle_flush().await?,
                b'C' => self.handle_close(&body).await?,
                b'p' => {
                    // TD-PGWIRE-AUTH-1: a password/SASL message outside the
                    // startup exchange is a protocol violation (mirrors PG's
                    // 08P01). The startup exchange reads its b'p' messages
                    // inline in `handle_startup`, never via this loop.
                    warn!("Unexpected password/SASL message outside authentication");
                    self.send_error("FATAL", "08P01", "password message outside authentication")
                        .await?;
                    return Err(anyhow!("unexpected SASL message in main loop"));
                }
                _ => {
                    warn!("Unknown message type: {}", msg_type as char);
                    self.send_error("ERROR", "XX000", "Unknown message type")
                        .await?;
                }
            }
            if matches!(msg_type, b'P' | b'B' | b'E' | b'D' | b'C')
                && self.errors_sent != errors_before
            {
                self.ignore_until_sync = true;
            }
        }

        Ok(())
    }

    /// Handle startup handshake
    async fn handle_startup(&mut self) -> Result<()> {
        // Read startup message length
        let length = self
            .read_validated_length(8, MAX_STARTUP_MESSAGE_LEN, "startup message")
            .await?;

        // Read protocol version
        let version = self.read_i32().await?;
        let major = (version >> 16) as i16;
        let minor = (version & 0xFFFF) as i16;

        debug!("Client protocol version: {}.{}", major, minor);

        // Check for SSL request
        if version == 80877103 {
            // SSL request - send 'N' (no SSL)
            self.stream.write_all(b"N").await?;
            // Use Box::pin for async recursion
            return Box::pin(self.handle_startup()).await;
        }

        // Check for cancel request
        if version == 80877102 {
            if length != 16 {
                return Err(anyhow!("Invalid cancel request length"));
            }
            let process_id = self.read_i32().await? as u32;
            let secret_key = self.read_i32().await? as u32;
            let cancelled = match &self.session_manager {
                Some(manager) => manager.cancel_query(process_id, secret_key).await,
                None => false,
            };
            debug!(process_id, cancelled, "Processed PostgreSQL CancelRequest");
            self.cancel_request_processed = true;
            return Ok(());
        }

        // Read startup parameters
        let param_len = length - 8;
        let params = self.read_bytes(param_len).await?;
        let params = self.parse_startup_params(&params)?;

        // TD-PGWIRE-AUTH-1: SCRAM-required mode runs the SASL exchange FIRST and
        // builds the session identity from the VERIFIED credential. The bare-
        // assertion gates below are then subsumed (the credential supplies the
        // subject; `resolve_request_identity` reconciles the asserted tenant
        // against the credential's binding — TD-ABAC-10). Failure paths send
        // their own FATAL before returning.
        let scram_identity = match self.pgwire_auth {
            PgwireAuthMode::Trust => None,
            PgwireAuthMode::ScramRequired => match self.scram_startup_auth(&params).await {
                Ok(resolved) => Some(resolved),
                Err(error) => {
                    return Err(anyhow!("pgwire SCRAM authentication failed: {error}"));
                }
            },
        };

        let startup_tenant = match Self::resolve_startup_tenant(
            params.get("database").map(String::as_str),
            &self.tenant_deployment_mode,
        ) {
            Ok(tenant) => tenant,
            Err(message) => {
                self.send_error("FATAL", "28000", &message).await?;
                return Err(anyhow!("pgwire tenant resolution rejected: {message}"));
            }
        };

        // TD-TENANT-1: the startup `database` doubles as the tenant/catalog
        // (TD-064) and — in TRUST mode — the assertion is bare by definition.
        // Under a strict policy, reject the connection at the handshake
        // (SQLSTATE 28000) instead of granting the asserted tenant. Skipped in
        // SCRAM mode: the verified credential owns the tenant binding.
        if self.pgwire_auth == PgwireAuthMode::Trust
            && let Some(database) = params.get("database")
            && let Err(message) = self.check_pgwire_tenant_assertion(database)
        {
            self.send_error("FATAL", "28000", &message).await?;
            return Err(anyhow!("pgwire tenant assertion rejected: {message}"));
        }

        // TD-ABAC-3: gate the startup `user` (the ABAC subject assertion) through
        // the same trust policy as the tenant — so a strict deployment rejects a
        // bare, unauthenticated subject at the handshake rather than letting ABAC
        // enforce against a spoofable id. Default-OFF surface (`abac-policy`);
        // under `Open` (default) the assertion is accepted like the tenant's.
        // Skipped in SCRAM mode: the subject is credential-derived.
        #[cfg(feature = "abac-policy")]
        if self.pgwire_auth == PgwireAuthMode::Trust
            && let Some(user) = params.get("user")
            && let Err(message) = self.check_pgwire_subject_assertion(user)
        {
            self.send_error("FATAL", "28000", &message).await?;
            return Err(anyhow!("pgwire subject assertion rejected: {message}"));
        }

        // Store parameters in session
        {
            let mut session = self.session.write().await;
            if let Some(user) = params.get("user") {
                session.user = user.clone();
            }
            // TD-ABAC-10 (ADR-087): construct the ONE session identity from the
            // gate-accepted startup values (pure fn — see `startup_identity`).
            session.identity = Some(Self::startup_identity(
                &startup_tenant,
                &session.user,
                self.stable_id_resolver.as_deref(),
            ));
            session.database = startup_tenant;
            // TD-PGWIRE-AUTH-1: in SCRAM mode the VERIFIED identity replaces the
            // trust-asserted one, and the credential's tenant binding is
            // authoritative (it also authenticates the tier claim below under
            // strict policies — previously structurally impossible over pgwire).
            let tier_binding = scram_identity.as_ref().and_then(|resolved| {
                resolved.user_context.as_ref().and_then(|context| {
                    context.tenant_id.as_ref().map(|tenant_id| {
                        proximadb_tenant::AuthenticatedTenantBinding {
                            tenant_id: tenant_id.clone(),
                            is_gateway_principal: context.is_gateway_principal(),
                        }
                    })
                })
            });
            if let Some(resolved) = &scram_identity {
                if let Some(context) = &resolved.user_context {
                    session.user = context.user_id.clone();
                }
                session.identity = Some(resolved.identity.clone());
                session.database = resolved.identity.tenant.clone();
            }
            // Open-core cache tier hook: a `proximadb_tier` startup parameter
            // (control-plane supplied) records the connection tenant's tier for
            // the cache policy. database == tenant/catalog (TD-064). Opaque id.
            // ADR-0053 W8: gated by tier_header_trust. In TRUST mode pgwire has
            // no authenticated binding, so the binding is None and any strict
            // policy drops the claim (warned, never SQLSTATE). In SCRAM mode the
            // credential's binding authenticates the claim (TD-PGWIRE-AUTH-1).
            // TD-TENANT-3: the shared claim vocabulary. pgwire's spelling
            // differs because the PG startup-parameter grammar forbids `-`, so
            // the canonical `x-tenant-tier` cannot be spelled here — the
            // mapping is protocol-forced and owned by the vocabulary module,
            // not re-derived at this call site.
            let tier_claim =
                proximadb_tenant::tier_claim_pg(|name| params.get(name).map(String::as_str));
            let db = session.database.clone();
            match (
                db.is_empty(),
                proximadb_tenant::resolve_tier_claim(
                    tier_claim,
                    tier_binding.as_ref(),
                    self.tier_header_trust,
                ),
            ) {
                // Rejected: DROPPED (never SQLSTATE). pgwire's drop was fully
                // silent — count it (ADR-0053 W8) so a strict deployment can
                // see how many connections are losing their claim.
                (false, Err(rejection)) => {
                    crate::network::middleware::claim_metrics::record_tier_claim_dropped(
                        "pgwire", &rejection,
                    );
                }
                (false, Ok(Some(tier))) => {
                    crate::services::record_store::set_tenant_tier(db, tier);
                }
                _ => {}
            }
        }

        // Send authentication OK (trust auth)
        self.send_auth_ok().await?;

        // Send parameter status messages. PostgreSQL 19 sends fifteen at
        // startup; drivers and ORMs read them to learn the session. Each
        // value below is one the server applies: the startup packet's
        // application_name, the session user, read-write transactions, no
        // standby, postgres-style intervals, UTC times, strings whose
        // backslashes are literal, the one namespace unqualified names
        // resolve in (`SHOW search_path` answers the same), and the
        // iterations SCRAM verifiers are hashed with. `is_superuser` reads a
        // role attribute the server has none of, so it is not sent.
        self.send_parameter_status("server_version", "16.0").await?;
        self.send_parameter_status("server_encoding", "UTF8")
            .await?;
        self.send_parameter_status("client_encoding", "UTF8")
            .await?;
        let application_name = params.get("application_name").cloned().unwrap_or_default();
        self.send_parameter_status("application_name", &application_name)
            .await?;
        self.send_parameter_status("default_transaction_read_only", "off")
            .await?;
        self.send_parameter_status("in_hot_standby", "off").await?;
        let session_user = self.session.read().await.user.clone();
        self.send_parameter_status("session_authorization", &session_user)
            .await?;
        self.send_parameter_status("DateStyle", "ISO, MDY").await?;
        self.send_parameter_status("IntervalStyle", "postgres")
            .await?;
        self.send_parameter_status("TimeZone", "UTC").await?;
        self.send_parameter_status("integer_datetimes", "on")
            .await?;
        self.send_parameter_status("standard_conforming_strings", "on")
            .await?;
        self.send_parameter_status("search_path", "public").await?;
        self.send_parameter_status(
            "scram_iterations",
            &super::scram::DEFAULT_ITERATIONS.to_string(),
        )
        .await?;

        // Send backend key data
        self.send_backend_key_data().await?;

        // Send ready for query
        self.send_ready_for_query('I').await?;

        info!("PostgreSQL startup complete");

        Ok(())
    }

    /// TD-PGWIRE-AUTH-1: run the SCRAM-SHA-256 server exchange over the startup
    /// message stream and resolve the verified identity through
    /// [`crate::security::request_identity::resolve_request_identity`]. Sends
    /// every wire message itself — AuthenticationSASL → (client
    /// SASLInitialResponse) → AuthenticationSASLContinue → (client SASLResponse)
    /// → AuthenticationSASLFinal — and on any failure the FATAL error; the
    /// caller only closes the connection. On success the caller still sends
    /// AuthenticationOk + parameters (PostgreSQL's message order).
    async fn scram_startup_auth(
        &mut self,
        params: &HashMap<String, String>,
    ) -> Result<crate::security::request_identity::ResolvedIdentity> {
        use crate::network::postgres::scram::{ScramExchange, ScramVerifier, generate_nonce};

        let Some(coordinator) = self.security_coordinator.clone() else {
            self.send_error(
                "FATAL",
                "28000",
                "SCRAM authentication required but no security coordinator is configured",
            )
            .await?;
            return Err(anyhow!("pgwire SCRAM required with no coordinator"));
        };
        let Some(username) = params
            .get("user")
            .map(String::as_str)
            .filter(|user| !user.is_empty())
            .map(str::to_owned)
        else {
            self.send_error(
                "FATAL",
                "28000",
                "no PostgreSQL user name specified in startup packet",
            )
            .await?;
            return Err(anyhow!("pgwire SCRAM: missing user"));
        };

        // Auth-time rate limit — the query-loop limiter only covers queries, and
        // the credential-stuffing target is the handshake itself.
        if let Some(limiter) = self.rate_limiter.clone()
            && let Err(retry_after) = limiter.check_and_consume(self.peer_ip).await
        {
            self.send_error(
                "FATAL",
                "53300",
                "too many sign-in attempts for this address; retry later",
            )
            .await?;
            return Err(anyhow!(
                "pgwire SCRAM rate limited (retry after {retry_after}s)"
            ));
        }

        // Advertise exactly one mechanism — never `-PLUS` (no TLS channel to bind).
        self.send_authentication_sasl(&[super::scram::MECHANISM])
            .await?;

        // Client SASLInitialResponse (b'p').
        let (mechanism, initial) = self.read_sasl_initial_response().await?;
        if mechanism == "*" {
            self.send_error("FATAL", "28000", "SASL authentication canceled")
                .await?;
            return Err(anyhow!("pgwire SASL canceled by client"));
        }
        if mechanism != super::scram::MECHANISM {
            self.send_error("FATAL", "28000", "unsupported SASL mechanism")
                .await?;
            return Err(anyhow!("pgwire SASL: client chose {mechanism}"));
        }

        // Unknown user: run the full exchange against a mock verifier so the
        // failure surfaces at client-final with identical message shape and
        // timing (RFC 5803 anti-enumeration).
        let server_rng = || {
            ScramVerifier::mock(&ring::rand::SystemRandom::new())
                .map_err(|error| anyhow!("server RNG failed: {error:?}"))
        };
        let verifier = match coordinator.scram_verifier(&username) {
            Some(verifier) => verifier,
            None => match server_rng() {
                Ok(verifier) => verifier,
                Err(error) => {
                    self.send_error("FATAL", "XX000", "internal authentication error")
                        .await?;
                    return Err(error);
                }
            },
        };
        let server_nonce = match generate_nonce() {
            Ok(nonce) => nonce,
            Err(error) => {
                self.send_error("FATAL", "XX000", "internal authentication error")
                    .await?;
                return Err(anyhow!("server RNG failed: {error:?}"));
            }
        };

        let (exchange, server_first) = match ScramExchange::start(verifier, &initial, &server_nonce)
        {
            Ok(pair) => pair,
            Err(error) => {
                self.send_scram_failure(&error).await?;
                return Err(anyhow!("pgwire SASL: bad client-first ({error:?})"));
            }
        };
        self.send_authentication_sasl_continue(server_first.as_bytes())
            .await?;

        // Client SASLResponse (b'p') — the client-final message.
        let client_final = self.read_sasl_response().await?;
        match exchange.finish(&client_final) {
            Ok(server_final) => {
                self.send_authentication_sasl_final(server_final.as_bytes())
                    .await?;
            }
            Err(error) => {
                // Uniform 28P01 for wrong password AND malformed final (and the
                // unknown-user mock path lands here identically).
                self.send_scram_failure(&error).await?;
                return Err(anyhow!("pgwire SASL: authentication failed for {username}"));
            }
        }

        // The proof is verified: resolve the credential into the session identity.
        let resolved = crate::security::request_identity::resolve_request_identity(
            Some(&coordinator),
            Some(crate::security::AuthenticationData::ScramAuthenticated {
                username: username.clone(),
            }),
            params.get("database").map(String::as_str),
            Some(&username),
            self.tenant_header_trust,
            &self.tenant_deployment_mode,
            self.stable_id_resolver.as_deref(),
        )
        .await;
        match resolved {
            Ok(resolved) => Ok(resolved),
            Err(error) => {
                if matches!(
                    error,
                    crate::security::request_identity::IdentityError::Assertion(_)
                ) {
                    warn!(
                        target: "proximadb::tenant_audit",
                        surface = "pgwire",
                        user = %username,
                        "tenant assertion rejected after SCRAM authentication"
                    );
                }
                let (code, message) = Self::identity_error_to_pgwire(&error);
                self.send_error("FATAL", code, &message).await?;
                Err(anyhow!("pgwire SCRAM identity resolution failed: {error}"))
            }
        }
    }

    /// Map [`crate::security::request_identity::IdentityError`] onto the pgwire
    /// error vocabulary (template: Arrow's `identity_error_to_flight_status`).
    fn identity_error_to_pgwire(
        error: &crate::security::request_identity::IdentityError,
    ) -> (&'static str, String) {
        use crate::security::request_identity::IdentityError;
        match error {
            IdentityError::Authentication(message) => (
                "28P01",
                format!("password authentication failed: {message}"),
            ),
            IdentityError::Assertion(_) => (
                "28000",
                "invalid authorization: tenant assertion rejected".to_string(),
            ),
            IdentityError::TenantResolution(err) => {
                ("28000", format!("invalid authorization: {err}"))
            }
        }
    }

    /// Uniform FATAL for SCRAM exchange failures. Malformed and
    /// AuthenticationFailed share one message so a wrong password and a garbage
    /// message are indistinguishable on the wire.
    async fn send_scram_failure(&mut self, error: &super::scram::ScramError) -> Result<()> {
        let (code, message) = match error {
            super::scram::ScramError::ChannelBindingUnsupported => (
                "28000",
                "channel binding is not supported over this connection",
            ),
            super::scram::ScramError::Unsupported => ("28000", "unsupported SASL feature"),
            _ => ("28P01", "password authentication failed"),
        };
        self.send_error("FATAL", code, message).await
    }

    /// AuthenticationSASL (`'R'` + 10): advertise the SASL mechanisms as a
    /// NUL-terminated list with a list-terminating NUL.
    async fn send_authentication_sasl(&mut self, mechanisms: &[&str]) -> Result<()> {
        let mut payload: Vec<u8> = Vec::new();
        for mechanism in mechanisms {
            payload.extend_from_slice(mechanism.as_bytes());
            payload.push(0);
        }
        payload.push(0);
        self.write_buffer.put_u8(b'R');
        self.write_buffer.put_i32((4 + 4 + payload.len()) as i32);
        self.write_buffer.put_i32(10);
        self.write_buffer.put_slice(&payload);
        self.flush_write_buffer().await
    }

    /// AuthenticationSASLContinue (`'R'` + 11): the server-first message.
    async fn send_authentication_sasl_continue(&mut self, data: &[u8]) -> Result<()> {
        self.write_buffer.put_u8(b'R');
        self.write_buffer.put_i32((4 + 4 + data.len()) as i32);
        self.write_buffer.put_i32(11);
        self.write_buffer.put_slice(data);
        self.flush_write_buffer().await
    }

    /// AuthenticationSASLFinal (`'R'` + 12): the `v=<base64 signature>` message.
    async fn send_authentication_sasl_final(&mut self, data: &[u8]) -> Result<()> {
        self.write_buffer.put_u8(b'R');
        self.write_buffer.put_i32((4 + 4 + data.len()) as i32);
        self.write_buffer.put_i32(12);
        self.write_buffer.put_slice(data);
        self.flush_write_buffer().await
    }

    /// Read a client SASLInitialResponse (b'p'): NUL-terminated mechanism name,
    /// then an i32 initial-response length (-1 = absent) and that many bytes.
    async fn read_sasl_initial_response(&mut self) -> Result<(String, Vec<u8>)> {
        let msg_type = self.read_byte().await?;
        if msg_type != b'p' {
            return Err(anyhow!(
                "expected SASLInitialResponse ('p'), got {:?}",
                msg_type as char
            ));
        }
        let length = self.read_sasl_message_length("SASLInitialResponse").await?;
        let body = self.read_bytes(length - 4).await?;
        let nul = body
            .iter()
            .position(|&b| b == 0)
            .ok_or_else(|| anyhow!("malformed SASLInitialResponse: no mechanism terminator"))?;
        let mechanism = String::from_utf8(body[..nul].to_vec())?;
        let rest = &body[nul + 1..];
        if rest.len() < 4 {
            return Err(anyhow!(
                "malformed SASLInitialResponse: truncated response length"
            ));
        }
        let mut len_bytes = [0u8; 4];
        len_bytes.copy_from_slice(&rest[..4]);
        let initial_len = i32::from_be_bytes(len_bytes);
        let initial = if initial_len < 0 {
            Vec::new()
        } else {
            let initial_len = initial_len as usize;
            if rest.len() < 4 + initial_len {
                return Err(anyhow!("malformed SASLInitialResponse: truncated response"));
            }
            rest[4..4 + initial_len].to_vec()
        };
        Ok((mechanism, initial))
    }

    /// Read a client SASLResponse (b'p'): the raw client-final message bytes.
    async fn read_sasl_response(&mut self) -> Result<Vec<u8>> {
        let msg_type = self.read_byte().await?;
        if msg_type != b'p' {
            return Err(anyhow!(
                "expected SASLResponse ('p'), got {:?}",
                msg_type as char
            ));
        }
        let length = self.read_sasl_message_length("SASLResponse").await?;
        self.read_bytes(length - 4).await
    }

    /// Read and validate a SASL frame's i32 length prefix (pre-authentication,
    /// so it must reject a bogus/hostile value before it ever reaches a `usize`
    /// cast or an allocation — a negative length sign-extends to a huge `usize`,
    /// and `Vec::with_capacity` on that aborts the `panic = "abort"` release
    /// build). SCRAM frames are always small; 64KiB is generous headroom.
    async fn read_sasl_message_length(&mut self, what: &str) -> Result<usize> {
        self.read_validated_length(4, 65536, what).await
    }

    /// Read and validate an i32 length prefix before it becomes a `usize`
    /// allocation size. A raw negative value (e.g. a hostile `-1`) sign-
    /// extends to `usize::MAX` on an unchecked `as usize` cast, which then
    /// passes any naive `length < N` floor check unchanged and drives
    /// `Vec::with_capacity(usize::MAX - N)` — a capacity-overflow panic that
    /// aborts the process under the `release-server` profile's
    /// `panic = "abort"` (an unauthenticated remote DoS if the reader runs
    /// pre-auth, as pgwire's startup and main-loop readers do). `min` is the
    /// frame's own header size (the length field counts itself); `max`
    /// bounds the body so a garbage-but-positive length can't request an
    /// absurd allocation either.
    async fn read_validated_length(&mut self, min: i32, max: i32, what: &str) -> Result<usize> {
        let raw = self.read_i32().await?;
        if !(min..=max).contains(&raw) {
            return Err(anyhow!("invalid {what} length: {raw}"));
        }
        Ok(raw as usize)
    }

    /// Parse startup parameters
    fn parse_startup_params(&self, data: &[u8]) -> Result<HashMap<String, String>> {
        let mut params = HashMap::new();
        let mut cursor = Cursor::new(data);

        loop {
            let key = self.read_cstring(&mut cursor)?;
            if key.is_empty() {
                break;
            }
            let value = self.read_cstring(&mut cursor)?;
            params.insert(key, value);
        }

        Ok(params)
    }

    /// Handle simple query
    async fn handle_query(&mut self, body: &[u8]) -> Result<()> {
        let raw_query = self.parse_cstring(body)?;
        debug!("Received query: {}", raw_query);
        // Lex the whole simple-query message first (matching PostgreSQL): an
        // unterminated string literal, comment or dollar-quote anywhere in the
        // message is a syntax error (42601) and runs nothing.
        let statements = match Self::split_sql_statements_checked(&raw_query) {
            Ok(statements) => statements,
            Err(error) => {
                if error.sqlstate() == STATEMENT_TOO_COMPLEX
                    && self.transaction_state_is_failed().await
                {
                    self.send_error(
                        "ERROR",
                        "25P02",
                        "current transaction is aborted, commands ignored until end of transaction block",
                    )
                    .await?;
                } else {
                    self.send_error("ERROR", error.sqlstate(), &error.to_string())
                        .await?;
                }
                self.send_ready_for_query(self.transaction_status_byte().await)
                    .await?;
                return Ok(());
            }
        };
        // Leading comments or semicolons alone (pgx `Ping()` sends `-- ping`)
        // are empty queries, answered with EmptyQueryResponse, as PostgreSQL does.
        if statements.is_empty() {
            self.send_empty_query_response().await?;
            self.send_ready_for_query(self.transaction_status_byte().await)
                .await?;
            return Ok(());
        }
        // ADR-018 amendment 2026-12-15: outside an explicit transaction, a
        // Query message holding more than one statement is ONE implicit
        // transaction — its writes stage as they run and commit together at
        // the end of the message, and an error discards all of them
        // (PostgreSQL's implicit transaction block for a multi-statement
        // simple Query). A lone statement keeps the direct path, atomic by
        // itself. `BEGIN` promotes an open unit; `finish_implicit_unit` ends it.
        if statements
            .iter()
            .filter(|s| !is_empty_sql_statement(s))
            .count()
            > 1
            && !self.transaction_in_progress().await
            && !self.transaction_state_is_failed().await
        {
            self.implicit_open = true;
        }
        let query = strip_leading_sql_comments(&raw_query).to_string();

        // ADR-018 P2.D (TD-076): classify once; real control executes,
        // recognized-but-unsupported forms fail closed with the reason.
        // SINGLE statements only: a multi-statement batch is split below and
        // classified per statement — whole-string classification would
        // mis-read a mid-batch word ("BEGIN WORK; ..." tokenizes
        // words[1] as "WORK;") and reject valid PG batches with 0A000.
        let single_statement =
            (statements.len() == 1).then(|| strip_leading_sql_comments(&statements[0]));
        let transaction_statement = single_statement.and_then(classify_transaction_statement);

        // In a FAILED transaction every non-ending statement errors until
        // ROLLBACK/COMMIT (PostgreSQL 25P02 semantics).
        if !ends_failed_transaction(&transaction_statement)
            && self.transaction_state_is_failed().await
        {
            self.send_error(
                "ERROR",
                "25P02",
                "current transaction is aborted, commands ignored until end of transaction block",
            )
            .await?;
            self.send_ready_for_query('E').await?;
            return Ok(());
        }

        match transaction_statement {
            Some(TransactionStatement::Control(control)) => {
                return self.handle_transaction_control(control, true).await;
            }
            Some(TransactionStatement::Unsupported(reason)) => {
                self.send_error("ERROR", "0A000", &reason).await?;
                self.send_ready_for_query(self.transaction_status_byte().await)
                    .await?;
                return Ok(());
            }
            None => {}
        }

        // P2.D: DDL inside a transaction is rejected — the buffer is DML-only,
        // and executing DDL immediately would make ROLLBACK silently not undo
        // it (worse than a clean rejection).
        let upper = query.to_uppercase();
        // COPY too: its writes bypass the DML-only buffer, so executing one
        // inside a transaction would make ROLLBACK silently not undo it.
        if (upper.starts_with("CREATE")
            || upper.starts_with("ALTER")
            || upper.starts_with("DROP")
            || upper.starts_with("COPY")
            || upper.starts_with("COMPACT"))
            && self.transaction_in_progress().await
        {
            self.send_error(
                "ERROR",
                "0A000",
                "transactional DDL is not supported yet (ADR-018 P2.D); commit or roll back the current transaction first",
            )
            .await?;
            // The send_error hook FAILED the transaction (any error inside an
            // active txn aborts it) — report the true post-error status byte,
            // not a hardcoded in-transaction 'T'.
            self.send_ready_for_query(self.transaction_status_byte().await)
                .await?;
            return Ok(());
        }

        if let Some(single) = single_statement
            && Self::is_set_statement(single)
        {
            match self.execute_set_parameter(single).await {
                Ok(()) => {}
                Err(e) => {
                    self.send_error("ERROR", "42601", &format!("SET failed: {}", e))
                        .await?;
                }
            }
            self.send_ready_for_query(self.transaction_status_byte().await)
                .await?;
            return Ok(());
        }

        // NOTE (ADR-018 P2.D): the former whole-batch transaction rejection is
        // gone — control statements execute inline in the loop below, which is
        // what makes `BEGIN; INSERT …; COMMIT;` work. Per-statement
        // classification + abort-on-error remain, so the historical
        // silent-INSERT-drop bug stays fixed by construction.
        for statement in statements {
            if is_empty_sql_statement(&statement) {
                self.send_empty_query_response().await?;
                continue;
            }
            let statement = strip_leading_sql_comments(&statement).to_string();
            // Control statements execute inline (no per-statement RFQ; the
            // batch sends one at the end from the session status byte).
            let stmt_txn = classify_transaction_statement(&statement);
            // FAILED-transaction gate inside batches: 25P02 for everything
            // except COMMIT and ROLLBACK.
            if self.transaction_state_is_failed().await && !ends_failed_transaction(&stmt_txn) {
                self.send_error(
                    "ERROR",
                    "25P02",
                    "current transaction is aborted, commands ignored until end of transaction block",
                )
                .await?;
                break;
            }
            match stmt_txn {
                Some(TransactionStatement::Control(control)) => {
                    let errors_before = self.errors_sent;
                    self.handle_transaction_control(control, false).await?;
                    if self.errors_sent != errors_before {
                        break;
                    }
                    continue;
                }
                Some(TransactionStatement::Unsupported(reason)) => {
                    self.send_error("ERROR", "0A000", &reason).await?;
                    self.transaction_fail_if_active().await;
                    break;
                }
                None => {}
            }
            // Translate each statement to ProximaDB format. A `SHOW` becomes
            // a `SELECT`, and only a validated `SHOW` is answered by its
            // settings (malformed `SHOW x AS timezone` is 42601).
            let from_show = is_show_statement(&statement);
            let to_translate = if from_show {
                let Some(setting) = parse_show_setting(&statement) else {
                    self.send_error(
                        "ERROR",
                        "42601",
                        &format!("syntax error in SHOW statement: {statement:?}"),
                    )
                    .await?;
                    self.transaction_fail_if_active().await;
                    break;
                };
                format!("SHOW {setting}")
            } else {
                statement.clone()
            };
            let translated = match self.translator.translate(&to_translate) {
                // The legacy translator rewrites NOW() and JSON operators
                // even inside quoted values. The engine can plan this SQL
                // directly, as Describe and Execute do on the extended path.
                Ok(t)
                    if t != to_translate
                        && !from_show
                        && super::relational_pipeline::constant_selects_are_evaluated()
                        && super::relational_pipeline::is_from_less_select(&to_translate) =>
                {
                    to_translate.clone()
                }
                Ok(t) => t,
                Err(e) => {
                    self.send_error("ERROR", "42601", &format!("Syntax error: {}", e))
                        .await?;
                    // Stop processing subsequent statements on error to
                    // match PostgreSQL's "abort on error" semantics
                    // inside a multi-statement query. Inside a transaction
                    // the abort also FAILS the transaction (25P02 from here
                    // until ROLLBACK).
                    self.transaction_fail_if_active().await;
                    break;
                }
            };
            // A translator may add syntax (for example nested JSON calls).
            // Check changed text before dispatch walks it.
            if translated != to_translate
                && let Err(error) = tokenize_admitted(&translated)
            {
                self.send_error("ERROR", error.sqlstate(), &error.to_string())
                    .await?;
                break;
            }
            // Panic-guard the SQL execution path. Several SELECT
            // shapes (aggregates, JOINs, certain catalog views)
            // currently panic inside the executor; without this
            // guard the panic propagates up and the runtime drops
            // the TCP connection, leaving the client with an EOF.
            // The guard converts those panics into well-formed
            // PostgreSQL ErrorResponse messages (SQLSTATE XX000 —
            // "internal error") so clients see a real SQL error
            // and the connection survives. This is a stopgap until
            // each crasher is implemented properly (Phase 1.3+ for
            // the easier ones, Phase 2 for the relational planner).
            //
            // After a panic the connection state may be partially
            // corrupted (mid-response writes), so we still stop
            // processing subsequent statements in this multi-
            // statement query.
            // An ErrorResponse may be written successfully. PostgreSQL
            // stops the current simple-query batch in that case too.
            let errors_before = self.errors_sent;
            let exec_result = std::panic::AssertUnwindSafe(self.execute_query(
                &translated,
                from_show,
                &to_translate,
            ))
            .catch_unwind()
            .await;
            match exec_result {
                Ok(Ok(())) if self.errors_sent != errors_before => {
                    self.transaction_fail_if_active().await;
                    break;
                }
                Ok(Ok(())) => {}
                // A FATAL (atomic commit outcome unknown) was already sent: end the
                // connection instead of following it with an ERROR + ReadyForQuery
                // (review S4a F2).
                Ok(Err(e)) if e.downcast_ref::<AtomicCommitFatal>().is_some() => return Err(e),
                Ok(Err(e)) => {
                    let message = format!("execution failed: {e}");
                    self.send_error("ERROR", execution_error_sqlstate(&e), &message)
                        .await?;
                    self.transaction_fail_if_active().await;
                    break;
                }
                Err(panic_payload) => {
                    let panic_msg = Self::panic_payload_to_string(&panic_payload);
                    error!(
                        target: "proximadb::pgwire::panic_guard",
                        statement = %statement,
                        panic = %panic_msg,
                        "pgwire execution panicked; converted to SQL error"
                    );
                    // Best-effort error response. If writing fails
                    // (socket already closed), let `?` propagate
                    // so the connection loop exits cleanly.
                    self.send_error(
                        "ERROR",
                        "XX000",
                        &format!(
                            "internal pgwire error: {} (likely an \
                             unsupported SQL feature; see ADR-018)",
                            panic_msg
                        ),
                    )
                    .await?;
                    break;
                }
            }
        }

        // The message's implicit unit ends with the message (ADR-018 amendment
        // 2026-12-15): what its statements staged becomes durable now — or
        // not at all, since an error above already discarded it. An explicit
        // transaction continues, as does a failed one.
        self.finish_implicit_unit().await?;

        // Send ready for query — status byte reflects the transaction state.
        self.send_ready_for_query(self.transaction_status_byte().await)
            .await?;

        Ok(())
    }

    /// Best-effort downcast of a panic payload to a printable
    /// string. Standard panic payloads are either `&'static str`
    /// (from `panic!("literal")`) or `String` (from
    /// `panic!("{}", x)`); we fall back to a generic marker
    /// otherwise so the error message is always non-empty.
    fn panic_payload_to_string(payload: &Box<dyn std::any::Any + Send>) -> String {
        if let Some(s) = payload.downcast_ref::<&str>() {
            (*s).to_string()
        } else if let Some(s) = payload.downcast_ref::<String>() {
            s.clone()
        } else {
            "unrecoverable error (panic payload not stringifiable)".to_string()
        }
    }

    // ── ADR-018 P2.D (TD-076): transaction control + buffering ──────────

    async fn transaction_status_byte(&self) -> char {
        self.session.read().await.transaction_state.status_byte()
    }

    async fn transaction_in_progress(&self) -> bool {
        matches!(
            self.session.read().await.transaction_state,
            super::session::TransactionState::InTransaction
        )
    }

    async fn transaction_is_read_only(&self) -> bool {
        self.transaction_buffer.read_only
    }

    async fn transaction_state_is_failed(&self) -> bool {
        matches!(
            self.session.read().await.transaction_state,
            super::session::TransactionState::Failed
        )
    }

    /// Abort an ACTIVE transaction on a statement error (the batch loop's
    /// error/panic breaks). No-op when idle.
    async fn transaction_fail_if_active(&mut self) {
        let mut session = self.session.write().await;
        if matches!(
            session.transaction_state,
            super::session::TransactionState::InTransaction
        ) {
            session.fail_transaction();
        }
    }

    /// The DML service a read goes through: the open unit's staged view when
    /// one is open — the connection reads its own uncommitted writes, and no
    /// other connection does — else the shared service.
    fn read_dml(&self) -> Option<Arc<DmlService>> {
        match &self.staged {
            Some(unit) => Some(unit.read_service()),
            None => self.dml_service.clone(),
        }
    }

    /// A session timeout parameter in milliseconds (`statement_timeout`,
    /// `lock_timeout`), when set above zero.
    async fn session_timeout(&self, name: &str) -> Option<std::time::Duration> {
        self.session
            .read()
            .await
            .parameters
            .get(name)
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|ms| *ms > 0)
            .map(std::time::Duration::from_millis)
    }

    /// The session's `statement_timeout`, when set.
    async fn statement_timeout(&self) -> Option<std::time::Duration> {
        self.session_timeout("statement_timeout").await
    }

    /// The bounded wait for a later statement's table lock: the session's
    /// `lock_timeout` when set, else the default
    /// ([`crate::services::atomic_txn::CONNECTION_LOCK_WAIT`]).
    async fn lock_wait(&self) -> std::time::Duration {
        self.session_timeout("lock_timeout")
            .await
            .unwrap_or(crate::services::atomic_txn::CONNECTION_LOCK_WAIT)
    }

    /// Open the connection's staged unit unless it is open: an explicit
    /// transaction's, at its first write, or an implicit unit's.
    fn open_staged_unit(&mut self) -> Result<(), (&'static str, String)> {
        if self.staged.is_some() {
            return Ok(());
        }
        let Some(dml) = self.dml_service.clone() else {
            return Err((
                "XX000",
                "no DML service is wired for this connection".to_string(),
            ));
        };
        let unit = crate::services::atomic_txn::StagedDmlTransaction::begin_lazy(&dml)
            .map_err(|error| (error.sqlstate("XX000"), error.message()))?;
        self.staged = Some(unit);
        Ok(())
    }

    /// Discard the open unit: nothing was durable, and dropping it releases
    /// its table locks and DML lease guards.
    fn abort_staged(&mut self) {
        if let Some(unit) = self.staged.take() {
            unit.abort();
        }
        self.staged_statements = 0;
        self.staged_sql_bytes = 0;
    }

    /// Stage one DML statement into the open unit (opening it if none is) and
    /// return the statement's real result: the rows it touched were written
    /// to the unit's overlay, so its count is the command tag and its
    /// `RETURNING` rows, if any, are in the result. The P2.D bounds (54000)
    /// abort the unit, as they aborted the buffer.
    async fn stage_statement(
        &mut self,
        statement: crate::services::dml::DmlStatement,
        tenant_ctx: Option<crate::storage::tenant::context::TenantContext>,
        table: &str,
        sql_bytes: usize,
        returning: Vec<crate::services::dml::ReturningItem>,
    ) -> Result<crate::services::dml::DmlResult, crate::services::atomic_txn::AtomicTxnError> {
        use crate::services::atomic_txn::{AtomicStatement, AtomicTxnError};
        if self.staged_statements >= TRANSACTION_MAX_ENTRIES
            || self.staged_sql_bytes.saturating_add(sql_bytes) > TRANSACTION_MAX_BYTES
        {
            self.abort_staged();
            return Err(AtomicTxnError::Unsupported(format!(
                "transaction exceeds the in-memory write buffer limit ({TRANSACTION_MAX_ENTRIES} statements / {TRANSACTION_MAX_BYTES} bytes); the transaction has been aborted (ADR-018 P2.D)"
            )));
        }
        // ADR-095 review B1: INSERT…SELECT / INSERT OVERWRITE write through the
        // table-write executor, which would bypass transaction staging and make
        // them durable before COMMIT.
        if matches!(
            statement,
            crate::services::dml::DmlStatement::InsertSelect { .. }
                | crate::services::dml::DmlStatement::InsertOverwrite { .. }
        ) {
            self.abort_staged();
            return Err(AtomicTxnError::Unsupported(
                "INSERT … SELECT / INSERT OVERWRITE inside a transaction is not supported yet; \
                 the transaction has been aborted (ADR-095)"
                    .to_string(),
            ));
        }
        let lock_wait = self.lock_wait().await;
        let timeout = self.statement_timeout().await;
        if let Err(error) = self.open_staged_unit() {
            return Err(AtomicTxnError::Unsupported(error.1));
        }
        let Some(mut unit) = self.staged.take() else {
            return Err(AtomicTxnError::Unsupported(
                "no transaction is open for this write".to_string(),
            ));
        };
        unit.set_lock_wait(lock_wait);
        let atomic = AtomicStatement::new(statement, tenant_ctx, table).with_returning(returning);
        // Boxed for the same stack reason as `execute_autocommit_dml` (TD-STACK-1).
        let outcome = Box::pin(unit.execute(&atomic, timeout)).await;
        match outcome {
            Ok((unit, result)) => {
                self.staged = Some(unit);
                self.staged_statements += 1;
                self.staged_sql_bytes = self.staged_sql_bytes.saturating_add(sql_bytes);
                Ok(result)
            }
            // The statement failed and consumed the unit: an implicit unit is
            // over (its earlier writes are discarded with it); an explicit
            // transaction FAILED (the error hook does that) and has nothing
            // left to commit.
            Err(error) => {
                self.staged_statements = 0;
                self.staged_sql_bytes = 0;
                self.implicit_open = false;
                Err(error)
            }
        }
    }

    /// Make the open unit's writes durable as one unit and discard it. On
    /// failure the error is sent here: an indeterminate outcome as FATAL 08007
    /// (ending the connection, so no ROLLBACK tag can follow a committed
    /// transaction), anything else as ERROR with `fallback` for a failure the
    /// error does not type itself. `Ok(())` with no unit open.
    async fn commit_staged_unit(&mut self, fallback: &'static str) -> Result<()> {
        let Some(unit) = self.staged.take() else {
            return Ok(());
        };
        self.staged_statements = 0;
        self.staged_sql_bytes = 0;
        let written = match Box::pin(unit.commit()).await {
            Ok(written) => written,
            Err(error) => {
                let message = format!("at COMMIT: {}", error.message());
                if error.maybe_durable() {
                    self.send_error("FATAL", "08007", &message).await?;
                    return Err(AtomicCommitFatal(message).into());
                }
                self.send_error("ERROR", error.sqlstate(fallback), &message)
                    .await?;
                return Err(anyhow!("atomic transaction commit failed: {message}"));
            }
        };
        debug!(tables = ?written, "transaction committed as one unit");
        Ok(())
    }

    /// End the implicit unit at its message or Sync boundary (ADR-018
    /// amendment 2026-12-15): what its statements staged becomes durable now,
    /// or not at all — an error already discarded it. An explicit transaction
    /// continues across the boundary.
    async fn finish_implicit_unit(&mut self) -> Result<()> {
        if !self.implicit_open {
            return Ok(());
        }
        self.implicit_open = false;
        if self.staged.is_none() {
            return Ok(());
        }
        // A recoverable failure at the boundary: ErrorResponse, then the
        // caller's ReadyForQuery reports idle (the unit is over either way).
        if let Err(error) = self.commit_staged_unit("XX000").await {
            if error.downcast_ref::<AtomicCommitFatal>().is_some() {
                return Err(error);
            }
            error!("implicit transaction commit failed: {error:#}");
        }
        Ok(())
    }

    /// Execute one classified transaction-control statement. Sends the
    /// CommandComplete always; sends ReadyForQuery only when `send_rfq`
    /// (the simple-query single-statement path — batch and extended paths
    /// send one RFQ at Sync/batch end, from the session status byte).
    async fn handle_transaction_control(
        &mut self,
        control: TransactionControl,
        send_rfq: bool,
    ) -> Result<()> {
        use super::session::TransactionState;
        // A WARNING PostgreSQL answers a harmless misuse with (NoticeResponse),
        // and a ParameterStatus it reports after a session default changed.
        let mut notice: Option<(&'static str, String)> = None;
        let mut parameter_status: Option<(&'static str, &'static str)> = None;
        let completion: &'static str = match control {
            TransactionControl::Begin { read_only } => {
                let state = self.session.read().await.transaction_state;
                match state {
                    // Nested BEGIN: PostgreSQL warns and keeps the outer transaction.
                    TransactionState::InTransaction => {
                        notice = Some((
                            "25001",
                            "there is already a transaction in progress".to_string(),
                        ));
                    }
                    // BEGIN in an ABORTED transaction is also a no-op in
                    // PostgreSQL: only ROLLBACK escapes the failed state.
                    // Treating Failed as fresh here silently discarded the
                    // aborted transaction's pending writes while letting
                    // subsequent writes commit in a new transaction — a
                    // silent data-loss shape, not a PG-compatible
                    // "warning and stay aborted".
                    TransactionState::Failed => {}
                    TransactionState::Idle => {
                        self.session.write().await.begin_transaction();
                        let session_default = self.transaction_buffer.session_default_read_only;
                        self.transaction_buffer.clear();
                        self.transaction_buffer.session_default_read_only = session_default;
                        // Explicit BEGIN characteristics override the
                        // session default (PG): `BEGIN READ WRITE` after
                        // `SET SESSION CHARACTERISTICS ... READ ONLY` is a
                        // read-write transaction.
                        self.transaction_buffer.read_only =
                            read_only.or(session_default).unwrap_or(false);
                        // ADR-018 amendment 2026-12-15: an implicit unit's
                        // staged writes are this explicit transaction's now.
                        self.implicit_open = false;
                    }
                }
                "BEGIN"
            }
            TransactionControl::SetTransaction { read_only, session } => {
                if session {
                    // The session default: every later transaction's, reported
                    // to the client as PostgreSQL reports it.
                    self.transaction_buffer.session_default_read_only = read_only;
                    if let Some(read_only) = read_only {
                        parameter_status = Some((
                            "default_transaction_read_only",
                            if read_only { "on" } else { "off" },
                        ));
                    }
                } else if self.transaction_in_progress().await {
                    if let Some(read_only) = read_only {
                        self.transaction_buffer.read_only = read_only;
                    }
                } else {
                    // PostgreSQL: a WARNING, and nothing is kept for the next
                    // transaction — `SET SESSION CHARACTERISTICS` sets that.
                    notice = Some((
                        "25P01",
                        "SET TRANSACTION can only be used in transaction blocks".to_string(),
                    ));
                }
                "SET"
            }
            TransactionControl::Commit => {
                let state = self.session.read().await.transaction_state;
                match state {
                    // COMMIT outside a transaction: a WARNING and the tag.
                    // Inside an implicit unit it is a no-op too — the unit
                    // still ends with its message (PostgreSQL).
                    TransactionState::Idle => {
                        notice = Some(("25P01", "there is no transaction in progress".to_string()));
                        "COMMIT"
                    }
                    // COMMIT in a FAILED transaction behaves as ROLLBACK and
                    // reports the ROLLBACK tag (PostgreSQL semantics).
                    TransactionState::Failed => {
                        self.abort_staged();
                        self.transaction_buffer.clear();
                        self.session.write().await.rollback_transaction();
                        "ROLLBACK"
                    }
                    TransactionState::InTransaction => {
                        if let Err(error) = self.commit_staged_unit("25P02").await {
                            // The error response is already on the wire.
                            error!("transaction COMMIT failed: {error:#}");
                            if error.downcast_ref::<AtomicCommitFatal>().is_some() {
                                // FATAL already sent: end the connection.
                                return Err(error);
                            }
                            // Nothing was committed and the transaction is
                            // over: back to idle, as after a failed COMMIT in
                            // PostgreSQL. Only the single-statement path owns
                            // its RFQ here — batch/extended paths send exactly
                            // one RFQ at Sync/batch end.
                            self.transaction_buffer.clear();
                            self.session.write().await.rollback_transaction();
                            if send_rfq {
                                self.send_ready_for_query(self.transaction_status_byte().await)
                                    .await?;
                            }
                            return Ok(());
                        }
                        self.transaction_buffer.clear();
                        self.session.write().await.commit_transaction();
                        // What follows in this batch (or Sync group) is a new
                        // implicit unit (PostgreSQL: `BEGIN; …; COMMIT; INSERT;
                        // SELECT 1/0` keeps the committed block and discards
                        // the INSERT). The single-statement path (`send_rfq`)
                        // has nothing following.
                        if !send_rfq {
                            self.implicit_open = true;
                        }
                        "COMMIT"
                    }
                }
            }
            TransactionControl::Rollback => {
                if self.session.read().await.transaction_state == TransactionState::Idle {
                    notice = Some(("25P01", "there is no transaction in progress".to_string()));
                    // Inside an implicit unit ROLLBACK discards what the unit
                    // staged so far, and the unit continues with its message.
                } else {
                    self.transaction_buffer.clear();
                    self.session.write().await.rollback_transaction();
                    if !send_rfq {
                        self.implicit_open = true;
                    }
                }
                self.abort_staged();
                "ROLLBACK"
            }
        };
        if let Some((code, message)) = &notice {
            self.send_notice(code, message).await?;
        }
        if let Some((name, value)) = parameter_status {
            self.send_parameter_status(name, value).await?;
        }
        self.send_command_complete(completion).await?;
        if send_rfq {
            self.send_ready_for_query(self.transaction_status_byte().await)
                .await?;
        }
        Ok(())
    }

    /// ADR-095 / TD-PGOLTP-1 S4a: run one autocommit DML statement.
    ///
    /// With `[oltp] atomic_commit` on, the canonical WAL writes each
    /// `write_mutations` call as ONE group frame, so a statement that makes a
    /// single write call — INSERT, UPDATE, UPSERT, or a DELETE with no ON DELETE
    /// children — is already crash-atomic on the direct path. INSERT … SELECT
    /// is NOT: the table-write executor writes in 1024-row batches (one call
    /// each), a known gap recorded in TD-PGOLTP-1. Only a DELETE whose cascade
    /// closure is non-empty writes several tables in several calls; that one
    /// runs as a one-statement atomic unit, so child and parent rows commit
    /// together. If the unit cannot be formed (lock-set resolution fails) or is
    /// refused as unsupported (a non-relational route, the oltp-integrity key
    /// store) nothing was written and the statement runs on the direct path —
    /// non-atomic across tables, logged at warn.
    async fn execute_autocommit_dml(
        &self,
        dml_service: &Arc<crate::services::dml::DmlService>,
        statement: crate::services::dml::DmlStatement,
        tenant_ctx: Option<&crate::storage::tenant::context::TenantContext>,
        table: &str,
        write_tenant: &str,
        returning: &[crate::services::dml::ReturningItem],
    ) -> std::result::Result<crate::services::dml::DmlResult, AutocommitFailure> {
        use crate::services::atomic_txn::{
            AtomicStatement, AtomicTxnError, execute_atomically_with_lock_set, lock_set_for,
        };
        use crate::services::dml::DmlStatement;

        let gate_on = crate::services::oltp_gate::atomic_commit_enabled();
        if gate_on && matches!(statement, DmlStatement::Delete { .. }) {
            let unit = [
                AtomicStatement::new(statement.clone(), tenant_ctx.cloned(), table)
                    .with_returning(returning.to_vec()),
            ];
            // A resolution failure here is the statement's own failure (unknown
            // table, …): let the direct path report it with its usual SQLSTATE.
            let lock_set = lock_set_for(dml_service, &unit).await.unwrap_or_default();
            if lock_set.len() > 1 {
                let timeout = self
                    .session
                    .read()
                    .await
                    .parameters
                    .get("statement_timeout")
                    .and_then(|v| v.parse::<u64>().ok())
                    .filter(|ms| *ms > 0)
                    .map(std::time::Duration::from_millis);
                // Boxed: an `async fn` is sized for ALL its branches, so leaving
                // the (large) atomic future inline would grow every autocommit
                // statement's future. The pgwire workers already run close to
                // their stack limit (TD-STACK-1).
                match Box::pin(execute_atomically_with_lock_set(
                    dml_service,
                    &unit,
                    timeout,
                    lock_set,
                ))
                .await
                {
                    Ok(mut done) => {
                        return done.results.pop().ok_or_else(|| {
                            AutocommitFailure::Atomic(AtomicTxnError::Setup(anyhow!(
                                "atomic execution returned no result"
                            )))
                        });
                    }
                    Err(AtomicTxnError::Statement { error, .. }) => {
                        return Err(AutocommitFailure::Statement(error));
                    }
                    Err(AtomicTxnError::Unsupported(reason)) => {
                        tracing::warn!(
                            %reason,
                            table,
                            "cascading DELETE cannot commit atomically; running it on the direct \
                             path (child and parent rows are NOT written as one unit)"
                        );
                    }
                    Err(other) => return Err(AutocommitFailure::Atomic(other)),
                }
            }
        }
        let run = if returning.is_empty() {
            dml_service.execute_scoped(statement, tenant_ctx).boxed()
        } else {
            dml_service
                .execute_scoped_returning(statement, tenant_ctx)
                .boxed()
        };
        let outcome = match run.await {
            Ok(result) => Ok(result),
            // With the gate on, an indeterminate WAL write on the direct path is
            // reported like the atomic path's: outcome unknown, FATAL 08007.
            Err(error)
                if gate_on
                    && error.chain().any(|cause| {
                        cause
                            .downcast_ref::<crate::services::canonical_wal::WalAppendIndeterminate>(
                            )
                            .is_some()
                    }) =>
            {
                Err(AutocommitFailure::Atomic(AtomicTxnError::OutcomeUnknown {
                    reason: format!("{error:#}"),
                    written_tables: vec![table.to_string()],
                }))
            }
            // Durable but not applied (the record store poisoned itself): the
            // write reappears on restart replay, so it must not read as a plain
            // statement failure a driver would retry.
            Err(error)
                if error.chain().any(|cause| {
                    cause
                        .downcast_ref::<crate::services::txn_staging::CommitOutcomeUnknown>()
                        .is_some()
                }) =>
            {
                Err(AutocommitFailure::Atomic(AtomicTxnError::OutcomeUnknown {
                    reason: format!("{error:#}"),
                    written_tables: vec![table.to_string()],
                }))
            }
            // A poisoned appender refused before writing: nothing landed, but
            // every write will fail until a restart — say so instead of letting
            // the statement fallback (e.g. 42P01) suggest a client error.
            Err(error)
                if gate_on
                    && error.chain().any(|cause| {
                        cause
                            .downcast_ref::<crate::services::canonical_wal::WalAppenderPoisoned>()
                            .is_some()
                    }) =>
            {
                Err(AutocommitFailure::Atomic(AtomicTxnError::Commit(error)))
            }
            Err(error) => Err(AutocommitFailure::Statement(error)),
        };
        if outcome.is_ok()
            || matches!(&outcome, Err(AutocommitFailure::Atomic(error)) if error.maybe_durable())
        {
            super::relational_pipeline::invalidate_olap_result_cache_for(write_tenant, table).await;
        }
        outcome
    }

    /// Report an [`AutocommitFailure::Atomic`] on the wire. An outcome-unknown
    /// failure is FATAL 08007 and ends the connection (the error is returned).
    async fn send_autocommit_atomic_failure(
        &mut self,
        error: crate::services::atomic_txn::AtomicTxnError,
    ) -> Result<()> {
        let message = error.message();
        if error.maybe_durable() {
            self.send_error("FATAL", "08007", &message).await?;
            return Err(AtomicCommitFatal(message).into());
        }
        self.send_error("ERROR", error.sqlstate("XX000"), &message)
            .await
    }

    /// A DML statement's own failure, on the wire as the direct path has
    /// always reported it: a DML lock conflict 55P03, a typed integrity
    /// violation its own class (TD-DML-1), a missing table or column its own,
    /// anything else internal (XX000; UPDATE keeps its historical 0A000).
    /// Both the autocommit and the staged path answer through here.
    async fn send_dml_statement_error(&mut self, verb: DmlVerb, e: anyhow::Error) -> Result<()> {
        if let Some((resource, holder)) = crate::errors::extract_dml_lock_conflict(&e) {
            let msg = match holder {
                Some(h) => format!("lock not available on {resource} (held by {h})"),
                None => format!("lock not available on {resource}"),
            };
            warn!("DmlService {} blocked by DML lock: {msg}", verb.as_str());
            return self.send_error("ERROR", "55P03", &msg).await;
        }
        match verb {
            DmlVerb::Update => {
                warn!("DmlService UPDATE: {}", e);
                let code = dml_error_sqlstate(&e, "0A000");
                self.send_error("ERROR", code, &format!("{}", e)).await
            }
            other => {
                warn!("DmlService {} failed: {}", other.as_str(), e);
                let code = dml_error_sqlstate(&e, "XX000");
                self.send_error(
                    "ERROR",
                    code,
                    &format!("{} failed: {}", other.failure_label(), e),
                )
                .await
            }
        }
    }

    /// A staged statement's failure ([`AtomicTxnError`]): the statement's own
    /// error through [`Self::send_dml_statement_error`], a timeout 57014, a
    /// lock that did not come 55P03, an unsupported shape 0A000, and anything
    /// else with the class the error types itself as.
    async fn send_dml_unit_error(
        &mut self,
        verb: DmlVerb,
        error: crate::services::atomic_txn::AtomicTxnError,
    ) -> Result<()> {
        use crate::services::atomic_txn::AtomicTxnError;
        match error {
            AtomicTxnError::Statement { error, .. } => {
                self.send_dml_statement_error(verb, error).await
            }
            AtomicTxnError::Timeout { .. } => {
                self.send_error("ERROR", "57014", &error.message()).await
            }
            other => {
                self.send_error("ERROR", other.sqlstate("XX000"), &other.message())
                    .await
            }
        }
    }

    /// The result of a DML statement with a `RETURNING` list: the
    /// RowDescription (unless Describe already sent it — the extended
    /// protocol), one DataRow per returned record in the active result
    /// formats, then the verb's tag.
    async fn send_returning(
        &mut self,
        dml_service: &Arc<DmlService>,
        verb: DmlVerb,
        returning: &[crate::services::dml::ReturningItem],
        result: &crate::services::dml::DmlResult,
        table: &str,
        tenant_ctx: Option<&crate::storage::tenant::context::TenantContext>,
    ) -> Result<()> {
        let shape = match dml_service
            .returning_shape(table, returning, tenant_ctx)
            .await
        {
            Ok(shape) => shape,
            Err(error) => return self.send_dml_statement_error(verb, error).await,
        };
        let rows = match DmlService::project_returning(&result.returned_records, &shape) {
            Ok(rows) => rows,
            Err(error) => return self.send_dml_statement_error(verb, error).await,
        };
        let fields: Vec<FieldDescription> = shape
            .columns
            .iter()
            .map(|(name, column)| {
                FieldDescription::new(
                    name,
                    super::relational_pipeline::pg_type_for(&column.data_type),
                )
            })
            .collect();
        self.send_row_description(&fields).await?;
        self.send_pipeline_rows(&rows).await?;
        self.send_command_complete(&verb.command_tag(result.rows_affected))
            .await
    }

    /// A NoticeResponse: the WARNING PostgreSQL answers a harmless misuse
    /// with (a COMMIT outside a transaction, a nested BEGIN). Never touches
    /// the transaction state.
    async fn send_notice(&mut self, code: &str, message: &str) -> Result<()> {
        let len = 4 + 1 + "WARNING".len() + 1 + 1 + code.len() + 1 + 1 + message.len() + 1 + 1;
        self.write_buffer.put_u8(b'N');
        self.write_buffer.put_i32(len as i32);
        self.write_buffer.put_u8(b'S');
        self.write_buffer.put_slice(b"WARNING");
        self.write_buffer.put_u8(0);
        self.write_buffer.put_u8(b'C');
        self.write_buffer.put_slice(code.as_bytes());
        self.write_buffer.put_u8(0);
        self.write_buffer.put_u8(b'M');
        self.write_buffer.put_slice(message.as_bytes());
        self.write_buffer.put_u8(0);
        self.write_buffer.put_u8(0);
        self.flush_write_buffer().await
    }

    /// How many non-empty statements a Parse message holds, counted as
    /// PostgreSQL counts them: empty statements (`;;`, `; SELECT 1`,
    /// `SELECT 1;;`, comments and whitespace alone) do not add to the count,
    /// and a semicolon inside a literal (a dollar-quoted or escape-quoted one
    /// included) or a comment is not a separator. `Err` where the text does not
    /// tokenize (unterminated string, dollar-quote or comment) — Parse rejects
    /// it with `42601`.
    fn statement_count(query: &str) -> std::result::Result<usize, SqlAdmissionError> {
        use sqlparser::tokenizer::Token;

        let tokens = tokenize_admitted(query)?;
        let mut count = 0usize;
        let mut has_token = false;
        for tok in tokens {
            match tok.token {
                Token::EOF | Token::Whitespace(_) => {}
                Token::SemiColon => {
                    if has_token {
                        count += 1;
                        has_token = false;
                    }
                }
                _ => {
                    has_token = true;
                }
            }
        }
        if has_token {
            count += 1;
        }
        Ok(count)
    }

    /// Split a multi-statement SQL query on top-level semicolons using the SQL
    /// tokenizer so semicolons inside single-, double-, escape-, or
    /// dollar-quoted strings and inside line or nested block comments are never
    /// treated as separators. Returns `Err` if tokenization fails (e.g. an
    /// unterminated string literal, dollar-quote or comment).
    fn split_sql_statements_checked(
        query: &str,
    ) -> std::result::Result<Vec<String>, SqlAdmissionError> {
        use sqlparser::tokenizer::Token;

        let tokens = tokenize_admitted(query)?;
        let mut locations = ByteLocations::new(query);
        let mut statements = Vec::new();
        let mut seg_start = 0usize;
        let mut has_token = false;
        for tok in &tokens {
            match tok.token {
                Token::EOF | Token::Whitespace(_) => {}
                Token::SemiColon => {
                    let (Some(semi_start), Some(semi_end)) =
                        (locations.seek(tok.span.start), locations.seek(tok.span.end))
                    else {
                        return Err(SqlAdmissionError::InvalidSpan);
                    };
                    if has_token {
                        let slice = query[seg_start..semi_start].trim();
                        if !slice.is_empty() {
                            statements.push(slice.to_string());
                        }
                    }
                    seg_start = semi_end;
                    has_token = false;
                }
                _ => {
                    has_token = true;
                }
            }
        }
        if has_token {
            let slice = query[seg_start..].trim();
            if !slice.is_empty() {
                statements.push(slice.to_string());
            }
        }
        Ok(statements)
    }

    fn is_set_statement(query: &str) -> bool {
        query.trim_start().to_ascii_uppercase().starts_with("SET ")
    }

    async fn execute_set_parameter(&mut self, query: &str) -> Result<()> {
        let (name, value) = Self::parse_set_parameter(query)?;
        // TD-TENANT-1: the tenant session vars are the second pgwire
        // assertion entry point (after the startup `database`). Gate them
        // through the same policy — an ERROR, not a silent no-op, so the
        // client knows the assertion did not take effect.
        let normalized_name = name.trim().to_ascii_lowercase();
        if matches!(
            normalized_name.as_str(),
            "proximadb.write.tenant_id" | "proximadb.write_tenant_id"
        ) && let Err(message) = self.check_pgwire_tenant_assertion(&value)
        {
            self.send_error("ERROR", "28000", &message).await?;
            return Ok(());
        }
        // The wire speaks UTF-8 (the startup ParameterStatus says so). A
        // `SET NAMES` / `client_encoding` for any other encoding would be a
        // silent lie, so it is refused as PostgreSQL refuses an unknown one.
        if normalized_name == "client_encoding"
            && !matches!(
                value
                    .trim()
                    .trim_matches('\'')
                    .to_ascii_uppercase()
                    .as_str(),
                "UTF8" | "UTF-8" | "UNICODE"
            )
        {
            self.send_error(
                "ERROR",
                "22023",
                &format!("invalid value for parameter \"client_encoding\": \"{value}\"; this server speaks UTF-8 only"),
            )
            .await?;
            return Ok(());
        }
        {
            let mut session = self.session.write().await;
            session.set_parameter(&name, &value);
        }
        // PostgreSQL reports a changed application_name to the client; the
        // server keeps it for the session and reports it the same way.
        if normalized_name == "application_name" {
            self.send_parameter_status("application_name", &value)
                .await?;
        }
        self.send_command_complete("SET").await
    }

    fn parse_set_parameter(query: &str) -> Result<(String, String)> {
        let trimmed = query.trim().trim_end_matches(';').trim();
        let rest = trimmed
            .get(3..)
            .ok_or_else(|| anyhow!("missing SET parameter"))?
            .trim_start();
        let rest = rest
            .strip_prefix("SESSION ")
            .or_else(|| rest.strip_prefix("session "))
            .unwrap_or(rest)
            .trim_start();
        let rest = rest
            .strip_prefix("LOCAL ")
            .or_else(|| rest.strip_prefix("local "))
            .unwrap_or(rest)
            .trim_start();

        // `SET TIME ZONE value` is PostgreSQL's spelling of
        // `SET timezone = value`.
        if rest.len() > "TIME ZONE ".len()
            && rest[.."TIME ZONE ".len()].eq_ignore_ascii_case("TIME ZONE ")
        {
            let value = rest["TIME ZONE ".len()..].trim();
            if value.is_empty() {
                return Err(anyhow!("missing SET TIME ZONE value"));
            }
            return Ok(("timezone".to_string(), Self::strip_set_value_literal(value)));
        }

        // `SET NAMES value` is PostgreSQL's spelling of `SET client_encoding = value`.
        if rest.len() > "NAMES ".len() && rest[.."NAMES ".len()].eq_ignore_ascii_case("NAMES ") {
            let value = rest["NAMES ".len()..].trim();
            if value.is_empty() {
                return Err(anyhow!("missing SET NAMES value"));
            }
            return Ok((
                "client_encoding".to_string(),
                Self::strip_set_value_literal(value),
            ));
        }

        // Both separators found OUTSIDE quotes (a quoted name may contain
        // ' TO '; a quoted value may contain '='), then split at whichever
        // comes first — mis-splitting garbles the name and silently skips
        // the tenant assertion gate below.
        let eq_pos = crate::core::utils::find_ascii_ci_outside_quotes(rest, "=");
        let to_pos = crate::core::utils::find_ascii_ci_outside_quotes(rest, " TO ");
        let (name, value) = match (eq_pos, to_pos) {
            (Some(eq), Some(to)) if eq < to => (&rest[..eq], &rest[eq + 1..]),
            (_, Some(to)) => (&rest[..to], &rest[to + " TO ".len()..]),
            (Some(eq), None) => (&rest[..eq], &rest[eq + 1..]),
            (None, None) => {
                return Err(anyhow!("expected SET name = value or SET name TO value"));
            }
        };

        let name = name.trim().trim_matches('"').to_ascii_lowercase();
        if name.is_empty() {
            return Err(anyhow!("missing SET parameter name"));
        }

        Ok((name, Self::strip_set_value_literal(value)))
    }

    fn strip_set_value_literal(value: &str) -> String {
        // Same rule as strip_sql_literal (the two byte-identical twins
        // merged — one decode policy for pgwire literals).
        Self::strip_sql_literal(value)
    }

    /// Execute a translated query.
    ///
    /// E0 (TD-PGPORTAL-1 follow-up): the rate-limit check lives in the TWO
    /// metered entry points — here (every simple-protocol statement) and
    /// `execute_portal_query` (every Execute that runs a query, budgeted or
    /// not) — so
    /// each query pays exactly once regardless of which path serves it: a
    /// Declined budgeted Execute falls through to
    /// `execute_query_with_controls` UNMETERED (see its comment).
    /// A statement of the simple protocol. `from_show` says it is what the
    /// translator made of a `SHOW`: only such a statement is answered by the
    /// settings the translator writes (`SingleValueQuery`).
    async fn execute_query(
        &mut self,
        query: &str,
        from_show: bool,
        before_translation: &str,
    ) -> Result<()> {
        if self.check_pgwire_rate_limit().await? {
            return Ok(());
        }
        let origin = if from_show {
            PgQueryOrigin::TranslatedShow
        } else {
            PgQueryOrigin::Client
        };
        self.execute_query_with_controls(
            query,
            ExecutionControls::default(),
            origin,
            (!from_show).then_some(before_translation),
        )
        .await
    }

    /// E0 (TD-PGPORTAL-1 follow-up): the converged rate-limit check (the SAME
    /// `RateLimitState` REST uses). Called by the two metered entry points —
    /// `execute_query` (every simple-protocol statement) and
    /// `execute_portal_query` (EVERY Execute that runs a query: budgeted
    /// fast-path or unbudgeted fall-through) — NEVER by
    /// `execute_query_with_controls` itself (both of its arrival paths are
    /// already metered; a check there would double-charge). Returns `true`
    /// when the query was REFUSED (53400 sent).
    async fn check_pgwire_rate_limit(&mut self) -> Result<bool> {
        if let Some(limiter) = self.rate_limiter.clone()
            && limiter.enabled()
            && let Err(retry_after) = limiter.check_and_consume(self.peer_ip).await
        {
            self.send_error(
                "ERROR",
                "53400",
                &format!("rate limit exceeded; retry after {retry_after}s"),
            )
            .await?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Execute a translated query with request-scoped execution controls.
    ///
    /// E0 (in-process edge — `IN_PROCESS_EDGE_COLLAPSE_HLD_2026_06_19`): every
    /// pgwire query is scoped in a per-query `io_trace` span with tenant
    /// attribution, so the pgwire surface emits the *same* per-query I/O trace
    /// (object-store GETs/bytes, footer-cache outcomes, engine-ms) as REST/gRPC
    /// — closing the consistency gap where pgwire bypassed the edge middleware
    /// entirely. The tenant is the one already resolved for read routing
    /// (TD-064); no new identity source is introduced. The wrapper is a thin
    /// scope around the unchanged body in `_inner`.
    ///
    /// E0 rate-limiting is deliberately ABSENT here (TD-PGPORTAL-1 follow-up):
    /// the two callers are the metered entry points, and the Declined-portal
    /// fall-through arrives already metered — a check here would
    /// double-charge budgeted Executes.
    async fn execute_query_with_controls(
        &mut self,
        query: &str,
        mut controls: ExecutionControls,
        origin: PgQueryOrigin,
        legacy_sql: Option<&str>,
    ) -> Result<()> {
        let cancellation_flag = self.session.read().await.cancellation_flag.clone();
        cancellation_flag.store(false, Ordering::Relaxed);
        controls.cancellation_flag = Some(cancellation_flag);
        let (tenant, tenant_stable_id) = self.pgwire_resolve_read_tenant_identity().await;
        // E0 (edge consistency): give every pgwire query a request-id correlation
        // scope — matching REST's request_id middleware — so logs and error
        // envelopes carry it; then the per-query io_trace span (tenant-attributed,
        // carrying catalog-authoritative `tenant_stable_id` like REST v2 / gRPC / Flight).
        let request_id = crate::network::middleware::request_id::RequestId::generate();
        // Keep the dispatcher out of the enclosing task-local futures. Debug
        // builds otherwise reserve large stack slots for the dispatcher at
        // each wrapper, including on short catalog-only statements.
        let execution =
            Box::pin(self.execute_query_with_controls_inner(query, controls, origin, legacy_sql));
        proximadb_api::rest::errors::REQUEST_ID
            .scope(
                request_id.0,
                crate::observability::io_trace::instrument_with_stable_tenant(
                    Some(tenant),
                    tenant_stable_id,
                    "pgwire.query",
                    execution,
                ),
            )
            .await
    }

    async fn execute_query_with_controls_inner(
        &mut self,
        query: &str,
        controls: ExecutionControls,
        origin: PgQueryOrigin,
        legacy_sql: Option<&str>,
    ) -> Result<()> {
        if is_empty_sql_statement(query) {
            return self.send_empty_query_response().await;
        }
        let original = query;
        let query = dispatchable_statement(query);
        // Every rule below that reads words reads them here, outside string
        // literals, quoted identifiers and comments. Both protocols refuse
        // text that does not tokenize before they come here (a Parse message
        // at Parse, a simple message whole); this is the floor under them.
        let Some(screened) = Self::screened(query) else {
            return self
                .send_error(
                    "ERROR",
                    "42601",
                    "syntax error: failed to tokenize statement",
                )
                .await;
        };
        let upper = screened.trim().to_uppercase();

        // ADR-018 P2.D: the extended protocol honors the same control
        // classification. No ReadyForQuery here — Sync sends it from the
        // session status byte.
        let transaction_statement = classify_transaction_statement(query);
        // Failed-txn gate FIRST (mirrors handle_query / PG): every statement
        // other than COMMIT / ROLLBACK in an aborted transaction reports 25P02
        // — including BEGIN, SET TRANSACTION and unsupported forms, so both
        // wire paths agree.
        if !ends_failed_transaction(&transaction_statement)
            && self.transaction_state_is_failed().await
        {
            return self
                .send_error(
                    "ERROR",
                    "25P02",
                    "current transaction is aborted, commands ignored until end of transaction block",
                )
                .await;
        }
        match transaction_statement {
            Some(TransactionStatement::Control(control)) => {
                return self.handle_transaction_control(control, false).await;
            }
            Some(TransactionStatement::Unsupported(reason)) => {
                return self.send_error("ERROR", "0A000", &reason).await;
            }
            None => {}
        }
        {
            let upper_for_ddl = upper.trim().to_string();
            // COPY gates like DDL: un-buffered writes are un-rollbackable.
            if (upper_for_ddl.starts_with("CREATE")
                || upper_for_ddl.starts_with("ALTER")
                || upper_for_ddl.starts_with("DROP")
                || upper_for_ddl.starts_with("COPY")
                || upper_for_ddl.starts_with("COMPACT"))
                && self.transaction_in_progress().await
            {
                return self
                    .send_error(
                        "ERROR",
                        "0A000",
                        "transactional DDL is not supported yet (ADR-018 P2.D); commit or roll back the current transaction first",
                    )
                    .await;
            }
        }

        if (starts_as_select_or_with(&upper) || upper.starts_with("EXPLAIN"))
            && LegacySelect::has_only_source(query, &upper)
        {
            return self
                .send_error("ERROR", "0A000", "FROM ONLY requires inheritance support")
                .await;
        }

        // A SELECT without FROM past the bounds is refused before anything
        // below parses it (the one-value rule and the catalog shortcut read
        // the parse tree first); the pipeline would refuse it with the same
        // 54001. A Parse of it never gets this far.
        if let Some(message) = super::relational_pipeline::from_less_select_is_too_complex(original)
        {
            return self.send_relational_error(&message).await;
        }

        // Handle SHOW commands converted to SELECT, and the other one-value
        // queries drivers send. Describe reports the same column from the same
        // parse-tree classifier, so both protocols agree.
        if let Some((single, column)) =
            Self::single_value(query, &upper, origin == PgQueryOrigin::TranslatedShow)
        {
            let value = match single {
                SingleValueQuery::ServerVersion | SingleValueQuery::Version => {
                    PGWIRE_SERVER_VERSION.to_string()
                }
                SingleValueQuery::ServerEncoding | SingleValueQuery::ClientEncoding => {
                    "UTF8".to_string()
                }
                SingleValueQuery::TimeZone => "UTC".to_string(),
                // TD-064 S1: reflect the connection's effective schema
                // (namespace), honoring `SET search_path`.
                SingleValueQuery::SearchPath | SingleValueQuery::CurrentSchema => {
                    self.session.read().await.current_schema()
                }
                // TD-064 S1: the connection's catalog (`database` == account
                // == tenant), else the conventional `postgres`.
                SingleValueQuery::CurrentDatabase => self
                    .session
                    .read()
                    .await
                    .catalog_tenant()
                    .unwrap_or_else(|| "postgres".to_string()),
                SingleValueQuery::CurrentUser | SingleValueQuery::SessionUser => {
                    "postgres".to_string()
                }
                SingleValueQuery::MaxIndexKeys => "32".to_string(),
                SingleValueQuery::DefaultTransactionIsolation => "read committed".to_string(),
            };
            return self.send_single_value_result(&column, &value).await;
        }

        if upper.starts_with("EXPLAIN") {
            return self.execute_explain(query, controls, origin).await;
        }

        if let Some(tables) = parse_truncate_tables(query) {
            return self.execute_truncate(&tables).await;
        }

        // A catalog query is a parsed read-only statement (no writes, no
        // `SELECT ... INTO`, no invalid SQL) referencing a catalog relation
        // outside literals and quoted names. The same `is_catalog_shortcut`
        // predicate gates Describe and the portal fast paths.
        if Self::is_catalog_shortcut(query, &screened, &upper) {
            if crate::services::CatalogIntrospectionService::is_catalog_query(screened.trim()) {
                return self.execute_catalog_introspection_query(query).await;
            }
            // Handle pg_catalog / information_schema compatibility queries not
            // yet backed by xCatalog.
            return self.send_empty_result().await;
        }

        // Handle SELECT queries (including parenthesised set operations and
        // limits like `(SELECT 1) UNION SELECT 2` and `(SELECT 1) LIMIT 1`).
        // TD-185a: WITH (CTE) statements are dispatched here too.
        if starts_as_select_or_with(&upper) {
            // S5c new-pipeline interception. When the env flag is
            // set AND the SQL lowers cleanly against the in-memory
            // relational engine's catalog, route through
            // algebra → planner → executor instead of the legacy
            // vector-collection path. Lowering failures fall
            // through (e.g. `SELECT current_schema()` and other
            // pg-specific queries the new frontend doesn't accept).
            // TD-064: scope relational-pipeline reads to the connection tenant.
            let pipeline = self.try_run_relational_select_pipeline(query, controls.clone());
            #[cfg(feature = "duckdb")]
            let pipeline = self.pinned_duckdb.scope(pipeline);
            if let Some(result) = pipeline.await {
                return match result {
                    Ok((pr, projection)) => self.emit_pipeline_result(pr, projection).await,
                    Err(msg) => self.send_relational_error(&msg).await,
                };
            }
            // TD-185a fail-closed: the pipeline declined a WITH query (the shared
            // frontend lowers no CTE over native storage, and a non-materialized
            // table set never reaches the DataFusion floor). Never hand a WITH to
            // the legacy single-table path — its FROM-token walk can only misparse
            // the CTE name. Rewriting into a real error converts the silent
            // zero-row answer into an actionable one.
            if upper.starts_with("WITH") {
                return self
                    .send_error(
                        "ERROR",
                        "0A000",
                        "WITH (CTE) queries require every referenced table to be \
                         materialized (ALTER TABLE … MATERIALIZE) so the DataFusion \
                         route can serve them; the relational frontend declines CTE \
                         lowering on native storage (TD-185a).",
                    )
                    .await;
            }
            // A FROM-less SELECT was the relational pipeline's to evaluate
            // above. Only a build without the DataFusion engine, or one with
            // the pipeline forced off, has no evaluator for it: there pgwire
            // answers with the statement's text, as it always did.
            if !super::relational_pipeline::constant_selects_are_evaluated()
                && let Some((column, value)) = Self::extract_simple_constant_select(query)
                && (origin == PgQueryOrigin::TranslatedShow
                    || super::relational_pipeline::is_from_less_select(query)
                    || Self::legacy_table_from_query(
                        legacy_sql.map(dispatchable_statement).unwrap_or(query),
                    )
                    .is_ok_and(|table| table.is_none()))
            {
                return self.send_single_value_result(&column, &value).await;
            }

            // A SELECT with no FROM is the engine's when it names no relation
            // (above). One that names a relation, a wildcard or a subquery is
            // not evaluated anywhere: the shared frontend declines it and the
            // single-table path below reads a table name off the text it does
            // not have. It must not fall through to the empty answer below,
            // which reads as a successful query that returned nothing.
            if Self::from_less_select_is_refused(query) {
                return self
                    .send_error(
                        "ERROR",
                        "0A000",
                        "SELECT without FROM is supported only for an expression that names no \
                         relation: this statement names a relation, a wildcard or a subquery, \
                         which the engine does not lower without a FROM (TD-PGEXT-1).",
                    )
                    .await;
            }

            // TD-REL-LOWER-1: the legacy path below is SINGLE-TABLE only — its
            // `FROM <token>` extraction misparses a multi-table FROM
            // (`customer,` / `(select` become "table names") and then fails
            // with a misleading "Table/Column does not exist". If the
            // relational pipeline declined a multi-table query, say so
            // specifically instead of dispatching it here.
            // The translator can rewrite function-like text in quoted
            // identifiers. Use the admitted original text for this reader.
            let legacy_sql = legacy_sql.map(dispatchable_statement).unwrap_or(query);
            let table = match Self::legacy_table_from_query(legacy_sql) {
                Ok(table) => table,
                Err(shape) => {
                    return self
                        .send_error(
                            "ERROR",
                            "0A000",
                            &format!("SELECT with {shape} is not supported on the legacy single-table path"),
                        )
                        .await;
                }
            };
            if let Some(table_name) = table {
                // Detect store type from table name or query content
                let store_type = self.detect_select_store_type(&table_name, &upper);
                return match store_type {
                    DataModel::Document => self.execute_document_query(&table_name, query).await,
                    DataModel::Observability | DataModel::TimeSeries => {
                        self.execute_observability_query(&table_name, query).await
                    }
                    DataModel::Graph => self.execute_graph_query(&table_name, query).await,
                    DataModel::Vector => self.execute_collection_query(&table_name, query).await,
                    DataModel::Relational | DataModel::Event => {
                        self.execute_relational_query(legacy_sql, &table_name).await
                    }
                };
            }

            // Nothing served this SELECT. The default used to be an empty
            // result, which reads as a successful query that returned
            // nothing: `SELECT 1 FROM` answered it on both protocols. It is
            // an error: the parser's words where the statement is not SQL,
            // and otherwise that no path serves it.
            return match sqlparser::parser::Parser::parse_sql(
                &sqlparser::dialect::GenericDialect {},
                query,
            ) {
                Err(error) => {
                    self.send_error("ERROR", "42601", &format!("syntax error: {error}"))
                        .await
                }
                Ok(_) => {
                    self.send_error(
                        "ERROR",
                        "0A000",
                        "this SELECT is served by no path of the server (TD-PGEXT-1); run \
                         the server with RUST_LOG=proximadb=debug to see why each declined it",
                    )
                    .await
                }
            };
        }

        if (upper.starts_with("CREATE ")
            || upper.starts_with("ALTER ")
            || upper.starts_with("DROP ")
            || upper.starts_with("COMPACT "))
            && let Some(ddl_service) = self.ddl_service.clone()
        {
            let parser = SqlFrontendParser::new();
            match parser.parse_ddl(query) {
                Ok(Some(statement)) => {
                    // Capture the canonical_embedding_precision
                    // WITH-option from the DDL statement BEFORE
                    // moving it into ddl_service.execute, so the
                    // matching backing-collection write below
                    // sees the same precision the DDL row gets.
                    // Without this, REST GET reads the backing
                    // collection and sees fp32 even though the
                    // relational schema row got the operator's
                    // chosen precision.
                    let backing_precision: Option<String> = match &statement {
                        crate::services::DdlStatement::CreateTable { properties, .. } => {
                            properties.get("canonical_embedding_precision").cloned()
                        }
                        _ => None,
                    };
                    // TD-DML-3: a table with VECTOR columns stores through the
                    // vector store, which checks a row's (first) embedding
                    // against the backing collection's dimension. The shim used
                    // to be dimension 1, so every VECTOR(n≠1) row was rejected.
                    // Declare the first VECTOR column's dimension instead; each
                    // vector is also validated against its OWN column's
                    // VECTOR(n) by the relational row contract.
                    let backing_dimension: u32 = match &statement {
                        crate::services::DdlStatement::CreateTable { columns, .. } => columns
                            .iter()
                            .find_map(|column| match column.data_type {
                                crate::services::ddl::SqlDataType::Vector { dimension } => {
                                    Some(dimension)
                                }
                                _ => None,
                            })
                            .filter(|dimension| *dimension > 0)
                            .unwrap_or(1),
                        _ => 1,
                    };
                    // TD-064: scope table-targeting DDL (CREATE/DROP/ALTER TABLE,
                    // CREATE/DROP INDEX) onto the connection's tenant so a tenant's
                    // CREATE-then-INSERT address one tenant-prefixed schema row.
                    let ddl_tenant = self.pgwire_resolve_write_tenant().await;
                    let ddl_scope = (!ddl_tenant.is_empty()).then_some(ddl_tenant);
                    // Capture the target table BEFORE the statement is moved into
                    // execute_scoped, so the success branch can invalidate the
                    // tenant-scoped OLAP result cache for it.
                    let ddl_table: Option<String> = match &statement {
                        crate::services::DdlStatement::CreateTable { table_name, .. }
                        | crate::services::DdlStatement::DropTable { table_name, .. }
                        | crate::services::DdlStatement::AlterTable { table_name, .. }
                        | crate::services::DdlStatement::CreateIndex { table_name, .. }
                        | crate::services::DdlStatement::DropIndex { table_name, .. } => {
                            Some(table_name.clone())
                        }
                        crate::services::DdlStatement::MaterializeTable { name, .. } => {
                            Some(name.clone())
                        }
                        crate::services::DdlStatement::CompactTable { name, .. } => {
                            Some(name.clone())
                        }
                        _ => None,
                    };
                    match ddl_service
                        .execute_scoped(statement, ddl_scope.as_deref())
                        .await
                    {
                        Ok(result) => {
                            if result.provision_backing_collection
                                && let Some(table_name) = &ddl_table
                            {
                                self.ensure_relational_backing_collection(
                                    table_name,
                                    ddl_scope.as_deref(),
                                    backing_precision.as_deref(),
                                    backing_dimension,
                                )
                                .await?;
                            }
                            let tag = if upper.starts_with("CREATE TABLE") {
                                "CREATE TABLE"
                            } else if upper.starts_with("CREATE INDEX") {
                                "CREATE INDEX"
                            } else if upper.starts_with("ALTER TABLE") {
                                "ALTER TABLE"
                            } else if upper.starts_with("DROP TABLE") {
                                "DROP TABLE"
                            } else if upper.starts_with("DROP INDEX") {
                                "DROP INDEX"
                            } else if upper.starts_with("COMPACT TABLE") {
                                "COMPACT TABLE"
                            } else {
                                "OK"
                            };
                            // Mandate #16b: invalidate the tenant-scoped OLAP
                            // result cache for the DDL'd table (default-OFF no-op).
                            if let Some(table) = &ddl_table {
                                super::relational_pipeline::invalidate_olap_result_cache_for(
                                    ddl_scope.as_deref().unwrap_or(""),
                                    table,
                                )
                                .await;
                            }
                            info!(message = %result.message, "DDL executed via catalog service");
                            return self.send_command_complete(tag).await;
                        }
                        Err(e) => {
                            // 42P01 ONLY when the object truly is not there
                            // (missing, or another tenant's). Every other
                            // failure is a server error: labelling a failed
                            // DROP TABLE 'does not exist' told the client a
                            // live table was gone (TD-PATH-2).
                            let not_found = upper.starts_with("DROP TABLE")
                                && (e.to_string().contains("does not exist")
                                    || proximadb_catalog::TableNotVisible::is(&e));
                            if not_found {
                                warn!("DdlService: object not found: {}", e);
                                return self
                                    .send_error(
                                        "ERROR",
                                        "42P01",
                                        &format!("Table does not exist: {e}"),
                                    )
                                    .await;
                            }
                            let (sqlstate, message) = if upper.starts_with("DROP TABLE")
                                && upper.contains("IF EXISTS")
                            {
                                // A failed drop still exists: IF EXISTS
                                // must not read as success either.
                                warn!("DROP TABLE failed: {e:#}");
                                (
                                    "XX000",
                                    format!(
                                        "could not drop table ({}); it still exists, retry",
                                        e.to_string().split(':').next().unwrap_or("error").trim()
                                    ),
                                )
                            } else {
                                warn!("DdlService execution failed: {e:#}");
                                (execution_error_sqlstate(&e), format!("DDL failed: {e}"))
                            };
                            return self.send_error("ERROR", sqlstate, &message).await;
                        }
                    }
                }
                Ok(None) => {}
                Err(e) => {
                    let legacy_create_table = upper.starts_with("CREATE TABLE")
                        && (upper.contains(" USING VECTOR")
                            || upper.contains(" USING DOCUMENT")
                            || upper.contains(" USING GRAPH")
                            || upper.contains(" USING OBSERVABILITY")
                            || upper.contains(" USING TIMESERIES"));
                    if !legacy_create_table
                        && (upper.starts_with("CREATE TABLE")
                            || upper.starts_with("CREATE INDEX")
                            || upper.starts_with("ALTER TABLE"))
                    {
                        return self
                            .send_error("ERROR", "42601", &format!("Parse error: {}", e))
                            .await;
                    }
                }
            }
        }

        // Handle CREATE TABLE (creates a collection)
        if upper.starts_with("CREATE TABLE") {
            return self.execute_create_table(query).await;
        }

        // Handle INSERT (inserts vectors)
        if upper.starts_with("INSERT") {
            return self.execute_insert(query).await;
        }

        // Handle DELETE (deletes vectors)
        if upper.starts_with("DELETE") {
            return self.execute_delete(query).await;
        }

        // Handle UPDATE (updates vectors/metadata)
        if upper.starts_with("UPDATE") {
            return self.execute_update(query).await;
        }

        // Handle DROP TABLE (deletes collection)
        if upper.starts_with("DROP TABLE") {
            return self.execute_drop_table(query).await;
        }

        // Handle COPY command (bulk data transfer)
        if upper.starts_with("COPY") {
            return self.execute_copy(query).await;
        }

        // Every executor above declined the statement.
        self.execute_unrouted_statement(query, controls).await
    }

    /// Answer a statement no executor claimed: the session statements
    /// drivers send are accepted (see [`UnroutedStatement`]); anything else
    /// is an error, never a silent `OK`.
    async fn execute_unrouted_statement(
        &mut self,
        query: &str,
        controls: ExecutionControls,
    ) -> Result<()> {
        match classify_unrouted_statement(query) {
            UnroutedStatement::Empty => self.send_command_complete("OK").await,
            UnroutedStatement::Set => match self.execute_set_parameter(query).await {
                Ok(()) => Ok(()),
                Err(e) => {
                    self.send_error("ERROR", "42601", &format!("SET failed: {e}"))
                        .await
                }
            },
            UnroutedStatement::Show => {
                let Some(setting) = parse_show_setting(query) else {
                    return self
                        .send_error(
                            "ERROR",
                            "42601",
                            &format!("syntax error in SHOW statement: {query:?}"),
                        )
                        .await;
                };
                let translated = self.translator.translate(&format!("SHOW {setting}"))?;
                if translated
                    .trim_start()
                    .to_ascii_uppercase()
                    .starts_with("SELECT")
                {
                    Box::pin(self.execute_query_with_controls_inner(
                        &translated,
                        controls,
                        PgQueryOrigin::TranslatedShow,
                        None,
                    ))
                    .await
                } else {
                    self.send_error(
                        "ERROR",
                        "42601",
                        &format!("syntax error: cannot read setting from {query:?}"),
                    )
                    .await
                }
            }
            UnroutedStatement::Accepted(tag) => self.send_command_complete(tag).await,
            UnroutedStatement::Unsupported(word) => {
                self.send_error(
                    "ERROR",
                    "0A000",
                    &format!("{word} statements are not supported"),
                )
                .await
            }
            UnroutedStatement::Unrecognized(word) => {
                self.send_error(
                    "ERROR",
                    "42601",
                    &format!("syntax error at or near \"{word}\""),
                )
                .await
            }
        }
    }

    async fn ensure_relational_backing_collection(
        &self,
        table_name: &str,
        tenant_id: Option<&str>,
        canonical_embedding_precision_label: Option<&str>,
        dimension: u32,
    ) -> Result<()> {
        use crate::proto::proximadb_v1::{CollectionConfig, EmbeddingPrecision, StorageEngine};

        // Map the SQL WITH-option label to the proto discriminant via the
        // same dispatch the REST `apply_proto_enum_workarounds` and the
        // DDL service's build_catalog_schema use. Unknown labels (or
        // None) leave the field unset → server defaults to Fp32 (no
        // behavior change for existing CREATE TABLE statements).
        let canonical_embedding_precision = canonical_embedding_precision_label
            .and_then(|raw| {
                let key = raw.trim().to_ascii_lowercase();
                let stripped = key.strip_prefix("embedding_precision_").unwrap_or(&key);
                match stripped {
                    "fp32" | "f32" | "float32" => Some(EmbeddingPrecision::Fp32),
                    "fp16" | "f16" | "half" | "float16" => Some(EmbeddingPrecision::Fp16),
                    "bf16" | "bfloat16" => Some(EmbeddingPrecision::Bf16),
                    "int8" | "i8" | "int8_scalar" => Some(EmbeddingPrecision::Int8),
                    "uint8" | "u8" | "uint8_scalar" => Some(EmbeddingPrecision::Uint8),
                    _ => None,
                }
            })
            .map(|p| p as i32);

        // A table without VECTOR columns gets a catalog-visibility shim at
        // dimension 1 (CollectionService rejects 0); a table with VECTOR
        // columns declares its first VECTOR column's dimension (TD-DML-3).
        let config = CollectionConfig {
            name: table_name.to_string(),
            dimension: dimension.max(1),
            storage_engine: Some(StorageEngine::Sst as i32),
            description: Some(format!(
                "Relational table backing collection: {}",
                table_name
            )),
            canonical_embedding_precision,
            ..Default::default()
        };

        match self
            .collection_port
            .create_collection(config, tenant_id)
            .await
        {
            Ok(_) => {
                debug!(
                    "Created relational backing collection '{}' via PostgreSQL",
                    table_name
                );
                Ok(())
            }
            Err(e) => {
                let msg = e.to_string();
                let lower = msg.to_ascii_lowercase();
                if lower.contains("already exists") || msg.contains("COLLECTION_EXISTS") {
                    // The tenant already holds this collection (names are
                    // unique per tenant, TD-COLLNAME-1): nothing to create.
                    Ok(())
                } else {
                    warn!(
                        "Failed to create relational backing collection '{}': {}",
                        table_name, msg
                    );
                    Err(e)
                }
            }
        }
    }

    /// Send a single value result (for SHOW commands)
    async fn send_single_value_result(&mut self, name: &str, value: &str) -> Result<()> {
        let fields = vec![FieldDescription::new(name, PgType::Text)];
        self.send_row_description(&fields).await?;
        self.send_data_row(&[value]).await?;
        self.send_command_complete("SELECT 1").await
    }

    async fn execute_catalog_introspection_query(&mut self, query: &str) -> Result<()> {
        let Some(catalog_manager) = self.catalog_manager.clone() else {
            return self.send_empty_result().await;
        };

        let tenant = self.pgwire_resolve_read_tenant().await;
        let result = crate::services::CatalogIntrospectionService::new(catalog_manager)
            .for_tenant(tenant)
            .execute_select(query)
            .await?;
        let Some(result) = result else {
            return self.send_empty_result().await;
        };

        // Width-safety: guarantee the RowDescription field count equals every
        // DataRow cell count. If dispatch routed this query to a builder whose
        // shape doesn't match the client's SELECT list, substitute a safe empty
        // result rather than emit a desync'd frame (which crashes psql with
        // libpq's "column number N is out of range"). See `sanitize_catalog_result`.
        let select_aliases = crate::query::sql_frontend::parse_select_aliases(query);
        let result = sanitize_catalog_result(result, select_aliases.as_deref(), query);

        let fields = result
            .columns
            .iter()
            .zip(result.column_types.iter())
            .map(|(name, column_type)| {
                FieldDescription::new(name, pg_type_for_catalog_column(column_type))
            })
            .collect::<Vec<_>>();
        self.send_row_description(&fields).await?;

        let mut count = 0;
        for row in &result.rows {
            let values = row.iter().map(String::as_str).collect::<Vec<_>>();
            self.send_data_row(&values).await?;
            count += 1;
        }

        self.send_command_complete(&format!("SELECT {}", count))
            .await
    }

    /// Send empty result
    async fn send_empty_result(&mut self) -> Result<()> {
        self.send_row_description(&[]).await?;
        self.send_command_complete("SELECT 0").await
    }

    /// Emit the result of a successful new-pipeline run
    /// (S5c bridge). Builds a `RowDescription` from the
    /// `RelationalSchema`, writes one `DataRow` per row in text
    /// format, then `CommandComplete("SELECT n")`.
    async fn emit_pipeline_result(
        &mut self,
        result: ExecutionPipelineResult,
        projection: WireProjection,
    ) -> anyhow::Result<()> {
        // TD-OLAP-4 result-path probe: time the row encode + socket write, the
        // last unmeasured span of the per-query wall floor.
        let emit_start = std::time::Instant::now();
        // RowDescription.
        let fields = projection.fields(&result.schema);
        self.send_row_description(&fields).await?;
        // DataRows.
        let n = result.rows.len();
        self.send_pipeline_rows(&result.rows).await?;
        // CommandComplete.
        let done = self.send_command_complete(&format!("SELECT {n}")).await;
        crate::observability::io_trace::record_emit_ms(emit_start.elapsed().as_millis() as u64);
        done
    }

    /// The identity a SELECT on this connection runs under. TD-ABAC-10b: the
    /// one startup identity intact. The fallback is tenant-only for
    /// pre-startup/internal test sessions; it has no subject and therefore
    /// remains an explicit system passthrough.
    async fn select_identity(&self) -> proximadb_runtime::OwnedPortIdentity {
        let read_tenant = self.pgwire_resolve_read_tenant().await;
        let session_identity = self.session.read().await.identity.clone();
        session_identity
            .as_ref()
            .map(proximadb_runtime::PortIdentity::from)
            .unwrap_or_else(|| proximadb_runtime::PortIdentity::for_tenant(&read_tenant))
            .into_owned()
    }

    /// Try to materialize a SELECT through the relational execution seam.
    async fn try_run_relational_select_pipeline(
        &self,
        query: &str,
        controls: ExecutionControls,
    ) -> Option<Result<(ExecutionPipelineResult, WireProjection), String>> {
        // Namespace (pgwire `search_path`) + the shared OLAP result cache are a
        // structural key component / a short-circuit. The cache is default-OFF
        // (`PROXIMADB_QUERY_RESULT_CACHE`); `None` ⇒ this path is byte-identical
        // to the pre-cache behavior.
        let namespace = self.session.read().await.current_schema();
        // ADR-018 amendment 2026-12-15: inside a transaction the read goes
        // through the unit's staged view (the connection reads its own
        // writes), and no shared cache may serve or learn the answer: a
        // cached result predates the staged writes, and a staged result is
        // this connection's alone.
        let in_unit = self.staged.is_some();
        let olap_cache = (!in_unit)
            .then(super::relational_pipeline::olap_result_cache)
            .flatten();
        let dml = self.read_dml();
        let identity = self.select_identity().await;
        let mut projection = WireProjection::default();
        super::relational_pipeline::try_run_select_typed(
            query,
            dml.as_ref(),
            // F4: hand the OLAP route the live vector service so a cross-modal
            // `... JOIN vector_search('coll','[..]',k)` resolves over pgwire.
            Some(self.vector_ops.clone() as Arc<dyn proximadb_runtime::VectorOpsPort>),
            // F6: likewise the graph read service for `... JOIN graph_traverse(...)`
            // (`GraphService = GraphOperationsService: GraphQueryReadService`).
            self.graph_service
                .clone()
                .map(|g| g as Arc<dyn proximadb_graph_query::service::GraphQueryReadService>),
            identity.as_borrowed(),
            controls,
            // pgwire keeps simple single-table SELECTs on its hardened legacy
            // path; only relational-engaging shapes go through this pipeline.
            true,
            Some(namespace.as_str()),
            olap_cache.as_deref(),
            &mut projection,
        )
        .await
        .map(|outcome| outcome.map(|result| (result, projection)))
    }

    async fn send_pipeline_rows(
        &mut self,
        rows: &[Vec<proximadb_data_model::ProximaValue>],
    ) -> Result<()> {
        self.send_nullable_rows(rows.iter().map(|row| {
            row.iter()
                .map(super::relational_pipeline::wire_text)
                .collect::<Vec<_>>()
        }))
        .await
    }

    async fn send_nullable_rows<R: AsRef<[Option<String>]>>(
        &mut self,
        rows: impl Iterator<Item = R>,
    ) -> Result<()> {
        let mut batch = RowBatch::default();
        for row in rows {
            let values = row.as_ref().iter().map(Option::as_deref).collect();
            let cells = match self.encode_row_cells(values) {
                Ok(cells) => cells,
                Err(error) => {
                    // Preserve prior complete rows on a late binary conversion failure.
                    self.write_rows(&mut batch).await?;
                    return Err(error);
                }
            };
            if batch.append(&cells) {
                self.write_rows(&mut batch).await?;
            }
        }
        self.write_rows(&mut batch).await
    }

    async fn write_rows(&mut self, batch: &mut RowBatch) -> Result<()> {
        if !batch.bytes().is_empty() {
            self.stream.write_all(batch.bytes()).await?;
            self.result_bytes_pending = self
                .result_bytes_pending
                .saturating_add(batch.bytes().len() as u64);
            batch.clear();
        }
        Ok(())
    }

    async fn send_select_explanation(
        &mut self,
        explanation: &impl serde::Serialize,
        analyze: bool,
    ) -> Result<()> {
        let json = serde_json::to_string_pretty(explanation)?;
        let fields = [FieldDescription::new("QUERY PLAN", PgType::Jsonb)];
        self.send_row_description(&fields).await?;
        self.send_data_row(&[&json]).await?;
        self.send_command_complete(if analyze {
            "EXPLAIN ANALYZE"
        } else {
            "EXPLAIN"
        })
        .await
    }

    async fn execute_explain(
        &mut self,
        query: &str,
        #[cfg_attr(not(feature = "native-sql-tiles"), allow(unused_variables))]
        controls: ExecutionControls,
        #[cfg_attr(not(feature = "native-sql-tiles"), allow(unused_variables))]
        origin: PgQueryOrigin,
    ) -> Result<()> {
        // TD-SPINE-6 round 3 (MED-1): the ONE shared EXPLAIN parser. pgwire's
        // private copy substring-matched "ANALYZE" in the option list, so
        // `EXPLAIN (ANALYZE off) INSERT …` EXECUTED the write; invalid option
        // lists / values are now syntax errors, never "execute".
        let (is_analyze, inner_query) = match crate::query::sql_frontend::parse_explain_kind(query)
        {
            Ok(Some(pair)) => pair,
            Ok(None) => {
                return self
                    .send_error("ERROR", "42601", "EXPLAIN failed: statement is not EXPLAIN")
                    .await;
            }
            Err(error) => {
                return self
                    .send_error("ERROR", "42601", &format!("EXPLAIN failed: {error}"))
                    .await;
            }
        };

        let inner_upper = inner_query.trim_start().to_ascii_uppercase();

        // SELECT route EXPLAIN (course-correction §5 / ADR-004): surface the
        // ComputeScheduler read-route decision as JSON. Additive — does not execute the
        // query. Catalog-free in P0 (routes on query shape).
        if starts_as_select_or_with(&inner_upper) {
            // Catalog-aware when a DmlService is available: discloses the planned
            // physical plan (access method, pushdowns, join/agg strategy) for native
            // PATH B queries, not just the route. EXPLAIN ANALYZE additionally executes
            // the (read-only) plan and reports measured rows + elapsed. Falls back to
            // route-only disclosure when no DmlService is available.
            let caller = self.select_identity().await;
            #[cfg(feature = "native-sql-tiles")]
            if let Some(dml) = self.dml_service.as_ref() {
                let namespace = self.session.read().await.current_schema();
                // The portal limit counts EXPLAIN rows (always one), not
                // rows inside the instrumented SELECT. Keep hard error caps.
                let mut controls = controls;
                if controls.prepared_statement
                    && matches!(controls.row_limit_mode, RowLimitMode::Truncate)
                {
                    controls.max_rows = None;
                }
                if let Some(outcome) = Box::pin(super::relational_pipeline::inspect_published(
                    inner_query,
                    dml,
                    caller.clone(),
                    &namespace,
                    controls,
                    is_analyze,
                    origin != PgQueryOrigin::OrdinaryParameters,
                ))
                .await
                {
                    return match outcome {
                        Ok(profile) => self.send_select_explanation(&profile, is_analyze).await,
                        Err(message) => {
                            // The engine or reader error may contain a private
                            // URI or expression. Only propagate its classification.
                            let code = super::relational_pipeline::split_coded_error(&message)
                                .map(|(code, _)| code)
                                .unwrap_or_else(|| {
                                    if message.contains("query execution was cancelled") {
                                        "57014"
                                    } else {
                                        "0A000"
                                    }
                                });
                            self.send_error("ERROR", code, "native published inspection failed")
                                .await
                        }
                    };
                }
            }
            #[cfg(feature = "native-sql-tiles")]
            if origin == PgQueryOrigin::PublishedBind {
                // A prepared native inspection must never fall through to
                // another route if its published binding has disappeared.
                return self
                    .send_error("ERROR", "0A000", "published inspection requires reprepare")
                    .await;
            }
            let explain_identity = caller.as_borrowed();
            let routing = match self.dml_service.clone() {
                Some(dml) if is_analyze => {
                    crate::network::postgres::relational_pipeline::explain_analyze_select_with_catalog(
                        inner_query,
                        &dml,
                        explain_identity,
                    )
                    .await
                }
                Some(dml) => {
                    crate::network::postgres::relational_pipeline::explain_select_route_with_catalog(
                        inner_query,
                        &dml,
                        explain_identity,
                    )
                    .await
                }
                None => crate::network::postgres::relational_pipeline::explain_select_route(
                    inner_query,
                ),
            };
            return match routing {
                Ok(explanation) => self.send_select_explanation(&explanation, is_analyze).await,
                Err(error) => {
                    self.send_error(
                        "ERROR",
                        "0A000",
                        &format!("EXPLAIN SELECT routing failed: {}", error),
                    )
                    .await
                }
            };
        }

        if !inner_upper.starts_with("INSERT") {
            return self
                .send_error(
                    "ERROR",
                    "0A000",
                    "EXPLAIN currently supports SELECT route disclosure and table-write INSERT ... SELECT routing",
                )
                .await;
        }

        let Some(dml_service) = self.dml_service.clone() else {
            return self
                .send_error(
                    "ERROR",
                    "0A000",
                    "Catalog-backed DML service is required for table-write EXPLAIN",
                )
                .await;
        };

        let parser = SqlFrontendParser::new();
        let statement = match parser.parse_dml(inner_query) {
            Ok(Some(statement)) => statement,
            Ok(None) => {
                return self
                    .send_error("ERROR", "42601", "Invalid table-write EXPLAIN statement")
                    .await;
            }
            Err(error) => {
                return self
                    .send_error("ERROR", "42601", &format!("Parse error: {}", error))
                    .await;
            }
        };

        let write_intent_overrides = self.write_intent_overrides_from_session().await;
        let mut statement = statement;
        // TD-DML-3 (round 4): an analyzed upsert carries the session caller so
        // `ON CONFLICT DO UPDATE` enforces the read policy exactly as the DML
        // entry does (it ran as an "internal" statement — `None` caller).
        statement.stamp_on_conflict_caller(self.session_caller_identity().await);
        let table = statement.target_table_name().to_string();
        // TD-SPINE-6 round 3/4 (L2): the SAME target gate sequence as the DML
        // entry (`gate_dml_target`): the primary-pod gate for an analyzed write
        // (a plan-only EXPLAIN writes nothing), then tenant visibility for both
        // (L7: a plan-only EXPLAIN must not disclose another tenant's table).
        // The write tenant is the connection tenant (round 2, HIGH-2).
        let pod_gate_phrase = is_analyze.then_some("EXPLAIN ANALYZE for");
        let write_tenant = match self
            .gate_dml_target(&dml_service, &table, pod_gate_phrase)
            .await?
        {
            Some(tenant) => tenant,
            None => return Ok(()),
        };
        if is_analyze && self.transaction_in_progress().await {
            // An analyzed write executes immediately, so it cannot join the
            // transaction's buffered writes (ADR-018 P2.D).
            return if self.transaction_is_read_only().await {
                self.send_error(
                    "ERROR",
                    "25006",
                    "cannot execute EXPLAIN ANALYZE of a write in a read-only transaction",
                )
                .await
            } else {
                self.send_error(
                    "ERROR",
                    "0A000",
                    "EXPLAIN ANALYZE of a write inside a transaction block is not supported",
                )
                .await
            };
        }
        let tenant_ctx = (!write_tenant.is_empty())
            .then(|| crate::storage::tenant::context::TenantContext::for_tenant_id(&write_tenant));
        let explain_result = if is_analyze {
            let analyzed = dml_service
                .explain_analyze_table_write(statement, tenant_ctx.as_ref())
                .await;
            if analyzed.is_ok() {
                // Mandate #16b: the analyzed write committed — invalidate the
                // tenant-scoped OLAP result cache for the table.
                super::relational_pipeline::invalidate_olap_result_cache_for(&write_tenant, &table)
                    .await;
            }
            analyzed
        } else {
            dml_service
                .explain_table_write_with_overrides(
                    statement,
                    Some(&write_intent_overrides),
                    tenant_ctx.as_ref(),
                )
                .await
        };
        match explain_result {
            Ok(explanation) => {
                let json = serde_json::to_string_pretty(&explanation)?;
                let fields = vec![FieldDescription::new("QUERY PLAN", PgType::Jsonb)];
                self.send_row_description(&fields).await?;
                self.send_data_row(&[&json]).await?;
                let tag = if is_analyze {
                    "EXPLAIN ANALYZE"
                } else {
                    "EXPLAIN"
                };
                self.send_command_complete(tag).await
            }
            Err(error) => {
                warn!("DmlService EXPLAIN failed: {}", error);
                // An analyzed write's integrity / privilege violation keeps its
                // SQLSTATE (e.g. 42501 for the TD-DML-3 read policy) — the
                // same mapping the DML entry uses.
                let code = dml_error_sqlstate(&error, "0A000");
                self.send_error("ERROR", code, &format!("Explain failed: {}", error))
                    .await
            }
        }
    }

    /// The session caller as the canonical owned identity — what a parsed
    /// upsert carries for the TD-DML-3 `ON CONFLICT DO UPDATE` read-policy
    /// check (`DmlStatement::stamp_on_conflict_caller`).
    async fn session_caller_identity(&self) -> Option<proximadb_runtime::OwnedPortIdentity> {
        self.session
            .read()
            .await
            .identity
            .as_ref()
            .map(|identity| proximadb_runtime::PortIdentity::from(identity).into_owned())
    }

    async fn write_intent_overrides_from_session(&self) -> WriteIntentOverrides {
        let session = self.session.read().await;
        Self::write_intent_overrides_from_params(&session.parameters)
    }

    /// The legacy session-variable tenant (`SET proximadb.write.tenant_id`).
    /// One canonical default across all surfaces (foundation): a bare connection
    /// with no session var resolves to `DEFAULT_TENANT`, not `""` — the empty
    /// string used to split pgwire reads/writes from REST's `"default"` bucket.
    fn session_var_tenant(parameters: &HashMap<String, String>) -> String {
        let normalized: HashMap<String, String> = parameters
            .iter()
            .map(|(k, v)| (k.to_ascii_lowercase(), v.clone()))
            .collect();
        let session_var = normalized
            .get("proximadb.write.tenant_id")
            .or_else(|| normalized.get("proximadb.write_tenant_id"))
            .map(String::as_str);
        proximadb_tenant::resolve_request_tenant(session_var)
    }

    /// TD-064 + TD-PGWIRE-COPY-1: THE tenant a pgwire statement authorizes,
    /// routes (primary-pod gate) and scopes as. Per the `catalog.schema.table`
    /// model the connection's catalog (startup `database`) is the tenant
    /// boundary and takes precedence; clients that sent no database fall back
    /// to the legacy session var, then `DEFAULT_TENANT`. Pure so the precedence
    /// is unit-testable — every pgwire read, write, gate and COPY resolves
    /// through this one function, so they can never disagree.
    pub(super) fn write_tenant_for_session(session: &Session) -> String {
        session
            .catalog_tenant()
            .unwrap_or_else(|| Self::session_var_tenant(&session.parameters))
    }

    /// TD-064 S1 (read-half): the tenant/catalog scope used to authorize
    /// READ/search collection resolution — see [`Self::write_tenant_for_session`].
    async fn pgwire_resolve_read_tenant(&self) -> String {
        Self::write_tenant_for_session(&*self.session.read().await)
    }

    /// Pure session -> `(tenant, tenant_stable_id)` projection used for
    /// `io_trace::instrument_with_stable_tenant` so pgwire traces carry the
    /// catalog-authoritative numeric tenant identity whenever the resolved
    /// tenant matches the startup identity.
    pub(super) fn read_tenant_identity_for_session(session: &Session) -> (String, Option<u64>) {
        let tenant = Self::write_tenant_for_session(session);
        let stable_id = session
            .identity
            .as_ref()
            .filter(|id| id.tenant == tenant)
            .and_then(|id| id.tenant_stable_id);
        (tenant, stable_id)
    }

    /// Resolve both the external tenant label and the catalog-authoritative
    /// `tenant_stable_id` stamped on `session.identity` (when the resolved
    /// tenant matches the startup identity) for `io_trace` instrumentation.
    async fn pgwire_resolve_read_tenant_identity(&self) -> (String, Option<u64>) {
        Self::read_tenant_identity_for_session(&*self.session.read().await)
    }

    /// TD-064 (write-half): resolve the tenant/catalog scope used to authorize
    /// and route WRITE/DDL statements. Identical to the read-half resolution —
    /// the connection's catalog (startup `database`) is the tenant boundary,
    /// falling back to the legacy `proximadb.write.tenant_id` var for clients
    /// that sent no database. This converges writes onto the same tenant signal
    /// reads use, replacing the pod-gate-only use of the var.
    async fn pgwire_resolve_write_tenant(&self) -> String {
        self.pgwire_resolve_read_tenant().await
    }

    fn write_intent_overrides_from_params(
        params: &HashMap<String, String>,
    ) -> WriteIntentOverrides {
        let normalized: HashMap<String, String> = params
            .iter()
            .map(|(key, value)| (key.to_ascii_lowercase(), value.clone()))
            .collect();

        let string_param = |names: &[&str]| -> Option<String> {
            names
                .iter()
                .find_map(|name| normalized.get(*name).cloned())
                .filter(|value| !value.is_empty())
        };
        let u64_param = |names: &[&str]| -> Option<u64> {
            string_param(names).and_then(|value| value.replace('_', "").parse::<u64>().ok())
        };
        let bool_param = |names: &[&str]| -> Option<bool> {
            string_param(names).and_then(|value| Self::parse_bool_parameter(&value))
        };

        WriteIntentOverrides {
            tenant_id: string_param(&["proximadb.write.tenant_id", "proximadb.write_tenant_id"]),
            actor: string_param(&["proximadb.write.actor", "proximadb.write_actor"]),
            idempotency_key: string_param(&[
                "proximadb.write.idempotency_key",
                "proximadb.write_idempotency_key",
            ]),
            row_count_hint: u64_param(&[
                "proximadb.write.row_count_hint",
                "proximadb.write_row_count_hint",
            ]),
            estimated_bytes: u64_param(&[
                "proximadb.write.estimated_bytes",
                "proximadb.write_estimated_bytes",
            ]),
            requires_row_level_semantics: bool_param(&[
                "proximadb.write.requires_row_level_semantics",
                "proximadb.write_requires_row_level_semantics",
            ]),
            batch_local_constraints_sufficient: bool_param(&[
                "proximadb.write.batch_local_constraints_sufficient",
                "proximadb.write_batch_local_constraints_sufficient",
            ]),
        }
    }

    fn parse_bool_parameter(value: &str) -> Option<bool> {
        match value.trim().to_ascii_lowercase().as_str() {
            "1" | "on" | "true" | "yes" => Some(true),
            "0" | "off" | "false" | "no" => Some(false),
            _ => None,
        }
    }

    /// Extract table name from query
    /// TD-REL-LOWER-1: detect a multi-table / derived-table FROM in an
    /// (uppercased) SELECT the relational pipeline has already declined, so the
    /// legacy single-table path can reject it with a specific error instead of
    /// misparsing `customer,` or `(select` as a table name. Inspects only the
    /// FROM clause segment (up to the next clause keyword), so commas in the
    /// projection, WHERE `IN (…)` lists, or ORDER BY never false-positive.
    /// Whether `query` is a parsed read-only statement (no writes, no
    /// `SELECT ... INTO`) referencing a `pg_catalog`, `information_schema`, or
    /// `xcatalog` relation outside string literals and quoted identifiers.
    fn is_catalog_shortcut(query: &str, screened: &str, screened_upper: &str) -> bool {
        // The parse is made only where a statement's own words carry a name
        // the catalog service can match on; `normalize_sql` folds whitespace
        // and case and nothing else, so these are its names.
        const NAMED: [&str; 6] = [
            "PG_CATALOG",
            "INFORMATION_SCHEMA",
            "XCATALOG",
            "PG_CLASS",
            "PG_INDEX",
            // The schema of `proximadb_catalog.props_promotion_candidates`,
            // spelled in two parts: written whole, the guard that keeps every
            // environment variable registered reads it as one of theirs.
            concat!("PROXIMADB", "_CATALOG"),
        ];
        NAMED.iter().any(|name| screened_upper.contains(name))
            && super::relational_pipeline::is_catalog_read(query)
            && (crate::services::CatalogIntrospectionService::is_catalog_query(screened.trim())
                || screened_upper.contains("FROM PG_CATALOG")
                || screened_upper.contains("FROM INFORMATION_SCHEMA"))
    }

    /// The one-value query `query` is, where its words say it may be one. The
    /// parse is not free, and an ordinary statement pays none: a statement is
    /// parsed only when it is a `SELECT` naming one of the functions or the
    /// settings table, or is what a validated `SHOW` was translated to.
    fn single_value(
        query: &str,
        screened_upper: &str,
        from_show: bool,
    ) -> Option<(SingleValueQuery, String)> {
        const NAMES: [&str; 6] = [
            "VERSION",
            "CURRENT_SCHEMA",
            "CURRENT_DATABASE",
            "CURRENT_USER",
            "SESSION_USER",
            "PG_SETTINGS",
        ];
        // The settings table may be written as a quoted name
        // (`"pg_catalog"."pg_settings"`), which the screening blanks out; its
        // name is looked for in the text as written too.
        let may = from_show
            || (screened_upper.starts_with("SELECT")
                && (NAMES.iter().any(|name| screened_upper.contains(name))
                    || query.to_ascii_uppercase().contains("PG_SETTINGS")));
        may.then(|| SingleValueQuery::classify(query, from_show))
            .flatten()
    }

    /// TD-PGPORTAL-1: does `query` match a pre-dispatch special handler
    /// (one-value driver query or catalog shortcut)? Shared by Execute,
    /// Describe, and the portal legacy branch — one predicate over the parse
    /// tree so the three cannot drift apart.
    fn is_pre_dispatch_special(
        query: &str,
        screened: &str,
        screened_upper: &str,
        from_show: bool,
    ) -> bool {
        Self::single_value(query, screened_upper, from_show).is_some()
            || Self::is_catalog_shortcut(query, screened, screened_upper)
    }

    /// The statement as a text rule should read it: every comment and run of
    /// whitespace collapsed to one space, every string literal replaced by `''`,
    /// and every quoted identifier replaced by `"_"`, keeping every other token
    /// as written. A literal and a quoted name keep a token of their own, so
    /// the statement's token structure stays intact: `FROM "my_table" WHERE id
    /// IN (1, 2)` stays `FROM "_" WHERE id IN (1, 2)` (never collapsing `FROM`
    /// into `WHERE`), and `'garbage' SELECT ...` stays `'' SELECT ...` (never
    /// starting with `SELECT`).
    ///
    /// Returns `None` if tokenization fails (e.g. an unterminated literal,
    /// comment, or dollar-quote) — callers must reject or decline, never run
    /// rules against unscreened text.
    fn screened(query: &str) -> Option<String> {
        use sqlparser::tokenizer::{Token, Tokenizer};

        let tokens = Tokenizer::new(&sqlparser::dialect::GenericDialect {}, query)
            .tokenize()
            .ok()?;
        let mut screened = String::with_capacity(query.len());
        fn blank(screened: &mut String) {
            if !screened.ends_with(' ') {
                screened.push(' ');
            }
        }
        for token in tokens {
            match token {
                Token::EOF => {}
                Token::Whitespace(_) => blank(&mut screened),
                Token::Word(word) if word.quote_style.is_some() => screened.push_str("\"_\""),
                Token::Word(word) => screened.push_str(&word.value),
                Token::Number(text, _) => screened.push_str(&text),
                Token::Char(character) => screened.push(character),
                // A literal of any quoting: replace with a neutral empty-string
                // literal token so adjacent keywords never fuse together.
                literal if super::relational_pipeline::is_literal_token(&literal) => {
                    screened.push_str("''")
                }
                other => screened.push_str(&other.to_string()),
            }
        }
        Some(screened)
    }

    /// A `SELECT` without `FROM` that the engine does not take: it names a
    /// relation, a wildcard or a subquery. Execute answers it with an error
    /// (TD-PGEXT-1), so nothing else may describe or serve it: the
    /// single-table reader reads a table name off the text, a comment's as
    /// well as a clause's.
    fn from_less_select_is_refused(query: &str) -> bool {
        super::relational_pipeline::constant_selects_are_evaluated()
            && super::relational_pipeline::is_from_less_select(dispatchable_statement(query))
    }

    fn legacy_unsupported_from_shape(upper: &str) -> Option<&'static str> {
        let from_pos = upper.find("FROM ")?;
        let after = &upper[from_pos + 5..];
        let clause_end = [" WHERE ", " GROUP ", " ORDER ", " HAVING ", " LIMIT ", ";"]
            .iter()
            .filter_map(|kw| after.find(kw))
            .min()
            .unwrap_or(after.len());
        let from_clause = after[..clause_end].trim();
        if from_clause.starts_with('(') {
            Some("a derived table (subquery)")
        } else if from_clause.contains(',') {
            Some("a comma-separated table list")
        } else if from_clause.contains(" JOIN ") {
            Some("a JOIN")
        } else {
            None
        }
    }

    fn legacy_table_from_query(query: &str) -> Result<Option<String>, &'static str> {
        if let Some(table) = LegacySelect::source_table(query) {
            return table;
        }
        // Preserve routing for extension SQL without a PostgreSQL SELECT AST.
        let upper = match Self::screened(query) {
            Some(screened) => screened.to_ascii_uppercase(),
            None => return Ok(None),
        };
        if let Some(shape) = Self::legacy_unsupported_from_shape(&upper) {
            return Err(shape);
        }
        let Some(from_pos) = Self::find_keyword_outside_literals(query, " FROM ") else {
            return Ok(None);
        };
        let after_from = &query[from_pos + 6..];
        let table_end = after_from
            .find(|c: char| c.is_whitespace() || c == ';')
            .unwrap_or(after_from.len());
        let table = after_from[..table_end].trim();
        Ok((!table.is_empty()).then(|| crate::core::utils::decode_identifier(table).into_owned()))
    }

    /// Extract vector from query string (e.g., '[0.1, 0.2, 0.3]')
    fn extract_vector_from_query(&self, query: &str) -> Option<Vec<f32>> {
        let start = query.find('[')?;
        let end = query.find(']')?;
        if end <= start {
            return None;
        }

        let vector_str = &query[start + 1..end];
        let values: Result<Vec<f32>, _> = vector_str.split(',').map(|s| s.trim().parse()).collect();
        values.ok()
    }

    /// Extract LIMIT value from query
    fn extract_limit(&self, query: &str) -> Option<usize> {
        let limit_pos = find_ascii_ci(query, "LIMIT ")?;
        let after_limit = &query[limit_pos + 6..];
        let limit_end = after_limit
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(after_limit.len());
        after_limit[..limit_end].trim().parse().ok()
    }

    /// The one text column a `SELECT` with no `FROM` is answered with when no
    /// engine evaluates it: `(column, value)` are read off the statement's
    /// text, not computed. That is the `SHOW` translation (`SELECT '<value>'
    /// AS <setting>`), and — in a build without the DataFusion engine, or with
    /// the relational pipeline forced off — a user's FROM-less SELECT. The
    /// default build evaluates the latter (`relational_pipeline::is_constant_select`).
    fn extract_simple_constant_select(query: &str) -> Option<(String, String)> {
        let trimmed = query.trim().trim_end_matches(';').trim();
        let upper = trimmed.to_ascii_uppercase();
        if !upper.starts_with("SELECT ") || upper.contains(" FROM ") {
            return None;
        }

        let expr = trimmed[7..].trim();
        let (value, column) = if let Some((left, right)) = expr.rsplit_once(" AS ") {
            (left.trim(), right.trim())
        } else if let Some((left, right)) = expr.rsplit_once(" as ") {
            (left.trim(), right.trim())
        } else {
            (expr, "?column?")
        };

        let value = value.trim_matches('\'').to_string();
        Some((Self::clean_identifier(column), value))
    }

    fn extract_select_where_predicates(query: &str) -> Option<Vec<SelectPredicate>> {
        let predicate = Self::extract_select_where_clause(query)?;
        if predicate.is_empty() {
            return None;
        }

        // OR detected: try to fold `col = v1 OR col = v2` into `col IN (v1, v2)`.
        // Mixed-column OR, non-equality OR, and AND/OR combinations return None so
        // the caller falls back to a full scan (over-inclusive but correct).
        if Self::find_keyword_outside_literals(predicate, " OR ").is_some() {
            return Self::try_fold_or_as_in(predicate).map(|p| vec![p]);
        }

        let mut predicates = Vec::new();
        for part in Self::split_and_predicates(predicate) {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            predicates.push(Self::parse_select_predicate(part)?);
        }

        Some(predicates)
    }

    fn extract_legacy_select_predicates(query: &str) -> anyhow::Result<Vec<SelectPredicate>> {
        let not_delimiter = |ch: char| {
            ch.is_whitespace()
                || (ch.is_ascii()
                    && !crate::core::utils::is_identifier_byte(ch as u8)
                    && !matches!(ch, '.' | '`' | '"' | '\''))
        };
        let mut search_from = 0usize;
        let mut needs_full_validation = true;
        let aware_where = loop {
            let found = if needs_full_validation {
                needs_full_validation = false;
                crate::core::utils::find_ascii_ci_at_top_level_checked(query, "WHERE")
                    .map_err(|reason| anyhow::anyhow!("malformed SELECT structure: {reason}"))?
            } else {
                crate::core::utils::find_ascii_ci_at_top_level(&query[search_from..], "WHERE")
                    .map(|relative| search_from + relative)
            };
            let Some(position) = found else {
                break None;
            };
            let end = position + "WHERE".len();
            if query[..position]
                .chars()
                .next_back()
                .is_none_or(not_delimiter)
                && query[end..].chars().next().is_none_or(not_delimiter)
            {
                break Some(position);
            }
            search_from = end;
        };
        if Self::extract_select_where_clause(query).is_some() {
            Self::extract_select_where_predicates(query)
                .ok_or_else(|| anyhow::anyhow!("unsupported or malformed WHERE predicate"))
        } else if aware_where.is_some() {
            Err(anyhow::anyhow!("unsupported or malformed WHERE clause"))
        } else {
            Ok(Vec::new())
        }
    }

    fn split_or_predicates(predicate: &str) -> Vec<&str> {
        let mut parts = Vec::new();
        let mut remaining = predicate;
        loop {
            let Some(index) = Self::find_keyword_outside_literals(remaining, " OR ") else {
                parts.push(remaining);
                break;
            };
            parts.push(&remaining[..index]);
            remaining = &remaining[index + " OR ".len()..];
        }
        parts
    }

    /// Fold `col = v1 OR col = v2 OR ...` into `col IN (v1, v2, ...)`.
    ///
    /// Returns `None` for: multi-column OR, non-equality OR, compound branches
    /// with AND, or empty input. Caller falls back to full scan on `None`.
    fn try_fold_or_as_in(predicate: &str) -> Option<SelectPredicate> {
        let parts = Self::split_or_predicates(predicate);
        if parts.is_empty() {
            return None;
        }
        let mut column_name: Option<String> = None;
        let mut literals: Vec<String> = Vec::with_capacity(parts.len());
        for part in parts {
            let part = part.trim();
            // Compound branch (AND inside OR) is not folded
            if Self::find_keyword_outside_literals(part, " AND ").is_some() {
                return None;
            }
            let (left, operator, right) = Self::split_comparison_predicate(part)?;
            if operator != SelectPredicateOperator::Equal {
                return None;
            }
            let col = Self::predicate_column_name(left)?;
            match &column_name {
                None => column_name = Some(col),
                Some(existing) if existing.eq_ignore_ascii_case(&col) => {}
                _ => return None,
            }
            literals.push(Self::strip_sql_literal(right));
        }
        Some(SelectPredicate {
            column_name: column_name?,
            condition: SelectPredicateCondition::In {
                literals,
                negated: false,
            },
        })
    }

    fn parse_select_predicate(predicate: &str) -> Option<SelectPredicate> {
        if let Some((left, right)) = Self::split_keyword_predicate(predicate, " IS NOT NULL") {
            if !right.trim().is_empty() {
                return None;
            }
            return Some(SelectPredicate {
                column_name: Self::predicate_column_name(left)?,
                condition: SelectPredicateCondition::IsNull { negated: true },
            });
        }
        if let Some((left, right)) = Self::split_keyword_predicate(predicate, " IS NULL") {
            if !right.trim().is_empty() {
                return None;
            }
            return Some(SelectPredicate {
                column_name: Self::predicate_column_name(left)?,
                condition: SelectPredicateCondition::IsNull { negated: false },
            });
        }
        if let Some((left, right)) = Self::split_keyword_predicate(predicate, " NOT LIKE ") {
            return Some(SelectPredicate {
                column_name: Self::predicate_column_name(left)?,
                condition: SelectPredicateCondition::Like {
                    pattern: Self::strip_sql_literal(right),
                    negated: true,
                },
            });
        }
        if let Some((left, right)) = Self::split_keyword_predicate(predicate, " LIKE ") {
            return Some(SelectPredicate {
                column_name: Self::predicate_column_name(left)?,
                condition: SelectPredicateCondition::Like {
                    pattern: Self::strip_sql_literal(right),
                    negated: false,
                },
            });
        }
        if let Some((left, right)) = Self::split_keyword_predicate(predicate, " NOT IN ") {
            return Some(SelectPredicate {
                column_name: Self::predicate_column_name(left)?,
                condition: SelectPredicateCondition::In {
                    literals: Self::parse_sql_literal_list(right)?,
                    negated: true,
                },
            });
        }
        if let Some((left, right)) = Self::split_keyword_predicate(predicate, " IN ") {
            return Some(SelectPredicate {
                column_name: Self::predicate_column_name(left)?,
                condition: SelectPredicateCondition::In {
                    literals: Self::parse_sql_literal_list(right)?,
                    negated: false,
                },
            });
        }

        let (left, operator, right) = Self::split_comparison_predicate(predicate)?;
        Some(SelectPredicate {
            column_name: Self::predicate_column_name(left)?,
            condition: SelectPredicateCondition::Comparison {
                operator,
                literal: Self::strip_sql_literal(right),
            },
        })
    }

    fn predicate_column_name(left: &str) -> Option<String> {
        let column_name = Self::clean_identifier(left);
        if column_name.is_empty() {
            None
        } else {
            Some(column_name)
        }
    }

    fn extract_select_where_clause(query: &str) -> Option<&str> {
        // WHERE locate via the crate's TOP-LEVEL scanner (depth- and
        // quote-aware). The boundary check excludes identifier bytes,
        // '.', AND quote/delimiter bytes — a backtick-quoted column
        // NAMED `where` passed the old check and gutted the predicate
        // into a silent unfiltered scan.
        let not_delimiter = |ch: char| {
            ch.is_whitespace()
                || (ch.is_ascii()
                    && !crate::core::utils::is_identifier_byte(ch as u8)
                    && !matches!(ch, '.' | '`' | '"' | '\''))
        };
        let mut predicate = {
            let mut found = None;
            let mut search_from = 0usize;
            while let Some(rel) =
                crate::core::utils::find_ascii_ci_at_top_level(&query[search_from..], "WHERE")
            {
                let pos = search_from + rel;
                let end = pos + 5;
                let boundary = query[..pos].chars().next_back().is_none_or(not_delimiter)
                    && query[end..].chars().next().is_none_or(not_delimiter);
                if boundary {
                    found = Some(&query[end..]);
                    break;
                }
                search_from = end;
            }
            found?.trim()
        };
        for terminator in ["ORDER BY", "GROUP BY", "LIMIT", "OFFSET"] {
            // Iterate ALL occurrences until one passes the boundary test —
            // a first match inside `limit_val` must not hide a later real
            // terminator; the shared not_delimiter class also rejects
            // qualified ('t.limit') and backtick-quoted (`limit`) names.
            let mut search_from = 0usize;
            while let Some(rel) = crate::core::utils::find_ascii_ci_at_top_level(
                &predicate[search_from..],
                terminator,
            ) {
                let pos = search_from + rel;
                let end = pos + terminator.len();
                let boundary = predicate[..pos]
                    .chars()
                    .next_back()
                    .is_none_or(not_delimiter)
                    && predicate[end..].chars().next().is_none_or(not_delimiter);
                if boundary {
                    predicate = predicate[..pos].trim();
                    break;
                }
                search_from = pos + terminator.len();
            }
        }
        Some(predicate.trim_end_matches(';').trim())
    }

    fn split_and_predicates(predicate: &str) -> Vec<&str> {
        let mut parts = Vec::new();
        let mut remaining = predicate;
        loop {
            let Some(index) = Self::find_keyword_outside_literals(remaining, " AND ") else {
                parts.push(remaining);
                break;
            };
            parts.push(&remaining[..index]);
            remaining = &remaining[index + " AND ".len()..];
        }
        parts
    }

    fn split_keyword_predicate<'a>(
        predicate: &'a str,
        keyword: &str,
    ) -> Option<(&'a str, &'a str)> {
        let index = Self::find_keyword_outside_literals(predicate, keyword)?;
        let left = predicate[..index].trim();
        let right = predicate[index + keyword.len()..].trim();
        if left.is_empty() {
            return None;
        }
        Some((left, right))
    }

    fn find_keyword_outside_literals(haystack: &str, keyword: &str) -> Option<usize> {
        let mut in_single_quote = false;
        let mut chars = haystack.char_indices().peekable();
        while let Some((index, ch)) = chars.next() {
            if ch == '\'' {
                if in_single_quote && chars.peek().is_some_and(|(_, next)| *next == '\'') {
                    chars.next();
                } else {
                    in_single_quote = !in_single_quote;
                }
                continue;
            }
            if !in_single_quote
                && haystack
                    .get(index..index + keyword.len())
                    .is_some_and(|candidate| candidate.eq_ignore_ascii_case(keyword))
            {
                return Some(index);
            }
        }
        None
    }

    fn split_comparison_predicate(
        predicate: &str,
    ) -> Option<(&str, SelectPredicateOperator, &str)> {
        for (token, operator) in [
            ("<>", SelectPredicateOperator::NotEqual),
            ("!=", SelectPredicateOperator::NotEqual),
            (">=", SelectPredicateOperator::GreaterThanOrEqual),
            ("<=", SelectPredicateOperator::LessThanOrEqual),
            ("=", SelectPredicateOperator::Equal),
            (">", SelectPredicateOperator::GreaterThan),
            ("<", SelectPredicateOperator::LessThan),
        ] {
            if let Some(index) = predicate.find(token) {
                let left = predicate[..index].trim();
                let right = predicate[index + token.len()..].trim();
                if !left.is_empty() && !right.is_empty() {
                    return Some((left, operator, right));
                }
            }
        }
        None
    }

    fn strip_sql_literal(literal: &str) -> String {
        let literal = literal.trim().trim_end_matches(';').trim();
        if literal.len() >= 2 && literal.starts_with('\'') && literal.ends_with('\'') {
            return literal[1..literal.len() - 1].replace("''", "'");
        }
        literal.trim_matches('"').to_string()
    }

    fn parse_sql_literal_list(literal_list: &str) -> Option<Vec<String>> {
        let literal_list = literal_list
            .trim()
            .trim_end_matches(';')
            .trim()
            .strip_prefix('(')?
            .strip_suffix(')')?;
        let mut literals = Vec::new();
        let mut part_start = 0usize;
        let mut in_single_quote = false;
        let mut chars = literal_list.char_indices().peekable();
        while let Some((index, ch)) = chars.next() {
            if ch == '\'' {
                if in_single_quote && chars.peek().is_some_and(|(_, next)| *next == '\'') {
                    chars.next();
                } else {
                    in_single_quote = !in_single_quote;
                }
                continue;
            }
            if ch == ',' && !in_single_quote {
                let literal = literal_list[part_start..index].trim();
                if literal.is_empty() {
                    return None;
                }
                literals.push(Self::strip_sql_literal(literal));
                part_start = index + ch.len_utf8();
            }
        }
        let literal = literal_list[part_start..].trim();
        if literal.is_empty() || in_single_quote {
            return None;
        }
        literals.push(Self::strip_sql_literal(literal));
        Some(literals)
    }

    fn clean_identifier(identifier: &str) -> String {
        // Split on the last dot OUTSIDE quoted segments: "meta.score" is one
        // column, while schema."meta.score" and "schema"."score" retain the
        // delimiters needed for the shared decoder.
        let trimmed = identifier.trim();
        let mut quote = None;
        let mut segment_start = 0usize;
        let mut chars = trimmed.char_indices().peekable();
        while let Some((index, ch)) = chars.next() {
            if let Some(delimiter) = quote {
                if ch == delimiter {
                    if chars.peek().is_some_and(|(_, next)| *next == delimiter) {
                        chars.next();
                    } else {
                        quote = None;
                    }
                }
            } else if matches!(ch, '"' | '`') {
                quote = Some(ch);
            } else if ch == '.' {
                segment_start = index + ch.len_utf8();
            }
        }
        crate::core::utils::decode_identifier(&trimmed[segment_start..]).to_string()
    }

    /// Detect store type for SELECT queries
    fn detect_select_store_type(&self, table_name: &str, query: &str) -> DataModel {
        multimodal_router::detect_store_type_from_query(query, table_name, None)
    }

    /// Execute a query against a vector collection
    async fn execute_collection_query(
        &mut self,
        collection_name: &str,
        _query: &str,
    ) -> Result<()> {
        // TD-064 S3 (read-side): scope collection resolution by the connection's
        // catalog/tenant so a plain `SELECT * FROM <collection>` cannot reveal
        // another tenant's collection metadata (name/dimension/vector_count).
        // Mirrors the vector-search gate (S2): a cross-tenant or missing
        // collection resolves to `Ok(None)` → empty result (single-tenant
        // deployments stay unscoped, so no behavior change there).
        let tenant_id = self.pgwire_resolve_read_tenant().await;
        let tenant_scope = (!tenant_id.is_empty()).then_some(tenant_id.as_str());
        // Check if collection exists (tenant-scoped)
        match self
            .collection_port
            .get_collection(collection_name, tenant_scope)
            .await
        {
            Ok(Some(collection)) => {
                // Return collection info
                let fields = vec![
                    FieldDescription::new("collection_name", PgType::Text),
                    FieldDescription::new("dimension", PgType::Int4),
                    FieldDescription::new("vector_count", PgType::Int8),
                ];
                self.send_row_description(&fields).await?;

                // Get name and dimension from config
                let name = collection
                    .config
                    .as_ref()
                    .map_or_else(|| collection.id.clone(), |c| c.name.clone());
                let dim = collection
                    .config
                    .as_ref()
                    .map_or_else(|| "0".to_string(), |c| c.dimension.to_string());
                let count = collection
                    .stats
                    .as_ref()
                    .map_or_else(|| "0".to_string(), |s| s.vector_count.to_string());

                self.send_data_row(&[&name, &dim, &count]).await?;
                self.send_command_complete("SELECT 1").await
            }
            Ok(None) => {
                // Collection not found, return empty
                self.send_empty_result().await
            }
            Err(e) => {
                warn!("Collection query error: {}", e);
                self.send_empty_result().await
            }
        }
    }

    /// Execute a relational query against a cataloged table.
    async fn execute_relational_query(&mut self, query: &str, table_name: &str) -> Result<()> {
        // (the fetch-phase debug! lives in legacy_relational_select_result)
        if self.dml_service.is_none() {
            self.send_command_complete("SELECT 0").await?;
            return Ok(());
        }
        let (fields, result) = self
            .legacy_relational_select_result(query, table_name)
            .await?;
        self.send_row_description(&fields).await?;

        let rows_sent = result.rows.len();
        self.send_pipeline_rows(&result.rows).await?;
        self.send_command_complete(&format!("SELECT {}", rows_sent))
            .await
    }

    /// TD-PGPORTAL-1: the legacy single-table reader's FULLY MATERIALIZED
    /// result (fetch + ORDER BY sort), with NO protocol output — shared by the
    /// simple protocol's send-everything path (`execute_relational_query`)
    /// and the extended protocol's portal paging (which loads it into
    /// `PortalExecutionState` and serves `Execute(max_rows)` pages ending in
    /// PortalSuspended). The ABAC fail-closed gate and tenant scoping ride
    /// along: they are properties of the FETCH, not of the send.
    async fn legacy_relational_select_result(
        &self,
        query: &str,
        table_name: &str,
    ) -> Result<(
        Vec<FieldDescription>,
        crate::services::dml::RelationalSelectResult,
    )> {
        debug!("Executing relational query on table: {}", table_name);

        let legacy = LegacySelect::parse(query)?;
        let projection_column_names = legacy.columns.as_slice();

        // ADR-018 amendment 2026-12-15: the unit's staged view when one is open.
        let dml_service = self
            .read_dml()
            .ok_or_else(|| anyhow!("no DML service for the legacy single-table reader"))?;

        let limit = legacy.limit()?;
        let order_by = &legacy.order_by;
        // Fetch all matching rows BEFORE LIMIT when we need to ORDER BY —
        // sorting then truncating is the only correct semantics. With no
        // ORDER BY the planner keeps the limit pushdown.
        let scan_limit = limit.filter(|&limit| limit == 0 || order_by.is_empty());

        // Resolve the boolean WHERE tree through the record reader. A
        // fallback predicate must still be parsed before it can narrow a scan.
        // TD-ABAC-10c (ADR-087): this LEGACY fallback has no row-filter wiring,
        // so under an armed enforcer + a client subject it would serve
        // unenforced rows — the bypass this closes. It fails CLOSED instead of
        // growing a second enforcement implementation (two implementations of
        // one rule is the drift seam ADR-087 removes). The real fix is
        // coverage: shapes that reach this fallback should be lowered by the
        // enforcing relational pipeline (the ANSI-SQL-over-pgwire mandate's
        // direction anyway).
        #[cfg(feature = "abac-policy")]
        if self.session_subject().await.is_some() && dml_service.has_abac_enforcer() {
            return Err(anyhow!(
                "this query shape is not supported for a policy-governed subject: \
                 it falls back to the legacy single-table reader, which cannot \
                 apply row-level security. Rewrite it into a shape the relational \
                 pipeline lowers, or run it as an ungoverned (no-subject) connection."
            ));
        }

        // TD-064: scope the legacy relational SELECT to the connection tenant.
        let read_tenant = self.pgwire_resolve_read_tenant().await;
        let read_tenant_ctx = (!read_tenant.is_empty())
            .then(|| crate::storage::tenant::context::TenantContext::for_tenant_id(&read_tenant));
        let mut result = match SqlFrontendParser::new().parse_select_where_clause(query) {
            Ok(where_clause) => {
                dml_service
                    .select_table_records_with_checked_where(
                        table_name,
                        projection_column_names,
                        scan_limit,
                        where_clause.as_ref(),
                        &legacy.quoted_predicate_columns,
                        read_tenant_ctx.as_ref(),
                    )
                    .await?
            }
            Err(error) if legacy.requires_where_ast => {
                // Constant arithmetic that overflows or divides by zero is
                // PostgreSQL's 22003 / 22012, not an unsupported predicate.
                if proximadb_catalog::relational::find_relational_constraint_violation(&error)
                    .is_some()
                {
                    return Err(error);
                }
                return Err(LegacySelectUnsupported("this WHERE predicate").into());
            }
            Err(_) => {
                if !legacy.quoted_predicate_columns.is_empty() {
                    return Err(LegacySelectUnsupported("this quoted WHERE predicate").into());
                }
                // The aware gate distinguishes a WHERE-less query from a
                // present but unsupported predicate. The latter must fail
                // closed instead of becoming an unfiltered legacy scan.
                let mut predicates = Self::extract_legacy_select_predicates(query)?;
                for predicate in &mut predicates {
                    predicate.column_name.make_ascii_lowercase();
                }
                dml_service
                    .select_table_records_with_projection(
                        table_name,
                        projection_column_names,
                        scan_limit,
                        &predicates,
                        read_tenant_ctx.as_ref(),
                    )
                    .await?
            }
        };
        if !legacy.resolves_exact_quotes(
            result
                .selected_columns
                .iter()
                .map(|column| column.name.as_str()),
        ) {
            return Err(LegacySelectUnsupported("a quoted column absent from the catalog").into());
        }
        let fields = result
            .selected_columns
            .iter()
            .enumerate()
            .map(|(index, column)| {
                FieldDescription::new(
                    legacy.column_label(index, &column.name),
                    pg_type_for_catalog_data_type(&column.data_type),
                )
            })
            .collect::<Vec<_>>();

        // Apply ORDER BY if present (ADR-018 Phase 2: multi-column +
        // NULLS handling). Each key compares by value
        // (`relational_pipeline::order_of`), the first key that differs
        // deciding the row. It used to compare the cells' text, which is
        // not the numbers' order: `ORDER BY id` answered 1, 2, 20, 3, 30.
        if !order_by.is_empty() {
            // Resolve each key's column to its row index up-front so
            // the per-row hot path is `Vec<usize>` lookups, not
            // string matching. TD-185b: keys resolve against projected
            // columns AND projection aliases (`SELECT x AS y … ORDER
            // BY y`); an unresolvable key is a FAIL-CLOSED error, not
            // a warn-and-skip — silently returning storage order for
            // an ordered query is a wrong answer (the graph-LDBC
            // ORDER BY drop this closes).
            let mut resolved: Vec<(usize, bool, bool)> = Vec::with_capacity(order_by.len());
            for k in order_by {
                let mut outputs = fields
                    .iter()
                    .enumerate()
                    .filter(|(_, field)| !k.qualified && field.name == k.column)
                    .map(|(index, _)| index);
                let idx = match outputs.next() {
                    Some(first) => {
                        if outputs.any(|other| {
                            result.selected_columns[first].name
                                != result.selected_columns[other].name
                        }) {
                            return Err(
                                LegacySelectUnsupported("an ambiguous ORDER BY name").into()
                            );
                        }
                        Some(first)
                    }
                    None => DmlService::select_column_index(
                        &result.selected_columns,
                        &k.column,
                        !k.quoted && legacy.columns.is_empty(),
                    )
                    .or_else(|| {
                        if k.quoted {
                            return None;
                        }
                        legacy.unquoted_projection_index(&k.column)
                    }),
                };
                let idx = idx.ok_or(LegacySelectUnsupported(
                    "ORDER BY keys that do not resolve to a projected column or alias",
                ))?;
                resolved.push((idx, k.descending, k.nulls_first));
            }
            if !resolved.is_empty() {
                result.rows.sort_by(|a, b| {
                    for (idx, desc, nulls_first) in resolved.iter() {
                        let a_val = a.get(*idx);
                        let b_val = b.get(*idx);
                        let a_null = matches!(a_val, None | Some(ProximaValue::Null));
                        let b_null = matches!(b_val, None | Some(ProximaValue::Null));
                        if a_null && b_null {
                            continue;
                        }
                        if a_null {
                            return if *nulls_first {
                                std::cmp::Ordering::Less
                            } else {
                                std::cmp::Ordering::Greater
                            };
                        }
                        if b_null {
                            return if *nulls_first {
                                std::cmp::Ordering::Greater
                            } else {
                                std::cmp::Ordering::Less
                            };
                        }
                        // Neither cell is null here: those cases returned.
                        let (Some(av), Some(bv)) = (a_val, b_val) else {
                            continue;
                        };
                        let cmp = super::relational_pipeline::order_of(av, bv);
                        let cmp = if *desc { cmp.reverse() } else { cmp };
                        if cmp != std::cmp::Ordering::Equal {
                            return cmp;
                        }
                    }
                    std::cmp::Ordering::Equal
                });
            }
        }

        if let Some(limit) = limit {
            result.rows.truncate(limit);
        }
        Ok((fields, result))
    }
    /// Execute a document store query
    /// Supports: SELECT * FROM doc_users WHERE $.age > 25
    async fn execute_document_query(&mut self, table_name: &str, query: &str) -> Result<()> {
        debug!("Executing document query on table: {}", table_name);

        // Extract collection name (remove doc_ prefix if present)
        let collection_name = table_name
            .trim_start_matches("doc_")
            .trim_start_matches("documents.");

        // TD-METERDIR-1 step 14: on a multi-tenant server the collection
        // resolves in the connection's tenant, the scope its `USING DOCUMENT`
        // create uses, so a named tenant reads the table it created. On a
        // single-tenant server every session uses the bare name, as before.
        let scoped_collection = match Self::legacy_document_key(
            self.tenant_deployment_mode.is_multi_tenant(),
            &self.pgwire_resolve_read_tenant().await,
            collection_name,
        ) {
            Ok(key) => key,
            Err(message) => {
                return self
                    .send_error(
                        "ERROR",
                        "42602",
                        &format!("invalid document collection: {message}"),
                    )
                    .await;
            }
        };
        let collection_name = scoped_collection.as_str();

        // Parse WHERE clause for JSON path filters
        let filter = self.parse_document_where_clause(query);
        let limit = self.extract_limit(query).unwrap_or(100) as u32;

        // Build query params
        let query_params = crate::storage::document::DocumentQueryParams {
            filter,
            projection: Vec::new(),
            sort: Vec::new(),
            limit,
            offset: 0,
            include_count: false,
        };

        let doc_service = self.document_service.clone().unwrap_or_else(|| {
            Arc::new(crate::storage::document::DocumentService::new(
                self.vector_ops.unified_engine(),
            ))
        });

        match doc_service
            .query_documents(collection_name, query_params)
            .await
        {
            Ok(result) => {
                // Define result columns
                let fields = vec![
                    FieldDescription::new("id", PgType::Text),
                    FieldDescription::new("document", PgType::Jsonb),
                    FieldDescription::new("version", PgType::Int8),
                ];
                self.send_row_description(&fields).await?;

                let mut count = 0;
                for doc in &result.documents {
                    let id = &doc.id;
                    let document = self.sql_object_to_json(
                        &crate::storage::document::proxima_tree_to_sql_object(&doc.props),
                    );
                    let version = doc.version.to_string();

                    self.send_data_row(&[id, &document, &version]).await?;
                    count += 1;
                }

                self.send_command_complete(&format!("SELECT {}", count))
                    .await
            }
            Err(e) => {
                warn!("Document query error: {}", e);
                self.send_empty_result().await
            }
        }
    }

    /// Parse document WHERE clause for JSON path filters
    fn parse_document_where_clause(
        &self,
        query: &str,
    ) -> Option<crate::proto::proximadb_v1::DocumentFilter> {
        use crate::proto::proximadb_v1::DocumentFilter;

        let where_pos = find_ascii_ci(query, "WHERE")?;
        let where_clause = &query[where_pos + 5..];

        // Simple parsing: look for $.field op value patterns
        // E.g., $.age > 25, $.name = 'John'
        let mut conditions = Vec::new();

        // Split by AND
        for part in where_clause.split(" AND ") {
            let part = part.trim();
            if part.starts_with("$.") || part.starts_with("$[") {
                // Parse JSON path condition
                if let Some(cond) = self.parse_json_path_condition(part) {
                    conditions.push(cond);
                }
            }
        }

        if conditions.is_empty() {
            None
        } else {
            Some(DocumentFilter {
                conditions,
                or_filters: Vec::new(),
                and_filters: Vec::new(),
            })
        }
    }

    /// Parse a single JSON path condition
    fn parse_json_path_condition(
        &self,
        condition: &str,
    ) -> Option<crate::proto::proximadb_v1::DocFilterCondition> {
        use crate::proto::proximadb_v1::{DocFilterCondition, DocFilterOperator};

        // Patterns: $.field = value, $.field > value, $.field < value, etc.
        let ops = [">=", "<=", "!=", "<>", "=", ">", "<", "LIKE", "CONTAINS"];

        for op_str in ops {
            if let Some(op_pos) = condition.find(op_str) {
                let path = condition[..op_pos].trim().to_string();
                let value_str = condition[op_pos + op_str.len()..].trim();

                let operator = match op_str {
                    "=" => DocFilterOperator::Eq as i32,
                    "!=" | "<>" => DocFilterOperator::Ne as i32,
                    ">" => DocFilterOperator::Gt as i32,
                    ">=" => DocFilterOperator::Gte as i32,
                    "<" => DocFilterOperator::Lt as i32,
                    "<=" => DocFilterOperator::Lte as i32,
                    "LIKE" => DocFilterOperator::Regex as i32, // Map LIKE to REGEX
                    "CONTAINS" => DocFilterOperator::Contains as i32,
                    _ => DocFilterOperator::Eq as i32,
                };

                // Parse value
                let value = self.parse_sql_value(value_str);

                return Some(DocFilterCondition {
                    path,
                    operator,
                    value: Some(value),
                    values: Vec::new(),
                });
            }
        }
        None
    }

    /// Parse SQL value from string
    fn parse_sql_value(&self, s: &str) -> crate::proto::proximadb_v1::SqlValue {
        use crate::proto::proximadb_v1::SqlValue;
        use crate::proto::proximadb_v1::sql_value::Value as SqlVal;

        let trimmed = s.trim();

        // String literal
        if trimmed.starts_with('\'') && trimmed.ends_with('\'') {
            let inner = &trimmed[1..trimmed.len() - 1];
            return SqlValue {
                value: Some(SqlVal::StringValue(inner.to_string())),
            };
        }

        // Boolean
        if trimmed.eq_ignore_ascii_case("true") {
            return SqlValue {
                value: Some(SqlVal::BoolValue(true)),
            };
        }
        if trimmed.eq_ignore_ascii_case("false") {
            return SqlValue {
                value: Some(SqlVal::BoolValue(false)),
            };
        }

        // NULL
        if trimmed.eq_ignore_ascii_case("null") {
            return SqlValue {
                value: Some(SqlVal::NullValue(0)),
            };
        }

        // Integer
        if let Ok(i) = trimmed.parse::<i64>() {
            return SqlValue {
                value: Some(SqlVal::Int64Value(i)),
            };
        }

        // Float
        if let Ok(f) = trimmed.parse::<f64>() {
            return SqlValue {
                value: Some(SqlVal::NumberValue(f)),
            };
        }

        // Default to string
        SqlValue {
            value: Some(SqlVal::StringValue(trimmed.to_string())),
        }
    }

    /// Convert SqlObject to JSON string
    fn sql_object_to_json(&self, obj: &crate::proto::proximadb_v1::SqlObject) -> String {
        sql_object_to_json(obj)
    }

    /// Execute an observability store query (logs, metrics)
    async fn execute_observability_query(&mut self, table_name: &str, query: &str) -> Result<()> {
        use crate::observability::{LogQueryParams, ObservabilityService, ObservabilityStorage};

        debug!("Executing observability query on table: {}", table_name);

        let lower_table = table_name.to_lowercase();

        // Determine if this is a log or metric query
        if lower_table.contains("metric") {
            return self.execute_metric_query(table_name, query).await;
        }

        // Log query
        let obs_service = if let Some(service) = self.observability_service.clone() {
            service
        } else {
            let data_dir = std::env::var("PROXIMADB_DATA_DIR")
                .unwrap_or_else(|_| "/tmp/proximadb/data".to_string());
            let storage = std::sync::Arc::new(ObservabilityStorage::new(&data_dir));

            match ObservabilityService::new(storage).await {
                Ok(service) => Arc::new(service),
                Err(e) => {
                    warn!("Failed to create observability service: {}", e);
                    return self.send_empty_result().await;
                }
            }
        };

        // Parse query parameters
        let namespace = table_name
            .trim_start_matches("log_")
            .trim_start_matches("logs.")
            .trim_start_matches("observability.");
        let namespace = if namespace.is_empty() {
            "default"
        } else {
            namespace
        };
        // Observability namespaces are tenant-qualified (the same key the REST
        // surface uses): the session reads only its own tenant's namespaces.
        let session_tenant = self.pgwire_resolve_read_tenant().await;
        let scoped_namespace =
            match proximadb_tenant::tenant_qualified_key(&session_tenant, namespace) {
                Ok(key) => key,
                Err(error) => {
                    return self
                        .send_error("ERROR", "42602", &format!("invalid namespace: {error}"))
                        .await;
                }
            };
        let namespace = scoped_namespace.as_str();

        let now_ns = chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0);
        let one_hour_ns = 3_600_000_000_000_i64;

        // Extract time range from WHERE clause
        let (start_time, end_time) = self.extract_time_range(query, now_ns, one_hour_ns);
        let limit = self.extract_limit(query).unwrap_or(100) as u32;

        // Extract severity filter
        let severities = self.extract_severity_filter(query);

        // Extract service filter
        let services = self.extract_service_filter(query);

        let params = LogQueryParams {
            start_time_ns: start_time,
            end_time_ns: end_time,
            query: None,
            severities,
            services,
            sources: Vec::new(),
            limit,
            cursor: None,
        };

        match obs_service.query_logs(namespace, params).await {
            Ok(result) => {
                let fields = vec![
                    FieldDescription::new("timestamp", PgType::Timestamptz),
                    FieldDescription::new("severity", PgType::Text),
                    FieldDescription::new("message", PgType::Text),
                    FieldDescription::new("service", PgType::Text),
                    FieldDescription::new("source", PgType::Text),
                ];
                self.send_row_description(&fields).await?;

                let mut count = 0;
                for log in result.logs {
                    let ts = chrono::DateTime::from_timestamp_nanos(log.timestamp_ns)
                        .format("%Y-%m-%d %H:%M:%S%.6f")
                        .to_string();
                    let severity = self.severity_to_string(log.severity);
                    let message = log.message;
                    let service = log.service.unwrap_or_default();
                    let source = log.source.unwrap_or_default();

                    self.send_data_row(&[&ts, &severity, &message, &service, &source])
                        .await?;
                    count += 1;
                }

                self.send_command_complete(&format!("SELECT {}", count))
                    .await
            }
            Err(e) => {
                warn!("Log query error: {}", e);
                self.send_empty_result().await
            }
        }
    }

    /// Execute a metric query with aggregation
    async fn execute_metric_query(&mut self, table_name: &str, query: &str) -> Result<()> {
        use crate::observability::{MetricAggParams, ObservabilityService, ObservabilityStorage};

        debug!("Executing metric query on table: {}", table_name);

        let obs_service = if let Some(service) = self.observability_service.clone() {
            service
        } else {
            let data_dir = std::env::var("PROXIMADB_DATA_DIR")
                .unwrap_or_else(|_| "/tmp/proximadb/data".to_string());
            let storage = std::sync::Arc::new(ObservabilityStorage::new(&data_dir));

            match ObservabilityService::new(storage).await {
                Ok(service) => Arc::new(service),
                Err(e) => {
                    warn!("Failed to create observability service: {}", e);
                    return self.send_empty_result().await;
                }
            }
        };

        let namespace = table_name
            .trim_start_matches("metric_")
            .trim_start_matches("metrics.");
        let namespace = if namespace.is_empty() {
            "default"
        } else {
            namespace
        };
        // Observability namespaces are tenant-qualified (the same key the REST
        // surface uses): the session reads only its own tenant's namespaces.
        let session_tenant = self.pgwire_resolve_read_tenant().await;
        let scoped_namespace =
            match proximadb_tenant::tenant_qualified_key(&session_tenant, namespace) {
                Ok(key) => key,
                Err(error) => {
                    return self
                        .send_error("ERROR", "42602", &format!("invalid namespace: {error}"))
                        .await;
                }
            };
        let namespace = scoped_namespace.as_str();

        let now_ns = chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0);
        let one_hour_ns = 3_600_000_000_000_i64;

        let (start_time, end_time) = self.extract_time_range(query, now_ns, one_hour_ns);

        // Extract metric name from WHERE clause
        let metric_name = self
            .extract_metric_name(query)
            .unwrap_or_else(|| "*".to_string());

        // Detect aggregation function
        let aggregation = self.detect_aggregation(query);

        let params = MetricAggParams {
            metric_name,
            start_time_ns: start_time,
            end_time_ns: end_time,
            aggregation,
            step_seconds: 60,
            label_filters: std::collections::HashMap::new(),
            group_by: Vec::new(),
        };

        match obs_service.aggregate_metrics(namespace, params).await {
            Ok(result) => {
                let fields = vec![
                    FieldDescription::new("timestamp", PgType::Timestamptz),
                    FieldDescription::new("value", PgType::Float8),
                    FieldDescription::new("labels", PgType::Jsonb),
                ];
                self.send_row_description(&fields).await?;

                let mut count = 0;
                for series in result.series {
                    let labels =
                        serde_json::to_string(&series.labels).unwrap_or_else(|_| "{}".to_string());
                    for point in series.points {
                        let ts = chrono::DateTime::from_timestamp_nanos(point.timestamp_ns)
                            .format("%Y-%m-%d %H:%M:%S%.6f")
                            .to_string();
                        let value = format!("{:.6}", point.value);

                        self.send_data_row(&[&ts, &value, &labels]).await?;
                        count += 1;
                    }
                }

                self.send_command_complete(&format!("SELECT {}", count))
                    .await
            }
            Err(e) => {
                warn!("Metric query error: {}", e);
                self.send_empty_result().await
            }
        }
    }

    /// Execute a graph query
    /// TD-GRAPH-PGWIRE-1: a plain `SELECT * FROM <graph collection>` over
    /// pgwire has no query semantics to serve — pgwire is documented as NOT
    /// the graph query surface (`docs/SUPPORTED_SURFACE.adoc`: "unified query
    /// port (`/api/v2/query`) or the graph service — they are not replaceable
    /// by pgwire"). This used to fabricate a `(table_name, 0, 0)` row
    /// regardless of whether the collection existed or had data — a silent
    /// wrong answer, not a real query. Decline honestly instead: pgwire has
    /// no graph query lowering, and since reads stopped provisioning graphs
    /// (TD-LANECOV-1) even a bare stats lookup on a nonexistent/misspelled
    /// name returns NOT_FOUND — still not a query answer, so the decline
    /// stands on the no-lowering rationale.
    async fn execute_graph_query(&mut self, table_name: &str, _query: &str) -> Result<()> {
        debug!("Declining unsupported graph query on table: {}", table_name);
        self.send_error(
            "ERROR",
            "0A000",
            &format!(
                "SELECT over graph collection '{table_name}' is not supported over pgwire — \
                 the SQL/pgwire surface does not implement graph query or traversal semantics. \
                 Use gRPC proximadb.v2.ProximaGraphService (node/edge/traversal/stats RPCs, or \
                 the openCypher ExecuteQuery subset) or REST GET /api/v2/graphs/{table_name}."
            ),
        )
        .await
    }

    /// Extract time range from WHERE clause
    fn extract_time_range(
        &self,
        query: &str,
        default_start: i64,
        default_range: i64,
    ) -> (i64, i64) {
        // Look for BETWEEN ... AND ...
        if let Some(_between_pos) = find_ascii_ci(query, "BETWEEN") {
            // Complex parsing - for now use defaults
            return (default_start - default_range, default_start);
        }

        // Look for timestamp > 'value' or timestamp >= 'value'
        // For now, use last hour as default
        (default_start - default_range, default_start)
    }

    /// Extract severity filter from query
    fn extract_severity_filter(&self, query: &str) -> Vec<crate::proto::proximadb_v1::Severity> {
        use crate::proto::proximadb_v1::Severity;

        let upper = query.to_uppercase();
        let mut severities = Vec::new();

        if upper.contains("SEVERITY") {
            if upper.contains("'ERROR'") || upper.contains("ERROR") && upper.contains(">=") {
                severities.push(Severity::Error);
                severities.push(Severity::Fatal);
            } else if upper.contains("'WARN'") || upper.contains("'WARNING'") {
                severities.push(Severity::Warn);
            } else if upper.contains("'INFO'") {
                severities.push(Severity::Info);
            } else if upper.contains("'DEBUG'") {
                severities.push(Severity::Debug);
            }
        }

        severities
    }

    /// Extract service filter from query
    fn extract_service_filter(&self, query: &str) -> Vec<String> {
        let mut services = Vec::new();

        if let Some(service_pos) = find_ascii_ci(query, "SERVICE") {
            let after = &query[service_pos..];
            // Look for = 'value' pattern
            if let Some(eq_pos) = after.find('=') {
                let value_start = after[eq_pos + 1..].trim();
                if value_start.starts_with('\'')
                    && let Some(end) = value_start[1..].find('\'')
                {
                    services.push(value_start[1..end + 1].to_string());
                }
            }
        }

        services
    }

    /// Extract metric name from WHERE clause
    fn extract_metric_name(&self, query: &str) -> Option<String> {
        if let Some(name_pos) = find_ascii_ci(query, "METRIC_NAME") {
            let after = &query[name_pos..];
            if let Some(eq_pos) = after.find('=') {
                let value_start = after[eq_pos + 1..].trim();
                if value_start.starts_with('\'')
                    && let Some(end) = value_start[1..].find('\'')
                {
                    return Some(value_start[1..end + 1].to_string());
                }
            }
        }

        None
    }

    /// Detect aggregation function from query
    fn detect_aggregation(&self, query: &str) -> crate::observability::MetricAggregation {
        use crate::observability::MetricAggregation;

        let upper = query.to_uppercase();

        if upper.contains("AVG(") || upper.contains("AVERAGE(") {
            MetricAggregation::Avg
        } else if upper.contains("SUM(") {
            MetricAggregation::Sum
        } else if upper.contains("MIN(") {
            MetricAggregation::Min
        } else if upper.contains("MAX(") {
            MetricAggregation::Max
        } else if upper.contains("COUNT(") {
            MetricAggregation::Count
        } else if upper.contains("P99(") || upper.contains("PERCENTILE_99(") {
            MetricAggregation::P99
        } else if upper.contains("P95(") || upper.contains("PERCENTILE_95(") {
            MetricAggregation::P95
        } else if upper.contains("P90(") || upper.contains("PERCENTILE_90(") {
            MetricAggregation::P90
        } else if upper.contains("P50(")
            || upper.contains("PERCENTILE_50(")
            || upper.contains("MEDIAN(")
        {
            MetricAggregation::P50
        } else {
            MetricAggregation::Avg
        }
    }

    /// Convert severity int to string
    fn severity_to_string(&self, severity: i32) -> String {
        use crate::proto::proximadb_v1::Severity;
        match Severity::try_from(severity) {
            Ok(Severity::Trace) => "TRACE".to_string(),
            Ok(Severity::Debug) => "DEBUG".to_string(),
            Ok(Severity::Info) => "INFO".to_string(),
            Ok(Severity::Warn) => "WARN".to_string(),
            Ok(Severity::Error) => "ERROR".to_string(),
            Ok(Severity::Fatal) => "FATAL".to_string(),
            _ => "INFO".to_string(),
        }
    }

    fn extract_legacy_create_table_target(query: &str) -> Result<(String, bool)> {
        let table_pos = find_ascii_ci(query, "TABLE")
            .ok_or_else(|| anyhow!("CREATE TABLE is missing its TABLE keyword"))?;
        let after_clause =
            crate::core::utils::skip_leading_ws_and_comments(&query[table_pos + "TABLE".len()..]);
        let (if_not_exists, after_table) = crate::core::utils::strip_if_not_exists(after_clause);

        if after_table.is_empty() || after_table.starts_with("/*") || after_table.starts_with("--")
        {
            return Err(anyhow!("CREATE TABLE is missing a valid table name"));
        }

        let bytes = after_table.as_bytes();
        let quoted = matches!(bytes.first(), Some(b'"' | b'`'));
        let table_end = if quoted {
            let delimiter = bytes[0];
            let mut index = 1usize;
            let mut end = None;
            while index < bytes.len() {
                if bytes[index] == delimiter {
                    if bytes.get(index + 1) == Some(&delimiter) {
                        index += 2;
                        continue;
                    }
                    end = Some(index + 1);
                    break;
                }
                index += 1;
            }
            end.ok_or_else(|| {
                anyhow!(
                    "CREATE TABLE is missing a valid table name: unterminated quoted identifier"
                )
            })?
        } else {
            after_table
                .find(|c: char| c.is_whitespace() || c == '(')
                .unwrap_or(after_table.len())
        };

        let tail = &after_table[table_end..];
        let valid_boundary = tail.is_empty()
            || tail
                .chars()
                .next()
                .is_some_and(|ch| ch.is_whitespace() || ch == '(');
        if !valid_boundary {
            return Err(anyhow!("CREATE TABLE has an invalid table-name boundary"));
        }

        let raw_name = &after_table[..table_end];
        let table_name = crate::core::utils::decode_identifier(raw_name).to_lowercase();
        let valid_unquoted = || {
            let mut chars = raw_name.chars();
            let Some(first) = chars.next() else {
                return false;
            };
            (first == '_' || first.is_alphabetic())
                && chars.all(|ch| ch == '_' || ch == '$' || ch.is_alphanumeric())
        };
        if table_name.is_empty()
            || (!quoted
                && (!valid_unquoted()
                    || matches!(
                        table_name.to_ascii_uppercase().as_str(),
                        "IF" | "NOT" | "EXISTS" | "USING" | "AS" | "WITH" | "SELECT"
                    )))
        {
            return Err(anyhow!("CREATE TABLE is missing a valid table name"));
        }

        Ok((table_name, if_not_exists))
    }

    /// The tenant a legacy `USING …` statement acts as. On a multi-tenant
    /// server it is the session's tenant, or the default tenant when the
    /// session named none. On a single-tenant server it is always the default
    /// tenant: every session shares the bare names, whatever `database` it
    /// connected with, as it always did.
    fn legacy_session_tenant(multi_tenant: bool, session_tenant: &str) -> String {
        match multi_tenant {
            true => proximadb_tenant::resolve_request_tenant(Some(session_tenant)),
            false => proximadb_tenant::DEFAULT_TENANT.to_string(),
        }
    }

    /// The document-collection key the legacy `USING DOCUMENT` statement uses
    /// (TD-METERDIR-1 step 14). On a multi-tenant server a named tenant is
    /// scoped to `{tenant}/{name}` and the default tenant keeps the bare name.
    /// On a single-tenant server every session uses the bare name.
    fn legacy_document_key(
        multi_tenant: bool,
        session_tenant: &str,
        name: &str,
    ) -> std::result::Result<String, String> {
        crate::storage::document::service::scoped_document_collection(
            &Self::legacy_session_tenant(multi_tenant, session_tenant),
            name,
        )
        .map_err(|error| error.to_string())
    }

    /// The graph key the legacy `USING GRAPH` statement uses, under the same
    /// rule as [`Self::legacy_document_key`]: the one composition every graph
    /// surface shares.
    fn legacy_graph_key(
        multi_tenant: bool,
        session_tenant: &str,
        name: &str,
    ) -> std::result::Result<String, String> {
        crate::graph::scoped_graph_id(
            &Self::legacy_session_tenant(multi_tenant, session_tenant),
            name,
        )
        .map_err(|error| error.to_string())
    }

    /// Execute CREATE TABLE - creates a ProximaDB collection
    /// Supports multiple store types:
    /// - Vector: CREATE TABLE name (id TEXT, embedding vector(dim)) [USING VECTOR]
    /// - Document: CREATE TABLE name (id TEXT, data JSONB) USING DOCUMENT
    /// - Graph: CREATE TABLE name (id TEXT, labels TEXT[]) USING GRAPH
    /// - Observability: CREATE TABLE name (timestamp TIMESTAMPTZ, message TEXT) USING OBSERVABILITY
    async fn execute_create_table(&mut self, query: &str) -> Result<()> {
        let upper = query.to_uppercase();

        // The ONE strip (a contains() + first-EXISTS find armed the flag
        // and mis-sliced the name from text inside a DEFAULT literal).
        // Comment-tolerant: 'TABLE /* v2 */ IF NOT EXISTS docs' regressed
        // to table_name '/*' with the flag lost. Invalid/comment-only input
        // must return a syntax error, never a successful empty-name no-op.
        let (table_name, if_not_exists) = match Self::extract_legacy_create_table_target(query) {
            Ok(target) => target,
            Err(error) => {
                return self
                    .send_error("ERROR", "42601", &format!("Parse error: {error}"))
                    .await;
            }
        };

        // Detect store type from USING clause or column types
        let store_type = self.detect_store_type(&upper);

        match store_type {
            DataModel::Vector => {
                self.create_vector_collection(&table_name, &upper, if_not_exists)
                    .await
            }
            DataModel::Document => {
                self.create_document_collection(&table_name, &upper, if_not_exists)
                    .await
            }
            DataModel::Graph => {
                self.create_graph_collection(&table_name, &upper, if_not_exists)
                    .await
            }
            DataModel::Observability | DataModel::TimeSeries => {
                self.create_observability_namespace(&table_name, &upper, if_not_exists)
                    .await
            }
            DataModel::Relational | DataModel::Event => {
                info!("Created relational table '{}' via PostgreSQL", table_name);
                self.send_command_complete("CREATE TABLE").await
            }
        }
    }

    /// Detect store type from USING clause or column definitions
    fn detect_store_type(&self, query: &str) -> DataModel {
        multimodal_router::detect_store_type_from_create(query)
    }

    /// Create a vector collection (existing behavior)
    async fn create_vector_collection(
        &mut self,
        table_name: &str,
        query: &str,
        if_not_exists: bool,
    ) -> Result<()> {
        // Extract dimension from vector(N) type
        let dimension = self.extract_vector_dimension(query).unwrap_or(128);

        debug!(
            "Creating vector collection '{}' with dimension {}",
            table_name, dimension
        );

        use crate::proto::proximadb_v1::{CollectionConfig, DistanceMetric, StorageEngine};

        let config = CollectionConfig {
            name: table_name.to_string(),
            dimension,
            distance_metric: Some(DistanceMetric::Cosine as i32),
            storage_engine: Some(StorageEngine::Sst as i32),
            ..Default::default()
        };

        // The connection's tenant (startup `database`) owns the collection.
        let tenant = self.pgwire_resolve_write_tenant().await;
        match self
            .collection_port
            .create_collection(config, Some(&tenant))
            .await
        {
            Ok(_) => {
                info!("Created vector collection '{}' via PostgreSQL", table_name);
                self.send_command_complete("CREATE TABLE").await
            }
            Err(e) => {
                // ADR-018 Phase 2: Only suppress "already exists" error if IF NOT EXISTS was specified
                if if_not_exists && e.to_string().contains("already exists") {
                    // Collection names are unique across tenants
                    // (TD-COLLNAME-1): IF NOT EXISTS is a no-op only when
                    // THIS tenant has the table. A name another tenant holds
                    // is refused like the REST 409, without naming it.
                    let own = self
                        .collection_port
                        .get_collection(table_name, Some(&tenant))
                        .await
                        .ok()
                        .flatten()
                        .is_some();
                    if own {
                        self.send_command_complete("CREATE TABLE").await
                    } else {
                        self.send_error(
                            "ERROR",
                            "42P07",
                            &format!("relation \"{table_name}\" already exists"),
                        )
                        .await
                    }
                } else {
                    warn!("Failed to create collection '{}': {}", table_name, e);
                    self.send_error("ERROR", "42P07", &format!("Failed to create table: {}", e))
                        .await
                }
            }
        }
    }

    /// Create a document collection (MongoDB-like JSON storage)
    async fn create_document_collection(
        &mut self,
        table_name: &str,
        _query: &str,
        if_not_exists: bool,
    ) -> Result<()> {
        debug!("Creating document collection '{}'", table_name);

        use crate::proto::proximadb_v1::DocumentCollectionConfig;

        // TD-METERDIR-1 step 14: on a multi-tenant server the collection is
        // the connection's tenant's. A named tenant gets a collection scoped
        // to it, as the vector branch beside this one records it as owner;
        // the default tenant keeps the bare name. Before this the collection
        // was filed under the bare name for every tenant, so a tenant could
        // not see the table it created. On a single-tenant server every
        // session uses the bare name, as it always did.
        let key = match Self::legacy_document_key(
            self.tenant_deployment_mode.is_multi_tenant(),
            &self.pgwire_resolve_write_tenant().await,
            table_name,
        ) {
            Ok(key) => key,
            Err(message) => {
                return self
                    .send_error(
                        "ERROR",
                        "42P07",
                        &format!("Failed to create table: {message}"),
                    )
                    .await;
            }
        };

        let config = DocumentCollectionConfig {
            name: key.clone(),
            enable_fulltext: true,
            ..Default::default()
        };

        if let Some(document_service) = self.document_service.clone() {
            match document_service.create_collection(&key, config).await {
                Ok(_) => {
                    info!(
                        "Created document collection '{}' via PostgreSQL",
                        table_name
                    );
                    return self.send_command_complete("CREATE TABLE").await;
                }
                Err(e) if if_not_exists && e.to_string().contains("already exists") => {
                    return self.send_command_complete("CREATE TABLE").await;
                }
                Err(e) => {
                    warn!(
                        "Failed to create document collection '{}' via DocumentService: {}",
                        table_name, e
                    );
                    return self
                        .send_error("ERROR", "42P07", &format!("Failed to create table: {}", e))
                        .await;
                }
            }
        }

        // Fall back to the historical vector-backed document shim when the real document service
        // is not available on this protocol path.
        use crate::proto::proximadb_v1::{CollectionConfig, StorageEngine};

        let vector_config = CollectionConfig {
            name: format!("doc_{}", table_name),
            dimension: 0, // Documents don't have vectors by default
            storage_engine: Some(StorageEngine::Sst as i32),
            description: Some(format!("Document collection: {}", table_name)),
            ..Default::default()
        };

        let tenant = self.pgwire_resolve_write_tenant().await;
        match self
            .collection_port
            .create_collection(vector_config, Some(&tenant))
            .await
        {
            Ok(_) => {
                info!(
                    "Created document collection '{}' via PostgreSQL",
                    table_name
                );
                self.send_command_complete("CREATE TABLE").await
            }
            Err(e) => {
                if e.to_string().contains("already exists") {
                    self.send_command_complete("CREATE TABLE").await
                } else {
                    warn!(
                        "Failed to create document collection '{}': {}",
                        table_name, e
                    );
                    self.send_error("ERROR", "42P07", &format!("Failed to create table: {}", e))
                        .await
                }
            }
        }
    }

    /// Create a graph (nodes/edges storage)
    async fn create_graph_collection(
        &mut self,
        table_name: &str,
        _query: &str,
        if_not_exists: bool,
    ) -> Result<()> {
        debug!("Creating graph '{}'", table_name);

        // TD-METERDIR-1 step 14: on a multi-tenant server, scoped to the
        // connection's tenant, the key the REST and gRPC graph surfaces
        // compose (`{tenant}/{graph_id}`); the default tenant keeps the bare
        // id. On a single-tenant server every session uses the bare id, as it
        // always did.
        let key = match Self::legacy_graph_key(
            self.tenant_deployment_mode.is_multi_tenant(),
            &self.pgwire_resolve_write_tenant().await,
            table_name,
        ) {
            Ok(key) => key,
            Err(message) => {
                return self
                    .send_error(
                        "ERROR",
                        "42P07",
                        &format!("Failed to create table: {message}"),
                    )
                    .await;
            }
        };

        if let Some(graph_service) = self.graph_service.clone() {
            let request = crate::proto::proximadb_v1::CreateGraphRequest {
                graph_id: key,
                name: Some(table_name.to_string()),
                ..Default::default()
            };

            match graph_service.create_graph_collection(request).await {
                Ok(_) => {
                    info!(
                        "Created graph '{}' via PostgreSQL (graph engine: ORION)",
                        table_name
                    );
                    self.send_command_complete("CREATE TABLE").await
                }
                Err(e) if if_not_exists && e.to_string().contains("already exists") => {
                    self.send_command_complete("CREATE TABLE").await
                }
                Err(e) => {
                    warn!("Failed to create graph '{}': {}", table_name, e);
                    self.send_error("ERROR", "42P07", &format!("Failed to create table: {}", e))
                        .await
                }
            }
        } else {
            info!(
                "Graph CREATE acknowledged for '{}' without graph service wiring",
                table_name
            );
            self.send_command_complete("CREATE TABLE").await
        }
    }

    /// Create an observability namespace (logs/metrics/traces)
    async fn create_observability_namespace(
        &mut self,
        table_name: &str,
        _query: &str,
        if_not_exists: bool,
    ) -> Result<()> {
        debug!("Creating observability namespace '{}'", table_name);

        // Not scoped to the session's tenant (TD-METERDIR-1 step 14): no
        // statement can use a namespace created here. The read derives
        // `{session tenant}/{name without its log_ prefix}` and REST and gRPC
        // hold a different `ObservabilityService`, so the namespace this
        // creates, named by the full table name, is reached by nothing.
        if let Some(observability_service) = self.observability_service.clone() {
            let config = crate::proto::proximadb_v1::ObservabilityNamespaceConfig {
                name: table_name.to_string(),
                retention: Some(crate::proto::proximadb_v1::RetentionConfig {
                    hot_retention_hours: 24,
                    warm_retention_days: 7,
                    cold_retention_days: 30,
                    archive_retention_days: 90,
                }),
                ..Default::default()
            };

            match observability_service.create_namespace(config).await {
                Ok(_) => {
                    info!(
                        "Created observability namespace '{}' via PostgreSQL",
                        table_name
                    );
                    self.send_command_complete("CREATE TABLE").await
                }
                Err(e) if if_not_exists && e.to_string().contains("already exists") => {
                    self.send_command_complete("CREATE TABLE").await
                }
                Err(e) => {
                    warn!(
                        "Failed to create observability namespace '{}': {}",
                        table_name, e
                    );
                    self.send_error("ERROR", "42P07", &format!("Failed to create table: {}", e))
                        .await
                }
            }
        } else {
            info!(
                "Observability namespace CREATE acknowledged for '{}' without service wiring",
                table_name
            );
            self.send_command_complete("CREATE TABLE").await
        }
    }

    /// Extract vector dimension from type: vector(128) -> 128
    fn extract_vector_dimension(&self, query: &str) -> Option<u32> {
        let vector_pos = query.find("VECTOR(")?;
        let after_vector = &query[vector_pos + 7..];
        let dim_end = after_vector.find(')')?;
        after_vector[..dim_end].trim().parse().ok()
    }

    /// Execute INSERT through canonical catalog-backed DML.
    async fn execute_insert(&mut self, query: &str) -> Result<()> {
        if let Some(dml_service) = self.dml_service.clone() {
            return self
                .execute_insert_via_dml_service(query, &dml_service)
                .await;
        }

        self.send_error(
            "ERROR",
            "0A000",
            "Catalog-backed DML service is required for INSERT",
        )
        .await
    }

    /// `TRUNCATE [TABLE] t[, ...]`: delete every row of each table, resolved
    /// within the connection tenant. A table the tenant cannot resolve is
    /// reported exactly as a missing one, and nothing is changed.
    async fn execute_truncate(&mut self, tables: &[String]) -> Result<()> {
        let Some(dml_service) = self.dml_service.clone() else {
            return self
                .send_error("ERROR", "0A000", "TRUNCATE is not supported on this server")
                .await;
        };
        if self.transaction_in_progress().await {
            return self
                .send_error(
                    "ERROR",
                    "0A000",
                    "TRUNCATE inside a transaction block is not supported",
                )
                .await;
        }
        let tenant = self.pgwire_resolve_write_tenant().await;
        // Every table must resolve before any is emptied.
        for table in tables {
            if !dml_service
                .table_visible_for_tenant(table, Some(tenant.as_str()))
                .await
                .unwrap_or(false)
            {
                return self
                    .send_error(
                        "ERROR",
                        "42P01",
                        &format!("relation \"{table}\" does not exist"),
                    )
                    .await;
            }
        }
        let tenant_ctx = crate::storage::tenant::context::TenantContext::for_tenant_id(&tenant);
        for table in tables {
            if let Err(error) = dml_service.truncate_table(table, Some(&tenant_ctx)).await {
                return self
                    .send_error("ERROR", "XX000", &format!("TRUNCATE failed: {error}"))
                    .await;
            }
        }
        self.send_command_complete("TRUNCATE TABLE").await
    }

    /// TD-PGWIRE-COPY-1 shared write gate: resolve the write tenant (startup
    /// `database` first, then the session var), then enforce the primary-pod
    /// gate for a write to `table`. `verb_phrase` completes the
    /// misdirected-write message — `"INSERT for"`, `"COPY into"`, … Returns
    /// `Ok(Some(tenant))`, `Ok(None)` once the 57P03 error has been sent
    /// (the caller must stop processing the statement), or `Err` if the
    /// error frame itself could not be written.
    async fn resolve_write_tenant_gated(
        &mut self,
        verb_phrase: &str,
        table: &str,
    ) -> Result<Option<String>> {
        let write_tenant = self.pgwire_resolve_write_tenant().await;
        if let PgwireGateOutcome::Misrouted { target_pod } =
            check_pgwire_primary_pod_gate(&self.primary_pod_gate, &write_tenant, table)
        {
            self.send_error(
                "ERROR",
                "57P03",
                &format!(
                    "misdirected_write: {verb_phrase} table '{}' must go to pod '{target_pod}' (reconnect to that pod and retry)",
                    table
                ),
            )
            .await?;
            return Ok(None);
        }
        Ok(Some(write_tenant))
    }

    /// THE pgwire DML target gate sequence, shared by the DML entry
    /// (`execute_dml_via_dml_service`) and the `EXPLAIN [ANALYZE]` write path
    /// so the two cannot drift (TD-SPINE-6 round 4):
    /// 1. with `pod_gate_phrase`, the TD-PGWIRE-COPY-1 primary-pod gate
    ///    (57P03 — a write must run on its owner pod); a plan-only EXPLAIN
    ///    writes nothing and passes `None`;
    /// 2. the TD-064 write-half tenant visibility gate: a target the
    ///    connection tenant cannot resolve fails closed as 42P01, never
    ///    leaking that another tenant's table exists.
    ///
    /// Returns `Ok(Some(write_tenant))` to proceed, `Ok(None)` once the error
    /// frame was sent (the caller must stop), `Err` if it could not be sent.
    async fn gate_dml_target(
        &mut self,
        dml_service: &Arc<DmlService>,
        table: &str,
        pod_gate_phrase: Option<&str>,
    ) -> Result<Option<String>> {
        let write_tenant = match pod_gate_phrase {
            Some(phrase) => match self.resolve_write_tenant_gated(phrase, table).await? {
                Some(tenant) => tenant,
                None => return Ok(None),
            },
            None => self.pgwire_resolve_write_tenant().await,
        };
        if !write_tenant.is_empty()
            && !dml_service
                .table_visible_for_tenant(table, Some(write_tenant.as_str()))
                .await
                .unwrap_or(false)
        {
            self.send_error(
                "ERROR",
                "42P01",
                &format!("relation \"{table}\" does not exist"),
            )
            .await?;
            return Ok(None);
        }
        Ok(Some(write_tenant))
    }

    /// Execute INSERT through canonical catalog-backed DML (shared body —
    /// see `execute_dml_via_dml_service`).
    async fn execute_insert_via_dml_service(
        &mut self,
        query: &str,
        dml_service: &Arc<DmlService>,
    ) -> Result<()> {
        self.execute_dml_via_dml_service(query, dml_service, DmlVerb::Insert)
            .await
    }

    /// Shared body of the three canonical pgwire DML paths (INSERT/DELETE/
    /// UPDATE): parse (with the `RETURNING` list) → primary-pod gate
    /// (TD-PGWIRE-COPY-1) → tenant visibility gate (TD-064 write-half) →
    /// stage inside a transaction (explicit, or the message's implicit unit:
    /// ADR-018 P2.D + amendment 2026-12-15) or autocommit-execute →
    /// RETURNING rows, if any → CommandComplete tag.
    ///
    /// Per-verb wire differences live in `DmlVerb`: the tag shape
    /// (`INSERT 0 <n>` vs `<VERB> <n>`) and the statement-failure arm
    /// (`send_dml_statement_error`).
    async fn execute_dml_via_dml_service(
        &mut self,
        query: &str,
        dml_service: &Arc<DmlService>,
        verb: DmlVerb,
    ) -> Result<()> {
        let parser = SqlFrontendParser::new();

        match parser.parse_dml_with_returning(query) {
            Ok(Some((mut statement, returning))) => {
                // TD-DML-3: an ON CONFLICT DO UPDATE must evaluate the caller's
                // read policy on the conflicting row (abac-policy), so the
                // statement carries the session identity — through buffering
                // too, since it travels with the statement.
                statement.stamp_on_conflict_caller(self.session_caller_identity().await);
                // Slice 6.3: gate runs post-parse so the (tenant_id,
                // target_table) pair is known; pre-execute so a
                // misroute never touches the catalog or WAL on this
                // pod.
                // TD-PGWIRE-COPY-1: gate on the SAME tenant the write executes
                // as (startup `database` first, then the session var). Gating on
                // the session var alone checked `default` for a `database=acme`
                // client whose write then landed in acme's partition.
                let table = statement.target_table_name().to_string();
                // TD-PGWIRE-COPY-1 primary-pod gate + TD-064 write-half tenant
                // visibility — the ONE gate sequence shared with the
                // `EXPLAIN ANALYZE` write path (`gate_dml_target`).
                let write_tenant = match self
                    .gate_dml_target(dml_service, &table, Some(verb.gate_phrase()))
                    .await?
                {
                    Some(tenant) => tenant,
                    None => return Ok(()),
                };
                let tenant_ctx = (!write_tenant.is_empty()).then(|| {
                    crate::storage::tenant::context::TenantContext::for_tenant_id(&write_tenant)
                });

                // ADR-018 P2.D / amendment 2026-12-15: inside an explicit
                // transaction, or an implicit unit, the write STAGES — it runs
                // now against the unit's overlay (the gates above ran at
                // statement time), the same connection reads it, and COMMIT
                // makes it durable; its tag counts the rows it touched.
                // Read-only transactions reject writes here (25006). A table
                // whose record store cannot commit atomically (a vector
                // profile) cannot join an explicit transaction: refused here,
                // at the statement, with nothing written. In an implicit unit
                // it keeps the direct path — the unit's other writes are still
                // undone on a later error; this one is not (documented).
                let explicit = self.transaction_in_progress().await;
                if explicit || self.implicit_open {
                    if explicit && self.transaction_is_read_only().await {
                        return self
                            .send_error(
                                "ERROR",
                                "25006",
                                &format!(
                                    "cannot execute {} in a read-only transaction",
                                    verb.as_str()
                                ),
                            )
                            .await;
                    }
                    let commits_atomically = dml_service
                        .supports_atomic_commit(&table, tenant_ctx.as_ref())
                        .await
                        .unwrap_or(true);
                    if !commits_atomically {
                        if explicit {
                            self.session.write().await.fail_transaction();
                            self.abort_staged();
                            return self
                                .send_error(
                                    "ERROR",
                                    "0A000",
                                    &format!(
                                        "writes to table '{table}' cannot join a transaction: its \
                                         record store does not commit atomically yet (TD-PGOLTP-1); \
                                         the transaction has been aborted"
                                    ),
                                )
                                .await;
                        }
                    } else {
                        let sql_bytes = query.len();
                        let statement_table = table.clone();
                        match self
                            .stage_statement(
                                statement,
                                tenant_ctx.clone(),
                                &statement_table,
                                sql_bytes,
                                returning.clone(),
                            )
                            .await
                        {
                            Ok(result) => {
                                info!(
                                    rows_affected = result.rows_affected,
                                    "{} staged in the open transaction",
                                    verb.as_str()
                                );
                                if returning.is_empty() {
                                    return self
                                        .send_command_complete(
                                            &verb.command_tag(result.rows_affected),
                                        )
                                        .await;
                                }
                                return self
                                    .send_returning(
                                        dml_service,
                                        verb,
                                        &returning,
                                        &result,
                                        &table,
                                        tenant_ctx.as_ref(),
                                    )
                                    .await;
                            }
                            Err(error) => return self.send_dml_unit_error(verb, error).await,
                        }
                    }
                }
                match self
                    .execute_autocommit_dml(
                        dml_service,
                        statement,
                        tenant_ctx.as_ref(),
                        &table,
                        &write_tenant,
                        &returning,
                    )
                    .await
                {
                    Ok(result) => {
                        info!(
                            rows_affected = result.rows_affected,
                            "{} executed via DmlService",
                            verb.as_str()
                        );
                        if returning.is_empty() {
                            return self
                                .send_command_complete(&verb.command_tag(result.rows_affected))
                                .await;
                        }
                        return self
                            .send_returning(
                                dml_service,
                                verb,
                                &returning,
                                &result,
                                &table,
                                tenant_ctx.as_ref(),
                            )
                            .await;
                    }
                    Err(AutocommitFailure::Atomic(error)) => {
                        return self.send_autocommit_atomic_failure(error).await;
                    }
                    Err(AutocommitFailure::Statement(e)) => {
                        return self.send_dml_statement_error(verb, e).await;
                    }
                }
            }
            Ok(None) => {
                // Not a DML statement (shouldn't happen for this verb)
                self.send_error(
                    "ERROR",
                    "42601",
                    &format!("Invalid {} statement", verb.as_str()),
                )
                .await
            }
            Err(e) => {
                warn!("Failed to parse {}: {}", verb.as_str(), e);
                // A WHERE whose constant arithmetic overflows or divides by
                // zero is a typed violation (22003 / 22012), as PostgreSQL
                // answers it; a RETURNING list this server does not evaluate
                // is a feature it lacks (0A000, the class Parse refuses it
                // with over the extended protocol); anything else here is a
                // syntax error.
                let code = if e
                    .downcast_ref::<crate::services::dml::ReturningUnsupported>()
                    .is_some()
                {
                    "0A000"
                } else {
                    dml_error_sqlstate(&e, "42601")
                };
                let message = if code == "42601" {
                    format!("Parse error: {e}")
                } else {
                    e.to_string()
                };
                self.send_error("ERROR", code, &message).await
            }
        }
    }

    /// Detect store type for INSERT from table name or query content
    fn detect_insert_store_type(&self, table_name: &str, query: &str) -> DataModel {
        multimodal_router::detect_store_type_from_query(query, table_name, None)
    }

    /// Execute DELETE through canonical catalog-backed DML.
    async fn execute_delete(&mut self, query: &str) -> Result<()> {
        if let Some(dml_service) = self.dml_service.clone() {
            return self
                .execute_delete_via_dml_service(query, &dml_service)
                .await;
        }

        self.send_error(
            "ERROR",
            "0A000",
            "Catalog-backed DML service is required for DELETE",
        )
        .await
    }

    /// Execute DELETE using the proper SQL parser and DmlService (shared
    /// body — see `execute_dml_via_dml_service`).
    async fn execute_delete_via_dml_service(
        &mut self,
        query: &str,
        dml_service: &Arc<DmlService>,
    ) -> Result<()> {
        self.execute_dml_via_dml_service(query, dml_service, DmlVerb::Delete)
            .await
    }

    /// Execute UPDATE through canonical catalog-backed DML.
    async fn execute_update(&mut self, query: &str) -> Result<()> {
        if let Some(dml_service) = self.dml_service.clone() {
            return self
                .execute_update_via_dml_service(query, &dml_service)
                .await;
        }

        self.send_error(
            "ERROR",
            "0A000",
            "Catalog-backed DML service is required for UPDATE",
        )
        .await
    }

    /// Execute UPDATE using the proper SQL parser and DmlService (shared
    /// body — see `execute_dml_via_dml_service`).
    async fn execute_update_via_dml_service(
        &mut self,
        query: &str,
        dml_service: &Arc<DmlService>,
    ) -> Result<()> {
        self.execute_dml_via_dml_service(query, dml_service, DmlVerb::Update)
            .await
    }

    /// Execute DROP TABLE - deletes a ProximaDB collection
    /// Supports: DROP TABLE [IF EXISTS] name
    async fn execute_drop_table(&mut self, query: &str) -> Result<()> {
        let upper = query.to_uppercase();

        // Extract table name
        let table_start = if upper.contains("IF EXISTS") {
            find_ascii_ci(query, "EXISTS").map(|p| p + 6)
        } else {
            find_ascii_ci(query, "TABLE").map(|p| p + 5)
        };

        let Some(start) = table_start else {
            return self.send_command_complete("DROP TABLE").await;
        };

        let after_table = query[start..].trim();
        let table_end = after_table
            .find(|c: char| c.is_whitespace() || c == ';')
            .unwrap_or(after_table.len());
        let table_name = after_table[..table_end].trim().to_lowercase();

        if table_name.is_empty() {
            return self.send_command_complete("DROP TABLE").await;
        }

        debug!("Dropping collection '{}'", table_name);

        // Scoped to the connection's tenant (startup `database`).
        let tenant = self.pgwire_resolve_write_tenant().await;
        let outcome = self
            .collection_port
            .delete_collection(&table_name, Some(&tenant))
            .await;
        match drop_table_reply(&table_name, upper.contains("IF EXISTS"), &outcome) {
            DropTableReply::Complete => {
                info!("Dropped collection '{}' via PostgreSQL", table_name);
                self.send_command_complete("DROP TABLE").await
            }
            DropTableReply::Error { sqlstate, message } => {
                if let Err(error) = outcome.as_ref() {
                    // The client message may be generic; the log keeps the cause.
                    warn!("DROP TABLE '{}' failed: {error:#}", table_name);
                }
                self.send_error("ERROR", sqlstate, &message).await
            }
        }
    }

    // ========================================================================
    // COPY Command Support (Bulk Data Transfer)
    // ========================================================================

    /// Execute COPY command for bulk data transfer
    /// Supports:
    /// - COPY table FROM STDIN [WITH (FORMAT ARROW)]  - Arrow IPC format (most efficient)
    /// - COPY table FROM STDIN [WITH (FORMAT CSV)]    - CSV format
    /// - COPY table FROM STDIN [WITH (FORMAT BINARY)] - PostgreSQL binary format
    /// - COPY table FROM STDIN                        - Text format (default)
    async fn execute_copy(&mut self, query: &str) -> Result<()> {
        let upper = query.to_uppercase();

        // Parse COPY command: COPY table FROM STDIN [WITH (...)]
        if !upper.contains("FROM STDIN") {
            // COPY TO is not supported (export)
            return self
                .send_error(
                    "ERROR",
                    "0A000",
                    "COPY TO is not supported; use SELECT queries",
                )
                .await;
        }

        // Extract table name
        let copy_pos =
            find_ascii_ci(query, "COPY ").ok_or_else(|| anyhow::anyhow!("Invalid COPY syntax"))?;
        let after_copy = query[copy_pos + 5..].trim();
        let table_end = after_copy
            .find(|c: char| c.is_whitespace() || c == '(')
            .unwrap_or(after_copy.len());
        let table_name = after_copy[..table_end].trim().to_lowercase();

        if table_name.is_empty() {
            return self
                .send_error("ERROR", "42601", "Table name required for COPY")
                .await;
        }

        // Detect format from WITH clause
        let format = self.detect_copy_format(&upper);

        debug!("COPY {} FROM STDIN with format {:?}", table_name, format);

        // Detect store type
        let store_type = self.detect_insert_store_type(&table_name, &upper);

        // TD-PGWIRE-COPY-1: COPY is a pgwire write like INSERT — it resolves the
        // same tenant, passes the same primary-pod gate, and ingests through the
        // tenant-scoped insert-only path (`copy_insert`) instead of the unscoped
        // `insert_batch`. Gate BEFORE CopyInResponse so
        // a misrouted client never streams its payload to the wrong pod.
        let write_tenant = match self
            .resolve_write_tenant_gated("COPY into", &table_name)
            .await?
        {
            Some(write_tenant) => write_tenant,
            None => return Ok(()),
        };
        let tenant_ctx =
            crate::storage::tenant::context::TenantContext::for_tenant_id(write_tenant.clone());

        // Send CopyInResponse to signal client to start sending data
        self.send_copy_in_response(&format).await?;

        // Receive and process COPY data
        let row_count = self
            .receive_copy_data(&table_name, store_type, &format, &tenant_ctx)
            .await?;

        // Send command complete
        self.send_command_complete(&format!("COPY {}", row_count))
            .await
    }

    /// Detect COPY format from WITH clause
    fn detect_copy_format(&self, query: &str) -> CopyFormat {
        if query.contains("FORMAT ARROW") || query.contains("FORMAT 'ARROW'") {
            CopyFormat::Arrow
        } else if query.contains("FORMAT CSV") || query.contains("FORMAT 'CSV'") {
            CopyFormat::Csv
        } else if query.contains("FORMAT BINARY") || query.contains("FORMAT 'BINARY'") {
            CopyFormat::Binary
        } else {
            CopyFormat::Text
        }
    }

    /// Send CopyInResponse message
    async fn send_copy_in_response(&mut self, format: &CopyFormat) -> Result<()> {
        // CopyInResponse format:
        // - overall format (0=text, 1=binary)
        // - number of columns (int16)
        // - format codes for each column (int16 each)

        let overall_format: i8 = match format {
            CopyFormat::Binary | CopyFormat::Arrow => 1, // Binary
            _ => 0,                                      // Text
        };

        // For simplicity, use 2 columns (id, vector) with matching format
        let num_columns: i16 = 2;
        let format_code: i16 = overall_format as i16;

        let len = 4 + 1 + 2 + (num_columns as usize * 2);
        self.write_buffer.put_u8(b'G'); // CopyInResponse
        self.write_buffer.put_i32(len as i32);
        self.write_buffer.put_i8(overall_format);
        self.write_buffer.put_i16(num_columns);
        for _ in 0..num_columns {
            self.write_buffer.put_i16(format_code);
        }
        self.flush_write_buffer().await
    }

    /// Receive COPY data from client
    async fn receive_copy_data(
        &mut self,
        table_name: &str,
        store_type: DataModel,
        format: &CopyFormat,
        tenant_ctx: &crate::storage::tenant::context::TenantContext,
    ) -> Result<usize> {
        let mut all_data = Vec::new();

        loop {
            // Read message type
            let msg_type = self.read_byte().await?;

            match msg_type {
                b'd' => {
                    // CopyData message
                    let length = self
                        .read_validated_length(4, MAX_PGWIRE_MESSAGE_LEN, "CopyData")
                        .await?;
                    let data = self.read_bytes(length - 4).await?;
                    all_data.extend(data);
                }
                b'c' => {
                    // CopyDone message
                    let _length = self.read_i32().await?;
                    debug!("COPY done, received {} bytes", all_data.len());
                    break;
                }
                b'f' => {
                    // CopyFail message
                    let length = self
                        .read_validated_length(4, MAX_PGWIRE_MESSAGE_LEN, "CopyFail")
                        .await?;
                    let msg = self.read_bytes(length - 4).await?;
                    let error_msg = String::from_utf8_lossy(&msg);
                    warn!("COPY failed: {}", error_msg);
                    return Err(anyhow::anyhow!("COPY failed: {}", error_msg));
                }
                _ => {
                    warn!("Unexpected message during COPY: {}", msg_type as char);
                    return Err(anyhow::anyhow!("Unexpected message during COPY"));
                }
            }
        }

        // Process the collected data based on format
        let row_count = match format {
            CopyFormat::Arrow => {
                self.process_arrow_copy_data(table_name, store_type, &all_data, tenant_ctx)
                    .await?
            }
            CopyFormat::Csv => {
                self.process_csv_copy_data(table_name, store_type, &all_data, tenant_ctx)
                    .await?
            }
            CopyFormat::Text => {
                self.process_text_copy_data(table_name, store_type, &all_data, tenant_ctx)
                    .await?
            }
            CopyFormat::Binary => {
                self.process_binary_copy_data(table_name, store_type, &all_data, tenant_ctx)
                    .await?
            }
        };

        info!(
            "COPY completed: {} rows inserted into '{}'",
            row_count, table_name
        );
        Ok(row_count)
    }

    /// The one write every COPY format funnels into (TD-PGWIRE-COPY-1).
    ///
    /// * Tenant-scoped: records are stamped with — and must agree with — the
    ///   connection's write tenant (an Arrow `tenant_id` column can no longer
    ///   forge a different tenant).
    /// * Insert-only, like INSERT and like COPY's previous `insert_batch`
    ///   (`insert_vectors_via_wal_insert_only`): a duplicate id within the
    ///   payload, or an id that already exists, rejects the batch instead of
    ///   silently overwriting — re-running a `\copy` must not upsert.
    /// * Honest completion: a rejected batch is an ERROR, never `COPY n` for
    ///   rows that were not written.
    async fn copy_insert(
        &self,
        format: &str,
        table_name: &str,
        records: Vec<proximadb_records::ProximaRecord>,
        tenant_ctx: &crate::storage::tenant::context::TenantContext,
    ) -> Result<usize> {
        let count = records.len();
        let result = self
            .vector_ops
            .insert_records_only_with_tenant_context(table_name, records, Some(tenant_ctx))
            .await
            .map_err(|e| anyhow::anyhow!("{format} COPY insert failed: {e}"))?;
        if !result.success {
            let reason = if result.errors.is_empty() {
                "write rejected".to_string()
            } else {
                result.errors.join("; ")
            };
            let code = result
                .error_code
                .map(|code| format!(" [{code}]"))
                .unwrap_or_default();
            warn!("{format} COPY into '{table_name}' rejected{code}: {reason}");
            anyhow::bail!("{format} COPY insert rejected{code}: {reason}");
        }
        Ok(count)
    }

    /// Process Arrow IPC format COPY data (most efficient path)
    async fn process_arrow_copy_data(
        &mut self,
        table_name: &str,
        _store_type: DataModel,
        data: &[u8],
        tenant_ctx: &crate::storage::tenant::context::TenantContext,
    ) -> Result<usize> {
        if data.is_empty() {
            return Ok(0);
        }

        // Decode Arrow IPC stream
        let cursor = std::io::Cursor::new(data);
        let reader = match arrow_ipc::reader::StreamReader::try_new(cursor, None) {
            Ok(r) => r,
            Err(e) => {
                warn!("Failed to parse Arrow IPC stream: {}", e);
                return self
                    .send_error("ERROR", "22P02", &format!("Invalid Arrow IPC data: {}", e))
                    .await
                    .map(|_| 0);
            }
        };

        // Collect all record batches
        let batches: Vec<arrow_array::RecordBatch> = reader.filter_map(|r| r.ok()).collect();

        if batches.is_empty() {
            return Ok(0);
        }

        // Convert Arrow batches directly to canonical ProximaRecord envelopes.
        let vectors = match ArrowProtoCodec::batches_to_proxima_records(batches) {
            Ok(v) => v,
            Err(e) => {
                warn!("Failed to convert Arrow data to ProximaRecords: {}", e);
                return Err(anyhow::anyhow!("Failed to convert Arrow data: {}", e));
            }
        };

        let count = vectors.len();
        debug!(
            "Decoded {} vectors from Arrow IPC for COPY into '{}'",
            count, table_name
        );

        let inserted = self
            .copy_insert("Arrow", table_name, vectors, tenant_ctx)
            .await?;
        info!(
            "Arrow COPY inserted {} vectors into '{}'",
            inserted, table_name
        );
        Ok(inserted)
    }

    /// Process CSV format COPY data
    async fn process_csv_copy_data(
        &mut self,
        table_name: &str,
        _store_type: DataModel,
        data: &[u8],
        tenant_ctx: &crate::storage::tenant::context::TenantContext,
    ) -> Result<usize> {
        let text = String::from_utf8_lossy(data);
        let mut records = Vec::new();

        for line in text.lines() {
            if line.trim().is_empty() {
                continue;
            }

            // Parse CSV: id,vector_data
            let parts: Vec<&str> = line.splitn(2, ',').collect();
            if parts.len() < 2 {
                continue;
            }

            let id = parts[0].trim().trim_matches('"');
            let vector_str = parts[1].trim();

            let vector = self.parse_csv_vector(vector_str);
            if vector.is_empty() {
                continue;
            }

            let dim = vector.len() as u32;
            let now_ns = chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0);
            records.push(proximadb_records::ProximaRecord {
                oid: id.to_string(),
                embeddings: vec![proximadb_records::EmbeddingCell::new_fp32(
                    "default", "vector", dim, vector,
                )],
                created_at_ns: now_ns,
                updated_at_ns: now_ns,
                record_version: 1,
                ..Default::default()
            });
        }

        let count = records.len();
        if count == 0 {
            return Ok(0);
        }

        self.copy_insert("CSV", table_name, records, tenant_ctx)
            .await
    }

    /// Parse vector from CSV string
    fn parse_csv_vector(&self, s: &str) -> Vec<f32> {
        // Remove brackets if present
        let clean = s.trim().trim_start_matches('[').trim_end_matches(']');
        clean
            .split(',')
            .filter_map(|v| v.trim().parse::<f32>().ok())
            .collect()
    }

    /// Process text format COPY data (PostgreSQL default)
    async fn process_text_copy_data(
        &mut self,
        table_name: &str,
        _store_type: DataModel,
        data: &[u8],
        tenant_ctx: &crate::storage::tenant::context::TenantContext,
    ) -> Result<usize> {
        let text = String::from_utf8_lossy(data);
        let mut records = Vec::new();

        for line in text.lines() {
            if line.trim().is_empty() || line == "\\." {
                continue;
            }

            // Parse tab-separated: id\tvector_data
            let parts: Vec<&str> = line.splitn(2, '\t').collect();
            if parts.len() < 2 {
                continue;
            }

            let id = parts[0].trim();
            let vector = self.extract_vector_from_query(parts[1]);

            if let Some(vector) = vector {
                let dim = vector.len() as u32;
                let now_ns = chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0);
                records.push(proximadb_records::ProximaRecord {
                    oid: id.to_string(),
                    embeddings: vec![proximadb_records::EmbeddingCell::new_fp32(
                        "default", "vector", dim, vector,
                    )],
                    created_at_ns: now_ns,
                    updated_at_ns: now_ns,
                    record_version: 1,
                    ..Default::default()
                });
            }
        }

        let count = records.len();
        if count == 0 {
            return Ok(0);
        }

        self.copy_insert("Text", table_name, records, tenant_ctx)
            .await
    }

    /// Process PostgreSQL binary format COPY data
    async fn process_binary_copy_data(
        &mut self,
        table_name: &str,
        _store_type: DataModel,
        data: &[u8],
        tenant_ctx: &crate::storage::tenant::context::TenantContext,
    ) -> Result<usize> {
        if data.len() < 11 {
            return Ok(0);
        }

        // PostgreSQL binary format header: PGCOPY\n\377\r\n\0
        // Then flags (4 bytes), header extension (4 bytes)
        // Then tuples until -1 field count

        let header = b"PGCOPY\n\xff\r\n\x00";
        if &data[..11] != header {
            warn!("Invalid PostgreSQL binary COPY header");
            return Err(anyhow::anyhow!("Invalid binary COPY format"));
        }

        let mut cursor = std::io::Cursor::new(&data[11..]);
        use bytes::Buf;

        // Skip flags and header extension
        let _flags = cursor.get_i32();
        let ext_len = cursor.get_i32();
        cursor.advance(ext_len as usize);

        let mut records = Vec::new();

        loop {
            if cursor.remaining() < 2 {
                break;
            }

            let field_count = cursor.get_i16();
            if field_count == -1 {
                // End of data
                break;
            }

            // Read id field
            if cursor.remaining() < 4 {
                break;
            }
            let id_len = cursor.get_i32() as usize;
            if cursor.remaining() < id_len {
                break;
            }
            let id_bytes: Vec<u8> = (0..id_len).map(|_| cursor.get_u8()).collect();
            let id = String::from_utf8_lossy(&id_bytes).to_string();

            // Read vector field
            if cursor.remaining() < 4 {
                break;
            }
            let vec_len = cursor.get_i32() as usize;
            if cursor.remaining() < vec_len {
                break;
            }

            // Parse vector as array of float4
            let num_floats = vec_len / 4;
            let vector: Vec<f32> = (0..num_floats).map(|_| cursor.get_f32()).collect();

            let dim = vector.len() as u32;
            let now_ns = chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0);
            records.push(proximadb_records::ProximaRecord {
                oid: id,
                embeddings: vec![proximadb_records::EmbeddingCell::new_fp32(
                    "default", "vector", dim, vector,
                )],
                created_at_ns: now_ns,
                updated_at_ns: now_ns,
                record_version: 1,
                ..Default::default()
            });
        }

        let count = records.len();
        if count == 0 {
            return Ok(0);
        }

        self.copy_insert("Binary", table_name, records, tenant_ctx)
            .await
    }

    /// TD-PGEXT-1: the PostgreSQL binary representation of a cell, from the
    /// server's text rendering of it (`relational_pipeline::wire_text`, which
    /// both the legacy reader and the relational pipeline emit). Covers every
    /// type a statement can be described with (`pg_type_for` and
    /// `pg_type_for_catalog_data_type`); a cell whose text does not parse as
    /// its described type is an error — sent to the client as an
    /// ErrorResponse by `handle_execute` — never miscast bytes.
    fn encode_binary_cell(text: &str, ty: &PgType) -> Result<Vec<u8>, String> {
        fn parse<T: std::str::FromStr>(text: &str, what: &str) -> Result<T, String> {
            text.trim()
                .parse::<T>()
                .map_err(|_| format!("cannot encode `{text}` as {what}"))
        }
        // PostgreSQL's binary date/timestamp epoch is 2000-01-01.
        fn pg_epoch() -> Result<chrono::NaiveDateTime, String> {
            chrono::NaiveDate::from_ymd_opt(2000, 1, 1)
                .and_then(|d| d.and_hms_opt(0, 0, 0))
                .ok_or_else(|| "PostgreSQL epoch is not representable".to_string())
        }
        // Hex digit pairs to bytes; `None` on an odd length or a non-hex
        // (including multi-byte) character — never a slicing panic.
        fn hex_bytes(hex: &str) -> Option<Vec<u8>> {
            (0..hex.len())
                .step_by(2)
                .map(|i| {
                    hex.get(i..i + 2)
                        // `from_str_radix` alone would accept a sign (`+f`).
                        .filter(|pair| pair.bytes().all(|b| b.is_ascii_hexdigit()))
                        .and_then(|pair| u8::from_str_radix(pair, 16).ok())
                })
                .collect()
        }
        fn timestamp_micros(text: &str) -> Result<i64, String> {
            let text = text.trim();
            let text = text.strip_suffix("+00").unwrap_or(text);
            let at = chrono::NaiveDateTime::parse_from_str(text, "%Y-%m-%d %H:%M:%S%.f")
                .map_err(|_| format!("cannot encode `{text}` as timestamp"))?;
            (at - pg_epoch()?)
                .num_microseconds()
                .ok_or_else(|| format!("timestamp `{text}` is out of range"))
        }
        match ty {
            PgType::Bool => match text.trim() {
                "t" | "true" | "TRUE" | "True" => Ok(vec![1]),
                "f" | "false" | "FALSE" | "False" => Ok(vec![0]),
                other => Err(format!("cannot encode `{other}` as bool")),
            },
            PgType::Int2 => parse::<i16>(text, "int2").map(|v| v.to_be_bytes().to_vec()),
            PgType::Int4 => parse::<i32>(text, "int4").map(|v| v.to_be_bytes().to_vec()),
            PgType::Int8 => parse::<i64>(text, "int8").map(|v| v.to_be_bytes().to_vec()),
            PgType::Float4 => parse::<f32>(text, "float4").map(|v| v.to_be_bytes().to_vec()),
            PgType::Float8 => parse::<f64>(text, "float8").map(|v| v.to_be_bytes().to_vec()),
            PgType::Numeric => proximadb_pgwire_translator::numeric::encode(text),
            // Text-like and JSON: the binary form is the UTF-8 text; jsonb adds
            // its version byte (1).
            PgType::Text | PgType::Varchar | PgType::Unknown | PgType::Json => {
                Ok(text.as_bytes().to_vec())
            }
            PgType::Jsonb => {
                let mut out = Vec::with_capacity(1 + text.len());
                out.push(1);
                out.extend_from_slice(text.as_bytes());
                Ok(out)
            }
            PgType::Bytea => {
                let hex = text
                    .strip_prefix("\\x")
                    .ok_or_else(|| format!("cannot encode `{text}` as bytea"))?;
                hex_bytes(hex).ok_or_else(|| format!("cannot encode `{text}` as bytea"))
            }
            PgType::Date => {
                let date = chrono::NaiveDate::parse_from_str(text.trim(), "%Y-%m-%d")
                    .map_err(|_| format!("cannot encode `{text}` as date"))?;
                let days = (date - pg_epoch()?.date()).num_days();
                i32::try_from(days)
                    .map(|d| d.to_be_bytes().to_vec())
                    .map_err(|_| format!("date `{text}` is out of range"))
            }
            PgType::Timestamp | PgType::Timestamptz => {
                timestamp_micros(text).map(|v| v.to_be_bytes().to_vec())
            }
            PgType::Uuid => {
                let hex: String = text.chars().filter(|c| *c != '-').collect();
                if hex.len() != 32 {
                    return Err(format!("cannot encode `{text}` as uuid"));
                }
                hex_bytes(&hex).ok_or_else(|| format!("cannot encode `{text}` as uuid"))
            }
            // pgvector's binary form: int16 dimension, int16 unused, then
            // float4 per element (big-endian).
            PgType::Vector => {
                let inner = text
                    .trim()
                    .strip_prefix('[')
                    .and_then(|v| v.strip_suffix(']'))
                    .ok_or_else(|| format!("cannot encode `{text}` as vector"))?;
                let values = if inner.trim().is_empty() {
                    Vec::new()
                } else {
                    inner
                        .split(',')
                        .map(|v| parse::<f32>(v, "vector element"))
                        .collect::<Result<Vec<_>, _>>()?
                };
                let dim = i16::try_from(values.len())
                    .map_err(|_| format!("vector of {} elements is too long", values.len()))?;
                let mut out = Vec::with_capacity(4 + 4 * values.len());
                out.extend_from_slice(&dim.to_be_bytes());
                out.extend_from_slice(&0i16.to_be_bytes());
                for value in values {
                    out.extend_from_slice(&value.to_be_bytes());
                }
                Ok(out)
            }
            other => Err(format!(
                "binary result encoding for type {other:?} is not implemented"
            )),
        }
    }

    /// TD-PGEXT-1: per-cell result encoding for the portal being executed.
    /// No active portal formats ⇒ all text, exactly the pre-TD-PGEXT-1
    /// behavior (simple query, or a Bind that asked for text).
    fn encode_row_cells(&self, values: Vec<Option<&str>>) -> Result<Vec<Option<Vec<u8>>>> {
        if self.active_result_formats.is_empty() {
            return Ok(values
                .into_iter()
                .map(|v| v.map(|s| s.as_bytes().to_vec()))
                .collect());
        }
        values
            .into_iter()
            .enumerate()
            .map(|(index, value)| {
                let format = self.active_result_formats.get(index).copied().unwrap_or(0);
                let ty = self
                    .active_result_types
                    .get(index)
                    .cloned()
                    .unwrap_or(PgType::Text);
                // A cell we cannot binary-encode must not be sent miscast.
                value
                    .map(|text| {
                        if format == 0 {
                            Ok(text.as_bytes().to_vec())
                        } else {
                            Self::encode_binary_cell(text, &ty)
                        }
                    })
                    .transpose()
                    .map_err(|error| anyhow::anyhow!("binary result encoding failed: {error}"))
            })
            .collect()
    }

    /// Send a data row
    async fn send_data_row(&mut self, values: &[&str]) -> Result<()> {
        // Calculate message length
        // TD-PGEXT-1: encode cells the client asked for in binary.
        let cells: Vec<Vec<u8>> = self
            .encode_row_cells(values.iter().map(|v| Some(*v)).collect::<Vec<_>>())?
            .into_iter()
            .flatten()
            .collect();
        let mut data_len = 2; // field count (2 bytes)
        for value in &cells {
            data_len += 4 + value.len(); // length (4 bytes) + data
        }

        self.write_buffer.put_u8(b'D'); // DataRow
        self.write_buffer.put_i32(4 + data_len as i32); // Length including self
        self.write_buffer.put_i16(values.len() as i16); // Field count

        for value in &cells {
            self.write_buffer.put_i32(value.len() as i32); // Value length
            self.write_buffer.put_slice(value); // Value data
        }

        // KOU result-egress: wire bytes = tag(1) + length(4) + data_len.
        self.result_bytes_pending = self
            .result_bytes_pending
            .saturating_add(5 + data_len as u64);
        self.flush_write_buffer().await
    }

    /// The result shape of a DML statement with a `RETURNING` list, or `None`
    /// for any other statement. A list this server cannot evaluate, or a
    /// column the table does not have, refuses the Parse with its own class
    /// (0A000 / 42703), as PostgreSQL refuses it there. Read from the parse
    /// tree: at Parse the VALUES still hold `$n` placeholders.
    async fn describe_returning(&self, query: &str) -> Option<DescribedShape> {
        use crate::services::dml::ReturningUnsupported;
        let parsed = SqlFrontendParser::new().parse_dml_returning_target(query);
        let (table, items) = match parsed {
            Ok(Some(target)) => target,
            Err(error) if error.downcast_ref::<ReturningUnsupported>().is_some() => {
                return Some(DescribedShape::AdmissionRefused(
                    "0A000",
                    format!("{error:#}"),
                ));
            }
            _ => return None,
        };
        if items.is_empty() {
            return None;
        }
        let Some(dml) = self.dml_service.clone() else {
            return Some(DescribedShape::Unknown);
        };
        let tenant = self.pgwire_resolve_read_tenant().await;
        let tenant_ctx = (!tenant.is_empty())
            .then(|| crate::storage::tenant::context::TenantContext::for_tenant_id(&tenant));
        let fields: Vec<(FieldDescription, PgType)> = match dml
            .returning_shape(&table, &items, tenant_ctx.as_ref())
            .await
        {
            Ok(shape) => shape
                .columns
                .iter()
                .map(|(name, column)| {
                    let ty = super::relational_pipeline::pg_type_for(&column.data_type);
                    (FieldDescription::new(name, ty.clone()), ty)
                })
                .collect(),
            Err(error) => {
                let code = if error.downcast_ref::<ReturningUnsupported>().is_some() {
                    "0A000"
                } else {
                    "42703"
                };
                return Some(DescribedShape::AdmissionRefused(code, format!("{error:#}")));
            }
        };
        Some(DescribedShape::Fields(fields))
    }

    /// TD-PGEXT-1: the result shape `Execute` will produce for `query`,
    /// resolved without running it. Follows the dispatch `execute_query` uses
    /// for SELECTs, reusing its predicates so the two cannot drift:
    ///
    /// 1. the pgvector shape — its typed lowerer (an unsupported form is
    ///    declined, as Describe did before);
    /// 2. statements answered by a special case before the SELECT dispatch
    ///    (version, settings, catalog introspection, …) — unknown;
    /// 3. a SELECT the relational pipeline routes — plain columns and
    ///    `count()` only (`describe::pipeline_projection`), typed from the
    ///    table schema with the pipeline's own type mapping;
    /// 4. a SELECT served by the legacy single-table reader — the DML
    ///    service's own column resolution (`describe_select_columns`), the
    ///    exact list `execute_relational_query` emits, `SELECT *` included.
    ///
    /// Everything else is `Unknown`. `tests/pgwire_extended_relational_e2e.rs`
    /// checks Describe against the simple protocol's RowDescription.
    // Only a published statement may refine missing client types.
    #[cfg_attr(not(feature = "native-sql-tiles"), allow(unused_variables))]
    async fn describe_select_shape(
        &self,
        query: &str,
        param_types: &mut [PgType],
        supplied: usize,
    ) -> DescribedShape {
        // Describe what Execute will run: Execute routes the statement
        // without its leading comments or enclosing parentheses, and runs a
        // `SHOW` as the `SELECT` the translator makes of it.
        let query = dispatchable_statement(query);
        // Only what the translator makes of a validated `SHOW` is read by its
        // `AS <setting>` alias. A malformed `SHOW` (e.g. `SHOW x AS timezone`)
        // describes as unknown and fails at Execute with 42601.
        let from_show = is_show_statement(query);
        let translated_show;
        let query = if from_show {
            let Some(setting) = parse_show_setting(query) else {
                return DescribedShape::Unknown;
            };
            match self.translator.translate(&format!("SHOW {setting}")) {
                Ok(translated) => {
                    translated_show = translated;
                    if SingleValueQuery::classify(&translated_show, true).is_none()
                        && let Some((column, _)) =
                            Self::extract_simple_constant_select(&translated_show)
                    {
                        // `SELECT '<value>' AS <setting>`: one text column.
                        return DescribedShape::Fields(vec![(
                            FieldDescription::new(&column, PgType::Text),
                            PgType::Text,
                        )]);
                    }
                    translated_show.as_str()
                }
                Err(_) => return DescribedShape::Unknown,
            }
        } else {
            query
        };
        let Some(screened) = Self::screened(query) else {
            return DescribedShape::Unknown;
        };
        let upper = screened.trim().to_uppercase();
        // DML with RETURNING describes its columns from the target table's
        // catalog row, resolved here once for Describe(statement/portal) and
        // for Execute's binary encoding.
        if let Some(shape) = self.describe_returning(query).await {
            return shape;
        }
        if (starts_as_select_or_with(&upper) || upper.starts_with("EXPLAIN"))
            && LegacySelect::has_only_source(query, &upper)
        {
            return DescribedShape::Declined(
                "0A000: FROM ONLY requires inheritance support".into(),
            );
        }
        if let Some((_, column)) = Self::single_value(query, &upper, from_show) {
            return DescribedShape::Fields(vec![(
                FieldDescription::new(&column, PgType::Text),
                PgType::Text,
            )]);
        }
        // The extended protocol suppresses RowDescription during Execute.
        // This describes the outer result only. Never bind inputs at Parse.
        if upper.starts_with("EXPLAIN")
            && let Ok(Some((_, inner))) = crate::query::sql_frontend::parse_explain_kind(query)
            && starts_as_select_or_with(&inner.trim_start().to_ascii_uppercase())
        {
            let fields = vec![(
                FieldDescription::new("QUERY PLAN", PgType::Jsonb),
                PgType::Jsonb,
            )];
            // Keep the inner SELECT's typed parameter rules at Parse and
            // revalidation at Bind, including range checks. Its result
            // columns never replace the outer JSONB description.
            #[cfg(feature = "native-sql-tiles")]
            if crate::query::execution::native_published::current().is_some() {
                match Box::pin(self.describe_select_shape(inner, param_types, supplied)).await {
                    DescribedShape::Published(_) => return DescribedShape::Published(fields),
                    DescribedShape::PublishedDeclined => return DescribedShape::PublishedDeclined,
                    refusal @ DescribedShape::AdmissionRefused(..) => return refusal,
                    DescribedShape::Indeterminate(_) => {
                        return DescribedShape::Indeterminate(
                            "could not determine published inspection parameter type".into(),
                        );
                    }
                    _ => {}
                }
            }
            return DescribedShape::Fields(fields);
        }
        match crate::network::postgres::pgvector_params::described_result_fields(query) {
            Ok(fields) if !fields.is_empty() => {
                return DescribedShape::Fields(
                    fields
                        .into_iter()
                        .map(|field| {
                            let ty = PgType::from_oid(field.type_oid);
                            (field, ty)
                        })
                        .collect(),
                );
            }
            Err(error) => return DescribedShape::Declined(error),
            Ok(_) => {}
        }

        if !starts_as_select_or_with(&upper) {
            return DescribedShape::Unknown;
        }
        // A FROM-less SELECT that names no relation is evaluated by the engine
        // (`relational_pipeline::is_constant_select`): its columns are the
        // engine's plan of it — the plan Execute runs. It needs no DML service,
        // and it comes first, as it does in `execute_query`: a value that
        // mentions a catalog is no catalog query.
        #[cfg(feature = "datafusion-integration")]
        if super::relational_pipeline::constant_selects_are_evaluated()
            && super::relational_pipeline::is_constant_select(query)
        {
            return self.describe_constant_select(query, param_types).await;
        }
        // Special cases `execute_query` answers before its SELECT dispatch —
        // the SAME shared predicate the portal legacy branch excludes by
        // (TD-PGPORTAL-1 review round 2, N1): Describe's classification and
        // Execute's routing must not drift apart.
        if Self::is_pre_dispatch_special(query, &screened, &upper, from_show) {
            return DescribedShape::Unknown;
        }
        // A FROM-less SELECT the engine does not take is an error at Execute.
        // It has no columns to describe, and the single-table reader further
        // down must not find one in a comment (`SELECT * -- FROM t`).
        if Self::from_less_select_is_refused(query) {
            return DescribedShape::Unknown;
        }
        let Some(dml_service) = self.dml_service.clone() else {
            return DescribedShape::Unknown;
        };
        let tenant = self.pgwire_resolve_read_tenant().await;
        let tenant = (!tenant.is_empty()).then_some(tenant.as_str());

        #[cfg(feature = "datafusion-integration")]
        if self.session.read().await.current_schema() == "public"
            && let Some(names) = super::relational_pipeline::pinned_query_table_names(query)
        {
            let qualified = names.iter().any(|name| name.contains('.'));
            #[cfg(feature = "native-sql-tiles")]
            let mut pinned =
                super::relational_pipeline::published_public_inputs(&names, &dml_service, tenant)
                    .await
                    .unwrap_or_default()
                    .into_iter()
                    .collect::<Vec<_>>();
            #[cfg(not(feature = "native-sql-tiles"))]
            let mut pinned = Vec::new();
            let count = if qualified { pinned.len() } else { names.len() };
            let names = if qualified { Vec::new() } else { names };
            for name in names {
                if let Ok(schema) = dml_service
                    .resolve_relational_schema_exact(&name, tenant)
                    .await
                    && schema
                        .storage_layouts
                        .iter()
                        .any(crate::services::ddl::is_pinned_external_layout)
                {
                    pinned.push((name, schema));
                }
            }
            if !pinned.is_empty() {
                if pinned.len() != count {
                    return DescribedShape::Unknown;
                }
                #[cfg(feature = "native-sql-tiles")]
                let published = crate::query::execution::native_published::current().is_some();
                #[cfg(feature = "native-sql-tiles")]
                let written_names = if published && !param_types.is_empty() {
                    use crate::datafusion::logical_lowering::result_labels::Labels;
                    let Some(names) = Labels::from_prepared(query) else {
                        return DescribedShape::PublishedDeclined;
                    };
                    Some(names)
                } else {
                    None
                };
                #[cfg(feature = "native-sql-tiles")]
                if published
                    && (supplied < param_types.len() || param_types.contains(&PgType::Unknown))
                {
                    let resolved = match Box::pin(
                        crate::query::execution::datafusion_engine::pinned_parameters(
                            query, &pinned,
                        ),
                    )
                    .await
                    {
                        Ok(types) => types,
                        Err(error) => return DescribedShape::Indeterminate(error),
                    };
                    for (i, ty) in param_types.iter_mut().enumerate() {
                        if i < supplied && *ty != PgType::Unknown {
                            continue;
                        }
                        let name = format!("${}", i + 1);
                        let Some(inferred) = resolved.get(&name) else {
                            return DescribedShape::Indeterminate(format!(
                                "could not determine data type of parameter {name}"
                            ));
                        };
                        *ty = super::relational_pipeline::pg_type_for(inferred);
                        if *ty == PgType::Text
                            && written_names
                                .as_ref()
                                .is_some_and(|labels| labels.varchar_params.contains(&name))
                        {
                            *ty = PgType::Varchar;
                        }
                    }
                }
                #[cfg(feature = "native-sql-tiles")]
                let template;
                #[cfg(feature = "native-sql-tiles")]
                let query = if published && !param_types.is_empty() {
                    if param_types
                        .iter()
                        .any(|ty| *ty != PgType::Numeric && Self::sql_type_of(ty).is_none())
                    {
                        return DescribedShape::PublishedDeclined;
                    }
                    match self.bind_parameters_typed(
                        query,
                        &vec![None; param_types.len()],
                        &[],
                        param_types,
                        true,
                    ) {
                        Ok(text) => {
                            template = text;
                            template.as_str()
                        }
                        Err(error) => return Self::describe_bind_failure(&error, true),
                    }
                } else {
                    query
                };
                let Ok(described) = Box::pin(
                    crate::query::execution::datafusion_engine::describe_pinned_projection(
                        query, pinned,
                    ),
                )
                .await
                else {
                    #[cfg(feature = "native-sql-tiles")]
                    if published {
                        return DescribedShape::PublishedDeclined;
                    }
                    return DescribedShape::Unknown;
                };
                let columns = described.columns;
                let projection = WireProjection(described.varchar);
                #[cfg(feature = "native-sql-tiles")]
                let columns = {
                    let mut columns = columns;
                    if let Some(labels) = written_names
                        && !labels
                            .assign(columns.len(), |i, name| name.clone_into(&mut columns[i].0))
                    {
                        return DescribedShape::PublishedDeclined;
                    }
                    columns
                };
                let fields = columns
                    .into_iter()
                    .enumerate()
                    .map(|(i, (name, column_type))| projection.field(i, &name, &column_type))
                    .collect();
                #[cfg(feature = "native-sql-tiles")]
                if published {
                    return DescribedShape::Published(fields);
                }
                return DescribedShape::Fields(fields);
            }
        }
        if !upper.starts_with("SELECT") {
            return DescribedShape::Unknown;
        }
        if super::relational_pipeline::select_engages_relational_engine(query) {
            // The pipeline resolves tables in the session's search-path namespace.
            if self.session.read().await.current_schema() != "public" {
                return DescribedShape::Unknown;
            }
            let Some(projection) = super::describe::pipeline_projection(query) else {
                return DescribedShape::Unknown;
            };
            let sources: Vec<String> = projection
                .columns
                .iter()
                .filter_map(|column| match column {
                    crate::network::postgres::describe::PipelineColumn::Column {
                        source, ..
                    } => Some(source.clone()),
                    crate::network::postgres::describe::PipelineColumn::Count { .. } => None,
                })
                .collect();
            // Resolve the table even for a count()-only projection: a name the
            // catalog does not know is routed elsewhere at Execute (document,
            // graph, observability executors) with a different shape.
            let resolved = match dml_service
                .describe_select_columns(&projection.table, &sources, tenant)
                .await
            {
                // An empty projection resolves to every column (the table
                // exists); a count()-only SELECT uses none of them.
                Ok(_) if sources.is_empty() => Vec::new(),
                Ok(columns) if columns.len() == sources.len() => columns,
                _ => return DescribedShape::Unknown,
            };
            let mut resolved = resolved.into_iter();
            let mut fields = Vec::with_capacity(projection.columns.len());
            for column in projection.columns {
                let (name, ty) = match column {
                    crate::network::postgres::describe::PipelineColumn::Column { name, .. } => {
                        let Some(catalog) = resolved.next() else {
                            return DescribedShape::Unknown;
                        };
                        let ty = super::relational_pipeline::pg_type_for(&catalog.data_type);
                        // Execute types pipeline columns from the plan schema.
                        // On the DataFusion route (MATERIALIZEd tables) JSON,
                        // UUID and bytea columns can arrive as Utf8/Binary, so
                        // only types every route preserves are described.
                        if matches!(
                            ty,
                            PgType::Json | PgType::Jsonb | PgType::Uuid | PgType::Bytea
                        ) {
                            return DescribedShape::Unknown;
                        }
                        (name, ty)
                    }
                    crate::network::postgres::describe::PipelineColumn::Count { name } => {
                        (name, PgType::Int8)
                    }
                };
                fields.push((FieldDescription::new(&name, ty.clone()), ty));
            }
            return DescribedShape::Fields(fields);
        }

        // The legacy single-table reader and Describe resolve the same AST source.
        let Ok(Some(table_name)) = Self::legacy_table_from_query(query) else {
            return DescribedShape::Unknown;
        };
        if !matches!(
            self.detect_select_store_type(&table_name, &upper),
            DataModel::Relational | DataModel::Event
        ) {
            return DescribedShape::Unknown;
        }
        let legacy = match LegacySelect::parse(query) {
            Ok(legacy) => legacy,
            Err(error) if error.is::<LegacySelectUnsupported>() => {
                return DescribedShape::Declined(format!("0A000: {error}"));
            }
            Err(_) => return DescribedShape::Unknown,
        };
        match dml_service
            .describe_select_columns(&table_name, &legacy.columns, tenant)
            .await
        {
            Ok(columns) if !legacy.resolves_exact_quotes(columns.iter().map(|column| column.name.as_str())) => {
                DescribedShape::Declined("0A000: legacy single-table SELECT cannot serve a quoted column absent from the catalog".into())
            }
            Ok(columns) => DescribedShape::Fields(
                columns
                    .iter()
                    .enumerate()
                    .map(|(index, column)| {
                        let ty = pg_type_for_catalog_data_type(&column.data_type);
                        (
                            FieldDescription::new(
                                legacy.column_label(index, &column.name),
                                ty.clone(),
                            ),
                            ty,
                        )
                    })
                    .collect(),
            ),
            Err(_) => DescribedShape::Unknown,
        }
    }

    /// Describe a FROM-less SELECT: plan it with the engine that executes it.
    ///
    /// Describe(statement) runs before Bind, so a `$N` parameter is unknown
    /// here and is planned as NULL of its type (`param_types`: the types the
    /// client declared, or the inferred ones), which keeps the column list and
    /// the types the engine infers around it (`$1::INTEGER + 1` is a number).
    /// Bind renders each value as a literal of the same type, so the bound
    /// statement has the same column types; its column names are the portal's
    /// (`bound_select_shape`). A statement that does not plan is
    /// described as unknown; Execute sends the engine's error.
    #[cfg(feature = "datafusion-integration")]
    async fn describe_constant_select(
        &self,
        query: &str,
        param_types: &[PgType],
    ) -> DescribedShape {
        let planned = if param_types.is_empty() {
            query.to_string()
        } else {
            match self.bind_parameters_typed(
                query,
                &vec![None; param_types.len()],
                &[],
                param_types,
                false,
            ) {
                Ok(planned) => planned,
                Err(error) => return Self::describe_bind_failure(&error, false),
            }
        };
        let identity = self.select_identity().await;
        // A statement with parameters is named from its own text (`$1` is
        // `?column?`): the planned one has a NULL or a value in each place.
        // Past the bounds there are no names and no walk
        // (`relational_pipeline::postgresql_column_names`); the planned text
        // below is then refused with 54001 by `describe_constant_select`.
        let written_names = (!param_types.is_empty())
            .then(|| super::relational_pipeline::postgresql_column_names(query))
            .flatten();
        match super::relational_pipeline::describe_constant_select(&planned, identity.as_borrowed())
            .await
        {
            Ok(mut columns) => {
                if let Some(names) = written_names.filter(|names| names.len() == columns.len()) {
                    for (column, name) in columns.iter_mut().zip(names) {
                        column.0 = name;
                    }
                }
                DescribedShape::Fields(
                    columns
                        .into_iter()
                        .map(|(name, column_type)| {
                            let pg = super::relational_pipeline::pg_type_for(&column_type);
                            (FieldDescription::new(&name, pg.clone()), pg)
                        })
                        .collect(),
                )
            }
            Err(error) => {
                tracing::debug!(
                    target: "proximadb::pgwire::describe",
                    %error,
                    "a FROM-less SELECT did not plan; Execute reports the engine's error"
                );
                DescribedShape::Unknown
            }
        }
    }

    /// The columns of a FROM-less SELECT after Bind, for a statement that has
    /// parameters: the names and types it was described with at Parse, once
    /// the bound statement is planned with those types. The names never come
    /// from the bound statement, whose columns the engine names after the
    /// values in it (`Utf8("41")`, a text parameter's own text). `Err` where the
    /// bound statement's columns are not of the types the statement was
    /// described with at Parse — the client decodes by those — and Execute is
    /// then refused. `None` leaves the Parse-time shape in place (no parameters,
    /// a shape that was unknown at Parse, or a bound statement that does not
    /// plan — Execute reports that error).
    ///
    /// Both texts are taken as the dispatcher runs them: leading comments and
    /// an enclosing pair of parentheses removed. Describe planned that form
    /// at Parse, and Execute runs it; a statement written `(SELECT $1)` is the
    /// same statement to all three.
    async fn bound_select_shape(
        &self,
        statement_query: &str,
        bound_query: &str,
        param_values: &[Option<Vec<u8>>],
        described_at_parse: &[FieldDescription],
        published: bool,
    ) -> Option<std::result::Result<(Vec<FieldDescription>, Vec<PgType>), String>> {
        let statement = dispatchable_statement(statement_query);
        if param_values.is_empty()
            || described_at_parse.is_empty()
            || (!published
                && (!super::relational_pipeline::constant_selects_are_evaluated()
                    || !super::relational_pipeline::is_constant_select(statement)))
        {
            return None;
        }
        let fields = match self
            .describe_select_shape(dispatchable_statement(bound_query), &mut [], 0)
            .await
        {
            #[cfg(feature = "native-sql-tiles")]
            DescribedShape::Published(fields) if published => fields,
            DescribedShape::Fields(fields) if !published => fields,
            _ if published => {
                return Some(Err(
                    "prepared published projection could not be revalidated".into(),
                ));
            }
            _ => return None,
        };
        let types: Vec<PgType> = fields.into_iter().map(|(_, ty)| ty).collect();
        let same_types = types.len() == described_at_parse.len()
            && types
                .iter()
                .zip(described_at_parse)
                .all(|(ty, field)| ty.oid() == field.type_oid);
        Some(if same_types {
            Ok((described_at_parse.to_vec(), types))
        } else {
            Err("cached plan must not change result type".to_string())
        })
    }

    #[cfg(feature = "datafusion-integration")]
    fn describe_bind_failure(error: &anyhow::Error, published: bool) -> DescribedShape {
        if let Some(error) = error.downcast_ref::<SqlAdmissionError>() {
            return DescribedShape::AdmissionRefused(error.sqlstate(), error.to_string());
        }
        #[cfg(feature = "native-sql-tiles")]
        if published {
            return DescribedShape::PublishedDeclined;
        }
        let _ = published;
        DescribedShape::Unknown
    }

    /// The ParameterDescription OIDs of a statement's parameters: the OID the
    /// client declared, else the type PostgreSQL deduces from the statement
    /// and the catalog types of its columns ([`super::param_inference`]). An
    /// open parameter of a statement the parser does not accept is refused
    /// (42P18), as one nothing types is.
    async fn deduce_parameter_types(
        &self,
        query: &str,
        declared: &[i32],
    ) -> std::result::Result<Vec<i32>, super::param_inference::InferenceError> {
        use super::param_inference::{ColumnTypes, plan, resolve, unreferenced_open_slot};
        if crate::network::postgres::pgvector_params::highest_parameter_index(query).is_none() {
            // No parameter to deduce: a slot the client declared open has
            // nothing to type it, and PostgreSQL refuses it (42P18) rather
            // than report OID 0.
            if let Some(error) = unreferenced_open_slot(declared) {
                return Err(error);
            }
            return Ok(declared.to_vec());
        }
        let Some(plan) = plan(query) else {
            // Nothing deduces an open slot of a statement the parser does
            // not read: it is refused (42P18) rather than guessed as text.
            return super::param_inference::without_plan(query, declared);
        };
        let tenant = self.pgwire_resolve_read_tenant().await;
        let tenant = (!tenant.is_empty()).then_some(tenant.as_str());
        let mut columns = ColumnTypes::default();
        if let Some(dml_service) = self.dml_service.clone() {
            for table in &plan.tables {
                let typed = dml_service
                    .describe_select_columns(table, &[], tenant)
                    .await
                    .map(|list| {
                        list.iter()
                            .map(|column| {
                                (
                                    column.name.clone(),
                                    super::relational_pipeline::pg_type_for(&column.data_type)
                                        .oid(),
                                )
                            })
                            .collect::<Vec<_>>()
                    });
                if let Ok(typed) = typed {
                    columns.add_table(table, typed);
                }
            }
        }
        resolve(&plan, declared, &columns)
    }

    /// Handle Parse message (extended query)
    async fn handle_parse(&mut self, body: &[u8]) -> Result<()> {
        let mut cursor = Cursor::new(body);

        // Read statement name
        let name = self.read_cstring(&mut cursor)?;
        // PostgreSQL (`DropUnnamedStmt`): replacing the unnamed statement drops
        // any previous unnamed statement up front, so a refused Parse never
        // leaves a stale unnamed statement around to be bound after Sync.
        if name.is_empty() {
            self.prepared_statements.remove("");
        }

        // Read query string
        let query = self.read_cstring(&mut cursor)?;

        // Read parameter types count (unsigned 16-bit, bounds-checked against
        // remaining message bytes so 32768..=65535 never sign-extend into a
        // capacity-overflow panic and truncated messages fail cleanly).
        let param_count = match cursor.try_get_u16() {
            Ok(count) if cursor.remaining() >= usize::from(count) * 4 => usize::from(count),
            _ => {
                return self
                    .send_error("ERROR", "08P01", "invalid parameter type count in Parse")
                    .await;
            }
        };
        let mut declared = Vec::with_capacity(param_count);

        for _ in 0..param_count {
            let oid = cursor.get_i32();
            declared.push(oid);
        }

        // Lex and count statements: tokenizer errors (unterminated string,
        // comment, or dollar-quote) fail Parse with 42601, and more than one
        // non-empty statement fails with PostgreSQL's 42601.
        match Self::statement_count(&query) {
            Err(error) => {
                self.send_error("ERROR", error.sqlstate(), &error.to_string())
                    .await?;
                return Ok(());
            }
            Ok(count) if count > 1 => {
                self.send_error(
                    "ERROR",
                    "42601",
                    "cannot insert multiple commands into a prepared statement",
                )
                .await?;
                return Ok(());
            }
            Ok(_) => {}
        }

        // A Bind message carries its parameter count in sixteen bits: a
        // statement naming more can never be bound, and each one was given a
        // type here, one allocation per index.
        if crate::network::postgres::pgvector_params::highest_parameter_index(&query)
            .is_some_and(|highest| highest > MAX_PARAMETERS)
        {
            self.send_error(
                "ERROR",
                "54000",
                &format!("number of parameters must be between 0 and {MAX_PARAMETERS}"),
            )
            .await?;
            return Ok(());
        }

        // A SELECT without FROM past the bounds is refused here, as PostgreSQL
        // refuses a statement deeper than its stack allows at Parse (54001),
        // and the rest of this transaction block is skipped until Sync:
        // nothing below reads it — not the shape, not the translator — and no
        // portal is ever bound from it. Before this, Describe planned a
        // statement with parameters from its own text first, with a walk that
        // recursed once per operand.
        if let Some(message) = super::relational_pipeline::from_less_select_is_too_complex(&query) {
            return self.send_relational_error(&message).await;
        }

        // A parameter the client left open (no OID, or OID 0) is typed as
        // PostgreSQL types it: from a cast on it, the expression it is
        // compared or combined with, the column an INSERT writes into
        // (`param_inference`). The OID is what asyncpg and pgx encode by, and
        // what Bind decodes a binary value by. What nothing types, PostgreSQL
        // refuses at Parse, and so does the server.
        let mut param_oids = match self.deduce_parameter_types(&query, &declared).await {
            Ok(oids) => oids,
            Err(error) => {
                return self
                    .send_error_fields(
                        "ERROR",
                        error.sqlstate(),
                        &error.message(),
                        error.detail().as_deref(),
                        error.hint(),
                    )
                    .await;
            }
        };
        let mut param_types: Vec<PgType> = param_oids
            .iter()
            .map(|oid| PgType::from_oid(*oid))
            .collect();
        let types_at_parse = param_types.clone();
        let no_result = super::param_inference::returns_rows(&query) == Some(false);
        // TD-PGEXT-1: resolve the result shape once, here, for EVERY client —
        // Describe(statement/portal) echoes it and Execute encodes binary
        // cells with these types.
        let (parsed_fields, parsed_field_types, describe_error, published) = match self
            .describe_select_shape(&query, &mut param_types, param_count)
            .await
        {
            #[cfg(feature = "native-sql-tiles")]
            DescribedShape::Indeterminate(message) => {
                return self.send_error("ERROR", "42P18", &message).await;
            }
            #[cfg(feature = "native-sql-tiles")]
            DescribedShape::PublishedDeclined => {
                return self
                    .send_error(
                        "ERROR",
                        "0A000",
                        "unsupported published statement or parameter type",
                    )
                    .await;
            }
            #[cfg(feature = "native-sql-tiles")]
            DescribedShape::Published(fields) => {
                let (fields, types): (Vec<_>, Vec<_>) = fields.into_iter().unzip();
                (fields, types, None, true)
            }
            DescribedShape::Fields(fields) => {
                let (fields, types): (Vec<_>, Vec<_>) = fields.into_iter().unzip();
                (fields, types, None, false)
            }
            DescribedShape::AdmissionRefused(code, message) => {
                return self.send_error("ERROR", code, &message).await;
            }
            DescribedShape::Unknown => (Vec::new(), Vec::new(), None, false),
            DescribedShape::Declined(error) => (Vec::new(), Vec::new(), Some(error), false),
        };
        // A parameter the shape re-typed is decoded by that type at Bind, so
        // it is the OID ParameterDescription reports.
        reported_oids_follow_rewritten_types(&mut param_oids, &types_at_parse, &param_types);

        // Translate and store prepared statement
        match self.translator.translate(&query) {
            Ok(translated) => {
                self.prepared_statements.insert(
                    name.clone(),
                    PreparedStatement {
                        query: query.clone(),
                        translated,
                        param_types,
                        param_oids,
                        no_result,
                        published,
                        fields: parsed_fields,
                        field_types: parsed_field_types,
                        describe_error,
                    },
                );

                // Send parse complete
                self.send_parse_complete().await?;
            }
            Err(e) => {
                // A typed violation (a WHERE whose constant arithmetic
                // overflows or divides by zero: 22003 / 22012) keeps its
                // PostgreSQL class; anything else here is a syntax error.
                let code = dml_error_sqlstate(&e, "42601");
                let message = if code == "42601" {
                    format!("Parse error: {e}")
                } else {
                    e.to_string()
                };
                self.send_error("ERROR", code, &message).await?;
            }
        }

        Ok(())
    }

    /// Handle Bind message - binds parameters to a prepared statement, creating a portal
    async fn handle_bind(&mut self, body: &[u8]) -> Result<()> {
        let mut cursor = Cursor::new(body);

        // Read portal name (destination)
        let portal_name = self.read_cstring(&mut cursor)?;

        // Read statement name (source prepared statement)
        let statement_name = self.read_cstring(&mut cursor)?;

        // Read parameter format codes (unsigned 16-bit, bounds-checked).
        // Per the PG protocol: 0 codes → all params are text; 1 code → it
        // applies to every param; N codes → one per param.
        let format_code_count = match cursor.try_get_u16() {
            Ok(count) if cursor.remaining() >= usize::from(count) * 2 => usize::from(count),
            _ => {
                return self
                    .send_error("ERROR", "08P01", "invalid parameter format codes in Bind")
                    .await;
            }
        };
        let mut format_codes: Vec<i16> = Vec::with_capacity(format_code_count);
        for _ in 0..format_code_count {
            format_codes.push(cursor.get_i16());
        }

        // Read parameter values count (unsigned 16-bit, bounds-checked against
        // at least one 4-byte length prefix per parameter).
        let param_count = match cursor.try_get_u16() {
            Ok(count) if cursor.remaining() >= usize::from(count) * 4 => usize::from(count),
            _ => {
                return self
                    .send_error("ERROR", "08P01", "invalid parameter value count in Bind")
                    .await;
            }
        };
        let mut param_values: Vec<Option<Vec<u8>>> = Vec::with_capacity(param_count);

        for _ in 0..param_count {
            let Ok(value_len) = cursor.try_get_i32() else {
                return self
                    .send_error("ERROR", "08P01", "truncated parameter length in Bind")
                    .await;
            };
            if value_len == -1 {
                // NULL value
                param_values.push(None);
            } else if value_len < -1 || cursor.remaining() < value_len as usize {
                return self
                    .send_error("ERROR", "08P01", "invalid parameter value length in Bind")
                    .await;
            } else {
                let mut value = vec![0u8; value_len as usize];
                cursor.copy_to_slice(&mut value);
                param_values.push(Some(value));
            }
        }

        // Read result format codes (TD-PGEXT-1: no longer ignored — the
        // DataRow writers encode binary cells per these codes).
        // Bounds-checked: an oversized count is a protocol error, never a
        // capacity-overflow or short-read panic.
        let result_format_codes: Vec<i16> = match cursor.try_get_u16() {
            Ok(count) if cursor.remaining() >= usize::from(count) * 2 => {
                (0..count).map(|_| cursor.get_i16()).collect()
            }
            _ => {
                return self
                    .send_error("ERROR", "08P01", "invalid result format codes in Bind")
                    .await;
            }
        };

        // Get the prepared statement data (extract to avoid borrow conflicts)
        let stmt_data = self.prepared_statements.get(&statement_name).map(|s| {
            (
                s.query.clone(),
                s.translated.clone(),
                s.param_types.clone(),
                s.no_result,
                s.published,
                (
                    s.fields.clone(),
                    s.field_types.clone(),
                    s.describe_error.clone(),
                ),
            )
        });

        let (
            stmt_query,
            stmt_translated,
            stmt_param_types,
            stmt_no_result,
            published,
            (stmt_fields, stmt_field_types, stmt_describe_error),
        ) = match stmt_data {
            Some(data) => data,
            // PostgreSQL: 26000, for the unnamed statement too. A BindComplete
            // for a statement that was never parsed answered nothing and left
            // no portal.
            None => {
                return self
                    .send_error(
                        "ERROR",
                        "26000",
                        &format!("prepared statement \"{}\" does not exist", statement_name),
                    )
                    .await;
            }
        };

        if let Err((code, reason)) = bind_shape::validate(
            stmt_param_types.len(),
            param_count,
            &format_codes,
            cursor.remaining(),
        ) {
            return self.send_error("ERROR", code, reason).await;
        }
        let param_formats = match format_codes.as_slice() {
            [] => vec![0; param_count],
            [code] => vec![*code; param_count],
            _ => format_codes,
        };

        // PostgreSQL reads a text-format parameter in the client encoding,
        // UTF8, at Bind: a NUL byte or bytes that are not UTF-8 are 22021
        // there, before the statement sees the value. Read lossily, a NUL went
        // into a statement's text and, through the column name the engine
        // derived from the value, into a RowDescription, whose names are NUL-
        // terminated.
        // Binary TEXT and VARCHAR use the same encoding as text-format values.
        for (i, (value, format)) in param_values.iter().zip(&param_formats).enumerate() {
            let Some(bytes) = value else { continue };
            if *format == 1
                && let Err((code, reason)) =
                    bind_shape::binary_width(&stmt_param_types[i], bytes.len())
            {
                return self.send_error("ERROR", code, reason).await;
            }
            if *format != 0
                && !matches!(
                    stmt_param_types.get(i),
                    Some(PgType::Text | PgType::Varchar)
                )
            {
                continue;
            }
            let bad = match std::str::from_utf8(bytes) {
                // A NUL byte is reported before any input function reads the
                // text: PostgreSQL converts the parameter to the server
                // encoding first (`pq_getmsgstring`), so `2.5\0` for an int8
                // parameter is 22021, never the input function's 22P02.
                Ok(text) if text.bytes().any(|byte| byte == 0) => {
                    text.bytes().position(|byte| byte == 0)
                }
                // An integer-typed parameter's text is read by the parameter's
                // input function (`int2in`/`int4in`/`int8in`) as PostgreSQL
                // does — at Bind, whatever statement carries it: a value
                // outside the width is 22003, text that is not an integer
                // ("2.5" into an int4 parameter) is 22P02, never a silent
                // fraction.
                Ok(text)
                    if *format == 0
                        && matches!(
                            stmt_param_types.get(i),
                            Some(ty) if bind_shape::integer_param_type(ty)
                        ) =>
                {
                    if let Some((code, reason)) =
                        bind_shape::integer_param_error(&stmt_param_types[i], text)
                    {
                        let reason: String = reason;
                        return self.send_error("ERROR", &code, &reason).await;
                    }
                    None
                }
                Ok(text)
                    if *format == 0
                        && published
                        && bind_shape::integer_overflow(&stmt_param_types[i], text) =>
                {
                    return self
                        .send_error(
                            "ERROR",
                            "22003",
                            &format!("integer out of range for parameter ${}", i + 1),
                        )
                        .await;
                }
                Ok(text)
                    if *format == 0
                        && published
                        && stmt_param_types[i] == PgType::Numeric
                        && !text.contains('\0') =>
                {
                    if let Err(reason) = proximadb_pgwire_translator::numeric::precision_scale(text)
                    {
                        return self
                            .send_error(
                                "ERROR",
                                "22P02",
                                &format!(
                                    "invalid numeric input for parameter ${}: {reason}",
                                    i + 1
                                ),
                            )
                            .await;
                    }
                    None
                }
                Ok(_) => None,
                Err(error) => Some(error.valid_up_to()),
            };
            if let Some(at) = bad {
                return self
                    .send_error(
                        "ERROR",
                        "22021",
                        &format!(
                            "invalid byte sequence for encoding \"UTF8\": 0x{:02x}",
                            bytes[at]
                        ),
                    )
                    .await;
            }
        }

        // TD-PGEXT-1: only text (0) and binary (1) exist, and the count must be
        // 0, 1 or one per result column (validated below once the statement's
        // shape is known).
        if result_format_codes
            .iter()
            .any(|code| !matches!(code, 0 | 1))
        {
            return self
                .send_error(
                    "ERROR",
                    "22023",
                    "result format code must be 0 (text) or 1 (binary)",
                )
                .await;
        }

        // Bind parameters to the query (format- and type-aware). A FROM-less
        // SELECT binds them as literals of their types.
        let constant_select = super::relational_pipeline::constant_selects_are_evaluated()
            && super::relational_pipeline::is_constant_select(dispatchable_statement(&stmt_query));
        let bound = if constant_select || published {
            self.bind_parameters_typed(
                &stmt_query,
                &param_values,
                &param_formats,
                &stmt_param_types,
                published,
            )
        } else {
            self.bind_parameters(
                &stmt_query,
                &param_values,
                &param_formats,
                &stmt_param_types,
            )
        };
        let bound_query = match bound {
            Ok(q) => q,
            Err(e) => {
                let code = if e.is::<InvalidIntegerText>() {
                    "22P02"
                } else {
                    e.downcast_ref::<SqlAdmissionError>()
                        .map_or("22P03", SqlAdmissionError::sqlstate)
                };
                return self.send_error("ERROR", code, &e.to_string()).await;
            }
        };

        // A FROM-less SELECT with parameters was planned at Parse with every
        // parameter NULL. Describe(portal) and the binary cell encoding follow
        // the bound statement: its columns are what Execute emits.
        let (stmt_fields, stmt_field_types, execute_refusal, names_from_text) = match self
            .bound_select_shape(
                &stmt_query,
                &bound_query,
                &param_values,
                &stmt_fields,
                published,
            )
            .await
        {
            Some(Ok((fields, types))) => (fields, types, None, true),
            // The bound statement's columns are not of the types the statement
            // was described with. The client decodes by those, so Execute is
            // refused, as PostgreSQL refuses a plan that changed its result
            // type, rather than sending cells it would read as other values.
            Some(Err(refusal)) => (stmt_fields, stmt_field_types, Some(refusal), false),
            None => (stmt_fields, stmt_field_types, None, false),
        };

        // Create portal
        // TD-PGEXT-1: keep the Bind result-format codes (per column) and the
        // statement's described types so Execute can encode binary cells.
        let column_count = stmt_fields.len();
        if column_count > 0
            && result_format_codes.len() > 1
            && result_format_codes.len() != column_count
        {
            return self
                .send_error(
                    "ERROR",
                    "08P01",
                    &format!(
                        "bind message has {} result formats but query has {} columns",
                        result_format_codes.len(),
                        column_count
                    ),
                )
                .await;
        }
        let result_formats: Vec<i16> = if column_count == 0 {
            // Shape unknown at Parse: keep the pre-TD-PGEXT-1 behavior (text).
            Vec::new()
        } else {
            (0..column_count)
                .map(|i| match result_format_codes.len() {
                    0 => 0,
                    1 => result_format_codes[0],
                    _ => result_format_codes.get(i).copied().unwrap_or(0),
                })
                .collect()
        };
        let result_fields: Vec<FieldDescription> = stmt_fields
            .into_iter()
            .zip(result_formats.iter().copied().chain(std::iter::repeat(0)))
            .map(|(mut field, format)| {
                field.format_code = format;
                field
            })
            .collect();
        let portal = Portal {
            origin: if published {
                PgQueryOrigin::PublishedBind
            } else if !param_values.is_empty() {
                PgQueryOrigin::OrdinaryParameters
            } else {
                PgQueryOrigin::Client
            },
            result_formats,
            result_types: stmt_field_types,
            result_fields,
            describe_error: stmt_describe_error,
            no_result: stmt_no_result,
            execute_refusal,
            names_from_text,
            statement_name: statement_name.clone(),
            bound_query,
            translated: stmt_translated,
            param_values,
            max_rows: 0,
            execution_state: None,
        };

        self.portals.insert(portal_name, portal);
        self.send_bind_complete().await
    }

    /// Bind parameter values into a query by substituting `$N` placeholders.
    ///
    /// Fixes two long-standing bugs in the old ordered `str::replace` approach:
    /// (1) replacing `$1` before `$10` corrupted every placeholder ≥ 10 (and any
    /// injected value that happened to contain a later `$N`); (2) every parameter
    /// was decoded as UTF-8 text, silently mangling **binary-format** params
    /// (int/float/vector sent with format code 1). Substitution is now a single
    /// left-to-right pass ([`substitute_placeholders`]) and binary params are
    /// decoded per their type ([`decode_binary_param`]) before rendering.
    ///
    /// `param_formats[i]` is the wire format code for parameter i (0 = text,
    /// 1 = binary); `param_types[i]` is its type (from Parse / inferred).
    fn bind_parameters(
        &self,
        query: &str,
        param_values: &[Option<Vec<u8>>],
        param_formats: &[i16],
        param_types: &[PgType],
    ) -> Result<String> {
        let mut rendered = self.render_parameters(param_values, param_formats, param_types)?;
        let row_counts = row_counts_rounded(query, &mut rendered, param_types)?;
        // A boolean or number whose text is its literal is written as that
        // literal: the write path reads `'true'` as a string, not a boolean.
        let plain: Vec<bool> = rendered
            .iter()
            .zip(param_types)
            .map(|(value, ty)| matches!(value, Some(text) if plain_literal(ty, text)))
            .collect();
        // A float-typed number parameter is written as a literal of its type
        // (`CAST('2.5' AS DOUBLE PRECISION)`), so the statement keeps what a
        // driver declared: a float rounds half to even into an integer column
        // and is rendered by its float output function into TEXT (a bare
        // `2.5` is NUMERIC, half away, digits kept). Integer-typed parameters
        // stay bare (Bind validated them), and a row count stays bare too —
        // save an int2 / int8 parameter where its declared width decides the
        // answer: under a unary or an arithmetic operator, or a cast, a bare
        // token would read as int4 (`$1 + 1` with $1 = 2147483647 bigint is
        // 2147483648, not an int4 overflow; `$1 + $1` with $1 = 32767 smallint
        // is smallint out of range; `$1::bigint + 1` with $1 = the bigint
        // minimum is not `- (9223372036854775808::bigint)`).
        let width_sensitive = if param_types
            .iter()
            .any(|ty| matches!(ty, PgType::Int2 | PgType::Int8))
        {
            super::param_inference::width_sensitive_locations(query)
        } else {
            Vec::new()
        };
        let casts: Vec<Option<&'static str>> = (0..rendered.len())
            .map(|index| {
                if row_counts.contains(&(index + 1)) || !plain[index] {
                    return None;
                }
                typed_literal_cast(&param_types[index])
            })
            .collect();
        Ok(substitute_placeholders_with(
            query,
            &rendered,
            &casts,
            &plain,
            param_types,
            &width_sensitive,
        )?)
    }

    /// [`Self::bind_parameters`] for a FROM-less SELECT: each parameter is a
    /// literal of its type (`CAST('41' AS INTEGER)`), and a NULL one `CAST(NULL AS
    /// INTEGER)`. The statement is planned at Parse with its parameters NULL of
    /// their types; bound the same way, the two plans have one type per column,
    /// and a client that decodes by the types Describe(statement) reported
    /// reads what Execute sent. Bound as bare text literals, the plans parted
    /// wherever a type follows a value: `SELECT $1 UNION ALL SELECT $2::BIGINT`
    /// with two int8 parameters was described `bigint` and sent as text.
    /// A parameter whose type the engine has none for stays a text literal.
    fn bind_parameters_typed(
        &self,
        query: &str,
        param_values: &[Option<Vec<u8>>],
        param_formats: &[i16],
        param_types: &[PgType],
        published: bool,
    ) -> Result<String> {
        let mut rendered = self.render_parameters(param_values, param_formats, param_types)?;
        let rounded = row_counts_rounded(query, &mut rendered, param_types)?;
        let mut exact = Vec::with_capacity(rendered.len());
        for (ty, value) in param_types.iter().zip(&rendered) {
            exact.push(if *ty == PgType::Numeric {
                let (precision, scale) = match value {
                    Some(v) => proximadb_pgwire_translator::numeric::precision_scale(v)
                        .map_err(anyhow::Error::msg)?,
                    None => (38, 0),
                };
                Some(format!("DECIMAL({precision},{scale})"))
            } else {
                None
            });
        }
        let casts = param_types
            .iter()
            .zip(&exact)
            .enumerate()
            .map(|(index, (ty, decimal))| {
                if rounded.contains(&(index + 1)) {
                    Some("BIGINT")
                } else if published && *ty == PgType::Varchar {
                    Some("VARCHAR")
                } else {
                    decimal.as_deref().or_else(|| Self::sql_type_of(ty))
                }
            })
            .collect::<Vec<_>>();
        Ok(substitute_placeholders(query, &rendered, &casts)?)
    }

    /// The SQL type the engine has for a parameter of this PostgreSQL type.
    /// `None` where it has none.
    fn sql_type_of(ty: &PgType) -> Option<&'static str> {
        match ty {
            PgType::Bool => Some("BOOLEAN"),
            PgType::Int2 => Some("SMALLINT"),
            PgType::Int4 => Some("INTEGER"),
            PgType::Int8 => Some("BIGINT"),
            PgType::Float4 => Some("REAL"),
            PgType::Float8 => Some("DOUBLE PRECISION"),
            PgType::Numeric => None, // parameter-specific precision and scale
            PgType::Text | PgType::Varchar | PgType::Unknown => Some("TEXT"),
            PgType::Date => Some("DATE"),
            PgType::Timestamp => Some("TIMESTAMP"),
            PgType::Timestamptz => Some("TIMESTAMPTZ"),
            PgType::Bytea
            | PgType::Json
            | PgType::Jsonb
            | PgType::Uuid
            | PgType::Array(_)
            | PgType::Vector => None,
        }
    }

    fn render_parameters(
        &self,
        param_values: &[Option<Vec<u8>>],
        param_formats: &[i16],
        param_types: &[PgType],
    ) -> Result<Vec<Option<String>>> {
        let mut rendered: Vec<Option<String>> = Vec::with_capacity(param_values.len());
        for (i, value) in param_values.iter().enumerate() {
            match value {
                None => rendered.push(None),
                Some(bytes) => {
                    let is_binary = param_formats.get(i).copied().unwrap_or(0) == 1;
                    let text = if is_binary {
                        let ty = param_types.get(i).cloned().unwrap_or(PgType::Unknown);
                        decode_binary_param(bytes, &ty).map_err(|e| {
                            anyhow::anyhow!("parameter ${} binary decode failed: {}", i + 1, e)
                        })?
                    } else {
                        String::from_utf8_lossy(bytes).into_owned()
                    };
                    // A boolean arrives as `true`, `t`, `1`, … ; the bare
                    // literal is `true` or `false`.
                    let text = match param_types.get(i) {
                        Some(PgType::Bool) => boolean_literal(&text).map_or(text, str::to_string),
                        _ => text,
                    };
                    // An integer parameter is written as the integer its input
                    // function read (validated at Bind): the canonical decimal
                    // of `007`, `+7`, `1_000`, `0x1F` or ` 7 `, the text
                    // PostgreSQL's output function gives the value it stored.
                    let text = match param_types.get(i) {
                        Some(PgType::Int2 | PgType::Int4 | PgType::Int8) => {
                            match crate::services::dml::pg_integer_input(&text) {
                                crate::services::dml::IntegerInput::Value(value) => {
                                    value.to_string()
                                }
                                _ => text,
                            }
                        }
                        _ => text,
                    };
                    rendered.push(Some(text));
                }
            }
        }
        Ok(rendered)
    }

    /// Handle Execute message - executes a portal
    async fn handle_execute(&mut self, body: &[u8]) -> Result<()> {
        let mut cursor = Cursor::new(body);

        // Read portal name
        let portal_name = self.read_cstring(&mut cursor)?;

        // Read max rows (0 = unlimited).
        let Ok(max_rows) = cursor.try_get_i32() else {
            return self
                .send_error("ERROR", "08P01", "truncated Execute message")
                .await;
        };

        // Get the portal
        let (portal_bound_query, execute_refusal, origin) = match self.portals.get(&portal_name) {
            Some(p) => {
                // TD-PGEXT-1: activate this portal's result formats for the
                // DataRow writers (binary cells for binary-requesting drivers).
                self.active_result_formats = p.result_formats.clone();
                self.active_result_types = p.result_types.clone();
                self.active_described_fields = p.result_fields.clone();
                self.active_names_from_text = p.names_from_text;
                // Execute dispatches on trimmed text, as the simple protocol
                // does (`split_sql_statements_checked`): a leading newline must not
                // turn a described SELECT into a no-row "OK".
                (
                    p.bound_query.trim().to_string(),
                    p.execute_refusal.clone(),
                    p.origin,
                )
            }
            // PostgreSQL: 34000, for the unnamed portal too. An Execute for a
            // portal that was never bound answered `SELECT 0`.
            None => {
                return self
                    .send_error(
                        "ERROR",
                        "34000",
                        &format!("portal \"{}\" does not exist", portal_name),
                    )
                    .await;
            }
        };

        // Failed-transaction gate FIRST (before any Bind-time execute_refusal):
        // in an aborted transaction, only COMMIT / ROLLBACK may proceed; every
        // other portal answers 25P02 rather than 0A000.
        if self.transaction_state_is_failed().await
            && !ends_failed_transaction(&classify_transaction_statement(dispatchable_statement(
                &portal_bound_query,
            )))
        {
            self.active_result_formats.clear();
            self.active_result_types.clear();
            self.active_described_fields.clear();
            self.active_names_from_text = false;
            return self
                .send_error(
                    "ERROR",
                    "25P02",
                    "current transaction is aborted, commands ignored until end of transaction block",
                )
                .await;
        }
        // ADR-018 amendment 2026-12-15: outside an explicit transaction, the
        // Executes between two Sync messages are one implicit unit — a write
        // stages (the connection reads it; a later failure undoes it) and the
        // unit commits at Sync. Open lazily: a unit with no write costs nothing.
        if !self.transaction_in_progress().await {
            self.implicit_open = true;
        }

        if let Some(message) = execute_refusal {
            self.active_result_formats.clear();
            self.active_result_types.clear();
            self.active_described_fields.clear();
            self.active_names_from_text = false;
            self.send_error("ERROR", "0A000", &message).await?;
            self.transaction_fail_if_active().await;
            return Ok(());
        }

        // Execute the bound query
        debug!(
            "Executing portal '{}' with query: {}",
            portal_name, portal_bound_query
        );

        // Use the same query execution path as simple query, but suppress the
        // RowDescription it emits: the extended protocol already reported the
        // result columns at Describe(statement) time, so a second descriptor
        // here is a duplicate the client rejects (TD-102).
        self.suppress_row_description = true;
        let result = self
            .execute_portal_query(&portal_name, &portal_bound_query, max_rows, origin)
            .await;
        self.suppress_row_description = false;
        self.active_result_formats.clear();
        self.active_result_types.clear();
        self.active_described_fields.clear();
        self.active_names_from_text = false;
        match result {
            Ok(()) => Ok(()),
            Err(error) if error.downcast_ref::<DescribeMismatch>().is_some() => {
                self.send_error("ERROR", "0A000", &error.to_string())
                    .await?;
                self.transaction_fail_if_active().await;
                Ok(())
            }
            // A FATAL (atomic commit outcome unknown) was already sent: end the
            // connection, exactly as the simple-query path does.
            Err(error) if error.downcast_ref::<AtomicCommitFatal>().is_some() => Err(error),
            // Any other execution error is a SQL error, not a reason to drop the
            // socket (TD-PGEXT-1 review: the extended path closed the
            // connection on every Execute-time error; the simple path has
            // always answered XX000 and kept it open).
            Err(error) => {
                let message = format!("execution failed: {error}");
                self.send_error("ERROR", execution_error_sqlstate(&error), &message)
                    .await?;
                self.transaction_fail_if_active().await;
                Ok(())
            }
        }
    }

    async fn execute_portal_query(
        &mut self,
        portal_name: &str,
        query: &str,
        max_rows: i32,
        origin: PgQueryOrigin,
    ) -> Result<()> {
        // Hardening: the fast paths below bypass execute_query_with_controls,
        // so enforce the failed-transaction gate here too — a Failed txn must
        // never serve rows or accept BEGIN / SET TRANSACTION regardless of
        // shape (25P02, same as the simple and batch paths).
        // Only COMMIT and ROLLBACK (even with leading comments such as
        // `/* cleanup */ ROLLBACK`) may pass to end the failed transaction.
        if self.transaction_state_is_failed().await
            && !ends_failed_transaction(&classify_transaction_statement(dispatchable_statement(
                query,
            )))
        {
            return self
                .send_error(
                    "ERROR",
                    "25P02",
                    "current transaction is aborted, commands ignored until end of transaction block",
                )
                .await;
        }
        // TD-PGPORTAL-1: ANY Execute against a portal with materialized state
        // pages or DRAINS it — including max_rows == 0, which PostgreSQL
        // defines as "no limit" (drain the remainder + CommandComplete). The
        // old placement inside `max_rows > 0` made that round fall through to
        // a full RE-RUN of the query and serve every row again as duplicates.
        if self
            .portals
            .get(portal_name)
            .is_some_and(|p| p.execution_state.is_some())
        {
            return self
                .emit_portal_page(portal_name, max_rows.max(0) as usize)
                .await;
        }

        // E0 rate limiting (TD-PGPORTAL-1 follow-up, review round 2): EVERY
        // Execute that runs a query pays exactly one token — budgeted
        // (max_rows > 0: either fast path) AND unbudgeted (max_rows == 0: the
        // fall-through, the DEFAULT shape for tokio-postgres/asyncpg/libpq —
        // which would otherwise be the one unmetered query path left). Page
        // EMISSION on later rounds (the hoisted drain above) is not metered:
        // the query already paid when it ran.
        if self.check_pgwire_rate_limit().await? {
            return Ok(());
        }

        if max_rows > 0 {
            // E0 span governance (TD-PGPORTAL-1 follow-up): both fast paths
            // return before `execute_query_with_controls`, so they run inside
            // the SAME request-id + per-query io_trace scope the general path
            // provides (around the query execution — materialization + the
            // first page emit). The fall-through carries its own scope.
            let (tenant, tenant_stable_id) = self.pgwire_resolve_read_tenant_identity().await;
            let request_id = crate::network::middleware::request_id::RequestId::generate();
            let outcome = proximadb_api::rest::errors::REQUEST_ID
                .scope(
                    request_id.0,
                    crate::observability::io_trace::instrument_with_stable_tenant(
                        Some(tenant),
                        tenant_stable_id,
                        "pgwire.portal_query",
                        self.execute_portal_fast_paths(portal_name, query, max_rows),
                    ),
                )
                .await?;
            if matches!(outcome, PortalFastPathOutcome::Handled) {
                return Ok(());
            }
        }

        self.execute_query_with_controls(
            query,
            Self::execution_controls_for_execute_max_rows(max_rows),
            origin,
            None,
        )
        .await
    }

    /// TD-PGPORTAL-1 + E0 follow-up: the two portal fast paths (relational
    /// pipeline; legacy single-table reader), run under the caller's
    /// governance scope. `Handled` = the Execute was fully served; `Declined`
    /// = neither fast path claims this shape and the caller falls through to
    /// `execute_query_with_controls` (which carries its own governance).
    async fn execute_portal_fast_paths(
        &mut self,
        portal_name: &str,
        query: &str,
        max_rows: i32,
    ) -> Result<PortalFastPathOutcome> {
        let query = dispatchable_statement(query);
        let Some(screened) = Self::screened(query) else {
            return Ok(PortalFastPathOutcome::Declined);
        };
        let upper = screened.trim().to_uppercase();
        if starts_as_select_or_with(&upper) && LegacySelect::has_only_source(query, &upper) {
            self.send_error("ERROR", "0A000", "FROM ONLY requires inheritance support")
                .await?;
            return Ok(PortalFastPathOutcome::Handled);
        }
        // A one-value query drivers send (`SELECT version()`,
        // `current_schema()`, `pg_settings`, …) is the dispatcher's to answer,
        // before any executor. The pipeline takes FROM-less SELECTs now, so
        // without this gate it evaluated them instead, with another column
        // than Describe reported: `version()` where Describe said `version`.
        if starts_as_select_or_with(&upper)
            && !Self::is_pre_dispatch_special(query, &screened, &upper, false)
            && let Some(result) = {
                let cancellation_flag = self.session.read().await.cancellation_flag.clone();
                cancellation_flag.store(false, Ordering::Relaxed);
                self.try_run_relational_select_pipeline(
                    query,
                    ExecutionControls {
                        prepared_statement: true,
                        cancellation_flag: Some(cancellation_flag),
                        ..Default::default()
                    },
                )
                .await
            }
        {
            let (result, projection) = match result {
                Ok(result) => result,
                Err(msg) => {
                    self.send_relational_error(&msg).await?;
                    return Ok(PortalFastPathOutcome::Handled);
                }
            };
            // This route never sends a RowDescription, so check the shape
            // against Describe here (TD-PGEXT-1).
            let fields = projection.fields(&result.schema);
            if let Some(mismatch) = self.described_shape_mismatch(&fields) {
                return Err(anyhow::Error::new(DescribeMismatch(mismatch)));
            }
            if let Some(portal) = self.portals.get_mut(portal_name) {
                portal.execution_state = Some(PortalExecutionState {
                    result,
                    next_row: 0,
                });
            }
            self.emit_portal_page(portal_name, max_rows as usize)
                .await?;
            return Ok(PortalFastPathOutcome::Handled);
        }

        // TD-PGPORTAL-1: the LEGACY single-table reader materializes into
        // the portal too and pages with PortalSuspended — mirroring the
        // dispatch `execute_query` uses (legacy_table_from_query +
        // detect_select_store_type), restricted to the Relational/Event
        // stores this reader serves. Before, this shape fell through to
        // `execute_query_with_controls`, which streamed EVERY row plus
        // CommandComplete regardless of the Execute budget and re-ran the
        // query on the next Execute.
        if upper.starts_with("SELECT")
            // Classification PARITY with the pre-dispatch gates the
            // fall-through used to run (TD-PGPORTAL-1 review round 1,
            // finding 2): special cases and catalog introspection keep
            // their own handlers; unsupported FROM shapes keep the
            // actionable 0A000 instead of a misparsed-table XX000.
            && !Self::is_pre_dispatch_special(query, &screened, &upper, false)
            // A FROM-less SELECT that names a relation is an error at Execute
            // (TD-PGEXT-1): this reader must not find its table in a comment.
            && !Self::from_less_select_is_refused(query)
            && let Ok(Some(table_name)) = Self::legacy_table_from_query(query)
            && matches!(
                self.detect_select_store_type(&table_name, &upper),
                DataModel::Relational | DataModel::Event
            )
        {
            // Edge-config parity (review finding 4): no DML service is a
            // silent empty result everywhere else on this surface.
            if self.dml_service.is_none() {
                self.send_command_complete("SELECT 0").await?;
                return Ok(PortalFastPathOutcome::Handled);
            }
            // Cancellation parity (review finding 3): arm the flag for the
            // fetch and honor it before serving pages. (The rate limiter and
            // io_trace span are the CALLER's governance wrapper — both fast
            // paths run inside it.)
            let cancellation_flag = self.session.read().await.cancellation_flag.clone();
            cancellation_flag.store(false, Ordering::Relaxed);
            let outcome = match self
                .legacy_relational_select_result(query, &table_name)
                .await
            {
                Ok((fields, result)) => {
                    if cancellation_flag.load(Ordering::Relaxed) {
                        self.send_error(
                            "ERROR",
                            "57014",
                            "canceling statement due to user request",
                        )
                        .await?;
                        return Ok(PortalFastPathOutcome::Handled);
                    }
                    // This route never sends a RowDescription, so check the
                    // shape against Describe here (TD-PGEXT-1), same as the
                    // pipeline branch above.
                    if let Some(mismatch) = self.described_shape_mismatch(&fields) {
                        return Err(anyhow::Error::new(DescribeMismatch(mismatch)));
                    }
                    // ColumnInfo types come from the catalog-resolved
                    // selected columns; the portal only READS rows at page
                    // time, but keep the schema honest for anything that
                    // inspects it.
                    let schema = RelationalSchema::new(
                        result
                            .selected_columns
                            .iter()
                            .map(|c| ColumnInfo::new(c.name.clone(), c.data_type.clone(), true))
                            .collect(),
                    );
                    if let Some(portal) = self.portals.get_mut(portal_name) {
                        portal.execution_state = Some(PortalExecutionState {
                            result: ExecutionPipelineResult {
                                schema,
                                rows: result.rows,
                            },
                            next_row: 0,
                        });
                    }
                    self.emit_portal_page(portal_name, max_rows as usize)
                        .await?;
                    PortalFastPathOutcome::Handled
                }
                Err(error) => {
                    if error.is::<LegacySelectUnsupported>() || error.is::<SqlAdmissionError>() {
                        self.send_error(
                            "ERROR",
                            execution_error_sqlstate(&error),
                            &error.to_string(),
                        )
                        .await?;
                    } else {
                        self.send_relational_error(&error.to_string()).await?;
                    }
                    PortalFastPathOutcome::Handled
                }
            };
            return Ok(outcome);
        }
        Ok(PortalFastPathOutcome::Declined)
    }

    async fn emit_portal_page(&mut self, portal_name: &str, max_rows: usize) -> Result<()> {
        let (page, offsets, finished) = {
            let Some(portal) = self.portals.get_mut(portal_name) else {
                return self
                    .send_error(
                        "ERROR",
                        "34000",
                        &format!("portal \"{}\" does not exist", portal_name),
                    )
                    .await;
            };
            let Some(state) = portal.execution_state.as_mut() else {
                return self.send_command_complete("SELECT 0").await;
            };

            let start = state.next_row;
            let (end, finished) =
                Self::portal_page_bounds(state.result.rows.len(), state.next_row, max_rows);
            // Sends need &mut self, so the page must be materialized out of
            // the portal borrow — but as ONE flat cell buffer plus per-row
            // offsets (was a nested Vec<Vec<Option<String>>> with a Vec
            // allocation per row per page). Ragged rows stay exact.
            let mut page: Vec<Option<String>> = Vec::new();
            let mut offsets: Vec<usize> = Vec::with_capacity(end - start + 1);
            offsets.push(0);
            for row in &state.result.rows[start..end] {
                page.extend(row.iter().map(super::relational_pipeline::wire_text));
                offsets.push(page.len());
            }
            state.next_row = end;
            (page, offsets, finished)
        };

        let row_count = offsets.len().saturating_sub(1);
        self.send_nullable_rows(offsets.windows(2).map(|bounds| &page[bounds[0]..bounds[1]]))
            .await?;
        if finished {
            self.send_command_complete(&format!("SELECT {}", row_count))
                .await
        } else {
            self.send_portal_suspended().await
        }
    }

    fn portal_page_bounds(total_rows: usize, next_row: usize, max_rows: usize) -> (usize, bool) {
        let end = if max_rows == 0 {
            total_rows
        } else {
            total_rows.min(next_row.saturating_add(max_rows))
        };
        (end, end >= total_rows)
    }

    /// Convert PostgreSQL Execute.max_rows into ProximaDB execution controls.
    ///
    /// PostgreSQL defines `0` as "unlimited". Positive caps are portal row
    /// budgets, so fallback execution uses truncation rather than a row-limit
    /// error. Relational SELECT portals use materialized cursor state and emit
    /// `PortalSuspended` when more rows remain.
    fn execution_controls_for_execute_max_rows(max_rows: i32) -> ExecutionControls {
        if max_rows <= 0 {
            return ExecutionControls {
                prepared_statement: true,
                ..Default::default()
            };
        }
        ExecutionControls {
            prepared_statement: true,
            max_rows: Some(max_rows as usize),
            row_limit_mode: RowLimitMode::Truncate,
            ..Default::default()
        }
    }

    async fn send_relational_error(&mut self, message: &str) -> Result<()> {
        // Check classified engine SQLSTATEs FIRST so user text containing
        // "query execution was cancelled" (e.g. an unknown column or bad cast
        // with that name) keeps its real SQLSTATE (42703 / 42883 / 22P02)
        // instead of being hijacked into 57014. A genuinely cancelled
        // DataFusion query already carries `57014: ...` from `coded_error`.
        if let Some((code, message)) = super::relational_pipeline::split_coded_error(message) {
            self.send_error("ERROR", code, message).await
        } else if message.contains("query execution was cancelled") {
            self.send_error("ERROR", "57014", "canceling statement due to user request")
                .await
        } else {
            self.send_error("ERROR", message_error_sqlstate(message), message)
                .await
        }
    }

    /// Handle Describe message
    async fn handle_describe(&mut self, body: &[u8]) -> Result<()> {
        if body.is_empty() {
            return Ok(());
        }

        let describe_type = body[0] as char;
        let name = self.parse_cstring(&body[1..])?;

        match describe_type {
            'S' => {
                // Describe statement - clone the query + param_types to avoid
                // a borrow conflict with the &mut self sends below.
                if let Some((param_oids, fields, no_result, describe_error)) =
                    self.prepared_statements.get(&name).map(|s| {
                        (
                            s.param_oids.clone(),
                            s.fields.clone(),
                            s.no_result,
                            s.describe_error.clone(),
                        )
                    })
                {
                    // ParameterDescription: the Parse-time arity and types, as
                    // the client declared them or PostgreSQL's deduction
                    // (`param_inference`); the OID drivers encode by.
                    self.send_parameter_description(&param_oids).await?;
                    // NoData for a statement without a result, as PostgreSQL
                    // sends it: an empty RowDescription reads as a query with
                    // no columns. Otherwise the Parse-time shape (TD-PGEXT-1);
                    // empty means unknown — the pre-fix behavior. An
                    // unsupported pgvector shape fails here, as before (TD-102).
                    match describe_error {
                        Some(error) => self.send_error("ERROR", "0A000", &error).await?,
                        None if no_result => self.send_no_data().await?,
                        None => self.send_row_description(&fields).await?,
                    }
                } else {
                    self.send_error("ERROR", "26000", "Prepared statement does not exist")
                        .await?;
                }
            }
            'P' => {
                // Describe portal: the statement's shape with this portal's
                // result-format codes (TD-PGEXT-1). libpq (`PQsendQueryParams`,
                // psql `\bind`, psycopg 3), pgjdbc unnamed statements and
                // Npgsql describe the portal, not the statement.
                let portal = self.portals.get(&name).map(|p| {
                    (
                        p.result_fields.clone(),
                        p.no_result,
                        p.describe_error.clone(),
                    )
                });
                match portal {
                    Some((_, _, Some(error))) => self.send_error("ERROR", "0A000", &error).await?,
                    Some((_, true, None)) => self.send_no_data().await?,
                    Some((fields, false, None)) => self.send_row_description(&fields).await?,
                    None if name.is_empty() => self.send_row_description(&[]).await?,
                    None => {
                        self.send_error(
                            "ERROR",
                            "34000",
                            &format!("portal \"{}\" does not exist", name),
                        )
                        .await?
                    }
                }
            }
            _ => {
                self.send_error("ERROR", "XX000", "Invalid describe type")
                    .await?;
            }
        }

        Ok(())
    }

    /// Handle Sync message
    async fn handle_sync(&mut self) -> Result<()> {
        self.ignore_until_sync = false;
        // ADR-018 amendment 2026-12-15: the extended protocol's implicit unit
        // ends at Sync — its staged writes commit now, before ReadyForQuery
        // reports idle. An explicit transaction continues across Sync.
        self.finish_implicit_unit().await?;
        self.send_ready_for_query(self.transaction_status_byte().await)
            .await
    }

    /// Handle Flush message
    async fn handle_flush(&mut self) -> Result<()> {
        self.stream.flush().await?;
        Ok(())
    }

    /// Handle Close message
    async fn handle_close(&mut self, body: &[u8]) -> Result<()> {
        if body.is_empty() {
            return Ok(());
        }

        let close_type = body[0] as char;
        let name = self.parse_cstring(&body[1..])?;

        if close_type == 'S' {
            self.prepared_statements.remove(&name);
        } else if close_type == 'P' {
            self.portals.remove(&name);
        }

        self.send_close_complete().await
    }

    // Message sending helpers

    /// Send authentication OK
    async fn send_auth_ok(&mut self) -> Result<()> {
        self.write_buffer.put_u8(b'R');
        self.write_buffer.put_i32(8);
        self.write_buffer.put_i32(0); // Auth OK
        self.flush_write_buffer().await
    }

    /// Send parameter status
    async fn send_parameter_status(&mut self, name: &str, value: &str) -> Result<()> {
        let len = 4 + name.len() + 1 + value.len() + 1;
        self.write_buffer.put_u8(b'S');
        self.write_buffer.put_i32(len as i32);
        self.write_buffer.put_slice(name.as_bytes());
        self.write_buffer.put_u8(0);
        self.write_buffer.put_slice(value.as_bytes());
        self.write_buffer.put_u8(0);
        self.flush_write_buffer().await
    }

    /// Send backend key data
    async fn send_backend_key_data(&mut self) -> Result<()> {
        // Clone session data to avoid borrow conflict with flush_write_buffer
        let (process_id, secret_key) = {
            let session = self.session.read().await;
            (session.process_id, session.secret_key)
        };
        self.write_buffer.put_u8(b'K');
        self.write_buffer.put_i32(12);
        self.write_buffer.put_i32(process_id as i32);
        self.write_buffer.put_i32(secret_key as i32);
        self.flush_write_buffer().await
    }

    /// Send ready for query
    async fn send_ready_for_query(&mut self, status: char) -> Result<()> {
        self.write_buffer.put_u8(b'Z');
        self.write_buffer.put_i32(5);
        self.write_buffer.put_u8(status as u8);
        self.flush_write_buffer().await
    }

    /// Send error response
    async fn send_error(&mut self, severity: &str, code: &str, message: &str) -> Result<()> {
        self.send_error_fields(severity, code, message, None, None)
            .await
    }

    /// [`Self::send_error`] with PostgreSQL's DETAIL (`D`) and HINT (`H`)
    /// fields when the refusal has them.
    async fn send_error_fields(
        &mut self,
        severity: &str,
        code: &str,
        message: &str,
        detail: Option<&str>,
        hint: Option<&str>,
    ) -> Result<()> {
        // ADR-018 P2.D (TD-076): ANY ERROR inside an active transaction —
        // other than the aborted-transaction marker itself — FAILS the
        // transaction (PostgreSQL semantics: subsequent commands are ignored
        // with 25P02 until ROLLBACK). One hook here covers every statement
        // path (simple, extended, DML, SELECT) without each having to
        // remember.
        if code != "25P02" {
            let mut session = self.session.write().await;
            if matches!(
                session.transaction_state,
                super::session::TransactionState::InTransaction
            ) {
                session.fail_transaction();
            }
        }
        // An implicit unit has no session state to fail: an error discards
        // what it staged (nothing was durable), and nothing else in its
        // message or Sync group runs (ADR-018 amendment 2026-12-15).
        if self.implicit_open {
            self.implicit_open = false;
            self.abort_staged();
        }
        self.errors_sent = self.errors_sent.wrapping_add(1);
        let optional = |field: Option<&str>| field.map_or(0, |text| 1 + text.len() + 1);
        let len = 4
            + 1
            + severity.len()
            + 1
            + 1
            + code.len()
            + 1
            + 1
            + message.len()
            + 1
            + 1
            + optional(detail)
            + optional(hint);
        self.write_buffer.put_u8(b'E');
        self.write_buffer.put_i32(len as i32);
        self.write_buffer.put_u8(b'S'); // Severity
        self.write_buffer.put_slice(severity.as_bytes());
        self.write_buffer.put_u8(0);
        self.write_buffer.put_u8(b'C'); // Code
        self.write_buffer.put_slice(code.as_bytes());
        self.write_buffer.put_u8(0);
        self.write_buffer.put_u8(b'M'); // Message
        self.write_buffer.put_slice(message.as_bytes());
        self.write_buffer.put_u8(0);
        for (field, text) in [(b'D', detail), (b'H', hint)] {
            if let Some(text) = text {
                self.write_buffer.put_u8(field);
                self.write_buffer.put_slice(text.as_bytes());
                self.write_buffer.put_u8(0);
            }
        }
        self.write_buffer.put_u8(0); // Terminator
        self.flush_write_buffer().await
    }

    /// Send row description
    /// TD-PGEXT-1: `Some(reason)` when Execute's result columns differ from
    /// what Describe advertised for the active portal. An empty description
    /// (unknown shape) checks nothing — the pre-TD-PGEXT-1 contract.
    fn described_shape_mismatch(&self, fields: &[FieldDescription]) -> Option<String> {
        let described = &self.active_described_fields;
        if described.is_empty() {
            return None;
        }
        let same = described.len() == fields.len()
            && described.iter().zip(fields).all(|(d, f)| {
                (self.active_names_from_text || d.name == f.name) && d.type_oid == f.type_oid
            });
        (!same).then(|| {
            let show = |fs: &[FieldDescription]| {
                fs.iter()
                    .map(|f| format!("{}:{}", f.name, f.type_oid))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            format!(
                "cached plan must not change result type: described [{}], executed [{}]",
                show(described),
                show(fields)
            )
        })
    }

    async fn send_row_description(&mut self, fields: &[FieldDescription]) -> Result<()> {
        // TD-102: extended Execute path already described columns at
        // Describe(statement) time; skip the duplicate emitted here.
        if self.suppress_row_description {
            return match self.described_shape_mismatch(fields) {
                Some(mismatch) => Err(anyhow::Error::new(DescribeMismatch(mismatch))),
                None => Ok(()),
            };
        }
        let mut len = 4 + 2; // Length + field count
        for field in fields {
            len += field.name.len() + 1 + 18; // name + null + fixed data
        }

        self.write_buffer.put_u8(b'T');
        self.write_buffer.put_i32(len as i32);
        self.write_buffer.put_i16(fields.len() as i16);

        for field in fields {
            self.write_buffer.put_slice(field.name.as_bytes());
            self.write_buffer.put_u8(0);
            self.write_buffer.put_i32(field.table_oid);
            self.write_buffer.put_i16(field.column_number);
            self.write_buffer.put_i32(field.type_oid);
            self.write_buffer.put_i16(field.type_size);
            self.write_buffer.put_i32(field.type_modifier);
            self.write_buffer.put_i16(field.format_code);
        }

        self.flush_write_buffer().await
    }

    /// Flush the result set's accumulated DataRow bytes to the KOU result-egress
    /// meter (`direction = "result"`), attributed to the query's tenant and the
    /// client's edge locality. Called at each result-set boundary (CommandComplete
    /// and PortalSuspended). No-ops when nothing was sent or the client is on the
    /// free path (in-VPC / loopback / same-region) — only genuinely remote clients
    /// (the direct data-plane case) classify as chargeable.
    async fn flush_result_egress(&mut self) {
        let bytes = std::mem::take(&mut self.result_bytes_pending);
        if bytes == 0 {
            return;
        }
        let edge = crate::metrics::consumption_metrics::EdgePolicyContext::classify(self.peer_ip);
        let tenant = self.pgwire_resolve_read_tenant().await;
        let tenant_scope = (!tenant.is_empty()).then_some(tenant.as_str());
        edge.record_result_egress(tenant_scope, bytes);
    }

    /// Send command complete
    async fn send_command_complete(&mut self, tag: &str) -> Result<()> {
        self.flush_result_egress().await;
        let len = 4 + tag.len() + 1;
        self.write_buffer.put_u8(b'C');
        self.write_buffer.put_i32(len as i32);
        self.write_buffer.put_slice(tag.as_bytes());
        self.write_buffer.put_u8(0);
        self.flush_write_buffer().await
    }

    /// Send EmptyQueryResponse: the answer to a query that holds no
    /// statement (only whitespace, comments or `;`).
    async fn send_empty_query_response(&mut self) -> Result<()> {
        self.write_buffer.put_u8(b'I');
        self.write_buffer.put_i32(4);
        self.flush_write_buffer().await
    }

    /// Send PortalSuspended for an extended-protocol Execute that has more
    /// portal rows available after satisfying the current max_rows budget.
    async fn send_portal_suspended(&mut self) -> Result<()> {
        // Partial result set delivered — meter the rows sent so far; the rest
        // flushes at the resumed Execute's CommandComplete.
        self.flush_result_egress().await;
        self.write_buffer.put_u8(b's');
        self.write_buffer.put_i32(4);
        self.flush_write_buffer().await
    }

    /// Send parse complete
    async fn send_parse_complete(&mut self) -> Result<()> {
        self.write_buffer.put_u8(b'1');
        self.write_buffer.put_i32(4);
        self.flush_write_buffer().await
    }

    /// Send bind complete
    async fn send_bind_complete(&mut self) -> Result<()> {
        self.write_buffer.put_u8(b'2');
        self.write_buffer.put_i32(4);
        self.flush_write_buffer().await
    }

    /// Send close complete
    async fn send_close_complete(&mut self) -> Result<()> {
        self.write_buffer.put_u8(b'3');
        self.write_buffer.put_i32(4);
        self.flush_write_buffer().await
    }

    /// Send parameter description
    async fn send_parameter_description(&mut self, oids: &[i32]) -> Result<()> {
        let len = 4 + 2 + oids.len() * 4;
        self.write_buffer.put_u8(b't');
        self.write_buffer.put_i32(len as i32);
        self.write_buffer.put_u16(oids.len() as u16);
        for oid in oids {
            self.write_buffer.put_i32(*oid);
        }
        self.flush_write_buffer().await
    }

    /// Send NoData: Describe's answer for a statement without a result.
    async fn send_no_data(&mut self) -> Result<()> {
        self.write_buffer.put_u8(b'n');
        self.write_buffer.put_i32(4);
        self.flush_write_buffer().await
    }

    // I/O helpers

    /// Read a byte
    async fn read_byte(&mut self) -> Result<u8> {
        let mut buf = [0u8; 1];
        self.stream.read_exact(&mut buf).await?;
        Ok(buf[0])
    }

    /// Read an i32
    async fn read_i32(&mut self) -> Result<i32> {
        let mut buf = [0u8; 4];
        self.stream.read_exact(&mut buf).await?;
        Ok(i32::from_be_bytes(buf))
    }

    /// Read bytes
    async fn read_bytes(&mut self, len: usize) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; len];
        self.stream.read_exact(&mut buf).await?;
        Ok(buf)
    }

    /// Read C-string from cursor
    fn read_cstring(&self, cursor: &mut Cursor<&[u8]>) -> Result<String> {
        let mut bytes = Vec::new();
        loop {
            if !cursor.has_remaining() {
                break;
            }
            let b = cursor.get_u8();
            if b == 0 {
                break;
            }
            bytes.push(b);
        }
        String::from_utf8(bytes).context("Invalid UTF-8 in string")
    }

    /// Parse C-string from bytes
    fn parse_cstring(&self, data: &[u8]) -> Result<String> {
        let end = data.iter().position(|&b| b == 0).unwrap_or(data.len());
        String::from_utf8(data[..end].to_vec()).context("Invalid UTF-8 in string")
    }

    /// Flush write buffer
    async fn flush_write_buffer(&mut self) -> Result<()> {
        self.stream.write_all(&self.write_buffer).await?;
        self.write_buffer.clear();
        Ok(())
    }
}

/// Substitute `$N` placeholders in `query` with the rendered parameter values in
/// a single left-to-right token pass. `rendered[N-1]` is the parameter's textual
/// value (`None` = SQL NULL); present values are emitted as quoted, `''`-escaped
/// string literals (implicit-cast in the SQL layer, matching the historical
/// behavior). `casts[N-1]`, where it is a SQL type name, makes the value a
/// literal of that type (`CAST('41' AS INTEGER)`, `CAST(NULL AS INTEGER)`): a FROM-less
/// SELECT binds its parameters that way, so that the statement planned at Parse,
/// where every parameter is NULL of its type, and the statement bound here have
/// one type per column.
///
/// Uses the SQL tokenizer (`tokenize_sql` + `ByteLocations`) so `$N` inside
/// single-quoted, escape-quoted (`E'it\'s $1'`), or dollar-quoted
/// (`$$price $1$$`) strings, inside `--` or `/* */` comments (even ones
/// containing apostrophes), and inside double-quoted identifiers (`"$1"`) is
/// never mistaken for a placeholder, and substituted values are never
/// re-scanned. An out-of-range or unparsable `$N` is passed through verbatim.
fn substitute_placeholders(
    query: &str,
    rendered: &[Option<String>],
    casts: &[Option<&str>],
) -> std::result::Result<String, SqlAdmissionError> {
    substitute_placeholders_with(query, rendered, casts, &[], &[], &[])
}

/// A bound text value its parameter's integer type does not read
/// (PostgreSQL's `int8in`: 22P02).
#[derive(Debug, thiserror::Error)]
#[error("invalid input syntax for type {type_name}: \"{text}\"")]
struct InvalidIntegerText {
    type_name: &'static str,
    text: String,
}

/// A row-count parameter (`LIMIT $n`, `OFFSET +$n`, `FETCH FIRST $n ROWS`) is
/// written at Bind as the bare integer the reader accepts, whatever type the
/// driver declared. An integer-typed count is validated as the integer input
/// functions read it (white space skipped; anything else 22P02) and written in
/// its canonical form (`+2`, `002`, ` 2 ` are `2`) — wherever else the
/// parameter appears too, since an integer reads the same in a WHERE. A real
/// or double precision count is rounded as PostgreSQL rounds it when it
/// coerces the count to bigint (`rint`: half to even, 2.5 → 2) only when the
/// parameter is used as a count alone; a fraction elsewhere keeps its value.
/// Written as the fraction, it read as a numeric literal, which rounds half
/// away from zero (`LIMIT 2.5` → 3). Returns the parameters written as bare
/// counts, which [`bind_parameters`] keeps out of a typed `CAST`.
fn row_counts_rounded(
    query: &str,
    rendered: &mut [Option<String>],
    param_types: &[PgType],
) -> std::result::Result<Vec<usize>, InvalidIntegerText> {
    use super::param_inference::{row_count_parameter_uses, row_count_parameters};
    let alone = row_count_parameters(query);
    let mut rounded = Vec::new();
    for parameter in row_count_parameter_uses(query) {
        let Some(index) = parameter.checked_sub(1) else {
            continue;
        };
        let Some(Some(text)) = rendered.get(index) else {
            continue;
        };
        match param_types.get(index) {
            Some(PgType::Int2 | PgType::Int4 | PgType::Int8) => {
                let type_name = match &param_types[index] {
                    PgType::Int2 => "smallint",
                    PgType::Int4 => "integer",
                    _ => "bigint",
                };
                let digits = text.trim();
                let digits = digits.strip_prefix(['+', '-']).unwrap_or(digits);
                if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(InvalidIntegerText {
                        type_name,
                        text: text.clone(),
                    });
                }
                // A magnitude past i64 was refused at Bind for a declared
                // integer type; anything else is left for the engine.
                if let Ok(value) = text.trim().parse::<i64>() {
                    rendered[index] = Some(value.to_string());
                }
                rounded.push(parameter);
            }
            // The count alone: a float used elsewhere keeps its value.
            Some(PgType::Float4 | PgType::Float8) if alone.contains(&parameter) => {
                let Ok(value) = text.trim().parse::<f64>() else {
                    continue;
                };
                let whole = value.round_ties_even();
                // Out of bigint's range (or not a number): left for the engine to
                // refuse, as PostgreSQL refuses it (`bigint out of range`).
                if !whole.is_finite() || whole < i64::MIN as f64 || whole >= i64::MAX as f64 {
                    continue;
                }
                rendered[index] = Some(format!("{}", whole as i64));
                rounded.push(parameter);
            }
            _ => {}
        }
    }
    // Once per use above; the callers only ask whether a parameter is in it.
    rounded.sort_unstable();
    rounded.dedup();
    Ok(rounded)
}

/// A bound value the SQL layer reads as a literal of its own type, written
/// without quotes: a boolean (`true`, `false`) or a number (a sign, digits,
/// a fraction, an exponent; a leading `+` is dropped when written) — a
/// number of a type [`typed_literal_cast`] names is then written inside its
/// `CAST`. Nothing else a client sends is ever written raw.
fn plain_literal(ty: &PgType, text: &str) -> bool {
    match ty {
        PgType::Bool => matches!(text, "true" | "false"),
        PgType::Int2
        | PgType::Int4
        | PgType::Int8
        | PgType::Float4
        | PgType::Float8
        | PgType::Numeric => is_number_literal(text),
        _ => false,
    }
}

/// The SQL type a number parameter of type `ty` is written as a `CAST` to, so
/// the statement keeps its declared type: the float types, whose value a bare
/// number token cannot say (it is NUMERIC: it would round half away from zero
/// into an integer column and keep its digits in TEXT). `None` for a type
/// whose bare token already reads as itself — int2/int4/int8 (validated at
/// Bind with the integer input rules, then written as the integer literal
/// develop wrote), NUMERIC, boolean. An int2 / int8 parameter under an
/// arithmetic operator or a cast is the exception `bind_parameters` handles
/// itself: a bare token there would read as int4.
fn typed_literal_cast(ty: &PgType) -> Option<&'static str> {
    match ty {
        PgType::Float4 => Some("REAL"),
        PgType::Float8 => Some("DOUBLE PRECISION"),
        _ => None,
    }
}

/// `12`, `-12`, `12.5`, `12.5e-3`, `1E5`: digits with an optional sign, a
/// fraction and an exponent, and nothing else.
fn is_number_literal(text: &str) -> bool {
    fn digits(rest: &mut &str) -> bool {
        let count = rest.bytes().take_while(u8::is_ascii_digit).count();
        *rest = &rest[count..];
        count > 0
    }
    let mut rest = text.strip_prefix(['+', '-']).unwrap_or(text);
    // Digits before the point, after it, or both (`12`, `12.`, `.5`).
    let mut any_digit = digits(&mut rest);
    if let Some(after_dot) = rest.strip_prefix('.') {
        rest = after_dot;
        any_digit |= digits(&mut rest);
    }
    if !any_digit {
        return false;
    }
    if let Some(after_e) = rest.strip_prefix(['e', 'E']) {
        rest = after_e.strip_prefix(['+', '-']).unwrap_or(after_e);
        if !digits(&mut rest) {
            return false;
        }
    }
    rest.is_empty()
}

/// The PostgreSQL spellings of a boolean, as the bare literal the SQL layer
/// reads; `None` for a text that is not one.
fn boolean_literal(text: &str) -> Option<&'static str> {
    match text.trim().to_ascii_lowercase().as_str() {
        "true" | "t" | "yes" | "y" | "on" | "1" => Some("true"),
        "false" | "f" | "no" | "n" | "off" | "0" => Some("false"),
        _ => None,
    }
}

/// ParameterDescription reports the OID of the type Bind decodes a value by.
/// Parse deduces the OIDs first; the published plan path
/// (`native-sql-tiles`) may then re-type an open parameter with its own
/// planner (`$1 + 1`: integer by PostgreSQL, bigint by that planner). An
/// entry whose `PgType` was rewritten to a concrete type after Parse reports
/// that type; an OID the server has no `PgType` for (a declared `bpchar`, …)
/// stays as it was.
fn reported_oids_follow_rewritten_types(oids: &mut [i32], at_parse: &[PgType], after: &[PgType]) {
    for (oid, (at_parse, after)) in oids.iter_mut().zip(at_parse.iter().zip(after)) {
        if at_parse != after && *after != PgType::Unknown {
            *oid = after.oid();
        }
    }
}

/// [`substitute_placeholders`] where a `plain[i]` value is written as its
/// text instead of a quoted string literal (see [`plain_literal`]).
fn substitute_placeholders_with(
    query: &str,
    rendered: &[Option<String>],
    casts: &[Option<&str>],
    plain: &[bool],
    param_types: &[PgType],
    width_sensitive: &[sqlparser::tokenizer::Location],
) -> std::result::Result<String, SqlAdmissionError> {
    use sqlparser::tokenizer::Token;

    let tokens = tokenize_admitted(query)?;
    let mut locations = ByteLocations::new(query);
    let mut out = String::with_capacity(query.len() + 16);
    let mut last = 0usize;
    for tok in &tokens {
        let Token::Placeholder(raw) = &tok.token else {
            continue;
        };
        let Some(digits) = raw.strip_prefix('$') else {
            continue;
        };
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(num) = digits.parse::<usize>() else {
            continue;
        };
        if num < 1 || num > rendered.len() {
            continue;
        }
        let (Some(start), Some(end)) =
            (locations.seek(tok.span.start), locations.seek(tok.span.end))
        else {
            continue;
        };
        if start < last || end > query.len() {
            continue;
        }
        // Account for the copied prefix, doubled quotes, and CAST wrapper
        // before expanding a value. A parameter can occur many times.
        // A single slot may serve both arithmetic and LIMIT. Only wrap the
        // occurrence whose operator needs the declared integer width.
        let cast = if plain.get(num - 1) == Some(&true)
            && width_sensitive.binary_search(&tok.span.start).is_ok()
        {
            match param_types.get(num - 1) {
                Some(PgType::Int2) => Some("SMALLINT"),
                Some(PgType::Int8) => Some("BIGINT"),
                _ => casts.get(num - 1).copied().flatten(),
            }
        } else {
            casts.get(num - 1).copied().flatten()
        };
        let plain = cast.is_none() && plain.get(num - 1).copied().unwrap_or(false);
        // A signed bare number is set apart from the text before it: after a
        // minus, `-5` would otherwise read as `--5`, a comment to the end of
        // the line that drops the rest of the statement (its WHERE). A number
        // a client spells with a leading plus is written without it (`+1` is
        // `1`; written as `+1`, the write path refused it as an expression).
        let separate = plain
            && rendered[num - 1]
                .as_deref()
                .is_some_and(|value| value.starts_with('-'))
            && query[last..start]
                .chars()
                .next_back()
                .or_else(|| out.chars().next_back())
                .is_some_and(|before| {
                    !before.is_ascii_whitespace() && !matches!(before, '(' | ',')
                });
        let value_bytes = match &rendered[num - 1] {
            Some(value) if plain => value.len() + usize::from(separate),
            Some(value) => value.len() + value.bytes().filter(|&byte| byte == b'\'').count() + 2,
            None => "NULL".len(),
        };
        let cast_bytes = cast.map_or(0, |ty| "CAST( AS )".len() + ty.len());
        if out.len() + start - last + value_bytes + cast_bytes > MAX_SQL_BYTES {
            return Err(SqlAdmissionError::Bytes);
        }
        out.push_str(&query[last..start]);
        if cast.is_some() {
            out.push_str("CAST(");
        }
        match &rendered[num - 1] {
            Some(v) if plain => {
                if separate {
                    out.push(' ');
                }
                out.push_str(v.strip_prefix('+').unwrap_or(v));
            }
            Some(v) => {
                out.push('\'');
                out.push_str(&v.replace('\'', "''"));
                out.push('\'');
            }
            None => out.push_str("NULL"),
        }
        if let Some(ty) = cast {
            out.push_str(" AS ");
            out.push_str(ty);
            out.push(')');
        }
        last = end;
    }
    if out.len() + query.len() - last > MAX_SQL_BYTES {
        return Err(SqlAdmissionError::Bytes);
    }
    out.push_str(&query[last..]);
    if last != 0 {
        tokenize_admitted(&out)?;
    }
    Ok(out)
}

/// Decode a **binary-format** (format code 1) bound parameter into its textual
/// representation, per the parameter's PostgreSQL type. Integers/floats are
/// big-endian per the wire protocol; text-like types pass through as UTF-8.
/// Returns an error (surfaced to the client as SQLSTATE 22P03) for types whose
/// binary layout we do not decode — better than silently mangling the value,
/// which the previous UTF-8-only path did.
fn decode_binary_param(bytes: &[u8], ty: &PgType) -> std::result::Result<String, String> {
    let fixed = |n: usize| -> std::result::Result<(), String> {
        if bytes.len() == n {
            Ok(())
        } else {
            Err(format!(
                "{} expects {n} bytes, got {}",
                ty.name(),
                bytes.len()
            ))
        }
    };
    match ty {
        PgType::Bool => {
            fixed(1)?;
            Ok(if bytes[0] == 0 { "false" } else { "true" }.to_string())
        }
        PgType::Int2 => {
            fixed(2)?;
            Ok(i16::from_be_bytes([bytes[0], bytes[1]]).to_string())
        }
        PgType::Int4 => {
            fixed(4)?;
            Ok(i32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]).to_string())
        }
        PgType::Int8 => {
            fixed(8)?;
            let mut a = [0u8; 8];
            a.copy_from_slice(bytes);
            Ok(i64::from_be_bytes(a).to_string())
        }
        PgType::Float4 => {
            fixed(4)?;
            Ok(f32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]).to_string())
        }
        PgType::Float8 => {
            fixed(8)?;
            let mut a = [0u8; 8];
            a.copy_from_slice(bytes);
            Ok(f64::from_be_bytes(a).to_string())
        }
        PgType::Text | PgType::Varchar | PgType::Json => {
            Ok(String::from_utf8_lossy(bytes).into_owned())
        }
        // jsonb: a version byte (1) then the JSON text.
        PgType::Jsonb => {
            let text = if bytes.first() == Some(&1) {
                &bytes[1..]
            } else {
                bytes
            };
            String::from_utf8(text.to_vec())
                .map_err(|_| "jsonb parameter is not UTF-8 text".to_string())
        }
        // uuid: 16 bytes, written as the hyphenated hex the SQL layer reads.
        PgType::Uuid => {
            fixed(16)?;
            let hex: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
            Ok(format!(
                "{}-{}-{}-{}-{}",
                &hex[0..8],
                &hex[8..12],
                &hex[12..16],
                &hex[16..20],
                &hex[20..32]
            ))
        }
        PgType::Vector => decode_binary_vector(bytes),
        PgType::Numeric => proximadb_pgwire_translator::numeric::decode(bytes),
        // PostgreSQL's binary bytea is the raw bytes; its text form, which the
        // SQL layer reads, is the hex-escaped `\x...`.
        PgType::Bytea => Ok(format!(
            "\\x{}",
            bytes
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>()
        )),
        // Microseconds since 2000-01-01: the text form the engine reads, with
        // the offset for timestamptz.
        PgType::Timestamp | PgType::Timestamptz => {
            use chrono::Timelike;

            fixed(8)?;
            let micros = i64::from_be_bytes(
                bytes
                    .try_into()
                    .map_err(|_| "timestamp parameter expects 8 bytes".to_string())?,
            );
            let base = chrono::DateTime::from_timestamp(946_684_800, 0)
                .map(|stamp| stamp.naive_utc())
                .ok_or_else(|| "timestamp parameter is out of range".to_string())?;
            let stamp = base
                .checked_add_signed(chrono::TimeDelta::microseconds(micros))
                .ok_or_else(|| "timestamp parameter is out of range".to_string())?;
            let whole = stamp.format("%Y-%m-%d %H:%M:%S").to_string();
            let fraction = stamp.nanosecond() / 1_000;
            let mut text = whole;
            if fraction != 0 {
                let digits = format!("{fraction:06}");
                text.push('.');
                text.push_str(digits.trim_end_matches('0'));
            }
            if *ty == PgType::Timestamptz {
                text.push_str("+00");
            }
            Ok(text)
        }
        PgType::Date => {
            fixed(4)?;
            let days = i32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            chrono::NaiveDate::from_ymd_opt(2000, 1, 1)
                .and_then(|d| d.checked_add_signed(chrono::TimeDelta::days(i64::from(days))))
                .map(|d| d.to_string())
                .ok_or_else(|| "date parameter is out of range".into())
        }
        other => Err(format!(
            "binary format for parameter type '{}' is not supported",
            other.name()
        )),
    }
}

/// Decode a pgvector binary parameter (`int16 dim`, `int16 unused`, then
/// `dim × big-endian float4`) into the `[a,b,c]` text literal the SQL layer
/// parses.
fn decode_binary_vector(bytes: &[u8]) -> std::result::Result<String, String> {
    if bytes.len() < 4 {
        return Err("vector binary too short for header".to_string());
    }
    let dim = u16::from_be_bytes([bytes[0], bytes[1]]) as usize;
    let expected = 4 + dim * 4;
    if bytes.len() < expected {
        return Err(format!(
            "vector binary: expected {expected} bytes for dim {dim}, got {}",
            bytes.len()
        ));
    }
    let mut vals = Vec::with_capacity(dim);
    let mut off = 4;
    for _ in 0..dim {
        vals.push(f32::from_be_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
        ]));
        off += 4;
    }
    let joined = vals
        .iter()
        .map(|f| f.to_string())
        .collect::<Vec<_>>()
        .join(",");
    Ok(format!("[{joined}]"))
}

#[cfg(test)]
#[path = "protocol_tests.rs"]
mod tests;

/// The pgwire reply to `DROP TABLE`, from the drop outcome
/// (`Ok(true)` deleted / `Ok(false)` no such table / `Err` failed).
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum DropTableReply {
    Complete,
    Error {
        sqlstate: &'static str,
        message: String,
    },
}

/// `DROP TABLE` semantics: a missing table is `42P01` unless `IF EXISTS`; a
/// drop that FAILED is an error even under `IF EXISTS` (the table still
/// exists — reporting `DROP TABLE` there told clients a live table was gone,
/// and the next `CREATE TABLE` then failed with "already exists").
pub(crate) fn drop_table_reply(
    table_name: &str,
    if_exists: bool,
    outcome: &anyhow::Result<bool>,
) -> DropTableReply {
    match outcome {
        Ok(true) => DropTableReply::Complete,
        Ok(false) if if_exists => DropTableReply::Complete,
        Ok(false) => DropTableReply::Error {
            sqlstate: "42P01",
            message: format!("table \"{table_name}\" does not exist"),
        },
        Err(error) => {
            if proximadb_search_types::client_argument::collection_not_found(error).is_some() {
                return if if_exists {
                    DropTableReply::Complete
                } else {
                    DropTableReply::Error {
                        sqlstate: "42P01",
                        message: format!("table \"{table_name}\" does not exist"),
                    }
                };
            }
            let message = proximadb_search_types::client_argument::collection_drop_failed(error)
                .map(ToString::to_string)
                .unwrap_or_else(|| format!("could not drop table \"{table_name}\""));
            DropTableReply::Error {
                sqlstate: "XX000",
                message,
            }
        }
    }
}

#[cfg(test)]
mod drop_table_reply_tests {
    use super::*;

    #[test]
    fn missing_tables_honor_if_exists() {
        assert_eq!(
            drop_table_reply("t", false, &Ok(true)),
            DropTableReply::Complete
        );
        assert_eq!(
            drop_table_reply("t", true, &Ok(false)),
            DropTableReply::Complete
        );
        assert!(matches!(
            drop_table_reply("t", false, &Ok(false)),
            DropTableReply::Error {
                sqlstate: "42P01",
                ..
            }
        ));
    }

    /// A failed drop is never `DROP TABLE` — not even under `IF EXISTS` —
    /// and never "does not exist".
    #[test]
    fn failed_drops_are_errors_even_under_if_exists() {
        for if_exists in [false, true] {
            let failure: anyhow::Error =
                proximadb_search_types::client_argument::CollectionDropFailed {
                    identifier: "t".into(),
                    code: "CATALOG_DELETE_FAILED".into(),
                }
                .into();
            let reply = drop_table_reply("t", if_exists, &Err(failure));
            assert!(
                matches!(
                    &reply,
                    DropTableReply::Error { sqlstate: "XX000", message }
                        if message.contains("CATALOG_DELETE_FAILED")
                ),
                "a failed drop reported {reply:?}"
            );
        }
    }
}
