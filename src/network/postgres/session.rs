// PostgreSQL session management
//
// Provides:
// - Session state tracking
// - Connection pooling
// - Transaction management

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use anyhow::Result;
use tokio::sync::RwLock;
use tracing::{debug, info};

use super::search_path::{DEFAULT_SEARCH_PATH, SearchPath};

/// Session manager for PostgreSQL connections
pub struct SessionManager {
    /// Active sessions
    sessions: RwLock<HashMap<String, Arc<RwLock<Session>>>>,
    /// Next process ID
    next_process_id: AtomicU32,
    /// Session counter
    session_counter: AtomicU64,
}

impl SessionManager {
    /// Create a new session manager
    pub fn new() -> Self {
        Self {
            sessions: RwLock::new(HashMap::new()),
            next_process_id: AtomicU32::new(1000),
            session_counter: AtomicU64::new(0),
        }
    }

    /// Create a new session
    pub async fn create_session(&self, addr: SocketAddr) -> Result<Session> {
        let process_id = self.next_process_id.fetch_add(1, Ordering::SeqCst);
        let session_num = self.session_counter.fetch_add(1, Ordering::SeqCst);

        let id = format!("pg-{}-{}", process_id, session_num);
        let session = Session::new(id, process_id, rand::random(), addr);

        // Store session
        let session_arc = Arc::new(RwLock::new(session.clone()));
        let mut sessions = self.sessions.write().await;
        sessions.insert(session.id.clone(), session_arc);

        info!("Created PostgreSQL session: {}", session.id);

        Ok(session)
    }

    /// Get a session by ID
    pub async fn get_session(&self, id: &str) -> Option<Arc<RwLock<Session>>> {
        let sessions = self.sessions.read().await;
        sessions.get(id).cloned()
    }

    /// Remove a session
    pub async fn remove_session(&self, id: &str) {
        let mut sessions = self.sessions.write().await;
        if sessions.remove(id).is_some() {
            info!("Removed PostgreSQL session: {}", id);
        }
    }

    /// Get active session count
    pub async fn session_count(&self) -> usize {
        self.sessions.read().await.len()
    }

    /// Set the cooperative cancellation flag for the backend identified by a
    /// PostgreSQL CancelRequest `(process_id, secret_key)` pair.
    pub async fn cancel_query(&self, process_id: u32, secret_key: u32) -> bool {
        let sessions = self.sessions.read().await;
        for session in sessions.values() {
            let session = session.read().await;
            if session.process_id == process_id && session.secret_key == secret_key {
                session.cancellation_flag.store(true, Ordering::Relaxed);
                return true;
            }
        }
        false
    }

    /// Cleanup idle sessions
    pub async fn cleanup_idle(&self, timeout_secs: u64) -> usize {
        let mut sessions = self.sessions.write().await;
        let timeout = std::time::Duration::from_secs(timeout_secs);
        let mut removed = 0;

        sessions.retain(|id, session| {
            let session = session.try_read();
            match session {
                Ok(s) => {
                    if s.last_activity.elapsed() > timeout {
                        debug!("Removing idle session: {}", id);
                        removed += 1;
                        false
                    } else {
                        true
                    }
                }
                Err(_) => true, // Keep locked sessions
            }
        });

        removed
    }
}

impl Default for SessionManager {
    fn default() -> Self {
        Self::new()
    }
}

/// The session's default access mode, `on` or `off`. `SET SESSION
/// CHARACTERISTICS AS TRANSACTION READ ONLY` is another spelling of setting it.
pub const DEFAULT_TRANSACTION_READ_ONLY: &str = "default_transaction_read_only";

/// The schemas an unqualified name is looked up in.
pub const SEARCH_PATH: &str = "search_path";

/// The parameters a client can change whose new value the server reports with a
/// ParameterStatus.
pub const REPORTED_PARAMETERS: [&str; 3] = [
    "application_name",
    DEFAULT_TRANSACTION_READ_ONLY,
    SEARCH_PATH,
];

/// PostgreSQL session
#[derive(Debug, Clone)]
pub struct Session {
    /// Session ID
    pub id: String,
    /// Backend process ID
    pub process_id: u32,
    /// Secret key for cancellation
    pub secret_key: u32,
    /// Request-scoped cooperative cancellation signal shared with the protocol
    /// handler and the manager's CancelRequest lookup.
    pub cancellation_flag: Arc<AtomicBool>,
    /// Connected user
    pub user: String,
    /// Connected database
    pub database: String,
    /// Client address
    pub client_addr: SocketAddr,
    /// Session state
    pub state: SessionState,
    /// Transaction state
    pub transaction_state: TransactionState,
    /// Session parameters
    pub parameters: HashMap<String, String>,
    /// The parameters the startup packet set: what `RESET` restores.
    startup_parameters: HashMap<String, String>,
    /// `parameters` as they were before the first `SET` or `RESET` of the open
    /// transaction or implicit unit, which takes its changes back when it does
    /// not commit. `None` while it has changed none.
    parameters_before_unit: Option<HashMap<String, String>>,
    /// The names `SET LOCAL` set in the open transaction or implicit unit, each
    /// with the session's own value (`None`: unset), which comes back at commit.
    local_parameters: HashMap<String, Option<String>>,
    /// TD-ABAC-10 (ADR-087): the ONE caller identity for this connection,
    /// constructed at startup after the tenant/subject trust gates pass —
    /// tenant = the resolved startup tenant, subject = the accepted `user`
    /// assertion (`AuthClass::TrustAsserted`; pgwire is trust-auth),
    /// `tenant_stable_id` stamped once by the wired resolver. `None` until
    /// the startup handshake completes.
    pub identity: Option<proximadb_tenant::ResolvedRequestIdentity>,
    /// Creation time
    pub created_at: std::time::Instant,
    /// Last activity time
    pub last_activity: std::time::Instant,
}

impl Session {
    fn new(id: String, process_id: u32, secret_key: u32, client_addr: SocketAddr) -> Self {
        Self {
            id,
            process_id,
            secret_key,
            cancellation_flag: Arc::new(AtomicBool::new(false)),
            user: String::new(),
            database: String::new(),
            client_addr,
            state: SessionState::Startup,
            transaction_state: TransactionState::Idle,
            parameters: HashMap::new(),
            startup_parameters: HashMap::new(),
            parameters_before_unit: None,
            local_parameters: HashMap::new(),
            identity: None,
            created_at: std::time::Instant::now(),
            last_activity: std::time::Instant::now(),
        }
    }

    /// Update last activity time
    pub fn touch(&mut self) {
        self.last_activity = std::time::Instant::now();
    }

    /// The parameters, to be changed by the open transaction or implicit unit:
    /// [`Self::keep_parameters`] at its commit, else [`Self::revert_parameters`].
    fn changing_parameters(&mut self) -> &mut HashMap<String, String> {
        if self.parameters_before_unit.is_none() {
            self.parameters_before_unit = Some(self.parameters.clone());
        }
        &mut self.parameters
    }

    /// Set a session parameter
    pub fn set_parameter(&mut self, name: &str, value: &str) {
        self.local_parameters.remove(name);
        self.changing_parameters()
            .insert(name.to_string(), value.to_string());
    }

    /// `SET LOCAL`: the value until the open transaction or implicit unit ends.
    pub fn set_local_parameter(&mut self, name: &str, value: &str) {
        let session_value = match self.local_parameters.remove(name) {
            Some(earlier) => earlier,
            None => self.parameters.get(name).cloned(),
        };
        self.changing_parameters()
            .insert(name.to_string(), value.to_string());
        self.local_parameters
            .insert(name.to_string(), session_value);
    }

    /// A parameter of the startup packet: the session starts with it, and
    /// `RESET` restores it.
    pub fn start_with_parameter(&mut self, name: &str, value: &str) {
        self.startup_parameters
            .insert(name.to_string(), value.to_string());
        self.parameters.insert(name.to_string(), value.to_string());
    }

    /// `RESET name` / `SET name TO DEFAULT`.
    pub fn reset_parameter(&mut self, name: &str) {
        match self.startup_parameters.get(name).cloned() {
            Some(value) => self.set_parameter(name, &value),
            None => {
                self.local_parameters.remove(name);
                self.changing_parameters().remove(name);
            }
        }
    }

    /// `SET LOCAL name TO DEFAULT`: the startup value until the open transaction or
    /// implicit unit ends.
    pub fn reset_local_parameter(&mut self, name: &str) {
        let session_value = match self.local_parameters.remove(name) {
            Some(earlier) => earlier,
            None => self.parameters.get(name).cloned(),
        };
        let startup_value = self.startup_parameters.get(name).cloned();
        let parameters = self.changing_parameters();
        match startup_value {
            Some(value) => parameters.insert(name.to_string(), value),
            None => parameters.remove(name),
        };
        self.local_parameters
            .insert(name.to_string(), session_value);
    }

    /// `RESET ALL` (and the parameters' part of `DISCARD ALL`).
    pub fn reset_all_parameters(&mut self) {
        self.local_parameters.clear();
        *self.changing_parameters() = self.startup_parameters.clone();
    }

    /// The transaction or implicit unit committed: its parameter changes stay,
    /// but for the `SET LOCAL` ones.
    pub fn keep_parameters(&mut self) {
        self.parameters_before_unit = None;
        for (name, session_value) in std::mem::take(&mut self.local_parameters) {
            match session_value {
                Some(value) => self.parameters.insert(name, value),
                None => self.parameters.remove(&name),
            };
        }
    }

    /// The transaction or implicit unit failed or was rolled back: its
    /// parameter changes are undone.
    pub fn revert_parameters(&mut self) {
        self.local_parameters.clear();
        if let Some(before) = self.parameters_before_unit.take() {
            self.parameters = before;
        }
    }

    /// Whether a transaction that names no access mode is read-only.
    pub fn default_transaction_read_only(&self) -> bool {
        self.reported(DEFAULT_TRANSACTION_READ_ONLY) == "on"
    }

    /// The value the client is told for one of [`REPORTED_PARAMETERS`].
    pub fn reported(&self, name: &str) -> &str {
        let unset = match name {
            DEFAULT_TRANSACTION_READ_ONLY => "off",
            SEARCH_PATH => DEFAULT_SEARCH_PATH,
            _ => "",
        };
        self.parameters.get(name).map_or(unset, String::as_str)
    }

    /// Get a session parameter
    pub fn get_parameter(&self, name: &str) -> Option<&String> {
        self.parameters.get(name)
    }

    /// The schemas that this connection's unqualified names are looked up in.
    pub(super) fn search_path(&self) -> SearchPath {
        // Only a path that parses is ever stored.
        self.parameters
            .get(SEARCH_PATH)
            .and_then(|text| SearchPath::parse(text).ok())
            .unwrap_or_default()
    }

    /// TD-064 S1: the connection's catalog == account == tenant.
    ///
    /// Per the `catalog.schema.table` model the startup `database` name is the
    /// connection's catalog/tenant boundary. Empty (client sent no database)
    /// → `None`, so callers fall back to the legacy `proximadb.write.tenant_id`
    /// session var during the read/write-binding migration (S1 read-half;
    /// the write path is migrated separately).
    pub fn catalog_tenant(&self) -> Option<String> {
        let database = self.database.trim();
        (!database.is_empty()).then(|| database.to_string())
    }

    /// Start a transaction
    pub fn begin_transaction(&mut self) {
        self.transaction_state = TransactionState::InTransaction;
    }

    /// Commit a transaction
    pub fn commit_transaction(&mut self) {
        self.transaction_state = TransactionState::Idle;
    }

    /// Rollback a transaction
    pub fn rollback_transaction(&mut self) {
        self.transaction_state = TransactionState::Idle;
    }

    /// Mark transaction as failed
    pub fn fail_transaction(&mut self) {
        if self.transaction_state == TransactionState::InTransaction {
            self.transaction_state = TransactionState::Failed;
        }
    }
}

/// Session state
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SessionState {
    /// Initial startup
    Startup,
    /// Authenticating
    Authenticating,
    /// Ready for queries
    Ready,
    /// Processing a query
    Processing,
    /// Terminated
    Terminated,
}

/// Transaction state
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TransactionState {
    /// Not in transaction
    Idle,
    /// In active transaction
    InTransaction,
    /// Transaction failed
    Failed,
}

impl TransactionState {
    /// Get the PostgreSQL status byte
    pub fn status_byte(&self) -> char {
        match self {
            TransactionState::Idle => 'I',
            TransactionState::InTransaction => 'T',
            TransactionState::Failed => 'E',
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_session_manager() {
        let manager = SessionManager::new();

        let addr: SocketAddr = "127.0.0.1:12345".parse().unwrap();
        let session = manager.create_session(addr).await.unwrap();

        assert!(!session.id.is_empty());
        assert_eq!(manager.session_count().await, 1);

        manager.remove_session(&session.id).await;
        assert_eq!(manager.session_count().await, 0);
    }

    #[test]
    fn test_transaction_state() {
        let mut session = blank_session();

        assert_eq!(session.transaction_state.status_byte(), 'I');

        session.begin_transaction();
        assert_eq!(session.transaction_state, TransactionState::InTransaction);
        assert_eq!(session.transaction_state.status_byte(), 'T');

        session.fail_transaction();
        assert_eq!(session.transaction_state, TransactionState::Failed);
        assert_eq!(session.transaction_state.status_byte(), 'E');

        session.rollback_transaction();
        assert_eq!(session.transaction_state, TransactionState::Idle);
    }

    fn blank_session() -> Session {
        let client_addr = "127.0.0.1:5432".parse().unwrap();
        Session::new("test".to_string(), 1, 123, client_addr)
    }

    /// A transaction's `SET`s and `RESET`s are undone with it and kept with
    /// its commit; `RESET` restores what the startup packet set.
    #[test]
    fn parameters_follow_their_transaction_and_reset_to_startup() {
        let mut session = blank_session();
        session.start_with_parameter("application_name", "pool");
        session.set_parameter(DEFAULT_TRANSACTION_READ_ONLY, "on");
        session.keep_parameters();
        assert!(session.default_transaction_read_only());

        session.reset_all_parameters();
        session.set_parameter("application_name", "other");
        assert!(!session.default_transaction_read_only());
        session.revert_parameters();
        assert!(session.default_transaction_read_only());
        assert_eq!(session.reported("application_name"), "pool");

        session.set_parameter("application_name", "other");
        session.reset_parameter("application_name");
        session.reset_parameter(DEFAULT_TRANSACTION_READ_ONLY);
        session.keep_parameters();
        session.revert_parameters();
        assert_eq!(session.reported("application_name"), "pool");
        assert_eq!(session.reported(DEFAULT_TRANSACTION_READ_ONLY), "off");

        // SET LOCAL ends with its transaction; a later SET is the session's.
        session.set_local_parameter(DEFAULT_TRANSACTION_READ_ONLY, "on");
        session.set_local_parameter("application_name", "local");
        session.set_parameter("application_name", "kept");
        assert!(session.default_transaction_read_only());
        session.keep_parameters();
        assert!(!session.default_transaction_read_only());
        assert_eq!(session.reported("application_name"), "kept");
    }

    #[tokio::test]
    async fn cancel_query_requires_matching_backend_secret() {
        let manager = SessionManager::new();
        let session = manager
            .create_session("127.0.0.1:12345".parse().unwrap())
            .await
            .unwrap();

        assert!(
            !manager
                .cancel_query(session.process_id, session.secret_key ^ 1)
                .await
        );
        assert!(!session.cancellation_flag.load(Ordering::Relaxed));
        assert!(
            manager
                .cancel_query(session.process_id, session.secret_key)
                .await
        );
        assert!(session.cancellation_flag.load(Ordering::Relaxed));
    }

    #[test]
    fn the_search_path_of_a_transaction_ends_with_it() {
        let mut session = blank_session();
        assert_eq!(session.reported(SEARCH_PATH), "\"$user\", public");
        assert_eq!(session.search_path().current_schema(), Some("public"));

        session.start_with_parameter(SEARCH_PATH, "public");
        session.set_local_parameter(SEARCH_PATH, "");
        assert_eq!(session.reported(SEARCH_PATH), "");
        assert_eq!(session.search_path().current_schema(), None);
        session.reset_local_parameter(SEARCH_PATH);
        assert_eq!(session.reported(SEARCH_PATH), "public");
        session.set_local_parameter(SEARCH_PATH, "");
        session.keep_parameters();
        assert_eq!(session.reported(SEARCH_PATH), "public");

        session.set_parameter(SEARCH_PATH, "");
        session.keep_parameters();
        session.set_local_parameter(SEARCH_PATH, "public, pg_catalog");
        session.reset_local_parameter(SEARCH_PATH);
        assert_eq!(session.reported(SEARCH_PATH), "public");
        session.keep_parameters();
        assert_eq!(session.reported(SEARCH_PATH), "");
        session.reset_all_parameters();
        assert_eq!(session.reported(SEARCH_PATH), "public");
    }

    #[test]
    fn catalog_tenant_is_database_or_none() {
        let mut session = blank_session();
        // No database on startup → None (callers fall back to the write var).
        assert_eq!(session.catalog_tenant(), None);

        session.database = "acme".to_string();
        assert_eq!(session.catalog_tenant().as_deref(), Some("acme"));

        // Whitespace-only is treated as unset.
        session.database = "   ".to_string();
        assert_eq!(session.catalog_tenant(), None);
    }
}
