// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! Native pgwire TLS (`SSLRequest` upgrade via `tokio-rustls` + fail-closed
//! `tls_required`) end-to-end suite.
//!
//! Matrix:
//! 1. Plaintext server (`tls_acceptor = None`) answers `SSLRequest` with `'N'`
//!    and executes `SELECT 1`.
//! 2. TLS-enabled server answers `SSLRequest` with `'S'`, completes a real
//!    `tokio-rustls` handshake (`ClientConfig` trusting the ephemeral cert),
//!    and runs `SELECT 1`, `CREATE TABLE`, `INSERT`, and `SELECT` over TLS.
//! 3. `tls_required = true` rejects a plaintext `StartupMessage` (no
//!    `SSLRequest`) with PG `ErrorResponse` SQLSTATE `28000` and closes.
//! 4. Nested second `SSLRequest` inside an active TLS session is rejected
//!    fail-closed (SQLSTATE `08P01` + close).
//! 5. Repeated `SSLRequest` DoS loop when TLS is disabled (`'N'` followed by a
//!    second `SSLRequest`) is rejected fail-closed and the server stays healthy.
//! 6. Combined TLS + `PgwireAuthMode::ScramRequired`: valid credentials succeed
//!    over TLS, invalid credentials fail with `28P01`, and plaintext startup is
//!    rejected with `28000` before SCRAM.

use std::collections::HashMap;
use std::future::Future;
use std::io;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use proximadb::core::config::TlsConfig;
use proximadb::security::auth_service::{AuthenticationConfig, ScramUserConfig};
use proximadb::security::security_coordinator::{PgwireSecurityConfig, SecurityConfig};
use proximadb_tls::{CertificateConfig, CertificateManager};
use rustls::pki_types::ServerName;
use tempfile::TempDir;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, ReadBuf};
use tokio::net::TcpStream;

#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::{TestPgServer, rows};

const SSL_REQUEST_PACKET: [u8; 8] = [
    0x00, 0x00, 0x00, 0x08, // length = 8
    0x04, 0xd2, 0x16, 0x2f, // 80877103 (SSLRequest)
];

/// Minimal `tokio-postgres` TLS connector backed by `tokio-rustls` so the e2e
/// suite drives the real `tokio_postgres::connect` `SSLRequest` -> `'S'` ->
/// TLS -> `StartupMessage` -> query flow without extra Cargo dependencies.
#[derive(Clone)]
struct RustlsMakeTlsConnect {
    config: Arc<rustls::ClientConfig>,
}

struct RustlsTlsConnect {
    config: Arc<rustls::ClientConfig>,
    server_name: ServerName<'static>,
}

struct RustlsStream<S>(tokio_rustls::client::TlsStream<S>);

impl<S: AsyncRead + AsyncWrite + Unpin> AsyncRead for RustlsStream<S> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.0).poll_read(cx, buf)
    }
}

impl<S: AsyncRead + AsyncWrite + Unpin> AsyncWrite for RustlsStream<S> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.0).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.0).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.0).poll_shutdown(cx)
    }
}

impl<S: AsyncRead + AsyncWrite + Unpin> tokio_postgres::tls::TlsStream for RustlsStream<S> {
    fn channel_binding(&self) -> tokio_postgres::tls::ChannelBinding {
        tokio_postgres::tls::ChannelBinding::none()
    }
}

impl<S> tokio_postgres::tls::TlsConnect<S> for RustlsTlsConnect
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    type Stream = RustlsStream<S>;
    type Error = io::Error;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Stream, Self::Error>> + Send>>;

    fn connect(self, stream: S) -> Self::Future {
        let connector = tokio_rustls::TlsConnector::from(self.config);
        Box::pin(async move {
            let tls = connector.connect(self.server_name, stream).await?;
            Ok(RustlsStream(tls))
        })
    }
}

impl<S> tokio_postgres::tls::MakeTlsConnect<S> for RustlsMakeTlsConnect
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    type Stream = RustlsStream<S>;
    type TlsConnect = RustlsTlsConnect;
    type Error = rustls::pki_types::InvalidDnsNameError;

    fn make_tls_connect(&mut self, hostname: &str) -> Result<Self::TlsConnect, Self::Error> {
        let server_name = ServerName::try_from(hostname.to_owned())?;
        Ok(RustlsTlsConnect {
            config: self.config.clone(),
            server_name,
        })
    }
}

struct EphemeralCerts {
    _dir: TempDir,
    cert_path: String,
    key_path: String,
    client_config: Arc<rustls::ClientConfig>,
}

async fn generate_ephemeral_certs() -> EphemeralCerts {
    proximadb_tls::ensure_crypto_provider();
    let dir = TempDir::new().expect("tempdir for certs");
    let manager = CertificateManager::new(CertificateConfig::default(), dir.path().to_path_buf());
    manager
        .generate_and_save_certificates()
        .await
        .expect("generate ephemeral self-signed certs");

    let cert_path = manager.get_cert_path();
    let key_path = manager.get_key_path();
    let cert_pem = tokio::fs::read(&cert_path).await.expect("read cert pem");

    let mut root_store = rustls::RootCertStore::empty();
    let mut reader = io::Cursor::new(&cert_pem);
    let certs: Vec<_> = rustls_pemfile::certs(&mut reader)
        .collect::<Result<Vec<_>, _>>()
        .expect("parse cert pem");
    assert!(!certs.is_empty(), "generated cert pem must contain a cert");
    for cert in certs {
        root_store.add(cert).expect("add cert to root store");
    }

    let client_config = rustls::ClientConfig::builder()
        .with_root_certificates(root_store)
        .with_no_client_auth();

    EphemeralCerts {
        _dir: dir,
        cert_path: cert_path.to_string_lossy().into_owned(),
        key_path: key_path.to_string_lossy().into_owned(),
        client_config: Arc::new(client_config),
    }
}

fn build_scram_security(users: Vec<(&'static str, &'static str)>) -> SecurityConfig {
    let scram_users: HashMap<String, ScramUserConfig> = users
        .into_iter()
        .map(|(username, password)| {
            (
                username.to_string(),
                ScramUserConfig {
                    password: Some(password.to_string()),
                    verifier: None,
                    tenant_id: Some("proximadb".to_string()),
                    roles: Vec::new(),
                },
            )
        })
        .collect();
    SecurityConfig {
        enabled: true,
        authentication: AuthenticationConfig {
            enabled: false,
            scram_users,
            ..Default::default()
        },
        pgwire: PgwireSecurityConfig {
            auth: Some("password".to_string()),
        },
        ..Default::default()
    }
}

fn make_startup_packet(user: &str, database: &str) -> Vec<u8> {
    let mut params = Vec::new();
    params.extend_from_slice(b"user\0");
    params.extend_from_slice(user.as_bytes());
    params.push(0);
    params.extend_from_slice(b"database\0");
    params.extend_from_slice(database.as_bytes());
    params.push(0);
    params.push(0);

    let mut packet = Vec::with_capacity(8 + params.len());
    packet.extend_from_slice(&((8 + params.len()) as i32).to_be_bytes());
    packet.extend_from_slice(&196608i32.to_be_bytes());
    packet.extend_from_slice(&params);
    packet
}

/// Read a single PostgreSQL `ErrorResponse` ('E') frame from `stream` and
/// return `(sqlstate, message)`.
async fn read_error_response<S: AsyncRead + Unpin>(stream: &mut S) -> (String, String) {
    let mut header = [0u8; 5];
    tokio::time::timeout(Duration::from_secs(5), stream.read_exact(&mut header))
        .await
        .expect("timed out waiting for ErrorResponse header")
        .expect("failed to read ErrorResponse header");
    assert_eq!(
        header[0], b'E',
        "expected PostgreSQL ErrorResponse ('E'), got 0x{:02x}",
        header[0]
    );
    let len = i32::from_be_bytes(header[1..5].try_into().expect("4-byte len"));
    assert!(len >= 5, "ErrorResponse length must be >= 5, got {len}");
    let mut body = vec![0u8; (len - 4) as usize];
    tokio::time::timeout(Duration::from_secs(5), stream.read_exact(&mut body))
        .await
        .expect("timed out waiting for ErrorResponse body")
        .expect("failed to read ErrorResponse body");

    let mut code = String::new();
    let mut message = String::new();
    let mut idx = 0;
    while idx < body.len() {
        let field_type = body[idx];
        idx += 1;
        if field_type == 0 {
            break;
        }
        let end = body[idx..]
            .iter()
            .position(|&b| b == 0)
            .map(|rel| idx + rel)
            .unwrap_or(body.len());
        let value = String::from_utf8_lossy(&body[idx..end]).into_owned();
        idx = (end + 1).min(body.len());
        match field_type {
            b'C' => code = value,
            b'M' => message = value,
            _ => {}
        }
    }
    (code, message)
}

/// Assert that the server closed the connection after sending its error.
async fn assert_closed<S: AsyncRead + Unpin>(stream: &mut S) {
    let mut tail = [0u8; 16];
    let res = tokio::time::timeout(Duration::from_secs(5), stream.read(&mut tail))
        .await
        .expect("timed out waiting for server to close connection");
    match res {
        Ok(0) => {}
        Err(_) => {}
        Ok(n) => panic!("expected EOF after fatal ErrorResponse, read {n} extra bytes"),
    }
}

/// Retry raw TCP connects to `pg_port` until the pgwire accept loop is bound
/// (mirrors `TestPgServer::connect_with` so loaded CI runners don't flake on
/// startup races right after `/health` turns green).
async fn connect_tcp_ready(port: u16) -> TcpStream {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        match TcpStream::connect(("127.0.0.1", port)).await {
            Ok(sock) => return sock,
            Err(e) if tokio::time::Instant::now() < deadline => {
                let _ = e;
                tokio::time::sleep(Duration::from_millis(150)).await;
            }
            Err(e) => panic!("failed to connect to pg_port {port} within 10s: {e}"),
        }
    }
}

async fn connect_tls(
    port: u16,
    user: &str,
    password: Option<&str>,
    client_config: Arc<rustls::ClientConfig>,
) -> Result<tokio_postgres::Client, tokio_postgres::Error> {
    let mut conn_str =
        format!("host=127.0.0.1 port={port} user={user} dbname=proximadb sslmode=require");
    if let Some(pw) = password {
        conn_str.push_str(&format!(" password={pw}"));
    }
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let tls = RustlsMakeTlsConnect {
            config: client_config.clone(),
        };
        match tokio_postgres::connect(&conn_str, tls).await {
            Ok((client, conn)) => {
                tokio::spawn(async move {
                    let _ = conn.await;
                });
                return Ok(client);
            }
            // Retry transient transport startup races (ConnectionRefused /
            // ConnectionReset while the pgwire accept loop finishes binding),
            // but fail fast on any PostgreSQL DbError (e.g., 28P01 / 28000).
            Err(e) if e.as_db_error().is_none() && tokio::time::Instant::now() < deadline => {
                tokio::time::sleep(Duration::from_millis(150)).await;
            }
            Err(e) => return Err(e),
        }
    }
}

/// Write an 8-byte PostgreSQL `SSLRequest` packet and read the single-byte
/// negotiation reply (`b'S'` or `b'N'`).
async fn send_ssl_request(sock: &mut TcpStream) -> u8 {
    sock.write_all(&SSL_REQUEST_PACKET)
        .await
        .expect("write SSLRequest");
    let mut resp = [0u8; 1];
    tokio::time::timeout(Duration::from_secs(5), sock.read_exact(&mut resp))
        .await
        .expect("SSLRequest reply timeout")
        .expect("SSLRequest reply");
    resp[0]
}

#[test]
fn pgwire_tls_e2e_matrix() {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .thread_stack_size(8 * 1024 * 1024)
        .enable_all()
        .build()
        .expect("multi-thread test runtime")
        .block_on(pgwire_tls_e2e_matrix_impl());
}

async fn pgwire_tls_e2e_matrix_impl() {
    let certs = generate_ephemeral_certs().await;

    // ── Tests 1 & 5: Plaintext server (`tls_acceptor = None`) ────────────────
    let plain_server = TestPgServer::start().await.expect("plaintext server start");

    // Test 1a: raw `SSLRequest` receives `'N'`.
    {
        let mut sock = connect_tcp_ready(plain_server.pg_port).await;
        assert_eq!(
            send_ssl_request(&mut sock).await,
            b'N',
            "plaintext server must answer SSLRequest with 'N'"
        );
    }

    // Test 1b: `tokio_postgres` with `sslmode=prefer` negotiates `'N'` and runs `SELECT 1`.
    {
        let conn_str = format!(
            "host=127.0.0.1 port={} user=postgres dbname=proximadb sslmode=prefer",
            plain_server.pg_port
        );
        let tls = RustlsMakeTlsConnect {
            config: certs.client_config.clone(),
        };
        let (client, conn) = tokio_postgres::connect(&conn_str, tls)
            .await
            .expect("sslmode=prefer against plaintext server must succeed");
        let task = tokio::spawn(async move {
            let _ = conn.await;
        });
        assert_eq!(rows(&client, "SELECT 1").await, vec![vec!["1".to_string()]]);
        drop(client);
        task.abort();
    }

    // Test 5: Repeated `SSLRequest` DoS loop when TLS is disabled (`'N'` + 2nd `SSLRequest`)
    // must be rejected fail-closed and leave the server healthy.
    {
        let mut sock = TcpStream::connect(("127.0.0.1", plain_server.pg_port))
            .await
            .expect("connect plain for repeated SSLRequest");
        assert_eq!(send_ssl_request(&mut sock).await, b'N');

        // Second SSLRequest on the same connection must fail closed.
        sock.write_all(&SSL_REQUEST_PACKET)
            .await
            .expect("write second SSLRequest");
        let (code, _msg) = read_error_response(&mut sock).await;
        assert_eq!(
            code, "08P01",
            "repeated SSLRequest must be rejected with SQLSTATE 08P01"
        );
        assert_closed(&mut sock).await;

        // Server remains healthy and accepts subsequent normal connections.
        let client = plain_server
            .connect()
            .await
            .expect("server must accept new connections after rejected SSLRequest loop");
        assert_eq!(rows(&client, "SELECT 1").await, vec![vec!["1".to_string()]]);
    }

    drop(plain_server);

    // ── Tests 2, 3 & 4: TLS-enabled server (`tls_required = true`) ───────────
    let cert_for_tls = certs.cert_path.clone();
    let key_for_tls = certs.key_path.clone();
    let tls_server = TestPgServer::start_with(move |cfg| {
        cfg.tls = Some(TlsConfig {
            enabled: true,
            cert_file: Some(cert_for_tls),
            key_file: Some(key_for_tls),
            bind_interface: None,
        });
    })
    .await
    .expect("TLS server start");

    // Test 2: Real `SSLRequest` -> `'S'` -> `tokio-rustls` handshake ->
    // `SELECT 1`, `CREATE TABLE`, `INSERT`, `SELECT` over TLS.
    {
        let client = connect_tls(
            tls_server.pg_port,
            "postgres",
            None,
            certs.client_config.clone(),
        )
        .await
        .expect("TLS connection must succeed");

        assert_eq!(rows(&client, "SELECT 1").await, vec![vec!["1".to_string()]]);

        client
            .simple_query("CREATE TABLE tls_items (id BIGINT PRIMARY KEY, label VARCHAR)")
            .await
            .expect("CREATE TABLE over TLS");
        client
            .simple_query("INSERT INTO tls_items (id, label) VALUES (1, 'encrypted')")
            .await
            .expect("INSERT over TLS");
        assert_eq!(
            rows(&client, "SELECT id, label FROM tls_items WHERE id = 1").await,
            vec![vec!["1".to_string(), "encrypted".to_string()]]
        );
    }

    // Test 3a: Raw plaintext `StartupMessage` (no `SSLRequest`) rejected with
    // SQLSTATE `28000` and closed.
    {
        let mut sock = TcpStream::connect(("127.0.0.1", tls_server.pg_port))
            .await
            .expect("connect raw to TLS server");
        let startup = make_startup_packet("postgres", "proximadb");
        sock.write_all(&startup)
            .await
            .expect("write plaintext StartupMessage");
        let (code, message) = read_error_response(&mut sock).await;
        assert_eq!(
            code, "28000",
            "plaintext StartupMessage with tls_required must fail with SQLSTATE 28000, got: {code} ({message})"
        );
        assert!(
            message.contains("TLS connection required"),
            "unexpected error message: {message}"
        );
        assert_closed(&mut sock).await;
    }

    // Test 3b: `tokio_postgres` with `sslmode=disable` surfaces SQLSTATE `28000`.
    {
        let conn_str = format!(
            "host=127.0.0.1 port={} user=postgres dbname=proximadb sslmode=disable",
            tls_server.pg_port
        );
        let err = tokio_postgres::connect(&conn_str, tokio_postgres::NoTls)
            .await
            .map(|_| ())
            .expect_err("sslmode=disable must be rejected when tls_required=true");
        let db = err
            .as_db_error()
            .expect("plaintext rejection must surface PG ErrorResponse");
        assert_eq!(db.code().code(), "28000");
    }

    // Test 4: Nested second `SSLRequest` inside an active TLS session is rejected fail-closed.
    {
        let mut sock = TcpStream::connect(("127.0.0.1", tls_server.pg_port))
            .await
            .expect("connect raw for nested SSLRequest");
        assert_eq!(
            send_ssl_request(&mut sock).await,
            b'S',
            "TLS server must answer SSLRequest with 'S'"
        );

        let connector = tokio_rustls::TlsConnector::from(certs.client_config.clone());
        let server_name = ServerName::try_from("127.0.0.1".to_owned()).expect("server name");
        let mut tls_stream =
            tokio::time::timeout(Duration::from_secs(5), connector.connect(server_name, sock))
                .await
                .expect("TLS handshake timeout")
                .expect("TLS handshake");

        // Send a nested SSLRequest INSIDE the encrypted TLS stream.
        tls_stream
            .write_all(&SSL_REQUEST_PACKET)
            .await
            .expect("write nested SSLRequest over TLS");
        tls_stream.flush().await.expect("flush nested SSLRequest");

        let (code, _msg) = read_error_response(&mut tls_stream).await;
        assert_eq!(
            code, "08P01",
            "nested SSLRequest inside TLS must be rejected with SQLSTATE 08P01"
        );
        assert_closed(&mut tls_stream).await;

        // Server stays healthy after rejecting nested SSLRequest.
        let client = connect_tls(
            tls_server.pg_port,
            "postgres",
            None,
            certs.client_config.clone(),
        )
        .await
        .expect("TLS server must remain healthy after rejecting nested SSLRequest");
        assert_eq!(rows(&client, "SELECT 1").await, vec![vec!["1".to_string()]]);
    }

    drop(tls_server);

    // ── Test 6: Combined TLS + `PgwireAuthMode::ScramRequired` ───────────────
    let cert_for_scram = certs.cert_path.clone();
    let key_for_scram = certs.key_path.clone();
    let tls_scram_server = TestPgServer::start_with(move |cfg| {
        cfg.tls = Some(TlsConfig {
            enabled: true,
            cert_file: Some(cert_for_scram),
            key_file: Some(key_for_scram),
            bind_interface: None,
        });
        cfg.security = Some(build_scram_security(vec![("postgres", "s3cret")]));
    })
    .await
    .expect("TLS + SCRAM server start");

    // 6a. Valid credentials over TLS succeed.
    {
        let client = connect_tls(
            tls_scram_server.pg_port,
            "postgres",
            Some("s3cret"),
            certs.client_config.clone(),
        )
        .await
        .expect("TLS + valid SCRAM credentials must succeed");
        assert_eq!(rows(&client, "SELECT 1").await, vec![vec!["1".to_string()]]);
    }

    // 6b. Invalid credentials over TLS fail with SQLSTATE `28P01`.
    {
        let err = connect_tls(
            tls_scram_server.pg_port,
            "postgres",
            Some("wrong-password"),
            certs.client_config.clone(),
        )
        .await
        .expect_err("TLS + wrong SCRAM password must fail");
        let db = err
            .as_db_error()
            .expect("wrong SCRAM password over TLS must return PG ErrorResponse");
        assert_eq!(db.code().code(), "28P01");
    }

    // 6c. Plaintext startup even with valid credentials is rejected with
    // SQLSTATE `28000` BEFORE SCRAM runs.
    {
        let conn_str = format!(
            "host=127.0.0.1 port={} user=postgres password=s3cret dbname=proximadb sslmode=disable",
            tls_scram_server.pg_port
        );
        let err = tokio_postgres::connect(&conn_str, tokio_postgres::NoTls)
            .await
            .map(|_| ())
            .expect_err("plaintext connect must be rejected before SCRAM when TLS is required");
        let db = err
            .as_db_error()
            .expect("plaintext rejection must return PG ErrorResponse");
        assert_eq!(
            db.code().code(),
            "28000",
            "plaintext rejection must occur BEFORE SCRAM with SQLSTATE 28000, got: {db}"
        );
    }
}
