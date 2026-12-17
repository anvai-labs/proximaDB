//! pgwire ParameterDescription for open `$N` parameters, NoData for a statement
//! without a result, and the ParameterStatus values PostgreSQL sends at
//! startup (end-to-end, on the raw wire).
//!
//! asyncpg and pgx send Parse with no parameter OIDs and encode each value by
//! the OID the server reports; with every open parameter reported as `text`,
//! asyncpg refused an integer argument client-side and pgx could not find an
//! encode plan. PostgreSQL 19.0 — the oracle, recorded by
//! `scripts/pgwire_drivers/pgwire_probe.py` into
//! `scripts/pgwire_drivers/fixture_postgresql.json` — deduces a
//! parameter's type from a cast on it, from the expression it is compared or
//! combined with, and from the column an INSERT writes into, and refuses what
//! it cannot deduce. These tests hold the server to those answers, and to
//! NoData (`n`) where it sent an empty RowDescription (`T 0`) for `SET`,
//! `CREATE TABLE`, `BEGIN` and the empty statement, which PostgreSQL never does.

use std::net::TcpListener;
use std::time::Duration;

use proximadb::core::Config;
use proximadb::database::ProximaDB;
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::time::sleep;

const TABLE: &str = "probe_types";
const CREATE_TABLE: &str = "CREATE TABLE probe_types (id INT PRIMARY KEY, big BIGINT, \
     fl DOUBLE PRECISION, flag BOOLEAN, name TEXT, ts TIMESTAMP, u UUID)";
const UUID: &str = "6f9097c1-4c5a-4b9f-8a6e-2d3f1b0c9e11";

// PostgreSQL type OIDs, as ParameterDescription reports them.
const BOOL: i32 = 16;
const BYTEA: i32 = 17;
const INT8: i32 = 20;
const INT2: i32 = 21;
const INT4: i32 = 23;
const TEXT: i32 = 25;
const JSON: i32 = 114;
const BPCHAR: i32 = 1042;
const VARCHAR: i32 = 1043;
const FLOAT4: i32 = 700;
const FLOAT8: i32 = 701;
const DATE: i32 = 1082;
const TIME: i32 = 1083;
const TIMESTAMP: i32 = 1114;
const TIMESTAMPTZ: i32 = 1184;
const INTERVAL: i32 = 1186;
const NUMERIC: i32 = 1700;
const UUID_OID: i32 = 2950;
const JSONB: i32 = 3802;

struct PgServer {
    pg_port: u16,
    db: Option<ProximaDB>,
    _tmp: TempDir,
}

impl PgServer {
    async fn start() -> anyhow::Result<Self> {
        let bind = || TcpListener::bind("127.0.0.1:0");
        let held = [bind()?, bind()?, bind()?, bind()?];
        let mut ports = [0u16; 4];
        for (port, listener) in ports.iter_mut().zip(&held) {
            *port = listener.local_addr()?.port();
        }
        let [pg_port, rest_port, grpc_port, flight_port] = ports;
        let tmp = TempDir::new()?;
        let mut config = Config::default();
        config.server.bind_address = "127.0.0.1".to_string();
        config.server.port = rest_port;
        config.server.data_dir = tmp.path().to_path_buf();
        config.api.rest_port = rest_port;
        config.api.grpc_port = grpc_port;
        config.api.arrow_flight_port = flight_port;
        config.api.unified_mode = false;
        config.api.pg_port = Some(pg_port);
        config.storage.storage_locations = vec![proximadb::core::config::StorageLocation {
            url: format!("file://{}", tmp.path().display()),
            ..Default::default()
        }];
        config.storage.metadata_url = format!("file://{}/metadata", tmp.path().display());
        config.storage.wal_config.write_buffer_directory =
            format!("file://{}/wal", tmp.path().display());
        let mut db = ProximaDB::new(config).await?;
        drop(held);
        db.start().await?;
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(2))
            .no_proxy()
            .build()?;
        let health = format!("http://127.0.0.1:{rest_port}/health");
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        while !matches!(http.get(&health).send().await, Ok(r) if r.status().is_success()) {
            anyhow::ensure!(std::time::Instant::now() < deadline, "REST health timeout");
            sleep(Duration::from_millis(100)).await;
        }
        sleep(Duration::from_millis(200)).await;
        Ok(Self {
            pg_port,
            db: Some(db),
            _tmp: tmp,
        })
    }
}

impl Drop for PgServer {
    fn drop(&mut self) {
        if let Some(mut db) = self.db.take() {
            tokio::spawn(async move {
                let _ = db.shutdown().await;
            });
        }
    }
}

/// One message as the server sent it: tag and body.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Msg(u8, Vec<u8>);

impl Msg {
    /// The first NUL-terminated string of the body (a CommandComplete's tag).
    fn text(&self) -> String {
        let end = self.1.iter().position(|b| *b == 0).unwrap_or(self.1.len());
        String::from_utf8_lossy(&self.1[..end]).into_owned()
    }

    /// The `M` field of an ErrorResponse.
    fn message(&self) -> String {
        self.field(b'M')
    }

    /// The SQLSTATE of an ErrorResponse.
    fn sqlstate(&self) -> String {
        self.field(b'C')
    }

    fn field(&self, wanted: u8) -> String {
        let body = &self.1;
        let mut at = 0;
        while at < body.len() && body[at] != 0 {
            let field = body[at];
            at += 1;
            let end = body[at..].iter().position(|b| *b == 0).unwrap_or(0) + at;
            if field == wanted {
                return String::from_utf8_lossy(&body[at..end]).into_owned();
            }
            at = end + 1;
        }
        String::new()
    }

    /// The OIDs of a ParameterDescription.
    fn oids(&self) -> Vec<i32> {
        let count = i16::from_be_bytes([self.1[0], self.1[1]]) as usize;
        (0..count)
            .map(|i| {
                let at = 2 + 4 * i;
                i32::from_be_bytes(self.1[at..at + 4].try_into().expect("an i32"))
            })
            .collect()
    }
}

/// One frontend connection speaking the protocol itself.
struct Wire {
    stream: tokio::net::TcpStream,
    /// The messages the server sent before its first ReadyForQuery.
    startup: Vec<Msg>,
}

impl Wire {
    /// Start up as the test server's user, with `application_name` when given.
    async fn connect(server: &PgServer, application_name: Option<&str>) -> Self {
        use tokio::net::TcpStream;
        let mut stream = TcpStream::connect(("127.0.0.1", server.pg_port))
            .await
            .expect("pgwire connect");
        let mut parameters = vec![b"user\0postgres\0database\0proximadb\0".to_vec()];
        if let Some(name) = application_name {
            parameters.push(format!("application_name\0{name}\0").into_bytes());
        }
        let body: Vec<u8> = std::iter::once(196_608i32.to_be_bytes().to_vec())
            .chain(parameters)
            .chain(std::iter::once(vec![0]))
            .flatten()
            .collect();
        let mut head = ((body.len() + 4) as i32).to_be_bytes().to_vec();
        head.extend(body);
        stream.write_all(&head).await.expect("startup");
        let mut wire = Self {
            stream,
            startup: Vec::new(),
        };
        wire.startup = wire.until_ready().await;
        assert!(
            wire.startup.iter().all(|m| m.0 != b'E'),
            "startup refused: {:?}",
            wire.startup
        );
        wire
    }

    async fn send(&mut self, tag: u8, body: &[u8]) {
        let mut frame = vec![tag];
        frame.extend_from_slice(&((body.len() + 4) as i32).to_be_bytes());
        frame.extend_from_slice(body);
        self.stream
            .write_all(&frame)
            .await
            .expect("frontend message");
    }

    async fn until_ready(&mut self) -> Vec<Msg> {
        let mut messages = Vec::new();
        loop {
            let mut head = [0u8; 5];
            self.stream
                .read_exact(&mut head)
                .await
                .expect("message head");
            let length = i32::from_be_bytes(head[1..5].try_into().expect("an i32")) - 4;
            let mut body = vec![0u8; length.max(0) as usize];
            self.stream
                .read_exact(&mut body)
                .await
                .expect("message body");
            let ready = head[0] == b'Z';
            messages.push(Msg(head[0], body));
            if ready {
                return messages;
            }
        }
    }

    /// Write the messages, then Sync, and read to ReadyForQuery.
    async fn round_trip(&mut self, messages: &[(u8, Vec<u8>)]) -> Vec<Msg> {
        for (tag, body) in messages {
            self.send(*tag, body).await;
        }
        self.send(b'S', &[]).await;
        self.until_ready().await
    }

    async fn simple(&mut self, sql: &str) -> Vec<Msg> {
        self.send(b'Q', &format!("{sql}\0").into_bytes()).await;
        self.until_ready().await
    }
}

fn cstr(text: &str) -> Vec<u8> {
    let mut bytes = text.as_bytes().to_vec();
    bytes.push(0);
    bytes
}

/// Parse the unnamed statement, declaring `declared` parameter OIDs.
fn parse(sql: &str, declared: &[i32]) -> (u8, Vec<u8>) {
    let mut body = cstr("");
    body.extend(cstr(sql));
    body.extend_from_slice(&(declared.len() as i16).to_be_bytes());
    for oid in declared {
        body.extend_from_slice(&oid.to_be_bytes());
    }
    (b'P', body)
}

/// Describe the unnamed statement (`S`) or the unnamed portal (`P`).
fn describe(kind: u8) -> (u8, Vec<u8>) {
    (b'D', vec![kind, 0])
}

/// Bind the unnamed statement to the unnamed portal: every parameter in
/// `format` (0 text, 1 binary), text results.
fn bind(values: &[Option<Vec<u8>>], format: i16) -> (u8, Vec<u8>) {
    let mut body = cstr("");
    body.extend(cstr(""));
    body.extend_from_slice(&1i16.to_be_bytes());
    body.extend_from_slice(&format.to_be_bytes());
    body.extend_from_slice(&(values.len() as i16).to_be_bytes());
    for value in values {
        match value {
            None => body.extend_from_slice(&(-1i32).to_be_bytes()),
            Some(bytes) => {
                body.extend_from_slice(&(bytes.len() as i32).to_be_bytes());
                body.extend_from_slice(bytes);
            }
        }
    }
    body.extend_from_slice(&0i16.to_be_bytes());
    (b'B', body)
}

fn execute() -> (u8, Vec<u8>) {
    let mut body = cstr("");
    body.extend_from_slice(&0i32.to_be_bytes());
    (b'E', body)
}

/// The ParameterDescription OIDs of a Parse/Describe, or the SQLSTATE of the
/// Parse's refusal.
fn parameter_oids(messages: &[Msg]) -> Result<Vec<i32>, String> {
    if let Some(error) = messages.iter().find(|m| m.0 == b'E') {
        return Err(error.sqlstate());
    }
    Ok(messages
        .iter()
        .find(|m| m.0 == b't')
        .map(Msg::oids)
        .expect("a ParameterDescription"))
}

fn tags(messages: &[Msg]) -> Vec<u8> {
    messages.iter().map(|m| m.0).collect()
}

/// Every RowDescription (`T <fields>`) and NoData (`n`), in order.
fn describe_kinds(messages: &[Msg]) -> Vec<String> {
    messages
        .iter()
        .filter(|m| matches!(m.0, b'T' | b'n'))
        .map(|m| {
            if m.0 == b'n' {
                "n".to_string()
            } else {
                format!("T {}", i16::from_be_bytes([m.1[0], m.1[1]]))
            }
        })
        .collect()
}

fn data_rows(messages: &[Msg]) -> Vec<Vec<Option<String>>> {
    messages
        .iter()
        .filter(|m| m.0 == b'D')
        .map(|m| {
            let count = i16::from_be_bytes([m.1[0], m.1[1]]) as usize;
            let mut at = 2;
            (0..count)
                .map(|_| {
                    let length = i32::from_be_bytes(m.1[at..at + 4].try_into().expect("an i32"));
                    at += 4;
                    if length < 0 {
                        None
                    } else {
                        let cell =
                            String::from_utf8_lossy(&m.1[at..at + length as usize]).into_owned();
                        at += length as usize;
                        Some(cell)
                    }
                })
                .collect()
        })
        .collect()
}

fn binary_int4(value: i32) -> Vec<u8> {
    value.to_be_bytes().to_vec()
}

fn binary_int8(value: i64) -> Vec<u8> {
    value.to_be_bytes().to_vec()
}

fn binary_float8(value: f64) -> Vec<u8> {
    value.to_be_bytes().to_vec()
}

/// Microseconds from 2000-01-01 to `2024-01-02 03:04:05`: 24 years with six
/// leap days (2000, 2004, 2008, 2012, 2016, 2020) and one more day.
fn binary_timestamp() -> Vec<u8> {
    let days = 24 * 365 + 6 + 1;
    let seconds = days * 86_400 + 3 * 3_600 + 4 * 60 + 5;
    binary_int8(seconds * 1_000_000)
}

fn uuid_bytes() -> Vec<u8> {
    UUID.bytes()
        .filter(|b| *b != b'-')
        .collect::<Vec<_>>()
        .chunks(2)
        .map(|pair| {
            u8::from_str_radix(std::str::from_utf8(pair).expect("hex"), 16).expect("a hex digit")
        })
        .collect()
}

async fn seeded(server: &PgServer) -> Wire {
    let mut wire = Wire::connect(server, None).await;
    for sql in [
        format!("DROP TABLE IF EXISTS {TABLE}"),
        CREATE_TABLE.to_string(),
        format!(
            "INSERT INTO {TABLE} (id, big, fl, flag, name, ts, u) VALUES \
             (7, 5000000000, 2.5, true, 'seed', '2024-01-02 03:04:05', '{UUID}')"
        ),
    ] {
        let messages = wire.simple(&sql).await;
        assert!(
            messages.iter().all(|m| m.0 != b'E'),
            "`{sql}` failed: {messages:?}"
        );
    }
    wire
}

/// The PostgreSQL 19.0 answers for a Parse with no declared types, as
/// (statement, ParameterDescription OIDs). Each group is one rule of the
/// analyzer; `probe_types` has the columns of `CREATE_TABLE`.
fn postgresql_cases() -> Vec<(&'static str, Vec<i32>)> {
    vec![
        // A parameter on its own in a target list is text; a cast names its type.
        ("SELECT $1", vec![TEXT]),
        ("SELECT $1, $2", vec![TEXT, TEXT]),
        ("SELECT $1::int4", vec![INT4]),
        ("SELECT $1::int", vec![INT4]),
        ("SELECT $1::integer", vec![INT4]),
        ("SELECT $1::int2", vec![INT2]),
        ("SELECT $1::smallint", vec![INT2]),
        ("SELECT $1::bigint", vec![INT8]),
        ("SELECT $1::float4", vec![FLOAT4]),
        ("SELECT $1::real", vec![FLOAT4]),
        ("SELECT $1::float8", vec![FLOAT8]),
        ("SELECT $1::double precision", vec![FLOAT8]),
        ("SELECT $1::numeric", vec![NUMERIC]),
        ("SELECT $1::decimal", vec![NUMERIC]),
        ("SELECT $1::boolean", vec![BOOL]),
        ("SELECT $1::text", vec![TEXT]),
        ("SELECT $1::varchar", vec![VARCHAR]),
        ("SELECT $1::varchar(10)", vec![VARCHAR]),
        ("SELECT $1::char", vec![BPCHAR]),
        ("SELECT $1::bpchar", vec![BPCHAR]),
        ("SELECT $1::timestamp", vec![TIMESTAMP]),
        ("SELECT $1::timestamptz", vec![TIMESTAMPTZ]),
        ("SELECT $1::date", vec![DATE]),
        ("SELECT $1::time", vec![TIME]),
        ("SELECT $1::uuid", vec![UUID_OID]),
        ("SELECT $1::bytea", vec![BYTEA]),
        ("SELECT $1::json", vec![JSON]),
        ("SELECT $1::jsonb", vec![JSONB]),
        ("SELECT CAST($1 AS integer)", vec![INT4]),
        ("SELECT CAST($1 AS varchar(5))", vec![VARCHAR]),
        ("SELECT ($1)", vec![TEXT]),
        ("SELECT $1::int4::text", vec![INT4]),
        ("SELECT CAST($1 AS text)::int4", vec![TEXT]),
        ("SELECT -$1::int4", vec![INT4]),
        // The first determination wins; a later reference inherits it.
        ("SELECT $1::int4, $1::integer", vec![INT4]),
        ("SELECT $1::int4, $1::text", vec![INT4]),
        ("SELECT $1::int4, $1::int8", vec![INT4]),
        ("SELECT $1::int4, $1", vec![INT4]),
        ("SELECT $1 + 1, $1", vec![INT4]),
        ("SELECT $1::int4, $1 + 1", vec![INT4]),
        ("SELECT $1, $2::int4, $1", vec![TEXT, INT4]),
        // A binary operator takes the known operand's type.
        ("SELECT 1 + $1", vec![INT4]),
        ("SELECT $1 + 1", vec![INT4]),
        ("SELECT $1 - 1", vec![INT4]),
        ("SELECT $1 * 2", vec![INT4]),
        ("SELECT $1 / 2", vec![INT4]),
        ("SELECT $1 % 2", vec![INT4]),
        ("SELECT $1 + 1.5", vec![NUMERIC]),
        ("SELECT $1 + 1.0", vec![NUMERIC]),
        ("SELECT $1 + 1e0", vec![NUMERIC]),
        ("SELECT $1 + 1::bigint", vec![INT8]),
        ("SELECT $1 + 1::int2", vec![INT2]),
        ("SELECT $1 = 1", vec![INT4]),
        ("SELECT $1 = 'x'", vec![TEXT]),
        ("SELECT $1 = true", vec![BOOL]),
        ("SELECT $1 = 1.5", vec![NUMERIC]),
        ("SELECT $1 = 1::bigint", vec![INT8]),
        ("SELECT 1 = $1", vec![INT4]),
        ("SELECT $1 <> 2", vec![INT4]),
        ("SELECT $1 < 5", vec![INT4]),
        ("SELECT $1 > 'a'", vec![TEXT]),
        ("SELECT $1 = now()", vec![TIMESTAMPTZ]),
        ("SELECT $1 = current_date", vec![DATE]),
        ("SELECT $1 + interval '1 day'", vec![INTERVAL]),
        ("SELECT $1 = 'x'::varchar", vec![TEXT]),
        ("SELECT $1 = 'x'::bpchar", vec![BPCHAR]),
        ("SELECT $1 = '1'::jsonb", vec![JSONB]),
        ("SELECT $1 = '1'::bytea", vec![BYTEA]),
        ("SELECT $1 + $2::int4", vec![INT4, INT4]),
        ("SELECT $1::int4 + $2", vec![INT4, INT4]),
        ("SELECT $1 = $2::int4", vec![INT4, INT4]),
        ("SELECT $1::date + 1", vec![DATE]),
        // Both operands open: comparisons, `||` and the pattern matches are text.
        ("SELECT $1 = $2", vec![TEXT, TEXT]),
        ("SELECT $1 < $2", vec![TEXT, TEXT]),
        ("SELECT $1 <> $2", vec![TEXT, TEXT]),
        ("SELECT $1 || $2", vec![TEXT, TEXT]),
        ("SELECT $1 || 'x'", vec![TEXT]),
        ("SELECT $1 || 1", vec![TEXT]),
        ("SELECT $1 LIKE 'a%'", vec![TEXT]),
        ("SELECT $1 ILIKE $2", vec![TEXT, TEXT]),
        ("SELECT $1 NOT LIKE 'a%'", vec![TEXT]),
        ("SELECT $1 SIMILAR TO 'a%'", vec![TEXT]),
        // Boolean contexts.
        ("SELECT $1 AND true", vec![BOOL]),
        ("SELECT $1 OR false", vec![BOOL]),
        ("SELECT NOT $1", vec![BOOL]),
        ("SELECT $1 IS TRUE", vec![BOOL]),
        ("SELECT 1 WHERE $1", vec![BOOL]),
        ("SELECT 1 WHERE $1 = 1", vec![INT4]),
        ("SELECT 1 WHERE $1 IS TRUE", vec![BOOL]),
        ("SELECT 1 WHERE $1::int = 1", vec![INT4]),
        ("SELECT 1 FROM probe_types HAVING $1", vec![BOOL]),
        ("SELECT CASE WHEN $1 THEN 1 ELSE 2 END", vec![BOOL]),
        // A common type for a list.
        ("SELECT $1 IS DISTINCT FROM 1", vec![INT4]),
        ("SELECT $1 IN (1, 2)", vec![INT4]),
        ("SELECT $1 IN (1, 2.5)", vec![NUMERIC]),
        ("SELECT $1 IN (1, 2.5, 3::float8)", vec![FLOAT8]),
        ("SELECT $1 IN (1, 2::int8)", vec![INT8]),
        ("SELECT $1 IN ($2)", vec![TEXT, TEXT]),
        ("SELECT $1 IN ('a', 'b')", vec![TEXT]),
        ("SELECT $1 NOT IN (1, 2)", vec![INT4]),
        ("SELECT $1 BETWEEN 1 AND 10", vec![INT4]),
        ("SELECT $1 BETWEEN 'a' AND 'b'", vec![TEXT]),
        ("SELECT $1 NOT BETWEEN 1 AND 10", vec![INT4]),
        ("SELECT coalesce($1, 1)", vec![INT4]),
        ("SELECT coalesce($1, $2)", vec![TEXT, TEXT]),
        ("SELECT coalesce($1, 'x')", vec![TEXT]),
        ("SELECT coalesce($1, 'x'::varchar)", vec![VARCHAR]),
        ("SELECT coalesce($1, 2::int8)", vec![INT8]),
        ("SELECT coalesce($1, 1, 2.5)", vec![NUMERIC]),
        ("SELECT greatest($1, 2)", vec![INT4]),
        ("SELECT CASE WHEN true THEN $1 ELSE 2 END", vec![INT4]),
        ("SELECT CASE WHEN true THEN $1 ELSE 'x' END", vec![TEXT]),
        ("SELECT CASE WHEN true THEN 2 ELSE $1 END", vec![INT4]),
        ("SELECT CASE WHEN true THEN $1 ELSE 2.5 END", vec![NUMERIC]),
        ("SELECT $1 UNION SELECT 1", vec![INT4]),
        ("SELECT 1 UNION SELECT $1", vec![INT4]),
        ("SELECT $1 UNION SELECT $2", vec![TEXT, TEXT]),
        ("SELECT $1 UNION ALL SELECT $2", vec![TEXT, TEXT]),
        ("VALUES ($1)", vec![TEXT]),
        ("VALUES (1), ($1)", vec![INT4]),
        ("VALUES ('a'), ($1)", vec![TEXT]),
        ("VALUES ($1, $2)", vec![TEXT, TEXT]),
        ("SELECT ARRAY[$1]", vec![TEXT]),
        ("SELECT $1 = ANY (ARRAY[1, 2])", vec![INT4]),
        ("SELECT $1::bytea || $2::bytea", vec![BYTEA, BYTEA]),
        // Functions: the string functions take text, the numeric ones double
        // precision, as PostgreSQL resolves an unknown argument.
        ("SELECT lower($1)", vec![TEXT]),
        ("SELECT upper($1)", vec![TEXT]),
        ("SELECT trim($1)", vec![TEXT]),
        ("SELECT length($1)", vec![TEXT]),
        ("SELECT char_length($1)", vec![TEXT]),
        ("SELECT substring($1, 1, 2)", vec![TEXT]),
        ("SELECT abs($1) + 1", vec![FLOAT8]),
        ("SELECT round($1)", vec![FLOAT8]),
        ("SELECT floor($1)", vec![FLOAT8]),
        ("SELECT $1 AT TIME ZONE 'UTC'", vec![TIMESTAMPTZ]),
        // Clauses that name a type.
        ("SELECT 1 ORDER BY $1", vec![TEXT]),
        ("SELECT 1 LIMIT $1", vec![INT8]),
        ("SELECT 1 OFFSET $1", vec![INT8]),
        ("SELECT 1 LIMIT $1::int", vec![INT4]),
        ("SELECT 1 LIMIT $1 OFFSET $1", vec![INT8]),
        // A column types the parameter it is compared with.
        ("SELECT id FROM probe_types WHERE id = $1", vec![INT4]),
        ("SELECT id FROM probe_types WHERE id = $1::int4", vec![INT4]),
        (
            "SELECT id FROM probe_types WHERE id = $1::bigint",
            vec![INT8],
        ),
        ("SELECT id FROM probe_types WHERE big = $1", vec![INT8]),
        ("SELECT id FROM probe_types WHERE fl = $1", vec![FLOAT8]),
        ("SELECT id FROM probe_types WHERE flag = $1", vec![BOOL]),
        ("SELECT id FROM probe_types WHERE name = $1", vec![TEXT]),
        ("SELECT id FROM probe_types WHERE ts = $1", vec![TIMESTAMP]),
        ("SELECT id FROM probe_types WHERE u = $1", vec![UUID_OID]),
        ("SELECT id FROM probe_types WHERE ID = $1", vec![INT4]),
        (
            "SELECT id FROM probe_types WHERE id > $1 ORDER BY id",
            vec![INT4],
        ),
        (
            "SELECT id FROM probe_types WHERE id > $1::bigint ORDER BY id",
            vec![INT8],
        ),
        ("SELECT id FROM probe_types WHERE $1 = id", vec![INT4]),
        ("SELECT id FROM probe_types WHERE id + 1 = $1", vec![INT4]),
        ("SELECT id FROM probe_types WHERE id = $1 + 1", vec![INT4]),
        (
            "SELECT id FROM probe_types WHERE id = $1 AND big = $2",
            vec![INT4, INT8],
        ),
        (
            "SELECT id FROM probe_types WHERE name = $1 AND id > $2",
            vec![TEXT, INT4],
        ),
        (
            "SELECT id FROM probe_types WHERE id IN ($1, $2)",
            vec![INT4, INT4],
        ),
        (
            "SELECT id FROM probe_types WHERE id BETWEEN $1 AND $2",
            vec![INT4, INT4],
        ),
        ("SELECT id FROM probe_types WHERE name LIKE $1", vec![TEXT]),
        ("SELECT id FROM probe_types WHERE ts < $1", vec![TIMESTAMP]),
        ("SELECT a.id FROM probe_types a WHERE a.id = $1", vec![INT4]),
        (
            "SELECT a.id FROM probe_types a JOIN probe_types b ON a.id = b.id \
             WHERE a.id = $1 AND b.big = $2",
            vec![INT4, INT8],
        ),
        (
            "SELECT id FROM probe_types WHERE id = $1 LIMIT $2",
            vec![INT4, INT8],
        ),
        ("SELECT id FROM probe_types WHERE big = $1 + 1", vec![INT4]),
        (
            "SELECT id FROM probe_types WHERE big = $1 + 1::bigint",
            vec![INT8],
        ),
        (
            "SELECT id FROM probe_types WHERE id = $1 AND $1::bigint = 1",
            vec![INT4],
        ),
        ("SELECT $1 + 1 FROM probe_types WHERE id = $1", vec![INT4]),
        (
            "SELECT 1 FROM probe_types WHERE id = $1 ORDER BY $1",
            vec![INT4],
        ),
        (
            "SELECT 1 FROM probe_types WHERE id = $1 GROUP BY $1",
            vec![INT4],
        ),
        ("SELECT DISTINCT $1 FROM probe_types", vec![TEXT]),
        ("SELECT count(*) FROM probe_types GROUP BY $1", vec![TEXT]),
        (
            "SELECT id FROM probe_types GROUP BY id HAVING $1",
            vec![BOOL],
        ),
        ("SELECT $1 FROM probe_types WHERE name = $1", vec![TEXT]),
        (
            "SELECT EXISTS (SELECT 1 FROM probe_types WHERE ts > $1)",
            vec![TIMESTAMP],
        ),
        (
            "SELECT (SELECT big FROM probe_types WHERE id = $1)",
            vec![INT4],
        ),
        (
            "SELECT 1 FROM probe_types WHERE id = $1 \
             AND id IN (SELECT id FROM probe_types WHERE big = $2)",
            vec![INT4, INT8],
        ),
        (
            "WITH x AS (SELECT id FROM probe_types WHERE id = $1) \
             SELECT * FROM x WHERE x.id = $2",
            vec![INT4, INT4],
        ),
        ("WITH x AS (SELECT $1) SELECT * FROM x", vec![TEXT]),
        // Writes: WHERE before SET on an UPDATE; each cell against its column.
        (
            "UPDATE probe_types SET big = $1 WHERE big = $2",
            vec![INT8, INT8],
        ),
        (
            "UPDATE probe_types SET name = $1, big = $2 WHERE id = $3",
            vec![TEXT, INT8, INT4],
        ),
        (
            "UPDATE probe_types SET name = $1 WHERE id = $2 RETURNING id",
            vec![TEXT, INT4],
        ),
        ("UPDATE probe_types SET big = $1 WHERE id = $1", vec![INT4]),
        ("DELETE FROM probe_types WHERE id = $1", vec![INT4]),
        (
            "DELETE FROM probe_types WHERE big = $1 AND ts < $2",
            vec![INT8, TIMESTAMP],
        ),
        (
            "DELETE FROM probe_types WHERE id = $1 RETURNING id",
            vec![INT4],
        ),
        (
            "INSERT INTO probe_types (id, name) VALUES ($1, $2)",
            vec![INT4, TEXT],
        ),
        (
            "INSERT INTO probe_types (big, id) VALUES ($1, $2)",
            vec![INT8, INT4],
        ),
        (
            "INSERT INTO probe_types (id, name) VALUES ($1::int4, $2)",
            vec![INT4, TEXT],
        ),
        (
            "INSERT INTO probe_types (id) VALUES ($1::bigint)",
            vec![INT8],
        ),
        (
            "INSERT INTO probe_types (name) VALUES ($1) RETURNING id",
            vec![TEXT],
        ),
        (
            "INSERT INTO probe_types (id, name) VALUES ($1, $2) RETURNING id, name",
            vec![INT4, TEXT],
        ),
        (
            "INSERT INTO probe_types (id, name) VALUES ($1, $2) \
             ON CONFLICT (id) DO UPDATE SET name = EXCLUDED.name",
            vec![INT4, TEXT],
        ),
        (
            "INSERT INTO probe_types (id, name) VALUES ($1, $2) \
             ON CONFLICT (id) DO UPDATE SET big = $3 WHERE $4 = 1",
            vec![INT4, TEXT, INT8, INT4],
        ),
        (
            "INSERT INTO probe_types (id, name) SELECT $1, $2",
            vec![INT4, TEXT],
        ),
        (
            "INSERT INTO probe_types SELECT $1, $2, $3, $4, $5, $6, $7",
            vec![INT4, INT8, FLOAT8, BOOL, TEXT, TIMESTAMP, UUID_OID],
        ),
        (
            "INSERT INTO probe_types VALUES ($1, $2, $3, $4, $5, $6, $7)",
            vec![INT4, INT8, FLOAT8, BOOL, TEXT, TIMESTAMP, UUID_OID],
        ),
        // An integer literal types a parameter by its width (make_const:
        // int4, int8, numeric); a negative one by its negated value.
        ("SELECT $1 + 2147483647", vec![INT4]),
        ("SELECT $1 + 2147483648", vec![INT8]),
        ("SELECT $1 + 99999999999999999999", vec![NUMERIC]),
        ("SELECT $1 = -2147483648", vec![INT4]),
        ("SELECT $1 = -2147483649", vec![INT8]),
        // A unary plus on an open parameter is resolved as an operator: double
        // precision, the numeric category's preferred type; a typed operand keeps its type.
        ("SELECT +$1", vec![FLOAT8]),
        ("SELECT 1 LIMIT +$1", vec![FLOAT8]),
        ("SELECT +$1::int4", vec![INT4]),
        ("SELECT id FROM probe_types WHERE id = +$1", vec![FLOAT8]),
        // EXPLAIN analyzes the statement it explains: its parameters are typed.
        ("EXPLAIN SELECT $1::int4", vec![INT4]),
        (
            "EXPLAIN SELECT id FROM probe_types WHERE id = $1",
            vec![INT4],
        ),
        // Typed as PostgreSQL types them; the legacy read path then refuses
        // their Describe (READ_PATH_REFUSES below).
        (
            "SELECT id FROM probe_types WHERE id = $1 LIMIT $1 OFFSET $1",
            vec![INT4],
        ),
        ("SELECT $1 + 1 FROM probe_types WHERE id = $1", vec![INT4]),
        // A minus written against the parameter: the literal before it types it.
        ("SELECT id FROM probe_types WHERE big > 0-$1", vec![INT4]),
        (
            "DELETE FROM probe_types WHERE big > 0-$1 AND id = $2",
            vec![INT4, INT4],
        ),
    ]
}

/// The PostgreSQL 19.0 refusals: (statement, SQLSTATE).
fn postgresql_refusals() -> Vec<(&'static str, &'static str)> {
    vec![
        ("SELECT $1 + $2", "42725"),
        ("SELECT $1 - $2", "42725"),
        ("SELECT $1 + '1'", "42725"),
        ("SELECT $1 + $2, $1::int4", "42725"),
        ("SELECT - $1", "42725"),
        ("SELECT $1 & $2", "42725"),
        ("SELECT $1 IS NULL", "42P18"),
        ("SELECT $1 IS NOT NULL", "42P18"),
        ("SELECT $2", "42P18"),
        ("SELECT $1, $3", "42P18"),
        ("SELECT $1, $1::int4", "42P08"),
        ("SELECT $1, $1 + 1", "42P08"),
        ("SELECT ($1), $1::int4", "42P08"),
        ("SELECT $1::int4, $2, $2::int8", "42P08"),
        ("SELECT $1 FROM probe_types WHERE id = $1", "42P08"),
        ("SELECT $1, id FROM probe_types WHERE id = $1", "42P08"),
    ]
}

/// Every rule of the PostgreSQL analyzer, on the wire: a Parse with no declared
/// types reports PostgreSQL 19.0's ParameterDescription OIDs. Every mismatch
/// is reported in one run.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn parameter_description_oids_match_postgresql() {
    let server = PgServer::start().await.expect("server start");
    let mut wire = seeded(&server).await;
    let cases = postgresql_cases();
    assert!(cases.len() >= 190, "the table shrank: {}", cases.len());
    let refused: Vec<&str> = READ_PATH_REFUSES.iter().map(|(sql, _)| *sql).collect();
    let mut mismatches = Vec::new();
    for (sql, expected) in &cases {
        if refused.contains(sql) {
            continue;
        }
        let messages = wire.round_trip(&[parse(sql, &[]), describe(b'S')]).await;
        if parameter_oids(&messages) != Ok(expected.clone()) {
            mismatches.push(format!(
                "`{sql}`: ParameterDescription differs from PostgreSQL 19.0 (messages {messages:?})"
            ));
        }
    }
    // Typed as PostgreSQL types them; Describe is then refused by the legacy
    // single-table read path. The OIDs are still PostgreSQL's, the refusal
    // is 0A000 with the reason pinned, and no other statement is refused.
    for (sql, reason) in READ_PATH_REFUSES {
        let messages = wire.round_trip(&[parse(sql, &[]), describe(b'S')]).await;
        let described = messages
            .iter()
            .find(|m| m.0 == b't')
            .expect("a ParameterDescription");
        let expected = &cases
            .iter()
            .find(|(case, _)| case == sql)
            .expect("a listed case")
            .1;
        if described.oids() != *expected {
            mismatches.push(format!(
                "`{sql}`: described {:?}, expected {expected:?} (messages {messages:?})",
                described.oids()
            ));
        }
        let error = messages.iter().find(|m| m.0 == b'E');
        match error {
            Some(error) if error.sqlstate() == "0A000" && error.message().contains(reason) => {}
            _ => mismatches.push(format!(
                "`{sql}`: expected the read path's 0A000 refusal ({reason}), got {messages:?}"
            )),
        }
    }
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
}

/// Statements PostgreSQL accepts whose parameters the server types as
/// PostgreSQL does, and whose Describe the legacy single-table read path then
/// refuses (the reason it gives). Listed in `postgresql_cases` too.
const READ_PATH_REFUSES: &[(&str, &str)] = &[
    (
        "SELECT id FROM probe_types WHERE id = $1 LIMIT $1 OFFSET $1",
        "cannot serve OFFSET or nonstandard LIMIT",
    ),
    (
        "SELECT $1 + 1 FROM probe_types WHERE id = $1",
        "cannot serve this projection expression",
    ),
    (
        "SELECT 1 FROM probe_types WHERE id = $1 ORDER BY $1",
        "cannot serve this ORDER BY expression",
    ),
    (
        "SELECT DISTINCT $1 FROM probe_types",
        "cannot serve this SELECT modifier",
    ),
    (
        "SELECT $1 FROM probe_types WHERE name = $1",
        "cannot serve this projection expression",
    ),
];

/// A Parse that declares a type fixes that parameter; the open ones are
/// deduced around it, and a declared type wins where a cast would have deduced
/// another.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn declared_parameter_types_are_reported_as_declared() {
    let server = PgServer::start().await.expect("server start");
    let mut wire = seeded(&server).await;
    for (sql, declared, expected) in [
        ("SELECT $1", vec![INT4], vec![INT4]),
        ("SELECT $1 + 1", vec![INT8], vec![INT8]),
        ("SELECT $1 + 1", vec![INT2], vec![INT2]),
        (
            "SELECT id FROM probe_types WHERE id = $1",
            vec![TEXT],
            vec![TEXT],
        ),
        ("SELECT $1 + $2", vec![0, INT4], vec![INT4, INT4]),
        ("SELECT $1 + $2", vec![INT4, 0], vec![INT4, INT4]),
        ("SELECT $1::int4", vec![INT8], vec![INT8]),
        ("SELECT $1::text", vec![INT4], vec![INT4]),
        (
            "SELECT id FROM probe_types WHERE id = $1 AND big = $2",
            vec![INT4],
            vec![INT4, INT8],
        ),
        ("SELECT $1::text, $1::int4", vec![INT4], vec![INT4]),
        ("SELECT $1, $1::int4", vec![INT4], vec![INT4]),
        // An OID the server has no type of is reported as declared.
        ("SELECT $1 + 1", vec![INTERVAL], vec![INTERVAL]),
        // A statement without a parameter reports what was declared for it.
        ("SELECT 1", vec![INT4], vec![INT4]),
        ("SELECT 1", vec![], vec![]),
    ] {
        let messages = wire
            .round_trip(&[parse(sql, &declared), describe(b'S')])
            .await;
        assert_eq!(
            parameter_oids(&messages),
            Ok(expected),
            "`{sql}` declared {declared:?}: {messages:?}"
        );
    }
}

/// What PostgreSQL cannot deduce it refuses at Parse, with its SQLSTATE: an
/// arithmetic operator with no known operand (42725), a parameter nothing
/// types (42P18), two determinations that disagree (42P08).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn undeducible_parameters_are_refused_as_postgresql_refuses_them() {
    let server = PgServer::start().await.expect("server start");
    let mut wire = seeded(&server).await;
    for (sql, sqlstate) in postgresql_refusals() {
        let messages = wire.round_trip(&[parse(sql, &[]), describe(b'S')]).await;
        assert_eq!(
            parameter_oids(&messages),
            Err(sqlstate.to_string()),
            "`{sql}`: {messages:?}"
        );
        assert_eq!(
            tags(&messages),
            vec![b'E', b'Z'],
            "`{sql}`: a refused Parse stops at Sync"
        );
    }
    // The messages, DETAIL and HINT fields are PostgreSQL 19.0's, verbatim:
    // a 42P08 names the parameter in the message and the two types, the
    // first determination first, in the DETAIL.
    for (sql, message, detail, hint) in [
        (
            "SELECT $1 + $2",
            "operator is not unique: unknown + unknown",
            "Could not choose a best candidate operator.",
            "You might need to add explicit type casts.",
        ),
        (
            "SELECT sum($1)",
            "function sum(unknown) is not unique",
            "Could not choose a best candidate function.",
            "You might need to add explicit type casts.",
        ),
        (
            "SELECT $1 IS NULL",
            "could not determine data type of parameter $1",
            "",
            "",
        ),
        (
            "SELECT $1, $1::int4",
            "inconsistent types deduced for parameter $1",
            "integer versus text",
            "",
        ),
        (
            "SELECT $1 WHERE $1",
            "inconsistent types deduced for parameter $1",
            "boolean versus text",
            "",
        ),
    ] {
        let messages = wire.round_trip(&[parse(sql, &[]), describe(b'S')]).await;
        assert_eq!(messages[0].message(), message, "`{sql}`: {messages:?}");
        assert_eq!(messages[0].field(b'D'), detail, "`{sql}`: {messages:?}");
        assert_eq!(messages[0].field(b'H'), hint, "`{sql}`: {messages:?}");
    }
    // A slot declared open for a statement that names no parameter has
    // nothing to type it: PostgreSQL refuses it as any open slot, at the
    // first open one, and never reports OID 0.
    for (declared, message) in [
        (vec![0], "could not determine data type of parameter $1"),
        (
            vec![0, INT4],
            "could not determine data type of parameter $1",
        ),
        (
            vec![INT4, 0],
            "could not determine data type of parameter $2",
        ),
    ] {
        let messages = wire
            .round_trip(&[parse("SELECT 1", &declared), describe(b'S')])
            .await;
        assert_eq!(
            messages[0].0, b'E',
            "SELECT 1 declared {declared:?}: {messages:?}"
        );
        assert_eq!(messages[0].sqlstate(), "42P18", "{messages:?}");
        assert_eq!(messages[0].message(), message, "{messages:?}");
        assert_eq!(tags(&messages), vec![b'E', b'Z'], "{messages:?}");
    }
}

/// An open parameter binds in the binary and the text format its reported OID
/// implies, for every type of the driver matrix.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn open_parameters_bind_in_binary_and_text_by_their_reported_oid() {
    let server = PgServer::start().await.expect("server start");
    let mut wire = seeded(&server).await;
    let quote = "O'Reilly \"x\" \\ it's";
    let multibyte = "héllo wörld 日本語 🙂";
    let bytea = b"\x00\x01\xff NUL-free".to_vec();

    // A statement, its value in the text and the binary format, and the one
    // cell the server answers.
    let cases: Vec<(&str, Vec<u8>, Vec<u8>, String)> = vec![
        ("SELECT $1::int4", b"7".to_vec(), binary_int4(7), "7".into()),
        (
            "SELECT $1::bigint",
            b"5000000000".to_vec(),
            binary_int8(5_000_000_000),
            "5000000000".into(),
        ),
        (
            "SELECT $1::float8",
            b"2.5".to_vec(),
            binary_float8(2.5),
            "2.5".into(),
        ),
        (
            "SELECT $1::text",
            multibyte.as_bytes().to_vec(),
            multibyte.as_bytes().to_vec(),
            multibyte.into(),
        ),
        (
            "SELECT $1",
            quote.as_bytes().to_vec(),
            quote.as_bytes().to_vec(),
            quote.into(),
        ),
        // `SELECT $1::uuid` is not here: the engine refuses `'<uuid>'::uuid`
        // (Utf8 -> FixedSizeBinary(16)) with or without a parameter; the
        // comparison below is the path that binds a uuid today.
        ("SELECT 1 + $1", b"7".to_vec(), binary_int4(7), "8".into()),
        (
            "SELECT $1 + 1",
            b"41".to_vec(),
            binary_int4(41),
            "42".into(),
        ),
        (
            "SELECT id FROM probe_types WHERE id = $1",
            b"7".to_vec(),
            binary_int4(7),
            "7".into(),
        ),
        (
            "SELECT id FROM probe_types WHERE big = $1",
            b"5000000000".to_vec(),
            binary_int8(5_000_000_000),
            "7".into(),
        ),
        (
            "SELECT id FROM probe_types WHERE fl = $1",
            b"2.5".to_vec(),
            binary_float8(2.5),
            "7".into(),
        ),
        (
            "SELECT id FROM probe_types WHERE name = $1",
            b"seed".to_vec(),
            b"seed".to_vec(),
            "7".into(),
        ),
        (
            "SELECT id FROM probe_types WHERE u = $1",
            UUID.as_bytes().to_vec(),
            uuid_bytes(),
            "7".into(),
        ),
    ];
    for (sql, text, binary, expected) in &cases {
        for (label, value, format) in [("text", text, 0), ("binary", binary, 1)] {
            let messages = wire
                .round_trip(&[
                    parse(sql, &[]),
                    bind(&[Some(value.clone())], format),
                    execute(),
                ])
                .await;
            assert!(
                !messages.iter().any(|m| m.0 == b'E'),
                "`{sql}` ({label}): {messages:?}"
            );
            assert_eq!(
                data_rows(&messages),
                vec![vec![Some(expected.clone())]],
                "`{sql}` ({label})"
            );
        }
    }
    // The types whose text rendering is not pinned here: one row in each format.
    // (`WHERE ts = $1` is not among them: the legacy read path matches no
    // TIMESTAMP column against a literal, bound or written.)
    for (sql, text, binary) in [
        ("SELECT $1::boolean", b"true".to_vec(), vec![1]),
        ("SELECT $1::bytea", b"\\x0001ff".to_vec(), bytea.clone()),
        (
            "SELECT $1::timestamp",
            b"2024-01-02 03:04:05".to_vec(),
            binary_timestamp(),
        ),
        (
            "SELECT id FROM probe_types WHERE flag = $1",
            b"true".to_vec(),
            vec![1],
        ),
    ] {
        for (label, value, format) in [("text", text, 0), ("binary", binary, 1)] {
            let messages = wire
                .round_trip(&[parse(sql, &[]), bind(&[Some(value)], format), execute()])
                .await;
            assert!(
                !messages.iter().any(|m| m.0 == b'E'),
                "`{sql}` ({label}): {messages:?}"
            );
            assert_eq!(data_rows(&messages).len(), 1, "`{sql}` ({label})");
        }
    }
    // An INSERT with every parameter binary, then reading it back.
    let insert = "INSERT INTO probe_types (id, big, fl, flag, name, ts, u) \
                  VALUES ($1, $2, $3, $4, $5, $6, $7)";
    let values = vec![
        Some(binary_int4(8)),
        Some(binary_int8(9)),
        Some(binary_float8(1.5)),
        Some(vec![0]),
        Some(multibyte.as_bytes().to_vec()),
        Some(binary_timestamp()),
        Some(uuid_bytes()),
    ];
    let messages = wire
        .round_trip(&[parse(insert, &[]), bind(&values, 1), execute()])
        .await;
    assert!(
        !messages.iter().any(|m| m.0 == b'E'),
        "insert: {messages:?}"
    );
    assert!(
        messages
            .iter()
            .any(|m| m.0 == b'C' && m.text().starts_with("INSERT")),
        "{messages:?}"
    );
    for (sql, value, expected) in [
        (
            "SELECT big FROM probe_types WHERE id = $1",
            binary_int4(8),
            "9".to_string(),
        ),
        (
            "SELECT name FROM probe_types WHERE id = $1",
            binary_int4(8),
            multibyte.to_string(),
        ),
        (
            "SELECT u FROM probe_types WHERE id = $1",
            binary_int4(8),
            UUID.to_string(),
        ),
    ] {
        let messages = wire
            .round_trip(&[parse(sql, &[]), bind(&[Some(value)], 1), execute()])
            .await;
        assert!(
            !messages.iter().any(|m| m.0 == b'E'),
            "`{sql}`: {messages:?}"
        );
        assert_eq!(data_rows(&messages), vec![vec![Some(expected)]], "`{sql}`");
    }
}

/// Both rows as the seed and the second insert left them.
async fn assert_intact(wire: &mut Wire, sql: &str, label: &str, intact: &[Vec<Option<String>>]) {
    let messages = wire
        .simple(&format!("SELECT id, name FROM {TABLE} ORDER BY id"))
        .await;
    assert_eq!(
        data_rows(&messages),
        intact,
        "after `{sql}` ({label}): {messages:?}"
    );
}

/// A number parameter is written into the statement as a bare literal; a
/// negative one after a minus (`0-$1` with -5) must not turn into `0--5`, a
/// `--` comment that drops the rest of the statement. PostgreSQL 19.0 answers
/// `DELETE 0` and `UPDATE 0` here and keeps both rows; written as
/// `0--5 AND id = 999`, the statement would read `WHERE big > 0` and touch
/// every row. The SELECT answers as PostgreSQL. The write path evaluates a
/// predicate operand that is a literal only, so `big > 0- -5` (an arithmetic
/// operand, as `big > 1+1` written by hand) is refused there with 42601 —
/// a refusal, never a widened statement; both rows must stay either way.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_negative_number_parameter_never_comments_out_the_statement() {
    let server = PgServer::start().await.expect("server start");
    let mut wire = seeded(&server).await;
    let messages = wire
        .simple(&format!(
            "INSERT INTO {TABLE} (id, big, fl, flag, name, ts, u) VALUES \
             (8, 20, 1.5, false, 'second', '2024-01-02 03:04:05', '{UUID}')"
        ))
        .await;
    assert!(messages.iter().all(|m| m.0 != b'E'), "{messages:?}");
    let intact = vec![
        vec![Some("7".to_string()), Some("seed".to_string())],
        vec![Some("8".to_string()), Some("second".to_string())],
    ];

    for (sql, expected) in [
        (
            "SELECT id FROM probe_types WHERE big > 0-$1 AND id = $2",
            "SELECT 0",
        ),
        (
            "UPDATE probe_types SET name = 'gone' WHERE big > 0-$1 AND id = $2",
            "UPDATE 0",
        ),
        (
            "DELETE FROM probe_types WHERE big > 0-$1 AND id = $2",
            "DELETE 0",
        ),
    ] {
        for (label, values, format) in [
            ("text", vec![Some(b"-5".to_vec()), Some(b"999".to_vec())], 0),
            (
                "binary",
                vec![Some(binary_int4(-5)), Some(binary_int4(999))],
                1,
            ),
        ] {
            let messages = wire
                .round_trip(&[parse(sql, &[]), bind(&values, format), execute()])
                .await;
            assert!(
                data_rows(&messages).is_empty(),
                "`{sql}` ({label}): {messages:?}"
            );
            match messages.iter().find(|m| m.0 == b'E') {
                None => assert!(
                    messages.iter().any(|m| m.0 == b'C' && m.text() == expected),
                    "`{sql}` ({label}): {messages:?}"
                ),
                // Only the write path's literal-only predicate operand, and
                // never the SELECT.
                Some(error) => {
                    assert_eq!(error.sqlstate(), "42601", "`{sql}` ({label}): {messages:?}");
                    assert!(
                        error.message().contains("Unsupported expression in VALUES"),
                        "`{sql}` ({label}): {messages:?}"
                    );
                    assert_ne!(expected, "SELECT 0", "`{sql}` ({label}): {messages:?}");
                }
            }
            assert_intact(&mut wire, sql, label, &intact).await;
        }
    }
}

/// A number a client spells with a leading `+` is inserted as PostgreSQL
/// inserts it (`+1`, `+5`, `false` → `INSERT 0 1`): the plus is not written
/// into the statement, where the write path read `+1` as an expression it
/// cannot serve.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_plus_spelled_number_parameter_is_inserted_as_its_value() {
    let server = PgServer::start().await.expect("server start");
    let mut wire = seeded(&server).await;
    for (label, values, format) in [
        (
            "text",
            vec![
                Some(b"+1".to_vec()),
                Some(b"+5".to_vec()),
                Some(b"false".to_vec()),
            ],
            0,
        ),
        (
            "binary",
            // `big` is int8 (eight bytes); a binary boolean is one byte, false 0.
            // The same statement bound in binary (a fresh key), as the
            // control: no text is written there.
            vec![Some(binary_int4(2)), Some(binary_int8(6)), Some(vec![0u8])],
            1,
        ),
    ] {
        let messages = wire
            .round_trip(&[
                parse(
                    "INSERT INTO probe_types (id, big, flag) VALUES ($1, $2, $3)",
                    &[],
                ),
                bind(&values, format),
                execute(),
            ])
            .await;
        assert!(
            !messages.iter().any(|m| m.0 == b'E'),
            "`{label}`: {messages:?}"
        );
        assert!(
            messages
                .iter()
                .any(|m| m.0 == b'C' && m.text() == "INSERT 0 1"),
            "`{label}`: {messages:?}"
        );
    }
    // A fractional one too, and a plus against an operator in a predicate.
    let messages = wire
        .round_trip(&[
            parse(
                "INSERT INTO probe_types (id, fl, name) VALUES ($1, $2, $3)",
                &[],
            ),
            bind(
                &[
                    Some(b"+9".to_vec()),
                    Some(b"+1.5".to_vec()),
                    Some(b"plus".to_vec()),
                ],
                0,
            ),
            execute(),
        ])
        .await;
    assert!(
        messages
            .iter()
            .any(|m| m.0 == b'C' && m.text() == "INSERT 0 1"),
        "{messages:?}"
    );
    let messages = wire
        .simple("SELECT id, big, fl, name FROM probe_types ORDER BY id")
        .await;
    assert_eq!(
        data_rows(&messages),
        vec![
            vec![Some("1".to_string()), Some("5".to_string()), None, None],
            vec![Some("2".to_string()), Some("6".to_string()), None, None],
            vec![
                Some("7".to_string()),
                Some("5000000000".to_string()),
                Some("2.5".to_string()),
                Some("seed".to_string())
            ],
            vec![
                Some("9".to_string()),
                None,
                Some("1.5".to_string()),
                Some("plus".to_string())
            ],
        ],
        "{messages:?}"
    );
}

/// `LIMIT +$1` is typed double precision as PostgreSQL types it, and the
/// value is then taken as PostgreSQL takes a double precision LIMIT: coerced
/// to bigint, rounded half to even (PostgreSQL 19.0 with three rows: 1.5 → 2
/// rows, 2.5 → 2 rows, 3.5 → 3 rows, 0.5 → none), on the single-table reader
/// and on the FROM-less path alike. A fractional literal is a numeric, which
/// rounds half away from zero (`LIMIT 2.5` → 3 rows, `LIMIT 0.5` → 1).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_float_limit_parameter_is_rounded_as_postgresql_rounds_it() {
    let server = PgServer::start().await.expect("server start");
    let mut wire = seeded(&server).await;
    for sql in [
        "INSERT INTO probe_types (id) VALUES (8)",
        "INSERT INTO probe_types (id) VALUES (9)",
    ] {
        let messages = wire.simple(sql).await;
        assert!(!messages.iter().any(|m| m.0 == b'E'), "{sql}: {messages:?}");
    }
    let sql = "SELECT id FROM probe_types ORDER BY id LIMIT +$1";
    let messages = wire.round_trip(&[parse(sql, &[]), describe(b'S')]).await;
    assert_eq!(parameter_oids(&messages), Ok(vec![FLOAT8]), "{messages:?}");
    let from_less = "SELECT 1 LIMIT +$1";
    for (sql, label, values, format, expected) in [
        (sql, "text 1.5", vec![Some(b"1.5".to_vec())], 0, 2),
        (sql, "text 2.5", vec![Some(b"2.5".to_vec())], 0, 2),
        (sql, "text 3.5", vec![Some(b"3.5".to_vec())], 0, 3),
        (sql, "text 0.5", vec![Some(b"0.5".to_vec())], 0, 0),
        (sql, "binary 1.5", vec![Some(binary_float8(1.5))], 1, 2),
        (sql, "binary 0.5", vec![Some(binary_float8(0.5))], 1, 0),
        (sql, "binary 2", vec![Some(binary_float8(2.0))], 1, 2),
        (
            from_less,
            "from-less text 0.5",
            vec![Some(b"0.5".to_vec())],
            0,
            0,
        ),
        (
            from_less,
            "from-less text 1.5",
            vec![Some(b"1.5".to_vec())],
            0,
            1,
        ),
        (
            from_less,
            "from-less binary 0.5",
            vec![Some(binary_float8(0.5))],
            1,
            0,
        ),
        (
            from_less,
            "from-less binary 2.5",
            vec![Some(binary_float8(2.5))],
            1,
            1,
        ),
    ] {
        let messages = wire
            .round_trip(&[parse(sql, &[]), bind(&values, format), execute()])
            .await;
        assert!(
            !messages.iter().any(|m| m.0 == b'E'),
            "`{label}`: {messages:?}"
        );
        assert_eq!(
            data_rows(&messages).len(),
            expected,
            "`{label}`: {messages:?}"
        );
    }
    for (sql, expected) in [
        ("SELECT id FROM probe_types ORDER BY id LIMIT 2.5", 3),
        ("SELECT id FROM probe_types ORDER BY id LIMIT 0.5", 1),
        ("SELECT id FROM probe_types ORDER BY id LIMIT 1.4", 1),
    ] {
        let messages = wire.simple(sql).await;
        assert!(!messages.iter().any(|m| m.0 == b'E'), "{sql}: {messages:?}");
        assert_eq!(data_rows(&messages).len(), expected, "{sql}: {messages:?}");
    }
    // `LIMIT $1` is bigint: a text value that is not an integer is refused as
    // PostgreSQL refuses it (22P02), not read as the fraction it spells.
    let sql = "SELECT id FROM probe_types ORDER BY id LIMIT $1";
    let messages = wire
        .round_trip(&[
            parse(sql, &[]),
            describe(b'S'),
            bind(&[Some(b"2.5".to_vec())], 0),
            execute(),
        ])
        .await;
    assert_eq!(
        parameter_oids(&messages),
        Err("22P02".to_string()),
        "{messages:?}"
    );
    assert!(data_rows(&messages).is_empty(), "{messages:?}");
}

/// Parse, Describe(statement), Bind, Describe(portal), Execute of a
/// statement without parameters; it must not be refused.
async fn describe_both(wire: &mut Wire, sql: &str) -> Vec<Msg> {
    let messages = wire
        .round_trip(&[
            parse(sql, &[]),
            describe(b'S'),
            bind(&[], 0),
            describe(b'P'),
            execute(),
        ])
        .await;
    assert!(
        !messages.iter().any(|m| m.0 == b'E'),
        "`{sql}`: {messages:?}"
    );
    messages
}

/// A statement without a result is described as NoData, on the statement and
/// on the portal, and the simple protocol sends only its CommandComplete
/// (EmptyQueryResponse for the empty statement).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn describe_of_a_statement_without_a_result_is_no_data() {
    let server = PgServer::start().await.expect("server start");
    let mut wire = seeded(&server).await;
    for (sql, simple_sql, complete) in [
        ("SET application_name = 'probe'", None, b'C'),
        ("SET client_encoding = 'UTF8'", None, b'C'),
        // The extended run leaves its table behind: the simple run makes and
        // drops another.
        (
            "CREATE TABLE nd_probe (id INT)",
            Some("CREATE TABLE nd_probe_simple (id INT)"),
            b'C',
        ),
        (
            "DROP TABLE nd_probe",
            Some("DROP TABLE IF EXISTS nd_probe_simple"),
            b'C',
        ),
        // The writes use ids of their own: 101 for the extended run, 102 for
        // the simple run, which needs its row to update and delete.
        (
            "INSERT INTO probe_types (id) VALUES (101)",
            Some("INSERT INTO probe_types (id) VALUES (102)"),
            b'C',
        ),
        (
            "UPDATE probe_types SET name = 'x' WHERE id = 101",
            Some("UPDATE probe_types SET name = 'x' WHERE id = 102"),
            b'C',
        ),
        (
            "DELETE FROM probe_types WHERE id = 101",
            Some("DELETE FROM probe_types WHERE id = 102"),
            b'C',
        ),
        ("BEGIN", None, b'C'),
        ("COMMIT", None, b'C'),
        ("ROLLBACK", None, b'C'),
        ("", None, b'I'),
        (";", None, b'I'),
        ("-- nothing", None, b'I'),
    ] {
        let messages = describe_both(&mut wire, sql).await;
        assert_eq!(
            describe_kinds(&messages),
            vec!["n".to_string(), "n".to_string()],
            "`{sql}`: Describe(statement) and Describe(portal) are NoData, never an empty RowDescription"
        );
        assert!(
            messages.iter().any(|m| m.0 == complete),
            "`{sql}`: {messages:?}"
        );
        let simple = wire.simple(simple_sql.unwrap_or(sql)).await;
        assert!(
            !simple.iter().any(|m| m.0 == b'T'),
            "`{sql}` simple: {simple:?}"
        );
        assert!(
            simple.iter().any(|m| m.0 == complete),
            "`{sql}` simple: {simple:?}"
        );
    }
    // A statement with a result still describes its columns, not NoData.
    for (sql, kind) in [
        ("SELECT 1", "T 1"),
        ("SELECT id FROM probe_types", "T 1"),
        ("SHOW server_version", "T 1"),
        ("EXPLAIN SELECT 1", "T 1"),
    ] {
        let messages = describe_both(&mut wire, sql).await;
        assert_eq!(
            describe_kinds(&messages),
            vec![kind.to_string(), kind.to_string()],
            "`{sql}`"
        );
    }
}

fn parameter_status(startup: &[Msg]) -> std::collections::HashMap<String, String> {
    startup
        .iter()
        .filter(|m| m.0 == b'S')
        .map(|m| {
            let body = &m.1;
            let end = body.iter().position(|b| *b == 0).unwrap_or(body.len());
            let name = String::from_utf8_lossy(&body[..end]).into_owned();
            let rest = &body[end + 1..];
            let end = rest.iter().position(|b| *b == 0).unwrap_or(rest.len());
            (name, String::from_utf8_lossy(&rest[..end]).into_owned())
        })
        .collect()
}

/// The ParameterStatus values PostgreSQL 19.0 sends at startup, with values
/// the server can state: the startup packet's `application_name`, the startup
/// user for `session_authorization`, UTC for `TimeZone`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn startup_parameter_status_names_what_postgresql_names() {
    let server = PgServer::start().await.expect("server start");
    let wire = Wire::connect(&server, Some("probe")).await;
    let status = parameter_status(&wire.startup);
    for name in [
        "application_name",
        "client_encoding",
        "DateStyle",
        "default_transaction_read_only",
        "in_hot_standby",
        "integer_datetimes",
        "IntervalStyle",
        "server_encoding",
        "server_version",
        "session_authorization",
        "standard_conforming_strings",
        "TimeZone",
        "search_path",
        "scram_iterations",
    ] {
        assert!(
            status.contains_key(name),
            "ParameterStatus `{name}` not sent: {status:?}"
        );
    }
    assert_eq!(status["application_name"], "probe");
    assert_eq!(status["session_authorization"], "postgres");
    assert_eq!(status["TimeZone"], "UTC");
    assert_eq!(status["client_encoding"], "UTF8");
    assert_eq!(status["server_encoding"], "UTF8");
    assert_eq!(status["default_transaction_read_only"], "off");
    assert_eq!(status["in_hot_standby"], "off");
    assert_eq!(status["standard_conforming_strings"], "on");
    assert_eq!(status["integer_datetimes"], "on");
    assert_eq!(status["IntervalStyle"], "postgres");
    // PostgreSQL's search_path is `"$user", public`; this server has one
    // namespace and no per-user schema, so it states `public`, which is also
    // what `SHOW search_path` answers. The SCRAM iteration count is the one
    // the server hashes verifiers with (PostgreSQL's default too).
    assert_eq!(status["search_path"], "public");
    assert_eq!(status["scram_iterations"], "4096");
    // `is_superuser` has no value the server can state: it is not sent.
    assert!(!status.contains_key("is_superuser"), "{status:?}");
    // Without an application_name in the startup packet, the name is empty.
    let plain = Wire::connect(&server, None).await;
    assert_eq!(parameter_status(&plain.startup)["application_name"], "");
}

/// A table and columns created with quoted mixed-case names (as Sequelize,
/// Prisma and TypeORM create them) keep their case in the catalog, and an open
/// parameter against such a column is typed by it, as PostgreSQL 19.0 types
/// it, then bound in binary by that type: INSERT, SELECT and UPDATE. A
/// `public.` qualified name is typed the same (the write path then refuses the
/// qualified name, 42P01, as it did before parameters were typed).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_quoted_mixed_case_column_types_its_parameter() {
    let server = PgServer::start().await.expect("server start");
    let mut wire = Wire::connect(&server, None).await;
    let created = wire
        .simple(
            r#"CREATE TABLE "Users" (id BIGINT PRIMARY KEY, "userName" TEXT, "createdAt" TIMESTAMP)"#,
        )
        .await;
    assert!(!created.iter().any(|m| m.0 == b'E'), "{created:?}");
    for (sql, oids, values, tag) in [
        (
            r#"INSERT INTO "Users" (id, "userName") VALUES ($1, $2)"#,
            vec![INT8, TEXT],
            vec![Some(binary_int8(1)), Some(b"ann".to_vec())],
            "INSERT 0 1",
        ),
        (
            r#"INSERT INTO "Users" (id, "userName", "createdAt") VALUES ($1, $2, $3)"#,
            vec![INT8, TEXT, TIMESTAMP],
            vec![
                Some(binary_int8(2)),
                Some(b"cy".to_vec()),
                Some(binary_timestamp()),
            ],
            "INSERT 0 1",
        ),
        (
            r#"UPDATE "Users" SET "userName" = $1 WHERE id = $2"#,
            vec![TEXT, INT8],
            vec![Some(b"bo".to_vec()), Some(binary_int8(1))],
            "UPDATE 1",
        ),
        (
            r#"SELECT id FROM "Users" WHERE "userName" = $1"#,
            vec![TEXT],
            vec![Some(b"bo".to_vec())],
            "SELECT 1",
        ),
    ] {
        let messages = wire
            .round_trip(&[parse(sql, &[]), describe(b'S'), bind(&values, 1), execute()])
            .await;
        assert_eq!(parameter_oids(&messages), Ok(oids), "`{sql}`: {messages:?}");
        assert!(
            messages.iter().any(|m| m.0 == b'C' && m.text() == tag),
            "`{sql}`: {messages:?}"
        );
    }
    let messages = wire
        .simple(r#"SELECT id, "userName" FROM "Users" ORDER BY id"#)
        .await;
    assert_eq!(
        data_rows(&messages),
        vec![
            vec![Some("1".to_string()), Some("bo".to_string())],
            vec![Some("2".to_string()), Some("cy".to_string())],
        ],
        "{messages:?}"
    );
    for (sql, oids) in [
        (
            r#"INSERT INTO public."Users" (id, "userName") VALUES ($1, $2)"#,
            vec![INT8, TEXT],
        ),
        (
            r#"SELECT id FROM public."Users" WHERE "createdAt" < $1"#,
            vec![TIMESTAMP],
        ),
    ] {
        let messages = wire.round_trip(&[parse(sql, &[]), describe(b'S')]).await;
        assert_eq!(parameter_oids(&messages), Ok(oids), "`{sql}`: {messages:?}");
    }
    // PostgreSQL folds an unquoted name, so `"username"` names no column:
    // the parameter is refused rather than typed.
    let messages = wire
        .round_trip(&[parse(
            r#"SELECT id FROM "Users" WHERE "username" = $1"#,
            &[],
        )])
        .await;
    assert!(parameter_oids(&messages).is_err(), "{messages:?}");
}
