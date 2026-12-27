// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0

//! A raw pgwire frontend for the e2e suites: one connection speaking the
//! protocol itself, message by message.
//!
//! `tokio_postgres` cannot express what the protocol-level tests must check —
//! a pipelined extended group (several Execute messages before one Sync), the
//! exact Describe answer (RowDescription fields and their type OIDs, NoData),
//! rows in binary, or the ReadyForQuery status byte — so the parameter-
//! inference and the transaction suites each grew a copy of this client.
//! That copy is this module (dedup: one copy, included per test target with
//!
//! ```ignore
//! #[path = "common/pg_wire.rs"]
//! mod pg_wire;
//! ```
//!
//! together with `tests/common/pg_server.rs`, whose `TestPgServer` it connects
//! to). Helpers return the server's messages as sent; every assertion is the
//! test's, so a change in what the server answers shows up as a diff in the
//! test, not inside a helper.

#![allow(dead_code, unused_imports)]

use tokio::io::{AsyncReadExt, AsyncWriteExt};

// The including test target provides `mod pg_server` beside `mod pg_wire`
// (both under `tests/common/`), so one `TestPgServer` type serves the target.
use super::pg_server::TestPgServer as PgServer;

// PostgreSQL type OIDs, as ParameterDescription reports them.
pub const BOOL: i32 = 16;
pub const BYTEA: i32 = 17;
pub const INT8: i32 = 20;
pub const INT2: i32 = 21;
pub const INT4: i32 = 23;
pub const TEXT: i32 = 25;
pub const JSON: i32 = 114;
pub const BPCHAR: i32 = 1042;
pub const VARCHAR: i32 = 1043;
pub const FLOAT4: i32 = 700;
pub const FLOAT8: i32 = 701;
pub const DATE: i32 = 1082;
pub const TIME: i32 = 1083;
pub const TIMESTAMP: i32 = 1114;
pub const TIMESTAMPTZ: i32 = 1184;
pub const INTERVAL: i32 = 1186;
pub const NUMERIC: i32 = 1700;
pub const UUID_OID: i32 = 2950;
pub const JSONB: i32 = 3802;

/// One message as the server sent it: tag and body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Msg(pub u8, pub Vec<u8>);

impl Msg {
    /// The first NUL-terminated string of the body (a CommandComplete's tag).
    pub fn text(&self) -> String {
        let end = self.1.iter().position(|b| *b == 0).unwrap_or(self.1.len());
        String::from_utf8_lossy(&self.1[..end]).into_owned()
    }

    /// The `M` field of an ErrorResponse.
    pub fn message(&self) -> String {
        self.field(b'M')
    }

    /// The SQLSTATE of an ErrorResponse.
    pub fn sqlstate(&self) -> String {
        self.field(b'C')
    }

    /// The `S`everity field of an ErrorResponse or NoticeResponse.
    pub fn severity(&self) -> String {
        self.field(b'S')
    }

    pub fn field(&self, wanted: u8) -> String {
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
    pub fn oids(&self) -> Vec<i32> {
        let count = i16::from_be_bytes([self.1[0], self.1[1]]) as usize;
        (0..count)
            .map(|i| {
                let at = 2 + 4 * i;
                i32::from_be_bytes(self.1[at..at + 4].try_into().expect("an i32"))
            })
            .collect()
    }

    /// A RowDescription's fields: `(name, type OID)`.
    pub fn columns(&self) -> Vec<(String, i32)> {
        let count = i16::from_be_bytes([self.1[0], self.1[1]]) as usize;
        let mut at = 2;
        (0..count)
            .map(|_| {
                let end = self.1[at..].iter().position(|b| *b == 0).unwrap_or(0) + at;
                let name = String::from_utf8_lossy(&self.1[at..end]).into_owned();
                let field = end + 1;
                // table OID (4), column number (2), type OID (4), size (2), modifier (4), format (2)
                let oid =
                    i32::from_be_bytes(self.1[field + 6..field + 10].try_into().expect("an i32"));
                at = field + 18;
                (name, oid)
            })
            .collect()
    }
}

/// One frontend connection speaking the protocol itself.
pub struct Wire {
    stream: tokio::net::TcpStream,
    /// The messages the server sent before its first ReadyForQuery.
    pub startup: Vec<Msg>,
}

impl Wire {
    /// Start up as the test server's user, with `application_name` when given.
    pub async fn connect(server: &PgServer, application_name: Option<&str>) -> Self {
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

    pub async fn send(&mut self, tag: u8, body: &[u8]) {
        let mut frame = vec![tag];
        frame.extend_from_slice(&((body.len() + 4) as i32).to_be_bytes());
        frame.extend_from_slice(body);
        self.stream
            .write_all(&frame)
            .await
            .expect("frontend message");
    }

    pub async fn until_ready(&mut self) -> Vec<Msg> {
        self.until(b'Z').await
    }

    /// Read to the first message with this tag, and that one.
    pub async fn until(&mut self, last: u8) -> Vec<Msg> {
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
            let done = head[0] == last;
            messages.push(Msg(head[0], body));
            if done {
                return messages;
            }
        }
    }

    /// Whether the server ends the stream here instead of sending more.
    pub async fn at_end(&mut self) -> bool {
        !matches!(self.stream.read(&mut [0u8; 1]).await, Ok(1..))
    }

    /// Write the messages, then Sync, and read to ReadyForQuery.
    pub async fn round_trip(&mut self, messages: &[(u8, Vec<u8>)]) -> Vec<Msg> {
        for (tag, body) in messages {
            self.send(*tag, body).await;
        }
        self.send(b'S', &[]).await;
        self.until_ready().await
    }

    /// One simple-protocol Query message, answered to ReadyForQuery.
    pub async fn simple(&mut self, sql: &str) -> Vec<Msg> {
        self.send(b'Q', &format!("{sql}\0").into_bytes()).await;
        self.until_ready().await
    }

    /// Send Terminate and close the socket.
    pub async fn close(mut self) {
        let _ = self.send(b'X', &[]).await;
        drop(self);
    }

    /// Drop the socket without Terminate (a client that vanishes).
    pub fn drop_socket(self) {
        drop(self);
    }
}

/// Ask the server, on a connection of its own, to cancel what the connection
/// that `startup` greeted is running.
pub async fn request_cancel(server: &PgServer, startup: &[Msg]) {
    let key = &startup
        .iter()
        .find(|message| message.0 == b'K')
        .expect("BackendKeyData")
        .1;
    let mut stream = tokio::net::TcpStream::connect(("127.0.0.1", server.pg_port))
        .await
        .expect("connect to cancel");
    let mut request = ((key.len() + 8) as i32).to_be_bytes().to_vec();
    request.extend(80_877_102i32.to_be_bytes());
    request.extend(key);
    stream.write_all(&request).await.expect("cancel request");
    // The server closes the connection once it has acted.
    let _ = tokio::io::AsyncReadExt::read_to_end(&mut stream, &mut Vec::new()).await;
}

pub fn cstr(text: &str) -> Vec<u8> {
    let mut bytes = text.as_bytes().to_vec();
    bytes.push(0);
    bytes
}

/// Parse the unnamed statement, declaring `declared` parameter OIDs.
pub fn parse(sql: &str, declared: &[i32]) -> (u8, Vec<u8>) {
    let mut body = cstr("");
    body.extend(cstr(sql));
    body.extend_from_slice(&(declared.len() as i16).to_be_bytes());
    for oid in declared {
        body.extend_from_slice(&oid.to_be_bytes());
    }
    (b'P', body)
}

/// Describe the unnamed statement (`S`) or the unnamed portal (`P`).
pub fn describe(kind: u8) -> (u8, Vec<u8>) {
    (b'D', vec![kind, 0])
}

/// Bind the unnamed statement to the unnamed portal: every parameter in
/// `format` (0 text, 1 binary), text results.
pub fn bind(values: &[Option<Vec<u8>>], format: i16) -> (u8, Vec<u8>) {
    bind_with_result_format(values, format, 0)
}

/// [`bind`] with the portal's result format (0 text, 1 binary) chosen.
pub fn bind_with_result_format(
    values: &[Option<Vec<u8>>],
    format: i16,
    result_format: i16,
) -> (u8, Vec<u8>) {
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
    body.extend_from_slice(&1i16.to_be_bytes());
    body.extend_from_slice(&result_format.to_be_bytes());
    (b'B', body)
}

/// Execute the unnamed portal to completion (`max_rows` 0).
pub fn execute() -> (u8, Vec<u8>) {
    execute_max_rows(0)
}

pub fn execute_max_rows(max_rows: i32) -> (u8, Vec<u8>) {
    let mut body = cstr("");
    body.extend_from_slice(&max_rows.to_be_bytes());
    (b'E', body)
}

pub fn sync() -> (u8, Vec<u8>) {
    (b'S', Vec::new())
}

pub fn flush() -> (u8, Vec<u8>) {
    (b'H', Vec::new())
}

/// Text parameters, as a client sends them in format 0.
pub fn text_values(values: &[&str]) -> Vec<Option<Vec<u8>>> {
    values.iter().map(|v| Some(v.as_bytes().to_vec())).collect()
}

/// The ParameterDescription OIDs of a Parse/Describe, or the SQLSTATE of the
/// Parse's refusal.
pub fn parameter_oids(messages: &[Msg]) -> Result<Vec<i32>, String> {
    if let Some(error) = messages.iter().find(|m| m.0 == b'E') {
        return Err(error.sqlstate());
    }
    Ok(messages
        .iter()
        .find(|m| m.0 == b't')
        .map(Msg::oids)
        .expect("a ParameterDescription"))
}

pub fn tags(messages: &[Msg]) -> Vec<u8> {
    messages.iter().map(|m| m.0).collect()
}

/// Every RowDescription (`T <fields>`) and NoData (`n`), in order.
pub fn describe_kinds(messages: &[Msg]) -> Vec<String> {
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

/// The `(name, type OID)` fields of every RowDescription, in order.
pub fn described_columns(messages: &[Msg]) -> Vec<Vec<(String, i32)>> {
    messages
        .iter()
        .filter(|m| m.0 == b'T')
        .map(Msg::columns)
        .collect()
}

/// Every CommandComplete tag, in order.
pub fn command_tags(messages: &[Msg]) -> Vec<String> {
    messages
        .iter()
        .filter(|m| m.0 == b'C')
        .map(Msg::text)
        .collect()
}

/// The first ErrorResponse's `SQLSTATE: message`, or `None`.
pub fn error(messages: &[Msg]) -> Option<String> {
    messages
        .iter()
        .find(|m| m.0 == b'E')
        .map(|m| format!("{}: {}", m.sqlstate(), m.message()))
}

/// Every NoticeResponse's `(SQLSTATE, message)`, in order.
pub fn notices(messages: &[Msg]) -> Vec<(String, String)> {
    messages
        .iter()
        .filter(|m| m.0 == b'N')
        .map(|m| (m.sqlstate(), m.message()))
        .collect()
}

/// The ReadyForQuery status byte(s): `I` idle, `T` in transaction, `E` failed.
pub fn ready_status(messages: &[Msg]) -> String {
    messages
        .iter()
        .filter(|m| m.0 == b'Z')
        .map(|m| (m.1[0] as char).to_string())
        .collect()
}

/// Every DataRow's cells as sent (None = NULL), in order.
pub fn data_rows_bytes(messages: &[Msg]) -> Vec<Vec<Option<Vec<u8>>>> {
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
                        let cell = m.1[at..at + length as usize].to_vec();
                        at += length as usize;
                        Some(cell)
                    }
                })
                .collect()
        })
        .collect()
}

/// Every DataRow's cells as text (None = NULL), in order.
pub fn data_rows(messages: &[Msg]) -> Vec<Vec<Option<String>>> {
    data_rows_bytes(messages)
        .into_iter()
        .map(|row| {
            row.into_iter()
                .map(|cell| cell.map(|bytes| String::from_utf8_lossy(&bytes).into_owned()))
                .collect()
        })
        .collect()
}

pub fn binary_int4(value: i32) -> Vec<u8> {
    value.to_be_bytes().to_vec()
}

pub fn binary_int8(value: i64) -> Vec<u8> {
    value.to_be_bytes().to_vec()
}

/// Decode a binary int8 cell.
pub fn int8_of(cell: &[u8]) -> i64 {
    i64::from_be_bytes(cell.try_into().expect("an eight-byte int8"))
}

/// Run one test on a multi-thread runtime with the stack the server-backed
/// e2e suites need (the server-boot future is large in a debug build).
pub fn run_test(test: impl std::future::Future<Output = ()>) {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .thread_stack_size(8 * 1024 * 1024)
        .enable_all()
        .build()
        .expect("runtime")
        .block_on(test);
}
