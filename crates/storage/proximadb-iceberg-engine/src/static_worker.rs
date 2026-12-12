//! Optional module 01g ingress. Digest comparison binds exact bytes from an
//! authenticated supervisor. The host still owns storage and live permissions.
use proximadb_kernel::error::StorageError;
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::{StaticRunInput, read_err};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    version: u32,
    kind: String,
    assignment_sha256: String,
    alias: String,
    table_uuid: String,
    snapshot_id: String,
    schema_id: i32,
    metadata_sha256: String,
    field_ids: Vec<i32>,
}

/// Verified portable input. No authority, URI, plan or credentials are conveyed.
pub struct StaticWorker {
    wire: Wire,
    table_uuid: uuid::Uuid,
    snapshot_id: i64,
    assignment: [u8; 32],
    metadata: [u8; 32],
}

fn invalid() -> StorageError {
    read_err("static worker", "invalid or mismatched input")
}

fn digest(text: &str) -> Result<[u8; 32], StorageError> {
    if text.len() != 64
        || !text
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return Err(invalid());
    }
    let mut out = [0; 32];
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&text[i * 2..i * 2 + 2], 16).map_err(|_| invalid())?;
    }
    Ok(out)
}

impl StaticWorker {
    /// Supply the expected digest independently of the descriptor transport.
    pub fn decode(bytes: &[u8], expected: [u8; 32]) -> Result<Self, StorageError> {
        if bytes.len() > 65536
            || bytes.iter().find(|b| !b.is_ascii_whitespace()) != Some(&b'{')
            || <[u8; 32]>::from(Sha256::digest(bytes)) != expected
        {
            return Err(invalid());
        }
        let wire: Wire = serde_json::from_slice(bytes).map_err(|_| invalid())?;
        let table_uuid = uuid::Uuid::parse_str(&wire.table_uuid).map_err(|_| invalid())?;
        let snapshot_id = wire.snapshot_id.parse::<i64>().map_err(|_| invalid())?;
        if wire.version != 1
            || wire.kind != "iceberg_static_main"
            || table_uuid.to_string() != wire.table_uuid
            || snapshot_id.to_string() != wire.snapshot_id
            || wire
                .alias
                .chars()
                .all(|c| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
            || wire.schema_id < 0
            || wire.field_ids.iter().any(|id| *id <= 0)
        {
            return Err(invalid());
        }
        Ok(Self {
            table_uuid,
            snapshot_id,
            assignment: digest(&wire.assignment_sha256)?,
            metadata: digest(&wire.metadata_sha256)?,
            wire,
        })
    }

    pub fn as_run_input(&self) -> StaticRunInput<'_> {
        StaticRunInput {
            assignment_sha256: self.assignment,
            alias: &self.wire.alias,
            table_uuid: self.table_uuid,
            snapshot_id: self.snapshot_id,
            schema_id: self.wire.schema_id,
            metadata_sha256: self.metadata,
            field_ids: &self.wire.field_ids,
        }
    }
}
