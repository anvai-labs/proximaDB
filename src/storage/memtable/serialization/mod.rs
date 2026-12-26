//! Serialization Strategies for Memtable Data
//!
//! Provides pluggable serialization formats for different use cases:
//! - Bincode: High performance native Rust (canonical WAL/memtable wire format, ADR-098 D4)
//! - JSON: Human readable debugging

pub mod bincode;
pub mod json;

use anyhow::Result;
use serde::{Serialize, de::DeserializeOwned};

/// Generic serialization trait
pub trait MemtableSerializer: Send + Sync {
    /// Serialize data to bytes
    fn serialize<T: Serialize>(&self, data: &T) -> Result<Vec<u8>>;

    /// Deserialize data from bytes
    fn deserialize<T: DeserializeOwned>(&self, data: &[u8]) -> Result<T>;

    /// Get serializer name
    fn name(&self) -> &'static str;
}
