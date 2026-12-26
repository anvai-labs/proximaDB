// Copyright 2025 ProximaDB
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! # Metadata Storage System
//!
//! Storage-layer metadata helpers:
//! - **`backends/`**: Legacy backend helpers
//! - **`catalog_config`**: Neutral config JSON serialization for catalog persistence
//! - **`collection_mapping`**: Bidirectional `CatalogTableSchema` ⇄ proto `Collection` mapping
//! - **`single_index`**: In-memory collection index helper
//! - **`write_ahead_log`**: Metadata WAL types

pub use crate::storage::transaction_coordinator;
pub mod backends;
pub mod catalog_config;
pub mod collection_mapping;
pub mod single_index;
pub mod write_ahead_log;

// Re-exports
pub use transaction_coordinator::TransactionId;
pub use write_ahead_log::{
    MetadataWALConfig, MetadataWriteAheadLog, SystemMetadata, VersionedCollectionMetadata,
};
