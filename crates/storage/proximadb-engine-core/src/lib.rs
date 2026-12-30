//! Shared engine-core ops + formats, hoisted out of the root crate (root-crate
//! decomposition, engines extraction). Root re-exports the public surface via
//! thin shims. Occupants: the `simd_decode` ops subtree and hermetic
//! `proximablocks` sub-leaves (header_metadata, per_column_alignment).

pub mod coalesce_strategy;
pub mod implicit_id_generator;
pub mod ops_compression;
pub mod parquet_write_engine;
pub mod proximablocks;
pub mod simd_decode;
pub mod sst_format_types;

/// Shared test doubles (no-op `FilesystemPort`, …) — test builds only.
#[cfg(test)]
pub(crate) mod testutil;
