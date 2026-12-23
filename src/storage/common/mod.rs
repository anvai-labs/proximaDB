//! Common utilities shared across storage engines
//!
//! This module provides reusable components for storage engine implementations,
//! including bitmap operations, compaction coordination, and memory-mapped I/O.

pub mod axis_flush_hook;
pub mod bitmap;
pub mod compaction_memory;
pub mod compaction_orchestrator;
pub mod compaction_utils;
pub mod flush_handler_trait;
pub mod mmap_vectors;
pub(crate) mod segment_read;

// Test utilities (only available in test builds)
#[cfg(test)]
pub mod compaction_test_utils;

pub use bitmap::*;
pub use compaction_memory::*;
pub use compaction_orchestrator::*;
pub use compaction_utils::*;
pub use flush_handler_trait::*;

#[cfg(test)]
pub use compaction_test_utils::*;
