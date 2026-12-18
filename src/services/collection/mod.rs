//! Collection management
//!
//! Handles collection lifecycle, metadata, and configuration

pub mod catalog_rekey;
#[cfg(test)]
mod collection_id_restart_tests;
pub mod engine_selector;
pub mod manager;
pub mod owner_backfill;
pub mod recall_target;
pub mod reservation;
#[cfg(test)]
pub(crate) mod same_name_fixture_tests;
pub mod security;
pub mod storage_class;

pub use manager::{
    CollectionService as Collections, CollectionServiceBuilder as Builder,
    CollectionServiceResponse as Response,
};
pub use reservation::ReservationRegistry;
pub use security::SecureCollectionService;

/// Type alias for [`Collections`] (primary collection management service).
pub type Manager = Collections;
