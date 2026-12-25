// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! Newer copies of a search's hits, in segments whose scan did not report every row
//! (TD-SST-2).
//!
//! An approximate scan returns a segment's best rows and says nothing about the others, and a
//! segment the plan skips says nothing at all. When a row was updated or deleted, its newer copy
//! may be one of those rows: the older copy, in another segment, must not answer the search. So
//! the hits are looked up by id where a newer copy can be.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Context, Result};
use futures::future::join_all;
use proximadb_block_format::col_id;
use proximadb_records::{NewestVersionIndex, VersionKey, is_append_only_oid};
use proximadb_storage_common::segment_layout::SegmentFooterIndex;

use super::deferred::DeferredRehydrate;
use super::{DirectoryChoices, VersionedCandidate};
use crate::storage::engines::sst::centroid_directory_reader::DirectoryChoice;
use crate::storage::engines::sst::core::SstEngine;
use crate::storage::engines::sst::segment_format::{
    CacheTier, block_row_offsets, read_records_by_positions, scope_directory_cells, segment_layout,
};

/// How many segments one search asks at a time: each may load the index of its ids.
const SEGMENTS_AT_A_TIME: usize = 4;

/// The first and last write time of a row block; `None` when the footer does not state them, or
/// when a row has no write time and is ordered by its creation time instead.
fn write_times(footer: &SegmentFooterIndex, block: usize) -> Option<(i64, i64)> {
    let zone = &footer.block_stats.get(block)?.as_ref()?.zone;
    zone.i64_bounds(col_id::UPDATED_AT)
        .filter(|(first, _)| *first > 0)
}

/// The time of the last write in a segment; `None` when a row block does not state its times.
fn last_write_ns(footer: &SegmentFooterIndex) -> Option<i64> {
    (0..footer.blocks.len())
        .map(|block| write_times(footer, block).map(|(_, last)| last))
        .collect::<Option<Vec<i64>>>()?
        .into_iter()
        .max()
}

/// Drop the hits that are newer than every row of a segment.
fn drop_newer_hits(wanted: &mut HashMap<&str, VersionKey>, footer: Option<&SegmentFooterIndex>) {
    if let Some(last) = footer.and_then(last_write_ns) {
        wanted.retain(|_, key| key.updated_at_ns <= last);
    }
}

impl SstEngine {
    /// Observe into `versions` each copy of a hit in `segments` that may be newer than the hit.
    /// The result names the segments that could not be read, with the error.
    pub(in crate::storage::engines::sst) async fn observe_newer_copies(
        &self,
        segments: &[String],
        hits: &[VersionedCandidate],
        deferred: Option<&DeferredRehydrate>,
        directory: &DirectoryChoices,
        versions: &mut NewestVersionIndex,
    ) -> Vec<(String, anyhow::Error)> {
        // The newest hit of each row. A hit whose row could not be read has no time to
        // compare, and rows without an id of their own are not copies of each other.
        let mut newest: HashMap<&str, VersionKey> = HashMap::new();
        for (hit, key) in hits {
            let key = key.unwrap_or_else(|| super::version_key_from_hit(hit));
            if key.updated_at_ns == i64::MIN || is_append_only_oid(&hit.id) {
                continue;
            }
            let known = newest.entry(hit.id.as_str()).or_insert(key);
            *known = (*known).max(key);
        }
        let hits = newest;
        if hits.is_empty() {
            return Vec::new();
        }
        let mut failed = Vec::new();
        for group in segments.chunks(SEGMENTS_AT_A_TIME) {
            let reads = group.iter().map(|path| {
                // The lookup reads id chunks and row blocks beside the scans' own reads.
                crate::observability::io_trace::scope_concurrent_unit(self.copies_in(
                    path,
                    &hits,
                    deferred,
                    directory.get(path),
                ))
            });
            for (path, copies) in group.iter().zip(join_all(reads).await) {
                match copies {
                    Ok(copies) => {
                        for (id, key) in copies {
                            versions.observe(&id, key);
                        }
                    }
                    Err(error) => failed.push((path.clone(), error)),
                }
            }
        }
        failed
    }

    /// The versions of `hits` in one segment that may be newer. A row block whose first write is
    /// later than the hit answers with that time and is not read: the copy is at least that new.
    /// What the collection's directory and the filter of the segment's ids answer costs no read.
    async fn copies_in(
        &self,
        path: &str,
        hits: &HashMap<&str, VersionKey>,
        deferred: Option<&DeferredRehydrate>,
        choice: Option<&Arc<DirectoryChoice>>,
    ) -> Result<Vec<(String, VersionKey)>> {
        let fs = self.filesystem().get_filesystem(path)?;
        let cache = self.segment_invariants_cache.as_deref();
        let ids = self.oid_resolver_cache.as_ref();
        let mut wanted = hits.clone();
        wanted.retain(|id, _| {
            !deferred.is_some_and(|deferred| deferred.has_resolved(path, id))
                && !ids.is_some_and(|ids| ids.rules_out(path, id))
        });
        if wanted.is_empty() {
            return Ok(Vec::new());
        }
        let planned = choice.and_then(|choice| choice.footer());
        drop_newer_hits(&mut wanted, planned.as_ref());
        if wanted.is_empty() {
            return Ok(Vec::new());
        }
        let (footer, resolver) = match (planned, ids.and_then(|ids| ids.get(path))) {
            (Some(footer), Some(resolver)) => (footer, resolver),
            // The directory does not say where the id index is.
            _ => {
                let tier = CacheTier::Rehydrate;
                let (_, footer) =
                    segment_layout(fs.as_ref(), path, cache, tier, "newer copy").await?;
                drop_newer_hits(&mut wanted, Some(&footer));
                if wanted.is_empty() {
                    return Ok(Vec::new());
                }
                let resolver = self.segment_resolver(path, &footer).await?;
                (footer, resolver.context("the segment has no id index")?)
            }
        };
        let (starts, _) = block_row_offsets(&footer);
        let mut copies = Vec::new();
        let mut unknown = Vec::new();
        for (id, key) in &wanted {
            for &position in resolver.positions_of(id) {
                let block = starts.partition_point(|start| *start <= u64::from(position));
                match write_times(&footer, block.saturating_sub(1)) {
                    Some((_, last)) if last < key.updated_at_ns => {}
                    Some((first, _)) if first > key.updated_at_ns => {
                        let at_least = VersionKey {
                            updated_at_ns: first,
                            tombstone: false,
                            version: 0,
                        };
                        copies.push((id.to_string(), at_least));
                    }
                    _ => unknown.push(position),
                }
            }
        }
        let read = read_records_by_positions(fs.as_ref(), path, &unknown, &[], &[], None, cache);
        let rows = scope_directory_cells(choice.cloned(), read).await?;
        copies.extend(rows.into_iter().flatten().map(|row| {
            let key = row.version_key();
            (row.oid, key)
        }));
        Ok(copies)
    }
}
