//! Query execution readers for HELIX engine
//!
//! This module provides efficient reading and searching of HELIX SSTables
//! with Hilbert-based pruning and Proxima decoding.

use anyhow::{Context, Result};
use futures::future::join_all;
use std::collections::HashMap;
use std::sync::Arc;
use tracing::{debug, info, trace};

use crate::core::search::results::OptimizedSearchRecord;
use crate::storage::persistence::filesystem::FileSystem;
use proximadb_distance_kernel::DistanceMetric;

use super::SStableMetadata;

/// Check if SSTable might contain specific vector IDs using bloom filter
pub async fn check_bloom_filter(
    sstable: &SStableMetadata,
    vector_ids: &[String],
) -> Result<Vec<bool>> {
    // Bloom checking is not implemented here. CONSERVATIVE: every id "might
    // be present" -- no pruning (TD-BLOOM-1 / TD-FACADE-1). This function stays
    // on the capability-facade count on purpose: answering safely is a
    // severity fix, not an implementation.
    //
    // HELIX background compaction DOES write real filters into
    // `bloom_filter` (`helix/compaction.rs`: `BloomFilterConfig::for_sstable(
    // chunk.len())` -> `Some(bloom.serialize())`). What it does not persist is
    // the filter's parameters. This reader used to rebuild a filter around
    // those bytes with *invented* ones -- `bits_per_key: 10`,
    // `expected_items: 10000`, `ByteAligned` -- while the writer sized for
    // `chunk.len()` items. `might_contain` is only meaningful under the
    // writer's (k, m, strategy), so its answers were arbitrary, and the false
    // ones are consumed by `search_sstable` as "prune this SSTable" => silently
    // dropped results.
    //
    // Answering "maybe present" is the safe answer that exists, so it wins over
    // a refusal: an `Err` here would propagate through `?` in every caller and
    // fail the whole query the day someone passes `candidate_ids`. (Today all
    // three `search_sstable` callers pass `candidate_ids: None`, so this
    // function is not reached at all.) Making pruning real means persisting the
    // parameters next to the bits and parsing them here -- an on-disk format
    // change under CLAUDE.md #8.
    if sstable.bloom_filter.is_some() {
        debug!(
            "HELIX bloom bytes present but filter parameters are not persisted; \
             not pruning (TD-BLOOM-1)"
        );
    }
    Ok(vec![true; vector_ids.len()])
}

/// Search an SSTable for nearest vectors with type-safe FilterExpression support
pub async fn search_sstable(
    filesystem: &Arc<
        crate::storage::persistence::filesystem::caching_filesystem::UnifiedCachingFilesystem,
    >,
    sstable: &SStableMetadata,
    query_vector: &[f32],
    k: usize,
    distance_metric: &DistanceMetric,
    distance_compute: &Arc<proximadb_distance_kernel::engine::UnifiedDistanceCompute>,
    filter_expression: Option<&proximadb_filter_expression::FilterExpression>,
    candidate_ids: Option<&[String]>, // Optional IDs to check via bloom filter
    collection: Option<&crate::proto::proximadb_v1::Collection>,
    prune: &crate::core::search::BlockPruneConfig,
) -> Result<HelixSstableResults> {
    // Check bloom filter if candidate IDs provided
    if let Some(ids) = candidate_ids
        && !ids.is_empty()
        && sstable.bloom_filter.is_some()
    {
        let bloom_results = check_bloom_filter(sstable, ids).await?;

        // Skip this SSTable if none of the candidate IDs might be present
        if !bloom_results.iter().any(|&present| present) {
            debug!("Skipping SSTable due to bloom filter pruning");
            return Ok(HelixSstableResults::default());
        }
    }

    debug!(
        "Searching SSTable at level {} with {} vectors",
        sstable.level, sstable.num_vectors
    );

    let search_results = super::proxima::search_helix_sstable(
        filesystem,
        &sstable.path,
        query_vector,
        k,
        distance_metric,
        distance_compute,
        collection,        // Pass collection for type-safe metadata deserialization
        filter_expression, // Pass FilterExpression for type-safe filtering
        prune,
    )
    .await?;

    // Convert the search results to OptimizedSearchRecord format
    let super::proxima::HelixSegmentScan {
        hits: segment_hits,
        versions,
    } = search_results;
    let mut results = Vec::with_capacity(segment_hits.len());
    for super::proxima::HelixSegmentHit {
        id,
        distance,
        score,
        metadata: sql_metadata,
        valid_to_ns,
        key,
    } in segment_hits
    {
        // Filter is now applied inside search_helix_sstable using type-safe SqlValue evaluation

        // Metadata is already SqlValue format from search_helix_sstable
        // IMPORTANT: score field contains normalized similarity (0-1, higher = better)
        // This is used for sorting in VOS and display to users
        let mut record = OptimizedSearchRecord::new(id, score)
            .with_similarity(score)
            .with_metadata(sql_metadata);
        // Carry the TTL so the service dead filter and the query cache's
        // earliest-expiry see it (TD-QCACHE-TTL-1), and the version facts so
        // the service merge resolves this copy against the WAL delta by the
        // same rule (`resolve_freshest`).
        record.valid_to_ns = valid_to_ns;
        // The hit wire unit is ms.
        record.updated_at = Some(key.updated_at_ns / 1_000_000);
        record.version = u32::try_from(key.version).ok();

        results.push(HelixHit {
            record,
            key,
            distance,
        });
    }

    Ok(HelixSstableResults {
        hits: results,
        versions,
    })
}

/// One candidate: the wire record, its newest-copy key and the distance it is
/// ranked by (lower is nearer). A score is squeezed into 0..=1, so two far
/// apart distances can share one; the distance keeps the order.
pub struct HelixHit {
    pub record: OptimizedSearchRecord,
    pub key: proximadb_records::VersionKey,
    pub distance: f32,
}

/// One SSTable's candidates (each with its newest-copy key) plus the
/// newest-copy index over every row that SSTable's scan read.
#[derive(Default)]
pub struct HelixSstableResults {
    pub hits: Vec<HelixHit>,
    pub versions: proximadb_records::NewestVersionIndex,
}

/// Merge per-SSTable results into the global top-k, keeping only each id's
/// NEWEST copy across every SSTable scanned (TD-ENGINE-MVCC-1). Without this
/// an older live copy in one SSTable resurfaced when the id's newest copy, in
/// another SSTable, was a tombstone or had expired: each SSTable filtered its
/// own dead rows, so no layer ever saw both copies.
///
/// Exact over the rows the scans READ. A newer copy in a block that centroid
/// pruning never read cannot shadow an older one; deletion vectors with
/// supersede-on-upsert (ADR-025) close that structurally.
pub fn resolve_across_sstables(
    scans: Vec<HelixSstableResults>,
    k: usize,
) -> Vec<OptimizedSearchRecord> {
    let mut global = proximadb_records::NewestVersionIndex::new();
    let mut hits = Vec::new();
    for scan in scans {
        global.merge(scan.versions);
        hits.extend(scan.hits);
    }
    // Compaction publishes its replacement before retiring its inputs. Equal
    // versions are copies of the same logical result and share one top-k slot.
    let mut positions = HashMap::new();
    let mut distinct: Vec<HelixHit> = Vec::new();
    for hit in hits {
        if !global.is_newest(&hit.record.id, &hit.key) {
            continue;
        }
        if let Some(&position) = positions.get(&hit.record.id) {
            let current: &mut HelixHit = &mut distinct[position];
            if hit.distance < current.distance {
                *current = hit;
            }
        } else {
            positions.insert(hit.record.id.clone(), distinct.len());
            distinct.push(hit);
        }
    }
    distinct.sort_by(|a, b| a.distance.total_cmp(&b.distance));
    distinct.truncate(k);
    distinct.into_iter().map(|hit| hit.record).collect()
}

/// Get-by-id resolution across SSTables: the NEWEST copy of the id wins
/// (shared `VersionKey` order), and only then is it dead-filtered
/// (TD-ENGINE-MVCC-1). Independent of the order SSTables are listed in, so an
/// older live copy can never beat a newer dead one.
pub fn newest_live_copy(
    copies: impl IntoIterator<Item = proximadb_records::ProximaRecord>,
    now_ns: i64,
) -> Option<proximadb_records::ProximaRecord> {
    let newest = copies.into_iter().reduce(|best, copy| {
        if copy.version_key().supersedes(&best.version_key()) {
            copy
        } else {
            best
        }
    })?;
    (!newest.is_dead(now_ns)).then_some(newest)
}

/// Marks a row that has no vector. A block needs one dimension for all of its rows, so the
/// writer gives such a row a stand-in vector (TD-FLUSH-9).
pub(super) const NO_VECTOR: &str = "__proximadb_no_vector";

/// The engine reads every HELIX block through here, so that a stand-in vector never leaves the
/// segment. Only the raw file export reads blocks without it.
pub(super) fn decode_block(
    data: &[u8],
    collection: Option<&crate::proto::proximadb_v1::Collection>,
) -> Result<crate::storage::engines::core::formats::proximablocks::ProximaDataBlock> {
    use crate::storage::engines::core::formats::proximablocks::ProximaDataBlock;
    let mut block = ProximaDataBlock::deserialize(data, collection)?;
    for record in &mut block.records {
        if record.props.remove(NO_VECTOR).is_some() {
            record.embeddings.clear();
        }
    }
    Ok(block)
}

/// Decode every row from raw HELIX segment bytes, including dead copies.
pub(crate) fn decode_helix_sstable_records(
    file_data: &[u8],
) -> Result<Vec<proximadb_records::ProximaRecord>> {
    if file_data.len() < 12 {
        anyhow::bail!(
            "HELIX segment too short ({} bytes, need at least 12)",
            file_data.len()
        );
    }
    let magic = &file_data[0..4];
    if magic != crate::storage::engines::constants::HELIX_MAGIC {
        anyhow::bail!(
            "invalid HELIX magic bytes: got {magic:?}, expected {:?}",
            crate::storage::engines::constants::HELIX_MAGIC
        );
    }
    let version = u32::from_le_bytes([file_data[4], file_data[5], file_data[6], file_data[7]]);
    if !matches!(version, 1 | 2) {
        anyhow::bail!("unsupported HELIX segment format version {version}");
    }

    let mut cursor = std::io::Cursor::new(file_data);
    cursor.set_position(8);

    // Read number of blocks
    let mut num_blocks_bytes = [0u8; 4];
    std::io::Read::read_exact(&mut cursor, &mut num_blocks_bytes)?;
    let num_blocks = u32::from_le_bytes(num_blocks_bytes);

    let mut records = Vec::new();

    // Read blocks
    for _ in 0..num_blocks {
        // Read block size
        let mut size_bytes = [0u8; 4];
        std::io::Read::read_exact(&mut cursor, &mut size_bytes)?;
        let block_size = u32::from_le_bytes(size_bytes) as usize;

        let start = usize::try_from(cursor.position()).context("invalid HELIX block offset")?;
        let end = start
            .checked_add(block_size)
            .context("invalid HELIX block size")?;
        let block_data = cursor
            .get_ref()
            .get(start..end)
            .context("truncated HELIX block")?;
        let block = decode_block(block_data, None)?;
        cursor.set_position(end as u64);

        records.extend(block.records);
    }

    Ok(records)
}

/// Read every row from a HELIX segment, including dead copies.
pub(super) async fn read_sstable_records(
    filesystem: &dyn FileSystem,
    path: &std::path::Path,
) -> Result<Vec<proximadb_records::ProximaRecord>> {
    // Read file data
    let file_data = filesystem
        .read(path.to_str().context("invalid HELIX segment path")?)
        .await?;
    decode_helix_sstable_records(&file_data)
}

/// Find a specific vector by ID
pub async fn find_vector_by_id(
    filesystem: &Arc<
        crate::storage::persistence::filesystem::caching_filesystem::UnifiedCachingFilesystem,
    >,
    sstable: &SStableMetadata,
    vector_id: &str,
) -> Result<Option<proximadb_records::ProximaRecord>> {
    // Check bloom filter if available
    if let Some(ref _bloom_data) = sstable.bloom_filter {
        // Deserialize and check bloom filter
        // If not present, return early
        // (Implementation would use actual bloom filter)
    }

    // Read file data
    let file_data = filesystem.read(&sstable.path.to_string_lossy()).await?;
    let mut cursor = std::io::Cursor::new(file_data);

    // Skip magic and version
    cursor.set_position(8);

    // Read number of blocks
    let mut num_blocks_bytes = [0u8; 4];
    std::io::Read::read_exact(&mut cursor, &mut num_blocks_bytes)?;
    let num_blocks = u32::from_le_bytes(num_blocks_bytes);

    let mut newest: Option<proximadb_records::ProximaRecord> = None;
    // Read blocks
    for _ in 0..num_blocks {
        // Read block size
        let mut size_bytes = [0u8; 4];
        std::io::Read::read_exact(&mut cursor, &mut size_bytes)?;
        let block_size = u32::from_le_bytes(size_bytes) as usize;

        // Read block data
        let mut block_data = vec![0u8; block_size];
        std::io::Read::read_exact(&mut cursor, &mut block_data)?;

        // Deserialize block
        let block = decode_block(&block_data, None)?;

        // Keep this file's NEWEST copy of the id, dead or alive: the caller
        // resolves across every SSTable and only then applies the dead filter
        // (TD-ENGINE-MVCC-1). Returning `None` for a dead copy here let the
        // caller fall through to an older live copy in another file.
        for record in block.records {
            if record.oid == vector_id
                && newest
                    .as_ref()
                    .is_none_or(|n: &proximadb_records::ProximaRecord| {
                        record.version_key().supersedes(&n.version_key())
                    })
            {
                newest = Some(record);
            }
        }
    }

    Ok(newest)
}

/// Parallel search across multiple SSTables with type-safe FilterExpression
///
/// This function distributes the search across multiple threads, with each
/// thread searching one or more SSTables in parallel for maximum performance.
pub async fn parallel_search(
    filesystem: Arc<
        crate::storage::persistence::filesystem::caching_filesystem::UnifiedCachingFilesystem,
    >,
    sstables: Vec<SStableMetadata>,
    query_vector: Vec<f32>,
    k: usize,
    distance_metric: DistanceMetric,
    distance_compute: Arc<proximadb_distance_kernel::engine::UnifiedDistanceCompute>,
    filter_expression: Option<proximadb_filter_expression::FilterExpression>,
    collection: Option<std::sync::Arc<crate::proto::proximadb_v1::Collection>>,
    block_prune: crate::core::search::BlockPruneConfig,
) -> Result<Vec<OptimizedSearchRecord>> {
    if sstables.is_empty() {
        return Ok(Vec::new());
    }

    info!(
        "Starting parallel search across {} SSTables",
        sstables.len()
    );
    let start = std::time::Instant::now();

    // Create search tasks for each SSTable
    let search_tasks = sstables.into_iter().enumerate().map(|(idx, sstable)| {
        let fs = filesystem.clone();
        let query = query_vector.clone();
        let metric = distance_metric;
        let dist_compute = distance_compute.clone();
        let filter_clone = filter_expression.clone();
        let collection_clone = collection.clone();
        let prune_config = block_prune.clone();

        tokio::spawn(async move {
            trace!(
                "Thread {} searching SSTable at level {}",
                idx, sstable.level
            );
            let thread_start = std::time::Instant::now();

            let result = search_sstable(
                &fs,
                &sstable,
                &query,
                k,
                &metric,
                &dist_compute,
                filter_clone.as_ref(),
                None,                                          // No candidate IDs for now
                collection_clone.as_ref().map(|c| c.as_ref()), // Pass collection for type-safe metadata
                &prune_config,
            )
            .await
            .with_context(|| format!("searching HELIX segment {}", sstable.path.display()));

            trace!("Thread {} completed in {:?}", idx, thread_start.elapsed());
            result
        })
    });

    // Wait for all search tasks to complete
    let results = join_all(search_tasks).await;

    let mut scans = Vec::with_capacity(results.len());
    for result in results {
        // A missing segment may contain the newest version or a tombstone.
        // Returning results from only the successful tasks can expose stale rows.
        scans.push(result.context("joining HELIX segment search task")??);
    }

    let searched = scans.len();
    let all_results = resolve_across_sstables(scans, k);
    info!(
        "Parallel search completed in {:?}: {} segments, {} results",
        start.elapsed(),
        searched,
        all_results.len()
    );

    Ok(all_results)
}

/// Backwards-compat alias for [`HelixReaderQueryStats`].
pub type QueryStats = HelixReaderQueryStats;

/// Statistics for query execution
#[derive(Debug, Default)]
pub struct HelixReaderQueryStats {
    pub sstables_scanned: usize,
    pub sstables_pruned: usize,
    pub blocks_scanned: usize,
    pub blocks_pruned: usize,
    pub vectors_evaluated: usize,
    pub pruning_ratio: f64,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn parallel_search_reports_a_missing_segment() -> Result<()> {
        use crate::storage::persistence::filesystem::{
            FilesystemConfig, FilesystemFactory, UnifiedCachingFilesystem,
        };

        let root = tempfile::tempdir()?;
        let path = root.path().join("retired.helix");
        let factory = FilesystemFactory::create(FilesystemConfig::default()).await?;
        let filesystem = Arc::new(UnifiedCachingFilesystem::new(
            factory.get_filesystem(path.to_string_lossy().as_ref())?,
            "collection".to_string(),
            "helix".to_string(),
        ));
        let segment = SStableMetadata {
            path,
            level: 0,
            hilbert_range: None,
            num_vectors: 1,
            size_bytes: 1,
            created_at: chrono::Utc::now(),
            blocks: Vec::new(),
            bloom_filter: None,
        };

        let error = parallel_search(
            filesystem,
            vec![segment],
            vec![1.0],
            1,
            DistanceMetric::Cosine,
            Arc::new(proximadb_distance_kernel::engine::UnifiedDistanceCompute::default()),
            None,
            None,
            crate::core::search::BlockPruneConfig::default(),
        )
        .await
        .expect_err("a missing segment must fail the search");
        assert!(error.to_string().contains("retired.helix"));
        Ok(())
    }

    #[tokio::test]
    async fn test_query_stats() {
        let stats = HelixReaderQueryStats {
            sstables_scanned: 10,
            sstables_pruned: 7,
            blocks_scanned: 30,
            blocks_pruned: 20,
            vectors_evaluated: 1000,
            pruning_ratio: 0.7,
        };

        assert_eq!(stats.sstables_scanned - stats.sstables_pruned, 3);
        assert_eq!(stats.pruning_ratio, 0.7);
    }
}

#[cfg(test)]
mod newest_live_copy_tests {
    use super::newest_live_copy;
    use proximadb_records::ProximaRecord;

    fn copy(updated_ns: i64, version: u64, valid_to_ns: Option<i64>) -> ProximaRecord {
        ProximaRecord {
            oid: "victim".to_string(),
            created_at_ns: updated_ns,
            updated_at_ns: updated_ns,
            record_version: version,
            valid_to_ns,
            ..Default::default()
        }
    }

    #[test]
    fn a_newer_dead_copy_hides_an_older_live_one_in_any_listing_order() {
        let now = 1_000_000;
        let v1_live = copy(100, 1, None);
        let v2_expired = copy(200, 2, Some(500));
        let tomb = copy(200, 0, Some(0));
        for dead in [v2_expired, tomb] {
            assert!(newest_live_copy([v1_live.clone(), dead.clone()], now).is_none());
            assert!(newest_live_copy([dead.clone(), v1_live.clone()], now).is_none());
        }
    }

    #[test]
    fn the_newest_live_copy_is_returned() {
        let now = 1_000_000;
        let got = newest_live_copy(
            [copy(100, 1, None), copy(300, 3, None), copy(200, 2, None)],
            now,
        )
        .map(|r| r.record_version);
        assert_eq!(got, Some(3));
        assert!(newest_live_copy(Vec::new(), now).is_none());
    }

    #[test]
    fn decode_helix_sstable_records_rejects_bad_magic_and_unknown_version() {
        use super::decode_helix_sstable_records;

        // 12-byte zeroed file with num_blocks == 0 and bad magic must fail explicitly.
        let zeroed = [0u8; 12];
        let err = decode_helix_sstable_records(&zeroed)
            .expect_err("bad-magic zero-block HELIX file must fail");
        assert!(
            err.to_string().contains("invalid HELIX magic"),
            "unexpected error: {err}"
        );

        // Valid magic with unsupported version must also fail explicitly.
        let mut bad_ver = Vec::new();
        bad_ver.extend_from_slice(&crate::storage::engines::constants::HELIX_MAGIC);
        bad_ver.extend_from_slice(&99u32.to_le_bytes());
        bad_ver.extend_from_slice(&0u32.to_le_bytes());
        let err = decode_helix_sstable_records(&bad_ver)
            .expect_err("unsupported HELIX format version must fail");
        assert!(
            err.to_string()
                .contains("unsupported HELIX segment format version"),
            "unexpected error: {err}"
        );
    }
}
