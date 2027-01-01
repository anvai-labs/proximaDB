//! Mixed-format vector-segment read primitives (P3 Phase A).
//!
//! ProximaDB's vector engines (SST/HELIX) historically persist segments as
//! row-based [`ProximaDataBlock`] (raw f32). The RaBitQ path (P3) stores vectors in
//! the columnar PAX segment format, which carries quantized codes and enables ~30×
//! ANN. To migrate additively — mixed-read-safe and default-OFF — a reader must
//! recognise both formats straight from the on-disk bytes.
//!
//! This module is the read-side foundation: a byte-based [`SegmentFormat::detect`]
//! and a [`read_segment_records`] router that decodes either format back to
//! `Vec<ProximaRecord>`, reusing the canonical PAX inverse
//! ([`PaxSegmentScanner::read_records`]). It writes nothing and changes no live read
//! path. The wiring into the cold-search / compaction / recovery sites (Phase A.2)
//! and the PAX write side (Phase B) build on top of this primitive.
//!
//! Detection is unambiguous by magic: a PAX segment starts with the PAX block magic
//! `PBLK` (`0x50…`) and ends with the segment magic `PAXSEG01`; a `ProximaDataBlock`
//! starts with the columnar version byte `0x01` or a compression marker
//! `0x02..=0x0E` — disjoint from `PBLK`, so the legacy path is never mis-routed.

use crate::storage::engines::sst::segment_io::ResidentRangeRead as _;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

use anyhow::Result;
use proximadb_block_format::BLOCK_MAGIC;
use proximadb_block_format::{BlockCompression, BlockMode, RankMetric, VectorQuant, col_id};
use proximadb_cache::{CacheKind, L2CacheStats, L2Class, PersistentByteStore, canonical_location};
use proximadb_records::ProximaRecord;
use proximadb_storage_common::pax_block::{
    PaxSegmentScanner, PaxSegmentWriter, SEGMENT_MAGIC, ScanPredicate, SegmentMeta,
};
use proximadb_storage_common::segment_layout::{SEG_HEADER_MAGIC, SEG_HEADER_PREFIX_LEN};
#[cfg(test)]
use proximadb_storage_common::segment_layout::{
    SEG_LAYOUT_VERSION, SegmentHeaderPrefix, is_coalesced_segment,
};

use crate::storage::engines::core::formats::proximablocks::ProximaDataBlock;
use crate::storage::engines::sst::centroid_directory_reader::DirectoryChoice;
use crate::storage::engines::sst::shortlist_policy::ShortlistPolicy;
use crate::storage::engines::sst::survivor_range_cache::SurvivorRangeCache;

// `SegmentFormat` (detection + `is_pax_segment`) now lives in the format layer —
// `proximadb_storage_common::segment_layout` — so the mixed-format detection
// primitive is unit-testable without linking the root crate. Re-exported here so
// every existing `crate::storage::engines::sst::segment_format::SegmentFormat`
// reference (and the router below) resolves unchanged (behavior-neutral move).
pub use proximadb_storage_common::segment_layout::SegmentFormat;

// TD-USUB-5 / ADR-094 §4: the decode seam. `RecordReader` and its two
// format-layer implementations live beside the formats they read; re-exported
// here so the router and its callers keep one import path.
pub use proximadb_storage_common::segment_reader::{
    ParquetRecordReader, PaxRecordReader, RecordReader, SegmentReadContext,
};

/// Reads legacy row-based [`ProximaDataBlock`] segments (raw f32).
///
/// This implementation lives in the root crate rather than beside its two
/// siblings in `proximadb-storage-common` because [`ProximaDataBlock`] is defined
/// in `proximadb-engine-core`, which sits *above* the format layer. The trait is
/// the seam that lets all three readers be selected uniformly anyway.
#[derive(Debug, Clone, Copy, Default)]
pub struct ProximaBlocksRecordReader;

impl RecordReader for ProximaBlocksRecordReader {
    fn format(&self) -> SegmentFormat {
        SegmentFormat::ProximaBlocks
    }

    fn read_records(
        &self,
        bytes: &[u8],
        _ctx: &SegmentReadContext<'_>,
    ) -> Result<Vec<ProximaRecord>> {
        // Every format that is not recognised ends here, and the legacy decoder takes any
        // first byte. It would read lengths out of a PAX segment with a damaged end.
        anyhow::ensure!(
            !bytes.starts_with(&BLOCK_MAGIC)
                && !bytes.starts_with(SEG_HEADER_MAGIC)
                && !bytes.ends_with(SEGMENT_MAGIC),
            "damaged PAX segment: its first or its last bytes are not those of a segment"
        );
        // The legacy block is self-describing — it carries its own column names,
        // embeddings and tenant — so the catalog-derived context is unused.
        Ok(ProximaDataBlock::deserialize(bytes)?.records)
    }
}

/// The dispatch table: one [`RecordReader`] per [`SegmentFormat`].
///
/// This is the substance of TD-USUB-5's compute-seam change — the decode rule for
/// a format is now addressable on its own, so adding a format is adding an arm
/// here plus a magic in `SegmentFormat::detect`, never editing a decode body.
///
/// The `match` is deliberately exhaustive (no `_` arm) so a future
/// [`SegmentFormat`] variant is a compile error here rather than a silent
/// fall-back to the legacy decoder.
pub fn record_reader_for(format: SegmentFormat) -> Box<dyn RecordReader> {
    match format {
        SegmentFormat::Pax => Box::new(PaxRecordReader),
        SegmentFormat::Parquet => Box::new(ParquetRecordReader),
        SegmentFormat::ProximaBlocks => Box::new(ProximaBlocksRecordReader),
    }
}

/// Decode a persisted vector segment back to records, routing on the detected format.
///
/// Detection ([`SegmentFormat::detect`]) picks the format from the bytes' magic;
/// [`record_reader_for`] picks the reader. PAX decodes via the format-layer
/// inverse (`read_pax_segment_records`), Parquet via the canonical
/// `parquet_bytes_to_record_batches` + Arrow→records mapping, legacy via
/// [`ProximaDataBlock::deserialize`]. This root-level router is the single
/// mixed-read entry called from the cold-search, compaction, and recovery paths.
///
/// Its signature and its behaviour on `PBLK`/`PXH1`/legacy bytes are unchanged by
/// the move to trait dispatch — the same detection feeds the same decoders. The
/// behavioural differences are that Parquet bytes, which previously fell to the
/// legacy default and were handed to a decoder that cannot read them, now reach a
/// reader that can, and that a PAX segment with a damaged end is an error.
///
/// `embedding_model_ids` / `user_column_keys` are the collection's schema keys used
/// to reconstruct PAX records positionally (empty slices = best-effort defaults);
/// they are ignored for the legacy and Parquet formats, which are self-describing.
///
/// `tenant_ctx` is the segment's owning tenant (from the catalog/path); it is
/// stamped onto rows whose tenant column was dropped (catalog-resolution) and is
/// ignored when the column is present. `None` keeps stored values verbatim.
pub fn read_segment_records(
    bytes: &[u8],
    embedding_model_ids: &[String],
    user_column_keys: &[String],
    tenant_ctx: Option<&str>,
) -> Result<Vec<ProximaRecord>> {
    let ctx = SegmentReadContext::new(embedding_model_ids, user_column_keys, tenant_ctx);
    record_reader_for(SegmentFormat::detect(bytes)).read_records(bytes, &ctx)
}

/// Write `records` as a PAX vector segment at `path` — the write-side inverse of
/// [`read_segment_records`] for the PAX format, via the canonical [`PaxSegmentWriter`]
/// (no hand-rolled encoder, per the storage-format-migration mandate). Phase B's
/// flag-gated SST flush arm calls this against the local staging path; the resulting
/// file is detected as [`SegmentFormat::Pax`] and reads back through the same router.
///
/// `embedding_count` is the collection's embedding-modality count (≥1). `quant` selects
/// the vector quantization strategy (P3 Phase D): `VectorQuant::Auto` keeps the env
/// default (SQ8 unless `PROXIMADB_VECTOR_RABITQ_ENABLE`), `RaBitQ` writes ~30× binary codes.
///
/// `target_block` is the optional target block size in bytes (TD-156 / ADR-026
/// configurable geometry). `None` keeps the writer default; a larger value (e.g.
/// 8-16 MiB for object storage) coalesces rows into fewer blocks, cutting the
/// per-block ranged-GET count — the fragmentation lever measured by the
/// footer-cache economics harness. Mixed-read-safe: block size is a per-segment
/// write choice and is irrelevant to the magic-detected read router.
pub fn write_pax_segment(
    path: &Path,
    records: &[ProximaRecord],
    collection_id: &str,
    embedding_count: usize,
    quant: VectorQuant,
    target_block: Option<usize>,
    destination_url: Option<&str>,
) -> Result<SegmentMeta> {
    write_pax_segment_with_f32_tier(
        path,
        records,
        collection_id,
        embedding_count,
        quant,
        false,
        target_block,
        destination_url,
    )
}

/// Like [`write_pax_segment`] but optionally emits the exact-f32 tier (P3 Phase
/// D). When `f32_tier` is true, each embedding also gets a co-located raw-f32
/// stripe at `col_id::F32_TIER_BASE + i` for an exact
/// final rerank / `include_vectors`. The flush path calls this with the resolved
/// `pax_f32_tier` decision (default ON for lossy bases); tests use
/// [`write_pax_segment`] (no tier).
pub fn write_pax_segment_with_f32_tier(
    path: &Path,
    records: &[ProximaRecord],
    collection_id: &str,
    embedding_count: usize,
    quant: VectorQuant,
    f32_tier: bool,
    target_block: Option<usize>,
    destination_url: Option<&str>,
) -> Result<SegmentMeta> {
    write_pax_segment_full(
        path,
        records,
        collection_id,
        embedding_count,
        quant,
        VectorQuant::Sq8,
        f32_tier,
        target_block,
        destination_url,
    )
}

/// Full PAX segment write with configurable tier-1 quant, tier-2 rerank quant,
/// and optional f32 tier. This is the canonical write entry point; the legacy
/// `write_pax_segment_with_f32_tier` delegates with `Sq8` rerank (the default).
#[allow(clippy::too_many_arguments)]
pub fn write_pax_segment_full(
    path: &Path,
    records: &[ProximaRecord],
    collection_id: &str,
    embedding_count: usize,
    quant: VectorQuant,
    rerank_quant: VectorQuant,
    f32_tier: bool,
    target_block: Option<usize>,
    destination_url: Option<&str>,
) -> Result<SegmentMeta> {
    write_pax_segment_full_with_layout(
        path,
        records,
        collection_id,
        embedding_count,
        quant,
        rerank_quant,
        f32_tier,
        target_block,
        rg_layout_enabled(),
        &[],
        destination_url,
    )
}

/// Like [`write_pax_segment_full`] with an explicit row-group Region D switch
/// (TD-PAXRG-1) — the flush seam resolves the per-collection tag + env and
/// passes the result here. No-ops for non-RaBitQ-coalesced writes.
#[allow(clippy::too_many_arguments)]
pub fn write_pax_segment_full_with_layout(
    path: &Path,
    records: &[ProximaRecord],
    collection_id: &str,
    embedding_count: usize,
    quant: VectorQuant,
    rerank_quant: VectorQuant,
    f32_tier: bool,
    target_block: Option<usize>,
    rg_layout: bool,
    shred_spec: &[proximadb_block_format::ShredColumn],
    destination_url: Option<&str>,
) -> Result<SegmentMeta> {
    write_pax_segment_full_with_layout_and_fingerprint(
        path,
        records,
        collection_id,
        0,
        embedding_count,
        quant,
        rerank_quant,
        f32_tier,
        target_block,
        rg_layout,
        shred_spec,
        destination_url,
    )
}

/// Like [`write_pax_segment_full_with_layout`] with an explicit catalog
/// `schema_fingerprint` (`0` = legacy/absent sentinel).
#[allow(clippy::too_many_arguments)]
pub fn write_pax_segment_full_with_layout_and_fingerprint(
    path: &Path,
    records: &[ProximaRecord],
    collection_id: &str,
    schema_fingerprint: u64,
    embedding_count: usize,
    quant: VectorQuant,
    rerank_quant: VectorQuant,
    f32_tier: bool,
    target_block: Option<usize>,
    rg_layout: bool,
    shred_spec: &[proximadb_block_format::ShredColumn],
    destination_url: Option<&str>,
) -> Result<SegmentMeta> {
    Ok(write_pax_segment_full_internal(
        path,
        records,
        collection_id,
        schema_fingerprint,
        embedding_count,
        quant,
        rerank_quant,
        f32_tier,
        target_block,
        rg_layout,
        None,
        shred_spec,
        destination_url,
    )?
    .meta)
}

/// Cache-seed variant with an explicit row-group Region D switch (TD-PAXRG-1)
/// — the flush seam resolves the per-collection tag + env and passes it here.
#[allow(clippy::too_many_arguments)]
pub fn write_pax_segment_full_with_cache_seed_and_layout(
    path: &Path,
    records: &[ProximaRecord],
    collection_id: &str,
    embedding_count: usize,
    quant: VectorQuant,
    rerank_quant: VectorQuant,
    f32_tier: bool,
    target_block: Option<usize>,
    rg_layout: bool,
    include_sq8: bool,
    shred_spec: &[proximadb_block_format::ShredColumn],
    destination_url: Option<&str>,
) -> Result<proximadb_storage_common::pax_block::PaxSegmentWrite> {
    write_pax_segment_full_with_cache_seed_and_layout_and_fingerprint(
        path,
        records,
        collection_id,
        0,
        embedding_count,
        quant,
        rerank_quant,
        f32_tier,
        target_block,
        rg_layout,
        include_sq8,
        shred_spec,
        destination_url,
    )
}

/// Like [`write_pax_segment_full_with_cache_seed_and_layout`] with an explicit
/// catalog `schema_fingerprint` (`0` = legacy/absent sentinel).
#[allow(clippy::too_many_arguments)]
pub fn write_pax_segment_full_with_cache_seed_and_layout_and_fingerprint(
    path: &Path,
    records: &[ProximaRecord],
    collection_id: &str,
    schema_fingerprint: u64,
    embedding_count: usize,
    quant: VectorQuant,
    rerank_quant: VectorQuant,
    f32_tier: bool,
    target_block: Option<usize>,
    rg_layout: bool,
    include_sq8: bool,
    shred_spec: &[proximadb_block_format::ShredColumn],
    destination_url: Option<&str>,
) -> Result<proximadb_storage_common::pax_block::PaxSegmentWrite> {
    write_pax_segment_full_internal(
        path,
        records,
        collection_id,
        schema_fingerprint,
        embedding_count,
        quant,
        rerank_quant,
        f32_tier,
        target_block,
        rg_layout,
        Some(include_sq8),
        shred_spec,
        destination_url,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn write_pax_segment_full_with_cache_seed(
    path: &Path,
    records: &[ProximaRecord],
    collection_id: &str,
    embedding_count: usize,
    quant: VectorQuant,
    rerank_quant: VectorQuant,
    f32_tier: bool,
    target_block: Option<usize>,
    include_sq8: bool,
    destination_url: Option<&str>,
) -> Result<proximadb_storage_common::pax_block::PaxSegmentWrite> {
    write_pax_segment_full_with_cache_seed_and_layout(
        path,
        records,
        collection_id,
        embedding_count,
        quant,
        rerank_quant,
        f32_tier,
        target_block,
        rg_layout_enabled(),
        include_sq8,
        &[],
        destination_url,
    )
}

#[allow(clippy::too_many_arguments)]
fn write_pax_segment_full_internal(
    path: &Path,
    records: &[ProximaRecord],
    collection_id: &str,
    schema_fingerprint: u64,
    embedding_count: usize,
    quant: VectorQuant,
    rerank_quant: VectorQuant,
    f32_tier: bool,
    target_block: Option<usize>,
    rg_layout: bool,
    capture_sq8: Option<bool>,
    shred_spec: &[proximadb_block_format::ShredColumn],
    destination_url: Option<&str>,
) -> Result<proximadb_storage_common::pax_block::PaxSegmentWrite> {
    // TD-RDSTRAT-5 S1 / TD-WLP-4 (default ON, kill-switch
    // `PROXIMADB_PAX_BLOCK_CLUSTER=0`): reorder records by the model-free
    // sign-code bootstrap so spatially-close vectors co-locate into the same
    // block, and compute each block's centroid+radius for the Vector Object
    // Economy directory. Reordering is result-preserving (the reader
    // ranks/dedups by distance + OID). Compaction upgrades the ordering to
    // PCA+IVF via `write_pax_segment_compacted`.
    let cluster = crate::storage::engines::sst::block_cluster::block_cluster_enabled();
    // ADR-065 Region B: the coalesced layout hoists SQ8 into a region whose
    // survivor fetch is row-granular — it needs a locality-preserving order so the
    // RaBitQ survivors (and top-k rows) co-locate. Use Morton/Z-order over the
    // segment-level SQ8 codes (denoised, projection-free, flush-safe). The
    // non-coalesced path keeps the sign-bit bootstrap (block granularity absorbs
    // scattering, so it doesn't need the stronger order).
    let coalesced = quant == VectorQuant::RaBitQ && coalesced_rabitq_enabled();
    let plan = if cluster {
        // TD-WLP-4/WLP-9 eval opt-in (`PROXIMADB_PAX_FLUSH_CLUSTER=ivf`): apply
        // the compaction-grade PCA+IVF re-cluster at flush instead of the
        // bootstrap, so clustering quality is measurable without waiting on a
        // compaction cadence. (Not "the (unwired) flush→compaction scheduler",
        // as an earlier revision said: TD-WLP-7 / ADR-061 D3 wired it in #1012.)
        // Default OFF ⇒ bootstrap.
        if crate::storage::engines::sst::block_cluster::flush_cluster_ivf() {
            crate::storage::engines::sst::block_cluster::cluster_plan_pca_ivf(
                records,
                0,
                destination_url,
            )
        } else if coalesced {
            crate::storage::engines::sst::block_cluster::cluster_order_sq8_morton(records, 0).map(
                |order| crate::storage::engines::sst::block_cluster::ClusterPlan {
                    order,
                    runs: Vec::new(),
                },
            )
        } else {
            crate::storage::engines::sst::block_cluster::cluster_plan(records, 0)
        }
    } else {
        None
    };
    write_pax_segment_ordered(
        path,
        records,
        collection_id,
        schema_fingerprint,
        embedding_count,
        quant,
        rerank_quant,
        f32_tier,
        target_block,
        rg_layout,
        cluster,
        plan,
        None, // two-level is compaction-only (TD-RDSTRAT-8)
        capture_sq8,
        shred_spec, // TD-FPRUNE-1 M1: SST flush shreds declared filterable tags
    )
}

/// TD-WLP-4 (ADR-061 D3): the **compaction** write entry point — identical to
/// [`write_pax_segment_full`] except the record ordering is the PCA+IVF
/// re-cluster (`cluster_order_pca_ivf`) instead of the L0 sign-code bootstrap.
/// Compaction is the re-cluster event: the merged batch is large enough to
/// train a write-time PCA, and same-cell rows co-locate into blocks whose
/// centroids+radii make the read-side prune effective. Honors the same
/// kill-switch (`PROXIMADB_PAX_BLOCK_CLUSTER=0` ⇒ insertion order, no
/// centroids). Gating by profile happens at compaction *arming*
/// (`resolve_compaction_armed`): Churn collections never schedule compaction,
/// so this path only serves AppendBulk (or explicit `compaction:on`) work.
#[allow(clippy::too_many_arguments)]
pub fn write_pax_segment_compacted(
    path: &Path,
    records: &[ProximaRecord],
    collection_id: &str,
    embedding_count: usize,
    quant: VectorQuant,
    rerank_quant: VectorQuant,
    f32_tier: bool,
    target_block: Option<usize>,
    destination_url: Option<&str>,
) -> Result<SegmentMeta> {
    // TD-PAXRG-1: compaction-side per-collection plumbing is a recorded
    // follow-up; the env gate governs compacted output for now.
    write_pax_segment_compacted_internal(
        path,
        records,
        collection_id,
        0,
        embedding_count,
        quant,
        rerank_quant,
        f32_tier,
        target_block,
        rg_layout_enabled(),
        None,
        &[],
        destination_url,
    )
    .map(|write| write.meta)
}

#[allow(clippy::too_many_arguments)]
pub fn write_pax_segment_compacted_with_cache_seed(
    path: &Path,
    records: &[ProximaRecord],
    collection_id: &str,
    embedding_count: usize,
    quant: VectorQuant,
    rerank_quant: VectorQuant,
    f32_tier: bool,
    target_block: Option<usize>,
    include_sq8: bool,
    destination_url: Option<&str>,
) -> Result<proximadb_storage_common::pax_block::PaxSegmentWrite> {
    write_pax_segment_compacted_internal(
        path,
        records,
        collection_id,
        0,
        embedding_count,
        quant,
        rerank_quant,
        f32_tier,
        target_block,
        rg_layout_enabled(),
        Some(include_sq8),
        &[],
        destination_url,
    )
}

/// TD-FPRUNE-1 (A1): [`write_pax_segment_compacted`] plus a P-Shred spec so
/// compaction preserves shredded filterable-tag columns (see
/// [`write_pax_segment_compacted_with_cache_seed_shredded`]).
#[allow(clippy::too_many_arguments)]
pub fn write_pax_segment_compacted_shredded(
    path: &Path,
    records: &[ProximaRecord],
    collection_id: &str,
    embedding_count: usize,
    quant: VectorQuant,
    rerank_quant: VectorQuant,
    f32_tier: bool,
    target_block: Option<usize>,
    shred_spec: &[proximadb_block_format::ShredColumn],
    destination_url: Option<&str>,
    rg_layout: Option<bool>,
) -> Result<SegmentMeta> {
    write_pax_segment_compacted_shredded_with_fingerprint(
        path,
        records,
        collection_id,
        0,
        embedding_count,
        quant,
        rerank_quant,
        f32_tier,
        target_block,
        shred_spec,
        destination_url,
        rg_layout,
    )
}

/// Like [`write_pax_segment_compacted_shredded`] with an explicit
/// `schema_fingerprint` propagated from the compacted inputs (`0` = legacy).
#[allow(clippy::too_many_arguments)]
pub fn write_pax_segment_compacted_shredded_with_fingerprint(
    path: &Path,
    records: &[ProximaRecord],
    collection_id: &str,
    schema_fingerprint: u64,
    embedding_count: usize,
    quant: VectorQuant,
    rerank_quant: VectorQuant,
    f32_tier: bool,
    target_block: Option<usize>,
    shred_spec: &[proximadb_block_format::ShredColumn],
    destination_url: Option<&str>,
    rg_layout: Option<bool>,
) -> Result<SegmentMeta> {
    Ok(write_pax_segment_compacted_internal(
        path,
        records,
        collection_id,
        schema_fingerprint,
        embedding_count,
        quant,
        rerank_quant,
        f32_tier,
        target_block,
        // TD-PAXRG-1: the producer-resolved `pax_rg_layout` (tag > env >
        // default); `None` follows the env gate.
        rg_layout.unwrap_or_else(rg_layout_enabled),
        None,
        shred_spec,
        destination_url,
    )?
    .meta)
}

/// TD-FPRUNE-1 (A1): [`write_pax_segment_compacted_with_cache_seed`] plus a
/// P-Shred spec so COMPACTION preserves the shredded filterable-tag user-columns
/// (min/max + bloom + self-describing footer field-map) — otherwise a compacted
/// L1/L2 segment drops them and filtered footer-pruning goes dark for it. The
/// spec is rebuilt from an input segment's self-describing footer `shred_field_map`
/// (no catalog/schema needed); merged records keep their `props` (ADR-055), so
/// re-shred reproduces the columns. Empty spec ⇒ byte-identical (legacy inputs).
#[allow(clippy::too_many_arguments)]
pub fn write_pax_segment_compacted_with_cache_seed_shredded(
    path: &Path,
    records: &[ProximaRecord],
    collection_id: &str,
    embedding_count: usize,
    quant: VectorQuant,
    rerank_quant: VectorQuant,
    f32_tier: bool,
    target_block: Option<usize>,
    include_sq8: bool,
    shred_spec: &[proximadb_block_format::ShredColumn],
    destination_url: Option<&str>,
    rg_layout: Option<bool>,
) -> Result<proximadb_storage_common::pax_block::PaxSegmentWrite> {
    write_pax_segment_compacted_with_cache_seed_shredded_with_fingerprint(
        path,
        records,
        collection_id,
        0,
        embedding_count,
        quant,
        rerank_quant,
        f32_tier,
        target_block,
        include_sq8,
        shred_spec,
        destination_url,
        rg_layout,
    )
}

/// Like [`write_pax_segment_compacted_with_cache_seed_shredded`] with an
/// explicit `schema_fingerprint` propagated from the compacted inputs.
#[allow(clippy::too_many_arguments)]
pub fn write_pax_segment_compacted_with_cache_seed_shredded_with_fingerprint(
    path: &Path,
    records: &[ProximaRecord],
    collection_id: &str,
    schema_fingerprint: u64,
    embedding_count: usize,
    quant: VectorQuant,
    rerank_quant: VectorQuant,
    f32_tier: bool,
    target_block: Option<usize>,
    include_sq8: bool,
    shred_spec: &[proximadb_block_format::ShredColumn],
    destination_url: Option<&str>,
    rg_layout: Option<bool>,
) -> Result<proximadb_storage_common::pax_block::PaxSegmentWrite> {
    write_pax_segment_compacted_internal(
        path,
        records,
        collection_id,
        schema_fingerprint,
        embedding_count,
        quant,
        rerank_quant,
        f32_tier,
        target_block,
        rg_layout.unwrap_or_else(rg_layout_enabled),
        Some(include_sq8),
        shred_spec,
        destination_url,
    )
}

#[allow(clippy::too_many_arguments)]
fn write_pax_segment_compacted_internal(
    path: &Path,
    records: &[ProximaRecord],
    collection_id: &str,
    schema_fingerprint: u64,
    embedding_count: usize,
    quant: VectorQuant,
    rerank_quant: VectorQuant,
    f32_tier: bool,
    target_block: Option<usize>,
    rg_layout: bool,
    capture_sq8: Option<bool>,
    shred_spec: &[proximadb_block_format::ShredColumn],
    destination_url: Option<&str>,
) -> Result<proximadb_storage_common::pax_block::PaxSegmentWrite> {
    use crate::storage::engines::sst::block_cluster;
    let cluster = crate::storage::engines::sst::block_cluster::block_cluster_enabled();
    // TD-RDSTRAT-8 rev 3: compaction is the ONLY write path that emits the
    // persisted-IVF-probe (v3) layout. Training is default ON;
    // `PROXIMADB_PAX_WRITE_A0_TRAIN=0` is the kill-switch. Production flush stays
    // sign-bit L0 (IVF-at-flush measured ~80× flush cost, dropped), and large
    // corpora reach v3 on their normal compaction cadence with no migration event.
    // The probe plan persists the SAME IOP-derived PCA/IVF plan the single-level
    // path computes (no second quantizer); it falls back to the plain single-level
    // plan whenever the model can't be trained (fail-safe, never a worse segment).
    let coalesced = quant == VectorQuant::RaBitQ && coalesced_rabitq_enabled();
    let t_cluster_plan = std::time::Instant::now();
    let mut probe_model = None;
    let plan = if cluster {
        if coalesced && block_cluster::ivf_probe_enabled() {
            // TD-FPRUNE-1 M2 (opt-in): when the segment carries a shredded
            // filterable tag and the partition-layout gate is on, cluster
            // partition-first (cells become partition-homogeneous → uncorrelated
            // tags prune via the M3 probe). Falls back to the global probe plan
            // when the tag is absent/degenerate — same A0 format either way.
            let two_level = block_cluster::partition_layout_enabled()
                .then(|| shred_spec.first())
                .flatten()
                .and_then(|col: &proximadb_block_format::ShredColumn| {
                    let tag = &col.key;
                    block_cluster::cluster_plan_ivf_probe_partitioned(
                        records,
                        0,
                        tag,
                        destination_url,
                    )
                })
                .or_else(|| block_cluster::cluster_plan_ivf_probe(records, 0, destination_url));
            match two_level {
                Some(tl) => {
                    probe_model = Some(tl.model);
                    Some(tl.plan)
                }
                None => block_cluster::cluster_plan_pca_ivf(records, 0, destination_url),
            }
        } else {
            block_cluster::cluster_plan_pca_ivf(records, 0, destination_url)
        }
    } else {
        None
    };
    // TD-COMPACT-1 S1: cluster-plan wall clock (encode/finalize are timed inside
    // `write_pax_segment_ordered` under the same gate).
    if pax_write_trace() {
        eprintln!(
            "[PAX write] n={n} kind=compaction | cluster_plan {ms:.0} ms",
            n = records.len(),
            ms = t_cluster_plan.elapsed().as_secs_f64() * 1e3,
        );
    }
    write_pax_segment_ordered(
        path,
        records,
        collection_id,
        schema_fingerprint,
        embedding_count,
        quant,
        rerank_quant,
        f32_tier,
        target_block,
        rg_layout,
        cluster,
        plan,
        probe_model,
        capture_sq8,
        shred_spec, // TD-FPRUNE-1 A1: preserve shred columns across compaction
    )
}

/// Construct the PAX writer used after the external spill pipeline has already
/// resolved MVCC and produced final IVF cell order. This is the same writer
/// policy as [`write_pax_segment_compacted_internal`] without re-materializing
/// records or fitting a second model.
///
/// Without a vector (`has_vectors == false`: delete markers) there is no region to spill, and the
/// writer keeps its compressed blocks in memory, in the layout that a flush gives such rows.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pax_spill_compaction_writer(
    path: &Path,
    scratch_root: &Path,
    collection_id: &str,
    schema_fingerprint: u64,
    embedding_count: usize,
    rerank_quant: VectorQuant,
    f32_tier: bool,
    rg_layout: bool,
    target_block: Option<usize>,
    expected_rows: usize,
    has_vectors: bool,
    shred_spec: Vec<proximadb_block_format::ShredColumn>,
    two_level: Option<proximadb_storage_common::coarse_directory::CoarseModel>,
) -> Result<PaxSegmentWriter> {
    if !coalesced_rabitq_enabled() {
        anyhow::bail!("local-spill compaction requires the coalesced RaBitQ PAX layout");
    }
    let cluster = crate::storage::engines::sst::block_cluster::block_cluster_enabled();
    let mut writer = PaxSegmentWriter::new(
        path,
        BlockMode::Pax,
        BlockCompression::Zstd,
        collection_id,
        schema_fingerprint,
        embedding_count.max(1),
        target_block,
    )
    .with_quant(VectorQuant::RaBitQ)
    // TD-PAXRG-1: exact tier from the INTERSECTION rule — the caller resolves
    // `pax_compaction_input_tiers(&port, &task.input_files)`; under rg_layout the tier
    // emits as Region C on the spill twin (f32 spool + header/copy).
    .with_f32_tier(f32_tier)
    .with_rerank_quant(rerank_quant)
    .with_shred_columns(shred_spec)
    .with_filter_region(filter_region_write_enabled())
    .with_lossless_clustered(lossless_clustered_enabled() && two_level.is_some())
    .with_lossless_scalar(lossless_scalar_enabled())
    // The spill path is itself default-off. Preserve canonical MVCC sequence
    // in its output so every later compaction has an exact version authority.
    .with_record_version(true)
    .with_block_centroids(cluster)
    .with_coalesced_rabitq(true)
    // TD-PAXRG-1: the spill twin mirrors the in-memory writer's rg flag
    // (caller-resolved: per-collection tag > env > default) so compaction
    // output matches flush output for the same gate state.
    .with_rg_layout(rg_layout)
    .with_expected_rows(expected_rows);
    // TD-PAXRG-1: the OID resolver capture is UNCONDITIONAL — it is additive
    // (a small footer region; absent ⇒ legacy behavior) and row-group
    // Region D's fail-safe requires it for point lookups. Gating it behind a
    // rollout feature made default-ON rg unwritable in feature-off builds.
    writer = writer.with_oid_resolver(true);
    if let Some(model) = two_level {
        writer = writer.with_two_level(model);
    }
    if !has_vectors {
        return Ok(writer);
    }
    writer.with_local_spill(scratch_root)
}

/// Shared writer loop for the flush (bootstrap-ordered) and compaction
/// (IVF-ordered) entry points.
#[allow(clippy::too_many_arguments)]
fn write_pax_segment_ordered(
    path: &Path,
    records: &[ProximaRecord],
    collection_id: &str,
    schema_fingerprint: u64,
    embedding_count: usize,
    quant: VectorQuant,
    rerank_quant: VectorQuant,
    f32_tier: bool,
    target_block: Option<usize>,
    rg_layout: bool,
    cluster: bool,
    plan: Option<crate::storage::engines::sst::block_cluster::ClusterPlan>,
    two_level: Option<proximadb_storage_common::coarse_directory::CoarseModel>,
    capture_sq8: Option<bool>,
    shred_spec: &[proximadb_block_format::ShredColumn],
) -> Result<proximadb_storage_common::pax_block::PaxSegmentWrite> {
    let lossless_clustered = lossless_clustered_enabled() && plan.is_some();
    let lossless_scalar = lossless_scalar_enabled();
    let mut writer = PaxSegmentWriter::new(
        path,
        BlockMode::Pax,
        BlockCompression::Zstd,
        collection_id,
        schema_fingerprint,
        embedding_count.max(1),
        target_block,
    )
    .with_quant(quant)
    .with_f32_tier(f32_tier)
    .with_rerank_quant(rerank_quant)
    .with_lossless_clustered(lossless_clustered)
    .with_lossless_scalar(lossless_scalar)
    .with_shred_columns(shred_spec.to_vec())
    // TD-FPRUNE-1 PR-E: Region E (filter columns) for the shred-spec columns.
    .with_filter_region(filter_region_write_enabled())
    .with_block_centroids(cluster)
    // ADR-062 / TD-RDSTRAT-6: hoist the RaBitQ binary tier into a coalesced
    // file-level header region for RaBitQ-quantized writes (default ON per the
    // ADR-061 pre-GA in-place amendment; `PROXIMADB_PAX_COALESCED_RABITQ=0` opts
    // out to the legacy in-block RaBitQ layout for mixed-read / measurement).
    .with_coalesced_rabitq(quant == VectorQuant::RaBitQ && coalesced_rabitq_enabled())
    // TD-PAXRG-1: row-group Region D — requires the coalesced layout
    // (Regions A/B are the premise of the wedge); resolved upstream
    // (per-collection tag > env > default OFF).
    .with_rg_layout(rg_layout && quant == VectorQuant::RaBitQ && coalesced_rabitq_enabled())
    .with_expected_rows(records.len());
    // TD-DELVEC-1 WI-3a: capture the OID→position resolver (footer region, WI-2c)
    // so a cold-resident delete (WI-3b) can set a deletion-vector bit without
    // rewriting the segment. Capture is UNCONDITIONAL (additive + mixed-read-
    // safe) — row-group Region D's fail-safe requires it in every build.
    writer = writer.with_oid_resolver(true);
    // TD-RDSTRAT-8 rev 3: the persisted IVF probe directory (v3 layout) — the
    // plan's runs are its IOP-derived cells, so the writer pads blocks at the
    // same boundaries the model's cell_rows describe (a cell = whole D-blocks).
    if let Some(model) = two_level {
        writer = writer.with_two_level(model);
    }
    let trace = pax_write_trace();
    let t_encode = std::time::Instant::now();
    // Consume the ordering plan here so its row-order/runs/model allocations are
    // released before the writer's Region A/B finalization peak.
    match plan {
        Some(plan) => {
            let mut next_run = 1usize;
            for (ordered_row, i) in plan.order.into_iter().enumerate() {
                if plan
                    .runs
                    .get(next_run)
                    .is_some_and(|run| run.start_row == ordered_row)
                {
                    writer.start_cluster_run();
                    next_run += 1;
                }
                writer.add_record(&records[i])?;
            }
        }
        None => {
            for record in records {
                writer.add_record(record)?;
            }
        }
    }
    let encode_ms = t_encode.elapsed().as_secs_f64() * 1e3;
    let t_finalize = std::time::Instant::now();
    let result = match capture_sq8 {
        Some(include_sq8) => writer.finish_with_cache_seed(include_sq8),
        None => writer.finish().map(
            |meta| proximadb_storage_common::pax_block::PaxSegmentWrite {
                meta,
                cache_seed: None,
            },
        ),
    };
    let finalize_ms = t_finalize.elapsed().as_secs_f64() * 1e3;
    // TD-COMPACT-1 S1: encode = per-record RaBitQ/SQ8 quantize; finalize =
    // serialize regions + footer. Combined with `cluster_plan` (logged by the
    // compaction entry under the same gate) and `PROXIMADB_TRACE_IVF_FLUSH`'s
    // cluster internals, this accounts the full re-cluster wall clock.
    if trace {
        eprintln!(
            "[PAX write] n={n} quant={q:?} coalesced={c} | encode {enc:.0} ms  finalize {fin:.0} ms  | total {tot:.0} ms",
            n = records.len(),
            q = quant,
            c = quant == VectorQuant::RaBitQ && coalesced_rabitq_enabled(),
            enc = encode_ms,
            fin = finalize_ms,
            tot = encode_ms + finalize_ms,
        );
    }
    result
}

fn lossless_clustered_enabled() -> bool {
    matches!(
        std::env::var("PROXIMADB_PAX_LOSSLESS_CLUSTERED")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(|value| value.to_ascii_lowercase())
            .as_deref(),
        Some("1") | Some("true") | Some("on") | Some("yes")
    )
}

fn lossless_scalar_enabled() -> bool {
    matches!(
        std::env::var("PROXIMADB_PAX_LOSSLESS_SCALAR")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(|value| value.to_ascii_lowercase())
            .as_deref(),
        Some("1") | Some("true") | Some("on") | Some("yes")
    )
}

/// TD-COMPACT-1 S1: env-gated (`PROXIMADB_TRACE_PAX_WRITE`) phase timer for the
/// PAX segment WRITE path. Logs `cluster_plan` (the re-cluster ordering wall
/// clock) + `encode` (per-record RaBitQ/SQ8 quantize) + `finalize` (serialize
/// regions + footer to disk). Complements `PROXIMADB_TRACE_IVF_FLUSH`, which
/// breaks the cluster plan into pca/project/kmeans/assign/order internals — the
/// two together localize the L0→L1 re-cluster wall clock (observed 666s on SIFT
/// 1M) to cluster-vs-encode-vs-finalize, which is the data needed to choose the
/// fix (S3 preserve the IVF model vs S4 parallelize the re-encode). Off in prod
/// (env unset): a single `var_os` check per write, zero formatting cost.
fn pax_write_trace() -> bool {
    std::env::var_os("PROXIMADB_TRACE_PAX_WRITE").is_some()
}

/// The vector tiers compaction must carry from its input segments into the
/// merged output (P3 Phase D exact tier + tier-2 rerank quant).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PaxCompactionInputTiers {
    /// True only when every vector row in every input `.pax` segment has an
    /// exact f32 authority (the intersection rule): a raw-f32 `EMBED_BASE`, or a
    /// matching `F32_TIER_BASE` / Region C exact tier. One exact input never
    /// upgrades lossy siblings. Legacy ProximaBlocks (`.sst` or no extension)
    /// are exact authorities; other physical formats are not assumed exact. At
    /// least one PAX input must carry exactness, so the optional tier stays
    /// default-OFF for legacy-only compactions.
    pub f32_tier: bool,
    /// The first `.pax` input's co-located `RERANK_BASE` quant (SQ8/FP16/f32),
    /// so compaction never silently downgrades a configured FP16/f32 rerank to
    /// SQ8. Defaults to [`VectorQuant::Sq8`] when no input carries a block-level
    /// rerank column (coalesced segments hoist it to Region B, which is SQ8).
    pub rerank_quant: VectorQuant,
    /// False only when the probe was skipped because the merged records carry
    /// no embeddings (relational / document): then neither answer applies and
    /// callers must not reason about exactness (no "inputs not exact" warning).
    pub carries_vectors: bool,
}

/// What one `.pax` compaction input declares about its vector tiers.
struct PaxInputTierProbe {
    exact: bool,
    rerank_quant: Option<VectorQuant>,
    has_vector_rows: bool,
}

/// Resolve [`PaxCompactionInputTiers`] for a compaction task's inputs.
///
/// TD-READFID-2: inputs arrive as storage URLs (`file://{abs}` from
/// `LocalFileSystem::list`, `s3://…`/`az://…`/`gs://…` from object stores) or
/// bare paths, so every read goes through the filesystem port, never
/// `std::fs::read` (which cannot open a URL and made the intersection false on
/// every real deployment — the exact tier was dropped at the first compaction).
///
/// Co-design (I/O round-trips): a coalesced segment declares `has_f32_tier` in
/// its footer, so it is answered from two small ranged reads (header prefix,
/// footer) instead of a whole-object GET. Legacy block-layout PAX (whose
/// exactness is per block) and anything the ranged probe cannot classify fall
/// back to ONE whole read through the port that answers both questions. (Under
/// local encryption the port's `EncryptedFilesystem::read_range` decrypts the
/// whole object and slices it, so the probe sees plaintext but each ranged read
/// costs a whole read + decrypt; TD-COMPACT-IO-1.)
///
/// An input that cannot be READ is an `Err`, never "not exact": classifying a
/// transient I/O failure as lossy would let compaction write a tierless output
/// and then delete the inputs — the only copies of the exact f32 values. The
/// caller aborts the compaction and keeps its inputs so it retries later.
pub async fn pax_compaction_input_tiers(
    port: &std::sync::Arc<dyn proximadb_storage_ports::FilesystemPort>,
    input_files: &[std::path::PathBuf],
) -> anyhow::Result<PaxCompactionInputTiers> {
    let mut saw_pax = false;
    let mut all_exact = true;
    let mut carries_vectors = false;
    let mut rerank_quant: Option<VectorQuant> = None;
    for f in input_files {
        match f.extension().and_then(|e| e.to_str()) {
            Some("pax") => {}
            Some("sst") | None => {
                carries_vectors = true;
                continue;
            }
            Some(_) => {
                carries_vectors = true;
                all_exact = false;
                continue;
            }
        }
        let url = f.to_string_lossy();
        let probe = probe_pax_input_tiers(port, &url).await?;
        if !probe.has_vector_rows {
            // A vectorless PAX segment (e.g. a recovery-replayed tombstone-only
            // segment) carries no vector values to lose precision on and must
            // neither poison `all_exact` nor claim exactness on its own.
            continue;
        }
        saw_pax = true;
        carries_vectors = true;
        all_exact &= probe.exact;
        if rerank_quant.is_none() {
            rerank_quant = probe.rerank_quant;
        }
    }
    Ok(PaxCompactionInputTiers {
        f32_tier: saw_pax && all_exact,
        rerank_quant: rerank_quant.unwrap_or(VectorQuant::Sq8),
        carries_vectors,
    })
}

/// [`pax_compaction_input_tiers`] for a canonical compaction that already holds
/// the merged `records`. When no record carries an embedding (relational or
/// document collections) neither answer is used — there is no vector column to
/// tier or rerank — so the probe is skipped with zero I/O instead of paying a
/// whole read per block-layout input (TD-COMPACT-IO-1).
pub async fn pax_compaction_input_tiers_for_records(
    port: &std::sync::Arc<dyn proximadb_storage_ports::FilesystemPort>,
    input_files: &[std::path::PathBuf],
    records: &[ProximaRecord],
) -> anyhow::Result<PaxCompactionInputTiers> {
    if !records.iter().any(|record| !record.embeddings.is_empty()) {
        return Ok(PaxCompactionInputTiers {
            f32_tier: false,
            rerank_quant: VectorQuant::Sq8,
            carries_vectors: false,
        });
    }
    pax_compaction_input_tiers(port, input_files).await
}

async fn probe_pax_input_tiers(
    port: &std::sync::Arc<dyn proximadb_storage_ports::FilesystemPort>,
    url: &str,
) -> anyhow::Result<PaxInputTierProbe> {
    match read_coalesced_segment_footer(port, url).await {
        // Coalesced: the footer is the authoritative tier declaration and the
        // rerank column is hoisted out of blocks (Region B, SQ8) — identical to
        // what `pax_segment_has_exact_vector_authority` and a block-0 probe of
        // the whole object would conclude.
        Ok(Some(footer)) => {
            return Ok(PaxInputTierProbe {
                exact: footer.has_f32_tier,
                rerank_quant: None,
                has_vector_rows: footer.row_count > 0 && footer.embed_dim > 0,
            });
        }
        Ok(None) => {}
        Err(error) => {
            tracing::debug!(
                url,
                %error,
                "compaction tier probe: ranged footer read failed; falling back to a whole read"
            );
        }
    }
    let bytes = crate::storage::engines::sst::staged_write::read_object_bytes(port, url)
        .await
        .map_err(|error| {
            tracing::warn!(
                url,
                %error,
                "compaction tier probe: input segment unreadable; aborting this compaction \
                 and keeping its inputs (retried on the next trigger)"
            );
            anyhow::anyhow!("compaction tier probe could not read input {url}: {error}")
        })?;
    Ok(PaxInputTierProbe {
        exact: pax_segment_has_exact_vector_authority(&bytes),
        has_vector_rows: pax_segment_has_vector_rows(&bytes),
        rerank_quant: pax_segment_rerank_quant(bytes),
    })
}

/// Read a coalesced segment's footer index through the filesystem port with
/// two ranged reads: the fixed-size header prefix (magic + the footer extent
/// mirror, as `pax_filtered_row_allow` uses it), then the footer body. No HEAD
/// and no tail read. `Ok(None)` when the object is not a coalesced segment
/// (legacy block layout, too small), so the caller falls back to a whole read.
pub(crate) async fn read_coalesced_segment_footer(
    port: &std::sync::Arc<dyn proximadb_storage_ports::FilesystemPort>,
    url: &str,
) -> anyhow::Result<Option<proximadb_storage_common::segment_layout::SegmentFooterIndex>> {
    use proximadb_storage_common::segment_layout::{
        SEG_HEADER_PREFIX_LEN, SegmentFooterIndex, SegmentHeaderPrefix, is_coalesced_segment,
    };
    let fs = port
        .get_filesystem(url)
        .map_err(|e| anyhow::anyhow!("filesystem for {url}: {e}"))?;
    let prefix = fs
        .read_range_resident(url, 0, SEG_HEADER_PREFIX_LEN as u64)
        .await
        .map_err(|e| anyhow::anyhow!("header read for {url}: {e}"))?;
    if !is_coalesced_segment(&prefix) {
        return Ok(None);
    }
    let header = SegmentHeaderPrefix::parse(&prefix)
        .map_err(|e| anyhow::anyhow!("header parse for {url}: {e}"))?;
    if header.footer_len == 0 {
        anyhow::bail!("coalesced segment {url} declares an empty footer");
    }
    let footer = fs
        .read_range_resident(url, header.footer_off, header.footer_len)
        .await
        .map_err(|e| anyhow::anyhow!("footer read for {url}: {e}"))?;
    if footer.len() as u64 != header.footer_len {
        anyhow::bail!("coalesced footer extent overruns segment {url}");
    }
    SegmentFooterIndex::parse(&footer)
        .map(Some)
        .map_err(|e| anyhow::anyhow!("footer parse for {url}: {e}"))
}

/// Read ONLY a PAX segment's `BlockHeader.schema_fingerprint` using bounded
/// ranged reads (never loading the full segment into RAM).
///
/// - Coalesced PAX: reads header prefix + footer via
///   [`read_coalesced_segment_footer`], then fetches `HEADER_SIZE` (64 B) at
///   `footer.blocks[0].offset`.
/// - Non-coalesced PAX: fetches `HEADER_SIZE` (64 B) at offset `0`.
/// - Returns `Ok(0)` for non-PAX / legacy `0` / empty inputs.
pub(crate) async fn read_pax_schema_fingerprint_bounded(
    port: &std::sync::Arc<dyn proximadb_storage_ports::FilesystemPort>,
    url: &str,
) -> anyhow::Result<u64> {
    use proximadb_block_format::{BlockHeader, HEADER_SIZE};

    let fs = port
        .get_filesystem(url)
        .map_err(|e| anyhow::anyhow!("filesystem for {url}: {e}"))?;
    let block_offset = match read_coalesced_segment_footer(port, url).await {
        Ok(Some(footer)) => match footer.blocks.first() {
            Some(first) => first.offset,
            None => return Ok(0),
        },
        Ok(None) | Err(_) => 0,
    };
    let header_bytes = fs
        .read_range_resident(url, block_offset, HEADER_SIZE as u64)
        .await
        .map_err(|e| anyhow::anyhow!("block header read for {url}: {e}"))?;
    if header_bytes.len() < HEADER_SIZE {
        return Ok(0);
    }
    match BlockHeader::from_bytes(&header_bytes[..HEADER_SIZE]) {
        Ok(header) => Ok(header.schema_fingerprint),
        Err(_) => Ok(0),
    }
}

/// Merge input segment `schema_fingerprint` values across a compaction batch:
/// - All zero (legacy) → `Some(0)`.
/// - All non-zero values identical → `Some(fp)`.
/// - Any two non-zero values differ (mixed-schema compaction after schema
///   evolution) → `None`, signaling the caller to resolve the current
///   authoritative fingerprint from the catalog or fall back to `0` rather than
///   stamping an older stale fingerprint.
pub(crate) fn merge_input_schema_fingerprints<I: IntoIterator<Item = u64>>(
    fingerprints: I,
) -> Option<u64> {
    let mut agreed: Option<u64> = None;
    for fp in fingerprints {
        if fp == 0 {
            continue;
        }
        match agreed {
            None => agreed = Some(fp),
            Some(existing) if existing == fp => {}
            Some(_) => return None,
        }
    }
    Some(agreed.unwrap_or(0))
}

/// Resolve the authoritative output `schema_fingerprint` for a compaction batch
/// using ONLY catalog lookup + bounded ranged header reads (never full-object
/// reads, preserving local-spill compaction's bounded-memory guarantee).
///
/// Precedence:
/// 1. Authoritative catalog schema fingerprint for `collection_id` (zero segment I/O).
/// 2. Unanimous non-zero `schema_fingerprint` across all `.pax` inputs (via bounded
///    ranged header reads).
/// 3. `0` (`LEGACY_SCHEMA_FINGERPRINT_SENTINEL`) when inputs are legacy or carry
///    conflicting evolved fingerprints with no catalog override.
pub(crate) async fn resolve_compaction_schema_fingerprint_bounded(
    wal_context: Option<&crate::storage::persistence::write_ahead_log::WalContext>,
    port: &std::sync::Arc<dyn proximadb_storage_ports::FilesystemPort>,
    input_files: &[std::path::PathBuf],
    collection_id: &str,
) -> u64 {
    let from_catalog = match wal_context {
        Some(context) => {
            context
                .resolve_collection_meta_by_id_from_catalog(collection_id)
                .await
        }
        None => None,
    };
    if let Some(meta) = from_catalog
        && meta.schema_fingerprint != 0
    {
        return meta.schema_fingerprint;
    }

    let mut probed = Vec::with_capacity(input_files.len());
    for input in input_files {
        if input.extension().and_then(|e| e.to_str()) != Some("pax") {
            continue;
        }
        let url = input.to_string_lossy();
        if let Ok(fp) = read_pax_schema_fingerprint_bounded(port, &url).await {
            probed.push(fp);
        }
    }
    merge_input_schema_fingerprints(probed).unwrap_or(0)
}

/// Verify both copies of the coalesced footer extent before using complete
/// bytes for route admission. An overflowing extent cannot authorize a scan.
pub(super) fn checked_complete_footer(
    bytes: &[u8],
) -> Result<Option<proximadb_storage_common::segment_layout::SegmentFooterIndex>> {
    use proximadb_storage_common::segment_layout::{
        SEG_TAIL_LEN, SegmentFooterIndex, SegmentHeaderPrefix, is_coalesced_segment,
    };
    if !is_coalesced_segment(bytes) {
        // In-block PAX (also used by current RawF32 writers) has a different
        // index. It can reuse whole bytes but supplies no coalesced gate facts.
        let before_magic = bytes
            .strip_suffix(SEGMENT_MAGIC.as_slice())
            .ok_or_else(|| anyhow::anyhow!("missing PAX segment trailer"))?;
        let index = proximadb_storage_common::pax_block::SegmentIndex::locate(before_magic)?;
        anyhow::ensure!(
            index.blocks.iter().all(|b| b
                .offset
                .checked_add(b.size.into())
                .is_some_and(|end| end <= before_magic.len() as u64)),
            "legacy PAX block outside object"
        );
        return Ok(None);
    }
    let header = SegmentHeaderPrefix::parse(bytes)?;
    let tail = bytes
        .last_chunk::<SEG_TAIL_LEN>()
        .ok_or_else(|| anyhow::anyhow!("missing PAX trailer"))?;
    let tail_len = u64::from_le_bytes(tail[..8].try_into()?);
    anyhow::ensure!(
        &tail[8..] == SEGMENT_MAGIC
            && tail_len == header.footer_len
            && tail_len > 0
            && header.footer_off.checked_add(tail_len) == Some((bytes.len() - SEG_TAIL_LEN) as u64),
        "inconsistent PAX footer extent"
    );
    let footer = prefetched_slice(bytes, header.footer_off, tail_len)
        .ok_or_else(|| anyhow::anyhow!("PAX footer outside body"))?;
    Ok(Some(SegmentFooterIndex::parse(footer)?))
}

/// True when this PAX segment carries at least one vector row (or cannot be
/// verified as vectorless — non-PAX and parse failures fail closed).
///
/// A recovery-replayed tombstone-only PAX segment (`L0_recovery_*.pax`) holds
/// delete markers with empty embeddings and zero vector columns (so
/// `PaxSegmentWriter` falls through to the legacy non-coalesced layout). Such
/// a segment has no vector values to lose precision on, so exact vector search
/// must decode its tombstones instead of rejecting it as "lossy" (TD-SST-1),
/// while still failing closed on every segment that carries lossy vector rows
/// without a raw-f32 tier (PR #1709).
pub fn pax_segment_has_vector_rows(bytes: &[u8]) -> bool {
    if SegmentFormat::detect(bytes) != SegmentFormat::Pax {
        return true;
    }
    if proximadb_storage_common::segment_layout::is_coalesced_segment(bytes) {
        let Ok(Some(footer)) = checked_complete_footer(bytes) else {
            return true;
        };
        return footer.row_count > 0 && footer.embed_dim > 0;
    }
    let Ok(mut scanner) = PaxSegmentScanner::from_bytes(bytes.to_vec(), ScanPredicate::default())
    else {
        return true;
    };
    loop {
        match scanner.try_next_block() {
            Ok(Some(reader)) => {
                let has_vec_col = reader.vector_params().entries.iter().any(|entry| {
                    (entry.column_id >= col_id::EMBED_BASE && entry.column_id < col_id::USER_BASE)
                        || entry.column_id >= col_id::RERANK_BASE
                });
                if has_vec_col && reader.row_count() > 0 {
                    return true;
                }
            }
            Ok(None) => return false,
            Err(_) => return true,
        }
    }
}

/// True only when every vector row in this PAX segment has an authoritative
/// raw-f32 value, either in `EMBED_BASE` or the co-located exact tier. Query
/// execution and compaction share this pure predicate so neither can relabel a
/// lossy SQ8/RaBitQ reconstruction as exact. Parse/decode failure and empty or
/// non-PAX input fail closed.
pub fn pax_segment_has_exact_vector_authority(bytes: &[u8]) -> bool {
    if SegmentFormat::detect(bytes) != SegmentFormat::Pax {
        return false;
    }
    // ADR-065 hoists the lossy RaBitQ/SQ8 columns out of blocks. The block-level
    // predicate would otherwise see zero base embedding columns and return true
    // vacuously. The segment footer is the authoritative capability declaration
    // for this layout; only an explicitly emitted f32 tier satisfies exactness.
    if proximadb_storage_common::segment_layout::is_coalesced_segment(bytes) {
        return proximadb_storage_common::segment_layout::SegmentFooterIndex::locate_in_segment(
            bytes,
        )
        .ok()
        .flatten()
        .is_some_and(|footer| footer.has_f32_tier);
    }
    let Ok(mut scanner) = PaxSegmentScanner::from_bytes(bytes.to_vec(), ScanPredicate::default())
    else {
        return false;
    };
    let mut saw_block = false;
    loop {
        match scanner.try_next_block() {
            Ok(Some(reader)) if reader.has_exact_vector_authority() => saw_block = true,
            Ok(None) => return saw_block,
            Ok(Some(_)) | Err(_) => return false,
        }
    }
}

/// True iff `bytes` is a `.pax` SEGMENT whose `EMBED_BASE` column is RaBitQ-coded
/// AND no `F32_TIER_BASE` column is present — i.e. the segment carries NO exact
/// vectors, so an AXIS index rebuilt from it (via [`read_segment_records`] →
/// `decode_rabitq_reconstruct`) would be COARSE (low recall). The reopen-rebuild
/// path (`ensure_axis_index_from_sst`) uses this to SKIP rebuilding a lossy AXIS
/// for default RaBitQ-PAX collections, so cold reads fall through to the RaBitQ
/// cascade (`try_pax_cascade`, which ranks the RaBitQ codes properly, ~0.93
/// recall) instead of a coarse rebuilt index (~0.46). Returns `false` for non-Pax,
/// non-RaBitQ quants (RawF32/SQ8/FP16 = exact/near-exact → rebuild), RaBitQ WITH
/// an f32 tier (exact via the tier → rebuild), or any parse error (→ rebuild).
///
/// Pure over `bytes` so it's unit-testable; the engine reads bytes via the
/// filesystem trait (object-store-safe) and calls this. Mirrors
/// [`pax_segment_rerank_quant`]'s `PaxSegmentScanner` block-0 metadata read.
pub fn pax_segment_is_coarse_rabitq_without_f32_tier(bytes: &[u8]) -> bool {
    use proximadb_block_format::vparam::QUANT_RABITQ;
    if SegmentFormat::detect(bytes) != SegmentFormat::Pax {
        return false;
    }
    // A `.pax` SEGMENT is `[block(s)][segment_index][SEGMENT_MAGIC]`; the scanner
    // parses the trailing index + magic and yields block 0 (see
    // [`pax_segment_rerank_quant`]).
    let Ok(mut scanner) = PaxSegmentScanner::from_bytes(bytes.to_vec(), ScanPredicate::default())
    else {
        return false;
    };
    let Ok(Some(reader)) = scanner.try_next_block() else {
        return false;
    };
    let vparams = reader.vector_params();
    let Some(embed) = vparams.get(col_id::EMBED_BASE) else {
        return false;
    };
    embed.quant_kind == QUANT_RABITQ && vparams.get(col_id::F32_TIER_BASE).is_none()
}

/// The tier-2 rerank quant of one `.pax` segment: block 0's co-located
/// `RERANK_BASE` column kind (SQ8/FP16/f32), or `None` when the segment has no
/// block-level rerank column (coalesced layouts hoist it to Region B, SQ8) or
/// does not parse. Pure over `bytes`; [`pax_compaction_input_tiers`] uses it so
/// compaction PRESERVES a configured FP16/f32 rerank instead of silently
/// downgrading it to SQ8.
pub fn pax_segment_rerank_quant(bytes: Vec<u8>) -> Option<VectorQuant> {
    use proximadb_block_format::vparam::{QUANT_FP16, QUANT_RAW_F32};
    // Read block 0's column metadata via the segment scanner — a `.pax`
    // SEGMENT file is `[block(s)][segment_index][SEGMENT_MAGIC]`, so opening
    // the whole file as a single block misreads the footer. The rerank column
    // is co-located in every block, so block 0 suffices.
    let mut scanner = PaxSegmentScanner::from_bytes(bytes, ScanPredicate::default()).ok()?;
    let reader = scanner.try_next_block().ok()??;
    let entry = reader.vector_params().get(col_id::RERANK_BASE)?;
    Some(match entry.quant_kind {
        QUANT_FP16 => VectorQuant::Fp16,
        QUANT_RAW_F32 => VectorQuant::RawF32,
        // SQ8 (the default) or any unknown/reserved kind → Sq8.
        _ => VectorQuant::Sq8,
    })
}

/// One scored hit from the coalesced RaBitQ segment scan, reranked against the
/// co-located SQ8 column. `distance` carries the canonical public metric value:
/// Euclidean distance, cosine distance, or positive dot-product similarity.
#[derive(Debug, Clone)]
pub struct CascadeHit {
    pub oid: String,
    pub distance: f32,
    /// Exact f32 vector (from the opt-in f32 tier) for `include_vectors`
    /// materialization. `None` when no f32 tier is present (the caller gets
    /// id+score only, as before). Populated lazily for the top-k rows only.
    pub vector: Option<Vec<f32>>,
    /// TD-DELVEC-1 WI-4 slice 2: the hit's global row position in the segment
    /// (the index `read_segment_records` reconstructs positionally — the same
    /// space the deletion vector keys on). Set at coalesced-scan hit construction
    /// from the ranked row index `g`; consumed by `try_pax_cascade`'s merge-on-read
    /// filter so a cold delete is invisible on the RaBitQ ANN path too.
    pub position: u32,
}

// ADR-089 / TD-FPRUNE-1: the filter-aware cascade gate. **FLIPPED
// default-ON 2026-08-31** — evidence (the promotion criterion the
// ENV_GATE_REGISTRY row records, discharged NON-vacuously through the real
// `search_vectors_unified` dispatch): the NEW filtered SIFT ratchet leg
// `sift_pax_filtered_cascade_recall_ratchet` measures filtered recall@10 =
// **0.996** vs filtered brute-force ground truth (floor 0.90) over 100
// queries at N=10k / 8 partitions, with every hit satisfying the predicate
// AND carrying rehydrated metadata (the top-k rehydration keeps the exact
// path's response shape). The unfiltered SIFT ratchet holds 0.989 with the
// P2 write layout active. Fail-safe on every axis (non-coalesced → exact
// fallback; stage-F error → exact fallback; empty allow-set → empty result);
// `PROXIMADB_PAX_FILTERED_CASCADE=0|off|false|no` is the emergency
// kill-switch back to the whole-object exact scan.
// Kill-switch via the shared env_kill_switch! macro (one read of the
// 0|false|off|no kill set; formerly an inline match — #2438 follow-up sweep).
proximadb_config::env_kill_switch! {
    /// Filter-aware cascade kill-switch (ADR-089 Stage-F); default ON.
    pub(crate) fn pax_filtered_cascade_enabled() { gate: "PROXIMADB_PAX_FILTERED_CASCADE", default: true }
}

/// ADR-042 / TD-PAXMETA-1 kill switch for the per-block prune statistics:
/// unset ⇒ ON. Truthy (`1|true|on|yes`) disables BOTH uses — filtered
/// queries are never planned on the collection segment directory (no segment
/// skip, no footer-less Stage F, no directory metadata for a filtered
/// cascade) and Stage F ignores the footer's prune-stats section — which is
/// exactly the pre-ADR-042 filtered path. Not memoized (tests flip it).
pub(crate) fn block_prune_stats_read_enabled() -> bool {
    !proximadb_config::env_flag_now("PROXIMADB_PAX_READ_BLOCK_PRUNE_STATS_DISABLE")
}

/// Stage-F observability counters (ADR-089 P1): what the metadata pre-stage
/// pruned and matched, per segment.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct FilteredRowAllowStats {
    pub blocks_total: usize,
    /// Blocks skipped by conservative `ColumnMeta` stats (`evaluate_block`)
    /// without decoding a row — but AFTER the block body was fetched (P1 prunes
    /// DECODE, not fetch).
    pub blocks_pruned: usize,
    /// TD-FPRUNE-1 P2: blocks pruned from the FETCH plan by footer-resident
    /// stats — no body GET at all (the zero-GET win). A subset-by-mechanism of
    /// `blocks_total`, disjoint from `blocks_pruned`.
    pub blocks_pruned_footer: usize,
    /// ADR-042: of `blocks_pruned_footer`, the blocks the per-block prune
    /// statistics (footer section 9 / directory v3) ruled out.
    pub blocks_pruned_stats: usize,
    /// ADR-042: the block table, shred map and prune stats came from the
    /// collection segment directory — no header or footer was read.
    pub from_directory: bool,
    pub rows_matched: usize,
    /// TD-FPRUNE-1 PR-E: the allow-set came from Region E (filter columns),
    /// not from decoding Region D.
    pub region_e: bool,
}

/// ADR-089 / TD-FPRUNE-1 P1 Stage F: build the predicate row allow-set for a
/// coalesced PAX segment from its Region-D metadata, without touching Regions
/// A/B and without decoding any vector data.
///
/// Reads: header prefix + footer + the D-block bodies (coalesced ranged GETs).
/// Per block: conservative stats pruning via the shared [`evaluate_block`]
/// kernel (skips decode; never skips a matching row — `prune.rs` soundness
/// contract), then a row-accurate `evaluate_filter_proxima` over each row's
/// props — the SAME evaluator the exact fallback path uses, so match semantics
/// are identical by construction. Returns `Ok(None)` for a non-coalesced
/// segment (caller falls back to the exact path, fail-safe).
pub(crate) async fn pax_filtered_row_allow(
    fs: &dyn proximadb_storage_filesystem_types::FileSystem,
    path: &str,
    filter: &proximadb_filter_expression::FilterExpression,
    cache: Option<&SegmentInvariantsCache>,
    known_size: Option<u64>,
    filter_context: &crate::core::search::sql_value_filter::FilterContext,
) -> Result<Option<(proximadb_block_format::RowAllow, FilteredRowAllowStats)>> {
    pax_filtered_row_allow_with_security(
        fs,
        path,
        Some(filter),
        None,
        cache,
        known_size,
        filter_context,
    )
    .await
}

/// Variant of [`pax_filtered_row_allow`] that also enforces a strict 3-valued
/// ABAC security predicate on every candidate row (both Region E and Region D)
/// while building the pre-candidate allow-set (TD-SHAPE-1 S5 / ADR-105 D7).
/// The caller's condition and the security predicate are apart, each with its own
/// rule: the condition reads the owner, the predicate reads properties only. With
/// neither there is no allow-set to build (`Ok(None)`).
pub(crate) async fn pax_filtered_row_allow_with_security(
    fs: &dyn proximadb_storage_filesystem_types::FileSystem,
    path: &str,
    condition: Option<&proximadb_filter_expression::FilterExpression>,
    strict_security: Option<&proximadb_filter_expression::FilterExpression>,
    cache: Option<&SegmentInvariantsCache>,
    known_size: Option<u64>,
    filter_context: &crate::core::search::sql_value_filter::FilterContext,
) -> Result<Option<(proximadb_block_format::RowAllow, FilteredRowAllowStats)>> {
    use proximadb_block_format::{RowAllow, evaluate_block};
    use proximadb_storage_common::segment_layout::{SegmentFooterIndex, SegmentHeaderPrefix};

    // What the block statistics are asked: either predicate alone admits a superset
    // of the rows both admit, so a block it rules out holds no answer.
    let Some(filter) = condition.or(strict_security) else {
        return Ok(None);
    };
    // TD-FPRUNE-1 PR-A: every GET here is attributed to the `FilterRowAllow`
    // tier, and the wall is split into time awaiting reads (`fetch_us`, the
    // wall of each wave) and time decoding + evaluating (`decode_us`).
    let trace_on = get_trace_on();
    let mut fetch_us = 0u64;
    let mut decode_us = 0u64;
    let fetch_started = std::time::Instant::now();

    // 1–2. Header prefix + footer. PR-D L1b: a warm invariants-cache entry
    // (admitted by the cascade, same segment) supplies both with no request
    // at all; cold, the listed size skips the HEAD. The ANN-only D6 decoded
    // footer is never used here (no shred map / stats); ADR-042: a filtered
    // directory plan supplies a footer that DOES carry them (block table,
    // shred map, prune stats), so a cold directory-covered segment reads
    // neither header nor footer — unless it has a Region E to answer from,
    // which only its own footer locates.
    let cached = match cache {
        Some(cache) => cache.get_or_promote(path).await.value(),
        None => None,
    };
    let cached_layout = cached.as_ref().and_then(|inv| {
        let header = SegmentHeaderPrefix::parse(&inv.header_bytes).ok()?;
        (inv.footer_bytes.len() as u64 == header.footer_len)
            .then(|| (header, inv.footer_bytes.clone()))
    });
    let directory_footer = directory_filtered_choice().and_then(|choice| {
        let plan = choice.filtered()?;
        (!(plan.has_filter_region && filter_region_read_enabled())).then(|| plan.footer.clone())
    });
    let (header, footer) = if let Some((header, footer_bytes)) = cached_layout {
        (Some(header), SegmentFooterIndex::parse(&footer_bytes)?)
    } else if let Some(footer) = directory_footer {
        (None, footer)
    } else {
        let size = segment_size_or_stat(fs, path, known_size, "filtered stage-F").await?;
        if size < (SEG_HEADER_PREFIX_LEN as u64 + SEGMENT_MAGIC.len() as u64) {
            return Ok(None);
        }
        // TD-PAXRG-1: floor covers v4 (88 B) as well; parse branches on version.
        let read_len = (coalesced_header_prefetch_floor() as u64).min(size);
        let header_bytes = fs
            .read_range_resident(path, 0, read_len)
            .await
            .map_err(|e| anyhow::anyhow!("filtered stage-F header {path}: {e}"))?;
        record_get_physical(path, CacheTier::FilterRowAllow, read_len, trace_on);
        let header = match SegmentHeaderPrefix::parse(&header_bytes) {
            Ok(h) => h,
            Err(_) => return Ok(None), // not coalesced → exact fallback
        };
        // TD-RDSTRAT-13 C3 stale-size guard (as in the cascade): a listed
        // size that cannot contain the footer described another generation.
        if known_size.is_some() && header.footer_off.saturating_add(header.footer_len) > size {
            return Ok(None);
        }
        let footer_bytes = fs
            .read_range_resident(path, header.footer_off, header.footer_len)
            .await
            .map_err(|e| anyhow::anyhow!("filtered stage-F footer {path}: {e}"))?;
        record_get_physical(path, CacheTier::FilterRowAllow, header.footer_len, trace_on);
        (Some(header), SegmentFooterIndex::parse(&footer_bytes)?)
    };
    fetch_us += fetch_started.elapsed().as_micros() as u64;
    // TD-FPRUNE-1 P2 engagement: resolve filter field names → PAX col-ids via
    // the segment's self-describing shred field-map (written from the P-Shred
    // spec) — user shreds only, see R5 below. This lets a USER-TAG filter (e.g.
    // `partition`) prune blocks — without a catalog lookup. The map lives in
    // the shared decode context (`Arc`, `Send + Sync`), so each resolver
    // closure is a per-call `&dyn Fn` temporary at its `evaluate_block` (a
    // `&dyn Fn` held across `.await` would make the future `!Send`).
    let ctx = std::sync::Arc::new(StageFDecodeCtx {
        path: path.to_string(),
        prune: filter.clone(),
        condition: condition.cloned(),
        filter_context: filter_context.clone(),
        strict_security: strict_security.cloned(),
        field_map: footer
            .shred_field_map
            .iter()
            .map(|c| (c.key.clone(), c.column_id))
            .collect(),
    });
    // R5: resolve ONLY to user shred columns. Stage F evaluates the
    // predicate on each row (`evaluate_filter_on_row`: the properties, and a
    // field of the record's own where no property has the name), so the only
    // sound pruning stats are those of columns holding prop values; a
    // comparison on a field of the record's own is left to the row.
    // The canonical columns (`created_at`, `tenant_id`, `id`, …) describe
    // different data: a user prop that shares a canonical name was pruned on
    // the canonical zone map and every matching block was skipped. Neither
    // the canonical column nor the shred column alone describes both kinds of
    // row, one with a property of that name and one without, so canonical
    // pruning bought nothing that the row does not decide.
    let resolve_field = |field: &str| -> Option<i32> { ctx.field_map.get(field).copied() };
    let (block_start, rows) = block_row_offsets(&footer);
    let n_rows = rows as usize;
    let mut allow = RowAllow::new(n_rows);
    let mut stats = FilteredRowAllowStats {
        blocks_total: footer.blocks.len(),
        from_directory: header.is_none(),
        ..Default::default()
    };

    // TD-FPRUNE-1 PR-E: when the segment carries Region E for every field the
    // filter reads, answer it from those column chunks (one ranged GET each)
    // instead of decoding every Region-D row. Same evaluator, same literals,
    // so the allow-set is identical.
    // A Region-E error (a corrupt chunk, a short read) falls through to the
    // Region-D path below — never to the whole-object exact scan, which an
    // immutable segment would then pay on every filtered query.
    // (A directory-planned Stage F has no header: it was only planned so
    // when the segment has no Region E to use.)
    let region_e = match header.as_ref() {
        Some(header) => {
            stage_f_from_filter_region(
                fs,
                path,
                condition,
                strict_security,
                &footer,
                header.footer_off,
                n_rows,
                trace_on,
            )
            .await
        }
        None => Ok(None),
    };
    match region_e {
        Ok(Some(region)) => {
            stats.rows_matched = region.rows_matched;
            stats.region_e = true;
            record_stage_f_outcome(&stats, 0, fetch_us + region.fetch_us, region.decode_us);
            return Ok(Some((region.allow, stats)));
        }
        Ok(None) => {}
        Err(error) => {
            tracing::warn!(path, %error, "Region E unusable; decoding Region D");
        }
    }

    // 3. Fetch ALL D-block bodies via the same IOP-aligned coalescing the
    //    cascade's OID resolve uses. (P1 reads the metadata blocks and prunes
    //    the DECODE via stats; pruning the FETCH needs footer-resident stats —
    //    TD-FPRUNE-1 P2.) Coalesced D blocks carry no vector stripes (ADR-065),
    //    so these bytes are scalar/metadata only.
    let iop_target =
        proximadb_storage_common::iops_budget::IopsBudget::for_path(path).target_block_bytes();
    let defaults =
        crate::storage::engines::sst::readers::sst_query_engine::ObjectRangeCoalescePolicy {
            max_gap_bytes: (iop_target / 4).max(64 * 1024),
            max_range_bytes: iop_target,
        };
    // TD-FPRUNE-1 P2: prune blocks from the FETCH plan using footer-resident
    // stats — a block whose footer `FooterBlockStats` provably cannot match is
    // dropped BEFORE any body GET (the zero-GET win). The payloads live in the
    // optional `SECTION_BLOCK_FILTERABLE_STATS` footer section (they share the
    // sparse index-tagged map the footer parse already built). Blocks with no
    // footer stats (legacy segments, or footer stats gated OFF at write) stay
    // in, conservatively fetched. The footer verdict uses the SAME
    // `evaluate_block` kernel as the post-fetch decode prune, so it can never
    // drop a matching block (prune.rs soundness contract).
    let filterable_stats: std::collections::HashMap<u32, &[u8]> = footer
        .block_filterable_stats
        .iter()
        .map(|(idx, payload)| (*idx, payload.as_slice()))
        .collect();
    // ADR-042: the per-block prune statistics (footer section 9, or the same
    // table carried by the directory) — computed from each row's resolved
    // filter literal, so they decide absent/null/typed rows exactly as the
    // evaluator does. Kill switch: `PROXIMADB_PAX_READ_BLOCK_PRUNE_STATS_DISABLE`.
    let prune_stats = footer
        .block_prune_stats
        .as_ref()
        .filter(|_| block_prune_stats_read_enabled());
    let candidate_blocks: Vec<usize> = (0..footer.blocks.len())
        .filter(|&bi| {
            if prune_stats.is_some_and(|table| !table.block_may_match(bi, filter)) {
                stats.blocks_pruned_footer += 1;
                stats.blocks_pruned_stats += 1;
                return false;
            }
            let Some(payload) = filterable_stats.get(&(bi as u32)).copied() else {
                return true; // no footer stats → must fetch
            };
            let fstats = proximadb_block_format::FooterBlockStats::from_bytes(
                payload,
                footer.blocks[bi].row_count,
            );
            let keep = evaluate_block(&fstats, filter, &resolve_field)
                != proximadb_block_format::PruneResult::Skip;
            if !keep {
                stats.blocks_pruned_footer += 1;
            }
            keep
        })
        .collect();
    let policy = resolve_adaptive_range_policy(
        path,
        "region_d_filter",
        "PROXIMADB_PAX_COALESCE_GAP",
        "PROXIMADB_PAX_COALESCE_RANGE",
        defaults,
        |candidate| {
            estimate_coalesced_byte_ranges(
                candidate_blocks.iter().filter_map(|&index| {
                    footer
                        .blocks
                        .get(index)
                        .map(|block| (block.offset, block.offset + block.size as u64))
                }),
                candidate,
            )
        },
    );
    let fetches = plan_coalesced_block_ranges(&footer, &candidate_blocks, &policy);
    let mut rows_decoded = 0u64;
    // PR-D L1a: the D ranges go out in bounded-concurrency waves
    // (`read_ranges_prefetch`, `READ_RANGES_INFLIGHT`) instead of one serial
    // round trip each — ~200 serial GETs per segment were most of the
    // filtered p50. Waves are byte-bounded so peak memory stays capped. Each
    // wave's blocks are decoded in parallel (`decode_stage_f_wave`) and merged
    // into a set, so the allow-set is identical to a serial decode.
    for wave in stage_f_waves(&fetches, STAGE_F_WAVE_MAX_BYTES) {
        let fetch_started = std::time::Instant::now();
        let ranges: Vec<std::ops::Range<u64>> = wave.iter().map(|f| f.start..f.end).collect();
        let bufs = read_ranges_wave_or_serial(fs, path, &ranges, "filtered stage-F blocks").await?;
        if bufs.len() != wave.len() {
            anyhow::bail!(
                "filtered stage-F {path}: wave returned {} buffers for {} ranges",
                bufs.len(),
                wave.len()
            );
        }
        // Metrics parity: one tier record per physical GET, at batch time.
        for range in &ranges {
            record_get_physical(
                path,
                CacheTier::FilterRowAllow,
                range.end - range.start,
                trace_on,
            );
        }
        crate::observability::io_trace::drain_and_forward_read_ranges_metrics();
        let decode_started = std::time::Instant::now();
        fetch_us += decode_started.duration_since(fetch_started).as_micros() as u64;
        let bufs: Vec<std::sync::Arc<Vec<u8>>> =
            bufs.into_iter().map(std::sync::Arc::new).collect();
        let mut jobs = Vec::new();
        for (fetch, buf) in wave.iter().zip(&bufs) {
            for &bi in &fetch.blocks {
                // Fail closed: a block missing from its fetch (short read, EOF
                // clamp) would silently drop matching rows from the allow-set;
                // an error sends the segment to the exact path instead.
                let (range, rows) = footer
                    .blocks
                    .get(bi)
                    .and_then(|b| {
                        let rel = usize::try_from(b.offset.checked_sub(fetch.start)?).ok()?;
                        let end = rel.checked_add(b.size as usize)?;
                        (end <= buf.len()).then_some((rel..end, u64::from(b.row_count)))
                    })
                    .ok_or_else(|| {
                        anyhow::anyhow!("filtered stage-F {path}: block {bi} is outside its fetch")
                    })?;
                jobs.push(StageFBlockJob {
                    buf: buf.clone(),
                    range,
                    rows,
                    start_ordinal: block_start[bi] as usize,
                });
            }
        }
        for outcome in decode_stage_f_wave(&ctx, jobs).await? {
            match outcome {
                None => stats.blocks_pruned += 1,
                Some(block) => {
                    rows_decoded += block.rows;
                    stats.rows_matched += block.matched.len();
                    for ordinal in block.matched {
                        allow.insert(ordinal);
                    }
                }
            }
        }
        decode_us += decode_started.elapsed().as_micros() as u64;
    }
    tracing::debug!(
        path,
        blocks_total = stats.blocks_total,
        blocks_pruned = stats.blocks_pruned,
        blocks_pruned_footer = stats.blocks_pruned_footer,
        rows_matched = stats.rows_matched,
        n_rows,
        "ADR-089 stage-F row allow-set built (P2: blocks_pruned_footer = zero-GET)"
    );
    // TD-FPRUNE-1 P2 attribution: expose the zero-GET prune engagement in the
    // query-scoped io_trace (the physical savings already land in the universal
    // get_ops/bytes_read as unfetched reads).
    crate::observability::io_trace::record_pax_footer_prune(
        stats.blocks_total as u64,
        stats.blocks_pruned_footer as u64,
    );
    record_stage_f_outcome(&stats, rows_decoded, fetch_us, decode_us);
    Ok(Some((allow, stats)))
}

fn record_stage_f_outcome(
    stats: &FilteredRowAllowStats,
    rows_decoded: u64,
    fetch_us: u64,
    decode_us: u64,
) {
    crate::storage::engines::sst::metrics::record_stage_f(
        &crate::storage::engines::sst::metrics::StageFOutcome {
            blocks_total: stats.blocks_total as u64,
            blocks_pruned_footer: stats.blocks_pruned_footer as u64,
            blocks_pruned_decode: stats.blocks_pruned as u64,
            rows_decoded,
            rows_matched: stats.rows_matched as u64,
            fetch_us,
            decode_us,
            region_e: stats.region_e,
        },
    );
}

/// A Stage F allow-set answered from Region E.
struct RegionEAllow {
    allow: proximadb_block_format::RowAllow,
    rows_matched: usize,
    fetch_us: u64,
    decode_us: u64,
}

/// TD-FPRUNE-1 PR-E: build the Stage F allow-set from Region E (filter
/// columns). `Ok(None)` = not applicable (read gate off, no Region E, or a
/// filter field Region E does not carry) — the caller decodes Region D.
///
/// Each referenced column chunk holds, per row, the literal the evaluator
/// resolves the field to, so evaluating the SAME tree evaluator over those
/// literals is exactly the full-row result. A single-field filter is
/// evaluated once per dictionary entry (≤ 4096) and then looked up per row.
/// Any inconsistency (a chunk overlapping the footer, a corrupt chunk, a
/// row-count mismatch) is an `Err`, which sends the segment to the exact path.
#[allow(clippy::too_many_arguments)]
async fn stage_f_from_filter_region(
    fs: &dyn proximadb_storage_filesystem_types::FileSystem,
    path: &str,
    condition: Option<&proximadb_filter_expression::FilterExpression>,
    strict_security: Option<&proximadb_filter_expression::FilterExpression>,
    footer: &proximadb_storage_common::segment_layout::SegmentFooterIndex,
    footer_off: u64,
    n_rows: usize,
    trace_on: bool,
) -> Result<Option<RegionEAllow>> {
    use crate::core::search::sql_value_filter::{
        evaluate_filter_resolved, evaluate_filter_resolved_type_strict, filter_fields,
    };
    use proximadb_storage_common::filter_region::FilterColumn;
    let Some(region) = footer.filter_region.as_ref() else {
        return Ok(None);
    };
    if !filter_region_read_enabled() {
        return Ok(None);
    }
    // A comparison on a field of the record's own reads that field on a row without the
    // property. Region E holds what the properties resolved to on each row, so it cannot
    // answer for such a row: the segment is answered from Region D (TD-FILT-ID-1).
    // The security predicate reads properties only, which is what Region E holds.
    if condition.is_some_and(proximadb_search_types::sql_value_filter::names_identity_field) {
        return Ok(None);
    }
    let mut fields: Vec<&str> = condition
        .into_iter()
        .chain(strict_security)
        .flat_map(filter_fields)
        .collect();
    fields.sort_unstable();
    fields.dedup();
    let mut ranges = Vec::with_capacity(fields.len());
    for field in &fields {
        let Some((off, len)) = region.column(field) else {
            return Ok(None);
        };
        if off.checked_add(len).is_none_or(|end| end > footer_off) {
            anyhow::bail!("filtered stage-F {path}: Region E column {field} overlaps the footer");
        }
        ranges.push(off..off + len);
    }
    let fetch_started = std::time::Instant::now();
    let bufs = if ranges.is_empty() {
        Vec::new()
    } else {
        read_ranges_wave_or_serial(fs, path, &ranges, "filtered stage-F region E").await?
    };
    if bufs.len() != ranges.len() {
        anyhow::bail!(
            "filtered stage-F {path}: region E returned {} buffers for {} columns",
            bufs.len(),
            ranges.len()
        );
    }
    for range in &ranges {
        record_get_physical(
            path,
            CacheTier::FilterRowAllow,
            range.end - range.start,
            trace_on,
        );
    }
    crate::observability::io_trace::drain_and_forward_read_ranges_metrics();
    let fetch_us = fetch_started.elapsed().as_micros() as u64;

    let decode_started = std::time::Instant::now();
    let columns = bufs
        .iter()
        .map(|buf| FilterColumn::parse(buf))
        .collect::<Result<Vec<_>>>()
        .map_err(|e| anyhow::anyhow!("filtered stage-F {path}: region E: {e}"))?;
    if let Some(column) = columns.iter().find(|c| c.rows() != n_rows) {
        anyhow::bail!(
            "filtered stage-F {path}: region E holds {} rows, segment {n_rows}",
            column.rows()
        );
    }
    let mut allow = proximadb_block_format::RowAllow::new(n_rows);
    let mut rows_matched = 0usize;
    match columns.as_slice() {
        [] => {
            if condition.is_none_or(|c| evaluate_filter_resolved(c, &|_| None))
                && strict_security
                    .is_none_or(|sec| evaluate_filter_resolved_type_strict(sec, &|_| None))
            {
                (0..n_rows).for_each(|row| allow.insert(row));
                rows_matched = n_rows;
            }
        }
        [column] => {
            let matches: Vec<bool> = (0..column.dict_len())
                .map(|code| {
                    let resolve = |_: &str| column.entry(code).cloned();
                    condition.is_none_or(|c| evaluate_filter_resolved(c, &resolve))
                        && strict_security
                            .is_none_or(|sec| evaluate_filter_resolved_type_strict(sec, &resolve))
                })
                .collect();
            for row in 0..n_rows {
                if matches.get(column.code(row)?).copied().unwrap_or(false) {
                    allow.insert(row);
                    rows_matched += 1;
                }
            }
        }
        _ => {
            let mut codes = vec![0usize; columns.len()];
            for row in 0..n_rows {
                for (slot, column) in codes.iter_mut().zip(&columns) {
                    *slot = column.code(row)?;
                }
                let resolve = |field: &str| {
                    let i = fields.iter().position(|f| *f == field)?;
                    columns.get(i)?.entry(*codes.get(i)?).cloned()
                };
                if condition.is_none_or(|c| evaluate_filter_resolved(c, &resolve))
                    && strict_security
                        .is_none_or(|sec| evaluate_filter_resolved_type_strict(sec, &resolve))
                {
                    allow.insert(row);
                    rows_matched += 1;
                }
            }
        }
    }
    Ok(Some(RegionEAllow {
        allow,
        rows_matched,
        fetch_us,
        decode_us: decode_started.elapsed().as_micros() as u64,
    }))
}

/// TD-RDSTRAT-13 C3: the listed object size when the caller has one (no
/// billed HEAD), else the resident copy's length or one metered stat.
/// Callers bounds-check footer extents against it, so a stale size fails
/// closed.
async fn segment_size_or_stat(
    fs: &dyn proximadb_storage_filesystem_types::FileSystem,
    path: &str,
    known_size: Option<u64>,
    what: &str,
) -> Result<u64> {
    match known_size {
        Some(size) => Ok(size),
        None => fs
            .object_size_resident(path)
            .await
            .map_err(|e| anyhow::anyhow!("{what} stat {path}: {e}")),
    }
}

/// PR-D: one bounded-concurrency wave over `ranges` (`read_ranges_prefetch`,
/// one buffer per range, in order), falling back to serial reads if the wave
/// fails, so a transient wave error costs latency, never a cascade-to-exact
/// fallback. Callers record tier GETs.
pub(crate) async fn read_ranges_wave_or_serial(
    fs: &dyn proximadb_storage_filesystem_types::FileSystem,
    path: &str,
    ranges: &[std::ops::Range<u64>],
    what: &str,
) -> Result<Vec<Vec<u8>>> {
    match fs
        .read_ranges_prefetch_resident(path, ranges.to_vec())
        .await
    {
        Ok(bufs) => Ok(bufs),
        Err(error) => {
            tracing::debug!(path, %error, what, "range wave failed; reading serially");
            let mut seq = Vec::with_capacity(ranges.len());
            for range in ranges {
                seq.push(
                    fs.read_range_resident(path, range.start, range.end - range.start)
                        .await
                        .map_err(|e| anyhow::anyhow!("{what} {path}: {e}"))?,
                );
            }
            Ok(seq)
        }
    }
}

/// PR-D L1a: per-wave byte bound for the Stage-F D fetch. One wave holds
/// every buffer it fetched until decode, and Stage F (unlike the top-k-sized
/// wave sites) fills its bound on every large segment while segments scan in
/// parallel — so it is bounded well below the 128 MiB D4 ceiling: one
/// in-flight round at the object-store width (16) of the CLOUD/Azure 4 MiB
/// IOP range, i.e. half a round at the S3/GCS 8 MiB target.
const STAGE_F_WAVE_MAX_BYTES: u64 = 64 * 1024 * 1024;

/// Per-query state the Stage F decode workers share.
struct StageFDecodeCtx {
    path: String,
    /// What the block statistics are asked.
    prune: proximadb_filter_expression::FilterExpression,
    condition: Option<proximadb_filter_expression::FilterExpression>,
    filter_context: crate::core::search::sql_value_filter::FilterContext,
    strict_security: Option<proximadb_filter_expression::FilterExpression>,
    /// User shred columns only (R5): filter field name → PAX col-id.
    field_map: std::collections::HashMap<String, i32>,
}

/// One D block to decode: its bytes inside a fetched wave buffer, and the
/// segment ordinal of its first row.
struct StageFBlockJob {
    buf: std::sync::Arc<Vec<u8>>,
    range: std::ops::Range<usize>,
    /// Footer row count (sizes the parallel-decode gate).
    rows: u64,
    start_ordinal: usize,
}

/// A decoded block: rows decoded and the segment ordinals that matched.
struct StageFBlockDecoded {
    rows: u64,
    matched: Vec<usize>,
}

/// Decode one D block and evaluate the filter on every row. `None` = the
/// conservative stats prune proved no row can match (decode skipped).
fn stage_f_decode_block(
    ctx: &StageFDecodeCtx,
    job: &StageFBlockJob,
) -> Result<Option<StageFBlockDecoded>> {
    use proximadb_block_format::{PaxBlockReader, evaluate_block, record::FlatRow};
    let path = &ctx.path;
    let bytes = job
        .buf
        .get(job.range.clone())
        .ok_or_else(|| anyhow::anyhow!("filtered stage-F {path}: block outside its buffer"))?;
    let reader = PaxBlockReader::open(bytes)
        .map_err(|e| anyhow::anyhow!("filtered stage-F block open {path}: {e}"))?;
    let resolve_field = |field: &str| -> Option<i32> { ctx.field_map.get(field).copied() };
    if evaluate_block(&reader, &ctx.prune, &resolve_field)
        == proximadb_block_format::PruneResult::Skip
    {
        return Ok(None);
    }
    let rows = FlatRow::from_block_reader(&reader)
        .map_err(|e| anyhow::anyhow!("filtered stage-F rows {path}: {e}"))?;
    let decoded = rows.len() as u64;
    let mut matched = Vec::new();
    for (local, flat) in rows.into_iter().enumerate() {
        let props = flat
            .props_tree()
            .map_err(|e| anyhow::anyhow!("filtered stage-F props {path}: {e}"))?;
        if ctx.condition.as_ref().is_none_or(|condition| {
            crate::core::search::sql_value_filter::evaluate_filter_on_row(
                condition,
                &props,
                &flat.oid,
                &ctx.filter_context,
            )
        }) && ctx.strict_security.as_ref().is_none_or(|sec| {
            crate::core::search::sql_value_filter::evaluate_filter_proxima_type_strict(sec, &props)
        }) {
            matched.push(job.start_ordinal + local);
        }
    }
    Ok(Some(StageFBlockDecoded {
        rows: decoded,
        matched,
    }))
}

/// Process-wide bound on Stage F decode workers: one per core across every
/// query and segment. `morsel_degree()` alone does not bound the total — the
/// multi-file search path decodes several segments at once, and not every
/// search path counts itself in `INFLIGHT_SCANS` — so concurrent filtered
/// searches queue here for cores instead of oversubscribing them.
fn stage_f_decode_permits() -> &'static std::sync::Arc<tokio::sync::Semaphore> {
    static PERMITS: std::sync::OnceLock<std::sync::Arc<tokio::sync::Semaphore>> =
        std::sync::OnceLock::new();
    PERMITS.get_or_init(|| {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        std::sync::Arc::new(tokio::sync::Semaphore::new(cores))
    })
}

/// Sets the shared flag when the wave's decode future ends — completed,
/// failed, or dropped (query cancelled / timed out) — so blocking workers
/// that cannot be cancelled stop at their next block instead of decoding
/// the rest of the wave for nobody.
struct StageFCancelOnDrop(std::sync::Arc<std::sync::atomic::AtomicBool>);

impl Drop for StageFCancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Decode a fetched wave's blocks. After the L1a waves, the serial full-row
/// decode was most of the filtered latency (PR #2298 bench gate, 3M SIFT128
/// cat3 object_cold: Stage F fetch/decode means 1078/2339 ms per query,
/// query p50 3136 ms), so a
/// wave holding at least `MORSEL_MIN_ROWS` rows is decoded on
/// `morsel_degree()` workers — the Stage-A rank's adaptive degree, where
/// `PROXIMADB_SEARCH_MORSEL_DEGREE=1` forces the serial path — under the
/// process-wide [`stage_f_decode_permits`] bound.
async fn decode_stage_f_wave(
    ctx: &std::sync::Arc<StageFDecodeCtx>,
    jobs: Vec<StageFBlockJob>,
) -> Result<Vec<Option<StageFBlockDecoded>>> {
    let rows: u64 = jobs.iter().map(|job| job.rows).sum();
    let degree = if rows < MORSEL_MIN_ROWS as u64 {
        1
    } else {
        crate::storage::engines::sst::search::morsel_degree()
    };
    decode_stage_f_wave_with_degree(ctx, jobs, degree).await
}

/// [`decode_stage_f_wave`] at an explicit degree. Blocks are dealt
/// round-robin so stats-pruned (cheap) blocks spread across workers. Each
/// block's result is independent, and callers only sum the counts and union
/// the ordinals, so every degree builds the identical allow-set. Degree 1
/// decodes on the calling task (a panic unwinds as before); in parallel, a
/// worker error or panic is an `Err`, which sends the segment to the exact
/// path (never a partial allow-set).
async fn decode_stage_f_wave_with_degree(
    ctx: &std::sync::Arc<StageFDecodeCtx>,
    jobs: Vec<StageFBlockJob>,
    degree: usize,
) -> Result<Vec<Option<StageFBlockDecoded>>> {
    let degree = degree.min(jobs.len());
    if degree <= 1 {
        return jobs
            .iter()
            .map(|job| stage_f_decode_block(ctx, job))
            .collect();
    }
    let mut groups: Vec<Vec<StageFBlockJob>> = (0..degree).map(|_| Vec::new()).collect();
    for (i, job) in jobs.into_iter().enumerate() {
        groups[i % degree].push(job);
    }
    let cancel = StageFCancelOnDrop(std::sync::Arc::new(std::sync::atomic::AtomicBool::new(
        false,
    )));
    let mut tasks = Vec::with_capacity(degree);
    for group in groups {
        let permit = stage_f_decode_permits()
            .clone()
            .acquire_owned()
            .await
            .map_err(|e| anyhow::anyhow!("filtered stage-F decode permits: {e}"))?;
        let ctx = ctx.clone();
        let stop = cancel.0.clone();
        tasks.push(tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let mut out = Vec::with_capacity(group.len());
            for job in &group {
                if stop.load(std::sync::atomic::Ordering::Relaxed) {
                    anyhow::bail!("filtered stage-F decode {}: cancelled", ctx.path);
                }
                match stage_f_decode_block(&ctx, job) {
                    Ok(block) => out.push(block),
                    Err(e) => {
                        // Stop the sibling workers now, not when the join
                        // loop reaches this task.
                        stop.store(true, std::sync::atomic::Ordering::Relaxed);
                        return Err(e);
                    }
                }
            }
            Ok(out)
        }));
    }
    let mut out = Vec::new();
    for task in tasks {
        let part = task
            .await
            .map_err(|e| anyhow::anyhow!("filtered stage-F decode worker {}: {e}", ctx.path))??;
        out.extend(part);
    }
    Ok(out)
}

/// Split `fetches` into consecutive waves whose summed lengths stay within
/// `max_bytes` (a single larger fetch forms its own wave). Order-preserving.
fn stage_f_waves(fetches: &[CoalescedFetch], max_bytes: u64) -> Vec<&[CoalescedFetch]> {
    let mut waves = Vec::new();
    let mut start = 0;
    let mut bytes = 0u64;
    for (i, fetch) in fetches.iter().enumerate() {
        let len = fetch.end - fetch.start;
        if i > start && bytes + len > max_bytes {
            waves.push(&fetches[start..i]);
            start = i;
            bytes = 0;
        }
        bytes += len;
    }
    if start < fetches.len() {
        waves.push(&fetches[start..]);
    }
    waves
}

/// A coalesced segment's header prefix and footer. Cache-first (TD-RDSTRAT-13
/// 2b): the probe warmed the invariants cache EARLIER IN THIS QUERY, so a later
/// reader's lookups are L1 hits — no HEAD, no header GET, no footer GET.
/// TD-PAXDIR-1 D6: a directory-planned scan with a decode key takes the pair
/// from the directory too (its scan never cached metadata). On a miss (cold
/// cache) the pair is read from the segment, each GET recorded under `tier`.
/// `what` names the reader in its error messages.
pub(crate) async fn segment_layout(
    fs: &dyn proximadb_storage_filesystem_types::FileSystem,
    path: &str,
    cache: Option<&SegmentInvariantsCache>,
    tier: CacheTier,
    what: &str,
) -> Result<(
    proximadb_storage_common::segment_layout::SegmentHeaderPrefix,
    proximadb_storage_common::segment_layout::SegmentFooterIndex,
)> {
    use proximadb_storage_common::segment_layout::{SegmentFooterIndex, SegmentHeaderPrefix};

    let trace_on = get_trace_on();
    let cached = match cache {
        Some(cache) => cache.get_or_promote(path).await.value(),
        None => None,
    };
    if let Some(inv) = cached.or_else(|| directory_decoded_invariants().map(Arc::new)) {
        return match (
            SegmentHeaderPrefix::parse(&inv.header_bytes),
            SegmentFooterIndex::parse(&inv.footer_bytes),
        ) {
            (Ok(header), Ok(footer)) => Ok((header, footer)),
            (Err(e), _) | (_, Err(e)) => Err(anyhow::anyhow!("{what} cached layout {path}: {e}")),
        };
    }
    let size = fs
        .object_size_resident(path)
        .await
        .map_err(|e| anyhow::anyhow!("{what} stat {path}: {e}"))?;
    if size < (SEG_HEADER_PREFIX_LEN as u64 + SEGMENT_MAGIC.len() as u64) {
        anyhow::bail!("{what} {path}: not a coalesced segment");
    }
    let read_len = (coalesced_header_prefetch_floor() as u64).min(size);
    let header_bytes = fs
        .read_range_resident(path, 0, read_len)
        .await
        .map_err(|e| anyhow::anyhow!("{what} header {path}: {e}"))?;
    record_get_physical(path, tier, read_len, trace_on);
    let header = SegmentHeaderPrefix::parse(&header_bytes)
        .map_err(|e| anyhow::anyhow!("{what} header parse {path}: {e}"))?;
    let footer_bytes = fs
        .read_range_resident(path, header.footer_off, header.footer_len)
        .await
        .map_err(|e| anyhow::anyhow!("{what} footer {path}: {e}"))?;
    record_get_physical(path, tier, header.footer_len, trace_on);
    let footer = SegmentFooterIndex::parse(&footer_bytes)?;
    Ok((header, footer))
}

/// The first row ordinal in each block and the total rows accounted for.
pub(crate) fn block_row_offsets(
    footer: &proximadb_storage_common::segment_layout::SegmentFooterIndex,
) -> (Vec<u64>, u64) {
    let mut starts = Vec::with_capacity(footer.blocks.len());
    let mut rows = 0;
    for block in &footer.blocks {
        starts.push(rows);
        rows += u64::from(block.row_count);
    }
    (starts, rows)
}

/// TD-FPRUNE-1 cascade top-k rehydration: fetch FULL records — props included —
/// for specific global row positions. The cascade path ranks from codes and
/// returns id+score (+reconstructed vector); the exact path it replaces returns
/// complete metadata. This closes that gap for the top-k winners only: positions
/// map to blocks via the footer's cumulative row table and ONLY the blocks
/// holding requested positions are fetched (coalesced, IOP-aligned), so the cost
/// is bounded by the hit set (k), not the segment. Result is index-aligned with
/// `positions`; `None` = position out of range or row not found (never an error).
pub(crate) async fn read_records_by_positions(
    fs: &dyn proximadb_storage_filesystem_types::FileSystem,
    path: &str,
    positions: &[u32],
    embedding_model_ids: &[String],
    user_column_keys: &[String],
    tenant_ctx: Option<&str>,
    // TD-RDSTRAT-13 PR-B 2b: the invariants cache the cascade just warmed —
    // the rehydrate's header/footer reads become cache hits (zero GETs)
    // instead of 3 duplicate IO ops per segment per query.
    cache: Option<&SegmentInvariantsCache>,
) -> Result<Vec<Option<proximadb_records::ProximaRecord>>> {
    use proximadb_block_format::{PaxBlockReader, record::FlatRow};

    // TD-RDSTRAT-13 PR-B: attribute the whole rehydration pass (metadata +
    // header/footer + block fetches + decode) — the second Region-D read.
    let rehydrate_started = std::time::Instant::now();
    let trace_on = get_trace_on();
    let mut out: Vec<Option<proximadb_records::ProximaRecord>> = vec![None; positions.len()];
    if positions.is_empty() {
        return Ok(out);
    }

    // 1-2. Header prefix + footer → block table (cache-first; see `segment_layout`).
    let (_header, footer) =
        segment_layout(fs, path, cache, CacheTier::Rehydrate, "rehydrate").await?;
    let (block_start, _) = block_row_offsets(&footer);

    // 3. Map positions → (block, local row). Sorted block set dedups fetches.
    let mut wanted: Vec<(usize, u32, usize)> = Vec::with_capacity(positions.len()); // (block, local, out_idx)
    for (out_idx, &pos) in positions.iter().enumerate() {
        let pos = pos as u64;
        let block = match block_start.binary_search(&pos) {
            Ok(b) => b,
            Err(0) => continue, // before the first block — out of range
            Err(insert) => insert - 1,
        };
        let local = pos - block_start[block];
        let row_count = footer.blocks[block].row_count as u64;
        if local >= row_count {
            continue;
        }
        wanted.push((block, local as u32, out_idx));
    }
    if wanted.is_empty() {
        return Ok(out);
    }
    wanted.sort_unstable();
    let mut blocks: Vec<usize> = wanted.iter().map(|w| w.0).collect();
    blocks.dedup();

    // 4. Coalesced fetch of just those blocks (same policy plumbing as stage F).
    let fetches = rehydrate_block_fetches(path, &footer, &blocks);

    // 5. Decode the requested rows. TD-PAXDIR-1 D6: blocks the cascade
    // already fetched whole for this query are taken from its hand-off; a
    // fetch is read only when one of its blocks was not handed over.
    let handed = TopkHandoff::current();
    let handed_per_fetch: Vec<Option<Vec<Arc<[u8]>>>> = fetches
        .iter()
        .map(|fetch| {
            handed.as_ref().and_then(|choice| {
                fetch
                    .blocks
                    .iter()
                    .map(|&bi| {
                        let b = footer.blocks.get(bi)?;
                        choice
                            .take(b.offset)
                            .filter(|bytes| bytes.len() == b.size as usize)
                    })
                    .collect()
            })
        })
        .collect();
    // PR-D L1c: every fetch not served by the hand-off goes out in ONE
    // bounded-concurrency wave (`read_ranges_prefetch`), not one serial round
    // trip per fetch. Decoding below is unchanged and in fetch order.
    let cold_ranges: Vec<std::ops::Range<u64>> = fetches
        .iter()
        .zip(&handed_per_fetch)
        .filter(|(_, handed)| handed.is_none())
        .map(|(fetch, _)| fetch.start..fetch.end)
        .collect();
    let mut cold_bufs = if cold_ranges.is_empty() {
        Vec::new()
    } else {
        let bufs = read_ranges_wave_or_serial(fs, path, &cold_ranges, "rehydrate blocks").await?;
        // Metrics parity: one tier record per physical GET, at batch time.
        for range in &cold_ranges {
            record_get_physical(
                path,
                CacheTier::Rehydrate,
                range.end - range.start,
                trace_on,
            );
        }
        crate::observability::io_trace::drain_and_forward_read_ranges_metrics();
        bufs
    }
    .into_iter();
    for (fetch, handed_blocks) in fetches.iter().zip(handed_per_fetch) {
        let buf = match &handed_blocks {
            Some(_) => Vec::new(),
            None => cold_bufs.next().ok_or_else(|| {
                anyhow::anyhow!("rehydrate {path}: fewer wave buffers than cold fetches")
            })?,
        };
        for (i, &bi) in fetch.blocks.iter().enumerate() {
            let Some(b) = footer.blocks.get(bi) else {
                continue;
            };
            let block_bytes = match &handed_blocks {
                Some(blocks) => &blocks[i][..],
                None => {
                    let Some(rel) = b.offset.checked_sub(fetch.start).map(|r| r as usize) else {
                        continue;
                    };
                    let end = rel + b.size as usize;
                    let Some(block_bytes) = buf.get(rel..end) else {
                        continue;
                    };
                    block_bytes
                }
            };
            let reader = PaxBlockReader::open(block_bytes)
                .map_err(|e| anyhow::anyhow!("rehydrate block open {path}: {e}"))?;
            let rows = FlatRow::from_block_reader(&reader)
                .map_err(|e| anyhow::anyhow!("rehydrate rows {path}: {e}"))?;
            // Rows for THIS block from `wanted` (sorted ⇒ contiguous slice).
            let local_base = block_start[bi] as u32;
            for &(_wb, wlocal, out_idx) in wanted.iter().filter(|w| w.0 == bi) {
                let _ = local_base;
                if let Some(flat) = rows.get(wlocal as usize) {
                    out[out_idx] = Some(flat.clone().into_record(
                        embedding_model_ids,
                        user_column_keys,
                        tenant_ctx,
                    )?);
                }
            }
        }
    }
    crate::observability::io_trace::record_rehydrate_us(
        rehydrate_started.elapsed().as_micros() as u64
    );
    crate::storage::engines::sst::metrics::record_rehydrate_us(
        rehydrate_started.elapsed().as_micros() as u64,
    );
    Ok(out)
}

/// TD-FPRUNE-1 PR-E: write PAX **Region E** (filter columns) —
/// `PROXIMADB_PAX_WRITE_FILTER_REGION=1|on|true|yes`. Default OFF (format
/// mandate: a new region ships opt-in until baked); readers of segments
/// without it use the full-row Stage F.
pub fn filter_region_write_enabled() -> bool {
    crate::storage::engines::sst::block_cluster::env_gate_on("PROXIMADB_PAX_WRITE_FILTER_REGION")
}

// TD-FPRUNE-1 PR-E: answer a filtered query's Stage F from Region E when
// the segment carries it. Default ON (a segment without Region E is
// unaffected); `PROXIMADB_PAX_READ_FILTER_REGION=0|off|false|no` forces the
// full-row path.
proximadb_config::env_kill_switch! {
    /// Kill-switch gate; default ON (0|false|off|no disables).
    pub fn filter_region_read_enabled() { gate: "PROXIMADB_PAX_READ_FILTER_REGION", default: true }
}

// Whether the coalesced-RaBitQ layout is engaged for new RaBitQ writes
// (ADR-062 / TD-RDSTRAT-6). **Default ON** — coalesced scan-then-rerank is the
// canonical PAX RaBitQ path (pre-GA: no serialized legacy data, so no back-compat
// — per the ADR-061 in-place amendment). The reader handles BOTH layouts via the
// `SEG_HEADER_MAGIC` presence-field. `PROXIMADB_PAX_COALESCED_RABITQ=0|off|false`
// is an emergency kill-switch back to the legacy in-block RaBitQ layout.
proximadb_config::env_kill_switch! {
    /// Kill-switch gate; default ON (0|false|off|no disables).
    pub(crate) fn coalesced_rabitq_enabled() { gate: "PROXIMADB_PAX_COALESCED_RABITQ", default: true }
}

// TD-PAXRG-1: write the **row-group Region D** layout — Region D granules
// are Parquet-style row groups (Olap-framed, RowDirectory + in-block rgdir
// suppressed), per-RG stats ride the footer's MinMax payload, the RG target
// is floored at 256 KiB, and the OID resolver auto-captures (point-lookup
// authority; a format invariant of the layout, not a caller obligation).
//
// DEFAULT ON (FLIPPED 2026-08-28): the TD-PAXRG-1 Phase-G evidence is
// complete — SIFT1M 100k recall@10 = 0.9896 identical to the legacy-block
// baseline (floor 0.90); at-rest 80.3% of legacy bytes (RowDirectory
// removal); micro-granule amplification closed 13.4×; OID-chunk top-k −34%
// bytes at GET parity+1; round-trip/twin/gate purity all pinned. Read side
// is unconditional. `PROXIMADB_PAX_WRITE_RG_LAYOUT=0|off|false|no` is the
// kill-switch back to the legacy block framing; the per-collection
// `pax_rg_layout:on|off` tag (flush) outranks the env.
proximadb_config::env_kill_switch! {
    /// Kill-switch gate; default ON (0|false|off|no disables).
    pub(crate) fn rg_layout_enabled() { gate: "PROXIMADB_PAX_WRITE_RG_LAYOUT", default: true }
}

/// Parse a `u64` env override, or return `default`. Used for the coalesced
/// read-path tuning knobs (survivor coalesce gap/range, pool mult/min/rate).
fn env_u64_or(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(default)
}

/// Backend-derived Region-A probe coalescing policy.
///
/// Region A previously defaulted to gap-zero even though Regions B/D already
/// used the backend I/O budget. That paid one operation per selected IVF cell
/// on Azure. Selected logical slices are retained separately, so bridging a
/// bounded gap changes only bytes transferred, never the rows passed to the
/// ranker or recall.
pub(crate) fn default_probe_range_policy(
    path: &str,
) -> crate::storage::engines::sst::readers::sst_query_engine::ObjectRangeCoalescePolicy {
    let target =
        proximadb_storage_common::iops_budget::IopsBudget::for_path(path).target_block_bytes();
    crate::storage::engines::sst::readers::sst_query_engine::ObjectRangeCoalescePolicy {
        max_gap_bytes: (target / 4).max(64 * 1024),
        max_range_bytes: target,
    }
}

/// Resolve a physical range cap from exact, query-local GET/byte plans.
///
/// This is deliberately a physical-I/O decision made after logical cells/rows
/// have been selected. It cannot change nprobe, survivors, ranking, or recall.
/// Explicit diagnostic overrides retain precedence; the default-OFF chooser
/// gate preserves the fixed policy byte-for-byte when unset.
pub(crate) fn resolve_adaptive_range_policy<F>(
    path: &str,
    region: &str,
    gap_env: &str,
    range_env: &str,
    defaults: crate::storage::engines::sst::readers::sst_query_engine::ObjectRangeCoalescePolicy,
    estimate: F,
) -> crate::storage::engines::sst::readers::sst_query_engine::ObjectRangeCoalescePolicy
where
    F: Fn(
        &crate::storage::engines::sst::readers::sst_query_engine::ObjectRangeCoalescePolicy,
    ) -> crate::storage::engines::core::coalesce_strategy::RangePlanEstimate,
{
    use crate::storage::engines::core::coalesce_strategy::{
        RangePlanCandidate, ReadPlanCostProfile, choose_range_plan, read_strategy_chooser_enabled,
    };

    // Presence, including a malformed value, is treated as an explicit
    // diagnostic request. A malformed value fails closed to the corresponding
    // default rather than silently engaging a different adaptive policy.
    if std::env::var_os(gap_env).is_some() || std::env::var_os(range_env).is_some() {
        return crate::storage::engines::sst::readers::sst_query_engine::ObjectRangeCoalescePolicy {
            max_gap_bytes: env_u64_or(gap_env, defaults.max_gap_bytes),
            max_range_bytes: env_u64_or(range_env, defaults.max_range_bytes),
        };
    }
    if !read_strategy_chooser_enabled() {
        return defaults;
    }

    // Keep the measured gap fixed in this slice. Cap candidates are exact and
    // independently auditable; adaptive gap selection needs its own evidence
    // because it can introduce substantially more bystander bytes.
    let mut policies = vec![defaults];
    for max_range_bytes in proximadb_storage_common::iops_budget::read_range_cap_candidates(path) {
        if max_range_bytes != defaults.max_range_bytes {
            policies.push(
                crate::storage::engines::sst::readers::sst_query_engine::ObjectRangeCoalescePolicy {
                    max_gap_bytes: defaults.max_gap_bytes,
                    max_range_bytes,
                },
            );
        }
    }
    let candidates: Vec<RangePlanCandidate> = policies
        .iter()
        .map(|policy| RangePlanCandidate {
            max_gap_bytes: policy.max_gap_bytes,
            max_range_bytes: policy.max_range_bytes,
            estimate: estimate(policy),
        })
        .collect();
    let profile = ReadPlanCostProfile::for_path(path, None);
    let Some(decision) = choose_range_plan(&candidates, 0, profile) else {
        tracing::warn!(
            target: "pax.range_estimator",
            path,
            region,
            "adaptive range estimator failed closed to fixed policy"
        );
        return defaults;
    };
    let Some(chosen) = policies.get(decision.chosen_index).copied() else {
        return defaults;
    };
    tracing::debug!(
        target: "pax.range_estimator",
        path,
        region,
        cost_class = ?profile.class,
        candidates = candidates.len(),
        admissible = decision.admissible_candidates,
        baseline_gets = decision.baseline.estimate.get_requests,
        baseline_bytes = decision.baseline.estimate.physical_bytes,
        baseline_cap = decision.baseline.max_range_bytes,
        chosen_gets = decision.chosen.estimate.get_requests,
        chosen_bytes = decision.chosen.estimate.physical_bytes,
        chosen_cap = decision.chosen.max_range_bytes,
        chosen_gap = decision.chosen.max_gap_bytes,
        baseline_score = decision.baseline_score,
        chosen_score = decision.chosen_score,
        "selected exact cold-miss GET/byte range-plan knee"
    );
    chosen
}

/// Estimate a coalesced plan without allocating its payload-bearing fetch
/// structures. `ranges` must be ordered by start offset and contain the exact
/// logical byte extents that the executable planner will receive.
pub(crate) fn estimate_coalesced_byte_ranges<I>(
    ranges: I,
    policy: &crate::storage::engines::sst::readers::sst_query_engine::ObjectRangeCoalescePolicy,
) -> crate::storage::engines::core::coalesce_strategy::RangePlanEstimate
where
    I: IntoIterator<Item = (u64, u64)>,
{
    let mut get_requests = 0_u64;
    let mut physical_bytes = 0_u64;
    let mut current: Option<(u64, u64)> = None;
    for (start, end) in ranges {
        if end <= start {
            continue;
        }
        match current {
            Some((current_start, current_end)) => {
                let gap = start.saturating_sub(current_end);
                let merged_end = current_end.max(end);
                let merged_len = merged_end.saturating_sub(current_start);
                if gap <= policy.max_gap_bytes
                    && (policy.max_range_bytes == 0 || merged_len <= policy.max_range_bytes)
                {
                    current = Some((current_start, merged_end));
                } else {
                    get_requests = get_requests.saturating_add(1);
                    physical_bytes =
                        physical_bytes.saturating_add(current_end.saturating_sub(current_start));
                    current = Some((start, end));
                }
            }
            None => current = Some((start, end)),
        }
    }
    if let Some((start, end)) = current {
        get_requests = get_requests.saturating_add(1);
        physical_bytes = physical_bytes.saturating_add(end.saturating_sub(start));
    }
    crate::storage::engines::core::coalesce_strategy::RangePlanEstimate {
        get_requests,
        physical_bytes,
    }
}

/// Mirror Region B's executable whole-region fallback in candidate scoring.
/// Once scattered survivor ranges would move at least the complete SQ8 region,
/// one canonical GET is both fewer requests and no more bytes.
fn estimate_with_whole_region_fallback(
    estimate: crate::storage::engines::core::coalesce_strategy::RangePlanEstimate,
    region_bytes: u64,
) -> crate::storage::engines::core::coalesce_strategy::RangePlanEstimate {
    if estimate.physical_bytes >= region_bytes {
        crate::storage::engines::core::coalesce_strategy::RangePlanEstimate {
            get_requests: 1,
            physical_bytes: region_bytes,
        }
    } else {
        estimate
    }
}

/// A coalesced ranged GET over one or more survivor data blocks.
struct CoalescedFetch {
    start: u64,
    end: u64,
    blocks: Vec<usize>,
}

/// TD-RDSTRAT-12 §3 round 4 (opt-in wave-split): aligned chunks covering
/// `[region_off, region_off + region_len)`, last chunk carrying the remainder.
/// Chunk size comes from the site's `IopsBudget` target so the split ranges
/// match the backend's coalescing profile (4 MiB on azure://).
fn plan_wave_split_ranges(
    region_off: u64,
    region_len: u64,
    chunk: u64,
) -> Vec<std::ops::Range<u64>> {
    let chunk = chunk.max(1);
    let mut ranges = Vec::with_capacity(region_len.div_ceil(chunk) as usize);
    let mut start = region_off;
    let end = region_off.saturating_add(region_len);
    while start < end {
        let stop = start.saturating_add(chunk).min(end);
        ranges.push(start..stop);
        start = stop;
    }
    ranges
}

/// TD-RDSTRAT-12 §3 round 4: `PROXIMADB_READ_RANGES_WAVE_SPLIT_MB` — minimum
/// Region-B whole-region-fallback size (MiB) eligible for an opt-in wave split.
/// Unset ⇒ OFF (the fallback issues its single whole-region GET unchanged, the
/// TD-RDSTRAT-8 GET-economical default). Composes with
/// `PROXIMADB_READ_RANGES_INFLIGHT`: with the cap ≤ 1 the wave runs
/// sequentially, so an armed threshold without an armed cap is inert by
/// construction (the wave metrics make that visible).
fn wave_split_threshold_mb() -> Option<u64> {
    static WAVE_SPLIT_MB: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *WAVE_SPLIT_MB.get_or_init(|| {
        std::env::var("PROXIMADB_READ_RANGES_WAVE_SPLIT_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
    })
}

/// The coalesced block fetches that top-k rehydration issues for `blocks`
/// (same policy plumbing as stage F). TD-PAXDIR-1 D6: the cascade's top-k
/// block hand-off fetches exactly this plan, so the rehydration that follows
/// finds every block it needs.
fn rehydrate_block_fetches(
    path: &str,
    footer: &proximadb_storage_common::segment_layout::SegmentFooterIndex,
    blocks: &[usize],
) -> Vec<CoalescedFetch> {
    let iop_target =
        proximadb_storage_common::iops_budget::IopsBudget::for_path(path).target_block_bytes();
    let defaults =
        crate::storage::engines::sst::readers::sst_query_engine::ObjectRangeCoalescePolicy {
            max_gap_bytes: (iop_target / 4).max(64 * 1024),
            max_range_bytes: iop_target,
        };
    let policy = resolve_adaptive_range_policy(
        path,
        "region_d_filter",
        "PROXIMADB_PAX_COALESCE_GAP",
        "PROXIMADB_PAX_COALESCE_RANGE",
        defaults,
        |candidate| {
            estimate_coalesced_byte_ranges(
                blocks.iter().filter_map(|&index| {
                    footer
                        .blocks
                        .get(index)
                        .map(|block| (block.offset, block.offset + block.size as u64))
                }),
                candidate,
            )
        },
    );
    plan_coalesced_block_ranges(footer, blocks, &policy)
}

fn fits_coalesced_range(
    current_start: u64,
    current_end: u64,
    start: u64,
    end: u64,
    policy: &crate::storage::engines::sst::readers::sst_query_engine::ObjectRangeCoalescePolicy,
) -> bool {
    start.saturating_sub(current_end) <= policy.max_gap_bytes
        && (policy.max_range_bytes == 0
            || end.saturating_sub(current_start) <= policy.max_range_bytes)
}

/// Plan coalesced ranged GETs over a set of survivor block indices using the
/// shared `ObjectRangeCoalescePolicy` thresholds (ADR-062 D3 — the GET win is the
/// *policy* planning merged ranges; `FileSystem::read_ranges` only executes them).
/// Adjacent blocks within `max_gap_bytes` (and under `max_range_bytes`) merge into
/// one GET, so cluster-adjacent survivors fetch in a handful of coalesced reads.
fn plan_coalesced_block_ranges(
    footer: &proximadb_storage_common::segment_layout::SegmentFooterIndex,
    block_indices: &[usize],
    policy: &crate::storage::engines::sst::readers::sst_query_engine::ObjectRangeCoalescePolicy,
) -> Vec<CoalescedFetch> {
    let mut sorted: Vec<usize> = block_indices.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut out: Vec<CoalescedFetch> = Vec::new();
    for bi in sorted {
        let Some(b) = footer.blocks.get(bi) else {
            continue;
        };
        let start = b.offset;
        let end = b.offset + b.size as u64;
        let merge = match out.last_mut() {
            Some(last) if fits_coalesced_range(last.start, last.end, start, end, policy) => {
                last.end = last.end.max(end);
                last.blocks.push(bi);
                true
            }
            _ => false,
        };
        if !merge {
            out.push(CoalescedFetch {
                start,
                end,
                blocks: vec![bi],
            });
        }
    }
    out
}

/// One coalesced byte-range of fixed-stride rows (the rows it covers).
pub(crate) struct RowFetch {
    pub(crate) start: u64,
    pub(crate) end: u64,
    rows: Vec<usize>,
}

/// Plan coalesced ranged GETs over sorted, deduplicated fixed-stride row runs:
/// by default survivor SQ8 rows in Region B (ADR-065), where each survivor `g`
/// maps to `[codes_base + g·dim, +dim]`. A reader of wider rows passes their
/// byte width as `row_bytes` (the exact tier's are `dim·4`). Adjacent runs
/// within `policy` merge into one GET. The caller normalizes once so adaptive
/// candidates and the executable plan share one ordering pass.
pub(crate) fn plan_coalesced_row_ranges(
    survivors: &[usize],
    row_bytes: usize,
    codes_base: u64,
    policy: &crate::storage::engines::sst::readers::sst_query_engine::ObjectRangeCoalescePolicy,
) -> Vec<RowFetch> {
    debug_assert!(survivors.windows(2).all(|pair| pair[0] < pair[1]));
    let stride = row_bytes as u64;
    let mut out: Vec<RowFetch> = Vec::new();
    for &g in survivors {
        let start = codes_base + (g as u64) * stride;
        let end = start + stride;
        let merge = match out.last_mut() {
            Some(last) if fits_coalesced_range(last.start, last.end, start, end, policy) => {
                last.end = last.end.max(end);
                last.rows.push(g);
                true
            }
            _ => false,
        };
        if !merge {
            out.push(RowFetch {
                start,
                end,
                rows: vec![g],
            });
        }
    }
    out
}

/// One selected IVF cell's exact Region-A code slice. A coalesced physical
/// range may contain gaps or unselected cells, but only these slices are ever
/// handed to the RaBitQ ranker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ProbeCellSlice {
    start: u64,
    end: u64,
    row_start: usize,
}

/// One physical Region-A read containing one or more selected cell slices.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ProbeRangeFetch {
    start: u64,
    end: u64,
    selected: Vec<ProbeCellSlice>,
}

/// Merge selected Region-A cell extents according to the provider-bounded
/// range policy. The returned `selected` slices preserve the logical nprobe
/// set, so gap over-read changes only physical I/O, never ranking semantics.
fn plan_probe_cell_ranges(
    cells: &[ProbeCellSlice],
    policy: &crate::storage::engines::sst::readers::sst_query_engine::ObjectRangeCoalescePolicy,
) -> Vec<ProbeRangeFetch> {
    let mut sorted = cells.to_vec();
    sorted.sort_by_key(|cell| cell.start);
    let mut out: Vec<ProbeRangeFetch> = Vec::new();
    for cell in sorted {
        if cell.end <= cell.start {
            continue;
        }
        let merged = match out.last_mut() {
            Some(last) => {
                let gap = cell.start.saturating_sub(last.end);
                let merged_len = cell.end.saturating_sub(last.start);
                let within_gap = gap <= policy.max_gap_bytes;
                let within_max =
                    policy.max_range_bytes == 0 || merged_len <= policy.max_range_bytes;
                if within_gap && within_max {
                    last.end = last.end.max(cell.end);
                    last.selected.push(cell);
                    true
                } else {
                    false
                }
            }
            None => false,
        };
        if !merged {
            out.push(ProbeRangeFetch {
                start: cell.start,
                end: cell.end,
                selected: vec![cell],
            });
        }
    }
    out
}

/// Score one fixed-stride SQ8 row without materializing a decoded `Vec<f32>`.
fn rerank_sq8_distance(
    metric: RankMetric,
    query: &[f32],
    codes: &[u8],
    params: &proximadb_codec::Sq8Params,
    query_norm_squared: f32,
) -> Option<f32> {
    use proximadb_codec::functions::sq8;

    match metric {
        RankMetric::L2 => sq8::l2_squared(codes, query, params),
        RankMetric::DotProduct => sq8::dot_product(codes, query, params).map(|dot| -dot),
        RankMetric::Cosine => {
            let (dot, norm_squared) = sq8::dot_and_norm_squared(codes, query, params)?;
            Some(1.0 - dot / ((query_norm_squared * norm_squared).sqrt() + 1e-12))
        }
    }
}

/// Convert the coalesced reranker's lower-is-better ordering score into the
/// canonical metric value consumed by the public score conversion. This is a
/// one-way boundary: sorting happens before it, and callers must not negate or
/// square-root the value again.
fn canonical_score_from_rank_score(metric: RankMetric, rank_score: f32) -> f32 {
    match metric {
        RankMetric::L2 => rank_score.max(0.0).sqrt(),
        RankMetric::Cosine => rank_score,
        RankMetric::DotProduct => -rank_score,
    }
}

/// Adaptive RaBitQ candidate-pool size for top-`k` over a segment of `n` rows.
///
/// `M = max(k · mult, ceil(n · rate), min)` — the survivor pool scales with the
/// segment size so it stays a roughly constant *fraction* of the corpus (rate,
/// default 1%) instead of a fixed 1000 that starves recall at scale (0.1% of 1M
/// → measured recall 0.968; 1% of 100k → 0.991). Env-overridable:
/// `PROXIMADB_PAX_RABITQ_POOL_MULT` (default 100), `..._MIN` (1000),
/// `PROXIMADB_PAX_RABITQ_POOL_RATE` (default 0.01).
///
/// This is what a query falls back to when neither its request nor its collection
/// names a shortlist multiplier (ADR-104 D4, [`super::shortlist_policy::ShortlistPolicy`]).
pub fn pax_rabitq_pool_for_top_k(k: usize, n: usize) -> usize {
    if let Some(pool) = pinned_survivor_pool(k) {
        // TD-SECSCAN-1 §5: the pool can never usefully exceed the segment's
        // rows, and an unclamped value derived from a client `top_k` used to
        // drive a multi-TB merge allocation downstream.
        return pool.min(n.max(1));
    }
    let LegacyPoolFormula {
        mult, min, rate, ..
    } = *legacy_pool_formula();
    let by_k = k.saturating_mul(mult);
    let by_n = ((n as f64) * rate).ceil() as usize;
    // TD-SECSCAN-1 §5: clamp to the segment rows — with `k = u32::MAX` (an
    // uncapped surface) `by_k` alone was a ~4e11 survivor pool feeding a
    // `Vec::with_capacity(pool * degree)` merge buffer.
    by_k.max(by_n).max(min).min(n.max(1))
}

/// The survivor pool an evaluation harness pins for its sweep: force M to a fixed value
/// to map the GETs-vs-recall curve and the M-scaling law (linear fraction vs N^e vs
/// log). Read on every call, so a harness can change it between searches. It must stay
/// ≥ k (top-k survivors are needed at the very least), and it only ever sets what neither
/// a request nor a collection named.
fn pinned_survivor_pool(k: usize) -> Option<usize> {
    std::env::var("PROXIMADB_PAX_RABITQ_POOL")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|m| *m >= k)
}

/// The formula's three terms, with the environment's values where it gave usable ones.
#[derive(Clone, Copy)]
struct LegacyPoolFormula {
    mult: usize,
    min: usize,
    rate: f64,
    /// The environment supplied at least one term.
    from_env: bool,
}

fn legacy_pool_formula() -> &'static LegacyPoolFormula {
    static C: std::sync::OnceLock<LegacyPoolFormula> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        let term = |name: &str| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
        };
        let mult = term("PROXIMADB_PAX_RABITQ_POOL_MULT");
        let min = term("PROXIMADB_PAX_RABITQ_POOL_MIN");
        let rate = std::env::var("PROXIMADB_PAX_RABITQ_POOL_RATE")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|f| *f > 0.0);
        LegacyPoolFormula {
            mult: mult.unwrap_or(100),
            min: min.unwrap_or(1000),
            rate: rate.unwrap_or(0.01),
            from_env: mult.is_some() || min.is_some() || rate.is_some(),
        }
    })
}

/// Whether a top-`k` survivor pool on this process comes from an environment setting
/// rather than from the formula's defaults: the pinned pool, or one of the terms. This is
/// what the access trace reports as the pool's source for a query that named no
/// multiplier.
pub(crate) fn pax_rabitq_pool_overridden_by_environment(k: usize) -> bool {
    pinned_survivor_pool(k).is_some() || legacy_pool_formula().from_env
}

/// Morsel merge-buffer capacity for ranking a region of `n_rows` rows into a
/// `pool`-sized survivor set across `degree` workers: the pool is clamped to
/// the rows it can actually select from, and the product saturates instead of
/// overflowing (TD-SECSCAN-1 §5).
pub(crate) fn morsel_merge_capacity(pool: usize, n_rows: usize, degree: usize) -> usize {
    pool.min(n_rows).saturating_mul(degree)
}

/// Cached per-file-invariant bytes for a coalesced segment: header-prefix,
/// RaBitQ region, footer-index. Hot queries skip the 3 `read_range` calls →
/// 3 GETs → 0 (the GET counter fires inside `read_range`, so eliding the call
/// is the only way to reduce it — caching parsed structs downstream doesn't help).
pub struct SegmentInvariants {
    pub header_bytes: Vec<u8>,
    pub region_bytes: Option<Arc<[u8]>>,
    pub footer_bytes: Vec<u8>,
    pub a0_bytes: Option<Arc<[u8]>>,
    pub rabitq_header_bytes: Option<Arc<[u8]>>,
}

impl SegmentInvariants {
    /// Offset and length of the segment's quantized vectors (Region B).
    pub fn sq8_region(&self) -> Option<(u64, u64)> {
        use proximadb_storage_common::segment_layout::SegmentHeaderPrefix;
        let header = SegmentHeaderPrefix::parse(&self.header_bytes).ok()?;
        Some((header.sq8_off, header.sq8_len))
    }
}

/// Per-segment invariants cache, **byte-budgeted** (ADR-065 cache-co-design #35).
/// The old entry-count cap was wrong for Region A entries (~24 MB each → 64
/// entries = 1.5 GB unbounded). The cache caps **total bytes** (dominated by
/// Region A `region_bytes`).
///
/// TD-CACHE-2 S1: eviction is **priority-then-recency** — victims are chosen
/// by lowest [`CacheTier::evict_priority`] first (meta-only entries before
/// control-bearing before Region-A-bearing), ties broken by least-recent
/// touch. This enforces the ADR-065 intent the enum documents: a hot
/// segment's Region A (a hit saves the full-region GET, re-read every query)
/// is the last thing shed under budget pressure.
///
/// TD-CACHE-2 S2a (concurrency): the map is **sharded** (16 shards, per-shard
/// `RwLock`) with a shared `AtomicUsize` byte budget and `AtomicU64` recency
/// ticks — a cache HIT takes only a shard *read* lock plus one relaxed store,
/// so the 100%-hit hot path never serializes on a global mutex (the c=16
/// contention suspect in TD-SEARCH-2). Victim selection scans per-shard
/// minima under read locks then confirms under the victim shard's write lock
/// — exact (priority, recency) policy at segment-count cardinality, no global
/// lock ever held. Eviction races are benign: each entry's bytes are credited
/// exactly once by whichever thread removes it.
pub struct SegmentInvariantsCache {
    shards: Box<[std::sync::RwLock<std::collections::HashMap<String, CacheEntry>>]>,
    bytes_used: std::sync::atomic::AtomicUsize,
    /// Monotonic touch counter for recency (relaxed; ordering slack between
    /// racing touches is irrelevant to eviction quality).
    tick: std::sync::atomic::AtomicU64,
    byte_budget: usize,
    l2_store: Option<Arc<PersistentByteStore>>,
    l2_hits: std::sync::atomic::AtomicU64,
    l2_misses: std::sync::atomic::AtomicU64,
}

const INVARIANTS_CACHE_SHARDS: usize = 16;

struct CacheEntry {
    inv: Arc<SegmentInvariants>,
    /// Tick of the last `get`/`put` touch (recency for eviction ties). Atomic
    /// so a hit updates it under the shard READ lock.
    last_hit: std::sync::atomic::AtomicU64,
}

/// The eviction tier of a cached entry, derived from which byte classes it
/// carries: Region-A-bearing entries are `InvariantIndex` (pinned hardest),
/// control-prefix entries (`a0`/RaBitQ params) are `SearchControl`, and
/// header+footer-only entries are `InvariantMeta` (cheapest to refetch).
fn entry_tier(inv: &SegmentInvariants) -> CacheTier {
    if inv.region_bytes.is_some() {
        CacheTier::InvariantIndex
    } else if inv.a0_bytes.is_some() || inv.rabitq_header_bytes.is_some() {
        CacheTier::SearchControl
    } else {
        CacheTier::InvariantMeta
    }
}

/// Bytes an invariants entry contributes. Whole-scan entries are dominated by
/// Region A; probe-only entries contain only small control metadata.
fn inv_bytes(inv: &SegmentInvariants) -> usize {
    inv.region_bytes.as_ref().map_or(0, |bytes| bytes.len())
        + inv.header_bytes.len()
        + inv.footer_bytes.len()
        + inv.a0_bytes.as_ref().map_or(0, |bytes| bytes.len())
        + inv
            .rabitq_header_bytes
            .as_ref()
            .map_or(0, |bytes| bytes.len())
}

enum InvariantLookup {
    L1(Arc<SegmentInvariants>),
    L2(Arc<SegmentInvariants>),
    Miss,
}

impl InvariantLookup {
    fn value(&self) -> Option<Arc<SegmentInvariants>> {
        match self {
            Self::L1(value) | Self::L2(value) => Some(value.clone()),
            Self::Miss => None,
        }
    }
}

const INVARIANT_CONTROL_MAGIC: &[u8; 8] = b"PXINV001";
const OPTIONAL_BYTES_NONE: u64 = u64::MAX;

fn encode_invariant_control(inv: &SegmentInvariants) -> Vec<u8> {
    let a0_len = inv
        .a0_bytes
        .as_ref()
        .map_or(OPTIONAL_BYTES_NONE, |bytes| bytes.len() as u64);
    let rabitq_header_len = inv
        .rabitq_header_bytes
        .as_ref()
        .map_or(OPTIONAL_BYTES_NONE, |bytes| bytes.len() as u64);
    let mut out = Vec::with_capacity(
        40 + inv.header_bytes.len()
            + inv.footer_bytes.len()
            + inv.a0_bytes.as_ref().map_or(0, |bytes| bytes.len())
            + inv
                .rabitq_header_bytes
                .as_ref()
                .map_or(0, |bytes| bytes.len()),
    );
    out.extend_from_slice(INVARIANT_CONTROL_MAGIC);
    out.extend_from_slice(&(inv.header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&(inv.footer_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&a0_len.to_le_bytes());
    out.extend_from_slice(&rabitq_header_len.to_le_bytes());
    out.extend_from_slice(&inv.header_bytes);
    out.extend_from_slice(&inv.footer_bytes);
    if let Some(bytes) = &inv.a0_bytes {
        out.extend_from_slice(bytes);
    }
    if let Some(bytes) = &inv.rabitq_header_bytes {
        out.extend_from_slice(bytes);
    }
    out
}

fn decode_invariant_control(bytes: &[u8]) -> Option<SegmentInvariants> {
    if bytes.len() < 40 || &bytes[..8] != INVARIANT_CONTROL_MAGIC {
        return None;
    }
    let read_len = |start: usize| -> Option<u64> {
        Some(u64::from_le_bytes(
            bytes.get(start..start + 8)?.try_into().ok()?,
        ))
    };
    let header_len = usize::try_from(read_len(8)?).ok()?;
    let footer_len = usize::try_from(read_len(16)?).ok()?;
    let a0_len_raw = read_len(24)?;
    let rabitq_len_raw = read_len(32)?;
    let a0_len = (a0_len_raw != OPTIONAL_BYTES_NONE)
        .then(|| usize::try_from(a0_len_raw).ok())
        .flatten();
    let rabitq_len = (rabitq_len_raw != OPTIONAL_BYTES_NONE)
        .then(|| usize::try_from(rabitq_len_raw).ok())
        .flatten();
    if (a0_len_raw != OPTIONAL_BYTES_NONE && a0_len.is_none())
        || (rabitq_len_raw != OPTIONAL_BYTES_NONE && rabitq_len.is_none())
    {
        return None;
    }
    let mut cursor = 40usize;
    let take = |cursor: &mut usize, len: usize| -> Option<&[u8]> {
        let end = cursor.checked_add(len)?;
        let slice = bytes.get(*cursor..end)?;
        *cursor = end;
        Some(slice)
    };
    let header_bytes = take(&mut cursor, header_len)?.to_vec();
    let footer_bytes = take(&mut cursor, footer_len)?.to_vec();
    let a0_bytes = match a0_len {
        Some(len) => Some(Arc::from(take(&mut cursor, len)?)),
        None => None,
    };
    let rabitq_header_bytes = match rabitq_len {
        Some(len) => Some(Arc::from(take(&mut cursor, len)?)),
        None => None,
    };
    if cursor != bytes.len() {
        return None;
    }
    Some(SegmentInvariants {
        header_bytes,
        region_bytes: None,
        footer_bytes,
        a0_bytes,
        rabitq_header_bytes,
    })
}

impl SegmentInvariantsCache {
    /// `byte_budget` caps the total cached bytes (Region A region_bytes dominate).
    pub fn new(byte_budget: usize) -> Self {
        let shards = (0..INVARIANTS_CACHE_SHARDS)
            .map(|_| std::sync::RwLock::new(std::collections::HashMap::new()))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            shards,
            bytes_used: std::sync::atomic::AtomicUsize::new(0),
            tick: std::sync::atomic::AtomicU64::new(0),
            byte_budget,
            l2_store: None,
            l2_hits: std::sync::atomic::AtomicU64::new(0),
            l2_misses: std::sync::atomic::AtomicU64::new(0),
        }
    }

    pub fn with_l2(byte_budget: usize, store: Arc<PersistentByteStore>) -> Self {
        let mut cache = Self::new(byte_budget);
        cache.l2_store = Some(store);
        cache
    }

    fn l2_control_key(path: &str) -> String {
        format!("invariants/control/{}", canonical_location(path))
    }

    fn l2_region_key(path: &str) -> String {
        format!("invariants/region-a/{}", canonical_location(path))
    }

    /// DRAM lookup followed by persistent-L2 promotion.
    async fn get_or_promote(&self, path: &str) -> InvariantLookup {
        if let Some(value) = self.get(path) {
            return InvariantLookup::L1(value);
        }
        let Some(store) = &self.l2_store else {
            return InvariantLookup::Miss;
        };
        let control_key = Self::l2_control_key(path);
        let control = match store.get(&control_key).await {
            Ok(Some(bytes)) => match decode_invariant_control(&bytes) {
                Some(control) => control,
                None => {
                    store.remove(&control_key);
                    self.l2_misses
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return InvariantLookup::Miss;
                }
            },
            Ok(None) | Err(_) => {
                self.l2_misses
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return InvariantLookup::Miss;
            }
        };
        // A0-backed segments probe bounded Region-A ranges. Rehydrating their
        // complete Region A here would make a process restart consume memory
        // proportional to the largest compacted segment, defeating the spill
        // writer's bound. One-level segments have no ranged probe path and
        // therefore retain the existing whole-region promotion behavior.
        let region_bytes = if control.a0_bytes.is_some() {
            None
        } else {
            store.get(&Self::l2_region_key(path)).await.ok().flatten()
        };
        let value = Arc::new(SegmentInvariants {
            region_bytes,
            ..control
        });
        self.put(path.to_string(), value.clone());
        self.l2_hits
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        InvariantLookup::L2(value)
    }

    /// Write through to L2, then admit into DRAM. Disk-cache errors are
    /// fail-open because object storage remains authoritative.
    pub async fn put_with_l2(&self, path: String, inv: Arc<SegmentInvariants>) {
        if let Some(store) = &self.l2_store {
            let control = Arc::from(encode_invariant_control(&inv));
            let _ = store
                .put(Self::l2_control_key(&path), L2Class::Invariants, control)
                .await;
            if let Some(region) = &inv.region_bytes {
                let _ = store
                    .put(
                        Self::l2_region_key(&path),
                        L2Class::Invariants,
                        region.clone(),
                    )
                    .await;
            }
        }
        self.put(path, inv);
    }

    /// Persist control bytes plus a file-backed Region A without first
    /// materializing the full region in DRAM. The control entry is admitted to
    /// L1 immediately; probed Region-A ranges are served from L2 through
    /// [`Self::get_region_range`] after restart or under DRAM pressure.
    pub async fn seed_control_and_region_from_file(
        &self,
        path: String,
        control: Arc<SegmentInvariants>,
        local_path: &std::path::Path,
        region_off: u64,
        region_len: u64,
    ) -> std::io::Result<bool> {
        let Some(store) = &self.l2_store else {
            self.put(path, control);
            return Ok(false);
        };
        let encoded = Arc::from(encode_invariant_control(&control));
        store
            .put(Self::l2_control_key(&path), L2Class::Invariants, encoded)
            .await?;
        store
            .put_file_range(
                Self::l2_region_key(&path),
                L2Class::Invariants,
                local_path,
                region_off,
                region_len,
            )
            .await?;
        self.put(path, control);
        Ok(true)
    }

    /// Read one Region-A subrange relative to the region start. DRAM is checked
    /// first; persistent L2 is range-verified without hydrating the full region.
    async fn get_region_range(&self, path: &str, relative_off: u64, len: u64) -> Option<Arc<[u8]>> {
        if let Some(region) = self.get(path).and_then(|entry| entry.region_bytes.clone()) {
            let start = usize::try_from(relative_off).ok()?;
            let len = usize::try_from(len).ok()?;
            let end = start.checked_add(len)?;
            return region.get(start..end).map(Arc::from);
        }
        let store = self.l2_store.as_ref()?;
        match store
            .get_range(&Self::l2_region_key(path), relative_off, len)
            .await
        {
            Ok(Some(bytes)) => {
                self.l2_hits
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                crate::observability::io_trace::record_l2s(1, 0);
                Some(bytes)
            }
            Ok(None) | Err(_) => {
                // TD-COMPACT-2b step 3: the legacy key missed. Fall back to
                // the policy's region key (pinned, survives eviction).
                let policy_key = proximadb_cache::region_key("index", path);
                match store.get_range(&policy_key, relative_off, len).await {
                    Ok(Some(bytes)) => {
                        self.l2_hits
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        crate::observability::io_trace::record_l2s(1, 0);
                        Some(bytes)
                    }
                    _ => {
                        self.l2_misses
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        crate::observability::io_trace::record_l2s(0, 1);
                        None
                    }
                }
            }
        }
    }

    pub fn l2_stats(&self) -> L2CacheStats {
        L2CacheStats {
            hits: self.l2_hits.load(std::sync::atomic::Ordering::Relaxed),
            misses: self.l2_misses.load(std::sync::atomic::Ordering::Relaxed),
            resident_bytes: self
                .l2_store
                .as_ref()
                .map_or(0, |l2| l2.resident_bytes_for(L2Class::Invariants)),
        }
    }

    fn shard_for(
        &self,
        path: &str,
    ) -> &std::sync::RwLock<std::collections::HashMap<String, CacheEntry>> {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        path.hash(&mut h);
        &self.shards[(h.finish() as usize) % self.shards.len()]
    }

    fn next_tick(&self) -> u64 {
        self.tick.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
    }

    /// Credit bytes back without underflow (saturating; relaxed — the budget
    /// check tolerates transient slack).
    fn sub_bytes(&self, n: usize) {
        use std::sync::atomic::Ordering;
        let _ = self
            .bytes_used
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
                Some(v.saturating_sub(n))
            });
    }

    /// TD-CACHE-2 S2b: internal key of the Region-A companion entry for
    /// `path` (`\u{1}` cannot occur in a segment path). Control bytes and the
    /// Region-A body are stored as SEPARATE entries so budget pressure can
    /// shed a 24 MB region while keeping the few-KB control plane that saves
    /// 3 GETs per cold query — per-class eviction without changing the read
    /// contract (`get` recomposes).
    fn region_entry_key(path: &str) -> String {
        format!("{path}\u{1}A")
    }

    /// On hit, return the cached invariants (recomposed from the control
    /// entry + optional Region-A companion) and stamp recency. Takes only
    /// shard READ locks (TD-CACHE-2 S2a).
    pub fn get(&self, path: &str) -> Option<Arc<SegmentInvariants>> {
        // One name per segment, whichever spelling a flush or LIST gave it.
        let path = &canonical_location(path);
        let Some(control) = self.get_entry(path) else {
            // Control anchor gone: a resident Region-A companion is an orphan
            // (nothing can recompose it) — self-heal by freeing its bytes.
            self.invalidate_entry(&Self::region_entry_key(path));
            return None;
        };
        if control.region_bytes.is_some() {
            return Some(control); // legacy merged entry (pre-split put)
        }
        match self.get_entry(&Self::region_entry_key(path)) {
            Some(region) if region.region_bytes.is_some() => Some(Arc::new(SegmentInvariants {
                header_bytes: control.header_bytes.clone(),
                region_bytes: region.region_bytes.clone(),
                footer_bytes: control.footer_bytes.clone(),
                a0_bytes: control.a0_bytes.clone(),
                rabitq_header_bytes: control.rabitq_header_bytes.clone(),
            })),
            _ => Some(control),
        }
    }

    fn get_entry(&self, path: &str) -> Option<Arc<SegmentInvariants>> {
        let shard = self.shard_for(path).read().ok()?;
        let entry = shard.get(path)?;
        entry
            .last_hit
            .store(self.next_tick(), std::sync::atomic::Ordering::Relaxed);
        Some(entry.inv.clone())
    }

    /// Resident bytes currently held (TD-METRICS-1 gauge source).
    pub fn bytes_used(&self) -> usize {
        self.bytes_used.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Insert; while over the byte budget, evict the entry with the lowest
    /// `evict_priority`, ties by least-recent touch (TD-CACHE-2 S1). Victim
    /// search takes per-shard READ locks to find the global (priority, recency)
    /// minimum, then confirms-and-removes under that shard's WRITE lock — no
    /// lock is held across shards, and a racing removal simply retries.
    pub fn put(&self, path: String, inv: Arc<SegmentInvariants>) {
        let path = canonical_location(&path);
        // TD-CACHE-2 S2b: split Region A into its own entry (tier
        // InvariantIndex) so eviction operates per class; the control entry
        // (tier SearchControl/InvariantMeta) keeps everything else.
        if let Some(region) = inv.region_bytes.clone() {
            let control = Arc::new(SegmentInvariants {
                header_bytes: inv.header_bytes.clone(),
                region_bytes: None,
                footer_bytes: inv.footer_bytes.clone(),
                a0_bytes: inv.a0_bytes.clone(),
                rabitq_header_bytes: inv.rabitq_header_bytes.clone(),
            });
            self.put_entry(
                Self::region_entry_key(&path),
                Arc::new(SegmentInvariants {
                    header_bytes: Vec::new(),
                    region_bytes: Some(region),
                    footer_bytes: Vec::new(),
                    a0_bytes: None,
                    rabitq_header_bytes: None,
                }),
            );
            self.put_entry(path, control);
        } else {
            self.put_entry(path, inv);
        }
    }

    fn put_entry(&self, path: String, inv: Arc<SegmentInvariants>) {
        use std::sync::atomic::Ordering;
        let entry_bytes = inv_bytes(&inv);
        // Replacing an existing path: credit the old entry's bytes back.
        if let Ok(mut shard) = self.shard_for(&path).write()
            && let Some(old) = shard.remove(&path)
        {
            self.sub_bytes(inv_bytes(&old.inv));
        }
        // Evict by (priority asc, last_hit asc) until the new entry fits.
        // Bounded retries guard against pathological races.
        let mut attempts = 0;
        while self.bytes_used().saturating_add(entry_bytes) > self.byte_budget && attempts < 64 {
            attempts += 1;
            // Phase 1: find the global minimum under per-shard read locks.
            let mut victim: Option<(u8, u64, usize, String)> = None;
            for (idx, shard) in self.shards.iter().enumerate() {
                if let Ok(guard) = shard.read() {
                    for (key, entry) in guard.iter() {
                        // S2b: zero-byte entries (e.g. an anchor whose bytes
                        // live in the companion) free nothing — skip them.
                        if inv_bytes(&entry.inv) == 0 {
                            continue;
                        }
                        let prio = entry_tier(&entry.inv).evict_priority();
                        let hit = entry.last_hit.load(Ordering::Relaxed);
                        if victim.as_ref().is_none_or(|v| (prio, hit) < (v.0, v.1)) {
                            victim = Some((prio, hit, idx, key.clone()));
                        }
                    }
                }
            }
            // Phase 2: confirm-and-remove under the victim shard's write lock.
            match victim {
                Some((_, _, idx, key)) => {
                    if let Ok(mut guard) = self.shards[idx].write()
                        && let Some(removed) = guard.remove(&key)
                    {
                        self.sub_bytes(inv_bytes(&removed.inv));
                    }
                    // Removed elsewhere in a race → loop re-checks the budget.
                }
                None => break, // cache empty; admit regardless (budget < entry)
            }
        }
        let tick = self.next_tick();
        if let Ok(mut shard) = self.shard_for(&path).write() {
            self.bytes_used.fetch_add(entry_bytes, Ordering::Relaxed);
            shard.insert(
                path,
                CacheEntry {
                    inv,
                    last_hit: std::sync::atomic::AtomicU64::new(tick),
                },
            );
        }
    }

    /// Remove a path from DRAM.
    ///
    /// Call [`Self::invalidate_all`] when the backing immutable segment has
    /// been retired and persistent entries must be removed as well.
    pub fn invalidate(&self, path: &str) {
        let path = &canonical_location(path);
        self.invalidate_entry(path);
        self.invalidate_entry(&Self::region_entry_key(path));
    }

    /// Remove both DRAM and persistent entries for a retired segment.
    ///
    /// A seed still being written is not seen here:
    /// [`PersistentByteStore::retire`], which every retirement calls, drops it.
    pub async fn invalidate_all(&self, path: &str) {
        self.invalidate(path);
        if let Some(store) = &self.l2_store {
            let control_key = Self::l2_control_key(path);
            let region_key = Self::l2_region_key(path);
            store
                .remove_where(|key| key == control_key || key == region_key)
                .await;
        }
    }

    /// Remove every invariant entry below a retired collection directory.
    ///
    /// The trailing separator prevents collection `12` from matching `123`.
    /// This is resource reclamation rather than row-level coherence: PAX
    /// segments are immutable, but a deleted collection must not retain dead
    /// DRAM/local-disk capacity until ordinary eviction.
    pub async fn invalidate_prefix_all(&self, path_prefix: &str) -> usize {
        let prefix = canonical_location(&format!("{}/", path_prefix.trim_end_matches('/')));
        let mut removed = 0;
        for shard in &self.shards {
            let Ok(mut entries) = shard.write() else {
                continue;
            };
            let victims: Vec<String> = entries
                .keys()
                .filter(|path| path.starts_with(&prefix))
                .cloned()
                .collect();
            for path in victims {
                if let Some(entry) = entries.remove(&path) {
                    self.sub_bytes(inv_bytes(&entry.inv));
                    removed += 1;
                }
            }
        }
        if let Some(store) = &self.l2_store {
            let control_prefix = format!("invariants/control/{prefix}");
            let region_prefix = format!("invariants/region-a/{prefix}");
            removed += store
                .remove_where(|key| {
                    key.starts_with(&control_prefix) || key.starts_with(&region_prefix)
                })
                .await;
        }
        removed
    }

    fn invalidate_entry(&self, key: &str) {
        if let Ok(mut shard) = self.shard_for(key).write()
            && let Some(removed) = shard.remove(key)
        {
            self.sub_bytes(inv_bytes(&removed.inv));
        }
    }
}

/// Install writer-retained PAX regions only after the caller has atomically
/// published `path`. A failed cache write never invalidates the committed
/// segment; the next query falls back to normal read-through.
pub async fn install_pax_cache_seed(
    path: &str,
    seed: proximadb_storage_common::pax_block::PaxCacheSeed,
    invariants: Option<&SegmentInvariantsCache>,
    survivor: Option<&SurvivorRangeCache>,
) {
    if let Some(cache) = invariants {
        cache
            .put_with_l2(
                path.to_string(),
                Arc::new(SegmentInvariants {
                    header_bytes: seed.header_bytes,
                    region_bytes: Some(seed.rabitq_bytes),
                    footer_bytes: seed.footer_bytes,
                    a0_bytes: seed.a0_bytes,
                    rabitq_header_bytes: Some(seed.rabitq_header_bytes),
                }),
            )
            .await;
    }
    if let (Some(cache), Some(sq8)) = (survivor, seed.sq8_bytes)
        && let Err(error) = cache.seed_parent_region(path, seed.sq8_off, sq8).await
    {
        tracing::warn!("post-publication SQ8 cache seed failed for {path}: {error}");
    }
}

fn read_local_segment_range(
    file: &mut std::fs::File,
    path: &Path,
    offset: u64,
    len: u64,
) -> anyhow::Result<Vec<u8>> {
    let len = usize::try_from(len)
        .map_err(|_| anyhow::anyhow!("local PAX range exceeds address space: {len}"))?;
    file.seek(SeekFrom::Start(offset)).map_err(|error| {
        anyhow::anyhow!("seek local PAX {} at {offset}: {error}", path.display())
    })?;
    let mut bytes = vec![0u8; len];
    file.read_exact(&mut bytes).map_err(|error| {
        anyhow::anyhow!(
            "read local PAX {} range {offset}+{}: {error}",
            path.display(),
            len
        )
    })?;
    Ok(bytes)
}

/// Promote immutable Region A/B bytes from a disk-backed writer's local PAX
/// after its final object-store path has been atomically published.
///
/// Large regions stream into persistent L2 in fixed-size chunks. Only the
/// header, A0, RaBitQ parameters, and footer are materialized, so enabling
/// cache-on-write does not undo local-spill compaction's memory bound.
pub async fn install_pax_cache_seed_from_local_file(
    published_path: &str,
    local_path: &Path,
    include_sq8: bool,
    invariants: Option<&SegmentInvariantsCache>,
    survivor: Option<&SurvivorRangeCache>,
) -> anyhow::Result<bool> {
    use proximadb_storage_common::segment_layout::{
        SEG_HEADER_PREFIX_LEN, SegmentFooterIndex, SegmentHeaderPrefix,
    };

    let mut file = std::fs::File::open(local_path)
        .map_err(|error| anyhow::anyhow!("open local PAX {}: {error}", local_path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|error| anyhow::anyhow!("stat local PAX {}: {error}", local_path.display()))?
        .len();
    let header_len = (SEG_HEADER_PREFIX_LEN as u64).min(file_len);
    let header_bytes = read_local_segment_range(&mut file, local_path, 0, header_len)?;
    let header = SegmentHeaderPrefix::parse(&header_bytes)
        .map_err(|error| anyhow::anyhow!("parse local PAX header: {error}"))?;
    let footer_bytes =
        read_local_segment_range(&mut file, local_path, header.footer_off, header.footer_len)?;
    let footer = SegmentFooterIndex::parse(&footer_bytes)
        .map_err(|error| anyhow::anyhow!("parse local PAX footer: {error}"))?;
    let a0_bytes = if header.a0_len > 0 {
        Some(Arc::from(read_local_segment_range(
            &mut file,
            local_path,
            header.a0_off,
            header.a0_len,
        )?))
    } else {
        None
    };
    let rabitq_header_len =
        u64::try_from(proximadb_block_format::region_header_len(footer.embed_dim))
            .map_err(|_| anyhow::anyhow!("RaBitQ header length exceeds u64"))?
            .min(header.rabitq_len);
    let rabitq_header_bytes = Arc::from(read_local_segment_range(
        &mut file,
        local_path,
        header.rabitq_off,
        rabitq_header_len,
    )?);
    let control = Arc::new(SegmentInvariants {
        header_bytes,
        region_bytes: None,
        footer_bytes,
        a0_bytes,
        rabitq_header_bytes: Some(rabitq_header_bytes),
    });

    let mut seeded = false;
    if let Some(cache) = invariants {
        seeded |= cache
            .seed_control_and_region_from_file(
                published_path.to_string(),
                control,
                local_path,
                header.rabitq_off,
                header.rabitq_len,
            )
            .await?;
    }
    if include_sq8 && let Some(cache) = survivor {
        seeded |= cache
            .seed_parent_region_from_file(
                published_path,
                header.sq8_off,
                header.sq8_len,
                local_path,
            )
            .await
            .map_err(|error| anyhow::anyhow!("seed local PAX SQ8 region: {error}"))?;
    }
    Ok(seeded)
}

/// TD-CACHE-1 S1: prefill a segment's CONTROL-plane invariants (header prefix,
/// footer index, A0 coarse directory) into the invariants cache WITHOUT
/// searching — the exact bytes the first query would otherwise fetch as 3
/// ranged GETs. Region A/B payloads are deliberately NOT prefetched (they
/// enrich lazily via the search path's cache merge), keeping warming cost to
/// a few KB per segment. Used by tier-gated boot warming and manifest replay;
/// never called speculatively for idle collections (co-design: warming is
/// demand-proven or contract-driven, not a boot sweep).
///
/// Best-effort: any error leaves the cache unchanged (first query pays the
/// legacy path). A non-coalesced/legacy segment (no `PXH1` prefix) is skipped.
/// Returns whether it fetched them, and the offset and length of the segment's
/// quantized vectors (Region B).
pub async fn prefetch_segment_invariants(
    fs: &dyn proximadb_storage_filesystem_types::FileSystem,
    path: &str,
    cache: &SegmentInvariantsCache,
) -> anyhow::Result<(bool, Option<(u64, u64)>)> {
    use proximadb_storage_common::segment_layout::SegmentHeaderPrefix;
    if let Some(known) = cache.get_or_promote(path).await.value() {
        return Ok((false, known.sq8_region())); // already warm, or on the local disk
    }
    let size = fs
        .object_size_resident(path)
        .await
        .map_err(|e| anyhow::anyhow!("prefetch stat {path}: {e}"))?;
    if size < (SEG_HEADER_PREFIX_LEN as u64 + SEGMENT_MAGIC.len() as u64) {
        return Ok((false, None));
    }
    let read_len = (SEG_HEADER_PREFIX_LEN as u64).min(size);
    let header_bytes = fs
        .read_range_resident(path, 0, read_len)
        .await
        .map_err(|e| anyhow::anyhow!("prefetch header {path}: {e}"))?;
    let Ok(header) = SegmentHeaderPrefix::parse(&header_bytes) else {
        return Ok((false, None)); // legacy/non-coalesced segment — nothing to warm
    };
    let footer_bytes = fs
        .read_range_resident(path, header.footer_off, header.footer_len)
        .await
        .map_err(|e| anyhow::anyhow!("prefetch footer {path}: {e}"))?;
    let a0_bytes = if header.a0_len > 0 {
        Some(Arc::from(
            fs.read_range_resident(path, header.a0_off, header.a0_len)
                .await
                .map_err(|e| anyhow::anyhow!("prefetch a0 {path}: {e}"))?
                .as_slice(),
        ))
    } else {
        None
    };
    cache
        .put_with_l2(
            path.to_string(),
            Arc::new(SegmentInvariants {
                header_bytes,
                region_bytes: None,
                footer_bytes,
                a0_bytes,
                rabitq_header_bytes: None,
            }),
        )
        .await;
    Ok((true, Some((header.sq8_off, header.sq8_len))))
}

/// ADR-062 / TD-RDSTRAT-6 **scan-then-rerank** over a coalesced-RaBitQ segment
/// on the engine's own filesystem — the ranged analogue of
/// [`rabitq_search_segment`] for the new layout:
///
/// 1. **Scan** the coalesced RaBitQ header region (one ranged GET, header-prefix
///    coalesced in) — `keep=100%`: rank ALL codes → approximate distance for
///    every vector (zero prune loss).
/// 2. **Select** the top-M survivors. M is the query's shortlist policy
///    ([`ShortlistPolicy::pool_for`]): a multiplier named on the request or the
///    collection, else the legacy formula `max(k·100, 1% of the rows, 1000)`.
/// 3. **Rerank** survivors: because the segment is cluster-ordered
///    (`cluster_order_pca_ivf`), survivors fall in few adjacent blocks → the
///    `ObjectRangeCoalescePolicy` plans merged/coalesced ranged GETs → fetch the
///    survivor blocks, decode the UNCHANGED SQ8 `EMBED_BASE` stripe, score.
/// 4. **Finalize** top-k.
///
/// Net: ~1 RaBitQ GET + 1 footer GET + a few coalesced survivor GETs — vs the
/// legacy per-block cascade's ~4-5 GETs × every selected block. Returns
/// `Ok(None)` when `path` is not a coalesced segment (the caller falls back to
/// the legacy in-block RaBitQ path); physical bytes/GETs are traced by the fs
/// layer's `read_range` calls.
///
/// ADR-065 cache-co-design: the read-type taxonomy. One enum drives BOTH (a) the
/// per-tier GET trace (billing/latency accounting) AND (b) the cache's per-tier
/// admission/eviction policy (`evict_priority`). Region A is the hottest, largest
/// read — a cache hit saves a full ~24 MB GET, so it gets the highest priority.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CacheTier {
    /// Region A (RaBitQ index scan): ~24 MB, re-read every query (hottest).
    InvariantIndex,
    /// Header / A0 / RaBitQ parameters: the mandatory ANN control prefix.
    SearchControl,
    /// Tail footer / block map / SQ8 parameters: tiny, always-useful.
    InvariantMeta,
    /// Selected Region-A IVF-cell code runs.
    ProbeIndex,
    /// Region B survivor SQ8 ranges: variable, query-dependent.
    SurvivorPayload,
    /// Region D OID ranges: variable, query-dependent.
    ResultPayload,
    /// Filtered Stage-F Region-D pass (`pax_filtered_row_allow`): header,
    /// footer and every candidate D block, per segment per filtered query.
    FilterRowAllow,
    /// Top-k record rehydration (`read_records_by_positions`): header, footer
    /// and the blocks holding the hits, when not served from the cache or
    /// the cascade's hand-off.
    Rehydrate,
    /// Exact final polish (ADR-104 D7, mode 3): the validity bytes and the
    /// exact rows of the top `c·k` merged candidates, per segment per query.
    Polish,
}

impl CacheTier {
    /// A short label for the trace output.
    pub fn label(self) -> &'static str {
        match self {
            Self::InvariantIndex => "IdxA",
            Self::SearchControl => "Ctl",
            Self::InvariantMeta => "Meta",
            Self::ProbeIndex => "ProbeA",
            Self::SurvivorPayload => "Surv",
            Self::ResultPayload => "OID",
            Self::FilterRowAllow => "FiltD",
            Self::Rehydrate => "Rehyd",
            Self::Polish => "Polsh",
        }
    }
    /// Eviction priority (lower = evict first under memory pressure). Region A is
    /// pinned (a hit saves the most); query-dependent ranges are evicted first.
    pub fn evict_priority(self) -> u8 {
        match self {
            Self::ProbeIndex
            | Self::SurvivorPayload
            | Self::FilterRowAllow
            | Self::Rehydrate
            | Self::Polish => 0,
            Self::ResultPayload => 1,
            Self::InvariantMeta => 2,
            Self::InvariantIndex | Self::SearchControl => 3,
        }
    }
}

/// ADR-065 co-design diagnostic: per-GET (tier, size) trace. `record_get` pushes
/// each read_range's tier + on-disk length when `PROXIMADB_TRACE_GETS` is set;
/// `drain_get_trace` returns + clears them so the eval prints the per-tier
/// distribution (GET count = same-region billing; sizes = latency). Zero cost off.
static GET_TRACE: std::sync::Mutex<Vec<(CacheTier, u64)>> = std::sync::Mutex::new(Vec::new());

fn record_get(tier: CacheTier, len: u64) {
    if let Ok(mut v) = GET_TRACE.lock() {
        v.push((tier, len));
    }
}

/// TD-RDSTRAT-13 C1: always-on per-tier physical-GET attribution — the
/// per-query io_trace counters plus the aggregate Prometheus surface — plus
/// the env-gated diagnostic `record_get` push when `trace_on`. One call per
/// physical ranged GET keeps the 1:1 recording invariant the wave code
/// documents (batch-time recording for waved ranges).
pub(crate) fn record_get_physical(path: &str, tier: CacheTier, len: u64, trace_on: bool) {
    if crate::storage::engines::sst::query_body::get(path).is_some() {
        return;
    }
    crate::observability::io_trace::record_tier_get(tier as usize, len);
    crate::storage::engines::sst::metrics::record_tier_get(tier as usize, len);
    if trace_on {
        record_get(tier, len);
    }
}

fn record_pax_region_read(path: &str, region_a: u64, region_b: u64) {
    if super::query_body::get(path).is_none() {
        crate::observability::io_trace::record_pax_region_bytes(region_a, region_b);
    }
}

/// Whether the env-gated per-GET diagnostic trace (`record_get`) is on.
pub(crate) fn get_trace_on() -> bool {
    std::env::var_os("PROXIMADB_TRACE_GETS").is_some()
        || std::env::var_os("PROXIMADB_TRACE_PAX_STAGES").is_some()
}

/// Drain the recorded per-GET (tier, size) pairs (empty when trace is off).
pub fn drain_get_trace() -> Vec<(CacheTier, u64)> {
    GET_TRACE
        .lock()
        .map(|mut v| std::mem::take(&mut *v))
        .unwrap_or_default()
}

/// TD-RDSTRAT-8 PR-B diagnostic: per-query coarse-probe counters
/// `(cells_total, cells_probed, probed_rows, fetch_rounds)`. The probe path
/// pushes them when `PROXIMADB_TRACE_GETS` is set; the eval/recall harness drains
/// them to prove `cells_probed << cells_total` and the GET/byte reduction. Zero
/// cost off. (Promoting these into the durable Prometheus io_trace surface —
/// `ivf_cells_total/probed`, `probed_rows`, `fetch_rounds`,
/// `whole_region_fallback` — is a tracked follow-up.)
static PROBE_TRACE: std::sync::Mutex<Vec<(u64, u64, u64, u64)>> = std::sync::Mutex::new(Vec::new());

fn record_probe_trace(cells_total: u64, cells_probed: u64, probed_rows: u64, fetch_rounds: u64) {
    if let Ok(mut v) = PROBE_TRACE.lock() {
        v.push((cells_total, cells_probed, probed_rows, fetch_rounds));
    }
}

/// Record a coarse-probe outcome to BOTH durable surfaces (TD-RDSTRAT-8):
/// the per-query io_trace → warehouse `VectorAnnPayload` (per-tenant, durable)
/// and the aggregate Prometheus operator view. Call whenever the probe engages
/// or armed-but-missed falls back to the whole region scan.
fn record_ivf_probe_durable(
    cells_total: u64,
    cells_probed: u64,
    probed_rows: u64,
    fetch_rounds: u64,
    whole_region_fallback: bool,
) {
    crate::observability::io_trace::record_ivf_coarse_probe(
        cells_total,
        cells_probed,
        probed_rows,
        fetch_rounds,
        whole_region_fallback,
    );
    crate::storage::engines::sst::metrics::record_ivf_coarse_probe(
        cells_total,
        cells_probed,
        probed_rows,
        fetch_rounds,
        whole_region_fallback,
    );
}

/// Drain the recorded coarse-probe counters (empty when trace off / no probe).
pub fn drain_probe_trace() -> Vec<(u64, u64, u64, u64)> {
    PROBE_TRACE
        .lock()
        .map(|mut v| std::mem::take(&mut *v))
        .unwrap_or_default()
}

// ── Coarse-probe (IVF) settings: TOML (`SstConfig.coarse_probe`) → OnceLock ──
// The env-only free fns below consult this static as the FALLBACK default; env
// vars still win (read at call time). Initialized once at SstEngine boot from
// the parsed TOML (src/storage/engines/sst/core.rs), mirroring
// SHARED_INVARIANTS_CACHE. COGS arc: IVF is the master cost lever (~4× per-tenant
// COGS cut vs full-scan, recall ~0.98).

/// Resolved coarse-probe settings (TOML-derived; env overrides applied at call
/// sites, not here). Defaults replicate `CoarseProbeConfig::default()`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoarseProbeSettings {
    pub enable_read_probe: bool,
    pub enable_write_train: bool,
    pub nprobe_multiplier: f32,
    pub nprobe_min: usize,
    pub nprobe_max: usize,
    /// TD-IVF-3 write-side floor on the coarse-PCA projection width; 0 = legacy
    /// formula. Read by `block_cluster::ivf_ncomp_floor()`.
    pub ncomp_floor: usize,
    /// TD-RDSTRAT-14: the resolved probe policy (algorithm + budgets). The
    /// numeric fields above are the policy's root-form params — kept flat
    /// because they predate it; `settings_policy` folds them.
    pub probe_algorithm: proximadb_storage_common::probe_policy::ProbeAlgorithm,
    pub probe_base_bytes: u64,
    pub probe_cap_bytes: u64,
    pub probe_target_recall: f64,
}

// TD-COMPACT-9: overwritable, NOT first-wins. Every production `SstEngine::new()`
// (shared_services.rs, factory.rs, legacy.rs) is built with `SstConfig::default()`
// (coarse_probe = None), so an OnceLock first-wins seeded the DEFAULT and the
// real `[storage.sst_config.coarse_probe]` TOML was silently ignored (measured:
// nprobe_multiplier=1.5 had no effect while env nprobe DID). An RwLock lets a
// REAL (Some) config — set authoritatively from the loaded server Config in
// `ProximaDB::start` — override the default regardless of construction order.
static SHARED_COARSE_PROBE: std::sync::RwLock<Option<CoarseProbeSettings>> =
    std::sync::RwLock::new(None);

/// Seed the coarse-probe settings. A real (`Some`) config ALWAYS wins (the
/// authoritative call from server startup); a `None` call (a default-config
/// `SstEngine::new()`) only fills the default if nothing real was set yet.
/// Poison-safe (no-panic mandate #4).
pub fn init_coarse_probe_settings(cfg: Option<&crate::core::config::CoarseProbeConfig>) {
    // Install the settings FIRST, then drop the derived policy cache.
    // Clearing first opened a window where a query resolved and cached a
    // policy from the OLD settings; because the repopulate used
    // `get_or_insert` (first writer wins), that stale entry then survived
    // the authoritative `Some(cfg)` write for the whole process — exactly
    // the TD-COMPACT-9 "TOML silently dead" failure this RwLock replaced an
    // OnceLock to fix.
    // Bump the generation (invalidating the resolved-policy memo) only when
    // the stored settings actually CHANGE. Every `SstEngine::new()` calls
    // this with `None` to fill the default if unset, so an unconditional bump
    // meant a server building one engine per collection re-ran the env scan —
    // and re-emitted any WARN for a junk PROXIMADB_PAX_READ_PROBE_* value —
    // on the next probe query after every construction, defeating the memo
    // the cache exists for (#2419 review round 23).
    let mut changed = false;
    if let Ok(mut g) = SHARED_COARSE_PROBE.write() {
        match cfg {
            Some(c) => {
                let next: CoarseProbeSettings = c.clone().into();
                changed = g.as_ref() != Some(&next);
                *g = Some(next);
            }
            None => {
                if g.is_none() {
                    *g = Some(CoarseProbeSettings::default());
                    changed = true;
                }
            }
        }
    }
    if !changed {
        return;
    }
    COARSE_PROBE_GENERATION.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    if let Ok(mut cached) = RESOLVED_PROBE_POLICY.write() {
        *cached = None;
    }
}

impl Default for CoarseProbeSettings {
    fn default() -> Self {
        crate::core::config::CoarseProbeConfig::default().into()
    }
}

/// Clamp a probe MiB knob to the budget bound, LOUDLY: the loader aborts
/// boot on an over-bound value, so silently clamping here gave a non-loader
/// (embedded/programmatic) config a third behaviour — and a mislabelled
/// experiment arm (#2419 review round 18).
fn bounded_probe_mb(name: &str, mb: u64, max_mb: u64, reads_budget: bool) -> u64 {
    if mb > max_mb && reads_budget {
        // Only warned when the chosen algorithm actually READS the knob:
        // `CoarseProbeConfig::validate` bounds base/cap inside its
        // `byte_budget` branch (rejecting them under sqrt would fail a boot
        // over a knob that form never reads), so warning unconditionally
        // told operators the loader refuses a value it had just accepted
        // (#2419 review round 22).
        tracing::warn!(
            knob = name,
            value_mb = mb,
            max_mb,
            "coarse_probe.{name} exceeds the probe budget bound; clamping — the loader refuses this at boot under byte_budget, so fix the construction site"
        );
    }
    mb.min(max_mb)
}

impl From<crate::core::config::CoarseProbeConfig> for CoarseProbeSettings {
    fn from(c: crate::core::config::CoarseProbeConfig) -> Self {
        let max_mb = proximadb_storage_common::probe_policy::MAX_PROBE_BUDGET_MB as u64;
        let reads_budget =
            proximadb_storage_common::probe_policy::ProbeAlgorithm::parse(&c.algorithm)
                == Some(proximadb_storage_common::probe_policy::ProbeAlgorithm::ByteBudget);
        Self {
            enable_read_probe: c.enable_read_probe,
            enable_write_train: c.enable_write_train,
            nprobe_multiplier: c.nprobe_multiplier,
            nprobe_min: c.nprobe_min,
            nprobe_max: c.nprobe_max,
            ncomp_floor: c.ncomp_floor,
            probe_algorithm: proximadb_storage_common::probe_policy::ProbeAlgorithm::parse(
                &c.algorithm,
            )
            .unwrap_or_else(|| {
                // The loader aborts on an unknown name; this is the
                // non-loader path (programmatic/embedded/test
                // construction). Loud, never silent: a silently
                // ignored algorithm would invalidate the ladder
                // experiment this dial exists for.
                tracing::warn!(
                    algorithm = %c.algorithm,
                    "coarse_probe.algorithm is not a known probe \
                     algorithm (sqrt/cbrt/fourth_root/log/fixed/\
                     byte_budget/calibrated); falling back to sqrt — fix the \
                     construction site"
                );
                Default::default()
            }),
            // Bounded like the property path: an unbounded MiB->bytes
            // multiply overflows (mandate #4 forbids the debug panic). A
            // value OVER the bound is LOUD here: the loader aborts boot on
            // it, so silently clamping gave a non-loader (embedded/
            // programmatic) config a third behavior — and a mislabelled
            // experiment arm (#2419 review round 18).
            probe_base_bytes: bounded_probe_mb("base_mb", c.base_mb, max_mb, reads_budget)
                .saturating_mul(1024 * 1024),
            probe_cap_bytes: bounded_probe_mb("cap_mb", c.cap_mb, max_mb, reads_budget)
                .saturating_mul(1024 * 1024),
            probe_target_recall: c.target_recall,
        }
    }
}

pub(crate) fn coarse_probe_settings() -> CoarseProbeSettings {
    SHARED_COARSE_PROBE
        .read()
        .ok()
        .and_then(|g| *g)
        .unwrap_or_default()
}

/// TD-RDSTRAT-14: the RESOLVED policy, cached beside the settings — env
/// scans are not free and this sits on the per-query probe path. Cleared
/// when settings re-seed so a test/authority rewrite re-resolves.
static RESOLVED_PROBE_POLICY: std::sync::RwLock<
    Option<(u64, proximadb_storage_common::probe_policy::ProbePolicy)>,
> = std::sync::RwLock::new(None);

/// Bumped every time the coarse-probe settings are installed. The resolved
/// policy is cached WITH the generation it was derived from, so a resolver
/// that was in flight across a re-seed cannot store its stale value back
/// (last-write-wins alone allowed exactly that).
static COARSE_PROBE_GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn warn_junk_env(name: &str, value: &str, expected: &str) {
    tracing::warn!(
        env = name,
        value,
        expected,
        "PROXIMADB_PAX_READ_PROBE_* override is unparseable and is being IGNORED — \
         a typo here silently runs the wrong experiment arm"
    );
}

/// Bounded like the property and TOML paths: dev/test build with
/// overflow-checks, so an unbounded MiB->bytes multiply would abort the
/// query path (mandate #4); in release it wraps, and `mb = 2^44` would
/// yield `cap_bytes = 0`, which resolution honours as the "no cap"
/// sentinel — silently removing the cap a typo meant to set.
const MAX_PROBE_MB: u64 = proximadb_storage_common::probe_policy::MAX_PROBE_BUDGET_MB as u64;

/// The env layer of the chain (env > TOML > code — the same precedence
/// every other probe knob has), expressed as a [`ServerProbePolicy`] so
/// resolution goes through the ONE exported path
/// (`resolve_probe_policy`): no parallel hand-rolled resolver can drift.
/// NOTE on timing: unlike the other probe env knobs (which are read per
/// call), `PROXIMADB_PAX_READ_PROBE_*` is folded into the resolved policy
/// and memoized per settings generation — so an in-process change after the
/// first probe query is not picked up until the settings are re-seeded.
/// That matches how the bench harness uses them (set once, per spawned
/// server) and keeps the env scan off the per-query path.
fn env_probe_layer() -> proximadb_storage_common::probe_policy::ServerProbePolicy {
    let mut server = proximadb_storage_common::probe_policy::ServerProbePolicy::default();
    if let Ok(name) = std::env::var("PROXIMADB_PAX_READ_PROBE_ALGORITHM") {
        match proximadb_storage_common::probe_policy::ProbeAlgorithm::parse(&name) {
            // Experimental algorithms need the explicit gate; without it the
            // override is ignored (warned), like any other refused env value.
            Some(algorithm) if algorithm.is_experimental() && !probe_experimental_enabled() => {
                warn_junk_env(
                    "PROXIMADB_PAX_READ_PROBE_ALGORITHM",
                    &name,
                    "sqrt (other algorithms are experimental: set PROXIMADB_PAX_READ_PROBE_EXPERIMENTAL=1)",
                )
            }
            Some(algorithm) => server.algorithm = Some(algorithm.as_str().to_string()),
            None => warn_junk_env(
                "PROXIMADB_PAX_READ_PROBE_ALGORITHM",
                &name,
                "sqrt|cbrt|fourth_root|log|fixed|byte_budget|calibrated",
            ),
        }
    }
    if let Ok(base) = std::env::var("PROXIMADB_PAX_READ_PROBE_BASE_MB") {
        match base.trim().parse::<u64>() {
            Ok(mb) if mb > 0 && mb <= MAX_PROBE_MB => {
                server.base_bytes = Some(mb.saturating_mul(1024 * 1024))
            }
            _ => warn_junk_env(
                "PROXIMADB_PAX_READ_PROBE_BASE_MB",
                &base,
                "a positive integer of at most 1048576 (MiB)",
            ),
        }
    }
    if let Ok(cap) = std::env::var("PROXIMADB_PAX_READ_PROBE_CAP_MB") {
        match cap.trim().parse::<u64>() {
            // 0 is the documented "no cap" sentinel on the TOML field this
            // mirrors; warning-and-ignoring it meant the env could not
            // express it and the arm silently ran capped at the default.
            Ok(0) => server.cap_bytes = Some(0),
            Ok(mb) if mb <= MAX_PROBE_MB => server.cap_bytes = Some(mb.saturating_mul(1024 * 1024)),
            _ => warn_junk_env(
                "PROXIMADB_PAX_READ_PROBE_CAP_MB",
                &cap,
                "an integer of at most 1048576 (MiB); 0 = no cap",
            ),
        }
    }
    if let Ok(target) = std::env::var("PROXIMADB_PAX_READ_PROBE_TARGET_RECALL") {
        match target.trim().parse::<f64>() {
            Ok(target)
                if proximadb_storage_common::probe_policy::TARGET_RECALL_RANGE
                    .contains(&target) =>
            {
                server.target_recall = Some(target)
            }
            _ => warn_junk_env(
                "PROXIMADB_PAX_READ_PROBE_TARGET_RECALL",
                &target,
                "a number from 0.5 to 0.99",
            ),
        }
    }
    server
}

/// Whether the experimental probe algorithms are admitted
/// (`PROXIMADB_PAX_READ_PROBE_EXPERIMENTAL=1`; see
/// `proximadb_storage_common::probe_policy::PROBE_EXPERIMENTAL_ENV`).
pub(crate) fn probe_experimental_enabled() -> bool {
    proximadb_storage_common::probe_policy::experimental_algorithms_enabled()
}

/// Fold the flat settings (the historical root-form params) into the
/// TD-RDSTRAT-14 probe policy. All probe-band formulas live in
/// `proximadb-storage-common::probe_policy` — tuned in ONE place.
fn settings_policy(s: &CoarseProbeSettings) -> proximadb_storage_common::probe_policy::ProbePolicy {
    // The TOML settings become the server layer's BASE; the env layer sits
    // above it; the code default below. Properties/tags are empty until
    // the collection-level carrier lands (TD-RDSTRAT-14 §Deferred).
    // The experimental gate is enforced HERE, where the policy is built, not
    // only at ConfigLoader: an embedded binding, a programmatic
    // `ProximaDB::start` or a test builds its Config without the loader, so
    // a boot-time-only check let an ungated algorithm through (#2419 review
    // round 11). Same treatment as the env layer: warn and keep sqrt.
    let algorithm = if s.probe_algorithm.is_experimental() && !probe_experimental_enabled() {
        tracing::warn!(
            algorithm = s.probe_algorithm.as_str(),
            "TD-RDSTRAT-14: experimental probe algorithm configured without PROXIMADB_PAX_READ_PROBE_EXPERIMENTAL=1; using sqrt"
        );
        proximadb_storage_common::probe_policy::ProbeAlgorithm::Sqrt
    } else {
        s.probe_algorithm
    };
    let mut server = proximadb_storage_common::probe_policy::ServerProbePolicy {
        algorithm: Some(algorithm.as_str().to_string()),
        // Negative = 0 ("floor only"), its historical behaviour; the server
        // layer drops negatives, which would otherwise silently swap in the
        // 2.0 default instead (#2419 review round 9). A NON-FINITE multiplier
        // is refused at boot; a Config built without the loader reaches here,
        // and the server layer drops it to the 2.0 default — so say so
        // instead of silently probing approximately where `inf` used to mean
        // every cell (#2419 review round 12).
        // NaN and inf took different paths here (NaN.max(0.0) is 0 = floor
        // only; inf survived to be dropped downstream = 2.0). Both now take
        // ONE: unusable -> warn -> the default (#2419 review round 13).
        multiplier: {
            // Finiteness is judged BEFORE the negative clamp: `.max(0.0)`
            // turned -inf into 0 ("floor only") without a warning while +inf
            // warned and used the default (#2419 review round 15). Only a
            // FINITE negative keeps its historical floor-only meaning.
            let raw = s.nprobe_multiplier as f64;
            let m = raw.max(0.0);
            if raw.is_finite() && proximadb_storage_common::probe_policy::is_valid_multiplier(m) {
                Some(m)
            } else {
                tracing::warn!(
                    nprobe_multiplier = s.nprobe_multiplier,
                    "TD-RDSTRAT-14: unusable nprobe_multiplier (non-finite or above the bound); using the default. Use an exact search mode for exhaustive probing"
                );
                None
            }
        },
        min_cells: Some(s.nprobe_min),
        max_cells: Some(s.nprobe_max),
        base_bytes: Some(s.probe_base_bytes),
        cap_bytes: Some(s.probe_cap_bytes),
        target_recall: Some(s.probe_target_recall),
    };
    let env = env_probe_layer();
    if env.algorithm.is_some() {
        server.algorithm = env.algorithm;
    }
    if env.base_bytes.is_some() {
        server.base_bytes = env.base_bytes;
    }
    if env.cap_bytes.is_some() {
        server.cap_bytes = env.cap_bytes;
    }
    if env.target_recall.is_some() {
        server.target_recall = env.target_recall;
    }
    proximadb_storage_common::probe_policy::resolve_probe_policy(
        &std::collections::HashMap::new(),
        &[],
        &server,
    )
}

fn cached_probe_policy() -> proximadb_storage_common::probe_policy::ProbePolicy {
    let generation = COARSE_PROBE_GENERATION.load(std::sync::atomic::Ordering::Acquire);
    // Poison-safe (mandate #4): a panic elsewhere while the lock was held
    // must not disable the cache forever — that re-ran settings_policy (env
    // reads + WARNs) on EVERY probe query. Recover the guard; the cached
    // value is still a valid (generation, policy) pair.
    if let g = RESOLVED_PROBE_POLICY
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        && let Some((cached_generation, policy)) = g.as_ref()
        && *cached_generation == generation
    {
        return policy.clone();
    }
    let resolved = settings_policy(&coarse_probe_settings());
    {
        // Poison-safe (see the read above); `into_inner` always yields a
        // guard, so no `if let`.
        let mut g = RESOLVED_PROBE_POLICY
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // Store ONLY if the settings have not been re-seeded since we read
        // them. Without this check a resolver that started before a re-seed
        // could write back a policy derived from the old settings and pin
        // it for the rest of the process — the TD-COMPACT-9 failure mode
        // through a narrower window.
        if COARSE_PROBE_GENERATION.load(std::sync::atomic::Ordering::Acquire) == generation {
            *g = Some((generation, resolved.clone()));
        }
    }
    resolved
}

/// Whether compaction measures each output's probe calibration (TD-RDSTRAT-15):
/// when the policy reads one.
pub(crate) fn probe_calibration_requested() -> bool {
    cached_probe_policy().algorithm
        == proximadb_storage_common::probe_policy::ProbeAlgorithm::Calibrated
}

/// Policy nprobe (TD-RDSTRAT-14): the resolved plan's cell count for a pool of
/// `cells` candidates. The default (`sqrt`) is byte-for-byte the historical
/// `ceil(sqrt(k_c) × multiplier)` clamped `[min, max]` then to the pool (the
/// module's regression test pins equality across k_c 1..4096). Callers with
/// corpus/rowgroup/cell-byte context at hand pass them so non-root forms
/// (`byte_budget`) scale correctly; root forms ignore them.
/// Test-only since round 20: every production caller reads the policy once
/// and calls [`geometric_nprobe_with`] (a second cached read could straddle
/// a settings re-seed). The wrapper remains for the `#[cfg(test)]` shim.
#[cfg(test)]
fn geometric_nprobe(
    k_c: usize,
    corpus_rows: u64,
    rowgroup_bytes: u64,
    avg_cell_bytes: u64,
) -> usize {
    geometric_nprobe_with(
        &cached_probe_policy(),
        k_c,
        corpus_rows,
        rowgroup_bytes,
        avg_cell_bytes,
    )
}

/// [`geometric_nprobe`] with the policy as an INPUT, so a caller that has
/// already read it (and branched on the algorithm) cannot be split across a
/// re-seed.
fn geometric_nprobe_with(
    policy: &proximadb_storage_common::probe_policy::ProbePolicy,
    k_c: usize,
    corpus_rows: u64,
    rowgroup_bytes: u64,
    avg_cell_bytes: u64,
) -> usize {
    let plan = proximadb_storage_common::probe_policy::resolve_probe_plan(
        policy,
        k_c,
        corpus_rows,
        rowgroup_bytes,
        avg_cell_bytes,
    );
    plan.cells
}

/// Root-form compatibility shim: the historical two-argument call. Root forms
/// are corpus/geometry-invariant, so the extra inputs are neutral defaults.
#[cfg(test)]
fn geometric_nprobe_root(k_c: usize) -> usize {
    geometric_nprobe(k_c, 0, 4 * 1024 * 1024, 0)
}

/// TD-RDSTRAT-8 PR-B gate: engage the Region-A0 coarse probe on v3 segments.
/// Default **ON** since 2026-07-26 — the flip precondition was met by the
/// nprobe sweep (fixed-slice recall@10 0.9860–0.9870 ≥ the 0.984 ratchet at
/// the default nprobe, with 81 GETs / 92 ms vs 108 GETs / 144 ms unprobed:
/// strictly better on every axis; ledger claim `nprobe_sweep_trained_1m`).
/// Precedence: env kill-switch (`PROXIMADB_PAX_READ_COARSE_PROBE=0|off|false|no`)
/// → else TOML `[storage.sst_config.coarse_probe] enable_read_probe`.
/// Mixed-safe: v1 / A0-less segments never probe regardless.
/// (Retired alias name: `PROXIMADB_IVF2_PROBE` — TD-ENVGATE-1.)
pub fn coarse_probe_enabled() -> bool {
    match std::env::var("PROXIMADB_PAX_READ_COARSE_PROBE") {
        // Env set: ON unless it's an explicit kill-switch value.
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        ),
        // Env unset: fall back to the TOML/config default.
        Err(_) => coarse_probe_settings().enable_read_probe,
    }
}

/// Number of coarse cells to probe. Precedence: env
/// `PROXIMADB_PAX_READ_COARSE_NPROBE` (explicit) → else the geometric default
/// `ceil(sqrt(k_c) × multiplier)` from the TOML config
/// (`[storage.sst_config.coarse_probe] nprobe_multiplier/min/max`), clamped to
/// `k_c`. `>= k_c` is exact mode (every cell).
/// TD-RDSTRAT-14: per-segment nprobe with the probe context the policy
/// needs (`path` → the rowgroup/IOPS geometry; the parsed directory →
/// corpus rows and mean cell bytes). Env override precedence unchanged.
fn coarse_probe_nprobe(
    k_c: usize,
    k: usize,
    path: &str,
    dir: &proximadb_storage_common::coarse_directory::CoarseDirectory,
    filtered: bool,
) -> usize {
    std::env::var("PROXIMADB_PAX_READ_COARSE_NPROBE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|n| *n > 0)
        .unwrap_or_else(|| {
            // The corpus/geometry inputs cost an O(k_c) scan, an O(k_c) mean
            // and an IopsBudget registry+env lookup per segment — and are
            // read ONLY by byte_budget (sqrt/cbrt/log/fixed are cell-count
            // functions; the parity is pinned by test). Gather them lazily,
            // inside the closure, and only for byte_budget, so the DEFAULT
            // sqrt path pays none of it (#2419 review round 17; was F2).
            //
            // The policy is read ONCE and threaded through: reading it again
            // inside geometric_nprobe let a settings re-seed between the two
            // reads plan byte_budget with the zeroed fallback geometry — a
            // full-pool probe for one query (#2419 review round 18).
            let policy = cached_probe_policy();
            if policy.algorithm
                == proximadb_storage_common::probe_policy::ProbeAlgorithm::Calibrated
            {
                let calibration = dir.model.calibration.as_ref();
                return policy.calibrated_cells(calibration, k, k_c, filtered);
            }
            if policy.algorithm
                != proximadb_storage_common::probe_policy::ProbeAlgorithm::ByteBudget
            {
                return geometric_nprobe_with(&policy, k_c, 0, 0, 0);
            }
            let corpus_rows = dir.cells.iter().map(|c| c.row_end).max().unwrap_or(0);
            // Average over NON-EMPTY cells only: the probe never reads a
            // zero-length cell, so including them biased the mean low and
            // made a band under-read its budget (10 empty of 30 cells turned
            // an 8 MiB band into ~11 MiB of actual reads).
            let avg_cell_bytes = {
                let mut bytes = 0u64;
                let mut count = 0u64;
                for cell in &dir.cells {
                    if cell.a_len > 0 {
                        // saturating (mandate #4): file-derived a_len
                        // (#2419 review round 19).
                        bytes = bytes.saturating_add(cell.a_len);
                        count += 1;
                    }
                }
                bytes.checked_div(count).unwrap_or(0)
            };
            let rowgroup_bytes = proximadb_storage_common::iops_budget::IopsBudget::for_path(path)
                .target_block_bytes();
            geometric_nprobe_with(&policy, k_c, corpus_rows, rowgroup_bytes, avg_cell_bytes)
        })
        .min(k_c.max(1))
}

/// TD-PAXDIR-1 D2: cell count for a query planned on the collection-global
/// centroid directory. Precedence: env
/// `PROXIMADB_PAX_READ_CENTROID_DIRECTORY_NPROBE` → else the same geometric
/// default as the per-segment probe, applied to the **total** usable cells
/// (`ceil(sqrt(cells) × multiplier)`), so S segments of k cells probe about
/// `2·sqrt(S·k)` cells instead of `S · 2·sqrt(k)`. Under `calibrated` a segment
/// with a calibration reads its own count, within the configured floor and
/// ceiling, and the default applies to the cells of the others.
pub(crate) fn centroid_directory_nprobe_for(
    first_url: &str,
    usable: &proximadb_storage_common::centroid_directory::UsableCells<'_>,
    k: usize,
) -> proximadb_storage_common::centroid_directory::CellCount {
    let total = std::env::var("PROXIMADB_PAX_READ_CENTROID_DIRECTORY_NPROBE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|n| *n > 0);
    // Policy read ONCE; the rowgroup budget (registry + env scan) is
    // resolved ONLY for byte_budget — every other algorithm ignores
    // it, and this runs per directory-planned query (#2419 review
    // round 19; same rule as the per-segment path).
    let policy = cached_probe_policy();
    let by_rule = |usable: &proximadb_storage_common::centroid_directory::UsableCells<'_>| {
        let rowgroup_bytes = if policy.algorithm
            == proximadb_storage_common::probe_policy::ProbeAlgorithm::ByteBudget
        {
            proximadb_storage_common::iops_budget::IopsBudget::for_path(first_url)
                .target_block_bytes()
        } else {
            0
        };
        geometric_nprobe_with(
            &policy,
            usable.cells,
            usable.rows,
            rowgroup_bytes,
            usable.avg_group_bytes,
        )
        .min(usable.cells.max(1))
    };
    match total {
        Some(total) => total.min(usable.cells.max(1)).into(),
        None if policy.algorithm
            == proximadb_storage_common::probe_policy::ProbeAlgorithm::Calibrated =>
        {
            usable.calibrated(
                // Filtered queries are planned per segment, never here.
                |calibration, cells| policy.calibrated_cells(Some(calibration), k, cells, false),
                by_rule,
            )
        }
        None => by_rule(usable).into(),
    }
}

tokio::task_local! {
    /// TD-PAXDIR-1 D2: the collection-global centroid directory's choice for
    /// the segment this task is scanning — the Region A0 cells it selected
    /// and (D6) its decode key. Set by the collection fan-out around one
    /// segment's scan; the coarse probe uses the cells in place of its own
    /// per-segment nprobe ranking.
    static DIRECTORY_CHOICE: Arc<DirectoryChoice>;
}

/// Run `scan` with the directory's choice for its segment (or, with `None`,
/// unchanged). The probe runs inline in the scanning task, so the scope
/// reaches it without widening the cascade's signatures.
pub(crate) async fn scope_directory_cells<F: std::future::Future>(
    choice: Option<Arc<DirectoryChoice>>,
    scan: F,
) -> F::Output {
    match choice {
        Some(choice) => DIRECTORY_CHOICE.scope(choice, scan).await,
        None => scan.await,
    }
}

tokio::task_local! {
    /// O1: set by a caller that resolves OIDs itself, after merging every
    /// segment's candidates (see [`scope_deferred_topk_oids`]).
    static DEFER_TOPK_OIDS: ();
}

/// O1: run a segment cascade that stops after the Region-B rerank. Its
/// [`CascadeHit`]s carry the position and distance of each top-k row and an
/// EMPTY `oid`; the caller merges candidates across segments first and then
/// rehydrates only the global winners, whose records carry the OID. Region D
/// is not read at all here.
pub(crate) async fn scope_deferred_topk_oids<F: std::future::Future>(scan: F) -> F::Output {
    DEFER_TOPK_OIDS.scope((), scan).await
}

fn deferring_topk_oids() -> bool {
    DEFER_TOPK_OIDS.try_with(|_| ()).is_ok()
}

/// PR-D L4: per-cascade stash of the top-k blocks the Region-D OID resolve
/// fetched whole, handed to the same cascade's rehydration — so every query
/// (not only directory-planned ones, and filtered ones too) pays ONE Region-D
/// block wave for its top-k instead of an OID wave plus a rehydrate wave of
/// the same blocks. Scoped by [`scope_topk_stash`] around one segment's
/// cascade + rehydrate; bounded by the hand-off arm's 8 × IOP byte cap.
#[derive(Debug, Default)]
pub(crate) struct TopkBlockStash {
    blocks: std::sync::Mutex<std::collections::HashMap<u64, Arc<[u8]>>>,
}

tokio::task_local! {
    static TOPK_STASH: Arc<TopkBlockStash>;
}

tokio::task_local! {
    /// Rows a deferred cascade returns per segment, as a multiple of `k`: 1,
    /// or the polish factor `c` when the query's best `c·k` rows are re-scored
    /// from the exact tier after the merge (ADR-104 D7, mode 3).
    static RERANK_RETURN_FACTOR: u32;
}

/// Run one segment scan with its deferred cascade returning `factor·k` rows.
pub(crate) async fn scope_rerank_return_factor<F: std::future::Future>(
    factor: u32,
    scan: F,
) -> F::Output {
    RERANK_RETURN_FACTOR.scope(factor, scan).await
}

/// The multiple of `k` a deferred cascade returns; 1 outside a polish.
fn rerank_return_factor() -> u32 {
    RERANK_RETURN_FACTOR.try_with(|factor| *factor).unwrap_or(1)
}

/// Run one segment's cascade + rehydrate with a fresh [`TopkBlockStash`], its
/// deferred cascade returning `return_factor·k` rows.
pub(crate) async fn scope_topk_stash<F: std::future::Future>(
    return_factor: u32,
    scan: F,
) -> F::Output {
    let scan = TOPK_STASH.scope(Arc::new(TopkBlockStash::default()), scan);
    scope_rerank_return_factor(return_factor, scan).await
}

/// Where the cascade hands top-k blocks to its rehydration: the directory
/// choice when the scan is directory-planned (TD-PAXDIR-1 D6, unchanged),
/// else the per-cascade stash (PR-D L4), else nowhere.
enum TopkHandoff {
    Directory(Arc<DirectoryChoice>),
    Stash(Arc<TopkBlockStash>),
}

impl TopkHandoff {
    fn current() -> Option<Self> {
        DIRECTORY_CHOICE
            .try_with(Arc::clone)
            .ok()
            .map(Self::Directory)
            .or_else(|| TOPK_STASH.try_with(Arc::clone).ok().map(Self::Stash))
    }

    fn stash(&self, offset: u64, bytes: Arc<[u8]>) {
        match self {
            Self::Directory(choice) => choice.stash_block(offset, bytes),
            Self::Stash(stash) => {
                stash
                    .blocks
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(offset, bytes);
            }
        }
    }

    fn take(&self, offset: u64) -> Option<Arc<[u8]>> {
        match self {
            Self::Directory(choice) => choice.take_block(offset),
            Self::Stash(stash) => stash
                .blocks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&offset),
        }
    }
}

/// ADR-042: the directory choice of a FILTERED query's segment scan, when
/// the scan runs inside one.
fn directory_filtered_choice() -> Option<Arc<DirectoryChoice>> {
    DIRECTORY_CHOICE
        .try_with(Arc::clone)
        .ok()
        .filter(|choice| choice.filtered().is_some())
}

/// TD-PAXDIR-1 D6: this segment's metadata rebuilt from the directory's
/// decode key, when the scan runs inside a directory scope that has one.
fn directory_decoded_invariants() -> Option<SegmentInvariants> {
    DIRECTORY_CHOICE
        .try_with(|choice| choice.decode_invariants())
        .ok()
        .flatten()
}

/// Outcome of a coarse probe: the global survivor rows plus the io_trace
/// counters (`ivf_cells_total/probed`, `probed_rows`, `fetch_rounds`).
struct CoarseProbeResult {
    survivors: Vec<usize>,
    cells_total: u64,
    cells_probed: u64,
    probed_rows: u64,
    fetch_rounds: u64,
    a0_bytes: Arc<[u8]>,
    rabitq_header_bytes: Arc<[u8]>,
    /// TD-RDSTRAT-13 C4: footer bytes if this probe fetched them (rode the
    /// Region-A wave or overlapped the rank). `None` = the caller owns the
    /// footer (cache hit classified Ready) or the probe never ran.
    footer_bytes: Option<Vec<u8>>,
    /// TD-PAXDIR-1 D5: the probed cells' Region-B (SQ8) extents, fetched in
    /// the same wave as their Region-A codes (`start offset`, bytes), sorted
    /// by offset. Empty unless `PROXIMADB_PAX_READ_SAME_WAVE_RERANK` is on and
    /// the probe issued a cold wave; the rerank then needs no wave of its own.
    prefetched_b: Vec<(u64, Vec<u8>)>,
}

// TD-PAXDIR-1 D5 READ gate: fetch the probed cells' SQ8 rerank bytes in the
// coarse probe's Region-A wave (A0 records each cell's Region-B extent), so
// the rerank needs no dependent wave. Trades bytes (every row of a probed
// cell, not only survivors) for one fewer round trip. Default ON since D8
// (the passing P5b gate arms ran with it); kill-switch off.
proximadb_config::env_kill_switch! {
    /// Kill-switch gate; default ON (0|false|off|no disables).
    fn same_wave_rerank_enabled() { gate: "PROXIMADB_PAX_READ_SAME_WAVE_RERANK", default: true }
}

/// Region-B extents of the probed `cells` (A0 entries) whose Region-A read was
/// cold (`cold_a`), clamped to Region B `[sq8_off, sq8_end)` and merged where
/// they touch. A malformed extent (overflow, outside Region B) is skipped —
/// the rerank then fetches it the normal way.
fn probed_cell_b_ranges(
    cells: &[proximadb_storage_common::coarse_directory::CoarseCellEntry],
    probed: &[usize],
    cold_a: &[std::ops::Range<u64>],
    sq8_off: u64,
    sq8_end: u64,
) -> Vec<std::ops::Range<u64>> {
    let a_is_cold = |cell: &proximadb_storage_common::coarse_directory::CoarseCellEntry| {
        cell.a_off.checked_add(cell.a_len).is_some_and(|a_end| {
            cold_a
                .iter()
                .any(|r| r.start <= cell.a_off && a_end <= r.end)
        })
    };
    let mut ranges: Vec<std::ops::Range<u64>> = probed
        .iter()
        .filter_map(|&c| cells.get(c))
        .filter(|cell| cell.b_len > 0 && a_is_cold(cell))
        .filter_map(|cell| {
            let end = cell.b_off.checked_add(cell.b_len)?;
            (cell.b_off >= sq8_off && end <= sq8_end).then_some(cell.b_off..end)
        })
        .collect();
    ranges.sort_by_key(|r| r.start);
    let mut merged: Vec<std::ops::Range<u64>> = Vec::with_capacity(ranges.len());
    for range in ranges {
        match merged.last_mut() {
            Some(last) if range.start <= last.end => last.end = last.end.max(range.end),
            _ => merged.push(range),
        }
    }
    merged
}

/// Where `[start, end)` lies in the same-wave prefetched Region-B extents
/// (sorted by offset): the extent index and the byte range within it, or
/// `None` when no single extent covers it.
fn prefetched_range(
    prefetched: &[(u64, Vec<u8>)],
    start: u64,
    end: u64,
) -> Option<(usize, std::ops::Range<usize>)> {
    let idx = prefetched
        .partition_point(|(off, _)| *off <= start)
        .checked_sub(1)?;
    let (off, bytes) = &prefetched[idx];
    let rel_start = usize::try_from(start.checked_sub(*off)?).ok()?;
    let rel_end = usize::try_from(end.checked_sub(*off)?).ok()?;
    (rel_start <= rel_end && rel_end <= bytes.len()).then_some((idx, rel_start..rel_end))
}

/// TD-PAXDIR-1 D5: plan the rerank's SQ8 ranges so that none crosses the
/// boundary of a same-wave prefetched extent — survivors inside one extent,
/// and survivors in each gap between extents, are planned separately — so
/// every range over prefetched rows is served from the wave and none
/// re-reads bytes the probe already fetched. Survivors stay in ascending row
/// order across the result. With no extents this is the plain planner.
fn plan_rerank_ranges(
    survivors: &[usize],
    dim: usize,
    codes_base: u64,
    policy: &crate::storage::engines::sst::readers::sst_query_engine::ObjectRangeCoalescePolicy,
    extents: &[std::ops::Range<u64>],
) -> Vec<RowFetch> {
    if extents.is_empty() {
        return plan_coalesced_row_ranges(survivors, dim, codes_base, policy);
    }
    let dim64 = dim as u64;
    // (extents starting at or before the row, whether an extent covers it):
    // non-decreasing over ascending rows, so equal keys form runs.
    let key = |g: usize| {
        let start = codes_base + (g as u64) * dim64;
        let at = extents.partition_point(|r| r.start <= start);
        let covered = at > 0 && start + dim64 <= extents[at - 1].end;
        (at, !covered)
    };
    let mut out = Vec::new();
    let mut run_start = 0;
    for i in 1..=survivors.len() {
        if i == survivors.len() || key(survivors[i]) != key(survivors[run_start]) {
            out.extend(plan_coalesced_row_ranges(
                &survivors[run_start..i],
                dim,
                codes_base,
                policy,
            ));
            run_start = i;
        }
    }
    out
}

/// TD-RDSTRAT-13 C4: the cascade's footer classification — `Ready` (served
/// from cache/prefix; the probe must not touch it) or `Pending` (cold; ride
/// the probe's Region-A wave, or overlap the rank when there is no wave).
enum FooterPlan {
    Ready(Vec<u8>),
    Pending { off: u64, len: u64 },
}

fn prefetched_slice(prefix: &[u8], offset: u64, len: u64) -> Option<&[u8]> {
    let start = usize::try_from(offset).ok()?;
    let len = usize::try_from(len).ok()?;
    let end = start.checked_add(len)?;
    prefix.get(start..end)
}

const DEFAULT_PREFIX_PREFETCH_BYTES: u64 = 1024 * 1024;
const MAX_PREFIX_PREFETCH_BYTES: u64 = 8 * 1024 * 1024;

fn prefix_prefetch_bytes() -> Option<u64> {
    let configured = std::env::var("PROXIMADB_PAX_PREFIX_PREFETCH_BYTES")
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_PREFIX_PREFETCH_BYTES);
    (configured > 0).then_some(configured.min(MAX_PREFIX_PREFETCH_BYTES))
}

/// TD-PAXDIR-1 D6: whether the scan's cold header-prefix read would fetch
/// the whole `size_bytes` object. Such a segment gains nothing from a decode
/// key: that one read already returns (and caches) every byte its queries
/// need, so the planner leaves it on its own metadata path.
pub(crate) fn prefix_read_covers_segment(size_bytes: u64) -> bool {
    let floor = coalesced_header_prefetch_floor() as u64;
    prefix_prefetch_bytes().unwrap_or(floor).max(floor) >= size_bytes
}

/// Widen only reads that finish the object. Widening the general ANN prefix
/// to 8 MiB saved three cold GETs on a 7.08 MiB object, but added 7 MiB
/// per search on the 33K fixture without removing a request. An absent or
/// zero override retains only what the existing prefix would already read.
/// This limit controls transport, independently of recall or exact admission.
pub(super) fn whole_query_body_eligible(size: u64) -> bool {
    prefix_read_covers_segment(size)
        || std::env::var("PROXIMADB_PAX_WHOLE_OBJECT_MAX_BYTES")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .is_some_and(|limit| size <= limit.min(MAX_PREFIX_PREFETCH_BYTES))
}

/// The query can retain a complete prefix that its cold ANN reader would
/// already fetch. The listing supplies the bound. Later stages use the same
/// bytes even if adaptive admission selected the exact scorer.
pub(crate) async fn small_query_body(
    fs: &dyn proximadb_storage_filesystem_types::FileSystem,
    path: &str,
    listed: Option<u64>,
) -> Option<Result<Arc<Vec<u8>>>> {
    let size = listed.filter(|&size| whole_query_body_eligible(size))?;
    crate::storage::engines::sst::query_body::load(path, size, async {
        let (bytes, remote) = super::segment_io::read_range_with_source(fs, path, 0, size).await?;
        if remote {
            record_get_physical(
                path,
                CacheTier::SearchControl,
                bytes.len() as u64,
                get_trace_on(),
            );
        }
        checked_complete_footer(&bytes)?;
        Ok(bytes)
    })
    .await
}

/// Largest known coalesced header-prefix length across layout versions
/// (TD-PAXRG-1: v4 = 88 B). Prefix GETs fetch AT LEAST this many bytes
/// (clamped to file size) so one read covers v1/v3/v4; `SegmentHeaderPrefix::parse`
/// branches on the version byte.
pub(crate) fn coalesced_header_prefetch_floor() -> usize {
    SEG_HEADER_PREFIX_LEN
}

// Metadata population is the shipped behavior: the coarse-probe path
// already fetched header/A0/RaBitQ params/footer, and failing to retain
// those immutable bytes makes every subsequent query repay four GETs.
// Preserve the pre-GA positive gate as an emergency opt-out for operators
// that explicitly set a false value; unset must remain ON.
proximadb_config::env_kill_switch! {
    /// Split-probe metadata-cache kill-switch; default ON.
    fn split_probe_metadata_cache_enabled() { gate: "PROXIMADB_PAX_SPLIT_PROBE_META_CACHE", default: true }
}

/// TD-RDSTRAT-8 PR-B: compute survivors from ONLY the `nprobe` nearest coarse
/// cells — rank the persisted `k_c` centroids in RAM, then ranged-read just those
/// cells' Region-A code extents (`a_off/a_len`). The whole Region A is never
/// fetched, so cold-query GETs/bytes drop from O(N) to O(nprobe). Returns `None`
/// to fall back to the single-level whole-region scan (fail-safe: A0
/// missing/corrupt, dim mismatch, or degenerate directory).
#[allow(clippy::too_many_arguments)]
async fn coarse_probe_survivors(
    fs: &dyn proximadb_storage_filesystem_types::FileSystem,
    path: &str,
    header: &proximadb_storage_common::segment_layout::SegmentHeaderPrefix,
    query: &[f32],
    metric: RankMetric,
    k: usize,
    shortlist: ShortlistPolicy,
    trace_on: bool,
    cached: Option<&SegmentInvariants>,
    prefix: &[u8],
    invariants_cache: Option<&SegmentInvariantsCache>,
    survivor_cache: Option<&SurvivorRangeCache>,
    // TD-FPRUNE-1 M3: when a filter is active, the probe becomes a FILTERED ANN —
    // adaptive nprobe by matching-row count + rank restricted to allowed rows.
    row_allow: Option<&proximadb_block_format::RowAllow>,
    // TD-RDSTRAT-13 C4: a cold footer rides this probe's wave (or overlaps the
    // rank when every probe range is warm) instead of serializing after it.
    footer: FooterPlan,
) -> Result<Option<CoarseProbeResult>> {
    use proximadb_storage_common::coarse_directory::{CoarseDirectory, project_with_model};

    let dim = query.len();
    if dim == 0 || header.a0_len == 0 {
        return Ok(None);
    }

    // 1. Region A0 (small, immediately after the header) — one ranged GET.
    let a0_bytes: Arc<[u8]> = if let Some(bytes) = cached.and_then(|inv| inv.a0_bytes.clone()) {
        bytes
    } else if let Some(bytes) = prefetched_slice(prefix, header.a0_off, header.a0_len) {
        Arc::from(bytes.to_vec())
    } else {
        let bytes = fs
            .read_range_resident(path, header.a0_off, header.a0_len)
            .await
            .map_err(|e| anyhow::anyhow!("coarse-probe A0 {path}: {e}"))?;
        record_get_physical(path, CacheTier::SearchControl, header.a0_len, trace_on);
        Arc::from(bytes)
    };
    let Ok(dir) = CoarseDirectory::parse(&a0_bytes) else {
        return Ok(None);
    };
    let k_c = dir.model.k_c();
    let n_comp = dir.model.n_comp as usize;
    if k_c == 0 || dir.cells.len() != k_c || n_comp == 0 || dir.model.dim as usize != dim {
        return Ok(None);
    }

    // 2. Rank the k_c centroids in RAM; select the nprobe nearest NON-EMPTY cells
    //    (project the query with the SAME persisted f32 model the writer used).
    let q_proj = project_with_model(
        &dir.model.pca_mean,
        &dir.model.pca_components,
        n_comp,
        query,
    );
    if q_proj.len() != n_comp {
        return Ok(None);
    }
    let mut cell_dist: Vec<(usize, f32)> = (0..k_c)
        .map(|c| {
            let cen = &dir.model.centroids[c * n_comp..(c + 1) * n_comp];
            let d: f32 = q_proj.iter().zip(cen).map(|(a, b)| (a - b) * (a - b)).sum();
            (c, d)
        })
        .collect();
    cell_dist.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    // ADR-104 D4: a count the request or the collection named is the probe's width;
    // otherwise the cost-derived rule.
    let nprobe = shortlist.coarse_nprobe().map_or_else(
        || coarse_probe_nprobe(k_c, k, path, &dir, row_allow.is_some()),
        |n| n.get() as usize,
    );
    // TD-PAXDIR-1 D2: the collection directory already ranked this segment's
    // cells against every other segment's; probe exactly its choice (valid,
    // non-empty, distinct cells only). Filtered queries never carry a
    // directory choice.
    let directory_cells: Option<Vec<usize>> = DIRECTORY_CHOICE
        .try_with(|choice| {
            choice
                .cells
                .iter()
                .map(|&c| c as usize)
                .filter(|&c| c < k_c && dir.cells[c].row_end > dir.cells[c].row_begin)
                .collect::<std::collections::BTreeSet<usize>>()
                .into_iter()
                .collect::<Vec<usize>>()
        })
        .ok()
        .filter(|cells| row_allow.is_none() && !cells.is_empty());
    let mut probed: Vec<usize> = match row_allow {
        // TD-FPRUNE-1 M3: FILTERED ANN — walk cells nearest-first and accumulate
        // PREDICATE-MATCHING rows (allow ∩ cell row-range, computed in RAM from
        // the cell directory + the allow-set — no extra I/O). Probe until at least
        // the geometric `nprobe` cells AND enough matching candidates to fill the
        // survivor pool are covered: a selective filter needs MORE cells to reach
        // k matches (the recall fix that the disarmed-probe path traded away).
        // Cells with zero matching rows are skipped (cell ∩ filter empty ⇒ no GET).
        Some(allow) => {
            // TD-SECSCAN-1 §5: probing stops at the pool (or the allowed
            // rows — there is nothing more to match).
            let target = shortlist
                .pool_for(k, allow.len().max(1))
                .max(k)
                .min(allow.len());
            let mut selected = Vec::new();
            let mut matched = 0usize;
            for (c, _) in cell_dist.iter() {
                let cell = &dir.cells[*c];
                if cell.row_end <= cell.row_begin {
                    continue;
                }
                let cell_matched =
                    allow.count_in_range(cell.row_begin as usize..cell.row_end as usize);
                if cell_matched == 0 {
                    continue;
                }
                selected.push(*c);
                matched += cell_matched;
                if selected.len() >= nprobe && matched >= target {
                    break;
                }
            }
            selected
        }
        None => cell_dist
            .iter()
            .filter(|(c, _)| dir.cells[*c].row_end > dir.cells[*c].row_begin)
            .take(nprobe)
            .map(|(c, _)| *c)
            .collect(),
    };
    if let Some(cells) = directory_cells {
        probed = cells;
    }
    if probed.is_empty() {
        return Ok(None);
    }
    // File (a_off) order so physically-adjacent probed cells coalesce.
    probed.sort_by_key(|&c| dir.cells[c].a_off);

    // 3. Region-A header (params + centroid) — one small ranged GET.
    let hdr_len = proximadb_block_format::region_header_len(dim as u32) as u64;
    let hdr_bytes: Arc<[u8]> =
        if let Some(bytes) = cached.and_then(|inv| inv.rabitq_header_bytes.clone()) {
            bytes
        } else if let Some(bytes) = prefetched_slice(prefix, header.rabitq_off, hdr_len) {
            Arc::from(bytes.to_vec())
        } else {
            let bytes = fs
                .read_range_resident(path, header.rabitq_off, hdr_len)
                .await
                .map_err(|e| anyhow::anyhow!("coarse-probe region header {path}: {e}"))?;
            record_get_physical(path, CacheTier::SearchControl, hdr_len, trace_on);
            Arc::from(bytes)
        };
    let Ok(rq_header) = proximadb_block_format::CoalescedRaBitQHeader::parse(&hdr_bytes) else {
        return Ok(None);
    };

    // 4. Ranged-read the probed cells' Region-A code extents. The default
    //    remains gap-zero. The proof gate can admit bounded gap over-read, but
    //    the ranker receives only the selected slices so nprobe never changes.
    let stride = proximadb_block_format::code_stride(dim as u32) as u64;
    let selected: Vec<ProbeCellSlice> = probed
        .iter()
        .map(|&cell_index| {
            let cell = &dir.cells[cell_index];
            ProbeCellSlice {
                start: cell.a_off,
                end: cell.a_off + cell.a_len,
                row_start: cell.row_begin as usize,
            }
        })
        .collect();
    let defaults = default_probe_range_policy(path);
    let policy = resolve_adaptive_range_policy(
        path,
        "region_a",
        "PROXIMADB_PAX_VECTOR_COALESCE_GAP",
        "PROXIMADB_PAX_VECTOR_COALESCE_RANGE",
        defaults,
        |candidate| {
            estimate_coalesced_byte_ranges(
                selected.iter().map(|cell| (cell.start, cell.end)),
                candidate,
            )
        },
    );
    let fetches = plan_probe_cell_ranges(&selected, &policy);
    let mut fetched = Vec::with_capacity(fetches.len());
    let probed_rows: u64 = selected
        .iter()
        .map(|cell| (cell.end - cell.start) / stride)
        .sum();

    // TD-RDSTRAT-12 §3 rewiring: batch the COLD TAIL of probed-cell ranged reads
    // through `FileSystem::read_ranges_prefetch`, whose bounded-concurrency gate
    // (`PROXIMADB_READ_RANGES_INFLIGHT`) turns cold latency from GETs × RTT into
    // rounds × RTT. Cache dynamics are preserved byte-for-byte:
    //   classify pass resolves layers exactly once (region Arc / prefix /
    //   invariants L1+L2); for anything past those, a side-effect-free
    //   survivor-RAM probe distinguishes "would be served without its loader"
    //   (consume via `get_or_fetch` — counters/track_hot_key fire as usual, the
    //   bundled bytes never run) from "true cold" (batch member — ONE physical
    //   GET issued up front, handed to the loader so L1/L2 population and
    //   metrics stay identical to the sequential baseline).
    enum Slot {
        Ready(Vec<u8>),
        /// Survivor-RAM resident: no physical read; consumed via `get_or_fetch`
        /// for counter/tracking parity (its loader will not run).
        SurvivorCached,
        /// True cold: index into the pending batch queue.
        Cold(usize),
        /// TD-RDSTRAT-13 C4: the cold footer rides the wave at queue index 0
        /// (never enters the survivor cache — Meta tier).
        Footer(usize),
    }
    let mut slots: Vec<Slot> = Vec::with_capacity(fetches.len());
    let mut cold_ranges: Vec<std::ops::Range<u64>> = Vec::new();
    // TD-RDSTRAT-13 C4: the classified footer outcome. `Ready` is served
    // as-is; a `Pending` footer is queued at the FRONT of the cold wave when
    // other cold ranges exist (ceil((n+1)/width) adds a round only when
    // n ≡ 0 (mod width)), or held for the rank-overlap join when this probe
    // is otherwise fully warm — a 1-range wave would spend the RTT standing
    // alone in front of the rank rather than hiding under it.
    let mut footer_out: Option<Vec<u8>> = None;
    let mut footer_queued = false;
    let mut footer_pending: Option<(u64, u64)> = match footer {
        FooterPlan::Ready(bytes) => {
            footer_out = Some(bytes);
            None
        }
        FooterPlan::Pending { off, len } => Some((off, len)),
    };
    for fetch in &fetches {
        let len = fetch.end - fetch.start;
        let relative_off = fetch.start.saturating_sub(header.rabitq_off);
        if let Some(region) = cached
            .and_then(|inv| inv.region_bytes.as_ref())
            .and_then(|r| {
                let start = usize::try_from(fetch.start.checked_sub(header.rabitq_off)?).ok()?;
                let end = start.checked_add(usize::try_from(len).ok()?)?;
                r.get(start..end)
            })
        {
            slots.push(Slot::Ready(region.to_vec()));
            continue;
        }
        if let Some(bytes) = prefetched_slice(prefix, fetch.start, len) {
            slots.push(Slot::Ready(bytes.to_vec()));
            continue;
        }
        if let Some(bytes) = match invariants_cache {
            Some(cache) => cache.get_region_range(path, relative_off, len).await,
            None => None,
        } {
            slots.push(Slot::Ready(bytes.to_vec()));
            continue;
        }
        match survivor_cache {
            Some(sc)
                if sc
                    // TD-IOBUDGET-3: L2-aware — a range evicted from L1 but
                    // resident in the exact-key L2 store must not join the
                    // billed cold wave (get_or_fetch would serve it from L2 and
                    // drop the wave bytes).
                    .is_exact_resident(CacheKind::Other, path, fetch.start, len)
                    .await =>
            {
                slots.push(Slot::SurvivorCached);
            }
            _ => {
                slots.push(Slot::Cold(cold_ranges.len()));
                cold_ranges.push(fetch.start..fetch.end);
            }
        }
    }
    // C4 (cont.): queue the pending footer now that the cold set is known.
    if let Some((off, len)) = footer_pending.take() {
        if cold_ranges.is_empty() {
            footer_pending = Some((off, len)); // held for the rank-overlap join
        } else {
            for slot in slots.iter_mut() {
                if let Slot::Cold(i) = slot {
                    *i += 1;
                }
            }
            cold_ranges.insert(0, off..off + len);
            slots.insert(0, Slot::Footer(0));
            footer_queued = true;
        }
    }

    // TD-PAXDIR-1 D5: ride the probed cells' SQ8 extents on this cold wave
    // (only when there is one — a fully warm probe leaves the rerank to its
    // cached path).
    // Filtered probes are excluded (a selective filter can probe every cell
    // that holds one matching row — the whole Region B for a few survivors),
    // and the wave is capped at 8 IOP-sized blocks for the storage class.
    let a_wave_len = cold_ranges.len();
    let b_wave = if same_wave_rerank_enabled() && a_wave_len > 0 && row_allow.is_none() {
        let first_a = usize::from(footer_queued);
        let ranges = probed_cell_b_ranges(
            &dir.cells,
            &probed,
            &cold_ranges[first_a..],
            header.sq8_off,
            header.sq8_off.saturating_add(header.sq8_len),
        );
        let budget = proximadb_storage_common::iops_budget::IopsBudget::for_path(path)
            .target_block_bytes()
            .saturating_mul(8);
        let total: u64 = ranges.iter().map(|r| r.end - r.start).sum();
        if total <= budget { ranges } else { Vec::new() }
    } else {
        Vec::new()
    };
    cold_ranges.extend(b_wave.iter().cloned());
    // One bounded-concurrent I/O round for every true-cold range. `INFLIGHT`
    // caps in-flight GETs here; sequential behavior when unset/≤1 is unchanged
    // from the baseline loop (the cap defers to PARALLEL).
    //
    // Metrics parity: every buffer below corresponds to exactly one physical
    // GET the sequential path would have issued inside its loader, so the
    // per-buffer `record_pax_region_bytes` / `record_get` fires HERE, once,
    // at batch time.
    let mut cold_bytes: Vec<Option<Vec<u8>>> = vec![None; cold_ranges.len()];
    if !cold_ranges.is_empty() {
        let batched = match fs
            .read_ranges_prefetch_resident(path, cold_ranges.clone())
            .await
        {
            Ok(bufs) => bufs,
            Err(_) => {
                // Defensive fallback to the sequential baseline shape.
                let mut seq = Vec::with_capacity(cold_ranges.len());
                for (i, range) in cold_ranges.iter().enumerate() {
                    let read = fs
                        .read_range_resident(path, range.start, range.end - range.start)
                        .await;
                    let b = match read {
                        Ok(b) => b,
                        // D5: a same-wave Region-B read is an optimisation —
                        // an empty buffer covers nothing and the rerank
                        // fetches it the normal way.
                        Err(_) if i >= a_wave_len => Vec::new(),
                        Err(err) => {
                            return Err(anyhow::anyhow!(
                                "coarse-probe Region A fallback {path}: {err}"
                            ));
                        }
                    };
                    seq.push(b);
                }
                seq
            }
        };
        for (i, ((range, buf), slot)) in cold_ranges
            .iter()
            .zip(batched)
            .zip(cold_bytes.iter_mut())
            .enumerate()
        {
            if i >= a_wave_len {
                // D5: a same-wave Region-B extent (survivor payload tier); an
                // empty buffer is a soft-failed read, not a GET's payload.
                if !buf.is_empty() {
                    record_pax_region_read(path, 0, buf.len() as u64);
                    record_get_physical(
                        path,
                        CacheTier::SurvivorPayload,
                        range.end - range.start,
                        trace_on,
                    );
                }
            } else {
                record_pax_region_read(path, buf.len() as u64, 0);
                record_get_physical(
                    path,
                    CacheTier::ProbeIndex,
                    range.end - range.start,
                    trace_on,
                );
            }
            *slot = Some(buf);
        }
        // C4: the queued footer rode this wave at index 0 — Meta tier, not a
        // Region-A payload (the region-bytes recorder above is per-range and
        // the footer's own tier record happens at extraction below).
        if footer_queued {
            let buf = cold_bytes[0]
                .take()
                .ok_or_else(|| anyhow::anyhow!("coarse-probe {path}: footer wave slot missing"))?;
            record_get_physical(path, CacheTier::InvariantMeta, buf.len() as u64, trace_on);
            footer_out = Some(buf);
        }
        // TD-RDSTRAT-12 §2: fold this wave's FS single-slot metrics into the
        // per-query io_trace additively (`fetch_add`/`fetch_max`) — a query
        // issuing several waves (probe tail + Region-B + Region-D) would
        // otherwise lose all but the last to the single-overwrite slot.
        crate::observability::io_trace::drain_and_forward_read_ranges_metrics();
    }

    // D5: the same-wave Region-B buffers sit after every Region-A range.
    let prefetched_b: Vec<(u64, Vec<u8>)> = b_wave
        .iter()
        .zip(cold_bytes.drain(a_wave_len.min(cold_bytes.len())..))
        .filter_map(|(range, buf)| {
            buf.filter(|b| b.len() as u64 == range.end - range.start)
                .map(|b| (range.start, b))
        })
        .collect();
    // C4: the footer slot (always index 0 when present) is already consumed —
    // pop it so the remaining slots align 1:1 with the fetch list.
    if footer_queued {
        slots.remove(0);
    }
    // Consume pass: materialize each fetch's bytes IN ORDER, running the exact
    // same consumer the sequential path used (so tenant-keyed tracking, LRU
    // admission, io_trace survivor counters and error text are unchanged). A
    // Cold loader that finds its entry already populated (cross-query race)
    // simply leaves its pre-batched buffer unconsumed — that GET was ours
    // either way, and the cache wins.
    for (fetch, slot) in fetches.iter().zip(slots.iter()) {
        let len = fetch.end - fetch.start;
        // TD-RDSTRAT-13 C2: fetch buffers are shared `Arc<[u8]>` so the probed
        // runs can move into morsel workers without copying region bytes.
        let bytes: std::sync::Arc<[u8]> = match slot {
            // C4: the footer slot is extracted before this loop (Meta tier,
            // never a Region-A payload); a leftover here is an internal
            // invariant break — fail safe to the baseline loader, never panic.
            Slot::Footer(_) => {
                return Err(anyhow::anyhow!(
                    "coarse-probe Region A {path}: footer slot reached the payload consume pass"
                ));
            }
            Slot::Ready(b) => std::sync::Arc::from(b.clone()),
            Slot::SurvivorCached => {
                // is_exact_resident said resident, but an LRU race could have
                // evicted before we reach the consume call; fail safe to a real
                // ranged read (the baseline shape), never panic.
                let sc = match survivor_cache {
                    Some(sc) => sc,
                    None => {
                        return Err(anyhow::anyhow!(
                            "coarse-probe Region A {path}: internal slot/cache mismatch"
                        ));
                    }
                };
                std::sync::Arc::from(
                    sc.get_or_fetch(CacheKind::Other, path, fetch.start, len, || async {
                        let b = fs
                            .read_range_resident(path, fetch.start, len)
                            .await
                            .map_err(std::io::Error::other)?;
                        record_pax_region_read(path, b.len() as u64, 0);
                        record_get_physical(path, CacheTier::ProbeIndex, len, trace_on);
                        Ok(b)
                    })
                    .await
                    .map_err(|err| anyhow::anyhow!("coarse-probe Region A {path}: {err}"))?
                    .to_vec(),
                )
            }
            Slot::Cold(i) => {
                let mut buf = cold_bytes[*i].take().ok_or_else(|| {
                    anyhow::anyhow!("coarse-probe Region A {path}: cold fetch {i} missing")
                })?;
                match survivor_cache {
                    Some(sc) => std::sync::Arc::from(
                        sc.get_or_fetch(CacheKind::Other, path, fetch.start, len, || async {
                            Ok::<_, proximadb_storage_filesystem_types::FilesystemError>(
                                std::mem::take(&mut buf),
                            )
                        })
                        .await
                        .map_err(|err| anyhow::anyhow!("coarse-probe Region A {path}: {err}"))?
                        .to_vec(),
                    ),
                    None => std::sync::Arc::from(buf),
                }
            }
        };
        fetched.push((fetch.clone(), bytes));
    }
    let mut runs: Vec<proximadb_block_format::ProbedRun> = Vec::with_capacity(selected.len());
    for (fetch, bytes) in &fetched {
        for cell in &fetch.selected {
            let rel = usize::try_from(cell.start.saturating_sub(fetch.start))
                .map_err(|_| anyhow::anyhow!("coarse-probe slice offset exceeds usize"))?;
            let len = usize::try_from(cell.end.saturating_sub(cell.start))
                .map_err(|_| anyhow::anyhow!("coarse-probe slice length exceeds usize"))?;
            let end = rel
                .checked_add(len)
                .ok_or_else(|| anyhow::anyhow!("coarse-probe slice end overflow"))?;
            if bytes.get(rel..end).is_none() {
                return Err(anyhow::anyhow!("coarse-probe selected slice outside fetch"));
            }
            runs.push(proximadb_block_format::ProbedRun {
                row_start: cell.row_start,
                bytes: bytes.clone(),
                byte_start: rel,
                byte_len: len,
            });
        }
    }
    let pool = shortlist.pool_for(k, probed_rows as usize);
    // TD-FPRUNE-1 M3: rank the probed cells' codes RESTRICTED to allowed rows
    // (`row_allow`) so the survivor pool fills with predicate-matching candidates;
    // `None` is the unfiltered whole-cell rank (unchanged).
    // TD-RDSTRAT-13 C2: the rank runs morsel-parallel under the documented
    // PROXIMADB_SEARCH_MORSEL_DEGREE adaptive gate; degree ≤ 1 and small
    // regions take the untouched sequential path (byte-identical survivors).
    // TD-RDSTRAT-13 C4: a held cold footer overlaps the rank — the morsels
    // freed the async worker, so the GET hides under the compute instead of
    // serializing after it.
    let survivors = match footer_pending.take() {
        Some((off, len)) => {
            let footer_fut = async {
                let bytes = fs
                    .read_range_resident(path, off, len)
                    .await
                    .map_err(|e| anyhow::anyhow!("coarse-probe footer {path}: {e}"))?;
                record_get_physical(path, CacheTier::InvariantMeta, bytes.len() as u64, trace_on);
                Ok::<_, anyhow::Error>(bytes)
            };
            let (rank_res, footer_res) = tokio::join!(
                rank_probed_rows_morsels(
                    std::sync::Arc::new(rq_header),
                    runs,
                    query,
                    metric,
                    pool.max(k),
                    row_allow.map(|allow| std::sync::Arc::new(allow.clone())),
                ),
                footer_fut
            );
            match footer_res {
                Ok(bytes) => footer_out = Some(bytes),
                // Footer failure must not discard a good rank — the cascade's
                // sequential footer arm re-reads it (one extra GET on a rare
                // error path).
                Err(e) => tracing::warn!("coarse-probe footer overlap read failed: {e}"),
            }
            rank_res?
        }
        None => {
            rank_probed_rows_morsels(
                std::sync::Arc::new(rq_header),
                runs,
                query,
                metric,
                pool.max(k),
                row_allow.map(|allow| std::sync::Arc::new(allow.clone())),
            )
            .await?
        }
    };

    Ok(Some(CoarseProbeResult {
        survivors,
        cells_total: k_c as u64,
        cells_probed: probed.len() as u64,
        probed_rows,
        fetch_rounds: fetched.len() as u64,
        a0_bytes,
        rabitq_header_bytes: hdr_bytes,
        footer_bytes: footer_out,
        prefetched_b,
    }))
}

/// TD-SEARCH-2 S2: multi-core Stage-A rank. The whole-region RaBitQ scan is
/// the dominant cold-CPU term (~hundreds of ms at 500k rows/segment); split
/// the rows into `morsel_degree()` chunks ranked on `spawn_blocking` threads
/// (real cores — the tokio workers stay free for I/O), then merge the
/// per-chunk `(row, score)` lists by score. Exactly equivalent to a full
/// sequential rank (each chunk keeps its own top-`pool`; the global
/// top-`pool` is a subset of their union). Small regions and degree 1 keep
/// the sequential path — no task overhead where there is nothing to win.
const MORSEL_MIN_ROWS: usize = 65_536;

async fn rank_region_morsels(
    region: proximadb_block_format::RaBitQRegion,
    query: &[f32],
    metric: RankMetric,
    pool: usize,
) -> Vec<usize> {
    let degree = crate::storage::engines::sst::search::morsel_degree();
    let n_rows = region.n_rows();
    // TD-SECSCAN-1 §5: callers may pass `pool.max(k)` with a client-sized `k`;
    // the pool can never select more survivors than the region has rows.
    let pool = pool.min(n_rows);
    if degree <= 1 || n_rows < MORSEL_MIN_ROWS {
        return region.rank(query, metric, pool);
    }
    let region = std::sync::Arc::new(region);
    let chunk = n_rows.div_ceil(degree);
    let tasks: Vec<_> = (0..degree)
        .map(|i| {
            let region = region.clone();
            let query = query.to_vec();
            let rows = (i * chunk)..(((i + 1) * chunk).min(n_rows));
            tokio::task::spawn_blocking(move || {
                region.rank_range_scored(&query, metric, pool, rows)
            })
        })
        .collect();
    let mut merged: Vec<(usize, f32)> =
        Vec::with_capacity(morsel_merge_capacity(pool, n_rows, degree));
    for t in tasks {
        match t.await {
            Ok(part) => merged.extend(part),
            // A cancelled/panicked worker degrades to a partial pool — the
            // remaining chunks still rank; never fail the query for it.
            Err(e) => tracing::warn!("morsel rank worker failed (partial pool): {e}"),
        }
    }
    merged.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    merged.truncate(pool);
    merged.into_iter().map(|(i, _)| i).collect()
}

/// TD-RDSTRAT-13 C2: morsel-parallel COARSE-PROBE rank — the probe path's
/// counterpart to [`rank_region_morsels`]. At 370k-545k probed rows the
/// single-threaded rank is the dominant cold-query compute term (~0.9-1.2 s,
/// S3/MinIO campaign #1795); chunking it across `morsel_degree()` workers
/// moves the Compute term of `T ≈ Σ rounds×RTT + bytes/BW + Compute` without
/// touching GETs or bytes (billed-read parity, TD-RDSTRAT-13).
///
/// Determinism: each morsel keeps its local top-`pool` under the SEQUENTIAL
/// (score, ordinal) total order and the parent re-applies the identical
/// finalizer to their union — byte-identical survivors to
/// `rank_probed_rows_allowed` for ANY degree (the coalesced_rabitq exactness
/// argument applies because every chunk uses the same total order). Degree ≤ 1
/// and small regions route to the UNTOUCHED sequential function, so degree-1
/// byte-identity is structural, not tested-into-existence.
///
/// Failure policy (deliberately stricter than [`rank_region_morsels`], whose
/// partial-pool degrade is fine for an approximate fallback): a probe worker
/// panic degrades to a FULL sequential re-rank — a partial survivor pool would
/// silently change recall.
async fn rank_probed_rows_morsels(
    header: std::sync::Arc<proximadb_block_format::CoalescedRaBitQHeader>,
    runs: Vec<proximadb_block_format::ProbedRun>,
    query: &[f32],
    metric: RankMetric,
    pool: usize,
    allow: Option<std::sync::Arc<proximadb_block_format::row_allow::RowAllow>>,
) -> Result<Vec<usize>> {
    let started = std::time::Instant::now();
    let result = rank_probed_rows_morsels_inner(&header, runs, query, metric, pool, allow).await;
    let elapsed_us = started.elapsed().as_micros() as u64;
    crate::observability::io_trace::record_ivf_probe_rank_us(elapsed_us);
    crate::storage::engines::sst::metrics::record_ivf_probe_rank_us(elapsed_us);
    result
}

async fn rank_probed_rows_morsels_inner(
    header: &std::sync::Arc<proximadb_block_format::CoalescedRaBitQHeader>,
    runs: Vec<proximadb_block_format::ProbedRun>,
    query: &[f32],
    metric: RankMetric,
    pool: usize,
    allow: Option<std::sync::Arc<proximadb_block_format::row_allow::RowAllow>>,
) -> Result<Vec<usize>> {
    // Mirror the sequential validation so the parallel path fails identically.
    if header.dim == 0 {
        anyhow::bail!("coarse-probe rank: region dim is 0");
    }
    if query.len() != header.dim as usize {
        anyhow::bail!(
            "coarse-probe query dimension {} does not match region dimension {}",
            query.len(),
            header.dim
        );
    }
    let total_rows: usize = runs.iter().try_fold(0usize, |total, run| {
        total
            .checked_add(run.byte_len / proximadb_block_format::code_stride(header.dim))
            .ok_or_else(|| anyhow::anyhow!("coarse-probe row count overflow"))
    })?;
    if total_rows == 0 || pool == 0 {
        return Ok(Vec::new());
    }
    let degree = crate::storage::engines::sst::search::morsel_degree();
    if degree <= 1 || total_rows < MORSEL_MIN_ROWS {
        let borrowed: Vec<(usize, &[u8])> = runs
            .iter()
            .map(|r| {
                (
                    r.row_start,
                    r.bytes
                        .get(r.byte_start..r.byte_start + r.byte_len)
                        .unwrap_or(&[]),
                )
            })
            .collect();
        return proximadb_block_format::rank_probed_rows_allowed(
            header,
            &borrowed,
            query,
            metric,
            pool,
            allow.as_deref(),
        );
    }
    let prepared = proximadb_block_format::PreparedProbeRank::build(header, query, metric)?;
    let groups = proximadb_block_format::plan_rank_morsels(&runs, degree);
    let mut tasks = Vec::with_capacity(groups.len());
    for group in groups {
        let prepared = prepared.clone();
        let runs = runs[group.clone()].to_vec();
        let allow = allow.clone();
        tasks.push(tokio::task::spawn_blocking(move || {
            proximadb_block_format::rank_run_group_top(&prepared, &runs, allow.as_deref(), pool)
        }));
    }
    let mut merged: Vec<(usize, f32)> = Vec::new();
    for task in tasks {
        match task.await {
            Ok(Ok(part)) => merged.extend(part),
            // A worker returned a real scoring error — the sequential rank
            // over the same runs would hit the identical error, so propagating
            // is the deterministic outcome.
            Ok(Err(e)) => return Err(e),
            // Worker panic: the parallel result would be a partial pool that
            // silently changes survivors — degrade to the FULL sequential
            // oracle instead (exact, deterministic, rare).
            Err(join_err) => {
                tracing::warn!(
                    "coarse-probe morsel worker failed; sequential fallback: {join_err}"
                );
                let borrowed: Vec<(usize, &[u8])> = runs
                    .iter()
                    .map(|r| {
                        (
                            r.row_start,
                            r.bytes
                                .get(r.byte_start..r.byte_start + r.byte_len)
                                .unwrap_or(&[]),
                        )
                    })
                    .collect();
                return proximadb_block_format::rank_probed_rows_allowed(
                    header,
                    &borrowed,
                    query,
                    metric,
                    pool,
                    allow.as_deref(),
                );
            }
        }
    }
    let keep = pool.min(merged.len());
    if keep < merged.len() {
        merged.select_nth_unstable_by(keep, proximadb_block_format::probed_score_compare);
        merged.truncate(keep);
    }
    merged.sort_unstable_by(proximadb_block_format::probed_score_compare);
    Ok(merged.into_iter().map(|(row, _)| row).collect())
}

/// Resolve the top-k OIDs of block `bi` from its whole bytes (`block`): the
/// selected local rows in `block_rows[bi]`, keyed by global row (block base
/// from `block_start`) into `oid_of`. Fails closed on a missing stripe, an
/// empty identity or a row resolved twice.
fn resolve_block_oids(
    path: &str,
    bi: usize,
    block: &[u8],
    block_rows: &std::collections::BTreeMap<usize, Vec<usize>>,
    block_start: &[u64],
    oid_of: &mut std::collections::HashMap<usize, String>,
) -> Result<()> {
    use proximadb_block_format::{PaxBlockReader, col_id};
    let reader = PaxBlockReader::open(block).map_err(|err| {
        anyhow::anyhow!("coalesced scan OID block decode {path} block {bi}: {err}")
    })?;
    let oids = reader
        .decode_str_stripe_checked(col_id::OID)
        .map_err(|err| anyhow::anyhow!("coalesced scan OID block decode {path} block {bi}: {err}"))?
        .ok_or_else(|| {
            anyhow::anyhow!("coalesced scan OID block decode {path} block {bi}: OID stripe missing")
        })?;
    let locals = block_rows
        .get(&bi)
        .ok_or_else(|| anyhow::anyhow!("coalesced scan OID block {bi} has no selected rows"))?;
    for &local in locals {
        let oid = oids
            .get(local)
            .and_then(Option::as_ref)
            .filter(|oid| !oid.is_empty())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "coalesced scan OID block decode {path} block {bi} row {local} produced no identity"
                )
            })?;
        let g = block_start[bi] as usize + local;
        if oid_of.insert(g, oid.clone()).is_some() {
            anyhow::bail!("coalesced scan OID row {g} resolved more than once");
        }
    }
    Ok(())
}

pub async fn rabitq_search_segment_coalesced(
    fs: &dyn proximadb_storage_filesystem_types::FileSystem,
    path: &str,
    query: &[f32],
    k: usize,
    metric: RankMetric,
    cache: Option<&SegmentInvariantsCache>,
    survivor_cache: Option<&SurvivorRangeCache>,
) -> Result<Option<Vec<CascadeHit>>> {
    rabitq_search_segment_coalesced_allowed(
        fs,
        path,
        query,
        k,
        ShortlistPolicy::LEGACY,
        metric,
        cache,
        survivor_cache,
        None,
        None,
    )
    .await
}

/// ADR-089 / TD-FPRUNE-1 P1: [`rabitq_search_segment_coalesced`] restricted to
/// an optional predicate row allow-set (global row ordinals). When `Some`,
/// Stage-1 ranks ONLY allowed rows — the survivor pool holds
/// predicate-matching candidates, so filtered recall equals the RaBitQ
/// approximation over the matching rows (same quality bar as the unfiltered
/// whole-region scan). The geometric coarse probe is bypassed under a filter
/// for P1 — probe∩filter composition (nprobe policy under selectivity) is the
/// TD-FPRUNE-1 P3 concern.
#[allow(clippy::too_many_arguments)]
pub async fn rabitq_search_segment_coalesced_allowed(
    fs: &dyn proximadb_storage_filesystem_types::FileSystem,
    path: &str,
    query: &[f32],
    k: usize,
    shortlist: ShortlistPolicy,
    metric: RankMetric,
    cache: Option<&SegmentInvariantsCache>,
    survivor_cache: Option<&SurvivorRangeCache>,
    row_allow: Option<&proximadb_block_format::RowAllow>,
    // TD-RDSTRAT-13 C3: size reported by the segment listing. `Some` skips the
    // per-segment HEAD (a billed metadata op); `None` stats exactly as before.
    known_size: Option<u64>,
) -> Result<Option<Vec<CascadeHit>>> {
    use proximadb_block_format::{RaBitQRegion, coalesced_sq8};
    use proximadb_storage_common::segment_layout::{
        SEG_HEADER_PREFIX_LEN, SegmentFooterIndex, SegmentHeaderPrefix,
    };

    // ADR-065 co-design diagnostic: per-GET size trace. When PROXIMADB_TRACE_GETS
    // is set, every read_range in this path records its on-disk byte length; the
    // eval drains it to print the distribution (GET count = the same-region
    // billing metric; GET sizes = the latency metric). Off by default (zero cost).
    let trace_on = get_trace_on();

    // PR2: check the per-segment invariants cache. On hit, skip the 3
    // read_range calls (header + region + footer) → 3 GETs → 0 (hot path).
    let invariant_lookup = match cache {
        Some(cache) => cache.get_or_promote(path).await,
        None => InvariantLookup::Miss,
    };
    // TD-PAXDIR-1 D6: on a miss, a directory-planned segment with a decode
    // key takes its header, A0, Region-A header and ANN footer from the
    // directory — no header, A0 or footer read; its first read is the probed
    // cells. Unfiltered only, and never admitted to the cache: the rebuilt
    // footer carries only this cascade's fields.
    let mut directory_decoded = false;
    // ADR-042: a FILTERED query's directory-planned segment (its choice is
    // filtered — empty cells, so the filtered probe still ranks its own A0)
    // takes the same decoded metadata: the cascade under an allow-set reads
    // the same header/A0/Region-A header/footer fields as without one.
    let cached = invariant_lookup.value().or_else(|| {
        let decoded = (row_allow.is_none() || directory_filtered_choice().is_some())
            .then(directory_decoded_invariants)
            .flatten()?;
        directory_decoded = true;
        Some(Arc::new(decoded))
    });
    // TD-METRICS-1: this lookup is the cache's only read boundary — count
    // hit/miss here (a hit means 3 GETs avoided) and sample resident bytes.
    if cache.is_some() {
        match invariant_lookup {
            InvariantLookup::L1(_) => {
                crate::metrics::operational_metrics::SEGMENT_INVARIANTS_CACHE_HITS_TOTAL.inc();
            }
            InvariantLookup::L2(_) => {}
            InvariantLookup::Miss => {
                crate::metrics::operational_metrics::SEGMENT_INVARIANTS_CACHE_MISSES_TOTAL.inc();
            }
        }
        if let Some(c) = cache {
            crate::metrics::operational_metrics::SEGMENT_INVARIANTS_CACHE_BYTES
                .set(c.bytes_used() as i64);
            crate::metrics::operational_metrics::sync_local_disk_stats("invariants", c.l2_stats());
        }
    }

    // 1. Header-prefix → region/footer extents. From cache (hot) or read (cold).
    let header_bytes: Vec<u8> = if let Some(inv) = cached.as_ref() {
        inv.header_bytes.clone()
    } else if let Some(Ok(body)) = small_query_body(fs, path, known_size).await {
        (*body).clone()
    } else {
        // An optional wide read can fail where a normal ranged ANN read
        // succeeds (e.g. a transfer limit). Retry the established prefix
        // plan so a transport optimization cannot select a different scorer.
        // TD-RDSTRAT-13 C3: the listing already reported the object size —
        // trust it as a hint and skip the HEAD (a billed metadata op per
        // segment per query). Correctness is unaffected: the header bytes are
        // still magic-validated by `SegmentHeaderPrefix::parse`, and the
        // footer extents are bounds-checked against this size below (a
        // stale/foreign size fails closed to the generic scan path).
        let size = segment_size_or_stat(fs, path, known_size, "coalesced scan").await?;
        if size < (SEG_HEADER_PREFIX_LEN as u64 + SEGMENT_MAGIC.len() as u64) {
            return Ok(None);
        }
        // TD-RDSTRAT-8: fetch the v3 prefix length unconditionally (clamped to
        // file size) — the 16 extra bytes ride the same GET and cover both the
        // v1 (56 B) and v3 (72 B) forms; `parse` branches on the version byte.
        // TD-PAXRG-1: the floor is now v4 (88 B), covering the row-group
        // layout's Region C extent too.
        let floor = coalesced_header_prefetch_floor() as u64;
        let read_len = prefix_prefetch_bytes()
            .unwrap_or(floor)
            .max(floor)
            .min(size);
        let bytes = fs
            .read_range_resident(path, 0, read_len)
            .await
            .map_err(|e| anyhow::anyhow!("coalesced scan header {path}: {e}"))?;
        record_get_physical(path, CacheTier::SearchControl, bytes.len() as u64, trace_on);
        bytes
    };
    // A v3 (two-level) segment parses here too and falls through to the same
    // single-level whole-region scan: Regions A/B are byte-identical in format
    // (`rabitq_off/sq8_off` skip past A0), and a full scan over coarse-ordered
    // rows is order-agnostic — correct results, v2 GET budget. The A0
    // coarse-probe branch (nprobe-scoped sub-reads) is PR-B of TD-RDSTRAT-8.
    let header = match SegmentHeaderPrefix::parse(&header_bytes) {
        Ok(h) => h,
        Err(_) => return Ok(None), // not coalesced → don't cache
    };
    // TD-RDSTRAT-13 C3 stale-size guard: when the size came from the listing
    // (no HEAD was paid), validate it against the header's footer extents
    // before anything trusts it. Segments are immutable — a size that cannot
    // even contain the footer means the listing described a different object
    // generation, so fail over to the generic scan path (which re-stats) rather
    // than serve extents clamped against a foreign length. Header bytes
    // themselves are already magic-validated above.
    if let Some(listed) = known_size {
        let footer_end = header.footer_off.saturating_add(header.footer_len);
        if footer_end > listed {
            tracing::warn!(
                path,
                listed,
                footer_off = header.footer_off,
                footer_len = header.footer_len,
                "stale listed size for coalesced segment; failing over to generic scan"
            );
            return Ok(None);
        }
    }
    //    probe miss falls through, fail-safe, to the whole-region path.
    // TD-PAXRG-1 collapse: A0 presence is declared by its extent, not a
    // version byte. TD-FPRUNE-1 M3: the probe is armed UNDER A FILTER too —
    // `coarse_probe_survivors` becomes a filtered ANN (adaptive nprobe by
    // matching count + allowed rank), restricting the whole fetch to relevant
    // cells instead of the whole-region scan the disarmed path traded for. A
    // probe miss still falls through to the whole-region allowed rank below
    // (fail-safe).
    let probe_armed = header.a0_len > 0 && coarse_probe_enabled();
    // TD-RDSTRAT-13 C4: classify the footer BEFORE the probe. The footer
    // extents are header fields (ADR-062 guarantees the RaBitQ scan never
    // depends on the footer), so a cold footer can ride the probe's ranged
    // wave — one round instead of a serialized GET after the ~1 s rank.
    // Check order matches the sequential step-3 arms (cache hit, prefix
    // slice) exactly, so a warm footer is never re-batched.
    let footer_plan = if let Some(inv) = cached.as_ref() {
        FooterPlan::Ready(inv.footer_bytes.clone())
    } else if let Some(bytes) =
        prefetched_slice(&header_bytes, header.footer_off, header.footer_len)
    {
        FooterPlan::Ready(bytes.to_vec())
    } else {
        FooterPlan::Pending {
            off: header.footer_off,
            len: header.footer_len,
        }
    };
    let mut probe = if probe_armed {
        coarse_probe_survivors(
            fs,
            path,
            &header,
            query,
            metric,
            k,
            shortlist,
            trace_on,
            cached.as_deref(),
            &header_bytes,
            cache,
            survivor_cache,
            row_allow,
            footer_plan,
        )
        .await
        .ok()
        .flatten()
    } else {
        None
    };
    let (survivors, region_bytes): (Vec<usize>, Option<Arc<[u8]>>) = if let Some(r) = &probe {
        if trace_on {
            record_probe_trace(r.cells_total, r.cells_probed, r.probed_rows, r.fetch_rounds);
        }
        // TD-RDSTRAT-8: durable per-query probe outcome → warehouse `VectorAnnPayload`
        // (always-on when an io_trace scope is active; no-ops otherwise). The dominant
        // cloud cost term is GET round-trips — recording the probe's cut per query is
        // what makes nprobe/spill tuning evidence-led ("trace before you tune").
        record_ivf_probe_durable(
            r.cells_total,
            r.cells_probed,
            r.probed_rows,
            r.fetch_rounds,
            false,
        );
        (r.survivors.clone(), None)
    } else {
        // Armed probe that missed → whole-Region-A fallback (the GET budget the probe
        // exists to avoid). Record the miss so it is observable; a non-v3 / probe-off
        // read records nothing (no IVF occurred).
        if probe_armed {
            record_ivf_probe_durable(0, 0, 0, 0, true);
        }
        let region_bytes: Arc<[u8]> =
            if let Some(bytes) = cached.as_ref().and_then(|inv| inv.region_bytes.clone()) {
                bytes
            } else {
                let bytes = fs
                    .read_range_resident(path, header.rabitq_off, header.rabitq_len)
                    .await
                    .map_err(|e| anyhow::anyhow!("coalesced scan region {path}: {e}"))?;
                record_pax_region_read(path, bytes.len() as u64, 0);
                // Trace the whole-region cost so the coarse probe's Region-A saving is
                // observable (co-design: trace before you tune). Diagnostic-only.
                record_get_physical(path, CacheTier::InvariantIndex, header.rabitq_len, trace_on);
                Arc::from(bytes)
            };
        let region = RaBitQRegion::from_bytes(&region_bytes)?;
        let survivors = match row_allow {
            // ADR-089 P1: rank only predicate-matching rows. The pool scales
            // with the ALLOWED row count (not the segment total), so selective
            // filters don't over-fetch SQ8 survivor ranges. Sequential rank is
            // deliberate: the allowed count is typically well below the morsel
            // threshold; morsel-parallel allowed rank is a P3 follow-up.
            Some(allow) => {
                let pool = shortlist
                    .pool_for(k, allow.len().max(1))
                    .max(k)
                    .min(allow.len().max(1));
                region.rank_allowed(query, metric, pool, allow)
            }
            None => {
                // ADR-062 PR2: adaptive survivor pool — scale M with the
                // segment's rows.
                let pool = shortlist.pool_for(k, region.n_rows());
                rank_region_morsels(region, query, metric, pool.max(k)).await
            }
        };
        (survivors, Some(region_bytes))
    };
    if survivors.is_empty() {
        return Ok(Some(Vec::new()));
    }

    // 3. Footer-index → block table. Cache hit (hot), else the probe wave
    // fetched it alongside the Region-A ranges (C4), else the sequential
    // baseline GET (probe disarmed/missed — identical shape to before C4).
    let footer_bytes: Vec<u8> = if let Some(inv) = cached.as_ref() {
        inv.footer_bytes.clone()
    } else if let Some(bytes) = probe.as_ref().and_then(|r| r.footer_bytes.clone()) {
        bytes
    } else {
        let bytes = fs
            .read_range_resident(path, header.footer_off, header.footer_len)
            .await
            .map_err(|e| anyhow::anyhow!("coalesced scan footer {path}: {e}"))?;
        record_get_physical(path, CacheTier::InvariantMeta, bytes.len() as u64, trace_on);
        bytes
    };
    let footer = SegmentFooterIndex::parse(&footer_bytes)?;

    // Cache tiny ANN control metadata independently from the whole Region A.
    // Probe queries therefore warm header/A0/RaBitQ params/footer without
    // admitting a 24+ MiB invariant body they intentionally did not read.
    let split_probe_meta = split_probe_metadata_cache_enabled();
    let probe_a0 = if split_probe_meta {
        probe.as_ref().map(|result| result.a0_bytes.clone())
    } else {
        None
    };
    let probe_rabitq_header = if split_probe_meta {
        probe
            .as_ref()
            .map(|result| result.rabitq_header_bytes.clone())
    } else {
        None
    };
    let cached_region = cached.as_ref().and_then(|entry| entry.region_bytes.clone());
    let cached_a0 = cached.as_ref().and_then(|entry| entry.a0_bytes.clone());
    let cached_rabitq_header = cached
        .as_ref()
        .and_then(|entry| entry.rabitq_header_bytes.clone());
    let cache_changed = (probe.is_none() && cached.is_none())
        || (cached_region.is_none() && region_bytes.is_some())
        || (cached_a0.is_none() && probe_a0.is_some())
        || (cached_rabitq_header.is_none() && probe_rabitq_header.is_some());
    if cache_changed
        && !directory_decoded
        && let Some(c) = cache
    {
        // A whole-object request is a query workspace. Keep only the prefix
        // this existing invariants cache would have retained without the
        // experiment, including its allocation capacity on L1.
        let retained = prefix_prefetch_bytes()
            .unwrap_or(0)
            .max(coalesced_header_prefetch_floor() as u64);
        let header_bytes = if header_bytes.len() as u64 > retained {
            header_bytes[..retained as usize].to_vec()
        } else {
            header_bytes
        };
        c.put_with_l2(
            path.to_string(),
            Arc::new(SegmentInvariants {
                header_bytes,
                region_bytes: region_bytes.or(cached_region),
                footer_bytes,
                a0_bytes: probe_a0.or(cached_a0),
                rabitq_header_bytes: probe_rabitq_header.or(cached_rabitq_header),
            }),
        )
        .await;
    }

    // 4. ADR-065 Region B: rerank survivors via the coalesced SQ8 region (pure,
    //    dense — no bystander props/fp32). The dequant key (min + scale) is
    //    mirrored in the footer (already read), so there is NO separate 24 B
    //    Region-B-header GET — reconstruct the params + codes_base from the footer.
    // TD-RDSTRAT-13 PR-B: this section (fetch + rerank) is one of the four
    // attributed tail segments; the wall is recorded at the `scored` boundary.
    let region_b_started = std::time::Instant::now();
    let dim = footer.embed_dim as usize;
    let sq8_params = coalesced_sq8::params_from_min_scale(footer.sq8_min, footer.sq8_scale);
    let query_norm_squared = if metric == RankMetric::Cosine {
        query.iter().map(|value| value * value).sum()
    } else {
        0.0
    };
    let codes_base = header.sq8_off + coalesced_sq8::codes_offset(footer.row_count as usize) as u64;
    // Coalesce policy IOP-aligned to the backend (ADR-065 cache-co-design).
    // The Azure 4 MiB value is a conservative planner default, not a billing
    // quantum or proven SDK split boundary. TD-SEARCH-3 compares the issued
    // range count with Azurite/Azure wire requests before changing it.
    let iop_target =
        proximadb_storage_common::iops_budget::IopsBudget::for_path(path).target_block_bytes();
    let defaults =
        crate::storage::engines::sst::readers::sst_query_engine::ObjectRangeCoalescePolicy {
            max_gap_bytes: (iop_target / 4).max(64 * 1024),
            max_range_bytes: iop_target,
        };
    let mut sorted_survivors = survivors.clone();
    sorted_survivors.sort_unstable();
    sorted_survivors.dedup();
    let policy = resolve_adaptive_range_policy(
        path,
        "region_b",
        "PROXIMADB_PAX_COALESCE_GAP",
        "PROXIMADB_PAX_COALESCE_RANGE",
        defaults,
        |candidate| {
            let estimate = estimate_coalesced_byte_ranges(
                sorted_survivors.iter().map(|&row| {
                    let start = codes_base + (row as u64) * dim as u64;
                    (start, start + dim as u64)
                }),
                candidate,
            );
            estimate_with_whole_region_fallback(estimate, header.sq8_len)
        },
    );
    // TD-PAXDIR-1 D5: the probe's same-wave Region-B extents, moved out so
    // they are freed with this stage, before the Region-D fetch.
    let prefetched_b: Vec<(u64, Vec<u8>)> = probe
        .as_mut()
        .map(|p| std::mem::take(&mut p.prefetched_b))
        .unwrap_or_default();
    let prefetched_extents: Vec<std::ops::Range<u64>> = prefetched_b
        .iter()
        .map(|(off, bytes)| *off..*off + bytes.len() as u64)
        .collect();
    let sq8_fetches = plan_rerank_ranges(
        &sorted_survivors,
        dim,
        codes_base,
        &policy,
        &prefetched_extents,
    );
    let mut scored: Vec<(usize, f32)> = Vec::with_capacity(survivors.len());
    let ranges_bytes: u64 = sq8_fetches.iter().map(|f| f.end - f.start).sum();
    // TD-PAXDIR-1 D5: planned ranges the probe's wave already carried are fed
    // to the clustered path below as fetched bytes (same cache population,
    // order and scoring as a real fetch). Covered ranges total at most the
    // codes, below the Region-B length, so they never take the whole-region
    // branch.
    if ranges_bytes >= header.sq8_len {
        // Scattered survivors (sign-bit / no-IVF order): the coalesced ranges would
        // over-read >= the whole Region B — fetch it in one GET instead (fewer GETs,
        // no more bytes). decode_row extracts only the survivors. (Tight survivor
        // ranges — the full ~5x bytes win — need IVF/Hilbert locality: follow-up.)
        // TD-CACHE-6: the whole-Region-B fallback is ONE well-known range —
        // cache it through the seam so hot repeats stop re-paying the
        // largest GET on the path (admission/floors decide residency).
        //
        // TD-RDSTRAT-12 §3 round 4 (STRICTLY OPT-IN): under a high-RTT backend
        // that single mega-GET is the dominant cold-latency term
        // (1×(RTT + region/BW) ≈ seconds), so when BOTH gates are armed —
        // `PROXIMADB_READ_RANGES_INFLIGHT > 1` and
        // `PROXIMADB_READ_RANGES_WAVE_SPLIT_MB` ≥ region size — split it into
        // `IopsBudget`-sized chunks and wave them. This DELIBERATELY trades
        // +N−1 billed GETs for ceil(N/width)×RTT latency (TD-RDSTRAT-8
        // GET-economy vs RTT-economy; the default-OFF gate keeps the
        // GET-economical baseline untouched). The chunks are
        // cached one by one in DRAM; the assembled region goes to disk whole.
        let wave_split_active = matches!(wave_split_threshold_mb(), Some(threshold_mb) if
            header.sq8_len >= threshold_mb.saturating_mul(1024 * 1024));
        // A cached region needs no request, so there is nothing to split.
        let region_resident = match survivor_cache {
            Some(sc) if wave_split_active => {
                sc.is_region_resident(path, header.sq8_off, header.sq8_len)
                    .await
            }
            _ => false,
        };
        if wave_split_active && !region_resident {
            let chunk = iop_target;
            let split_ranges = plan_wave_split_ranges(header.sq8_off, header.sq8_len, chunk);
            let mut chunk_bytes: Vec<Option<Vec<u8>>> = vec![None; split_ranges.len()];
            let batched = match fs
                .read_ranges_prefetch_resident(path, split_ranges.clone())
                .await
            {
                Ok(bufs) => bufs,
                Err(_) => {
                    // Defensive fallback to the sequential baseline shape.
                    let mut seq = Vec::with_capacity(split_ranges.len());
                    for range in &split_ranges {
                        let b = fs
                            .read_range_resident(path, range.start, range.end - range.start)
                            .await
                            .map_err(|err| {
                                anyhow::anyhow!(
                                    "coalesced scan Region B split fallback {path}: {err}"
                                )
                            })?;
                        seq.push(b);
                    }
                    seq
                }
            };
            for ((range, buf), slot) in split_ranges.iter().zip(batched).zip(chunk_bytes.iter_mut())
            {
                record_pax_region_read(path, 0, buf.len() as u64);
                record_get_physical(
                    path,
                    CacheTier::SurvivorPayload,
                    range.end - range.start,
                    trace_on,
                );
                *slot = Some(buf);
            }
            crate::observability::io_trace::drain_and_forward_read_ranges_metrics();
            tracing::debug!(
                path,
                region_bytes = header.sq8_len,
                chunks = split_ranges.len(),
                "Region-B whole-region fallback wave-split"
            );
            // Feed each chunk through the SAME parent seam (W1) so per-chunk
            // DRAM entries, hot-key tracking and counters behave
            // exactly like the clustered path's ranges.
            let mut region_buf = vec![0u8; header.sq8_len as usize];
            for (range, slot) in split_ranges.iter().zip(chunk_bytes.iter_mut()) {
                let chunk_len = (range.end - range.start) as usize;
                let mut pre = slot.take().ok_or_else(|| {
                    anyhow::anyhow!("coalesced scan Region B split {path}: chunk missing")
                })?;
                let chunk_off = range.start;
                let rel = (chunk_off - header.sq8_off) as usize;
                if let Some(sc) = survivor_cache {
                    let fed: Arc<[u8]> = sc
                        .get_or_fetch_in_parent(
                            CacheKind::QuantizedCodes,
                            path,
                            chunk_off,
                            chunk_len as u64,
                            header.sq8_off,
                            header.sq8_len,
                            || async {
                                Ok::<_, proximadb_storage_filesystem_types::FilesystemError>(
                                    std::mem::take(&mut pre),
                                )
                            },
                        )
                        .await
                        .map_err(|e| {
                            anyhow::anyhow!("coalesced scan Region B split feed {path}: {e}")
                        })?;
                    region_buf[rel..rel + chunk_len].copy_from_slice(&fed);
                } else {
                    region_buf[rel..rel + chunk_len].copy_from_slice(&pre);
                }
            }
            if let Some(sc) = survivor_cache {
                let region = || Arc::from(region_buf.as_slice());
                sc.store_region(path, header.sq8_off, header.sq8_len, region)
                    .await;
            }
            let region = coalesced_sq8::Sq8Region::from_bytes(&region_buf)?;
            for &g in &survivors {
                if let Some(codes) = region.row_codes(g)
                    && let Some(score) =
                        rerank_sq8_distance(metric, query, codes, &sq8_params, query_norm_squared)
                {
                    scored.push((g, score));
                }
            }
        } else {
            let region_arc: Arc<[u8]> = if let Some(sc) = survivor_cache {
                sc.get_or_fetch_in_parent(
                    CacheKind::QuantizedCodes,
                    path,
                    header.sq8_off,
                    header.sq8_len,
                    header.sq8_off,
                    header.sq8_len,
                    || async {
                        let b = fs
                            .read_range_resident(path, header.sq8_off, header.sq8_len)
                            .await
                            .map_err(std::io::Error::other)?;
                        record_pax_region_read(path, 0, b.len() as u64);
                        record_get_physical(
                            path,
                            CacheTier::SurvivorPayload,
                            header.sq8_len,
                            trace_on,
                        );
                        Ok(b)
                    },
                )
                .await
                .map_err(|e| anyhow::anyhow!("coalesced scan Region B fetch {path}: {e}"))?
            } else {
                let b = fs
                    .read_range_resident(path, header.sq8_off, header.sq8_len)
                    .await
                    .map_err(|e| anyhow::anyhow!("coalesced scan Region B fetch {path}: {e}"))?;
                record_pax_region_read(path, 0, b.len() as u64);
                record_get_physical(path, CacheTier::SurvivorPayload, header.sq8_len, trace_on);
                Arc::from(b)
            };
            let region = coalesced_sq8::Sq8Region::from_bytes(&region_arc)?;
            for &g in &survivors {
                if let Some(codes) = region.row_codes(g)
                    && let Some(score) =
                        rerank_sq8_distance(metric, query, codes, &sq8_params, query_norm_squared)
                {
                    scored.push((g, score));
                }
            }
        }
    } else {
        // Clustered survivors (IVF/Hilbert locality): fetch the few tight coalesced
        // ranges — pure dense SQ8, the minimal-bytes path.
        let dim64 = dim as u64;
        // TD-RDSTRAT-12 §3 round 4: peek·batch·feed (mirror of the probe site).
        // Classify: survivor-RAM/persistent residency (exact L1, parent L1
        // slice, parent L2, exact L2 — all side-effect-free) splits each
        // planned range into SiteServed (the seam will serve it; loader can
        // only run on an LRU race) vs Cold (the loader WILL run → batch it).
        enum RegionBSlot {
            SiteServed,
            Cold(usize),
            /// D5: carried by the coarse probe's wave (extent, byte range) —
            /// no read here.
            Prefetched(usize, std::ops::Range<usize>),
        }
        let mut slots: Vec<RegionBSlot> = Vec::with_capacity(sq8_fetches.len());
        let mut cold_ranges: Vec<std::ops::Range<u64>> = Vec::new();
        for fetch in &sq8_fetches {
            match survivor_cache {
                Some(sc)
                    if sc
                        .peek_parent_residency(
                            CacheKind::QuantizedCodes,
                            path,
                            fetch.start,
                            fetch.end - fetch.start,
                            header.sq8_off,
                            header.sq8_len,
                        )
                        .await
                        .is_some() =>
                {
                    slots.push(RegionBSlot::SiteServed);
                }
                _ => match prefetched_range(&prefetched_b, fetch.start, fetch.end) {
                    Some((extent, rel)) => slots.push(RegionBSlot::Prefetched(extent, rel)),
                    None => {
                        slots.push(RegionBSlot::Cold(cold_ranges.len()));
                        cold_ranges.push(fetch.start..fetch.end);
                    }
                },
            }
        }
        // One bounded-concurrent wave for every true-cold range (INFLIGHT cap;
        // unset/≤1 ⇒ the trait runs it sequentially — byte-for-byte baseline).
        // D4 memory bound: wave transient = min(INFLIGHT, N) × max_range_bytes
        // ≤ 32 × 4 MiB = 128 MiB; one bounded read_ranges_prefetch, never an
        // unbounded join_all.
        //
        // Metrics parity: every buffer corresponds to exactly one physical GET
        // the sequential loop would have issued inside its loader, so the
        // per-buffer `record_pax_region_bytes` / `record_get` fires HERE, once,
        // at batch time (Cold loaders below stay silent).
        let mut cold_bytes: Vec<Option<Vec<u8>>> = vec![None; cold_ranges.len()];
        if !cold_ranges.is_empty() {
            let batched = match fs
                .read_ranges_prefetch_resident(path, cold_ranges.clone())
                .await
            {
                Ok(bufs) => bufs,
                Err(_) => {
                    // Defensive fallback to the sequential baseline shape.
                    let mut seq = Vec::with_capacity(cold_ranges.len());
                    for range in &cold_ranges {
                        let b = fs
                            .read_range_resident(path, range.start, range.end - range.start)
                            .await
                            .map_err(|err| {
                                anyhow::anyhow!(
                                    "coalesced scan SQ8 survivor fallback {path}: {err}"
                                )
                            })?;
                        seq.push(b);
                    }
                    seq
                }
            };
            for ((range, buf), slot) in cold_ranges.iter().zip(batched).zip(cold_bytes.iter_mut()) {
                record_pax_region_read(path, 0, buf.len() as u64);
                record_get_physical(
                    path,
                    CacheTier::SurvivorPayload,
                    range.end - range.start,
                    trace_on,
                );
                *slot = Some(buf);
            }
            crate::observability::io_trace::drain_and_forward_read_ranges_metrics();
        }
        // Consume in plan order through the ORIGINAL seam (counters, hot-key
        // tracking, LRU admission unchanged); then the verbatim per-fetch
        // rerank so `scored` insertion order — and the stable top-k sort's
        // tie-breaking — stays identical to the sequential baseline.
        for (fetch_i, fetch) in sq8_fetches.iter().enumerate() {
            let start = fetch.start;
            let range_len = fetch.end - fetch.start;
            let pre = match &slots[fetch_i] {
                RegionBSlot::Cold(i) => Some(cold_bytes[*i].take().ok_or_else(|| {
                    anyhow::anyhow!(
                        "coalesced scan SQ8 survivor fetch {path}: cold fetch {i} missing"
                    )
                })?),
                RegionBSlot::SiteServed => None,
                RegionBSlot::Prefetched(extent, rel) => {
                    Some(prefetched_b[*extent].1[rel.clone()].to_vec())
                }
            };
            // ADR-065 Q3: survivor-range cache. On a hit the loader never runs,
            // so the billed GET fires only on a true miss — bytes-not-billed
            // for free, via the existing backend seam.
            let buf: Arc<[u8]> = if let Some(sc) = survivor_cache {
                match pre {
                    Some(mut pre) => sc
                        .get_or_fetch_in_parent(
                            CacheKind::QuantizedCodes,
                            path,
                            start,
                            range_len,
                            header.sq8_off,
                            header.sq8_len,
                            || async {
                                Ok::<_, proximadb_storage_filesystem_types::FilesystemError>(
                                    std::mem::take(&mut pre),
                                )
                            },
                        )
                        .await
                        .map_err(|e| {
                            anyhow::anyhow!("coalesced scan SQ8 survivor fetch {path}: {e}")
                        })?,
                    None => {
                        // SiteServed (or a peek/consume race): the original
                        // baseline loader — records fire iff it truly runs.
                        sc.get_or_fetch_in_parent(
                            CacheKind::QuantizedCodes,
                            path,
                            start,
                            range_len,
                            header.sq8_off,
                            header.sq8_len,
                            || async move {
                                let b = fs.read_range_resident(path, start, range_len).await?;
                                record_pax_region_read(path, 0, b.len() as u64);
                                record_get_physical(
                                    path,
                                    CacheTier::SurvivorPayload,
                                    range_len,
                                    trace_on,
                                );
                                Ok(b)
                            },
                        )
                        .await
                        .map_err(|e| {
                            anyhow::anyhow!("coalesced scan SQ8 survivor fetch {path}: {e}")
                        })?
                    }
                }
            } else {
                match pre {
                    Some(b) => Arc::from(b),
                    None => {
                        // survivor_cache is None ⇒ every slot is Cold ⇒ pre is
                        // Some; this arm is unreachable-defense only.
                        let b = fs
                            .read_range_resident(path, start, range_len)
                            .await
                            .map_err(|e| {
                                anyhow::anyhow!("coalesced scan SQ8 survivor fetch {path}: {e}")
                            })?;
                        record_pax_region_read(path, 0, b.len() as u64);
                        record_get_physical(path, CacheTier::SurvivorPayload, range_len, trace_on);
                        Arc::from(b)
                    }
                }
            };
            for &g in &fetch.rows {
                let rel = (codes_base + (g as u64) * dim64).saturating_sub(fetch.start) as usize;
                if rel + dim > buf.len() {
                    continue;
                }
                if let Some(score) = rerank_sq8_distance(
                    metric,
                    query,
                    &buf[rel..rel + dim],
                    &sq8_params,
                    query_norm_squared,
                ) {
                    scored.push((g, score));
                }
            }
        }
    }
    if scored.is_empty() {
        crate::observability::io_trace::record_region_b_rerank_us(
            region_b_started.elapsed().as_micros() as u64,
        );
        crate::storage::engines::sst::metrics::record_region_b_rerank_us(
            region_b_started.elapsed().as_micros() as u64,
        );
        return Ok(Some(Vec::new()));
    }
    {
        let us = region_b_started.elapsed().as_micros() as u64;
        crate::observability::io_trace::record_region_b_rerank_us(us);
        crate::storage::engines::sst::metrics::record_region_b_rerank_us(us);
    }
    // Global top-k survivor rows (nearest-first; lower score = nearer).
    scored.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    let top_k_rows: Vec<usize> = scored.iter().take(k).map(|(g, _)| *g).collect();

    drop(prefetched_b); // D5: the same-wave extents are spent
    if deferring_topk_oids() {
        // O1: positions + distances only (nearest-first, as step 7 below
        // orders them); the caller resolves OIDs after the global merge. Under
        // an exact final polish the caller needs the best `c·k` of every
        // segment, not `k`: the pool is unchanged, only more of its ranking
        // is returned.
        let returned = k.saturating_mul(rerank_return_factor() as usize);
        return Ok(Some(
            scored
                .iter()
                .take(returned)
                .map(|(g, dist)| CascadeHit {
                    oid: String::new(),
                    distance: canonical_score_from_rank_score(metric, *dist),
                    vector: None,
                    position: *g as u32,
                })
                .collect(),
        ));
    }
    // 5. ADR-065 Region D: fetch ONLY the top-k OIDs from the row blocks (≤k
    //    coalesced GETs — vs PR2's M-survivor block fetches). Map top-k rows →
    //    blocks via cumulative row counts.
    // TD-RDSTRAT-13 PR-B: fetch+decode wall attributed here (both arms).
    let region_d_started = std::time::Instant::now();
    let (block_start, _) = block_row_offsets(&footer);
    let mut block_rows: std::collections::BTreeMap<usize, Vec<usize>> =
        std::collections::BTreeMap::new();
    for &g in &top_k_rows {
        if block_start.is_empty() {
            break;
        }
        let bi = match block_start.binary_search(&(g as u64)) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        let local = g as u64 - block_start[bi];
        block_rows.entry(bi).or_default().push(local as usize);
    }
    let topk_blocks: Vec<usize> = block_rows.keys().copied().collect();
    let mut oid_of: std::collections::HashMap<usize, String> = std::collections::HashMap::new();
    // TD-PAXRG-1 Phase D (v4): the footer's per-RG stats payload addresses each
    // RG's OID chunk, so the top-k OIDs are fetched as CHUNKS — the same GET
    // count as whole-RG fetches (request economy parity) at a fraction of the
    // bytes (an RG is up to the multi-MiB granule; the OID chunk is ~tens of
    // bytes per row). Non-v4 segments keep the TD-RDSTRAT-12 §3 r4
    // peek·batch·feed whole-block tail, verbatim.
    // TD-PAXRG-1 collapse: the RG-stats payload IS the v4 marker — non-RG
    // segments carry no stats payloads, so presence alone gates the chunk arm
    // (single layout version — no version check remains).
    let v4_chunk_fetch = topk_blocks.iter().all(|&bi| {
        footer
            .block_stats
            .get(bi)
            .is_some_and(|s| s.as_ref().is_some_and(|stats| stats.oid_chunk_len > 0))
    });
    // TD-PAXDIR-1 D6: a directory-planned scan's caller rehydrates exactly
    // these top-k blocks next. Fetch them whole in one wave instead of their
    // OID chunks, read the OIDs from them, and hand the bytes to the
    // rehydration, so the rows cost one wave (design §3.5 wave 2) and one
    // request per block instead of a chunk plus a block. Bounded like the D5
    // same-wave bytes (8 IOP-sized blocks); larger sets keep the chunk arm.
    // D7: on every directory-planned scan, not only metadata-decoded ones —
    // the gate run measured a warm invariants cache (hit ratio 0.999), under
    // which a decoded-only hand-off never fired and every query paid the
    // chunk wave and then the block wave.
    // PR-D L4: any hand-off target — the directory choice, or the
    // per-cascade stash every cascade now runs under — filtered or not; the
    // rehydration that follows needs these exact blocks either way.
    let handoff = TopkHandoff::current();
    let handoff_fetches: Option<Vec<CoalescedFetch>> = handoff.as_ref().and_then(|_| {
        let fetches = rehydrate_block_fetches(path, &footer, &topk_blocks);
        let total: u64 = fetches.iter().map(|f| f.end - f.start).sum();
        (total <= iop_target.saturating_mul(8)).then_some(fetches)
    });
    if let (Some(choice), Some(fetches)) = (handoff, handoff_fetches) {
        let ranges: Vec<std::ops::Range<u64>> = fetches.iter().map(|f| f.start..f.end).collect();
        // PR-D L4: this arm now runs on every cascade query, so a transient
        // wave error retries serially (like the chunk and legacy arms) rather
        // than failing the cascade over to a whole-object exact scan.
        let bufs =
            read_ranges_wave_or_serial(fs, path, &ranges, "coalesced scan top-k blocks").await?;
        crate::observability::io_trace::drain_and_forward_read_ranges_metrics();
        for (fetch, buf) in fetches.iter().zip(bufs) {
            record_get_physical(
                path,
                CacheTier::ResultPayload,
                fetch.end - fetch.start,
                trace_on,
            );
            for &bi in &fetch.blocks {
                let b = footer.blocks.get(bi).ok_or_else(|| {
                    anyhow::anyhow!("coalesced scan top-k block {bi} is missing from footer")
                })?;
                let block = b
                    .offset
                    .checked_sub(fetch.start)
                    .and_then(|rel| usize::try_from(rel).ok())
                    .and_then(|rel| buf.get(rel..rel.checked_add(b.size as usize)?))
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "coalesced scan top-k block {path} block {bi} is outside its fetch"
                        )
                    })?;
                resolve_block_oids(path, bi, block, &block_rows, &block_start, &mut oid_of)?;
                choice.stash(b.offset, Arc::from(block));
            }
        }
    } else if v4_chunk_fetch {
        // TD-PAXRG-1 Phase D + TD-RDSTRAT-13 PR-B 2b: per-RG OID-chunk fetch,
        // WAVED — the chunks were previously fetched strictly sequentially
        // (up to ~top-k serial GETs; on object stores that is ~top-k × RTT).
        // Same peek·batch·feed discipline as the legacy whole-block tail:
        // classify via the side-effect-free peek, ONE bounded wave for the
        // true-cold chunks (D4 bound: min(INFLIGHT,N) × chunk_len ≤ small —
        // chunks are ~tens of bytes per row), then feed pre-fetched bytes
        // through the SAME get_or_fetch seam so cache semantics, LRU and
        // counters stay byte-identical; serial fallback on wave Err.
        struct ChunkDesc {
            start: u64,
            range_len: u64,
            row_count: usize,
            encoding_id: u8,
            is_lz4: bool,
        }
        let mut chunk_descs: Vec<ChunkDesc> = Vec::with_capacity(block_rows.len());
        for &bi in block_rows.keys() {
            let b = footer.blocks.get(bi).ok_or_else(|| {
                anyhow::anyhow!("coalesced scan OID chunk block {bi} is missing from footer")
            })?;
            let stats = footer
                .block_stats
                .get(bi)
                .and_then(Option::as_ref)
                .ok_or_else(|| {
                    anyhow::anyhow!("coalesced scan OID chunk stats missing for block {bi}")
                })?;
            let relative_start = u64::from(stats.oid_chunk_rel_off);
            let range_len = stats.oid_chunk_len as u64;
            let relative_end = relative_start.checked_add(range_len).ok_or_else(|| {
                anyhow::anyhow!("coalesced scan OID chunk extent overflows for block {bi}")
            })?;
            if relative_end > u64::from(b.size) {
                anyhow::bail!(
                    "coalesced scan OID chunk [{relative_start},{relative_end}) is outside row group {bi} size {}",
                    b.size
                );
            }
            let start = b.offset.checked_add(relative_start).ok_or_else(|| {
                anyhow::anyhow!("coalesced scan OID chunk absolute offset overflows for block {bi}")
            })?;
            chunk_descs.push(ChunkDesc {
                start,
                range_len,
                row_count: b.row_count as usize,
                encoding_id: stats.oid_encoding_id,
                is_lz4: stats.oid_is_lz4,
            });
        }

        enum ChunkSlot {
            SiteServed,
            Cold(usize),
        }
        let mut chunk_slots: Vec<ChunkSlot> = Vec::with_capacity(chunk_descs.len());
        let mut chunk_cold_ranges: Vec<std::ops::Range<u64>> = Vec::new();
        for (desc_i, (_bi, _locals)) in block_rows.iter().enumerate() {
            let desc = &chunk_descs[desc_i];
            match survivor_cache {
                // TD-IOBUDGET-2 review: L2-aware classification — a chunk
                // resident in the persistent exact-key L2 would be served by
                // the consume call's `get_or_fetch` with ZERO object-store
                // GETs; classifying it Cold (DRAM-only peek) turned that free
                // serve into a billed wave GET whose bytes were then dropped.
                Some(sc)
                    if sc
                        .is_exact_resident(CacheKind::Other, path, desc.start, desc.range_len)
                        .await =>
                {
                    chunk_slots.push(ChunkSlot::SiteServed);
                }
                _ => {
                    chunk_slots.push(ChunkSlot::Cold(chunk_cold_ranges.len()));
                    chunk_cold_ranges.push(desc.start..desc.start + desc.range_len);
                }
            }
        }
        let mut chunk_cold_bytes: Vec<Option<Vec<u8>>> = vec![None; chunk_cold_ranges.len()];
        if !chunk_cold_ranges.is_empty() {
            let batched = match fs
                .read_ranges_prefetch_resident(path, chunk_cold_ranges.clone())
                .await
            {
                Ok(bufs) => bufs,
                Err(_) => {
                    // Defensive fallback to the sequential baseline shape.
                    let mut seq = Vec::with_capacity(chunk_cold_ranges.len());
                    for range in &chunk_cold_ranges {
                        let b = fs
                            .read_range_resident(path, range.start, range.end - range.start)
                            .await
                            .map_err(|err| {
                                anyhow::anyhow!("coalesced scan OID-chunk fallback {path}: {err}")
                            })?;
                        seq.push(b);
                    }
                    seq
                }
            };
            // Metrics parity: one record per physical GET, at batch time.
            for ((range, buf), slot) in chunk_cold_ranges
                .iter()
                .zip(batched)
                .zip(chunk_cold_bytes.iter_mut())
            {
                record_get_physical(
                    path,
                    CacheTier::ResultPayload,
                    range.end - range.start,
                    trace_on,
                );
                *slot = Some(buf);
            }
            crate::observability::io_trace::drain_and_forward_read_ranges_metrics();
        }

        for (desc_i, (bi, locals)) in block_rows.iter().enumerate() {
            let desc = &chunk_descs[desc_i];
            let pre = match &chunk_slots[desc_i] {
                ChunkSlot::Cold(i) => Some(chunk_cold_bytes[*i].take().ok_or_else(|| {
                    anyhow::anyhow!("coalesced scan OID-chunk fetch {path}: cold chunk {i} missing")
                })?),
                ChunkSlot::SiteServed => None,
            };
            // ADR-065 Q3: same read-through cache class as the legacy OID path.
            let buf: Arc<[u8]> = if let Some(sc) = survivor_cache {
                match pre {
                    Some(mut pre) => sc
                        .get_or_fetch(
                            CacheKind::Other,
                            path,
                            desc.start,
                            desc.range_len,
                            || async {
                                Ok::<_, proximadb_storage_filesystem_types::FilesystemError>(
                                    std::mem::take(&mut pre),
                                )
                            },
                        )
                        .await
                        .map_err(|e| {
                            anyhow::anyhow!("coalesced scan OID-chunk fetch {path}: {e}")
                        })?,
                    None => {
                        // SiteServed (or a peek/consume race): the original
                        // baseline loader — records fire iff it truly runs.
                        sc.get_or_fetch(
                            CacheKind::Other,
                            path,
                            desc.start,
                            desc.range_len,
                            || async move {
                                let b = fs
                                    .read_range_resident(path, desc.start, desc.range_len)
                                    .await?;
                                record_get_physical(
                                    path,
                                    CacheTier::ResultPayload,
                                    desc.range_len,
                                    trace_on,
                                );
                                Ok(b)
                            },
                        )
                        .await
                        .map_err(|e| {
                            anyhow::anyhow!("coalesced scan OID-chunk fetch {path}: {e}")
                        })?
                    }
                }
            } else {
                match pre {
                    Some(b) => Arc::from(b),
                    None => {
                        let b = fs
                            .read_range_resident(path, desc.start, desc.range_len)
                            .await
                            .map_err(|e| {
                                anyhow::anyhow!("coalesced scan OID-chunk fetch {path}: {e}")
                            })?;
                        record_get_physical(
                            path,
                            CacheTier::ResultPayload,
                            desc.range_len,
                            trace_on,
                        );
                        Arc::from(b)
                    }
                }
            };
            if buf.len() as u64 != desc.range_len {
                anyhow::bail!(
                    "coalesced scan OID chunk fetch {path} block {bi} returned {} bytes, expected {}",
                    buf.len(),
                    desc.range_len
                );
            }
            let oids = proximadb_block_format::decode_str_chunk_checked(
                &buf,
                desc.encoding_id,
                desc.is_lz4,
                desc.row_count,
            )
            .map_err(|err| {
                anyhow::anyhow!("coalesced scan OID chunk decode {path} block {bi}: {err}")
            })?;
            for &local in locals {
                let bi = *bi;
                let oid = oids
                    .get(local)
                    .and_then(Option::as_ref)
                    .filter(|oid| !oid.is_empty())
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "coalesced scan OID chunk decode {path} block {bi} row {local} produced no identity"
                        )
                    })?;
                let g = block_start[bi] as usize + local;
                if oid_of.insert(g, oid.clone()).is_some() {
                    anyhow::bail!("coalesced scan OID row {g} resolved more than once");
                }
            }
        }
    } else {
        // TD-RDSTRAT-12 §3 round 4 (develop, verbatim): peek·batch·feed for the
        // legacy whole-block OID tail.
        let oid_policy = resolve_adaptive_range_policy(
            path,
            "region_d_topk",
            "PROXIMADB_PAX_COALESCE_GAP",
            "PROXIMADB_PAX_COALESCE_RANGE",
            defaults,
            |candidate| {
                estimate_coalesced_byte_ranges(
                    topk_blocks.iter().filter_map(|&index| {
                        footer
                            .blocks
                            .get(index)
                            .map(|block| (block.offset, block.offset + block.size as u64))
                    }),
                    candidate,
                )
            },
        );
        let oid_fetches = plan_coalesced_block_ranges(&footer, &topk_blocks, &oid_policy);
        // TD-RDSTRAT-12 §3 round 4: peek·batch·feed for the OID tail (mirror of
        // W1; plain exact-key seam — no parent tier here). Classification via the
        // L2-aware `is_exact_resident` (TD-IOBUDGET-3: a DRAM-only peek sent
        // L2-resident ranges into the billed wave); one bounded-concurrent
        // wave for the true-cold block ranges (D4 bound: min(INFLIGHT,N) ×
        // max_range_bytes ≤ 128 MiB transient).
        enum OidSlot {
            SiteServed,
            Cold(usize),
        }
        let mut oid_slots: Vec<OidSlot> = Vec::with_capacity(oid_fetches.len());
        let mut oid_cold_ranges: Vec<std::ops::Range<u64>> = Vec::new();
        for fetch in &oid_fetches {
            match survivor_cache {
                Some(sc)
                    if sc
                        .is_exact_resident(
                            CacheKind::Other,
                            path,
                            fetch.start,
                            fetch.end - fetch.start,
                        )
                        .await =>
                {
                    oid_slots.push(OidSlot::SiteServed);
                }
                _ => {
                    oid_slots.push(OidSlot::Cold(oid_cold_ranges.len()));
                    oid_cold_ranges.push(fetch.start..fetch.end);
                }
            }
        }
        let mut oid_cold_bytes: Vec<Option<Vec<u8>>> = vec![None; oid_cold_ranges.len()];
        if !oid_cold_ranges.is_empty() {
            let batched = match fs
                .read_ranges_prefetch_resident(path, oid_cold_ranges.clone())
                .await
            {
                Ok(bufs) => bufs,
                Err(_) => {
                    // Defensive fallback to the sequential baseline shape.
                    let mut seq = Vec::with_capacity(oid_cold_ranges.len());
                    for range in &oid_cold_ranges {
                        let b = fs
                            .read_range_resident(path, range.start, range.end - range.start)
                            .await
                            .map_err(|err| {
                                anyhow::anyhow!("coalesced scan OID fallback {path}: {err}")
                            })?;
                        seq.push(b);
                    }
                    seq
                }
            };
            // Metrics parity: the baseline loader records ONLY
            // `record_get(ResultPayload, …)` (never region bytes) — fire it here,
            // once per physical GET, and keep the Cold loaders silent.
            for ((range, buf), slot) in oid_cold_ranges
                .iter()
                .zip(batched)
                .zip(oid_cold_bytes.iter_mut())
            {
                record_get_physical(
                    path,
                    CacheTier::ResultPayload,
                    range.end - range.start,
                    trace_on,
                );
                *slot = Some(buf);
            }
            crate::observability::io_trace::drain_and_forward_read_ranges_metrics();
        }
        for (fetch_i, fetch) in oid_fetches.iter().enumerate() {
            let start = fetch.start;
            let range_len = fetch.end - fetch.start;
            let pre = match &oid_slots[fetch_i] {
                OidSlot::Cold(i) => Some(oid_cold_bytes[*i].take().ok_or_else(|| {
                    anyhow::anyhow!("coalesced scan OID fetch {path}: cold fetch {i} missing")
                })?),
                OidSlot::SiteServed => None,
            };
            // ADR-065 Q3: same read-through cache as survivors (OID ranges are also
            // immutable per segment + repeat across hot queries). `CacheKind::Other`
            // separates OID stats from survivor (QuantizedCodes) stats.
            let buf: Arc<[u8]> = if let Some(sc) = survivor_cache {
                match pre {
                    Some(mut pre) => sc
                        .get_or_fetch(CacheKind::Other, path, start, range_len, || async {
                            Ok::<_, proximadb_storage_filesystem_types::FilesystemError>(
                                std::mem::take(&mut pre),
                            )
                        })
                        .await
                        .map_err(|e| anyhow::anyhow!("coalesced scan OID fetch {path}: {e}"))?,
                    None => {
                        // SiteServed (or a peek/consume race): the original
                        // baseline loader — records fire iff it truly runs.
                        sc.get_or_fetch(CacheKind::Other, path, start, range_len, || async move {
                            let b = fs.read_range_resident(path, start, range_len).await?;
                            record_get_physical(
                                path,
                                CacheTier::ResultPayload,
                                range_len,
                                trace_on,
                            );
                            Ok(b)
                        })
                        .await
                        .map_err(|e| anyhow::anyhow!("coalesced scan OID fetch {path}: {e}"))?
                    }
                }
            } else {
                match pre {
                    Some(b) => Arc::from(b),
                    None => {
                        let b = fs
                            .read_range_resident(path, start, range_len)
                            .await
                            .map_err(|e| anyhow::anyhow!("coalesced scan OID fetch {path}: {e}"))?;
                        record_get_physical(path, CacheTier::ResultPayload, range_len, trace_on);
                        Arc::from(b)
                    }
                }
            };
            for &bi in &fetch.blocks {
                let b = footer.blocks.get(bi).ok_or_else(|| {
                    anyhow::anyhow!("coalesced scan OID block {bi} is missing from footer")
                })?;
                let rel = b.offset.checked_sub(fetch.start).ok_or_else(|| {
                    anyhow::anyhow!(
                        "coalesced scan OID block decode {path} block {bi}: offset precedes fetch"
                    )
                })? as usize;
                let end = rel.checked_add(b.size as usize).ok_or_else(|| {
                    anyhow::anyhow!(
                        "coalesced scan OID block decode {path} block {bi}: extent overflows"
                    )
                })?;
                if end > buf.len() {
                    anyhow::bail!(
                        "coalesced scan OID block decode {path} block {bi}: extent {rel}..{end} exceeds fetched {} bytes",
                        buf.len()
                    );
                }
                resolve_block_oids(
                    path,
                    bi,
                    &buf[rel..end],
                    &block_rows,
                    &block_start,
                    &mut oid_of,
                )?;
            }
        }
    }

    // TD-RDSTRAT-13 PR-B: Region-D fetch+decode wall recorded at the boundary
    // where all top-k OIDs are resolved.
    {
        let us = region_d_started.elapsed().as_micros() as u64;
        crate::observability::io_trace::record_region_d_fetch_decode_us(us);
        crate::storage::engines::sst::metrics::record_region_d_fetch_decode_us(us);
    }

    // 6. Build the top-k hits in nearest-first order (from `scored`); step 7
    //    canonicalizes the rank scores.
    let mut hits: Vec<CascadeHit> = Vec::with_capacity(top_k_rows.len());
    for (g, dist) in scored.iter().take(k) {
        let oid = oid_of
            .get(g)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("coalesced scan top-k row {g} has no resolved OID"))?;
        hits.push(CascadeHit {
            oid,
            distance: *dist,
            vector: None,
            position: *g as u32,
        });
    }

    // 7. Finalize global top-k (nearest-first).
    hits.sort_by(|a, b| {
        a.distance
            .partial_cmp(&b.distance)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    hits.truncate(k);
    for hit in &mut hits {
        hit.distance = canonical_score_from_rank_score(metric, hit.distance);
    }
    Ok(Some(hits))
}

#[cfg(test)]
#[path = "segment_format_tests.rs"]
mod tests;
