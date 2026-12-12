//! Restartable file ownership for an already authorized, immutable static export.
//! The host verifies the run, authenticates dispatch and fences sink attempts.

use std::ops::Range;
use std::sync::Arc;
use std::task::Poll;

use arrow_array::RecordBatch;
use futures::stream::{self, BoxStream};
use futures::{StreamExt, TryStreamExt};
use object_store::path::Path;
use proximadb_kernel::error::StorageError;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{IcebergObjectStoreBridge, PinnedIcebergReader, read_err};

/// Extracted by the host from one verified static main assignment. The digest
/// covers the entire winning record, including its installation and run ID.
#[derive(Clone, Copy)]
pub struct StaticRunInput<'a> {
    pub assignment_sha256: [u8; 32],
    pub alias: &'a str,
    pub table_uuid: uuid::Uuid,
    pub snapshot_id: i64,
    pub schema_id: i32,
    pub metadata_sha256: [u8; 32],
    pub field_ids: &'a [i32],
}

/// A drift check, never an access grant. Only accept the scheduler's assigned ticket.
#[derive(Clone, Debug, Serialize, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PinnedSplit {
    ordinal: u64,
    witness: [u8; 32],
}

type Check = Arc<dyn Fn() -> Result<(), StorageError> + Send + Sync>;

/// One reopened immutable file inventory. Workers can vary batch size without
/// moving file ownership. Dropping a stream drops all outstanding reader work.
pub struct PinnedSplitPlan {
    reader: Arc<PinnedIcebergReader>,
    projection: Vec<usize>,
    fingerprint: [u8; 32],
    count: usize,
    check: Check,
}

fn frame(hash: &mut Sha256, value: &[u8]) {
    hash.update((value.len() as u64).to_be_bytes());
    hash.update(value);
}

impl IcebergObjectStoreBridge {
    /// The caller supplies an independently confined store, root, metadata URI
    /// and live tenant check. Reauthorize on each attempt. The check gates plan
    /// admission, data-file openings, stream polls, delivery and EOF. A pending
    /// read requires the host to drop the stream for immediate cancellation.
    /// Version 1 admits the metadata object's current main snapshot with a
    /// single schema. The host guarantees immutable objects through all retries.
    pub async fn open_assigned_splits(
        &self,
        table: &Path,
        metadata_uri: &str,
        input: &StaticRunInput<'_>,
        target: usize,
        check: impl Fn() -> Result<(), StorageError> + Send + Sync + 'static,
    ) -> Result<PinnedSplitPlan, StorageError> {
        check()?;
        if target == 0 || input.alias.trim().is_empty() || input.schema_id < 0 {
            return Err(read_err("split plan", "invalid target, alias or schema"));
        }
        let reader = self
            .open_reader_for_input(table, metadata_uri, None, Some(input))
            .await?;
        check()?;
        let projection = reader.projection_indices(input.field_ids)?;
        let files = &reader.snapshot().plan.files;
        let count = target.min(files.data_files.len());
        let fingerprint = fingerprint(input, metadata_uri, files, count);
        Ok(PinnedSplitPlan {
            reader: Arc::new(reader),
            projection,
            fingerprint,
            count,
            check: Arc::new(check),
        })
    }
}

pub(crate) fn fingerprint(
    input: &StaticRunInput<'_>,
    metadata_uri: &str,
    files: &crate::IcebergSnapshotFiles,
    count: usize,
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"proximadb/iceberg-static-splits/v1\0");
    h.update(input.assignment_sha256);
    frame(&mut h, input.alias.as_bytes());
    h.update(input.metadata_sha256);
    frame(&mut h, metadata_uri.as_bytes());
    h.update((count as u64).to_be_bytes());
    h.update((input.field_ids.len() as u64).to_be_bytes());
    for id in input.field_ids {
        h.update(id.to_be_bytes());
    }
    h.update((files.data_files.len() as u64).to_be_bytes());
    for file in &files.data_files {
        frame(&mut h, file.as_ref().as_bytes());
    }
    h.update((files.deletion_vectors.len() as u64).to_be_bytes());
    for dv in &files.deletion_vectors {
        frame(&mut h, dv.data_file.as_ref().as_bytes());
        frame(&mut h, dv.puffin_file.as_ref().as_bytes());
        for value in [
            dv.content_offset,
            dv.content_size_in_bytes,
            dv.puffin_file_size_in_bytes,
            dv.cardinality,
        ] {
            h.update(value.to_be_bytes());
        }
    }
    h.finalize().into()
}

fn range(files: usize, count: usize, index: usize) -> Range<usize> {
    let width = files / count;
    let extra = files % count;
    let start = index * width + index.min(extra);
    start..start + width + usize::from(index < extra)
}

impl PinnedSplitPlan {
    fn ticket(&self, ordinal: u64) -> PinnedSplit {
        let mut hash = Sha256::new();
        hash.update(self.fingerprint);
        hash.update(ordinal.to_be_bytes());
        PinnedSplit {
            ordinal,
            witness: hash.finalize().into(),
        }
    }

    /// Emit each nonempty range exactly once. Empty inventories have no tickets.
    pub fn tickets(&self) -> impl ExactSizeIterator<Item = PinnedSplit> + '_ {
        (0..self.count).map(|i| self.ticket(i as u64))
    }

    /// Preflight before enumeration, including when no file tickets exist.
    /// The host must also validate the types expected by its operator.
    pub fn file_summary_schema(&self) -> Result<arrow_schema::Schema, StorageError> {
        (self.check)()?;
        self.validate_file_layout()?;
        self.reader
            .schema()
            .project(&self.projection)
            .map_err(|e| read_err("projected schema", e))
    }

    fn validate_file_layout(&self) -> Result<(), StorageError> {
        if !self.reader.has_file_context() {
            return Err(read_err("split proof", "requires unpartitioned v3"));
        }
        if self.count != self.reader.snapshot().plan.files.data_files.len() {
            return Err(read_err(
                "split proof",
                "requires exactly one file per ticket",
            ));
        }
        Ok(())
    }

    fn validate(&self, split: &PinnedSplit) -> Result<(), StorageError> {
        (self.check)()?;
        if split.ordinal >= self.count as u64 || self.ticket(split.ordinal) != *split {
            return Err(read_err("split scan", "changed split"));
        }
        Ok(())
    }

    /// Return the physical identity of exactly one file under a current ticket.
    /// content must resolve each bridge-relative path to the trusted digest of
    /// the immutable object for this publication. The host adds tenant, grant,
    /// execution semantics and implementation identity before any cache lookup.
    pub fn file_proof(
        &self,
        split: &PinnedSplit,
        content: impl FnMut(&Path) -> Option<[u8; 32]>,
    ) -> Result<[u8; 32], StorageError> {
        self.validate(split)?;
        self.validate_file_layout()?;
        let proof = self
            .reader
            .file_proof(split.ordinal as usize, &self.projection, content)?;
        (self.check)()?;
        Ok(proof)
    }

    /// The host discards any staged batches on error, cancellation or loss
    /// of ownership. A subsequent attempt starts at the first assigned file.
    pub fn scan(
        &self,
        split: &PinnedSplit,
        batch_size: usize,
    ) -> Result<BoxStream<'static, Result<RecordBatch, StorageError>>, StorageError> {
        self.validate(split)?;
        if batch_size == 0 {
            return Err(read_err("split scan", "invalid batch size"));
        }
        let reader = self.reader.clone();
        let projection = self.projection.clone();
        let check = self.check.clone();
        let files = range(
            reader.snapshot().plan.files.data_files.len(),
            self.count,
            split.ordinal as usize,
        );
        let batches = stream::iter(files)
            .map(move |i| {
                check()?;
                reader.scan_files(i..i + 1, Some(&projection), batch_size)
            })
            .try_flatten()
            .boxed();
        let mut source = Some(batches);
        let check = self.check.clone();
        Ok(stream::poll_fn(move |cx| {
            let Some(active) = source.as_mut() else {
                return Poll::Ready(None);
            };
            let result = match check() {
                Err(error) => Some(Err(error)),
                Ok(()) => match active.poll_next_unpin(cx) {
                    Poll::Pending => return Poll::Pending,
                    Poll::Ready(Some(Ok(batch))) => Some(check().map(|()| batch)),
                    Poll::Ready(None) => check().err().map(Err),
                    Poll::Ready(error) => error,
                },
            };
            if !matches!(result, Some(Ok(_))) {
                source = None;
            }
            Poll::Ready(result)
        })
        .boxed())
    }
}

#[test]
fn balanced_ranges_cover_each_file_once() {
    for files in 0..100 {
        for target in 1..105 {
            let count = target.min(files);
            let mut next = 0;
            for index in 0..count {
                let owned = range(files, count, index);
                assert_eq!(owned.start, next);
                assert!(!owned.is_empty());
                next = owned.end;
            }
            assert_eq!(next, files);
        }
    }
}
