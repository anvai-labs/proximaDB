//! Conditional current-object reads. The host supplies an authorized handle
//! and an identity from publication. A pin cannot grant access or select history.
use crate::{FileSystem, FilesystemError, FsResult, decode_parallelism, read_physical_ranges};
use bytes::Bytes;
use std::{fmt, ops::Range};

#[derive(Clone, PartialEq, Eq)]
pub enum ObjectCondition {
    ETag(String),
    GcsGeneration(i64),
}

impl fmt::Debug for ObjectCondition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::ETag(_) => "ETag",
            Self::GcsGeneration(_) => "GcsGeneration",
        })
    }
}

#[derive(Clone)]
pub struct PinnedObject {
    path: String,
    size: u64,
    condition: ObjectCondition,
}

impl fmt::Debug for PinnedObject {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PinnedObject")
            .field("size", &self.size)
            .field("condition", &self.condition)
            .finish_non_exhaustive()
    }
}

/// Only the checked reader can construct a request. The range is half-open.
#[derive(Debug, Clone, Copy)]
pub struct PinnedRange<'a> {
    pin: &'a PinnedObject,
    start: u64,
    end: u64,
}

impl<'a> PinnedRange<'a> {
    pub fn pin(self) -> &'a PinnedObject {
        self.pin
    }
    pub fn range(self) -> Range<u64> {
        self.start..self.end
    }
    pub fn range_header(self) -> String {
        format!("bytes={}-{}", self.start, self.end - 1)
    }
    pub fn content_range(self) -> String {
        format!("bytes {}-{}/{}", self.start, self.end - 1, self.pin.size)
    }
}

fn invalid() -> FilesystemError {
    FilesystemError::InvalidOperation("invalid conditional object or range".into())
}

impl PinnedObject {
    /// One strong, quoted HTTP entity tag. Opaque to both S3 and Azure.
    pub fn etag(path: &str, size: u64, tag: &str) -> FsResult<Self> {
        let opaque = tag
            .strip_prefix('"')
            .and_then(|t| t.strip_suffix('"'))
            .ok_or_else(invalid)?;
        if opaque.is_empty() || !opaque.bytes().all(|b| b.is_ascii_graphic() && b != b'"') {
            return Err(invalid());
        }
        Self::new(path, size, ObjectCondition::ETag(tag.into()))
    }

    pub fn generation(path: &str, size: u64, generation: i64) -> FsResult<Self> {
        if generation <= 0 {
            return Err(invalid());
        }
        Self::new(path, size, ObjectCondition::GcsGeneration(generation))
    }

    fn new(path: &str, size: u64, condition: ObjectCondition) -> FsResult<Self> {
        let (scheme, rest) = path.split_once("://").ok_or_else(invalid)?;
        let valid = match condition {
            ObjectCondition::ETag(_) => {
                matches!(scheme, "s3" | "s3a" | "az" | "azure" | "abfs" | "adls")
            }
            ObjectCondition::GcsGeneration(_) => matches!(scheme, "gs" | "gcs"),
        };
        // Admit only unambiguous object paths. Never let an SDK normalize
        // a path to a different key under the same validator.
        let (bucket, _) = rest.split_once('/').ok_or_else(invalid)?;
        if !valid
            || !bucket
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-._".contains(&b))
            || rest.contains(['?', '#', '\\', '%'])
            || rest.chars().any(char::is_control)
            || rest.split('/').any(|s| matches!(s, "" | "." | ".."))
        {
            return Err(invalid());
        }
        Ok(Self {
            path: path.into(),
            size,
            condition,
        })
    }

    pub fn path(&self) -> &str {
        &self.path
    }
    pub fn size(&self) -> u64 {
        self.size
    }
    pub fn condition(&self) -> &ObjectCondition {
        &self.condition
    }

    fn check(&self, range: &Range<u64>) -> FsResult<usize> {
        if range.end > self.size {
            return Err(invalid());
        }
        let len = range.end.checked_sub(range.start).ok_or_else(invalid)?;
        isize::try_from(len)
            .map(|n| n as usize)
            .map_err(|_| invalid())
    }

    pub async fn read(&self, fs: &dyn FileSystem, range: Range<u64>) -> FsResult<Bytes> {
        let len = self.check(&range)?;
        if len == 0 {
            return Ok(Bytes::new());
        }
        let data = fs
            .read_pinned_range(PinnedRange {
                pin: self,
                start: range.start,
                end: range.end,
            })
            .await?;
        if data.len() != len {
            return Err(invalid());
        }
        Ok(data)
    }

    /// Plan within one identity, then slice validated buffers in caller order.
    pub async fn read_ranges(
        &self,
        fs: &dyn FileSystem,
        ranges: &[Range<u64>],
    ) -> FsResult<Vec<Bytes>> {
        for range in ranges {
            self.check(range)?;
        }
        let plan = fs.plan_read_ranges(ranges)?;
        self.execute(fs, ranges, plan, decode_parallelism()).await
    }

    /// Use the host's existing growth and parallelism limits for this wave.
    pub async fn read_budgeted_ranges(
        &self,
        fs: &dyn FileSystem,
        ranges: &[Range<u64>],
        policy: crate::RangeCoalescePolicy,
        gap_budget: u64,
        inflight: usize,
    ) -> FsResult<Vec<Bytes>> {
        for range in ranges {
            self.check(range)?;
        }
        let plan =
            crate::read_ranges_plan::coalesce_ranges_budgeted(ranges, Some(policy), gap_budget)?;
        self.execute(fs, ranges, plan, inflight).await
    }

    async fn execute(
        &self,
        fs: &dyn FileSystem,
        ranges: &[Range<u64>],
        plan: crate::read_ranges_plan::RangePlan,
        inflight: usize,
    ) -> FsResult<Vec<Bytes>> {
        for range in &plan.physical {
            self.check(range)?;
        }
        if plan.mapping.len() != ranges.len() {
            return Err(invalid());
        }
        for (slice, logical) in plan.mapping.iter().zip(ranges) {
            if let Some(i) = slice.physical {
                let physical = plan.physical.get(i).ok_or_else(invalid)?;
                if physical.start.checked_add(slice.offset as u64) != Some(logical.start)
                    || logical.end > physical.end
                    || slice.len as u64 != logical.end - logical.start
                {
                    return Err(invalid());
                }
            } else if !logical.is_empty() {
                return Err(invalid());
            }
        }
        let buffers = read_physical_ranges(plan.physical, inflight, |offset, length| {
            self.read(fs, offset..offset + length)
        })
        .await?;
        Ok(plan
            .mapping
            .into_iter()
            .map(|s| match s.physical {
                Some(i) => buffers[i].slice(s.offset..s.offset + s.len),
                None => Bytes::new(),
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::read_ranges_coalescing_tests::{CountingFake, EofMode};
    use crate::{RangeCoalescePolicy, testing::SyncRecorder};
    use futures::executor::block_on;

    fn pin() -> PinnedObject {
        PinnedObject::etag("s3://bucket/part", 10, "\"v1\"").unwrap()
    }

    #[test]
    fn reject_ambiguous_identity_and_path_before_dispatch() {
        for tag in [
            "",
            "*",
            "W/\"w\"",
            "\"\"",
            "raw",
            "\"a\", \"b\"",
            "\"x\r\n\"",
        ] {
            assert!(PinnedObject::etag("az://b/o", 10, tag).is_err());
        }
        for uri in [
            "s3://b//part",
            "s3://b/../o",
            "gs://b/o",
            "s3://b/p?v=1",
            "file:///o",
        ] {
            assert!(PinnedObject::etag(uri, 10, "\"v1\"").is_err());
        }
        assert!(PinnedObject::generation("s3://b/k", 10, 5).is_err());
        assert!(PinnedObject::generation("gs://b/k", 10, 0).is_err());
        assert!(PinnedObject::generation("gs://b/k", 10, -1).is_err());
        assert!(!format!("{:?}", pin()).contains("v1"));
        assert!(!format!("{:?}", pin()).contains("bucket"));
    }

    #[test]
    fn unsupported_or_short_never_degrades_to_ordinary_bytes() {
        let fs = SyncRecorder::default();
        assert!(matches!(
            block_on(pin().read(&fs, 0..1)),
            Err(FilesystemError::InvalidOperation(_))
        ));
        let short = CountingFake::new(6, EofMode::Clamp, None);
        assert!(block_on(pin().read(&short, 4..8)).is_err());
        assert!(block_on(pin().read_ranges(&short, &[0..2, 4..8])).is_err());
    }

    #[test]
    fn preflight_entire_wave_and_skip_empty_ranges() {
        let fs = CountingFake::new(10, EofMode::Error, None);
        for invalid in [Range { start: 8, end: 4 }, 10..11, 11..11, 1..u64::MAX] {
            assert!(block_on(pin().read_ranges(&fs, &[0..3, invalid])).is_err());
        }
        let empty = block_on(pin().read_ranges(&fs, &[0..0, 10..10])).unwrap();
        assert_eq!(empty, [Bytes::new(), Bytes::new()]);
        assert!(fs.calls().is_empty());
    }

    #[test]
    fn fault_wrapper_preserves_conditional_reads_outside_fault_scope() {
        let fs = crate::faults::FaultInjectingFileSystem::new(std::sync::Arc::new(
            CountingFake::new(10, EofMode::Error, None),
        ));
        assert_eq!(&block_on(pin().read(&fs, 2..5)).unwrap()[..], &[2, 3, 4]);
    }

    #[test]
    fn factory_budget_caps_growth_without_reordering_or_copying() {
        let fs = CountingFake::new(10, EofMode::Error, None);
        let policy = RangeCoalescePolicy {
            max_gap_bytes: 3,
            max_merged_bytes: 10,
        };
        let buffers =
            block_on(pin().read_budgeted_ranges(&fs, &[6..8, 0..2, 3..5], policy, 1, 1)).unwrap();
        assert_eq!(fs.calls(), [(0, 5), (6, 2)]);
        assert_eq!(&buffers[0][..], &[6, 7]);
        assert_eq!(buffers[2].as_ptr(), buffers[1].as_ptr().wrapping_add(3));
    }

    #[test]
    fn reordered_duplicate_and_overlapping_ranges_share_one_physical_buffer() {
        let fs = CountingFake::new(
            10,
            EofMode::Error,
            Some(RangeCoalescePolicy {
                max_gap_bytes: 1,
                max_merged_bytes: 10,
            }),
        );
        let output = block_on(pin().read_ranges(&fs, &[5..7, 1..4, 5..7, 3..6, 9..9])).unwrap();
        assert_eq!(fs.calls(), [(1, 6)]);
        assert_eq!(&output[0][..], &[5, 6]);
        assert_eq!(&output[1][..], &[1, 2, 3]);
        assert_eq!(output[2].as_ptr(), output[0].as_ptr());
        assert_eq!(output[3].as_ptr(), output[1][2..].as_ptr());
        assert!(output[4].is_empty());
    }
}
