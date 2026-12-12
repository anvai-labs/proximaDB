//! Reuse integrity evidence from a complete, checksum-verified block read.
use std::ops::Range;

use anyhow::{Result, ensure};

use super::{PaxBlockReader, decode_str_chunk_checked};
use crate::{ColumnRole, HEADER_SIZE, col_id};

/// Metadata only. The caller must bind this to the same immutable object,
/// block and column for its entire lifetime. CRC32 detects accidental damage.
#[derive(Clone, Debug)]
pub struct VerifiedTextStripe {
    start: u32,
    len: u32,
    rows: u32,
    checksum: u32,
    encoding: u8,
    lz4: bool,
}

impl PaxBlockReader<'_> {
    /// Capture an OID or typed text stripe after `open` verified the block.
    /// Properties may require residual reconstruction and are ineligible.
    pub fn verified_text_stripe(&self, column: i32) -> Result<Option<VerifiedTextStripe>> {
        let mut matches = self.columns.iter().filter(|m| m.column_id == column);
        let Some(meta) = matches.next() else {
            return Ok(None);
        };
        if meta.data_type_id != 0xff
            || !((column == col_id::OID && meta.role == ColumnRole::Identity)
                || (column >= col_id::USER_BASE && meta.role == ColumnRole::UserDefined))
        {
            return Ok(None);
        }
        ensure!(matches.next().is_none(), "ambiguous text column {column}");
        let rows = self.row_count();
        ensure!(
            self.header.block_size as usize == self.data.len()
                && self.header.row_count == rows
                && meta.null_count <= rows,
            "inconsistent text block metadata"
        );
        let start = meta.stripe_offset;
        let end = start
            .checked_add(meta.stripe_len)
            .ok_or_else(|| anyhow::anyhow!("text stripe extent overflow"))?;
        ensure!(
            start as usize >= HEADER_SIZE
                && end <= self.footer.col_footer_offset
                && (meta.stripe_len != 0 || meta.null_count == rows),
            "invalid text stripe extent"
        );
        let bytes = self
            .data
            .get(start as usize..end as usize)
            .ok_or_else(|| anyhow::anyhow!("text stripe outside block"))?;
        Ok(Some(VerifiedTextStripe {
            start,
            len: meta.stripe_len,
            rows,
            checksum: crc32fast::hash(bytes),
            encoding: meta.encoding_id,
            lz4: meta.is_lz4_compressed,
        }))
    }
}

impl VerifiedTextStripe {
    /// Block-relative, half-open extent. An empty range is an elided all-null column.
    pub fn range(&self) -> Range<u64> {
        let start = u64::from(self.start);
        start..start + u64::from(self.len)
    }

    /// Fail closed on truncation, corruption or an unexpected number of rows.
    pub fn decode(&self, bytes: &[u8]) -> Result<Vec<Option<String>>> {
        ensure!(
            bytes.len() == self.len as usize,
            "text stripe length mismatch"
        );
        ensure!(
            crc32fast::hash(bytes) == self.checksum,
            "text stripe checksum mismatch"
        );
        let rows = self.rows as usize;
        if bytes.is_empty() {
            return Ok(vec![None; rows]);
        }
        let values = decode_str_chunk_checked(bytes, self.encoding, self.lz4, rows)?;
        ensure!(values.len() == rows, "text stripe row count mismatch");
        Ok(values)
    }
}
