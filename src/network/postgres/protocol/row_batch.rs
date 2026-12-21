//! One response or portal page. Drop unsent bytes on cancellation.
const TARGET: usize = 32 * 1024;

#[derive(Default)]
pub(super) struct RowBatch(Vec<u8>);

impl RowBatch {
    /// Return true once the write target is reached. Never split a DataRow.
    pub(super) fn append(&mut self, cells: &[Option<Vec<u8>>]) -> bool {
        let payload = 6 + cells
            .iter()
            .map(|v| 4 + v.as_ref().map_or(0, Vec::len))
            .sum::<usize>();
        self.0.push(b'D');
        self.0.extend_from_slice(&(payload as i32).to_be_bytes());
        self.0
            .extend_from_slice(&(cells.len() as i16).to_be_bytes());
        for value in cells {
            let len = value.as_ref().map_or(-1, |v| v.len() as i32);
            self.0.extend_from_slice(&len.to_be_bytes());
            if let Some(bytes) = value {
                self.0.extend_from_slice(bytes);
            }
        }
        self.0.len() >= TARGET
    }

    pub(super) fn bytes(&self) -> &[u8] {
        &self.0
    }

    pub(super) fn clear(&mut self) {
        self.0.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_frames_preserve_binary_null_empty_and_order() {
        let mut b = RowBatch::default();
        assert!(!b.append(&[Some(vec![0, 255]), None, Some(vec![])]));
        assert!(!b.append(&[]));
        assert_eq!(
            b.bytes(),
            b"D\0\0\0\x14\0\x03\0\0\0\x02\0\xff\xff\xff\xff\xff\0\0\0\0D\0\0\0\x06\0\0"
        );
        b.clear();
        assert!(b.bytes().is_empty());
    }

    #[test]
    fn threshold_and_oversize_keep_rows_whole() {
        let mut b = RowBatch::default();
        for n in [TARGET - 1, TARGET, TARGET + 1024] {
            assert_eq!(b.append(&[Some(vec![7; n - 11])]), n >= TARGET);
            assert_eq!(b.bytes().len(), n);
            b.clear();
        }
    }
}
