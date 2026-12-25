//! Encrypted file format, version 2: sealed chunks that can be read by range.
//!
//! ```text
//! +-----------------+---------+---------+-----+--------------+
//! | header (64 B)   | chunk 0 | chunk 1 | ... | last chunk   |
//! +-----------------+---------+---------+-----+--------------+
//! ```
//!
//! Every chunk is `chunk_size` plaintext bytes (the last one may be shorter)
//! followed by a 16-byte AES-256-GCM tag, so a plaintext range maps to a
//! ciphertext range by arithmetic.
//!
//! * The file key is `HKDF-SHA256(salt = random per file, key = data key,
//!   info = label || context)`. A fresh key per file makes the chunk counter a
//!   safe nonce. `context` binds the file to the identity its caller expects.
//! * The nonce is the chunk number and a last-chunk flag, and the whole header
//!   is authenticated with every chunk. Changing the header, or truncating,
//!   extending, reordering or swapping chunks, fails to open.
//! * An empty file has one empty last chunk, so its header is authenticated too.
//!
//! Version 1 (`file_encryption.rs`) has the same magic and `1` in the version
//! byte. This module knows nothing about where the data key comes from.

use std::ops::Range;

use anyhow::{Result, anyhow, bail, ensure};
use hkdf::Hkdf;
use rand::Rng;
use rayon::prelude::*;
use sha2::Sha256;

use super::{
    decrypt_data_with_nonce_and_aad, encrypt_data_with_nonce_and_aad, nonce_size, tag_size,
};

/// Bytes of the fixed header.
pub const HEADER_LEN: usize = 64;
/// Plaintext bytes of every chunk but the last.
pub const DEFAULT_CHUNK_SIZE: u32 = 64 * 1024;

const MAGIC: [u8; 4] = *b"PEDE";
const VERSION: u8 = 2;
const ALGORITHM_AES_256_GCM: u8 = 1;
const MAX_CHUNK_SIZE: u32 = 16 * 1024 * 1024;
const SALT_LEN: usize = 28;
const FILE_KEY_LABEL: &[u8] = b"proximadb/sealed-file/v2\0";

/// Random name of the data key that sealed a file. It is not secret.
pub type KeyId = [u8; 16];

/// Whether `prefix` (at least five bytes) starts a version 2 file.
pub fn is_sealed(prefix: &[u8]) -> bool {
    prefix.get(..4) == Some(&MAGIC[..]) && prefix.get(4) == Some(&VERSION)
}

/// The fixed header. Its fields can be trusted only after a chunk was opened.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SealedHeader {
    key_id: KeyId,
    chunk_size: u32,
    plaintext_len: u64,
    salt: [u8; SALT_LEN],
}

/// The part of a sealed file that answers one plaintext range.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkSpan {
    chunks: Range<u32>,
    /// Bytes to fetch from the stored file.
    pub stored: Range<u64>,
    skip: usize,
    len: usize,
}

impl SealedHeader {
    /// Name of the data key that sealed the file.
    pub fn key_id(&self) -> KeyId {
        self.key_id
    }

    /// Size of the file before encryption.
    pub fn plaintext_len(&self) -> u64 {
        self.plaintext_len
    }

    /// Size of the file as stored.
    pub fn stored_len(&self) -> u64 {
        HEADER_LEN as u64 + self.plaintext_len + u64::from(self.chunk_count()) * tag_size() as u64
    }

    fn chunk_count(&self) -> u32 {
        // `check` bounds this to u32.
        self.plaintext_len
            .div_ceil(u64::from(self.chunk_size))
            .max(1) as u32
    }

    fn check(&self) -> Result<()> {
        ensure!(
            (1..=MAX_CHUNK_SIZE).contains(&self.chunk_size),
            "sealed file has an invalid chunk size {}",
            self.chunk_size
        );
        ensure!(
            self.plaintext_len.div_ceil(u64::from(self.chunk_size)) <= u64::from(u32::MAX),
            "sealed file of {} bytes has too many chunks",
            self.plaintext_len
        );
        Ok(())
    }

    fn to_bytes(&self) -> [u8; HEADER_LEN] {
        let mut out = [0u8; HEADER_LEN];
        out[..4].copy_from_slice(&MAGIC);
        out[4] = VERSION;
        out[5] = ALGORITHM_AES_256_GCM;
        out[8..24].copy_from_slice(&self.key_id);
        out[24..28].copy_from_slice(&self.chunk_size.to_le_bytes());
        out[28..36].copy_from_slice(&self.plaintext_len.to_le_bytes());
        out[36..36 + SALT_LEN].copy_from_slice(&self.salt);
        out
    }

    /// Read the header from the first [`HEADER_LEN`] bytes of a file.
    pub fn parse(prefix: &[u8]) -> Result<Self> {
        let bytes: &[u8; HEADER_LEN] = prefix
            .first_chunk()
            .ok_or_else(|| anyhow!("sealed file is shorter than its header"))?;
        ensure!(is_sealed(bytes), "not a version {VERSION} sealed file");
        let mut salt = [0u8; SALT_LEN];
        salt.copy_from_slice(&bytes[36..36 + SALT_LEN]);
        let mut key_id = KeyId::default();
        key_id.copy_from_slice(&bytes[8..24]);
        let word = |at: usize| {
            u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
        };
        let header = Self {
            key_id,
            chunk_size: word(24),
            plaintext_len: u64::from(word(28)) | (u64::from(word(32)) << 32),
            salt,
        };
        // Reserved bytes and the algorithm must be exactly what we write.
        ensure!(
            header.to_bytes() == *bytes,
            "sealed file header has unknown fields"
        );
        header.check()?;
        Ok(header)
    }

    /// The stored bytes needed for `range`, clamped to the file. `None` when
    /// the clamped range is empty.
    pub fn span(&self, range: Range<u64>) -> Option<ChunkSpan> {
        let end = range.end.min(self.plaintext_len);
        if range.start >= end {
            return None;
        }
        let chunk = u64::from(self.chunk_size);
        let chunks = (range.start / chunk) as u32..end.div_ceil(chunk) as u32;
        Some(ChunkSpan {
            stored: self.chunk_start(chunks.start)..self.chunk_start(chunks.end),
            skip: (range.start % chunk) as usize,
            len: (end - range.start) as usize,
            chunks,
        })
    }

    /// Offset of a chunk in the stored file; the file's end for `chunk_count`.
    fn chunk_start(&self, index: u32) -> u64 {
        let stride = u64::from(self.chunk_size) + tag_size() as u64;
        (HEADER_LEN as u64 + u64::from(index) * stride).min(self.stored_len())
    }

    fn file_key(&self, data_key: &[u8; 32], context: &[u8]) -> Result<[u8; 32]> {
        let mut key = [0u8; 32];
        Hkdf::<Sha256>::new(Some(&self.salt[..]), data_key)
            .expand_multi_info(&[FILE_KEY_LABEL, context], &mut key)
            .map_err(|e| anyhow!("file key derivation failed: {e}"))?;
        Ok(key)
    }

    fn nonce(&self, index: u32) -> [u8; nonce_size()] {
        let mut nonce = [0u8; nonce_size()];
        nonce[..4].copy_from_slice(&index.to_be_bytes());
        nonce[11] = u8::from(index + 1 == self.chunk_count());
        nonce
    }

    /// Open the chunks fetched for `span` and return the requested bytes.
    pub fn open_span(
        &self,
        data_key: &[u8; 32],
        context: &[u8],
        span: &ChunkSpan,
        stored: &[u8],
    ) -> Result<Vec<u8>> {
        let mut plain = self.open_chunks(data_key, context, span.chunks.clone(), stored)?;
        plain.truncate(span.skip + span.len);
        plain.drain(..span.skip);
        Ok(plain)
    }

    fn open_chunks(
        &self,
        data_key: &[u8; 32],
        context: &[u8],
        chunks: Range<u32>,
        stored: &[u8],
    ) -> Result<Vec<u8>> {
        let expected = self.chunk_start(chunks.end) - self.chunk_start(chunks.start);
        ensure!(
            stored.len() as u64 == expected,
            "sealed chunks {chunks:?} are {} bytes, expected {expected}",
            stored.len()
        );
        let key = self.file_key(data_key, context)?;
        let aad = self.to_bytes();
        let opened: Result<Vec<Vec<u8>>> = stored
            .par_chunks(self.chunk_size as usize + tag_size())
            .enumerate()
            .map(|(i, sealed)| {
                let index = chunks.start + i as u32;
                decrypt_data_with_nonce_and_aad(&key, sealed, &self.nonce(index), &aad)
                    .map_err(|e| anyhow!("sealed chunk {index}: {e}"))
            })
            .collect();
        Ok(opened?.concat())
    }
}

/// Seal `plaintext` under `data_key`, bound to `context`.
pub fn seal(
    data_key: &[u8; 32],
    key_id: KeyId,
    context: &[u8],
    plaintext: &[u8],
) -> Result<Vec<u8>> {
    seal_with_chunk_size(data_key, key_id, context, plaintext, DEFAULT_CHUNK_SIZE)
}

fn seal_with_chunk_size(
    data_key: &[u8; 32],
    key_id: KeyId,
    context: &[u8],
    plaintext: &[u8],
    chunk_size: u32,
) -> Result<Vec<u8>> {
    let mut salt = [0u8; SALT_LEN];
    rand::thread_rng().fill(&mut salt);
    let header = SealedHeader {
        key_id,
        chunk_size,
        plaintext_len: plaintext.len() as u64,
        salt,
    };
    header.check()?;
    let key = header.file_key(data_key, context)?;
    let aad = header.to_bytes();
    let sealed: Result<Vec<Vec<u8>>> = (0..header.chunk_count())
        .into_par_iter()
        .map(|index| {
            let start = index as usize * chunk_size as usize;
            let end = plaintext.len().min(start + chunk_size as usize);
            encrypt_data_with_nonce_and_aad(
                &key,
                &plaintext[start..end],
                &header.nonce(index),
                &aad,
            )
        })
        .collect();
    let mut out = Vec::with_capacity(header.stored_len() as usize);
    out.extend_from_slice(&aad);
    for chunk in sealed? {
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}

/// Open a whole sealed file.
pub fn open(data_key: &[u8; 32], context: &[u8], stored: &[u8]) -> Result<Vec<u8>> {
    let header = SealedHeader::parse(stored)?;
    if stored.len() as u64 != header.stored_len() {
        bail!(
            "sealed file is {} bytes, its header says {}",
            stored.len(),
            header.stored_len()
        );
    }
    header.open_chunks(
        data_key,
        context,
        0..header.chunk_count(),
        &stored[HEADER_LEN..],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY: [u8; 32] = [7; 32];
    const CONTEXT: &[u8] = b"data/t/n/c/segments/a.pax";
    const CHUNK: usize = 16;
    const STRIDE: usize = CHUNK + 16;

    fn bytes(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i * 31 % 251) as u8).collect()
    }

    fn sealed(plain: &[u8]) -> Vec<u8> {
        seal_with_chunk_size(&KEY, [3; 16], CONTEXT, plain, CHUNK as u32).unwrap()
    }

    #[test]
    fn a_file_of_any_length_opens_and_its_size_is_known_from_the_header() {
        for len in [0, 1, CHUNK - 1, CHUNK, CHUNK + 1, 5 * CHUNK, 5 * CHUNK + 3] {
            let plain = bytes(len);
            let file = sealed(&plain);
            let header = SealedHeader::parse(&file[..HEADER_LEN]).unwrap();
            assert_eq!(header.key_id(), [3; 16]);
            assert_eq!(header.plaintext_len(), len as u64);
            assert_eq!(header.stored_len(), file.len() as u64, "len {len}");
            assert_eq!(open(&KEY, CONTEXT, &file).unwrap(), plain, "len {len}");
        }
    }

    #[test]
    fn every_range_reads_only_the_chunks_it_touches() {
        let plain = bytes(3 * CHUNK + 5);
        let file = sealed(&plain);
        let header = SealedHeader::parse(&file).unwrap();
        let len = plain.len();
        for start in 0..=len + 2 {
            for end in start..=len + 2 {
                let want = &plain[start.min(len)..end.min(len)];
                let Some(span) = header.span(start as u64..end as u64) else {
                    assert!(want.is_empty(), "{start}..{end}");
                    continue;
                };
                let touched = (end.min(len) - 1) / CHUNK - start / CHUNK + 1;
                let fetched = &file[span.stored.start as usize..span.stored.end as usize];
                assert!(fetched.len() <= touched * STRIDE, "{start}..{end}");
                let got = header.open_span(&KEY, CONTEXT, &span, fetched).unwrap();
                assert_eq!(got, want, "{start}..{end}");
            }
        }
    }

    #[test]
    fn a_small_read_of_a_large_file_fetches_at_most_two_chunks() {
        let header = SealedHeader {
            key_id: [1; 16],
            chunk_size: DEFAULT_CHUNK_SIZE,
            plaintext_len: 1 << 30,
            salt: [0; SALT_LEN],
        };
        for start in [0, 65_535, 65_536, 1_000_003] {
            let span = header.span(start..start + 4096).unwrap();
            assert!(span.stored.end - span.stored.start <= 2 * (65_536 + 16));
        }
    }

    #[test]
    fn a_change_to_any_byte_is_an_error() {
        let file = sealed(&bytes(2 * CHUNK + 5));
        for at in 0..file.len() {
            let mut bad = file.clone();
            bad[at] ^= 1;
            assert!(open(&KEY, CONTEXT, &bad).is_err(), "byte {at}");
        }
    }

    #[test]
    fn truncated_extended_and_reordered_files_are_errors() {
        let file = sealed(&bytes(3 * CHUNK));
        for len in 0..file.len() {
            assert!(open(&KEY, CONTEXT, &file[..len]).is_err(), "cut at {len}");
        }
        let mut longer = file.clone();
        longer.extend_from_slice(&file[HEADER_LEN..HEADER_LEN + STRIDE]);
        assert!(open(&KEY, CONTEXT, &longer).is_err());

        let mut swapped = file.clone();
        swapped[HEADER_LEN..HEADER_LEN + 2 * STRIDE].rotate_left(STRIDE);
        assert!(open(&KEY, CONTEXT, &swapped).is_err());
    }

    /// Cutting whole chunks and correcting the length in the header gives a
    /// file whose sizes agree. Only the authenticated header rejects it.
    #[test]
    fn a_truncated_file_with_a_matching_header_is_an_error() {
        let file = sealed(&bytes(3 * CHUNK));
        let mut cut = file[..HEADER_LEN + 2 * STRIDE].to_vec();
        cut[28..36].copy_from_slice(&(2 * CHUNK as u64).to_le_bytes());
        let header = SealedHeader::parse(&cut).unwrap();
        assert_eq!(header.stored_len(), cut.len() as u64);
        assert!(open(&KEY, CONTEXT, &cut).is_err());
        let span = header.span(0..4).unwrap();
        let fetched = &cut[span.stored.start as usize..span.stored.end as usize];
        assert!(header.open_span(&KEY, CONTEXT, &span, fetched).is_err());
    }

    #[test]
    fn a_chunk_of_another_file_is_an_error() {
        let plain = bytes(2 * CHUNK);
        let (mut a, b) = (sealed(&plain), sealed(&plain));
        assert_ne!(a, b, "each file has its own salt");
        a[HEADER_LEN..HEADER_LEN + STRIDE].copy_from_slice(&b[HEADER_LEN..HEADER_LEN + STRIDE]);
        assert!(open(&KEY, CONTEXT, &a).is_err());
    }

    #[test]
    fn another_key_or_another_context_does_not_open_the_file() {
        for plain in [bytes(0), bytes(CHUNK + 1)] {
            let file = sealed(&plain);
            assert!(open(&[8; 32], CONTEXT, &file).is_err());
            assert!(open(&KEY, b"data/other/n/c/segments/a.pax", &file).is_err());
        }
    }

    #[test]
    fn a_header_with_an_impossible_chunk_size_is_an_error() {
        let file = sealed(&bytes(4));
        for size in [0u32, MAX_CHUNK_SIZE + 1] {
            let mut bad = file.clone();
            bad[24..28].copy_from_slice(&size.to_le_bytes());
            assert!(SealedHeader::parse(&bad).is_err());
        }
    }
}
