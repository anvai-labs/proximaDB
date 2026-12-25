// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! OID → stream-position resolver for cold-tier deletion vectors (F3v WI-2).
//!
//! A cold segment's [`DeletionVector`](crate::deletion_vector) is keyed by dense
//! **stream position** (`0..row_count`, in footer-block write order). A delete,
//! however, arrives keyed by the canonical **oid** — the same key the OLAP
//! read-merge suppresses on. This resolver bridges the two: given an oid it
//! returns that row's position within one segment, so the delete path can set
//! the correct DV bit.
//!
//! Positions are frozen at segment write (TD-DELVEC-1 §7.2-2 / D5
//! position-stability), so the map is immutable once built. This is the
//! additive primitive; the write-path population and footer/sidecar persistence
//! are later F3v slices — this type is wired to nothing yet.

use crate::bitmap::BitmapError;

/// Versioned magic prefix for a serialized oid→position resolver.
const OPR_MAGIC: &[u8; 4] = b"ORP1";

/// Immutable oid ↔ position map for one cold segment: the oids in one string, and the positions
/// sorted by oid. A row takes the bytes of its oid and 12 more.
#[derive(Debug, Clone, Default)]
pub struct OidPositionResolver {
    /// The oids in stream order, one after the other.
    text: String,
    /// Position → the end of its oid in `text`.
    ends: Vec<usize>,
    /// The positions, sorted by oid and then by position.
    by_oid: Vec<u32>,
}

impl OidPositionResolver {
    /// Build from the segment's oids in **stream (write) order** — position `i`
    /// is `oids[i]`.
    pub fn from_stream_order(oids: Vec<String>) -> Self {
        let mut ends = Vec::with_capacity(oids.len());
        let mut end = 0;
        for oid in &oids {
            end += oid.len();
            ends.push(end);
        }
        Self::sorted(oids.concat(), ends)
    }

    fn sorted(text: String, ends: Vec<usize>) -> Self {
        let mut resolver = Self {
            text,
            by_oid: Vec::new(),
            ends,
        };
        let mut by_oid: Vec<u32> = (0..resolver.len()).collect();
        by_oid.sort_unstable_by_key(|&position| (resolver.oid_at(position), position));
        resolver.by_oid = by_oid;
        resolver
    }

    /// The stream position of `oid` within this segment, if present. If an oid repeats (it
    /// should not within a segment), the first (lowest) position wins.
    pub fn position_of(&self, oid: &str) -> Option<u32> {
        self.positions_of(oid).first().copied()
    }

    /// Every stream position of `oid`, lowest first.
    pub fn positions_of(&self, oid: &str) -> &[u32] {
        let from = |start: usize| &self.by_oid[start..];
        let start = self
            .by_oid
            .partition_point(|&position| self.oid_at(position) < Some(oid));
        let len = from(start).partition_point(|&position| self.oid_at(position) == Some(oid));
        &from(start)[..len]
    }

    /// The oid at `position`, if in range.
    pub fn oid_at(&self, position: u32) -> Option<&str> {
        let position = position as usize;
        let end = *self.ends.get(position)?;
        let start = match position {
            0 => 0,
            _ => *self.ends.get(position - 1)?,
        };
        self.text.get(start..end)
    }

    /// The bytes that the map holds in memory.
    pub fn memory_bytes(&self) -> usize {
        self.text.len() + self.ends.len() * size_of::<usize>() + self.by_oid.len() * 4
    }

    /// Number of rows (positions) covered.
    pub fn len(&self) -> u32 {
        self.ends.len() as u32
    }

    /// Whether the resolver covers no rows.
    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    /// Serialize as `[OPR_MAGIC | count u32 | (oid_len u32, utf8 bytes)* | crc32 u32]`
    /// in position order, all little-endian. The trailing CRC32 (over the whole
    /// preceding body) lets a loader reject a correct-magic-but-corrupt sidecar
    /// instead of mapping a delete to the wrong position (TD-DELVEC-1 §9 / WI-2b).
    pub fn serialize(&self) -> Result<Vec<u8>, BitmapError> {
        let oids = (0..self.len()).filter_map(|position| self.oid_at(position));
        Ok(Self::serialize_stream_order(self.len(), oids))
    }

    /// [`Self::serialize`] for a writer, which has the `count` oids and needs no map.
    pub fn serialize_stream_order<'a>(count: u32, oids: impl Iterator<Item = &'a str>) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(OPR_MAGIC);
        out.extend_from_slice(&count.to_le_bytes());
        for oid in oids {
            let bytes = oid.as_bytes();
            out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(bytes);
        }
        let crc = crc32fast::hash(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Deserialize, rejecting an absent/unknown magic (so a caller can fall back
    /// to a no-resolver path), a truncated body, OR a CRC32 mismatch — a
    /// correct-magic-but-corrupt sidecar must never yield a wrong-position map
    /// (TD-DELVEC-1 §9 / WI-2b).
    pub fn deserialize(bytes: &[u8]) -> Result<Self, BitmapError> {
        let err = |m: &str| BitmapError::SerializationError(m.to_string());
        if bytes.len() < OPR_MAGIC.len() {
            return Err(err("oid-position resolver: too short for magic"));
        }
        if &bytes[..OPR_MAGIC.len()] != OPR_MAGIC {
            return Err(err("oid-position resolver: missing or unknown magic"));
        }
        // Trailing CRC32 over the body = everything except the last 4 bytes.
        if bytes.len() < OPR_MAGIC.len() + 4 + 4 {
            return Err(err("oid-position resolver: too short for count + crc"));
        }
        let body = &bytes[..bytes.len() - 4];
        let stored_crc = u32::from_le_bytes(
            bytes[bytes.len() - 4..]
                .try_into()
                .map_err(|_| err("oid-position resolver: invalid crc slice"))?,
        );
        if crc32fast::hash(body) != stored_crc {
            return Err(err("oid-position resolver: crc32 mismatch (corrupt body)"));
        }
        let mut off = OPR_MAGIC.len();
        let count = u32::from_le_bytes(
            body[off..off + 4]
                .try_into()
                .map_err(|_| err("oid-position resolver: invalid count slice"))?,
        ) as usize;
        off += 4;
        let mut text = String::with_capacity(body.len().saturating_sub(off + 4 * count));
        let mut ends = Vec::with_capacity(count.min(body.len() / 4));
        for _ in 0..count {
            if off + 4 > body.len() {
                return Err(err("oid-position resolver: truncated length"));
            }
            let len = u32::from_le_bytes(
                body[off..off + 4]
                    .try_into()
                    .map_err(|_| err("oid-position resolver: invalid length slice"))?,
            ) as usize;
            off += 4;
            if off + len > body.len() {
                return Err(err("oid-position resolver: truncated oid"));
            }
            let oid = std::str::from_utf8(&body[off..off + len])
                .map_err(|_| err("oid-position resolver: invalid utf8 oid"))?;
            off += len;
            text.push_str(oid);
            ends.push(text.len());
        }
        Ok(Self::sorted(text, ends))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_oid_to_stream_position_both_directions() {
        let r = OidPositionResolver::from_stream_order(vec![
            "row-a".into(),
            "row-b".into(),
            "row-c".into(),
        ]);
        assert_eq!(r.len(), 3);
        assert!(!r.is_empty());
        // oid → position (the delete-time direction).
        assert_eq!(r.position_of("row-a"), Some(0));
        assert_eq!(r.position_of("row-b"), Some(1));
        assert_eq!(r.position_of("row-c"), Some(2));
        // position → oid.
        assert_eq!(r.oid_at(0), Some("row-a"));
        assert_eq!(r.oid_at(2), Some("row-c"));
        // absent / out of range.
        assert_eq!(r.position_of("row-z"), None);
        assert_eq!(r.oid_at(3), None);
    }

    #[test]
    fn duplicate_oid_keeps_the_first_position() {
        // Not expected within a segment, but must be deterministic if it happens.
        let r =
            OidPositionResolver::from_stream_order(vec!["dup".into(), "x".into(), "dup".into()]);
        assert_eq!(r.position_of("dup"), Some(0));
        assert_eq!(r.positions_of("dup"), [0, 2]);
        assert_eq!(r.positions_of("x"), [1]);
        assert!(r.positions_of("e").is_empty());
        assert_eq!(r.oid_at(2), Some("dup"));
    }

    #[test]
    fn roundtrips_through_serialization() {
        let r = OidPositionResolver::from_stream_order(vec![
            "alpha".into(),
            "".into(), // empty oid is a valid byte string
            "unicode-\u{1f600}".into(),
            "z".into(),
        ]);
        let bytes = r.serialize().expect("serialize");
        assert_eq!(&bytes[..4], OPR_MAGIC, "magic prefix");
        let back = OidPositionResolver::deserialize(&bytes).expect("deserialize");
        assert_eq!(back.len(), 4);
        assert_eq!(back.position_of("alpha"), Some(0));
        assert_eq!(back.position_of(""), Some(1));
        assert_eq!(back.position_of("unicode-\u{1f600}"), Some(2));
        assert_eq!(back.oid_at(3), Some("z"));
    }

    #[test]
    fn rejects_bad_magic_and_truncation() {
        assert!(OidPositionResolver::deserialize(&[]).is_err());
        assert!(OidPositionResolver::deserialize(b"XXXX\0\0\0\0").is_err());
        // Correct magic, claims 1 oid, but no length field follows.
        let mut truncated = OPR_MAGIC.to_vec();
        truncated.extend_from_slice(&1u32.to_le_bytes());
        assert!(OidPositionResolver::deserialize(&truncated).is_err());
        // Length claims 10 bytes but body is short.
        let mut short_body = OPR_MAGIC.to_vec();
        short_body.extend_from_slice(&1u32.to_le_bytes());
        short_body.extend_from_slice(&10u32.to_le_bytes());
        short_body.extend_from_slice(b"abc");
        assert!(OidPositionResolver::deserialize(&short_body).is_err());
    }

    #[test]
    fn crc_rejects_corrupt_body_not_wrong_position() {
        // TD-DELVEC-1 §9 (DeepSeek T4): correct magic + a corrupt body must NOT
        // deserialize to a wrong-position map. Flip one body byte (not the CRC
        // trailer) and assert the loader rejects it outright.
        let r = OidPositionResolver::from_stream_order(vec!["a".into(), "b".into(), "c".into()]);
        let mut bytes = r.serialize().expect("serialize");
        // Byte 8 sits inside the body (after magic + count), before the CRC.
        bytes[8] ^= 0xFF;
        assert!(
            OidPositionResolver::deserialize(&bytes).is_err(),
            "a corrupt body must be rejected at the CRC, never silently yield a wrong-position resolver"
        );
    }

    #[test]
    fn empty_resolver_roundtrips() {
        let r = OidPositionResolver::default();
        assert!(r.is_empty());
        let bytes = r.serialize().expect("serialize empty");
        let back = OidPositionResolver::deserialize(&bytes).expect("deserialize empty");
        assert!(back.is_empty());
        assert_eq!(back.len(), 0);
        assert_eq!(back.position_of("anything"), None);
    }
}
