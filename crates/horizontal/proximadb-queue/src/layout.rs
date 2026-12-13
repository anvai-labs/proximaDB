//! Key layout of one queue segment, shared by every tier.
//!
//! A segment of `partition` of `topic` is `{topic}/{partition}/{segment_id}`
//! with a ten-digit zero-padded id, under the queue root (disk tier) or under
//! the object archive. The object tier adds two sidecars beside a segment:
//! `.qseg.uploaded` once the disk copy is uploaded, and `.qseg.uploading`
//! while an upload is in flight.
//!
//! A queue key names a topic and a partition and **no tenant**: topics are
//! hashed across partitions by tenant, so a partition holds many tenants'
//! messages. A reader that must attribute a key to an owner stops at "the
//! queue's, no tenant named" — see [`parse_segment_key`].

/// Extension of a queue segment.
pub const SEGMENT_EXT: &str = "qseg";

/// Extension the object tier appends to a disk segment once it is uploaded.
pub const UPLOADED_MARKER_EXT: &str = "uploaded";

/// Extension the object tier writes under while an upload is in flight.
pub const UPLOADING_EXT: &str = "uploading";

/// Width of the zero-padded decimal segment id in a segment's name.
pub const SEGMENT_ID_WIDTH: usize = 10;

/// What a queue segment key names: the inverse of [`segment_key`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QueueSegmentKey<'a> {
    pub topic: &'a str,
    pub partition: u32,
    pub segment_id: u64,
    /// Which object under that name the key is.
    pub object: QueueSegmentObject,
}

/// The three objects a segment name carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueSegmentObject {
    /// `{segment_id}.qseg` — the segment itself.
    Segment,
    /// `{segment_id}.qseg.uploaded` — the upload marker beside a disk segment.
    UploadedMarker,
    /// `{segment_id}.qseg.uploading` — the object-tier temporary.
    Uploading,
}

/// File name of segment `segment_id`: `{segment_id:010}.qseg`. The one
/// composer of a segment's name; the path builders in `disk_tier` and
/// `object_tier` join it under their partition directory.
pub fn segment_file_name(segment_id: u64) -> String {
    format!(
        "{segment_id:0width$}.{SEGMENT_EXT}",
        width = SEGMENT_ID_WIDTH
    )
}

/// Key of segment `segment_id` of `partition` of `topic`, relative to the
/// queue root or the archive root: `{topic}/{partition}/{segment_id:010}.qseg`.
pub fn segment_key(topic: &str, partition: u32, segment_id: u64) -> String {
    format!("{topic}/{partition}/{}", segment_file_name(segment_id))
}

/// Inverse of [`segment_key`]: the topic, partition, segment and sidecar a
/// key names, relative to the root. `None` for anything the builders here do
/// not emit — a topic the crate's own guard refuses (`a/b`, `.`, `..`, an
/// empty name), a different depth, a non-numeric or non-canonical partition
/// or id, an id shorter than the ten-digit pad, an unknown extension.
///
/// Names no tenant, whatever it parses: see the module docs.
pub fn parse_segment_key(key: &str) -> Option<QueueSegmentKey<'_>> {
    let (topic, below) = key.split_once('/')?;
    let (partition, name) = below.split_once('/')?;
    // Exactly three segments: nothing may sit below a segment's name.
    if name.contains('/') || crate::topic::validate_topic(topic).is_err() {
        return None;
    }
    let (digits, object) = match name.split_once('.') {
        Some((digits, SEGMENT_EXT)) => (digits, QueueSegmentObject::Segment),
        Some((digits, rest)) if rest == format!("{SEGMENT_EXT}.{UPLOADED_MARKER_EXT}") => {
            (digits, QueueSegmentObject::UploadedMarker)
        }
        Some((digits, rest)) if rest == format!("{SEGMENT_EXT}.{UPLOADING_EXT}") => {
            (digits, QueueSegmentObject::Uploading)
        }
        _ => return None,
    };
    Some(QueueSegmentKey {
        topic,
        partition: parse_canonical_u32(partition)?,
        segment_id: parse_padded_u64(digits)?,
        object,
    })
}

/// A partition as `u32::to_string` writes it: plain decimal, no sign, no
/// leading zero (so `03` is refused where the builder writes `3`).
fn parse_canonical_u32(text: &str) -> Option<u32> {
    if text.is_empty()
        || !text.bytes().all(|b| b.is_ascii_digit())
        || (text.len() > 1 && text.starts_with('0'))
    {
        return None;
    }
    text.parse().ok()
}

/// A segment id as [`segment_file_name`] pads it: at least ten ASCII digits
/// (the pad is a minimum, so an id above ten digits is longer, and the
/// builder does emit it).
fn parse_padded_u64(text: &str) -> Option<u64> {
    if text.len() < SEGMENT_ID_WIDTH || !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topic::validate_topic;

    #[test]
    fn segment_key_round_trips() {
        for (topic, partition, segment_id) in [
            ("events", 0, 0),
            ("events", 3, 7),
            ("axis.index-events_v2", u32::MAX, u64::MAX),
            ("ABC", 1, 1),
            ("abc", 1, 1),
        ] {
            let key = segment_key(topic, partition, segment_id);
            assert_eq!(
                parse_segment_key(&key),
                Some(QueueSegmentKey {
                    topic,
                    partition,
                    segment_id,
                    object: QueueSegmentObject::Segment,
                }),
                "{key}"
            );
            // Case is preserved: two topics never read back as one.
            assert_ne!(segment_key("ABC", 1, 1), segment_key("abc", 1, 1));
        }
        assert_eq!(segment_key("events", 3, 7), "events/3/0000000007.qseg");
        assert_eq!(segment_file_name(u64::MAX), "18446744073709551615.qseg");
    }

    #[test]
    fn segment_key_round_trips_through_the_topic_guard() {
        // A topic is one path component. Everything that would make the
        // layout ambiguous — a separator, traversal, an empty name — is
        // refused before it can become a key, and a key built from one
        // anyway does not parse.
        for hostile in ["a/b", "a b", ".", "..", "", "a.", "é", "a\\b", "x.y."] {
            assert!(validate_topic(hostile).is_err(), "{hostile:?}");
            let key = format!("{hostile}/3/0000000007.qseg");
            assert_eq!(parse_segment_key(&key), None, "{key:?}");
        }
        for accepted in ["a_b", "a-b", "a.b", "x", "0", "_x"] {
            assert!(validate_topic(accepted).is_ok(), "{accepted:?}");
            assert_eq!(
                parse_segment_key(&segment_key(accepted, 1, 2)).map(|k| k.topic),
                Some(accepted)
            );
        }
    }

    #[test]
    fn segment_key_inverse_reads_the_two_sidecars() {
        for (suffix, object) in [
            (".uploaded", QueueSegmentObject::UploadedMarker),
            (".uploading", QueueSegmentObject::Uploading),
        ] {
            let key = format!("{}{suffix}", segment_key("events", 3, 7));
            assert_eq!(parse_segment_key(&key).map(|k| k.object), Some(object));
        }
    }

    #[test]
    fn segment_key_inverse_refuses_what_no_builder_writes() {
        for none in [
            "events/3/00000000070.qseg.x", // extension continues past a sidecar name
            "events/3/000000007.qseg",     // nine digits
            "events/3/0000000007.qsegx",   // extension continues
            "events/3/0000000007.qseg/extra", // something below the segment
            "events/3/0000000007",         // no extension
            "events/3/0000000007.qsegx.uploaded",
            "events/0000000007.qseg",    // two segments
            "3/0000000007.qseg",         // one leading segment too few
            "/3/0000000007.qseg",        // empty topic
            "events//0000000007.qseg",   // empty partition
            "events/3/",                 // no name
            "events/03/0000000007.qseg", // non-canonical partition
            "events/-1/0000000007.qseg", // signed
            "events/+3/0000000007.qseg",
            "events/4294967296/0000000007.qseg",  // past u32
            "events/3/0000000007.QSEG",           // extension is case-sensitive
            "events/3/18446744073709551616.qseg", // past u64
        ] {
            assert_eq!(parse_segment_key(none), None, "{none:?}");
        }
    }
}
