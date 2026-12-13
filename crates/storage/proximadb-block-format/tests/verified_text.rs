use proximadb_block_format::{
    BlockCompression, BlockMode, PaxBlockReader, PaxBlockWriter, ShredColumn, col_id,
};
use proximadb_data_model::{ProximaType, ProximaValue};
use proximadb_records::{ProximaRecord, ProximaTreeNode};

const TITLE: i32 = col_id::USER_BASE;
const EMPTY: i32 = TITLE + 1;

fn block(compression: BlockCompression) -> Vec<u8> {
    let mut writer = PaxBlockWriter::new(BlockMode::Olap, compression, "payload", 0, 0)
        .with_suppress_rgdir(true)
        .with_lossless_scalar(matches!(compression, BlockCompression::Lz4))
        .with_residual_tail(true)
        .with_shred_columns(vec![
            ShredColumn::typed("title", TITLE, ProximaType::String),
            ShredColumn::typed("missing", EMPTY, ProximaType::String),
        ]);
    for i in 0..64 {
        let mut record = ProximaRecord {
            oid: format!("doc{i}"),
            tenant_id: "t".into(),
            ..Default::default()
        };
        if i % 3 != 0 {
            let title = if i % 3 == 1 {
                String::new()
            } else {
                format!("{i} {}", "π".repeat(256))
            };
            record.props.insert(
                "title".into(),
                ProximaTreeNode::Value(ProximaValue::String(title)),
            );
        }
        writer.add_record(&record).unwrap();
    }
    writer.flush().unwrap()
}

#[test]
fn verified_range_matches_full_decode_and_excludes_props() {
    for compression in [BlockCompression::None, BlockCompression::Lz4] {
        let data = block(compression);
        let reader = PaxBlockReader::open(&data).unwrap();
        let title = reader
            .column_metas()
            .iter()
            .find(|m| m.column_id == TITLE)
            .unwrap();
        assert_eq!(
            title.is_lz4_compressed,
            matches!(compression, BlockCompression::Lz4)
        );
        for column in [TITLE, EMPTY, col_id::OID] {
            let descriptor = reader.verified_text_stripe(column).unwrap().unwrap();
            let range = descriptor.range();
            let raw = &data[range.start as usize..range.end as usize];
            let decoded = descriptor.decode(raw).unwrap();
            assert_eq!(
                decoded,
                reader.decode_str_stripe_checked(column).unwrap().unwrap()
            );
            assert_eq!(decoded.len(), 64);
            if column == EMPTY {
                assert!(decoded.iter().all(Option::is_none));
            }
        }
        for unsupported in [col_id::PROPS, TITLE + 2] {
            assert!(reader.verified_text_stripe(unsupported).unwrap().is_none());
        }
    }
}

#[test]
fn writer_covers_non_null_text_with_bloom_and_skips_all_null() {
    let data = block(BlockCompression::None);
    let reader = PaxBlockReader::open(&data).unwrap();
    for column in [TITLE, col_id::OID, EMPTY] {
        let meta = reader
            .column_metas()
            .iter()
            .find(|m| m.column_id == column)
            .unwrap();
        assert_eq!(meta.has_bloom, column != EMPTY);
        assert_eq!(meta.bloom_len != 0, column != EMPTY);
        for value in reader
            .decode_str_stripe_checked(column)
            .unwrap()
            .unwrap()
            .iter()
            .flatten()
        {
            assert!(reader.column_may_contain_str(column, value));
        }
    }
}

#[test]
fn bloom_saturation_probe() {
    use proximadb_block_format::{bloom_insert_hash, bloom_may_contain_hash, fnv1a_hash};
    for count in [16_usize, 32, 64, 128, 256, 512, 1024, 4096] {
        let mut writer =
            PaxBlockWriter::new(BlockMode::Olap, BlockCompression::None, "probe", 0, 0);
        for i in 0..count {
            writer
                .add_record(&ProximaRecord {
                    oid: format!("doc-{i:08}"),
                    tenant_id: "t".into(),
                    ..Default::default()
                })
                .unwrap();
        }
        let data = writer.flush().unwrap();
        let reader = PaxBlockReader::open(&data).unwrap();
        let oid = reader
            .column_metas()
            .iter()
            .find(|m| m.column_id == col_id::OID)
            .unwrap();
        let bloom = reader.read_bloom_raw(oid).unwrap();
        let mut candidate = vec![0; (count * 12).div_ceil(8).clamp(32, 2048)];
        for i in 0..count {
            let hash = fnv1a_hash(&format!("doc-{i:08}"));
            bloom_insert_hash(&mut candidate, hash);
            assert!(bloom_may_contain_hash(bloom, hash));
            assert!(bloom_may_contain_hash(&candidate, hash));
        }
        // Keep zone-map exclusions out of this test of the Bloom itself.
        let hits = |bits: &[u8]| {
            (10_000..20_000)
                .filter(|i| bloom_may_contain_hash(bits, fnv1a_hash(&format!("doc-{i:08}"))))
                .count()
        };
        eprintln!(
            "oid_distinct={count} writer={}B:{}/10000 candidate={}B:{}/10000",
            bloom.len(),
            hits(bloom),
            candidate.len(),
            hits(&candidate)
        );
    }
}

#[test]
fn reject_short_long_and_corrupt_ranges() {
    let data = block(BlockCompression::None);
    let reader = PaxBlockReader::open(&data).unwrap();
    let descriptor = reader.verified_text_stripe(TITLE).unwrap().unwrap();
    let mut bytes = reader.read_stripe_raw(TITLE).unwrap().to_vec();
    assert!(descriptor.decode(&bytes[1..]).is_err());
    bytes.push(0);
    assert!(descriptor.decode(&bytes).is_err());
    bytes.pop();
    bytes[0] ^= 1;
    assert!(descriptor.decode(&bytes).is_err());
}
