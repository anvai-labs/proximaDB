//! TD-SST-2: a row's older copy in one segment does not answer an approximate search when its
//! newer copy lies in another segment, whatever became of the row.

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::Arc;

    use proximadb_block_format::VectorQuant;
    use proximadb_data_model::ProximaValue;
    use proximadb_distance_kernel::DistanceMetric;
    use proximadb_filter_expression::{ComparisonOperator, FilterExpression};
    use proximadb_records::{EmbeddingCell, ProximaRecord, ProximaTreeNode};
    use tempfile::TempDir;

    use super::super::cold_support::{collection, make_engine};
    use crate::core::search::SearchParams;
    use crate::observability::io_trace;
    use crate::storage::engines::sst::core::SstEngine;
    use crate::storage::engines::sst::oid_resolver_cache::OidResolverCache;
    use crate::storage::engines::sst::segment_format::{
        write_pax_segment, write_pax_segment_compacted_shredded,
    };
    use crate::storage::traits::StorageQueryContext;

    const FAR: f32 = 1_000.0;
    /// Rows per segment in the measurement.
    const ROWS: i64 = 20_000;

    /// A row at distance `at` from the query, or without a vector.
    fn row(oid: &str, at: Option<f32>, written: i64) -> ProximaRecord {
        let time = 1_700_000_000_000_000_000 + written;
        let vector = |at| EmbeddingCell::new_fp32("", "dense", 4, vec![at, 0.0, 0.0, 0.0]);
        ProximaRecord {
            oid: oid.into(),
            tenant_id: "t".into(),
            created_at_ns: time,
            updated_at_ns: time,
            embeddings: at.map(vector).into_iter().collect(),
            ..Default::default()
        }
    }

    fn tagged(mut row: ProximaRecord, tag: &str) -> ProximaRecord {
        let tag = ProximaTreeNode::Value(ProximaValue::String(tag.into()));
        row.props.insert("tag".into(), tag);
        row
    }

    /// Rows between the query and `FAR`: they fill the best rows of a segment.
    fn others(written: i64) -> Vec<ProximaRecord> {
        (0..400)
            .map(|i| row(&format!("other{i}"), Some(50.0 + i as f32), written))
            .collect()
    }

    struct Segments {
        _dir: TempDir,
        engine: SstEngine,
        context: StorageQueryContext,
    }

    impl Segments {
        async fn write(segments: &[Vec<ProximaRecord>], filter: Option<FilterExpression>) -> Self {
            let dir = TempDir::new().expect("temp dir");
            let collection = collection("newer_copies", &dir);
            let engine = make_engine(dir.path().to_str().expect("path")).await;
            let params = SearchParams {
                vector: Some(vec![0.0; 4]),
                top_k: Some(10),
                distance_metric: Some(DistanceMetric::Euclidean),
                filter_expression: filter,
                ..Default::default()
            };
            let context = StorageQueryContext::new(Arc::new(params), Arc::new(collection.clone()));
            let url = context.collection_storage_path().expect("storage path");
            std::fs::create_dir_all(&url).expect("data directory");
            for (i, rows) in segments.iter().enumerate() {
                let path = format!("{url}/segment{i}.pax");
                write_pax_segment(
                    Path::new(&path),
                    rows,
                    &collection.id,
                    1,
                    VectorQuant::RaBitQ,
                    None,
                    None,
                )
                .expect("write segment");
            }
            Self {
                _dir: dir,
                engine,
                context,
            }
        }

        async fn search(&self) -> Vec<String> {
            let hits = self.engine.search_vectors_unified(&self.context).await;
            hits.expect("search")
                .into_iter()
                .map(|hit| hit.id)
                .collect()
        }
    }

    #[tokio::test]
    async fn an_older_copy_in_another_segment_does_not_answer() {
        let mut deleted = row("x", None, 2);
        deleted.valid_to_ns = Some(0);
        for (what, newer) in [
            ("moved away", row("x", Some(FAR), 2)),
            ("deleted", deleted),
            ("without a vector", row("x", None, 2)),
        ] {
            let first = vec![row("x", Some(1.0), 1), row("y", Some(2.0), 1)];
            let mut second = others(2);
            second.push(newer);
            for order in [[&first, &second], [&second, &first]] {
                let segments = Segments::write(&order.map(Clone::clone), None).await;
                let found = segments.search().await;
                assert!(!found.contains(&"x".to_string()), "{what}: {found:?}");
                assert_eq!((found[0].as_str(), found.len()), ("y", 10), "{what}");
            }
        }

        // The control: the older copy is the one that moved away.
        let first = vec![row("x", Some(FAR), 1)];
        let mut second = others(2);
        second.push(row("x", Some(1.0), 2));
        let found = Segments::write(&[first, second], None).await.search().await;
        assert_eq!(found[0], "x");
    }

    /// The write times of the segments overlap, so the footer alone does not order the copies.
    #[tokio::test]
    async fn overlapping_segments_are_ordered_by_the_copies_themselves() {
        for (written, x_answers) in [(3, true), (7, false)] {
            let mut second = others(1);
            second.push(row("x", Some(FAR), written));
            second.push(row("last", Some(FAR), 9));
            let first = vec![row("x", Some(1.0), 5)];
            let found = Segments::write(&[first, second], None).await.search().await;
            assert_eq!(
                found[0] == "x",
                x_answers,
                "written at {written}: {found:?}"
            );
        }
    }

    /// Segments written before a flush kept one copy per row can hold two, in any order.
    #[tokio::test]
    async fn every_copy_in_a_segment_counts() {
        for newest_first in [true, false] {
            let mut copies = vec![row("x", Some(FAR), 1), row("x", Some(FAR), 3)];
            if newest_first {
                copies.reverse();
            }
            let second = others(4).into_iter().chain(copies).collect();
            let first = vec![row("x", Some(1.0), 2)];
            let found = Segments::write(&[first, second], None).await.search().await;
            assert!(
                !found.contains(&"x".to_string()),
                "{newest_first}: {found:?}"
            );
        }
    }

    /// A segment without row groups has an id index, but states no write times for its blocks.
    #[tokio::test]
    async fn a_segment_without_write_times_is_asked_too() {
        let first = vec![row("x", Some(1.0), 1), row("y", Some(2.0), 1)];
        let mut second = others(2);
        second.push(row("x", Some(FAR), 2));
        let segments = Segments::write(&[first, second.clone()], None).await;
        let url = segments.context.collection_storage_path().expect("path");
        write_pax_segment_compacted_shredded(
            Path::new(&format!("{url}/segment1.pax")),
            &second,
            "newer_copies",
            1,
            VectorQuant::RaBitQ,
            VectorQuant::Sq8,
            false,
            None,
            &[],
            None,
            Some(false),
        )
        .expect("write segment");
        let found = segments.search().await;
        assert!(!found.contains(&"x".to_string()), "{found:?}");
        assert_eq!((found[0].as_str(), found.len()), ("y", 10));
    }

    /// Rows without an id of their own are not copies of each other.
    #[tokio::test]
    async fn rows_without_an_id_do_not_hide_each_other() {
        let first = vec![row("none", Some(1.0), 1)];
        let mut second = others(2);
        second.push(row("none", Some(FAR), 2));
        let found = Segments::write(&[first, second], None).await.search().await;
        assert_eq!(found[0], "none");
    }

    /// The filter of a segment's ids answers after its id index had to leave the cache.
    #[tokio::test]
    async fn a_segment_whose_index_left_the_cache_is_not_read_again() {
        let mut segments = Segments::write(&[others(2), others(3)], None).await;
        // Less than one index, and more than both filters.
        let cache = Arc::new(OidResolverCache::new(4 << 10));
        segments.engine.oid_resolver_cache = Some(cache.clone());
        let url = segments.context.collection_storage_path().expect("path");
        let paths = [0, 1].map(|i| format!("{url}/segment{i}.pax"));
        let hit = crate::core::search::results::OptimizedSearchRecord::new("x".into(), 1.0);
        let hits = [(hit, Some(row("x", None, 1).version_key()))];
        let mut reads = Vec::new();
        for path in [&paths[0], &paths[1], &paths[0]] {
            let asked = io_trace::scope(async {
                let mut versions = proximadb_records::NewestVersionIndex::new();
                let failed = segments
                    .engine
                    .observe_newer_copies(
                        std::slice::from_ref(path),
                        &hits,
                        None,
                        &Default::default(),
                        &mut versions,
                    )
                    .await;
                assert!(failed.is_empty(), "{failed:?}");
                io_trace::snapshot().expect("trace").range_gets
            });
            reads.push(asked.await);
        }
        assert!(reads[0] > 0 && reads[1] > 0, "{reads:?}");
        assert_eq!(reads[2], 0, "{reads:?}");
        assert!(cache.get(&paths[0]).is_none(), "the first index made room");
    }

    /// A hit whose row could not be read has no write time: its own copy must not hide it.
    #[tokio::test]
    async fn a_hit_without_a_write_time_is_not_looked_up() {
        let segments = Segments::write(&[vec![row("x", Some(1.0), 1)]], None).await;
        let url = segments.context.collection_storage_path().expect("path");
        let paths = [format!("{url}/segment0.pax")];
        let known = row("x", None, 0).version_key();
        for (key, copies) in [(None, 0), (Some(known), 1)] {
            let hit = crate::core::search::results::OptimizedSearchRecord::new("x".into(), 1.0);
            let mut versions = proximadb_records::NewestVersionIndex::new();
            let failed = segments
                .engine
                .observe_newer_copies(
                    &paths,
                    &[(hit, key)],
                    None,
                    &Default::default(),
                    &mut versions,
                )
                .await;
            assert!(failed.is_empty(), "{failed:?}");
            assert_eq!(versions.len(), copies, "{key:?}");
        }
    }

    #[tokio::test]
    async fn a_newer_copy_that_the_filter_rejects_hides_the_older_one() {
        let filter = FilterExpression::Comparison {
            field: "tag".into(),
            operator: ComparisonOperator::Equals,
            value: serde_json::json!("on"),
        };
        let first = vec![
            tagged(row("x", Some(1.0), 1), "on"),
            tagged(row("y", Some(2.0), 1), "on"),
        ];
        let mut second = others(2);
        second.push(tagged(row("x", Some(1.0), 2), "off"));
        let found = Segments::write(&[first, second], Some(filter))
            .await
            .search()
            .await;
        assert_eq!(found, ["y"]);
    }

    #[tokio::test]
    async fn many_older_copies_near_the_query_leave_a_full_answer() {
        let mut want: Vec<String> = (0..10).map(|i| format!("other{i}")).collect();
        want.sort();
        for copies in [100, 300] {
            let near = |i| Some(1.0 + i as f32 / copies as f32);
            let first = (0..copies).map(|i| row(&format!("x{i}"), near(i), 1));
            let mut second = others(2);
            second.extend((0..copies).map(|i| row(&format!("x{i}"), Some(FAR + i as f32), 2)));
            let segments = Segments::write(&[first.collect(), second], None).await;
            let mut found = segments.search().await;
            found.sort();
            assert_eq!(found, want, "{copies} older copies");
        }
    }

    /// Reads of a cold and a warm search, printed for TD-SST-2.
    #[tokio::test]
    #[ignore = "a measurement: run it by name with --run-ignored all --no-capture"]
    async fn reads_per_search() {
        for (updated, overlap) in [(0, false), (100, false), (0, true), (100, true)] {
            let rows = |segment: i64| -> Vec<ProximaRecord> {
                (0..ROWS)
                    .map(|i| {
                        let id = if i < updated { i } else { i + segment * ROWS };
                        let at = 1.0 + (id % 9_973) as f32;
                        let written = if overlap {
                            i * 4 + segment
                        } else {
                            segment * ROWS + i
                        };
                        row(
                            &format!("0193f0c2-7f0e-7c11-9a55-{id:012}"),
                            Some(at),
                            written,
                        )
                    })
                    .collect()
            };
            let segments = Segments::write(&[rows(0), rows(1), rows(2), rows(3)], None).await;
            for temperature in ["cold", "warm"] {
                let started = std::time::Instant::now();
                let trace = io_trace::scope(async {
                    segments.search().await;
                    io_trace::snapshot()
                })
                .await
                .expect("trace");
                println!(
                    "READS updated={updated} overlap={overlap} {temperature}: gets={} ranges={} bytes={} us={}",
                    trace.get_ops,
                    trace.range_gets,
                    trace.bytes_read,
                    started.elapsed().as_micros()
                );
            }
        }
    }
}
