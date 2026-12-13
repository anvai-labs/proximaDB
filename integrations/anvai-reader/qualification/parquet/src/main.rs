// Generated flat, non-null keys and row ordinals. This is a measurement
// harness for known-valid files, not a general page-index validator.
use arrow::{
    array::{ArrayRef, Int64Array, RecordBatch},
    datatypes::{DataType, Field, Schema},
};
use bytes::Bytes;
use parquet::{
    arrow::{
        arrow_reader::{ArrowReaderOptions, ParquetRecordBatchReaderBuilder, RowSelection},
        ArrowWriter,
    },
    basic::Compression,
    errors::Result,
    file::{
        metadata::PageIndexPolicy,
        page_index::column_index::ColumnIndexMetaData,
        properties::{EnabledStatistics, WriterProperties},
        reader::{ChunkReader, Length},
    },
    schema::types::ColumnPath,
};
use std::{
    io::Read,
    ops::Range,
    sync::{Arc, Mutex},
};
type Ranges = Arc<Mutex<Vec<Range<usize>>>>;
#[derive(Clone)]
struct Meter(Bytes, Ranges);
struct ReadMeter(Meter, usize);
impl Read for ReadMeter {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = (&self.0 .0[self.1..]).read(buf)?;
        if n > 0 {
            self.0 .1.lock().unwrap().push(self.1..self.1 + n);
        }
        self.1 += n;
        Ok(n)
    }
}
impl Length for Meter {
    fn len(&self) -> u64 {
        self.0.len() as u64
    }
}
impl ChunkReader for Meter {
    type T = ReadMeter;
    fn get_read(&self, start: u64) -> Result<Self::T> {
        Ok(ReadMeter(self.clone(), start as usize))
    }
    fn get_bytes(&self, start: u64, len: usize) -> Result<Bytes> {
        let span = start as usize..start as usize + len;
        self.1.lock().unwrap().push(span.clone());
        self.0.get_bytes(start, len)
    }
}
const N: usize = 65536;
fn generate(
    page: usize,
    ordered: bool,
    index: bool,
    codec: Compression,
) -> (Bytes, Vec<(i64, i64)>) {
    let rows = (0..N as i64)
        .map(|i| (if ordered { i } else { (i * 40503) % N as i64 }, i))
        .collect::<Vec<_>>();
    let cols = vec![
        Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.0))) as ArrayRef,
        Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.1))),
    ];
    let schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::Int64, false),
        Field::new("position", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(schema.clone(), cols).unwrap();
    let props = WriterProperties::builder()
        .set_data_page_row_count_limit(page)
        .set_column_data_page_row_count_limit(ColumnPath::from("position"), 2 * page)
        .set_write_batch_size(256)
        .set_compression(codec)
        .set_dictionary_enabled(false)
        .set_offset_index_disabled(!index)
        .set_statistics_enabled(if index {
            EnabledStatistics::Page
        } else {
            EnabledStatistics::Chunk
        })
        .build();
    let mut w = ArrowWriter::try_new(Vec::new(), schema, Some(props)).unwrap();
    w.write(&batch).unwrap();
    (Bytes::from(w.into_inner().unwrap()), rows)
}
fn merged(mut spans: Vec<Range<usize>>, gap: usize) -> Vec<Range<usize>> {
    spans.sort_unstable_by_key(|r| r.start);
    let mut runs: Vec<Range<usize>> = Vec::new();
    for r in spans {
        if let Some(last) = runs.last_mut() {
            if r.start <= last.end + gap {
                last.end = last.end.max(r.end);
                continue;
            }
        }
        runs.push(r);
    }
    runs
}
fn coalesce(spans: Vec<Range<usize>>, gap: usize) -> (usize, usize) {
    let runs = merged(spans, gap);
    (runs.len(), runs.iter().map(|r| r.len()).sum())
}
fn main() {
    if std::env::args().nth(1).as_deref() == Some("sf") {
        return sf();
    }
    println!("ordered,index,page,query,probe,candidates,matches,metadata_bytes,bytes,contiguous_spans,spans_64k,bytes_64k,codec");
    for (name, codec) in [
        ("plain", Compression::UNCOMPRESSED),
        ("snappy", Compression::SNAPPY),
        ("zstd", Compression::ZSTD(Default::default())),
    ] {
        for page in [512, 1024, 2048, 4096, 8192, 16384] {
            for ordered in [true, false] {
                for index in [true, false] {
                    let (file, rows) = generate(page, ordered, index, codec);
                    for (query, intervals) in [
                        ("equality", vec![(32768, 32768)]),
                        (
                            "in",
                            vec![(17, 17), (16391, 16391), (32330, 32330), (63251, 63251)],
                        ),
                        ("narrow", vec![(30000, 30654)]),
                        ("broad", vec![(0, 62913)]),
                    ] {
                        let overlaps =
                            |lo: i64, hi: i64| intervals.iter().any(|&(a, b)| a <= hi && b >= lo);
                        let residual = |r: &(i64, i64)| overlaps(r.0, r.0);
                        let expected = rows.iter().copied().filter(residual).collect::<Vec<_>>();
                        for probe in [false, true] {
                            let meter = Meter(file.clone(), Default::default());
                            let opts = ArrowReaderOptions::new().with_page_index_policy(if probe {
                                PageIndexPolicy::Optional
                            } else {
                                PageIndexPolicy::Skip
                            });
                            let mut reader = ParquetRecordBatchReaderBuilder::try_new_with_options(
                                meter.clone(),
                                opts,
                            )
                            .unwrap();
                            let meta = std::mem::take(&mut *meter.1.lock().unwrap());
                            let md = reader.metadata();
                            assert_eq!(md.num_row_groups(), 1);
                            let mut retained = vec![];
                            let mut predicted = N;
                            let pg = md.page_index_for_row_group(0);
                            if let (Some(ci), Some(oi)) = (pg.column_index(0), pg.offset_index(0)) {
                                assert!(probe && index);
                                let ColumnIndexMetaData::INT64(key) = ci else {
                                    panic!()
                                };
                                let loc = oi.page_locations();
                                assert_eq!(loc.len(), N / page);
                                assert_eq!(
                                    pg.offset_index(1).unwrap().page_locations().len(),
                                    N / (2 * page)
                                );
                                for (i, p) in loc.iter().enumerate() {
                                    let start = p.first_row_index as usize;
                                    let end = loc
                                        .get(i + 1)
                                        .map(|v| v.first_row_index as usize)
                                        .unwrap_or(N);
                                    assert_eq!(start, i * page);
                                    if overlaps(
                                        *key.min_value(i).unwrap(),
                                        *key.max_value(i).unwrap(),
                                    ) {
                                        retained.push(start..end);
                                    }
                                }
                                predicted = retained.iter().map(|r| r.len()).sum();
                                reader = reader.with_row_selection(
                                    RowSelection::from_consecutive_ranges(retained.into_iter(), N),
                                );
                            } else {
                                assert!(!index || !probe);
                            }
                            let mut candidates = vec![];
                            for b in reader.build().unwrap() {
                                let b = b.unwrap();
                                let vals = |i| {
                                    b.column(i)
                                        .as_any()
                                        .downcast_ref::<Int64Array>()
                                        .unwrap()
                                        .values()
                                        .iter()
                                        .copied()
                                };
                                candidates.extend(vals(0).zip(vals(1)));
                            }
                            assert_eq!(predicted, candidates.len());
                            assert_eq!(
                                expected,
                                candidates.into_iter().filter(residual).collect::<Vec<_>>()
                            );
                            let data = std::mem::take(&mut *meter.1.lock().unwrap());
                            let (mi, mb) = coalesce(meta, 0);
                            let (di, db) = coalesce(data.clone(), 0);
                            let (ci, cb) = coalesce(data, 65536);
                            println!("{ordered},{index},{page},{query},{probe},{predicted},{},{mb},{},{},{},{},{name}",expected.len(),mb+db,mi+di,mi+ci,mb+cb);
                        }
                    }
                }
            }
        }
    }
}

// Independent offline test on valid, locally rewritten SF1 fixtures only.
// Ranges are half-open. Keep metadata rounds separate from data coalescing.
fn sf() {
    use parquet::file::statistics::Statistics;
    use std::io::Write;
    let mut plan = std::io::BufWriter::new(std::fs::File::create("ranges.tsv").unwrap());
    println!("layout,dict,file,key,query,probe,rows,matches,sum,candidates,meta_bytes,total,spans,total_64k,spans_64k");
    for layout in ["input", "by_quantity"] {
        for dict in [0, 1] {
            for f in 0..11 {
                let file = Bytes::from(
                    std::fs::read(format!("target/sf1/{layout}-{dict}-{f}.parquet")).unwrap(),
                );
                for (k, cuts) in [(0, [216000, 220000, 224000, 236000]), (1, [90, 95, 96, 99])] {
                    for query in ["gt", "eq", "in"] {
                        let overlaps = |lo: i64, hi: i64| match query {
                            "gt" => hi > cuts[0],
                            "eq" => lo <= cuts[1] && cuts[1] <= hi,
                            _ => cuts.iter().any(|&v| lo <= v && v <= hi),
                        };
                        let mut expected = None;
                        for probe in [false, true] {
                            let meter = Meter(file.clone(), Default::default());
                            let opts = ArrowReaderOptions::new().with_page_index_policy(if probe {
                                PageIndexPolicy::Optional
                            } else {
                                PageIndexPolicy::Skip
                            });
                            let reader = ParquetRecordBatchReaderBuilder::try_new_with_options(
                                meter.clone(),
                                opts,
                            )
                            .unwrap();
                            let meta = std::mem::take(&mut *meter.1.lock().unwrap());
                            let md = reader.metadata();
                            assert_eq!(md.num_row_groups(), 1);
                            let group = md.row_group(0);
                            let rows = group.num_rows() as usize;
                            let Statistics::Int64(bounds) = group.column(k).statistics().unwrap()
                            else {
                                panic!()
                            };
                            let hit =
                                overlaps(*bounds.min_opt().unwrap(), *bounds.max_opt().unwrap());
                            let pg = md.page_index_for_row_group(0);
                            let mut candidates = 0;
                            let mut got = vec![];
                            if hit {
                                let reader = if probe {
                                    let ColumnIndexMetaData::INT64(key) =
                                        pg.column_index(k).unwrap()
                                    else {
                                        panic!()
                                    };
                                    let loc = pg.offset_index(k).unwrap().page_locations();
                                    assert_eq!(loc[0].first_row_index, 0);
                                    assert_eq!(loc.len(), key.min_values().len());
                                    assert!(pg.offset_index(1 - k).is_some());
                                    let keep = loc.iter().enumerate().filter_map(|(i, p)| {
                                        let start = p.first_row_index as usize;
                                        let end = loc
                                            .get(i + 1)
                                            .map(|v| v.first_row_index as usize)
                                            .unwrap_or(rows);
                                        assert!(end > start && end <= rows);
                                        match (key.min_value(i), key.max_value(i)) {
                                            (Some(&lo), Some(&hi)) => {
                                                overlaps(lo, hi).then_some(start..end)
                                            }
                                            _ => Some(start..end),
                                        }
                                    });
                                    let selection =
                                        RowSelection::from_consecutive_ranges(keep, rows);
                                    reader.with_row_selection(selection)
                                } else {
                                    reader
                                };
                                for b in reader.build().unwrap() {
                                    let b = b.unwrap();
                                    candidates += b.num_rows();
                                    let vals = |i| {
                                        b.column(i)
                                            .as_any()
                                            .downcast_ref::<Int64Array>()
                                            .unwrap()
                                            .iter()
                                    };
                                    got.extend(vals(0).zip(vals(1)).filter(|&(x, y)| {
                                        (if k == 0 { x } else { y }).is_some_and(|v| overlaps(v, v))
                                    }));
                                }
                            }
                            let matches = got.len();
                            let sum: i64 = got
                                .iter()
                                .map(|&(x, y)| (if k == 0 { x } else { y }).unwrap())
                                .sum();
                            if probe {
                                assert_eq!(expected.as_ref().unwrap(), &got);
                            } else {
                                expected = Some(got);
                            }
                            let data = std::mem::take(&mut *meter.1.lock().unwrap());
                            // Each stage can coalesce only after learning the offsets from the preceding one.
                            let (mi, mb) = coalesce(meta.clone(), 0);
                            let (di, db) = coalesce(data.clone(), 0);
                            let (ci, cb) = coalesce(data.clone(), 65536);
                            if !hit {
                                assert!(data.is_empty());
                            }
                            for kind in if hit { vec![probe] } else { vec![false, true] } {
                                println!("{layout},{dict},{f},{k},{query},{kind},{rows},{matches},{sum},{candidates},{mb},{},{},{},{}",mb+db,mi+di,mb+cb,mi+ci);
                                for (phase, spans) in
                                    [("meta", meta.clone()), ("data", data.clone())]
                                {
                                    for r in merged(spans, 0) {
                                        writeln!(plan,"{layout}\t{dict}\t{f}\t{k}\t{query}\t{kind}\t{phase}\t{}\t{}",r.start,r.end).unwrap();
                                    }
                                }
                            }
                            if !hit {
                                break;
                            } // Group proof is sufficient in both arms.
                        }
                    }
                }
            }
        }
    }
}
