use parquet::{arrow::arrow_reader::ParquetRecordBatchReaderBuilder, basic::Encoding};
fn main() {
    let path = std::env::args().nth(1).unwrap();
    let r = ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(path).unwrap()).unwrap();
    let md = r.metadata();
    for g in md.row_groups() {
        for c in g.columns() {
            let mask = c.page_encoding_stats_mask();
            let complete = c.dictionary_page_offset().is_some()
                && mask.is_some_and(|m| {
                    m.is_only(Encoding::RLE_DICTIONARY) || m.is_only(Encoding::PLAIN_DICTIONARY)
                });
            let length = c
                .dictionary_page_offset()
                .map(|o| c.data_page_offset() - o)
                .unwrap_or(0);
            println!(
                "{},{},{},{},{},{}",
                c.column_path().string(),
                c.column_type(),
                mask.is_some(),
                complete,
                length,
                c.compressed_size()
            );
        }
    }
}
