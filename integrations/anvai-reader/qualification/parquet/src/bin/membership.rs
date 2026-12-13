// Offline diagnostic on the known SF1 files, restricted to physically i64 signed keys.
use parquet::{
    arrow::arrow_reader::ParquetRecordBatchReaderBuilder,
    basic::{Encoding, Type},
    column::page::Page,
    file::serialized_reader::SerializedPageReader,
};
use std::{io::Write, sync::Arc};
fn main() {
    let source = std::env::args().nth(1).unwrap();
    let f = std::fs::File::open(&source).unwrap();
    let builder = ParquetRecordBatchReaderBuilder::try_new(f.try_clone().unwrap()).unwrap();
    let md = builder.metadata();
    assert_eq!(md.num_row_groups(), 1);
    let g = md.row_group(0);
    let f = Arc::new(f);
    for (i, c) in g.columns().iter().enumerate() {
        if c.column_type() != Type::INT64
            || builder.schema().field(i).data_type() != &arrow::datatypes::DataType::Int64
        {
            continue;
        }
        assert!(c.page_encoding_stats_mask().is_some_and(
            |m| m.is_only(Encoding::RLE_DICTIONARY) || m.is_only(Encoding::PLAIN_DICTIONARY)
        ));
        assert!(c.dictionary_page_offset().is_some());
        let mut r = SerializedPageReader::new(f.clone(), c, g.num_rows() as usize, None).unwrap();
        let Page::DictionaryPage {
            buf,
            num_values,
            encoding,
            ..
        } = r.next().unwrap().unwrap()
        else {
            panic!()
        };
        assert_eq!(encoding, Encoding::PLAIN);
        assert_eq!(buf.len(), num_values as usize * 8);
        let mut file = std::fs::File::create(format!("{source}.{i}")).unwrap();
        file.write_all(&buf).unwrap();
    }
}
