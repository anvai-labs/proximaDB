//! One trusted local FJQ1 control. The host owns grants, credits and recovery.
use bytes::Bytes;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use proximadb_execution_contracts::fact_groups::FactGroups;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Write};

type Error = Box<dyn std::error::Error>;
const MAX_FILE: usize = 8 * 1024 * 1024;

fn reply(req: &[u8; 92], data: Vec<u8>) -> Result<Vec<u8>, Error> {
    let ordinal = u32::from_be_bytes(req[68..72].try_into()?);
    let rows = u64::from_be_bytes(req[72..80].try_into()?);
    let deleted = u64::from_be_bytes(req[80..88].try_into()?);
    let limit = u32::from_be_bytes(req[88..92].try_into()?);
    if &req[..4] != b"FJQ1"
        || ordinal >= 8
        || !(1..=65536).contains(&rows)
        || !(1..=rows).contains(&u64::from(limit))
        || (deleted != u64::MAX && deleted >= rows)
        || data.len() > MAX_FILE
        || Sha256::digest(&data)[..] != req[36..68]
    {
        return Err("invalid task or file".into());
    }

    let builder = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(data))?;
    let fields = builder.schema().fields();
    if fields.len() != 2
        || fields[0].name() != "k"
        || fields[1].name() != "v"
        || fields
            .iter()
            .any(|f| f.data_type() != &arrow_schema::DataType::Int64)
        || builder.metadata().file_metadata().num_rows() != i64::try_from(rows)?
    {
        return Err("wrong file schema or row count".into());
    }
    let limit = usize::try_from(limit)?;
    let mut groups = FactGroups::with_payload_budget(limit, 4 + limit * 40)?;
    let mut offset = 0;
    for result in builder.with_batch_size(2048).build()? {
        let batch = result?;
        let end = offset + u64::try_from(batch.num_rows())?;
        if end > rows {
            return Err("unexpected rows".into());
        }
        if (offset..end).contains(&deleted) {
            let i = usize::try_from(deleted - offset)?;
            groups.push(&batch.slice(0, i))?;
            groups.push(&batch.slice(i + 1, batch.num_rows() - i - 1))?;
        } else {
            groups.push(&batch)?;
        }
        offset = end;
    }
    if offset != rows {
        return Err("incomplete file".into());
    }
    let payload = groups.finish()?;
    let mut out = Vec::with_capacity(72 + payload.len());
    out.extend(b"FJR1");
    out.extend(Sha256::digest(req));
    out.extend(u32::try_from(payload.len())?.to_be_bytes());
    out.extend(payload);
    let digest = Sha256::digest(&out);
    out.extend(digest);
    Ok(out)
}

fn main() -> Result<(), Error> {
    let mut args = std::env::args_os().skip(1);
    let path = args.next().ok_or("file required")?;
    let mut req = [0u8; 92];
    let mut input = std::io::stdin().lock();
    input.read_exact(&mut req)?;
    if args.next().is_some() || input.read(&mut [0])? != 0 {
        return Err("trailing input".into());
    }
    let mut data = Vec::new();
    File::open(path)?
        .take(u64::try_from(MAX_FILE + 1)?)
        .read_to_end(&mut data)?;
    let out = reply(&req, data)?;
    let mut output = std::io::stdout().lock();
    output.write_all(&out)?;
    output.flush()?;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Int64Array, RecordBatch};
    use parquet::arrow::ArrowWriter;
    use std::sync::Arc;

    #[test]
    fn bound_reply_checks_pin_limits_and_delete() -> Result<(), Box<dyn std::error::Error>> {
        let batch = RecordBatch::try_from_iter([
            (
                "k",
                Arc::new(Int64Array::from(vec![7, 8, 7])) as arrow_array::ArrayRef,
            ),
            (
                "v",
                Arc::new(Int64Array::from(vec![3, 1, 2])) as arrow_array::ArrayRef,
            ),
        ])?;
        let mut writer = ArrowWriter::try_new(Vec::new(), batch.schema(), None)?;
        writer.write(&batch)?;
        let data = writer.into_inner()?;
        let mut req = [0u8; 92];
        req[..4].copy_from_slice(b"FJQ1");
        req[36..68].copy_from_slice(&Sha256::digest(&data));
        req[79] = 3;
        req[87] = 1;
        req[91] = 1;
        let out = reply(&req, data.clone())?;
        assert_eq!(&out[..4], b"FJR1");
        assert_eq!(&out[4..36], &Sha256::digest(req)[..]);
        assert_eq!(&out[40..44], b"FJS1");
        assert_eq!(&out[68..84], &5i128.to_be_bytes());
        for (i, n) in [
            (0, 1),
            (36, 99),
            (71, 8),
            (79, 2),
            (87, 3),
            (87, 0),
            (91, 0),
            (91, 4),
        ] {
            let mut bad = req;
            bad[i] = n;
            assert!(reply(&bad, data.clone()).is_err(), "byte {i}");
        }
        Ok(())
    }
}
