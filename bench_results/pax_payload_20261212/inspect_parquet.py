"""Inspect local Parquet chunk capabilities without scanning payload values."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq


def inspect(db, path):
    path = path.resolve(strict=True)
    if not path.is_file() or any(char in str(path) for char in "*?["):
        raise ValueError("Provide an individual local file")
    metadata = pq.ParquetFile(path).metadata
    blooms = {
        (row, col): (offset, length)
        for row, col, offset, length in db.execute(
            "SELECT row_group_id, column_id, bloom_filter_offset, bloom_filter_length "
            "FROM parquet_metadata(?)",
            [str(path)],
        ).fetchall()
    }
    columns = []
    for i in range(metadata.num_columns):
        counts = Counter()
        for j in range(metadata.num_row_groups):
            chunk = metadata.row_group(j).column(i)
            offset, length = blooms[j, i]
            counts.update(
                chunks=1,
                statistics=int(chunk.is_stats_set),
                dictionary=int(chunk.has_dictionary_page),
                column_index=int(chunk.has_column_index),
                offset_index=int(chunk.has_offset_index),
                bloom_offset=int(offset is not None),
                bloom_length=int(length is not None),
            )
        columns.append({"column": metadata.schema.column(i).path, **counts})
    return {"file": path.name, "writer": metadata.created_by, "columns": columns}


def fixtures(db, directory):
    table = pa.table({"category": [i % 30 for i in range(10000)], "id": range(10000)})
    for indexed in [False, True]:
        path = directory / ("indexed.parquet" if indexed else "minimal.parquet")
        pq.write_table(
            table,
            path,
            row_group_size=2048,
            write_statistics=indexed,
            write_page_index=indexed,
            use_dictionary=indexed,
        )
        yield path
    path = directory / "mixed.parquet"
    db.register("fixture", table)
    db.execute(
        "COPY fixture TO ? (FORMAT PARQUET, ROW_GROUP_SIZE 2048, "
        "BLOOM_FILTER_FALSE_POSITIVE_RATIO 0.01)",
        [str(path)],
    )
    yield path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "files", nargs="*", type=Path, help="Defaults to synthetic fixtures"
    )
    args = parser.parse_args()
    with duckdb.connect() as db:
        if args.files:
            for path in args.files:
                print(json.dumps(inspect(db, path)))
        else:
            Path("target").mkdir(exist_ok=True)
            with TemporaryDirectory(dir="target") as tmp:
                for path in fixtures(db, Path(tmp)):
                    print(json.dumps(inspect(db, path)))


if __name__ == "__main__":
    main()
