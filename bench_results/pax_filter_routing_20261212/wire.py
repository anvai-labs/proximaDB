# SPDX-License-Identifier: Apache-2.0
"""Compare byte footprints of equivalent numeric page descriptors. No timing claims."""

import csv
import io
import json
import random
import struct
import sys

import avro.datafile
import avro.io
import avro.schema
import msgpack
import pyarrow as pa
import pyarrow.parquet as pq
import zstandard as zstd
from google.protobuf import descriptor_pb2 as descriptors
from google.protobuf import descriptor_pool, message_factory

FIELDS = ("page_id", "byte_offset", "row_count", "lower", "upper", "null_count")
FORMATS = "IQHIIH"
COUNT = 65536


def descriptors_for_pages():
    return [
        (i * 3 + 1, i << 17, 256, 1700000000 + i * 64, 1700000063 + i * 64, i * 37 % 23)
        for i in range(COUNT)
    ]


def as_avro(records):
    schema = avro.schema.parse(
        json.dumps(
            {
                "type": "record",
                "name": "Page",
                "fields": [
                    {"name": name, "type": "long" if i == 1 else "int"}
                    for i, name in enumerate(FIELDS)
                ],
            }
        )
    )
    sink = io.BytesIO()
    writer = avro.datafile.DataFileWriter(
        sink, avro.io.DatumWriter(), schema, codec="null"
    )
    for record in records:
        writer.append(record)
    writer.flush()
    data = sink.getvalue()
    writer.close()
    with avro.datafile.DataFileReader(
        io.BytesIO(data), avro.io.DatumReader()
    ) as reader:
        check(list(reader), records)
    return data


def as_proto(rows):
    field = descriptors.FieldDescriptorProto
    file = descriptors.FileDescriptorProto(name="pages.proto", syntax="proto3")
    page = file.message_type.add(name="Page")
    for i, name in enumerate(FIELDS):
        page.field.add(
            name=name,
            number=i + 1,
            type=field.TYPE_UINT64 if i == 1 else field.TYPE_UINT32,
        )
    file.message_type.add(name="Directory").field.add(
        name="pages",
        number=1,
        type=field.TYPE_MESSAGE,
        label=field.LABEL_REPEATED,
        type_name=".Page",
    )
    directory = message_factory.GetMessageClass(
        descriptor_pool.DescriptorPool().Add(file).message_types_by_name["Directory"]
    )
    data = directory(pages=rows).SerializeToString()
    check(
        [
            dict(zip(FIELDS, [getattr(p, name) for name in FIELDS], strict=True))
            for p in directory.FromString(data).pages
        ],
        rows,
    )
    return data


def as_parquet(records, compression, encoding="PLAIN"):
    schema = pa.schema(
        [
            (k, {"I": pa.uint32(), "Q": pa.uint64(), "H": pa.uint16()}[fmt])
            for k, fmt in zip(FIELDS, FORMATS, strict=True)
        ]
    )
    sink = io.BytesIO()
    pq.write_table(
        pa.Table.from_pylist(records, schema=schema),
        sink,
        row_group_size=4096,
        use_dictionary=False,
        column_encoding=encoding,
        compression=compression,
        compression_level=3 if compression == "zstd" else None,
    )
    data = sink.getvalue()
    check(pq.ParquetFile(io.BytesIO(data)).read().to_pylist(), records)
    return data


def check(decoded, rows):
    if decoded != rows:
        raise ValueError("round trip failed")


def irregular():
    rng = random.Random(23)
    rows = []
    offset = 0
    for i in range(COUNT):
        count = rng.randint(128, 256)
        lo = rng.randrange(1 << 30)
        hi = lo + rng.randrange(1 << 30)
        rows.append((i * 3 + 1, offset, count, lo, hi, rng.randrange(count + 1)))
        offset += rng.randint(32768, 262144)
    return rows


def delta_blocks(rows):
    # Six columns per independently addressable block. Each column stores
    # an anchor, minimum signed delta, bit width and packed deviations.
    width = 256
    header = struct.Struct("<QqB")
    index = struct.Struct(f"<{COUNT//width + 1}I")
    payload = bytearray()
    offsets = [0]
    for start in range(0, COUNT, width):
        for values in zip(*rows[start : start + width], strict=True):
            deltas = [values[i] - values[i - 1] for i in range(1, width)]
            base = min(deltas)
            bits = (max(deltas) - base).bit_length()
            packed = sum((x - base) << (bits * i) for i, x in enumerate(deltas))
            payload.extend(header.pack(values[0], base, bits))
            payload.extend(packed.to_bytes((bits * (width - 1) + 7) // 8, "little"))
        offsets.append(len(payload))
    data = index.pack(*offsets) + payload
    for i, offset in enumerate(index.unpack_from(data)[:-1]):
        cursor = index.size + offset
        columns = []
        for _ in FIELDS:
            first, base, bits = header.unpack_from(data, cursor)
            cursor += header.size
            size = (bits * (width - 1) + 7) // 8
            packed = int.from_bytes(data[cursor : cursor + size], "little")
            cursor += size
            values = [first]
            for _ in range(1, width):
                values.append(values[-1] + base + (packed & ((1 << bits) - 1)))
                packed >>= bits
            columns.append(values)
        check(cursor, index.size + offsets[i + 1])
        check(list(zip(*columns, strict=True)), rows[i * width : (i + 1) * width])
    return data


def measure(out, case, rows):
    records = [dict(zip(FIELDS, row, strict=True)) for row in rows]
    compressor = zstd.ZstdCompressor(level=3)

    def report(name, data, compressed=None):
        if compressed is None:
            compressed = compressor.compress(data)
            check(zstd.ZstdDecompressor().decompress(compressed), data)
        out.writerow(
            [case, name, COUNT, len(data), f"{len(data)/COUNT:.3f}", len(compressed)]
        )

    for name, values in (("objects", records), ("arrays", rows)):
        j = json.dumps(values, separators=(",", ":")).encode()
        m = msgpack.packb(values, use_bin_type=True)
        expected = [list(row) for row in values] if name == "arrays" else records
        check(json.loads(j), expected)
        check(msgpack.unpackb(m, raw=False), expected)
        report("json_" + name, j)
        report("msgpack_" + name, m)
    report("protobuf", as_proto(records))
    report("avro_ocf", as_avro(records))
    report("parquet", as_parquet(records, "NONE"), as_parquet(records, "zstd"))
    report(
        "parquet_delta",
        as_parquet(records, "NONE", "DELTA_BINARY_PACKED"),
        as_parquet(records, "zstd", "DELTA_BINARY_PACKED"),
    )
    report("indexed_delta", delta_blocks(rows))
    row = struct.Struct("<" + FORMATS)
    data = b"".join(row.pack(*r) for r in rows)
    check(list(row.iter_unpack(data)), rows)
    report("packed_rows", data)
    columns = [struct.Struct(f"<{COUNT}{fmt}") for fmt in FORMATS]
    data = b"".join(
        col.pack(*values)
        for col, values in zip(columns, zip(*rows, strict=True), strict=True)
    )
    values = []
    cursor = 0
    for col in columns:
        values.append(col.unpack_from(data, cursor))
        cursor += col.size
    check(list(zip(*values, strict=True)), rows)
    report("packed_columns", data)


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "case",
            "encoding",
            "entries",
            "raw_bytes",
            "raw_bytes_per_entry",
            "zstd3_bytes",
        ]
    )
    measure(writer, "regular", descriptors_for_pages())
    measure(writer, "irregular", irregular())
