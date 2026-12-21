# Local Parquet summary worker · 2026-12-20

Qualification adapter for one trusted immutable fixture file per process.
The host owns admission, catalog access, authorization, placement, scratch
and durable replay. This worker has no catalog client or retry loop.
Use the existing FactGroups implementation for post-delete Arrow batches
(k and v, nullable Int64). Read at most 8 MiB plus one detection byte and
decode the same bytes checked against the supplied digest. Accept 1..65536
physical rows, ordinal 0..7, at most one position deletion and a positive
group limit no greater than physical rows.

One path argument and one exact big-endian request on stdin. FJQ1 followed
by a 32-byte attempt binding, 32-byte file SHA-256, u32 ordinal, u64 rows,
u64 deleted position (all ones for none), u32 group cap. On success return
FJR1, SHA-256 of request, u32 payload length, FJS1, then SHA-256 of all
preceding reply bytes. The caller checks EOF and exit status. No partial
result is usable. This private pipe contract assumes trusted local inputs.
It does not qualify remote execution, Iceberg visibility or new SQL types.
