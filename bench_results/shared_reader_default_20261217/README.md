# Shared AnvaiReader default evidence

The pinned reader is `345f0db7b942d9243a17c36d2a2292e6349df359` (pgdatalake #624,
which contains the merged #401), with native executable SHA-256
`40b46ebf67e5191ac5d70d56bca9be199bba2eedb547320112ae61e4e6676367`. The
reviewed code is ProximaDB `834ada91e3ec71194e5ed099488953421f890559` on
develop `24d5369c4c6edf85e207f59bd66c94ca152594ff`. The executable was built
from pre-squash revision `db1e762e0f4deb1ef8a4195a280018c4df1e3d75`, which
no branch keeps after the restructure. Against the reviewed commit, `lib.rs`
differs only inside a `#[cfg(test)]` module, so the compiled sources are
identical. The corpus ran on 2026-12-26;
the directory name keeps the series date of the earlier qualification.

All 448 statements completed natively. SF1 matched 224 primary references.
SF10 matched 222 PostgreSQL references and two more (pg103.001, pg103.085)
against independent answers derived by `derive_fee.py` (Python integer
arithmetic over the pinned Iceberg inputs) and bound before the corpus. The
offline `alternate.py` verifier separately matched the same two native
outputs against DuckDB on the same snapshots. The two SF10 PostgreSQL
reference timeouts remain separate from native failures. There were zero
fallbacks and zero execution failures.

- [Complete statement ledger](statements.csv)
- [Run summaries, input inventories and identity hashes](summary.json)
- [Independent returns proof](alternate.json)
- [Targeted returns run summary](returns-summary.json)
- [Loopback policy evidence](loopback.log)
- [Method and reproduction](../../integrations/anvai-reader/qualification/native-sql/SHARED_DEFAULT.md)

The loopback log records the upstream 16-group fixture. Unset, auto and
budgeted each made 38 range requests; off made 55; bulk made 37 by
coalescing the first file's two ranges. Unset therefore inherits Budgeted,
and Bulk is distinguishable from the inherited policy.

The loopback log used a release wrapper for `cargo test` because the local
`cache_loopback.py` harness invokes `cargo test` without `--release`. The
uncommitted `release-bin/cargo` wrapper on `PATH` only adds that flag; the
target directory came from `CARGO_TARGET_DIR` and the pin from the adapter
manifest, both supplied by the caller. The physical proof is local-only; CI
separately guards the unset adapter field.
