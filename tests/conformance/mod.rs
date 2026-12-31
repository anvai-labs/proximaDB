// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! The conformance matrix: question × engine × store, one test per cell, named
//! `conformance::<module>::<question>::<engine>_<store>`.
//!
//! A cell goes through its stages in order (`unflushed`, `flushed`, `restarted`)
//! and reports what is wrong as `"<stage>/<surface>"` with what it saw. A fault
//! that is known is a row in [`known::KNOWN`]. The cell fails for a fault that has
//! no row, for one that looks different from its row, and for a row whose fault
//! is gone: the change that fixes a fault corrects its row.
//!
//! What goes wrong before a question is asked (a server that does not start, a
//! write that is refused) is a panic. No row can excuse it.
//!
//! The S3 cells are ignored unless asked for, and need `--features aws`,
//! `CONFORMANCE_S3_URL` (`s3://bucket/prefix`) and the `AWS_*` variables of the
//! endpoint.

mod compaction;
mod damage;
mod export;
mod filters;
mod harness;
mod insert;
mod known;
mod lifecycle;
mod m1;
mod names;
mod read;
mod search;

/// One test per engine and store for `$check(cell, stage)`, an `async fn` that
/// asks its question at each stage. The rows are [`harness::ROWS`], or what
/// `$write(cell)` puts into the collection.
macro_rules! cells {
    ($question:ident, $check:expr) => {
        crate::conformance::cells!($question, async |cell| cell.write_the_rows().await, $check);
    };
    ($question:ident, $write:expr, $check:expr) => {
        crate::conformance::cells!(@run $question, async |cell| {
            crate::conformance::harness::through_the_stages(cell, $write, $check).await
        });
    };
    // The collection has an in-memory index, and the server uses it.
    (@indexed $question:ident, $check:expr) => {
        crate::conformance::cells!(@indexed $question, async |cell| cell.write_the_rows().await, $check);
    };
    (@indexed $question:ident, $write:expr, $check:expr) => {
        crate::conformance::cells!(@on [sst_local nova_local helix_local sst_s3 nova_s3 helix_s3]
            $question, true, async |cell| {
                crate::conformance::harness::through_the_stages(cell, $write, $check).await
            });
    };
    (@run $question:ident, $run:expr) => {
        crate::conformance::cells!(@on [sst_local nova_local helix_local sst_s3 nova_s3 helix_s3]
            $question, false, $run);
    };
    // A question about the files themselves, on local disk.
    (@local $question:ident, $run:expr) => {
        crate::conformance::cells!(@on [sst_local nova_local helix_local] $question, false, $run);
    };
    // A question for SST only: what SQL makes is always an SST table.
    (@sst $question:ident, $run:expr) => {
        crate::conformance::cells!(@on [sst_local sst_s3] $question, false, $run);
    };
    (@on [$($column:ident)+] $question:ident, $indexed:expr, $run:expr) => {
        mod $question {
            #[allow(unused_imports)]
            use super::*;
            use crate::conformance::harness::{Engine, Store, run};
            const INDEXED: bool = $indexed;
            $(crate::conformance::cells!(@column $column, $run);)+
        }
    };
    (@column sst_local, $run:expr) => {
        crate::conformance::cells!(@one sst_local, Engine::Sst, Store::Local, $run);
    };
    (@column nova_local, $run:expr) => {
        crate::conformance::cells!(@one nova_local, Engine::Nova, Store::Local, $run);
    };
    (@column helix_local, $run:expr) => {
        crate::conformance::cells!(@one helix_local, Engine::Helix, Store::Local, $run);
    };
    (@column sst_s3, $run:expr) => {
        crate::conformance::cells!(@s3 sst_s3, Engine::Sst, $run);
    };
    (@column nova_s3, $run:expr) => {
        crate::conformance::cells!(@s3 nova_s3, Engine::Nova, $run);
    };
    (@column helix_s3, $run:expr) => {
        crate::conformance::cells!(@s3 helix_s3, Engine::Helix, $run);
    };
    (@s3 $name:ident, $engine:expr, $run:expr) => {
        crate::conformance::cells!(@one $name, $engine, Store::S3, $run,
            #[ignore = "needs an S3 endpoint"]);
    };
    (@one $name:ident, $engine:expr, $store:expr, $run:expr $(, #[$ignore:meta])?) => {
        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        $(#[$ignore])?
        async fn $name() {
            let test = concat!(module_path!(), "::", stringify!($name));
            run(test, $engine, $store, INDEXED, $run).await;
        }
    };
}
pub(crate) use cells;
