// Copyright (C) 2025 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! MVCC version resolution for vector freshness, extracted from the root
//! `core/search` module (TD-DECOMP-45).
//!
//! [`mvcc_resolution::MvccResolver`] keeps the newest copy of each id, in the order that
//! every read uses, and drops the dead ones. Depends only on `proximadb-records`.

pub mod mvcc_resolution;
