// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! One suite that asks every engine the same questions on every store. How it
//! works, and how to add a question: `tests/conformance/mod.rs`.

#[path = "common/pg_server.rs"]
mod pg_server;

mod conformance;
