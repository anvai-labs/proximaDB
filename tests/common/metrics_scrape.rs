// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0

//! Read samples out of a `/metrics/prometheus` scrape.

/// Embedding bytes the WAL accepted, per tenant, collection and precision.
pub const INGESTED_BYTES: &str = "proximadb_embedding_ingested_bytes_total";

/// The value of every series of `metric` that carries all of `labels`, in
/// scrape order. All of them, not the first: a write counted under a second
/// series as well must not go unnoticed.
pub fn samples(scrape: &str, metric: &str, labels: &[(&str, &str)]) -> Vec<i64> {
    scrape
        .lines()
        .filter_map(|line| {
            line.strip_prefix(metric)?
                .strip_prefix('{')?
                .split_once('}')
        })
        .filter(|(have, _)| {
            labels.iter().all(|(name, value)| {
                have.split(',')
                    .any(|pair| pair == format!("{name}=\"{value}\""))
            })
        })
        .filter_map(|(_, value)| value.trim().parse().ok())
        .collect()
}
