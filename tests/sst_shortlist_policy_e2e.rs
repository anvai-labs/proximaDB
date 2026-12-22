//! ADR-104 D4 / TD-QTIER-3, end to end over REST v2. A shortlist multiplier named on a
//! collection, and one named on a request, reach the SST engine, and the debug explain
//! says which one the query ran with.
//!
//! The joins are the point. A multiplier travels REST request → transport-neutral
//! request → service configuration → engine parameters → the cascade's pool. A field
//! dropped at any hop leaves the pool at the collection's value or the formula's, and
//! the explain is where that shows.
//!
//! The query cache is the other thing this file pins. The cache answers a request with
//! the result of an earlier one, so a request's shortlist policy is part of its key: the
//! same request twice is answered from the cache, and then carries no engine access and
//! no Shortlist section; the same vector with another multiplier is a different query
//! and reaches the engine.
//!
//! One server per test function, from the shared `tests/common/pg_server.rs` fixture (its
//! catalog is anchored to its own temp dir). The storage lane runs this file by its `sst`
//! name.

use std::time::Duration;

use serde_json::{Value, json};
use tokio::time::sleep;

#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::TestPgServer;

const DIM: usize = 32;
const ROWS: usize = 2_000;

/// The query vector every compared request shares, so that only the request's shortlist
/// fields differ between them.
const QUERY: u64 = 7;

/// What the explain says when the collection's policy ran unmodified.
const COLLECTION_POOL: &str = "shortlist: top_k x 20 survivors per segment (collection)";
/// What it says for a request that names a multiplier of 5.
const REQUEST_POOL: &str = "shortlist: top_k x 5 survivors per segment (request)";
/// What it says for the collection's probe count, and for a request's count of 2.
const PROBE_4: &str = "coarse probe: 4 cells per segment, named by the query or its collection";
const PROBE_2: &str = "coarse probe: 2 cells per segment, named by the query or its collection";

/// Deterministic pseudo-random vector in `[-1, 1]`.
fn gen_vec(seed: u64, dim: usize) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(1);
    (0..dim)
        .map(|_| {
            state ^= state >> 30;
            state = state.wrapping_mul(0xBF58476D1CE4E5B9);
            state ^= state >> 27;
            state = state.wrapping_mul(0x94D049BB133111EB);
            state ^= state >> 31;
            ((state >> 11) as f32 / (1u64 << 53) as f32) * 2.0 - 1.0
        })
        .collect()
}

async fn create_collection(
    http: &reqwest::Client,
    base: &str,
    name: &str,
    policy: Value,
) -> (reqwest::StatusCode, String) {
    let response = http
        .post(format!("{base}/api/v2/collections"))
        .json(&json!({
            "name": name,
            "dimension": DIM,
            "engine": "sst",
            "distance_metric": "cosine",
            "enable_proxima_record": false,
            "index_policy": policy,
        }))
        .send()
        .await
        .expect("create send");
    let status = response.status();
    let body = response.text().await.unwrap_or_default();
    (status, body)
}

/// Insert `ROWS` records and flush them into one segment.
async fn insert_and_flush(
    http: &reqwest::Client,
    base: &str,
    server: &TestPgServer,
    name: &str,
) -> anyhow::Result<()> {
    for (batch, seeds) in (0..ROWS).collect::<Vec<_>>().chunks(250).enumerate() {
        let records: Vec<Value> = seeds
            .iter()
            .map(|&seed| json!({ "id": format!("r{seed}"), "vector": gen_vec(seed as u64, DIM) }))
            .collect();
        let response = http
            .post(format!("{base}/api/v2/collections/{name}/records/batch"))
            .json(&json!({ "records": records }))
            .send()
            .await
            .expect("insert send");
        let status = response.status();
        anyhow::ensure!(
            status.is_success(),
            "insert batch {batch}: {status} {}",
            response.text().await.unwrap_or_default()
        );
    }
    sleep(Duration::from_millis(750)).await;
    server.db().force_flush_collection(name).await?;
    Ok(())
}

/// One debug search for the vector `seed` builds, with `extra` merged into the request
/// body. Two requests with the same seed differ only in what `extra` names.
async fn search(
    http: &reqwest::Client,
    base: &str,
    name: &str,
    seed: u64,
    extra: Value,
) -> anyhow::Result<Value> {
    let mut body = json!({ "vector": gen_vec(seed, DIM), "top_k": 10, "debug": true });
    for (key, value) in extra.as_object().expect("an object of request fields") {
        body[key.as_str()] = value.clone();
    }
    let response = http
        .post(format!("{base}/api/v2/collections/{name}/search"))
        .json(&body)
        .send()
        .await
        .expect("search send");
    let status = response.status();
    let text = response.text().await.unwrap_or_default();
    anyhow::ensure!(status.is_success(), "search: {status} {text}");
    let searched: Value = serde_json::from_str(&text)?;
    let results = searched
        .get("results")
        .or_else(|| searched.get("matches"))
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    anyhow::ensure!(results > 0, "the search returned no results: {searched}");
    Ok(searched)
}

/// The lines of the explain's "Shortlist" section: what the engine says the query ran
/// with. `None` when no engine access reached the response — an answer served from the
/// query cache, or an exact scan, which keeps no shortlist.
fn shortlist_section(body: &Value) -> Option<Vec<String>> {
    body.pointer("/explain/sections")?
        .as_array()?
        .iter()
        .find(|section| section.get("header").and_then(Value::as_str) == Some("Shortlist"))
        .map(|section| {
            section["lines"]
                .as_array()
                .expect("section lines")
                .iter()
                .map(|line| line.as_str().expect("a line").to_string())
                .collect()
        })
}

/// The section of a search the engine answered; names the sections it got if it did not.
fn reported(body: &Value) -> Vec<String> {
    shortlist_section(body).unwrap_or_else(|| {
        panic!(
            "the engine reported no shortlist; sections: {:?}",
            body.pointer("/explain/sections")
        )
    })
}

/// Assert that a response came from the query cache, so carries no engine access.
fn assert_cached(label: &str, body: &Value) {
    assert!(
        shortlist_section(body).is_none(),
        "{label} was expected to be answered from the query cache; sections: {:?}",
        body.pointer("/explain/sections")
    );
}

/// Wait until the flushed segment serves a search: a vector never searched before comes
/// back with its shortlist. Right after a flush returns, a search can still be answered
/// without touching storage, so this waits for the cascade, bounded.
async fn wait_for_the_cascade(
    http: &reqwest::Client,
    base: &str,
    name: &str,
) -> anyhow::Result<()> {
    for attempt in 0..50u64 {
        let searched = search(http, base, name, 1_000 + attempt, json!({})).await?;
        if shortlist_section(&searched).is_some() {
            return Ok(());
        }
        sleep(Duration::from_millis(100)).await;
    }
    anyhow::bail!("no search of the flushed segment reported a shortlist within 5 s")
}

/// A collection that names a multiplier of 20 and a probe count of 4, flushed and
/// serving: what every test below starts from.
async fn named_collection(prefix: &str) -> anyhow::Result<(TestPgServer, String)> {
    let server = TestPgServer::start().await?;
    let (http, base) = server.rest_client()?;
    let name = server.unique_name(prefix);
    let (status, body) = create_collection(
        &http,
        &base,
        &name,
        json!({ "shortlist_multiplier": 20, "nprobe": 4 }),
    )
    .await;
    assert!(status.is_success(), "create: {status} {body}");
    insert_and_flush(&http, &base, &server, &name).await?;
    wait_for_the_cascade(&http, &base, &name).await?;
    Ok((server, name))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_shortlist_named_on_the_request_outranks_the_collection_and_is_its_own_cached_query()
-> anyhow::Result<()> {
    let (server, named) = named_collection("shortlist_policy").await?;
    let (http, base) = server.rest_client()?;

    let plain = search(&http, &base, &named, QUERY, json!({})).await?;
    assert_eq!(reported(&plain), vec![COLLECTION_POOL, PROBE_4]);

    // The same vector, a multiplier on the request: the request wins, and the
    // collection's probe count stands.
    let request_named = search(
        &http,
        &base,
        &named,
        QUERY,
        json!({ "shortlist_multiplier": 5 }),
    )
    .await?;
    assert_eq!(
        reported(&request_named),
        vec![REQUEST_POOL, PROBE_4],
        "a request for 5 survivors must reach the engine, not be answered with the cached result for 20"
    );

    // The same vector, a count on the request: it is the probe's width, and the
    // collection's multiplier stands.
    let narrow = search(&http, &base, &named, QUERY, json!({ "nprobe": 2 })).await?;
    assert_eq!(reported(&narrow), vec![COLLECTION_POOL, PROBE_2]);

    // The control that makes the two above mean something: the same request again is
    // answered from the query cache, so it carries no engine access.
    assert_cached(
        "plain",
        &search(&http, &base, &named, QUERY, json!({})).await?,
    );
    assert_cached(
        "a multiplier of 5",
        &search(
            &http,
            &base,
            &named,
            QUERY,
            json!({ "shortlist_multiplier": 5 }),
        )
        .await?,
    );

    server.shutdown().await;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_zero_on_the_wire_names_nothing() -> anyhow::Result<()> {
    let (server, named) = named_collection("shortlist_policy_zero").await?;
    let (http, base) = server.rest_client()?;
    assert_eq!(
        reported(&search(&http, &base, &named, QUERY, json!({})).await?),
        vec![COLLECTION_POOL, PROBE_4]
    );

    // A `0` for either field is the same request as one that names neither, so the cache
    // answers it. A `0` that became a real value — a multiplier of zero, or an
    // approximate search with a count of zero — would be a different query and reach the
    // engine instead.
    assert_cached(
        "shortlist_multiplier: 0",
        &search(
            &http,
            &base,
            &named,
            QUERY,
            json!({ "shortlist_multiplier": 0 }),
        )
        .await?,
    );
    assert_cached(
        "nprobe: 0",
        &search(&http, &base, &named, QUERY, json!({ "nprobe": 0 })).await?,
    );

    // A positive count is a different query, and the engine says so.
    assert_eq!(
        reported(&search(&http, &base, &named, QUERY, json!({ "nprobe": 2 })).await?),
        vec![COLLECTION_POOL, PROBE_2]
    );

    server.shutdown().await;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_index_policy_cannot_name_a_shortlist_for_an_exact_collection() -> anyhow::Result<()> {
    let server = TestPgServer::start().await?;
    let (http, base) = server.rest_client()?;

    // The exact scan keeps no shortlist, so the combination is refused at the boundary.
    let (status, body) = create_collection(
        &http,
        &base,
        &server.unique_name("shortlist_policy_exact"),
        json!({ "mode": "exact", "shortlist_multiplier": 20 }),
    )
    .await;
    assert_eq!(status, reqwest::StatusCode::BAD_REQUEST, "{body}");
    assert!(body.contains("shortlist_multiplier"), "{body}");

    // `nprobe` is refused with `exact` too.
    let (status, body) = create_collection(
        &http,
        &base,
        &server.unique_name("shortlist_policy_exact_nprobe"),
        json!({ "mode": "exact", "nprobe": 4 }),
    )
    .await;
    assert_eq!(status, reqwest::StatusCode::BAD_REQUEST, "{body}");
    assert!(body.contains("nprobe"), "{body}");

    server.shutdown().await;
    Ok(())
}
