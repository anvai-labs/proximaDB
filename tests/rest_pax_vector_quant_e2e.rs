//! TD-RESTQUANT-1 end-to-end validation through the real REST v2 server.
//!
//! Covers:
//! 1. Creating a collection over REST v2 with every accepted `pax_vector_quant`
//!    value (`rabitq`, `sq8`, `rawf32`, aliases `raw_f32`/`raw`/`f32`, `auto`,
//!    and case/whitespace variations) and reading the resolved quantization back
//!    from `POST /api/v2/collections`, `GET /api/v2/collections/{id}`, and
//!    `GET /api/v2/collections`.
//! 2. Rejecting unrecognized values (`invalid`, empty string, whitespace-only,
//!    unsupported codec names) fail-closed with HTTP 400 and a specific error
//!    naming the invalid value and accepted options — never silently defaulting
//!    or creating the collection.
//! 3. Backward-compatibility when `pax_vector_quant` is omitted (resolves to
//!    the default `"rabitq"`).
//! 4. Precedence check: legacy `pax_vector_format:off` tag outranking
//!    `pax_vector_quant: "rabitq"` resolves to `"rawf32"` on GET (proving GET
//!    reports the `resolve_pax_vector_quant` outcome, not a raw input echo).

use std::time::Duration;

#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::TestPgServer;

fn http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .no_proxy()
        .build()
        .expect("build reqwest client")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rest_pax_vector_quant_round_trips_all_accepted_values_and_rejects_unknown() {
    // Isolate from any ambient quantization env vars in the host shell.
    // SAFETY: each `tests/*.rs` file compiles as its own binary and this test
    // runs single-test before starting the server.
    unsafe {
        std::env::remove_var("PROXIMADB_PAX_VECTOR_QUANT");
        std::env::remove_var("PROXIMADB_PAX_QUANT_DISABLE");
    }

    let server = TestPgServer::start().await.expect("server start");
    let client = http_client();
    let base = server.rest_url();

    // 1. Every accepted value + alias + case variation round-trips through
    //    POST -> catalog persistence -> GET + LIST with canonical spelling.
    let accepted_cases = [
        ("quant_rabitq", "rabitq", "rabitq"),
        ("quant_rabitq_case", " RaBitQ ", "rabitq"),
        ("quant_sq8", "sq8", "sq8"),
        ("quant_sq8_upper", "SQ8", "sq8"),
        ("quant_rawf32", "rawf32", "rawf32"),
        ("quant_raw_f32_alias", "raw_f32", "rawf32"),
        ("quant_raw_alias", "RAW", "rawf32"),
        ("quant_f32_alias", "f32", "rawf32"),
        ("quant_auto", "auto", "auto"),
        ("quant_auto_upper", "AUTO", "auto"),
    ];

    for (name, input, expected) in accepted_cases {
        let create_resp = client
            .post(format!("{base}/api/v2/collections"))
            .json(&serde_json::json!({
                "name": name,
                "dimension": 32,
                "engine": "sst",
                "pax_vector_quant": input,
            }))
            .send()
            .await
            .expect("POST /api/v2/collections");
        let status = create_resp.status();
        let create_body: serde_json::Value = create_resp
            .json()
            .await
            .expect("decode create response JSON");
        assert!(
            status.is_success(),
            "create '{name}' with pax_vector_quant='{input}' failed: status={status}, body={create_body}"
        );
        assert_eq!(
            create_body["pax_vector_quant"].as_str(),
            Some(expected),
            "POST response pax_vector_quant mismatch for '{name}' (input='{input}'): {create_body}"
        );

        // Read back via GET /api/v2/collections/{name}
        let get_resp = client
            .get(format!("{base}/api/v2/collections/{name}"))
            .send()
            .await
            .expect("GET /api/v2/collections/{name}");
        assert!(
            get_resp.status().is_success(),
            "GET '{name}' failed: {}",
            get_resp.status()
        );
        let get_body: serde_json::Value = get_resp.json().await.expect("decode GET response JSON");
        assert_eq!(
            get_body["pax_vector_quant"].as_str(),
            Some(expected),
            "GET response pax_vector_quant mismatch for '{name}' (input='{input}'): {get_body}"
        );
    }

    // 2. Omitted pax_vector_quant stays backward-compatible and resolves to
    //    the default "rabitq".
    let omitted_name = "quant_omitted_default";
    let omitted_resp = client
        .post(format!("{base}/api/v2/collections"))
        .json(&serde_json::json!({
            "name": omitted_name,
            "dimension": 32,
            "engine": "sst",
        }))
        .send()
        .await
        .expect("POST omitted pax_vector_quant");
    assert!(
        omitted_resp.status().is_success(),
        "omitted pax_vector_quant must remain backward-compatible"
    );
    let omitted_create_body: serde_json::Value = omitted_resp.json().await.expect("decode JSON");
    assert_eq!(
        omitted_create_body["pax_vector_quant"].as_str(),
        Some("rabitq"),
        "omitted pax_vector_quant should resolve to default 'rabitq': {omitted_create_body}"
    );
    let omitted_get: serde_json::Value = client
        .get(format!("{base}/api/v2/collections/{omitted_name}"))
        .send()
        .await
        .expect("GET omitted collection")
        .json()
        .await
        .expect("decode GET JSON");
    assert_eq!(omitted_get["pax_vector_quant"].as_str(), Some("rabitq"));

    // 3. Precedence check: legacy `pax_vector_format:off` outranks
    //    `pax_vector_quant: "rabitq"`, so GET surfaces the resolved "rawf32".
    let tag_override_name = "quant_legacy_tag_override";
    let tag_resp = client
        .post(format!("{base}/api/v2/collections"))
        .json(&serde_json::json!({
            "name": tag_override_name,
            "dimension": 32,
            "engine": "sst",
            "pax_vector_quant": "rabitq",
            "tags": ["pax_vector_format:off"],
        }))
        .send()
        .await
        .expect("POST tag override");
    assert!(tag_resp.status().is_success());
    let tag_get: serde_json::Value = client
        .get(format!("{base}/api/v2/collections/{tag_override_name}"))
        .send()
        .await
        .expect("GET tag override")
        .json()
        .await
        .expect("decode GET JSON");
    assert_eq!(
        tag_get["pax_vector_quant"].as_str(),
        Some("rawf32"),
        "GET must report resolved quantization (pax_vector_format:off -> rawf32): {tag_get}"
    );

    // 4. LIST /api/v2/collections surfaces resolved pax_vector_quant per item.
    let list_body: serde_json::Value = client
        .get(format!("{base}/api/v2/collections?limit=100"))
        .send()
        .await
        .expect("GET /api/v2/collections")
        .json()
        .await
        .expect("decode LIST JSON");
    let listed = list_body["collections"]
        .as_array()
        .expect("collections array in LIST response");
    for (name, _, expected) in accepted_cases {
        let item = listed
            .iter()
            .find(|c| c["name"].as_str() == Some(name))
            .unwrap_or_else(|| panic!("collection '{name}' missing from LIST response"));
        assert_eq!(
            item["pax_vector_quant"].as_str(),
            Some(expected),
            "LIST summary pax_vector_quant mismatch for '{name}': {item}"
        );
    }

    // 5. Fail-closed rejection: unrecognized values (including empty and
    //    whitespace-only) MUST return HTTP 400 naming the bad value and valid
    //    options, and MUST NOT create the collection.
    for (idx, invalid) in ["invalid", "", "   ", "fp16", "pq8"].iter().enumerate() {
        let bad_name = format!("quant_rejected_{idx}");
        let bad_resp = client
            .post(format!("{base}/api/v2/collections"))
            .json(&serde_json::json!({
                "name": bad_name,
                "dimension": 32,
                "engine": "sst",
                "pax_vector_quant": invalid,
            }))
            .send()
            .await
            .expect("POST invalid pax_vector_quant");
        let status = bad_resp.status();
        let body_text = bad_resp.text().await.expect("read error body");
        assert_eq!(
            status,
            reqwest::StatusCode::BAD_REQUEST,
            "pax_vector_quant='{invalid}' must be rejected with 400, got {status}: {body_text}"
        );
        assert!(
            body_text.contains(invalid),
            "400 error body must name rejected value '{invalid}': {body_text}"
        );
        for expected_choice in ["rabitq", "sq8", "rawf32", "auto"] {
            assert!(
                body_text.contains(expected_choice),
                "400 error body must list accepted value '{expected_choice}': {body_text}"
            );
        }

        // Confirm the rejected collection was NOT created.
        let missing_resp = client
            .get(format!("{base}/api/v2/collections/{bad_name}"))
            .send()
            .await
            .expect("GET rejected collection");
        assert_eq!(
            missing_resp.status(),
            reqwest::StatusCode::NOT_FOUND,
            "rejected collection '{bad_name}' must not exist after 400"
        );
    }
}
