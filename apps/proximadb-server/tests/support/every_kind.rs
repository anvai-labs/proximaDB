//! One small write of every kind that REST takes, and what a later start of the server
//! must answer. Traces have no REST route; `src/observability/storage` tests them.
//!
//! The first run writes. The second run finds it all, then changes, deletes and adds. The
//! third run finds that. A delete is made in the run after the write, so a write that was
//! lost is not taken for a delete that was kept.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use reqwest::{Client, Method};
use serde_json::{Value, json};

type Request = (Method, String, Option<Value>);

/// Requests for the row `id` with the text `value`.
struct Kind {
    name: &'static str,
    create: fn(&str, &str) -> Request,
    read: fn(&str) -> Request,
    update: fn(&str, &str) -> Request,
    delete: fn(&str) -> Request,
}

const RECORDS: &str = "/collections/vectors/records";
const DOCUMENTS: &str = "/document-collections/documents/documents";
const NODES: &str = "/graphs/graph/nodes";
const EDGES: &str = "/graphs/graph/edges";
const NAMESPACE: &str = "/observability/namespaces/app";

const KINDS: [Kind; 5] = [
    Kind {
        name: "vector",
        create: put_vector,
        read: |id| (Method::GET, format!("{RECORDS}/{id}"), None),
        update: put_vector,
        delete: |id| (Method::DELETE, format!("{RECORDS}/{id}"), None),
    },
    Kind {
        name: "document",
        create: |id, value| {
            let body = json!({"id": id, "document": {"value": value}});
            (Method::POST, DOCUMENTS.to_string(), Some(body))
        },
        read: |id| (Method::GET, format!("{DOCUMENTS}/{id}"), None),
        update: |id, value| {
            let set = json!({"operation": "set", "path": "value", "value": value});
            let body = json!({"updates": [set]});
            (Method::PATCH, format!("{DOCUMENTS}/{id}"), Some(body))
        },
        delete: |id| (Method::DELETE, format!("{DOCUMENTS}/{id}"), None),
    },
    Kind {
        name: "graph node",
        create: |id, value| {
            let body = json!({"node": node(id, value)});
            (Method::POST, NODES.to_string(), Some(body))
        },
        read: |id| (Method::GET, format!("{NODES}/{id}"), None),
        update: |id, value| (Method::PUT, format!("{NODES}/{id}"), Some(node(id, value))),
        delete: |id| (Method::DELETE, format!("{NODES}/{id}"), None),
    },
    Kind {
        name: "graph edge",
        create: |id, value| {
            let body = json!({"edge": edge(id, value)});
            (Method::POST, EDGES.to_string(), Some(body))
        },
        read: |id| (Method::GET, format!("{EDGES}/{id}"), None),
        update: |id, value| (Method::PUT, format!("{EDGES}/{id}"), Some(edge(id, value))),
        delete: |id| (Method::DELETE, format!("{EDGES}/{id}"), None),
    },
    Kind {
        name: "SQL row",
        create: |id, value| sql(format!("INSERT INTO notes VALUES ('{id}', '{value}')")),
        read: |id| sql(format!("SELECT note FROM notes WHERE id = '{id}'")),
        update: |id, value| {
            sql(format!(
                "UPDATE notes SET note = '{value}' WHERE id = '{id}'"
            ))
        },
        delete: |id| sql(format!("DELETE FROM notes WHERE id = '{id}'")),
    },
];

fn put_vector(id: &str, value: &str) -> Request {
    let record = json!({"id": id, "vector": [1.0, 0.0], "props": {"value": value}});
    let body = json!({"records": [record]});
    (Method::POST, format!("{RECORDS}/batch"), Some(body))
}

fn node(id: &str, value: &str) -> Value {
    json!({"id": id, "labels": ["Row"], "properties": {"value": value}})
}

/// Two edges with the same ends need two types.
fn edge(id: &str, value: &str) -> Value {
    json!({
        "id": id, "from_node_id": "from", "to_node_id": "to", "edge_type": id,
        "properties": {"value": value},
    })
}

fn sql(query: String) -> Request {
    let body = json!({"query": query});
    (Method::POST, "/sql".to_string(), Some(body))
}

/// Logs and metrics are only ever added: what `run` (1 or 2) adds, each with the read
/// that finds it and the text that the answer holds.
fn additions(run: u8, now_ns: u64) -> Vec<(&'static str, Request, Request, String)> {
    const HOUR: u64 = 3_600_000_000_000;
    let post = |path: &str, body| (Method::POST, format!("{NAMESPACE}{path}"), Some(body));
    let logs = json!({
        "limit": 100, "start_time_ns": now_ns - HOUR, "end_time_ns": now_ns + HOUR,
    });
    let metric = format!("load{run}");
    let samples = json!({
        "metric_name": metric, "start_time_ns": now_ns - HOUR, "end_time_ns": now_ns + HOUR,
    });
    let (plain, field) = (format!("plain-log-{run}"), format!("log-field-{run}"));
    let value = f64::from(run) + 0.5;
    vec![
        (
            "log",
            post("/logs", json!({"message": plain, "severity": "info"})),
            post("/logs/search", logs.clone()),
            plain,
        ),
        (
            "log with fields",
            post(
                "/logs",
                json!({"message": "m", "fields": {"text": field, "count": 3, "ok": true}}),
            ),
            post("/logs/search", logs),
            field,
        ),
        (
            "metric",
            post(
                "/metrics",
                json!({"name": metric, "value": value, "labels": {"host": "a"}}),
            ),
            post("/metrics/aggregate", samples),
            format!("\"value\":{value}"),
        ),
    ]
}

pub(crate) struct EveryKind {
    http: Client,
    now_ns: u64,
}

impl EveryKind {
    pub(crate) fn new() -> anyhow::Result<Self> {
        let http = Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(30))
            .build()?;
        let now_ns = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos() as u64;
        Ok(Self { http, now_ns })
    }

    pub(crate) async fn first_run(&self, base: &str) -> anyhow::Result<()> {
        let post = |path: &str, body| (Method::POST, path.to_string(), Some(body));
        for request in [
            post("/collections", json!({"name": "vectors", "dimension": 2})),
            post("/graphs", json!({"graph_id": "graph"})),
            post(NODES, json!({"node": node("from", "")})),
            post(NODES, json!({"node": node("to", "")})),
            sql("CREATE TABLE notes (id TEXT PRIMARY KEY, note TEXT)".to_string()),
            post("/observability/namespaces", json!({"name": "app"})),
        ] {
            self.accepted(base, request).await?;
        }
        for kind in &KINDS {
            for id in ["kept", "changed", "deleted"] {
                let request = (kind.create)(id, &format!("{id}-1"));
                self.accepted(base, request).await?;
            }
        }
        for (_, write, _, _) in additions(1, self.now_ns) {
            self.accepted(base, write).await?;
        }
        Ok(())
    }

    pub(crate) async fn second_run(&self, base: &str) -> anyhow::Result<()> {
        let mut wrong = Vec::new();
        for kind in &KINDS {
            for id in ["kept", "changed", "deleted"] {
                let (read, text) = ((kind.read)(id), format!("{id}-1"));
                self.look(base, kind.name, read, &text, true, &mut wrong)
                    .await?;
            }
        }
        for (name, _, read, text) in additions(1, self.now_ns) {
            self.look(base, name, read, &text, true, &mut wrong).await?;
        }
        anyhow::ensure!(wrong.is_empty(), "second run:\n{}", wrong.join("\n"));

        for kind in &KINDS {
            self.accepted(base, (kind.update)("changed", "changed-2"))
                .await?;
            self.accepted(base, (kind.delete)("deleted")).await?;
        }
        for (_, write, _, _) in additions(2, self.now_ns) {
            self.accepted(base, write).await?;
        }
        Ok(())
    }

    pub(crate) async fn third_run(&self, base: &str) -> anyhow::Result<()> {
        let mut wrong = Vec::new();
        for kind in &KINDS {
            for (id, text, there) in [
                ("kept", "kept-1", true),
                ("changed", "changed-2", true),
                ("changed", "changed-1", false),
                ("deleted", "deleted-1", false),
            ] {
                self.look(base, kind.name, (kind.read)(id), text, there, &mut wrong)
                    .await?;
            }
        }
        for run in [1, 2] {
            for (name, _, read, text) in additions(run, self.now_ns) {
                self.look(base, name, read, &text, true, &mut wrong).await?;
            }
        }
        anyhow::ensure!(wrong.is_empty(), "third run:\n{}", wrong.join("\n"));
        Ok(())
    }

    async fn ask(&self, base: &str, request: Request) -> anyhow::Result<(u16, String)> {
        let (method, path, body) = request;
        let mut request = self.http.request(method, format!("{base}/api/v2{path}"));
        if let Some(body) = body {
            request = request.json(&body);
        }
        let answer = request.send().await?;
        Ok((answer.status().as_u16(), answer.text().await?))
    }

    async fn accepted(&self, base: &str, request: Request) -> anyhow::Result<()> {
        let what = format!("{} {} {:?}", request.0, request.1, request.2);
        let (status, answer) = self.ask(base, request).await?;
        // A log or a metric that was not taken is `"success": false` in an answer 200.
        let body: Value = serde_json::from_str(&answer).unwrap_or(Value::Null);
        anyhow::ensure!(
            (200..300).contains(&status) && body["success"] != json!(false),
            "{what}: {status} {answer}"
        );
        Ok(())
    }

    async fn look(
        &self,
        base: &str,
        name: &str,
        read: Request,
        text: &str,
        there: bool,
        wrong: &mut Vec<String>,
    ) -> anyhow::Result<()> {
        let (status, answer) = self.ask(base, read).await?;
        let found = status == 200 && answer.contains(text);
        // A read that fails does not show that a row is gone.
        if found != there || status >= 500 {
            let want = if there { "missing" } else { "still there" };
            wrong.push(format!("{name}: `{text}` {want}: {status} {answer}"));
        }
        Ok(())
    }
}
