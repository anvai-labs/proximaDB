//! Rows without a vector beside rows with one: the table flushes, and no row is lost,
//! undone or brought back by a flush or a restart (TD-FLUSH-9).

use std::time::Duration;

#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::TestPgServer;

const TENANT: &str = "proximadb";

async fn run(client: &tokio_postgres::Client, sql: &str) {
    client
        .simple_query(sql)
        .await
        .unwrap_or_else(|e| panic!("{sql}: {}", pg_server::db_err(&e)));
}

/// Every row by scan, and each row again by its key and by vector order.
async fn check(
    server: &TestPgServer,
    table: &str,
    when: &str,
    want: &[&str],
    fails: &mut Vec<String>,
) {
    let client = server.connect_as(TENANT).await.expect("connect");
    let mut compare = |what: String, got: Vec<String>, want: Vec<String>| {
        if got != want {
            fails.push(format!("{when}, {what}: want {want:?}, got {got:?}"));
        }
    };
    let scan = format!("SELECT id, tag FROM {table} ORDER BY id");
    let all: Vec<String> = want.iter().map(|row| row.to_string()).collect();
    compare(
        "scan".into(),
        pg_server::pipe_rows(&client, &scan).await,
        all.clone(),
    );
    for id in ["a", "b", "c", "d"] {
        let by_key = format!("SELECT id, tag FROM {table} WHERE id = '{id}'");
        let one = all
            .iter()
            .filter(|row| row.starts_with(id))
            .cloned()
            .collect();
        compare(
            format!("key {id}"),
            pg_server::pipe_rows(&client, &by_key).await,
            one,
        );
    }
    let search = format!("SELECT id FROM {table} ORDER BY embedding <-> '[1,0]' LIMIT 9");
    let mut near = pg_server::pipe_rows(&client, &search).await;
    near.sort();
    // Row b is the one without a vector.
    let ids = all.iter().map(|row| row[..1].to_string());
    let (without, with): (Vec<_>, Vec<_>) = ids.partition(|id| id == "b");
    let null = format!("SELECT id FROM {table} WHERE embedding IS NULL");
    compare(
        "no vector".into(),
        pg_server::pipe_rows(&client, &null).await,
        without,
    );
    compare("search".into(), near, with);
}

async fn flush(server: &TestPgServer, table: &str, when: &str, fails: &mut Vec<String>) {
    if let Err(e) = server
        .db()
        .force_flush_tenant_collection(TENANT, table)
        .await
    {
        fails.push(format!("{when}: {e}"));
    }
}

/// `inserts` creates rows a, c and d with a vector and b without one.
async fn rows_survive(inserts: &[&str]) {
    let mut fails = Vec::new();
    let server = TestPgServer::start().await.expect("start");
    let table = server.unique_name("novec");
    let client = server.connect_as(TENANT).await.expect("connect");
    run(
        &client,
        &format!("CREATE TABLE {table} (id TEXT PRIMARY KEY, tag TEXT, embedding VECTOR(2))"),
    )
    .await;
    for rows in inserts {
        run(&client, &format!("INSERT INTO {table} VALUES {rows}")).await;
    }
    let first = ["a|1", "b|1", "c|1", "d|1"];
    check(&server, &table, "written", &first, &mut fails).await;
    flush(&server, &table, "first flush", &mut fails).await;
    check(&server, &table, "flushed", &first, &mut fails).await;

    // Newer versions and a delete, flushed after the first copies.
    run(
        &client,
        &format!("UPDATE {table} SET tag = '2' WHERE id = 'a'"),
    )
    .await;
    run(
        &client,
        &format!("UPDATE {table} SET tag = '2' WHERE id = 'b'"),
    )
    .await;
    run(&client, &format!("DELETE FROM {table} WHERE id = 'c'")).await;
    let second = ["a|2", "b|2", "d|1"];
    check(&server, &table, "changed", &second, &mut fails).await;
    flush(&server, &table, "second flush", &mut fails).await;
    check(&server, &table, "changed and flushed", &second, &mut fails).await;

    drop(client);
    let mut server = server;
    for boot in ["first restart", "second restart"] {
        server = server
            .restart_with(Duration::from_millis(300), |_| {})
            .await
            .unwrap_or_else(|e| panic!("{boot}: {e:#}"));
        check(&server, &table, boot, &second, &mut fails).await;
        flush(&server, &table, &format!("flush after {boot}"), &mut fails).await;
        check(
            &server,
            &table,
            &format!("flushed after {boot}"),
            &second,
            &mut fails,
        )
        .await;
    }
    assert!(fails.is_empty(), "\n{}", fails.join("\n"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_insert_with_and_without_a_vector() {
    rows_survive(&["('a','1','[1,0]'), ('b','1',NULL), ('c','1','[0,1]'), ('d','1','[2,0]')"])
        .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn separate_inserts_with_and_without_a_vector() {
    rows_survive(&[
        "('a','1','[1,0]'), ('c','1','[0,1]'), ('d','1','[2,0]')",
        "('b','1',NULL)",
    ])
    .await;
}
