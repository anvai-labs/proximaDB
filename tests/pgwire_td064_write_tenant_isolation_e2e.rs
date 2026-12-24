//! TD-064 — pgwire relational tenant isolation (write + read), end-to-end.
//!
//! Two pgwire connections with different startup `database` values are distinct
//! tenants (account=tenant=catalog). This proves the structural per-(tenant,
//! collection) isolation: each tenant's CREATE/INSERT/SELECT addresses its own
//! catalog schema row + record partition, the SAME table name and SAME primary
//! key coexist independently per tenant, and reads only ever return the
//! connecting tenant's rows. Backend-agnostic — the tenant shapes only the
//! logical partition/path, not any object-store scheme.

use std::time::Duration;

use tokio_postgres::SimpleQueryMessage;

#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::TestPgServer;

fn conn_string_for(server: &TestPgServer, database: &str) -> String {
    format!(
        "host=127.0.0.1 port={} user=postgres dbname={} sslmode=disable",
        server.pg_port, database
    )
}

/// Connect a client scoped to `database` (= tenant).
async fn connect(server: &TestPgServer, database: &str) -> tokio_postgres::Client {
    let (client, connection) =
        tokio_postgres::connect(&conn_string_for(&server, database), tokio_postgres::NoTls)
            .await
            .expect("tokio-postgres connect");
    tokio::spawn(async move {
        if let Err(e) = connection.await {
            eprintln!("pgwire connection error: {e}");
        }
    });
    client
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tenant_ingress_refuses_a_relative_dot_segment() {
    let server = TestPgServer::start().await.expect("server start");
    let result =
        tokio_postgres::connect(&conn_string_for(&server, "."), tokio_postgres::NoTls).await;
    let error = result.err().expect("startup must refuse the tenant");
    assert_eq!(error.code().map(|code| code.code()), Some("28000"));
    let client = connect(&server, "sales.us").await;
    assert!(client.simple_query("SELECT 1").await.is_ok());

    let rest = reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .no_proxy()
        .build()
        .unwrap()
        .get(format!(
            "http://127.0.0.1:{}/api/v2/collections",
            server.rest_port
        ));
    let control = rest
        .try_clone()
        .unwrap()
        .header("x-tenant-id", "acme")
        .send()
        .await
        .unwrap();
    assert!(control.status().is_success(), "{}", control.status());
    let response = rest
        .header("x-tenant-id", ".")
        .send()
        .await
        .expect("REST request");
    assert_eq!(response.status(), reqwest::StatusCode::BAD_REQUEST);

    use proximadb::proto::proximadb_v2::{
        V2ListCollectionsRequest, proxima_record_service_client::ProximaRecordServiceClient,
    };
    let mut grpc =
        ProximaRecordServiceClient::connect(format!("http://127.0.0.1:{}", server.grpc_port))
            .await
            .expect("gRPC connection");
    let mut control = tonic::Request::new(V2ListCollectionsRequest::default());
    control
        .metadata_mut()
        .insert("x-tenant-id", "acme".parse().unwrap());
    grpc.list_collections(control)
        .await
        .expect("ordinary tenant");
    let mut request = tonic::Request::new(V2ListCollectionsRequest::default());
    request
        .metadata_mut()
        .insert("x-tenant-id", ".".parse().unwrap());
    let error = grpc
        .list_collections(request)
        .await
        .expect_err("gRPC ingress must refuse the tenant");
    assert_eq!(error.code(), tonic::Code::InvalidArgument);
}

/// First value of column `col` across the rows, as text.
fn scalar(messages: &[SimpleQueryMessage], col: &str) -> Option<String> {
    messages.iter().find_map(|msg| match msg {
        SimpleQueryMessage::Row(row) => row.get(col).map(|s| s.to_string()),
        _ => None,
    })
}

fn row_count(messages: &[SimpleQueryMessage]) -> usize {
    messages
        .iter()
        .filter(|m| matches!(m, SimpleQueryMessage::Row(_)))
        .count()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pgwire_relational_writes_and_reads_are_tenant_isolated() {
    let server = TestPgServer::start().await.expect("server start");
    let acme_tenant = format!("acmecorp_{}", server.pg_port);
    let globex_tenant = format!("globexco_{}", server.pg_port);
    let table = format!("orders_tbl_{}", server.pg_port);

    // Two tenants, distinguished only by the startup `database` (catalog) name.
    let acme = connect(&server, &acme_tenant).await;
    let globex = connect(&server, &globex_tenant).await;

    // Shared, identical table name across both tenants. Each CREATE addresses
    // its own tenant-prefixed catalog schema row (no cross-tenant collision).
    let ddl = format!("CREATE TABLE {table} (id TEXT NOT NULL, note TEXT, PRIMARY KEY (id));");
    acme.batch_execute(&ddl)
        .await
        .expect("acmecorp CREATE TABLE");
    globex
        .batch_execute(&ddl)
        .await
        .expect("globexco CREATE TABLE");

    // Same primary key value `1` inserted by BOTH tenants — must succeed
    // independently (distinct record partitions), not collide.
    acme.batch_execute(&format!(
        "INSERT INTO {table} (id, note) VALUES ('1', 'acmecorp-one'), ('2', 'acmecorp-two');"
    ))
    .await
    .expect("acmecorp INSERT");
    globex
        .batch_execute(&format!(
            "INSERT INTO {table} (id, note) VALUES ('1', 'globexco-one');"
        ))
        .await
        .expect("globexco INSERT (same PK as acme, different tenant)");

    // COUNT(*) (aggregate → relational pipeline) is tenant-scoped: each tenant
    // sees ONLY its own rows.
    let acme_count = acme
        .simple_query(&format!("SELECT COUNT(*) AS c FROM {table};"))
        .await
        .expect("acmecorp count");
    assert_eq!(
        scalar(&acme_count, "c").as_deref(),
        Some("2"),
        "acmecorp must see exactly its 2 rows"
    );
    let globex_count = globex
        .simple_query(&format!("SELECT COUNT(*) AS c FROM {table};"))
        .await
        .expect("globexco count");
    assert_eq!(
        scalar(&globex_count, "c").as_deref(),
        Some("1"),
        "globexco must see exactly its 1 row"
    );

    // Same PK `1` resolves to each tenant's OWN row (no cross-tenant bleed).
    let acme_one = acme
        .simple_query(&format!("SELECT note FROM {table} WHERE id = '1';"))
        .await
        .expect("acmecorp point read");
    assert_eq!(scalar(&acme_one, "note").as_deref(), Some("acmecorp-one"));
    let globex_one = globex
        .simple_query(&format!("SELECT note FROM {table} WHERE id = '1';"))
        .await
        .expect("globexco point read");
    assert_eq!(scalar(&globex_one, "note").as_deref(), Some("globexco-one"));

    // A full scan returns only the connecting tenant's rows.
    let acme_all = acme
        .simple_query(&format!("SELECT id FROM {table};"))
        .await
        .expect("acmecorp scan");
    assert_eq!(
        row_count(&acme_all),
        2,
        "acmecorp scan sees only acmecorp rows"
    );
    let globex_all = globex
        .simple_query(&format!("SELECT id FROM {table};"))
        .await
        .expect("globexco scan");
    assert_eq!(
        row_count(&globex_all),
        1,
        "globexco scan sees only globexco rows"
    );

    // DELETE is tenant-scoped: globex deleting its `1` must NOT affect acme's `1`.
    globex
        .batch_execute(&format!("DELETE FROM {table} WHERE id = '1';"))
        .await
        .expect("globexco DELETE");
    let acme_after = acme
        .simple_query(&format!("SELECT note FROM {table} WHERE id = '1';"))
        .await
        .expect("acmecorp read after globexco delete");
    assert_eq!(
        scalar(&acme_after, "note").as_deref(),
        Some("acmecorp-one"),
        "acme's row must survive globex's delete of the same PK"
    );
}

/// One backend message: (type byte, body).
async fn read_message(stream: &mut tokio::net::TcpStream) -> std::io::Result<(u8, Vec<u8>)> {
    use tokio::io::AsyncReadExt;
    let kind = stream.read_u8().await?;
    let len = stream.read_i32().await?;
    let mut body = vec![0u8; (len as usize).saturating_sub(4)];
    stream.read_exact(&mut body).await?;
    Ok((kind, body))
}

/// Drive `COPY … FROM STDIN` over the SIMPLE query protocol — what `psql \copy`
/// and most bulk loaders use (tokio-postgres's `copy_in` goes through the
/// extended protocol instead).
/// Returns the CommandComplete tag, or the server's error message.
async fn copy_csv_simple(
    server: &TestPgServer,
    database: &str,
    table: &str,
    rows: &str,
) -> Result<String, String> {
    let statement = format!("COPY {table} FROM STDIN WITH (FORMAT csv)");
    copy_simple(server, database, &statement, rows).await
}

/// [`copy_csv_simple`] for any COPY statement.
async fn copy_simple(
    server: &TestPgServer,
    database: &str,
    statement: &str,
    rows: &str,
) -> Result<String, String> {
    let mut stream = start_copy(server, database, statement).await?;
    send_frames(&mut stream, &[(b'd', rows.as_bytes()), (b'c', b"")])
        .await
        .map_err(|e| e.to_string())?;
    copy_outcome(&mut stream).await
}

async fn send_frames(
    stream: &mut tokio::net::TcpStream,
    frames: &[(u8, &[u8])],
) -> std::io::Result<()> {
    use tokio::io::AsyncWriteExt;
    for (kind, body) in frames {
        stream.write_u8(*kind).await?;
        stream.write_i32(body.len() as i32 + 4).await?;
        stream.write_all(body).await?;
    }
    Ok(())
}

/// Connect, send the statement and read up to CopyInResponse.
async fn start_copy(
    server: &TestPgServer,
    database: &str,
    statement: &str,
) -> Result<tokio::net::TcpStream, String> {
    use tokio::io::AsyncWriteExt;
    let mut stream = tokio::net::TcpStream::connect(("127.0.0.1", server.pg_port))
        .await
        .map_err(|e| e.to_string())?;

    // StartupMessage (protocol 3.0) — trust auth on this test server.
    let mut startup = Vec::new();
    startup.extend_from_slice(&196_608_i32.to_be_bytes());
    for (key, value) in [("user", "postgres"), ("database", database)] {
        startup.extend_from_slice(key.as_bytes());
        startup.push(0);
        startup.extend_from_slice(value.as_bytes());
        startup.push(0);
    }
    startup.push(0);
    let mut frame = ((startup.len() + 4) as i32).to_be_bytes().to_vec();
    frame.extend_from_slice(&startup);
    stream.write_all(&frame).await.map_err(|e| e.to_string())?;
    loop {
        let (kind, body) = read_message(&mut stream).await.map_err(|e| e.to_string())?;
        match kind {
            b'Z' => break,
            b'E' => return Err(String::from_utf8_lossy(&body).into_owned()),
            _ => {}
        }
    }

    let query = format!("{statement}\0");
    send_frames(&mut stream, &[(b'Q', query.as_bytes())])
        .await
        .map_err(|e| e.to_string())?;
    let (kind, body) = read_message(&mut stream).await.map_err(|e| e.to_string())?;
    if kind != b'G' {
        return Err(format!(
            "expected CopyInResponse, got {:?}: {}",
            kind as char,
            String::from_utf8_lossy(&body)
        ));
    }

    Ok(stream)
}

/// The CommandComplete tag or the error, read up to ReadyForQuery.
async fn copy_outcome(stream: &mut tokio::net::TcpStream) -> Result<String, String> {
    let mut outcome = Err("connection closed before CommandComplete".to_string());
    loop {
        let (kind, body) = read_message(stream).await.map_err(|e| e.to_string())?;
        match kind {
            b'C' => {
                outcome = Ok(String::from_utf8_lossy(&body)
                    .trim_end_matches('\0')
                    .to_string())
            }
            b'E' => outcome = Err(String::from_utf8_lossy(&body).into_owned()),
            b'Z' => break,
            _ => {}
        }
    }
    outcome
}

/// TD-PGWIRE-COPY-1: `COPY … FROM STDIN` is pgwire's bulk ingest for VECTOR
/// collections (rows are `id,<vector>`). It had no end-to-end coverage at all.
/// Now that it routes through the tenant-context insert and the primary-pod
/// gate, pin that an ordinary COPY lands every row and that they are readable.
///
/// The collection is created over REST: a pgwire `CREATE TABLE … VECTOR(n)` is a
/// SQL table, which `pgwire_copy_into_a_sql_table_stores_the_rows_it_reports` covers.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pgwire_copy_from_stdin_ingests_vector_rows() {
    let server = TestPgServer::start().await.expect("server start");
    let collection = format!("embeds_coll_{}", server.pg_port);
    let rest = format!("http://127.0.0.1:{}", server.rest_port);
    let http = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(10))
        .build()
        .expect("http client");

    let namespaced = format!("ns1.{collection}");
    for name in [&collection, &namespaced] {
        let created = http
            .post(format!("{rest}/api/v2/collections"))
            .json(&serde_json::json!({
                "name": name,
                "dimension": 3,
                "engine": "sst",
                "distance_metric": "cosine",
                "canonical_embedding_precision": "fp32",
                "enable_proxima_record": false
            }))
            .send()
            .await
            .expect("create collection");
        assert!(
            created.status().is_success(),
            "create collection: {}",
            created.text().await.unwrap_or_default()
        );
    }

    // REST collections without a tenant header live in the default tenant;
    // COPY as that same tenant (startup database).
    let tag = copy_csv_simple(
        &server,
        proximadb_tenant::DEFAULT_TENANT,
        &collection,
        "v1,[0.1,0.2,0.3]\nv2,[0.4,0.5,0.6]\n",
    )
    .await
    .expect("COPY must succeed");
    assert_eq!(tag, "COPY 2", "COPY must report the two vector rows");

    let read_vector = |id: &'static str| {
        let http = http.clone();
        let url = format!("{rest}/api/v2/collections/{collection}/records/{id}");
        async move {
            let read = http.get(url).send().await.expect("read record");
            if !read.status().is_success() {
                return None;
            }
            let body: serde_json::Value = read.json().await.expect("record json");
            Some(body["vector"].clone())
        }
    };
    let original = read_vector("v1")
        .await
        .expect("COPY row v1 must be readable");
    assert!(
        read_vector("v2").await.is_some(),
        "COPY row v2 must be readable"
    );

    // A name with a namespace is not its last part.
    let tag = copy_csv_simple(
        &server,
        proximadb_tenant::DEFAULT_TENANT,
        &namespaced,
        "n1,[0.1,0.2,0.3]\n",
    )
    .await;
    assert_eq!(tag.as_deref(), Ok("COPY 1"));
    assert!(read_vector("n1").await.is_none(), "not in {collection}");
    let read = http
        .get(format!("{rest}/api/v2/collections/{namespaced}/records/n1"))
        .send()
        .await
        .expect("read record");
    assert!(read.status().is_success(), "{}", read.status());

    // A row that cannot be read refuses the COPY; it used to be left out.
    let bad = copy_csv_simple(
        &server,
        proximadb_tenant::DEFAULT_TENANT,
        &collection,
        "v4,[0.1,0.2,0.3]\nbad,not-a-vector\n",
    )
    .await;
    assert!(
        bad.as_ref()
            .is_err_and(|error| error.contains("22P02") && error.contains("line 2")),
        "{bad:?}"
    );
    assert!(read_vector("v4").await.is_none(), "nothing is stored");

    // Insert-only, like INSERT: re-running a COPY that carries an existing id
    // must be REJECTED (an error, never a false `COPY n`) and must not
    // overwrite the stored row — an upsert path would silently replace v1.
    let rerun = copy_csv_simple(
        &server,
        proximadb_tenant::DEFAULT_TENANT,
        &collection,
        "v1,[0.9,0.9,0.9]\n",
    )
    .await;
    assert!(
        rerun
            .as_ref()
            .is_err_and(|error| error.contains("INSERT_CONFLICT")),
        "COPY of an existing id must be rejected as an insert conflict (not a dropped \
         connection), got {rerun:?}"
    );
    assert_eq!(
        read_vector("v1").await,
        Some(original),
        "a rejected COPY must leave the existing row unchanged"
    );

    // A duplicate id WITHIN one payload rejects the whole batch.
    let dup = copy_csv_simple(
        &server,
        proximadb_tenant::DEFAULT_TENANT,
        &collection,
        "v3,[0.1,0.1,0.1]\nv3,[0.2,0.2,0.2]\n",
    )
    .await;
    assert!(
        dup.as_ref()
            .is_err_and(|error| error.contains("INSERT_CONFLICT")),
        "in-payload duplicate ids must be rejected as an insert conflict, got {dup:?}"
    );
    assert!(
        read_vector("v3").await.is_none(),
        "a rejected batch must write none of its rows"
    );
}

/// TD-PGWIRE-COPY-2: COPY into a SQL table stores the rows it reports. It used
/// to answer `COPY 0` or `COPY n` with nothing stored.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pgwire_copy_into_a_sql_table_stores_the_rows_it_reports() {
    let server = TestPgServer::start().await.expect("server start");
    let client = connect(&server, "acme").await;
    client
        .simple_query(
            "CREATE TABLE loads (id INTEGER PRIMARY KEY, name TEXT, price DOUBLE PRECISION, \
             active BOOLEAN DEFAULT true)",
        )
        .await
        .expect("create");
    let copy = |statement: &'static str, rows: &'static str| {
        let server = &server;
        async move { copy_simple(server, "acme", statement, rows).await }
    };
    let stored = || async {
        pg_server::rows_null_as(
            &client,
            "SELECT id, name, price, active FROM loads ORDER BY id",
            "NULL",
        )
        .await
        .iter()
        .map(|row| row.join("|"))
        .collect::<Vec<_>>()
    };

    // Text, the default: tabs, `\N` for NULL, backslash escapes.
    let tag = copy(
        "COPY loads FROM STDIN",
        "1\tone\t1.5\tt\n2\t\\N\t\\N\tf\n3\ta\\tb\t3\tt\n\\.\n",
    )
    .await;
    assert_eq!(tag.as_deref(), Ok("COPY 3"));
    // CSV: quotes, an embedded comma and newline, an empty field is NULL and a
    // quoted empty field is not; the left-out column takes its DEFAULT.
    let tag = copy(
        "COPY loads (id, name, price) FROM STDIN WITH (FORMAT csv, HEADER true)",
        "id,name,price\n4,\"x, \"\"y\"\"\",4\n5,\"two\nlines\",\n6,\"\",6\n",
    )
    .await;
    assert_eq!(tag.as_deref(), Ok("COPY 3"));
    let tag = copy(
        "COPY loads (id, name) FROM STDIN CSV DELIMITER ';'",
        "7;semi\n",
    )
    .await;
    assert_eq!(tag.as_deref(), Ok("COPY 1"));
    let expected = [
        "1|one|1.5|t",
        "2|NULL|NULL|f",
        "3|a\tb|3|t",
        "4|x, \"y\"|4|t",
        "5|two\nlines|NULL|t",
        "6||6|t",
        "7|semi|NULL|t",
    ];
    assert_eq!(stored().await, expected);

    // A row that cannot be stored refuses the whole COPY, with PostgreSQL's code.
    for (case, statement, rows, sqlstate) in [
        (
            "range",
            "COPY loads FROM STDIN",
            "8\ta\t1\tt\n99999999999\tb\t1\tt\n",
            "22003",
        ),
        (
            "syntax",
            "COPY loads FROM STDIN",
            "8\ta\t1\tt\nnine\tb\t1\tt\n",
            "22P02",
        ),
        (
            "duplicate key",
            "COPY loads FROM STDIN",
            "8\ta\t1\tt\n1\tb\t1\tt\n",
            "23505",
        ),
        (
            "missing column",
            "COPY loads FROM STDIN",
            "8\ta\t1\tt\n9\tb\n",
            "22P04",
        ),
        (
            "extra column",
            "COPY loads FROM STDIN",
            "8\ta\t1\tt\tmore\n",
            "22P04",
        ),
        (
            "open quote",
            "COPY loads FROM STDIN CSV",
            "8,\"a,1,t\n",
            "22P04",
        ),
        (
            "unknown column",
            "COPY loads (id, nope) FROM STDIN",
            "8\ta\n",
            "42703",
        ),
        (
            "repeated column",
            "COPY loads (id, name, name) FROM STDIN",
            "8\ta\tb\n",
            "42701",
        ),
        (
            "unknown table",
            "COPY nowhere FROM STDIN",
            "8\ta\n",
            "42P01",
        ),
        (
            "binary",
            "COPY loads FROM STDIN WITH (FORMAT binary)",
            "",
            "0A000",
        ),
        (
            "server file",
            "COPY loads FROM '/tmp/loads.csv'",
            "",
            "0A000",
        ),
        ("export", "COPY loads TO STDOUT", "", "0A000"),
        (
            "unknown option",
            "COPY loads FROM STDIN WITH (NONSENSE 1)",
            "",
            "42601",
        ),
    ] {
        let refused = copy(statement, rows).await;
        assert!(
            refused
                .as_ref()
                .is_err_and(|error| error.contains(sqlstate)),
            "{case}: expected {sqlstate}, got {refused:?}"
        );
        assert_eq!(stored().await, expected, "{case}: nothing is stored");
    }

    // Drivers send COPY over the extended protocol, with a Sync before the rows.
    for (row, stored_rows) in [("8\tdriver\t8\tt\n", 1), ("8\tagain\t8\tt\n", 0)] {
        let sink = client
            .copy_in::<_, bytes::Bytes>("COPY loads FROM STDIN")
            .await
            .expect("COPY starts");
        let mut sink = std::pin::pin!(sink);
        futures::SinkExt::send(&mut sink, bytes::Bytes::from_static(row.as_bytes()))
            .await
            .expect("send");
        let copied = sink.finish().await;
        if stored_rows == 1 {
            assert_eq!(copied.expect("COPY"), 1);
        } else {
            let error = copied.expect_err("a duplicate key");
            assert_eq!(error.code().map(|code| code.code()), Some("23505"));
        }
        assert_eq!(
            stored().await.last().map(String::as_str),
            Some("8|driver|8|t")
        );
    }

    // A VECTOR column takes pgvector's text form.
    client
        .simple_query("CREATE TABLE points (id TEXT PRIMARY KEY, v VECTOR(3))")
        .await
        .expect("create");
    let tag = copy("COPY points FROM STDIN", "p\t[1,2,3]\n").await;
    assert_eq!(tag.as_deref(), Ok("COPY 1"));
    assert_eq!(
        pg_server::pipe_rows(&client, "SELECT id, v FROM points").await,
        ["p|[1,2,3]"]
    );

    // Another tenant's table is a missing one.
    let other = copy_simple(&server, "globex", "COPY loads FROM STDIN", "8\ta\t1\tt\n").await;
    assert!(
        other.as_ref().is_err_and(|error| error.contains("42P01")),
        "{other:?}"
    );
}

/// A COPY over the size limit is refused and stores nothing. When one message is
/// over it, the message is not read, so the connection ends: its bytes must not
/// run as the next statement.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pgwire_copy_refuses_a_payload_over_the_limit() {
    use tokio::io::AsyncWriteExt;
    let server = TestPgServer::start().await.expect("server start");
    let client = connect(&server, "acme").await;
    client
        .simple_query("CREATE TABLE big (id TEXT PRIMARY KEY)")
        .await
        .expect("create");
    let start = || start_copy(&server, "acme", "COPY big FROM STDIN");

    let mut stream = start().await.expect("CopyInResponse");
    let half = vec![b'x'; 130 << 20];
    send_frames(&mut stream, &[(b'd', &half), (b'd', &half), (b'c', b"")])
        .await
        .expect("send");
    let refused = copy_outcome(&mut stream).await;
    assert!(
        refused.as_ref().is_err_and(|e| e.contains("54000")),
        "{refused:?}"
    );
    // The same connection goes on.
    send_frames(&mut stream, &[(b'Q', b"SELECT 1\0")])
        .await
        .expect("send");
    assert!(copy_outcome(&mut stream).await.is_ok());

    let mut stream = start().await.expect("CopyInResponse");
    stream.write_all(b"d\x7f\xff\xff\xff").await.expect("send");
    // The server may have closed already.
    let _ = send_frames(
        &mut stream,
        &[(b'Q', b"INSERT INTO big VALUES ('smuggled')\0")],
    )
    .await;
    let mut messages = Vec::new();
    while let Ok(Ok((kind, body))) =
        tokio::time::timeout(Duration::from_secs(10), read_message(&mut stream)).await
    {
        messages.push((kind as char, String::from_utf8_lossy(&body).into_owned()));
    }
    assert!(
        matches!(&messages[..], [('E', error)] if error.contains("FATAL") && error.contains("54000")),
        "{messages:?}"
    );
    assert!(
        pg_server::pipe_rows(&client, "SELECT id FROM big")
            .await
            .is_empty()
    );
}
