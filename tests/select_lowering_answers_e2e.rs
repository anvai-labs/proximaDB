//! What a SELECT answers where the lowering has a choice: HAVING and an alias of the
//! select list, the column names of a table alias, the column order of `*`, names
//! inside a correlated subquery, `FETCH FIRST`, and the select list of an EXISTS.
//!
//! Every expectation is PostgreSQL 19's answer to the same statement over the same
//! rows. Where this server refuses a statement that PostgreSQL answers, the case lists
//! the storage and the surface; any other refusal fails.

#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::TestPgServer;
use proximadb::proto::proximadb_v2::V2QueryRequest;
use proximadb::proto::proximadb_v2::proxima_record_service_client::ProximaRecordServiceClient;
use serde_json::{Value, json};
use tokio_postgres::Row;
use tokio_postgres::types::{ToSql, Type};

struct Case {
    fault: &'static str,
    /// Run first; `sink` stands for a table of this run's own.
    before: &'static [&'static str],
    sql: &'static str,
    /// The rows, sorted, or the SQLSTATE.
    postgres: Result<&'static [&'static str], &'static str>,
    /// Where this server refuses what PostgreSQL answers: `"<storage> <surface>"`.
    refused: &'static [&'static str],
}

/// [`Case::refused`] of a statement that no surface answers.
const EVERYWHERE: &[&str] = &[
    "native pgwire",
    "native extended",
    "native REST",
    "parquet pgwire",
    "parquet extended",
    "parquet REST",
];

const SETUP: &[&str] = &[
    "CREATE TABLE a (id INT PRIMARY KEY, k INT, n INT)",
    "CREATE TABLE b (id INT PRIMARY KEY, k INT, name TEXT)",
    "CREATE TABLE p (p1 INT PRIMARY KEY, p2 INT)",
    "CREATE TABLE q (q1 INT PRIMARY KEY, q2 INT)",
    "CREATE TABLE r (r1 INT PRIMARY KEY, r2 INT)",
    "INSERT INTO a VALUES (1,1,30), (2,1,20), (3,2,10), (4,9,5)",
    "INSERT INTO b VALUES (1,2,'b1'), (2,1,'b2'), (3,1,'b3')",
    "INSERT INTO p VALUES (1,11), (2,12)",
    "INSERT INTO q VALUES (1,21), (2,22)",
    "INSERT INTO r VALUES (31,21), (32,22)",
    "CREATE TABLE g (id BIGINT PRIMARY KEY, k BIGINT, n BIGINT)",
    "INSERT INTO g VALUES (1,1,30), (2,1,20), (3,2,10), (4,9,5)",
];

const CASES: &[Case] = &[
    Case {
        fault: "having",
        before: &[],
        sql: "SELECT id, count(*) AS n FROM a GROUP BY id HAVING n > 1",
        postgres: Ok(&["1|1", "2|1", "3|1", "4|1"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "having",
        before: &[],
        sql: "SELECT k, count(*) AS n FROM a GROUP BY k HAVING n > 1",
        postgres: Err("42803"),
        refused: &[],
    },
    Case {
        fault: "having",
        before: &[],
        sql: "SELECT n AS k, count(*) FROM a GROUP BY a.k, a.n HAVING k > 1",
        postgres: Ok(&["10|1", "5|1"]),
        refused: &[],
    },
    Case {
        fault: "having",
        before: &[],
        sql: "SELECT k, sum(n) AS n FROM a GROUP BY k HAVING sum(n) > 10",
        postgres: Ok(&["1|50"]),
        refused: &[],
    },
    Case {
        fault: "having",
        before: &[],
        sql: "SELECT k, count(*) FROM a GROUP BY k HAVING k > 1",
        postgres: Ok(&["2|1", "9|1"]),
        refused: &[],
    },
    Case {
        fault: "having",
        before: &[],
        sql: "SELECT k, count(*) AS c FROM a GROUP BY k HAVING count(*) > 1",
        postgres: Ok(&["1|2"]),
        refused: &[],
    },
    Case {
        fault: "having",
        before: &[],
        sql: "SELECT k, count(*) AS c FROM a GROUP BY k HAVING c > 1",
        postgres: Err("42703"),
        refused: &[],
    },
    Case {
        fault: "having-subquery",
        before: &[],
        sql: "SELECT k, count(*) AS c FROM a GROUP BY k HAVING count(*) > (SELECT max(b.id) FROM b WHERE b.k = a.k)",
        postgres: Ok(&[]),
        refused: &[],
    },
    Case {
        fault: "having-subquery",
        before: &[],
        sql: "SELECT k, sum(n) AS c FROM a GROUP BY k HAVING sum(n) > (SELECT max(b.id) FROM b WHERE b.k = a.k)",
        postgres: Ok(&["1|50", "2|10"]),
        refused: &[],
    },
    Case {
        fault: "having-subquery",
        before: &[],
        sql: "SELECT n, count(*) AS c FROM a GROUP BY n HAVING count(*) > (SELECT max(b.id) FROM b WHERE b.k = a.k)",
        postgres: Err("42803"),
        refused: &[],
    },
    Case {
        fault: "having-subquery",
        before: &[],
        sql: "SELECT k, count(*) AS c FROM a GROUP BY k HAVING count(*) > (SELECT min(b.id) FROM b)",
        postgres: Ok(&["1|2"]),
        refused: &[],
    },
    Case {
        fault: "alias-columns",
        before: &[],
        sql: "SELECT id FROM (SELECT id, n FROM a) AS x(n, id)",
        postgres: Ok(&["10", "20", "30", "5"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "alias-columns",
        before: &[],
        sql: "SELECT sum(id) FROM a AS x(n, id, k)",
        postgres: Ok(&["13"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "alias-columns",
        before: &[],
        sql: "SELECT id FROM a AS x(n, id, k)",
        postgres: Ok(&["1", "1", "2", "9"]),
        refused: &[
            "native pgwire",
            "native extended",
            "parquet pgwire",
            "parquet extended",
        ],
    },
    Case {
        fault: "alias-columns",
        before: &[],
        sql: "SELECT x.id FROM a AS x(n, id, k) JOIN b ON b.id = x.n",
        postgres: Ok(&["1", "1", "2"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "alias-columns",
        before: &[],
        sql: "SELECT x.id FROM a AS x(n, id)",
        postgres: Ok(&["1", "1", "2", "9"]),
        refused: &[
            "native pgwire",
            "native extended",
            "parquet pgwire",
            "parquet extended",
            "parquet REST",
        ],
    },
    Case {
        fault: "alias-columns",
        before: &[],
        sql: "SELECT max(id) FROM (SELECT id, n FROM a) AS x(n, id) WHERE id > 15",
        postgres: Ok(&["30"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "alias-columns",
        before: &[],
        sql: "WITH x(n, id) AS (SELECT id, n FROM a) SELECT id FROM x",
        postgres: Ok(&["10", "20", "30", "5"]),
        refused: &[
            "native pgwire",
            "native extended",
            "native REST",
            "parquet extended",
        ],
    },
    Case {
        fault: "alias-columns",
        before: &[],
        sql: "SELECT u FROM a AS x(u, v, w)",
        postgres: Ok(&["1", "2", "3", "4"]),
        refused: &[
            "native pgwire",
            "native extended",
            "parquet pgwire",
            "parquet extended",
        ],
    },
    Case {
        fault: "alias-columns",
        before: &[],
        sql: "SELECT id FROM a AS x(s, t, u, v)",
        postgres: Err("42P10"),
        refused: &[],
    },
    Case {
        fault: "alias-columns",
        before: &[],
        sql: "SELECT max(n) FROM a AS x(s, t, u, v)",
        postgres: Err("42P10"),
        refused: &[],
    },
    Case {
        fault: "alias-columns",
        before: &[],
        sql: "SELECT max(n) FROM a AS x(s, t, u)",
        postgres: Err("42703"),
        refused: &[],
    },
    Case {
        fault: "alias-columns",
        before: &[],
        sql: "SELECT x.id, x.n FROM a AS x",
        postgres: Ok(&["1|30", "2|20", "3|10", "4|5"]),
        refused: &[],
    },
    Case {
        fault: "alias-columns",
        before: &[],
        sql: "SELECT id FROM (SELECT id, n FROM a) AS x",
        postgres: Ok(&["1", "2", "3", "4"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "star-order",
        before: &[],
        sql: "SELECT * FROM p, r, q WHERE p.p1 = q.q1 AND q.q2 = r.r2",
        postgres: Ok(&["1|11|31|21|1|21", "2|12|32|22|2|22"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "star-order",
        before: &[],
        sql: "SELECT * FROM p, r, q WHERE p.p1 = q.q1 AND q.q2 = r.r2 UNION ALL SELECT 0, 1, 2, 3, 4, 5",
        postgres: Ok(&["0|1|2|3|4|5", "1|11|31|21|1|21", "2|12|32|22|2|22"]),
        refused: &[
            "native pgwire",
            "native extended",
            "native REST",
            "parquet extended",
        ],
    },
    Case {
        fault: "star-order",
        before: &[],
        sql: "SELECT * FROM (SELECT * FROM p, r, q WHERE p.p1 = q.q1 AND q.q2 = r.r2) AS x",
        postgres: Ok(&["1|11|31|21|1|21", "2|12|32|22|2|22"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "star-order",
        before: &[
            "CREATE TABLE sink (c1 INT PRIMARY KEY, c2 INT, c3 INT, c4 INT, c5 INT, c6 INT)",
            "INSERT INTO sink SELECT * FROM p, r, q WHERE p.p1 = q.q1 AND q.q2 = r.r2",
        ],
        sql: "SELECT * FROM sink",
        postgres: Ok(&["1|11|31|21|1|21", "2|12|32|22|2|22"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "star-order",
        before: &["CREATE TABLE sink AS SELECT * FROM p, r, q WHERE p.p1 = q.q1 AND q.q2 = r.r2"],
        sql: "SELECT * FROM sink",
        postgres: Ok(&["1|11|31|21|1|21", "2|12|32|22|2|22"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "star-order",
        before: &[],
        sql: "SELECT r.*, p.* FROM p, r, q WHERE p.p1 = q.q1 AND q.q2 = r.r2",
        postgres: Ok(&["31|21|1|11", "32|22|2|12"]),
        refused: &[
            "native pgwire",
            "native extended",
            "native REST",
            "parquet extended",
        ],
    },
    Case {
        fault: "star-order",
        before: &[],
        sql: "SELECT p1, p2, r1, r2, q1, q2 FROM p, r, q WHERE p.p1 = q.q1 AND q.q2 = r.r2",
        postgres: Ok(&["1|11|31|21|1|21", "2|12|32|22|2|22"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "star-order",
        before: &[],
        sql: "SELECT * FROM p, q, r WHERE p.p1 = q.q1 AND q.q2 = r.r2",
        postgres: Ok(&["1|11|1|21|31|21", "2|12|2|22|32|22"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "star-order",
        before: &[],
        sql: "SELECT * FROM q, p WHERE p.p1 = q.q1",
        postgres: Ok(&["1|21|1|11", "2|22|2|12"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "star-order",
        before: &[],
        sql: "SELECT * FROM p JOIN q ON p.p1 = q.q1 JOIN r ON q.q2 = r.r2",
        postgres: Ok(&["1|11|1|21|31|21", "2|12|2|22|32|22"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "inner-ambiguity",
        before: &[],
        sql: "SELECT a.id, (SELECT max(x.n) FROM a x JOIN b y ON x.k = y.k WHERE id = x.id) FROM a",
        postgres: Err("42702"),
        refused: &[],
    },
    Case {
        fault: "inner-ambiguity",
        before: &[],
        sql: "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM a x JOIN b y ON x.k = y.k WHERE id = x.id)",
        postgres: Err("42702"),
        refused: &[],
    },
    Case {
        fault: "inner-ambiguity",
        before: &[],
        sql: "SELECT a.id FROM a WHERE a.n IN (SELECT x.n FROM a x JOIN b y ON x.k = y.k WHERE id = x.id)",
        postgres: Err("42702"),
        refused: &[],
    },
    Case {
        fault: "inner-ambiguity",
        before: &[],
        sql: "SELECT a.id, (SELECT max(x.n) FROM a x JOIN b y ON x.k = y.k WHERE x.id = a.id) FROM a",
        postgres: Ok(&["1|30", "2|20", "3|10", "4|null"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "inner-ambiguity",
        before: &[],
        sql: "SELECT a.id, (SELECT max(b.id) FROM b WHERE b.k = a.k) FROM a",
        postgres: Ok(&["1|3", "2|3", "3|1", "4|null"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "inner-ambiguity",
        before: &[],
        sql: "SELECT a.id, (SELECT max(r.r1) FROM r WHERE r2 = n + 1) FROM a",
        postgres: Ok(&["1|null", "2|31", "3|null", "4|null"]),
        refused: &[
            "native pgwire",
            "native extended",
            "native REST",
            "parquet extended",
        ],
    },
    Case {
        fault: "inner-ambiguity",
        before: &[],
        sql: "SELECT a.id, (SELECT max(r.r1) FROM r WHERE r2 = n) FROM a",
        postgres: Ok(&["1|null", "2|null", "3|null", "4|null"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "fetch",
        before: &[],
        sql: "SELECT k, count(*) FROM a GROUP BY k ORDER BY k FETCH FIRST 1 ROW ONLY",
        postgres: Ok(&["1|2"]),
        refused: &[],
    },
    Case {
        fault: "fetch",
        before: &[],
        sql: "SELECT id FROM a ORDER BY id FETCH FIRST 2 ROWS ONLY",
        postgres: Ok(&["1", "2"]),
        refused: &[
            "native pgwire",
            "native extended",
            "parquet pgwire",
            "parquet extended",
        ],
    },
    Case {
        fault: "fetch",
        before: &[],
        sql: "SELECT id FROM a ORDER BY id FETCH FIRST ROW ONLY",
        postgres: Ok(&["1"]),
        refused: &[
            "native pgwire",
            "native extended",
            "parquet pgwire",
            "parquet extended",
        ],
    },
    Case {
        fault: "fetch",
        before: &[],
        sql: "SELECT id FROM a ORDER BY id OFFSET 1 ROWS FETCH NEXT 1 ROWS ONLY",
        postgres: Ok(&["2"]),
        refused: &[
            "native pgwire",
            "native extended",
            "parquet pgwire",
            "parquet extended",
        ],
    },
    Case {
        fault: "fetch",
        before: &[],
        sql: "SELECT k FROM a ORDER BY k FETCH FIRST 1 ROW WITH TIES",
        postgres: Ok(&["1", "1"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "fetch",
        before: &[],
        sql: "SELECT count(*) FROM (SELECT id FROM a ORDER BY id FETCH FIRST 1 ROW ONLY) AS x",
        postgres: Ok(&["1"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "fetch",
        before: &[],
        sql: "SELECT id FROM b WHERE id IN (SELECT id FROM a ORDER BY id FETCH FIRST 1 ROW ONLY)",
        postgres: Ok(&["1"]),
        refused: &["parquet pgwire", "parquet extended", "parquet REST"],
    },
    Case {
        fault: "fetch",
        before: &[],
        sql: "SELECT k, count(*) FROM a GROUP BY k ORDER BY k LIMIT 1",
        postgres: Ok(&["1|2"]),
        refused: &[],
    },
    Case {
        fault: "fetch",
        before: &[],
        sql: "SELECT id FROM a ORDER BY id LIMIT 1 OFFSET 1",
        postgres: Ok(&["2"]),
        refused: &[
            "native pgwire",
            "native extended",
            "parquet pgwire",
            "parquet extended",
        ],
    },
    Case {
        fault: "fetch",
        before: &[],
        sql: "SELECT count(*) FROM (SELECT id FROM a ORDER BY id LIMIT 1) AS x",
        postgres: Ok(&["1"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "exists-list",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT nosuch FROM b WHERE b.k = a.k)",
        postgres: Err("42703"),
        refused: &[],
    },
    Case {
        fault: "exists-list",
        before: &[],
        sql: "SELECT id FROM a WHERE NOT EXISTS (SELECT nosuch FROM b WHERE b.k = a.k)",
        postgres: Err("42703"),
        refused: &[],
    },
    Case {
        fault: "exists-list",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT nosuch FROM b)",
        postgres: Err("42703"),
        refused: &[],
    },
    Case {
        fault: "exists-list",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT count(*) FROM b WHERE b.k = a.k)",
        postgres: Ok(&["1", "2", "3", "4"]),
        refused: &["native pgwire", "native extended", "native REST"],
    },
    Case {
        fault: "exists-list",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT 1 FROM b WHERE b.k = a.k LIMIT 0)",
        postgres: Ok(&[]),
        refused: &["native pgwire", "native extended", "native REST"],
    },
    Case {
        fault: "exists-list",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT 1 FROM b WHERE b.k = a.k)",
        postgres: Ok(&["1", "2", "3"]),
        refused: &[],
    },
    Case {
        fault: "exists-list",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT * FROM b WHERE b.k = a.k)",
        postgres: Ok(&["1", "2", "3"]),
        refused: &[],
    },
    Case {
        fault: "exists-list",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT b.name, a.n FROM b WHERE b.k = a.k)",
        postgres: Ok(&["1", "2", "3"]),
        refused: &["parquet pgwire", "parquet extended", "parquet REST"],
    },
    Case {
        fault: "exists-list",
        before: &[],
        sql: "SELECT id FROM a WHERE NOT EXISTS (SELECT b.name FROM b WHERE b.k = a.k)",
        postgres: Ok(&["4"]),
        refused: &[],
    },
    Case {
        fault: "hidden-alias",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT 1 FROM b AS a WHERE a.n = 5)",
        postgres: Err("42703"),
        refused: &[],
    },
    Case {
        fault: "hidden-alias",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT 1 FROM b AS a WHERE a.k = 1 AND a.n = 5)",
        postgres: Err("42703"),
        refused: &[],
    },
    Case {
        fault: "hidden-alias",
        before: &[],
        sql: "SELECT id, (SELECT max(a.id) FROM b AS a WHERE a.n = a.id) FROM a",
        postgres: Err("42703"),
        refused: &[],
    },
    Case {
        fault: "hidden-alias",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT 1 FROM b AS a WHERE a.name = 'b1')",
        postgres: Ok(&["1", "2", "3", "4"]),
        refused: &[],
    },
    Case {
        fault: "hidden-alias",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT 1 FROM b AS a WHERE a.k = 1)",
        postgres: Ok(&["1", "2", "3", "4"]),
        refused: &[],
    },
    Case {
        fault: "hidden-alias",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT 1 FROM a AS x WHERE x.k = a.k AND x.id <> a.id)",
        postgres: Ok(&["1", "2"]),
        refused: &[],
    },
    Case {
        fault: "grouped-list",
        before: &[],
        sql: "SELECT k + 1 AS x, count(*) FROM a GROUP BY k",
        postgres: Ok(&["10|1", "2|2", "3|1"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "grouped-list",
        before: &[],
        sql: "SELECT n, count(*) FROM a GROUP BY k",
        postgres: Err("42803"),
        refused: &[],
    },
    Case {
        fault: "grouped-list",
        before: &[],
        sql: "SELECT sum(n) + k FROM a GROUP BY k",
        postgres: Ok(&["12", "14", "51"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "grouped-list",
        before: &[],
        sql: "SELECT sum(n) + id FROM a GROUP BY k",
        postgres: Err("42803"),
        refused: &[],
    },
    Case {
        fault: "grouped-list",
        before: &[],
        sql: "SELECT * FROM a GROUP BY k",
        postgres: Err("42803"),
        refused: &[],
    },
    Case {
        fault: "grouped-list",
        before: &[],
        sql: "SELECT id, n, count(*) FROM a GROUP BY id",
        postgres: Ok(&["1|30|1", "2|20|1", "3|10|1", "4|5|1"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "grouped-list",
        before: &[],
        sql: "SELECT k + n AS x, count(*) FROM a GROUP BY k + n",
        postgres: Ok(&["12|1", "14|1", "21|1", "31|1"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "grouped-list",
        before: &[],
        sql: "SELECT k, count(*) FROM a GROUP BY k HAVING k + 1 > 2",
        postgres: Ok(&["2|1", "9|1"]),
        refused: &[],
    },
    Case {
        fault: "grouped-list",
        before: &[],
        sql: "SELECT k, count(*) FROM a GROUP BY 1",
        postgres: Ok(&["1|2", "2|1", "9|1"]),
        refused: &[],
    },
    Case {
        fault: "grouped-list",
        before: &[],
        sql: "SELECT count(*), k + n AS x FROM a GROUP BY 2",
        postgres: Ok(&["1|12", "1|14", "1|21", "1|31"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "grouped-list",
        before: &[],
        sql: "SELECT k, count(*) FROM a GROUP BY 3",
        postgres: Err("42P10"),
        refused: &[],
    },
    Case {
        fault: "grouped-list",
        before: &[],
        sql: "SELECT k + 1 AS x, count(*) FROM a GROUP BY x",
        postgres: Ok(&["10|1", "2|2", "3|1"]),
        refused: &[
            "native pgwire",
            "native extended",
            "native REST",
            "parquet extended",
        ],
    },
    Case {
        fault: "grouped-list",
        before: &[],
        sql: "SELECT id, count(*) FROM a GROUP BY id HAVING n > 5",
        postgres: Ok(&["1|1", "2|1", "3|1"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "grouped-bigint",
        before: &[],
        sql: "SELECT k + 1 AS x, count(*) FROM g GROUP BY k",
        postgres: Ok(&["10|1", "2|2", "3|1"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "grouped-bigint",
        before: &[],
        sql: "SELECT id, count(*) FROM g GROUP BY k",
        postgres: Err("42803"),
        refused: &[],
    },
    Case {
        fault: "grouped-bigint",
        before: &[],
        sql: "SELECT k, count(*) FROM g GROUP BY 1",
        postgres: Ok(&["1|2", "2|1", "9|1"]),
        refused: &[],
    },
    Case {
        fault: "grouped-bigint",
        before: &[],
        sql: "SELECT k, count(*) AS c FROM g GROUP BY k HAVING count(*) >= (SELECT min(y.id) FROM g y WHERE y.k = g.k)",
        postgres: Ok(&["1|2"]),
        refused: &[],
    },
    Case {
        fault: "grouped-call",
        before: &[],
        sql: "SELECT n, sum(n) OVER (ORDER BY id) FROM a",
        postgres: Ok(&["10|60", "20|50", "30|30", "5|65"]),
        refused: &[
            "native pgwire",
            "native extended",
            "native REST",
            "parquet extended",
        ],
    },
    Case {
        fault: "grouped-call",
        before: &[],
        sql: "SELECT k, sum(sum(n)) OVER (ORDER BY k) FROM a GROUP BY k",
        postgres: Ok(&["1|50", "2|60", "9|65"]),
        refused: &[
            "native pgwire",
            "native extended",
            "native REST",
            "parquet extended",
        ],
    },
    Case {
        fault: "grouped-call",
        before: &[],
        sql: "SELECT k, bit_or(n) FROM a GROUP BY k",
        postgres: Ok(&["1|30", "2|10", "9|5"]),
        refused: &[
            "native pgwire",
            "native extended",
            "native REST",
            "parquet extended",
        ],
    },
    Case {
        fault: "grouped-call",
        before: &[],
        sql: "SELECT k, string_agg(name, ',' ORDER BY id) FROM b GROUP BY k",
        postgres: Ok(&["1|b2,b3", "2|b1"]),
        refused: &[
            "native pgwire",
            "native extended",
            "native REST",
            "parquet extended",
        ],
    },
    Case {
        fault: "grouped-call",
        before: &[],
        sql: "SELECT k, count(*) FROM a GROUP BY k HAVING bit_or(n) > 20",
        postgres: Ok(&["1|2"]),
        refused: &[
            "native pgwire",
            "native extended",
            "native REST",
            "parquet extended",
        ],
    },
    Case {
        fault: "grouped-call",
        before: &[],
        sql: "SELECT k, abs(k) FROM a GROUP BY k",
        postgres: Ok(&["1|1", "2|2", "9|9"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "grouped-call",
        before: &[],
        sql: "SELECT k, abs(n) FROM a GROUP BY k",
        postgres: Err("42803"),
        refused: &[],
    },
    Case {
        fault: "exists-list",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT array_agg(b.id) FROM b WHERE b.k = a.k)",
        postgres: Ok(&["1", "2", "3", "4"]),
        refused: &["native pgwire", "native extended", "native REST"],
    },
    Case {
        fault: "exists-list",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT bool_or(b.id > 1) FROM b WHERE b.k = a.k)",
        postgres: Ok(&["1", "2", "3", "4"]),
        refused: &["native pgwire", "native extended", "native REST"],
    },
    Case {
        fault: "exists-list",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT string_agg(b.name, ',') FROM b WHERE b.k = a.k)",
        postgres: Ok(&["1", "2", "3", "4"]),
        refused: &["native pgwire", "native extended", "native REST"],
    },
    Case {
        fault: "exists-list",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT bit_or(b.id) FROM b WHERE b.k = a.k GROUP BY b.k)",
        postgres: Ok(&["1", "2", "3"]),
        refused: &["native pgwire", "native extended", "native REST"],
    },
    Case {
        fault: "exists-list",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT abs(b.id) FROM b WHERE b.k = a.k)",
        postgres: Ok(&["1", "2", "3"]),
        refused: &[],
    },
    Case {
        fault: "unread-clause",
        before: &[],
        sql: "WITH c AS (SELECT id FROM a TABLESAMPLE SYSTEM (0)) SELECT id FROM c",
        postgres: Ok(&[]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "unread-clause",
        before: &[],
        sql: "WITH c AS (SELECT id FROM a FOR UPDATE) SELECT id FROM c",
        postgres: Ok(&["1", "2", "3", "4"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "unread-clause",
        before: &[],
        sql: "WITH c AS (SELECT id FROM a QUALIFY row_number() OVER (ORDER BY id) = 1) SELECT id FROM c",
        postgres: Err("42601"),
        refused: &[],
    },
    Case {
        fault: "unread-clause",
        before: &[],
        sql: "SELECT id, sum(n) OVER (ORDER BY id) FROM a TABLESAMPLE SYSTEM (0)",
        postgres: Ok(&[]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "unread-clause",
        before: &[],
        sql: "SELECT id FROM a TABLESAMPLE SYSTEM (0) UNION SELECT id FROM b",
        postgres: Ok(&["1", "2", "3"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "unread-clause",
        before: &[],
        sql: "SELECT id FROM b UNION ALL SELECT id FROM a TABLESAMPLE SYSTEM (0)",
        postgres: Ok(&["1", "2", "3"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "unread-clause",
        before: &[],
        sql: "SELECT TOP 1 id, sum(n) OVER (ORDER BY id) FROM a",
        postgres: Err("42601"),
        refused: &[],
    },
    Case {
        fault: "unread-clause",
        before: &[],
        sql: "SELECT id FROM a WHERE id IN (SELECT id FROM b TABLESAMPLE SYSTEM (0))",
        postgres: Ok(&[]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "unread-clause",
        before: &[],
        sql: "SELECT a.id, b.id FROM a JOIN b",
        postgres: Err("42601"),
        refused: &[],
    },
    Case {
        fault: "unread-clause",
        before: &[],
        sql: "SELECT id FROM a UNION BY NAME SELECT id FROM b",
        postgres: Err("42601"),
        refused: &[],
    },
    Case {
        fault: "unread-clause",
        before: &[],
        sql: "SELECT id FROM a UNION ALL BY NAME SELECT id FROM b",
        postgres: Err("42601"),
        refused: &[],
    },
    Case {
        fault: "quoted-alias",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT 1 FROM b AS \"A\" WHERE \"A\".k = a.k)",
        postgres: Ok(&["1", "2", "3"]),
        refused: &[],
    },
    Case {
        fault: "quoted-alias",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT 1 FROM b AS \"A\" WHERE \"A\".id = 3 AND a.k = 1)",
        postgres: Ok(&["1", "2"]),
        refused: &[],
    },
    Case {
        fault: "quoted-alias",
        before: &[],
        sql: "SELECT \"a\".id FROM a AS A WHERE A.id = 1",
        postgres: Ok(&["1"]),
        refused: &[],
    },
    Case {
        fault: "grouped-list",
        before: &[],
        sql: "SELECT k, count(*) FROM a GROUP BY (1)",
        postgres: Ok(&["1|2", "2|1", "9|1"]),
        refused: &[],
    },
    Case {
        fault: "grouped-list",
        before: &[],
        sql: "SELECT k, count(*) FROM a GROUP BY k HAVING count > 1",
        postgres: Err("42703"),
        refused: &[],
    },
    Case {
        fault: "grouped-list",
        before: &[],
        sql: "SELECT k, count(b.*) FROM b GROUP BY k",
        postgres: Ok(&["1|2", "2|1"]),
        refused: &[],
    },
    Case {
        fault: "alias-columns",
        before: &[],
        sql: "SELECT max(name) FROM b AS x(name, k, id)",
        postgres: Ok(&["3"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "alias-columns",
        before: &[],
        sql: "SELECT name, k FROM b AS x(name, k, id)",
        postgres: Ok(&["1|2", "2|1", "3|1"]),
        refused: &[
            "native pgwire",
            "native extended",
            "parquet pgwire",
            "parquet extended",
        ],
    },
    Case {
        fault: "alias-columns",
        before: &[],
        sql: "SELECT name, count(*) FROM b AS x(name, k, id) GROUP BY name",
        postgres: Ok(&["1|1", "2|1", "3|1"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "unknown-aggregate",
        before: &[],
        sql: "SELECT bit_or(n) FROM a",
        postgres: Ok(&["31"]),
        refused: &[
            "native pgwire",
            "native extended",
            "native REST",
            "parquet pgwire",
            "parquet extended",
        ],
    },
    Case {
        fault: "unknown-aggregate",
        before: &[],
        sql: "SELECT id FROM a WHERE n IN (SELECT bit_or(n) FROM a)",
        postgres: Ok(&[]),
        refused: &["native pgwire", "native extended", "native REST"],
    },
    Case {
        fault: "unknown-aggregate",
        before: &[],
        sql: "SELECT id FROM a WHERE n = (SELECT bit_or(n) FROM a WHERE id < 2)",
        postgres: Ok(&["1"]),
        refused: &["native pgwire", "native extended", "native REST"],
    },
    Case {
        fault: "unknown-aggregate",
        before: &[],
        sql: "SELECT id, (SELECT bit_or(b.id) FROM b WHERE b.k = a.k) FROM a",
        postgres: Ok(&["1|3", "2|3", "3|1", "4|null"]),
        refused: &[
            "native pgwire",
            "native extended",
            "native REST",
            "parquet extended",
        ],
    },
    Case {
        fault: "unknown-aggregate",
        before: &[],
        sql: "SELECT id FROM a WHERE id IN (SELECT bit_or(b.id) FROM b WHERE b.k = a.k)",
        postgres: Ok(&[]),
        refused: &["native pgwire", "native extended", "native REST"],
    },
    Case {
        fault: "unknown-aggregate",
        before: &[],
        sql: "SELECT max(x) FROM (SELECT bit_or(n) AS x FROM a) AS t",
        postgres: Ok(&["31"]),
        refused: &[
            "native pgwire",
            "native extended",
            "native REST",
            "parquet extended",
        ],
    },
    Case {
        fault: "unknown-aggregate",
        before: &[],
        sql: "SELECT count(*) FROM (SELECT bit_or(n) AS x FROM a) AS t",
        postgres: Ok(&["1"]),
        refused: &[
            "native pgwire",
            "native extended",
            "native REST",
            "parquet extended",
        ],
    },
    Case {
        fault: "unread-clause",
        before: &[],
        sql: "SELECT a.id FROM a JOIN b JOIN g ON b.id = g.id ON a.id = b.id",
        postgres: Ok(&["1", "2", "3"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "unread-clause",
        before: &[],
        sql: "SELECT k, count(*) FROM a GROUP BY k WITH ROLLUP",
        postgres: Err("42601"),
        refused: &[],
    },
    Case {
        fault: "unread-clause",
        before: &[],
        sql: "WITH c AS (SELECT k, count(*) AS c FROM a GROUP BY k WITH ROLLUP) SELECT k, c FROM c",
        postgres: Err("42601"),
        refused: &[],
    },
    Case {
        fault: "whole-row-count",
        before: &[],
        sql: "SELECT count(b.*) FROM a JOIN b ON a.id = b.id",
        postgres: Ok(&["3"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "whole-row-count",
        before: &[],
        sql: "SELECT count(b.*) FROM a LEFT JOIN b ON a.id = b.id",
        postgres: Ok(&["3"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "whole-row-count",
        before: &[],
        sql: "SELECT count(a.*) FROM a LEFT JOIN b ON a.id = b.id",
        postgres: Ok(&["4"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "exists-list",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT coalesce(b.id, 0) FROM b WHERE b.k = a.k)",
        postgres: Ok(&["1", "2", "3"]),
        refused: &[],
    },
    Case {
        fault: "exists-list",
        before: &[],
        sql: "SELECT id FROM a WHERE NOT EXISTS (SELECT coalesce(b.id, 0) FROM b WHERE b.k = a.k)",
        postgres: Ok(&["4"]),
        refused: &[],
    },
    Case {
        fault: "exists-list",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT nullif(b.id, 1) FROM b WHERE b.k = a.k)",
        postgres: Ok(&["1", "2", "3"]),
        refused: &[],
    },
    Case {
        fault: "exists-list",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT greatest(b.id, 1) FROM b WHERE b.k = a.k)",
        postgres: Ok(&["1", "2", "3"]),
        refused: &[],
    },
    Case {
        fault: "exists-list",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT now() FROM b WHERE b.k = a.k)",
        postgres: Ok(&["1", "2", "3"]),
        refused: &["native pgwire", "native extended", "native REST"],
    },
    Case {
        fault: "exists-list",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT md5(b.name) FROM b WHERE b.k = a.k)",
        postgres: Ok(&["1", "2", "3"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "exists-list",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT upper(b.name) FROM b WHERE b.k = a.k)",
        postgres: Ok(&["1", "2", "3"]),
        refused: &[],
    },
    Case {
        fault: "exists-list",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT (SELECT 1) FROM b WHERE b.k = a.k)",
        postgres: Ok(&["1", "2", "3"]),
        refused: &["native pgwire", "native extended", "native REST"],
    },
    Case {
        fault: "exists-list",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT max(b.id) OVER () FROM b WHERE b.k = a.k)",
        postgres: Ok(&["1", "2", "3"]),
        refused: &["native pgwire", "native extended", "native REST"],
    },
    Case {
        fault: "exists-list",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT coalesce(array_agg(b.id), NULL) FROM b WHERE b.k = a.k)",
        postgres: Ok(&["1", "2", "3", "4"]),
        refused: &["native pgwire", "native extended", "native REST"],
    },
    Case {
        fault: "whole-row-count",
        before: &[],
        sql: "WITH c AS (SELECT 1 AS one) SELECT count(b.*) FROM a LEFT JOIN b ON a.id = b.id",
        postgres: Ok(&["3"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "whole-row-count",
        before: &[],
        sql: "WITH c AS (SELECT 1 AS one) SELECT count(a.*) FROM a LEFT JOIN b ON a.id = b.id",
        postgres: Ok(&["4"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "whole-row-count",
        before: &[],
        sql: "WITH c AS (SELECT 1 AS one) SELECT count(b.*) FROM a JOIN b ON a.id = b.id",
        postgres: Ok(&["3"]),
        refused: &[
            "native pgwire",
            "native extended",
            "native REST",
            "parquet extended",
        ],
    },
    Case {
        fault: "whole-row-count",
        before: &[],
        sql: "SELECT count(b.*) FROM a LEFT JOIN b USING (id)",
        postgres: Ok(&["3"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "whole-row-count",
        before: &[],
        sql: "SELECT count(b.*) FROM a LEFT JOIN (b JOIN g ON b.id = g.id) ON a.id = b.id",
        postgres: Ok(&["3"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "whole-row-count",
        before: &[],
        sql: "SELECT count(DISTINCT x.*) FROM (SELECT k FROM b) AS x",
        postgres: Ok(&["2"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "whole-row-count",
        before: &[],
        sql: "WITH c AS (SELECT 1 AS one) SELECT count(DISTINCT x.*) FROM (SELECT k FROM b) AS x",
        postgres: Ok(&["2"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "whole-row-count",
        before: &[],
        sql: "SELECT count(DISTINCT k) FROM b",
        postgres: Ok(&["2"]),
        refused: &[],
    },
    Case {
        fault: "upsert-name",
        before: &[
            "CREATE TABLE \"Usersink\" (id INT PRIMARY KEY, age INT)",
            "INSERT INTO \"Usersink\" (id, age) VALUES (1, 2)",
            "INSERT INTO \"Usersink\" (id, age) VALUES (1, 5) ON CONFLICT (id) DO UPDATE SET age = \"Usersink\".age + 1",
        ],
        sql: "SELECT id, age FROM \"Usersink\"",
        postgres: Ok(&["1|3"]),
        refused: &[],
    },
    Case {
        fault: "upsert-name",
        before: &[
            "CREATE TABLE Usersink (id INT PRIMARY KEY, age INT)",
            "INSERT INTO Usersink (id, age) VALUES (1, 2)",
            "INSERT INTO Usersink (id, age) VALUES (1, 5) ON CONFLICT (id) DO UPDATE SET age = Usersink.age + 1",
        ],
        sql: "SELECT id, age FROM Usersink",
        postgres: Ok(&["1|3"]),
        refused: &[],
    },
    Case {
        fault: "upsert-name",
        before: &[
            "CREATE TABLE Usersink (id INT PRIMARY KEY, age INT)",
            "INSERT INTO Usersink (id, age) VALUES (1, 2)",
            "INSERT INTO Usersink (id, age) VALUES (1, 5) ON CONFLICT (id) DO UPDATE SET age = usersink.age + 1",
        ],
        sql: "SELECT id, age FROM Usersink",
        postgres: Ok(&["1|3"]),
        refused: &[],
    },
    Case {
        fault: "upsert-name",
        before: &[
            "CREATE TABLE Usersink (id INT PRIMARY KEY, age INT)",
            "INSERT INTO Usersink (id, age) VALUES (1, 2)",
            "INSERT INTO Usersink (id, age) VALUES (1, 5) ON CONFLICT (id) DO UPDATE SET age = \"usersink\".age + 1",
        ],
        sql: "SELECT id, age FROM Usersink",
        postgres: Ok(&["1|3"]),
        refused: &[],
    },
    Case {
        fault: "upsert-name",
        before: &[
            "CREATE TABLE usersink (id INT PRIMARY KEY, age INT)",
            "INSERT INTO usersink (id, age) VALUES (1, 2)",
            "INSERT INTO usersink (id, age) VALUES (1, 5) ON CONFLICT (id) DO UPDATE SET age = USERsink.age + 1",
        ],
        sql: "SELECT id, age FROM usersink",
        postgres: Ok(&["1|3"]),
        refused: &[],
    },
    Case {
        fault: "case-variants",
        before: &[],
        sql: "SELECT \"Solo\".id FROM a AS \"Solo\", b AS solo WHERE \"Solo\".id = solo.k",
        postgres: Ok(&["1", "1", "2"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "case-variants",
        before: &[],
        sql: "SELECT \"solo\".id FROM a AS \"Solo\", b AS solo WHERE \"Solo\".id = solo.k",
        postgres: Ok(&["1", "2", "3"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "case-variants",
        before: &[],
        sql: "SELECT SOLO.id FROM a AS \"Solo\", b AS solo WHERE \"Solo\".id = solo.k",
        postgres: Ok(&["1", "2", "3"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "case-variants",
        before: &[],
        sql: "SELECT \"A\".id FROM a",
        postgres: Err("42P01"),
        refused: &[],
    },
    Case {
        fault: "exists-list",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT b.* FROM b WHERE b.k = a.k)",
        postgres: Ok(&["1", "2", "3"]),
        refused: &[],
    },
    Case {
        fault: "exists-list",
        before: &[],
        sql: "SELECT id FROM a WHERE NOT EXISTS (SELECT b.* FROM b WHERE b.k = a.k)",
        postgres: Ok(&["4"]),
        refused: &[],
    },
    Case {
        fault: "exists-list",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT b.* FROM b WHERE b.k = a.k AND b.id > 100)",
        postgres: Ok(&[]),
        refused: &[],
    },
    Case {
        fault: "exists-list",
        before: &[],
        sql: "SELECT id FROM a WHERE NOT EXISTS (SELECT b.* FROM b WHERE b.k = a.k AND b.id > 100)",
        postgres: Ok(&["1", "2", "3", "4"]),
        refused: &[],
    },
    Case {
        fault: "exists-list",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT nosuch.* FROM b WHERE b.k = a.k)",
        postgres: Err("42P01"),
        refused: &[],
    },
    Case {
        fault: "exists-list",
        before: &[],
        sql: "SELECT id FROM a WHERE EXISTS (SELECT a.* FROM b WHERE b.k = a.k)",
        postgres: Ok(&["1", "2", "3"]),
        refused: &["parquet pgwire", "parquet extended", "parquet REST"],
    },
    Case {
        fault: "whole-row-count",
        before: &[],
        sql: "SELECT \"count\"(b.*) FROM a LEFT JOIN b USING (id)",
        postgres: Ok(&["3"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "whole-row-count",
        before: &[],
        sql: "SELECT \"count\"(b.*) FROM a LEFT JOIN b USING (id) WHERE a.id > 100",
        postgres: Ok(&["0"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "unknown-aggregate",
        before: &[],
        sql: "SELECT id FROM a WHERE NOT EXISTS (SELECT array_agg(b.id) FROM b WHERE b.id > 100)",
        postgres: Ok(&[]),
        refused: &["native pgwire", "native extended", "native REST"],
    },
    Case {
        fault: "unknown-aggregate",
        before: &[],
        sql: "SELECT count(*) FROM (SELECT bit_or(n) AS x FROM a WHERE id > 100) AS t",
        postgres: Ok(&["1"]),
        refused: &[
            "native pgwire",
            "native extended",
            "native REST",
            "parquet extended",
        ],
    },
    Case {
        fault: "unknown-aggregate",
        before: &[],
        sql: "SELECT bit_or(n) FROM a WHERE id > 100",
        postgres: Ok(&["null"]),
        refused: &[
            "native pgwire",
            "native extended",
            "native REST",
            "parquet pgwire",
            "parquet extended",
        ],
    },
    Case {
        fault: "unknown-aggregate",
        before: &[],
        sql: "SELECT nosuch(n) FROM a WHERE id > 100",
        postgres: Err("42883"),
        refused: &[],
    },
    Case {
        fault: "unknown-aggregate",
        before: &[],
        sql: "SELECT id FROM a WHERE NOT EXISTS (SELECT array_agg(b.id) FROM b WHERE b.id > 0)",
        postgres: Ok(&[]),
        refused: &["native pgwire", "native extended", "native REST"],
    },
    Case {
        fault: "unknown-aggregate",
        before: &[],
        sql: "SELECT count(*) FROM (SELECT bit_or(n) AS x FROM a WHERE id > 0) AS t",
        postgres: Ok(&["1"]),
        refused: &[
            "native pgwire",
            "native extended",
            "native REST",
            "parquet extended",
        ],
    },
    Case {
        fault: "unknown-aggregate",
        before: &[],
        sql: "SELECT bit_or(n) FROM a WHERE id > 0",
        postgres: Ok(&["31"]),
        refused: &[
            "native pgwire",
            "native extended",
            "native REST",
            "parquet pgwire",
            "parquet extended",
        ],
    },
    Case {
        fault: "unknown-aggregate",
        before: &[],
        sql: "SELECT nosuch(n) FROM a WHERE id > 0",
        postgres: Err("42883"),
        refused: &[],
    },
    Case {
        fault: "whole-row-count",
        before: &[
            "CREATE SCHEMA sinkx",
            "CREATE SCHEMA sinky",
            "CREATE TABLE sinkx.t (id INT PRIMARY KEY)",
            "CREATE TABLE sinky.t (id INT PRIMARY KEY)",
            "INSERT INTO sinkx.t (id) VALUES (1), (2)",
            "INSERT INTO sinky.t (id) VALUES (1)",
        ],
        sql: "SELECT count(sinky.t.*) FROM sinkx.t LEFT JOIN sinky.t ON sinkx.t.id = sinky.t.id",
        postgres: Ok(&["1"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "whole-row-count",
        before: &[
            "CREATE SCHEMA sinkx",
            "CREATE SCHEMA sinky",
            "CREATE TABLE sinkx.t (id INT PRIMARY KEY)",
            "CREATE TABLE sinky.t (id INT PRIMARY KEY)",
            "INSERT INTO sinkx.t (id) VALUES (1), (2)",
            "INSERT INTO sinky.t (id) VALUES (1)",
        ],
        sql: "SELECT count(sinkx.t.*) FROM sinkx.t LEFT JOIN sinky.t ON sinkx.t.id = sinky.t.id",
        postgres: Ok(&["2"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "whole-row-count",
        before: &[
            "CREATE SCHEMA sinkx",
            "CREATE SCHEMA sinky",
            "CREATE TABLE sinkx.t (id INT PRIMARY KEY)",
            "CREATE TABLE sinky.t (id INT PRIMARY KEY)",
            "INSERT INTO sinkx.t (id) VALUES (1), (2)",
            "INSERT INTO sinky.t (id) VALUES (1)",
        ],
        sql: "SELECT count(t.*) FROM sinkx.t LEFT JOIN sinky.t ON sinkx.t.id = sinky.t.id",
        postgres: Err("42P09"),
        refused: &[],
    },
    Case {
        fault: "whole-row-count",
        before: &[
            "CREATE SCHEMA sinkx",
            "CREATE SCHEMA sinky",
            "CREATE TABLE sinkx.t (id INT PRIMARY KEY)",
            "CREATE TABLE sinky.t (id INT PRIMARY KEY)",
            "INSERT INTO sinkx.t (id) VALUES (1), (2)",
            "INSERT INTO sinky.t (id) VALUES (1)",
        ],
        sql: "SELECT count(sinky.t.*) FROM sinkx.t JOIN sinky.t ON sinkx.t.id = sinky.t.id",
        postgres: Ok(&["1"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "unread-clause",
        before: &[],
        sql: "SELECT id FROM a TABLESAMPLE SYSTEM (0)",
        postgres: Ok(&[]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "unread-clause",
        before: &[],
        sql: "SELECT count(*) FROM a TABLESAMPLE SYSTEM (0)",
        postgres: Ok(&["0"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "unread-clause",
        before: &[],
        sql: "SELECT TOP 1 id FROM a",
        postgres: Err("42601"),
        refused: &[],
    },
    Case {
        fault: "unread-clause",
        before: &[],
        sql: "SELECT TOP 1 k, count(*) FROM a GROUP BY k",
        postgres: Err("42601"),
        refused: &[],
    },
    Case {
        fault: "unread-clause",
        before: &[],
        sql: "SELECT id FROM a QUALIFY row_number() OVER (ORDER BY id) = 1",
        postgres: Err("42601"),
        refused: &[],
    },
    Case {
        fault: "unread-clause",
        before: &[],
        sql: "SELECT k, count(*) FROM a GROUP BY k QUALIFY count(*) > 1",
        postgres: Err("42601"),
        refused: &[],
    },
    Case {
        fault: "unread-clause",
        before: &[],
        sql: "SELECT id FROM a WHERE id = 1 FOR UPDATE",
        postgres: Ok(&["1"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "unread-clause",
        before: &[],
        sql: "SELECT a.id FROM a JOIN b ON a.id = b.id FOR SHARE",
        postgres: Ok(&["1", "2", "3"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "whole-row-count",
        before: &[],
        sql: "SELECT count(b.*), sum(DISTINCT a.n) FROM a LEFT JOIN b ON a.id = b.id",
        postgres: Ok(&["3|65"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "whole-row-count",
        before: &[],
        sql: "SELECT count(a.*), sum(DISTINCT a.n) FROM a LEFT JOIN b ON a.id = b.id",
        postgres: Ok(&["4|65"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "whole-row-count",
        before: &[],
        sql: "SELECT count(a.*), sum(DISTINCT a.n) FROM a RIGHT JOIN b ON a.id = b.id",
        postgres: Ok(&["3|60"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "whole-row-count",
        before: &[],
        sql: "SELECT count(b.*), sum(DISTINCT a.n) FROM a JOIN b ON a.id = b.id",
        postgres: Ok(&["3|60"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "unknown-function",
        before: &[],
        sql: "SELECT a.id, CASE WHEN a.n > 1000 THEN md5(b.name) ELSE b.name END FROM a JOIN b ON a.id = b.id",
        postgres: Ok(&["1|b1", "2|b2", "3|b3"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "unknown-function",
        before: &[],
        sql: "SELECT a.id FROM a JOIN b ON a.id = b.id WHERE a.id > 100 AND md5(b.name) = b.name",
        postgres: Ok(&[]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT * FROM b RIGHT JOIN a USING (id, k)",
        postgres: Ok(&["1|1|null|30", "2|1|b2|20", "3|2|null|10", "4|9|null|5"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT * FROM a LEFT JOIN b USING (k, id)",
        postgres: Ok(&["1|1|30|null", "1|2|20|b2", "2|3|10|null", "9|4|5|null"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT * FROM b NATURAL RIGHT JOIN a",
        postgres: Ok(&["1|1|null|30", "2|1|b2|20", "3|2|null|10", "4|9|null|5"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT * FROM b NATURAL FULL JOIN a",
        postgres: Ok(&[
            "1|1|null|30",
            "1|2|b1|null",
            "2|1|b2|20",
            "3|1|b3|null",
            "3|2|null|10",
            "4|9|null|5",
        ]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT id, name, n FROM b FULL JOIN a USING (id)",
        postgres: Ok(&["1|b1|30", "2|b2|20", "3|b3|10", "4|null|5"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT id FROM b RIGHT JOIN a USING (id)",
        postgres: Ok(&["1", "2", "3", "4"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT id FROM b RIGHT JOIN a USING (id) ORDER BY n",
        postgres: Ok(&["1", "2", "3", "4"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT id, a.id AS x, b.id AS y FROM b RIGHT JOIN a USING (id)",
        postgres: Ok(&["1|1|1", "2|2|2", "3|3|3", "4|4|null"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT id, count(b.id) AS c FROM b RIGHT JOIN a USING (id) GROUP BY id",
        postgres: Ok(&["1|1", "2|1", "3|1", "4|0"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT k, count(*) AS c FROM a JOIN b USING (k) GROUP BY k",
        postgres: Ok(&["1|4", "2|1"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT id, n FROM a LEFT JOIN b USING (id) WHERE id > 2",
        postgres: Ok(&["3|10", "4|5"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT id, a.n AS n FROM b RIGHT JOIN a USING (id) JOIN g USING (id)",
        postgres: Ok(&["1|30", "2|20", "3|10", "4|5"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT DISTINCT k FROM a JOIN g USING (k)",
        postgres: Ok(&["1", "2", "9"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT x.id FROM (SELECT id FROM b RIGHT JOIN a USING (id)) x WHERE x.id > 3",
        postgres: Ok(&["4"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT id FROM b RIGHT JOIN a USING (id) UNION SELECT p1 FROM p",
        postgres: Ok(&["1", "2", "3", "4"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT count(*) AS c FROM p NATURAL JOIN q",
        postgres: Ok(&["4"]),
        refused: &[
            "native pgwire",
            "native extended",
            "native REST",
            "parquet extended",
        ],
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT count(*) AS c FROM a WHERE EXISTS (SELECT 1 FROM a x JOIN b USING (id) WHERE id = 3)",
        postgres: Ok(&["4"]),
        refused: &["parquet pgwire", "parquet extended", "parquet REST"],
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT count(*) AS c FROM b x WHERE EXISTS (SELECT 1 FROM (SELECT x.id FROM a x) WHERE x.id = 3)",
        postgres: Ok(&["1"]),
        refused: &["parquet pgwire", "parquet extended", "parquet REST"],
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT * FROM a JOIN b USING (nosuch)",
        postgres: Err("42703"),
        refused: &[],
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT k FROM a JOIN b USING (id)",
        postgres: Err("42702"),
        refused: &[],
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT p1 FROM p NATURAL LEFT JOIN (SELECT q1, q2 FROM q WHERE q1 > 100) x",
        postgres: Ok(&["1", "2"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT a.n, x.name FROM a, LATERAL (SELECT b.name FROM b JOIN g USING (id) WHERE id = 3) x",
        postgres: Ok(&["10|b3", "20|b3", "30|b3", "5|b3"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT id / 2 AS h FROM a JOIN (SELECT CAST(id AS DOUBLE PRECISION) AS id FROM g) d USING (id)",
        postgres: Ok(&["0.5", "1", "1.5", "2"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT id, count(*) AS c FROM a JOIN b USING (id) GROUP BY a.id",
        postgres: Ok(&["1|1", "2|1", "3|1"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT a.id, count(*) AS c FROM a LEFT JOIN b USING (id) GROUP BY id",
        postgres: Ok(&["1|1", "2|1", "3|1", "4|1"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT id, count(*) AS c FROM a FULL JOIN b USING (id) GROUP BY a.id",
        postgres: Err("42803"),
        refused: &[],
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT n FROM a JOIN b USING (id, id)",
        postgres: Err("42701"),
        refused: &[],
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT id, g.n AS n FROM b RIGHT JOIN g USING (id)",
        postgres: Ok(&["1|30", "2|20", "3|10", "4|5"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT id FROM a JOIN b USING (id) ORDER BY n",
        postgres: Ok(&["1", "2", "3"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT id, count(*) AS c FROM a JOIN b USING (id) JOIN (SELECT n FROM g) x USING (n) GROUP BY a.id",
        postgres: Ok(&["1|1", "2|1", "3|1"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT id, count(*) AS c FROM a JOIN g USING (id) GROUP BY a.id",
        postgres: Err("42803"),
        refused: &[],
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT id, count(*) AS c FROM a FULL JOIN b USING (id) GROUP BY a.id, b.id",
        postgres: Ok(&["1|1", "2|1", "3|1", "4|1"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT id, count(*) AS c FROM g JOIN a USING (id) GROUP BY g.id",
        postgres: Ok(&["1|1", "2|1", "3|1", "4|1"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT id, count(*) AS c FROM a JOIN g USING (id) GROUP BY g.id",
        postgres: Ok(&["1|1", "2|1", "3|1", "4|1"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT g.id, count(*) AS c FROM b RIGHT JOIN g USING (id) GROUP BY id",
        postgres: Ok(&["1|1", "2|1", "3|1", "4|1"]),
        refused: &["native extended", "parquet extended"],
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT id, count(*) AS c FROM g RIGHT JOIN a USING (id) GROUP BY a.id",
        postgres: Ok(&["1|1", "2|1", "3|1", "4|1"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT count(*) AS c FROM (SELECT id, K FROM a) x NATURAL JOIN b",
        postgres: Ok(&["1"]),
        refused: EVERYWHERE,
    },
    Case {
        fault: "merged-column",
        before: &[],
        sql: "SELECT count(*) AS c FROM (SELECT k AS \"K\" FROM a) x NATURAL JOIN (SELECT k AS K FROM b) y",
        postgres: Ok(&["12"]),
        refused: EVERYWHERE,
    },
];

/// Statements that PostgreSQL refuses and this server answers on purpose.
const KEPT: &[&str] = &[
    // HAVING may name an output that no input column hides.
    "SELECT k, count(*) AS c FROM a GROUP BY k HAVING c > 1",
];

/// The tenant of both surfaces.
const TENANT: &str = "default";

type Answer = Result<Vec<String>, String>;

async fn over_pgwire(client: &tokio_postgres::Client, sql: &str) -> Answer {
    let messages = client
        .simple_query(sql)
        .await
        .map_err(|e| pg_server::db_err(&e))?;
    let rows = pg_server::message_rows(&messages, "null");
    let mut rows: Vec<String> = rows.iter().map(|row| row.join("|")).collect();
    rows.sort();
    Ok(rows)
}

fn cell(row: &Row, index: usize) -> Result<String, tokio_postgres::Error> {
    let text = match *row.columns()[index].type_() {
        Type::INT4 => row.try_get::<_, Option<i32>>(index)?.map(|n| n.to_string()),
        Type::INT8 => row.try_get::<_, Option<i64>>(index)?.map(|n| n.to_string()),
        Type::FLOAT8 => row.try_get::<_, Option<f64>>(index)?.map(|n| n.to_string()),
        _ => row.try_get::<_, Option<String>>(index)?,
    };
    Ok(text.unwrap_or_else(|| "null".into()))
}

/// The extended protocol: Parse, Describe, Bind and Execute.
async fn over_extended(
    client: &tokio_postgres::Client,
    sql: &str,
    params: &[&(dyn ToSql + Sync)],
) -> Answer {
    let answer = async {
        let statement = client.prepare(sql).await?;
        let rows = client.query(&statement, params).await?;
        let texts = rows.iter().map(|row| {
            let cells = (0..row.len()).map(|index| cell(row, index));
            Ok(cells.collect::<Result<Vec<_>, _>>()?.join("|"))
        });
        texts.collect::<Result<Vec<_>, tokio_postgres::Error>>()
    };
    let mut rows = answer.await.map_err(|e| pg_server::db_err(&e))?;
    rows.sort();
    Ok(rows)
}

/// The values of each row in the order of the answer's `columns`.
async fn over_rest(http: &reqwest::Client, base: &str, sql: &str) -> Answer {
    let response = http
        .post(format!("{base}/api/v2/sql"))
        .header("X-Tenant-ID", TENANT)
        .json(&json!({ "query": sql }))
        .send()
        .await
        .expect("HTTP request");
    let status = response.status();
    let body = response.text().await.expect("a body");
    if !status.is_success() {
        return Err(format!("{status} {body}"));
    }
    let body: Value = serde_json::from_str(&body).expect("JSON");
    let columns = body["columns"].as_array().cloned().unwrap_or_default();
    let mut rows: Vec<String> = body["rows"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|row| {
            let cells = columns.iter().map(|name| {
                match &row[name.as_str().expect("a column name")] {
                    Value::String(text) => text.clone(),
                    // REST writes the sum of an INT column of a native table as `50.0`.
                    Value::Number(n) if n.as_f64().is_some_and(|n| n.fract() == 0.0) => {
                        format!("{:.0}", n.as_f64().unwrap_or_default())
                    }
                    other => other.to_string(),
                }
            });
            cells.collect::<Vec<_>>().join("|")
        })
        .collect();
    rows.sort();
    Ok(rows)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_select_answers_postgresqls_rows_or_refuses() {
    let server = TestPgServer::start().await.expect("server start");
    let client = server.connect_to(TENANT).await.expect("pgwire");
    let (http, base) = server.rest_client().expect("rest client");
    for sql in SETUP {
        client.simple_query(sql).await.expect(sql);
    }
    for answer in [
        over_pgwire(&client, "SELECT id FROM a").await,
        over_rest(&http, &base, "SELECT id FROM a").await,
    ] {
        assert_eq!(answer.expect("a plain SELECT").len(), 4);
    }
    let mut wrong = Vec::new();
    let mut sinks = 0;
    for storage in ["native", "parquet"] {
        if storage == "parquet" {
            for table in ["a", "b", "g", "p", "q", "r"] {
                let sql = format!("ALTER TABLE {table} MATERIALIZE");
                client.simple_query(&sql).await.expect("materialize");
            }
        }
        for case in CASES {
            for surface in ["pgwire", "extended", "REST"] {
                sinks += 1;
                let sink = format!("sink_{sinks}");
                let ask = async |sql: &str| {
                    let sql = sql.replace("sink", &sink);
                    match surface {
                        "pgwire" => over_pgwire(&client, &sql).await,
                        "extended" => over_extended(&client, &sql, &[]).await,
                        _ => over_rest(&http, &base, &sql).await,
                    }
                };
                let mut got = Ok(Vec::new());
                for sql in case.before.iter().chain([&case.sql]) {
                    got = ask(sql).await;
                    if got.is_err() {
                        break;
                    }
                }
                let verdict = match (&case.postgres, &got) {
                    (Ok(wants), Ok(rows)) if rows.iter().eq(wants.iter()) => "same",
                    (Err(_), Err(_)) => "both refuse",
                    (Ok(_), Err(_))
                        if case
                            .refused
                            .contains(&format!("{storage} {surface}").as_str()) =>
                    {
                        "REFUSED"
                    }
                    (Ok(_), Err(_)) => "LOST",
                    _ if KEPT.contains(&case.sql) => "kept",
                    _ => "WRONG",
                };
                let Case {
                    fault, postgres, ..
                } = case;
                let sql = [case.before, &[case.sql]].concat().join("; ");
                let line = format!(
                    "{storage}|{fault}|{surface}|{verdict}|{sql}|{postgres:?}|{}",
                    format!("{got:?}").chars().take(260).collect::<String>()
                );
                println!("ANSWER|{line}");
                if matches!(verdict, "WRONG" | "LOST") {
                    wrong.push(line);
                }
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong or lost:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// The names that Describe gives, if it gives any, parameters in the changed clauses, gRPC and MCP.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_changed_clauses_over_prepared_statements_grpc_and_mcp() {
    let mcp = pg_server::free_port();
    let server = TestPgServer::start_with(|config| config.api.mcp_port = Some(mcp))
        .await
        .expect("server start");
    let client = server.connect_to(TENANT).await.expect("pgwire");
    for sql in SETUP {
        client.simple_query(sql).await.expect(sql);
    }
    for (sql, names) in [
        // Describe has no columns yet for a join or a renamed column.
        (
            "SELECT * FROM p, r, q WHERE p.p1 = q.q1 AND q.q2 = r.r2",
            &[][..],
        ),
        ("SELECT max(id) AS m FROM a AS x(n, id, k)", &[]),
        ("SELECT * FROM a AS x(n, id, k) JOIN b ON b.id = x.n", &[]),
        ("SELECT k, count(*) AS c FROM a GROUP BY 1", &["k", "c"]),
    ] {
        let described = client.prepare(sql).await.expect(sql);
        let described: Vec<&str> = described.columns().iter().map(|c| c.name()).collect();
        println!("DESCRIBED|{sql}|{described:?}");
        assert_eq!(described, names, "{sql}");
    }
    for (sql, param, rows) in [
        (
            "SELECT k, count(*) FROM a GROUP BY k HAVING count(*) > $1",
            1_i64,
            Ok(&["1|2"][..]),
        ),
        (
            "SELECT k, count(*) FROM a GROUP BY k ORDER BY k FETCH FIRST $1 ROWS ONLY",
            2,
            Ok(&["1|2", "2|1"]),
        ),
        (
            "SELECT max(id) FROM a AS x(n, id, k) WHERE n > $1",
            2,
            Err("42P18"),
        ),
    ] {
        let got = over_extended(&client, sql, &[&param]).await;
        println!("PARAMETER|{sql}|{got:?}");
        match rows {
            Ok(rows) => assert!(
                got.as_ref().is_ok_and(|got| got.iter().eq(rows)),
                "{sql}: {got:?}"
            ),
            Err(state) => assert!(
                got.as_ref().is_err_and(|e| e.contains(state)),
                "{sql}: {got:?}"
            ),
        }
    }
    let mut grpc = ProximaRecordServiceClient::connect(server.grpc_endpoint())
        .await
        .expect("gRPC");
    for (sql, rows) in [
        (
            "SELECT k FROM a ORDER BY k FETCH FIRST 2 ROWS ONLY",
            Some(2),
        ),
        (
            "SELECT k, count(*) AS n FROM a GROUP BY k HAVING n > 1",
            None,
        ),
    ] {
        let mut request = tonic::Request::new(V2QueryRequest {
            query: sql.into(),
            collection_id: String::new(),
            limit: None,
            offset: None,
        });
        let tenant = TENANT.parse().expect("metadata");
        request.metadata_mut().insert("x-tenant-id", tenant);
        let got = grpc.execute_query(request).await;
        println!(
            "GRPC|{sql}|{:?}",
            got.as_ref().map(|got| got.get_ref().rows.len())
        );
        assert_eq!(
            got.ok().map(|got| got.into_inner().rows.len()),
            rows,
            "{sql}"
        );
    }
    let (http, _) = server.rest_client().expect("rest client");
    for (sql, rows) in [
        (
            "SELECT k FROM a ORDER BY k FETCH FIRST 2 ROWS ONLY",
            Some(2),
        ),
        (
            "SELECT k, count(*) AS n FROM a GROUP BY k HAVING n > 1",
            None,
        ),
    ] {
        let call = json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": { "name": "search", "arguments": { "collection_id": "a", "query": sql } }
        });
        let answer = http
            .post(format!("http://127.0.0.1:{mcp}/mcp"))
            .json(&call)
            .send()
            .await
            .expect("MCP");
        let answer: Value = answer.json().await.expect("JSON");
        println!("MCP|{sql}|{answer}");
        let text = answer["result"]["content"][0]["text"].as_str();
        let found = text.map(|text| serde_json::from_str::<Value>(text).expect("JSON"));
        assert_eq!(
            found
                .as_ref()
                .and_then(|found| found["total_count"].as_u64()),
            rows,
            "{sql}: {answer}"
        );
        assert_eq!(answer["error"].is_null(), rows.is_some(), "{sql}: {answer}");
    }
}
