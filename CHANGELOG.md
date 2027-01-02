# Changelog

All notable changes to ProximaDB will be documented in this file.

## [Unreleased]

**Fixed (a server killed during a write did not start again):** on a local disk a batch file of
the write-ahead log was created under its name before its bytes were written. A server killed in
between left a cut file, and every later start stopped on it until an operator moved it. The file
is now written and synced under a temporary name and appears whole; a start removes what a killed
write left. A file cut by an earlier version is still moved by the operator
(docs/04-operations/unreadable-wal.md).

**Fixed (two servers, one log manifest):** the sample configuration kept the manifest of the WAL
files at a fixed path in `/tmp`, so two servers started from it shared one, and a server could
follow entries that named the other's files. The line is gone, and each data directory now keeps
its manifest in a folder of its own below the configured location, named by an id it makes beside
its system catalog. A manifest segment that could not be synced is no longer reported as written
(TD-WAL-8).

**Fixed (background embedding):** after the background embedding writer replaced a row that was not yet flushed, a read
by id and an SQL point lookup still answered the old row, and an SQL `UPDATE` of it wrote the old row back over the new
one. The writer now writes through the unified log, as an upsert, as every other record write does. On the HELIX engine,
where it went into the log already, it was refused a row whose id was held; it now replaces it.

**Breaking:** the writer's direct segment path is removed, with `ingest_sorted_segment` of the storage engine trait. Its
batches now pass the checks of a record write (ids, dimension, write-buffer limit), and are in the log before they are in
a segment. What the write would refuse for an id is answered 400 where the batch is admitted.

**Changed (background embedding failures):** no queued message stops the writer or the server any more. A lost,
unreadable or unrenewable queue lease, and a failed poll or subscribe, still end it. A write refused
for the write buffer, the write lane, the collection's lease or a log error is tried again until it is taken. An embedding
provider that does not answer, or answers a 5xx, 408, 425 or 429, is tried for about ten minutes (no server
configuration reaches a customer's own endpoint today: start-up selects BGE routes only). A message that cannot
be written (the collection is gone, the endpoint refuses it, or five tries fail) goes to the queue topic
`dlq.embed-ingest`, with the reason in its header, an error line and the counter
`proximadb_embed_ingest_set_aside_total`. Limits:

* **A message set aside is kept, and nothing plays it back.** No command or endpoint reads the topic today; the messages
  are in the segment files under `<queue root>/dlq.embed-ingest/`. The topic is kept on disk only, so it has no bound.
* **One waiting message holds back every tenant's embedding** (`proximadb_embed_ingest_waits_total` counts the waits,
  TD-EMBEDQ-1).
* The `embed-ingest` topic takes about 3,900 messages per partition in one server process; past that, admission answers
  429 until a restart, whether or not the earlier ones were written.
* A row takes the time of the writer's write, not of the request: a write or delete of the same id made after the 202 and
  before that write is overwritten, also when a message is delivered again.

**Fixed (fp16 and other non-fp32 embeddings):** a write of an fp16 embedding was refused unless
`PROXIMADB_EMBED_PRECISION_SCHEMA_V2` was set, and with it set a server with unflushed writes, fp32 ones too, did not
start again. The flag is gone: the log takes the v2 record form for a batch that holds another precision than fp32.
A server from before this change cannot read unflushed fp16 batches: flush before going back to one. The embedded
library's `save_delta` takes such rows, and `load_delta` reads what `save_delta` writes.

**Fixed (memory at start):** every server and every embedded database allocated 1.7 GB for a queue of logs and metrics that
nothing filled. The queue is gone, and with it the public `RingBuffer`, `BufferedEvent` and `IngestionStats` of
`proximadb-observability-engine`. Logs and metrics were never written through it.

**Fixed (writes beside `ALTER TABLE`):** a record written over REST, gRPC or Arrow Flight while an `ALTER TABLE` added a
column, or purged a dropped one, could be acknowledged and then overwritten with the older row. Such a write now waits for
the statement. It waits as long as the statement takes to rewrite the rows, and the statement waits, with no bound, for
the writes under way before it starts, while SQL writes of the table wait for it. This holds within one server process
(TD-ALTERFILL-1).

**Fixed (dropping a collection):** a drop left the collection's unflushed rows in memory and its
log on disk. It now removes both, trying once; a removal that fails is a warning in the server's
log and the drop still succeeds. `DROP SCHEMA ... CASCADE` does not do this yet. The flush driver reports rows
it cannot place once, not on every tick. Logs that drops under older releases left behind stay on
disk: a start does not read them and no row of them is served. To remove one, delete the folder
`<base>/<collection id>/wal` (by default `<data dir>/wal/<collection id>/wal`) when no collection has that id
(TD-FLUSH-8).

**Fixed (embedded library):** a trace span keeps the `service` it was written with, and `query_traces(service=...)` finds it.
Before, the service was dropped on the way in. Spans written by an older version stay without one. The service is stored
as the attribute `service.name`, so a span written with one now has that attribute in answers, and a `service.name` of its
own gives way to it.

**Fixed (graph updates):** while a node or an edge was being updated, a read of it by id could
find nothing: the engine took the old one out and put the new one in as two steps. An update now
replaces it in one step, so a read finds it as it was or as it is. Seen on the graph engine
directly; it was not run over REST or gRPC, and no write was lost. An update of an edge that
keeps both its ends no longer rebuilds the adjacency, and is counted as an update, not as a
created edge.

**Changed (embedded library):** `restore_checkpoint` is refused with an error. It answered success but did not go back: later
rows stayed visible, and their log entries were marked as rolled back. **Rows that were acknowledged and not yet flushed to
segments could then be missing after the next open.** If a program called it, compare its rows before you rely on them; a
folder where the old call ran can still lose such rows when this version opens it. A checkpoint holds no copy of the rows
(TD-EMB-9).

**Known limit (graphs with checkpoints on):** a checkpoint of a graph writes a snapshot and then
deletes the log before it. If that snapshot is missing at the next start, the server starts with what is
left of the log: the graph has its writes since the last checkpoint, not the ones before, and nothing tells
the two apart. [What to do when a WAL file cannot be read](docs/04-operations/unreadable-wal.md#a-graphs-snapshot)
says not to move or delete a snapshot. Checkpoints are on with `PROXIMADB_GRAPH_CANONICAL_REPLAY_SCOPE`, which the
Python package sets for a server it starts (TD-WAL-7).

**Fixed (embedded library):** two databases that one process has open at the same time keep their
rows apart. Before, what the first acknowledged after the second was opened was in the second's
folder at the next start: the catalog, the log managers, the write buffer and the manifest of the
log files were kept for the whole process, and every open replaced them. Each database has its own
now (TD-EMB-4, TD-EMB-5).
`close()` also waits for a flush that the size trigger started. If one is still running after 90 s, the
database stays open and keeps its folder: `close()` returns the collections still flushing (the Python
package raises them) and can be called again. By reading, the engines
that flush are still shared by the process and are given no database's catalog (TD-EMB-8).

**Changed for callers (graph and vector fusion):** a vector or document record whose id is the plain node id (`n1`) and
that node are one result. They were two, with one source each: `n1` and `graph/<graph>/node/n1`. Now only
`graph/<graph>/node/n1` comes back (`graph/<tenant>/<graph>/node/n1` for a named tenant). **That is not the id of the
record**: to get or delete it, use the part after `/node/`. A delete of one vector with the long id reports success and
leaves the record. Stored data and its ids do not change. The join takes the same id to mean the same thing, so use ids
that are no node id for records that are something else. It holds for nodes that the traversal reached, at the `nodes`
and `both` grain; other ids come back as they are.

**Known limit:** on an S3-compatible store that does not enforce conditional writes, such
as Garage v1.1.0, let only one server write to a table. See the supported surface.

**Breaking (WAL on disk, pgwire transactions):** a pgwire transaction, explicit or implicit,
that holds more than one operation writes one WAL group frame, even with
`[oltp] atomic_commit = false`. So does any one write of several rows to a SQL table, over
REST and gRPC too. A binary from before group frames (v0.4.1 and older) cannot read that WAL.
Rolling back across this change is unsupported: before upgrading, keep a copy of the data
directory if you may need the older binary. There is no switch that turns it off.

**Fixed (filters on `id` and `oid`):** a REST search or scan with a filter on one of them answered
200 with no row, on SST, NOVA and HELIX, before and after a flush. A filter now reads them as it
reads a property. Where a property has the same name, the filter reads the property
(TD-FILT-ID-1); with the in-memory index on, that is a change for a property named `id`, over
which the index held the record's id. A filter on `tenant_id` has its own rule, below.

**Fixed (a filter on `tenant_id`):** a REST search or scan with a filter on it answered 200 with
no row where SQL gave the rows. Where no property has the name, the filter now reads the tenant
that owns the collection, as SQL does, on rows already on disk too; nothing stored changes. The
tenant a row itself carries is no longer read by a filter. A collection whose record names no one
owner has no tenant to match. Row policies read a row's properties only, as before (TD-FILT-ID-3).

**Fixed (SST):** columns declared `integer`, `date` or `timestamp` whose values the chosen encoding
cannot hold are stored raw, so the flush succeeds. An encoding of integers is used only when
its result reads back equal.

**Fixed (filtered vector search, SST):** a search with a filter could leave out rows that
match, once they were in a file. It happened with columns declared as numbers, dates, times or
`boolean` in three cases: the column held numbers of both kinds, whole and with a fraction (7 in
a `float` column, because JavaScript writes 7.0 as `7`), or text; an integer column had 0 as its first
value in a block and only positive or only negative numbers after it; or the filter was `=` with a
number that differs from the row's in the last digits (0.1 + 0.2 for 0.3). It also happened with
a `text` or `uuid` column that held both plain text and typed values, such as UUIDs or JSON
strings. Scans were right.

**Fixed (SST):** the smallest 64-bit integer (-9223372036854775808) in a column declared `integer`
became NULL when its row was written to a file.

**Fixed (embedded library):** vectors that `insert` had acknowledged and that were not flushed
were not there when the directory was opened again. An open for writing applies them now, with
the updates and deletes in the log, before it accepts a write. The Python `close()` flushes, so
it happened after a kill, and in Rust also after `close()` or a drop. A read-only open or a
follower does not apply the log; it logs a warning, and `unapplied_collections()` names the
collections. A log file that cannot be read stops the open with an error that names it, as it
stops the server.

**Fixed (embedded library):** `ALTER TABLE … ADD COLUMN` with a `DEFAULT` answered success and
left the rows that were there `NULL`, and a `UNIQUE` added with it was not checked against them.
The rows are filled and checked now, as over the PostgreSQL protocol: a `UNIQUE` that they would
break is refused and adds no column.

**Fixed (SQL `UPDATE` and `DELETE` beside an `ALTER TABLE`):** one that waited for an
`ALTER TABLE` went on with the table definition it had read before waiting: an `UPDATE` wrote its
row back without the added column, so the value that the `ALTER TABLE` had given it was lost, and
a `DELETE` that named the added column was refused. `INSERT`, `UPDATE` and `DELETE` read the
definition once they hold the table's lock.

**Fixed (damaged segments):** a compaction merged a segment that had a damaged row block
without the rows of that block, and then deleted it. A read of such a segment left those rows
out too, and could give a row the vector of another. Both are errors now that name the block,
and the compaction keeps every input. A wrong byte in the stored vectors, a header or the
footer is still not noticed (TD-SEGSUM-1), and there is no command yet that reads the rest of
a damaged segment (TD-SEGREPAIR-1).

**Breaking (schemas and table names):** a schema now lies below its tenant, the default tenant's
`public` included, so no name of one tenant is the key of another's table. The data format is 8: a
data directory written by an earlier development build is refused at the start, and nothing in it is
changed. Export the data with the build that wrote it, then start with an empty directory and load it
again.

**Fixed (pgwire, schemas and table names):** tables of one name in several schemas are several
tables, in every statement. `CREATE SCHEMA` and `DROP SCHEMA` answer as PostgreSQL 19 does,
`CASCADE` drops each table as `DROP TABLE` does, `ALTER TABLE ... RENAME TO` renames, and a name
in quotes is exact. A relation is found in the catalog or the document store, never by what its
name begins with: a `SELECT` of a `graph_` or `doc_` name that neither knows answers `42P01`
(for `log_` and `metric_` names, see below). `DROP TABLE a, b` is still refused (`0A000`). What still differs from PostgreSQL,
including that a name keeps the case it was created with, is listed in TD-PGSCHEMA-1. A statement
over two published tables whose names differ only in case answers, but for a few forms (`0A000`,
TD-OLAP-18).

**Fixed (pgwire, `TRUNCATE`):** a table name in quotes lost them before it was read, so
`TRUNCATE "a,b"` emptied the tables `a` and `b`, and `TRUNCATE "Shop.solo"` the table `solo` of
the schema `Shop`. `TRUNCATE` is now refused on a pod that does not hold the table's writes.

**Changed (pgwire, `log_<ns>` and `metric_<ns>`):** when no table or document collection has the
name, a `SELECT` of it reads the log or metric namespace `<ns>` of the session's own tenant; it
answers `42P01` when that tenant has no such namespace. A table of such a name is that table.

**Fixed (SQL over pgwire and REST, column references):** a reference means one column of one
table. `SELECT t.id.nosuch FROM t` answered `id` under the name `nosuch` over REST. A qualified sort
key sorted by the output column of that name, whatever it was; it is refused when the column it
names is not selected. A name that two columns of a subquery share answered the first; it is
ambiguous. `RETURNING` with a wrong qualifier wrote the row; it is refused before. A `RETURNING`
expression (`id + 1`) is refused on every surface; over REST SQL and gRPC it wrote the row and
answered no rows. A table written with its
schema is exposed by its last part, so `SELECT t.id FROM public.t` answers. Over a table made with
`USING DOCUMENT`, an unknown qualifier answers `42P01`, as PostgreSQL 19 does; it answered `42703`.

**Fixed (SQL `SELECT`):** statements that answered wrong rows now answer as PostgreSQL does or are refused. `FETCH FIRST
n ROWS ONLY` was ignored; it is read as `LIMIT` is. The column names of an alias, as in `FROM t AS x(a, b)`, were
ignored. Over a table made with `USING DOCUMENT` both are refused with `0A000`. `SELECT *` over a comma-separated `FROM`
could list the tables in another order than written. In a subquery, an alias that hides the outer table's name could
read the outer table. `EXISTS` with an aggregate and no `GROUP BY` in its list left rows out, and a column that does not
exist was accepted there. An alias in quotes, as in `FROM t AS "A"`, could be read as the table `a`. `HAVING` over a
correlated subquery could compare with the wrong column. `HAVING n`, where `n` is a column of the table and an alias of
the select list as well, read the alias. Over native tables, a call of a function that the registry does not know, such
as `bit_or(n)`, answered as if it were right when no row reached it; it now fails as it does over rows.

**Breaking (SQL `SELECT`, clauses that were ignored):** these statements answered as if the clause were absent, at least
on some surfaces, and are now refused, in a `WITH` query, a subquery and a side of a `UNION` too. With `0A000`: `FOR UPDATE` and `FOR
SHARE` (ORMs write them, for example Django's `select_for_update()`; no row was ever locked), `TABLESAMPLE`, `FETCH FIRST
… WITH TIES` and `PERCENT`, `SELECT INTO`, a table version, `count(t.*)` of the optional side of an outer join, which
counted rows that `t` has no part in, and `count(DISTINCT t.*)`, which counted equal rows more than once. Over Parquet
tables, `count(t.*)` beside an outer join is refused for either side whenever the statement goes to the engine's own
planner, for example with `WITH`, a join in parentheses or a window function; that takes away right answers for
the side that always has a row. With `42601`, as PostgreSQL has no such syntax: `SELECT
TOP n`, `QUALIFY`, `GROUP BY … WITH ROLLUP` (`GROUP BY ROLLUP (…)` is read), `UNION … BY NAME`, and a `JOIN` without `ON`
or `USING`. A selected column that is neither grouped nor in an aggregate is refused with `42803`.
Over native tables, a correlated `EXISTS` is refused when its select list has an item that the lowering has no
expression for, for example a call of a function that the registry does not know (`now()`, `md5(…)`), a window function
or a subquery without `FROM`: the item may be an aggregate, which changes the answer. `EXISTS (SELECT 1 …)` says the
same. Over native tables, a call of a function that the registry does not have (`now()`, `md5(…)`) is refused even where
no row or branch would evaluate it, as in a `CASE` arm that no row reaches. `SELECT "Users".id FROM Users` was answered
and is refused, as PostgreSQL does: a qualifier in quotes names only a table of that spelling. A prepared `SELECT` with
an aggregate over a table whose alias renames its columns has no column types yet and fails in drivers that ask for
them.

**Fixed (SQL, `JOIN … USING` and `NATURAL JOIN`):** over Parquet tables an outer join of these forms answered wrong
rows: the merged column came from the wrong side, so it was `NULL` for a row that only the other side has, and `SELECT *`
listed the columns in another order than PostgreSQL. The merged column is now the left side's value for an inner or left
join, the right side's for a right join and the first that is not `NULL` for a full join, and it is listed first. Native
tables refused both forms and now answer them.

**Breaking (SQL, `USING` and `NATURAL` over Parquet tables):** a statement that the shared lowering does not read goes to
the engine's own planner, and there every join of these forms is refused with `0A000`. Examples are `ORDER BY` a column
that is not selected, a merge of two types other than integers, a table function such as `vector_search`, `LATERAL`, and
such a join inside an expression subquery. Some of them were answered rightly before. Write the condition with `ON`. A subquery in `FROM` without an
alias is refused there inside an expression subquery or a `LATERAL` one.

**Known limit (`GROUP BY` beside a merged column):** two forms that PostgreSQL answers are refused with `42803`:
`SELECT id … a FULL JOIN b USING (id) GROUP BY a.id, b.id`, and `SELECT id … a LEFT JOIN g USING (id) GROUP BY a.id` where
`a.id` is the narrower of two integer types. Group by `id`.

**Known limit (`NATURAL JOIN`):** it is refused with `0A000` where the two sides have a column name in different cases, as
in `(SELECT id, K FROM a) x NATURAL JOIN b`, or share a name with a
capital letter that a subquery or an alias's column list gives.

**Known limit (prepared statements):** one with a join still has no column types, so drivers that ask for them fail.

**Known limit (`GROUP BY` a primary key):** PostgreSQL then accepts the table's other columns in the select list and in
`HAVING`; ProximaDB refuses them with `42803`. Name them in `GROUP BY` (TD-SQLGROUP-1).

**Fixed (pgwire, tables made with `USING DOCUMENT`):** a `SELECT` of such a table reached the
document reader only when its text had a JSON path. `SELECT * FROM notes` and
`SELECT * FROM notes WHERE id = 'a'` answered `42P01`, "Table 'notes' does not exist". They are
routed by the table's kind now. A SQL table of the same name keeps its own answer, and a name no
store knows still answers `42P01`.

A SQL table whose name starts with `doc_`, or a statement on a SQL table with `$.` inside a text,
was sent to the document reader and answered an empty result. The SQL table's reader answers it
now.

Over the extended protocol, `Describe` of such a statement answers no column, so a driver that
asks `Describe` before `Execute` fails when rows come (tokio-postgres, JDBC). `Describe` answers
the statement's columns now.

The `WHERE` of the statements that did reach the reader was read off the text, and most clauses
gave wrong rows. `IN`, `BETWEEN` and an arrow (`->`, `->>`) left every document; `OR`, `LIKE`, a
lower-case `and`, a line break, `ORDER BY` and `OFFSET` left none; `NOT`, a function, a column of
the table and a comparison written the other way round were dropped; a text in quotes that
contained `AND` was cut in two. At most 100 rows came back unless the statement had its own
`LIMIT`, and a failed query answered an empty result. The statement is read as a tree now: the
`WHERE` is evaluated like any table's, `$.a.b` is a value of its own kind, and a statement
PostgreSQL refuses answers its code; a statement the reader does not evaluate is refused with
`0A000`.

The list after `SELECT` was not read: every statement answered `id`, `document` and `version`, and
`count(*)` or `max($.n)` in a statement with a JSON path answered document rows as a success. The
list now takes `*`, `id`, `document`, `version`, and a path or an arrow over the document (`$.a`,
`->`, `->>`), each with an alias. **Everything else in the list answers `0A000`: aggregates such as
`count(*)`, other functions, operators and constants.** The reader also refuses joins, `DISTINCT`,
`GROUP BY`, `HAVING`, windows, set operations, `WITH`, `TABLESAMPLE` and locking clauses
(TD-PGDOC-1). A document table whose name starts with `doc_` is now read under that
name: before, the prefix was cut off, so `doc_things` read `things`. The two are told apart on both
protocols.

**Fixed (filters of the embedded library and of `DOCUMENT_QUERY`):** a vector search with
`search_mode` "approximate" or "adaptive" ignored the filter and returned rows that do not
match; the default mode, exact, applied it, except that of two conditions on one field only
the last counted. A filter part that could not be read was ignored in the embedded library.
Vector search, `query_documents` and `DOCUMENT_QUERY` now read a filter in one way:

- What is not supported is an error that names it, such as `$.kind IS NULL`, `OR`, `NOT`,
  parentheses, or a range in a vector search (TD-EMBFILTER-1). The SQL route of REST answers
  400 for it, not 500.
- An operator inside quotes is text. In `DOCUMENT_QUERY`, `$.t = 'a <> b'` returned every
  document, and `==`, `NOT` and parentheses returned none.
- A quote inside a quoted value is written twice (`'it''s'`), and a value with a blank or a
  sign such as `(` or `=` needs quotes.
- In a vector search, `year = 2026` compares with a number and `year = '2026'` with text;
  before, both compared with text. The Python client writes each value with its own type.
- `x = null` in a UQL document query is an error; it compared with the text `null`.
- UQL refuses with 400 what it does not apply (TD-UQLFILTER-1). A condition beside
  `VECTOR_SIMILAR`, `JOIN`, `ORDER BY`, `OFFSET` and `FUSION` were dropped, `OR` before
  `AND` was read as `AND`, and `LIKE` found nothing. The threshold of `VECTOR_SIMILAR`
  is applied now, as the lowest score of a hit. A number such as `1.2.3`, a quote that
  is not closed, text after `;`, `EXPLAIN`, a threshold given as `?` and a name in place
  of a value are errors; they were read as something else or dropped. In a text, `''`
  and `\'` are a quote and `\\` is one backslash. To filter a vector search, use the
  search route of REST or SQL over pgwire.
- **The outer `WHERE` of a federated query** (`SELECT ... FROM DOCUMENT_QUERY(...)`,
  `VECTOR_SEARCH(...)`, `LOGS(...)` and the others) was ignored unless it was one plain
  comparison, and every row came back. Conditions joined with `AND` are applied now.
  `OR`, `IN`, `BETWEEN`, `NOT` and parentheses are errors (TD-FEDWHERE-1). `LIMIT` and
  `OFFSET` without a whole number are errors. `FETCH FIRST n ROWS ONLY` and an `OFFSET`
  without a `LIMIT` are applied; both were ignored.
  A column of the wrong name answers 400, not 500. So does one that more than one column
  may mean, over a join also as `v.id` and `right_score`; the filter took the first.
- A `LATERAL` join whose select list leaves out a column of the inner source no longer
  panics when more than one outer row has a match.
- **A join of a federated query returned wrong rows with a 200.** Without `LATERAL` the
  sources were always joined by `id`: another condition in `ON`, `LEFT` and a comma were
  ignored, and so were the clauses of a subquery or a `WITH`. These are answered with 400
  now. `FROM` takes tables and source functions, joined by `JOIN ... ON a.id = b.id`, or,
  with `LATERAL`, by a comma, `CROSS JOIN` or `JOIN ... ON true`. Clauses such as
  `DISTINCT ON`, `QUALIFY`, `WINDOW` and `FOR UPDATE` were ignored too and are errors.
- **`WHERE embedding <-> '[...]' < 0.5` over REST and MCP** returned the ten nearest rows,
  whatever the distance said. It is answered with 400; filter the score of `VECTOR_SEARCH`.
- **A federated join** could give a graph's column `a.id` the value of another source's `id`, seen with three sources.
- **A federated query over a document collection with more than 10,000 documents** returned 10,000 of them, and
  `COUNT(*)` said 10,000, both with a success. The document source is read to the end of what the statement needs.
- **A document query or aggregate over a collection that is also a vector collection with more than 100,000 records**
  returned fewer rows behind a success. Both read the whole collection now; what that holds in memory is written in
  TD-DOC-CONV-2.
- **A document batch that ran out of time was stored in part**: seen once, in a debug build, with 2,000 documents
  sent and 1,950 stored after a 408. Not changed; TD-DOCBATCH-1.
- **Preparing a statement only parses it.** It was planned as a federated query too, whatever
  ran it later, so ordinary SQL with `HAVING` or `UNION` could not be prepared.
- In the `WHERE`, a value stands in single quotes and a field with a sign in its name in
  double quotes: `"my-field" = 'x'`. `LIKE` knows `_` and a `%` inside the pattern.
- `WHERE id = '...'` over `DOCUMENT_QUERY` found nothing.
- `<`, `<=`, `>` and `>=` with text is an error in a document filter; it never matched.
- A field such as `größe` or `a:b` is found by its name; `!=` on it matched every document.

**Fixed (NULL in JSON columns, SQL):** `NULL` written to a JSON or JSONB column was stored
as the JSON value `null`, so `IS NULL` did not find the row and `DELETE … WHERE j IS NOT
NULL` removed it. It is NULL now. Rows written before keep the JSON `null`; `UPDATE … SET j
= NULL` repairs one, or a value if the column is `NOT NULL` (TD-JSONNULL-1). `INSERT …
SELECT` of such an old value into a TEXT column stores the text `null`. A NULL that
`INSERT`, `UPDATE`, an upsert, `INSERT … SELECT` or `COPY` would store in a `NOT NULL`
column is refused with 23502. A NULL in `UPDATE … SET` or `DO UPDATE SET` that no row takes
is not (`… ON CONFLICT … DO UPDATE SET c = NULL` without a conflict). Not covered: `ON
DELETE SET NULL`, and the keyword `DEFAULT` for a column that has no default.

**Changed (a WAL file that cannot be read):** the server still does not start, but the error
now names every such file, not only the first of each collection, with its collection, tenant
and cause, on stderr and in the log. Nothing of these collections is changed by such a start.
What to do is in `docs/04-operations/unreadable-wal.md` (TD-WAL-7, still open: one damaged
file stops every tenant).

**Fixed (graphs, documents, logs and metrics after a log that could not be read):** the server
started without what it could not read, and only logged a warning. A graph was then empty; the
stores of documents and of logs and metrics wrote nothing to disk any more. When graph
checkpoints were on, as in a server that the Python package starts on an embedded directory,
the next checkpoint could delete the older part of such a graph's log for good. The server, and
the embedded library for graphs, do not start now, and name the graph or the log. A last entry
that a crash cut off is still left out, and the start succeeds.

**Changed (embedded library):** it does not open when the WAL manifest cannot be read. It opened
without the manifest and only logged a warning.

**Fixed (log entries with fields):** a log entry whose `fields` hold values is read back from the
log like one without.

**Changed (durability of graphs, time series, logs, metrics and traces):** when such a write has
answered success, it is in the log on disk, or in the object store, as a document is.
This holds for updates and deletes, for every API, and for every `sync_mode`: that setting is for
the vector log only. A request is one flush, so send many rows in one request, with two exceptions: a REST
request that writes many documents is one flush for each of them, and deleting a node with its edges is
one flush for each (TD-WAL-9). Writers that arrive while a flush runs share the next one (TD-WAL-9). On an
object store a segment of this log is at most 1 MiB, or one request.
**Changed (cost of a single small write):** a log entry, a metric sample, a trace span, a time
series point, a graph node or a graph edge that is sent on its own now waits for one disk sync
before it is answered: on a local SSD about 6 ms instead of a fraction of a millisecond (measured on a
loaded machine in a debug build), so a server process takes about 170 such single writes a second where it
took thousands. Send many rows in one
request: a request is one sync, and 1,000 log entries in one request take about 23 ms. Senders
that come at the same time share a sync: see the next entry.

* A write that the log does not take is answered with an error, never as success, and the running
  server does not apply it. An error does not say that nothing was written: when bytes of it
  reached the disk or the object store before the failure, a later start can read them, all or a
  part of the request, and of the writes that shared one flush some and not others. For logs, metrics and
  traces that is an error for the whole request, no longer a count in `failed`.
* A namespace for logs and metrics is there after a restart: writes to it go on, and creating it
  again is refused.
* The query telemetry in the namespace `_proximadb_query` is in memory only.
* REST writes the server's own store of logs and metrics. It had a store of its own, always in the
  local data directory under `observability/`; nothing reads what a server before this change wrote there.
  So SQL's `LOGS` function and the AQL log source read what REST wrote for the same tenant: an owner
  reads its own line. TD-OBSSTORE-1 is resolved; TD-OBSSTORE-2 has what stays open.
* A write that sits behind its namespace's delete in the log is left out at a start, with a line in the
  log that names the namespace: it was never answered. A write to a namespace the log never made still
  stops the start.
* A graph node that holds a value of a declared unique constraint can be deleted: the request never
  returned before.

**Changed (writers that arrive during a flush share it):** writers of one graph, writers of
documents, and all writers of logs, metrics and traces, share a flush of the log. (A new document
of a collection on the canonical-vector route is written to the vector log, not to the document
log.) A flush whose writes are all of one tenant is counted on that tenant; one that carries writes of
more than one tenant, or a write of no tenant, is counted on the operator's line
(`shared_wal_flush`). A write that
arrives while a flush runs goes into the next one, together with every write that arrives until
then: one disk sync, or one PUT on an object store, for all of them. Each write is answered only
when the flush that carries it has succeeded, and a flush that fails is an error for every write in
it, at once. A write waits for the flush that is running and then for its own; a truncation of the
log that came before it, and requests larger than a segment of the log that go with or before it,
are more writes to wait for. The writes of one flush are answered in the order of the log, and the
graph engine, the store of logs, metrics and traces and the document service change their memory in
that order: two writes to one node or one document that share a flush end the same way before a
restart and after it. (What the graph service does outside the engine, the canonical copy and the
unique constraints, is not ordered by the log, before this change and now.) A request that is given
up after its write began (the client went away, a timeout) is still carried out: it fails no other
write, and what it wrote is there to read, although nobody got its answer. A store runs at most
1,024 writes at a time; a write beyond that waits before it begins.
With 64 senders at once, about 3,100 log entries a second where one flush a request gave
150, and with 4 about 290 where 150; one sender alone is unchanged, about 175 a second (a
developer Mac, debug build; the method and the other rows are in TD-WAL-9). Time series points do not share a flush yet: a tenant's time series
still takes one write at a time. The log of logs and metrics is never shortened (TD-WAL-9,
TD-OBSSTORE-3).

**Fixed (full disk):** after a write to the log of graphs, or of logs and metrics, that failed part
way, the log goes on in a new file, so no entry follows a cut-off one. An entry that is in two files,
as a server before this change wrote it after a failed flush, is applied once.

**Fixed (vector search, SST with `dot_product`):** a search could leave out the best row. Rows
in files had another score formula than rows in memory, so a flushed row could come before a
better one that was not flushed, also with normalized vectors. Inner products of 1 and more all
had the score 1.0 in files. Both now use `0.5 + 0.5 * x / (1 + |x|)`, as the other engines do.
The score of a flushed row changes: an inner product of 1 has 0.75, not 1.0. Check a
threshold that you compare with this score, and weights in a hybrid or rank expression that
use it or the distance made from it.

**Fixed (compaction on request):** a request to compact a collection of another engine than
SST, such as NOVA or HELIX, answered that it was done, and did nothing. It is refused now, over REST (HTTP
501), SQL (0A000), gRPC and Arrow Flight (`UNIMPLEMENTED`). A Flight put with
`trigger_compaction` and the action `flush_and_compact` are refused before they write or
flush. `COMPACT TABLE` over REST SQL is a syntax error for every engine, as before.

**Changed (REST, gRPC writes):** an open pgwire transaction holds the tables it has
written until it ends. A REST or gRPC write to one of them waits at most 10 s, then
gets the retryable lock conflict (HTTP 409, gRPC `ABORTED`) and writes nothing.

**Changed (pgwire transactions):** a simple Query message, or the statements between two Syncs,
is one implicit transaction, a lone statement included: an error undoes all of it. A
transaction reads its own writes, its command tags count the rows it touched, and
`RETURNING` returns columns. A transaction holds each table it writes until it ends. A write
that waits for one ends at `lock_timeout` (now 10 s when unset, `55P03`) or
`statement_timeout` (`57014`), and then acts on the rows that transaction left; a write whose
client has gone while it waited is not applied. A transaction that already holds 64 MiB of
staged rows takes no more (`54000`).

**Changed (pgwire session settings):** `RESET` and `DISCARD ALL` reset session parameters (they
did nothing), `SET default_transaction_read_only` takes effect, a `SET` in a transaction
that does not commit is undone, and `SET LOCAL` ends with its transaction. A pool that
sends `DISCARD ALL` must set `proximadb.write.tenant_id` again.

**Changed (write buffer):** the size estimate that triggers flushes, back-pressure and the bulk
write lane counts text, binary and nested property values. It charged 96 bytes for each,
whatever its length, so collections with long text now flush earlier.

**Fixed (server hang, TD-FSCACHE-1):** reads of several files at once through the file
cache could block every worker of the server: it answered nothing more and did not end on
SIGTERM. Seen on one search of a HELIX collection with 28 segments; by reading, SST and
NOVA searches are not exposed. A file cache that reached its metadata limit (409 MiB by default) hung as well.

**Fixed (NOVA reads by id):** a read by id failed when a compaction removed a file while it
ran; it now lists the files again. It also no longer asks the store for the size of every
listed file, only to discard the answers.

**Fixed (missing rows, wrong data):** over pgwire, the rows `INSERT INTO b SELECT *
FROM a` copied were found by key only: a scan or a count of `b` left them out.
They are now rows of `b`. Values go to `b`'s columns by position (it was by name,
and a value whose name `b` lacks was lost) or to the columns the statement lists,
become those columns' types, and `DEFAULT`, `NOT NULL`, `CHECK`, `UNIQUE` and
`FOREIGN KEY` apply. The statement writes all its rows or none, after a crash
too; a large one could stop part way. It waits for a transaction that has written `b`. Rows an earlier
version copied stay hidden and keep their keys taken: `DELETE` them by key and
copy them again (TD-INSSEL-1).

**Changed (pgwire):** `INSERT … SELECT` from anything but `SELECT * FROM one_table`,
with `RETURNING`, or by a caller under a row or column access policy, is refused
with `0A000`; the first said `XX000`, the second
returned no rows. An `INSERT` that leaves a `NOT NULL` column without a default empty is
`23502`, not `XX000`.

**Fixed (rows shared between tables):** two tables of one name in different namespaces of a tenant were one
set of rows: an `INSERT` into `shop.orders` was seen in `blog.orders`, and dropping one emptied the other. A
table with a `VECTOR` column outside the `default` namespace failed, or used the rows of its namesake in `default`. Each table
has its own rows now. A `SELECT` that names two such tables reads each of them; it read the second as the first.
`t` beside `public.t`, where a namespace `public` was created, is
still read as one table there. Tenants never shared rows (TD-ROWKEY-1). An aggregate over a published table outside the
`default` namespace answers; it failed with XX000.

**Breaking (data directories):** a server does not start on a data directory that an earlier version wrote, release 0.7.0 and
the 0.8.0 candidate included, whatever it holds. It says which version wrote it and changes none of its data. Start with an empty
directory and load the data again. `PROXIMADB_WAL_OBJECT_ID_KEY` and
`PROXIMADB_MATERIALIZE_OBJECT_ID_PATHS` are removed.

**Changed (embedded library):** SQL runs as the library's configured tenant, else as the default tenant. A table that was made
in a namespace of its own is not found under its old place.

**Fixed (files left behind):** `DROP TABLE` over pgwire, REST SQL, gRPC and in the embedded
library left the segment files of a table with a `VECTOR` column, or of a collection, on the disk
or in the bucket. It deletes them now, as the collection delete
of REST and gRPC does. `DROP NAMESPACE … CASCADE` still leaves them. Files of tables dropped before stay: delete them by hand. Files of an external
catalog, files that a table only refers to, and a table's published or imported Parquet copy are
kept, also with `PURGE`. pgwire and the embedded
library answer with a warning when files are left; REST SQL and gRPC only log it (TD-CONN-1).

**Changed (`DROP TABLE`):** a quoted name is exact, as in PostgreSQL: `DROP TABLE "Docs"` no longer
drops `docs`. A list of tables is refused with `0A000`; before, only the first one was dropped and
the answer said success. A drop fails, and removes nothing, when the table's catalog entry cannot be
read or the collection was renamed or replaced meanwhile.

**Fixed (catalog errors):** a catalog that cannot say whether a table exists was read as "it does
not exist" when a name is resolved, in the check whether a tenant may see a collection, and for every
error of a Unity, Polaris or Glue catalog. These now report the failure. A request that Polaris
refuses for an expired token is repeated with its body, which was left out (a namespace delete is not repeated).

**Fixed (lost rows):** `INSERT … SELECT` into a table with a `VECTOR` column, or into an
SST, HELIX or NOVA collection, replaced the row that has a copied row's key and answered success. It is now
refused with `23505` and writes nothing, like `INSERT … VALUES`. The 0.8.0 candidate
lost the row in both cases; 0.7.0 refused the copy into a collection. Rows already replaced cannot be
recovered (TD-INSSEL-2).

**Fixed (NOVA on S3, Azure or GCS, lost rows):** a read by id of a flushed row answered 404, and an
`INSERT` of a key that such a row has replaced the row and answered success. The read
finds the row now, and the `INSERT` is refused with `23505`. Observed on an S3 emulator. Rows
already replaced cannot be recovered (TD-OBJSTORE-8).

**Fixed (wrong row changed):** a `DELETE` or `UPDATE` of the row whose `TEXT` primary
key is the empty string changed the row whose key is `unknown`, if there was one,
and never its own.

**Fixed (flush, restart):** rows without a vector, and deletes, are flushed with the
rows beside them. One INSERT with and without a vector blocked every later flush of
its table (TD-FLUSH-9), and one unflushed DELETE on a NOVA table stopped the server
from starting again (TD-NOVA-1). The
in-memory index (AXIS, opt-in) drops the deleted rows of a flush; an IVF index saved
to disk still has them. `remove` works on
its IVF index, and on its HNSW index no longer cuts off the older rows. A search of
an HNSW index during an insert no longer misses the older rows.
**Fixed (NOVA and HELIX, TD-PROPS-1):** a flush keeps every property as it was
written. Before, both lost objects and lists and changed several other kinds, and NOVA
returned numbers and booleans as text. **A vector search on NOVA ignored its filter for
flushed rows** (TD-NOVA-4, also in 0.7.0); it now applies it. With the feature `abac-policy`, not in
the releases, such a search also returned rows that a row policy forbids. NOVA can flush a table with a filterable timestamp.
**Fixed (search before a flush):** a filter on a key inside an object (`p.city`) finds
rows that are not flushed yet, and the hits show their nested objects.
**Breaking (NOVA, HELIX): load the data again.** A NOVA segment written by a
version before 0.8.1 is refused with an error that names the file, and so is a HELIX segment that holds
a JSON value or an object. The lost values are not in those files. Load the data into a new
collection: with such a segment a HELIX collection refuses inserts too, and a NOVA collection
refuses an insert of an id that the segment holds. A tool that reads NOVA's
Parquet files itself finds the properties in `props_msgpack` (MessagePack); the text
column `extra_meta` is gone.
**Changed (`block_format = "ArrowBlock"`, not the default):** a flush of a delete or of
a row without a vector fails with an error that says so (TD-SST-4).
**Changed (NOVA segment format):** the vector column of a new segment allows nulls.
Do not open new ones with an older server: it reads
a row without a vector as a vector of zeros. The same holds for HELIX segments, where
an older server shows a stand-in vector and the property `__proximadb_no_vector`.

**Changed (default):** the SST engine's local disk cache is on when a storage location
is on S3, Azure or Google storage. It lives in `pax-cache` under the data directory and
uses half of the free disk, at most 100 GiB. With a disk cache, a flush or merge now
also stores the segment's quantized vectors there (`cache_on_write`, unset), and queries
no longer add overlapping copies of them; with `cache_on_write` set to `invariant` or
`none` they reach the disk only when a query reads all of a segment's. `cache_local_disk_max_gb = 0` in
`[storage.sst_config]` switches it off. A cache with a configured path and no budget gets the same budget (it
was 100 GiB); other local-only servers are unchanged. The path in `PROXIMADB_CACHE_LOCAL_DISK_PATH` is
now locked by the server like the configured one: if it cannot be created, or another
server holds it, the server does not start (TD-CACHE-9).

**Fixed (dropped data stayed in the bucket):** dropping a collection on S3, Azure or Google
storage answered success and deleted none of its files; release 0.7.0 and the 0.8.0 candidate
do this. A drop over REST now deletes them. Files of collections dropped before stay until you delete the collection's
folder; end its prefix with `/` (`1` also matches `10/...`). TD-OBJSTORE-6.

**Changed (Arrow Flight file export):** a ticket for a Parquet file of a NOVA collection is
refused with `FAILED_PRECONDITION`: the file can hold deleted or replaced rows.
Read the collection with a scan instead. An Arrow file with a batch that cannot be read is
now an error; the export used to leave that batch out.
**Fixed (WAL manifest):** when the server cannot tell whether a manifest segment exists, it
returns an error. It used to take the segment for missing and write over it without its
earlier entries.
**Fixed (local disk, half-written segments):** a flush or a compaction of SST and NOVA gives a finished
segment its name in one step, as HELIX does. It used to write into a file of that name, so a
search at that moment could read half a segment.
**Changed (SST, a segment that cannot be read):** a search that reads it now fails with an error that
names the segment. An approximate search left out its rows and answered success, and hits
whose properties could not be read came back without them. The counter
`proximadb_sst_unreadable_segment_searches_total` counts these failures.

**Fixed (write-ahead log after a failed request):** when the listing of its log folder failed at start, the server took
the log of its graphs, documents or observability data for empty. On an object store the next write then replaced the
log's first segment. The start fails now, and so do a replay and a truncation. The WAL manifest had the same
fault at start. It also wrote over a segment that another writer had just made under the same name (it
rewrote an existing one in place, which two writers could lose), lost the entries of a failed write,
and a clean-up could bring a flushed entry back as unflushed. A segment is written once now, a failed write is tried again,
and a change of status has a file of its own, `manifest_{min}_{max}_{id}.jsonl` (TD-OBJSTORE-8).
A damaged line in the manifest stops the start and is named; it was left out with a warning.
**Fixed (column DEFAULTs, SQL):** a DEFAULT could store a wrong value and answer success: `DEFAULT 'a::b'` stored `'a`, and
`E'a\nb'`, `CHAR 'abc'` or `upper('a')` stored their own source text. Others, such as `now()` on a TIMESTAMP, `CURRENT_DATE`,
`gen_random_uuid()` or `1 + 2`, made every insert fail that leaves the column out. A DEFAULT is now read as the same
text in `VALUES`. Values stored wrongly before stay as they are. `ADD COLUMN … DEFAULT` now gives the rows of the table the value; they read
NULL before. Over REST and gRPC an `ALTER TABLE` that would fill the rows with an added
column's DEFAULT is refused with `0A000` in this release; it works over the PostgreSQL protocol. `now()` is one instant for a statement. A cast of a function's value is applied to
it, in a DEFAULT and in a value that is written: `now()::date`, `now()::text`, `gen_random_uuid()::varchar(8)`; a `TIME` column takes
`now()`. A DEFAULT is read against the type the same `ALTER TABLE` gives the column. A column that one `ALTER TABLE` drops and adds again
is one it adds: the rows get the new DEFAULT. An `ALTER TABLE` with a change the catalog refuses rewrites no row. A `UNIQUE` that an `ALTER TABLE`
adds is checked against the rows before anything is written: two rows with the same value refuse the statement with `23505`, as in PostgreSQL,
and nothing is changed. An upsert reads the table's definition after its lock, as an INSERT does. A cast of a function's value that PostgreSQL
refuses is refused with `42846` (TD-DEFAULT-1, TD-DEFAULT-2).

**Changed (`CREATE TABLE`, `ALTER TABLE`):** a DEFAULT that gives the column no value is refused when it is declared, with the
value's code (`22P02`, `22003`, `42804`) or `0A000`: expressions such as `'a' || 'b'`, `upper('a')` and `current_user` are not supported yet. A table
that has such a DEFAULT refuses an insert that needs it; `SET DEFAULT` or `DROP DEFAULT` repairs it. `UNIQUE` written on a column is
the table's `UNIQUE` constraint over that column, in `CREATE TABLE` and in `ADD COLUMN`: a second row with a value that is there is
refused with `23505`. `CHECK`, `REFERENCES`, `GENERATED` and `COLLATE` written on a column were dropped without a word; they are refused
with `0A000`. `CREATE TABLE IF NOT EXISTS` of a table that is there answers its notice before the column list is read, as in PostgreSQL
(TD-DDL-1).
**Changed (`ALTER TABLE … ADD CONSTRAINT`):** adding a `CHECK` or a `FOREIGN KEY` is refused with `0A000`: it was
accepted and no write read the constraint. A `UNIQUE` that is added is enforced, as before, and the rows that are there must hold it:
otherwise the statement is refused with `23505` and nothing is changed, as in PostgreSQL (TD-DDL-1).

**Changed (REST and gRPC: `DROP TABLE` and `ALTER TABLE`):** the statement waits, as it does over pgwire, for a transaction that
has written the table and is still open. The wait ends after 10 s with the retryable lock conflict (HTTP 409, gRPC `ABORTED`).
Before, the statement ran at once, while such a transaction was open.

## [0.8.0] - 2026-12-26

**Upgrade:** start 0.8.0 with an empty data directory or object-store prefix and
load the data again. Opening a 0.7.0 data directory with 0.8.0 has not been
tested as a whole, and collections on the three removed engines cannot be
opened. Where an entry below says what a change does to data stored before, it
describes that change by itself.

**Also in this release, merged before entries were written here (2026-12-22):**
the VIPER, SWIFT and CEDAR engines are removed; HELIX is Experimental until
TD-HELIX-2 and TD-HELIX-3 are fixed; SQL text is limited to 1 MiB and 32,768
tokens per statement (`54001`); `config/cloud-object-store.toml` needs a mounted
volume for the SQL and document WAL and three new environment variables
(TD-RELWAL-1); the WAL's durability mode can be declared (`durability_mode`);
REST v2 graph impact analysis is scoped to the tenant; a collection name that
is taken answers 409; nineteen Cargo features are removed, `sql_frontend`
among them; building from source needs Rust 1.99. `docs/release-notes/v0.8.0.md` describes them.

**Fixed (a JSON value could keep the server from starting):** the vector WAL could write
a JSON value of a collection's record and not read it back. After a stop before the next
flush the server then exited at every start, for every tenant ("WAL recovery failed").
0.7.0 does this for a REST record with a typed `json` or `jsonb` value
(`{"type": "jsonb", "value": …}`). The value is now written, in every binary file, as
one byte string that is read back as it was; every other kind of value keeps the bytes it
had. The same fix covers the cold graph store, the unified WAL's frames, and the spill
files of a compaction (off by default), which had the same fault. **0.8.0 writes a JSON value in this
new form in every store** (data files, the WALs, the graph's cold store). It reads both
forms; 0.7.0 cannot read files that 0.8.0 wrote. **A 0.7.0 WAL that already holds such a value and was not flushed cannot be
recovered**, by 0.8.0 either: the file does not say what types the value has. One
unreadable WAL file still stops the whole server (TD-WAL-7).

**Fixed (SST search during a compaction, TD-COMPACT-13):** an approximate search
that ran while a compaction removed its input files could return fewer rows, or
none, without an error, and the query cache then repeated that answer. A listing
of a local directory failed as if the directory did not exist when a file went
away under it, and a search left out a segment that was gone. Now the listing
starts over, and a search that could not read a segment because it is gone runs
again on a new listing; after three attempts it fails with an error. When a
compaction could not delete its inputs, a search no longer drops them from an
older listing that lacks their replacement. A lookup by id, which answered an
error in that moment, lists again too. A segment that is still there but cannot
be read, or that the store gives no answer about, is left out as before.

**Fixed (SDK search filters):** the Go, Node and Rust SDKs sent a search filter
under a key the REST search route does not read, so a filtered search returned
unfiltered rows with no error. They now send the route's typed `filters` list,
and read the results' `props`, taking the value out of each typed cell
(`{"type": …, "value": …}`), also inside an array, map or struct value. The
Python SDK does the same for nested values now, and in its async client, which
returned the cells. The Python SDK no longer sends `search_hints`, and
its deprecated v1 client no longer sends `accuracy_threshold` and
`search_params`, on the REST route, which never read them; both warn instead.
**Breaking (REST search):** `POST /api/v2/collections/{collection}/search` refuses
a body key it does not declare with 400 and the key's name; it used to ignore it.
The declared keys are `vector`, `top_k`, `filters`, `nprobe`,
`shortlist_multiplier`, `include_vector`, `include_text` and `debug`. A client
that sends `filter`, `k`, `include_metadata`, `search_mode` or `timeout_ms` has
to drop or rename the key. Any other body the route cannot read (a missing
`vector`, a value of the wrong type, malformed JSON) now also answers 400 with
the JSON error body of the other routes, in place of 422 with plain text.
**Breaking (SDKs):** in Go, Node and Rust a filter the route cannot express is
refused in the client before any request, in place of being dropped: an OR
group (also one combined into an AND with `and_filters` / `andFilters`, which
used to be flattened into an AND), `not_in`, and in Node and Rust also
`exists`, `is_null` and a filter given as an expression string (Node's
`searchVectors` takes a built `Filter` in place of a string). A search sends
only the keys the route reads: the search mode (`exact`, `approximate`,
`adaptive`) sends nothing except `nprobe`, and `include_metadata` and the
timeout setters send nothing; the server ignored all of them before. In Node a
result is `{id, score, metadata, vector}`; the raw `props` key is gone. In Rust
a filter set with `with_filter` and the `filter_*` methods now apply together;
the methods used to replace the other.

**Changed (cost):** on S3 and Azure a flushed segment of up to 8 MiB is uploaded
with one PUT per copy in place of a multipart upload, and the check for a due
compaction reuses the listing the flush already fetched. The first small flush of a
collection on S3 sends five requests at the PUT price instead of ten (TD-METERDIR-1).

**Fixed (S3 and Azure):** a merged segment no longer has to be downloaded and uploaded
again in one request to go live, which failed when that took longer than the request
timeout. S3 copies the object itself, and the server checks the copy before it deletes the
source; other copies go in 8 MiB parts. Storage with encryption
configured is unchanged (TD-COMPACT-11).

**Fixed (local disk cache):** the cache's directories are open to the server's own user
only (Unix); if their mode cannot be set, the cache stays off with a warning. Dropping
a collection also removes the whole-segment and region copies kept for a pinned
collection, including one whose write finishes after the drop (TD-CACHE-9).

**Fixed (local disk cache):** a full cache takes in a new working set (it evicted every
newcomer once all its entries had been read), makes room in batches, and under pressure
no tenant loses entries while it holds less than its fair share (TD-CACHE-12).

**Added (experimental, off by default):** a compacted SST segment can record how
many of its cells a search has to read for a recall target
(`[storage.sst_config.coarse_probe] algorithm = "calibrated"`, `target_recall`),
in place of one rule for all data. It needs
`PROXIMADB_PAX_READ_PROBE_EXPERIMENTAL=1`, and applies to segments compacted
while it is on (TD-RDSTRAT-15).

**Fixed (lost writes):** a write that carried an older time than the row's last
write was accepted and then not returned: a gRPC upsert without `updated_at_ms`
and `timestamp_ms`, or a SQL UPDATE that set a column named `timestamp`. By
reading, also an Arrow Flight record with an old `updated_at_ns`, and a SQL
INSERT with an old `timestamp` after a DELETE. The server now sets the time of
the last write itself (TD-MVCCRES-4).
**Changed:** a write's `updated_at_ms` (gRPC), `updated_at_ns` (Arrow Flight,
embedded) is ignored, so record scans list rows in the order the server wrote
them. The creation time still comes from the client.

**Fixed (wrong search results, SST):** after an UPDATE moved a row's vector and
both copies were flushed, the default search could still return the row at its old
place, until a compaction. The same held for a deleted row, or one that no longer
matched the filter, whose newer copy was flushed with other rows (TD-SST-2).

**Fixed (expired rows returned, SST):** after a compaction of some of a
collection's segments, a row that had expired could be returned again, as its older
copy in a segment that the compaction did not read. Compaction now keeps a marker for
such a row until it reads every segment (TD-MVCCRES-3).

**Fixed (lost updates):** compaction could bring back an older copy of an updated
row, and drop a row that was written again after it expired. It now keeps the
copy with the latest `updated_at_ns`, as reads do (TD-MVCCRES-1). Rows that
compaction already reverted cannot be recovered. A vector added by an update to a
row inserted without one was hidden after a flush, and the next update lost it
(TD-MVCCRES-2).

**Fixed (lost rows and wrong results, SQL on collections):** `props`,
`tenant_id`, `created_at_ns` and `updated_at_ns` of a collection (a table created
through the vector API) read as NULL in SQL. `WHERE props->>'lang' = 'en'` found nothing, and
`DELETE ... WHERE props IS NULL` removed every row. They now have their values
in SELECT, UPDATE and DELETE; `tenant_id` is the collection's owner. `WHERE
embedding IS NULL` matched rows that have a vector, and a metadata field named
`oid` or `embedding` hid the real one; both are fixed. SQL can write `props` as
a JSON object, which replaces the metadata and leaves the declared columns,
the ones given in the collection's schema with their type; a declared column is
set by its name and refused inside `props`. The server sets
the other three. Comparing the whole `props` object can be refused (TD-SQLCOLL-2).

**Breaking (SQL on collections):** a metadata field that has the name of
one of the collection's own columns (`oid`, `embedding`, `tenant_id`,
`created_at_ns`, `updated_at_ns`, `props`) is no longer read under that name.
Check UPDATE and DELETE first: `WHERE tenant_id <> 'x'` now compares the
collection's owner and can match every row. Read the field in a SELECT with
`props->>'tenant_id'`.

**Changed (recall, SST):** compaction ranks the cells of a segment in 64
dimensions, where it used 10 to 14. Searches over compacted text embeddings
find more of the true neighbours at the same number of cells read; on a 384-d
corpus recall@10 went from 0.87 to 0.92. Choosing the cells takes 2 to 2.6 times
as long as it would at the old width, and the clustering step before it is
faster than it was. A collection compacted before gets the new width when a
compaction rewrites most of its rows; small segments keep a narrow one. `ncomp_floor = 0` under
`[storage.sst_config.coarse_probe]` turns this off for models trained from then
on (TD-IVF-3).

**Documentation (security):** ProximaDB does not encrypt its data files or its
WAL, and no setting turns that on. `config/production.toml`, the enterprise
Kubernetes example and several documents said otherwise; they are corrected.
Encrypt every volume and bucket that holds data (TD-ENC-1).

**Changed (security, breaking):** the server no longer starts when security and
audit logging are on and `[security.audit] encryption_enabled = true`. The
setting only encoded sensitive fields as base64, which anyone can read. Set it
to `false` and encrypt the volume that holds the audit log (TD-ENC-1). Fields
that older audit files hold as base64 are their plain text; decode them as such.

**Fixed (configuration):** `[storage.sst_config.coarse_probe]` may name any
subset of its keys. Leaving out `enable_read_probe` or `enable_write_train` was
a start-up error.

**Fixed (lost rows, SQL):** `COPY table FROM STDIN` stores the rows of a SQL
table. It reported success and stored nothing. Text and CSV are read, with a
column list and the usual options, from `psql \copy` and from drivers; a row
that cannot be stored refuses the whole COPY, as in INSERT. BYTEA and TIME
columns cannot be loaded yet. One COPY takes at most 1,000,000 rows and 256 MiB.
COPY into a collection now refuses a row it cannot read, a blank line included,
instead of leaving it out (TD-PGWIRE-COPY-2).

**Fixed (missing results, SST):** with the in-memory index turned on
(`enable_axis_indexes`, off by default), a search after a restart could miss
stored rows once enough new ones had arrived (TD-SEARCH-5).

**Fixed (data loss):** over pgwire, a `DELETE` or `UPDATE` could change rows its
`WHERE` does not match: `d > '2026-01-15'` on a `DATE` column, `f < 1e400`,
`i NOT LIKE NULL OR i LIKE '%'` on an integer column, or a malformed date or
UUID after `<>` changed every row. Dates, times, UUIDs, booleans and numbers now
compare as values, and text the column's type cannot read is refused.
So could a backslash or an `ESCAPE` in `LIKE`, which was ignored, a date
compared with a text column, a float compared with a large integer or a
`NUMERIC`, and a column of another table (`other.id = 1`), which is now `42P01`.
`LIMIT`, `ORDER BY`, `USING` and `FROM` in a `DELETE` or `UPDATE` were ignored, so
`DELETE … LIMIT 1` deleted every match; they are refused, as is a column assigned
twice in one `SET`. A cast inside another cast, a sign before a date or a text,
and a `NaN`, time or interval parameter are read by their type or refused.
`NUMERIC` arithmetic in a `WHERE` has PostgreSQL's digits and scale
(`n <> 1 / 3.0`), and a parameter keeps its declared type under a cast
(`t = $1::text` for a UUID in capitals).

**Fixed (wrong data):** a number below 0.1 written with an exponent (`5e-2`,
`8.1e-5`) was stored as 1 or -1 in an integer column; it is 0. A `REAL` stored in
a `NUMERIC` column has the six digits it is good for, a `DOUBLE PRECISION` 15.
Rows stored before keep their value.

**Fixed (performance):** a cast over float arithmetic was evaluated twice at every
level, so each nested cast doubled the time of a statement.

**Breaking (pgwire SQL):** an unqualified target column in `ON CONFLICT … DO
UPDATE` is refused with `42702`, as in PostgreSQL: write
`SET counter = t.counter + 1`. A `WHERE` the server cannot read is refused with
`0A000` in a `SELECT`, an `UPDATE` and a `DELETE`; the last two said `42601`. `TIME '24:00:00'` is not stored.

**Breaking (gRPC SQL):** `ExecuteQuery` returns a `UUID` column as a `uuid_value`
(16 bytes, declared `UUID`); it was a `text_value`. REST and pgwire still answer
its text, and the Python client turns the value into the same text, with hyphens.

**Fixed (vector search over a table):** the `WHERE` beside `ORDER BY … <->` compared
a literal's text with the column, so a condition on a `DATE`, `NUMERIC` or `UUID`
column found nothing and `<>` found every row. It reads as any other `WHERE` now.
A column that does not exist is refused with `42703`; the search returned no rows.

**Fixed (wrong results):** `max`, `min` and `ORDER BY` over an expression that mixes integer
and float types, as in `max(CASE WHEN ... THEN i ELSE 0 END)` or
`max(GREATEST(i, b))`, followed the order of the rows. They compare the numbers.
A `NUMERIC` column is still ordered by its text there (TD-ROWORDER-1).

**Changed (SQL conditions):** a stored value that the column's type cannot read,
such as an empty text in a UUID column, matches no comparison: `u <> '...'`
no longer finds that row. An aggregate, a join or an upsert reads such a UUID as
NULL. SQL no longer writes such a value, and earlier versions did.

**Fixed (wrong rows):** in an aggregate, a join, `GREATEST`, `LEAST` or the `WHERE` of an
upsert, `NaN` was equal to every number or to none, so an upsert could change a row it
had to leave and a join missed the rows that hold it. It equals a `NaN` and is above
every number, as in PostgreSQL. There, too,
the text of a constant cast to `VARCHAR(n)` is cut to its length now, and a cast to
`CHAR(n)` is refused; over a table that `ALTER TABLE … MATERIALIZE` published neither is
so everywhere, and the length is still ignored for a column (TD-RELCAST-1).

**Fixed (pgwire):** a parameter a client declares as `unknown` (OID 705) takes its type
from the statement, as one it leaves undeclared; the query was refused.

**Fixed (SQL):** `NUMERIC ' 5 '` is the number 5, as `CAST(' 5 ' AS NUMERIC)` is. A write
stored its text, blanks included, in a text column and took `NUMERIC ' x '`, which is
now refused with `22P02`. A cast to `NUMERIC` reads `1_000` and `0x1F`. `CHAR 'abc'`
keeps its text, as in PostgreSQL, where `CAST('abc' AS CHAR)` is one character. A type's
name before anything but a text (`INT 5`) is a syntax error, `42601`.

**Fixed (SQL):** a write of a `timestamp(n)` or a `time(n)` rounds its text to `n` fraction
digits, as PostgreSQL does.

**Breaking (SQL):** `ON CONFLICT DO UPDATE SET` refuses a `CHAR` for a column that is no
text (`42804`), as it does `'5'::text`; `SET i = CHAR '5'` stored 5.

**Fixed (SQL):** `concat` skips a `NULL` argument on every route.

**Fixed (SQL):** a `DELETE` failed with an internal error when another connection
dropped an unrelated table at the same moment.

**Changed (pgwire):** a `UUID` is stored in lower case with hyphens, whatever
spelling was written. Rewrite a row whose UUID key was stored in another
spelling: `=` does not find it. Integer overflow and division by zero answer
`22003` and `22012`.

**Fixed (tenant isolation):** the SQL table functions `DOCUMENT_QUERY`,
`GRAPH_QUERY`, `LOGS`, `METRICS`, `TRACES` and `documents`, the AQL
`observability` source and a gRPC graph query without a `graph_id` now read only
resources of the request's tenant. Name a collection or namespace by its plain
name; a name containing `/` is refused. Named tenants can now read their own
documents and graphs through `DOCUMENT_QUERY` and `GRAPH_QUERY`. Known limit:
logs, metrics and traces written over REST are not yet visible to SQL and AQL
(TD-OBSSTORE-1). Upgrade multi-tenant deployments.

**Fixed (wrong results, HELIX):**

* A search ranks by the metric of the request. HELIX ranked every search by
  cosine, so Euclidean and dot-product results were in the wrong order, exact
  mode included. Scores of those searches change.
* A search with `nprobe` applies its filter to the stored records. HELIX
  ignored the filter there, including one added by an access policy
  (`abac-policy` builds).
* The default mode reads a collection of at most 64 MiB of vectors and 100,000
  records whole, and is exact on it. Such a search is slower than the partial
  read it replaces.
* `nprobe` sets the least number of blocks read. HELIX ignored it and read
  every block. A collection held in one file of 100 blocks or more is now read
  in part, so it answers faster but can miss neighbours. Raise `nprobe` for
  recall.

**Fixed (block order for a dot product):** a HELIX search that reads part of a
file reads the blocks nearest to the query. SST's block reader ranked blocks by
the inner product in the wrong direction, so it chose the farthest ones; both
engines now share the corrected order. SST searches of `.pax` segments do not
use that ranking.

**Fixed (wrong results):** the federated planner no longer reuses a cached plan
for a query that differs in a literal (vector, limit, filter, graph pattern).

**Fixed (missing rows):** SQL reads the rows of a collection created through REST
or the SDK, and writes to the same store. It returned no rows. `UPDATE` changes
the columns it names and keeps the row's vector and other metadata. Rows of a table
with a `VECTOR` column and no JSON column no longer disappear from SQL when they
are flushed. A collection created before this version stays empty to SQL until
its next metadata update (over REST, `PUT /api/v2/collections/{name}/schema`;
over gRPC, any collection update) or until it is recreated. From then on SQL no
longer shows rows it had inserted into it earlier: they are in the other store
and are not carried over (TD-SQLCOLL-1).

**Changed for tables in the vector store** (collections created through REST or
the SDK, and tables with a `VECTOR` column and no JSON column): SQL reads their
rows and never the copy that `ALTER TABLE … MATERIALIZE` publishes, which goes
stale at the next write. Window functions need that copy and stay refused with
`0A000` there. `GET /api/v2/collections/{name}/changes` answers
`unsupported_capability` instead of an empty list. With `[oltp] atomic_commit`,
a transaction that writes to a collection is refused, as it already was for
such tables (TD-SQLCOLL-1).

**Fixed (wrong results, SST collections):** a vector search by cosine or by dot
product could keep the wrong rows for its rerank when the vectors of the collection
share a direction, as text embeddings do. The first stage of the search ranked by
the inner product of two residuals; it now ranks by the metric. On InstructorXL
embeddings of 300,000 arXiv abstracts (768 dimensions, cosine), after a full
compaction, a shortlist of 100 rows keeps 97.2% of the nearest neighbours
where it kept 81.4%, and the engine's default shortlist keeps 97.2%
where it kept 96.5%. A cosine search took 2% to 12% longer at the default shortlist in
our runs. Stored segments are unchanged. Recall is still
lower in a cosine collection whose vectors differ much in length; store unit
vectors there (TD-QTIER-9).

**Fixed:** `ALTER TABLE … MATERIALIZE` failed with an internal error on a table
with a `VECTOR` column. Flushing a table with a `VECTOR` and a JSON column failed
too when the table keeps its rows in Parquet segments.

**Fixed (wrong results):** in a table with two `VECTOR` columns, a row that leaves
one out reads NULL there. It read the other column's vector. It still can after
a `VECTOR` column of the table is dropped or renamed (TD-SQLCOLL-1).

**Fixed:** a full scan fails when a collection's segments cannot be listed; it
returned only the unflushed rows. A scan that loses a segment to a compaction
starts again.

**Fixed (wrong results):** over pgwire, `SELECT id, v <-> '[..]' AS d FROM t ORDER
BY d LIMIT k` returns the nearest rows with their distances. It returned the
collection's name, dimension and row count (TD-PGVEC-1).

**Breaking (pgwire vector search):** a search ordered by `<->`, `<=>` or `<#>`
needs a `LIMIT`; without one it returned 10 rows. A clause it used to ignore
(`WITH`, `DISTINCT`, `GROUP BY`, `FETCH`, `TABLESAMPLE`, `FOR UPDATE` and
others) is refused with SQLSTATE `0A000`.

**Breaking (metrics):** the gauge
`proximadb_embedding_precision_canonical_bytes{collection,precision}` is
replaced by the counter
`proximadb_embedding_ingested_bytes_total{tenant_id,collection,collection_id,precision}`.
Point dashboards at the new name; for bytes at rest use
`stats.storage_size_bytes` of `GET /api/v2/collections/{name}`.

**Fixed:** inserting a record whose `title`, `content`, `description`,
`summary`, `body`, `category` or `tags` text was long and not plain ASCII
could panic the request, and the client got a closed connection. The code that
did it derived two props the client never sent, `proximadb.pseudo_query` and
`proximadb.pseudo_query_source_fields`; it is removed.

**Breaking:**

* New records no longer carry those two props. Records already stored keep
  theirs until they are rewritten.
* `/api/v2/unified/*` answers a vector or document search over a collection
  that does not exist with 404 `collection_not_found`, naming it, instead of
  500. The body is the standard error envelope.
* pgwire reports a query vector of the wrong dimension as SQLSTATE `22000`
  instead of `XX000`; the message is unchanged.

## [0.7.0] - 2026-11-10

Platform and packaging release: macOS Apple Silicon joins the supported
platforms (native arm64 DMG, ad-hoc codesigned — notarization open in
TD-PKG-4), the Linux packages ship their state-directory ownership at build
time (the install-time chown mutation contract is retired; the pre-publish
`rpm -V` gate now requires a clean verify plus direct dir stat-asserts), the
TD-SEAM-14 S2 spill-manifest CAS/witness primitives land (storage-only,
unwired), and graph reads of never-created collections return `NOT_FOUND`
instead of silently provisioning an empty graph (TD-LANECOV-1 — the 5 failing
lane targets are closed and wired into the CI burn-down lane). The Python
SDK's `inserted_ids`/`vector_ids` channel is complete on every transport.
Full notes: `docs/release-notes/v0.7.0.md`.

## [0.6.1] - 2026-11-09

Packaging-integrity release: v0.6.0's release run was blocked by the new
pre-publish RPM/DEB verifiers (they found real defects — that is what they
are for). v0.6.1 carries the fixed verifiers (el8 9-column rpm -V stateline,
per-dir exact-path matching, a real dpkg -V gate, the TD-PKG-1 contract as
a shipped data file, selftest + negative fixtures wired into the release
jobs) and the smoketest ownership/mode assertion. **Note:** PyPI's
`proximadb` 0.6.0 packages were published before the block and are
functional; every other registry publishes 0.6.1 fresh. No server-code
changes in this release beyond what 0.6.0 carried.

## [0.6.1] - 2026-11-09

Packaging-integrity release: v0.6.0's release run was blocked by the new
pre-publish RPM/DEB verifiers (they found real defects — that is what they
are for). v0.6.1 carries the fixed verifiers (el8 9-column rpm -V stateline,
per-dir exact-path matching, a real dpkg -V gate, the TD-PKG-1 contract as
a shipped data file, selftest + negative fixtures wired into the release
jobs) and the smoketest ownership/mode assertion. **Note:** PyPI's
`proximadb` 0.6.0 packages were published before the block and are
functional; every other registry publishes 0.6.1 fresh. No server-code
changes beyond what 0.6.0 carried.

## [0.6.0] - 2026-11-08

Minor release: per-collection survivor-cache attribution — the meter the warm-rate
tier prices from (`proximadb_survivor_cache_collection_reads_total{tenant_stable_id,
collection_id, outcome}`, bounded registry, mutation-verified ratchets) — gRPC v2
billing scopes completed across search AND write handlers (**operator-visible:
gRPC writes now emit KRU/object-store meters and per-tenant consumption records**),
restart cache warming fixed (TD-CACHE-11 — manifests are keyed by stable-id scope
labels and boot now resolves names through the catalog authority), the
object-economy directory sidecar write retired, and configuration-honesty fixes
from the post-merge smoke (the public port binds `[api].unified_port`; the
ADR-069 auto-flush driver keys are `[storage.wal_config] flush_interval_secs`,
armed by default at 300s). Upgrade notes: per-tenant cost dashboards over gRPC
traffic will shift as previously-unmetered writes start emitting; SDK `api_version`
reports 0.6.0.

## [0.5.1] - 2026-10-31

Patch release, one purpose: the **Windows MSI is now a real x64 package**.

### Fixed
- **Windows MSI installs to `C:\Program Files\ProximaDB`** (was `C:\Program Files (x86)\ProximaDB`).
  v0.5.0's MSI was built without `-arch`, so WiX v4 produced an x86 package and
  Windows Installer redirected `ProgramFiles64Folder`; the 64-bit server ran,
  but from the compatibility location, and the package was not truly x64
  (#2317). `release.yml` now builds with `-arch x64` and verifies the install
  path + `--version` on a Windows runner **before** anything can publish, so a
  release dry run catches this class of bug.
- **npm publishes from CI again**: `@anvailabs/proximadb-client` 0.5.0 went out
  through OIDC trusted publishing with signed provenance, after the npm-side
  trusted-publisher entry dropped its `environment` field (that field made npm's
  OIDC exchange return "package not found"). No repo change; noted because
  0.4.1 had to be published by hand.

### Also in this release (merged to develop since v0.5.0)
- Stage-F parallel decode (#2303) and PAX Region E filter columns (#2312,
  writer default-OFF, reader on with a kill-switch).
- Tenant-scoped collection paths (#2311) and the TD-PATH-2 catalog identity
  high-water mark (#2316) — both additive and mixed-read safe.
- jscpd dedup threshold 500 tokens (#2315).

## [0.5.0] - 2026-10-29

Lakehouse-publication release: **211** merged PRs (203 merge commits plus 8
squash or custom-titled merges on the first-parent line; 645 commits) since
`v0.4.1`, counted from origin's `v0.4.1` tag (commit `c4043fb3f`) to `develop`
at `62213e4ca`.

### Upgrade notes (read before deploying)
- **Back up first: rollback to v0.4.x is unsupported.** Back up the
  `data_dir` AND every object-store prefix the deployment writes (the Iceberg
  warehouse, PAX segments, spill): deletion vectors and new PAX footers can live
  outside `data_dir`. Data format 2 is the
  default: canonical-WAL segment rotation, WAL truncation and Layer A spill are
  on (ADR-097 P2). Once the truncator runs, spill segments are the only copy of
  some rows, and v0.4.x binaries do not read sealed WAL segments. The
  `{data_dir}/pgwire/DATA_FORMAT` marker (format 2) makes this and later
  binaries refuse a newer-format directory, but v0.4.x predates the marker and
  cannot check it. To go back, restore the pre-upgrade backup.
- **Incremental MATERIALIZE is ON by default** (`PROXIMADB_MATERIALIZE_INCREMENTAL_DV`).
  After an UPDATE or DELETE, `ALTER TABLE … MATERIALIZE` carries the published
  files, appends the changed rows and hides old row versions with Iceberg v3
  deletion vectors (`dv-mat-*.puffin`) instead of rewriting the table. It falls
  back to a compacting rewrite past 20% of rows or 500k positions deleted, at
  64 or more parts, or above 1M changed rows. Insert-only republication
  likewise appends new multi-part, generation-named files. Both incremental
  paths share `PROXIMADB_MATERIALIZE_APPEND_MAX_ROWS` (default 1M; `0`
  disables both); `PROXIMADB_MATERIALIZE_INCREMENTAL_DV=0` restores full
  rewrites after updates and deletes only.
- **Iceberg format versions.** v0.4.1 published every table as format-version 3
  without row lineage. 0.5.0 adopts those tables: their first 0.5.0
  MATERIALIZE starts row lineage at 0, which is safe because they never handed
  out a row id. New 0.5.0 tables publish **v2** by default
  (`PROXIMADB_ICEBERG_V3_DEFAULT` is OFF) **unless they have a TIMESTAMP or
  TIMESTAMPTZ column**: nanosecond timestamps need v3, so those tables are v3
  from their first MATERIALIZE. Other tables become v3 at their first
  republication that writes deletion vectors. External read-back is verified
  for pyiceberg 0.12 (REST and static) and DuckDB 1.5, not Trino; v2-only
  consumers cannot read a table once it is v3.
- **External readers of deletion-vector tables.** A v0.4.x binary, or any reader
  that ignores Iceberg deletes, silently resurrects deleted rows and shows
  updated rows twice. To publish without vectors, set
  `PROXIMADB_MATERIALIZE_INCREMENTAL_DV=0` and re-MATERIALIZE.
- **Do not disable `PROXIMADB_OLAP_ORDERED_DV_BASE` on its own** while incremental
  MATERIALIZE is on: OLAP reads of tables with deletion vectors would refuse
  after every write. Disarm both and re-MATERIALIZE (see `ENV_GATE_REGISTRY`).
- **PAX residual tail is ON** (`PROXIMADB_PAX_RESIDUAL_TAIL`). New vector/PAX
  segments with typed filterable columns carry a v2 field-map section that
  v0.4.x readers reject at the footer parse. During a rolling or mixed-version
  upgrade, set `PROXIMADB_PAX_RESIDUAL_TAIL=0` until every node runs 0.5.0.
- **Spill cannot be switched off after use.** Setting
  `PROXIMADB_RELATIONAL_SPILL_MAX_RESIDENT=0` over a spill root that already
  holds segments refuses boot, because those rows may be in no retained WAL
  entry.
- **SST is the default engine** for vector collections created with no index,
  quantization, recall target or policy (previously the Beta HELIX engine).

### Added
- **Iceberg deletes and incremental publication (TD-USUB-10):** v3 deletion
  vectors, Puffin files and delete manifests; delete-aware readers on every
  path (DataFusion, DuckDB, external read-back); an ordered-DV-base OLAP merge so
  later writes merge over a deletion-vector base; insert-only republication
  appends; Puffin GC; a seeded incremental soak with external read-back in CI.
  An opt-in (default OFF) per-DELETE live publisher behind the visibility fence
  contract.
- **Bounded-memory MATERIALIZE (P2.4):** multi-part, generation-named Parquet,
  spill-merged chunked scans, a hidden `__proxima_oid` row key, fenced snapshot
  advance; the TPC-DS SF1 harness loads in bounded memory.
- **Layer A streaming SQL (ADR-097 P3.1, P3.2a), opt-in:** behind
  `PROXIMADB_NATIVE_TABLE_PROVIDER=1` (default OFF), ungoverned sessions only —
  a streaming table provider for native SQL with no row cap, oid-range partitions, row-group pruning with a key
  spine, residual-aware pruning, DataFusion dynamic filters; queries mixing
  Parquet and native tables (P3.1), or over table functions alone (P3.2a), run
  on DataFusion.
- **Canonical WAL:** segmented WAL with a per-segment LSN index, a scheduled
  truncator, durable branch merge-base images (TD-SEAM-12), per-partition
  truncation floors, lagging-partition flush so small tables stop pinning
  truncation.
- **PAX vector search:** a collection-global centroid directory (TD-PAXDIR-1,
  defaults ON), parallel object-store waves, residual-tail store-once and an
  instrumented filtered path (TD-FPRUNE-1).
- **Storage classes (TD-TIER-1):** storage-class policy, reservation grants that
  protect cached segment data, pin-safe eviction and live residency status.
- **OLTP (ADR-095):** atomic pgwire COMMIT and writer-epoch fencing on a
  reattachable WAL volume (default OFF).
- A one-command agent-memory demo; release evidence (provenance plus registry
  install smoke) for every artifact.

### Fixed
- Upgrade (found by a v0.4.1 → 0.5.0 drill on real data): tables MATERIALIZEd
  by v0.4.1 read correctly before their first 0.5.0 MATERIALIZE (v0.4.1
  recorded paths relative to the warehouse root), and republish instead of
  failing closed (Iceberg v3 without row lineage is adopted at row id 0). A
  golden fixture of real v0.4.1 output guards both.
- Read-after-write: deleted rows no longer resurrected and flushed updates no
  longer lost on vector collections; filtered-path search is WAL-authoritative
  with TTL on PAX hits.
- DML: `INSERT … ON CONFLICT` honours its target and action (TD-DML-3); UNIQUE
  and FOREIGN KEY use the declared key (TD-RELIDEQ-2).
- pgwire: extended-protocol Describe reports the columns Execute streams
  (TD-PGEXT-1); window functions without a DataFusion route decline (0A000)
  instead of answering wrong.
- Catalog: atomic table replace and ordered schema updates (TD-CATREPLACE-1).
- Tenancy: every collection surface resolves within the request tenant; an
  absent scope denies.
- REST v2 rejects unknown and invalid create settings (TD-RESTGET-1); gRPC/REST
  serve the persisted collection schema (TD-GRPCSCHEMA-1/2).
- SDKs: the Python SDK surfaces failures and honours `engine=`; the TypeScript
  SDK validates `index()`.
- Packaging: shipped RPM/DEB artifacts persist data and the service starts
  (TD-PKG-1/2/3). Object stores report a missing object as NotFound on S3,
  Azure and GCS. The server installs SIGINT/SIGTERM handlers before boot.

### Security
- RUSTSEC-2026-0367/0368/0369 (zip via duckdb), 0381/0382/0383 (webpki trust
  anchors), 0385 (ctutils), 0414 (pulldown-cmark, build-time via prost-build)
  and 0418 (libz-sys) cleared; the panic policy now
  covers the whole workspace (TD-PANICSCOPE-1).
- **Known, not fixed:** 13 zstd advisories published 2026-10-26
  (RUSTSEC-2026-0391 for zstd 0.13.3; 0395–0406 for zstd-safe 7.2.4) ship
  ignored in `.cargo/audit.toml`. Three are vulnerability-class (0391, 0398,
  0403); the rest are unsound warnings on streaming, seekable and buffer APIs.
  No lock-level fix exists: the patched releases need zstd >= 0.14.3 and
  zstd-safe >= 8.2.0, while arrow-ipc and parquet 59 pin zstd ^0.13 and
  compression-codecs (async-compression, via tower-http) co-pins zstd-safe
  7.x. Retiring them needs both an arrow major and a tower-http /
  async-compression move (TD-AUDITGATE-1).

### Internal
- Duplication ratchet (may only go down); more than 18k lines of verified-dead
  code and 52 orphaned source files removed; a shared pgwire e2e harness; dependency upgrades (avro, tantivy,
  OpenTelemetry, sha2, toml, metrics, ONNX Runtime with one shared environment).

## [0.4.1] - 2026-10-16

### Fixed
- WAL replay honours a config-file `wal_local_dir`, so acknowledged writes survive a crash (TD-WAL-5, critical).
- `fp32` point reads are byte-exact after flush (TD-READFID-1).
- UPSERT enforces UNIQUE constraints, the constraint key store (CKS) and foreign keys through the INSERT sequence (TD-DML-1, TD-DML-2).
- pgwire COPY and the DML primary-pod gate resolve the write tenant (TD-PGWIRE-COPY-1).

### Security
- One shared `top_k` cap on every search surface; wrong-dimension query vectors are client errors, not a kernel abort; IMDSv2-only AWS probes (TD-SECSCAN-1).
- rustls 0.23.46 for RUSTSEC-2026-0346..0349, with the CryptoProvider installed at boot; GCS client upgrade closes a jsonwebtoken advisory (TD-RUSTDEP-1).
- Admin UI moved to Vite and self-hosts its editor runtime (TD-UICDN-1).

### Added
- Offline cold backup and restore server subcommands.
- One tag `vX.Y.Z` releases every registry at one version (TD-RELTAG-1).

## [0.4.0] - 2026-10-11

Storage-substrate release: **172** commits since the `v0.3.0` tag, counted at
this release branch's merge-base; 174 on `develop` at the time of writing, and
what finally ships is whatever `develop` holds at promotion — the two extra
commits include the spill-tombstone-persistence work credited below, so treat
172 as the anchored figure rather than the shipped one.

The anchor is `refs/tags/v0.3.0` **as it exists on origin** — a lightweight tag
on `9e19fc2a3`, dated 2026-09-04 — because that is what a clone resolves and
therefore the only anchor under which these numbers reproduce. A reviewer caught
an earlier revision of this entry quoting 415 commits, 35 OpenAPI paths and three
new ADRs: all of those were computed against a *stale local* `v0.3.0`, an
annotated tag at `b1ed7817` (2026-08-15, an ancestor of origin's). `git fetch
--tags` does not correct it — the update is rejected as "would clobber existing
tag" — so anyone recomputing these figures should verify
`git rev-parse v0.3.0` against `git ls-remote --tags origin v0.3.0` first.

The 0.3.0 entry below is dated 2026-08-05, when `chore(release): prepare v0.3.0`
landed; origin's tag was cut at the 2026-09-04 promotion. Both dates are real and
mean different things — the prepare commit and the promotion that shipped it.

Headline: ADR-094 unified the three
divergent storage substrates behind one compute seam, and the I/O-cost work that followed made
round-trip count — not bytes, not CPU — the term the engine measures and the operator can tune.
Full notes follow in their own change: a release-notes page must ship together
with its nav entry, or `mkdocs build --strict` fails on an unpublished page.

### Storage substrate (ADR-094)
- Durable relational spill store with read-merge, bounded memtable, segment discovery with
  order-recoverable names, purge-on-DROP, and spill tombstone persistence (TD-USUB-1).
- Native relational tables register with DataFusion, closing the capability cliff with no format
  change (TD-USUB-2); publication is additive rather than clobbering (TD-USUB-4).
- One `RecordReader` seam + Parquet `PAR1` detect arm (TD-USUB-5).
- Typed shredded columns with a residual PROPS tail — measured 41.2% smaller relational blocks
  (TD-USUB-6).
- Faithful canonical-record round trip for Parquet Layer A; Parquet had been dropping
  `valid_to_ns`, which resurrected tombstoned records (TD-USUB-11).
- Index-acquisition round trips 3 -> 0 on a **warm** read (`range_gets` 203 -> 200),
  measured and ratcheted at `cold - warm == 3` (TD-USUB-8 slices 0-2). The
  catalog-resident Layer B that would move the **cold** path is still open, and
  TD-USUB-8 is explicit that it must now be argued on cold start, cross-node
  sharing and planner-time pruning rather than on a depth number a read-side
  cache already delivers.

### I/O cost and read geometry
- Operator-configurable per-location `io_budget` ranged-GET geometry (TD-IOBUDGET-1).
- Bounded-concurrent `read_ranges` with `fetch_rounds`/`max_inflight` metrics (TD-RDSTRAT-12).
- Footer-resident pruning: self-describing footer field map, footer block stats, tag-aware
  two-level compaction layout default-ON per collection with a kill-switch (TD-FPRUNE-1).

### SQL / pgwire
- Real transaction control — `BEGIN`/`COMMIT`/`ROLLBACK` per ADR-018 P2.D (TD-076).
- SCRAM-SHA-256 authentication (TD-PGWIRE-AUTH-1).
- Identifier case-folding: unquoted folds, quoted stays case-exact (TD-OLAP-18).
- TPC-H/TPC-DS anchored accuracy ratchets (TD-182 P1).

### MLOps
- MLflow-compatible tracking, registry and artifacts over the existing substrate, with a
  tracked-S3 artifact backend behind an `ArtifactBackend` seam and a vendored UI at `/mlflow-ui`.
  Default OFF (TD-MLOPS-1..4).

### Security & governance
- Generic OIDC provider with multi-IdP portability; legacy SSO removed (TD-SSO-1).
- API-key gateway roles (TD-TENANT-1 follow-up); subject-parameterized row predicates
  (ADR-090 L2.1); trust-gated tier entitlement (TD-TENANT-3); REST request limiter,
  default-off (TD-RATE-1).
- v1 residue removed — sunset middleware deleted, Flight alias honoring removed
  (TD-V1SUNSET-1).

### SDK & spec surface
- TD-SPECRAT-1 took the generated OpenAPI surface from 45 paths at the v0.3.0 tag
  to 94, exposing the ABAC control
  plane, collections-admin, graph, time-series, rank search, CRUD and unified query to every
  generated SDK. Node SDK published to npm as `@anvailabs/proximadb-client`.

### Breaking
- **Minimum supported Python is now 3.11** (`requires-python = ">=3.11"`); the published
  wheels' abi3 tag moves `cp310` -> `cp311`, so 3.10 installs are refused by metadata rather
  than failing at import. 3.10 reached upstream end-of-life on 2026-10-01. This also fixes a
  real defect: `load_config_file()` for `*.toml` raised `ImportError: tomli is required` in
  every normal install, because `tomli` was declared only in the `dev`/`test` extras behind
  `python_version < '3.11'` markers and never in `[project].dependencies`. It now uses the
  stdlib `tomllib`.

### Deprecations
- VIPER engine deprecated (ADR-093); Hive proto arm retired (TD-CAT-8); `OltpCatalog` gated
  behind the `oltp-catalog` feature (TD-CAT-7.4).

### Known gaps
- The vector I/O-cost harness is a repo integration test, not a shipped tool (TD-VECEVAL-1).
- 30 user-facing AsciiDoc pages do not render on the docs site (TD-DOCSITE-1).
- Four breaking dependency upgrades deferred with named gates, incl. pgwire 0.21 -> 0.41
  (TD-DEPS-2).
- The published OpenAPI contract still reports `info.version: 0.2.0`; it is hardcoded rather than
  derived from the crate version.
- 75 e2e test harnesses pick their server port with a bind-read-drop TOCTOU, which turns CI red
  at random on PRs that did not cause it (TD-TESTPORT-1).
- A duplicate Helm chart under `deploy/infrastructure/helm/proximadb` cannot render (its template
  `include`s a helper defined nowhere), so the dev-deploy script and two deployment guides point
  at a broken path. Its stale version pins (chart 0.1.0, appVersion and image tags 0.2.0) were
  deliberately NOT bumped for this release
  (TD-HELMDUP-1).

## [0.3.0] - 2026-08-05

Major feature release (802 commits since 0.2.2). Headlines: a Postgres-wire query surface for
vector search, DuckDB-backed OLAP routing, relational ABAC enforcement, and delete-vector-aware
SST compaction across the storage engine.

### SQL / pgwire
- `vector_search` UDTF and the `<->` distance operator resolve over the Postgres wire protocol,
  returning `id + score + payload`, unified behind a single `unified_search_native` v2 kernel
  (TD-XMODAL-4).

### OLAP & analytics
- DuckDB-Local production routing for join/aggregate Parquet OLAP (ADR-059, default-OFF).
- Per-column HLL NDV populated at materialize for cost-based planning (TD-OLAP-2).

### Storage engine (SST / PAX / WAL / delete-vectors)
- Delete-vector-aware compaction: drops DV-deleted rows and retires input `.dv` files; merge-on-read
  on the RaBitQ cascade path (TD-DELVEC-1).
- Continued always-PAX flush/compaction and WAL hardening.

### Search & routing
- `CompiledGlobalFilter` unifies the AXIS filtered-ANN predicate path (F7).

### Security & multi-tenancy (ABAC)
- Live relational policy enforcement with canonical identity carried through relational reads.

### Observability
- Persistent-L2 cache probes plumbed into the io-trace envelope + warehouse; real operational
  counters and score-scale contract tests (TD-METRICS / TD-IOTRACE).

### Dependencies
- Bump `sandhi-core` to 0.1.6 (usage metering; one-way ProximaDB → Sandhi, ADR-060).

_See the git history (`v0.2.2..v0.3.0`) for the full 802-commit detail across the sst, storage,
abac, decomp, olap, search, catalog, observability, wal, tenant, and pgwire areas._

## [0.2.2] - 2026-07-04

### Storage
- Always-PAX flush/compaction for the SST engine (ADR-049 M1-3); PAX segment compaction; AXIS rebuild from SST on index-store loss.

### Statistics & routing
- Canonical segment-statistics contract (ADR-042) + neutral envelope (ADR-037) + freshness floor (ADR-038); ADR-050 cost-based routing recorded.

### API
- gRPC v2 GetRecord Python stubs regenerated to match the proto; two-surface SQL model (pgwire + JWT gRPC ExecuteQuery) documented — neither deprecated.

### OSS adoption
- First-run funnel fixed (docker refs -> published vjsingh1984/proximadb, :latest live multi-arch); README status reconciled to SUPPORTED_SURFACE ("the contract wins"); OPEN_CORE.md + COMPETITIVE_LANDSCAPE.adoc added.

### Hygiene
- Clippy real-bug tail + mechanical sweep; attribution/doc-authority CI gates; deterministic-commit contract.

## [0.2.0] - 2026-02-22

### 🎉 Major Release: Platform Packages

This release introduces **native platform packages** for Linux and Windows, making installation easier than ever.

### Platform Packages

#### Linux
- **RPM Packages** (Red Hat/CentOS/Fedora 8+)
  - `proximadb-0.2.0-1.el8.x86_64.rpm`
  - Systemd service integration
  - Automatic user and directory creation
  - Installation: `sudo rpm -ivh proximadb-0.2.0-1.el8.x86_64.rpm`

- **DEB Packages** (Debian/Ubuntu)
  - `proximadb_0.2.0_amd64.deb`
  - Systemd service integration
  - Configuration management
  - Installation: `sudo dpkg -i proximadb_0.2.0_amd64.deb`

#### Windows
- **MSI Installer** (Windows 10+)
  - `proximadb-0.2.0-x64.msi`
  - Installation to `C:\Program Files\ProximaDB\`
  - Start menu shortcuts
  - PATH environment variable setup
  - Installation: `msiexec /i proximadb-0.2.0-x64.msi`

### Release Infrastructure

- ✅ Automated platform package builds (RPM via fpm, DEB via fpm, MSI via WiX v4)
- ✅ Multi-platform binary support (Linux x86_64, Windows x86_64)
- ✅ Pre-release CI validation workflow
- ✅ Automated release workflow with GitHub Releases integration
- ✅ Version consistency automation across all packages
- ✅ PyPI and crates.io publishing automation

### Installation Improvements

- **Native package manager integration** for Linux distributions
- **Systemd service support** with automatic start/stop
- **Configuration file management** (/etc/proximadb/config.toml)
- **Data directory creation** (/var/lib/proximadb)
- **Log directory management** (/var/log/proximadb)

### Documentation

- Installation guides for all platforms
- Platform package documentation
- Release preparation and validation procedures
- Automated changelog generation

### Known Limitations

- **macOS packages (DMG)**: Not available in v0.2.0 due to ring crate CPU feature detection issues on CI. Planned for v0.2.1.
- **Python embedded wheels**: Disabled for v0.2.0 (clients/python-embedded is pure Python, not Rust)
- **ARM64 packages**: Planned for future releases

### Testing

- Platform package builds validated (RPM: 41s, DEB: 46s, MSI: 54s)
- Installation testing on Linux (RHEL/Ubuntu) and Windows
- Pre-release CI validation passed
- Dry-run release validation completed successfully

### Migration from v0.1.x

No breaking changes from v0.1.x. Existing configurations and data are compatible.

### Contributors

Thanks to all contributors who made this release possible!

---

## [0.1.5] - Previous Release

### Major Features

#### Unified Multi-Model Storage Architecture
Complete implementation of the 14-phase unified storage architecture plan.

#### Document Storage (Phase 1A)
- JSON document storage with WAL-backed durability
- JSON path indexing and queries (`$.path.to.field`)
- Full-text search integration with Tantivy
- Array indexing for nested document queries

#### Observability Pipeline (Phase 1B)
- High-throughput log ingestion (1M+ logs/sec target)
- 6 SIEM adapter formats: OTLP, Syslog, Fluent, CEF/LEEF, OCSF, HTTP JSON
- Time-partitioned storage with hot/warm/cold tiering
- Metric aggregation with downsampling
- Trace assembly and span relationships

#### PostgreSQL Wire Protocol (Phase 2)
- Full v3.0 protocol compatibility
- DDL support: CREATE/DROP/ALTER TABLE, INDEX, COLLECTION
- DML support: INSERT, UPDATE, DELETE with prepared statements
- Extended query protocol with Bind/Execute
- COPY protocol for bulk imports (Text, CSV, Binary, Arrow IPC)

#### Unified Query Layer (Phase 3)
- Cross-model query decomposition and execution
- Parallel execution with configurable concurrency
- 5 fusion strategies: Intersection, Union, RRF, Weighted, First-With-Filter
- Vector + Graph + Document + Observability joins

#### Multi-Tenant Isolation (Phase 6.1)
- Tenant-aware storage paths
- X-Tenant-ID header and JWT claim extraction
- Per-tenant resource isolation

#### Distributed Query Coordination (Phase 6.2)
- Shard-aware query routing
- Parallel remote execution with retry logic
- Result aggregation strategies

#### Auto-Tiering Policy Engine (Phase 6.3)
- Hot/Warm/Cold/Archive performance tiers
- Access pattern tracking with hotness scoring
- Policy DSL for age, access, and size-based rules
- Migration coordination with priority queues

#### Multi-Model Transaction Coordinator (Phase 7)
- ACID transactions across Vector, Document, Graph, Observability stores
- 5 isolation levels: ReadUncommitted to Serializable
- 2PC protocol with participant coordination
- Savepoints and nested transaction support

#### Cross-Model Joins (Phase 10)
- Hash-based join execution
- Inner, Left Outer, Semi, Anti join types
- StartNodeSpec resolution for graph integration
- Query optimization with selectivity estimation

#### SQL Parser Upgrade (Phase 10.4)
- EXISTS/NOT EXISTS subqueries
- LIKE/ILIKE operators
- BETWEEN expressions
- IS NULL/IS NOT NULL
- IN list expressions
- CROSS JOIN support

### New Components

#### Unified Port Architecture (Phase 14)
- Single port (5678) for REST, gRPC, and Arrow Flight
- Protocol multiplexing with automatic detection
- HTTP/2 support with ALPN negotiation
- Backward-compatible multi-port mode

#### Web UI Dashboard (Phase 12)
- SQL Query Editor with Monaco Editor
  - ProximaDB SQL syntax highlighting
  - Query history and sample queries
  - Results table with execution metrics
- Graph Explorer with Cytoscape.js
  - 6 layout algorithms (Force-directed, Circle, Grid, etc.)
  - Node/edge filtering and traversal control
  - PNG and JSON export
- Dark/Light theme support
- 10-tab dashboard: Overview, Collections, Query, Graph, Performance, Cache, Security, Alerts, Metrics, Diagnostics

#### Python SDK Enhancements (Phase 13)
- **Graph Analytics**: PageRank, centrality, community detection, pattern matching
- **AutoML Integration**: Engine selection, workload prediction, hyperparameter optimization
- **Observability**: Prometheus metrics, OpenTelemetry tracing, structured logging
- **Multi-Modal Queries**: Unified query builder, semantic joins, graph-vector fusion
- **Security**: OAuth2 token management, RBAC, audit logging, mTLS

### Documentation
- Storage Engine Selection Guide
- Graph Engine Selection Guide
- Unified Port Migration Guide
- Python SDK Guide

### Testing
- 3,560 unit tests passing
- Integration tests for all engines
- Python SDK tests with all 6 storage engines

### Breaking Changes
- Default port changed to unified mode (5678 for all protocols)
- PostgreSQL wire protocol moved to port 5433

## [0.1.5] - Previous Release
- Initial multi-engine vector storage
- ORION graph engine
- Basic REST and gRPC APIs
