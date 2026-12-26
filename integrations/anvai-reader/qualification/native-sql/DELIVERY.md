# Native result delivery (NE-0, TD-OLAP-4)

## Decision, 2026-12-21

Measure transport separately from immutable reads. A warm scan returning
every integer exposes costs that a scalar sum hides. Keep one native query
planner, reader, scheduler and Arrow output. The reader owns neither client
protocol. Start with the single-node qualification host.

    pinned local Iceberg + live grant
                |
        NativeQuery + Limits
                |
          Arrow batches
           /         \
     PGWire rows    Flight IPC
     text/binary    schema + batches

* PGWire coalesces whole DataRow messages within one result or portal page
  into bounded writes. Drain before completion or suspension. Keep a wide
  row whole and count its actual wire bytes once. No new session knob.
* The existing Flight DoGet service may resolve a named, host-approved read
  using a versioned ticket. Keep this disabled by default. No query text,
  storage location, identity or limits in tickets. The opt-in lab serves
  only loopback on a trusted machine, local pins and a finite startup map.
  A local client can request any enabled name. No Garage, journal or cluster
  support. Do not offer it on a multi-user host.
* Check the resolved tenant, grant and admission on every request. Refuse
  scoped search/write capabilities. Bound active results through the end of
  delivery. Recheck live cancellation between frames. Return the public
  Arrow schema even on empty input. A native completion receipt proves
  execution, not client delivery. Egress counts encoded Flight frames.
* This stage materializes bounded native output before encoding. Streaming
  execution, arbitrary Flight SQL, remote credentials, durable attempts
  and deployment admission need separate contracts. A second SQL parser,
  a second Flight server and a conversion from PGWire back to Arrow would
  duplicate work and obscure the transport comparison.

Keep pinned rows identical across transports. Test refusal, live revocation,
empty results, NULLs and multiple batches. Time client materialization as well
as protocol delivery and compare result digests before interpreting latency.

## Run the local comparison

Use the dependencies pinned in [requirements.txt](requirements.txt), a
release build of this workspace and a trusted development machine. From
this directory run

```sh
cargo build --release --locked
python3 delivery.py target/release/proximadb-native-qualify --rows 100000 --trials 5
```

The script starts one ephemeral host. It registers a nullable BIGINT table
and checks every value on both transports. The three reads return projected
IDs, an empty projection with schema, and a scalar sum. One untimed trial
precedes alternating timed trials. The `received` measurement includes
planning, execution and transfer through a fully buffered PGWire cursor or
Arrow table. The `python` measurement also materializes Python values. The
two measurements overlap. Validation and server startup are outside both.
A native receipt is required per statement. A revoked grant or an unknown
name must fail without a receipt.

For a separate trusted local fixture, pass
`--flight-queries FILE PINS RECEIPTS PG REST GRPC FLIGHT` to the host. The
file is a JSON object mapping names to trusted native SELECT statements
over its enrolled pins. A name is 1 to 64 ASCII letters, digits, underscores
or hyphens. Every local client can read every configured result. Omit the
flag to disable the route. Do not accept client-controlled query files.
With a configured name `rows`, a Python client can read a table with

```python
import pyarrow.flight as flight

with flight.connect(f"grpc://127.0.0.1:{port}") as client:
    table = client.do_get(flight.Ticket(b"proxima.native.v1/rows")).read_all()
```

The server admits one such result at a time. The Flight lab uses the
engine's default row and memory limits, while the PGWire corpus host keeps
its existing limits. Compare workloads within both budgets. The 32 KiB
PGWire write threshold applies to buffered message bytes, with one complete
row of possible overshoot. Neither this threshold nor Flight's IPC frame
size bounds total query memory.

## Which batch does the client control?

The [PostgreSQL extended protocol](https://www.postgresql.org/docs/current/protocol-flow.html#PROTOCOL-FLOW-EXT-QUERY)
uses Execute's row count for portal pages. A positive limit can cause another
Execute request. An unlimited fetch can still require many server writes.
A [JDBC fetch size](https://jdbc.postgresql.org/documentation/use/) affects
client buffering and portal requests. Leave client settings unchanged when
comparing server writes. The Anvai decoder row count is independent of both.

The current write target is internal. It limits accumulation for one page
before waiting for the socket. A short page drains without waiting for more
rows. Before adding a public override, sweep narrow and wide results, report
first row and completion time with concurrent clients and slow readers,
and account for resident buffers per connection. Preserve the page boundary,
backend cancellation and the unchanged binary protocol in every case.

## Local qualification receipt

[The local receipt](../../../../bench_results/native_delivery_20261221/loopback.json) records one release run with 300,000
nullable integers and six timed trials per case, including samples during
other local test activity. Reproduce with `--rows 300000 --trials 6`.
These are local diagnostics. They establish no distributed, cloud storage
or TPC performance result.
