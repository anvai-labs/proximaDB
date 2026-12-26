# Local SQL set checks

Use a stable Rust compiler, PostgreSQL 19 binaries and Python with
psycopg 3. Run as an ordinary user. The script creates and stops a
temporary PostgreSQL cluster listening on a private Unix socket.

```sh
rustc --edition 2021 -O verify.rs -o sets-probe
python3 oracle.py "$POSTGRES_BIN" ./sets-probe
./sets-probe bench
```

The script uses seed 216000, both input orders and six SQL operators.
Compare stdout with [oracle.txt](oracle.txt). Only ordered algorithms sort both
sides before execution. The original partition check simulates
ownership with four buckets on one thread. Two more checks use local threads.

[bench.csv](bench.csv) holds earlier local observations. Each row gives
domain size, operator, implementation, result count and median elapsed
nanoseconds over nine iterations. Operator 0 is UNION DISTINCT, 3 is
INTERSECT ALL and 5 is EXCEPT ALL. The presorted merge starts with
ordered streams. Copy and sort pays for ordering. The streaming hash
arm receives unsorted rows. The other hash arm counts both inputs.
Timings exclude planning, Arrow conversion and distributed execution.

## Parallel qualification

Run `./sets-probe parallel` to regenerate the shape of [threads.csv](threads.csv).
The serial and range arms start with the same ordered data. The range arm
samples the larger side, takes a lower bound in both streams for every pivot
and runs each nonempty interval on a scoped thread. Concatenating the outputs
in interval order preserves the key ordering. There is no global output sort.

The reduce arm starts with unsorted slices. Each sender counts both sides by
full key, then routes (key, left count, right count) to a common owner in
shared memory. The owner adds counts before computing multiplicity. Nonlinear
steps such as EXCEPT ALL subtraction must happen once after aggregation.
The hash is process-local. A network implementation needs a specified hash,
seed, normalized encoding and partition version at both ends. UNION ALL
bypasses both grouping strategies and concatenates inputs.

The oracle runs each strategy with four requested workers on the original
six SQL cases and both input orders. The timing loop uses 200,000 rows per
side, nine samples, identical inputs for all thread counts and full-result
comparison after the clock stops. Timed work includes thread startup and
result assembly. Separate sender and owner phases each use up to the stated
worker count. There is no network transport or persistent pool. Dense has
100 possible keys, sparse has a million and skew uses the sparse generator
with 90% of rows replaced by the same NULL pair. The largest range counts
rows from both inputs. Routed pairs count partial records, not bytes.
Zeros in those columns indicate that an arm did not use that mechanism.
