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
Compare stdout with [oracle.txt](oracle.txt). The oracle sorts both
sides before running the four checks. The partition check simulates
ownership with four buckets in one process. It makes no network calls.

[bench.csv](bench.csv) holds earlier local observations. Each row gives
domain size, operator, implementation, result count and median elapsed
nanoseconds over nine iterations. Operator 0 is UNION DISTINCT, 3 is
INTERSECT ALL and 5 is EXCEPT ALL. The presorted merge starts with
ordered streams. Copy and sort pays for ordering. The streaming hash
arm receives unsorted rows. The other hash arm counts both inputs.
Timings exclude planning, Arrow conversion and distributed execution.
