# Local set execution

The row executor uses the complete grouping key for membership. SQL binding
and coercion stay upstream. A file boundary, index, sample or a declared
sort by a prefix cannot establish order for this operator. The reader
cannot remove duplicates on behalf of the executor.

## Physical choice

Keep the existing eager right build and left pull contract. For INTERSECT
and EXCEPT, start by counting contiguous right runs. Check each actual
key against the last run using a private total order consistent with
GroupKey equality. This order has no SQL ordering meaning. Retain the
original bitwise treatment of floats, integer widening and NULL equality.
A decrease switches to hashing. A forward probe advances a cursor, keeping
every run until close. A probe that might need an earlier run must still
find the remaining multiplicity, including any counts already consumed.

* INTERSECT ALL and EXCEPT ALL consume one matching right occurrence for
  each left row. Return matches for the former and misses for the latter.
* INTERSECT DISTINCT exhausts a key on its first match. EXCEPT DISTINCT
  must remember which missing keys have been emitted.
* UNION ALL continues to concatenate, and UNION DISTINCT retains its
  streaming seen set. Do not introduce an eager right build into either.

The ALL cases and INTERSECT DISTINCT retain one count per distinct
right key. EXCEPT DISTINCT also needs one key per distinct output.
All retain the right index until close. Duplicates within a run take
constant additional space. No extra sort or input rewind is required.
The output retains the original left encounter order.

### Transition and failure rules

1. A right key that equals the last run increments its count. An increase
   starts a new run. The first decrease migrates all runs into a hash map
   before inserting the new key, which may repeat any earlier key.
2. A forward probe advances the run cursor at most once per run. A jump
   past 4,096 runs uses a lower bound on the suffix. The left child owns
   the other cursor. A backward probe binary-searches the passed prefix.
   The cursor never moves back.
3. Charge a backward probe the bit length of the passed prefix size,
   an estimate of search depth. Switch to hashing once cumulative search
   work reaches the number of runs. This heuristic bounds repeated
   searches on scrambled left inputs. It has no effect on equality.
   Migration copies the current counts, including zero after consumption.
4. Conversion temporarily holds both the run allocation and the hash
   buckets, moving key payloads without cloning. With a cancellation flag
   it checks on entry and yields every 4,096 keys. An interrupted index
   cannot answer a subsequent lookup. A failed build closes the opened
   right child and preserves the original error. Close and reopen release
   both the count index and emitted keys. There is no spill path.

## Verification and parallel boundary

Exercise sorted and disordered input, late inversion after a partial run,
empty sides, two-column NULLs, large integers, duplicate runs, reopen and
early close. Compare complete output multisets against PostgreSQL 19.
Time the same physical VALUES plans on both revisions, separating planning
from open, pull and close. Include ordered, disordered, skewed and asymmetric
inputs. Benchmarks are local to the row executor.

Keep execution local. Parallel ownership requires common partitioning on
the entire coerced key, coordinated cancellation, memory accounting and
exactly-once reduction of left and right counts. The prior range experiment
shows that extra workers can lose on dense keys and NULL skew. A sorted
operator needs disjoint ranges before parallel scheduling. A partitioned
hash aggregate can share an exchange only when its equality contract agrees.

## Reproduce

From the workspace root, use a PostgreSQL 19 bin directory and a Python
environment with psycopg 3. The oracle starts its own disposable local
cluster. For each of 1,200 results it compares complete multisets in the
original order, with just the right input sorted and with both sorted.
These are two-column nullable BIGINT inputs. The scalar key tests
separately check bitwise grouping and exact integer boundaries.

```sh
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
cargo build --locked --release -p proximadb-relational-executor --example set_probe
python3 integrations/anvai-reader/qualification/sets/oracle.py \
    "$POSTGRES_BIN" target/release/examples/set_probe
taskset -c 10 target/release/examples/set_probe bench
```

For the baseline, build the same example source against `2d1fc022d` in
an isolated checkout. Use the same available CPU for both binaries.
The example uses physical VALUES plans, one runtime thread and two
nullable columns. Construction, generation and any input sort happen
before timing. Timed work includes open, expression evaluation, pulling
all rows, close and dropping the executor. Each process reports the
median of seven samples after one warm-up. All output counts must agree.
The timing loop has no network, pgwire, Parquet reads or cross-worker
transport. Use the separate oracle for row equality.

## Local measurements

[Raw process medians](set_probe.csv) are nanoseconds from rustc 1.100.0 on
one WSL logical CPU. The operation codes 2, 3, 4 and 5 mean INTERSECT,
INTERSECT ALL, EXCEPT and EXCEPT ALL respectively. We ran old/new/new/old
and then new/old/old/new. The table reports the median of four process
medians per binary, in milliseconds, over 100,000 rows per side unless
stated otherwise. Ordered input is supplied free. The skew case uses a
90% NULL pair. The two late changes move one leading key to the end.

| Input | INTERSECT ALL before | After | EXCEPT ALL before | After |
| --- | ---: | ---: | ---: | ---: |
| Ordered | 65.59 | 29.02 | 66.40 | 28.10 |
| Unordered | 72.50 | 51.60 | 69.17 | 52.45 |
| 100 possible keys | 29.90 | 25.67 | 28.59 | 23.94 |
| Skew | 30.92 | 25.63 | 29.39 | 24.01 |
| 64 right rows | 30.65 | 11.79 | 31.13 | 13.69 |
| Only left shuffled | 67.08 | 51.33 | 70.37 | 52.59 |
| Late right inversion | 64.77 | 47.10 | 68.12 | 48.93 |
| Late left rewind | 74.47 | 26.70 | 68.95 | 28.49 |

The ALL variants improved in both run orders on all eight inputs. Across
all operations, 26 of 32 medians fell. The six increases were DISTINCT
on unordered, left-only shuffled and late right inversion inputs. The
largest percentage increase was INTERSECT DISTINCT with only the left
shuffled, from 44.84 to 49.84 ms (+11.15%). For that same input EXCEPT
DISTINCT had the largest absolute increase, from 64.97 to 71.00 ms
(+6.03 ms). Building ordered runs and then switching to hashing can cost
more than hashing from the start. These results do not establish an
optimal transition threshold or a hosted speedup.
