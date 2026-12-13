import random
import subprocess
import sys
import tempfile
from pathlib import Path

import psycopg

bin_dir = Path(sys.argv[1]).resolve()
probe = Path(sys.argv[2]).resolve()
rng = random.Random(216000)
z = (None, None)
k = (1, 2)
inputs = [
    ([], []),
    ([z], []),
    ([k, k, z, z], [z, k]),
    ([z] * 2049 + [k], [z] * 2048 + [k] * 3),
    ([(0, None), (None, 0), z], [(0, None), (0, None), z]),
    ([(2**63 - 1, -(2**63)), (-(2**63), 2**63 - 1)], [(2**63 - 1, -(2**63))]),
]


def gen():
    return [
        (rng.choice([None, None, -1, 0, 1, 2, 3]), rng.choice([None, 1, 2, 2, 4]))
        for i in range(rng.randrange(40))
    ]


for _ in range(94):
    inputs.append((gen(), gen()))


def encode(rows):
    return ";".join(",".join("_" if v is None else str(v) for v in row) for row in rows)


ops = ["UNION", "UNION ALL", "INTERSECT", "INTERSECT ALL", "EXCEPT", "EXCEPT ALL"]


def run(tool, *args):
    subprocess.run([bin_dir / tool, *args], check=True, stdout=subprocess.DEVNULL)


with tempfile.TemporaryDirectory(dir="/tmp") as temp:
    db = Path(temp) / "db"
    run(
        "initdb",
        "-D",
        db,
        "--no-sync",
        "--locale=C",
        "--auth-local=trust",
        "--auth-host=reject",
    )
    run(
        "pg_ctl",
        "-D",
        db,
        "-l",
        Path(temp) / "server.log",
        "-o",
        "-h '' -k . -p 39833 -c shared_buffers=16MB",
        "-w",
        "start",
    )
    try:
        cases = []
        with psycopg.connect(
            host=str(db), port=39833, dbname="postgres", autocommit=True
        ) as c:
            print("PostgreSQL", c.info.server_version)
            for x, y in inputs:
                for a, b in ((x, y), (y, x)):
                    for op, name in enumerate(ops):
                        arm = "select * from unnest(%s::bigint[],%s::bigint[])"
                        params = [
                            [row[j] for row in side]
                            for side in (a, b)
                            for j in range(2)
                        ]
                        expected = c.execute(
                            f"{arm} {name} {arm} order by 1 nulls first,2 nulls first",
                            params,
                        ).fetchall()
                        cases.append(f"{op}|{encode(a)}|{encode(b)}|{encode(expected)}")
        subprocess.run([probe], check=True, text=True, input="\n".join(cases) + "\n")
        print(len(cases), "PostgreSQL result multisets matched all four algorithms")
    finally:
        run("pg_ctl", "-D", db, "-m", "fast", "-w", "stop")
