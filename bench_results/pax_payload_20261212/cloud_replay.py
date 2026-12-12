"""Replay the PAX reads against a dedicated loopback object-store emulator."""

import argparse
import csv
import os
import re
import subprocess
import time
from pathlib import Path
from urllib.parse import unquote

from growth import LIMITS


def order_for(trial):
    order = LIMITS[::2] + LIMITS[1::2][::-1]
    if trial == 1:
        return order
    if trial == 2:
        return order[::-1]
    if trial == 3:
        return order[6:] + order[:6]
    raise ValueError("unexpected trial")


def run(args, cap, kind, env):
    env["PROXIMADB_FS_READ_RANGES_GROWTH_BYTES"] = str(cap)
    name = "local_cloud_pax_read_sweep" if kind == "payload" else "local_cloud_vectors"
    proc = subprocess.Popen(
        [args.binary, name, "--ignored", "--nocapture", "--test-threads=1"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        out, _ = proc.communicate(timeout=300)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        raise
    matches = re.findall(r"REPLAY,(\d+),(\w+),(\d+),(\d+),(\d+)", out)
    if proc.returncode or len(matches) != (23 if kind == "payload" else 36):
        raise RuntimeError(
            f"{name} exited {proc.returncode} with {len(matches)} samples"
        )
    for seq, route, gets, size, elapsed in matches:
        yield [proc.pid, cap, int(seq), route, int(gets), int(size), int(elapsed)]


def audit(container, rows, backend, since):
    counts = {}
    for pid, _, _, _, reads, size, _ in rows:
        num, transferred = counts.get(pid, (0, 0))
        counts[pid] = num + reads, transferred + size
    result = subprocess.run(
        ["docker", "logs", "--since", str(since), container],
        capture_output=True,
        text=True,
        check=True,
    )
    check_log(result.stdout + result.stderr, counts, backend)
    print(
        f"Matched {sum(num for num, _ in counts.values())} data GETs with {backend} logs over {len(rows)} samples."
    )


def check_log(log, counts, backend):
    # Only object data. LISTs, writes and HEADs are outside the range trace.
    actual = {}
    pattern = re.compile(
        r"GET [^ ?]*/pax-growth/(?:o/)?(?:f32-|payload-)(\d+)(?:\.bin|/payload\.pax)(?=\?|\s|$)"
    )
    for line in log.splitlines():
        match = pattern.search(unquote(line))
        if match is None or int(match[1]) not in counts:
            continue
        pid = int(match[1])
        n, size = actual.get(pid, (0, 0))
        if backend != "garage":
            response = re.search(r"HTTP/[0-9.]+[^ ]* (\d+) (\d+)", line)
            if response is None or response[1] != "206":
                raise ValueError(f"unexpected {backend} response for {pid}")
            size += int(response[2])
        actual[pid] = n + 1, size
    for pid, expected in counts.items():
        observed = actual.get(pid, (0, 0))
        # This fake-gcs build logs zero even for known nonempty HTTP ranges.
        # Garage does not log sizes. Rust checks the returned data on all paths.
        size_unknown = backend in ("garage", "fake-gcs") and observed[1] == 0
        if observed[0] != expected[0] or (
            not size_unknown and observed[1] != expected[1]
        ):
            raise ValueError(
                f"{backend} pid {pid} expected {expected}, logged {observed}"
            )


def publish(path, container, rows, inflight, trial, backend, since):
    audit(container, rows, backend, since)
    with path.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "backend",
                "inflight",
                "trial",
                "cap",
                "sequence",
                "route",
                "gets",
                "bytes",
                "elapsed_us",
            ]
        )
        for row in rows:
            writer.writerow([backend, inflight, trial, *row[1:]])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("binary", type=Path)
    ap.add_argument("backend", choices=["garage", "azurite", "fake-gcs"])
    ap.add_argument("container")
    ap.add_argument("output", type=Path)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument(
        "--garage-key", type=Path, default=Path("target/pax-cloud/access.local")
    )
    ap.add_argument("--payload-only", action="store_true")
    ap.add_argument("--trial", choices=(1, 2, 3), default=1, type=int)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=len(LIMITS))
    ap.add_argument("--inflight", choices=(16, 32), type=int, default=16)
    args = ap.parse_args()
    internal = {"garage": "3900", "azurite": "10000", "fake-gcs": "80"}[args.backend]
    port = subprocess.check_output(
        ["docker", "port", args.container, f"{internal}/tcp"], text=True
    ).strip()
    if not re.fullmatch(r"127\.0\.0\.[12]:\d+", port):
        raise ValueError("expected exactly one loopback binding")
    endpoint = "http://" + port
    env = {
        "PATH": os.environ["PATH"],
        "AWS_EC2_METADATA_DISABLED": "true",
        "PROXIMADB_FS_READ_RANGES_COALESCE_MAX": str(1 << 20),
        "PROXIMADB_FS_READ_RANGES_COALESCE_GAP": "65536",
    }
    if args.backend == "garage":
        key = args.garage_key.read_text()
        env.update(
            {
                "AWS_ACCESS_KEY_ID": re.search(r"GK[a-f0-9]{24}", key)[0],
                "AWS_SECRET_ACCESS_KEY": re.search(r"[a-f0-9]{64}", key)[0],
                "AWS_REGION": "garage",
                "PROXIMADB_S3_REGION": "garage",
                "PROXIMADB_S3_FORCE_PATH_STYLE": "true",
                "PROXIMADB_S3_ENDPOINT": endpoint,
            }
        )
    elif args.backend == "azurite":
        env.update(AZURITE_BLOB_STORAGE_URL=endpoint, PROXIMADB_AZURE_EMULATOR="1")
    else:
        if not port.endswith(":80"):
            raise ValueError("fake-gcs resumable uploads require HTTP port 80")
        env.update(
            PROXIMADB_GCS_ENDPOINT=endpoint,
            PROXIMADB_GCS_ANONYMOUS="1",
            GCP_PROJECT="proximadb",
        )
    env["PROXIMADB_READ_RANGES_INFLIGHT"] = str(args.inflight)
    if args.output.exists():
        ap.error("choose a fresh output file")
    since = int(time.time()) - 2
    rows = []
    order = [0] if args.smoke else order_for(args.trial)
    if not 0 <= args.start < args.stop <= len(LIMITS):
        ap.error("expected 0 <= start < stop <= 13")
    for cap in order[args.start : args.stop]:
        for kind in ["payload"] if args.payload_only else ["payload", "vectors"]:
            batch = list(run(args, cap, kind, env))
            rows.extend(batch)
            print(cap, kind, len(batch), flush=True)
    if not rows:
        ap.error("empty selection")
    publish(
        args.output,
        args.container,
        rows,
        args.inflight,
        args.trial,
        args.backend,
        since,
    )


if __name__ == "__main__":
    main()
