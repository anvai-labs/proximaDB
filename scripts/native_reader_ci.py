#!/usr/bin/env python3
"""Select the independent checks in the native-reader workflow."""
from pathlib import Path
import os
import subprocess
import sys


FIXTURE = "fixture"
ROOT = "root"
HOST = "host"
READER = "reader"
LANES = frozenset((FIXTURE, ROOT, HOST, READER))
ADAPTER = "integrations/anvai-reader/"
HOST_PATH = ADAPTER + "qualification/native-sql/"
SHARED_PREFIXES = (".cargo/", ".github/actions/rust-setup/", "rust-toolchain")
SHARED_FILES = {
    ".github/workflows/native-reader.yml",
    "scripts/native_reader_ci.py",
    "scripts/test_native_reader_ci.py",
    "Cargo.toml",
    "Cargo.lock",
    "build.rs",
}
FIXTURE_FILES = {
    "scripts/bench/build_open_table_tpc_fixture.py",
    "scripts/bench/test_sql_corpus.py",
    "scripts/bench/verify_open_table_tpc_results.py",
}
ADAPTER_DEPS = (
    "crates/foundation/proximadb-data-model/",
    "crates/foundation/proximadb-kernel/",
    "crates/foundation/proximadb-proto/",
    "crates/foundation/proximadb-relational-types/",
    "crates/query/proximadb-execution-contracts/",
)
# The standalone reader's inventory test embeds these sources directly.
READER_INVENTORY = {
    ADAPTER + "PRUNING.md",
    "crates/query/proximadb-relational-algebra/src/lib.rs",
    "crates/query/proximadb-relational-planner/src/lib.rs",
}
ROOT_PREFIXES = (
    "crates/foundation/proximadb-catalog-schema/",
    "crates/foundation/proximadb-config/",
    "src/datafusion/",
    "src/network/postgres/",
    "src/network/arrow_ipc/service/",
    "src/query/execution/",
    "src/services/ddl/",
    "crates/control/proximadb-catalog/",
    "crates/foundation/proximadb-filter-expression/",
    "crates/foundation/proximadb-functions/",
    "crates/horizontal/proximadb-pgwire-translator/",
    "crates/platform/proximadb-runtime/",
    "crates/query/proximadb-relational-algebra/",
    "crates/query/proximadb-relational-engine/",
    "crates/query/proximadb-relational-executor/",
    "crates/query/proximadb-relational-frontend/",
    "crates/query/proximadb-relational-planner/",
    "crates/query/proximadb-relational-reader/",
    "crates/query/proximadb-vector-query/",
)
ROOT_FILES = {
    "config/tier-config.json", "src/lib.rs", "src/core/mod.rs", "src/core/config.rs",
    "src/database.rs", "src/network/multi_server.rs",
    "src/network/arrow_ipc/service.rs",
}


def select_lanes(paths):
    """Combine coverage for every touched path, including both sides of renames."""
    selected = set()
    for path in paths:
        if path in SHARED_FILES or path.startswith(SHARED_PREFIXES):
            return LANES
        if path in READER_INVENTORY:
            selected.add(READER)
        if path.endswith((".md", ".adoc")):
            continue
        if path.startswith("crates/") and path.endswith("/Cargo.toml"):
            # The standalone qualification host resolves its own workspace graph.
            selected.add(HOST)
        if path.startswith(HOST_PATH):
            if path.endswith(".py") or path == HOST_PATH + "requirements.txt":
                selected.add(FIXTURE)
            else:
                selected.update((FIXTURE, HOST))
        elif path.startswith(ADAPTER):
            selected.update((HOST, READER))
            if path in (ADAPTER + "Cargo.toml", ADAPTER + "Cargo.lock"):
                # The Python corpus verifies the reader pin in both builds.
                selected.add(FIXTURE)
        elif path in FIXTURE_FILES or path.startswith("scripts/bench/sql_corpus"):
            selected.add(FIXTURE)
        elif path.startswith(ADAPTER_DEPS):
            selected.update((ROOT, HOST, READER))
        elif path == ".config/nextest.toml":
            selected.add(ROOT)
        elif path in ROOT_FILES or path.startswith(ROOT_PREFIXES):
            selected.update((ROOT, HOST))
    return frozenset(selected)


def pull_request_lanes():
    # actions/checkout supplies GitHub's merge commit with both parents.
    # Compare with its base parent to classify the exact tree CI will test.
    # Treat renames as old-path removal plus new-path addition.
    try:
        parents = subprocess.check_output(["git", "rev-list", "--parents", "-1", "HEAD"]).split()
        if len(parents) != 3:
            raise ValueError("checkout is not a PR merge commit")
        changed = subprocess.check_output(
            ["git", "diff", "--name-only", "--no-renames", "-z", "HEAD^1", "HEAD"]
        )
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        print(f"Could not classify the PR diff. Run all native reader checks: {error}", file=sys.stderr)
        return LANES
    return select_lanes(os.fsdecode(path) for path in changed.split(b"\0") if path)


if __name__ == "__main__":
    # A warm-cache push is limited to protected develop and relevant build inputs.
    selected = frozenset((HOST, READER)) if os.environ["GITHUB_EVENT_NAME"] == "push" else pull_request_lanes()
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        for lane in sorted(LANES):
            print(f"{lane}={str(lane in selected).lower()}", file=output)
        print("Native reader CI:", ", ".join(sorted(selected)) or "no affected checks")
