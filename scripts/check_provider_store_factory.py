#!/usr/bin/env python3
"""Guard: no cloud object-store client is built outside the metered factory.

ADR-100 D1: every billed provider request is one ledger entry, recorded by the
`MeteringHttpConnector` that only `proximadb_object_store::provider_store`
installs. A cloud client built anywhere else sends requests the meter never
sees. This guard fails when production code (outside `#[cfg(test)]` items and
test files) names a cloud builder or URL parser outside the allow-list:

- ``AmazonS3Builder``, ``MicrosoftAzureBuilder``, ``GoogleCloudStorageBuilder``
- ``parse_url`` / ``parse_url_opts`` (``object_store``'s scheme dispatch)
- ``with_http_connector`` (replacing the meter)

It is the ADR-039 adapter allow-list pattern: a lightweight source scan, not a
Rust parser. A client built through a re-export under another name is outside
what it can see.

Known unmetered path (not a builder this guard can see, listed so it stays
visible): the GCS leaf ``FileSystem`` backend uses the ``google_cloud_storage``
SDK and a raw ``reqwest::Client``; ADR-100 PR-6 moves it onto the factory. The
guard fails if that file disappears while the exception is still listed, so
PR-6 must remove the entry.

Exit status: 0 when clean; 1 otherwise.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN_ROOTS = ("src", "crates", "apps")

# The factory: the only production file allowed to name the builders.
ALLOWED = {
    "crates/storage/proximadb-object-store/src/provider_store.rs": (
        "ADR-100 D1: the one store factory (installs the provider-request meter)"
    ),
}

# Unmetered paths the scan cannot see (no guarded identifier), tracked here.
KNOWN_UNMETERED = {
    "src/storage/persistence/filesystem/gcs_store.rs": (
        "GCS leaf backend: google_cloud_storage SDK + raw reqwest; ADR-100 PR-6"
    ),
}

PATTERNS = [
    ("AmazonS3Builder", re.compile(r"\bAmazonS3Builder\b")),
    ("MicrosoftAzureBuilder", re.compile(r"\bMicrosoftAzureBuilder\b")),
    ("GoogleCloudStorageBuilder", re.compile(r"\bGoogleCloudStorageBuilder\b")),
    ("parse_url", re.compile(r"(?<!fn )\bparse_url(_opts)?\s*\(")),
    ("parse_url import", re.compile(r"\bobject_store::(\{[^}]*\b)?parse_url")),
    ("with_http_connector", re.compile(r"\.with_http_connector\s*\(")),
]


def is_test_file(rel: Path) -> bool:
    name = rel.name
    if "tests" in rel.parts or "benches" in rel.parts or "examples" in rel.parts:
        return True
    return (
        name.endswith("_test.rs")
        or name.endswith("_tests.rs")
        or name == "tests.rs"
        or name.startswith("test_")
    )


def cfg_test_lines(lines: list[str]) -> set[int]:
    """1-based lines inside `#[cfg(test)]` / `#[test]` / `#[tokio::test]` items.

    A `mod x;` declaration (no body) spans only its own line.
    """
    spans: set[int] = set()
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        if "#[cfg(test)]" in line or "#[tokio::test" in line or line.strip() == "#[test]":
            j, depth, started = i, 0, False
            while j < n:
                text = lines[j]
                if not started and j > i and text.rstrip().endswith(";") and "{" not in text:
                    break
                depth += text.count("{") - text.count("}")
                if "{" in text:
                    started = True
                if started and depth <= 0:
                    break
                j += 1
            for k in range(i, min(j, n - 1) + 1):
                spans.add(k + 1)
            i = j + 1
            continue
        i += 1
    return spans


def scan(root: Path = ROOT) -> list[str]:
    findings: list[str] = []
    for top in SCAN_ROOTS:
        base = root / top
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.rs")):
            rel = path.relative_to(root)
            if "target" in rel.parts or is_test_file(rel):
                continue
            if rel.as_posix() in ALLOWED:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            if not any(p.search(text) for _, p in PATTERNS):
                continue
            lines = text.splitlines()
            test_lines = cfg_test_lines(lines)
            for idx, line in enumerate(lines, start=1):
                if idx in test_lines or line.lstrip().startswith("//"):
                    continue
                for label, pat in PATTERNS:
                    if pat.search(line):
                        findings.append(
                            f"{rel}:{idx}: {label} outside the metered factory: {line.strip()}"
                        )
                        break
    for rel in KNOWN_UNMETERED:
        if not (root / rel).exists():
            findings.append(
                f"{rel}: listed in KNOWN_UNMETERED but gone; remove the stale exception"
            )
    for rel in ALLOWED:
        if not (root / rel).exists():
            findings.append(f"{rel}: allow-listed factory file is missing")
    return findings


def main() -> int:
    findings = scan()
    if findings:
        print("provider-store factory guard FAILED (ADR-100 D1):")
        for f in findings:
            print(f"  {f}")
        print(
            "Build cloud stores through proximadb_object_store::provider_store "
            "(provider_store / s3_store_from_env / azure_store / gcs_store)."
        )
        return 1
    print(
        "provider-store factory guard: OK (no cloud client built outside "
        f"{', '.join(ALLOWED)}; known unmetered: {', '.join(KNOWN_UNMETERED)})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
