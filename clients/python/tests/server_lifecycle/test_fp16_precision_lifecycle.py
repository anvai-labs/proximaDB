"""End-to-end fp16 collection validation through the **Python SDK** against
a real ProximaDB server.

Closes the cross-language gap: the per-collection
canonical_embedding_precision option must reach the server when the SDK is
the surface (not just curl). This test starts the release server, asks the
SDK to create a collection with ``EmbeddingPrecision.FP16``, then reads
the catalog back via REST to confirm the precision landed.

Why server_lifecycle: the test manages a real server process. Do not run
concurrently with other test suites.
"""

import time

import pytest
import requests

from proximadb_sdk import CollectionConfig, EmbeddingPrecision, ProximaDBClient

# The release server is started by the ``release_server`` fixture in conftest.py.


@pytest.mark.server_lifecycle
def test_python_sdk_creates_fp16_collection_against_real_server(release_server) -> None:
    """SDK → REST v2 → server → catalog must preserve fp16 end-to-end."""
    client = ProximaDBClient("http://localhost:5678", protocol="rest")

    name = f"py_fp16_{int(time.time() * 1_000_000)}"
    config = CollectionConfig(
        name=name,
        dimension=8,
        canonical_embedding_precision=EmbeddingPrecision.FP16,
    )

    client.create_collection(name=name, config=config)

    # Cross-protocol verification via raw REST so we don't accidentally
    # read the precision from the SDK-side cached config — we want to
    # assert the SERVER persisted fp16.
    resp = requests.get(f"http://localhost:5678/api/v1/collections/{name}", timeout=10)
    assert resp.ok, f"REST GET failed: status={resp.status_code}, body={resp.text}"
    body = resp.json()

    cfg = (body.get("collection") or {}).get("config") or body.get("config")
    assert cfg is not None, f"missing collection.config in body: {body}"

    precision = cfg.get("canonical_embedding_precision")
    # Server renders the proto enum as either the SCREAMING string or the
    # numeric discriminant (Fp16 = 2). Accept either form.
    assert precision in (
        2,
        "EMBEDDING_PRECISION_FP16",
        "FP16",
        "Fp16",
        "fp16",
    ), (
        f"SDK create_collection with canonical_embedding_precision=FP16 must "
        f"persist as Fp16 in the catalog; REST GET returned {precision!r}"
    )
