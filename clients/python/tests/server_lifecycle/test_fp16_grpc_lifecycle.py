"""End-to-end fp16 collection validation through the **Python SDK over
gRPC** against a real ProximaDB server.

Closes the cross-language gRPC gap: today the Python gRPC adapter
(`adapters/grpc_adapter.py::create_collection`) and the sync protocol
layer (`protocols/grpc_sync.py::create_collection`) build the proto
`CollectionConfig` by hand and silently drop
`canonical_embedding_precision`. This is a real bug — the field reaches
the wire from REST but not from gRPC.

TDD: this test asserts the catalog row reports Fp16 after a Python SDK
gRPC `create_collection` call with `EmbeddingPrecision.FP16`. Should fail
until both layers forward the field.
"""

import time

import pytest
import requests

from proximadb_sdk import CollectionConfig, EmbeddingPrecision, ProximaDBClient

# The release server is started by the ``release_server`` fixture in conftest.py.


@pytest.mark.server_lifecycle
def test_python_sdk_creates_fp16_collection_via_grpc(release_server) -> None:
    """SDK → gRPC → server → catalog must preserve fp16 end-to-end."""
    client = ProximaDBClient("grpc://localhost:5679", protocol="grpc")

    name = f"py_grpc_fp16_{int(time.time() * 1_000_000)}"
    config = CollectionConfig(
        name=name,
        dimension=8,
        canonical_embedding_precision=EmbeddingPrecision.FP16,
    )

    client.create_collection(name=name, config=config)

    # Cross-protocol verification via REST — we want the SERVER's record.
    resp = requests.get(f"http://localhost:5678/api/v1/collections/{name}", timeout=10)
    assert resp.ok, f"REST GET failed: status={resp.status_code}, body={resp.text}"
    body = resp.json()

    cfg = (body.get("collection") or {}).get("config") or body.get("config")
    assert cfg is not None, f"missing collection.config in body: {body}"

    precision = cfg.get("canonical_embedding_precision")
    assert precision in (
        2,
        "EMBEDDING_PRECISION_FP16",
        "FP16",
        "Fp16",
        "fp16",
    ), (
        f"SDK gRPC create_collection with EmbeddingPrecision.FP16 must persist "
        f"as Fp16 in the catalog; REST GET returned {precision!r}"
    )
