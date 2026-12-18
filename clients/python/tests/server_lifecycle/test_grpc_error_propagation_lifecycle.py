"""Verify the Python SDK propagates server-side gRPC errors instead of
silently returning a fake-success Collection.

Pre-fix bug: `unified_client.create_collection` catches *any* exception
from the adapter and falls back to building an in-memory Collection from
the request, masking real server-side rejections (INVALID_ARGUMENT,
ALREADY_EXISTS, INTERNAL, etc.). The user gets a Collection object back
and assumes success when the catalog never wrote a row.

This test forces a server-side rejection (dimension exceeds the
1,000,000 cap enforced by CollectionService) and asserts the SDK raises
instead of pretending success.
"""

import time

import pytest
import requests

from proximadb_sdk import (
    CollectionConfig,
    EmbeddingPrecision,
    ProximaDBClient,
    ProximaDBError,
)

# The release server is started by the ``release_server`` fixture in conftest.py.


@pytest.mark.server_lifecycle
def test_grpc_server_side_error_must_propagate_not_swallow(release_server) -> None:
    """Server-side INVALID_ARGUMENT on dimension must raise, not return fake.

    The server's CollectionService rejects dimension > 1,000,000 with
    INVALID_DIMENSION. The SDK MUST surface this; today it returns a
    fake locally-built Collection and the caller never sees the error.
    """
    client = ProximaDBClient("grpc://localhost:5679", protocol="grpc")

    name = f"err_propagate_{int(time.time() * 1_000_000)}"
    # model_construct bypasses pydantic's `le=65536` check on dimension so
    # we can put oversized data on the wire — what we actually want to
    # test is the server's INVALID_DIMENSION response reaching the user.
    config = CollectionConfig.model_construct(
        name=name,
        dimension=2_000_000,  # exceeds the server's 1,000,000 cap
        canonical_embedding_precision=EmbeddingPrecision.FP16,
    )

    with pytest.raises(ProximaDBError):
        client.create_collection(name=name, config=config)

    # And the catalog must NOT have a row — the SDK must not have
    # back-doored a successful response from a failed request.
    resp = requests.get(f"http://localhost:5678/api/v1/collections/{name}", timeout=5)
    body = resp.json() if resp.ok else {}
    # Server returns success=false + collection=null when not found via the
    # legacy v1 GET; either that or 404 is acceptable. The collection must
    # NOT exist.
    if resp.ok:
        assert (
            body.get("success") is False or body.get("collection") is None
        ), f"server-rejected create should leave no catalog row; got: {body}"
    else:
        assert resp.status_code in (
            404,
        ), f"unexpected REST GET status: {resp.status_code}"
