"""``insert_vectors`` / ``upsert_vectors`` live once on ``RecordOpsMixin``.

The REST, gRPC and embedded adapters each carried a byte-identical copy of the
two compatibility aliases, each wrapping
``self._batch_to_vector_response(self.insert_records(...) / self.upsert_records(...))``.
The mixin already owns both helpers, so the aliases moved onto it. These tests
pin that every adapter still resolves the aliases (and still satisfies the
abstract contract) through the mixin, with each adapter's MRO unchanged, and
that the aliases keep mapping ``BatchResult`` to ``VectorOperationResponse``.
"""

from __future__ import annotations

import pytest

from proximadb_sdk.adapters.base import BaseProtocolAdapter, RecordOpsMixin
from proximadb_sdk.adapters.embedded_adapter import EmbeddedProtocolAdapter
from proximadb_sdk.adapters.grpc_adapter import GrpcProtocolAdapter
from proximadb_sdk.adapters.rest_adapter import RestProtocolAdapter
from proximadb_sdk.models import BatchResult, VectorOperationResponse

ADAPTERS = [RestProtocolAdapter, GrpcProtocolAdapter, EmbeddedProtocolAdapter]

# MROs captured before the copies were removed — bases did not change.
EXPECTED_MRO = {
    RestProtocolAdapter: [
        "RestProtocolAdapter",
        "RecordOpsMixin",
        "SyncGraphDelegations",
        "BaseProtocolAdapter",
        "ABC",
        "object",
    ],
    GrpcProtocolAdapter: [
        "GrpcProtocolAdapter",
        "RecordOpsMixin",
        "SyncGraphDelegations",
        "BaseProtocolAdapter",
        "ABC",
        "object",
    ],
    EmbeddedProtocolAdapter: [
        "EmbeddedProtocolAdapter",
        "RecordOpsMixin",
        "BaseProtocolAdapter",
        "ABC",
        "object",
    ],
}


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda c: c.__name__)
def test_vector_aliases_resolve_through_the_mixin(adapter):
    for name in ("insert_vectors", "upsert_vectors"):
        # No adapter-local copy remains; the class attribute IS the mixin's.
        assert name not in adapter.__dict__
        assert getattr(adapter, name) is RecordOpsMixin.__dict__[name]
        # The abstract contract is still satisfied (no longer abstract).
        assert name not in adapter.__abstractmethods__
    assert issubclass(adapter, BaseProtocolAdapter)


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda c: c.__name__)
def test_adapter_mro_is_unchanged(adapter):
    assert [c.__name__ for c in adapter.__mro__] == EXPECTED_MRO[adapter]


def test_mixin_aliases_wrap_the_record_native_calls():
    class _Fake(RecordOpsMixin):
        def __init__(self):
            self.calls = []

        def insert_records(self, collection_id, records, **kwargs):
            self.calls.append(("insert", collection_id, records, kwargs))
            return BatchResult(success=1, inserted_ids=["a"])

        def upsert_records(self, collection_id, records, **kwargs):
            self.calls.append(("upsert", collection_id, records, kwargs))
            return BatchResult(success=0, inserted_ids=[], errors=["bad row"])

    fake = _Fake()
    out = fake.insert_vectors("c", [{"id": "a"}], tenant="t")
    assert fake.calls == [("insert", "c", [{"id": "a"}], {"tenant": "t"})]
    assert isinstance(out, VectorOperationResponse)
    assert out.operation == "INSERT"
    assert out.vector_ids == ["a"]
    assert out.error_message is None

    out = fake.upsert_vectors("c", [])
    assert fake.calls[-1][0] == "upsert"
    assert out.operation == "UPSERT"
    assert out.vector_ids == []
    assert out.error_message == "bad row"
