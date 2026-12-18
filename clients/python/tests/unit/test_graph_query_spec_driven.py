"""Rule-15: graph ``query_nodes`` / ``query_edges`` go through the spec-driven seam.

The two xCatalog v2 graph-query operations used to build their requests by hand
(``self._http_client.post(f"/api/v2/graphs/{graph_id}/query/nodes", json=...)``
followed by ``raise_for_status()``), bypassing the ``_make_request`` seam every
other REST operation uses. That skipped the facade's retries, compression,
central error mapping and ``success=false`` guard, and re-hand-coded the
method/URL instead of deriving them from the generated OpenAPI operation.

These tests pin:
  * the ``_rest_codegen`` descriptor is ``POST`` + the spec's path template with
    the facade's body verbatim — no generated-model round-trip, because the
    generated ``GraphNodeQuery``/``GraphEdgeQuery`` default ``limit=100`` while
    the facade omits ``limit`` when the caller passes ``None``;
  * ``rest_sync.ProximaDBClient.query_nodes`` / ``query_edges`` send through
    ``_make_request`` and never touch ``_http_client`` directly;
  * a server error surfaces as the mapped ``ProximaDBError``, as for every
    other REST operation.
"""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

import proximadb_sdk

if not proximadb_sdk.__file__.startswith(str(Path(__file__).resolve().parents[2])):
    pytest.skip(
        f"tests the worktree SDK, but {proximadb_sdk.__file__} won the import; "
        "run with PYTHONPATH=<worktree>/clients/python/src",
        allow_module_level=True,
    )

from proximadb_sdk.exceptions import ProximaDBError, ServerError  # noqa: E402
from proximadb_sdk.protocols import _rest_codegen, rest_sync  # noqa: E402


class _FakeResponse:
    def __init__(self, data: dict):
        self._data = data

    def json(self) -> dict:
        return self._data


class _SeamRecorder:
    """Records ``_make_request`` calls; refuses any direct ``_http_client`` use."""

    def __init__(self, response: dict):
        self.response = response
        self.calls: list[tuple[str, str, dict]] = []

    def __call__(self, method: str, endpoint: str, **kwargs) -> _FakeResponse:
        self.calls.append((method, endpoint, kwargs))
        return _FakeResponse(self.response)


def _client(seam: _SeamRecorder, monkeypatch) -> rest_sync.ProximaDBClient:
    client = rest_sync.ProximaDBClient(url="http://testserver")
    monkeypatch.setattr(client, "_make_request", seam)

    def _no_direct_http(*_args, **_kwargs):
        raise AssertionError("bypassed the _make_request seam")

    monkeypatch.setattr(client._http_client, "post", _no_direct_http)
    monkeypatch.setattr(client._http_client, "request", _no_direct_http)
    return client


# ---------------------------------------------------------------------------
# _rest_codegen descriptor — method + URL from the generated operation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,segment",
    [("query_nodes", "nodes"), ("query_edges", "edges")],
)
def test_graph_query_descriptor_binds_spec_method_and_path(name, segment):
    op = getattr(_rest_codegen, name)
    body = {"labels": ["Person"], "properties": {"name": "Ada"}, "limit": 7}
    call = op("social", body)
    assert call.method == "POST"
    assert call.endpoint == f"/api/v2/graphs/social/query/{segment}"
    # The facade's body is sent verbatim (no generated-model round-trip).
    assert call.json == body
    assert call.params is None


def test_graph_query_descriptor_path_follows_the_generated_operation():
    # The generated op percent-encodes the path parameter (``quote(..., safe="")``);
    # binding through it is what keeps the URL spec-driven rather than re-hand-coded.
    call = _rest_codegen.query_nodes("tenant/graph", {"labels": [], "properties": {}})
    assert call.endpoint == "/api/v2/graphs/tenant%2Fgraph/query/nodes"


def test_graph_query_descriptor_does_not_inject_the_model_default_limit():
    # GraphNodeQuery/GraphEdgeQuery default ``limit=100``; the facade's body
    # (limit omitted) must reach the wire unchanged rather than gain a limit.
    body = {"labels": [], "properties": {}}
    call = _rest_codegen.query_nodes("g", body)
    assert "limit" not in call.json


# ---------------------------------------------------------------------------
# rest_sync.query_nodes / query_edges — through the seam, body verbatim
# ---------------------------------------------------------------------------


def test_query_nodes_goes_through_make_request(monkeypatch):
    seam = _SeamRecorder(
        {"success": True, "data": {"items": [{"id": "n1"}], "has_more": True}}
    )
    client = _client(seam, monkeypatch)

    result = client.query_nodes(
        labels=["Person"], properties={"k": "v"}, graph_id="social"
    )

    assert len(seam.calls) == 1
    method, endpoint, kwargs = seam.calls[0]
    assert method == "POST"
    assert endpoint == "/api/v2/graphs/social/query/nodes"
    # limit/offset omitted when the caller passes None — no model default leaks in.
    assert kwargs["json"] == {"labels": ["Person"], "properties": {"k": "v"}}
    assert "params" not in kwargs
    # Response handling is unchanged (v2 paginated envelope unwrapped).
    assert result == {
        "success": True,
        "nodes": [{"id": "n1"}],
        "total_count": 1,
        "has_more": True,
        "next_token": None,
    }


def test_query_nodes_passes_limit_and_offset_when_given(monkeypatch):
    seam = _SeamRecorder({"success": True, "data": []})
    client = _client(seam, monkeypatch)

    client.query_nodes(limit=5, offset=10, graph_id="g")

    assert seam.calls[0][2]["json"] == {
        "labels": [],
        "properties": {},
        "limit": 5,
        "offset": 10,
    }


def test_query_edges_goes_through_make_request(monkeypatch):
    seam = _SeamRecorder(
        {"success": True, "data": {"items": [{"id": "e1"}], "has_more": False}}
    )
    client = _client(seam, monkeypatch)

    result = client.query_edges(
        edge_type="KNOWS", from_node_id="a", to_node_id="b", graph_id="social"
    )

    assert len(seam.calls) == 1
    method, endpoint, kwargs = seam.calls[0]
    assert method == "POST"
    assert endpoint == "/api/v2/graphs/social/query/edges"
    assert kwargs["json"] == {
        "edge_type": "KNOWS",
        "properties": {},
        "from_node_id": "a",
        "to_node_id": "b",
    }
    assert result == {
        "success": True,
        "edges": [{"id": "e1"}],
        "total_count": 1,
        "has_more": False,
        "next_token": None,
    }


def test_query_edges_omits_optional_endpoints_and_limit(monkeypatch):
    seam = _SeamRecorder({"success": True, "data": []})
    client = _client(seam, monkeypatch)

    client.query_edges(graph_id="g")

    assert seam.calls[0][2]["json"] == {"edge_type": "", "properties": {}}


# ---------------------------------------------------------------------------
# The seam's central error mapping now applies (real _make_request, mock HTTP)
# ---------------------------------------------------------------------------


def _http_mock_client(handler) -> rest_sync.ProximaDBClient:
    client = rest_sync.ProximaDBClient(url="http://testserver")
    client._http_client = httpx.Client(
        base_url="http://testserver", transport=httpx.MockTransport(handler)
    )
    return client


@pytest.mark.parametrize(
    "op,segment", [("query_nodes", "nodes"), ("query_edges", "edges")]
)
def test_graph_query_server_error_is_mapped_through_the_seam(op, segment):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == f"/api/v2/graphs/g/query/{segment}"
        return httpx.Response(
            500, json={"error": {"type": "internal", "message": "boom", "code": 13}}
        )

    client = _http_mock_client(handler)
    # 500 maps through the shared status-to-exception table (map_http_error).
    with pytest.raises(ServerError):
        getattr(client, op)(graph_id="g")


@pytest.mark.parametrize(
    "op,segment", [("query_nodes", "nodes"), ("query_edges", "edges")]
)
def test_graph_query_success_false_body_raises_through_the_seam(op, segment):
    # Before the seam, 200 + {"success": false} returned an empty result set (the
    # swallow-disease class fixed centrally in #2490). Routing through
    # _make_request converts it to an error; pin that the guard actually fires.
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"success": False, "message": "graph backend unavailable"}
        )

    client = _http_mock_client(handler)
    with pytest.raises(ProximaDBError, match="graph backend unavailable"):
        getattr(client, op)(graph_id="g")
