"""``ProximaDBClientV1`` warns on construction, like ``ProximaDBClientLegacy``.

TD-SDK-3 made the package-level ``ProximaDBClient`` the v2 client and kept the
legacy unified client behind a ``DeprecationWarning``; the v1 *protocol* client
(``client_v1.ProximaDBClientV1``) had no such warning. Its constructor now emits
the equivalent one, pointing at ``ProximaDBClient`` (v2) and attributed to the
caller (``stacklevel=2``).
"""

from __future__ import annotations

import pytest

from proximadb_sdk.client_v1 import ProximaDBClientV1, create_client_v1


def test_client_v1_construction_warns_with_the_v2_pointer():
    with pytest.warns(DeprecationWarning) as record:
        ProximaDBClientV1(url="http://testserver", protocol="rest")

    messages = [str(w.message) for w in record if w.category is DeprecationWarning]
    assert any(
        m.startswith("ProximaDBClientV1 (the v1 protocol client) is deprecated")
        and "ProximaDBClient (the v2 client)" in m
        for m in messages
    ), messages
    # Attributed to the caller, not to client_v1 internals.
    ours = [w for w in record if w.category is DeprecationWarning]
    assert ours[0].filename == __file__


def test_client_v1_does_not_warn_twice_per_construction():
    with pytest.warns(DeprecationWarning) as record:
        ProximaDBClientV1(url="http://testserver")
    assert len([w for w in record if "ProximaDBClientV1" in str(w.message)]) == 1


def test_create_client_v1_helper_warns_too():
    with pytest.warns(DeprecationWarning) as record:
        create_client_v1(url="http://testserver", protocol="rest")
    ours = [w for w in record if w.category is DeprecationWarning]
    assert len(ours) == 1, [str(w.message) for w in ours]
    assert "deprecated" in str(ours[0].message)
    assert "ProximaDBClient (the v2 client)" in str(
        ours[0].message
    ) or "v2 client" in str(ours[0].message)
    # Attributed to the caller of the factory, not to the SDK-internal
    # construction site inside create_client_v1 itself.
    assert ours[0].filename == __file__
