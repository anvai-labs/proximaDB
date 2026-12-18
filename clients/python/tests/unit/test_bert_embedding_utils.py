"""Behaviour pins for the shared offline test helpers in `tests/utils/bert_embedding_utils.py`.

These functions used to be pinned only indirectly (a test asserting that two import
paths exposed the same objects). What the integration helpers actually rely on is the
*behaviour*: corpus structure, stable ids, deterministic vectors, metadata passthrough.
`embed_text` is monkeypatched so the pins hold in every environment (no model, no
network) — the same seam the historical helper tests used.
"""

import numpy as np
import pytest

from ..utils import bert_embedding_utils as helpers


@pytest.fixture
def stub_embed(monkeypatch):
    """Deterministic stand-in for the embedding backend (mirrors the module's
    offline fallback contract: same text in, same vector out)."""

    def _embed(text, dim):
        return [float(len(text))] * dim

    monkeypatch.setattr(helpers, "embed_text", _embed)
    return _embed


def test_generate_text_corpus_structure_and_stable_ids():
    corpus = helpers.generate_text_corpus(6)
    assert len(corpus) == 6
    ids = [doc["id"] for doc in corpus]
    assert len(set(ids)) == 6
    for doc in corpus:
        assert doc["text"]
        assert doc["category"]
        assert doc["subcategory"].startswith(doc["category"])
        assert doc["word_count"] == len(doc["text"].split())
        assert doc["char_count"] == len(doc["text"])
    # texts repeat deterministically for the same size (only timestamps move)
    again = helpers.generate_text_corpus(6)
    assert [d["text"] for d in again] == [d["text"] for d in corpus]
    assert [d["category"] for d in again] == [d["category"] for d in corpus]


def test_query_texts_carry_expected_categories():
    queries = helpers.create_query_texts()
    assert queries
    for query in queries:
        assert query["text"]
        assert query["expected_category"]


def test_deterministic_embedding_shape_and_stability(stub_embed):
    first = helpers.create_deterministic_embedding("same text", dimension=16)
    second = helpers.create_deterministic_embedding("same text", dimension=16)
    other = helpers.create_deterministic_embedding("other text", dimension=16)
    assert isinstance(first, np.ndarray)
    assert first.shape == (16,)
    assert first.tolist() == second.tolist()
    assert first.tolist() != other.tolist()


def test_convert_corpus_to_vectors_passes_ids_and_metadata(stub_embed):
    corpus = helpers.generate_text_corpus(3)
    vectors = helpers.convert_corpus_to_vectors(corpus, dimension=4)
    assert len(vectors) == 3
    for doc, vector in zip(corpus, vectors, strict=True):
        assert vector["id"] == doc["id"]
        assert vector["vector"] == [float(len(doc["text"]))] * 4
        assert vector["metadata"]["category"] == doc["category"]
        assert vector["metadata"]["subcategory"] == doc["subcategory"]
        assert vector["metadata"]["doc_index"] == doc["doc_index"]
        assert vector["metadata"]["word_count"] == doc["word_count"]
