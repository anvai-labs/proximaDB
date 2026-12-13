"""Both historical test import paths use the same offline-safe helpers."""

from ..performance import bert_embedding_utils as perf
from ..utils import bert_embedding_utils as shared


def test_performance_and_shared_helpers_agree(monkeypatch):
    for name in (
        "generate_text_corpus",
        "create_query_texts",
        "create_bert_embeddings",
        "create_deterministic_embedding",
        "convert_corpus_to_vectors",
        "test_embedding_quality",
    ):
        assert getattr(perf, name) is getattr(shared, name)
    monkeypatch.setattr(shared, "embed_text", lambda text, dim: [len(text)] * dim)
    corpus = perf.generate_text_corpus(3)
    vectors = perf.convert_corpus_to_vectors(corpus, dimension=4)
    assert len(vectors) == 3
    for doc, vector in zip(corpus, vectors, strict=True):
        assert vector["id"] == doc["id"]
        assert vector["vector"] == [len(doc["text"])] * 4
        assert vector["metadata"]["category"] == doc["category"]
