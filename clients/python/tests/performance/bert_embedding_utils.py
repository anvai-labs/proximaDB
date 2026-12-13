"""Preserve the performance module and its CLI using the shared helpers."""

from ..utils.bert_embedding_utils import (
    convert_corpus_to_vectors,
    create_bert_embeddings,
    create_deterministic_embedding,
    create_query_texts,
    generate_text_corpus,
    main,
    test_embedding_quality,
)

__all__ = [
    "convert_corpus_to_vectors",
    "create_bert_embeddings",
    "create_deterministic_embedding",
    "create_query_texts",
    "generate_text_corpus",
    "test_embedding_quality",
]

if __name__ == "__main__":
    main()
