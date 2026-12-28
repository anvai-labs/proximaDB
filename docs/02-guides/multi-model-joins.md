# Multi-Model Joins

**Query vectors, documents, graphs, and logs together**

!!! warning "Legacy federated syntax"
    The `VECTOR_SEARCH` / `DOCUMENT_QUERY` / `GRAPH_QUERY` / `METRICS` syntax on this page belongs
    to the legacy federated query path that TD-FEDPATH-1 isolates. It is not the product direction:
    vectors, JSON and graph are being brought into standard SQL instead (ADR-096; TD-XMODAL-4).
    What is supported today is decided by the support contract (`docs/SUPPORTED_SURFACE.adoc`).
    `fusion_search` exists on the embedded `proximadb_embedded.ProximaDB`, not on the server SDK
    client; the examples on this page are not yet verified (TD-SDKDOC-1). Federated
    `VECTOR_SEARCH` repeats a collection's first result (TD-FEDVEC-1).

    Since 0.8.1 `FROM` takes one source, sources joined by `JOIN ... ON a.id = b.id`, or, with `LATERAL`, sources
    joined by a comma, `CROSS JOIN` or `JOIN ... ON true`. Every other shape is answered with 400. Before, another
    `ON` was ignored and the sources were joined by `id`.

```mermaid
%%{init: {"theme": "neutral"}}%%
flowchart TB
  subgraph Query["SQL Query"]
    A[SELECT ... FROM<br/>VECTOR_SEARCH]
    B[JOIN DOCUMENT_QUERY]
    C[JOIN GRAPH_QUERY]
  end

  subgraph Execution["Query Decomposer"]
    D[Parse]
    E[Decompose]
    F[Parallel Execute]
    G[Fusion]
  end

  subgraph Results["Fused Result"]
    H[Unified Rows]
  end

  Query --> Execution
  Execution --> Results

  style A fill:#3498db,color:#fff
  style B fill:#9b59b6,color:#fff
  style C fill:#e74c3c,color:#fff
  style G fill:#f39c12,color:#fff
```

---

## Overview

ProximaDB supports cross-model queries in a single SQL statement:

| Model | SQL Function | Use Case |
|-------|--------------|----------|
| **Vector** | `VECTOR_SEARCH()` | Semantic search |
| **Document** | `DOCUMENT_QUERY()` | JSON queries |
| **Graph** | `GRAPH_QUERY()` | Traversals |
| **Observability** | `LOGS()`, `METRICS()` | Telemetry |

---

## Quick Examples

### Vector + Document Join

Find similar products, then fetch their reviews:

```sql
SELECT
    v.product_id,
    v.score AS similarity,
    d.review_text,
    d.rating
FROM VECTOR_SEARCH(
    'products',
    '[0.1, 0.2, ...]',
    10
) AS v
JOIN LATERAL DOCUMENT_QUERY(
    'reviews',
    'product_id = "' || v.product_id || '"'
) AS d ON true
ORDER BY v.score DESC
LIMIT 20;
```

### Graph + Vector Join

Find friends-of-friends, then rank by similarity:

```sql
SELECT
    g2.id,
    v.score AS similarity
FROM GRAPH_QUERY(
    'MATCH (me:User {id: 123})-[:FRIEND]->(friend:User)-[:FRIEND]->(fof:User) RETURN fof.id'
) AS g2
JOIN VECTOR_SEARCH(
    'users',
    '[0.1, 0.2, ...]',
    5
) AS v ON v.id = g2.id
ORDER BY v.score DESC;
```

### Logs + Metrics Join

Refused since 0.8.1. Sources are joined by `id`, and a row of `LOGS` or `METRICS` has none. Query each on its own.

---

## Python SDK

The Python SDK has no method for this syntax. Native cross-modal queries go to
`POST /api/v2/query`; see the query surface table in the support contract.

---

## Fusion Strategies

When joining results from multiple models, choose a fusion strategy:

```mermaid
%%{init: {"theme": "neutral"}}%%
flowchart TB
  subgraph Strategies["Fusion Strategies"]
    A[Intersection]
    B[Union]
    C[RRF]
    D[Weighted]
  end

  A --> A1[Common results]
  B --> B1[All results]
  C --> C1[Reciprocal rank]
  D --> D1[Custom weights]

  style C fill:#27ae60,color:#fff
  style D fill:#e74c3c,color:#fff
```

### Intersection and union

`INTERSECT` and `UNION` are refused with 400. For results that are in both sources, join them by `id`:

```sql
SELECT *
FROM VECTOR_SEARCH('items', ?1, 10) AS v
JOIN DOCUMENT_QUERY('items', 'price < 100') AS d ON v.id = d.id;
```

### Reciprocal Rank Fusion (RRF)

```python
# Combine rankings from multiple sources
results = client.fusion_search(
    queries=[
        {"type": "vector", "collection": "items", "vector": vec, "k": 10},
        {"type": "document", "collection": "items", "query": "sale"}
    ],
    strategy="rrf",  # Reciprocal Rank Fusion
    k=20
)
```

### Weighted Fusion

```python
# Custom weights per source
results = client.fusion_search(
    queries=[
        {"type": "vector", "collection": "items", "vector": vec, "weight": 0.7},
        {"type": "graph", "collection": "items", "query": "...", "weight": 0.3}
    ],
    strategy="weighted",
    k=20
)
```

---

## Performance Tips

### 1. Push Filters Down

```sql
-- Good: Filter at source
SELECT *
FROM VECTOR_SEARCH('items', ?1, 100) AS v
JOIN DOCUMENT_QUERY('docs', 'category = "tech"') AS d ON v.id = d.id

-- Refused since 0.8.1: a subquery in FROM
```

### 2. Limit Subquery Results

```sql
-- Good: Limit each subquery
SELECT *
FROM VECTOR_SEARCH('items', ?1, 10) AS v
JOIN DOCUMENT_QUERY('docs', 'category = "tech"') AS d ON v.id = d.id

-- Avoid: Unbounded joins
SELECT *
FROM VECTOR_SEARCH('items', ?1, 1000) AS v
JOIN DOCUMENT_QUERY('docs') AS d ON v.id = d.id  -- Could be 1M rows!
```

### 3. Use LATERAL Joins

```sql
-- Good: LATERAL for correlated subqueries
SELECT v.item_id, d.content
FROM VECTOR_SEARCH('items', ?1, 10) AS v
JOIN LATERAL DOCUMENT_QUERY('docs', 'id = "' || v.item_id || '"') AS d ON true

-- Better than: Cross join then filter
```

---

## Common Patterns

### RAG (Retrieval-Augmented Generation)

```sql
-- Find relevant docs, then fetch full content
SELECT
    doc_id,
    content,
    score
FROM VECTOR_SEARCH('doc_chunks', ?1, 5) AS v
JOIN LATERAL DOCUMENT_QUERY(
    'documents',
    'id = "' || v.doc_id || '"'
) AS d ON true;
```

### Social Recommendations

```sql
-- Friends' purchases + semantic similarity
SELECT DISTINCT
    p.id,
    v.score
FROM GRAPH_QUERY(
    'MATCH (me:User {id: 123})-[:FRIEND]->(f:User)-[:BOUGHT]->(p:Product) RETURN p.id'
) AS p
JOIN VECTOR_SEARCH('products', ?1, 10) AS v ON v.id = p.id;
```

### Anomaly Detection

```sql
-- Unusual log patterns
SELECT * FROM LOGS('logs') WHERE message LIKE '%timeout%';
```

### Knowledge Graph + Semantic Search

```sql
-- Find related entities by structure + meaning
SELECT
    e2.id,
    v.score AS semantic_similarity
FROM GRAPH_QUERY(
    'MATCH (e1:Entity)-[rel:RELATED_TO]->(e2:Entity) RETURN e2.id'
) AS e2
JOIN VECTOR_SEARCH('entities', ?1, 5) AS v ON v.id = e2.id;
```

---

## SQL Extensions Reference

### VECTOR_SEARCH()

```sql
VECTOR_SEARCH(
    collection_name,  -- Text
    query_vector,      -- Array or string representation
    k,                 -- Integer
    filter             -- Optional: JSON filter
)
```

**Returns**: `table (id, score, metadata)`

### DOCUMENT_QUERY()

```sql
DOCUMENT_QUERY(
    collection_name,  -- Text
    query             -- JSON path expression
)
```

**Returns**: `table (id, content, metadata)`

### GRAPH_QUERY()

```sql
GRAPH_QUERY(
    graph_name,  -- Text
    pattern      -- Cypher-like pattern
)
```

**Returns**: `table (nodes, edges, paths)`

### LOGS()

```sql
LOGS(
    log_stream,  -- Text
    filter       -- Optional: filter expression
)
```

**Returns**: `table (timestamp, level, message, metadata)`

### METRICS()

```sql
METRICS(
    metric_name,  -- Text
    filter        -- Optional: filter expression
)
```

**Returns**: `table (timestamp, value, labels)`

---

## Best Practices

1. **Start simple**: Single-model query first, add joins later
2. **Push filters down**: Filter at source, not after join
3. **Limit results**: Always use `LIMIT` on subqueries
4. **Use LATERAL**: For correlated subqueries
5. **Monitor performance**: Check query plan with `EXPLAIN`

---

## Next Steps

- [Vector Search](./vector-search.md) - Vector search deep dive
- [Graph API](../03-api-reference/graph.adoc) - Graph patterns
- [REST API](../03-api-reference/rest.adoc) - Document and JSON APIs
- [API Reference](../03-api-reference/index.md) - Full reference

---

*Need help?* [GitHub Issues](https://github.com/anvai-labs/proximaDB/issues)
