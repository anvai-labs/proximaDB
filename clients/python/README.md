# proximadb

Python client SDK for **ProximaDB**, a SQL-first context engine on object storage: vectors, JSON
documents, graphs and SQL over one record. What is Supported, Beta or Experimental is said in the
[support contract](https://github.com/anvai-labs/proximaDB/blob/develop/docs/SUPPORTED_SURFACE.adoc).

- **Distribution:** `proximadb` (PyPI) · **import:** `proximadb_sdk`
- **In-process engine:** `proximadb_embedded` (native PyO3 wheels) — `pip install 'proximadb[embedded]'`

> **Versions 0.6.1 and 0.7.0 can lose acknowledged writes, and 0.7.0 can leave rows
> out of a filtered search.** Read
> [the 0.7.0 data-loss warning](https://github.com/anvai-labs/proximaDB/issues/2851)
> before you store data you cannot load again.

## Install

```bash
pip install proximadb                 # client SDK (REST/gRPC/Flight)
pip install 'proximadb[embedded]'     # + in-process native engine (no server)
pip install 'proximadb[embeddings]'   # + local embedding providers
```

Extras compose, e.g. `pip install 'proximadb[embeddings,langchain,llama_index]'`. Arrow Flight also
needs `pip install pyarrow`.

## Quickstart

```python
from proximadb_sdk import ProximaDBClient, Protocol

client = ProximaDBClient(url="http://localhost:5678", protocol=Protocol.REST)
client.create_collection("docs", dimension=384)
client.insert("docs", vectors=[...], ids=[...])
hits = client.search("docs", vector=[...], top_k=5)
```

Embedded (in-process, no server):

```python
from proximadb_embedded import ProximaDB  # requires the [embedded] extra

db = ProximaDB(data_dirs="./data")
```

## Transports

The SDK speaks REST, gRPC and Arrow Flight on the server's port 5678. For SQL, use a PostgreSQL
driver on port 5433; the SDK does not wrap it. The REST surface
is generated from the canonical OpenAPI spec behind an ergonomic facade.

## License

Apache-2.0.
