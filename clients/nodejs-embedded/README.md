# ProximaDB client for TypeScript and Node.js

A client for a running ProximaDB server, over its REST API. Node.js 22.12 or newer.

The folder is called `nodejs-embedded` for historical reasons: this package does not contain the
database. The in-process Node binding (the `nodejs` feature of `crates/binding/proximadb-embedded`)
is frozen and not published ([ADR-105](../../docs/12-design/adr/ADR-105-product-shape-reconcile-one-identity-and-its-gates.adoc)).

## Install

```bash
npm install @anvailabs/proximadb-client
```

## Use

```typescript
import { connect, StorageEngine } from "@anvailabs/proximadb-client";

const client = connect("http://localhost:5678");

await client.createCollection("docs").dimension(3).engine(StorageEngine.Sst).execute();

await client
  .collection("docs")
  .insert()
  .id("v1")
  .vector([0.1, 0.2, 0.3])
  .meta("category", "tech")
  .execute();

const results = await client
  .collection("docs")
  .search()
  .vector([0.1, 0.2, 0.3])
  .topK(10)
  .filterEq("category", "tech")
  .execute();
```

`src/index.ts` lists everything the package exports. Which server features are Supported, Beta or
Experimental is said in the [support contract](../../docs/SUPPORTED_SURFACE.adoc).

## Build and test

```bash
npm ci
npm run build   # TypeScript to dist/
npm test
```

The REST layer is generated from `docs/openapi/proximadb-openapi.yaml` (`npm run gen-sdk`).

## License

Apache License 2.0
