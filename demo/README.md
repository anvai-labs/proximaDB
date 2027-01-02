# ProximaDB demos

Each of these has its own page with the steps, and starts from its own `run.sh` or compose file:

| Demo | Shows |
|---|---|
| [agent-memory](agent-memory/README.md) | Memory for an agent: store, recall by meaning, filter |
| [data-engineering](data-engineering/README.adoc) | Tables, publishing to Parquet, and joins across models, in SQL |
| [montecarlo-sql](montecarlo-sql/README.adoc) | A Monte Carlo pricing function called from SQL |
| [verticals](verticals/README.adoc) | Worked domain examples: fraud, claims, markets, manufacturing and others |

What is Supported, Beta or Experimental is said in the
[support contract](../docs/SUPPORTED_SURFACE.adoc), not by a demo.

**The other scripts here are older and most of them do not run today:** `quickstart/`,
`showcases/`, `benchmarks/`, `validation/` and the scripts at the top of this folder. Most import
the former package name `proximadb`, or call REST routes that were removed. Repairing or removing
them is [TD-EXAMPLES-1](../docs/10-quality/td/TD-EXAMPLES-1-example-and-demo-scripts-that-cannot-start.adoc).

For a first run of the server, use the [quick start](../README.adoc#_quick_start) in the main README.
