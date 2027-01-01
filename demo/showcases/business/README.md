# Business demos

`hybrid_pov.py` stores entities with vectors and relations through the REST entity routes. The other
three scripts (`ecommerce_pov.py`, `fraud_pov.py`, `customer360_pov.py`) do not start today: they
import the former package name `proximadb`
([TD-EXAMPLES-1](../../../docs/10-quality/td/TD-EXAMPLES-1-example-and-demo-scripts-that-cannot-start.adoc)).

```bash
pip install httpx numpy sentence-transformers
cargo run --release --bin proximadb-server          # from the repository root
python3 demo/showcases/business/hybrid_pov.py       # in another terminal
```

For demos that are kept up to date, see [demo/README.md](../../README.md).
