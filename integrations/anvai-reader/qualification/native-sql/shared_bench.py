"""Resolve the repository's pinned workload and comparison helpers."""

import sys
from importlib import import_module
from pathlib import Path

BENCH = Path(__file__).resolve().parents[4] / "scripts" / "bench"
sys.path.insert(0, str(BENCH))
try:
    sql_corpus = import_module("sql_corpus")
    _checks = import_module("verify_open_table_tpc_results")
    _fixture = import_module("build_open_table_tpc_fixture")
finally:
    sys.path.pop(0)
check_order = _checks.check_order
verify_query = _checks.verify_query
SUITES = _fixture.SUITES
export_queries = _fixture.export_queries
