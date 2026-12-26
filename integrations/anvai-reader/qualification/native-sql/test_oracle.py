"""Test an actual private PostgreSQL process when a local build is supplied."""
import os
import tempfile
import unittest
from pathlib import Path

import duckdb

from evidence import csv_rows, sql_corpus
from oracle import execute, load, sql_options
from pg_schema import postgres
from prepare import signature


class OracleTest(unittest.TestCase):
    def test_statement_limit_and_join_settings_are_explicit(self):
        self.assertIn("statement_timeout=1800000",sql_options("pg103"))
        self.assertIn("enable_nestloop=off",sql_options("pg103"))
        self.assertIn("enable_nestloop=on",sql_options("h22"))

    @unittest.skipUnless(os.getenv("STOCK19"),"set STOCK19 for a local PostgreSQL 19 build")
    def test_one_process_preserves_csv_and_errors_and_refuses_a_duplicate(self):
        stock=Path(os.environ["STOCK19"])
        with tempfile.TemporaryDirectory() as where, duckdb.connect() as db:
            path=Path(where)
            db.execute("CREATE TABLE t(k BIGINT,v VARCHAR)")
            db.execute("INSERT INTO t VALUES (1,'a,b'),(2,NULL),(2,'')")
            tables,counts=signature(db)
            with postgres(stock,path) as (env,scratch):
                env["PGOPTIONS"]=sql_options("pg103")
                load(stock,env,scratch,db,tables,counts,False)
                def case(sql,i=1):
                    return dict(sha=sql_corpus.digest(sql.encode()),suite="pg103",id=i,sql=sql)
                good=case("SELECT * FROM t ORDER BY k,v")
                info=execute(stock,env,path,1,good)
                self.assertTrue(info["ok"])
                self.assertEqual(csv_rows(path/"q001.csv")[1],[["1","a,b"],["2",""],["2",None]])
                with self.assertRaises(FileExistsError):
                    execute(stock,env,path,1,good)
                bad=execute(stock,env,path,1,case("SELECT 1/0",2))
                self.assertFalse(bad["ok"])
                self.assertIn("division by zero",bad["error"])
