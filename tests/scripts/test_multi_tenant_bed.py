"""Regression tests for scripts/bench/multi_tenant_bed.py (SC6 2c harness fixes)."""

from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/bench"))
import multi_tenant_bed as bed


class _RecordingServer:
    """Loopback HTTP stub capturing received paths and headers."""

    def __init__(self, handler_fn):
        self.requests: list[tuple[str, str, dict[str, str]]] = []
        self._handler_fn = handler_fn
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                parent.requests.append(
                    ("GET", self.path, {k.lower(): v for k, v in self.headers.items()})
                )
                status, content_type, body = parent._handler_fn(
                    "GET", self.path, self.headers
                )
                payload = body.encode("utf-8") if isinstance(body, str) else body
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self._httpd.server_address
        return f"http://{host}:{port}"

    def __enter__(self) -> _RecordingServer:
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


class TestMultiTenantBedHarness(unittest.TestCase):
    def test_write_config_emits_valid_multi_tenant_security_and_disables_pgwire(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "config.toml"
            pool = {
                "id": bed.POOL_ID,
                "path": str(root / "pool"),
                "allocatable_bytes": 3 << 30,
                "tenant_limit_bytes": 3 << 30,
                "overhead_factor": 0.1,
                "default_grant_bytes": 1 << 30,
                "idle_reclaim_secs": 120,
                "idle_reclaim_min_lifetime_secs": 60,
                "warm_bandwidth_mib_per_s": 64,
                "dram_budget_bytes": None,
            }
            bed.write_config(
                path=cfg_path,
                root=root,
                data_dir=root / "data",
                port=5995,
                storage_url=f"file://{root / 'objects'}",
                write_buffer_mb=512,
                pool=pool,
            )
            parsed = tomllib.loads(cfg_path.read_text())

        self.assertEqual(parsed["server"]["tenant"]["mode"], "multi_tenant")
        self.assertIs(parsed["security"]["enabled"], True)
        self.assertEqual(parsed["security"]["mode"], "development")
        self.assertEqual(
            parsed["security"]["tenant"]["header_trust"], "authenticated-only"
        )

        auth = parsed["security"]["authentication"]
        self.assertIs(auth["enabled"], True)
        self.assertEqual(auth["methods"], ["api_key"])
        self.assertIs(auth["jwt"]["enabled"], False)
        self.assertEqual(auth["jwt"]["secret"], "")
        api_keys = auth["api_keys"]
        self.assertEqual(api_keys[bed.DEFAULT_API_KEY]["tenant_id"], "default")
        for tenant, key in bed.API_KEY_BY_TENANT.items():
            self.assertEqual(api_keys[key]["tenant_id"], tenant)

        # Required non-optional SecurityConfig sections are present.
        for section in ("rbac", "audit", "tls", "compliance"):
            self.assertIn(section, parsed["security"])

        # REST-only bed disables pgwire (TD-PGWIRE-AUTH-1 boot gate).
        self.assertIs(parsed["api"]["enable_pgwire"], False)
        self.assertNotIn("pg_port", parsed["api"])

    def test_bench_api_key_rejects_unknown_tenant(self) -> None:
        self.assertEqual(bed.bench_api_key(None), bed.DEFAULT_API_KEY)
        self.assertEqual(bed.bench_api_key("default"), bed.DEFAULT_API_KEY)
        self.assertEqual(bed.bench_api_key("sc6-perf-a"), "sc6-key-a")
        with self.assertRaises(bed.BedError):
            bed.bench_api_key("unknown-tenant")

    def test_http_and_prometheus_helpers_stamp_api_key_scheme(self) -> None:
        def handler(_method: str, path: str, _headers: object) -> tuple[int, str, str]:
            if path == "/metrics/prometheus":
                body = (
                    'proximadb_object_store_gets_total{collection="c1"} 7\n'
                    'proximadb_wal_size_bytes{collection="col-1"} 42\n'
                )
                return 200, "text/plain", body
            if path == "/api/v2/collections/__liveness__":
                return 404, "application/json", json.dumps({"error": "not found"})
            return 200, "application/json", json.dumps({"ok": True})

        with _RecordingServer(handler) as stub:
            res = bed.request_json(stub.url + "/ping", tenant="sc6-perf-a")
            self.assertEqual(res, {"ok": True})

            status, _, body = bed.request_json_status(
                stub.url + "/api/v2/collections/__liveness__", tenant="default"
            )
            self.assertEqual(status, 404)
            self.assertEqual(body, {"error": "not found"})

            metrics = bed.scrape(stub.url)
            self.assertEqual(metrics["proximadb_object_store_gets_total"], 7.0)
            self.assertEqual(bed.labelled_wal_bytes(stub.url, "col-1"), 42.0)

        self.assertEqual(len(stub.requests), 4)
        self.assertEqual(
            stub.requests[0][2]["authorization"],
            f"API-Key {bed.API_KEY_BY_TENANT['sc6-perf-a']}",
        )
        self.assertEqual(stub.requests[0][2]["x-tenant-id"], "sc6-perf-a")
        self.assertEqual(
            stub.requests[1][2]["authorization"], f"API-Key {bed.DEFAULT_API_KEY}"
        )
        self.assertEqual(stub.requests[1][2]["x-tenant-id"], "default")
        self.assertEqual(
            stub.requests[2][2]["authorization"], f"API-Key {bed.DEFAULT_API_KEY}"
        )
        self.assertEqual(
            stub.requests[3][2]["authorization"], f"API-Key {bed.DEFAULT_API_KEY}"
        )

    def test_request_json_status_handles_http_client_exception(self) -> None:
        with mock.patch.object(
            bed.urllib.request,
            "urlopen",
            side_effect=http.client.RemoteDisconnected("closed"),
        ):
            status, text, parsed = bed.request_json_status(
                "http://127.0.0.1:1/api/v2/collections/__liveness__",
                tenant="default",
            )
        self.assertEqual(status, 0)
        self.assertIn("transport error", text)
        self.assertIsNone(parsed)

    def test_owned_server_liveness_succeeds_on_authenticated_404(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_bin = root / "sleep-bin"
            fake_bin.write_text("#!/usr/bin/env python3\nimport time\ntime.sleep(60)\n")
            fake_bin.chmod(0o755)
            cfg = root / "config.toml"
            cfg.write_text("")

            with _RecordingServer(
                lambda *_: (404, "application/json", '{"error":"not found"}')
            ) as stub:
                server = bed.OwnedServer(
                    binary=Path(os.path.relpath(fake_bin)),
                    config=Path(os.path.relpath(cfg)),
                    server=stub.url,
                    log_path=root / "server.log",
                    metering_interval_secs=15,
                    minio_endpoint=None,
                    s3_region="us-east-1",
                )
                try:
                    server.start()
                finally:
                    server.stop()

            self.assertGreaterEqual(len(stub.requests), 1)
            method, path, headers = stub.requests[0]
            self.assertEqual(method, "GET")
            self.assertEqual(path, "/api/v2/collections/__liveness__")
            self.assertEqual(headers["x-tenant-id"], "default")
            self.assertEqual(headers["authorization"], f"API-Key {bed.DEFAULT_API_KEY}")

    def test_owned_server_liveness_timeout_reaps_process_and_closes_log_fd(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_bin = root / "sleep-bin"
            fake_bin.write_text("#!/usr/bin/env python3\nimport time\ntime.sleep(60)\n")
            fake_bin.chmod(0o755)
            cfg = root / "config.toml"
            cfg.write_text("")

            spawned_pids: list[int] = []
            opened_logs: list[object] = []
            real_popen = subprocess.Popen

            def tracking_popen(*args: object, **kwargs: object) -> subprocess.Popen:
                opened_logs.append(kwargs.get("stdout"))
                proc = real_popen(*args, **kwargs)
                spawned_pids.append(proc.pid)
                return proc

            # Answer 503 on every liveness probe until the startup deadline expires.
            with _RecordingServer(
                lambda *_: (503, "text/plain", "unavailable")
            ) as stub:
                server = bed.OwnedServer(
                    binary=fake_bin,
                    config=cfg,
                    server=stub.url,
                    log_path=root / "server.log",
                    metering_interval_secs=15,
                    minio_endpoint=None,
                    s3_region="us-east-1",
                )
                real_sleep = time.sleep
                with (
                    mock.patch.object(bed.subprocess, "Popen", tracking_popen),
                    mock.patch.object(bed, "HEALTH_TIMEOUT_SECONDS", 0.15),
                    mock.patch.object(bed.time, "sleep", lambda _s: real_sleep(0.03)),
                ):
                    with self.assertRaises(bed.BedError):
                        server.start()

            self.assertEqual(len(spawned_pids), 1)
            with self.assertRaises(ProcessLookupError):
                os.kill(spawned_pids[0], 0)
            self.assertIsNone(server.process)
            self.assertIsNone(server.log_file)
            self.assertTrue(opened_logs[0].closed)

    def test_owned_server_popen_failure_closes_log_fd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "config.toml"
            cfg.write_text("")
            server = bed.OwnedServer(
                binary=root / "missing-binary",
                config=cfg,
                server="http://127.0.0.1:1",
                log_path=root / "server.log",
                metering_interval_secs=15,
                minio_endpoint=None,
                s3_region="us-east-1",
            )
            opened_logs: list[object] = []
            real_open = Path.open

            def tracking_open(self_path: Path, *args: object, **kwargs: object):
                handle = real_open(self_path, *args, **kwargs)
                opened_logs.append(handle)
                return handle

            with mock.patch.object(Path, "open", tracking_open):
                with self.assertRaises(FileNotFoundError):
                    server.start()

            self.assertIsNone(server.process)
            self.assertIsNone(server.log_file)
            self.assertEqual(len(opened_logs), 1)
            self.assertTrue(opened_logs[0].closed)

    def test_owned_server_early_exit_closes_log_fd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_bin = root / "exit-bin"
            fake_bin.write_text("#!/usr/bin/env python3\nimport sys\nsys.exit(2)\n")
            fake_bin.chmod(0o755)
            cfg = root / "config.toml"
            cfg.write_text("")

            server = bed.OwnedServer(
                binary=fake_bin,
                config=cfg,
                server="http://127.0.0.1:1",
                log_path=root / "server.log",
                metering_interval_secs=15,
                minio_endpoint=None,
                s3_region="us-east-1",
            )
            opened_logs: list[object] = []
            real_popen = subprocess.Popen

            def tracking_popen(*args: object, **kwargs: object) -> subprocess.Popen:
                opened_logs.append(kwargs.get("stdout"))
                return real_popen(*args, **kwargs)

            with mock.patch.object(bed.subprocess, "Popen", tracking_popen):
                with self.assertRaises(bed.BedError) as ctx:
                    server.start()
            self.assertIn("server exited with 2", str(ctx.exception))
            self.assertIsNone(server.process)
            self.assertIsNone(server.log_file)
            self.assertTrue(opened_logs[0].closed)

    def test_wait_settled_handles_zero_none_positive_and_wal_reset(self) -> None:
        # 1. Zero record_count is treated as unmaintained context; settles on WAL=0.
        with (
            mock.patch.object(bed, "labelled_wal_bytes", return_value=0.0),
            mock.patch.object(
                bed, "collection_detail", return_value={"stats": {"record_count": 0}}
            ),
            mock.patch.object(bed, "POLL_SECONDS", 0.0),
        ):
            settled = bed.wait_settled(
                server="http://127.0.0.1:1",
                tenant="sc6-perf-a",
                collection_id="col-1",
                expected_rows=100,
                timeout_secs=5,
                stable_secs=0,
            )
            self.assertTrue(settled["settled"])
            self.assertEqual(settled["record_count"], 0)

        # 2. Absent WAL gauge and absent record_count also settle cleanly.
        with (
            mock.patch.object(bed, "labelled_wal_bytes", return_value=None),
            mock.patch.object(bed, "collection_detail", return_value={"stats": {}}),
            mock.patch.object(bed, "POLL_SECONDS", 0.0),
        ):
            settled = bed.wait_settled(
                server="http://127.0.0.1:1",
                tenant="sc6-perf-a",
                collection_id="col-1",
                expected_rows=100,
                timeout_secs=5,
                stable_secs=0,
            )
            self.assertTrue(settled["settled"])
            self.assertIsNone(settled["wal_bytes"])
            self.assertIsNone(settled["record_count"])

        # 3. Positive record_count >= expected_rows settles cleanly.
        with (
            mock.patch.object(bed, "labelled_wal_bytes", return_value=0.0),
            mock.patch.object(
                bed, "collection_detail", return_value={"stats": {"record_count": 100}}
            ),
            mock.patch.object(bed, "POLL_SECONDS", 0.0),
        ):
            settled = bed.wait_settled(
                server="http://127.0.0.1:1",
                tenant="sc6-perf-a",
                collection_id="col-1",
                expected_rows=100,
                timeout_secs=5,
                stable_secs=0,
            )
            self.assertTrue(settled["settled"])
            self.assertEqual(settled["record_count"], 100)

        # 4. Positive record_count < expected_rows blocks settle until timeout.
        with (
            mock.patch.object(bed, "labelled_wal_bytes", return_value=0.0),
            mock.patch.object(
                bed, "collection_detail", return_value={"stats": {"record_count": 50}}
            ),
            mock.patch.object(bed, "POLL_SECONDS", 0.0),
        ):
            with self.assertRaises(bed.BedError):
                bed.wait_settled(
                    server="http://127.0.0.1:1",
                    tenant="sc6-perf-a",
                    collection_id="col-1",
                    expected_rows=100,
                    timeout_secs=0.05,
                    stable_secs=0,
                )

        # 5. Non-zero WAL resets the stability window before final quiescence.
        # Poll timestamps are keyed by poll count (not an iterator) so deleting
        # `stable_since = None` cannot skew clock reads: poll 4 at t=12.0 would
        # falsely settle against t=1.0 (11 >= 10), whereas after the reset at
        # poll 2 it must wait until poll 5 at t=16.0 (16 - 5 >= 10).
        wal_seq = [0.0, 128.0, 0.0, 0.0, 0.0]
        clock_by_poll = {0: 0.0, 1: 1.0, 2: 2.0, 3: 5.0, 4: 12.0, 5: 16.0}
        polls = 0

        def fake_wal(*_args: object) -> float:
            nonlocal polls
            val = wal_seq[polls]
            polls += 1
            return val

        with (
            mock.patch.object(bed, "labelled_wal_bytes", side_effect=fake_wal),
            mock.patch.object(
                bed, "collection_detail", return_value={"stats": {"record_count": 0}}
            ),
            mock.patch.object(
                bed.time, "monotonic", side_effect=lambda: clock_by_poll[polls]
            ),
            mock.patch.object(bed.time, "sleep", lambda _s: None),
        ):
            settled = bed.wait_settled(
                server="http://127.0.0.1:1",
                tenant="sc6-perf-a",
                collection_id="col-1",
                expected_rows=100,
                timeout_secs=30,
                stable_secs=10,
            )
            self.assertTrue(settled["settled"])
            self.assertEqual(polls, 5)

    def test_wait_for_port_free_checks_unified_and_internal_ports_only(self) -> None:
        bound_ports: list[int] = []

        class RecordingSocket:
            def __enter__(self) -> RecordingSocket:
                return self

            def __exit__(self, *_exc: object) -> None:
                return None

            def bind(self, addr: tuple[str, int]) -> None:
                bound_ports.append(addr[1])

        with mock.patch.object(bed.socket, "socket", RecordingSocket):
            bed.wait_for_port_free(5995, timeout=1.0)
        self.assertEqual(bound_ports, [5995, 15995, 15996])

        # Contending internal REST port (+10000) fails; contending port+3 does not.
        class BusyInternalRestSocket(RecordingSocket):
            def bind(self, addr: tuple[str, int]) -> None:
                if addr[1] == 15995:
                    raise OSError("address in use")

        with (
            mock.patch.object(bed.socket, "socket", BusyInternalRestSocket),
            mock.patch.object(bed.time, "sleep", lambda _s: None),
        ):
            with self.assertRaises(bed.BedError):
                bed.wait_for_port_free(5995, timeout=0.05)

    def test_owned_server_stop_closes_log_fd_even_if_wait_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log_path = root / "server.log"
            server = bed.OwnedServer(
                binary=root / "unused",
                config=root / "config.toml",
                server="http://127.0.0.1:1",
                log_path=log_path,
                metering_interval_secs=15,
                minio_endpoint=None,
                s3_region="us-east-1",
            )
            handle = log_path.open("wb")
            server.log_file = handle
            fake_proc = mock.MagicMock()
            fake_proc.poll.return_value = None
            fake_proc.wait.side_effect = OSError("wait failed")
            server.process = fake_proc

            with self.assertRaises(OSError):
                server.stop()
            self.assertIsNone(server.process)
            self.assertIsNone(server.log_file)
            self.assertTrue(handle.closed)

    def test_concurrency_propagates_worker_error_and_joins_peers(self) -> None:
        stop = threading.Event()
        joined = threading.Event()

        def peer() -> None:
            stop.wait(2)
            joined.set()

        def broken() -> None:
            raise ValueError("bad trace")

        with self.assertRaisesRegex(bed.BedError, "perf-b.*bad trace"):
            bed.run_concurrent_workers({"peer": peer, "perf-b": broken}, stop, 1)
        self.assertTrue(joined.is_set())
        self.assertTrue(stop.is_set())

    def test_concurrency_does_not_proceed_after_a_join_timeout(self) -> None:
        stop = threading.Event()
        finished = threading.Event()

        def delayed() -> None:
            stop.wait(2)
            time.sleep(0.02)
            finished.set()

        with self.assertRaisesRegex(bed.BedError, "timed out.*ingest"):
            bed.run_concurrent_workers({"ingest": delayed}, stop, 0, join_timeout=0)
        self.assertTrue(finished.is_set())

    def test_accrual_requires_both_ledger_boundaries(self) -> None:
        records = [
            {
                "grant_id": "a",
                "interval_start_unix_secs": 10,
                "interval_end_unix_secs": 20,
            },
            {
                "grant_id": "a",
                "interval_start_unix_secs": 20,
                "interval_end_unix_secs": 30,
            },
        ]
        self.assertTrue(bed.contiguous_accrual(records, "a", 10, 30)["contiguous"])
        self.assertFalse(bed.contiguous_accrual(records, "a", 10, 34)["contiguous"])
        self.assertFalse(bed.contiguous_accrual(records, "a", 5, 30)["contiguous"])
        self.assertIsNone(bed.contiguous_accrual([], "a", 10, 30)["contiguous"])

    def test_live_run_requires_object_storage_before_data_or_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "unused"
            for option in (
                [],
                ["--storage-url", "file:///tmp/invalid"],
                ["--storage-url", "s3://"],
                ["--storage-url", "unknown://b"],
            ):
                argv = ["bed", "--root", str(root), "--synthetic", *option]
                with (
                    self.subTest(option=option),
                    mock.patch.object(sys, "argv", argv),
                    mock.patch.object(
                        bed, "resolve_dataset", side_effect=AssertionError
                    ),
                ):
                    with self.assertRaisesRegex(SystemExit, "object store"):
                        bed.main()
            self.assertFalse(root.exists())

    def test_dry_run_documents_placeholder_without_starting_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            argv = ["bed", "--dry-run", "--root", tmp, "--synthetic"]
            with (
                mock.patch.object(sys, "argv", argv),
                mock.patch("builtins.print") as out,
            ):
                self.assertEqual(bed.main(), 0)
            plan = json.loads(out.call_args_list[0].args[0])
            self.assertEqual(plan["storage_url"], "s3://dry-run-placeholder")
            self.assertTrue(plan["storage_placeholder"])

    def test_default_dry_run_does_not_open_sift_files(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(sys, "argv", ["bed", "--dry-run", "--root", tmp]),
            mock.patch.dict(os.environ, {"SIFT_DIR": ""}),
            mock.patch("builtins.print"),
        ):
            self.assertEqual(bed.main(), 0)

    def test_released_grant_requires_original_id_and_reason(self):
        original = dict(
            id="g", collection_id="c", tenant_id="a", bytes=40, created_unix_secs=1
        )
        released = dict(original, state="Released", release_reason="explicit")
        stale = dict(released, id="stale")
        ledger = {"grants": [stale, released]}
        self.assertEqual(bed.released_grant(ledger, original, "explicit"), released)
        self.assertIsNone(bed.released_grant({"grants": [stale]}, original, "explicit"))
        with self.assertRaisesRegex(bed.BedError, "idle_reclaim"):
            bed.released_grant(ledger, original, "idle_reclaim")
        with self.assertRaisesRegex(bed.BedError, "changed tenant_id"):
            bed.released_grant(ledger, dict(original, tenant_id="b"), "explicit")

    def test_same_second_release_needs_no_accrual_object(self):
        grant = dict(
            id="g",
            tenant_id="a",
            bytes=40,
            created_unix_secs=8,
            last_interval_end_unix_secs=8,
        )
        with tempfile.TemporaryDirectory() as tmp:
            receipt = bed.accrual_receipt("s3://bench", grant, Path(tmp))
            self.assertIs(receipt["contiguous"], True)
            self.assertEqual(receipt["records"], 0)

    def test_real_placement_can_verify_mirrored_usage_and_reject_short_tail(self):
        grant = {
            "id": "g",
            "tenant_id": "a",
            "created_unix_secs": 1,
            "last_interval_end_unix_secs": 11,
            "bytes": 40,
        }
        with tempfile.TemporaryDirectory(prefix="usage mirror ") as tmp:
            root = Path(tmp)
            usage = (
                root / "data/a/_metering/reservations" / bed.POOL_ID / "usage-1-0.json"
            )
            usage.parent.mkdir(parents=True)
            for end, expected in ((11, True), (10, False)):
                usage.write_text(
                    json.dumps(
                        {
                            "grant_id": "g",
                            "tenant_id": "a",
                            "pool_id": bed.POOL_ID,
                            "schema_version": 1,
                            "kind": "tier1_reservation_usage",
                            "unit": "bytes",
                            "producer_epoch": 1,
                            "sequence": 0,
                            "reserved_bytes": 40,
                            "interval_start_unix_secs": 1,
                            "interval_end_unix_secs": end,
                        }
                    )
                )
                receipt = bed.accrual_receipt("s3://bench", grant, root)
                self.assertIs(receipt["contiguous"], expected)
                self.assertEqual(receipt["evidence"], "local_mirror")

    def test_mirror_requires_the_writer_schema_and_object_identity(self) -> None:
        grant = {
            "id": "g",
            "tenant_id": "a",
            "created_unix_secs": 10,
            "last_interval_end_unix_secs": 30,
            "bytes": 40,
        }
        first = {
            "schema_version": 1,
            "kind": "tier1_reservation_usage",
            "tenant_id": "a",
            "pool_id": bed.POOL_ID,
            "grant_id": "g",
            "reserved_bytes": 40,
            "unit": "bytes",
            "interval_start_unix_secs": 10,
            "interval_end_unix_secs": 20,
            "producer_epoch": 1,
            "sequence": 0,
        }
        second = dict(
            first, sequence=2, interval_start_unix_secs=20, interval_end_unix_secs=30
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "data/a/_metering/reservations" / bed.POOL_ID
            folder.mkdir(parents=True)
            (folder / "usage-1-0.json").write_text(json.dumps(first))
            tail = folder / "usage-1-2.json"

            def verified() -> bool:
                return bed.accrual_receipt("s3://bench", grant, root)["contiguous"]

            # The authority can also emit intervals for another grant.
            tail.write_text(json.dumps(second))
            self.assertTrue(verified())
            for field, bad in [
                ("sequence", 0),
                ("sequence", 2.0),
                ("producer_epoch", 2),
                ("producer_epoch", True),
                ("unit", "rows"),
                ("kind", "ksu_storage_snapshot"),
                ("schema_version", True),
                ("schema_version", 2),
                ("reserved_bytes", 40.0),
                ("interval_start_unix_secs", 20.999),
                ("interval_end_unix_secs", "30"),
                ("interval_start_unix_secs", None),
            ]:
                with self.subTest(field=field, bad=bad):
                    tail.write_text(json.dumps(dict(second, **{field: bad})))
                    self.assertIs(verified(), False)
            # An epoch change breaks evidence even when clock boundaries touch.
            tail.unlink()
            (folder / "usage-2-0.json").write_text(
                json.dumps(dict(second, producer_epoch=2, sequence=0))
            )
            self.assertIs(verified(), False)

    def test_accrual_receipt_checks_tenant_and_labels_remote(self) -> None:
        grant = {
            "id": "a",
            "tenant_id": "sc6-perf-a",
            "created_unix_secs": 10,
            "last_interval_end_unix_secs": 30,
            "bytes": 42,
        }
        remote = bed.accrual_receipt("s3://bench", grant)
        self.assertIn("unchecked", remote)
        self.assertEqual(remote["ledger_span"], [10, 30])
        self.assertIsNone(remote["contiguous"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "data/sc6-perf-a/_metering/reservations" / bed.POOL_ID
            directory.mkdir(parents=True)
            usage = directory / "usage-1-0.json"
            record = {
                "grant_id": "a",
                "tenant_id": "sc6-perf-a",
                "pool_id": bed.POOL_ID,
                "schema_version": 1,
                "kind": "tier1_reservation_usage",
                "unit": "bytes",
                "producer_epoch": 1,
                "sequence": 0,
                "reserved_bytes": 42,
                "interval_start_unix_secs": 10,
                "interval_end_unix_secs": 30,
            }
            usage.write_text(json.dumps(record))
            self.assertTrue(bed.accrual_receipt(root.as_uri(), grant)["contiguous"])
            record["tenant_id"] = "sc6-perf-b"
            usage.write_text(json.dumps(record))
            self.assertFalse(bed.accrual_receipt(root.as_uri(), grant)["contiguous"])
            usage.unlink()
            self.assertFalse(bed.accrual_receipt(root.as_uri(), grant)["contiguous"])

    def test_resolve_dataset_sift_preserves_query_alignment_on_skipped_truth(
        self,
    ) -> None:
        import struct

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "sift_base.fvecs"
            query = root / "sift_query.fvecs"
            gt = root / "sift_groundtruth.ivecs"

            def write_fvecs(path: Path, rows: list[list[float]]) -> None:
                with path.open("wb") as out:
                    for vec in rows:
                        out.write(struct.pack("<i", len(vec)))
                        out.write(struct.pack(f"<{len(vec)}f", *vec))

            def write_ivecs(path: Path, rows: list[list[int]]) -> None:
                with path.open("wb") as out:
                    for ids in rows:
                        out.write(struct.pack("<i", len(ids)))
                        out.write(struct.pack(f"<{len(ids)}i", *ids))

            # 3 slices of 4 rows (A=[0..3], B=[4..7], C=[8..11]) + 1 delta = 13.
            write_fvecs(base, [[float(i), 0.0] for i in range(13)])
            write_fvecs(
                query,
                [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [9.0, 0.0], [10.0, 0.0]],
            )
            # Query 0 has NO slice-A neighbor; queries 1 & 2 have v1 and v2.
            write_ivecs(
                gt,
                [
                    [5, 6, 7, 8],
                    [1, 5, 6, 7],
                    [2, 5, 6, 7],
                    [9, 5, 6, 7],
                    [10, 5, 6, 7],
                ],
            )

            args = mock.MagicMock()
            args.synthetic = False
            args.sift_dir = root
            args.base_path = None
            args.query_path = None
            args.groundtruth_path = None
            args.queries = 3
            args.top_k = 1
            args.metering_interval_secs = 4
            args.idle_wait_secs = 4

            dataset = bed.resolve_dataset(
                args, rows_per_tenant=4, delta_rows=1, dry_run=False
            )
            self.assertEqual(dataset["skipped_no_truth"]["A"], 1)
            self.assertEqual(dataset["truth"]["A"], [set(), {"v1"}, {"v2"}])
            # Keepalive queries come strictly after the measured query slice.
            self.assertEqual(dataset["keepalive_queries"], [[9.0, 0.0], [10.0, 0.0]])

            outcomes = [
                bed.QueryOutcome(1.0, 0, 0, ["v0"], None),
                bed.QueryOutcome(1.0, 0, 0, ["v1"], None),
                bed.QueryOutcome(1.0, 0, 0, ["v2"], None),
            ]
            recall = bed.recall_for(outcomes, dataset["truth"]["A"])
            self.assertEqual(recall["compared"], 2)
            self.assertEqual(recall["hits"], 2)
            self.assertEqual(recall["recall"], 1.0)

            # One vector every two seconds, with no recycling into QueryCache.
            for n in (4, 5):
                args.queries = n
                with self.assertRaisesRegex(bed.BedError, "keepalive"):
                    bed.resolve_dataset(args, 4, 1, False)
            args.queries = 3
            write_fvecs(query, [[x, 0.0] for x in (0.0, 1.0, 2.0, 2.0, 3.0)])
            with self.assertRaisesRegex(bed.BedError, "keepalive"):
                bed.resolve_dataset(args, 4, 1, False)


if __name__ == "__main__":
    unittest.main()
