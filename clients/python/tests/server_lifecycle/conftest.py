"""
Server lifecycle test configuration

These tests manage the server process and should be run in isolation.
"""

import atexit
import os
import subprocess
import time

import pytest
import requests


def pytest_configure(config):
    """Register custom markers"""
    config.addinivalue_line(
        "markers",
        "server_lifecycle: marks tests that manage server process (start/stop/restart)",
    )


def pytest_collection_modifyitems(config, items):
    """Automatically mark all tests in this directory"""
    for item in items:
        if "server_lifecycle" in str(item.fspath):
            item.add_marker(pytest.mark.server_lifecycle)


@pytest.fixture(scope="session", autouse=True)
def warn_server_lifecycle():
    """Warn that these tests manage the server"""
    print("\n" + "=" * 70)
    print("⚠️  WARNING: Running Server Lifecycle Tests")
    print("=" * 70)
    print("These tests will START/STOP/RESTART the ProximaDB server.")
    print("Do NOT run these tests concurrently with other test suites!")
    print("=" * 70 + "\n")
    yield
    print("\n" + "=" * 70)
    print("✅ Server Lifecycle Tests Complete")
    print("=" * 70 + "\n")


# ---------------------------------------------------------------------------
# Release-server lifecycle shared by the tests that need the release binary
# (fp16 precision, fp16 over gRPC, gRPC error propagation). Opt-in by name:
# the other modules in this directory start their own server, so this is
# deliberately not autouse.
# ---------------------------------------------------------------------------

_server_process: subprocess.Popen | None = None


def _start_server() -> bool:
    """Start the release proximadb-server on default ports.

    Returns True on success, False if the binary is missing.
    """
    global _server_process

    # Kill any existing instance — these tests own the lifecycle.
    os.system("pkill -f proximadb-server")
    time.sleep(1)

    test_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(test_dir, "../../../.."))
    server_binary = os.path.join(project_root, "target/release/proximadb-server")
    # simple-config.toml stays minimal-and-current; `config.toml` carries a
    # `[llm.rag]` section that drifts from the RAGConfig schema.
    config_file = os.path.join(project_root, "config/simple-config.toml")

    if not os.path.exists(server_binary):
        return False

    _server_process = subprocess.Popen(
        [server_binary, "--config", config_file],
        cwd=project_root,
        env={**os.environ, "RUST_LOG": "info"},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    # Poll /health until ready.
    deadline = time.time() + 30
    while time.time() < deadline:
        try:
            r = requests.get("http://localhost:5678/health", timeout=2)
            if r.ok:
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def _stop_server() -> None:
    global _server_process
    if _server_process:
        _server_process.terminate()
        try:
            _server_process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _server_process.kill()
        _server_process = None


atexit.register(_stop_server)


@pytest.fixture(scope="module")
def release_server():
    """The release proximadb-server, started once per module and stopped after it.

    Skips the module when the release binary has not been built.
    """
    if not _start_server():
        pytest.skip(
            "Release proximadb-server binary not built. "
            "Run: cargo build --release -p proximadb-server"
        )
    yield _server_process
    _stop_server()
