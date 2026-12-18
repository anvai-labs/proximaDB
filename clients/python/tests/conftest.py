"""
ProximaDB Test Configuration

This root conftest.py provides:
1. Embedded database fixture for isolated integration tests
2. Server-backed fixtures shared by the integration and e2e lanes
3. Embedding cache warmup for performance
4. Common test markers and configuration

The server fixtures, options and hooks below were previously three drifted
copies (``tests/integration/conftest.py``, ``tests/e2e/conftest.py``,
``tests/performance/conftest.py``); they live here once, in the integration
shape (``ClientConfig`` + ``ProximaDBClient``, gRPC multiplexed on 5678).

Tests rely on the editable install (pip install -e .) rather than
sys.path manipulation for consistent imports. SDK imports stay inside the
fixtures so a slow or broken SDK import never blocks collection itself.
"""

# Quarantine list — files that reference deprecated `proximadb.ProximaDB`
# or `proximadb.init_logging` at module load time and therefore fail
# pytest collection before any test can run. Each entry should either
# be deleted, or updated to the current SDK API, in a follow-up
# cleanup PR. Listing them here keeps the rest of the suite collectable.
collect_ignore_glob = [
    "quick_timing_test.py",
    "test_50k_benchmark.py",
    "test_engine_index_matrix.py",
    "test_rl_planner_embedded.py",
    "utils/embedded_base_test.py",
]

import asyncio
import logging
import os
import tempfile
import time
from collections.abc import Generator
from typing import Any

import pytest

_TESTS_DIR = os.path.abspath(os.path.dirname(__file__))

# Configure logging for tests
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# =============================================================================
# Embedding Cache Warmup
# =============================================================================

try:
    from .embedding_utils import warm_cache
except Exception:
    warm_cache = None


@pytest.fixture(scope="session", autouse=True)
def _warm_embeddings_once():
    """Warm the sentence-transformer embedding cache once per session.

    Controls (env vars):
    - PROXIMADB_TEST_EMBED_WARMUP: set to '0'/'false' to disable warmup
    - PROXIMADB_TEST_EMBED_DIMS: comma-separated dims (e.g., '32,64,128,384')
    """
    if warm_cache is None:
        yield
        return
    enabled = os.getenv("PROXIMADB_TEST_EMBED_WARMUP", "1").lower() not in {
        "0",
        "false",
        "no",
    }
    if not enabled:
        yield
        return
    dims_env = os.getenv("PROXIMADB_TEST_EMBED_DIMS")
    dims = None
    if dims_env:
        try:
            dims = [int(x.strip()) for x in dims_env.split(",") if x.strip()]
        except Exception:
            dims = None
    try:
        warm_cache(dims=dims)
    except Exception:
        # Best-effort cache warmup; tests will still work without it
        pass
    yield


# =============================================================================
# Embedded Database Fixtures
# =============================================================================


@pytest.fixture(scope="session")
def embedded_db_config():
    """Configuration for embedded database tests.

    Returns a config dict that can be customized via environment variables.
    """
    return {
        "data_dir": os.getenv("PROXIMADB_TEST_DATA_DIR", None),  # None = temp dir
        "rest_port": int(
            os.getenv("PROXIMADB_TEST_REST_PORT", "15678")
        ),  # Non-standard port for testing
        "grpc_port": int(os.getenv("PROXIMADB_TEST_GRPC_PORT", "15679")),
        "startup_timeout": float(os.getenv("PROXIMADB_TEST_STARTUP_TIMEOUT", "30")),
        "cleanup_on_exit": os.getenv("PROXIMADB_TEST_CLEANUP", "1").lower()
        in {"1", "true", "yes"},
    }


@pytest.fixture(scope="session")
def embedded_db(embedded_db_config):
    """Embedded ProximaDB instance for integration tests.

    This fixture starts an embedded ProximaDB server for the test session
    and stops it when tests complete. Tests can use this for full integration
    testing without needing an external server.

    Usage:
        def test_something(embedded_db):
            client = embedded_db.rest_client()
            # ... run tests ...

    To skip tests that require embedded db (if not available):
        @pytest.mark.embedded_required
        def test_requires_embedded(embedded_db):
            ...
    """
    try:
        from proximadb_sdk.embedded import EmbeddedConfig, EmbeddedProximaDB
    except ImportError:
        pytest.skip("Embedded database not available")
        return

    # Use temp directory if not specified
    data_dir = embedded_db_config["data_dir"]
    temp_dir = None
    if data_dir is None:
        temp_dir = tempfile.mkdtemp(prefix="proximadb_test_")
        data_dir = temp_dir

    try:
        config = EmbeddedConfig(
            data_dir=data_dir,
            rest_port=embedded_db_config["rest_port"],
            grpc_port=embedded_db_config["grpc_port"],
        )
        db = EmbeddedProximaDB(config=config)

        # Start database
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(db.start())
            logger.info(
                f"Embedded database started at REST:{config.rest_port}, gRPC:{config.grpc_port}"
            )
        except Exception as e:
            logger.warning(f"Failed to start embedded database: {e}")
            pytest.skip(f"Could not start embedded database: {e}")
            return

        yield db

        # Stop database
        try:
            loop.run_until_complete(db.stop())
            logger.info("Embedded database stopped")
        except Exception as e:
            logger.warning(f"Error stopping embedded database: {e}")
        finally:
            loop.close()

    finally:
        # Cleanup temp directory
        if temp_dir and embedded_db_config["cleanup_on_exit"]:
            import shutil

            try:
                shutil.rmtree(temp_dir)
                logger.debug(f"Cleaned up temp directory: {temp_dir}")
            except Exception as e:
                logger.warning(f"Failed to cleanup temp directory: {e}")


@pytest.fixture
def embedded_rest_client(embedded_db, embedded_db_config):
    """REST client connected to embedded database."""
    from proximadb_sdk import Protocol, ProximaDBClient
    from proximadb_sdk.config import ClientConfig

    config = ClientConfig(
        url=f"http://localhost:{embedded_db_config['rest_port']}",
        protocol=Protocol.REST,
        timeout=30.0,
    )
    client = ProximaDBClient(config=config)
    yield client
    client.close()


@pytest.fixture
def embedded_grpc_client(embedded_db, embedded_db_config):
    """gRPC client connected to embedded database."""
    from proximadb_sdk import Protocol, ProximaDBClient
    from proximadb_sdk.config import ClientConfig

    config = ClientConfig(
        url=f"grpc://localhost:{embedded_db_config['grpc_port']}",
        protocol=Protocol.GRPC,
        timeout=30.0,
    )
    client = ProximaDBClient(config=config)
    yield client
    client.close()


# =============================================================================
# Test Markers and Configuration
# =============================================================================


def pytest_configure(config):
    """Configure custom pytest markers."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (may take > 10 seconds)"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests requiring a running server"
    )
    config.addinivalue_line(
        "markers", "embedded_required: marks tests requiring embedded database"
    )
    config.addinivalue_line("markers", "unit: marks pure unit tests (no server needed)")
    config.addinivalue_line(
        "markers", "storage: marks tests related to storage functionality"
    )
    config.addinivalue_line(
        "markers", "search: marks tests related to search operations"
    )
    config.addinivalue_line("markers", "graph: marks tests related to graph operations")
    config.addinivalue_line("markers", "performance: marks performance/benchmark tests")
    config.addinivalue_line(
        "markers", "requires_models: marks tests requiring embedding models"
    )
    config.addinivalue_line(
        "markers", "large_data: marks tests that work with large datasets"
    )


def pytest_addoption(parser):
    """Command line options for the server-backed lanes (integration / e2e)."""
    parser.addoption(
        "--rest-endpoint",
        action="store",
        default=None,
        help="REST endpoint URL for the ProximaDB server (default: http://localhost:5678)",
    )
    parser.addoption(
        "--grpc-endpoint",
        action="store",
        default=None,
        help="gRPC endpoint URL for the ProximaDB server (default: grpc://localhost:5678)",
    )


# =============================================================================
# Server-backed lanes: integration / e2e
# =============================================================================

# Directories under ``tests/`` whose marker policy is defined here. The unit
# lane owns its own policy in ``tests/unit/conftest.py`` (and CI deselects
# ``-m "not integration"`` there), so these hooks must not leak onto it now
# that they live at the root instead of the lanes' own conftests.
_SERVER_LANES = ("integration", "e2e")


def _in_server_lane(item) -> bool:
    path = os.path.abspath(str(item.path))
    try:
        relative = os.path.relpath(path, _TESTS_DIR)
    except ValueError:  # different drive on Windows
        return False
    return relative.split(os.sep, 1)[0] in _SERVER_LANES


# Test configuration. gRPC is multiplexed on the unified 5678 port (not
# port+1). The old 5679 endpoint only "worked" because the v1 client silently
# failed over when the gRPC dial was refused; the v2 client surfaces the
# misconfiguration honestly (TD-SDK-3 swap).
TEST_CONFIG = {
    "rest_endpoint": "http://localhost:5678",
    "grpc_endpoint": "grpc://localhost:5678",
    "default_timeout": 30.0,
    "max_retry_attempts": 3,
    "test_collection_prefix": "pytest_",
    "cleanup_on_failure": True,
}


@pytest.fixture(scope="session")
def test_config() -> dict[str, Any]:
    """Test configuration fixture"""
    return TEST_CONFIG.copy()


@pytest.fixture(scope="session", autouse=True)
def configure_test_endpoints(request):
    """Apply the --rest-endpoint / --grpc-endpoint options to TEST_CONFIG"""
    rest_endpoint = (
        request.config.getoption("--rest-endpoint", default=None)
        or TEST_CONFIG["rest_endpoint"]
    )
    grpc_endpoint = (
        request.config.getoption("--grpc-endpoint", default=None)
        or TEST_CONFIG["grpc_endpoint"]
    )

    TEST_CONFIG["rest_endpoint"] = rest_endpoint
    TEST_CONFIG["grpc_endpoint"] = grpc_endpoint

    logging.info(f"Test configuration: REST={rest_endpoint}, gRPC={grpc_endpoint}")


@pytest.fixture(scope="session")
def verify_server_running(test_config):
    """Verify ProximaDB server is running before tests"""
    try:
        from proximadb_sdk import ProximaDBClient
        from proximadb_sdk.config import ClientConfig, Protocol

        config = ClientConfig(
            url=test_config["rest_endpoint"],
            protocol=Protocol.REST,
            timeout=test_config["default_timeout"],
        )
        rest_client = ProximaDBClient(config=config)

        try:
            # Try to connect and get health status
            try:
                health = rest_client.health()
                logging.info(f"✅ ProximaDB REST server is healthy: {health}")
            except Exception as e:
                logging.warning(
                    f"⚠️ Health check failed, but server appears to be running: {e}"
                )

            # Try basic operation
            collections = rest_client.list_collections()
            logging.info(
                f"✅ ProximaDB server responding - found {len(collections)} collections"
            )

            return True
        finally:
            # CRITICAL: Close client to release file descriptors
            rest_client.close()

    except Exception as e:
        pytest.fail(
            f"❌ ProximaDB server not accessible at {test_config['rest_endpoint']}: {e}"
        )


@pytest.fixture(scope="class")
def rest_client(verify_server_running, test_config) -> Generator[Any, None, None]:
    """Shared REST client fixture for test classes"""
    from proximadb_sdk import ProximaDBClient
    from proximadb_sdk.config import ClientConfig, Protocol

    config = ClientConfig(
        url=test_config["rest_endpoint"],
        protocol=Protocol.REST,
        timeout=test_config["default_timeout"],
    )
    client = ProximaDBClient(config=config)
    yield client

    if hasattr(client, "close"):
        client.close()


@pytest.fixture(scope="class")
def grpc_client(verify_server_running, test_config) -> Generator[Any, None, None]:
    """Shared gRPC client fixture for test classes"""
    from proximadb_sdk import ProximaDBClient
    from proximadb_sdk.config import ClientConfig, Protocol

    # Ensure grpc_endpoint has the proper scheme
    grpc_url = test_config["grpc_endpoint"]
    if not grpc_url.startswith(("grpc://", "grpcs://")):
        grpc_url = f"grpc://{grpc_url}"

    config = ClientConfig(
        url=grpc_url, protocol=Protocol.GRPC, timeout=test_config["default_timeout"]
    )
    client = ProximaDBClient(config=config)
    yield client

    if hasattr(client, "close"):
        client.close()


@pytest.fixture
def basic_collection_config() -> Any:
    """Basic collection configuration for tests"""
    from proximadb_sdk import CollectionConfig

    return CollectionConfig(
        name="test_collection",
        dimension=128,
        distance_metric="cosine",
        description="Test collection created by pytest",
    )


@pytest.fixture
def advanced_collection_config() -> Any:
    """Advanced collection configuration for tests"""
    from proximadb_sdk import CollectionConfig

    return CollectionConfig(
        name="test_collection",
        dimension=768,
        distance_metric="cosine",
        description="Advanced test collection with BERT dimensions",
    )


@pytest.fixture
def test_collection(rest_client, unique_collection_name, basic_collection_config):
    """Create and manage a test collection with automatic cleanup"""
    collection = rest_client.create_collection(
        unique_collection_name, basic_collection_config
    )
    yield collection

    # Cleanup
    try:
        rest_client.delete_collection(unique_collection_name)
        logging.debug(f"Cleaned up test collection: {unique_collection_name}")
    except Exception as e:
        logging.warning(f"Failed to cleanup collection {unique_collection_name}: {e}")


class TestCollectionManager:
    """Helper class for managing test collections"""

    def __init__(self, client: Any, config: dict[str, Any]):
        self.client = client
        self.config = config
        self.created_collections = []

    def create_test_collection(self, name_suffix: str = "", config: Any = None) -> str:
        """Create a test collection with automatic tracking"""
        if config is None:
            from proximadb_sdk import CollectionConfig

            config = CollectionConfig(
                name="test_collection", dimension=128, distance_metric="cosine"
            )

        timestamp = int(time.time())
        collection_name = (
            f"{self.config['test_collection_prefix']}{name_suffix}_{timestamp}"
        )

        collection = self.client.create_collection(collection_name, config)
        self.created_collections.append(collection_name)

        return collection_name

    def cleanup_all(self):
        """Clean up all created collections"""
        for collection_name in self.created_collections:
            try:
                self.client.delete_collection(collection_name)
                logging.debug(f"Cleaned up collection: {collection_name}")
            except Exception as e:
                logging.warning(f"Failed to cleanup {collection_name}: {e}")

        self.created_collections.clear()


@pytest.fixture
def collection_manager(rest_client, test_config):
    """Collection manager fixture with automatic cleanup"""
    manager = TestCollectionManager(rest_client, test_config)
    yield manager

    # Cleanup all collections created by this manager
    manager.cleanup_all()


# Pytest hooks — server lanes only (see ``_SERVER_LANES``)
def pytest_collection_modifyitems(config, items):
    """Modify test collection to add markers and skip conditions"""
    for item in items:
        if not _in_server_lane(item):
            continue

        # Add integration marker to all tests by default
        if not any(marker.name == "unit" for marker in item.iter_markers()):
            item.add_marker(pytest.mark.integration)

        # Mark slow tests
        if "large" in item.name or "stress" in item.name or "compaction" in item.name:
            item.add_marker(pytest.mark.slow)

        # Mark storage tests
        if "storage" in item.name or "wal" in item.name or "flush" in item.name:
            item.add_marker(pytest.mark.storage)

        # Mark search tests
        if (
            "search" in item.name
            or "similarity" in item.name
            or "proximity" in item.name
        ):
            item.add_marker(pytest.mark.search)


def pytest_runtest_setup(item):
    """Setup for each test item"""
    if not _in_server_lane(item):
        return
    # Skip slow tests if running in fast mode
    if item.config.getoption("--fast", default=False):
        if any(marker.name == "slow" for marker in item.iter_markers()):
            pytest.skip("Skipping slow test in fast mode")


# Exception handling helpers
class ProximaDBTestError(Exception):
    """Custom exception for test-specific errors"""

    pass


def assert_proximadb_error(exc_info, expected_message_fragment: str = None):
    """Helper to assert ProximaDB errors with optional message checking"""
    from proximadb_sdk import ProximaDBError

    assert issubclass(
        exc_info.type, ProximaDBError
    ), f"Expected ProximaDBError, got {exc_info.type}"

    if expected_message_fragment:
        assert (
            expected_message_fragment.lower() in str(exc_info.value).lower()
        ), f"Expected '{expected_message_fragment}' in error message: {exc_info.value}"


# Performance measurement helpers
@pytest.fixture
def performance_monitor():
    """Fixture for monitoring test performance"""

    class PerformanceMonitor:
        def __init__(self):
            self.timings = {}
            self.start_times = {}

        def start_timer(self, operation: str):
            self.start_times[operation] = time.time()

        def end_timer(self, operation: str) -> float:
            if operation in self.start_times:
                duration = time.time() - self.start_times[operation]
                self.timings[operation] = duration
                del self.start_times[operation]
                return duration
            return 0.0

        def get_timings(self) -> dict[str, float]:
            return self.timings.copy()

        def assert_performance(self, operation: str, max_seconds: float):
            assert operation in self.timings, f"No timing recorded for {operation}"
            actual = self.timings[operation]
            assert (
                actual <= max_seconds
            ), f"{operation} took {actual:.3f}s, expected <= {max_seconds}s"

    return PerformanceMonitor()


# Test data generators
def generate_test_vectors(count: int, dimension: int) -> list:
    """Generate test vectors for use in tests (realistic embeddings)"""
    from .embedding_utils import embed_many

    return embed_many(count, dimension)


def generate_test_metadata(count: int, categories: list = None) -> list:
    """Generate test metadata for use in tests"""
    if categories is None:
        categories = ["technology", "science", "healthcare", "education", "business"]

    metadata_list = []
    for i in range(count):
        metadata = {
            "index": i,
            "category": categories[i % len(categories)],
            "importance": (i % 10) + 1,
            "test_timestamp": time.time(),
            "test_generated": True,
        }
        metadata_list.append(metadata)

    return metadata_list


# =============================================================================
# Test Utilities
# =============================================================================


@pytest.fixture
def unique_collection_name(test_config) -> str:
    """Generate a unique collection name for each test.

    Prefix comes from ``test_config`` (``pytest_`` by default); the timestamp
    is millisecond precision so parametrised cases sharing a name in the same
    second stay distinct (same shape as ``tests/unit/conftest.py``).
    """
    timestamp = int(time.time() * 1000)
    test_name = (
        os.environ.get("PYTEST_CURRENT_TEST", "unknown").split("::")[-1].split("[")[0]
    )
    return f"{test_config['test_collection_prefix']}{test_name}_{timestamp}"


@pytest.fixture
def test_vectors():
    """Generate test vectors for use in tests."""
    import numpy as np

    def generate(count: int = 100, dimension: int = 128) -> list:
        """Generate random normalized vectors."""
        vectors = np.random.randn(count, dimension).astype(np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        normalized = (vectors / norms).tolist()
        return normalized

    return generate


@pytest.fixture
def test_metadata():
    """Generate test metadata for use in tests."""
    categories = ["technology", "science", "healthcare", "education", "business"]

    def generate(count: int = 100) -> list:
        """Generate test metadata."""
        return [
            {
                "index": i,
                "category": categories[i % len(categories)],
                "importance": (i % 10) + 1,
                "test_generated": True,
            }
            for i in range(count)
        ]

    return generate
