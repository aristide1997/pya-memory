"""Shared fixtures.

Backend-parametrised fixture so each test runs against memory, sqlite, postgres
and dynamodb without copy-paste.

The Postgres backend is provisioned automatically via `testcontainers`. Tests
can override by setting `TEST_DATABASE_URL` (e.g. to point at a pre-running
local DB); if neither testcontainers (no Docker) nor `TEST_DATABASE_URL` is
available, postgres is dropped from the parameter list.

The DynamoDB backend uses DynamoDB Local. Override with
`TEST_DYNAMODB_ENDPOINT` (e.g. http://localhost:8000) — otherwise we spin a
`amazon/dynamodb-local` testcontainer. Dropped from the parameter list if
neither is available.
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest
import pytest_asyncio

from pya_memory import InMemoryMessageStore, MessageStore, SQLiteMessageStore

try:
    from pya_memory import PostgresMessageStore  # type: ignore[attr-defined]

    _HAVE_PG = True
except ImportError:  # pragma: no cover
    _HAVE_PG = False

try:
    from pya_memory import DynamoDBMessageStore  # type: ignore[attr-defined]

    _HAVE_DDB = True
except ImportError:  # pragma: no cover
    _HAVE_DDB = False

try:
    from testcontainers.postgres import PostgresContainer

    _HAVE_TESTCONTAINERS = True
except ImportError:  # pragma: no cover
    _HAVE_TESTCONTAINERS = False

try:
    from testcontainers.core.container import DockerContainer
    from testcontainers.core.waiting_utils import wait_for_logs

    _HAVE_TESTCONTAINERS_CORE = True
except ImportError:  # pragma: no cover
    _HAVE_TESTCONTAINERS_CORE = False


_PG_URL_OVERRIDE = os.getenv("TEST_DATABASE_URL")
_DDB_ENDPOINT_OVERRIDE = os.getenv("TEST_DYNAMODB_ENDPOINT")

# Boto credential resolution runs at client creation time — set dummy values now
# so DynamoDB Local and MinIO tests don't trip on a missing credentials chain.
os.environ.setdefault("AWS_ACCESS_KEY_ID", "dummy")
os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "dummy")
os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")


def _docker_available() -> bool:
    if not _HAVE_TESTCONTAINERS:
        return False
    try:
        import docker

        docker.from_env().ping()
        return True
    except Exception:
        return False


@pytest.fixture(scope="session")
def _pg_url() -> Iterator[str | None]:
    if _PG_URL_OVERRIDE:
        yield _PG_URL_OVERRIDE
        return
    if not _HAVE_PG or not _docker_available():
        yield None
        return
    container = PostgresContainer("postgres:16-alpine", driver=None)
    container.start()
    try:
        yield container.get_connection_url()
    finally:
        container.stop()


@pytest.fixture(scope="session")
def _ddb_endpoint() -> Iterator[str | None]:
    """Yield a DynamoDB Local endpoint URL or None if dynamodb tests should skip."""
    if _DDB_ENDPOINT_OVERRIDE:
        yield _DDB_ENDPOINT_OVERRIDE
        return
    if not _HAVE_DDB or not _HAVE_TESTCONTAINERS_CORE or not _docker_available():
        yield None
        return
    container = DockerContainer("amazon/dynamodb-local:latest").with_exposed_ports(8000)
    container.start()
    try:
        wait_for_logs(container, "CorsParams", timeout=30)
        host = container.get_container_host_ip()
        port = container.get_exposed_port(8000)
        yield f"http://{host}:{port}"
    finally:
        container.stop()


@pytest_asyncio.fixture
async def store(request, tmp_path, _pg_url, _ddb_endpoint):  # noqa: D401
    """Yield a fresh `MessageStore` of each kind; auto-closes on teardown."""
    name = request.param
    s: MessageStore
    if name == "memory":
        s = InMemoryMessageStore()
    elif name == "sqlite":
        s = SQLiteMessageStore(tmp_path / f"{request.node.name}.sqlite")
    elif name == "postgres":
        assert _HAVE_PG and _pg_url is not None
        s = PostgresMessageStore(_pg_url)
        await _wipe_postgres(s)  # type: ignore[arg-type]
    elif name == "dynamodb":
        assert _HAVE_DDB and _ddb_endpoint is not None
        # Unique table per test — cheap to create on DDB Local; ensures isolation
        # across runs even when teardown didn't fully clean up the previous one.
        import uuid as _uuid
        table_name = f"pyatest_{_uuid.uuid4().hex[:16]}"
        s = DynamoDBMessageStore(
            table_name=table_name,
            endpoint_url=_ddb_endpoint,
            region_name="us-east-1",
        )
    else:  # pragma: no cover
        raise RuntimeError(f"unknown backend {name}")
    try:
        yield s
    finally:
        if name == "dynamodb":
            await _drop_dynamodb_table(s)  # type: ignore[arg-type]
        await s.aclose()


def pytest_generate_tests(metafunc):
    if "store" in metafunc.fixturenames:
        pg_ok = True if _PG_URL_OVERRIDE else (_HAVE_PG and _docker_available())
        ddb_ok = True if _DDB_ENDPOINT_OVERRIDE else (
            _HAVE_DDB and _HAVE_TESTCONTAINERS_CORE and _docker_available()
        )
        ids = ["memory", "sqlite"]
        if pg_ok:
            ids.append("postgres")
        if ddb_ok:
            ids.append("dynamodb")
        metafunc.parametrize("store", ids, indirect=True)


async def _wipe_postgres(pg_store) -> None:
    pool = await pg_store._ensure_pool()
    async with pool.connection() as conn, conn.cursor() as cur:
        await cur.execute("TRUNCATE conversations CASCADE")


async def _drop_dynamodb_table(ddb_store) -> None:
    # When the test closed the store itself, just leak the table — unique names
    # per test mean no contamination, and the DDB Local container goes away with
    # the test session.
    if ddb_store._closed:
        return
    try:
        client = await ddb_store._ensure_ddb()
        await client.delete_table(TableName=ddb_store._table_name)
    except Exception:
        pass
