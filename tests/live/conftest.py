"""Live-model test fixtures.

The full live suite skips if `GROQ_API_KEY` isn't available. Live tests run
against `groq:openai/gpt-oss-120b` — fast and very cheap (well under $0.05 for
the entire live suite).

Most tests parametrise across SQLite (always) and Postgres (when Docker is
available via the testcontainers fixture inherited from the root conftest).
"""

from __future__ import annotations

import os

import pytest
import pytest_asyncio

# Load .env so the skip-marker sees the key.
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

from pya_memory import SQLiteMessageStore

try:
    from pya_memory import PostgresMessageStore  # type: ignore[attr-defined]

    _HAVE_PG = True
except ImportError:  # pragma: no cover
    _HAVE_PG = False


# Module-level skip applied by pytest collection to every test in this dir.
# DynamoDB live tests don't need GROQ — they use AWS creds and have their own
# in-file `pytest.mark.skipif`. Other tests still need GROQ.
collect_ignore_glob: list[str] = []

if not os.getenv("GROQ_API_KEY"):
    collect_ignore_glob = [
        "test_compaction.py",
        "test_composition.py",
        "test_concurrency.py",
        "test_fork.py",
        "test_long_context.py",
        "test_multimodal.py",
        "test_persistence.py",
        "test_retry_and_errors.py",
        "test_streaming.py",
        "test_structured.py",
        "test_sync.py",
    ]


# The model under test. Single constant so swapping providers is a one-line change.
MODEL = "groq:openai/gpt-oss-120b"


def _live_backend_ids(pg_url: str | None) -> list[str]:
    ids = ["sqlite"]
    if _HAVE_PG and pg_url is not None:
        ids.append("postgres")
    return ids


@pytest_asyncio.fixture
async def live_store(request, tmp_path, _pg_url):
    """Yield a real store (sqlite or postgres) for a live-model test."""
    name = request.param
    if name == "sqlite":
        s = SQLiteMessageStore(tmp_path / f"{request.node.name}.sqlite")
    elif name == "postgres":
        assert _HAVE_PG and _pg_url is not None
        s = PostgresMessageStore(_pg_url)
        pool = await s._ensure_pool()  # type: ignore[attr-defined]
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute("TRUNCATE conversations CASCADE")
    else:  # pragma: no cover
        raise RuntimeError(f"unknown live backend {name}")
    try:
        yield s
    finally:
        await s.aclose()


def pytest_generate_tests(metafunc):
    """Parametrise `live_store` across SQLite and Postgres (when available)."""
    if "live_store" in metafunc.fixturenames:
        import os as _os

        if _os.getenv("TEST_DATABASE_URL"):
            ids = ["sqlite", "postgres"]
        else:
            # Check docker availability without instantiating the session fixture.
            try:
                import docker  # type: ignore

                docker.from_env().ping()
                pg_ok = _HAVE_PG
            except Exception:
                pg_ok = False
            ids = ["sqlite"] + (["postgres"] if pg_ok else [])
        metafunc.parametrize("live_store", ids, indirect=True)


@pytest.fixture
def model() -> str:
    return MODEL
