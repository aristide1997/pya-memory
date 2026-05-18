"""Migration runner: fresh DB, legacy DB, idempotency, auto_migrate=False,
and concurrent startup."""

from __future__ import annotations

import asyncio
import multiprocessing as mp
import sqlite3

import aiosqlite
import pytest

from pya_memory import SQLiteMessageStore
from pya_memory.backends._migrate import discover, split_statements

try:
    from pya_memory import PostgresMessageStore  # type: ignore[attr-defined]

    _HAVE_PG = True
except ImportError:  # pragma: no cover
    _HAVE_PG = False


# ---------------------------------------------------------------------------
# discover() and split_statements()
# ---------------------------------------------------------------------------


def test_discover_sqlite_migrations_in_order() -> None:
    migrations = discover("pya_memory.backends.sqlite.migrations")
    assert len(migrations) >= 1
    assert migrations[0].version == 1
    assert migrations[0].name == "initial"
    versions = [m.version for m in migrations]
    assert versions == sorted(versions)


def test_discover_postgres_migrations_in_order() -> None:
    migrations = discover("pya_memory.backends.postgres.migrations")
    assert len(migrations) >= 1
    assert migrations[0].version == 1
    versions = [m.version for m in migrations]
    assert versions == sorted(versions)


def test_discover_ignores_non_migration_files(tmp_path) -> None:
    # discover() relies on importlib.resources, not paths — but we can still
    # exercise the filename regex via Migration construction by patching.
    # Instead, sanity-check that the regex rejects junk.
    from pya_memory.backends._migrate import _FILENAME_RE

    assert _FILENAME_RE.match("001_initial.sql") is not None
    assert _FILENAME_RE.match("README.md") is None
    assert _FILENAME_RE.match("__init__.py") is None
    assert _FILENAME_RE.match("1_no_pad.sql") is not None  # leading zeros optional
    assert _FILENAME_RE.match("001-bad-dashes.sql") is None


def test_split_statements_strips_comments() -> None:
    sql = """
    -- a line comment
    CREATE TABLE foo (id INT); /* block
       comment */
    CREATE INDEX ix_foo ON foo(id);
    -- trailing
    """
    stmts = split_statements(sql)
    assert stmts == [
        "CREATE TABLE foo (id INT)",
        "CREATE INDEX ix_foo ON foo(id)",
    ]


def test_split_statements_handles_empty() -> None:
    assert split_statements("") == []
    assert split_statements("-- just a comment\n") == []
    assert split_statements(";;;") == []


def test_discover_rejects_duplicate_versions(tmp_path, monkeypatch) -> None:
    # Build a fake package on the fly with duplicate versions.
    pkg = tmp_path / "fake_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "001_a.sql").write_text("CREATE TABLE a();")
    (pkg / "001_b.sql").write_text("CREATE TABLE b();")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(RuntimeError, match="duplicate migration"):
        discover("fake_pkg")


# ---------------------------------------------------------------------------
# SQLite: fresh DB, legacy DB, idempotency, auto_migrate=False
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sqlite_fresh_db_runs_migrations(tmp_path) -> None:
    db = tmp_path / "fresh.sqlite"
    store = SQLiteMessageStore(db)
    try:
        # Trigger lazy connect + auto-migrate.
        infos = await store.list_conversations()
        assert infos == []
    finally:
        await store.aclose()

    # Verify schema_version recorded and tables exist.
    conn = sqlite3.connect(db)
    try:
        applied = {
            r[0]
            for r in conn.execute(
                "SELECT version FROM pya_memory_schema_version"
            ).fetchall()
        }
        assert applied == {1}
        names = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert {"conversations", "messages", "pya_memory_schema_version"} <= names
    finally:
        conn.close()


@pytest.mark.asyncio
async def test_sqlite_legacy_db_is_adopted(tmp_path) -> None:
    """A pre-migrations DB (tables already present, no schema_version) should
    be adopted: existing data preserved, schema_version populated."""
    db = tmp_path / "legacy.sqlite"
    conn = sqlite3.connect(db)
    try:
        # Reproduce the pre-0.3 inline schema verbatim.
        conn.executescript(
            """
            CREATE TABLE conversations (
                conversation_id TEXT PRIMARY KEY,
                owner_id TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                message_count INTEGER NOT NULL DEFAULT 0,
                total_input_tokens INTEGER NOT NULL DEFAULT 0,
                total_output_tokens INTEGER NOT NULL DEFAULT 0,
                last_model_name TEXT,
                title TEXT
            );
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL
                    REFERENCES conversations(conversation_id) ON DELETE CASCADE,
                message_index INTEGER NOT NULL,
                message_json TEXT NOT NULL,
                kind TEXT NOT NULL,
                run_id TEXT,
                model_name TEXT,
                has_tool_calls INTEGER NOT NULL,
                has_thinking INTEGER NOT NULL,
                has_files INTEGER NOT NULL,
                has_compaction INTEGER NOT NULL,
                has_native_tools INTEGER NOT NULL,
                input_tokens INTEGER,
                output_tokens INTEGER,
                timestamp TEXT,
                UNIQUE(conversation_id, message_index)
            );
            INSERT INTO conversations (conversation_id, owner_id, created_at, updated_at)
                VALUES ('legacy', 'user-1', '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00');
            """
        )
        conn.commit()
    finally:
        conn.close()

    store = SQLiteMessageStore(db)
    try:
        infos = await store.list_conversations()
    finally:
        await store.aclose()

    # Existing row preserved.
    assert len(infos) == 1
    assert infos[0].conversation_id == "legacy"
    assert infos[0].owner_id == "user-1"

    # Migration recorded; tables unchanged.
    conn = sqlite3.connect(db)
    try:
        applied = {
            r[0]
            for r in conn.execute(
                "SELECT version FROM pya_memory_schema_version"
            ).fetchall()
        }
        assert applied == {1}
    finally:
        conn.close()


@pytest.mark.asyncio
async def test_sqlite_migrate_is_idempotent(tmp_path) -> None:
    """Re-opening the same DB doesn't re-apply or error."""
    db = tmp_path / "idem.sqlite"
    for _ in range(3):
        s = SQLiteMessageStore(db)
        try:
            await s.list_conversations()
        finally:
            await s.aclose()

    conn = sqlite3.connect(db)
    try:
        rows = conn.execute(
            "SELECT COUNT(*) FROM pya_memory_schema_version WHERE version = 1"
        ).fetchone()
        assert rows[0] == 1
    finally:
        conn.close()


@pytest.mark.asyncio
async def test_sqlite_auto_migrate_false_defers(tmp_path) -> None:
    db = tmp_path / "deferred.sqlite"
    store = SQLiteMessageStore(db, auto_migrate=False)
    try:
        # Reading conversations on an un-migrated DB raises (no table).
        with pytest.raises(aiosqlite.OperationalError):
            await store.list_conversations()
        # Explicit migrate creates the schema; then operations work.
        await store.migrate()
        assert await store.list_conversations() == []
        # Calling migrate() again is a no-op.
        await store.migrate()
    finally:
        await store.aclose()


@pytest.mark.asyncio
async def test_sqlite_concurrent_migrate_calls_serialise(tmp_path) -> None:
    """Two coroutines on the same store starting at once must converge — one
    runs the migration, the other waits on `_init_lock` and sees it done."""
    db = tmp_path / "concurrent.sqlite"
    store = SQLiteMessageStore(db)
    try:
        # Drive ten parallel operations through a freshly-constructed store.
        await asyncio.gather(*(store.list_conversations() for _ in range(10)))
    finally:
        await store.aclose()

    conn = sqlite3.connect(db)
    try:
        rows = conn.execute(
            "SELECT COUNT(*) FROM pya_memory_schema_version"
        ).fetchone()
        assert rows[0] == 1
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# SQLite multi-process migration race
# ---------------------------------------------------------------------------


def _migrate_worker(db_path: str) -> str:
    """Run inside a child process: open a store, force migration, exit."""
    from pya_memory import SQLiteMessageStore

    async def run() -> str:
        store = SQLiteMessageStore(db_path)
        try:
            await store.list_conversations()
        except Exception as e:  # noqa: BLE001
            return f"err: {e!r}"
        finally:
            await store.aclose()
        return "ok"

    return asyncio.run(run())


@pytest.mark.slow
def test_sqlite_multi_process_migration_is_safe(tmp_path) -> None:
    """4 processes open the same fresh DB simultaneously. Exactly one row
    should land in pya_memory_schema_version, no SQLITE_BUSY surfacing."""
    db_path = str(tmp_path / "mp_migrate.sqlite")
    ctx = mp.get_context("spawn")
    n_workers = 4
    with ctx.Pool(processes=n_workers) as pool:
        results = pool.map(_migrate_worker, [db_path] * n_workers)
    assert all(r == "ok" for r in results), results

    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT version, COUNT(*) FROM pya_memory_schema_version "
            "GROUP BY version"
        ).fetchall()
        assert rows == [(1, 1)], rows
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Postgres: same shape, advisory-lock serialised
# ---------------------------------------------------------------------------


@pytest.fixture
async def pg_store(_pg_url):
    if not _HAVE_PG or _pg_url is None:
        pytest.skip("postgres backend not available")
    # Clean schema_version + tables so each test runs against a "fresh" DB.
    s = PostgresMessageStore(_pg_url)
    pool = await s._ensure_pool()
    async with pool.connection() as conn, conn.cursor() as cur:
        await cur.execute(
            "DROP TABLE IF EXISTS messages, conversations, pya_memory_schema_version CASCADE"
        )
    await s.aclose()
    yield _pg_url


@pytest.mark.asyncio
async def test_postgres_fresh_db_runs_migrations(pg_store) -> None:
    store = PostgresMessageStore(pg_store)
    try:
        assert await store.list_conversations() == []
        pool = await store._ensure_pool()
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute("SELECT version FROM pya_memory_schema_version")
            rows = {r[0] for r in await cur.fetchall()}
            assert rows == {1}
    finally:
        await store.aclose()


@pytest.mark.asyncio
async def test_postgres_legacy_db_is_adopted(pg_store) -> None:
    # Pre-create the schema (mimicking pya-memory <0.3) without schema_version.
    s = PostgresMessageStore(pg_store, auto_migrate=False)
    pool = await s._ensure_pool()
    async with pool.connection() as conn, conn.cursor() as cur:
        await cur.execute(
            """
            CREATE TABLE conversations (
                conversation_id TEXT PRIMARY KEY,
                owner_id TEXT,
                created_at TIMESTAMPTZ NOT NULL,
                updated_at TIMESTAMPTZ NOT NULL,
                message_count INTEGER NOT NULL DEFAULT 0,
                total_input_tokens BIGINT NOT NULL DEFAULT 0,
                total_output_tokens BIGINT NOT NULL DEFAULT 0,
                last_model_name TEXT,
                title TEXT
            );
            CREATE TABLE messages (
                id BIGSERIAL PRIMARY KEY,
                conversation_id TEXT NOT NULL
                    REFERENCES conversations(conversation_id) ON DELETE CASCADE,
                message_index INTEGER NOT NULL,
                message_json JSONB NOT NULL,
                kind TEXT NOT NULL,
                run_id TEXT,
                model_name TEXT,
                has_tool_calls BOOLEAN NOT NULL,
                has_thinking BOOLEAN NOT NULL,
                has_files BOOLEAN NOT NULL,
                has_compaction BOOLEAN NOT NULL,
                has_native_tools BOOLEAN NOT NULL,
                input_tokens INTEGER,
                output_tokens INTEGER,
                timestamp TIMESTAMPTZ,
                UNIQUE(conversation_id, message_index)
            );
            INSERT INTO conversations (conversation_id, owner_id, created_at, updated_at)
                VALUES ('legacy', 'user-1', NOW(), NOW());
            """
        )
    await s.aclose()

    # New store with auto_migrate should adopt rather than error.
    store = PostgresMessageStore(pg_store)
    try:
        infos = await store.list_conversations()
        assert len(infos) == 1
        assert infos[0].conversation_id == "legacy"

        pool = await store._ensure_pool()
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute("SELECT version FROM pya_memory_schema_version")
            applied = {r[0] for r in await cur.fetchall()}
            assert applied == {1}
    finally:
        await store.aclose()


@pytest.mark.asyncio
async def test_postgres_auto_migrate_false_defers(pg_store) -> None:
    import psycopg.errors

    store = PostgresMessageStore(pg_store, auto_migrate=False)
    try:
        # Tables don't exist yet — query raises.
        with pytest.raises(psycopg.errors.UndefinedTable):
            await store.list_conversations()
        await store.migrate()
        assert await store.list_conversations() == []
        # Idempotent.
        await store.migrate()
    finally:
        await store.aclose()


@pytest.mark.asyncio
async def test_postgres_concurrent_migrate_serialises(pg_store) -> None:
    """Two independent store instances against the same DB, started at the
    same time. The advisory lock should serialise them — only one wins."""

    async def boot() -> None:
        s = PostgresMessageStore(pg_store)
        try:
            await s.list_conversations()
        finally:
            await s.aclose()

    await asyncio.gather(*(boot() for _ in range(4)))

    # Verify exactly one v1 row.
    s = PostgresMessageStore(pg_store)
    try:
        pool = await s._ensure_pool()
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT COUNT(*) FROM pya_memory_schema_version WHERE version = 1"
            )
            (count,) = await cur.fetchone()
            assert count == 1
    finally:
        await s.aclose()
