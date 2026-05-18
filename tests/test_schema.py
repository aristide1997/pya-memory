"""Schema robustness: idempotency, FK enforcement, CASCADE, indexes."""

from __future__ import annotations

import sqlite3

import pytest

from pya_memory import SQLiteMessageStore
from tests._helpers import text_response, user_request

try:
    from pya_memory import PostgresMessageStore  # type: ignore[attr-defined]

    _HAVE_PG = True
except ImportError:  # pragma: no cover
    _HAVE_PG = False


# ---------------------------------------------------------------------------
# Idempotency across reconnects
# ---------------------------------------------------------------------------


async def test_sqlite_schema_idempotent_across_reconnects(tmp_path) -> None:
    path = tmp_path / "idem.sqlite"
    s1 = SQLiteMessageStore(path)
    await s1.append_messages(conversation_id="c", messages=[user_request("hi")])
    await s1.aclose()

    # Reopen — schema CREATE statements must be idempotent (IF NOT EXISTS).
    s2 = SQLiteMessageStore(path)
    msgs = await s2.load_messages(conversation_id="c")
    assert len(msgs) == 1
    await s2.append_messages(conversation_id="c", messages=[text_response("hello")])
    info = await s2.get_conversation(conversation_id="c")
    assert info.message_count == 2
    await s2.aclose()


@pytest.mark.skipif(not _HAVE_PG, reason="psycopg not installed")
async def test_postgres_schema_idempotent_across_reconnects(_pg_url) -> None:
    if _pg_url is None:
        pytest.skip("Postgres not available")
    s1 = PostgresMessageStore(_pg_url)
    pool = await s1._ensure_pool()
    async with pool.connection() as conn, conn.cursor() as cur:
        await cur.execute("TRUNCATE conversations CASCADE")
    await s1.append_messages(conversation_id="c", messages=[user_request("hi")])
    await s1.aclose()

    s2 = PostgresMessageStore(_pg_url)
    msgs = await s2.load_messages(conversation_id="c")
    assert len(msgs) == 1
    await s2.aclose()


# ---------------------------------------------------------------------------
# CASCADE delete
# ---------------------------------------------------------------------------


async def test_sqlite_cascade_delete_removes_messages(tmp_path) -> None:
    path = tmp_path / "cascade.sqlite"
    s = SQLiteMessageStore(path)
    await s.append_messages(
        conversation_id="c",
        messages=[user_request(f"m{i}") for i in range(5)],
    )
    await s.delete_conversation(conversation_id="c")
    await s.aclose()

    raw = sqlite3.connect(path)
    try:
        cur = raw.execute("SELECT COUNT(*) FROM messages WHERE conversation_id = ?", ("c",))
        assert cur.fetchone()[0] == 0
        cur = raw.execute("SELECT COUNT(*) FROM conversations WHERE conversation_id = ?", ("c",))
        assert cur.fetchone()[0] == 0
    finally:
        raw.close()


@pytest.mark.skipif(not _HAVE_PG, reason="psycopg not installed")
async def test_postgres_cascade_delete_removes_messages(_pg_url) -> None:
    if _pg_url is None:
        pytest.skip("Postgres not available")
    s = PostgresMessageStore(_pg_url)
    pool = await s._ensure_pool()
    async with pool.connection() as conn, conn.cursor() as cur:
        await cur.execute("TRUNCATE conversations CASCADE")

    await s.append_messages(
        conversation_id="c",
        messages=[user_request(f"m{i}") for i in range(5)],
    )
    await s.delete_conversation(conversation_id="c")

    async with pool.connection() as conn, conn.cursor() as cur:
        await cur.execute("SELECT COUNT(*) FROM messages WHERE conversation_id = %s", ("c",))
        assert (await cur.fetchone())[0] == 0
    await s.aclose()


# ---------------------------------------------------------------------------
# Foreign key enforcement
# ---------------------------------------------------------------------------


async def test_sqlite_foreign_key_enforced(tmp_path) -> None:
    """PRAGMA foreign_keys=ON must stick — inserting a message with no parent
    conversation must raise IntegrityError."""
    path = tmp_path / "fk.sqlite"
    s = SQLiteMessageStore(path)
    await s.append_messages(conversation_id="exists", messages=[user_request("hi")])
    await s.aclose()

    raw = sqlite3.connect(path)
    try:
        raw.execute("PRAGMA foreign_keys=ON")  # SQLite client must opt in per-connection.
        with pytest.raises(sqlite3.IntegrityError):
            raw.execute(
                "INSERT INTO messages "
                "(conversation_id, message_index, message_json, kind, "
                " has_tool_calls, has_thinking, has_files, has_compaction, has_native_tools) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("orphan", 0, "{}", "request", 0, 0, 0, 0, 0),
            )
    finally:
        raw.close()


# ---------------------------------------------------------------------------
# UNIQUE constraint on (conversation_id, message_index)
# ---------------------------------------------------------------------------


async def test_sqlite_unique_message_index_enforced(tmp_path) -> None:
    path = tmp_path / "uniq.sqlite"
    s = SQLiteMessageStore(path)
    await s.append_messages(conversation_id="c", messages=[user_request("hi")])
    await s.aclose()

    raw = sqlite3.connect(path)
    try:
        # Verify duplicate-index inserts fail (without OR IGNORE).
        with pytest.raises(sqlite3.IntegrityError):
            raw.execute(
                "INSERT INTO messages "
                "(conversation_id, message_index, message_json, kind, "
                " has_tool_calls, has_thinking, has_files, has_compaction, has_native_tools) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("c", 0, "{}", "request", 0, 0, 0, 0, 0),
            )
    finally:
        raw.close()


# ---------------------------------------------------------------------------
# Indexes present
# ---------------------------------------------------------------------------


async def test_sqlite_named_indexes_exist(tmp_path) -> None:
    path = tmp_path / "idx.sqlite"
    s = SQLiteMessageStore(path)
    # Trigger schema creation.
    await s.append_messages(conversation_id="c", messages=[user_request("hi")])
    await s.aclose()

    raw = sqlite3.connect(path)
    try:
        cur = raw.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND name LIKE 'ix_%'"
        )
        names = {row[0] for row in cur.fetchall()}
        assert {
            "ix_conversations_owner_updated",
            "ix_messages_conv",
            "ix_messages_run",
        }.issubset(names)
    finally:
        raw.close()


@pytest.mark.skipif(not _HAVE_PG, reason="psycopg not installed")
async def test_postgres_named_indexes_exist(_pg_url) -> None:
    if _pg_url is None:
        pytest.skip("Postgres not available")
    s = PostgresMessageStore(_pg_url)
    await s.append_messages(conversation_id="c", messages=[user_request("hi")])
    pool = await s._ensure_pool()
    async with pool.connection() as conn, conn.cursor() as cur:
        await cur.execute(
            "SELECT indexname FROM pg_indexes WHERE indexname LIKE 'ix\\_%' ESCAPE '\\'"
        )
        names = {row[0] for row in await cur.fetchall()}
    assert {
        "ix_conversations_owner_updated",
        "ix_messages_conv",
        "ix_messages_run",
    }.issubset(names)
    await s.aclose()
