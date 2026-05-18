"""Fault injection: connection failures, corrupt data, lifecycle edge cases.

These tests deliberately break the happy path to verify the library surfaces
clean exceptions rather than partial state or opaque tracebacks.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3

import aiosqlite
import pytest

from pya_memory import (
    InMemoryMessageStore,
    MessageStore,
    SQLiteMessageStore,
    StoreClosedError,
)
from pya_memory._serde import SerializationError
from tests._helpers import text_response, user_request

try:
    from pya_memory import PostgresMessageStore  # type: ignore[attr-defined]

    _HAVE_PG = True
except ImportError:  # pragma: no cover
    _HAVE_PG = False


# ---------------------------------------------------------------------------
# Postgres-specific failure modes
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAVE_PG, reason="psycopg not installed")
async def test_postgres_bad_conninfo_constructs_then_fails_lazily() -> None:
    """Construction must not raise — the pool opens on first await."""
    # Port 1 is reserved/unreachable; we won't have a Postgres there.
    store = PostgresMessageStore("postgresql://nobody:nope@127.0.0.1:1/none")
    # Allow whatever specific exception psycopg surfaces; assert it's *something*
    # and not a silent success. (B017: broad on purpose — psycopg's exact type
    # depends on whether the host resolves, the port is reachable, etc.)
    with pytest.raises(Exception):  # noqa: B017
        await store.append_messages(conversation_id="x", messages=[user_request("hi")])
    await store.aclose()


@pytest.mark.skipif(not _HAVE_PG, reason="psycopg not installed")
async def test_postgres_missing_conninfo_raises_at_construction(monkeypatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(ValueError, match="DATABASE_URL"):
        PostgresMessageStore()


@pytest.mark.skipif(not _HAVE_PG, reason="psycopg not installed")
async def test_postgres_pool_exhaustion_blocks_then_succeeds(_pg_url) -> None:
    """With max_size=2, a third concurrent op must queue, not error."""
    if _pg_url is None:
        pytest.skip("Postgres not available")
    store = PostgresMessageStore(_pg_url, min_size=1, max_size=2)
    try:
        # Make sure pool is open and schema exists, then truncate so we have a clean slate.
        pool = await store._ensure_pool()
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute("TRUNCATE conversations CASCADE")

        # Hold two connections, then fire a third op — it must wait, not raise.
        cm_a = pool.connection()
        cm_b = pool.connection()
        await cm_a.__aenter__()
        await cm_b.__aenter__()
        try:
            third = asyncio.create_task(
                store.append_messages(
                    conversation_id="pool-exhaust",
                    messages=[user_request("queued")],
                )
            )
            # It should not complete while we hold both connections.
            done, _pending = await asyncio.wait({third}, timeout=0.5)
            assert not done, "append_messages should still be queued"
        finally:
            await cm_a.__aexit__(None, None, None)
            await cm_b.__aexit__(None, None, None)

        await asyncio.wait_for(third, timeout=5.0)
        msgs = await store.load_messages(conversation_id="pool-exhaust")
        assert len(msgs) == 1
    finally:
        await store.aclose()


# ---------------------------------------------------------------------------
# Lifecycle edge cases (apply to all backends)
# ---------------------------------------------------------------------------


async def test_double_close_is_idempotent_memory() -> None:
    s = InMemoryMessageStore()
    await s.aclose()
    await s.aclose()  # second close must not raise


async def test_double_close_is_idempotent_sqlite(tmp_path) -> None:
    s = SQLiteMessageStore(tmp_path / "dc.sqlite")
    await s.append_messages(conversation_id="x", messages=[user_request("hi")])
    await s.aclose()
    await s.aclose()


@pytest.mark.skipif(not _HAVE_PG, reason="psycopg not installed")
async def test_double_close_is_idempotent_postgres(_pg_url) -> None:
    if _pg_url is None:
        pytest.skip("Postgres not available")
    s = PostgresMessageStore(_pg_url)
    await s.append_messages(conversation_id="x", messages=[user_request("hi")])
    await s.aclose()
    await s.aclose()


# Parametrised across every public read/write method so we catch any that
# forgets to gate on the closed flag. The `store` fixture from conftest runs
# this across memory + sqlite + postgres.
_AFTER_CLOSE_OPS: list = [
    lambda s: s.load_messages(conversation_id="x"),
    lambda s: s.append_messages(conversation_id="x", messages=[user_request("hi")]),
    lambda s: s.list_conversations(),
    lambda s: s.get_conversation(conversation_id="x"),
    lambda s: s.delete_conversation(conversation_id="x"),
    lambda s: s.fork_conversation(source="x", new_id="y"),
]


@pytest.mark.parametrize("op_idx", range(len(_AFTER_CLOSE_OPS)), ids=[
    "load", "append", "list", "get", "delete", "fork",
])
async def test_every_public_method_raises_after_close(store: MessageStore, op_idx: int) -> None:
    await store.aclose()
    op = _AFTER_CLOSE_OPS[op_idx]
    with pytest.raises(StoreClosedError):
        await op(store)


# ---------------------------------------------------------------------------
# Corruption recovery
# ---------------------------------------------------------------------------


async def test_corrupt_message_json_raises_serialization_error_sqlite(tmp_path) -> None:
    """If a row's JSON is corrupt, load_messages must raise SerializationError —
    not leak JSONDecodeError or ValidationError."""
    db_path = tmp_path / "corrupt.sqlite"
    s = SQLiteMessageStore(db_path)
    # Seed one valid message so the conversation row exists.
    await s.append_messages(conversation_id="c", messages=[user_request("hi")])
    await s.aclose()

    # Hand-corrupt one row.
    raw = sqlite3.connect(db_path)
    try:
        raw.execute(
            "UPDATE messages SET message_json = ? WHERE conversation_id = ?",
            ("{not valid json", "c"),
        )
        raw.commit()
    finally:
        raw.close()

    s2 = SQLiteMessageStore(db_path)
    with pytest.raises(SerializationError):
        await s2.load_messages(conversation_id="c")
    await s2.aclose()


@pytest.mark.skipif(not _HAVE_PG, reason="psycopg not installed")
async def test_corrupt_message_json_raises_serialization_error_postgres(_pg_url) -> None:
    if _pg_url is None:
        pytest.skip("Postgres not available")
    s = PostgresMessageStore(_pg_url)
    pool = await s._ensure_pool()
    async with pool.connection() as conn, conn.cursor() as cur:
        await cur.execute("TRUNCATE conversations CASCADE")

    await s.append_messages(conversation_id="c", messages=[user_request("hi")])

    # Replace JSONB with something that deserialises into a non-message shape.
    # We can't write malformed JSON into a JSONB column (Postgres validates it),
    # but we can write *structurally invalid* JSON that fails pydantic validation.
    async with pool.connection() as conn, conn.cursor() as cur:
        await cur.execute(
            "UPDATE messages SET message_json = %s::jsonb WHERE conversation_id = %s",
            (json.dumps({"not": "a real message"}), "c"),
        )

    with pytest.raises(SerializationError):
        await s.load_messages(conversation_id="c")
    await s.aclose()


# ---------------------------------------------------------------------------
# SQLite-specific: contention with raw locks
# ---------------------------------------------------------------------------


async def test_sqlite_aclose_during_inflight_write_no_corruption(tmp_path) -> None:
    """aclose racing with append: either the write wins, or we get StoreClosedError
    on a later op. Either way the file must remain a valid SQLite DB."""
    db_path = tmp_path / "race.sqlite"
    s = SQLiteMessageStore(db_path)

    # Prime the connection so aclose has something to close.
    await s.append_messages(conversation_id="c", messages=[user_request("seed")])

    async def writer() -> None:
        try:
            for i in range(20):
                await s.append_messages(
                    conversation_id="c",
                    messages=[user_request(f"m{i}")],
                )
        except (StoreClosedError, sqlite3.ProgrammingError, ValueError):
            # StoreClosedError is the clean case: the store noticed it was
            # closed before invoking aiosqlite. The other two surface when
            # aclose lands mid-op — aiosqlite's internal worker raises
            # ValueError("no active connection") or sqlite3.ProgrammingError
            # before our wrapper can intercept. All three mean the same thing
            # for this contract: "write didn't survive the close". The
            # post-condition below verifies the file is still readable.
            pass

    async def closer() -> None:
        await asyncio.sleep(0.01)
        await s.aclose()

    await asyncio.gather(writer(), closer())

    # Reopen and confirm we can still read — file must not be corrupted.
    s2 = SQLiteMessageStore(db_path)
    try:
        msgs = await s2.load_messages(conversation_id="c")
        # At minimum the seed message survived.
        assert len(msgs) >= 1
    finally:
        await s2.aclose()


async def test_extract_metadata_uniformly_rejects_garbage() -> None:
    from pya_memory._serde import extract_metadata

    for garbage in ["not a message", 42, None, {"kind": "request"}, object()]:
        with pytest.raises(TypeError):
            extract_metadata(garbage)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Mid-transaction failures
# ---------------------------------------------------------------------------


async def test_sqlite_append_failure_does_not_corrupt_aggregates(tmp_path, monkeypatch) -> None:
    """If executemany fails mid-append, the conversation row aggregates must
    reflect only the messages that actually landed (i.e. zero — single transaction)."""
    s = SQLiteMessageStore(tmp_path / "rollback.sqlite")
    await s.append_messages(conversation_id="c", messages=[user_request("seed"), text_response("seed-resp")])

    info_before = await s.get_conversation(conversation_id="c")
    assert info_before.message_count == 2

    # Monkeypatch the underlying connection's executemany to blow up.
    conn = await s._connection()
    original = conn.executemany

    async def boom(*args, **kwargs):
        raise aiosqlite.OperationalError("simulated mid-append failure")

    monkeypatch.setattr(conn, "executemany", boom)

    with pytest.raises(aiosqlite.OperationalError):
        await s.append_messages(
            conversation_id="c",
            messages=[user_request("a"), text_response("b"), user_request("c")],
        )

    # Restore and verify aggregates are unchanged.
    monkeypatch.setattr(conn, "executemany", original)
    info_after = await s.get_conversation(conversation_id="c")
    # NB: SQLite implementation has no explicit BEGIN/ROLLBACK in _append_locked;
    # the UPDATE aggregates step is *after* executemany, so a failure there means
    # neither the messages nor the aggregate update happened. Count stays at 2.
    assert info_after.message_count == 2
    await s.aclose()
