"""SQLite `MessageStore` backed by `aiosqlite`."""

from __future__ import annotations

import asyncio
import logging
import os
import random
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import aiosqlite
from pydantic_ai.messages import ModelMessage

from ..._logutil import log_duration
from ..._serde import deserialize_message, extract_metadata, serialize_message
from ...store import (
    ConversationExistsError,
    ConversationInfo,
    ConversationNotFoundError,
    MessageKind,
    MessageStore,
    OwnerMismatchError,
    StoreClosedError,
    _validate_conversation_id,
)
from .._migrate import discover, split_statements

logger = logging.getLogger(__name__)

_MIGRATIONS_PACKAGE = "pya_memory.backends.sqlite.migrations"


def _iso(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat()


def _parse_dt(s: str | None) -> datetime | None:
    if s is None:
        return None
    return datetime.fromisoformat(s)


_BUSY_RETRY_ATTEMPTS = 20
_BUSY_RETRY_BASE_DELAY = 0.01  # seconds
_BUSY_RETRY_MAX_DELAY = 0.5


async def _begin_immediate_with_retry(conn: aiosqlite.Connection) -> None:
    """Issue `BEGIN IMMEDIATE`, retrying on SQLITE_BUSY.

    The C-level `busy_timeout` covers most contention but does not retry on
    SQLITE_BUSY returned at the instant of BEGIN IMMEDIATE when multiple
    processes/connections race for the write lock simultaneously. An
    application-level retry with randomised exponential backoff resolves
    that without serialising every operation. Total worst-case wait:
    ~10 seconds across 20 attempts, well above any sane append duration.
    """
    delay = _BUSY_RETRY_BASE_DELAY
    last_exc: Exception | None = None
    for attempt in range(_BUSY_RETRY_ATTEMPTS):
        try:
            await conn.execute("BEGIN IMMEDIATE")
            return
        except aiosqlite.OperationalError as exc:
            msg = str(exc).lower()
            if "locked" not in msg and "busy" not in msg:
                raise
            last_exc = exc
            logger.warning(
                "begin_immediate retry attempt=%d max_attempts=%d",
                attempt + 1,
                _BUSY_RETRY_ATTEMPTS,
                extra={
                    "attempt": attempt + 1,
                    "max_attempts": _BUSY_RETRY_ATTEMPTS,
                },
            )
            await asyncio.sleep(delay * (1 + random.random()))
            delay = min(delay * 2, _BUSY_RETRY_MAX_DELAY)
    logger.error(
        "begin_immediate exhausted max_attempts=%d",
        _BUSY_RETRY_ATTEMPTS,
        extra={"max_attempts": _BUSY_RETRY_ATTEMPTS},
    )
    raise last_exc if last_exc else aiosqlite.OperationalError("BEGIN IMMEDIATE failed")


class SQLiteMessageStore(MessageStore):
    """Single-file SQLite store using WAL mode for concurrent readers.

    The connection is opened lazily on the first method call. `aclose()` releases it;
    `async with` is also supported but optional.

    Migrations are discovered from `pya_memory.backends.sqlite.migrations` and
    applied automatically on first connect, behind a `BEGIN IMMEDIATE` write
    lock so concurrent processes starting at once converge to one applier.
    Pass `auto_migrate=False` to skip and call `await store.migrate()` from
    a deploy step instead.
    """

    def __init__(
        self,
        path: str | Path = "chat.sqlite",
        *,
        auto_migrate: bool = True,
    ) -> None:
        self._path = str(path)
        self._auto_migrate = auto_migrate
        self._conn: aiosqlite.Connection | None = None
        self._closed = False
        self._init_lock = asyncio.Lock()
        # Serialise the read-modify-write inside append/fork. aiosqlite serialises
        # individual SQL calls but asyncio can interleave Python logic between
        # awaits, so two concurrent appends to the same store could otherwise
        # both read next_index=N and race on INSERT.
        self._write_lock = asyncio.Lock()

    async def _open_unlocked(self) -> aiosqlite.Connection:
        """Open the raw connection. Caller must hold `_init_lock`."""
        parent = os.path.dirname(self._path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        # Autocommit mode (isolation_level=None) — we manage write
        # transactions explicitly with `BEGIN IMMEDIATE` so reads don't
        # hold write locks, and multi-process appends serialise cleanly
        # via SQLite's own file-level locking.
        #
        # `timeout=10.0` sets the C-level busy handler so contention
        # waits up to 10s instead of raising "database is locked". It
        # must be set at connect time — a later PRAGMA busy_timeout
        # has subtle gaps in autocommit mode where the handler isn't
        # consulted for the very first lock acquisition on a fresh
        # connection.
        conn = await aiosqlite.connect(
            self._path,
            isolation_level=None,
            timeout=10.0,
        )
        try:
            await conn.execute("PRAGMA busy_timeout=10000")
            await conn.execute("PRAGMA journal_mode=WAL")
            await conn.execute("PRAGMA foreign_keys=ON")
        except BaseException:
            await conn.close()
            raise
        logger.info(
            "sqlite open path=%s journal_mode=WAL",
            self._path,
            extra={"backend": "sqlite", "path": self._path},
        )
        return conn

    async def _connection(self) -> aiosqlite.Connection:
        if self._closed:
            raise StoreClosedError("SQLiteMessageStore is closed")
        if self._conn is not None:
            return self._conn
        async with self._init_lock:
            if self._conn is None:
                conn = await self._open_unlocked()
                try:
                    if self._auto_migrate:
                        await self._run_migrations(conn)
                except BaseException:
                    await conn.close()
                    raise
                self._conn = conn
        return self._conn

    async def migrate(self) -> None:
        """Apply pending migrations explicitly. Useful with `auto_migrate=False`.

        Idempotent and safe to call multiple times — already-applied migrations
        are skipped via the `pya_memory_schema_version` table.
        """
        if self._closed:
            raise StoreClosedError("SQLiteMessageStore is closed")
        async with self._init_lock:
            if self._conn is None:
                self._conn = await self._open_unlocked()
        await self._run_migrations(self._conn)

    async def _run_migrations(self, conn: aiosqlite.Connection) -> None:
        migrations = discover(_MIGRATIONS_PACKAGE)
        if not migrations:
            return
        await _begin_immediate_with_retry(conn)
        try:
            await conn.execute(
                "CREATE TABLE IF NOT EXISTS pya_memory_schema_version ("
                "    version INTEGER PRIMARY KEY,"
                "    name TEXT NOT NULL,"
                "    applied_at TEXT NOT NULL"
                ")"
            )
            async with conn.execute(
                "SELECT version FROM pya_memory_schema_version"
            ) as cur:
                applied = {row[0] for row in await cur.fetchall()}
            now = _iso(datetime.now(UTC))
            for mig in migrations:
                if mig.version in applied:
                    continue
                for stmt in split_statements(mig.sql):
                    await conn.execute(stmt)
                await conn.execute(
                    "INSERT INTO pya_memory_schema_version "
                    "(version, name, applied_at) VALUES (?, ?, ?)",
                    (mig.version, mig.name, now),
                )
                logger.info(
                    "migration applied backend=sqlite version=%d",
                    mig.version,
                    extra={"backend": "sqlite", "version": mig.version},
                )
            await conn.execute("COMMIT")
        except BaseException as exc:
            await conn.execute("ROLLBACK")
            logger.error(
                "migration failed backend=sqlite error_class=%s",
                type(exc).__name__,
                extra={"backend": "sqlite", "error_class": type(exc).__name__},
            )
            raise

    async def append_messages(
        self,
        *,
        conversation_id: str,
        messages: list[ModelMessage],
        owner_id: str | None = None,
    ) -> None:
        conversation_id = _validate_conversation_id(conversation_id)
        if not messages:
            return
        conn = await self._connection()
        with log_duration(
            logger,
            logging.DEBUG,
            "append",
            backend="sqlite",
            conv_id=conversation_id,
            count=len(messages),
        ):
            async with self._write_lock:
                await self._append_locked(conn, conversation_id, messages, owner_id)

    async def _append_locked(
        self,
        conn: aiosqlite.Connection,
        conversation_id: str,
        messages: list[ModelMessage],
        owner_id: str | None,
    ) -> None:
        now = _iso(datetime.now(UTC))

        # BEGIN IMMEDIATE acquires the database's write lock right now (waiting
        # up to busy_timeout if another process has it). Holding it across the
        # SELECT message_count + INSERT messages + UPDATE aggregates makes the
        # whole read-modify-write atomic *across processes*, not just across
        # asyncio coroutines in one process.
        await _begin_immediate_with_retry(conn)
        try:
            await conn.execute(
                "INSERT OR IGNORE INTO conversations "
                "(conversation_id, owner_id, created_at, updated_at) "
                "VALUES (?, ?, ?, ?)",
                (conversation_id, owner_id, now, now),
            )
            async with conn.execute(
                "SELECT owner_id, message_count FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ) as cur:
                existing_owner, next_index = await cur.fetchone()

            if owner_id is not None:
                if existing_owner is None:
                    await conn.execute(
                        "UPDATE conversations SET owner_id = ? WHERE conversation_id = ?",
                        (owner_id, conversation_id),
                    )
                elif existing_owner != owner_id:
                    logger.warning(
                        "owner_mismatch backend=sqlite conv_id=%s",
                        conversation_id,
                        extra={"backend": "sqlite", "conv_id": conversation_id},
                    )
                    raise OwnerMismatchError(
                        f"conversation {conversation_id!r} is owned by {existing_owner!r}, "
                        f"not {owner_id!r}"
                    )

            rows = []
            sum_input = 0
            sum_output = 0
            last_model: str | None = None
            for offset, msg in enumerate(messages):
                meta = extract_metadata(msg)
                rows.append(
                    (
                        conversation_id,
                        next_index + offset,
                        serialize_message(msg),
                        meta.kind,
                        meta.run_id,
                        meta.model_name,
                        int(meta.has_tool_calls),
                        int(meta.has_thinking),
                        int(meta.has_files),
                        int(meta.has_compaction),
                        int(meta.has_native_tools),
                        meta.input_tokens,
                        meta.output_tokens,
                        _iso(meta.timestamp) if meta.timestamp else None,
                    )
                )
                if meta.input_tokens:
                    sum_input += meta.input_tokens
                if meta.output_tokens:
                    sum_output += meta.output_tokens
                if meta.model_name:
                    last_model = meta.model_name

            # Drop OR IGNORE here: with BEGIN IMMEDIATE we hold the write lock,
            # so collisions on (conversation_id, message_index) can only mean a
            # real bug. Surfacing IntegrityError beats silent data loss.
            await conn.executemany(
                "INSERT INTO messages "
                "(conversation_id, message_index, message_json, kind, run_id, model_name, "
                " has_tool_calls, has_thinking, has_files, has_compaction, has_native_tools, "
                " input_tokens, output_tokens, timestamp) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )

            await conn.execute(
                "UPDATE conversations SET "
                "  updated_at = ?, "
                "  message_count = message_count + ?, "
                "  total_input_tokens = total_input_tokens + ?, "
                "  total_output_tokens = total_output_tokens + ?, "
                "  last_model_name = COALESCE(?, last_model_name) "
                "WHERE conversation_id = ?",
                (now, len(messages), sum_input, sum_output, last_model, conversation_id),
            )
            await conn.execute("COMMIT")
        except BaseException:
            await conn.execute("ROLLBACK")
            raise

    async def load_messages(
        self,
        *,
        conversation_id: str,
        kinds: Sequence[MessageKind] | None = None,
        models: Sequence[str] | None = None,
        since: datetime | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[ModelMessage]:
        conversation_id = _validate_conversation_id(conversation_id)
        conn = await self._connection()

        clauses = ["conversation_id = ?"]
        params: list[object] = [conversation_id]
        if kinds:
            clauses.append(f"kind IN ({','.join('?' * len(kinds))})")
            params.extend(kinds)
        if models:
            clauses.append(f"model_name IN ({','.join('?' * len(models))})")
            params.extend(models)
        if since is not None:
            clauses.append("timestamp >= ?")
            params.append(_iso(since))

        sql = (
            f"SELECT message_json FROM messages WHERE {' AND '.join(clauses)} "
            f"ORDER BY message_index ASC"
        )
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params.extend([limit, offset])
        elif offset:
            sql += " LIMIT -1 OFFSET ?"
            params.append(offset)

        with log_duration(
            logger,
            logging.DEBUG,
            "load",
            backend="sqlite",
            conv_id=conversation_id,
        ):
            async with conn.execute(sql, params) as cur:
                rows = await cur.fetchall()
            return [deserialize_message(r[0]) for r in rows]

    async def list_conversations(
        self,
        *,
        owner_id: str | None = None,
        limit: int = 50,
        before: datetime | None = None,
    ) -> list[ConversationInfo]:
        conn = await self._connection()
        clauses: list[str] = []
        params: list[object] = []
        if owner_id is not None:
            clauses.append("owner_id = ?")
            params.append(owner_id)
        if before is not None:
            clauses.append("updated_at < ?")
            params.append(_iso(before))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            "SELECT conversation_id, owner_id, created_at, updated_at, message_count, "
            "       total_input_tokens, total_output_tokens, last_model_name, title "
            f"FROM conversations {where} "
            "ORDER BY updated_at DESC LIMIT ?"
        )
        params.append(limit)
        async with conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
        return [self._row_to_info(r) for r in rows]

    async def get_conversation(self, *, conversation_id: str) -> ConversationInfo | None:
        conversation_id = _validate_conversation_id(conversation_id)
        conn = await self._connection()
        async with conn.execute(
            "SELECT conversation_id, owner_id, created_at, updated_at, message_count, "
            "       total_input_tokens, total_output_tokens, last_model_name, title "
            "FROM conversations WHERE conversation_id = ?",
            (conversation_id,),
        ) as cur:
            row = await cur.fetchone()
        return self._row_to_info(row) if row else None

    async def delete_conversation(self, *, conversation_id: str) -> None:
        conversation_id = _validate_conversation_id(conversation_id)
        conn = await self._connection()
        # CASCADE delete touches the messages table — use IMMEDIATE so we
        # don't race with another process appending mid-delete.
        await _begin_immediate_with_retry(conn)
        try:
            await conn.execute(
                "DELETE FROM conversations WHERE conversation_id = ?", (conversation_id,)
            )
            await conn.execute("COMMIT")
        except BaseException:
            await conn.execute("ROLLBACK")
            raise

    async def fork_conversation(
        self,
        *,
        source: str,
        new_id: str,
        owner_id: str | None = None,
    ) -> None:
        source = _validate_conversation_id(source)
        new_id = _validate_conversation_id(new_id)
        conn = await self._connection()
        async with self._write_lock:
            await self._fork_locked(conn, source, new_id, owner_id)

    async def _fork_locked(
        self,
        conn: aiosqlite.Connection,
        source: str,
        new_id: str,
        owner_id: str | None,
    ) -> None:
        await _begin_immediate_with_retry(conn)
        try:
            async with conn.execute(
                "SELECT owner_id, created_at, message_count, total_input_tokens, "
                "       total_output_tokens, last_model_name, title "
                "FROM conversations WHERE conversation_id = ?",
                (source,),
            ) as cur:
                src_row = await cur.fetchone()
            if src_row is None:
                logger.warning(
                    "fork source_missing backend=sqlite source=%s",
                    source,
                    extra={"backend": "sqlite", "conv_id": source},
                )
                raise ConversationNotFoundError(f"source conversation {source!r} does not exist")

            async with conn.execute(
                "SELECT 1 FROM conversations WHERE conversation_id = ?", (new_id,)
            ) as cur:
                if await cur.fetchone() is not None:
                    logger.warning(
                        "fork target_exists backend=sqlite new_id=%s",
                        new_id,
                        extra={"backend": "sqlite", "conv_id": new_id},
                    )
                    raise ConversationExistsError(f"target conversation {new_id!r} already exists")

            src_owner, created_at, msg_count, tin, tout, last_model, title = src_row
            now = _iso(datetime.now(UTC))
            new_owner = owner_id if owner_id is not None else src_owner

            await conn.execute(
                "INSERT INTO conversations (conversation_id, owner_id, created_at, updated_at, "
                " message_count, total_input_tokens, total_output_tokens, last_model_name, title) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (new_id, new_owner, created_at, now, msg_count, tin, tout, last_model, title),
            )
            await conn.execute(
                "INSERT INTO messages "
                "(conversation_id, message_index, message_json, kind, run_id, model_name, "
                " has_tool_calls, has_thinking, has_files, has_compaction, has_native_tools, "
                " input_tokens, output_tokens, timestamp) "
                "SELECT ?, message_index, message_json, kind, run_id, model_name, "
                "       has_tool_calls, has_thinking, has_files, has_compaction, has_native_tools, "
                "       input_tokens, output_tokens, timestamp "
                "FROM messages WHERE conversation_id = ? ORDER BY message_index",
                (new_id, source),
            )
            await conn.execute("COMMIT")
        except BaseException:
            await conn.execute("ROLLBACK")
            raise

    async def aclose(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None
            logger.info(
                "sqlite close path=%s",
                self._path,
                extra={"backend": "sqlite", "path": self._path},
            )
        self._closed = True

    def _row_to_info(self, row: tuple) -> ConversationInfo:
        cid, owner, created, updated, mc, ti, to, lm, title = row
        return ConversationInfo(
            conversation_id=cid,
            owner_id=owner,
            created_at=_parse_dt(created),
            updated_at=_parse_dt(updated),
            message_count=mc,
            total_input_tokens=ti,
            total_output_tokens=to,
            last_model_name=lm,
            title=title,
        )
