"""PostgreSQL `MessageStore` backed by psycopg async + a connection pool."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Sequence
from datetime import UTC, datetime

from psycopg.rows import tuple_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool
from pydantic_ai.messages import ModelMessage

from ..._logutil import log_duration
from ..._serde import deserialize_message, extract_metadata, messages_to_jsonable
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

_MIGRATIONS_PACKAGE = "pya_memory.backends.postgres.migrations"

# Arbitrary constant for the session-level advisory lock that serialises
# concurrent migration sweeps. The lock space is application-wide on the
# server, so the value must be stable and unique-enough to not collide
# with whatever else the host application uses. 'pya_memory' as ASCII bytes
# fits in 8 bytes — fine for bigint pg_advisory_lock().
_MIGRATION_LOCK_ID = 0x707961_6D656D_6F7279 & ((1 << 63) - 1)


class PostgresMessageStore(MessageStore):
    """Postgres store using `psycopg` async + `AsyncConnectionPool`.

    The pool opens lazily on the first method call. Connection string can be passed
    explicitly, or omitted to read `DATABASE_URL` from the environment.

    Migrations are discovered from `pya_memory.backends.postgres.migrations` and
    applied automatically when the pool opens, serialised across processes via
    `pg_advisory_lock`. Pass `auto_migrate=False` and call `await store.migrate()`
    from a deploy step if you'd rather drive it yourself.
    """

    def __init__(
        self,
        conninfo: str | None = None,
        *,
        min_size: int = 1,
        max_size: int = 10,
        auto_migrate: bool = True,
    ) -> None:
        self._conninfo = conninfo or os.getenv("DATABASE_URL")
        if not self._conninfo:
            raise ValueError(
                "PostgresMessageStore needs a conninfo string or DATABASE_URL env var"
            )
        self._min_size = min_size
        self._max_size = max_size
        self._auto_migrate = auto_migrate
        self._pool: AsyncConnectionPool | None = None
        self._closed = False
        self._init_lock = asyncio.Lock()

    async def _open_pool(self) -> AsyncConnectionPool:
        """Open the raw pool. Caller must hold `_init_lock`."""
        pool = AsyncConnectionPool(
            self._conninfo,
            min_size=self._min_size,
            max_size=self._max_size,
            open=False,
        )
        await pool.open(wait=True)
        logger.info(
            "postgres open min_size=%d max_size=%d",
            self._min_size,
            self._max_size,
            extra={
                "backend": "postgres",
                "min_size": self._min_size,
                "max_size": self._max_size,
            },
        )
        return pool

    async def _ensure_pool(self) -> AsyncConnectionPool:
        if self._closed:
            raise StoreClosedError("PostgresMessageStore is closed")
        if self._pool is not None:
            return self._pool
        async with self._init_lock:
            if self._pool is None:
                pool = await self._open_pool()
                try:
                    if self._auto_migrate:
                        await self._run_migrations(pool)
                except BaseException:
                    await pool.close()
                    raise
                self._pool = pool
        return self._pool

    async def migrate(self) -> None:
        """Apply pending migrations explicitly. Useful with `auto_migrate=False`.

        Idempotent and safe to call multiple times — already-applied migrations
        are skipped via the `pya_memory_schema_version` table. Concurrent calls
        across processes serialise on a session-level `pg_advisory_lock`.
        """
        if self._closed:
            raise StoreClosedError("PostgresMessageStore is closed")
        async with self._init_lock:
            if self._pool is None:
                self._pool = await self._open_pool()
        await self._run_migrations(self._pool)

    async def _run_migrations(self, pool: AsyncConnectionPool) -> None:
        migrations = discover(_MIGRATIONS_PACKAGE)
        if not migrations:
            return
        async with pool.connection() as conn:
            # Autocommit so the advisory lock and the schema_version DDL
            # don't sit inside one giant tx that we'd have to manage by hand.
            # The lock is session-scoped — toggling autocommit doesn't release
            # it. Per-migration tx is reintroduced via `set_autocommit(False)`
            # around each apply.
            await conn.set_autocommit(True)
            async with conn.cursor() as cur:
                await cur.execute("SELECT pg_advisory_lock(%s)", (_MIGRATION_LOCK_ID,))
                try:
                    await cur.execute(
                        "CREATE TABLE IF NOT EXISTS pya_memory_schema_version ("
                        "    version INTEGER PRIMARY KEY,"
                        "    name TEXT NOT NULL,"
                        "    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()"
                        ")"
                    )
                    await cur.execute("SELECT version FROM pya_memory_schema_version")
                    applied = {row[0] for row in await cur.fetchall()}

                    for mig in migrations:
                        if mig.version in applied:
                            continue
                        await conn.set_autocommit(False)
                        try:
                            for stmt in split_statements(mig.sql):
                                await cur.execute(stmt)
                            await cur.execute(
                                "INSERT INTO pya_memory_schema_version "
                                "(version, name) VALUES (%s, %s)",
                                (mig.version, mig.name),
                            )
                            await conn.commit()
                            logger.info(
                                "migration applied backend=postgres version=%d",
                                mig.version,
                                extra={"backend": "postgres", "version": mig.version},
                            )
                        except BaseException as exc:
                            await conn.rollback()
                            logger.error(
                                "migration failed backend=postgres version=%d error_class=%s",
                                mig.version,
                                type(exc).__name__,
                                extra={
                                    "backend": "postgres",
                                    "version": mig.version,
                                    "error_class": type(exc).__name__,
                                },
                            )
                            raise
                        finally:
                            await conn.set_autocommit(True)
                finally:
                    # Always release before returning the connection to the pool —
                    # pooled sessions could be re-used and the lock is session-scoped.
                    await cur.execute(
                        "SELECT pg_advisory_unlock(%s)", (_MIGRATION_LOCK_ID,)
                    )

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
        pool = await self._ensure_pool()
        now = datetime.now(UTC)
        jsonable = messages_to_jsonable(messages)

        with log_duration(
            logger,
            logging.DEBUG,
            "append",
            backend="postgres",
            conv_id=conversation_id,
            count=len(messages),
        ):
            await self._append_locked(
                pool, conversation_id, messages, owner_id, now, jsonable
            )

    async def _append_locked(
        self,
        pool: AsyncConnectionPool,
        conversation_id: str,
        messages: list[ModelMessage],
        owner_id: str | None,
        now: datetime,
        jsonable: list[dict],
    ) -> None:
        async with (
            pool.connection() as conn,
            conn.transaction(),
            conn.cursor(row_factory=tuple_row) as cur,
        ):
            # Upsert the conversations row atomically — no-op if another writer
            # got there first. Either way, the subsequent FOR UPDATE serialises
            # concurrent writers on this row.
            await cur.execute(
                "INSERT INTO conversations "
                "(conversation_id, owner_id, created_at, updated_at) "
                "VALUES (%s, %s, %s, %s) "
                "ON CONFLICT (conversation_id) DO NOTHING",
                (conversation_id, owner_id, now, now),
            )
            await cur.execute(
                "SELECT owner_id, message_count FROM conversations "
                "WHERE conversation_id = %s FOR UPDATE",
                (conversation_id,),
            )
            existing_owner, next_index = await cur.fetchone()

            if owner_id is not None:
                if existing_owner is None:
                    await cur.execute(
                        "UPDATE conversations SET owner_id = %s "
                        "WHERE conversation_id = %s",
                        (owner_id, conversation_id),
                    )
                elif existing_owner != owner_id:
                    logger.warning(
                        "owner_mismatch backend=postgres conv_id=%s",
                        conversation_id,
                        extra={"backend": "postgres", "conv_id": conversation_id},
                    )
                    raise OwnerMismatchError(
                        f"conversation {conversation_id!r} is owned by "
                        f"{existing_owner!r}, not {owner_id!r}"
                    )

            rows = []
            sum_input = 0
            sum_output = 0
            last_model: str | None = None
            for offset, (msg, msg_json) in enumerate(zip(messages, jsonable, strict=True)):
                meta = extract_metadata(msg)
                rows.append(
                    (
                        conversation_id,
                        next_index + offset,
                        Jsonb(msg_json),
                        meta.kind,
                        meta.run_id,
                        meta.model_name,
                        meta.has_tool_calls,
                        meta.has_thinking,
                        meta.has_files,
                        meta.has_compaction,
                        meta.has_native_tools,
                        meta.input_tokens,
                        meta.output_tokens,
                        meta.timestamp,
                    )
                )
                if meta.input_tokens:
                    sum_input += meta.input_tokens
                if meta.output_tokens:
                    sum_output += meta.output_tokens
                if meta.model_name:
                    last_model = meta.model_name

            await cur.executemany(
                "INSERT INTO messages "
                "(conversation_id, message_index, message_json, kind, run_id, model_name, "
                " has_tool_calls, has_thinking, has_files, has_compaction, has_native_tools, "
                " input_tokens, output_tokens, timestamp) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (conversation_id, message_index) DO NOTHING",
                rows,
            )

            await cur.execute(
                "UPDATE conversations SET "
                "  updated_at = %s, "
                "  message_count = message_count + %s, "
                "  total_input_tokens = total_input_tokens + %s, "
                "  total_output_tokens = total_output_tokens + %s, "
                "  last_model_name = COALESCE(%s, last_model_name) "
                "WHERE conversation_id = %s",
                (now, len(messages), sum_input, sum_output, last_model, conversation_id),
            )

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
        pool = await self._ensure_pool()

        clauses = ["conversation_id = %s"]
        params: list[object] = [conversation_id]
        if kinds:
            clauses.append("kind = ANY(%s)")
            params.append(list(kinds))
        if models:
            clauses.append("model_name = ANY(%s)")
            params.append(list(models))
        if since is not None:
            clauses.append("timestamp >= %s")
            params.append(since)

        sql = (
            f"SELECT message_json FROM messages WHERE {' AND '.join(clauses)} "
            f"ORDER BY message_index ASC"
        )
        if limit is not None:
            sql += " LIMIT %s OFFSET %s"
            params.extend([limit, offset])
        elif offset:
            sql += " OFFSET %s"
            params.append(offset)

        with log_duration(
            logger,
            logging.DEBUG,
            "load",
            backend="postgres",
            conv_id=conversation_id,
        ):
            async with pool.connection() as conn, conn.cursor(row_factory=tuple_row) as cur:
                await cur.execute(sql, params)
                rows = await cur.fetchall()

            # psycopg returns JSONB as a parsed dict; re-encode to feed the per-message
            # TypeAdapter (which validates JSON strings).
            return [deserialize_message(json.dumps(msg_json)) for (msg_json,) in rows]

    async def list_conversations(
        self,
        *,
        owner_id: str | None = None,
        limit: int = 50,
        before: datetime | None = None,
    ) -> list[ConversationInfo]:
        pool = await self._ensure_pool()
        clauses: list[str] = []
        params: list[object] = []
        if owner_id is not None:
            clauses.append("owner_id = %s")
            params.append(owner_id)
        if before is not None:
            clauses.append("updated_at < %s")
            params.append(before)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            "SELECT conversation_id, owner_id, created_at, updated_at, message_count, "
            "       total_input_tokens, total_output_tokens, last_model_name, title "
            f"FROM conversations {where} "
            "ORDER BY updated_at DESC LIMIT %s"
        )
        params.append(limit)
        async with pool.connection() as conn, conn.cursor(row_factory=tuple_row) as cur:
            await cur.execute(sql, params)
            rows = await cur.fetchall()
        return [self._row_to_info(r) for r in rows]

    async def get_conversation(self, *, conversation_id: str) -> ConversationInfo | None:
        conversation_id = _validate_conversation_id(conversation_id)
        pool = await self._ensure_pool()
        async with pool.connection() as conn, conn.cursor(row_factory=tuple_row) as cur:
            await cur.execute(
                "SELECT conversation_id, owner_id, created_at, updated_at, message_count, "
                "       total_input_tokens, total_output_tokens, last_model_name, title "
                "FROM conversations WHERE conversation_id = %s",
                (conversation_id,),
            )
            row = await cur.fetchone()
        return self._row_to_info(row) if row else None

    async def delete_conversation(self, *, conversation_id: str) -> None:
        conversation_id = _validate_conversation_id(conversation_id)
        pool = await self._ensure_pool()
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "DELETE FROM conversations WHERE conversation_id = %s",
                (conversation_id,),
            )

    async def fork_conversation(
        self,
        *,
        source: str,
        new_id: str,
        owner_id: str | None = None,
    ) -> None:
        source = _validate_conversation_id(source)
        new_id = _validate_conversation_id(new_id)
        pool = await self._ensure_pool()
        now = datetime.now(UTC)

        async with (
            pool.connection() as conn,
            conn.transaction(),
            conn.cursor(row_factory=tuple_row) as cur,
        ):
            await cur.execute(
                "SELECT owner_id, created_at, message_count, total_input_tokens, "
                "       total_output_tokens, last_model_name, title "
                "FROM conversations WHERE conversation_id = %s FOR UPDATE",
                (source,),
            )
            src_row = await cur.fetchone()
            if src_row is None:
                logger.warning(
                    "fork source_missing backend=postgres source=%s",
                    source,
                    extra={"backend": "postgres", "conv_id": source},
                )
                raise ConversationNotFoundError(
                    f"source conversation {source!r} does not exist"
                )

            await cur.execute(
                "SELECT 1 FROM conversations WHERE conversation_id = %s",
                (new_id,),
            )
            if await cur.fetchone() is not None:
                logger.warning(
                    "fork target_exists backend=postgres new_id=%s",
                    new_id,
                    extra={"backend": "postgres", "conv_id": new_id},
                )
                raise ConversationExistsError(
                    f"target conversation {new_id!r} already exists"
                )

            src_owner, created_at, msg_count, tin, tout, last_model, title = src_row
            new_owner = owner_id if owner_id is not None else src_owner

            await cur.execute(
                "INSERT INTO conversations (conversation_id, owner_id, created_at, updated_at, "
                " message_count, total_input_tokens, total_output_tokens, last_model_name, title) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (new_id, new_owner, created_at, now, msg_count, tin, tout, last_model, title),
            )
            await cur.execute(
                "INSERT INTO messages "
                "(conversation_id, message_index, message_json, kind, run_id, model_name, "
                " has_tool_calls, has_thinking, has_files, has_compaction, has_native_tools, "
                " input_tokens, output_tokens, timestamp) "
                "SELECT %s, message_index, message_json, kind, run_id, model_name, "
                "       has_tool_calls, has_thinking, has_files, has_compaction, has_native_tools, "
                "       input_tokens, output_tokens, timestamp "
                "FROM messages WHERE conversation_id = %s ORDER BY message_index",
                (new_id, source),
            )

    async def aclose(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None
            logger.info("postgres close", extra={"backend": "postgres"})
        self._closed = True

    def _row_to_info(self, row: tuple) -> ConversationInfo:
        cid, owner, created, updated, mc, ti, to, lm, title = row
        return ConversationInfo(
            conversation_id=cid,
            owner_id=owner,
            created_at=created,
            updated_at=updated,
            message_count=mc,
            total_input_tokens=ti,
            total_output_tokens=to,
            last_model_name=lm,
            title=title,
        )
