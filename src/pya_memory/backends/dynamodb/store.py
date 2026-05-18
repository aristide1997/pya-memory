"""DynamoDB `MessageStore` backed by aiobotocore + optional S3 offload for large messages.

Single-table layout:
- `pk` (S) = conversation_id
- `sk` (S) = "META" for the conversation aggregate, "MSG#<index:010d>" for messages
- One sparse GSI `GSI1` keyed on `gsi1_pk` (`"OWNER#<owner_id>"` on META rows) +
  `updated_at`, serving `list_conversations(owner_id=...)` newest-first.

Atomic append uses TransactWriteItems (one Update on META + N Puts for messages),
bounded by DynamoDB's 100-op transaction limit — so at most 99 messages per call.
Concurrent writers serialise on the META's `message_count`: a strongly-consistent
read computes the next message_index, then the conditional update enforces the
read-then-write atomically. Mismatches retry with jittered backoff.

Large messages (typically `BinaryContent` images > ~300 KB serialized) can be
offloaded to S3 by configuring `large_message_bucket=...`; without a bucket
configured, oversize messages raise `SerializationError`.
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Literal

import aiobotocore.session
from botocore.config import Config
from botocore.exceptions import ClientError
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
    SerializationError,
    StoreClosedError,
    _validate_conversation_id,
)
from ._migrations import SCHEMA_PK, run_migrations

logger = logging.getLogger(__name__)

# DynamoDB caps TransactWriteItems at 100 operations. One slot is reserved for the
# META Update/Put; the rest are message Puts.
_MAX_MESSAGES_PER_APPEND = 99

# DynamoDB item size limit is 400 KB. Reserve overhead for the key, metadata
# attributes, and protocol framing before the serialized message bytes.
_MAX_INLINE_BYTES = 400_000 - 2_000

# Default S3-offload trigger. Below this, messages stay inline in DynamoDB.
_DEFAULT_OFFLOAD_THRESHOLD = 300_000

# Optimistic retry tuning for the append loop.
_MAX_APPEND_RETRIES = 8
_BACKOFF_BASE = 0.02
_BACKOFF_CAP = 0.5

# Transient HTTP errors (DDB Local in particular returns 405 under concurrent load
# even on valid requests). Real AWS DynamoDB only returns these on genuine outages,
# so retrying is a no-op cost in production but lets the local stack work.
_TRANSIENT_HTTP_CODES = {"405", "500", "502", "503", "504"}
_TRANSIENT_ERROR_CODES = {
    "InternalServerError",
    "ServiceUnavailable",
    "RequestTimeout",
    "RequestTimeoutException",
}
_MAX_TRANSIENT_RETRIES = 10


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _parse_iso(s: str) -> datetime:
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt


def _msg_sk(index: int) -> str:
    return f"MSG#{index:010d}"


def _validate_user_conversation_id(conversation_id: str) -> str:
    """Validate a conversation_id and reject anything that collides with the
    reserved schema partition. Layered on top of the shared validator."""
    cid = _validate_conversation_id(conversation_id)
    if cid == SCHEMA_PK:
        raise ValueError(f"conversation_id {cid!r} is reserved by the DynamoDB backend")
    return cid


def _is_transient(exc: ClientError) -> bool:
    err = exc.response.get("Error", {})
    if err.get("Code") in _TRANSIENT_ERROR_CODES:
        return True
    status = str(exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode", ""))
    return status in _TRANSIENT_HTTP_CODES


async def _retry_transient(coro_factory):
    """Retry an async callable on transient HTTP errors. `coro_factory` must
    return a fresh coroutine on each call (a no-arg lambda or async function)."""
    for attempt in range(_MAX_TRANSIENT_RETRIES):
        try:
            return await coro_factory()
        except ClientError as exc:
            if not _is_transient(exc) or attempt == _MAX_TRANSIENT_RETRIES - 1:
                if _is_transient(exc):
                    logger.error(
                        "ddb retry exhausted max_attempts=%d error_code=%s",
                        _MAX_TRANSIENT_RETRIES,
                        exc.response.get("Error", {}).get("Code", ""),
                        extra={
                            "backend": "dynamodb",
                            "max_attempts": _MAX_TRANSIENT_RETRIES,
                            "error_code": exc.response.get("Error", {}).get("Code", ""),
                        },
                    )
                raise
            err_code = exc.response.get("Error", {}).get("Code", "")
            logger.warning(
                "ddb retry attempt=%d max_attempts=%d error_code=%s",
                attempt + 1,
                _MAX_TRANSIENT_RETRIES,
                err_code,
                extra={
                    "backend": "dynamodb",
                    "attempt": attempt + 1,
                    "max_attempts": _MAX_TRANSIENT_RETRIES,
                    "error_code": err_code,
                },
            )
            delay = min(_BACKOFF_CAP, _BACKOFF_BASE * (2 ** attempt)) * (
                0.5 + random.random()
            )
            await asyncio.sleep(delay)
    raise RuntimeError("unreachable")  # pragma: no cover


class DynamoDBMessageStore(MessageStore):
    """DynamoDB store using `aiobotocore`. AWS-native, scale-to-zero pricing.

    The DynamoDB client opens lazily on the first method call. When
    `large_message_bucket` is set, an S3 client opens alongside it to offload
    any serialized message larger than `large_message_threshold` bytes.

    Trade-offs vs SQL backends — these are intentional and documented:
      * Max 99 messages per `append_messages()` call (TransactWriteItems caps at 100 ops).
      * `list_conversations(owner_id=None)` performs a table Scan; prefer passing `owner_id`.
      * Per-message inline size cap of ~398 KB. Configure `large_message_bucket=...`
        to offload oversize messages to S3 transparently.
      * GSI reads are eventually consistent (~milliseconds).
      * Forked conversations share S3 blob references; `delete_conversation` does NOT
        delete S3 blobs. Use a bucket lifecycle policy for cleanup.
    """

    def __init__(
        self,
        table_name: str = "pya_memory",
        *,
        region_name: str | None = None,
        endpoint_url: str | None = None,
        session: Any | None = None,  # aiobotocore.session.AioSession
        auto_migrate: bool = True,
        billing_mode: Literal["PAY_PER_REQUEST", "PROVISIONED"] = "PAY_PER_REQUEST",
        provisioned_throughput: dict[str, int] | None = None,
        large_message_bucket: str | None = None,
        large_message_prefix: str = "messages/",
        large_message_threshold: int = _DEFAULT_OFFLOAD_THRESHOLD,
        s3_endpoint_url: str | None = None,
    ) -> None:
        self._table_name = table_name
        self._region = region_name or os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION")
        self._endpoint = endpoint_url or os.getenv("DYNAMODB_ENDPOINT_URL")
        self._session = session or aiobotocore.session.get_session()
        self._auto_migrate = auto_migrate
        self._billing_mode = billing_mode
        self._throughput = provisioned_throughput

        self._s3_bucket = large_message_bucket
        self._s3_prefix = large_message_prefix if large_message_prefix.endswith("/") else large_message_prefix + "/"
        self._offload_threshold = large_message_threshold
        self._s3_endpoint = s3_endpoint_url or os.getenv("AWS_S3_ENDPOINT_URL")

        self._ddb_cm: Any = None
        self._ddb: Any = None
        self._s3_cm: Any = None
        self._s3: Any = None
        self._s3_bucket_checked = False
        self._closed = False
        self._init_lock = asyncio.Lock()

    # ----- lifecycle ----------------------------------------------------------

    async def _ensure_ddb(self) -> Any:
        if self._closed:
            raise StoreClosedError("DynamoDBMessageStore is closed")
        if self._ddb is not None:
            return self._ddb
        async with self._init_lock:
            if self._ddb is None:
                cm = self._session.create_client(
                    "dynamodb",
                    region_name=self._region,
                    endpoint_url=self._endpoint,
                    config=Config(
                        retries={"mode": "adaptive", "total_max_attempts": 10},
                        max_pool_connections=50,
                    ),
                )
                client = await cm.__aenter__()
                try:
                    if self._auto_migrate:
                        await run_migrations(
                            client,
                            self._table_name,
                            billing_mode=self._billing_mode,
                            provisioned_throughput=self._throughput,
                        )
                except BaseException:
                    await cm.__aexit__(None, None, None)
                    raise
                self._ddb_cm = cm
                self._ddb = client
                logger.info(
                    "dynamodb open table=%s s3_bucket=%s threshold=%d",
                    self._table_name,
                    self._s3_bucket or "",
                    self._offload_threshold,
                    extra={
                        "backend": "dynamodb",
                        "table": self._table_name,
                        "s3_bucket": self._s3_bucket,
                        "threshold": self._offload_threshold,
                    },
                )
        return self._ddb

    async def _ensure_s3(self) -> Any:
        if self._s3_bucket is None:
            raise RuntimeError("S3 offload not configured")
        if self._closed:
            raise StoreClosedError("DynamoDBMessageStore is closed")
        if self._s3 is not None:
            return self._s3
        async with self._init_lock:
            if self._s3 is None:
                cm = self._session.create_client(
                    "s3",
                    region_name=self._region,
                    endpoint_url=self._s3_endpoint,
                )
                client = await cm.__aenter__()
                self._s3_cm = cm
                self._s3 = client
                # Fail fast on misconfiguration the first time we actually need it.
                if not self._s3_bucket_checked:
                    try:
                        await client.head_bucket(Bucket=self._s3_bucket)
                    except ClientError as exc:
                        raise RuntimeError(
                            f"S3 bucket {self._s3_bucket!r} is not accessible: {exc}"
                        ) from exc
                    self._s3_bucket_checked = True
        return self._s3

    async def migrate(self) -> None:
        """Apply pending schema migrations explicitly. Useful with `auto_migrate=False`.

        Idempotent across processes — already-applied migrations are skipped via
        records under the reserved `__pya_schema__` partition; concurrent callers
        race on a `ConditionExpression` write rather than a global lock.
        """
        if self._closed:
            raise StoreClosedError("DynamoDBMessageStore is closed")
        async with self._init_lock:
            if self._ddb is None:
                cm = self._session.create_client(
                    "dynamodb",
                    region_name=self._region,
                    endpoint_url=self._endpoint,
                    config=Config(
                        retries={"mode": "adaptive", "total_max_attempts": 10},
                        max_pool_connections=50,
                    ),
                )
                self._ddb = await cm.__aenter__()
                self._ddb_cm = cm
        await run_migrations(
            self._ddb,
            self._table_name,
            billing_mode=self._billing_mode,
            provisioned_throughput=self._throughput,
        )

    async def aclose(self) -> None:
        was_open = self._ddb_cm is not None or self._s3_cm is not None
        try:
            if self._ddb_cm is not None:
                await self._ddb_cm.__aexit__(None, None, None)
        finally:
            self._ddb = None
            self._ddb_cm = None
        try:
            if self._s3_cm is not None:
                await self._s3_cm.__aexit__(None, None, None)
        finally:
            self._s3 = None
            self._s3_cm = None
        if was_open:
            logger.info(
                "dynamodb close table=%s",
                self._table_name,
                extra={"backend": "dynamodb", "table": self._table_name},
            )
        self._closed = True

    # ----- S3 helpers ---------------------------------------------------------

    def _s3_key(self, conversation_id: str, message_index: int) -> str:
        return f"{self._s3_prefix}{conversation_id}/{message_index:010d}.json"

    async def _offload_blob(self, conversation_id: str, message_index: int, body: str) -> str:
        s3 = await self._ensure_s3()
        key = self._s3_key(conversation_id, message_index)
        body_bytes = body.encode("utf-8")
        await s3.put_object(
            Bucket=self._s3_bucket,
            Key=key,
            Body=body_bytes,
            ContentType="application/json",
        )
        logger.info(
            "s3 offload conv_id=%s bytes=%d",
            conversation_id,
            len(body_bytes),
            extra={
                "backend": "dynamodb",
                "conv_id": conversation_id,
                "bytes": len(body_bytes),
            },
        )
        return key

    async def _fetch_blob(self, key: str) -> str:
        s3 = await self._ensure_s3()
        resp = await s3.get_object(Bucket=self._s3_bucket, Key=key)
        body = await resp["Body"].read()
        return body.decode("utf-8")

    # ----- append -------------------------------------------------------------

    async def append_messages(
        self,
        *,
        conversation_id: str,
        messages: list[ModelMessage],
        owner_id: str | None = None,
    ) -> None:
        conversation_id = _validate_user_conversation_id(conversation_id)
        if not messages:
            return
        if len(messages) > _MAX_MESSAGES_PER_APPEND:
            raise ValueError(
                f"DynamoDBMessageStore.append_messages can append at most "
                f"{_MAX_MESSAGES_PER_APPEND} messages per call (TransactWriteItems is "
                f"capped at 100 ops); got {len(messages)}. Split the list across multiple "
                f"calls."
            )

        client = await self._ensure_ddb()
        with log_duration(
            logger,
            logging.DEBUG,
            "append",
            backend="dynamodb",
            conv_id=conversation_id,
            count=len(messages),
        ):
            await self._append_impl(client, conversation_id, messages, owner_id)

    async def _append_impl(
        self,
        client: Any,
        conversation_id: str,
        messages: list[ModelMessage],
        owner_id: str | None,
    ) -> None:

        serialized = [serialize_message(m) for m in messages]
        metas = [extract_metadata(m) for m in messages]
        sizes = [len(s.encode("utf-8")) for s in serialized]

        # Decide inline vs offload per message. Offload requires a configured bucket;
        # otherwise oversize raises.
        offload_mask: list[bool] = []
        for i, size in enumerate(sizes):
            if size > _MAX_INLINE_BYTES:
                if self._s3_bucket is None:
                    raise SerializationError(
                        f"message at offset {i} is {size:,} bytes, exceeds DynamoDB's "
                        f"~{_MAX_INLINE_BYTES:,} byte inline limit. Configure "
                        f"`large_message_bucket=...` to offload large messages to S3."
                    )
                offload_mask.append(True)
            elif self._s3_bucket is not None and size > self._offload_threshold:
                offload_mask.append(True)
            else:
                offload_mask.append(False)

        sum_in = sum((mt.input_tokens or 0) for mt in metas)
        sum_out = sum((mt.output_tokens or 0) for mt in metas)
        last_model = next((mt.model_name for mt in reversed(metas) if mt.model_name), None)

        for attempt in range(_MAX_APPEND_RETRIES):
            meta_item = await self._get_meta(client, conversation_id, consistent=True)

            if meta_item is None:
                existing_owner: str | None = None
                expected_count = 0
                create_meta = True
            else:
                existing_owner = meta_item.get("owner_id", {}).get("S") if "owner_id" in meta_item else None
                expected_count = int(meta_item["message_count"]["N"])
                create_meta = False
                if (
                    owner_id is not None
                    and existing_owner is not None
                    and existing_owner != owner_id
                ):
                    logger.warning(
                        "owner_mismatch backend=dynamodb conv_id=%s",
                        conversation_id,
                        extra={"backend": "dynamodb", "conv_id": conversation_id},
                    )
                    raise OwnerMismatchError(
                        f"conversation {conversation_id!r} is owned by "
                        f"{existing_owner!r}, not {owner_id!r}"
                    )

            # Offload blobs *before* the transaction. If the transaction fails the
            # blobs become orphaned in S3 — same lifecycle policy that cleans up
            # after `delete_conversation` handles this.
            offload_keys: dict[int, str] = {}
            for offset, do_offload in enumerate(offload_mask):
                if do_offload:
                    idx = expected_count + offset
                    offload_keys[offset] = await self._offload_blob(
                        conversation_id, idx, serialized[offset]
                    )

            now_iso = _now_iso()
            tx_items: list[dict[str, Any]] = []

            if create_meta:
                tx_items.append(
                    {
                        "Put": {
                            "TableName": self._table_name,
                            "Item": _meta_item(
                                conversation_id,
                                owner=owner_id,
                                created_at=now_iso,
                                updated_at=now_iso,
                                message_count=len(messages),
                                total_input_tokens=sum_in,
                                total_output_tokens=sum_out,
                                last_model_name=last_model,
                            ),
                            "ConditionExpression": "attribute_not_exists(pk)",
                        }
                    }
                )
            else:
                update = _build_meta_update(
                    conversation_id=conversation_id,
                    table_name=self._table_name,
                    now_iso=now_iso,
                    n_msgs=len(messages),
                    sum_in=sum_in,
                    sum_out=sum_out,
                    last_model=last_model,
                    owner_id=owner_id,
                    promote_owner=(owner_id is not None and existing_owner is None),
                    expected_count=expected_count,
                )
                tx_items.append({"Update": update})

            for offset, (msg_json, meta_obj, size) in enumerate(
                zip(serialized, metas, sizes, strict=True)
            ):
                idx = expected_count + offset
                tx_items.append(
                    {
                        "Put": {
                            "TableName": self._table_name,
                            "Item": _message_item(
                                conversation_id=conversation_id,
                                message_index=idx,
                                meta=meta_obj,
                                inline_json=msg_json if offset not in offload_keys else None,
                                s3_ref=offload_keys.get(offset),
                                size_bytes=size,
                            ),
                            "ConditionExpression": "attribute_not_exists(sk)",
                        }
                    }
                )

            # ClientRequestToken makes TransactWriteItems idempotent across
            # retries — if a transient HTTP error masks a server-side success,
            # the retry returns the cached result rather than double-writing.
            # Each fresh outer-loop iteration uses a new token because the
            # transaction contents (message indices) change on each re-read.
            token = uuid.uuid4().hex
            try:
                await _retry_transient(
                    lambda items=tx_items, tok=token: client.transact_write_items(
                        TransactItems=items, ClientRequestToken=tok
                    )
                )
                return
            except ClientError as exc:
                err = exc.response.get("Error", {})
                code = err.get("Code", "")
                if code != "TransactionCanceledException":
                    raise
                reasons = exc.response.get("CancellationReasons", [])
                # First reason corresponds to the META op.
                meta_reason = reasons[0] if reasons else {}
                meta_code = meta_reason.get("Code", "")
                if meta_code == "ConditionalCheckFailed":
                    cur = await self._get_meta(client, conversation_id, consistent=True)
                    if cur is not None and owner_id is not None:
                        cur_owner = (
                            cur.get("owner_id", {}).get("S") if "owner_id" in cur else None
                        )
                        if cur_owner is not None and cur_owner != owner_id:
                            logger.warning(
                                "owner_mismatch backend=dynamodb conv_id=%s",
                                conversation_id,
                                extra={"backend": "dynamodb", "conv_id": conversation_id},
                            )
                            raise OwnerMismatchError(
                                f"conversation {conversation_id!r} is owned by "
                                f"{cur_owner!r}, not {owner_id!r}"
                            ) from exc
                    # Race on message_count — retry.
                elif meta_code == "TransactionConflict":
                    pass  # contention — retry
                else:
                    # Some other op failed (e.g., a message sk collision from a
                    # concurrent writer that won the count race we lost). Retry —
                    # the next round reads the new count and writes past it.
                    pass

                logger.info(
                    "append retry backend=dynamodb conv_id=%s attempt=%d max_attempts=%d",
                    conversation_id,
                    attempt + 1,
                    _MAX_APPEND_RETRIES,
                    extra={
                        "backend": "dynamodb",
                        "conv_id": conversation_id,
                        "attempt": attempt + 1,
                        "max_attempts": _MAX_APPEND_RETRIES,
                    },
                )
                delay = min(_BACKOFF_CAP, _BACKOFF_BASE * (2 ** attempt)) * (
                    0.5 + random.random()
                )
                await asyncio.sleep(delay)

        logger.error(
            "append exhausted backend=dynamodb conv_id=%s max_attempts=%d",
            conversation_id,
            _MAX_APPEND_RETRIES,
            extra={
                "backend": "dynamodb",
                "conv_id": conversation_id,
                "max_attempts": _MAX_APPEND_RETRIES,
            },
        )
        raise RuntimeError(
            f"append_messages: failed to commit after {_MAX_APPEND_RETRIES} retries "
            f"on conversation {conversation_id!r}"
        )

    # ----- load ---------------------------------------------------------------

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
        conversation_id = _validate_user_conversation_id(conversation_id)
        if limit is not None and limit <= 0:
            return []
        client = await self._ensure_ddb()

        expr_vals: dict[str, Any] = {
            ":cid": {"S": conversation_id},
            ":prefix": {"S": "MSG#"},
        }
        expr_names: dict[str, str] = {}
        filter_parts: list[str] = []
        if kinds:
            placeholders = []
            for i, k in enumerate(kinds):
                ph = f":kind{i}"
                expr_vals[ph] = {"S": k}
                placeholders.append(ph)
            expr_names["#k"] = "kind"
            filter_parts.append(f"#k IN ({', '.join(placeholders)})")
        if models:
            placeholders = []
            for i, m in enumerate(models):
                ph = f":model{i}"
                expr_vals[ph] = {"S": m}
                placeholders.append(ph)
            filter_parts.append(f"model_name IN ({', '.join(placeholders)})")
        if since is not None:
            expr_vals[":since"] = {"S": since.astimezone(UTC).isoformat()}
            expr_names["#ts"] = "timestamp"
            filter_parts.append("#ts >= :since")

        query_kwargs: dict[str, Any] = {
            "TableName": self._table_name,
            "KeyConditionExpression": "pk = :cid AND begins_with(sk, :prefix)",
            "ExpressionAttributeValues": expr_vals,
            "ScanIndexForward": True,
            "ProjectionExpression": "message_json, s3_ref, message_index",
        }
        if expr_names:
            query_kwargs["ExpressionAttributeNames"] = expr_names
        if filter_parts:
            query_kwargs["FilterExpression"] = " AND ".join(filter_parts)
        # Only safe to push Limit when no filters are set (DDB applies filter
        # AFTER limit), and only when offset is 0.
        if not filter_parts and limit is not None and offset == 0:
            query_kwargs["Limit"] = limit

        items: list[dict[str, Any]] = []
        last_evaluated: dict[str, Any] | None = None
        while True:
            if last_evaluated:
                query_kwargs["ExclusiveStartKey"] = last_evaluated
            resp = await _retry_transient(lambda: client.query(**query_kwargs))
            items.extend(resp.get("Items", []))
            last_evaluated = resp.get("LastEvaluatedKey")
            if not last_evaluated:
                break
            if "Limit" in query_kwargs and len(items) >= query_kwargs["Limit"]:
                break

        if offset:
            items = items[offset:]
        if limit is not None:
            items = items[:limit]

        # Fan out S3 fetches in parallel.
        async def _resolve(item: dict[str, Any]) -> str:
            if "s3_ref" in item:
                return await self._fetch_blob(item["s3_ref"]["S"])
            return item["message_json"]["S"]

        if any("s3_ref" in it for it in items):
            json_strs = await asyncio.gather(*[_resolve(it) for it in items])
        else:
            json_strs = [it["message_json"]["S"] for it in items]

        logger.debug(
            "load backend=dynamodb conv_id=%s count=%d",
            conversation_id,
            len(json_strs),
            extra={
                "backend": "dynamodb",
                "conv_id": conversation_id,
                "count": len(json_strs),
            },
        )
        return [deserialize_message(s) for s in json_strs]

    # ----- list / get ---------------------------------------------------------

    async def list_conversations(
        self,
        *,
        owner_id: str | None = None,
        limit: int = 50,
        before: datetime | None = None,
    ) -> list[ConversationInfo]:
        client = await self._ensure_ddb()
        if owner_id is not None:
            return await self._list_by_owner(client, owner_id, limit, before)
        return await self._list_all(client, limit, before)

    async def _list_by_owner(
        self,
        client: Any,
        owner_id: str,
        limit: int,
        before: datetime | None,
    ) -> list[ConversationInfo]:
        expr_vals: dict[str, Any] = {":pk": {"S": f"OWNER#{owner_id}"}}
        key_expr = "gsi1_pk = :pk"
        if before is not None:
            key_expr += " AND updated_at < :before"
            expr_vals[":before"] = {"S": before.astimezone(UTC).isoformat()}
        resp = await _retry_transient(
            lambda: client.query(
                TableName=self._table_name,
                IndexName="GSI1",
                KeyConditionExpression=key_expr,
                ExpressionAttributeValues=expr_vals,
                ScanIndexForward=False,
                Limit=limit,
            )
        )
        return [self._item_to_info(it) for it in resp.get("Items", [])]

    async def _list_all(
        self,
        client: Any,
        limit: int,
        before: datetime | None,
    ) -> list[ConversationInfo]:
        # O(N) full-table Scan. Fine for hundreds of conversations, expensive at
        # millions — production callers should pass owner_id.
        scan_kwargs: dict[str, Any] = {
            "TableName": self._table_name,
            "FilterExpression": "sk = :meta",
            "ExpressionAttributeValues": {":meta": {"S": "META"}},
        }
        if before is not None:
            scan_kwargs["FilterExpression"] += " AND updated_at < :before"
            scan_kwargs["ExpressionAttributeValues"][":before"] = {
                "S": before.astimezone(UTC).isoformat()
            }
        results: list[ConversationInfo] = []
        last_evaluated: dict[str, Any] | None = None
        while True:
            if last_evaluated:
                scan_kwargs["ExclusiveStartKey"] = last_evaluated
            resp = await _retry_transient(lambda: client.scan(**scan_kwargs))
            for it in resp.get("Items", []):
                results.append(self._item_to_info(it))
            last_evaluated = resp.get("LastEvaluatedKey")
            if not last_evaluated:
                break
        results.sort(key=lambda i: i.updated_at, reverse=True)
        return results[:limit]

    async def get_conversation(self, *, conversation_id: str) -> ConversationInfo | None:
        conversation_id = _validate_user_conversation_id(conversation_id)
        client = await self._ensure_ddb()
        item = await self._get_meta(client, conversation_id, consistent=False)
        return self._item_to_info(item) if item else None

    # ----- delete -------------------------------------------------------------

    async def delete_conversation(self, *, conversation_id: str) -> None:
        conversation_id = _validate_user_conversation_id(conversation_id)
        client = await self._ensure_ddb()

        # Collect all keys belonging to this conversation.
        keys: list[dict[str, Any]] = []
        meta_present = False
        last_evaluated: dict[str, Any] | None = None
        while True:
            kwargs: dict[str, Any] = {
                "TableName": self._table_name,
                "KeyConditionExpression": "pk = :cid",
                "ExpressionAttributeValues": {":cid": {"S": conversation_id}},
                "ProjectionExpression": "pk, sk",
            }
            if last_evaluated:
                kwargs["ExclusiveStartKey"] = last_evaluated
            resp = await _retry_transient(lambda kw=kwargs: client.query(**kw))
            for it in resp.get("Items", []):
                if it["sk"]["S"] == "META":
                    meta_present = True
                keys.append({"pk": it["pk"], "sk": it["sk"]})
            last_evaluated = resp.get("LastEvaluatedKey")
            if not last_evaluated:
                break
        if not keys:
            return  # no-op when conversation doesn't exist

        # Delete META first so concurrent readers immediately see the conversation
        # as gone, even if the bulk cleanup is interrupted.
        if meta_present:
            await _retry_transient(
                lambda: client.delete_item(
                    TableName=self._table_name,
                    Key={"pk": {"S": conversation_id}, "sk": {"S": "META"}},
                )
            )
        non_meta = [k for k in keys if k["sk"]["S"] != "META"]
        for chunk in _chunks(non_meta, 25):
            await self._batch_delete(client, chunk)

    async def _batch_delete(self, client: Any, chunk: list[dict[str, Any]]) -> None:
        request = {
            self._table_name: [{"DeleteRequest": {"Key": k}} for k in chunk]
        }
        while request[self._table_name]:
            resp = await _retry_transient(
                lambda req=request: client.batch_write_item(RequestItems=req)
            )
            unprocessed = resp.get("UnprocessedItems", {})
            request = unprocessed if unprocessed.get(self._table_name) else {self._table_name: []}
            if request[self._table_name]:
                await asyncio.sleep(0.05)

    # ----- fork ---------------------------------------------------------------

    async def fork_conversation(
        self,
        *,
        source: str,
        new_id: str,
        owner_id: str | None = None,
    ) -> None:
        source = _validate_user_conversation_id(source)
        new_id = _validate_user_conversation_id(new_id)
        client = await self._ensure_ddb()

        src_meta = await self._get_meta(client, source, consistent=True)
        if src_meta is None:
            logger.warning(
                "fork source_missing backend=dynamodb source=%s",
                source,
                extra={"backend": "dynamodb", "conv_id": source},
            )
            raise ConversationNotFoundError(
                f"source conversation {source!r} does not exist"
            )

        src_owner = src_meta.get("owner_id", {}).get("S") if "owner_id" in src_meta else None
        new_owner = owner_id if owner_id is not None else src_owner
        created_at = src_meta["created_at"]["S"]
        now_iso = _now_iso()
        target_meta = _meta_item(
            new_id,
            owner=new_owner,
            created_at=created_at,
            updated_at=now_iso,
            message_count=int(src_meta["message_count"]["N"]),
            total_input_tokens=int(src_meta["total_input_tokens"]["N"]),
            total_output_tokens=int(src_meta["total_output_tokens"]["N"]),
            last_model_name=(
                src_meta["last_model_name"]["S"] if "last_model_name" in src_meta else None
            ),
        )
        # Wrap the target META create in a single-op TransactWriteItems so we
        # can carry a ClientRequestToken. Without the token, a 5xx that masked
        # a successful PutItem would cause the retry to see the item exists and
        # surface ConversationExistsError incorrectly. With the token, DDB
        # returns the original outcome on retry (success or genuine conflict).
        fork_token = uuid.uuid4().hex
        tx_items = [
            {
                "Put": {
                    "TableName": self._table_name,
                    "Item": target_meta,
                    "ConditionExpression": "attribute_not_exists(pk)",
                }
            }
        ]
        try:
            await _retry_transient(
                lambda items=tx_items, tok=fork_token: client.transact_write_items(
                    TransactItems=items, ClientRequestToken=tok
                )
            )
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code == "TransactionCanceledException":
                reasons = exc.response.get("CancellationReasons", [])
                if reasons and reasons[0].get("Code") == "ConditionalCheckFailed":
                    logger.warning(
                        "fork target_exists backend=dynamodb new_id=%s",
                        new_id,
                        extra={"backend": "dynamodb", "conv_id": new_id},
                    )
                    raise ConversationExistsError(
                        f"target conversation {new_id!r} already exists"
                    ) from exc
            raise

        # Stream-copy messages. S3 blobs are shared between forks (we re-use the
        # source's `s3_ref`); fork is idempotent because PutItem on identical keys
        # is a no-op-equivalent.
        last_evaluated: dict[str, Any] | None = None
        buffer: list[dict[str, Any]] = []
        while True:
            kwargs: dict[str, Any] = {
                "TableName": self._table_name,
                "KeyConditionExpression": "pk = :cid AND begins_with(sk, :prefix)",
                "ExpressionAttributeValues": {
                    ":cid": {"S": source},
                    ":prefix": {"S": "MSG#"},
                },
                "ScanIndexForward": True,
            }
            if last_evaluated:
                kwargs["ExclusiveStartKey"] = last_evaluated
            resp = await _retry_transient(lambda kw=kwargs: client.query(**kw))
            for item in resp.get("Items", []):
                new_item = dict(item)
                new_item["pk"] = {"S": new_id}
                buffer.append(new_item)
                if len(buffer) >= 25:
                    await self._batch_put(client, buffer)
                    buffer = []
            last_evaluated = resp.get("LastEvaluatedKey")
            if not last_evaluated:
                break
        if buffer:
            await self._batch_put(client, buffer)

    async def _batch_put(self, client: Any, chunk: list[dict[str, Any]]) -> None:
        request = {
            self._table_name: [{"PutRequest": {"Item": item}} for item in chunk]
        }
        while request[self._table_name]:
            resp = await _retry_transient(
                lambda req=request: client.batch_write_item(RequestItems=req)
            )
            unprocessed = resp.get("UnprocessedItems", {})
            request = unprocessed if unprocessed.get(self._table_name) else {self._table_name: []}
            if request[self._table_name]:
                await asyncio.sleep(0.05)

    # ----- helpers ------------------------------------------------------------

    async def _get_meta(
        self,
        client: Any,
        conversation_id: str,
        *,
        consistent: bool,
    ) -> dict[str, Any] | None:
        resp = await _retry_transient(
            lambda: client.get_item(
                TableName=self._table_name,
                Key={"pk": {"S": conversation_id}, "sk": {"S": "META"}},
                ConsistentRead=consistent,
            )
        )
        return resp.get("Item")

    def _item_to_info(self, item: dict[str, Any]) -> ConversationInfo:
        return ConversationInfo(
            conversation_id=item["pk"]["S"],
            owner_id=item["owner_id"]["S"] if "owner_id" in item else None,
            created_at=_parse_iso(item["created_at"]["S"]),
            updated_at=_parse_iso(item["updated_at"]["S"]),
            message_count=int(item["message_count"]["N"]),
            total_input_tokens=int(item["total_input_tokens"]["N"]),
            total_output_tokens=int(item["total_output_tokens"]["N"]),
            last_model_name=(
                item["last_model_name"]["S"] if "last_model_name" in item else None
            ),
            title=item["title"]["S"] if "title" in item else None,
        )


# --- item builders ----------------------------------------------------------


def _meta_item(
    conversation_id: str,
    *,
    owner: str | None,
    created_at: str,
    updated_at: str,
    message_count: int,
    total_input_tokens: int,
    total_output_tokens: int,
    last_model_name: str | None,
    title: str | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "pk": {"S": conversation_id},
        "sk": {"S": "META"},
        "created_at": {"S": created_at},
        "updated_at": {"S": updated_at},
        "message_count": {"N": str(message_count)},
        "total_input_tokens": {"N": str(total_input_tokens)},
        "total_output_tokens": {"N": str(total_output_tokens)},
    }
    if owner is not None:
        item["owner_id"] = {"S": owner}
        item["gsi1_pk"] = {"S": f"OWNER#{owner}"}
    if last_model_name is not None:
        item["last_model_name"] = {"S": last_model_name}
    if title is not None:
        item["title"] = {"S": title}
    return item


def _message_item(
    *,
    conversation_id: str,
    message_index: int,
    meta: Any,  # MessageMetadata
    inline_json: str | None,
    s3_ref: str | None,
    size_bytes: int,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "pk": {"S": conversation_id},
        "sk": {"S": _msg_sk(message_index)},
        "message_index": {"N": str(message_index)},
        "kind": {"S": meta.kind},
        "has_tool_calls": {"BOOL": bool(meta.has_tool_calls)},
        "has_thinking": {"BOOL": bool(meta.has_thinking)},
        "has_files": {"BOOL": bool(meta.has_files)},
        "has_compaction": {"BOOL": bool(meta.has_compaction)},
        "has_native_tools": {"BOOL": bool(meta.has_native_tools)},
        "size_bytes": {"N": str(size_bytes)},
    }
    if inline_json is not None:
        item["message_json"] = {"S": inline_json}
    if s3_ref is not None:
        item["s3_ref"] = {"S": s3_ref}
    if meta.run_id is not None:
        item["run_id"] = {"S": meta.run_id}
    if meta.model_name is not None:
        item["model_name"] = {"S": meta.model_name}
    if meta.input_tokens is not None:
        item["input_tokens"] = {"N": str(meta.input_tokens)}
    if meta.output_tokens is not None:
        item["output_tokens"] = {"N": str(meta.output_tokens)}
    if meta.timestamp is not None:
        ts = meta.timestamp
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        item["timestamp"] = {"S": ts.astimezone(UTC).isoformat()}
    return item


def _build_meta_update(
    *,
    conversation_id: str,
    table_name: str,
    now_iso: str,
    n_msgs: int,
    sum_in: int,
    sum_out: int,
    last_model: str | None,
    owner_id: str | None,
    promote_owner: bool,
    expected_count: int,
) -> dict[str, Any]:
    set_parts = [
        "updated_at = :now",
        "message_count = message_count + :n_msgs",
        "total_input_tokens = total_input_tokens + :sum_in",
        "total_output_tokens = total_output_tokens + :sum_out",
    ]
    expr_vals: dict[str, Any] = {
        ":now": {"S": now_iso},
        ":n_msgs": {"N": str(n_msgs)},
        ":sum_in": {"N": str(sum_in)},
        ":sum_out": {"N": str(sum_out)},
        ":expected_count": {"N": str(expected_count)},
    }
    if last_model:
        set_parts.append("last_model_name = :lm")
        expr_vals[":lm"] = {"S": last_model}
    if promote_owner and owner_id is not None:
        set_parts.append("owner_id = :owner")
        set_parts.append("gsi1_pk = :gsi_pk")
        expr_vals[":owner"] = {"S": owner_id}
        expr_vals[":gsi_pk"] = {"S": f"OWNER#{owner_id}"}

    cond = "attribute_exists(pk) AND message_count = :expected_count"
    if owner_id is not None:
        cond += " AND (attribute_not_exists(owner_id) OR owner_id = :owner_check)"
        expr_vals[":owner_check"] = {"S": owner_id}

    return {
        "TableName": table_name,
        "Key": {"pk": {"S": conversation_id}, "sk": {"S": "META"}},
        "UpdateExpression": "SET " + ", ".join(set_parts),
        "ConditionExpression": cond,
        "ExpressionAttributeValues": expr_vals,
    }


def _chunks(items: list[Any], n: int):
    for i in range(0, len(items), n):
        yield items[i : i + n]
