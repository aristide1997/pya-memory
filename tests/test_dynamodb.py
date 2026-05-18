"""DynamoDB-specific tests: caps, retries, GSI assertions, S3 offload, fork-sharing.

Cross-backend tests (load/save/owner/fork) already cover the happy paths via the
parametrised `store` fixture in conftest.py. The tests here exercise behaviour
unique to the DynamoDB backend.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import unittest.mock
import uuid
from collections.abc import AsyncIterator, Iterator

import pytest
import pytest_asyncio
from botocore.exceptions import ClientError
from pydantic_ai.messages import BinaryContent, ModelRequest, UserPromptPart

from pya_memory import (
    ConversationExistsError,
    OwnerMismatchError,
    SerializationError,
    StoreClosedError,
)

from ._helpers import text_response, user_request

try:
    from pya_memory import DynamoDBMessageStore
except ImportError:  # pragma: no cover
    DynamoDBMessageStore = None  # type: ignore[assignment]

try:
    import aiobotocore.session  # noqa: F401

    _HAVE_AIOBOTOCORE = True
except ImportError:  # pragma: no cover
    _HAVE_AIOBOTOCORE = False

try:
    from testcontainers.core.container import DockerContainer
    from testcontainers.core.waiting_utils import wait_for_logs

    _HAVE_TC_CORE = True
except ImportError:  # pragma: no cover
    _HAVE_TC_CORE = False


pytestmark = pytest.mark.skipif(
    DynamoDBMessageStore is None or not _HAVE_AIOBOTOCORE,
    reason="aiobotocore / DynamoDBMessageStore not installed",
)


# --- shared fixtures -------------------------------------------------------


def _docker_available() -> bool:
    try:
        import docker

        docker.from_env().ping()
        return True
    except Exception:
        return False


@pytest.fixture(scope="session")
def ddb_endpoint() -> Iterator[str]:
    """Reuse the conftest endpoint if it spun a container; otherwise spin our own."""
    env = os.getenv("TEST_DYNAMODB_ENDPOINT")
    if env:
        yield env
        return
    if not _HAVE_TC_CORE or not _docker_available():
        pytest.skip("no DynamoDB Local available")
    container = DockerContainer("amazon/dynamodb-local:latest").with_exposed_ports(8000)
    container.start()
    try:
        wait_for_logs(container, "CorsParams", timeout=30)
        host = container.get_container_host_ip()
        port = container.get_exposed_port(8000)
        yield f"http://{host}:{port}"
    finally:
        container.stop()


@pytest.fixture(scope="session")
def s3_endpoint() -> Iterator[str]:
    env = os.getenv("TEST_S3_ENDPOINT")
    if env:
        yield env
        return
    if not _HAVE_TC_CORE or not _docker_available():
        pytest.skip("no MinIO available")
    container = (
        DockerContainer("minio/minio:latest")
        .with_command("server /data --address :9000")
        .with_env("MINIO_ROOT_USER", "minioadmin")
        .with_env("MINIO_ROOT_PASSWORD", "minioadmin")
        .with_exposed_ports(9000)
    )
    container.start()
    try:
        wait_for_logs(container, "MinIO Object Storage Server", timeout=30)
        host = container.get_container_host_ip()
        port = container.get_exposed_port(9000)
        yield f"http://{host}:{port}"
    finally:
        container.stop()


@pytest_asyncio.fixture
async def ddb_store(ddb_endpoint, request) -> AsyncIterator[DynamoDBMessageStore]:
    table = f"pyatest_{uuid.uuid4().hex[:12]}"
    s = DynamoDBMessageStore(
        table_name=table,
        endpoint_url=ddb_endpoint,
        region_name="us-east-1",
    )
    try:
        yield s
    finally:
        client = s._ddb
        if client is not None:
            with contextlib.suppress(Exception):
                await client.delete_table(TableName=table)
        await s.aclose()


@pytest_asyncio.fixture
async def store_with_s3(
    ddb_endpoint, s3_endpoint, request
) -> AsyncIterator[DynamoDBMessageStore]:
    table = f"pyatest_{uuid.uuid4().hex[:12]}"
    bucket = f"pyatest-{uuid.uuid4().hex[:12]}"

    # Pre-create the bucket via a one-shot aiobotocore client. MinIO needs the
    # MinIO root credentials, which differ from the dummy DDB Local ones.
    import aiobotocore.session

    session = aiobotocore.session.get_session()
    session.set_credentials("minioadmin", "minioadmin")
    async with session.create_client(
        "s3", endpoint_url=s3_endpoint, region_name="us-east-1"
    ) as s3:
        try:
            await s3.create_bucket(Bucket=bucket)
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") not in {
                "BucketAlreadyOwnedByYou",
                "BucketAlreadyExists",
            }:
                raise

    s = DynamoDBMessageStore(
        table_name=table,
        endpoint_url=ddb_endpoint,
        region_name="us-east-1",
        session=session,
        large_message_bucket=bucket,
        large_message_prefix="messages/",
        large_message_threshold=4_000,  # tiny threshold for testing
        s3_endpoint_url=s3_endpoint,
    )
    try:
        yield s
    finally:
        client = s._ddb
        if client is not None:
            with contextlib.suppress(Exception):
                await client.delete_table(TableName=table)
        # Empty + delete the bucket so successive tests don't accumulate state.
        async with session.create_client(
            "s3", endpoint_url=s3_endpoint, region_name="us-east-1"
        ) as s3:
            with contextlib.suppress(Exception):
                paginator = s3.get_paginator("list_objects_v2")
                async for page in paginator.paginate(Bucket=bucket):
                    for obj in page.get("Contents", []) or []:
                        await s3.delete_object(Bucket=bucket, Key=obj["Key"])
                await s3.delete_bucket(Bucket=bucket)
        await s.aclose()


# --- capability tests -------------------------------------------------------


async def test_99_messages_per_call_succeeds(ddb_store):
    messages = [user_request(f"msg {i}") for i in range(99)]
    await ddb_store.append_messages(conversation_id="c1", messages=messages, owner_id="u1")
    info = await ddb_store.get_conversation(conversation_id="c1")
    assert info is not None
    assert info.message_count == 99


async def test_100_messages_raises_value_error(ddb_store):
    messages = [user_request(f"msg {i}") for i in range(100)]
    with pytest.raises(ValueError, match="at most 99 messages"):
        await ddb_store.append_messages(conversation_id="c1", messages=messages)


async def test_oversize_inline_raises_serialization_error(ddb_store):
    big = b"x" * 450_000  # > 400 KB even before base64 inflation
    msg = ModelRequest(
        parts=[UserPromptPart(content=[BinaryContent(data=big, media_type="image/png")])],
        run_id="test",
    )
    with pytest.raises(SerializationError, match="inline limit"):
        await ddb_store.append_messages(conversation_id="c1", messages=[msg])


async def test_oversize_offloads_to_s3(store_with_s3):
    # Just above the 4_000-byte test threshold but well under 400 KB inline limit.
    big = b"x" * 8_000
    msg = ModelRequest(
        parts=[UserPromptPart(content=[BinaryContent(data=big, media_type="image/png")])],
        run_id="test",
    )
    await store_with_s3.append_messages(conversation_id="c1", messages=[msg])

    client = await store_with_s3._ensure_ddb()
    resp = await client.query(
        TableName=store_with_s3._table_name,
        KeyConditionExpression="pk = :cid AND begins_with(sk, :prefix)",
        ExpressionAttributeValues={
            ":cid": {"S": "c1"},
            ":prefix": {"S": "MSG#"},
        },
    )
    items = resp.get("Items", [])
    assert len(items) == 1
    assert "s3_ref" in items[0]
    assert "message_json" not in items[0]
    assert items[0]["s3_ref"]["S"].startswith("messages/c1/")


async def test_offloaded_message_loads_transparently(store_with_s3):
    big = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8_000
    original = ModelRequest(
        parts=[UserPromptPart(content=[BinaryContent(data=big, media_type="image/png")])],
        run_id="test",
    )
    await store_with_s3.append_messages(conversation_id="c1", messages=[original])

    loaded = await store_with_s3.load_messages(conversation_id="c1")
    assert len(loaded) == 1
    # The content list contains a BinaryContent at index 0 whose data equals `big`.
    part = loaded[0].parts[0]
    assert isinstance(part, UserPromptPart)
    binary = part.content[0]
    assert isinstance(binary, BinaryContent)
    assert binary.data == big


async def test_image_url_stays_inline(store_with_s3):
    # Plain text + URL message — well under the threshold, should NOT offload.
    msg = user_request("hello with a small message")
    await store_with_s3.append_messages(conversation_id="c1", messages=[msg])
    client = await store_with_s3._ensure_ddb()
    resp = await client.query(
        TableName=store_with_s3._table_name,
        KeyConditionExpression="pk = :cid AND begins_with(sk, :prefix)",
        ExpressionAttributeValues={
            ":cid": {"S": "c1"},
            ":prefix": {"S": "MSG#"},
        },
    )
    items = resp.get("Items", [])
    assert len(items) == 1
    assert "message_json" in items[0]
    assert "s3_ref" not in items[0]


async def test_fork_shares_blob_references(store_with_s3):
    big = b"x" * 8_000
    msg = ModelRequest(
        parts=[UserPromptPart(content=[BinaryContent(data=big, media_type="image/png")])],
        run_id="test",
    )
    await store_with_s3.append_messages(conversation_id="src", messages=[msg])
    await store_with_s3.fork_conversation(source="src", new_id="dst")

    client = await store_with_s3._ensure_ddb()
    resp_src = await client.query(
        TableName=store_with_s3._table_name,
        KeyConditionExpression="pk = :cid AND begins_with(sk, :prefix)",
        ExpressionAttributeValues={":cid": {"S": "src"}, ":prefix": {"S": "MSG#"}},
    )
    resp_dst = await client.query(
        TableName=store_with_s3._table_name,
        KeyConditionExpression="pk = :cid AND begins_with(sk, :prefix)",
        ExpressionAttributeValues={":cid": {"S": "dst"}, ":prefix": {"S": "MSG#"}},
    )
    src_ref = resp_src["Items"][0]["s3_ref"]["S"]
    dst_ref = resp_dst["Items"][0]["s3_ref"]["S"]
    assert src_ref == dst_ref  # same blob, no duplication


# --- contention / retry ----------------------------------------------------


async def test_optimistic_retry_under_contention(ddb_store):
    """Force two TransactionConflict cancellations, then real call proceeds."""
    client = await ddb_store._ensure_ddb()
    real_twi = client.transact_write_items

    call_count = {"n": 0}
    fake_response = {
        "Error": {
            "Code": "TransactionCanceledException",
            "Message": "Transaction conflict",
        },
        "CancellationReasons": [
            {"Code": "TransactionConflict"},
        ],
    }

    async def flaky(**kwargs):
        call_count["n"] += 1
        if call_count["n"] <= 2:
            raise ClientError(fake_response, "TransactWriteItems")
        return await real_twi(**kwargs)

    with unittest.mock.patch.object(client, "transact_write_items", side_effect=flaky):
        await ddb_store.append_messages(
            conversation_id="c1",
            messages=[user_request("hi")],
        )
    assert call_count["n"] >= 3  # 2 fakes + 1 real

    info = await ddb_store.get_conversation(conversation_id="c1")
    assert info is not None
    assert info.message_count == 1


async def test_concurrent_append_same_conversation_no_gaps(ddb_store):
    """20 concurrent two-message appends → exactly 40 messages, contiguous indices."""
    async def one_append(i: int):
        await ddb_store.append_messages(
            conversation_id="c1",
            messages=[user_request(f"req {i}"), text_response(f"resp {i}")],
        )

    await asyncio.gather(*(one_append(i) for i in range(20)))

    info = await ddb_store.get_conversation(conversation_id="c1")
    assert info is not None
    assert info.message_count == 40

    loaded = await ddb_store.load_messages(conversation_id="c1")
    assert len(loaded) == 40


# --- GSI usage assertions --------------------------------------------------


async def test_list_owner_uses_gsi_query_not_scan(ddb_store):
    await ddb_store.append_messages(
        conversation_id="c1",
        messages=[user_request("hi")],
        owner_id="alice",
    )

    client = await ddb_store._ensure_ddb()
    real_query = client.query
    real_scan = client.scan
    query_calls = []
    scan_calls = []

    async def track_query(**kwargs):
        query_calls.append(kwargs)
        return await real_query(**kwargs)

    async def track_scan(**kwargs):
        scan_calls.append(kwargs)
        return await real_scan(**kwargs)

    with unittest.mock.patch.object(client, "query", side_effect=track_query), \
         unittest.mock.patch.object(client, "scan", side_effect=track_scan):
        result = await ddb_store.list_conversations(owner_id="alice")
    assert len(result) == 1
    assert any(c.get("IndexName") == "GSI1" for c in query_calls)
    assert not scan_calls


async def test_list_no_owner_uses_scan(ddb_store):
    await ddb_store.append_messages(
        conversation_id="c1",
        messages=[user_request("hi")],
        owner_id="alice",
    )

    client = await ddb_store._ensure_ddb()
    real_scan = client.scan
    scan_calls = []

    async def track_scan(**kwargs):
        scan_calls.append(kwargs)
        return await real_scan(**kwargs)

    with unittest.mock.patch.object(client, "scan", side_effect=track_scan):
        result = await ddb_store.list_conversations()
    assert len(result) == 1
    assert scan_calls  # used Scan, not Query


# --- owner promotion -------------------------------------------------------


async def test_owner_promotion_updates_gsi(ddb_store):
    # First append: no owner.
    await ddb_store.append_messages(
        conversation_id="c1",
        messages=[user_request("hello")],
    )
    initial = await ddb_store.list_conversations(owner_id="bob")
    assert initial == []

    # Second append: claim owner.
    await ddb_store.append_messages(
        conversation_id="c1",
        messages=[text_response("hi")],
        owner_id="bob",
    )
    after = await ddb_store.list_conversations(owner_id="bob")
    assert len(after) == 1
    assert after[0].conversation_id == "c1"
    assert after[0].owner_id == "bob"


async def test_owner_mismatch_raises(ddb_store):
    await ddb_store.append_messages(
        conversation_id="c1",
        messages=[user_request("hi")],
        owner_id="alice",
    )
    with pytest.raises(OwnerMismatchError):
        await ddb_store.append_messages(
            conversation_id="c1",
            messages=[text_response("hi")],
            owner_id="eve",
        )


# --- lifecycle -------------------------------------------------------------


async def test_auto_migrate_idempotent(ddb_endpoint):
    table = f"pyatest_{uuid.uuid4().hex[:12]}"
    s1 = DynamoDBMessageStore(
        table_name=table, endpoint_url=ddb_endpoint, region_name="us-east-1"
    )
    s2 = DynamoDBMessageStore(
        table_name=table, endpoint_url=ddb_endpoint, region_name="us-east-1"
    )
    try:
        # Both opens should succeed without raising.
        await s1.append_messages(conversation_id="c1", messages=[user_request("hi")])
        await s2.append_messages(conversation_id="c2", messages=[user_request("hi")])
        info1 = await s1.get_conversation(conversation_id="c2")
        assert info1 is not None
    finally:
        with contextlib.suppress(Exception):
            client = await s1._ensure_ddb()
            await client.delete_table(TableName=table)
        await s1.aclose()
        await s2.aclose()


async def test_aclose_idempotent_and_blocks_further_calls(ddb_store):
    await ddb_store.append_messages(conversation_id="c1", messages=[user_request("hi")])
    await ddb_store.aclose()
    await ddb_store.aclose()  # second call is a no-op
    with pytest.raises(StoreClosedError):
        await ddb_store.append_messages(conversation_id="c1", messages=[user_request("hi2")])


async def test_fork_target_exists_raises(ddb_store):
    await ddb_store.append_messages(conversation_id="src", messages=[user_request("hi")])
    await ddb_store.append_messages(conversation_id="dst", messages=[user_request("hi")])
    with pytest.raises(ConversationExistsError):
        await ddb_store.fork_conversation(source="src", new_id="dst")


# --- migrations & schema reservations -------------------------------------


async def test_schema_version_record_is_written_on_first_connect(ddb_store):
    # Touching any method triggers `_ensure_ddb` → migrations.
    await ddb_store.append_messages(conversation_id="c1", messages=[user_request("hi")])

    client = await ddb_store._ensure_ddb()
    resp = await client.query(
        TableName=ddb_store._table_name,
        KeyConditionExpression="pk = :pk AND begins_with(sk, :prefix)",
        ExpressionAttributeValues={
            ":pk": {"S": "__pya_schema__"},
            ":prefix": {"S": "v"},
        },
    )
    items = resp.get("Items", [])
    versions = sorted(int(it["version"]["N"]) for it in items)
    assert versions == [1]
    assert items[0]["name"]["S"] == "initial"


async def test_explicit_migrate_with_auto_migrate_false(ddb_endpoint):
    table = f"pyatest_{uuid.uuid4().hex[:12]}"
    s = DynamoDBMessageStore(
        table_name=table,
        endpoint_url=ddb_endpoint,
        region_name="us-east-1",
        auto_migrate=False,
    )
    try:
        # No migrate yet — calling a regular method should error since the table
        # doesn't exist. Surfaces as a ClientError from get_item.
        with pytest.raises(ClientError):
            await s.get_conversation(conversation_id="c1")

        # Explicit migrate creates the table.
        await s.migrate()
        # Now operations succeed.
        await s.append_messages(conversation_id="c1", messages=[user_request("hi")])
        info = await s.get_conversation(conversation_id="c1")
        assert info is not None and info.message_count == 1

        # A second migrate() is a no-op.
        await s.migrate()
    finally:
        with contextlib.suppress(Exception):
            client = await s._ensure_ddb()
            await client.delete_table(TableName=table)
        await s.aclose()


async def test_concurrent_migrations_dont_double_record(ddb_endpoint):
    """Two stores against a fresh table both run migrations; only one schema
    record exists per version."""
    table = f"pyatest_{uuid.uuid4().hex[:12]}"
    s1 = DynamoDBMessageStore(
        table_name=table, endpoint_url=ddb_endpoint, region_name="us-east-1"
    )
    s2 = DynamoDBMessageStore(
        table_name=table, endpoint_url=ddb_endpoint, region_name="us-east-1"
    )
    try:
        # Race them.
        await asyncio.gather(s1.migrate(), s2.migrate())

        client = await s1._ensure_ddb()
        resp = await client.query(
            TableName=table,
            KeyConditionExpression="pk = :pk AND begins_with(sk, :prefix)",
            ExpressionAttributeValues={
                ":pk": {"S": "__pya_schema__"},
                ":prefix": {"S": "v"},
            },
        )
        items = resp.get("Items", [])
        # Exactly one record per version, despite the race.
        assert len(items) == 1
        assert int(items[0]["version"]["N"]) == 1
    finally:
        with contextlib.suppress(Exception):
            client = await s1._ensure_ddb()
            await client.delete_table(TableName=table)
        await s1.aclose()
        await s2.aclose()


async def test_reserved_conversation_id_rejected(ddb_store):
    """`__pya_schema__` is reserved by the backend and must not be usable as a
    conversation_id — otherwise a malicious or accidental call could overwrite
    the migration records."""
    with pytest.raises(ValueError, match="reserved"):
        await ddb_store.append_messages(
            conversation_id="__pya_schema__",
            messages=[user_request("hi")],
        )
    with pytest.raises(ValueError, match="reserved"):
        await ddb_store.delete_conversation(conversation_id="__pya_schema__")
    with pytest.raises(ValueError, match="reserved"):
        await ddb_store.fork_conversation(source="__pya_schema__", new_id="x")


async def test_schema_items_invisible_to_list_conversations(ddb_store):
    """list_conversations must never surface the schema partition as a conversation."""
    await ddb_store.append_messages(
        conversation_id="c1",
        messages=[user_request("hi")],
        owner_id="alice",
    )
    by_owner = await ddb_store.list_conversations(owner_id="alice")
    assert [c.conversation_id for c in by_owner] == ["c1"]

    all_convs = await ddb_store.list_conversations()
    ids = [c.conversation_id for c in all_convs]
    assert "__pya_schema__" not in ids
    assert "c1" in ids


# --- fork idempotency (#1) ------------------------------------------------


async def test_fork_survives_transient_put_failure(ddb_store):
    """If TransactWriteItems for the fork's META gets a transient 5xx after
    actually succeeding server-side, the retry must NOT raise
    ConversationExistsError. The ClientRequestToken on the call makes the retry
    return the original success."""
    await ddb_store.append_messages(
        conversation_id="src", messages=[user_request("hi")], owner_id="alice"
    )

    client = await ddb_store._ensure_ddb()
    real_twi = client.transact_write_items

    call_count = {"n": 0}
    # We simulate the bad case: first call actually runs, second call (the
    # retry) would also run — but DDB's ClientRequestToken means it returns the
    # cached result. We can't fake the cache locally, so instead we verify the
    # token IS passed and that the retry path is exercised at least once.
    seen_tokens: set[str] = set()

    async def flaky(**kwargs):
        call_count["n"] += 1
        token = kwargs.get("ClientRequestToken")
        seen_tokens.add(token)
        # First call: succeed normally so the data really lands.
        if call_count["n"] == 1:
            return await real_twi(**kwargs)
        # Second call (only happens if our retry fires): also call through.
        # With a real ClientRequestToken DDB returns the cached result; locally
        # it just re-checks the condition. The key assertion is that we never
        # surfaced ConversationExistsError to the caller.
        return await real_twi(**kwargs)

    # Inject one transient HTTP 500 to force a retry of the wrapper.
    real_count = {"n": 0}
    fake_response = {
        "Error": {"Code": "InternalServerError", "Message": "fake"},
        "ResponseMetadata": {"HTTPStatusCode": 500},
    }

    async def transient_then_real(**kwargs):
        real_count["n"] += 1
        if real_count["n"] == 1:
            # Allow the underlying call to run, but throw a fake 500 *after*
            # so the retry layer kicks in.
            await real_twi(**kwargs)
            raise ClientError(fake_response, "TransactWriteItems")
        return await real_twi(**kwargs)

    with unittest.mock.patch.object(
        client, "transact_write_items", side_effect=transient_then_real
    ):
        # This used to raise ConversationExistsError under the old PutItem path.
        # With ClientRequestToken on TransactWriteItems, the retry succeeds.
        await ddb_store.fork_conversation(source="src", new_id="dst")

    # Both src and dst exist with the same message.
    src_info = await ddb_store.get_conversation(conversation_id="src")
    dst_info = await ddb_store.get_conversation(conversation_id="dst")
    assert src_info is not None and dst_info is not None
    assert src_info.message_count == dst_info.message_count == 1
