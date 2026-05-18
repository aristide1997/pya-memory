"""Live DynamoDB + S3 smoke test against real AWS.

This isn't gated on `GROQ_API_KEY` (the live-model tests are) — it only needs AWS
credentials. Creates a fresh table and bucket, exercises the backend end-to-end,
then deletes both. ~$0.0001 per run (a few PutItems + one bucket cycle).

Skipped when `AWS_ACCESS_KEY_ID` is not set or `aiobotocore` is missing.
"""

from __future__ import annotations

import contextlib
import os
import uuid
from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from pydantic_ai.messages import BinaryContent, ModelRequest, UserPromptPart

from .._helpers import text_response, user_request

try:
    import aiobotocore.session

    _HAVE_AIOBOTOCORE = True
except ImportError:  # pragma: no cover
    _HAVE_AIOBOTOCORE = False

try:
    from pya_memory import DynamoDBMessageStore

    _HAVE_DDB = True
except ImportError:  # pragma: no cover
    _HAVE_DDB = False


pytestmark = pytest.mark.skipif(
    not _HAVE_AIOBOTOCORE or not _HAVE_DDB or not os.getenv("AWS_ACCESS_KEY_ID"),
    reason="aiobotocore or AWS credentials not configured",
)


_AWS_REGION = os.getenv("AWS_REGION", "eu-south-1")


@pytest_asyncio.fixture
async def live_ddb_store() -> AsyncIterator[tuple[DynamoDBMessageStore, str, str]]:
    """Yield (store, table_name, bucket_name); guarantees teardown of both."""
    suffix = uuid.uuid4().hex[:12]
    table = f"pyamem-live-{suffix}"
    bucket = f"pyamem-live-{suffix}"

    session = aiobotocore.session.get_session()

    # Create the bucket first so `_ensure_s3` can `head_bucket` successfully.
    async with session.create_client("s3", region_name=_AWS_REGION) as s3:
        kwargs: dict = {"Bucket": bucket}
        # `us-east-1` is the only region that rejects LocationConstraint;
        # every other region requires it.
        if _AWS_REGION != "us-east-1":
            kwargs["CreateBucketConfiguration"] = {"LocationConstraint": _AWS_REGION}
        await s3.create_bucket(**kwargs)

    store = DynamoDBMessageStore(
        table_name=table,
        region_name=_AWS_REGION,
        session=session,
        large_message_bucket=bucket,
        large_message_prefix="messages/",
        large_message_threshold=4_000,
    )
    try:
        yield store, table, bucket
    finally:
        # Drop the table (best effort).
        with contextlib.suppress(Exception):
            client = await store._ensure_ddb()
            await client.delete_table(TableName=table)
            waiter = client.get_waiter("table_not_exists")
            await waiter.wait(TableName=table)
        # Empty + delete the bucket.
        async with session.create_client("s3", region_name=_AWS_REGION) as s3:
            with contextlib.suppress(Exception):
                paginator = s3.get_paginator("list_objects_v2")
                async for page in paginator.paginate(Bucket=bucket):
                    for obj in page.get("Contents", []) or []:
                        await s3.delete_object(Bucket=bucket, Key=obj["Key"])
                await s3.delete_bucket(Bucket=bucket)
        await store.aclose()


async def test_full_lifecycle_against_real_aws(live_ddb_store):
    store, table, bucket = live_ddb_store
    session = aiobotocore.session.get_session()

    # 1. Append a regular small message — stays inline.
    await store.append_messages(
        conversation_id="c1",
        messages=[user_request("hello live"), text_response("hi back")],
        owner_id="alice",
    )

    # 2. Append an oversize message — gets offloaded to S3.
    big = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8_000
    big_msg = ModelRequest(
        parts=[UserPromptPart(content=[BinaryContent(data=big, media_type="image/png")])],
        run_id="live-test",
    )
    await store.append_messages(conversation_id="c1", messages=[big_msg])

    info = await store.get_conversation(conversation_id="c1")
    assert info is not None
    assert info.message_count == 3
    assert info.owner_id == "alice"

    # 3. Load — the offloaded message should round-trip transparently.
    loaded = await store.load_messages(conversation_id="c1")
    assert len(loaded) == 3
    part = loaded[2].parts[0]
    assert isinstance(part, UserPromptPart)
    binary = part.content[0]
    assert isinstance(binary, BinaryContent)
    assert binary.data == big

    # 4. Confirm the S3 blob actually exists in the live bucket.
    async with session.create_client("s3", region_name=_AWS_REGION) as s3:
        listing = await s3.list_objects_v2(Bucket=bucket, Prefix="messages/c1/")
        assert listing.get("KeyCount", 0) >= 1

    # 5. list_conversations(owner_id="alice") — GSI must serve this.
    convos = await store.list_conversations(owner_id="alice")
    assert any(c.conversation_id == "c1" for c in convos)

    # 6. Fork — target conversation shares the S3 blob, no duplication.
    await store.fork_conversation(source="c1", new_id="c1-fork")
    fork_loaded = await store.load_messages(conversation_id="c1-fork")
    assert len(fork_loaded) == 3
    fork_binary = fork_loaded[2].parts[0].content[0]
    assert fork_binary.data == big

    # 7. delete_conversation removes DDB items (blobs intentionally retained).
    await store.delete_conversation(conversation_id="c1")
    assert await store.get_conversation(conversation_id="c1") is None
    # Fork still works because we share, not duplicate.
    fork_after = await store.load_messages(conversation_id="c1-fork")
    assert len(fork_after) == 3

    # 8. Clean the fork too, for completeness.
    await store.delete_conversation(conversation_id="c1-fork")
    assert await store.get_conversation(conversation_id="c1-fork") is None
