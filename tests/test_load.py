"""Load / soak tests. Opt-in via `pytest -m slow` (or `make test-slow`)."""

from __future__ import annotations

import asyncio
import sqlite3
import time
from datetime import UTC, datetime

import pytest
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.usage import RequestUsage

from pya_memory import SQLiteMessageStore
from tests._helpers import text_response, user_request

pytestmark = pytest.mark.slow


async def test_thousand_message_conversation_loads(store) -> None:
    """1000 messages: insert, full read, paginated read."""
    cid = "huge"
    batch = 50
    for start in range(0, 1000, batch):
        msgs = []
        for i in range(start, start + batch):
            if i % 2 == 0:
                msgs.append(user_request(f"u{i:04d}"))
            else:
                msgs.append(text_response(f"r{i:04d}"))
        await store.append_messages(conversation_id=cid, messages=msgs, owner_id="u")

    info = await store.get_conversation(conversation_id=cid)
    assert info.message_count == 1000

    all_msgs = await store.load_messages(conversation_id=cid)
    assert len(all_msgs) == 1000

    page = await store.load_messages(conversation_id=cid, limit=100, offset=500)
    assert len(page) == 100
    # First message in the page should be index 500.
    assert page[0].parts[0].content in {"u0500", "r0500"}


async def test_aggregate_token_sums_match_raw(store) -> None:
    """Aggregate columns track per-message SUM exactly."""
    cid = "agg-raw"
    expected_in = 0
    expected_out = 0
    msgs: list = []
    # 99 — DynamoDB's TransactWriteItems caps at 100 ops and the aggregate
    # update consumes one slot, so each append_messages call accepts at most
    # 99 messages. The contract this test pins (SUM(parts) == aggregate) is
    # unchanged at this size.
    n = 99
    for i in range(n):
        tokens_in = (i * 7) % 53
        tokens_out = (i * 11) % 31
        expected_in += tokens_in
        expected_out += tokens_out
        msgs.append(
            ModelResponse(
                parts=[TextPart(content=f"m{i:03d}")],
                usage=RequestUsage(input_tokens=tokens_in, output_tokens=tokens_out),
                model_name="m",
                timestamp=datetime.now(UTC),
                run_id="r",
            )
        )
    await store.append_messages(conversation_id=cid, messages=msgs)
    info = await store.get_conversation(conversation_id=cid)
    assert info.total_input_tokens == expected_in
    assert info.total_output_tokens == expected_out
    assert info.message_count == n


async def test_hundred_conversations_list_owner_filter(store) -> None:
    """100 conversations across 3 owners; per-owner listing returns the right slice in <2s."""
    for i in range(100):
        owner = ["alice", "bob", "carol"][i % 3]
        await store.append_messages(
            conversation_id=f"conv-{i:03d}",
            messages=[user_request("hi")],
            owner_id=owner,
        )

    started = time.monotonic()
    alice = await store.list_conversations(owner_id="alice", limit=200)
    elapsed = time.monotonic() - started

    # 100 conversations / 3 owners = ~34 for alice.
    assert 30 <= len(alice) <= 40
    assert elapsed < 2.0, f"list_conversations took {elapsed:.3f}s, expected <2s"


async def test_sqlite_aggregate_no_overflow_at_high_token_count(tmp_path) -> None:
    """SQLite INTEGER columns are 64-bit; verify large sums don't truncate."""
    s = SQLiteMessageStore(tmp_path / "overflow.sqlite")
    cid = "of"
    # 100 messages * 2_000_000_000 tokens = 2 * 10^11, well within INT64 range.
    msg_count = 100
    per_msg = 2_000_000_000
    msgs = [
        ModelResponse(
            parts=[TextPart(content=f"m{i}")],
            usage=RequestUsage(input_tokens=per_msg, output_tokens=per_msg),
            model_name="m",
            timestamp=datetime.now(UTC),
            run_id="r",
        )
        for i in range(msg_count)
    ]
    await s.append_messages(conversation_id=cid, messages=msgs)
    info = await s.get_conversation(conversation_id=cid)
    assert info.total_input_tokens == msg_count * per_msg
    assert info.total_output_tokens == msg_count * per_msg
    await s.aclose()

    # Confirm raw SQLite agrees with the aggregate.
    raw = sqlite3.connect(tmp_path / "overflow.sqlite")
    try:
        cur = raw.execute("SELECT SUM(input_tokens) FROM messages WHERE conversation_id = ?", (cid,))
        assert cur.fetchone()[0] == msg_count * per_msg
    finally:
        raw.close()


async def test_hundred_concurrent_writers_distinct_conversations(store) -> None:
    """100 writers, each appending to its own conversation, all complete."""
    async def writer(i: int) -> None:
        for j in range(5):
            await store.append_messages(
                conversation_id=f"w{i:03d}",
                messages=[user_request(f"m{j}"), text_response(f"r{j}")],
                owner_id="u",
            )

    await asyncio.gather(*(writer(i) for i in range(100)))

    convs = await store.list_conversations(owner_id="u", limit=200)
    assert len(convs) == 100
    # Each should have 10 messages.
    for c in convs:
        assert c.message_count == 10
