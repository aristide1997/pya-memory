"""Concurrent appends — same and different conversations."""

from __future__ import annotations

import asyncio

from tests._helpers import text_response, user_request


async def test_concurrent_appends_same_conversation(store) -> None:
    """Two coroutines appending to one conversation produce consistent final state."""
    cid = "concur-same"

    async def turn(label: str) -> None:
        await store.append_messages(
            conversation_id=cid,
            messages=[user_request(f"q-{label}"), text_response(f"a-{label}")],
            owner_id="u",
        )

    await asyncio.gather(*(turn(str(i)) for i in range(10)))

    info = await store.get_conversation(conversation_id=cid)
    msgs = await store.load_messages(conversation_id=cid)
    # Each turn = 2 messages
    assert info.message_count == 20
    assert len(msgs) == 20
    # No gaps / dupes in the index sequence (load returns in message_index order)
    contents = [m.parts[0].content for m in msgs]
    assert len(set(contents)) == 20


async def test_concurrent_appends_different_conversations(store) -> None:
    """Independent conversations don't interfere."""

    async def turn(cid: str, label: str) -> None:
        await store.append_messages(
            conversation_id=cid,
            messages=[user_request(f"q-{label}"), text_response(f"a-{label}")],
            owner_id="u",
        )

    cids = [f"conv-{i}" for i in range(5)]
    await asyncio.gather(
        *(turn(cid, label) for cid in cids for label in ("a", "b", "c"))
    )

    for cid in cids:
        info = await store.get_conversation(conversation_id=cid)
        assert info.message_count == 6  # 3 turns × 2 messages
