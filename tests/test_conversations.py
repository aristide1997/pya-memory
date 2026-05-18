"""Conversation lifecycle: listing, owner scoping, delete, fork."""

from __future__ import annotations

import asyncio

import pytest

from pya_memory import (
    ConversationExistsError,
    ConversationNotFoundError,
    OwnerMismatchError,
)
from tests._helpers import text_response, user_request


async def _seed(store, cid: str, owner: str | None = None) -> None:
    await store.append_messages(
        conversation_id=cid,
        messages=[user_request("hi"), text_response("hi back")],
        owner_id=owner,
    )


async def test_owner_scoping(store) -> None:
    await _seed(store, "a1", owner="alice")
    await asyncio.sleep(0.01)
    await _seed(store, "a2", owner="alice")
    await asyncio.sleep(0.01)
    await _seed(store, "b1", owner="bob")

    alice = await store.list_conversations(owner_id="alice")
    bob = await store.list_conversations(owner_id="bob")
    everyone = await store.list_conversations()

    assert {c.conversation_id for c in alice} == {"a1", "a2"}
    assert {c.conversation_id for c in bob} == {"b1"}
    assert {c.conversation_id for c in everyone} == {"a1", "a2", "b1"}

    # newest-first by updated_at
    assert alice[0].conversation_id == "a2"


async def test_owner_mismatch_raises(store) -> None:
    await _seed(store, "x", owner="alice")
    with pytest.raises(OwnerMismatchError):
        await store.append_messages(
            conversation_id="x",
            messages=[user_request("nope")],
            owner_id="bob",
        )


async def test_owner_promotion(store) -> None:
    # First write with no owner, then a later write sets the owner — should be allowed.
    await _seed(store, "p", owner=None)
    await store.append_messages(
        conversation_id="p", messages=[user_request("later")], owner_id="alice"
    )
    info = await store.get_conversation(conversation_id="p")
    assert info.owner_id == "alice"


async def test_delete_conversation(store) -> None:
    await _seed(store, "del", owner="alice")
    await store.delete_conversation(conversation_id="del")
    assert await store.get_conversation(conversation_id="del") is None
    assert await store.load_messages(conversation_id="del") == []
    # Idempotent
    await store.delete_conversation(conversation_id="del")


async def test_fork_copies_history(store) -> None:
    await _seed(store, "src", owner="alice")
    await store.fork_conversation(source="src", new_id="dst")

    src_msgs = await store.load_messages(conversation_id="src")
    dst_msgs = await store.load_messages(conversation_id="dst")
    assert len(src_msgs) == len(dst_msgs) == 2

    dst_info = await store.get_conversation(conversation_id="dst")
    assert dst_info.owner_id == "alice"  # inherited
    assert dst_info.message_count == 2


async def test_fork_with_new_owner(store) -> None:
    await _seed(store, "src2", owner="alice")
    await store.fork_conversation(source="src2", new_id="dst2", owner_id="bob")
    info = await store.get_conversation(conversation_id="dst2")
    assert info.owner_id == "bob"


async def test_fork_diverges_after_copy(store) -> None:
    await _seed(store, "branch", owner="alice")
    await store.fork_conversation(source="branch", new_id="branch_b")

    await store.append_messages(
        conversation_id="branch", messages=[user_request("only-in-a")]
    )
    await store.append_messages(
        conversation_id="branch_b", messages=[user_request("only-in-b")]
    )

    a = await store.load_messages(conversation_id="branch")
    b = await store.load_messages(conversation_id="branch_b")
    assert len(a) == 3
    assert len(b) == 3
    assert a[-1].parts[0].content == "only-in-a"
    assert b[-1].parts[0].content == "only-in-b"


async def test_fork_missing_source(store) -> None:
    with pytest.raises(ConversationNotFoundError):
        await store.fork_conversation(source="nope", new_id="x")


async def test_fork_collision(store) -> None:
    await _seed(store, "src3", owner="alice")
    await _seed(store, "dst3", owner="alice")
    with pytest.raises(ConversationExistsError):
        await store.fork_conversation(source="src3", new_id="dst3")
