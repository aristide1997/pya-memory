"""Round-trip every current `ModelMessage` part kind through every backend."""

from __future__ import annotations

from pydantic_ai.messages import ModelMessagesTypeAdapter

from tests._helpers import ALL_PART_BUILDERS


async def test_all_parts_roundtrip(store) -> None:
    cid = "rt"
    originals = [b() for b in ALL_PART_BUILDERS]
    await store.append_messages(conversation_id=cid, messages=originals, owner_id="o1")
    loaded = await store.load_messages(conversation_id=cid)

    assert len(loaded) == len(originals)
    # Round-trip equality: feed both through ModelMessagesTypeAdapter so we
    # compare the canonical jsonable representations, not Python identity.
    assert ModelMessagesTypeAdapter.dump_python(
        loaded, mode="json"
    ) == ModelMessagesTypeAdapter.dump_python(originals, mode="json")


async def test_unknown_conversation_returns_empty(store) -> None:
    assert await store.load_messages(conversation_id="never-existed") == []
    assert await store.get_conversation(conversation_id="never-existed") is None


async def test_empty_append_is_noop(store) -> None:
    await store.append_messages(conversation_id="empty", messages=[])
    assert await store.get_conversation(conversation_id="empty") is None


async def test_aggregate_maintenance(store) -> None:
    from tests._helpers import text_response, user_request

    cid = "agg"
    await store.append_messages(
        conversation_id=cid,
        messages=[user_request("hi"), text_response("hi back")],
        owner_id="o1",
    )
    info = await store.get_conversation(conversation_id=cid)
    assert info is not None
    assert info.message_count == 2
    assert info.total_input_tokens == 10
    assert info.total_output_tokens == 5
    assert info.last_model_name == "groq:openai/gpt-oss-120b"
    assert info.owner_id == "o1"

    # Second turn extends aggregates
    await store.append_messages(
        conversation_id=cid,
        messages=[user_request("again"), text_response("again back")],
    )
    info2 = await store.get_conversation(conversation_id=cid)
    assert info2.message_count == 4
    assert info2.total_input_tokens == 20
    assert info2.total_output_tokens == 10
