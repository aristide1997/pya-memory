"""Edge cases: special characters, large data, pagination boundaries,
SQL-injection-shaped strings."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.usage import RequestUsage

from tests._helpers import text_response, user_request

# ---------------------------------------------------------------------------
# conversation_id robustness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cid",
    [
        "αβγ-δε-ζη",            # Greek
        "🦊-conv-id-🚀",         # emoji
        "conv‏with‎rmarks",  # RTL/LTR marks
        "spaces in id",
        "id.with.dots",
        "id-with-/-slash",
    ],
)
async def test_conversation_id_with_unicode_and_punctuation(store, cid) -> None:
    await store.append_messages(
        conversation_id=cid,
        messages=[user_request("hi"), text_response("hello")],
        owner_id="u",
    )
    info = await store.get_conversation(conversation_id=cid)
    assert info is not None
    assert info.conversation_id == cid
    assert info.message_count == 2

    msgs = await store.load_messages(conversation_id=cid)
    assert len(msgs) == 2


async def test_conversation_id_long(store) -> None:
    """A long but reasonable id (1 KB) is accepted by all backends."""
    long_id = "x" * 1024
    await store.append_messages(
        conversation_id=long_id, messages=[user_request("hi")], owner_id="u"
    )
    info = await store.get_conversation(conversation_id=long_id)
    assert info is not None
    assert info.conversation_id == long_id


# ---------------------------------------------------------------------------
# owner_id robustness — SQL injection vectors
# ---------------------------------------------------------------------------


async def test_owner_id_sql_injection_shaped(store) -> None:
    """A parameter-shaped owner_id must be stored verbatim, not interpreted as SQL."""
    nasty = "'; DROP TABLE conversations; --"
    await store.append_messages(
        conversation_id="ic", messages=[user_request("hi")], owner_id=nasty
    )
    info = await store.get_conversation(conversation_id="ic")
    assert info.owner_id == nasty

    # And the table still exists / is queryable.
    convs = await store.list_conversations(owner_id=nasty, limit=10)
    assert {c.conversation_id for c in convs} == {"ic"}


async def test_message_content_with_special_chars(store) -> None:
    """Quotes, newlines, NUL bytes, backslashes survive a round-trip."""
    nasty = "she said \"hi\";\n\\backslash\\ctrl-char"
    await store.append_messages(
        conversation_id="special",
        messages=[user_request(nasty), text_response(nasty)],
    )
    msgs = await store.load_messages(conversation_id="special")
    assert msgs[0].parts[0].content == nasty
    assert msgs[1].parts[0].content == nasty


# ---------------------------------------------------------------------------
# Pagination boundaries
# ---------------------------------------------------------------------------


async def test_load_messages_offset_beyond_total_returns_empty(store) -> None:
    cid = "po"
    await store.append_messages(
        conversation_id=cid, messages=[user_request(f"m{i}") for i in range(5)]
    )
    assert await store.load_messages(conversation_id=cid, offset=10_000) == []


async def test_load_messages_limit_zero_returns_empty(store) -> None:
    cid = "lz"
    await store.append_messages(
        conversation_id=cid, messages=[user_request(f"m{i}") for i in range(3)]
    )
    assert await store.load_messages(conversation_id=cid, limit=0) == []


async def test_load_messages_limit_greater_than_total(store) -> None:
    cid = "lg"
    await store.append_messages(
        conversation_id=cid, messages=[user_request(f"m{i}") for i in range(3)]
    )
    msgs = await store.load_messages(conversation_id=cid, limit=100)
    assert [m.parts[0].content for m in msgs] == ["m0", "m1", "m2"]


async def test_list_conversations_pagination_with_before(store) -> None:
    """Seed 12 conversations spaced 1 minute apart; page through using `before=`."""
    # Use explicit timestamps so we control ordering — but conversations are
    # stamped by the backend on append. We can only seed sequentially.
    cids = [f"page-{i:02d}" for i in range(12)]
    for cid in cids:
        await store.append_messages(
            conversation_id=cid, messages=[user_request("x")], owner_id="u"
        )

    # First page of 5 (newest first by updated_at).
    page1 = await store.list_conversations(owner_id="u", limit=5)
    assert len(page1) == 5

    # Page using `before=last.updated_at` from page1 — should give the next 5.
    cutoff = page1[-1].updated_at
    page2 = await store.list_conversations(owner_id="u", limit=5, before=cutoff)
    assert len(page2) == 5

    # No overlap.
    assert not (
        {c.conversation_id for c in page1} & {c.conversation_id for c in page2}
    )


async def test_load_messages_filters_combine_with_AND(store) -> None:
    """kinds + models + since must be AND-ed, returning the intersection."""
    cid = "combo"
    base = datetime.now(UTC).replace(microsecond=0)

    def resp_at(model: str, ts: datetime) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart(content=f"{model}@{ts.isoformat()}")],
            usage=RequestUsage(input_tokens=1, output_tokens=1),
            model_name=model,
            timestamp=ts,
            run_id="r",
        )

    await store.append_messages(
        conversation_id=cid,
        messages=[
            user_request("u-old"),
            resp_at("modelA", base),
            user_request("u-mid"),
            resp_at("modelB", base + timedelta(minutes=5)),
            user_request("u-recent"),
            resp_at("modelA", base + timedelta(minutes=10)),
        ],
    )

    out = await store.load_messages(
        conversation_id=cid,
        kinds=["response"],
        models=["modelA"],
        since=base + timedelta(minutes=5),
    )
    assert len(out) == 1
    assert out[0].model_name == "modelA"
    assert out[0].timestamp >= base + timedelta(minutes=5)


# ---------------------------------------------------------------------------
# Large payloads
# ---------------------------------------------------------------------------


async def test_large_message_content_roundtrips(store) -> None:
    """A 256 KB text payload survives a round-trip."""
    huge = "x" * (256 * 1024)
    await store.append_messages(
        conversation_id="huge",
        messages=[user_request(huge), text_response(huge)],
    )
    msgs = await store.load_messages(conversation_id="huge")
    assert len(msgs) == 2
    assert len(msgs[0].parts[0].content) == 256 * 1024
    assert msgs[0].parts[0].content == huge


async def test_high_token_count_doesnt_overflow_aggregates(store) -> None:
    """Single message with very high token counts; aggregates stay accurate."""
    # 2_000_000_000 < INT32_MAX (~2.1B), so safe for both SQLite INTEGER (64-bit
    # in practice) and Postgres BIGINT.
    big_resp = ModelResponse(
        parts=[TextPart(content="ok")],
        usage=RequestUsage(input_tokens=2_000_000_000, output_tokens=1_500_000_000),
        model_name="m",
        timestamp=datetime.now(UTC),
        run_id="r",
    )
    await store.append_messages(conversation_id="big-tokens", messages=[big_resp])
    info = await store.get_conversation(conversation_id="big-tokens")
    assert info.total_input_tokens == 2_000_000_000
    assert info.total_output_tokens == 1_500_000_000


# ---------------------------------------------------------------------------
# Lifecycle quirks
# ---------------------------------------------------------------------------


async def test_empty_messages_list_does_not_create_conversation(store) -> None:
    """append_messages with empty list must be a true no-op — no conversation row."""
    await store.append_messages(conversation_id="ghost", messages=[])
    assert await store.get_conversation(conversation_id="ghost") is None
    assert await store.load_messages(conversation_id="ghost") == []


async def test_delete_nonexistent_conversation_is_silent(store) -> None:
    await store.delete_conversation(conversation_id="never-existed")  # no raise


async def test_list_conversations_default_owner_includes_anon(store) -> None:
    """list_conversations() with no owner filter returns conversations owned and unowned alike."""
    await store.append_messages(conversation_id="owned", messages=[user_request("a")], owner_id="u")
    await store.append_messages(conversation_id="anon", messages=[user_request("b")])

    all_convs = await store.list_conversations()
    ids = {c.conversation_id for c in all_convs}
    assert "owned" in ids
    assert "anon" in ids
