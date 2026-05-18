"""`load_messages` with `kinds`, `models`, `since`, `limit`, `offset` filters."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from pydantic_ai.messages import ModelResponse
from pydantic_ai.usage import RequestUsage

from tests._helpers import text_response, user_request


def _resp_with_ts(model: str, ts: datetime, tokens: int = 5) -> ModelResponse:
    from pydantic_ai.messages import TextPart

    return ModelResponse(
        parts=[TextPart(content=f"resp from {model}")],
        usage=RequestUsage(input_tokens=tokens, output_tokens=tokens),
        model_name=model,
        timestamp=ts,
        run_id="r",
    )


async def test_filter_by_kind(store) -> None:
    cid = "fk"
    await store.append_messages(
        conversation_id=cid,
        messages=[
            user_request("a"),
            text_response("b"),
            user_request("c"),
            text_response("d"),
        ],
    )
    requests = await store.load_messages(conversation_id=cid, kinds=["request"])
    responses = await store.load_messages(conversation_id=cid, kinds=["response"])
    assert len(requests) == 2 and all(m.kind == "request" for m in requests)
    assert len(responses) == 2 and all(m.kind == "response" for m in responses)


async def test_filter_by_model(store) -> None:
    cid = "fm"
    base = datetime.now(UTC)
    await store.append_messages(
        conversation_id=cid,
        messages=[
            user_request("hi"),
            _resp_with_ts("openai-chat:gpt-5.4-nano", base),
            user_request("hi again"),
            _resp_with_ts("anthropic:claude-opus-4-7", base + timedelta(seconds=1)),
        ],
    )
    only_nano = await store.load_messages(
        conversation_id=cid, models=["openai-chat:gpt-5.4-nano"]
    )
    assert len(only_nano) == 1
    assert only_nano[0].model_name == "openai-chat:gpt-5.4-nano"


async def test_filter_since(store) -> None:
    cid = "fs"
    base = datetime.now(UTC).replace(microsecond=0)
    await store.append_messages(
        conversation_id=cid,
        messages=[
            _resp_with_ts("m", base),
            _resp_with_ts("m", base + timedelta(minutes=5)),
            _resp_with_ts("m", base + timedelta(minutes=10)),
        ],
    )
    recent = await store.load_messages(
        conversation_id=cid, since=base + timedelta(minutes=3)
    )
    assert len(recent) == 2


async def test_limit_and_offset(store) -> None:
    cid = "lo"
    msgs = [user_request(f"m{i}") for i in range(10)]
    await store.append_messages(conversation_id=cid, messages=msgs)

    first_three = await store.load_messages(conversation_id=cid, limit=3)
    assert [m.parts[0].content for m in first_three] == ["m0", "m1", "m2"]

    offset_two = await store.load_messages(conversation_id=cid, limit=3, offset=2)
    assert [m.parts[0].content for m in offset_two] == ["m2", "m3", "m4"]

    no_limit_offset = await store.load_messages(conversation_id=cid, offset=8)
    assert [m.parts[0].content for m in no_limit_offset] == ["m8", "m9"]


async def test_filters_combine(store) -> None:
    cid = "fc"
    base = datetime.now(UTC).replace(microsecond=0)
    await store.append_messages(
        conversation_id=cid,
        messages=[
            user_request("u1"),
            _resp_with_ts("openai-chat:gpt-5.4-nano", base),
            user_request("u2"),
            _resp_with_ts("openai-chat:gpt-5.4-nano", base + timedelta(minutes=10)),
            user_request("u3"),
            _resp_with_ts("anthropic:c", base + timedelta(minutes=20)),
        ],
    )
    out = await store.load_messages(
        conversation_id=cid,
        kinds=["response"],
        models=["openai-chat:gpt-5.4-nano"],
        since=base + timedelta(minutes=5),
    )
    assert len(out) == 1
    assert out[0].model_name == "openai-chat:gpt-5.4-nano"
