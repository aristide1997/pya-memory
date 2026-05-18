"""Serialization robustness: forward-compat, binary edges, timestamp precision,
empty parts, and signature-bearing thinking parts."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic_ai.messages import (
    BinaryContent,
    FilePart,
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    UserPromptPart,
)
from pydantic_ai.usage import RequestUsage

from pya_memory._serde import (
    SerializationError,
    deserialize_message,
    serialize_message,
)

# ---------------------------------------------------------------------------
# Forward-compatibility: unknown part kind
# ---------------------------------------------------------------------------


def test_deserialize_unknown_part_kind_raises_serialization_error() -> None:
    """We don't (yet) silently round-trip parts we don't understand — the safer
    default is to surface a SerializationError so the user knows their data
    is from a newer pydantic-ai release."""
    payload = (
        '{"kind":"request","parts":[{"part_kind":"unknown-future-thing",'
        '"content":"hello"}],"run_id":"r"}'
    )
    with pytest.raises(SerializationError):
        deserialize_message(payload)


def test_deserialize_invalid_json_raises_serialization_error() -> None:
    with pytest.raises(SerializationError):
        deserialize_message("{not json")


def test_deserialize_wrong_shape_raises_serialization_error() -> None:
    with pytest.raises(SerializationError):
        deserialize_message('{"hello": "world"}')


# ---------------------------------------------------------------------------
# Binary content edge cases
# ---------------------------------------------------------------------------


def test_binary_content_with_null_bytes_roundtrips() -> None:
    """BinaryContent containing 0x00 must survive the JSON round-trip (base64)."""
    data = bytes(range(256))  # 0x00..0xFF
    msg = ModelResponse(
        parts=[FilePart(content=BinaryContent(data=data, media_type="application/octet-stream"))],
        usage=RequestUsage(input_tokens=1, output_tokens=1),
        model_name="m",
        timestamp=datetime.now(UTC),
        run_id="r",
    )
    s = serialize_message(msg)
    back = deserialize_message(s)
    assert back.parts[0].content.data == data
    assert back.parts[0].content.media_type == "application/octet-stream"


def test_binary_content_empty_roundtrips() -> None:
    """A zero-length BinaryContent should round-trip cleanly."""
    msg = ModelResponse(
        parts=[FilePart(content=BinaryContent(data=b"", media_type="image/png"))],
        usage=RequestUsage(input_tokens=1, output_tokens=1),
        model_name="m",
        timestamp=datetime.now(UTC),
        run_id="r",
    )
    back = deserialize_message(serialize_message(msg))
    assert back.parts[0].content.data == b""


# ---------------------------------------------------------------------------
# Thinking signatures (Anthropic extended-thinking, etc.)
# ---------------------------------------------------------------------------


def test_thinking_part_signature_roundtrips_if_supported() -> None:
    """Thinking parts may carry a `signature` field (used by some providers).
    If the installed pydantic-ai supports it, round-trip it; otherwise skip."""
    try:
        part = ThinkingPart(content="reasoning...", signature="sig-abc-123")
    except TypeError:
        pytest.skip("ThinkingPart does not accept `signature` on this pydantic-ai version")

    msg = ModelResponse(
        parts=[part, TextPart(content="answer")],
        usage=RequestUsage(input_tokens=1, output_tokens=1),
        model_name="m",
        timestamp=datetime.now(UTC),
        run_id="r",
    )
    back = deserialize_message(serialize_message(msg))
    assert back.parts[0].signature == "sig-abc-123"
    assert back.parts[0].content == "reasoning..."


# ---------------------------------------------------------------------------
# Timestamp precision
# ---------------------------------------------------------------------------


def test_timestamp_microseconds_preserved() -> None:
    """Microsecond precision must round-trip via JSON."""
    ts = datetime(2025, 6, 15, 12, 34, 56, 789_012, tzinfo=UTC)
    msg = ModelResponse(
        parts=[TextPart(content="x")],
        usage=RequestUsage(input_tokens=1, output_tokens=1),
        model_name="m",
        timestamp=ts,
        run_id="r",
    )
    back = deserialize_message(serialize_message(msg))
    assert back.timestamp == ts


async def test_timestamp_microseconds_preserved_through_store(store) -> None:
    """Same as above but through the full store round-trip (catches DB-level truncation)."""
    ts = datetime(2025, 6, 15, 12, 34, 56, 789_012, tzinfo=UTC)
    msg = ModelResponse(
        parts=[TextPart(content="x")],
        usage=RequestUsage(input_tokens=1, output_tokens=1),
        model_name="m",
        timestamp=ts,
        run_id="r",
    )
    await store.append_messages(conversation_id="ts", messages=[msg])
    loaded = await store.load_messages(conversation_id="ts")
    assert loaded[0].timestamp == ts


# ---------------------------------------------------------------------------
# Empty / minimal messages
# ---------------------------------------------------------------------------


def test_empty_parts_list_roundtrips_if_accepted() -> None:
    """pydantic-ai may or may not accept an empty parts list. If it does,
    we must round-trip it; if not, the error happens at construction, not in serde."""
    try:
        msg = ModelRequest(parts=[], run_id="r")
    except Exception:
        pytest.skip("ModelRequest rejects empty parts on this pydantic-ai version")
    back = deserialize_message(serialize_message(msg))
    assert back.parts == []


def test_minimal_request_roundtrips() -> None:
    msg = ModelRequest(parts=[UserPromptPart(content="x")], run_id="r")
    back = deserialize_message(serialize_message(msg))
    assert back.parts[0].content == "x"


# ---------------------------------------------------------------------------
# Instructions field (lives on ModelRequest, not in parts)
# ---------------------------------------------------------------------------


def test_instructions_field_roundtrips() -> None:
    msg = ModelRequest(
        parts=[UserPromptPart(content="hi")],
        instructions="be terse and end with PINEAPPLE",
        run_id="r",
    )
    back = deserialize_message(serialize_message(msg))
    assert back.instructions == "be terse and end with PINEAPPLE"
