"""Internal: round-trip ModelMessage <-> JSON via pydantic-ai's TypeAdapter,
and extract indexed metadata from a message."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import NamedTuple

import pydantic
from pydantic_ai.messages import (
    CompactionPart,
    FilePart,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    NativeToolCallPart,
    NativeToolReturnPart,
    ThinkingPart,
    ToolCallPart,
)

# Optional native-tool search parts (added in recent pydantic-ai releases).
try:
    from pydantic_ai._tool_search import (  # type: ignore[attr-defined]
        NativeToolSearchCallPart,
        NativeToolSearchReturnPart,
    )

    _NATIVE_TOOL_TYPES: tuple[type, ...] = (
        NativeToolCallPart,
        NativeToolReturnPart,
        NativeToolSearchCallPart,
        NativeToolSearchReturnPart,
    )
except Exception:  # pragma: no cover
    _NATIVE_TOOL_TYPES = (NativeToolCallPart, NativeToolReturnPart)

from .store import SerializationError

logger = logging.getLogger(__name__)

_SINGLE_ADAPTER: pydantic.TypeAdapter[ModelMessage] = pydantic.TypeAdapter(
    ModelMessage,
    config=pydantic.ConfigDict(
        defer_build=True,
        ser_json_bytes="base64",
        val_json_bytes="base64",
    ),
)


def serialize_message(message: ModelMessage) -> str:
    """Serialize a single message to a JSON string. Raises `SerializationError`."""
    try:
        return _SINGLE_ADAPTER.dump_json(message).decode()
    except Exception as exc:
        logger.warning(
            "serialize failed error_class=%s",
            type(exc).__name__,
            extra={"error_class": type(exc).__name__},
        )
        raise SerializationError(f"Failed to serialize message: {exc}") from exc


def deserialize_message(json_str: str) -> ModelMessage:
    """Deserialize a single message from a JSON string. Raises `SerializationError`."""
    try:
        return _SINGLE_ADAPTER.validate_json(json_str)
    except Exception as exc:
        logger.warning(
            "deserialize failed bytes=%d error_class=%s",
            len(json_str),
            type(exc).__name__,
            extra={"bytes": len(json_str), "error_class": type(exc).__name__},
        )
        raise SerializationError(f"Failed to deserialize message: {exc}") from exc


def deserialize_messages(json_strs: list[str]) -> list[ModelMessage]:
    """Deserialize a list of single-message JSON strings."""
    return [deserialize_message(s) for s in json_strs]


def messages_to_jsonable(messages: list[ModelMessage]) -> list[dict]:
    """Convert a list of messages to a list of jsonable dicts (for Postgres JSONB inserts)."""
    try:
        return ModelMessagesTypeAdapter.dump_python(messages, mode="json")
    except Exception as exc:
        logger.warning(
            "messages_to_jsonable failed count=%d error_class=%s",
            len(messages),
            type(exc).__name__,
            extra={"count": len(messages), "error_class": type(exc).__name__},
        )
        raise SerializationError(f"Failed to dump messages: {exc}") from exc


class MessageMetadata(NamedTuple):
    """Extracted, indexable metadata for a single message."""

    kind: str  # 'request' | 'response'
    run_id: str | None
    model_name: str | None
    has_tool_calls: bool
    has_thinking: bool
    has_files: bool
    has_compaction: bool
    has_native_tools: bool
    input_tokens: int | None
    output_tokens: int | None
    timestamp: datetime | None


def extract_metadata(message: ModelMessage) -> MessageMetadata:
    """Extract indexable metadata from a ModelMessage.

    Raises `TypeError` if the input is not a `ModelRequest` or `ModelResponse` —
    these are the only kinds the type alias admits, and silently degrading would
    let garbage flow into NOT NULL columns.
    """
    if not isinstance(message, (ModelRequest, ModelResponse)):
        raise TypeError(
            f"Expected ModelRequest or ModelResponse, got {type(message).__name__}"
        )

    kind = message.kind  # 'request' | 'response'
    run_id = getattr(message, "run_id", None)
    timestamp = getattr(message, "timestamp", None)
    parts = getattr(message, "parts", ()) or ()

    has_tool_calls = any(isinstance(p, ToolCallPart) for p in parts)
    has_thinking = any(isinstance(p, ThinkingPart) for p in parts)
    has_files = any(isinstance(p, FilePart) for p in parts)
    has_compaction = any(isinstance(p, CompactionPart) for p in parts)
    has_native_tools = any(isinstance(p, _NATIVE_TOOL_TYPES) for p in parts)

    model_name: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None

    if isinstance(message, ModelResponse):
        model_name = getattr(message, "model_name", None)
        usage = getattr(message, "usage", None)
        if usage is not None:
            input_tokens = getattr(usage, "input_tokens", None)
            output_tokens = getattr(usage, "output_tokens", None)

    return MessageMetadata(
        kind=kind,
        run_id=run_id,
        model_name=model_name,
        has_tool_calls=has_tool_calls,
        has_thinking=has_thinking,
        has_files=has_files,
        has_compaction=has_compaction,
        has_native_tools=has_native_tools,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        timestamp=timestamp,
    )
