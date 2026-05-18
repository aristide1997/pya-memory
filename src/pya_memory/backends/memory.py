"""In-memory `MessageStore` — useful for tests and ephemeral chats."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import UTC, datetime

from pydantic_ai.messages import ModelMessage

from .._serde import extract_metadata
from ..store import (
    ConversationExistsError,
    ConversationInfo,
    ConversationNotFoundError,
    MessageKind,
    MessageStore,
    OwnerMismatchError,
    StoreClosedError,
    _validate_conversation_id,
)

logger = logging.getLogger(__name__)


class _Conversation:
    __slots__ = (
        "owner_id",
        "created_at",
        "updated_at",
        "messages",
        "metadata",
        "input_tokens",
        "output_tokens",
        "last_model_name",
        "title",
    )

    def __init__(self, owner_id: str | None, now: datetime) -> None:
        self.owner_id = owner_id
        self.created_at = now
        self.updated_at = now
        self.messages: list[ModelMessage] = []
        self.metadata: list = []  # parallel to messages: list[MessageMetadata]
        self.input_tokens = 0
        self.output_tokens = 0
        self.last_model_name: str | None = None
        self.title: str | None = None


class InMemoryMessageStore(MessageStore):
    """Process-local message store. Not durable; ideal for tests."""

    def __init__(self) -> None:
        self._conversations: dict[str, _Conversation] = {}
        self._closed = False

    def _require_open(self) -> None:
        if self._closed:
            raise StoreClosedError("InMemoryMessageStore is closed")

    async def append_messages(
        self,
        *,
        conversation_id: str,
        messages: list[ModelMessage],
        owner_id: str | None = None,
    ) -> None:
        self._require_open()
        conversation_id = _validate_conversation_id(conversation_id)
        if not messages:
            return
        now = datetime.now(UTC)
        conv = self._conversations.get(conversation_id)
        if conv is None:
            conv = _Conversation(owner_id=owner_id, now=now)
            self._conversations[conversation_id] = conv
        elif owner_id is not None and conv.owner_id is not None and conv.owner_id != owner_id:
            logger.warning(
                "owner_mismatch conv_id=%s",
                conversation_id,
                extra={"conv_id": conversation_id},
            )
            raise OwnerMismatchError(
                f"conversation {conversation_id!r} is owned by {conv.owner_id!r}, "
                f"not {owner_id!r}"
            )
        elif owner_id is not None and conv.owner_id is None:
            conv.owner_id = owner_id

        for msg in messages:
            meta = extract_metadata(msg)
            conv.messages.append(msg)
            conv.metadata.append(meta)
            if meta.input_tokens:
                conv.input_tokens += meta.input_tokens
            if meta.output_tokens:
                conv.output_tokens += meta.output_tokens
            if meta.model_name:
                conv.last_model_name = meta.model_name
        conv.updated_at = now

    async def load_messages(
        self,
        *,
        conversation_id: str,
        kinds: Sequence[MessageKind] | None = None,
        models: Sequence[str] | None = None,
        since: datetime | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[ModelMessage]:
        self._require_open()
        conversation_id = _validate_conversation_id(conversation_id)
        conv = self._conversations.get(conversation_id)
        if conv is None:
            return []
        kinds_set = set(kinds) if kinds else None
        models_set = set(models) if models else None
        out: list[ModelMessage] = []
        for msg, meta in zip(conv.messages, conv.metadata, strict=True):
            if kinds_set is not None and meta.kind not in kinds_set:
                continue
            if models_set is not None and (meta.model_name is None or meta.model_name not in models_set):
                continue
            if since is not None and (meta.timestamp is None or meta.timestamp < since):
                continue
            out.append(msg)
        if offset:
            out = out[offset:]
        if limit is not None:
            out = out[:limit]
        return out

    async def list_conversations(
        self,
        *,
        owner_id: str | None = None,
        limit: int = 50,
        before: datetime | None = None,
    ) -> list[ConversationInfo]:
        self._require_open()
        infos = [
            self._info(cid, conv)
            for cid, conv in self._conversations.items()
            if (owner_id is None or conv.owner_id == owner_id)
            and (before is None or conv.updated_at < before)
        ]
        infos.sort(key=lambda i: i.updated_at, reverse=True)
        return infos[:limit]

    async def get_conversation(self, *, conversation_id: str) -> ConversationInfo | None:
        self._require_open()
        conversation_id = _validate_conversation_id(conversation_id)
        conv = self._conversations.get(conversation_id)
        if conv is None:
            return None
        return self._info(conversation_id, conv)

    async def delete_conversation(self, *, conversation_id: str) -> None:
        self._require_open()
        conversation_id = _validate_conversation_id(conversation_id)
        self._conversations.pop(conversation_id, None)

    async def fork_conversation(
        self,
        *,
        source: str,
        new_id: str,
        owner_id: str | None = None,
    ) -> None:
        self._require_open()
        source = _validate_conversation_id(source)
        new_id = _validate_conversation_id(new_id)
        src = self._conversations.get(source)
        if src is None:
            logger.warning(
                "fork source_missing source=%s",
                source,
                extra={"conv_id": source},
            )
            raise ConversationNotFoundError(f"source conversation {source!r} does not exist")
        if new_id in self._conversations:
            logger.warning(
                "fork target_exists new_id=%s",
                new_id,
                extra={"conv_id": new_id},
            )
            raise ConversationExistsError(f"target conversation {new_id!r} already exists")
        now = datetime.now(UTC)
        copy = _Conversation(owner_id=owner_id if owner_id is not None else src.owner_id, now=now)
        copy.messages = list(src.messages)
        copy.metadata = list(src.metadata)
        copy.input_tokens = src.input_tokens
        copy.output_tokens = src.output_tokens
        copy.last_model_name = src.last_model_name
        copy.title = src.title
        self._conversations[new_id] = copy

    async def aclose(self) -> None:
        self._closed = True
        self._conversations.clear()

    def _info(self, conversation_id: str, conv: _Conversation) -> ConversationInfo:
        return ConversationInfo(
            conversation_id=conversation_id,
            owner_id=conv.owner_id,
            created_at=conv.created_at,
            updated_at=conv.updated_at,
            message_count=len(conv.messages),
            total_input_tokens=conv.input_tokens,
            total_output_tokens=conv.output_tokens,
            last_model_name=conv.last_model_name,
            title=conv.title,
        )
