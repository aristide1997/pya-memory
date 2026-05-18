"""Public API: `MessageStore` ABC, `ConversationInfo`, and the error hierarchy."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Literal, Self

from pydantic_ai.messages import ModelMessage

if TYPE_CHECKING:
    from .capability import StoreCapability


class StoreError(Exception):
    """Base class for all errors raised by pya-memory."""


class StoreClosedError(StoreError):
    """Raised when a method is called on a store that has been `aclose()`d."""


class OwnerMismatchError(StoreError):
    """Raised when appending to an existing conversation with a different `owner_id`."""


class ConversationNotFoundError(StoreError):
    """Raised when `fork_conversation` is called with a non-existent source."""


class ConversationExistsError(StoreError):
    """Raised when `fork_conversation` would overwrite an existing conversation."""


class SerializationError(StoreError):
    """Raised when a `ModelMessage` fails to serialize or deserialize."""


MessageKind = Literal["request", "response"]


@dataclass(frozen=True, slots=True)
class ConversationInfo:
    """Aggregate metadata for a conversation, returned by `list_conversations` / `get_conversation`.

    Aggregates (`message_count`, `total_input_tokens`, `total_output_tokens`, `last_model_name`,
    `updated_at`) are maintained transactionally by the backend on each `append_messages` —
    reads are cheap.
    """

    conversation_id: str
    owner_id: str | None
    created_at: datetime
    updated_at: datetime
    message_count: int
    total_input_tokens: int
    total_output_tokens: int
    last_model_name: str | None
    title: str | None


class MessageStore(ABC):
    """Async store for `pydantic_ai.messages.ModelMessage` lists.

    All backends implement this interface. Use `store.capability(conversation_id=...)`
    to plug into a `pydantic_ai.Agent`, or call `load_messages` / `append_messages`
    directly for manual control.

    Stores construct synchronously and open their underlying connection lazily on the
    first await — no `async with` required. `aclose()` is provided for explicit cleanup.
    """

    @abstractmethod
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
        """Load messages for a conversation, optionally filtered.

        Filters are AND-ed; ordering is by `message_index` ascending.
        Returns an empty list if the conversation doesn't exist (no error).
        """

    @abstractmethod
    async def append_messages(
        self,
        *,
        conversation_id: str,
        messages: list[ModelMessage],
        owner_id: str | None = None,
    ) -> None:
        """Append messages to a conversation, creating it if needed.

        Each call is run inside a single transaction (mid-call crashes roll back fully),
        but calling `append_messages` twice with the same list **does duplicate** the
        messages — the indices advance from the current `message_count`. The standard
        flow (`result.new_messages()` produces unique content per run) makes this a
        non-issue; if you need to retry, deduplicate before the second call.

        `owner_id` is honoured only on first write. Subsequent appends with a different
        `owner_id` raise `OwnerMismatchError`.
        """

    @abstractmethod
    async def list_conversations(
        self,
        *,
        owner_id: str | None = None,
        limit: int = 50,
        before: datetime | None = None,
    ) -> list[ConversationInfo]:
        """List conversations, newest first by `updated_at`.

        If `owner_id` is provided, returns only conversations owned by that id
        (including conversations with `owner_id is None` only when filter is `None`).
        """

    @abstractmethod
    async def get_conversation(self, *, conversation_id: str) -> ConversationInfo | None:
        """Return the aggregate info for a conversation, or `None` if it doesn't exist."""

    @abstractmethod
    async def delete_conversation(self, *, conversation_id: str) -> None:
        """Delete a conversation and all its messages. No-op if it doesn't exist."""

    @abstractmethod
    async def fork_conversation(
        self,
        *,
        source: str,
        new_id: str,
        owner_id: str | None = None,
    ) -> None:
        """Copy `source` to `new_id`, including all messages.

        Raises `ConversationNotFoundError` if `source` doesn't exist,
        `ConversationExistsError` if `new_id` already exists.

        If `owner_id` is provided, the new conversation has that owner; otherwise
        the source's `owner_id` is inherited.
        """

    def capability(
        self,
        *,
        conversation_id: str,
        owner_id: str | None = None,
    ) -> StoreCapability:
        """Return a pydantic-ai `Capability` that auto-loads history before each model
        request and auto-appends new messages after each agent run.

        ```python
        agent = Agent("openai-chat:gpt-5.4-nano", capabilities=[
            store.capability(conversation_id="thread-1", owner_id="user-42"),
        ])
        result = await agent.run("hi")  # load + save happens automatically
        ```
        """
        from .capability import StoreCapability

        return StoreCapability(store=self, conversation_id=conversation_id, owner_id=owner_id)

    async def aclose(self) -> None:  # noqa: B027  - intentional no-op default
        """Release any backend resources. Optional — also called by `async with` exit.

        Subsequent calls on the store raise `StoreClosedError`.
        """

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        await self.aclose()


def _validate_conversation_id(conversation_id: str) -> str:
    if not isinstance(conversation_id, str) or not conversation_id.strip():
        raise ValueError("conversation_id must be a non-empty string")
    return conversation_id
