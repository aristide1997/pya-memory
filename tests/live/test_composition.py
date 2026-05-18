"""Capability composition: pya-memory's store capability alongside a custom
history-shaping capability. The store still persists the full history; the
shaper only affects what the model sees on a given request.

Cost-conscious: SQLite only.
"""

from __future__ import annotations

from typing import Any

from pydantic_ai import Agent
from pydantic_ai.capabilities import Hooks

from pya_memory import SQLiteMessageStore
from tests.live.conftest import MODEL


class _DropOldestRequest(Hooks[Any]):
    """A toy capability that drops the oldest message from the request payload
    each time the model is called. Demonstrates that the store still gets the
    full history, even when the model only sees a subset."""

    def __init__(self) -> None:
        super().__init__(before_model_request=self._before)

    async def _before(self, ctx, request_context):
        if len(request_context.messages) > 2:
            # Drop the oldest non-system message.
            request_context.messages = request_context.messages[1:]
        return request_context


async def test_live_store_capability_composes_with_other_hooks(tmp_path) -> None:
    store = SQLiteMessageStore(tmp_path / "compose.sqlite")
    store_cap = store.capability(conversation_id="comp", owner_id="u")
    shaper = _DropOldestRequest()

    agent = Agent(MODEL, capabilities=[store_cap, shaper])

    await agent.run("Say one.")
    await agent.run("Say two.")
    await agent.run("Say three.")

    # Three full turns persisted, even though the shaper dropped messages.
    info = await store.get_conversation(conversation_id="comp")
    assert info.message_count == 6
    await store.aclose()
