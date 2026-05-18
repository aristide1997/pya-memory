"""Longer conversations: verify history grows, message_count is exact, and
a fact set in turn 1 is still recallable many turns later.

Cost-conscious: SQLite-only (not parametrised across Postgres) and only
8 turns instead of the planned 50, to keep total live-suite cost minimal.
"""

from __future__ import annotations

import pytest
from pydantic_ai import Agent

from pya_memory import SQLiteMessageStore
from tests.live.conftest import MODEL

pytestmark = pytest.mark.asyncio


async def test_live_long_conversation_recall(tmp_path) -> None:
    store = SQLiteMessageStore(tmp_path / "long.sqlite")
    cap = store.capability(conversation_id="long", owner_id="u")
    agent = Agent(MODEL, capabilities=[cap])

    # Seed a fact in turn 1.
    await agent.run("Remember this code-word: octopus. Acknowledge briefly.")

    # Drive 6 distracting turns.
    for i in range(6):
        await agent.run(f"What is {i} + {i}? Just give the number.")

    # 7 turns so far; turn 8 must still recall the code-word from turn 1.
    r = await agent.run("What was the code-word I gave you earlier? One word.")
    assert "octopus" in r.output.lower()

    info = await store.get_conversation(conversation_id="long")
    assert info.message_count == 16  # 8 turns × 2
    assert info.total_input_tokens > 0
    assert info.total_output_tokens > 0

    msgs = await store.load_messages(conversation_id="long")
    assert len(msgs) == 16
    # Ordering is preserved.
    assert msgs[0].kind == "request"
    assert msgs[-1].kind == "response"
    await store.aclose()
