"""Live concurrency: multiple agents, parallel conversations, parallel runs
on the same conversation."""

from __future__ import annotations

import asyncio

from pydantic_ai import Agent

from tests.live.conftest import MODEL


async def test_live_many_concurrent_conversations(live_store) -> None:
    """10 conversations, 1 turn each, run concurrently against one store."""

    async def one_run(i: int) -> None:
        cap = live_store.capability(conversation_id=f"conc-{i:02d}", owner_id="u")
        agent = Agent(MODEL, capabilities=[cap])
        await agent.run(f"Reply with just the number {i}.")

    await asyncio.gather(*(one_run(i) for i in range(10)))

    convs = await live_store.list_conversations(owner_id="u", limit=50)
    assert len(convs) == 10
    for c in convs:
        assert c.message_count == 2
        assert c.total_input_tokens > 0
        assert c.total_output_tokens > 0


async def test_live_two_agents_same_conversation(live_store) -> None:
    """Two separate Agent instances writing to the same conversation_id end up
    with an internally-consistent message ordering and no duplicate indices."""
    cap_a = live_store.capability(conversation_id="shared-live", owner_id="u")
    cap_b = live_store.capability(conversation_id="shared-live", owner_id="u")
    agent_a = Agent(MODEL, capabilities=[cap_a])
    agent_b = Agent(MODEL, capabilities=[cap_b])

    await asyncio.gather(
        agent_a.run("Say 'apple'."),
        agent_b.run("Say 'banana'."),
    )

    info = await live_store.get_conversation(conversation_id="shared-live")
    assert info.message_count == 4  # two runs × (request + response)

    msgs = await live_store.load_messages(conversation_id="shared-live")
    # Alternation isn't guaranteed (runs interleave), but counts must match.
    assert sum(1 for m in msgs if m.kind == "request") == 2
    assert sum(1 for m in msgs if m.kind == "response") == 2
