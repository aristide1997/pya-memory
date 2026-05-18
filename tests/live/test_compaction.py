"""Compaction-shaped scenarios. Without driving pydantic-ai's automatic compaction
machinery (which requires provider support + long context to trigger), we verify
the closely-related case: a long-ish history still loads correctly and the next
turn can use it.

Cost-conscious: SQLite only, 6 turns.
"""

from __future__ import annotations

from pydantic_ai import Agent

from pya_memory import SQLiteMessageStore
from tests.live.conftest import MODEL


async def test_live_six_turn_recall(tmp_path) -> None:
    store = SQLiteMessageStore(tmp_path / "compact.sqlite")
    cap = store.capability(conversation_id="cmp", owner_id="u")
    agent = Agent(MODEL, capabilities=[cap])

    facts = [
        ("my pet's name", "Mochi"),
        ("my favourite city", "Lisbon"),
    ]
    await agent.run(f"My pet's name is {facts[0][1]}. Acknowledge briefly.")
    await agent.run("What is 2+2? Just the number.")
    await agent.run(f"Also: my favourite city is {facts[1][1]}. Acknowledge briefly.")
    await agent.run("What is 3+3? Just the number.")

    # Now ask about both facts.
    r = await agent.run(
        "Recall both facts: my pet's name and my favourite city. "
        "Reply on a single line as 'pet=NAME, city=CITY'."
    )
    out = r.output.lower()
    assert "mochi" in out
    assert "lisbon" in out

    info = await store.get_conversation(conversation_id="cmp")
    assert info.message_count == 10  # 5 turns × 2
    await store.aclose()
