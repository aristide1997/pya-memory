"""Persistence: messages survive a store close and reopen, history is recalled
on the next turn, owners stay isolated. Parametrised across SQLite + Postgres."""

from __future__ import annotations

from pydantic_ai import Agent

from pya_memory import SQLiteMessageStore

try:
    from pya_memory import PostgresMessageStore  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover
    PostgresMessageStore = None  # type: ignore[assignment]

from tests.live.conftest import MODEL


async def _reopen_like(store):
    """Return a fresh store instance pointing at the same backing storage."""
    if isinstance(store, SQLiteMessageStore):
        return SQLiteMessageStore(store._path)  # type: ignore[attr-defined]
    if PostgresMessageStore is not None and isinstance(store, PostgresMessageStore):
        return PostgresMessageStore(store._conninfo)  # type: ignore[attr-defined]
    raise RuntimeError(f"don't know how to reopen {type(store).__name__}")


async def test_live_memory_persistence(live_store) -> None:
    """Turn 1 sets a fact; turn 2 (fresh store + agent) recalls it from the backend."""
    agent1 = Agent(
        MODEL,
        capabilities=[live_store.capability(conversation_id="live", owner_id="u1")],
    )
    await agent1.run("My favourite colour is octarine. Acknowledge in one word.")

    reopened = await _reopen_like(live_store)
    try:
        agent2 = Agent(
            MODEL,
            capabilities=[reopened.capability(conversation_id="live", owner_id="u1")],
        )
        r2 = await agent2.run("What's my favourite colour? Answer in one word.")
        assert "octarine" in r2.output.lower()
    finally:
        await reopened.aclose()


async def test_live_multi_turn_grows(live_store) -> None:
    cap = live_store.capability(conversation_id="grow", owner_id="u")
    agent = Agent(MODEL, capabilities=[cap])

    prompts = [
        "Reply with just the number 1.",
        "Reply with just the number 2.",
        "Reply with just the number 3.",
    ]
    prev_tokens = 0
    for turn, prompt in enumerate(prompts, start=1):
        await agent.run(prompt)
        info = await live_store.get_conversation(conversation_id="grow")
        assert info.message_count == 2 * turn
        assert info.total_input_tokens >= prev_tokens
        prev_tokens = info.total_input_tokens


async def test_live_owner_isolation(live_store) -> None:
    for cid, owner in [("alice-1", "alice"), ("alice-2", "alice"), ("bob-1", "bob")]:
        cap = live_store.capability(conversation_id=cid, owner_id=owner)
        agent = Agent(MODEL, capabilities=[cap])
        await agent.run("Reply with just OK.")

    alice = await live_store.list_conversations(owner_id="alice")
    bob = await live_store.list_conversations(owner_id="bob")

    assert {c.conversation_id for c in alice} == {"alice-1", "alice-2"}
    assert {c.conversation_id for c in bob} == {"bob-1"}


async def test_live_system_instructions_persist(live_store) -> None:
    """`Agent(instructions=...)` lives on every ModelRequest — must round-trip."""
    agent = Agent(
        MODEL,
        instructions="Always end every response with the exact token PINEAPPLE.",
        capabilities=[live_store.capability(conversation_id="instr", owner_id="u")],
    )
    r1 = await agent.run("Say anything brief.")
    assert "PINEAPPLE" in r1.output

    msgs = await live_store.load_messages(conversation_id="instr")
    request = next(m for m in msgs if m.kind == "request")
    assert "PINEAPPLE" in (request.instructions or "")


async def test_live_aggregate_token_counts_grow_monotonically(live_store) -> None:
    cap = live_store.capability(conversation_id="agg", owner_id="u")
    agent = Agent(MODEL, capabilities=[cap])

    prev_in = 0
    prev_out = 0
    for prompt in ["Reply A.", "Reply B.", "Reply C."]:
        await agent.run(prompt)
        info = await live_store.get_conversation(conversation_id="agg")
        assert info.total_input_tokens >= prev_in
        assert info.total_output_tokens >= prev_out
        prev_in = info.total_input_tokens
        prev_out = info.total_output_tokens
    assert prev_in > 0
    assert prev_out > 0
