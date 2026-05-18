"""Fork a live conversation, then continue both branches independently."""

from __future__ import annotations

from pydantic_ai import Agent

from tests.live.conftest import MODEL


async def test_live_fork_diverges(live_store) -> None:
    cap_a = live_store.capability(conversation_id="fa", owner_id="u")
    agent_a = Agent(MODEL, capabilities=[cap_a])
    await agent_a.run("Remember the word: 'panda'. Acknowledge briefly.")

    await live_store.fork_conversation(source="fa", new_id="fb")

    # Both branches share the prefix; now diverge.
    r_a = await agent_a.run("What is 1+1? Just the digit.")
    assert "2" in r_a.output

    cap_b = live_store.capability(conversation_id="fb", owner_id="u")
    agent_b = Agent(MODEL, capabilities=[cap_b])
    r_b = await agent_b.run("What is 5+5? Just the digit.")
    assert "10" in r_b.output

    msgs_a = await live_store.load_messages(conversation_id="fa")
    msgs_b = await live_store.load_messages(conversation_id="fb")
    a_last_user = next(m for m in reversed(msgs_a) if m.kind == "request")
    b_last_user = next(m for m in reversed(msgs_b) if m.kind == "request")
    # Check the diverging user prompts landed in the right branches.
    assert "1+1" in a_last_user.parts[0].content
    assert "5+5" in b_last_user.parts[0].content


async def test_live_fork_then_continue_both_branches(live_store) -> None:
    """After a fork, continuing both branches still recalls the shared prefix."""
    cap = live_store.capability(conversation_id="f1", owner_id="u")
    agent = Agent(MODEL, capabilities=[cap])
    # Avoid "secret" phrasing — some models pattern-match it to safety refusals.
    await agent.run("My favourite colour is octarine. Acknowledge in one word.")

    await live_store.fork_conversation(source="f1", new_id="f2")

    # Continue branch 1.
    r1 = await agent.run("What is my favourite colour? Answer with one word.")
    assert "octarine" in r1.output.lower()

    # Continue branch 2 with a fresh agent.
    cap2 = live_store.capability(conversation_id="f2", owner_id="u")
    agent2 = Agent(MODEL, capabilities=[cap2])
    r2 = await agent2.run("What is my favourite colour? Answer with one word.")
    assert "octarine" in r2.output.lower()
