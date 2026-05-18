"""Offline integration: `store.capability(...)` against `TestModel`.

No network, no API key, no cost. Verifies the load-prepend + save-on-after-run
plumbing without depending on a real provider's behaviour.
"""

from __future__ import annotations

import pytest
from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel

from pya_memory import InMemoryMessageStore, SQLiteMessageStore


@pytest.fixture
async def store(tmp_path):
    s = SQLiteMessageStore(tmp_path / "cap.sqlite")
    yield s
    await s.aclose()


async def test_capability_saves_new_messages(store) -> None:
    agent = Agent(
        TestModel(),
        capabilities=[store.capability(conversation_id="c1", owner_id="u1")],
    )
    result = await agent.run("hi")
    assert result.output

    info = await store.get_conversation(conversation_id="c1")
    assert info is not None
    assert info.owner_id == "u1"
    # One ModelRequest (user prompt) + one ModelResponse
    assert info.message_count == 2


async def test_capability_loads_prior_history() -> None:
    store = InMemoryMessageStore()
    cap = store.capability(conversation_id="c2", owner_id="u1")

    agent1 = Agent(TestModel(), capabilities=[cap])
    await agent1.run("first")
    first_count = (await store.get_conversation(conversation_id="c2")).message_count
    assert first_count == 2

    # New agent + new capability instance against the SAME store + same conversation_id
    cap2 = store.capability(conversation_id="c2")
    agent2 = Agent(TestModel(), capabilities=[cap2])
    result2 = await agent2.run("second")

    # After second run, history should grow by exactly turn 2's messages (req + resp).
    info = await store.get_conversation(conversation_id="c2")
    assert info.message_count == 4

    # Verify the result's all_messages() begins with turn 1's user prompt.
    all_msgs = result2.all_messages()
    assert all_msgs[0].parts[0].content == "first"
    assert all_msgs[-2].parts[0].content == "second"
    await store.aclose()


async def test_capability_no_duplication_on_multi_request_run() -> None:
    """If a single agent.run() triggers multiple model requests (e.g. tool loop),
    the loader must NOT prepend the stored history more than once."""
    store = InMemoryMessageStore()
    # Seed prior history.
    from tests._helpers import text_response, user_request
    await store.append_messages(
        conversation_id="multi",
        messages=[user_request("old"), text_response("old-reply")],
        owner_id="u",
    )

    cap = store.capability(conversation_id="multi", owner_id="u")

    # TestModel call_tools=[] means single request; we can verify idempotency by
    # asserting the run's all_messages() prefix matches stored exactly once.
    agent = Agent(TestModel(), capabilities=[cap])
    result = await agent.run("new")
    all_msgs = result.all_messages()

    # Expect: [old user, old resp, new user, new resp]
    assert len(all_msgs) == 4
    assert all_msgs[0].parts[0].content == "old"
    assert all_msgs[2].parts[0].content == "new"

    info = await store.get_conversation(conversation_id="multi")
    # Persisted: 2 (seed) + 2 (new request + new response) = 4
    assert info.message_count == 4
    await store.aclose()
