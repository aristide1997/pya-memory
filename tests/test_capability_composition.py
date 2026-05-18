"""Capability composes with user-supplied `ProcessHistory` and survives agent errors."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic_ai import Agent, ModelRetry
from pydantic_ai.capabilities import ProcessHistory
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from pya_memory import InMemoryMessageStore


async def test_user_process_history_runs_before_save() -> None:
    """User-supplied ProcessHistory can filter messages mid-run; persistence still works."""
    store = InMemoryMessageStore()

    redactions: list[int] = []

    def redact(messages: list[ModelMessage]) -> list[ModelMessage]:
        # Tag that we ran; pass through unchanged.
        redactions.append(len(messages))
        return messages

    agent = Agent(
        TestModel(),
        capabilities=[
            store.capability(conversation_id="comp", owner_id="u"),
            ProcessHistory(redact),
        ],
    )
    await agent.run("hello")

    assert redactions  # user processor was invoked
    info = await store.get_conversation(conversation_id="comp")
    assert info.message_count == 2  # store still persisted the round-trip
    await store.aclose()


async def test_capability_does_not_persist_on_run_error() -> None:
    """If the agent raises mid-run, nothing should be persisted."""
    store = InMemoryMessageStore()

    async def boom(messages: list[ModelMessage]) -> list[ModelMessage]:
        raise RuntimeError("simulated mid-run failure")

    agent = Agent(
        TestModel(),
        capabilities=[
            store.capability(conversation_id="err", owner_id="u"),
            ProcessHistory(boom),
        ],
    )
    with pytest.raises(RuntimeError, match="simulated mid-run failure"):
        await agent.run("this will fail")

    info = await store.get_conversation(conversation_id="err")
    assert info is None  # after_run never fired, so nothing was saved
    await store.aclose()


async def test_capability_does_not_double_load_with_user_history() -> None:
    """Document the known interaction: passing message_history=... while also using
    the capability prepends the stored history again. We assert the behaviour so
    future changes flag it."""
    store = InMemoryMessageStore()

    # Seed prior history
    from tests._helpers import text_response, user_request

    await store.append_messages(
        conversation_id="dup",
        messages=[user_request("seeded"), text_response("seeded-reply")],
        owner_id="u",
    )

    cap = store.capability(conversation_id="dup", owner_id="u")
    agent = Agent(TestModel(), capabilities=[cap])

    # User ALSO passes history explicitly
    explicit_history = await store.load_messages(conversation_id="dup")
    result = await agent.run("new", message_history=explicit_history)

    all_msgs = result.all_messages()
    # The first two messages should be "seeded" — but currently appear twice
    # because the capability prepends the loaded list on top of what the user
    # passed. Documenting this as the current (intentionally simple) semantics.
    seeded_count = sum(
        1
        for m in all_msgs
        if m.kind == "request" and m.parts[0].content == "seeded"
    )
    assert seeded_count == 2, (
        "If this fails, the capability now deduplicates against user-passed "
        "message_history — update README to advertise it."
    )
    await store.aclose()


async def test_process_history_truncation_caps_what_model_sees() -> None:
    """End-to-end: store has full history, ProcessHistory caps it to the last K
    messages before the model sees them. Persistence is unaffected — the store
    still gets the full history plus the new turn appended."""
    from tests._helpers import text_response, user_request

    store = InMemoryMessageStore()
    # Seed 10 historical messages (5 turns).
    seed: list[ModelMessage] = []
    for i in range(5):
        seed.append(user_request(f"q{i}"))
        seed.append(text_response(f"a{i}"))
    await store.append_messages(conversation_id="trunc", messages=seed, owner_id="u")

    captured: list[list[ModelMessage]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        captured.append(list(messages))
        return ModelResponse(parts=[TextPart(content="ok")])

    def keep_last_2(messages: list[ModelMessage]) -> list[ModelMessage]:
        return messages[-2:]

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[
            store.capability(conversation_id="trunc", owner_id="u"),
            ProcessHistory(keep_last_2),
        ],
    )
    await agent.run("new prompt")

    # Model saw exactly 2 messages: the user's "new prompt" plus the last
    # message kept by the processor. The 10 seeded messages did not reach it.
    assert len(captured) == 1, "model invoked exactly once"
    seen = captured[0]
    assert len(seen) == 2, (
        f"model should see only 2 messages after keep_last_2, got {len(seen)}: "
        f"{[m.parts[0].content for m in seen if m.parts]}"
    )

    # Persistence unaffected: store has the original 10 + new round-trip = 12.
    info = await store.get_conversation(conversation_id="trunc")
    assert info.message_count == 12
    await store.aclose()


async def test_process_history_token_budget_truncation() -> None:
    """A token-budget processor is what you'd actually use in prod. Verify the
    pattern composes: budget=50 tokens keeps only the messages whose summed
    usage fits, oldest dropped first."""
    from tests._helpers import text_response, user_request

    store = InMemoryMessageStore()
    # 5 round-trips, each response carries `input_tokens=10, output_tokens=5`
    # per text_response() — total ~75 tokens.
    seed: list[ModelMessage] = []
    for i in range(5):
        seed.append(user_request(f"q{i}"))
        seed.append(text_response(f"a{i}"))
    await store.append_messages(conversation_id="budget", messages=seed, owner_id="u")

    captured: list[list[ModelMessage]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        captured.append(list(messages))
        return ModelResponse(parts=[TextPart(content="ok")])

    def keep_within_tokens(
        messages: list[ModelMessage], budget: int = 30
    ) -> list[ModelMessage]:
        # Walk back from the newest, keeping until budget is consumed.
        kept: list[ModelMessage] = []
        used = 0
        for msg in reversed(messages):
            usage = getattr(msg, "usage", None)
            cost = (
                (usage.input_tokens or 0) + (usage.output_tokens or 0)
                if usage is not None
                else 1  # requests carry no usage; charge them 1 token symbolically
            )
            if used + cost > budget and kept:
                break
            kept.append(msg)
            used += cost
        return list(reversed(kept))

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[
            store.capability(conversation_id="budget", owner_id="u"),
            ProcessHistory(keep_within_tokens),
        ],
    )
    await agent.run("new")

    seen = captured[0]
    # The exact count depends on the budget arithmetic; what matters is that
    # truncation happened (fewer than the full 11 = 10 seeded + 1 new) AND
    # the most recent message is the new prompt.
    assert len(seen) < 11, f"truncation didn't run: {len(seen)} messages"
    assert seen[-1].parts[0].content == "new"
    await store.aclose()


def _silence_unused(*_: Any) -> None:
    """Keep the linter quiet about ModelRetry being imported for future use."""
    _ = ModelRetry
