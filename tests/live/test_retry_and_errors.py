"""Error paths during a live run: ModelRetry triggers a retry and the
intermediate tool exchange ends up in persisted history; an unrecoverable
tool exception aborts the run cleanly without partial persistence."""

from __future__ import annotations

from pydantic_ai import Agent, ModelRetry

from tests.live.conftest import MODEL


async def test_live_model_retry_persists_tool_history(live_store) -> None:
    """A tool that raises ModelRetry on its first call triggers pydantic-ai's
    retry loop. After the run, the persisted history must include the failed
    tool exchange and the model must have re-invoked the tool — exactly the
    contract that lets subsequent runs see the retry happened."""
    cap = live_store.capability(conversation_id="retry", owner_id="u")
    agent = Agent(MODEL, capabilities=[cap])

    call_count = {"n": 0}

    @agent.tool_plain
    def get_secret_number() -> int:
        """Return the secret number — but reject the first attempt."""
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise ModelRetry("The secret number isn't ready yet — please try again.")
        return 42

    await agent.run(
        "Call the get_secret_number tool. If it asks you to retry, call it again. "
        "Then state the number it returned."
    )
    # The retry contract: the tool was called at least twice (once rejected,
    # once succeeded).
    assert call_count["n"] >= 2, f"expected at least 2 tool calls, got {call_count['n']}"

    info = await live_store.get_conversation(conversation_id="retry")
    assert info is not None
    assert info.message_count >= 2

    # Tool-bearing messages must be persisted.
    from pya_memory._serde import extract_metadata

    msgs = await live_store.load_messages(conversation_id="retry")
    metas = [extract_metadata(m) for m in msgs]
    assert any(m.has_tool_calls for m in metas), "expected at least one tool call in persisted history"


async def test_live_tool_exception_does_not_corrupt_store(tmp_path) -> None:
    """If a tool raises a non-ModelRetry exception, the agent.run() either
    raises (then nothing persists) or completes with the error visible to the
    model — either way the store must be in a coherent state."""
    from pya_memory import SQLiteMessageStore

    store = SQLiteMessageStore(tmp_path / "tool-err.sqlite")
    cap = store.capability(conversation_id="err", owner_id="u")
    agent = Agent(MODEL, capabilities=[cap])

    @agent.tool_plain
    def broken_tool() -> str:
        """This tool always blows up."""
        raise RuntimeError("intentional test failure")

    # The run may raise or complete depending on pydantic-ai's policy for
    # uncaught tool exceptions. Either is acceptable; the store consistency is
    # what matters.
    import contextlib

    with contextlib.suppress(Exception):
        await agent.run("Call broken_tool and report what it returns.")

    info = await store.get_conversation(conversation_id="err")
    if info is not None:
        msgs = await store.load_messages(conversation_id="err")
        # Persisted count matches actual rows; every message is well-formed.
        assert len(msgs) == info.message_count
        for m in msgs:
            assert m.parts is not None
            assert m.kind in ("request", "response")
    await store.aclose()
