"""Streaming responses persist through the capability, including with tool calls."""

from __future__ import annotations

from pydantic_ai import Agent

from tests.live.conftest import MODEL


async def test_live_streaming_persists(live_store) -> None:
    cap = live_store.capability(conversation_id="stream", owner_id="u")
    agent = Agent(MODEL, capabilities=[cap])

    async with agent.run_stream("Reply with just the word hello.") as result:
        async for _ in result.stream_text():
            pass
        await result.get_output()

    info = await live_store.get_conversation(conversation_id="stream")
    assert info is not None
    assert info.message_count == 2
    msgs = await live_store.load_messages(conversation_id="stream")
    assert msgs[0].kind == "request"
    assert msgs[1].kind == "response"


async def test_live_streaming_with_tool_calls(live_store) -> None:
    """A streamed run that invokes a tool persists both the tool call and the return."""
    cap = live_store.capability(conversation_id="stream-tool", owner_id="u")
    agent = Agent(MODEL, capabilities=[cap])

    @agent.tool_plain
    def get_weather(city: str) -> str:
        """Return the current weather for a city."""
        return f"sunny in {city}"

    async with agent.run_stream(
        "Use the get_weather tool to look up Paris weather, then state the city."
    ) as result:
        async for _ in result.stream_text():
            pass
        await result.get_output()

    info = await live_store.get_conversation(conversation_id="stream-tool")
    assert info is not None
    msgs = await live_store.load_messages(conversation_id="stream-tool")
    # At a minimum we should see a tool-call somewhere in the persisted history.
    from pya_memory._serde import extract_metadata

    metas = [extract_metadata(m) for m in msgs]
    assert any(m.has_tool_calls for m in metas), \
        "expected a persisted tool call in the streamed conversation"


async def test_live_streaming_aborted_midway(live_store) -> None:
    """Breaking out of the stream early: the capability's after_run still fires
    once the run completes; either we end up with the run's messages persisted
    cleanly, or no messages at all if the run errored. The store must never
    end up in a half-written state."""
    cap = live_store.capability(conversation_id="stream-abort", owner_id="u")
    agent = Agent(MODEL, capabilities=[cap])

    async with agent.run_stream("List 5 simple fruits, one per line.") as result:
        n = 0
        async for _ in result.stream_text():
            n += 1
            if n >= 1:  # bail out after the first token
                break

    # After exiting the context manager, pydantic-ai finalises the run.
    info = await live_store.get_conversation(conversation_id="stream-abort")
    if info is not None:
        # If anything was persisted, it must be coherent: an even count is
        # the simple invariant for a (request, response) pair.
        assert info.message_count in (0, 2), (
            f"abort left {info.message_count} messages — expected 0 or 2"
        )
        msgs = await live_store.load_messages(conversation_id="stream-abort")
        # No partial parts list / corrupt JSON.
        for m in msgs:
            assert m.parts is not None
