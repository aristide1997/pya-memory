"""Sync wrapper: `agent.run_sync` must persist messages through the capability."""

from __future__ import annotations

import asyncio

from pydantic_ai import Agent

from pya_memory import SQLiteMessageStore
from tests.live.conftest import MODEL


def test_live_run_sync_with_capability(tmp_path) -> None:
    """`run_sync` runs the same async machinery under the hood; capability must fire."""
    db_path = tmp_path / "sync.sqlite"
    store = SQLiteMessageStore(db_path)
    agent = Agent(
        MODEL,
        capabilities=[store.capability(conversation_id="sync-1", owner_id="u")],
    )
    r = agent.run_sync("Reply with just OK.")
    assert r.output  # Some non-empty response

    async def _check():
        info = await store.get_conversation(conversation_id="sync-1")
        assert info is not None
        assert info.message_count == 2  # request + response
        await store.aclose()

    asyncio.run(_check())
