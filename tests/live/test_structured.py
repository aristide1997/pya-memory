"""Structured outputs round-trip and follow-ups can recall them."""

from __future__ import annotations

from pydantic import BaseModel
from pydantic_ai import Agent

from pya_memory import SQLiteMessageStore

try:
    from pya_memory import PostgresMessageStore  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover
    PostgresMessageStore = None  # type: ignore[assignment]

from tests.live.conftest import MODEL


async def _reopen_like(store):
    if isinstance(store, SQLiteMessageStore):
        return SQLiteMessageStore(store._path)  # type: ignore[attr-defined]
    if PostgresMessageStore is not None and isinstance(store, PostgresMessageStore):
        return PostgresMessageStore(store._conninfo)  # type: ignore[attr-defined]
    raise RuntimeError(f"don't know how to reopen {type(store).__name__}")


class CityFact(BaseModel):
    city: str
    country: str


async def test_live_structured_output_roundtrip(live_store) -> None:
    agent = Agent(
        MODEL,
        output_type=CityFact,
        capabilities=[live_store.capability(conversation_id="struct", owner_id="u")],
    )
    r = await agent.run("Give me a fact: Tokyo is in Japan.")
    assert isinstance(r.output, CityFact)
    assert "tokyo" in r.output.city.lower()
    assert "japan" in r.output.country.lower()


async def test_live_structured_then_unstructured_followup(live_store) -> None:
    """Turn 1 returns CityFact; turn 2 (plain text agent over same conv) recalls."""
    agent1 = Agent(
        MODEL,
        output_type=CityFact,
        capabilities=[live_store.capability(conversation_id="struct2", owner_id="u")],
    )
    r1 = await agent1.run("Give a fact: Paris is in France.")
    assert isinstance(r1.output, CityFact)
    assert "paris" in r1.output.city.lower()

    reopened = await _reopen_like(live_store)
    try:
        agent2 = Agent(
            MODEL,
            capabilities=[reopened.capability(conversation_id="struct2", owner_id="u")],
        )
        r2 = await agent2.run("What city did I tell you about? One word.")
        assert "paris" in r2.output.lower()
    finally:
        await reopened.aclose()
