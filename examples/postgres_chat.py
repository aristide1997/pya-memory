"""PostgreSQL-backed chat with multi-user / multi-conversation.

Requires a running Postgres (`make postgres-up`) and:
    DATABASE_URL=postgresql://testuser:testpass@localhost:5432/pya_memory_test
    OPENAI_API_KEY=sk-...

Run:
    uv run python examples/postgres_chat.py
"""

from __future__ import annotations

import asyncio
import os

from dotenv import load_dotenv
from pydantic_ai import Agent

from pya_memory import PostgresMessageStore

load_dotenv()

MODEL = "openai-chat:gpt-5.4-nano"


async def main() -> None:
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise SystemExit(
            "DATABASE_URL not set. Try:\n"
            "  export DATABASE_URL=postgresql://testuser:testpass@localhost:5432/pya_memory_test"
        )

    store = PostgresMessageStore(db_url, min_size=1, max_size=4)

    for owner, prompt in [
        ("alice", "Suggest a Roman dish in 5 words."),
        ("bob", "Suggest a Japanese dish in 5 words."),
    ]:
        agent = Agent(
            MODEL,
            capabilities=[store.capability(conversation_id=f"{owner}-thread", owner_id=owner)],
        )
        result = await agent.run(prompt)
        print(f"[{owner}] {result.output.strip()}")

    print("\nAll conversations:")
    for c in await store.list_conversations():
        print(
            f"  {c.conversation_id} (owner={c.owner_id}) — "
            f"{c.message_count} msgs, {c.total_input_tokens + c.total_output_tokens} tokens"
        )

    await store.aclose()


if __name__ == "__main__":
    asyncio.run(main())
