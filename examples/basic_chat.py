"""Basic chat with SQLite-backed persistence — capability-based, no boilerplate.

Run:
    OPENAI_API_KEY=sk-... uv run python examples/basic_chat.py
"""

from __future__ import annotations

import asyncio

from dotenv import load_dotenv
from pydantic_ai import Agent

from pya_memory import SQLiteMessageStore

load_dotenv()

MODEL = "openai-chat:gpt-5.4-nano"
CONVERSATION_ID = "demo-thread"


async def main() -> None:
    store = SQLiteMessageStore("basic_chat.sqlite")
    agent = Agent(
        MODEL,
        instructions="You are a concise assistant.",
        capabilities=[store.capability(conversation_id=CONVERSATION_ID, owner_id="demo-user")],
    )

    r1 = await agent.run("Suggest 3 Roman dishes.")
    print("ASSISTANT:", r1.output, "\n")

    r2 = await agent.run("Add one gelato spot; keep total under EUR 25.")
    print("ASSISTANT:", r2.output, "\n")

    info = await store.get_conversation(conversation_id=CONVERSATION_ID)
    print(
        f"Conversation {info.conversation_id}: {info.message_count} messages, "
        f"{info.total_input_tokens} input / {info.total_output_tokens} output tokens."
    )
    await store.aclose()


if __name__ == "__main__":
    asyncio.run(main())
