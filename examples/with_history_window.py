"""Compose `StoreCapability` with pydantic-ai's `ProcessHistory` to cap how
much history is sent to the model per turn — without losing it in the store.

Why this matters: `StoreCapability` loads the full conversation on every
agent run. For chats that grow past a few dozen turns, that's wasted cost
and latency on each request. `ProcessHistory` (a first-class pydantic-ai
capability) runs after our load and trims the message list before it
reaches the model. The store keeps the full history; the model only sees
the slice you allow.

Ordering: `StoreCapability` first (it loads), `ProcessHistory` second
(it trims what was loaded).

Run:
    OPENAI_API_KEY=sk-... uv run python examples/with_history_window.py
"""

from __future__ import annotations

import asyncio

from dotenv import load_dotenv
from pydantic_ai import Agent
from pydantic_ai.capabilities import ProcessHistory
from pydantic_ai.messages import ModelMessage

from pya_memory import SQLiteMessageStore

load_dotenv()

MODEL = "openai-chat:gpt-5.4-nano"
CONVERSATION_ID = "windowed-thread"
HISTORY_WINDOW = 6  # send only the last 6 messages to the model


def keep_last_n(n: int):
    """Return a ProcessHistory-compatible callable that keeps the last `n` messages."""

    def _trim(messages: list[ModelMessage]) -> list[ModelMessage]:
        return messages[-n:]

    return _trim


def keep_within_tokens(budget: int):
    """Walk backwards through history, keep messages until `budget` is consumed.

    Requests carry no usage info, so they're charged 1 token symbolically.
    Replace with your model's actual tokenizer for tighter budgeting.
    """

    def _trim(messages: list[ModelMessage]) -> list[ModelMessage]:
        kept: list[ModelMessage] = []
        used = 0
        for msg in reversed(messages):
            usage = getattr(msg, "usage", None)
            cost = (
                (usage.input_tokens or 0) + (usage.output_tokens or 0)
                if usage is not None
                else 1
            )
            if used + cost > budget and kept:
                break
            kept.append(msg)
            used += cost
        return list(reversed(kept))

    return _trim


async def main() -> None:
    store = SQLiteMessageStore("with_history_window.sqlite")
    agent = Agent(
        MODEL,
        instructions="You are a concise assistant.",
        capabilities=[
            store.capability(conversation_id=CONVERSATION_ID, owner_id="demo-user"),
            ProcessHistory(keep_last_n(HISTORY_WINDOW)),
            # Or: ProcessHistory(keep_within_tokens(4000))
        ],
    )

    prompts = [
        "Suggest 3 Roman dishes.",
        "Pair each with a wine.",
        "Now translate the names to French.",
        "Add a one-line origin for each dish.",
        "Which is the cheapest?",
    ]
    for p in prompts:
        r = await agent.run(p)
        print(f"USER: {p}\nASSISTANT: {r.output}\n")

    info = await store.get_conversation(conversation_id=CONVERSATION_ID)
    print(
        f"Stored: {info.message_count} messages, "
        f"{info.total_input_tokens} input / {info.total_output_tokens} output tokens."
    )
    print(
        f"Window: at most {HISTORY_WINDOW} messages reach the model per turn — "
        f"the rest stay in SQLite."
    )
    await store.aclose()


if __name__ == "__main__":
    asyncio.run(main())
