"""Multimodal: real image-bearing conversation persists and re-loads correctly.

We use `openai-chat:gpt-5.4-nano` here (a vision-capable model) rather than
the default `groq:openai/gpt-oss-120b`, which is text-only. This is the one
place in the live suite that uses OpenAI; the rest stays on Groq for cost.

Skips if `OPENAI_API_KEY` isn't set.
"""

from __future__ import annotations

import base64
import os

import pytest
from pydantic_ai import Agent
from pydantic_ai.messages import BinaryContent

from pya_memory import SQLiteMessageStore

VISION_MODEL = "openai-chat:gpt-4o-mini"

pytestmark = pytest.mark.skipif(
    not os.getenv("OPENAI_API_KEY"),
    reason="OPENAI_API_KEY not set; multimodal test needs vision-capable model",
)

# Canonical 1x1 transparent PNG (67 bytes). Real, valid, widely-used test pixel.
_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)


async def test_live_multimodal_image_persists_and_reloads(tmp_path) -> None:
    """Send an image to a vision model, store the run, reopen, and verify the
    binary content survived byte-for-byte in persisted history."""
    db_path = tmp_path / "vision.sqlite"
    store = SQLiteMessageStore(db_path)
    cap = store.capability(conversation_id="vision", owner_id="u")
    agent = Agent(VISION_MODEL, capabilities=[cap])

    image = BinaryContent(data=_TINY_PNG, media_type="image/png")
    r = await agent.run(
        [
            "What single colour is this image? Reply with one word.",
            image,
        ]
    )
    # The model may say "red" or describe it differently; we just verify it
    # produced a non-empty response and that persistence succeeded.
    assert r.output

    await store.aclose()

    # Reopen and verify the image data survived in persisted history.
    store2 = SQLiteMessageStore(db_path)
    msgs = await store2.load_messages(conversation_id="vision")
    assert len(msgs) >= 2  # at least our request + the model's response

    found = False
    for msg in msgs:
        for part in msg.parts:
            content = getattr(part, "content", None)
            if isinstance(content, list):
                for c in content:
                    if isinstance(c, BinaryContent):
                        assert c.data == _TINY_PNG
                        assert c.media_type == "image/png"
                        found = True
    assert found, "BinaryContent not found in persisted history after reload"

    # Follow-up turn over reloaded history must still work.
    cap2 = store2.capability(conversation_id="vision", owner_id="u")
    agent2 = Agent(VISION_MODEL, capabilities=[cap2])
    r2 = await agent2.run("Just reply with the word OK.")
    assert "ok" in r2.output.lower()

    await store2.aclose()
