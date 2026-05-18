"""Pydantic-AI integration: a `Capability` that auto-loads and auto-saves history."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from pydantic_ai.capabilities import Hooks

from ._logutil import log_duration

if TYPE_CHECKING:
    from pydantic_ai.agent import AgentRunResult
    from pydantic_ai.models import ModelRequestContext
    from pydantic_ai.tools import RunContext

    from .store import MessageStore


logger = logging.getLogger(__name__)


class StoreCapability(Hooks[Any]):
    """Auto-load history before each model request, auto-append new messages after each run.

    Construct via `store.capability(conversation_id=..., owner_id=...)` rather than directly.

    Internals:
    - `before_model_request` fires once per model request within an agent run. We load
      stored history and prepend it on the first call per `run_id`, then no-op for
      subsequent in-run calls (e.g. tool-loop iterations) so we don't duplicate.
    - `after_run` fires once per `agent.run()` (incl. `run_sync`, `run_stream`). We
      call `result.new_messages()` and persist exactly the messages produced by this run.

    The capability is stateful (it tracks which `run_id`s have been loaded) — give each
    agent its own instance, or reuse one as long as you don't mind unbounded growth of
    the per-run id set. In practice agents are short-lived per HTTP request, so this
    isn't a leak in normal usage.
    """

    def __init__(
        self,
        *,
        store: MessageStore,
        conversation_id: str,
        owner_id: str | None = None,
    ) -> None:
        self._store = store
        self._conversation_id = conversation_id
        self._owner_id = owner_id
        self._loaded_runs: set[str] = set()
        super().__init__(
            before_model_request=self._before_model_request,
            after_run=self._after_run,
        )

    async def _before_model_request(
        self,
        ctx: RunContext[Any],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        if ctx.run_id in self._loaded_runs:
            logger.debug(
                "before_model_request skip conv_id=%s",
                self._conversation_id,
                extra={"conv_id": self._conversation_id, "reason": "already_loaded"},
            )
            return request_context
        self._loaded_runs.add(ctx.run_id)
        with log_duration(
            logger,
            logging.DEBUG,
            "before_model_request",
            conv_id=self._conversation_id,
        ):
            stored = await self._store.load_messages(conversation_id=self._conversation_id)
        if stored:
            request_context.messages = [*stored, *request_context.messages]
        logger.debug(
            "before_model_request loaded conv_id=%s count=%d",
            self._conversation_id,
            len(stored),
            extra={"conv_id": self._conversation_id, "count": len(stored)},
        )
        return request_context

    async def _after_run(
        self,
        ctx: RunContext[Any],
        *,
        result: AgentRunResult[Any],
    ) -> AgentRunResult[Any]:
        new_messages = result.new_messages()
        if new_messages:
            with log_duration(
                logger,
                logging.DEBUG,
                "after_run",
                conv_id=self._conversation_id,
                count=len(new_messages),
            ):
                await self._store.append_messages(
                    conversation_id=self._conversation_id,
                    messages=list(new_messages),
                    owner_id=self._owner_id,
                )
        self._loaded_runs.discard(ctx.run_id)
        return result
