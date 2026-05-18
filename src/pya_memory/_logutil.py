"""Internal logging helpers.

The whole library follows two rules:
1. **Structured fields go through `extra=`** so handlers (JSON, logfire, etc.)
   can read them as `LogRecord` attributes.
2. **No message content, tool args, owner_id values, or other PII**. Only
   identifiers the caller already knows (conversation_id), sizes, counts,
   durations, and error classes.

`log_duration` is a context manager that records wall-clock duration for a
block, emits a structured log on exit at the requested level, and on exception
escalates to ERROR with an `error_class` field before re-raising.
"""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from typing import Any


def _kv(fields: dict[str, Any]) -> str:
    return " ".join(f"{k}={v}" for k, v in fields.items() if v is not None)


@contextmanager
def log_duration(
    logger: logging.Logger,
    level: int,
    event: str,
    **fields: Any,
):
    """Time a block and emit a structured log record on exit.

    The fields appear both as `key=value` tokens in the message string (so the
    default formatter is readable) and as attributes on the `LogRecord` via
    `extra=` (so structured handlers can read them programmatically). Field
    names must not clash with stdlib LogRecord attributes — `duration_ms` and
    `error_class` are the names we set here; callers must avoid `message`,
    `asctime`, `name`, `args`, `levelname`, etc.
    """
    start = time.perf_counter()
    try:
        yield
    except BaseException as exc:
        fields["duration_ms"] = int((time.perf_counter() - start) * 1000)
        fields["error_class"] = type(exc).__name__
        logger.error("%s %s", event, _kv(fields), extra=fields)
        raise
    else:
        fields["duration_ms"] = int((time.perf_counter() - start) * 1000)
        logger.log(level, "%s %s", event, _kv(fields), extra=fields)
