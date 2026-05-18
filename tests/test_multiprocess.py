"""Multi-process SQLite: real concurrency from multiple OS processes (not just
asyncio coroutines).

The in-process `_write_lock` doesn't protect against another process opening
the same DB file. SQLite's own file-level locking should — but only if we
acquire the write lock at BEGIN time (IMMEDIATE) rather than deferred, and
only if we set a `busy_timeout` so contention waits instead of erroring.
"""

from __future__ import annotations

import asyncio
import multiprocessing as mp
import sqlite3
import sys

import pytest


def _worker(db_path: str, worker_id: int, n_writes: int) -> int:
    """Run inside a child process. Returns the number of writes that succeeded."""
    # Re-import inside the child — multiprocessing on macOS uses spawn by default,
    # which means the child has no inherited state.
    from pya_memory import SQLiteMessageStore
    from tests._helpers import text_response, user_request

    async def run() -> int:
        store = SQLiteMessageStore(db_path)
        try:
            ok = 0
            for i in range(n_writes):
                try:
                    await store.append_messages(
                        conversation_id="mp",
                        messages=[
                            user_request(f"w{worker_id:02d}-{i:03d}"),
                            text_response(f"r{worker_id:02d}-{i:03d}"),
                        ],
                    )
                    ok += 1
                except Exception as e:  # noqa: BLE001
                    # Surface unexpected errors but don't crash the worker.
                    print(f"[worker {worker_id}] write {i} failed: {e!r}", file=sys.stderr)
            return ok
        finally:
            await store.aclose()

    return asyncio.run(run())


@pytest.mark.slow
def test_sqlite_multi_process_appends_are_consistent(tmp_path) -> None:
    """4 OS processes, each appending 25 turns to the same SQLite file.

    Expected: 4 × 25 × 2 = 200 messages, no gaps in message_index, aggregate
    message_count == 200. Anything less means we lost writes silently."""
    db_path = str(tmp_path / "mp.sqlite")

    # Force `spawn` so the workers don't inherit asyncio loop state.
    ctx = mp.get_context("spawn")
    n_workers = 8
    n_writes_per_worker = 50

    with ctx.Pool(processes=n_workers) as pool:
        results = pool.starmap(
            _worker,
            [(db_path, wid, n_writes_per_worker) for wid in range(n_workers)],
        )

    total_writes_ok = sum(results)
    expected_msgs = n_workers * n_writes_per_worker * 2

    # Every worker must have completed all its writes.
    assert total_writes_ok == n_workers * n_writes_per_worker, (
        f"only {total_writes_ok}/{n_workers * n_writes_per_worker} writes acknowledged "
        f"by workers — some hit lock contention or errored"
    )

    # The persisted state must reflect all writes.
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.execute("SELECT message_count FROM conversations WHERE conversation_id = ?", ("mp",))
        agg_count = cur.fetchone()[0]
        cur = conn.execute("SELECT COUNT(*) FROM messages WHERE conversation_id = ?", ("mp",))
        row_count = cur.fetchone()[0]
        cur = conn.execute(
            "SELECT MAX(message_index), MIN(message_index) FROM messages WHERE conversation_id = ?",
            ("mp",),
        )
        max_idx, min_idx = cur.fetchone()
        # Look for gaps: distinct count should equal max - min + 1.
        cur = conn.execute(
            "SELECT COUNT(DISTINCT message_index) FROM messages WHERE conversation_id = ?",
            ("mp",),
        )
        distinct_idx = cur.fetchone()[0]
    finally:
        conn.close()

    assert row_count == expected_msgs, (
        f"row count mismatch: persisted {row_count}, expected {expected_msgs} "
        f"({n_workers} workers × {n_writes_per_worker} writes × 2 msgs)"
    )
    assert agg_count == expected_msgs, (
        f"aggregate message_count drifted from actual rows: "
        f"agg={agg_count}, rows={row_count}"
    )
    assert distinct_idx == expected_msgs, (
        f"duplicate message_index values present: {expected_msgs - distinct_idx} dupes"
    )
    assert min_idx == 0
    assert max_idx == expected_msgs - 1, f"message_index has gaps: max={max_idx}"
