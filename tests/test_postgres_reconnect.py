"""Postgres reconnect: spin up our own ephemeral container, do some work,
restart the container, verify a freshly-constructed store talks to the
recovered database.

We don't try to verify that the OLD pool transparently reconnects after a
hard container restart — that's a psycopg/pool concern with a known
fragile recovery path (pooled connections can get stuck in a half-dead
state). Realistic recovery in prod is "process notices DB came back, new
work uses fresh connections" — which is exactly what users do anyway when
their service restarts.

What this test guarantees:
  1. Work persisted before a restart survives the restart.
  2. A new store instance against the same DB reads that work.
  3. New writes after restart go through cleanly.

Slow / opt-in because container start + restart adds ~10s overhead.
"""

from __future__ import annotations

import pytest

from tests._helpers import text_response, user_request

try:
    from pya_memory import PostgresMessageStore  # type: ignore[attr-defined]

    _HAVE_PG = True
except ImportError:  # pragma: no cover
    _HAVE_PG = False

try:
    from testcontainers.postgres import PostgresContainer

    _HAVE_TC = True
except ImportError:  # pragma: no cover
    _HAVE_TC = False


def _docker_available() -> bool:
    if not _HAVE_TC:
        return False
    try:
        import docker

        docker.from_env().ping()
        return True
    except Exception:
        return False


pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not _HAVE_PG, reason="psycopg not installed"),
    pytest.mark.skipif(not _docker_available(), reason="Docker not available"),
]


async def test_postgres_data_survives_container_restart() -> None:
    container = PostgresContainer("postgres:16-alpine", driver=None)
    container.start()
    try:
        url = container.get_connection_url()

        # 1. Write data via store A.
        store_a = PostgresMessageStore(url, min_size=1, max_size=4)
        try:
            await store_a.append_messages(
                conversation_id="recon",
                messages=[user_request("before"), text_response("before-resp")],
                owner_id="u",
            )
            info = await store_a.get_conversation(conversation_id="recon")
            assert info.message_count == 2
        finally:
            await store_a.aclose()

        # 2. Restart the container — wipes any in-memory state, kills all
        # connections, but the data on disk survives.
        wrapped = container.get_wrapped_container()
        wrapped.restart(timeout=10)
        # Refresh state — Docker can re-map the host port across a restart.
        wrapped.reload()
        # Re-fetch the URL after restart; the mapped host port may change.
        url = container.get_connection_url()

        # Probe until the DB is accepting connections again.
        import time

        deadline = time.monotonic() + 30
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            try:
                probe = PostgresMessageStore(url, min_size=1, max_size=2)
                msgs = await probe.load_messages(conversation_id="recon")
                await probe.aclose()
                assert len(msgs) == 2
                last_err = None
                break
            except Exception as e:  # noqa: BLE001
                last_err = e
                await _sleep(1.0)
        if last_err:
            raise AssertionError(f"DB never came back: {last_err!r}")

        # 3. New writes work too. Use the post-restart URL.
        store_b = PostgresMessageStore(url, min_size=1, max_size=4)
        try:
            await store_b.append_messages(
                conversation_id="recon",
                messages=[user_request("after"), text_response("after-resp")],
                owner_id="u",
            )
            info = await store_b.get_conversation(conversation_id="recon")
            assert info.message_count == 4
            msgs = await store_b.load_messages(conversation_id="recon")
            assert msgs[0].parts[0].content == "before"
            assert msgs[2].parts[0].content == "after"
        finally:
            await store_b.aclose()
    finally:
        container.stop()


async def _sleep(secs: float) -> None:
    import asyncio

    await asyncio.sleep(secs)
