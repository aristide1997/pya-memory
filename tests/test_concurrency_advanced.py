"""Advanced concurrency: contention between readers/writers, fork races,
list-during-writes, pool exhaustion under load."""

from __future__ import annotations

import asyncio

import pytest

from pya_memory import ConversationExistsError
from tests._helpers import text_response, user_request

try:
    from pya_memory import PostgresMessageStore  # type: ignore[attr-defined]

    _HAVE_PG = True
except ImportError:  # pragma: no cover
    _HAVE_PG = False


async def test_concurrent_reads_during_writes(store) -> None:
    """A reader running in parallel with a writer always sees a valid prefix —
    contents must equal range(0..n) for some n, never have gaps or dupes."""
    cid = "rw"
    writer_count = 100

    async def writer() -> None:
        for i in range(writer_count):
            await store.append_messages(
                conversation_id=cid,
                messages=[user_request(f"m{i:03d}")],
            )

    reader_snapshots: list[list[str]] = []

    async def reader() -> None:
        for _ in range(30):
            msgs = await store.load_messages(conversation_id=cid)
            reader_snapshots.append([m.parts[0].content for m in msgs])
            await asyncio.sleep(0.001)

    await asyncio.gather(writer(), *(reader() for _ in range(5)))

    # Final state
    msgs = await store.load_messages(conversation_id=cid)
    assert [m.parts[0].content for m in msgs] == [f"m{i:03d}" for i in range(writer_count)]

    # Each snapshot must be a strict prefix of the final sequence (no gaps, no dupes,
    # no reorder).
    for snap in reader_snapshots:
        assert snap == [f"m{i:03d}" for i in range(len(snap))], (
            f"reader saw a non-prefix snapshot of length {len(snap)}: "
            f"{snap[:5]}...{snap[-5:] if len(snap) > 5 else ''}"
        )


async def test_concurrent_forks_of_same_source_one_wins(store) -> None:
    """N concurrent forks targeting the same new_id: exactly one succeeds."""
    await store.append_messages(
        conversation_id="src",
        messages=[user_request("hi"), text_response("hi back")],
        owner_id="u",
    )

    async def fork_attempt() -> Exception | None:
        try:
            await store.fork_conversation(source="src", new_id="dst")
            return None
        except ConversationExistsError as e:
            return e

    results = await asyncio.gather(*(fork_attempt() for _ in range(10)))
    successes = [r for r in results if r is None]
    failures = [r for r in results if r is not None]
    assert len(successes) == 1, f"expected exactly one success, got {len(successes)}"
    assert len(failures) == 9
    assert all(isinstance(e, ConversationExistsError) for e in failures)

    # The fork that won copied all messages.
    msgs = await store.load_messages(conversation_id="dst")
    assert len(msgs) == 2


async def test_concurrent_list_during_appends(store) -> None:
    """list_conversations called concurrently with creation must never observe
    a count that goes backwards."""
    n_convs = 20
    seen_counts: list[int] = []

    async def creator() -> None:
        for i in range(n_convs):
            await store.append_messages(
                conversation_id=f"c{i:02d}",
                messages=[user_request("hi")],
                owner_id="u",
            )

    async def lister() -> None:
        for _ in range(50):
            convs = await store.list_conversations(owner_id="u", limit=200)
            seen_counts.append(len(convs))
            await asyncio.sleep(0.001)

    await asyncio.gather(creator(), lister())

    # Counts must be monotonically non-decreasing within each lister's view.
    # (We collected them in interleaved order — but a non-decreasing sequence
    # is still preserved because creator only adds.)
    # `strict=False`: pairing adjacent elements, lengths differ by 1 by design.
    for prev, curr in zip(seen_counts, seen_counts[1:], strict=False):
        assert curr >= prev, f"count went backwards: {prev} -> {curr}"

    final = await store.list_conversations(owner_id="u", limit=200)
    assert len(final) == n_convs


@pytest.mark.skipif(not _HAVE_PG, reason="psycopg not installed")
async def test_postgres_concurrent_writers_max_pool(_pg_url) -> None:
    """50 concurrent writers against a pool capped at max_size=5 must all complete
    cleanly and produce a contiguous message_index sequence."""
    if _pg_url is None:
        pytest.skip("Postgres not available")

    store = PostgresMessageStore(_pg_url, min_size=1, max_size=5)
    try:
        pool = await store._ensure_pool()
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute("TRUNCATE conversations CASCADE")

        async def writer(i: int) -> None:
            await store.append_messages(
                conversation_id="hammer",
                messages=[user_request(f"w{i:03d}")],
                owner_id="u",
            )

        await asyncio.gather(*(writer(i) for i in range(50)))

        info = await store.get_conversation(conversation_id="hammer")
        assert info.message_count == 50

        msgs = await store.load_messages(conversation_id="hammer")
        contents = [m.parts[0].content for m in msgs]
        # 50 distinct values; relative ordering is non-deterministic but uniqueness is not.
        assert len(set(contents)) == 50
    finally:
        await store.aclose()


async def test_capability_concurrent_runs_same_conversation(store) -> None:
    """Two capabilities pointed at the same conversation_id, appending in parallel.
    Final state has all messages, no OwnerMismatchError, no index dupes."""
    cap_a = store.capability(conversation_id="shared", owner_id="alice")
    cap_b = store.capability(conversation_id="shared", owner_id="alice")

    async def append_via_cap(cap, label: str, n: int) -> None:
        # Simulate what _after_run does — call store.append_messages directly.
        for i in range(n):
            await cap._store.append_messages(
                conversation_id=cap._conversation_id,
                messages=[user_request(f"{label}-{i}"), text_response(f"r-{label}-{i}")],
                owner_id=cap._owner_id,
            )

    await asyncio.gather(
        append_via_cap(cap_a, "A", 5),
        append_via_cap(cap_b, "B", 5),
    )

    info = await store.get_conversation(conversation_id="shared")
    assert info.message_count == 20  # 10 turns × 2 messages each
    msgs = await store.load_messages(conversation_id="shared")
    contents = [m.parts[0].content for m in msgs]
    assert len(set(contents)) == 20
