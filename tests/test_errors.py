"""Error semantics defined by the plan."""

from __future__ import annotations

import pytest

from pya_memory import (
    InMemoryMessageStore,
    SQLiteMessageStore,
    StoreClosedError,
)
from pya_memory._serde import SerializationError, extract_metadata
from tests._helpers import user_request


@pytest.mark.parametrize("bad_id", ["", "   ", None, 42])
async def test_empty_conversation_id_rejected(store, bad_id) -> None:
    with pytest.raises((ValueError, TypeError)):
        await store.load_messages(conversation_id=bad_id)


async def test_store_closed_in_memory() -> None:
    s = InMemoryMessageStore()
    await s.append_messages(conversation_id="x", messages=[user_request("hi")])
    await s.aclose()
    with pytest.raises(StoreClosedError):
        await s.load_messages(conversation_id="x")


async def test_store_closed_sqlite(tmp_path) -> None:
    s = SQLiteMessageStore(tmp_path / "closed.sqlite")
    await s.append_messages(conversation_id="x", messages=[user_request("hi")])
    await s.aclose()
    with pytest.raises(StoreClosedError):
        await s.load_messages(conversation_id="x")


async def test_extract_metadata_rejects_garbage() -> None:
    with pytest.raises(TypeError):
        extract_metadata("not a message")  # type: ignore[arg-type]


async def test_serialization_error_wraps_failure() -> None:
    # Force a bad JSON by feeding deserialize garbage
    from pya_memory._serde import deserialize_message

    with pytest.raises(SerializationError):
        deserialize_message("{not valid json")


async def test_async_context_manager_closes() -> None:
    s = InMemoryMessageStore()
    async with s:
        await s.append_messages(conversation_id="ctx", messages=[user_request("hi")])
    with pytest.raises(StoreClosedError):
        await s.load_messages(conversation_id="ctx")


async def test_lazy_open_no_io_in_constructor(tmp_path) -> None:
    # Constructing a SQLite store with a path that doesn't exist must not raise;
    # the file should be created only on first await.
    path = tmp_path / "lazy.sqlite"
    s = SQLiteMessageStore(path)
    assert not path.exists()
    await s.append_messages(conversation_id="x", messages=[user_request("hi")])
    assert path.exists()
    await s.aclose()
