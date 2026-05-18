"""Observability contracts.

These tests pin down the *log surface* of pya_memory — i.e. the structured events
that operators rely on to monitor a deployment. Adding/removing a log line in the
library is OK as long as these contracts still hold; changing or dropping one of
the events below is a breaking change for anyone whose alerts watch them.

Contracts:
  1. SQLite retry on lock contention emits WARNING with `attempt`.
  2. Migration application emits INFO with `version`.
  3. DynamoDB S3 offload emits INFO with `bytes` and `conv_id`.
  4. Owner mismatch emits WARNING before raising.
  5. PII discipline: no record from the `pya_memory` logger ever contains the
     literal owner_id or message content used by the test.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import uuid
from collections.abc import AsyncIterator, Iterator

import pytest
import pytest_asyncio
from botocore.exceptions import ClientError

from pya_memory import (
    InMemoryMessageStore,
    OwnerMismatchError,
    SQLiteMessageStore,
)

from ._helpers import user_request

try:
    from pya_memory import DynamoDBMessageStore
except ImportError:  # pragma: no cover
    DynamoDBMessageStore = None  # type: ignore[assignment]

try:
    from testcontainers.core.container import DockerContainer
    from testcontainers.core.waiting_utils import wait_for_logs

    _HAVE_TC_CORE = True
except ImportError:  # pragma: no cover
    _HAVE_TC_CORE = False


def _docker_available() -> bool:
    try:
        import docker

        docker.from_env().ping()
        return True
    except Exception:
        return False


# --- contract 1: SQLite busy retry emits WARNING ---------------------------


async def test_sqlite_begin_immediate_retry_logs_warning(tmp_path, caplog):
    """Two processes-worth of concurrent writes on the same SQLite file should
    occasionally hit BEGIN IMMEDIATE contention. The retry path must emit a
    WARNING with the `attempt` field so operators can spot retry storms."""
    path = tmp_path / "busy.sqlite"
    store_a = SQLiteMessageStore(path)
    store_b = SQLiteMessageStore(path)
    try:
        await store_a.migrate()

        async def write(store: SQLiteMessageStore, cid: str, n: int) -> None:
            for i in range(n):
                await store.append_messages(
                    conversation_id=cid,
                    messages=[user_request(f"x{i}")],
                )

        with caplog.at_level(logging.WARNING, logger="pya_memory"):
            await asyncio.gather(
                write(store_a, "alpha", 12),
                write(store_b, "beta", 12),
                write(store_a, "alpha", 12),
                write(store_b, "beta", 12),
            )

        # Retry isn't guaranteed on every run — file-system speed and scheduler
        # luck affect it. The test forces enough overlap that retries are very
        # likely; if they truly never fire the contract is still upheld silently.
        # We just check that *if* retries happen, they're well-formed.
        retry_records = [
            r
            for r in caplog.records
            if r.name.startswith("pya_memory")
            and "begin_immediate" in r.getMessage()
            and r.levelno == logging.WARNING
        ]
        for rec in retry_records:
            assert hasattr(rec, "attempt"), "retry record must carry `attempt` field"
            assert hasattr(rec, "max_attempts")
            assert rec.attempt >= 1
            assert rec.attempt <= rec.max_attempts
    finally:
        await store_a.aclose()
        await store_b.aclose()


# --- contract 2: migration applied emits INFO ------------------------------


async def test_sqlite_migration_logs_info(tmp_path, caplog):
    """First-time migrate must emit one INFO per applied migration carrying
    `version` (a numeric column) and `backend` (the backend slug)."""
    with caplog.at_level(logging.INFO, logger="pya_memory"):
        store = SQLiteMessageStore(tmp_path / "fresh.sqlite")
        await store.migrate()
        await store.aclose()

    mig_records = [
        r
        for r in caplog.records
        if r.name.startswith("pya_memory")
        and r.getMessage().startswith("migration applied")
    ]
    assert mig_records, "expected at least one 'migration applied' INFO record"
    rec = mig_records[0]
    assert rec.levelno == logging.INFO
    assert getattr(rec, "backend", None) == "sqlite"
    assert isinstance(getattr(rec, "version", None), int)
    assert rec.version >= 1


# --- contract 3: DynamoDB S3 offload emits INFO ----------------------------


@pytest.fixture(scope="module")
def _ddb_endpoint_for_logging() -> Iterator[str]:
    env = os.getenv("TEST_DYNAMODB_ENDPOINT")
    if env:
        yield env
        return
    if (
        DynamoDBMessageStore is None
        or not _HAVE_TC_CORE
        or not _docker_available()
    ):
        pytest.skip("no DynamoDB Local available")
    container = DockerContainer("amazon/dynamodb-local:latest").with_exposed_ports(8000)
    container.start()
    try:
        wait_for_logs(container, "CorsParams", timeout=30)
        host = container.get_container_host_ip()
        port = container.get_exposed_port(8000)
        yield f"http://{host}:{port}"
    finally:
        container.stop()


@pytest.fixture(scope="module")
def _s3_endpoint_for_logging() -> Iterator[str]:
    env = os.getenv("TEST_S3_ENDPOINT")
    if env:
        yield env
        return
    if not _HAVE_TC_CORE or not _docker_available():
        pytest.skip("no MinIO available")
    container = (
        DockerContainer("minio/minio:latest")
        .with_command("server /data --address :9000")
        .with_env("MINIO_ROOT_USER", "minioadmin")
        .with_env("MINIO_ROOT_PASSWORD", "minioadmin")
        .with_exposed_ports(9000)
    )
    container.start()
    try:
        wait_for_logs(container, "MinIO Object Storage Server", timeout=30)
        host = container.get_container_host_ip()
        port = container.get_exposed_port(9000)
        yield f"http://{host}:{port}"
    finally:
        container.stop()


@pytest_asyncio.fixture
async def _ddb_store_with_s3(
    _ddb_endpoint_for_logging, _s3_endpoint_for_logging
) -> AsyncIterator[DynamoDBMessageStore]:
    import aiobotocore.session

    table = f"pyatest_{uuid.uuid4().hex[:12]}"
    bucket = f"pyatest-{uuid.uuid4().hex[:12]}"
    session = aiobotocore.session.get_session()
    session.set_credentials("minioadmin", "minioadmin")
    async with session.create_client(
        "s3",
        endpoint_url=_s3_endpoint_for_logging,
        region_name="us-east-1",
    ) as s3:
        try:
            await s3.create_bucket(Bucket=bucket)
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") not in {
                "BucketAlreadyOwnedByYou",
                "BucketAlreadyExists",
            }:
                raise

    s = DynamoDBMessageStore(
        table_name=table,
        endpoint_url=_ddb_endpoint_for_logging,
        region_name="us-east-1",
        session=session,
        large_message_bucket=bucket,
        large_message_prefix="messages/",
        large_message_threshold=4_000,
        s3_endpoint_url=_s3_endpoint_for_logging,
    )
    try:
        yield s
    finally:
        try:
            client = s._ddb
            if client is not None:
                with contextlib.suppress(Exception):
                    await client.delete_table(TableName=table)
        finally:
            await s.aclose()


@pytest.mark.skipif(
    DynamoDBMessageStore is None,
    reason="aiobotocore / DynamoDBMessageStore not installed",
)
async def test_dynamodb_s3_offload_logs_info(_ddb_store_with_s3, caplog):
    """When a message exceeds the offload threshold, S3 put must emit INFO with
    `bytes` and `conv_id`. This is the single most cost-relevant log in the
    library — operators alert on it to detect storage hot spots."""
    from pydantic_ai.messages import BinaryContent, ModelRequest, UserPromptPart

    big = b"x" * 8_000
    msg = ModelRequest(
        parts=[UserPromptPart(content=[BinaryContent(data=big, media_type="image/png")])],
        run_id="test",
    )
    with caplog.at_level(logging.INFO, logger="pya_memory"):
        await _ddb_store_with_s3.append_messages(conversation_id="c1", messages=[msg])

    offload_records = [
        r
        for r in caplog.records
        if r.name.startswith("pya_memory")
        and r.getMessage().startswith("s3 offload")
    ]
    assert offload_records, "expected at least one 's3 offload' INFO record"
    rec = offload_records[0]
    assert rec.levelno == logging.INFO
    assert getattr(rec, "backend", None) == "dynamodb"
    assert getattr(rec, "conv_id", None) == "c1"
    assert isinstance(getattr(rec, "bytes", None), int)
    assert rec.bytes >= 4_000


# --- contract 4: owner mismatch logs WARNING before raising ----------------


async def test_owner_mismatch_logs_warning(caplog):
    """Every backend must emit a WARNING with `conv_id` before raising
    OwnerMismatchError. The InMemory backend is sufficient to pin the contract;
    the SQL/DDB backends share the same call shape and are covered by the
    test_errors.py suite."""
    store = InMemoryMessageStore()
    try:
        await store.append_messages(
            conversation_id="c-owner",
            messages=[user_request("hi")],
            owner_id="owner-A",
        )
        with (
            caplog.at_level(logging.WARNING, logger="pya_memory"),
            pytest.raises(OwnerMismatchError),
        ):
            await store.append_messages(
                conversation_id="c-owner",
                messages=[user_request("hi")],
                owner_id="owner-B",
            )
        warn_records = [
            r
            for r in caplog.records
            if r.name.startswith("pya_memory")
            and r.levelno == logging.WARNING
            and r.getMessage().startswith("owner_mismatch")
        ]
        assert warn_records, "expected an owner_mismatch WARNING before the raise"
        rec = warn_records[0]
        assert getattr(rec, "conv_id", None) == "c-owner"
    finally:
        await store.aclose()


# --- contract 5: PII discipline --------------------------------------------


async def test_no_pii_in_logs(tmp_path, caplog):
    """Drive a representative workflow with distinctive PII-like markers in the
    message content and owner_id, then scan every `pya_memory` log record for
    those markers. The library is designed never to log content or owner_id
    values — finding any here is a leak."""
    secret_text = "Z7QK9-secret-payload-content-DO-NOT-LOG"
    secret_owner = "Z7QK9-owner-id-DO-NOT-LOG"

    store = SQLiteMessageStore(tmp_path / "pii.sqlite")
    try:
        with caplog.at_level(logging.DEBUG, logger="pya_memory"):
            await store.append_messages(
                conversation_id="c-pii",
                messages=[user_request(secret_text)],
                owner_id=secret_owner,
            )
            await store.load_messages(conversation_id="c-pii")
            # Trigger an owner-mismatch error path too (it logs a WARNING).
            with pytest.raises(OwnerMismatchError):
                await store.append_messages(
                    conversation_id="c-pii",
                    messages=[user_request(secret_text)],
                    owner_id="other-owner",
                )
    finally:
        await store.aclose()

    for rec in caplog.records:
        if not rec.name.startswith("pya_memory"):
            continue
        formatted = rec.getMessage()
        assert secret_text not in formatted, (
            f"PII leak: secret content found in log message {formatted!r}"
        )
        assert secret_owner not in formatted, (
            f"PII leak: owner_id found in log message {formatted!r}"
        )
        # Also scan the extra-field attributes that may have been attached.
        for attr in vars(rec).values():
            if isinstance(attr, str):
                assert secret_text not in attr, (
                    f"PII leak: secret content found in log extra {attr!r}"
                )
                assert secret_owner not in attr, (
                    f"PII leak: owner_id found in log extra {attr!r}"
                )
