"""Schema migrations for the DynamoDB backend.

DynamoDB has no SQL DDL, so a "migration" is just an async function that calls
the AWS API (CreateTable, UpdateTable, etc.). Each migration carries a version
number and a name. The runner records applied versions as items in the same
table under a reserved partition key (`__pya_schema__`), then skips them on
subsequent runs — so first-run-after-deploy is the moment migrations apply,
and every other request is a single DescribeTable round trip.

**Migrations must be idempotent.** Multiple processes (Lambda cold starts, ECS
tasks) can race the same migration on first connect. We rely on the migration
function itself tolerating concurrent execution (e.g. `CreateTable` swallowing
`ResourceInUseException`), plus a `ConditionExpression="attribute_not_exists(sk)"`
guard on the version-record write so only one process records the result.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from botocore.exceptions import ClientError

logger = logging.getLogger(__name__)

# Reserved schema partition. `_validate_user_conversation_id` rejects this exact
# string as a conversation_id, so the system items never collide with user data.
SCHEMA_PK = "__pya_schema__"
_SCHEMA_SK_PREFIX = "v"


UpgradeFn = Callable[[Any, str], Awaitable[None]]


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    upgrade: UpgradeFn


def _schema_sk(version: int) -> str:
    return f"{_SCHEMA_SK_PREFIX}{version:010d}"


# ---- migration definitions -------------------------------------------------


async def _v1_initial(
    client: Any,
    table_name: str,
    *,
    billing_mode: Literal["PAY_PER_REQUEST", "PROVISIONED"] = "PAY_PER_REQUEST",
    provisioned_throughput: dict[str, int] | None = None,
) -> None:
    """Create the base table with PK + sort key and GSI1 (sparse owner index)."""
    try:
        await client.describe_table(TableName=table_name)
        return  # already exists; nothing to do
    except client.exceptions.ResourceNotFoundException:
        pass

    attrs = [
        {"AttributeName": "pk", "AttributeType": "S"},
        {"AttributeName": "sk", "AttributeType": "S"},
        {"AttributeName": "gsi1_pk", "AttributeType": "S"},
        {"AttributeName": "updated_at", "AttributeType": "S"},
    ]
    gsi: dict[str, Any] = {
        "IndexName": "GSI1",
        "KeySchema": [
            {"AttributeName": "gsi1_pk", "KeyType": "HASH"},
            {"AttributeName": "updated_at", "KeyType": "RANGE"},
        ],
        "Projection": {"ProjectionType": "ALL"},
    }
    kwargs: dict[str, Any] = {
        "TableName": table_name,
        "AttributeDefinitions": attrs,
        "KeySchema": [
            {"AttributeName": "pk", "KeyType": "HASH"},
            {"AttributeName": "sk", "KeyType": "RANGE"},
        ],
        "GlobalSecondaryIndexes": [gsi],
        "BillingMode": billing_mode,
    }
    if billing_mode == "PROVISIONED":
        tp = provisioned_throughput or {"ReadCapacityUnits": 5, "WriteCapacityUnits": 5}
        kwargs["ProvisionedThroughput"] = tp
        gsi["ProvisionedThroughput"] = tp

    with contextlib.suppress(client.exceptions.ResourceInUseException):
        await client.create_table(**kwargs)
    waiter = client.get_waiter("table_exists")
    await waiter.wait(TableName=table_name)


def build_migrations(
    *,
    billing_mode: Literal["PAY_PER_REQUEST", "PROVISIONED"] = "PAY_PER_REQUEST",
    provisioned_throughput: dict[str, int] | None = None,
) -> list[Migration]:
    """Build the migration list. Parameters thread the store's table-creation
    knobs into v1 — future migrations don't need them."""
    async def v1_with_config(client: Any, table_name: str) -> None:
        await _v1_initial(
            client,
            table_name,
            billing_mode=billing_mode,
            provisioned_throughput=provisioned_throughput,
        )

    return [Migration(version=1, name="initial", upgrade=v1_with_config)]


# ---- runner ----------------------------------------------------------------


async def run_migrations(
    client: Any,
    table_name: str,
    *,
    billing_mode: Literal["PAY_PER_REQUEST", "PROVISIONED"] = "PAY_PER_REQUEST",
    provisioned_throughput: dict[str, int] | None = None,
) -> None:
    """Apply any unapplied migrations. Idempotent across processes."""
    migrations = build_migrations(
        billing_mode=billing_mode,
        provisioned_throughput=provisioned_throughput,
    )
    if not migrations:
        return

    # Bootstrap: v1 must run unconditionally on every connect because we can't
    # query the schema-version records until the table exists. Its upgrade is
    # idempotent (DescribeTable first, then CreateTable swallowing
    # ResourceInUseException).
    v1, rest = migrations[0], migrations[1:]
    await v1.upgrade(client, table_name)

    # Now the table exists; read which versions are already recorded.
    applied = await _read_applied(client, table_name)

    if v1.version not in applied:
        await _record_migration(client, table_name, v1)
        applied.add(v1.version)
        logger.info(
            "migration applied backend=dynamodb version=%d",
            v1.version,
            extra={"backend": "dynamodb", "version": v1.version},
        )

    for mig in rest:
        if mig.version in applied:
            continue
        await mig.upgrade(client, table_name)
        await _record_migration(client, table_name, mig)
        logger.info(
            "migration applied backend=dynamodb version=%d",
            mig.version,
            extra={"backend": "dynamodb", "version": mig.version},
        )


async def _read_applied(client: Any, table_name: str) -> set[int]:
    versions: set[int] = set()
    last_evaluated: dict[str, Any] | None = None
    while True:
        kwargs: dict[str, Any] = {
            "TableName": table_name,
            "KeyConditionExpression": "pk = :pk AND begins_with(sk, :prefix)",
            "ExpressionAttributeValues": {
                ":pk": {"S": SCHEMA_PK},
                ":prefix": {"S": _SCHEMA_SK_PREFIX},
            },
        }
        if last_evaluated:
            kwargs["ExclusiveStartKey"] = last_evaluated
        resp = await client.query(**kwargs)
        for item in resp.get("Items", []):
            versions.add(int(item["version"]["N"]))
        last_evaluated = resp.get("LastEvaluatedKey")
        if not last_evaluated:
            break
    return versions


async def _record_migration(client: Any, table_name: str, mig: Migration) -> None:
    """Write a schema-version record. Concurrent recorders race on the
    `attribute_not_exists(sk)` condition; the loser exits cleanly."""
    try:
        await client.put_item(
            TableName=table_name,
            Item={
                "pk": {"S": SCHEMA_PK},
                "sk": {"S": _schema_sk(mig.version)},
                "version": {"N": str(mig.version)},
                "name": {"S": mig.name},
                "applied_at": {"S": datetime.now(UTC).isoformat()},
            },
            ConditionExpression="attribute_not_exists(sk)",
        )
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code == "ConditionalCheckFailedException":
            return  # someone else recorded it first; that's fine
        raise
