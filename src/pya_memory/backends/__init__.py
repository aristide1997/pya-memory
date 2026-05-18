"""Concrete `MessageStore` backends."""

from importlib.util import find_spec

from .memory import InMemoryMessageStore
from .sqlite import SQLiteMessageStore

__all__ = ["InMemoryMessageStore", "SQLiteMessageStore"]

if find_spec("psycopg") is not None:
    from .postgres import PostgresMessageStore as PostgresMessageStore

    __all__.append("PostgresMessageStore")

if find_spec("aiobotocore") is not None:
    from .dynamodb import DynamoDBMessageStore as DynamoDBMessageStore

    __all__.append("DynamoDBMessageStore")
