"""pya-memory: Pydantic-AI native message store.

Persist `pydantic_ai.messages.ModelMessage` history to SQLite, Postgres, or memory,
and plug into a `pydantic_ai.Agent` with a single capability:

```python
from pydantic_ai import Agent
from pya_memory import SQLiteMessageStore

store = SQLiteMessageStore("chat.sqlite")
agent = Agent(
    "openai-chat:gpt-5.4-nano",
    capabilities=[store.capability(conversation_id="thread-1", owner_id="user-42")],
)
result = await agent.run("hello")  # history loaded + new messages persisted automatically
```
"""

import logging
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from importlib.util import find_spec

from .backends.memory import InMemoryMessageStore
from .backends.sqlite import SQLiteMessageStore
from .capability import StoreCapability
from .store import (
    ConversationExistsError,
    ConversationInfo,
    ConversationNotFoundError,
    MessageStore,
    OwnerMismatchError,
    SerializationError,
    StoreClosedError,
    StoreError,
)

# Library convention: attach a NullHandler so pya_memory is silent unless the
# host application configures logging. See README "Logging" section for the
# logger namespace and conventions.
logging.getLogger("pya_memory").addHandler(logging.NullHandler())

try:
    __version__ = _pkg_version("pya-memory")
except PackageNotFoundError:  # pragma: no cover - source checkout without install
    __version__ = "0.0.0+local"

__all__ = [
    "__version__",
    "MessageStore",
    "ConversationInfo",
    "StoreCapability",
    "InMemoryMessageStore",
    "SQLiteMessageStore",
    "StoreError",
    "StoreClosedError",
    "OwnerMismatchError",
    "ConversationNotFoundError",
    "ConversationExistsError",
    "SerializationError",
]

if find_spec("psycopg") is not None:
    from .backends.postgres import PostgresMessageStore as PostgresMessageStore

    __all__.append("PostgresMessageStore")

if find_spec("aiobotocore") is not None:
    from .backends.dynamodb import DynamoDBMessageStore as DynamoDBMessageStore

    __all__.append("DynamoDBMessageStore")
