# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.0.1] — 2026-05-18

First public release.

### Added
- `MessageStore` ABC and `StoreCapability` (pydantic-ai `Hooks` subclass) that auto-loads history before model requests and persists `result.new_messages()` after a run.
- Backends:
  - `InMemoryMessageStore` — dict-backed, for tests.
  - `SQLiteMessageStore` — multi-process safe via WAL + `BEGIN IMMEDIATE` + retry.
  - `PostgresMessageStore` — advisory-locked migrations, connection pool, JSONB storage. Requires the `postgres` extra.
  - `DynamoDBMessageStore` — large-message S3 offload, schema-version tracking. Requires the `dynamodb` extra.
- Numbered SQL migration system tracked in `pya_memory_schema_version`.
- Per-conversation aggregate columns (`message_count`, `total_input_tokens`, `total_output_tokens`) updated transactionally — O(1) reads.
- Owner-mismatch protection on first write for multi-tenant safety.
- Conversation operations: `list_conversations`, `get_conversation`, `delete_conversation`, `fork_conversation`.
- Idempotent history loading across multi-step runs (tool loops don't duplicate history).
- Structured stdlib logging on the `pya_memory` namespace with `extra` fields for observability.

[0.0.1]: https://github.com/aristide1997/pya-memory/releases/tag/v0.0.1
