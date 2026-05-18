-- Initial schema. Uses IF NOT EXISTS so the migration is a no-op when
-- applied to a database originally provisioned by pya-memory <0.3 (which
-- created these tables inline at first connect). Future migrations should
-- use plain DDL without IF NOT EXISTS.

CREATE TABLE IF NOT EXISTS conversations (
    conversation_id TEXT PRIMARY KEY,
    owner_id TEXT,
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL,
    message_count INTEGER NOT NULL DEFAULT 0,
    total_input_tokens BIGINT NOT NULL DEFAULT 0,
    total_output_tokens BIGINT NOT NULL DEFAULT 0,
    last_model_name TEXT,
    title TEXT
);

CREATE INDEX IF NOT EXISTS ix_conversations_owner_updated
    ON conversations(owner_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS messages (
    id BIGSERIAL PRIMARY KEY,
    conversation_id TEXT NOT NULL
        REFERENCES conversations(conversation_id) ON DELETE CASCADE,
    message_index INTEGER NOT NULL,
    message_json JSONB NOT NULL,
    kind TEXT NOT NULL,
    run_id TEXT,
    model_name TEXT,
    has_tool_calls BOOLEAN NOT NULL,
    has_thinking BOOLEAN NOT NULL,
    has_files BOOLEAN NOT NULL,
    has_compaction BOOLEAN NOT NULL,
    has_native_tools BOOLEAN NOT NULL,
    input_tokens INTEGER,
    output_tokens INTEGER,
    timestamp TIMESTAMPTZ,
    UNIQUE(conversation_id, message_index)
);

CREATE INDEX IF NOT EXISTS ix_messages_conv
    ON messages(conversation_id, message_index);

CREATE INDEX IF NOT EXISTS ix_messages_run
    ON messages(run_id) WHERE run_id IS NOT NULL;
