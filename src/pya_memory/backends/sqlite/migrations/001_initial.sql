-- Initial schema. Uses IF NOT EXISTS so the migration is a no-op when
-- applied to a database originally provisioned by pya-memory <0.3 (which
-- created these tables inline at first connect). Future migrations should
-- use plain DDL without IF NOT EXISTS.

CREATE TABLE IF NOT EXISTS conversations (
    conversation_id TEXT PRIMARY KEY,
    owner_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    message_count INTEGER NOT NULL DEFAULT 0,
    total_input_tokens INTEGER NOT NULL DEFAULT 0,
    total_output_tokens INTEGER NOT NULL DEFAULT 0,
    last_model_name TEXT,
    title TEXT
);

CREATE INDEX IF NOT EXISTS ix_conversations_owner_updated
    ON conversations(owner_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL
        REFERENCES conversations(conversation_id) ON DELETE CASCADE,
    message_index INTEGER NOT NULL,
    message_json TEXT NOT NULL,
    kind TEXT NOT NULL,
    run_id TEXT,
    model_name TEXT,
    has_tool_calls INTEGER NOT NULL,
    has_thinking INTEGER NOT NULL,
    has_files INTEGER NOT NULL,
    has_compaction INTEGER NOT NULL,
    has_native_tools INTEGER NOT NULL,
    input_tokens INTEGER,
    output_tokens INTEGER,
    timestamp TEXT,
    UNIQUE(conversation_id, message_index)
);

CREATE INDEX IF NOT EXISTS ix_messages_conv
    ON messages(conversation_id, message_index);

CREATE INDEX IF NOT EXISTS ix_messages_run
    ON messages(run_id) WHERE run_id IS NOT NULL;
