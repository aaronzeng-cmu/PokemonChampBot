CREATE TABLE IF NOT EXISTS battle_logs (
    idempotency_key TEXT PRIMARY KEY,
    receipt_id TEXT NOT NULL UNIQUE,
    object_key TEXT NOT NULL UNIQUE,
    format_id TEXT,
    failed INTEGER NOT NULL CHECK (failed IN (0, 1)),
    event_count INTEGER NOT NULL CHECK (event_count > 0),
    compressed_bytes INTEGER NOT NULL CHECK (compressed_bytes > 0),
    expanded_bytes INTEGER NOT NULL CHECK (expanded_bytes > 0),
    received_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS battle_logs_received_at_idx
    ON battle_logs(received_at);
