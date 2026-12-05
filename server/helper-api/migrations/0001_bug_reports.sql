CREATE TABLE IF NOT EXISTS bug_reports (
    idempotency_key TEXT PRIMARY KEY,
    receipt_id TEXT NOT NULL UNIQUE,
    report_id TEXT NOT NULL,
    helper_version TEXT NOT NULL,
    message TEXT NOT NULL,
    received_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS bug_reports_received_at_idx
    ON bug_reports(received_at);
