CREATE TABLE ingest_runs (
    id INTEGER PRIMARY KEY,
    started_at TEXT NOT NULL,
    engine_version TEXT NOT NULL,
    rules_json TEXT NOT NULL
);

CREATE TABLE transactions (
    transaction_id TEXT PRIMARY KEY,
    occurred_at TEXT NOT NULL,
    sender_id TEXT NOT NULL,
    receiver_id TEXT NOT NULL,
    amount_minor INTEGER NOT NULL,
    currency TEXT NOT NULL
);

CREATE INDEX transactions_time ON transactions (occurred_at);
CREATE INDEX transactions_incoming ON transactions (receiver_id, occurred_at, sender_id);
CREATE INDEX transactions_outgoing ON transactions (sender_id, occurred_at, receiver_id);

CREATE TABLE alerts (
    id INTEGER PRIMARY KEY,
    transaction_id TEXT NOT NULL REFERENCES transactions,
    run_id INTEGER NOT NULL REFERENCES ingest_runs,
    rule TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'closed', 'escalated')),
    UNIQUE (transaction_id, rule)
);

CREATE INDEX alerts_queue ON alerts (status, id);

CREATE TABLE review_events (
    id INTEGER PRIMARY KEY,
    alert_id INTEGER NOT NULL REFERENCES alerts,
    reviewed_at TEXT NOT NULL,
    actor TEXT NOT NULL,
    previous_status TEXT NOT NULL,
    status TEXT NOT NULL,
    note TEXT NOT NULL
);

CREATE INDEX review_by_alert ON review_events (alert_id, id);
