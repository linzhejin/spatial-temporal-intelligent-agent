CREATE TABLE IF NOT EXISTS conditional_branch_use (
    policy_id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    consumed_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS conditional_branch_use_expiry_idx
    ON conditional_branch_use (expires_at);
