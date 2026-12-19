-- Week 11: Analytical telecom warehouse tables queried by the read-only SQL agent
-- Mirrors Repo 1 (api-ingestion-service) churn_runs, scored_accounts, and dead_letter_records
-- enriched with non-PII eligibility columns referenced in the Q4 Retention Policy Playbook.

CREATE TABLE IF NOT EXISTS churn_runs (
    run_id BIGINT PRIMARY KEY,
    source TEXT NOT NULL CHECK (source IN ('inline_batch', 'local_json', 'upstream_api')),
    generated_at TIMESTAMPTZ NOT NULL,
    total_processed INTEGER NOT NULL CHECK (total_processed >= 0),
    flagged_count INTEGER NOT NULL CHECK (flagged_count >= 0),
    parse_errors INTEGER NOT NULL CHECK (parse_errors >= 0),
    dead_letter_count INTEGER NOT NULL DEFAULT 0 CHECK (dead_letter_count >= 0),
    total_annual_rev_at_risk DOUBLE PRECISION NOT NULL CHECK (total_annual_rev_at_risk >= 0)
);

CREATE TABLE IF NOT EXISTS scored_accounts (
    id BIGINT PRIMARY KEY,
    run_id BIGINT NOT NULL REFERENCES churn_runs (run_id) ON DELETE CASCADE,
    account_id TEXT NOT NULL,
    plan_tier TEXT NOT NULL,
    region TEXT NOT NULL CHECK (region IN ('West', 'South', 'North', 'East')),
    tenure_months INTEGER NOT NULL CHECK (tenure_months >= 0),
    monthly_arpu DOUBLE PRECISION NOT NULL CHECK (monthly_arpu >= 0),
    churn_probability DOUBLE PRECISION NOT NULL CHECK (churn_probability >= 0.0 AND churn_probability <= 1.0),
    risk_score INTEGER NOT NULL CHECK (risk_score >= 0 AND risk_score <= 100),
    risk_tier TEXT NOT NULL CHECK (risk_tier IN ('HIGH', 'MEDIUM', 'LOW')),
    annual_rev_at_risk DOUBLE PRECISION NOT NULL CHECK (annual_rev_at_risk >= 0),
    last_credit_days_ago INTEGER,
    eip_days_past_due INTEGER NOT NULL DEFAULT 0 CHECK (eip_days_past_due >= 0),
    UNIQUE (run_id, account_id)
);

CREATE INDEX IF NOT EXISTS idx_scored_accounts_run_region_tier
    ON scored_accounts (run_id, region, plan_tier, risk_tier);

CREATE TABLE IF NOT EXISTS dead_letter_records (
    dlq_id BIGINT PRIMARY KEY,
    run_id BIGINT REFERENCES churn_runs (run_id) ON DELETE SET NULL,
    source TEXT NOT NULL CHECK (source IN ('inline_batch', 'local_json', 'upstream_api')),
    request_id TEXT,
    account_id TEXT,
    error_summary TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'replayed', 'discarded')),
    occurred_at TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_dead_letter_status
    ON dead_letter_records (status, occurred_at DESC);
