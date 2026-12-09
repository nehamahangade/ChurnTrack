-- ===========================================================================
--  ChurnTrack — PostgreSQL schema
--  Four raw tables mirroring the simulator's output, plus indexes sized for
--  the access patterns the feature store actually uses (per-customer windows
--  over a month index).
-- ===========================================================================

DROP TABLE IF EXISTS support_tickets  CASCADE;
DROP TABLE IF EXISTS invoices         CASCADE;
DROP TABLE IF EXISTS monthly_usage    CASCADE;
DROP TABLE IF EXISTS customers        CASCADE;

-- ---------------------------------------------------------------------------
CREATE TABLE customers (
    customer_id                TEXT PRIMARY KEY,
    plan                       TEXT        NOT NULL,
    contract_type              TEXT        NOT NULL,
    licensed_seats             NUMERIC(10,2),
    monthly_recurring_revenue  NUMERIC(12,2),
    signup_date                DATE,
    tenure_months_at_start     INTEGER,
    region                     TEXT,
    industry                   TEXT,
    acquisition_channel        TEXT,
    payment_method             TEXT,
    support_tier               TEXT,
    has_multi_year_discount    SMALLINT,
    churn_month_index          INTEGER,
    churn_date                 DATE,
    is_active_at_snapshot      SMALLINT,
    last_active_date           DATE,
    cohort_month               TEXT,
    eligible_for_modeling      SMALLINT,
    churned                    SMALLINT
);

COMMENT ON COLUMN customers.eligible_for_modeling IS
    'Alive at the feature cutoff. Customers who churned earlier are excluded, as in production.';
COMMENT ON COLUMN customers.churned IS
    'Point-in-time label: cancelled during the prediction horizon AFTER the cutoff.';

-- ---------------------------------------------------------------------------
CREATE TABLE monthly_usage (
    customer_id           TEXT NOT NULL REFERENCES customers(customer_id),
    month                 DATE NOT NULL,
    month_index           INTEGER NOT NULL,
    logins                INTEGER,
    session_minutes       NUMERIC(12,2),
    active_seats          NUMERIC(10,2),
    licensed_seats        NUMERIC(10,2),
    feature_modules_used  NUMERIC(6,2),
    support_tickets       INTEGER,
    unresolved_tickets    NUMERIC(8,2),
    payment_failed        SMALLINT,
    nps_score             NUMERIC(4,1),
    mrr                   NUMERIC(12,2),
    price_increased       SMALLINT,
    shock_age             INTEGER,
    churn_hazard_true     NUMERIC(10,6),   -- ground truth; NEVER a model feature
    PRIMARY KEY (customer_id, month_index)
);

COMMENT ON COLUMN monthly_usage.churn_hazard_true IS
    'Simulator ground truth. Excluded by the feature builder''s leakage guard.';

-- ---------------------------------------------------------------------------
CREATE TABLE support_tickets (
    ticket_id             TEXT PRIMARY KEY,
    customer_id           TEXT NOT NULL REFERENCES customers(customer_id),
    opened_at             TIMESTAMP,
    category              TEXT,
    priority              TEXT,
    resolved              SMALLINT,
    first_response_hours  NUMERIC(8,2),
    satisfaction_score    NUMERIC(4,1)
);

-- ---------------------------------------------------------------------------
CREATE TABLE invoices (
    invoice_id      TEXT PRIMARY KEY,
    customer_id     TEXT NOT NULL REFERENCES customers(customer_id),
    invoice_date    DATE,
    amount          NUMERIC(12,2),
    status          TEXT,
    payment_method  TEXT
);

-- ---------------------------------------------------------------------------
CREATE INDEX idx_usage_customer_month  ON monthly_usage (customer_id, month_index);
CREATE INDEX idx_usage_month           ON monthly_usage (month_index);
CREATE INDEX idx_tickets_customer      ON support_tickets (customer_id);
CREATE INDEX idx_tickets_opened        ON support_tickets (opened_at);
CREATE INDEX idx_invoices_customer     ON invoices (customer_id);
CREATE INDEX idx_invoices_status       ON invoices (status) WHERE status = 'failed';
CREATE INDEX idx_customers_eligible    ON customers (eligible_for_modeling) WHERE eligible_for_modeling = 1;
