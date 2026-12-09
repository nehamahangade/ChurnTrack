-- ===========================================================================
--  ChurnTrack — feature views
--
--  The Python feature builder is the source of truth, but these views show the
--  same point-in-time logic in SQL: everything is bounded by :cutoff so no
--  future information can leak into a feature.
--
--  Usage:  psql -v cutoff=21 -f sql/02_feature_views.sql
-- ===========================================================================

\set cutoff 21

-- Per-customer rolling behaviour in the 3 months before the cutoff ----------
DROP VIEW IF EXISTS v_usage_window_3m CASCADE;
CREATE VIEW v_usage_window_3m AS
SELECT
    customer_id,
    SUM(logins)                      AS logins_3m,
    AVG(logins)                      AS logins_mean_3m,
    SUM(session_minutes)             AS session_minutes_3m,
    AVG(active_seats)                AS active_seats_mean_3m,
    AVG(feature_modules_used)        AS modules_used_mean_3m,
    SUM(support_tickets)             AS support_tickets_3m,
    AVG(unresolved_tickets)          AS unresolved_tickets_mean_3m,
    SUM(payment_failed)              AS payment_failures_3m
FROM monthly_usage
WHERE month_index >= :cutoff - 3
  AND month_index <  :cutoff
GROUP BY customer_id;

-- The 3 months before THAT, so trend is measurable -------------------------
DROP VIEW IF EXISTS v_usage_window_prior3m CASCADE;
CREATE VIEW v_usage_window_prior3m AS
SELECT
    customer_id,
    SUM(logins)          AS logins_prior3m,
    SUM(session_minutes) AS session_minutes_prior3m
FROM monthly_usage
WHERE month_index >= :cutoff - 6
  AND month_index <  :cutoff - 3
GROUP BY customer_id;

-- Support quality ----------------------------------------------------------
DROP VIEW IF EXISTS v_ticket_quality CASCADE;
CREATE VIEW v_ticket_quality AS
SELECT
    t.customer_id,
    1 - AVG(t.resolved::NUMERIC)                               AS ticket_unresolved_rate,
    AVG(t.first_response_hours)                                AS ticket_avg_first_response_hours,
    AVG(t.satisfaction_score)                                  AS ticket_avg_satisfaction,
    COUNT(*) FILTER (WHERE t.priority = 'Urgent')              AS ticket_urgent_count,
    COUNT(*) FILTER (WHERE t.category = 'Billing')             AS ticket_billing_count
FROM support_tickets t
JOIN monthly_usage u
  ON u.customer_id = t.customer_id
 AND DATE_TRUNC('month', t.opened_at) = DATE_TRUNC('month', u.month)
WHERE u.month_index < :cutoff
GROUP BY t.customer_id;

-- Billing health -----------------------------------------------------------
DROP VIEW IF EXISTS v_billing_health CASCADE;
CREATE VIEW v_billing_health AS
SELECT
    i.customer_id,
    SUM(i.amount)                                     AS total_invoiced,
    AVG(i.amount)                                     AS avg_invoice_amount,
    COUNT(*) FILTER (WHERE i.status = 'failed')       AS failed_invoice_count,
    COUNT(*)                                          AS invoice_count,
    COUNT(*) FILTER (WHERE i.status = 'failed')::NUMERIC
        / NULLIF(COUNT(*), 0)                         AS failed_invoice_rate
FROM invoices i
JOIN monthly_usage u
  ON u.customer_id = i.customer_id
 AND DATE_TRUNC('month', i.invoice_date) = DATE_TRUNC('month', u.month)
WHERE u.month_index < :cutoff
GROUP BY i.customer_id;

-- The modelling table ------------------------------------------------------
DROP VIEW IF EXISTS v_model_features CASCADE;
CREATE VIEW v_model_features AS
SELECT
    c.customer_id,
    c.plan,
    c.contract_type,
    c.region,
    c.industry,
    c.support_tier,
    c.tenure_months_at_start + :cutoff                       AS tenure_months,
    (c.contract_type = 'Month-to-month')::INT                AS is_month_to_month,
    w.logins_3m,
    w.session_minutes_3m,
    w.support_tickets_3m,
    w.payment_failures_3m,
    w.modules_used_mean_3m,
    GREATEST(0, LEAST(1,
        1 - (w.logins_3m::NUMERIC / NULLIF(p.logins_prior3m, 0))
    ))                                                       AS login_decline_3m,
    tq.ticket_unresolved_rate,
    tq.ticket_avg_satisfaction,
    bh.failed_invoice_rate,
    bh.total_invoiced,
    c.churned
FROM customers c
LEFT JOIN v_usage_window_3m      w  USING (customer_id)
LEFT JOIN v_usage_window_prior3m p  USING (customer_id)
LEFT JOIN v_ticket_quality       tq USING (customer_id)
LEFT JOIN v_billing_health       bh USING (customer_id)
WHERE c.eligible_for_modeling = 1;

-- Business reporting -------------------------------------------------------
DROP VIEW IF EXISTS v_revenue_at_risk CASCADE;
CREATE VIEW v_revenue_at_risk AS
SELECT
    c.region,
    c.plan,
    COUNT(*)                                            AS accounts,
    SUM(c.monthly_recurring_revenue)                    AS total_mrr,
    SUM(c.monthly_recurring_revenue * 12)               AS total_arr,
    AVG(c.churned::NUMERIC)                             AS realised_churn_rate,
    SUM(c.monthly_recurring_revenue * 12 * c.churned)   AS arr_lost
FROM customers c
WHERE c.eligible_for_modeling = 1
GROUP BY ROLLUP (c.region, c.plan)
ORDER BY c.region NULLS LAST, c.plan NULLS LAST;
